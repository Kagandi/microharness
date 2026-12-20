"""Interactive command routing for microharness.

Handlers process slash commands (``/model``, ``/resume``, ``/compact``,
``/skill``, ...) and report through a :class:`SessionUI` sink, returning
one of three actions for the caller to act on (:data:`EXIT`, :data:`TURN`, or
:data:`SKIP`).
"""

from __future__ import annotations

import getpass
import re
import shlex
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from core.commands import Command, SlashOutcome, resolve_slash_input
from core.discovery import (
    expand_tagged_prompt,
    extract_inline_image_paths,
    resolve_user_image_path,
)
from core.memory import Memory
from core.plugins import (
    format_plugin_listing,
    install_plugin,
    list_plugin_statuses,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)
from core.presets import discover_presets, format_preset_listing
from core.session import extract_session_title
from core.skills import Skill, resolve_skill_command
from core.subagents import Subagent, format_subagent_desc, resolve_subagent_command
from core.tracer import Tracer
from core.types import (
    ContentPart,
    build_multimodal_content,
    describe_image_part,
    load_image_file,
    read_clipboard_image,
    render_content_text,
    write_clipboard_text,
)

if TYPE_CHECKING:
    from core.checkpoints import CheckpointManager
    from core.harness import Harness

# What the caller should do after dispatching one line of input.
EXIT = "exit"
TURN = "turn"
SKIP = "skip"

REASONING_USAGE = (
    "  • Usage: /reasoning low | /reasoning medium | /reasoning high | "
    "/reasoning xhigh | /reasoning max | /reasoning off | /reasoning <tokens>"
)
CACHE_USAGE = "  • Usage: /cache 5m | /cache 1h | /cache off"
PERMISSION_USAGE = "  • Usage: /permissions auto | /permissions ask | /permissions read-only"

CACHE_TTL_DESCRIPTIONS = {"5m": "5 minutes (Standard Ephemeral)", "1h": "1 hour (Extended Beta)"}


class SessionUI(Protocol):
    """Rendering sink for command output."""

    def info(self, text: str) -> None:
        """Reports neutral output (listings, confirmations)."""

    def success(self, text: str) -> None:
        """Reports a command that changed session state."""

    def error(self, text: str) -> None:
        """Reports a failed command."""

    def status(self, text: str) -> None:
        """Reports one undecorated line, used for lists and footers."""

    def echo(self, text: str) -> None:
        """Records what the user typed, for frontends that do not echo natively."""

    def refresh(self) -> None:
        """Re-renders any live status display."""

    def render_context(
        self, stats: dict[str, Any], reasoning: str | None, cache: dict[str, Any]
    ) -> list[str]:
        """Renders the context report in this frontend's preferred shape."""


class NullUI:
    """Headless no-op UI sink for silent execution, headless batch runs, and tests.

    Suppresses all terminal output and UI notifications (info, success, error, status).
    Errors are not printed to stdout/stderr; debugging traces should inspect the Tracer.
    """

    def info(self, text: str) -> None:
        pass

    def success(self, text: str) -> None:
        pass

    def error(self, text: str) -> None:
        pass

    def status(self, text: str) -> None:
        pass

    def echo(self, text: str) -> None:
        pass

    def refresh(self) -> None:
        pass

    def render_context(
        self, stats: dict[str, Any], reasoning: str | None, cache: dict[str, Any]
    ) -> list[str]:
        return render_context_breakdown(stats, reasoning, cache)


class TuiUI:
    """Sink backed by a :class:`~core.tui.TUIState`."""

    def __init__(
        self,
        state: Any,
        redraw: Callable[[], None] | None = None,
        secret_prompter: Callable[[str], str | None] | None = None,
        confirm_prompter: Callable[[str], bool] | None = None,
        clipboard_writer: Callable[[str], bool] | None = None,
        mouse_toggler: Callable[[bool | None], bool] | None = None,
    ):
        self.state = state
        self._redraw = redraw or (lambda: None)
        self._secret_prompter = secret_prompter
        self._confirm_prompter = confirm_prompter
        self._clipboard_writer = clipboard_writer
        self._mouse_toggler = mouse_toggler

    def copy_text(self, text: str) -> bool:
        """Copies ``text`` via the attached TUI clipboard handler or OS clipboard."""
        if self._clipboard_writer is not None:
            return bool(self._clipboard_writer(text))
        return write_clipboard_text(text)

    @property
    def supports_mouse_toggle(self) -> bool:
        """True when runtime TUI mouse-capture toggling is supported."""
        return self._mouse_toggler is not None

    def set_mouse_enabled(self, enabled: bool | None = None) -> bool:
        """Gets or sets TUI mouse capture state via the attached callback."""
        if self._mouse_toggler is None:
            return False
        return bool(self._mouse_toggler(enabled))

    @property
    def supports_secret_prompt(self) -> bool:
        """True when a masked interactive prompt callback is attached."""
        return self._secret_prompter is not None

    def prompt_secret(self, prompt: str) -> str | None:
        """Prompts for a masked secret string via the attached TUI callback."""
        if self._secret_prompter is not None:
            return self._secret_prompter(prompt)
        return None

    @property
    def supports_confirm_prompt(self) -> bool:
        """True when an interactive y/N confirmation callback is attached."""
        return self._confirm_prompter is not None

    def confirm_action(self, action: str, detail: str) -> bool:
        """Prompts the user to approve or deny a guarded action."""
        if self._confirm_prompter is not None:
            return bool(self._confirm_prompter(f"Allow {action}? {detail}"))
        return False

    def info(self, text: str) -> None:
        self.state.add_system(text)

    def success(self, text: str) -> None:
        self.state.add_system(f"✅ {text}")

    def error(self, text: str) -> None:
        self.state.add_error(text)

    def status(self, text: str) -> None:
        self.state.add_system(text)

    def echo(self, text: str) -> None:
        self.state.add_user(text)

    def refresh(self) -> None:
        self._redraw()

    def render_context(
        self, stats: dict[str, Any], reasoning: str | None, cache: dict[str, Any]
    ) -> list[str]:
        return render_context_summary(stats)


@dataclass
class TurnState:
    """The step index the next turn starts from; ``/resume`` moves it forward."""

    step_index: int = 1


@dataclass
class CommandContext:
    """Everything a command handler is allowed to read or change."""

    harness: Harness
    memory: Memory
    ui: SessionUI
    workspace: Path
    commands: dict[str, Command] = field(default_factory=dict)
    skills: dict[str, Skill] = field(default_factory=dict)
    subagents: dict[str, Subagent] = field(default_factory=dict)
    tracer: Tracer | None = None
    turns: TurnState = field(default_factory=TurnState)
    runner: Any = None
    checkpoints: CheckpointManager | None = None
    pending_images: list[tuple[ContentPart, str]] = field(default_factory=list)


@dataclass(frozen=True)
class CommandSpec:
    """One routable command: how it is spelled, what it is for, and its handler.

    A spec is the single source of truth for a command: the router matches
    ``names``, ``/help`` prints ``usage`` with ``description``, and the TUI
    autocomplete catalog lists ``canonical`` with ``description``.

    ``names`` may be invoked with arguments; ``bare_names`` (the slash-less
    spellings) only match exactly, so ordinary prose like "model the user
    database" is never swallowed by a command.
    """

    key: str
    names: tuple[str, ...]
    usage: str
    description: str
    handler: str
    takes_args: bool = False
    bare_names: tuple[str, ...] = ()

    @property
    def canonical(self) -> str:
        """The spelling shown in help text and autocomplete."""
        return self.names[0]

    def matches(self, lowered: str) -> bool:
        """Whether ``lowered`` (already trimmed) invokes this command."""
        if lowered in self.bare_names:
            return True
        for name in self.names:
            if lowered == name:
                return True
            if self.takes_args and lowered.startswith(f"{name} "):
                return True
        return False


HELP_USAGE_WIDTH = 29
HELP_HIDDEN = frozenset({"help"})  # /help does not list itself

COMMAND_SPECS: tuple[CommandSpec, ...] = (
    CommandSpec(
        "model",
        ("/model", "/models"),
        "/model [name|idx]",
        "View configured models or switch active model",
        "_cmd_model",
        takes_args=True,
    ),
    CommandSpec(
        "resume",
        ("/resume", "/resumes"),
        "/resume [id|idx]",
        "View or resume a previous conversation session",
        "_cmd_resume",
        takes_args=True,
    ),
    CommandSpec(
        "reasoning",
        ("/reasoning",),
        "/reasoning [low|med|high|off]",
        "View or switch reasoning / thinking effort",
        "_cmd_reasoning",
        takes_args=True,
    ),
    CommandSpec(
        "cache",
        ("/cache",),
        "/cache [5m|1h|off]",
        "View or switch prompt caching duration on the fly",
        "_cmd_cache",
        takes_args=True,
    ),
    CommandSpec(
        "status",
        ("/status", "/context"),
        "/status",
        "Show context window size, message breakdown, and budget",
        "_cmd_status",
    ),
    CommandSpec(
        "compact",
        ("/compact",),
        "/compact",
        "Manually collapse older observations to free context",
        "_cmd_compact",
    ),
    CommandSpec(
        "new",
        ("/new", "/reset"),
        "/new",
        "Clear conversation history while keeping workspace files",
        "_cmd_new",
    ),
    CommandSpec(
        "undo",
        ("/undo",),
        "/undo",
        "Revert workspace changes from the last agent turn",
        "_cmd_undo",
    ),
    CommandSpec(
        "mode",
        ("/permissions", "/permission", "/mode"),
        "/permissions [auto|ask|ro]",
        "View or switch host execution permission mode",
        "_cmd_mode",
        takes_args=True,
    ),
    CommandSpec(
        "skill",
        ("/skill", "/skills"),
        "/skill [name]",
        "Show available skills or activate one into conversation",
        "_cmd_skill",
        takes_args=True,
    ),
    CommandSpec(
        "agent",
        ("/agent", "/agents", "/subagent", "/subagents"),
        "/agent [name] [task]",
        "Show available subagents or delegate a task to one",
        "_cmd_agent",
        takes_args=True,
    ),
    CommandSpec(
        "preset",
        ("/preset", "/presets"),
        "/preset",
        "Show the active agent preset and list available presets",
        "_cmd_preset",
    ),
    CommandSpec(
        "plugin",
        ("/plugin", "/plugins"),
        "/plugin [list|install|...]",
        "List or manage plugins (install, enable, disable, update, remove)",
        "_cmd_plugin",
        takes_args=True,
    ),
    CommandSpec(
        "mcp",
        ("/mcp",),
        "/mcp [server]",
        "Show configured MCP servers, connection status, and tools",
        "_cmd_mcp",
        takes_args=True,
    ),
    CommandSpec(
        "copy",
        ("/copy",),
        "/copy [last|code|all]",
        "Copy the last assistant response, code block, or transcript to clipboard",
        "_cmd_copy",
        takes_args=True,
    ),
    CommandSpec(
        "mouse",
        ("/mouse",),
        "/mouse [on|off]",
        "Toggle TUI mouse capture (off enables native terminal selection)",
        "_cmd_mouse",
        takes_args=True,
    ),
    CommandSpec(
        "login",
        ("/login",),
        "/login [provider]",
        "Configure or update a provider API key in auth.json",
        "_cmd_login",
        takes_args=True,
    ),
    CommandSpec(
        "logout",
        ("/logout",),
        "/logout [provider]",
        "Remove stored credentials for a provider from auth.json",
        "_cmd_logout",
        takes_args=True,
    ),
    CommandSpec(
        "image",
        ("/image", "/img"),
        "/image [path|clear]",
        "Attach an image file for the next message, or clear queued images",
        "_cmd_image",
        takes_args=True,
    ),
    CommandSpec(
        "paste",
        ("/paste",),
        "/paste",
        "Attach an image from the system clipboard for the next message",
        "_cmd_paste",
    ),
    CommandSpec(
        "exit",
        ("/exit", "/quit"),
        "/exit",
        "Save session trace and exit",
        "_cmd_exit",
    ),
    CommandSpec(
        "help",
        ("/help",),
        "/help",
        "List built-in, custom, and discovered commands",
        "_cmd_help",
    ),
)

# Spellings not derivable from a command's own names (which yield the slash-less form).
EXTRA_ALIASES: dict[str, tuple[str, ...]] = {
    "exit": ("quit",),
    "status": ("context",),
}


def expand_specs(specs: tuple[CommandSpec, ...]) -> tuple[CommandSpec, ...]:
    """Adds slash-less aliases, so ``status`` and ``/status`` reach the same handler."""
    return tuple(
        replace(
            spec,
            bare_names=(
                *(name.lstrip("/") for name in spec.names),
                *EXTRA_ALIASES.get(spec.key, ()),
            ),
        )
        for spec in specs
    )


def command_argument(user_input: str) -> str:
    """Returns everything after the command word, or ``""`` when there is none."""
    _, _, args = user_input.strip().partition(" ")
    return args.strip()


def command_catalog() -> list[tuple[str, str]]:
    """Built-in commands as ``(canonical, description)``, for autocomplete menus."""
    return [(spec.canonical, spec.description) for spec in COMMAND_SPECS]


def render_help_lines(
    commands: dict[str, Command],
    skills: dict[str, Skill],
    footer: str = "",
    subagents: dict[str, Subagent] | None = None,
) -> list[str]:
    """Renders ``/help``: built-in commands first, then discovered commands, skills, and subagents."""
    lines = ["Available commands:"]
    lines += [
        f"  {spec.usage:<{HELP_USAGE_WIDTH}} - {spec.description}"
        for spec in COMMAND_SPECS
        if spec.key not in HELP_HIDDEN
    ]
    if commands:
        lines.append("\nCustom slash commands (from commands/):")
        lines += [
            f"  /{name:<10} - {command.badge}{command.description}"
            for name, command in sorted(commands.items())
        ]
    if skills:
        lines.append("\nAvailable skills (run /<name> or /skill <name>):")
        lines += [
            f"  /{name:<10} - {skill.badge}{skill.summary}"
            for name, skill in sorted(skills.items())
        ]
    if subagents:
        lines.append("\nAvailable subagents (run /agent <name> <task>):")
        lines += [
            f"  {name:<12} - {format_subagent_desc(agent)}"
            for name, agent in sorted(subagents.items())
        ]
    if footer:
        lines.append(footer)
    return lines


def format_model_desc(model: dict[str, Any]) -> str:
    """One-line description of a model entry, shared by listings and autocomplete."""
    provider = model.get("provider")
    label = f"[{provider}] " if provider else ""
    name = model.get("name", "")
    return f"{label}{model.get('description') or f'Model {name}'}"


def format_session_desc(session: dict[str, Any], preview_limit: int | None = None) -> str:
    """One-line session summary: step count plus preview, optionally truncated.

    The autocomplete menu passes ``preview_limit`` because its column is narrow;
    the ``/resume`` listing shows the stored preview in full.
    """
    preview = str(session.get("preview") or "")
    if preview_limit is not None and len(preview) > preview_limit:
        preview = preview[:preview_limit]
    return f"({session.get('total_steps', 0)} steps) {preview}"


def render_model_lines(models: list[dict[str, Any]], active_model: str) -> list[str]:
    """Renders the ``/model`` listing, marking the active entry."""
    if not models:
        return [f"  • {active_model} [active]"] if active_model else ["  (none configured)"]

    lowered = active_model.lower()
    lines = []
    for index, model in enumerate(models, start=1):
        is_active = model["name"].lower() == lowered or model.get("model", "").lower() == lowered
        active = " [active]" if is_active else ""
        lines.append(f"  {index}. {model['name']}{active} - {format_model_desc(model)}")
    return lines


def render_session_lines(sessions: list[dict[str, Any]]) -> list[str]:
    """Renders the ``/resume`` listing."""
    if not sessions:
        return ["  No previous sessions found in runs directory."]
    return [
        f"  {index}. {session['run_id']}"
        f"{' [this repo]' if session.get('matches_workspace') else ''} "
        f"- {format_session_desc(session)}"
        for index, session in enumerate(sessions, start=1)
    ]


def render_provider_auth_lines(statuses: list[dict[str, Any]]) -> list[str]:
    """Renders provider credential status lines without exposing full secrets."""
    if not statuses:
        return ["  (no providers configured)"]
    from core.providers import format_provider_auth_line

    return [
        format_provider_auth_line(entry, index=index)
        for index, entry in enumerate(statuses, start=1)
    ]


_MCP_STATUS_BADGES: dict[str, str] = {
    "connected": "🟢 connected",
    "skipped": "⚠️ skipped",
    "failed": "❌ failed",
    "invalid": "❌ invalid",
    "disabled": "⏸️ disabled",
    "disconnected": "⚪ disconnected",
    "not started": "⚪ not started",
    "configured": "⚪ configured",
}

_FENCED_CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def format_mcp_server_desc(entry: Mapping[str, Any]) -> str:
    """One-line description of an MCP server entry for listings and autocomplete."""
    status = str(entry.get("status") or "unknown").lower()
    badge = _MCP_STATUS_BADGES.get(status, status)
    transport = str(entry.get("transport") or "stdio")
    scope = str(entry.get("scope") or "global")
    mode = str(entry.get("mode") or "")
    tool_count = int(entry.get("tool_count") or 0)
    parts = [badge, f"{transport}/{scope}"]
    if status == "connected":
        tool_label = "1 tool" if tool_count == 1 else f"{tool_count} tools"
        parts.append(tool_label)
        if mode:
            parts.append(mode)
    else:
        detail = str(entry.get("detail") or "").strip()
        if detail:
            parts.append(detail)
    return " · ".join(parts)


def render_mcp_lines(info: Mapping[str, Any]) -> list[str]:
    """Renders the ``/mcp`` overview listing."""
    enabled = info.get("enabled", True) is not False
    mode = str(info.get("mode") or "progressive")
    servers = list(info.get("servers") or ())
    state_label = "enabled" if enabled else "disabled"
    lines = [f"🔌 MCP Servers ({state_label}, mode: {mode}):"]
    if not servers:
        if not enabled:
            lines.append("  MCP is disabled (--no-mcp or enable_mcp=false).")
        else:
            lines.append("  No MCP servers configured.")
        return lines

    for index, entry in enumerate(servers, start=1):
        name = str(entry.get("name") or "?")
        lines.append(f"  {index}. {name} — {format_mcp_server_desc(entry)}")
    return lines


def render_mcp_server_detail(entry: Mapping[str, Any]) -> list[str]:
    """Renders detailed status and tools for a single MCP server."""
    name = str(entry.get("name") or "?")
    status = str(entry.get("status") or "unknown").lower()
    badge = _MCP_STATUS_BADGES.get(status, status)
    transport = str(entry.get("transport") or "stdio")
    scope = str(entry.get("scope") or "global")
    mode = str(entry.get("mode") or "")
    configured_mode = str(entry.get("configured_mode") or "")
    mode_text = mode
    if configured_mode and configured_mode != mode and mode:
        mode_text = f"{mode} (configured: {configured_mode})"

    lines = [
        f"🔌 MCP Server '{name}':",
        f"  • Status: {badge}",
        f"  • Transport: {transport} (scope: {scope})",
    ]
    if mode_text:
        lines.append(f"  • Mode: {mode_text}")
    if description := str(entry.get("description") or "").strip():
        lines.append(f"  • Description: {description}")
    if detail := str(entry.get("detail") or "").strip():
        lines.append(f"  • Detail: {detail}")

    tools = list(entry.get("tools") or ())
    if tools:
        lines.append(f"  • Tools ({len(tools)}):")
        for tool in tools:
            if isinstance(tool, str):
                lines.append(f"      - {tool}")
                continue
            if not isinstance(tool, Mapping):
                continue
            t_name = str(tool.get("name") or "?")
            t_desc = str(tool.get("description") or "").strip()
            ro = " [read-only]" if tool.get("read_only") else ""
            suffix = f" — {t_desc}" if t_desc else ""
            lines.append(f"      - {t_name}{ro}{suffix}")
    elif status == "connected":
        lines.append("  • Tools: (none exposed)")
    return lines


def extract_copy_payload(memory: Memory, mode: str) -> tuple[str | None, str]:
    """Extracts text from ``memory`` for ``/copy [last|code|all]``.

    Returns ``(payload, label_or_error)`` where ``payload`` is ``None`` on failure.
    """
    normalized = (mode or "last").strip().lower()
    if normalized not in ("last", "code", "all"):
        return None, "Usage: /copy [last|code|all]"

    messages = getattr(memory, "messages", None) or []
    tool_outputs = {
        msg.tool_call_id: render_content_text(msg.content)
        for msg in messages
        if getattr(msg, "role", None) == "tool" and getattr(msg, "tool_call_id", None)
    }

    def _assistant_text(msg: Any) -> str:
        text = render_content_text(msg.content) if getattr(msg, "content", None) else ""
        if text.strip():
            return text
        for call in getattr(msg, "tool_calls", None) or ():
            if getattr(call, "name", None) == "finish":
                out = tool_outputs.get(getattr(call, "id", ""), "").strip()
                if out:
                    return out
        return ""

    if normalized == "last":
        for msg in reversed(messages):
            if getattr(msg, "role", None) == "assistant":
                text = _assistant_text(msg)
                if text.strip():
                    return text, "last assistant response"
        return None, "No assistant response available to copy."

    if normalized == "code":
        for msg in reversed(messages):
            if getattr(msg, "role", None) == "assistant":
                text = _assistant_text(msg)
                blocks = _FENCED_CODE_BLOCK_RE.findall(text)
                if blocks:
                    block = blocks[-1].rstrip("\n")
                    if block:
                        return block, "last code block"
        return None, "No fenced code block found in assistant responses."

    # normalized == "all"
    sections: list[str] = []
    for msg in messages:
        role = getattr(msg, "role", None)
        if role == "user":
            text = render_content_text(msg.content) if getattr(msg, "content", None) else ""
            if text.strip():
                sections.append(f"User:\n{text.strip()}")
        elif role == "assistant":
            text = _assistant_text(msg)
            if text.strip():
                sections.append(f"Assistant:\n{text.strip()}")
    if not sections:
        return None, "No conversation transcript available to copy."
    return "\n\n".join(sections), "conversation transcript"


def render_cache_hits(cache_stats: dict[str, Any]) -> str | None:
    """Renders the cache hit-rate line, or ``None`` when nothing was recorded yet."""
    total = cache_stats.get("total_prompt_tokens")
    if not total:
        return None
    cached = cache_stats.get("total_cached_tokens", 0)
    rate = cache_stats.get("cache_hit_rate_pct", 0.0)
    return f"  • Cached Tokens: {cached:,} / {total:,} ({rate}% hit rate)"


def render_context_breakdown(
    stats: dict[str, Any],
    reasoning: str | None,
    cache: dict[str, Any],
    *,
    streaming: bool | None = None,
) -> list[str]:
    """Renders the detailed multi-line context report."""
    roles = stats["by_role"]
    lines = [
        "📊 Context Breakdown:",
        f"  • Usage: {stats['estimated_tokens']:,} / {stats['max_estimated_tokens']:,} tokens "
        f"({stats['usage_pct']}%)",
        f"  • Messages ({stats['total_messages']}): {roles['system']} sys, {roles['user']} user, "
        f"{roles['assistant']} assistant, {roles['tool']} tools",
        f"  • Reasoning Effort: {reasoning.upper() if reasoning else 'OFF'}",
        f"  • Prompt Caching: {(cache.get('cache_ttl') or 'OFF').upper()}",
    ]
    if streaming is not None:
        lines.append(f"  • Streaming: {'ON' if streaming else 'OFF'}")
    total = cache.get("total_prompt_tokens")
    if total:
        lines.append(
            f"    Cache Hits: {cache.get('total_cached_tokens', 0):,} / {total:,} "
            f"prompt tokens ({cache.get('cache_hit_rate_pct', 0.0)}% hit rate)"
        )
    return [*lines, ""]


def render_context_summary(stats: dict[str, Any]) -> list[str]:
    """Renders the one-line context report used by the TUI."""
    return [
        f"Context Tokens: {stats['estimated_tokens']:,} / {stats['max_estimated_tokens']:,} "
        f"({stats['usage_pct']:.1f}%) | Messages: {stats['total_messages']}"
    ]


class CommandRouter:
    """Routes one line of interactive input to a handler and renders the outcome."""

    def __init__(self, ctx: CommandContext, *, allow_bare_words: bool = True):
        self.ctx = ctx
        self.specs = expand_specs(COMMAND_SPECS) if allow_bare_words else COMMAND_SPECS

    def dispatch(self, user_input: str) -> str:
        """Handles one input line, returning :data:`EXIT`, :data:`TURN`, or :data:`SKIP`."""
        stripped = user_input.strip()
        spec = next((s for s in self.specs if s.matches(stripped.lower())), None)
        if spec is not None:
            return getattr(self, spec.handler)(command_argument(stripped))
        return self._handle_input(stripped)

    def _handle_input(self, user_input: str) -> str:
        """Runs a custom command, a slash-invoked skill, or ordinary user input."""
        if user_input.startswith("/"):
            outcome: SlashOutcome = resolve_slash_input(
                user_input,
                self.ctx.commands,
                self.ctx.skills,
                unknown_message="Type /help to see available commands.",
            )
            if outcome.is_error or outcome.prompt is None:
                self.ctx.ui.error(outcome.message)
                return SKIP
            self.ctx.ui.info(f"⚡ {outcome.message} ...")
        else:
            outcome = SlashOutcome(TURN, "", False, user_input)

        self.ctx.ui.refresh()
        return self._add_user_prompt(outcome.prompt or "", echo=user_input)

    def _add_user_prompt(self, prompt: str, echo: str = "") -> str:
        """Expands ``@file`` / ``@image`` tags and attaches queued images onto the user prompt."""
        effective_prompt, attached_files, tagged_images, tag_warnings = expand_tagged_prompt(
            prompt, self.ctx.workspace
        )
        self.ctx.ui.echo(echo or prompt)
        for warning in tag_warnings:
            self.ctx.ui.error(f"Failed to attach image {warning}")
        queued = list(self.ctx.pending_images)
        self.ctx.pending_images.clear()
        inline_images = extract_inline_image_paths(prompt)
        all_images: list[tuple[ContentPart, str]] = []
        seen_urls: set[str] = set()
        for part, label in (*queued, *tagged_images, *inline_images):
            url = str((part.get("image_url") or {}).get("url") or "")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            all_images.append((part, label))
        if attached_files:
            names = ", ".join(f"@{name}" for name in attached_files)
            self.ctx.ui.info(f"⚡ Attached {len(attached_files)} file(s): {names}")
        if all_images:
            labels = ", ".join(label for _, label in all_images)
            self.ctx.ui.info(f"🖼️  Attached {len(all_images)} image(s): {labels}")
            self.ctx.memory.add_user(
                build_multimodal_content(effective_prompt, [part for part, _ in all_images])
            )
        else:
            self.ctx.memory.add_user(effective_prompt)
        self.ctx.ui.refresh()
        return TURN

    # --- handlers -------------------------------------------------------

    def _cmd_exit(self, _arg: str) -> str:
        self.ctx.ui.info("Ending session.")
        return EXIT

    def _cmd_help(self, _arg: str) -> str:
        for line in render_help_lines(
            self.ctx.commands, self.ctx.skills, subagents=self.ctx.subagents
        ):
            self.ctx.ui.status(line)
        self.ctx.ui.status("")
        return SKIP

    def _cmd_status(self, _arg: str) -> str:
        ui = self.ctx.ui
        active_preset = getattr(self.ctx.harness, "preset", None)
        if active_preset is not None:
            ui.status(
                f"🤖 Agent Preset: {active_preset.name} ({active_preset.id}) [{active_preset.scope}]"
            )
        for line in ui.render_context(
            self.ctx.memory.stats(),
            self.ctx.harness.get_reasoning_effort(),
            self.ctx.harness.get_cache_stats(),
        ):
            ui.status(line)
        stream_enabled = getattr(self.ctx.harness, "stream", None)
        if isinstance(stream_enabled, bool):
            from core.protocols import StreamingModel

            active_model = getattr(self.ctx.harness, "model", None)
            if not stream_enabled:
                stream_label = "OFF"
            elif isinstance(active_model, StreamingModel) and getattr(
                active_model, "supports_streaming", True
            ):
                stream_label = "ON"
            else:
                stream_label = "OFF (unsupported by active model)"
            ui.status(f"⚡ Streaming: {stream_label}")
        ui.refresh()
        return SKIP

    def _cmd_preset(self, _arg: str) -> str:
        harness = self.ctx.harness
        active = getattr(harness, "preset", None)
        if active is not None:
            self.ctx.ui.info(
                f"🤖 Active Preset: {active.name} ({active.id}) [{active.scope}] — {active.path}"
            )
        else:
            self.ctx.ui.info("🤖 Active Preset: default (no preset loaded)")
        presets = discover_presets(
            workspace=self.ctx.workspace,
            global_dir=getattr(harness, "global_dir", None),
        )
        self.ctx.ui.status(format_preset_listing(presets, active_preset=active))
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_plugin(self, arg: str) -> str:
        harness = self.ctx.harness
        global_dir = getattr(harness, "global_dir", None)
        workspace = self.ctx.workspace
        trust_project = bool(getattr(harness, "trust_project_tools", False))
        enable_ep = bool(getattr(harness, "enable_entrypoint_plugins", False))

        try:
            tokens = shlex.split(arg) if arg.strip() else ["list"]
        except ValueError as exc:
            self.ctx.ui.error(f"Invalid /plugin arguments: {exc}")
            self.ctx.ui.refresh()
            return SKIP

        sub = tokens[0].lower()
        rest = tokens[1:]

        if sub in ("list", "ls"):
            statuses = list_plugin_statuses(
                workspace=workspace,
                global_dir=global_dir,
                layers=getattr(harness, "layers", None),
                trust_project_tools=trust_project,
                enable_entrypoint_plugins=enable_ep,
            )
            self.ctx.ui.status(format_plugin_listing(statuses))
            self.ctx.ui.refresh()
            return SKIP

        if sub == "install":
            project = False
            force = False
            ref: str | None = None
            name: str | None = None
            positional: list[str] = []
            i = 0
            while i < len(rest):
                tok = rest[i]
                if tok == "--project":
                    project = True
                elif tok == "--force":
                    force = True
                elif tok in ("--ref", "--name"):
                    if i + 1 >= len(rest):
                        self.ctx.ui.error(f"Option {tok} requires a value.")
                        self.ctx.ui.refresh()
                        return SKIP
                    if tok == "--ref":
                        ref = rest[i + 1]
                    else:
                        name = rest[i + 1]
                    i += 1
                elif tok.startswith("-"):
                    self.ctx.ui.error(f"Unknown /plugin install option: {tok}")
                    self.ctx.ui.refresh()
                    return SKIP
                else:
                    positional.append(tok)
                i += 1
            if len(positional) != 1:
                self.ctx.ui.error(
                    "Usage: /plugin install <git-url|local-path> [--name NAME] [--ref REF] [--project] [--force]"
                )
                self.ctx.ui.refresh()
                return SKIP
            try:
                res = install_plugin(
                    positional[0],
                    global_dir=global_dir,
                    workspace=workspace,
                    project=project,
                    name=name,
                    ref=ref,
                    force=force,
                )
            except Exception as exc:
                self.ctx.ui.error(f"Failed to install plugin: {exc}")
                self.ctx.ui.refresh()
                return SKIP
            self.ctx.ui.success(
                f"Installed plugin '{res.id}' [{res.scope}] at {res.path}. Restart session to activate."
            )
            self.ctx.ui.refresh()
            return SKIP

        if sub in ("enable", "disable"):
            enable_flag = sub == "enable"
            project = "--project" in rest
            targets = [t for t in rest if not t.startswith("-")]
            if len(targets) != 1 or any(t not in ("--project",) for t in rest if t.startswith("-")):
                self.ctx.ui.error(f"Usage: /plugin {sub} <name> [--project]")
                self.ctx.ui.refresh()
                return SKIP
            try:
                st = set_plugin_enabled(
                    targets[0],
                    enable_flag,
                    global_dir=global_dir,
                    workspace=workspace,
                    project=project,
                    enable_entrypoint_plugins=enable_ep,
                )
            except Exception as exc:
                self.ctx.ui.error(str(exc))
                self.ctx.ui.refresh()
                return SKIP
            verb = "Enabled" if enable_flag else "Disabled"
            self.ctx.ui.success(
                f"{verb} plugin '{st.id}' ({'project' if project else 'global'}). Restart session to apply."
            )
            self.ctx.ui.refresh()
            return SKIP

        if sub == "update":
            project = "--project" in rest
            all_plugins = "--all" in rest
            targets = [t for t in rest if not t.startswith("-")]
            if (not all_plugins and len(targets) != 1) or any(
                t not in ("--project", "--all") for t in rest if t.startswith("-")
            ):
                self.ctx.ui.error("Usage: /plugin update <name|--all> [--project]")
                self.ctx.ui.refresh()
                return SKIP
            try:
                results = update_plugins(
                    targets[0] if targets else None,
                    all_plugins=all_plugins,
                    global_dir=global_dir,
                    workspace=workspace,
                    project=project,
                )
            except Exception as exc:
                self.ctx.ui.error(f"Failed to update plugin: {exc}")
                self.ctx.ui.refresh()
                return SKIP
            updated_names = ", ".join(r.id for r in results)
            self.ctx.ui.success(f"Updated plugin(s): {updated_names}. Restart session to apply.")
            self.ctx.ui.refresh()
            return SKIP

        if sub in ("remove", "uninstall"):
            project = "--project" in rest
            targets = [t for t in rest if not t.startswith("-")]
            if len(targets) != 1 or any(t not in ("--project",) for t in rest if t.startswith("-")):
                self.ctx.ui.error("Usage: /plugin remove <name> [--project]")
                self.ctx.ui.refresh()
                return SKIP
            try:
                removed_path = remove_plugin(
                    targets[0],
                    global_dir=global_dir,
                    workspace=workspace,
                    project=project,
                )
            except Exception as exc:
                self.ctx.ui.error(str(exc))
                self.ctx.ui.refresh()
                return SKIP
            self.ctx.ui.success(f"Removed plugin '{targets[0]}' from {removed_path}.")
            self.ctx.ui.refresh()
            return SKIP

        self.ctx.ui.error(
            f"Unknown /plugin subcommand '{sub}'. Valid: list, install, enable, disable, update, remove."
        )
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_compact(self, _arg: str) -> str:
        memory = self.ctx.memory
        before = memory.estimated_tokens()
        compacted = memory.compact_if_needed(force=True)
        after = memory.estimated_tokens()

        if compacted:
            self.ctx.ui.info(
                f"🧹 Compaction applied: freed ~{before - after:,} tokens "
                f"(~{before:,} -> ~{after:,} tokens)."
            )
        else:
            self.ctx.ui.info("ℹ️ No older observations eligible for compaction at this time.")
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_new(self, _arg: str) -> str:
        self.ctx.memory.reset()
        self.ctx.pending_images.clear()
        self.ctx.turns.step_index = 1
        tracer = self.ctx.tracer
        if tracer is not None:
            if hasattr(tracer, "reset_session"):
                active_model = self.ctx.harness.active_model_name()
                tracer.reset_session(
                    title=None,
                    model=active_model if isinstance(active_model, str) else None,
                )
            elif hasattr(tracer, "update_meta"):
                tracer.update_meta(title=None, step_count_offset=0)
        self.ctx.ui.info("✨ Started a fresh conversation context (workspace files preserved).")
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_image(self, arg: str) -> str:
        clean = arg.strip()
        if not clean:
            if self.ctx.pending_images:
                self.ctx.ui.info("🖼️  Queued image(s) for next message:")
                for idx, (part, label) in enumerate(self.ctx.pending_images, start=1):
                    self.ctx.ui.status(f"  {idx}. {label} {describe_image_part(part)}")
            else:
                self.ctx.ui.info(
                    "🖼️  No images queued. Use `/image <path>`, `/paste` (or Ctrl+V), or `@image.png`."
                )
            self.ctx.ui.status("  • Usage: /image <path> | /image clear | /paste")
            self.ctx.ui.refresh()
            return SKIP

        if clean.lower() == "clear":
            count = len(self.ctx.pending_images)
            self.ctx.pending_images.clear()
            self.ctx.ui.info(
                f"🗑️  Cleared {count} queued image(s)." if count else "ℹ️ No queued images to clear."
            )
            self.ctx.ui.refresh()
            return SKIP

        resolved = resolve_user_image_path(clean, self.ctx.workspace)
        try:
            part = load_image_file(resolved)
        except Exception as exc:
            self.ctx.ui.error(f"Failed to load image '{clean}': {exc}")
            self.ctx.ui.refresh()
            return SKIP

        label = f"{resolved.name}"
        self.ctx.pending_images.append((part, label))
        self.ctx.ui.success(
            f"🖼️  Attached {describe_image_part(part)} ('{label}') for next message."
        )
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_paste(self, _arg: str) -> str:
        try:
            pasted = read_clipboard_image()
        except Exception as exc:
            self.ctx.ui.error(f"Clipboard image rejected: {exc}")
            self.ctx.ui.refresh()
            return SKIP

        if pasted is None:
            self.ctx.ui.error(
                "No image found in system clipboard. Copy an image, use /image <path>, or tag @image.png."
            )
            self.ctx.ui.refresh()
            return SKIP

        part, label = pasted
        self.ctx.pending_images.append((part, label))
        self.ctx.ui.success(f"🖼️  Pasted {describe_image_part(part)} ({label}) for next message.")
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_undo(self, _arg: str) -> str:
        checkpoints = self.ctx.checkpoints
        if checkpoints is None:
            if getattr(self.ctx.harness, "sandbox", False) is True:
                self.ctx.ui.info("ℹ️ Undo checkpoints are disabled in sandbox mode.")
            else:
                self.ctx.ui.info("ℹ️ No workspace checkpoints available.")
            self.ctx.ui.refresh()
            return SKIP

        result = checkpoints.undo(memory=self.ctx.memory)
        if result.ok:
            self.ctx.ui.success(result.message)
            runner = getattr(self.ctx, "runner", None)
            refresh = getattr(runner, "refresh", None) if runner is not None else None
            if callable(refresh):
                refresh()
            else:
                state = getattr(self.ctx.ui, "state", None)
                update = getattr(state, "update_status", None) if state is not None else None
                if callable(update):
                    update(self.ctx.memory.stats(), self.ctx.harness.get_cache_stats())
        else:
            self.ctx.ui.info(f"ℹ️ {result.message}")
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_mode(self, arg: str) -> str:
        harness = self.ctx.harness
        if not arg:
            current = harness.get_permission_mode()
            self.ctx.ui.info(f"🛡️ Permission Mode: {current}")
            self.ctx.ui.status(PERMISSION_USAGE)
            self.ctx.ui.refresh()
            return SKIP

        try:
            mode = harness.set_permission_mode(arg)
        except ValueError as exc:
            self.ctx.ui.error(str(exc))
            self.ctx.ui.refresh()
            return SKIP

        self.ctx.ui.success(f"🛡️ Permission mode switched to: {mode}")
        state = getattr(self.ctx.ui, "state", None)
        if state is not None:
            state.permission_mode = mode
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_model(self, arg: str) -> str:
        if not arg:
            harness = self.ctx.harness
            self.ctx.ui.info("🤖 Available Models:")
            for line in render_model_lines(
                harness.get_available_models(), harness.active_model_name()
            ):
                self.ctx.ui.status(line)
            self.ctx.ui.status("Tip: Type /model <name|number> to switch active model.")
            return SKIP

        ok, message, new_model = self.ctx.harness.switch_model(arg)
        if ok:
            cap = getattr(self.ctx.harness, "max_context_tokens", None)
            mem = getattr(self.ctx, "memory", None)
            if cap is not None and mem is not None:
                mem.max_context_tokens = cap
            self.ctx.ui.success(message)
            active_model = self.ctx.harness.active_model_name()
            if self.ctx.tracer is not None and hasattr(self.ctx.tracer, "update_meta"):
                self.ctx.tracer.update_meta(
                    model=active_model if isinstance(active_model, str) else None
                )
            state = getattr(self.ctx.ui, "state", None)
            if state is not None:
                state.model_name = active_model
                state.provider_name = getattr(new_model, "provider", "") or ""
            runner = getattr(self.ctx, "runner", None)
            if runner is not None:
                runner.model = new_model
                refresh = getattr(runner, "refresh", None)
                if callable(refresh):
                    refresh()
            else:
                state = getattr(self.ctx.ui, "state", None)
                update = getattr(state, "update_status", None) if state is not None else None
                if callable(update):
                    update(
                        self.ctx.memory.stats(),
                        self.ctx.harness.get_cache_stats(),
                    )
        else:
            self.ctx.ui.error(message)
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_resume(self, arg: str) -> str:
        if not arg:
            self.ctx.ui.info("📂 Recent Sessions:")
            for line in render_session_lines(self.ctx.harness.find_recent_sessions(limit=8)):
                self.ctx.ui.status(line)
            self.ctx.ui.status("Tip: Type /resume <number|session_id> to load a previous session.")
            return SKIP
        return self._resume_session(arg)

    def _resume_session(self, selector: str) -> str:
        messages, meta = self.ctx.harness.load_session(selector)
        if not messages:
            self.ctx.ui.error(meta.get("error", f"Could not load session '{selector}'"))
            return SKIP

        memory = self.ctx.memory
        memory.restore_messages(messages, refresh_system_prompt=memory.system_prompt)
        resumed_steps = int(meta.get("total_steps") or 0)
        tracer = self.ctx.tracer
        if tracer is not None:
            active_model = self.ctx.harness.active_model_name()
            model_name = active_model if isinstance(active_model, str) else None
            title = extract_session_title(messages, meta)
            if hasattr(tracer, "reset_for_resumed_session"):
                tracer.reset_for_resumed_session(
                    messages,
                    title=title,
                    step_count_offset=resumed_steps,
                    model=model_name,
                )
            else:
                tracer.steps.clear()
                if hasattr(tracer, "update_meta"):
                    tracer.update_meta(
                        title=title,
                        step_count_offset=resumed_steps,
                        model=model_name,
                    )
        self.ctx.turns.step_index = resumed_steps + 1
        self.ctx.ui.success(
            f"🔄 Resumed session '{meta.get('run_id')}' ({len(messages)} messages loaded)."
        )
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_skill(self, arg: str) -> str:
        invocation = f"/skill {arg}".strip()
        outcome = resolve_skill_command(invocation, self.ctx.skills)
        if outcome.is_error:
            self.ctx.ui.error(outcome.message)
            return SKIP
        if outcome.action == SKIP:
            self.ctx.ui.info(outcome.message)
            return SKIP

        self.ctx.ui.info(f"⚡ {outcome.message} ...")
        self.ctx.ui.refresh()
        return self._add_user_prompt(outcome.prompt or "", echo=invocation)

    def _cmd_agent(self, arg: str) -> str:
        invocation = f"/agent {arg}".strip()
        outcome = resolve_subagent_command(invocation, self.ctx.subagents)
        if outcome.is_error:
            self.ctx.ui.error(outcome.message)
            return SKIP
        if outcome.action == SKIP:
            self.ctx.ui.info(outcome.message)
            return SKIP

        self.ctx.ui.info(f"⚡ {outcome.message} ...")
        self.ctx.ui.refresh()
        return self._add_user_prompt(outcome.prompt or "", echo=invocation)

    def _cmd_reasoning(self, arg: str) -> str:
        harness = self.ctx.harness
        if not arg:
            current = harness.get_reasoning_effort()
            self.ctx.ui.info(
                f"🧠 Reasoning / Thinking Effort: {current.upper() if current else 'OFF (Disabled)'}"
            )
            self.ctx.ui.status(REASONING_USAGE)
            return SKIP

        try:
            effort = harness.set_reasoning_effort(arg)
        except ValueError as exc:
            self.ctx.ui.error(str(exc))
            return SKIP

        if effort:
            self.ctx.ui.success(
                f"🧠 Reasoning effort switched to: {effort.upper()} for subsequent turns."
            )
        else:
            self.ctx.ui.success("🧠 Reasoning effort disabled (off) for subsequent turns.")
        state = getattr(self.ctx.ui, "state", None)
        if state is not None:
            state.reasoning = effort.upper() if effort else ""
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_cache(self, arg: str) -> str:
        harness = self.ctx.harness
        if not arg:
            self._show_cache()
            return SKIP

        try:
            ttl = harness.set_cache_ttl(arg)
        except ValueError as exc:
            self.ctx.ui.error(str(exc))
            return SKIP

        if ttl:
            description = CACHE_TTL_DESCRIPTIONS.get(ttl, ttl)
            self.ctx.ui.success(
                f"⚡ Prompt caching switched to: {ttl.upper()} ({description}) "
                "for subsequent turns."
            )
        else:
            self.ctx.ui.success("⚡ Prompt caching disabled for subsequent turns.")
        state = getattr(self.ctx.ui, "state", None)
        if state is not None:
            state.cache_ttl = ttl.upper() if ttl else ""
        self.ctx.ui.refresh()
        return SKIP

    def _show_cache(self) -> None:
        stats = self.ctx.harness.get_cache_stats()
        ttl = stats.get("cache_ttl")
        label = (
            f"{ttl.upper()} ({CACHE_TTL_DESCRIPTIONS.get(ttl, '')})" if ttl else "DISABLED (off)"
        )
        self.ctx.ui.info(f"⚡ Prompt Caching: {label}")
        if hits := render_cache_hits(stats):
            self.ctx.ui.status(hits)
        self.ctx.ui.status(CACHE_USAGE)

    def _sync_runner_model(self) -> None:
        """Keeps an attached ``TuiTurnRunner.model`` pointing at ``harness.model`` after rebuilds."""
        runner = getattr(self.ctx, "runner", None)
        if runner is not None:
            runner.model = self.ctx.harness.model

    def _refresh_tui_providers(self) -> None:
        state = getattr(self.ctx.ui, "state", None)
        if state is None:
            return
        setter = getattr(state, "set_available_providers", None)
        if callable(setter):
            setter(self.ctx.harness.get_auth_statuses())
        model_setter = getattr(state, "set_available_models", None)
        if callable(model_setter):
            model_setter(self.ctx.harness.get_available_models())

    def _prompt_api_key(
        self, canonical: str, *, prompt: str | None = None
    ) -> tuple[bool, str | None]:
        """Obtains an API key from UI secret prompt or getpass.

        Returns ``(handled, api_key)`` where ``handled=False`` means no
        interactive prompt mechanism was available.
        """
        prompt_text = prompt or f"API key for {canonical} (Enter to save, Esc to cancel): "
        prompt_fn = getattr(self.ctx.ui, "prompt_secret", None)
        supports_prompt = getattr(self.ctx.ui, "supports_secret_prompt", True)
        if callable(prompt_fn) and supports_prompt:
            secret = prompt_fn(prompt_text)
            return True, secret
        if sys.stdin.isatty():
            try:
                return True, getpass.getpass(prompt or f"API key for {canonical}: ")
            except (EOFError, KeyboardInterrupt):
                return True, None
        return False, None

    def _cmd_login(self, arg: str) -> str:
        harness = self.ctx.harness
        if not arg:
            self.ctx.ui.info("🔑 Provider Credentials:")
            for line in render_provider_auth_lines(harness.get_auth_statuses()):
                self.ctx.ui.status(line)
            self.ctx.ui.status(
                "Tip: Type /login <provider|number> to configure a provider key in auth.json."
            )
            self.ctx.ui.refresh()
            return SKIP

        from core.providers import PROVIDER_ALIASES, resolve_auth_flow

        clean_arg = arg.strip()
        lowered_arg = clean_arg.lower()
        matched_alias = next(
            (
                alias
                for alias in sorted(PROVIDER_ALIASES, key=len, reverse=True)
                if lowered_arg == alias
                or lowered_arg.startswith(f"{alias} ")
                or lowered_arg.startswith(f"{alias}\t")
            ),
            None,
        )
        if matched_alias is not None:
            provider_spec = clean_arg[: len(matched_alias)]
            rest = clean_arg[len(matched_alias) :].strip()
            inline_key = rest or None
        else:
            parts = clean_arg.split(None, 1)
            provider_spec = parts[0]
            inline_key = parts[1].strip() if len(parts) > 1 else None

        ok, canonical, error = harness.resolve_auth_provider(provider_spec)
        if not ok:
            self.ctx.ui.error(error)
            self.ctx.ui.refresh()
            return SKIP

        auth_flows = getattr(harness, "auth_flows", None)
        if inline_key is not None:
            api_key: str | None = inline_key
        elif (
            isinstance(auth_flows, (list, tuple))
            and resolve_auth_flow(canonical, auth_flows) is not None
        ):

            def _prompt_secret(prompt_text: str) -> str:
                handled_p, val = self._prompt_api_key(canonical, prompt=prompt_text)
                if not handled_p:
                    raise RuntimeError(prompt_text)
                if val is None:
                    raise KeyboardInterrupt
                return val

            def _prompt_plain(prompt_text: str) -> str:
                ui_prompt = getattr(self.ctx.ui, "prompt_text", None) or getattr(
                    self.ctx.ui, "prompt_secret", None
                )
                if callable(ui_prompt) and getattr(self.ctx.ui, "supports_secret_prompt", True):
                    val = ui_prompt(prompt_text)
                    if val is None:
                        raise KeyboardInterrupt
                    return val
                if sys.stdin.isatty():
                    return input(prompt_text)
                raise RuntimeError(prompt_text)

            saved, message = harness.login_provider_flow(
                canonical,
                prompt_fn=_prompt_plain,
                secret_fn=_prompt_secret,
            )
            if saved:
                self.ctx.ui.success(message)
                self._sync_runner_model()
                self._refresh_tui_providers()
            else:
                self.ctx.ui.error(message)
            self.ctx.ui.refresh()
            return SKIP
        else:
            handled, api_key = self._prompt_api_key(canonical)
            if not handled:
                self.ctx.ui.error(
                    "Cannot prompt for API key in non-interactive mode. "
                    "Use /login <provider> <key> or 'microharness auth login <provider>'."
                )
                self.ctx.ui.refresh()
                return SKIP
            if api_key is None:
                self.ctx.ui.info("Login cancelled.")
                self.ctx.ui.refresh()
                return SKIP

        if not api_key.strip():
            self.ctx.ui.error("Aborted: API key cannot be empty.")
            self.ctx.ui.refresh()
            return SKIP

        saved, message = harness.login_provider(canonical, api_key)
        if saved:
            self.ctx.ui.success(message)
            self._sync_runner_model()
            self._refresh_tui_providers()
        else:
            self.ctx.ui.error(message)
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_logout(self, arg: str) -> str:
        harness = self.ctx.harness
        if not arg:
            stored = [s for s in harness.get_auth_statuses() if s.get("has_auth_json")]
            if not stored:
                self.ctx.ui.info("ℹ️ No credentials currently stored in auth.json.")
            else:
                self.ctx.ui.info("🔑 Stored Credentials (auth.json):")
                for index, entry in enumerate(stored, start=1):
                    masked = entry.get("auth_json_masked") or "****"
                    self.ctx.ui.status(f"  {index}. {entry['provider']:<18} ({masked})")
                self.ctx.ui.status(
                    "Tip: Type /logout <provider|number> to remove stored credentials."
                )
            self.ctx.ui.refresh()
            return SKIP

        ok, message = harness.logout_provider(arg)
        if ok:
            self.ctx.ui.success(message)
            self._sync_runner_model()
            self._refresh_tui_providers()
        else:
            self.ctx.ui.error(message)
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_mcp(self, arg: str) -> str:
        harness = self.ctx.harness
        info_getter = getattr(harness, "get_mcp_info", None)
        raw_info = info_getter() if callable(info_getter) else None
        info: dict[str, Any] = (
            dict(raw_info)
            if isinstance(raw_info, Mapping)
            else {"enabled": False, "mode": "progressive", "servers": []}
        )
        raw_servers = info.get("servers")
        servers: list[dict[str, Any]] = (
            [dict(s) for s in raw_servers if isinstance(s, Mapping)]
            if isinstance(raw_servers, (list, tuple))
            else []
        )

        state = getattr(self.ctx.ui, "state", None)
        setter = getattr(state, "set_available_mcp_servers", None) if state is not None else None
        if callable(setter):
            setter(servers)

        clean = arg.strip()
        if not clean:
            lines = render_mcp_lines(info)
            self.ctx.ui.info(lines[0])
            for line in lines[1:]:
                self.ctx.ui.status(line)
            if servers:
                self.ctx.ui.status("Tip: Type /mcp <server|number> to inspect tools and details.")
            self.ctx.ui.refresh()
            return SKIP

        selected: dict[str, Any] | None = None
        if clean.isdigit():
            idx = int(clean) - 1
            if 0 <= idx < len(servers):
                selected = servers[idx]
        if selected is None:
            lowered = clean.lower()
            selected = next(
                (s for s in servers if str(s.get("name") or "").lower() == lowered),
                None,
            )

        if selected is None:
            available = ", ".join(str(s.get("name") or "") for s in servers) or "none"
            self.ctx.ui.error(f"Unknown MCP server '{clean}'. Available: {available}.")
            self.ctx.ui.refresh()
            return SKIP

        detail_lines = render_mcp_server_detail(selected)
        self.ctx.ui.info(detail_lines[0])
        for line in detail_lines[1:]:
            self.ctx.ui.status(line)
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_copy(self, arg: str) -> str:
        payload, label_or_err = extract_copy_payload(self.ctx.memory, arg)
        if payload is None:
            self.ctx.ui.error(label_or_err)
            self.ctx.ui.refresh()
            return SKIP

        ui_copy = getattr(self.ctx.ui, "copy_text", None)
        copied = bool(ui_copy(payload)) if callable(ui_copy) else write_clipboard_text(payload)
        if not copied:
            self.ctx.ui.error(
                "Could not write to clipboard (no supported clipboard tool found: "
                "pbcopy, wl-copy, xclip, xsel, or clip)."
            )
            self.ctx.ui.refresh()
            return SKIP

        self.ctx.ui.success(f"📋 Copied {label_or_err} to clipboard ({len(payload):,} chars).")
        self.ctx.ui.refresh()
        return SKIP

    def _cmd_mouse(self, arg: str) -> str:
        tui = getattr(self.ctx.runner, "tui", None)
        ui_toggler = (
            getattr(self.ctx.ui, "set_mouse_enabled", None)
            if getattr(self.ctx.ui, "supports_mouse_toggle", False)
            else None
        )
        tui_toggler = getattr(tui, "set_mouse_enabled", None) if tui is not None else None
        if not callable(ui_toggler) and not callable(tui_toggler):
            self.ctx.ui.info("ℹ️ /mouse is only available inside the full-screen TUI.")
            self.ctx.ui.refresh()
            return SKIP

        clean = arg.strip().lower()
        if clean not in ("", "on", "off", "toggle"):
            self.ctx.ui.error("Usage: /mouse [on|off]")
            self.ctx.ui.refresh()
            return SKIP

        def _call_toggle(target: bool | None) -> bool:
            if callable(ui_toggler):
                return bool(ui_toggler(target))
            assert tui_toggler is not None
            if target is None:
                return bool(getattr(tui, "mouse_enabled", True))
            return bool(tui_toggler(target))

        if clean == "":
            current = _call_toggle(None)
            state_str = (
                "ON (wheel scroll & drag-to-copy)" if current else "OFF (native terminal selection)"
            )
            self.ctx.ui.info(f"🖱️  TUI mouse capture: {state_str}")
            self.ctx.ui.status("  • Usage: /mouse on | /mouse off")
            self.ctx.ui.refresh()
            return SKIP

        target_enabled = not _call_toggle(None) if clean == "toggle" else (clean == "on")
        effective = _call_toggle(target_enabled)
        if effective:
            self.ctx.ui.success(
                "🖱️  TUI mouse capture enabled (wheel scroll & drag-to-select copy active)."
            )
        else:
            self.ctx.ui.success(
                "🖱️  TUI mouse capture disabled (native terminal click-and-drag selection active)."
            )
        self.ctx.ui.refresh()
        return SKIP
