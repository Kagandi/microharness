"""Headless state manager, layout model, and autocomplete catalog for the TUI.

Kept free of curses imports so state transitions, scrollback, menus, and
line wrapping can be tested without a terminal session.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.defaults import load_defaults
from core.interactive import (
    command_catalog,
    format_mcp_server_desc,
    format_model_desc,
    format_session_desc,
)
from core.subagents import format_subagent_desc
from core.tui.markdown import (
    TUILine,
    clip_display,
    parse_markdown_to_tui_lines,
    sanitize_tui_text,
    wrap_display_line_with_seps,
)
from core.types import ContentPart, is_image_file_path

_DEFAULTS = load_defaults()
DEFAULT_COPY_NOTICE_SECONDS: float = float(_DEFAULTS["tui_copy_notice_seconds"])

# Commands that open a value menu instead of the command catalog: their
# spellings, the menu title, and the hint shown before a value is typed.
SUBCOMMAND_MENUS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "skill": (("/skill", "/skills"), " Available Skills ", "Load or inspect a custom skill prompt"),
    "agent": (
        ("/agent", "/agents", "/subagent", "/subagents"),
        " Available Subagents ",
        "Inspect a subagent or run /agent <name> <task>",
    ),
    "model": (
        ("/model", "/models"),
        " Available Models ",
        "Switch active model or show models from config",
    ),
    "resume": (
        ("/resume", "/resumes"),
        " Previous Sessions ",
        "Show previous sessions or resume with /resume <id>",
    ),
    "reasoning": (
        ("/reasoning",),
        " Reasoning / Thinking Effort ",
        "Switch reasoning effort level",
    ),
    "login": (
        ("/login",),
        " Provider Login ",
        "Store or update an API key for a provider",
    ),
    "logout": (
        ("/logout",),
        " Provider Logout ",
        "Remove stored credentials for a provider",
    ),
    "mode": (
        ("/permissions", "/permission", "/mode"),
        " Permission Mode ",
        "Switch host execution permission mode (auto, ask, read-only)",
    ),
    "mcp": (
        ("/mcp",),
        " MCP Servers ",
        "Show configured MCP servers and their status",
    ),
    "copy": (
        ("/copy",),
        " Copy to Clipboard ",
        "Copy last assistant response, code block, or transcript",
    ),
    "mouse": (
        ("/mouse",),
        " Mouse Capture ",
        "Toggle TUI mouse capture (off enables native terminal selection)",
    ),
}

# (min, max) width of the command column per value menu. A fixed pair means a
# fixed width; otherwise the column shrinks with the terminal. File menus use
# their own bounds because their values are paths.
MENU_COLUMN_BOUNDS: dict[str, tuple[int, int]] = {
    "skill": (22, 22),
    "agent": (22, 28),
    "model": (20, 36),
    "resume": (26, 38),
    "reasoning": (12, 16),
    "login": (18, 28),
    "logout": (18, 28),
    "mode": (14, 20),
    "mcp": (18, 30),
    "copy": (10, 14),
    "mouse": (10, 14),
}
FILE_MENU_COLUMN_BOUNDS = (24, 42)

# Braille spinner frames and the seconds each frame is shown.
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
SPINNER_INTERVAL: float = 0.1

_REASONING_LEVELS: tuple[tuple[str, str], ...] = (
    ("off", "Disable model reasoning/thinking"),
    ("low", "Low reasoning effort"),
    ("medium", "Medium reasoning effort"),
    ("high", "High reasoning effort"),
    ("xhigh", "Extra high reasoning effort"),
    ("max", "Maximum reasoning effort"),
)

_PERMISSION_MODES: tuple[tuple[str, str], ...] = (
    ("auto", "Run tools without prompting (default)"),
    ("ask", "Confirm file writes/edits and bash commands"),
    ("read-only", "Allow reads only; block writes and mutating bash"),
)

_COPY_MODES: tuple[tuple[str, str], ...] = (
    ("last", "Copy the last assistant response (default)"),
    ("code", "Copy the last fenced code block from assistant output"),
    ("all", "Copy the full conversation transcript"),
)

_MOUSE_MODES: tuple[tuple[str, str], ...] = (
    ("on", "Enable TUI wheel scrolling and drag-to-select copy"),
    ("off", "Disable TUI mouse capture for native terminal selection"),
)


@dataclass(frozen=True)
class ScreenLayout:
    """Row positions for one frame, derived from the terminal height and input size."""

    input_lines: int
    input_box_height: int
    input_start_row: int
    telemetry_row: int
    path_row: int
    separator_row: int


def menu_column_width(kind: str | None, box_w: int, is_file_menu: bool) -> int:
    """Width of the command column for the menu being drawn."""
    if is_file_menu:
        low, high = FILE_MENU_COLUMN_BOUNDS
        return max(low, min(high, box_w - 12))
    if kind is None:
        return 12
    low, high = MENU_COLUMN_BOUNDS[kind]
    return low if low == high else max(low, min(high, box_w - 20))


def active_subcommand(buf: str) -> tuple[str, str | None] | None:
    """Returns ``(kind, sub)`` when the input has opened a value menu.

    ``sub`` is the text typed after the command word; ``None`` means the command
    word itself was just typed, which is when the menu still shows its hint. The
    outer ``None`` means no value menu is open at all.
    """
    command, space, sub = buf.partition(" ")
    for kind, (spellings, _title, _hint) in SUBCOMMAND_MENUS.items():
        if command in spellings:
            return kind, sub.lstrip() if space else None
    return None


def _is_subcommand_root(command: str) -> bool:
    """True when ``command`` is the bare name of a command with a value menu."""
    return any(command in spellings for spellings, _t, _h in SUBCOMMAND_MENUS.values())


def compact_path(path_str: str) -> str:
    """Compacts an absolute path with ~ if within the user's home directory."""
    if not path_str:
        return ""
    try:
        home = str(Path.home())
        p_str = str(path_str)
        if p_str == home or p_str == str(Path.home().resolve()):
            return "~"
        if p_str.startswith(home + "/"):
            return "~" + p_str[len(home) :]
        resolved_home = str(Path.home().resolve())
        if p_str.startswith(resolved_home + "/"):
            return "~" + p_str[len(resolved_home) :]
        return p_str
    except (OSError, ValueError):
        return path_str


def get_git_branch(workspace: Path | str) -> str:
    """Detects active git branch name from .git/HEAD using stdlib only."""
    try:
        ws_path = Path(workspace)
        git_dir = ws_path / ".git"
        if git_dir.is_file():
            text = git_dir.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                target = text[7:].strip()
                git_dir = (
                    (ws_path / target).resolve() if not Path(target).is_absolute() else Path(target)
                )
        if not git_dir.is_dir():
            return ""
        head_file = git_dir / "HEAD"
        if head_file.is_file():
            content = head_file.read_text(encoding="utf-8").strip()
            if content.startswith("ref: refs/heads/"):
                return content[len("ref: refs/heads/") :]
            return content[:7]
    except OSError:
        pass
    return ""


class TUIState:
    """Headless state manager for TUI transcript, scrolling, and token metrics.

    Separating state from curses rendering allows comprehensive unit testing
    without requiring an interactive terminal session during pytest.
    """

    def __init__(self, title: str = "microharness"):
        self._lock = threading.RLock()
        self.title = title
        self.lines: list[TUILine] = []
        self.scroll_offset: int = 0
        self.input_buffer: str = ""
        self.cursor_pos: int = 0
        self._goal_column: int | None = None
        self.status_tokens: int = 0
        self.max_tokens: int = 0
        self.usage_pct: float = 0.0
        self.cache_hit_pct: float = 0.0
        self.messages_count: int = 0
        self.model_name: str = ""
        self.provider_name: str = ""
        self.cache_ttl: str = ""
        self.reasoning: str = ""
        self.permission_mode: str = ""
        self.cwd: str = ""
        self.git_branch: str = ""
        self.command_catalog: list[tuple[str, str]] = command_catalog()
        self.custom_commands: dict[str, Any] = {}
        self.skills: dict[str, Any] = {}
        self.subagents: dict[str, Any] = {}
        self.available_models: list[dict[str, Any]] = []
        self.available_sessions: list[dict[str, Any]] = []
        self.available_providers: list[dict[str, Any]] = []
        self.available_mcp_servers: list[dict[str, Any]] = []
        self.workspace_files: list[str] = []
        self.pending_images: list[tuple[ContentPart, str]] = []
        self.selected_command_idx: int = 0
        self.turn_active: bool = False
        self.spinner_frame: int = 0
        self.spinner_elapsed: float = 0.0
        self._stream_active: bool = False
        self._stream_reasoning: str = ""
        self._stream_text: str = ""
        self._stream_tool_calls: dict[int, tuple[str, int]] = {}
        self.layout_version: int = 0
        self.status_notice: str = ""
        self._status_notice_until: float = 0.0

    def advance_spinner(self, elapsed: float) -> None:
        """Advances the spinner frame once per whole elapsed interval."""
        self.spinner_elapsed += elapsed
        while self.spinner_elapsed >= SPINNER_INTERVAL:
            self.spinner_elapsed -= SPINNER_INTERVAL
            self.spinner_frame = (self.spinner_frame + 1) % len(SPINNER_FRAMES)

    def spinner_char(self) -> str:
        """The glyph of the current spinner frame."""
        return SPINNER_FRAMES[self.spinner_frame % len(SPINNER_FRAMES)]

    def set_available_models(self, models: list[dict[str, Any]]) -> None:
        """Loads available models for /model autocomplete."""
        self.available_models = list(models)

    def set_available_sessions(self, sessions: list[dict[str, Any]]) -> None:
        """Loads available previous sessions for /resume autocomplete."""
        self.available_sessions = list(sessions)

    def set_available_providers(self, providers: list[dict[str, Any]]) -> None:
        """Loads available providers and auth statuses for /login and /logout autocomplete."""
        self.available_providers = list(providers)

    def set_available_mcp_servers(self, servers: list[dict[str, Any]]) -> None:
        """Loads configured MCP servers and their statuses for /mcp autocomplete."""
        self.available_mcp_servers = [dict(s) for s in servers]

    def set_status_notice(
        self, text: str, *, duration: float = DEFAULT_COPY_NOTICE_SECONDS
    ) -> None:
        """Sets a transient notice rendered in the telemetry bar for ``duration`` seconds."""
        with self._lock:
            self.status_notice = sanitize_tui_text(text)
            self._status_notice_until = time.monotonic() + max(0.0, duration)

    def active_status_notice(self) -> str:
        """Returns the current status notice if it has not expired, else ``""``."""
        with self._lock:
            if not self.status_notice:
                return ""
            if time.monotonic() > self._status_notice_until:
                self.status_notice = ""
                self._status_notice_until = 0.0
                return ""
            return self.status_notice

    def has_expired_status_notice(self) -> bool:
        """True when a transient status notice has elapsed and needs one redraw to clear."""
        with self._lock:
            return bool(self.status_notice) and time.monotonic() > self._status_notice_until

    def set_workspace_files(self, files: list[str]) -> None:
        """Loads workspace relative file paths for @ file tagging and autocomplete."""
        self.workspace_files = list(files)

    def add_pending_image(self, image_part: ContentPart, label: str = "image") -> None:
        """Queues a validated image part to attach to the next submitted user message."""
        with self._lock:
            self.pending_images.append((image_part, label))

    def clear_pending_images(self) -> int:
        """Clears queued images and returns how many were removed."""
        with self._lock:
            count = len(self.pending_images)
            self.pending_images.clear()
            return count

    def _rebuild_command_catalog(self) -> None:
        """Rebuilds the catalog with built-in commands, custom commands, and direct skills."""
        catalog = command_catalog()
        for cmd_name, cmd_info in sorted(self.custom_commands.items()):
            scope = getattr(cmd_info, "scope", "")
            desc = f"Custom command [{scope}]" if scope else f"Custom command: /{cmd_name}"
            catalog.append((f"/{cmd_name}", desc))

        existing_cmds = {cmd.lower() for cmd, _ in catalog}
        for s_name, s_info in sorted(self.skills.items()):
            slash_skill = f"/{s_name}"
            if slash_skill.lower() not in existing_cmds:
                summary = getattr(s_info, "summary", s_name)
                scope = getattr(s_info, "scope", "project")
                catalog.append((slash_skill, f"Skill [{scope}] {summary}"))
                existing_cmds.add(slash_skill.lower())

        self.command_catalog = catalog

    def set_custom_commands(self, custom_commands: dict[str, Any]) -> None:
        """Loads custom workspace commands into the auto-completion catalog."""
        self.custom_commands = dict(custom_commands)
        self._rebuild_command_catalog()

    def set_skills(self, skills: dict[str, Any]) -> None:
        """Loads discovered skills into the auto-completion catalog."""
        self.skills = dict(skills)
        self._rebuild_command_catalog()

    def set_subagents(self, subagents: dict[str, Any]) -> None:
        """Loads discovered subagents for /agent autocomplete."""
        self.subagents = dict(subagents)

    def get_current_file_tag_query(self) -> tuple[int, str] | None:
        """Detects if cursor is currently inside or right after an @file tag token.

        Returns (tag_start_idx, query) where tag_start_idx is the index of '@'.
        Returns None if not currently typing an @ tag.
        """
        pos = (
            min(self.cursor_pos, len(self.input_buffer))
            if self.cursor_pos >= 0
            else len(self.input_buffer)
        )
        sub = self.input_buffer[:pos]
        m = re.search(r"(?:^|\s)@([^\s]*)$", sub)
        if not m:
            return None
        full_match = m.group(0)
        at_offset = full_match.find("@")
        at_idx = m.start() + at_offset
        query = m.group(1)
        return (at_idx, query)

    def get_matching_file_tags(self) -> list[tuple[str, str]]:
        """Filters workspace files matching current @file tag query."""
        tag_info = self.get_current_file_tag_query()
        if tag_info is None:
            return []
        _, query = tag_info
        q = query.lower()

        prefix_matches: list[str] = []
        substring_matches: list[str] = []
        for f in self.workspace_files:
            f_low = f.lower()
            fname = os.path.basename(f).lower()
            if not q:
                prefix_matches.append(f)
            elif f_low.startswith(q) or fname.startswith(q):
                prefix_matches.append(f)
            elif q in f_low:
                substring_matches.append(f)

        ranked = prefix_matches + substring_matches
        return [(f"@{f}", "[image]" if is_image_file_path(f) else "[file]") for f in ranked[:30]]

    def complete_selected_file_tag(self) -> str | None:
        """Completes the currently selected @file tag into input_buffer with a trailing space."""
        tag_info = self.get_current_file_tag_query()
        if tag_info is None:
            return None
        matches = self.get_matching_file_tags()
        if not matches:
            return None
        idx = max(0, min(self.selected_command_idx, len(matches) - 1))
        chosen_tag, _ = matches[idx]
        at_idx, query = tag_info
        before = self.input_buffer[:at_idx]
        after = self.input_buffer[at_idx + 1 + len(query) :]
        self.input_buffer = f"{before}{chosen_tag} {after}"
        self.cursor_pos = len(before) + len(chosen_tag) + 1
        self.selected_command_idx = 0
        self._reset_goal_column()
        return chosen_tag

    def get_matching_commands(self) -> list[tuple[str, str]]:
        """Filters command catalog matching current slash-command prefix in input buffer."""
        buf = self.input_buffer.lstrip().lower()
        if not buf.startswith("/"):
            return []

        # An argument-taking command lists its own values instead of the catalog.
        subcommand = active_subcommand(buf)
        if subcommand is None:
            if " " in buf:
                return []
            return [
                (cmd, desc) for cmd, desc in self.command_catalog if cmd.lower().startswith(buf)
            ]

        kind, sub = subcommand
        _spellings, _title, hint = SUBCOMMAND_MENUS[kind]
        prefix = buf.split(" ", 1)[0]
        rows: list[tuple[str, str]] = []
        if sub is None:
            rows.append((prefix, hint))
        rows += [(f"{prefix} {name}", desc) for name, desc in self._subcommand_values(kind, sub)]
        return rows

    def _subcommand_values(self, kind: str, sub: str | None) -> list[tuple[str, str]]:
        """The ``(name, description)`` values a value menu can offer."""
        q = sub.lower() if sub else None
        if kind == "reasoning":
            return [(v, d) for v, d in _REASONING_LEVELS if not q or v.lower().startswith(q)]
        if kind == "mode":
            return [(v, d) for v, d in _PERMISSION_MODES if not q or v.lower().startswith(q)]
        if kind == "copy":
            return [(v, d) for v, d in _COPY_MODES if not q or v.lower().startswith(q)]
        if kind == "mouse":
            return [(v, d) for v, d in _MOUSE_MODES if not q or v.lower().startswith(q)]
        if kind == "mcp":
            return [
                (str(s.get("name", "")), format_mcp_server_desc(s))
                for s in self.available_mcp_servers
                if s.get("name") and (not q or str(s.get("name", "")).lower().startswith(q))
            ]
        if kind == "skill":
            return [
                (name, f"[{getattr(info, 'scope', 'project')}] {getattr(info, 'summary', name)}")
                for name, info in sorted(self.skills.items())
                if not q or name.lower().startswith(q)
            ]
        if kind == "agent":
            return [
                (name, format_subagent_desc(info))
                for name, info in sorted(self.subagents.items())
                if not q or name.lower().startswith(q)
            ]
        if kind == "model":
            return [
                (model.get("name", ""), format_model_desc(model))
                for model in self.available_models
                if not q
                or model.get("name", "").lower().startswith(q)
                or (model.get("model") or "").lower().startswith(q)
            ]
        if kind == "login":
            return [
                (p.get("provider", ""), f"[{p.get('effective_source', 'not configured')}]")
                for p in self.available_providers
                if not q or p.get("provider", "").lower().startswith(q)
            ]
        if kind == "logout":
            return [
                (
                    p.get("provider", ""),
                    f"[auth.json: {p.get('auth_json_masked') or '****'}]",
                )
                for p in self.available_providers
                if p.get("has_auth_json") and (not q or p.get("provider", "").lower().startswith(q))
            ]
        return [
            (session.get("run_id", ""), format_session_desc(session, preview_limit=35))
            for session in self.available_sessions
            if not q or session.get("run_id", "").lower().startswith(q)
        ]

    def select_next_command(self) -> None:
        file_matches = self.get_matching_file_tags()
        if file_matches:
            self.selected_command_idx = (self.selected_command_idx + 1) % len(file_matches)
            return
        matches = self.get_matching_commands()
        if matches:
            self.selected_command_idx = (self.selected_command_idx + 1) % len(matches)

    def select_prev_command(self) -> None:
        file_matches = self.get_matching_file_tags()
        if file_matches:
            self.selected_command_idx = (self.selected_command_idx - 1) % len(file_matches)
            return
        matches = self.get_matching_commands()
        if matches:
            self.selected_command_idx = (self.selected_command_idx - 1) % len(matches)

    def complete_selected_command(self) -> str | None:
        matches = self.get_matching_commands()
        if not matches:
            return None
        idx = max(0, min(self.selected_command_idx, len(matches) - 1))
        chosen_cmd, _ = matches[idx]
        self.input_buffer = chosen_cmd
        self.cursor_pos = len(self.input_buffer)
        self.selected_command_idx = 0
        self._reset_goal_column()
        return chosen_cmd

    def add_user(self, text: str) -> None:
        with self._lock:
            if self.lines and self.lines[-1].text != "":
                self.lines.append(TUILine(text="", tag="dim"))
            lines = text.splitlines() or [""]
            for i, line in enumerate(lines):
                prefix = "> " if i == 0 else "  "
                self.lines.append(TUILine(text=f"{prefix}{line}", tag="user"))
            self.scroll_offset = 0

    def add_thought(self, text: str) -> None:
        with self._lock:
            raw_lines = text.splitlines() or [""]
            for i, line in enumerate(raw_lines):
                clean = sanitize_tui_text(line)
                prefix = "Thinking: " if i == 0 else "  "
                self.lines.append(TUILine(text=f"{prefix}{clean}", tag="thought"))
            self.scroll_offset = 0

    def add_action(self, text: str) -> None:
        with self._lock:
            raw_lines = text.splitlines() or [""]
            for line in raw_lines:
                self.lines.append(TUILine(text=sanitize_tui_text(line), tag="action"))
            self.scroll_offset = 0

    def add_error(self, text: str) -> None:
        with self._lock:
            raw_lines = text.splitlines() or [""]
            for i, line in enumerate(raw_lines):
                clean = sanitize_tui_text(line)
                prefix = "error: " if i == 0 else "  "
                self.lines.append(TUILine(text=f"{prefix}{clean}", tag="error"))
            self.scroll_offset = 0

    def add_agent(self, text: str, max_width: int = 80) -> None:
        with self._lock:
            self.lines.append(TUILine(text="", tag="dim"))
            parsed = parse_markdown_to_tui_lines(text, max_width=max_width)
            self.lines.extend(parsed)
            self.lines.append(TUILine(text="", tag="dim"))
            self.scroll_offset = 0

    def add_system(self, text: str) -> None:
        with self._lock:
            for line in text.splitlines():
                self.lines.append(TUILine(text=line, tag="system"))
            self.scroll_offset = 0

    def begin_stream(self) -> None:
        """Clears ephemeral stream buffers and marks live streaming active."""
        with self._lock:
            self._stream_active = True
            self._stream_reasoning = ""
            self._stream_text = ""
            self._stream_tool_calls = {}
            self.scroll_offset = 0

    def append_stream_reasoning(self, delta: str) -> None:
        """Appends an incremental reasoning delta to the live stream preview."""
        if not delta:
            return
        with self._lock:
            self._stream_active = True
            self._stream_reasoning += delta

    def append_stream_text(self, delta: str) -> None:
        """Appends an incremental assistant text delta to the live stream preview."""
        if not delta:
            return
        with self._lock:
            self._stream_active = True
            self._stream_text += delta

    def update_stream_tool(self, index: int, name: str | None, args_delta_len: int = 0) -> None:
        """Tracks live progress of a streaming tool-call argument payload."""
        with self._lock:
            self._stream_active = True
            prev_name, prev_chars = self._stream_tool_calls.get(index, ("", 0))
            resolved_name = name or prev_name or f"tool#{index + 1}"
            self._stream_tool_calls[index] = (
                resolved_name,
                prev_chars + max(0, args_delta_len),
            )

    def end_stream(self) -> None:
        """Clears ephemeral stream buffers once the final step transcript renders."""
        with self._lock:
            had_stream = bool(
                self._stream_active
                or self._stream_reasoning
                or self._stream_text
                or self._stream_tool_calls
            )
            self._stream_active = False
            self._stream_reasoning = ""
            self._stream_text = ""
            self._stream_tool_calls = {}
            if had_stream:
                self.layout_version += 1

    def _build_stream_lines_locked(self) -> list[TUILine]:
        """Builds ephemeral transcript lines for the active stream (caller holds _lock)."""
        lines: list[TUILine] = []
        if self._stream_reasoning.strip():
            non_empty = [
                sanitize_tui_text(ln).strip()
                for ln in self._stream_reasoning.splitlines()
                if sanitize_tui_text(ln).strip()
            ]
            latest = (
                non_empty[-1] if non_empty else sanitize_tui_text(self._stream_reasoning).strip()
            )
            if len(latest) > 100:
                latest = "…" + latest[-99:]
            if latest:
                lines.append(TUILine(text=f"Thinking: {latest}", tag="thought"))
        if self._stream_text:
            lines.append(TUILine(text="", tag="dim"))
            for raw_line in self._stream_text.splitlines():
                lines.append(TUILine(text=sanitize_tui_text(raw_line), tag="agent"))
            if self._stream_text.endswith("\n"):
                lines.append(TUILine(text="", tag="agent"))
        if self._stream_tool_calls:
            for _idx, (name, arg_chars) in sorted(self._stream_tool_calls.items()):
                clean_name = sanitize_tui_text(name)
                suffix = f" ({arg_chars} chars)" if arg_chars > 0 else ""
                lines.append(TUILine(text=f"Preparing {clean_name}…{suffix}", tag="thought"))
        return lines

    def get_last_assistant_text(self) -> str:
        """Extracts the most recent assistant message block from transcript lines."""
        agent_tags = {
            "agent",
            "heading",
            "table_border",
            "table_header",
            "table_row",
            "code_border",
            "code",
            "blockquote",
        }
        with self._lock:
            snapshot = list(self.lines)

        end = len(snapshot) - 1
        while end >= 0 and (snapshot[end].tag not in agent_tags or not snapshot[end].text.strip()):
            end -= 1
        if end < 0:
            return ""
        start = end
        while start > 0 and snapshot[start - 1].tag in agent_tags:
            start -= 1

        out: list[str] = []
        for item in snapshot[start : end + 1]:
            if item.tag == "code_border":
                continue
            if item.tag == "code" and item.text.startswith("│ "):
                out.append(item.text[2:])
            elif item.tag == "blockquote" and item.text.startswith("  │ "):
                out.append(f"> {item.text[4:]}")
            else:
                out.append(item.text)
        return "\n".join(out).strip()

    def update_status(
        self, stats: dict[str, Any], cache_stats: dict[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.status_tokens = int(stats.get("estimated_tokens") or 0)
            self.max_tokens = int(stats.get("max_estimated_tokens") or 0)
            self.usage_pct = float(stats.get("usage_pct") or 0.0)
            self.messages_count = int(stats.get("total_messages") or 0)
            if cache_stats:
                self.cache_hit_pct = float(cache_stats.get("cache_hit_rate_pct") or 0.0)

    def scroll_up(self, n: int = 3) -> None:
        with self._lock:
            self.scroll_offset += n

    def scroll_down(self, n: int = 3) -> None:
        with self._lock:
            self.scroll_offset = max(0, self.scroll_offset - n)

    def get_wrapped_lines_with_breaks(self, width: int) -> list[tuple[str, str, str]]:
        """Wraps transcript lines to display width, recording the join separator before each row.

        Returns ``(chunk_text, tag, join_sep)`` where ``join_sep`` is ``"\\n"`` for new
        logical lines, and ``""`` or the dropped boundary whitespace for soft-wrapped
        continuation rows. Every chunk is sanitized and guaranteed to fit within
        ``max(10, width - 3)`` display cells with no embedded newlines or control chars.
        """
        with self._lock:
            lines_snapshot = list(self.lines)
            if self._stream_active:
                lines_snapshot.extend(self._build_stream_lines_locked())
        wrapped: list[tuple[str, str, str]] = []
        eff_width = max(10, width - 3)
        raw_preserve_tags = (
            "table_border",
            "table_header",
            "table_row",
            "code_border",
            "code",
        )

        for line_item in lines_snapshot:
            if not line_item.text:
                wrapped.append(("", line_item.tag, "\n"))
                continue
            sub_lines = line_item.text.splitlines() or [""]
            for raw_sub in sub_lines:
                clean = sanitize_tui_text(raw_sub)
                if not clean:
                    wrapped.append(("", line_item.tag, "\n"))
                elif line_item.tag in raw_preserve_tags:
                    # Preserve formatted table and code lines without re-wrapping, clipped by cells.
                    wrapped.append((clip_display(clean, eff_width), line_item.tag, "\n"))
                else:
                    indent = "  " if line_item.tag == "user" and clean.startswith("> ") else ""
                    chunks = wrap_display_line_with_seps(clean, eff_width, subsequent_indent=indent)
                    for idx, (chunk, sep) in enumerate(chunks):
                        wrapped.append((chunk, line_item.tag, "\n" if idx == 0 else sep))

        return wrapped

    def get_wrapped_lines(self, width: int) -> list[tuple[str, str]]:
        """Wraps transcript lines to fit the specified column width."""
        return [(text, tag) for text, tag, _soft in self.get_wrapped_lines_with_breaks(width)]

    def get_visible_slice_with_meta(
        self, height: int, width: int
    ) -> tuple[list[tuple[str, str]], int, int]:
        """Returns ``(visible_lines, total_wrapped_lines, clamped_scroll_offset)``."""
        wrapped = self.get_wrapped_lines(width)
        total = len(wrapped)
        with self._lock:
            if total <= height:
                self.scroll_offset = 0
                return wrapped, total, 0

            max_scroll = max(0, total - height)
            actual_scroll = min(self.scroll_offset, max_scroll)
            self.scroll_offset = actual_scroll
            end_idx = total - actual_scroll
            start_idx = max(0, end_idx - height)
            return wrapped[start_idx:end_idx], total, actual_scroll

    def get_visible_slice(self, height: int, width: int) -> list[tuple[str, str]]:
        """Calculates visible lines based on height and current scroll offset."""
        visible, _total, _scroll = self.get_visible_slice_with_meta(height, width)
        return visible

    def handle_input_char(self, char_str: str) -> None:
        """Inserts character into input buffer at cursor position."""
        pos = min(self.cursor_pos, len(self.input_buffer))
        self.input_buffer = self.input_buffer[:pos] + char_str + self.input_buffer[pos:]
        self.cursor_pos = pos + len(char_str)
        self.selected_command_idx = 0
        self._reset_goal_column()

    def handle_newline(self) -> None:
        """Inserts a newline character at cursor position for multiline editing."""
        pos = min(self.cursor_pos, len(self.input_buffer))
        self.input_buffer = self.input_buffer[:pos] + "\n" + self.input_buffer[pos:]
        self.cursor_pos = pos + 1
        self.selected_command_idx = 0
        self._reset_goal_column()

    def handle_backspace(self) -> None:
        """Removes the character before cursor position from input buffer."""
        if self.input_buffer and self.cursor_pos > 0:
            pos = min(self.cursor_pos, len(self.input_buffer))
            self.input_buffer = self.input_buffer[: pos - 1] + self.input_buffer[pos:]
            self.cursor_pos = max(0, pos - 1)
        self.selected_command_idx = 0
        self._reset_goal_column()

    def _clamp_cursor(self) -> None:
        """Clamps a stale cursor position to the length of the current input buffer."""
        self.cursor_pos = max(0, min(self.cursor_pos, len(self.input_buffer)))

    def _reset_goal_column(self) -> None:
        """Forgets the column vertical moves aim at, so the next one starts from the caret."""
        self._goal_column = None

    def move_cursor_left(self) -> None:
        """Moves the cursor one character to the left, never before the start of the buffer."""
        self._clamp_cursor()
        self.cursor_pos = max(0, self.cursor_pos - 1)
        self._reset_goal_column()

    def move_cursor_right(self) -> None:
        """Moves the cursor one character to the right, never past the end of the buffer."""
        self._clamp_cursor()
        self.cursor_pos = min(len(self.input_buffer), self.cursor_pos + 1)
        self._reset_goal_column()

    def move_cursor_home(self) -> None:
        """Moves the cursor to the start of the line it is on."""
        self._clamp_cursor()
        before = self.input_buffer[: self.cursor_pos]
        self.cursor_pos = before.rfind("\n") + 1
        self._reset_goal_column()

    def move_cursor_end(self) -> None:
        """Moves the cursor to the end of the line it is on."""
        self._clamp_cursor()
        after = self.input_buffer[self.cursor_pos :]
        newline = after.find("\n")
        self.cursor_pos = len(self.input_buffer) if newline < 0 else self.cursor_pos + newline
        self._reset_goal_column()

    def move_cursor_up(self) -> None:
        """Moves the caret to the line above, aiming at the goal column."""
        self._move_cursor_vertically(-1)

    def move_cursor_down(self) -> None:
        """Moves the caret to the line below, aiming at the goal column."""
        self._move_cursor_vertically(1)

    def _move_cursor_vertically(self, delta: int) -> None:
        """Moves the caret one line up or down, keeping the column it aims at."""
        self._clamp_cursor()
        lines = self.input_buffer.split("\n")
        before = self.input_buffer[: self.cursor_pos]
        target = before.count("\n") + delta
        if target < 0 or target >= len(lines):
            return
        if self._goal_column is None:
            self._goal_column = len(before.split("\n")[-1])
        column = min(self._goal_column, len(lines[target]))
        self.cursor_pos = self._line_start(lines, target) + column

    def _line_start(self, lines: list[str], index: int) -> int:
        """Returns the offset where the given line of the input buffer starts."""
        return sum(len(line) + 1 for line in lines[:index])

    def delete_forward(self) -> None:
        """Removes the character at the cursor position from the input buffer."""
        self._clamp_cursor()
        pos = self.cursor_pos
        if pos < len(self.input_buffer):
            self.input_buffer = self.input_buffer[:pos] + self.input_buffer[pos + 1 :]
        self.selected_command_idx = 0
        self._reset_goal_column()

    def truncate_input(self, length: int) -> None:
        """Cuts the input buffer to the given length and places the caret at its end."""
        self.input_buffer = self.input_buffer[:length]
        self.cursor_pos = min(length, len(self.input_buffer))
        self.selected_command_idx = 0
        self._reset_goal_column()

    def clear_input(self) -> str:
        """Clears and returns the current input buffer."""
        val = self.input_buffer.strip()
        self.input_buffer = ""
        self.cursor_pos = 0
        self.selected_command_idx = 0
        self._reset_goal_column()
        return val
