"""System prompt templates and prompt assembly.

The system prompt is assembled from independent, individually optional pieces:
the base prompt, the tool catalogue, project steering (``AGENTS.md``), and the
skills index. Assembly order is what defines precedence, so it lives in one
place rather than at each call site.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from core.commands import Command
    from core.presets import AgentPreset
    from core.protocols import ToolProvider
    from core.skills import Skill
    from core.subagents import Subagent
    from core.tools import ToolRegistry

_T = TypeVar("_T")

DEFAULT_SYSTEM_PROMPT = """You are an autonomous software engineering assistant.

Guidelines:
- First inspect the directory and existing tests or code to understand the issue.
- Formulate a hypothesis and test it.
- Edit the necessary files to implement the fix.
- Keep changes clean and remove any temporary files before finishing.
- Run tests to verify your fix completely passes.
- When continuing work, call your next tool directly — never send a standalone status message like 'Checking X:' without calling a tool.
- Once the task is fully satisfied and verified, provide a final response summarizing your solution without calling any more tools.
"""

DEFAULT_FINISH_TOOL_BULLET = (
    "- Once the task is fully satisfied and verified, provide a final response summarizing "
    "your solution without calling any more tools."
)
FINISH_TOOL_BULLET = (
    "- Once the task is fully satisfied and verified, call the `finish` tool with a concise "
    "summary of your solution and verification results. Do not stop with a plain text status "
    "message while work remains."
)
FINISH_TOOL_INSTRUCTION = (
    "Completion:\n"
    "When the task is completely finished and verified, call the `finish` tool with your final "
    "summary instead of ending with a plain text message."
)

TOOL_CATALOGUE_ANCHOR = "You have access to tools to interact with the environment:"

GLOBAL_INSTRUCTIONS_HEADER = "--- Global User Instructions (~/.microharness/AGENTS.md) ---"
PROJECT_INSTRUCTIONS_HEADER = "--- Project Instructions ({name}) ---"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_agents_instructions(
    workspace: Path,
    global_dir: Path | None = None,
    *,
    include_workspace: bool = True,
) -> str:
    """Loads global and project-level steering guidelines in cascading order.

    Global rules come first; the project file (``.microharness/AGENTS.md`` or
    ``./AGENTS.md``) specializes them and therefore comes last.
    """
    sections: list[str] = []

    if global_dir:
        global_file = global_dir / "AGENTS.md"
        if global_file.is_file() and (content := _read(global_file)):
            sections.append(f"{GLOBAL_INSTRUCTIONS_HEADER}\n{content}\n" + "-" * 58)

    if include_workspace:
        for candidate in (workspace / ".microharness" / "AGENTS.md", workspace / "AGENTS.md"):
            if candidate.is_file() and (content := _read(candidate)):
                header = PROJECT_INSTRUCTIONS_HEADER.format(name=candidate.name)
                sections.append(f"{header}\n{content}\n" + "-" * 38)
                break

    return ("\n\n" + "\n\n".join(sections)) if sections else ""


def build_system_prompt(
    base_prompt: str,
    *,
    tool_docs: str = "",
    workspace: Path | None = None,
    sandboxed: bool = True,
    agents_instructions: str = "",
    skills_index: str = "",
    subagents_index: str = "",
    provider_summaries: Sequence[str] = (),
    require_finish_tool: bool = False,
) -> str:
    """Assembles the full system prompt from its optional sections.

    Args:
        sandboxed: When False, adds guidance for working inside a real project
            directory (inspect existing files and git history first).
        require_finish_tool: When True, instructs the model to terminate via
            the ``finish`` tool instead of stopping on plain text.
    """
    effective_base = base_prompt
    append_finish_section = False
    if require_finish_tool:
        if DEFAULT_FINISH_TOOL_BULLET in effective_base:
            effective_base = effective_base.replace(DEFAULT_FINISH_TOOL_BULLET, FINISH_TOOL_BULLET)
        else:
            append_finish_section = True

    sections = [effective_base]

    if tool_docs and TOOL_CATALOGUE_ANCHOR not in effective_base:
        sections.append(tool_docs)

    if append_finish_section:
        sections.append(FINISH_TOOL_INSTRUCTION)

    if not sandboxed and workspace is not None:
        sections.append(
            f"Context:\nYou are working directly in an existing project directory at `{workspace}`.\n"
            "Inspect existing files and git history to understand the codebase before making changes."
        )

    for extra in (agents_instructions, skills_index, subagents_index, *provider_summaries):
        if extra:
            sections.append(extra)

    return "\n\n".join(sections)


def resolve_base_system_prompt(preset: AgentPreset | None = None) -> str:
    """Returns the base system prompt from the active preset or the built-in default."""
    if preset is not None and preset.system_prompt:
        return preset.system_prompt
    return DEFAULT_SYSTEM_PROMPT


def load_preset_agents_instructions(
    workspace: Path,
    global_dir: Path | None = None,
    *,
    preset: AgentPreset | None = None,
) -> str:
    """Loads cascading ``AGENTS.md`` instructions honoring preset inheritance rules."""
    if preset is None:
        return load_agents_instructions(workspace, global_dir)
    effective_global = global_dir if preset.inherit_global else None
    return load_agents_instructions(
        workspace,
        effective_global,
        include_workspace=preset.include_workspace_agents_md,
    )


def _merge_preset_layered(
    workspace: Path | None,
    global_dir: Path | None,
    *,
    preset: AgentPreset | None,
    plugin_items: Mapping[str, _T],
    discover_fn: Callable[[Path | None, Path | None], Mapping[str, _T]],
    discover_preset_fn: Callable[[AgentPreset], Mapping[str, _T]],
) -> dict[str, _T]:
    """Merges plugin, global, preset, and project resources in cascading precedence order."""
    merged: dict[str, _T] = dict(plugin_items)
    if preset is None:
        merged.update(discover_fn(workspace, global_dir))
        return merged
    if preset.inherit_global and global_dir is not None:
        merged.update(discover_fn(None, global_dir))
    merged.update(discover_preset_fn(preset))
    if preset.inherit_project and workspace is not None:
        merged.update(discover_fn(workspace, None))
    return merged


def discover_context_skills(
    workspace: Path | None,
    global_dir: Path | None = None,
    *,
    preset: AgentPreset | None = None,
    plugin_skills: Mapping[str, Skill] | None = None,
    path_base: Path | None = None,
) -> dict[str, Skill]:
    """Discovers skills across plugins, global dir, preset, and project workspace."""
    from core.presets import discover_preset_skills
    from core.skills import discover_skills

    return _merge_preset_layered(
        workspace,
        global_dir,
        preset=preset,
        plugin_items=dict(plugin_skills or {}),
        discover_fn=lambda ws, gdir: discover_skills(ws, gdir, path_base=path_base),
        discover_preset_fn=lambda p: discover_preset_skills(p, path_base=path_base),
    )


def discover_context_commands(
    config_ws: Path | None,
    global_dir: Path | None = None,
    *,
    preset: AgentPreset | None = None,
    plugin_commands: Mapping[str, Command] | None = None,
) -> dict[str, Command]:
    """Discovers custom slash commands across plugins, global dir, preset, and project."""
    from core.commands import discover_commands
    from core.presets import discover_preset_commands

    return _merge_preset_layered(
        config_ws,
        global_dir,
        preset=preset,
        plugin_items=dict(plugin_commands or {}),
        discover_fn=discover_commands,
        discover_preset_fn=discover_preset_commands,
    )


def discover_context_subagents(
    config_ws: Path | None,
    global_dir: Path | None = None,
    *,
    preset: AgentPreset | None = None,
    plugin_subagents: Mapping[str, Subagent] | None = None,
) -> dict[str, Subagent]:
    """Discovers subagents across builtins, plugins, global dir, preset, and project."""
    from core.presets import discover_preset_subagents
    from core.subagents import BUILTIN_SUBAGENTS, discover_subagents

    extra_plugin_subagents = dict(plugin_subagents or {})
    if preset is None:
        discovered = discover_subagents(config_ws, global_dir)
        out = dict(BUILTIN_SUBAGENTS)
        out.update(extra_plugin_subagents)
        out.update(
            {
                name: subagent
                for name, subagent in discovered.items()
                if name not in BUILTIN_SUBAGENTS or subagent != BUILTIN_SUBAGENTS[name]
            }
        )
        return out

    merged = dict(BUILTIN_SUBAGENTS) if preset.include_builtin_subagents else {}
    merged.update(extra_plugin_subagents)
    if preset.inherit_global and global_dir is not None:
        merged.update(discover_subagents(None, global_dir, include_builtins=False))
    merged.update(discover_preset_subagents(preset))
    if preset.inherit_project and config_ws is not None:
        merged.update(discover_subagents(config_ws, None, include_builtins=False))
    return merged


def collect_provider_prompt_summaries(
    providers: Sequence[ToolProvider],
    tool_registry: ToolRegistry,
) -> list[str]:
    """Collects non-empty prompt summaries for active providers and deferred tools."""
    from core.protocols import SubagentWorkspaceProvider

    summaries = [
        summary.strip()
        for provider in providers
        if (
            any(getattr(tool, "name", "") in tool_registry for tool in provider.get_tools())
            or (isinstance(provider, SubagentWorkspaceProvider) and "subagent" in tool_registry)
        )
        and (summary := provider.prompt_summary())
        and summary.strip()
    ]
    deferred_count = len(tool_registry.discoverable_deferred_tools())
    if deferred_count > 0 and "tool_search" in tool_registry:
        tool_search = tool_registry.get("tool_search")
        keep_static = bool(getattr(tool_search, "keep_schemas_static", False))
        if "tool_call" in tool_registry and keep_static:
            summaries.append(
                f"Deferred tools available ({deferred_count} tools hidden from upfront schemas): "
                "use `tool_search` to inspect schemas and `tool_call` to invoke matching tools."
            )
        else:
            summaries.append(
                f"Deferred tools available ({deferred_count} tools hidden from upfront schemas): "
                "use `tool_search` to inspect schemas and activate matching tools."
            )
    return summaries


def assemble_harness_system_prompt(
    *,
    workspace: Path,
    config_ws: Path,
    base_prompt: str,
    tool_registry: ToolRegistry,
    sandboxed: bool,
    global_dir: Path | None = None,
    preset: AgentPreset | None = None,
    include_tool_docs: bool = True,
    require_finish_tool: bool = False,
    agents_instructions: str | None = None,
    skills_index: str | None = None,
    provider_summaries: Sequence[str] = (),
    discover_skills_fn: Callable[[Path | None], Mapping[str, Skill]] | None = None,
    discover_subagents_fn: Callable[[Path | None], Mapping[str, Subagent]] | None = None,
) -> str:
    """Assembles the full Harness system prompt from tools, steering, skills, and subagents."""
    from core.skills import render_skills_index
    from core.subagents import SubagentTool, render_subagents_index

    subagent_tool = tool_registry.get("subagent")
    if isinstance(subagent_tool, SubagentTool):
        subagents_index = render_subagents_index(subagent_tool.subagents)
    elif "subagent" in tool_registry:
        subagents = (
            discover_subagents_fn(config_ws)
            if discover_subagents_fn is not None
            else discover_context_subagents(config_ws, global_dir, preset=preset)
        )
        subagents_index = render_subagents_index(dict(subagents))
    else:
        subagents_index = ""

    effective_agents = (
        agents_instructions
        if agents_instructions is not None
        else load_preset_agents_instructions(config_ws, global_dir, preset=preset)
    )
    if skills_index is not None:
        effective_skills = skills_index
    else:
        skills = (
            discover_skills_fn(config_ws)
            if discover_skills_fn is not None
            else discover_context_skills(config_ws, global_dir, preset=preset)
        )
        effective_skills = render_skills_index(dict(skills))

    return build_system_prompt(
        base_prompt,
        tool_docs=tool_registry.to_system_prompt_snippet() if include_tool_docs else "",
        workspace=workspace,
        sandboxed=sandboxed,
        agents_instructions=effective_agents,
        skills_index=effective_skills,
        subagents_index=subagents_index,
        provider_summaries=provider_summaries,
        require_finish_tool=require_finish_tool,
    )
