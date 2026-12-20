"""Harness orchestrator subpackage with backwards-compatible facade re-exports.

Decomposes the former monolithic ``core/harness.py`` into cohesive collaborators:

- ``core.harness.orchestrator``: :class:`Harness` chassis coordinating config, environment,
  and batch run orchestration.
- ``core.harness.models``: :class:`ModelSessionManager` handling model resolution,
  hot-switching, context caps, and provider auth flows.
- ``core.harness.tools``: :class:`ToolBootstrapper` handling plugin discovery, tool
  registry assembly, and lifecycle-managed ``ToolProvider`` / ``code_mode`` wiring.
- ``core.harness.checkpoint``: checkpoint replay branch execution delegating pure
  helpers to ``core.checkpoint_replay``.
- ``core.harness.interactive``: interactive command routing and full-screen TUI session
  bootstrapping.

This facade preserves all public and test-imported ``from core.harness import ...``
re-exports as well as patchable module globals (``DockerEnvironment``, ``datetime``).
"""

from __future__ import annotations

from datetime import datetime as datetime

from core.commands import Command, discover_commands, resolve_slash_input
from core.config import get_default_global_dir, load_global_config, load_project_config
from core.environment import DockerEnvironment as DockerEnvironment
from core.harness.checkpoint import (
    resolve_checkpoint_subagent_tool,
    run_from_checkpoint,
)
from core.harness.interactive import (
    build_tui_state,
    dispatch_interactive_input,
    make_router,
    replay_resumed_session,
    run_tui_session,
)
from core.harness.models import EMPTY_SPEC_ERROR, ModelSessionManager
from core.harness.orchestrator import Harness
from core.harness.tools import ToolBootstrapper
from core.presets import AgentPreset, discover_presets, resolve_preset
from core.skills import Skill, discover_skills, render_skills_index
from core.subagents import Subagent, SubagentTool, discover_subagents, render_subagents_index
from core.types import Task as Task

__all__ = [
    "EMPTY_SPEC_ERROR",
    "AgentPreset",
    "Command",
    "Harness",
    "ModelSessionManager",
    "Skill",
    "Subagent",
    "SubagentTool",
    "ToolBootstrapper",
    "build_tui_state",
    "discover_commands",
    "discover_presets",
    "discover_skills",
    "discover_subagents",
    "dispatch_interactive_input",
    "get_default_global_dir",
    "load_global_config",
    "load_project_config",
    "make_router",
    "render_skills_index",
    "render_subagents_index",
    "replay_resumed_session",
    "resolve_checkpoint_subagent_tool",
    "resolve_preset",
    "resolve_slash_input",
    "run_from_checkpoint",
    "run_tui_session",
]
