"""Plugin entrypoint wiring git worktree isolation into ``microharness`` via ``PluginContext``."""

from __future__ import annotations

from core.config import _coerce_bool
from core.plugins import PluginContext, PluginContribution
from plugins.worktree.config import (
    get_worktree_default,
    resolve_worktree_config,
    resolve_worktree_setting,
)
from plugins.worktree.manager import WorktreeToolProvider


def create_worktree_plugin(ctx: PluginContext) -> PluginContribution:
    """Resolves layered config and returns :class:`WorktreeToolProvider` when opted in."""
    defaults = ctx.plugin.defaults or {}
    default_enable = bool(
        defaults.get("enable_worktree_isolation", get_worktree_default("enable_worktree_isolation"))
    )
    raw_enable = resolve_worktree_setting("enable_worktree_isolation", ctx, None)
    if raw_enable is None:
        raw_enable = resolve_worktree_setting("worktree_isolation", ctx, default_enable)
    if not _coerce_bool(raw_enable):
        return PluginContribution()

    config = resolve_worktree_config(ctx)
    provider = WorktreeToolProvider(config=config, global_dir=ctx.global_dir)
    return PluginContribution(tool_providers=[provider])
