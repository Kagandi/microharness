"""Plugin entrypoint wiring background_shell into ``microharness`` via ``PluginContext``."""

from __future__ import annotations

from core.config import _coerce_bool
from core.plugins import PluginContext, PluginContribution
from plugins.background_shell.config import (
    BG_TOOL_NAMES,
    get_bg_default,
    resolve_bg_config,
    resolve_bg_setting,
)
from plugins.background_shell.manager import (
    BG_CODE_MODE_HELPER,
    create_background_shell_provider,
)


def create_background_shell_plugin(ctx: PluginContext) -> PluginContribution:
    """Resolves layered config and builds :class:`BackgroundShellToolProvider`."""
    defaults = ctx.plugin.defaults or {}
    default_enable = bool(
        defaults.get("enable_background_shell", get_bg_default("enable_background_shell"))
    )
    raw_enable = resolve_bg_setting("enable_background_shell", ctx, default_enable)
    if not _coerce_bool(raw_enable):
        return PluginContribution()

    if ctx.preset is not None and ctx.preset.tools is not None:
        if not any(name in ctx.preset.tools for name in BG_TOOL_NAMES):
            return PluginContribution()

    config = resolve_bg_config(ctx)
    provider = create_background_shell_provider(
        config=config,
        sandboxed=ctx.sandboxed,
        docker=ctx.docker,
        allow_network_tools=ctx.allow_network_tools,
    )
    return PluginContribution(
        tool_providers=[provider],
        code_mode_helpers=[BG_CODE_MODE_HELPER],
    )
