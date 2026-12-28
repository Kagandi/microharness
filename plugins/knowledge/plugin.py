"""Plugin entrypoint wiring cross-session repository knowledge into ``microharness``."""

from __future__ import annotations

from core.config import _coerce_bool
from core.plugins import PluginContext, PluginContribution
from plugins.knowledge.config import (
    KNOWLEDGE_TOOL_NAMES,
    get_knowledge_default,
    resolve_knowledge_config,
    resolve_knowledge_setting,
)
from plugins.knowledge.provider import KnowledgeToolProvider


def _explicitly_enabled_on_isolated_preset(ctx: PluginContext) -> bool:
    for key in ("enable_knowledge", "knowledge"):
        if key in ctx.explicit_config and ctx.explicit_config[key] is not None:
            return _coerce_bool(ctx.explicit_config[key])
        if key in ctx.layers.preset_config and ctx.layers.preset_config[key] is not None:
            return _coerce_bool(ctx.layers.preset_config[key])
    plugins_block = ctx.layers.preset_config.get("plugins")
    if isinstance(plugins_block, dict) and isinstance(plugins_block.get("knowledge"), dict):
        entry = plugins_block["knowledge"]
        if "enable_knowledge" in entry and entry["enable_knowledge"] is not None:
            return _coerce_bool(entry["enable_knowledge"])
        if "enabled" in entry and entry["enabled"] is not None:
            return _coerce_bool(entry["enabled"])
    return False


def create_knowledge_plugin(ctx: PluginContext) -> PluginContribution:
    """Resolves layered config and returns :class:`KnowledgeToolProvider` when opted in."""
    isolated_preset = bool(ctx.preset is not None and ctx.preset.isolated)
    if isolated_preset:
        if not _explicitly_enabled_on_isolated_preset(ctx):
            return PluginContribution()
    else:
        defaults = ctx.plugin.defaults or {}
        default_enable = bool(
            defaults.get("enable_knowledge", get_knowledge_default("enable_knowledge"))
        )
        raw_enable = resolve_knowledge_setting("enable_knowledge", ctx, None)
        if raw_enable is None:
            raw_enable = resolve_knowledge_setting("knowledge", ctx, default_enable)
        if not _coerce_bool(raw_enable):
            return PluginContribution()

    if ctx.preset is not None and ctx.preset.tools is not None:
        if not any(name in ctx.preset.tools for name in KNOWLEDGE_TOOL_NAMES):
            return PluginContribution()

    config = resolve_knowledge_config(ctx)
    allow_global = (ctx.preset.inherit_global if ctx.preset is not None else True) and (
        not isolated_preset
    )
    provider = KnowledgeToolProvider(
        config=config,
        global_dir=ctx.global_dir,
        sandboxed=ctx.sandboxed,
        docker=ctx.docker,
        isolated_preset=isolated_preset,
        allow_global=allow_global,
    )
    return PluginContribution(tool_providers=[provider])
