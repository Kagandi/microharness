"""Plugin entrypoint wiring MCP into ``microharness`` via ``PluginContext``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.config import _coerce_bool
from core.plugins import PluginContext, PluginContribution
from plugins.mcp import MCP_CODE_MODE_HELPER, create_mcp_provider
from plugins.mcp.config import (
    get_mcp_default,
    normalize_mcp_auto_direct_max_tools,
    normalize_mcp_mode,
    resolve_mcp_server_configs,
)


def _resolve_mcp_setting(
    key: str,
    ctx: PluginContext,
    default: Any,
) -> Any:
    if key in ctx.explicit_config and ctx.explicit_config[key] is not None:
        return ctx.explicit_config[key]
    plugins_block = ctx.layers.merged.get("plugins")
    if isinstance(plugins_block, Mapping) and isinstance(plugins_block.get("mcp"), Mapping):
        val = plugins_block["mcp"].get(key)
        if val is not None:
            return val
    if key in ctx.layers.merged and ctx.layers.merged[key] is not None:
        return ctx.layers.merged[key]
    return default


def create_mcp_plugin(ctx: PluginContext) -> PluginContribution:
    """Resolves layered MCP configuration and builds ``McpToolProvider`` + Code Mode requests."""
    defaults = ctx.plugin.defaults or {}
    default_enable = bool(defaults.get("enable_mcp", get_mcp_default("enable_mcp")))
    default_mode = str(defaults.get("mcp_mode", get_mcp_default("mcp_mode")))
    default_auto_direct_max = normalize_mcp_auto_direct_max_tools(
        defaults.get("mcp_auto_direct_max_tools", get_mcp_default("mcp_auto_direct_max_tools"))
    )

    raw_enable = _resolve_mcp_setting("enable_mcp", ctx, default_enable)
    enable_mcp = _coerce_bool(raw_enable)

    raw_mode = _resolve_mcp_setting("mcp_mode", ctx, default_mode)
    if isinstance(raw_mode, str) and not raw_mode.strip():
        raw_mode = default_mode
    mcp_mode = normalize_mcp_mode(str(raw_mode) if raw_mode is not None else None)

    raw_auto_direct_max = _resolve_mcp_setting(
        "mcp_auto_direct_max_tools", ctx, default_auto_direct_max
    )
    auto_direct_max_tools = normalize_mcp_auto_direct_max_tools(raw_auto_direct_max)

    explicit_servers = ctx.explicit_config.get("mcp_servers")
    servers = resolve_mcp_server_configs(
        ctx.layers,
        explicit=explicit_servers if isinstance(explicit_servers, Mapping) else None,
        plugin_servers=ctx.plugin_mcp_servers or None,
    )

    preset_allows_mcp = True
    preset_allows_code_mode = True
    if ctx.preset is not None and ctx.preset.tools is not None:
        preset_allows_mcp = any(
            name in ("mcp_search", "mcp_call", "code_mode") or name.startswith("mcp__")
            for name in ctx.preset.tools
        )
        preset_allows_code_mode = "code_mode" in ctx.preset.tools

    can_enable_code_mode = preset_allows_code_mode and ctx.registry_getter is not None
    effective_mcp_mode = (
        "progressive" if mcp_mode == "code_mode" and not can_enable_code_mode else mcp_mode
    )

    providers = []
    if enable_mcp and servers and preset_allows_mcp:
        providers.append(
            create_mcp_provider(
                servers=servers,
                mode=effective_mcp_mode,
                trust_project_tools=ctx.trust_project_tools,
                allow_network_tools=ctx.allow_network_tools,
                sandboxed=ctx.sandboxed,
                docker=ctx.docker,
                auto_direct_max_tools=auto_direct_max_tools,
                code_mode_capable=can_enable_code_mode,
            )
        )

    wants_code_mode = (mcp_mode == "code_mode") and can_enable_code_mode
    return PluginContribution(
        tool_providers=providers,
        code_mode_helpers=[MCP_CODE_MODE_HELPER] if providers else [],
        request_code_mode=wants_code_mode,
    )
