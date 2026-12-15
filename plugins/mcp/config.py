"""Declarative defaults and layered configuration resolution for the MCP plugin."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from core.config import ConfigLayers, _coerce_bool

MCP_DEFAULTS_PATH = Path(__file__).parent / "defaults.json"
MCP_MODES: frozenset[str] = frozenset({"progressive", "direct", "code_mode", "auto"})


@functools.lru_cache(maxsize=1)
def load_mcp_defaults() -> dict[str, Any]:
    """Loads built-in MCP plugin defaults from ``plugins/mcp/defaults.json``."""
    data = json.loads(MCP_DEFAULTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {MCP_DEFAULTS_PATH}")
    return data


def get_mcp_default(key: str) -> Any:
    """Returns a built-in MCP default by key from ``plugins/mcp/defaults.json``."""
    return load_mcp_defaults()[key]


def normalize_mcp_mode(mode: str | None) -> str:
    """Normalizes an MCP exposure mode to ``'progressive'``, ``'direct'``, ``'code_mode'``, or ``'auto'``."""
    if mode is None:
        return str(get_mcp_default("mcp_mode"))
    val = str(mode).strip().lower()
    if val in MCP_MODES:
        return val
    raise ValueError(
        f"Unsupported MCP mode: '{mode}'. Valid options: 'progressive', 'direct', 'code_mode', or 'auto'."
    )


def normalize_mcp_auto_direct_max_tools(value: Any) -> int:
    """Validates and returns the max tool count for auto-selecting ``'direct'`` MCP mode."""
    if value is None:
        return int(get_mcp_default("mcp_auto_direct_max_tools"))
    if isinstance(value, bool):
        raise ValueError(
            "Unsupported mcp_auto_direct_max_tools: expected a non-negative integer, got bool."
        )
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        parsed = int(value.strip())
    else:
        raise ValueError(
            f"Unsupported mcp_auto_direct_max_tools: {value!r}. Expected a non-negative integer."
        )
    if parsed < 0:
        raise ValueError(
            f"Unsupported mcp_auto_direct_max_tools: {parsed}. Must be non-negative (>= 0)."
        )
    return parsed


def _extract_mcp_servers_layer(config: Mapping[str, Any], scope: str) -> Any:
    """Reads ``mcp_servers`` (and standard ``mcpServers`` alias) from one config layer."""
    has_snake = "mcp_servers" in config
    has_camel = "mcpServers" in config
    plugin_block = (
        (config.get("plugins") or {}).get("mcp")
        if isinstance(config.get("plugins"), Mapping)
        else None
    )
    plugin_servers = (
        _extract_mcp_servers_layer(plugin_block, scope)
        if isinstance(plugin_block, Mapping)
        else None
    )

    if not has_snake and not has_camel:
        return plugin_servers
    snake_val = config.get("mcp_servers")
    camel_val = config.get("mcpServers")
    if has_camel and camel_val is not None and not isinstance(camel_val, Mapping):
        raise ValueError(f"Unsupported mcpServers value in {scope} config: expected object.")
    if has_snake and snake_val is not None and not isinstance(snake_val, Mapping):
        raise ValueError(f"Unsupported mcp_servers value in {scope} config: expected object.")
    merged: dict[str, Any] = {}
    if isinstance(plugin_servers, Mapping):
        merged.update(plugin_servers)
    if isinstance(camel_val, Mapping):
        merged.update(camel_val)
    if isinstance(snake_val, Mapping):
        merged.update(snake_val)
    return merged


def resolve_mcp_server_configs(
    layers: ConfigLayers,
    *,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
    plugin_servers: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merges ``mcp_servers`` / ``mcpServers`` across global -> preset -> project -> plugin -> explicit layers.

    Each resulting server entry records its winning ``scope`` (``'global'``,
    ``'preset'``/``'path'``, ``'project'``, or ``'explicit'``) so trust gates
    can distinguish project-defined commands from user-owned config. Entries
    with ``enabled: false`` or ``disabled: true`` are removed after layer merging.
    """
    merged: dict[str, dict[str, Any]] = {}
    layer_sources: list[tuple[Any, str | None]] = [
        (
            _extract_mcp_servers_layer(layers.global_config, "global")
            if layers.inherit_global
            else None,
            "global",
        ),
        (
            _extract_mcp_servers_layer(layers.preset_config, layers.preset_scope),
            layers.preset_scope,
        ),
        (_extract_mcp_servers_layer(layers.project_config, "project"), "project"),
        (plugin_servers, None),
        (explicit, "explicit"),
    ]
    for raw_map, scope in layer_sources:
        if raw_map is None:
            continue
        if not isinstance(raw_map, Mapping):
            raise ValueError(
                f"Unsupported mcp_servers value in {scope or 'plugin'} config: expected object."
            )
        for raw_name, raw_spec in raw_map.items():
            name = str(raw_name).strip() if isinstance(raw_name, str) else ""
            if not name:
                raise ValueError(
                    f"Unsupported mcp_servers entry name {raw_name!r} in {scope or 'plugin'} config."
                )
            if not isinstance(raw_spec, Mapping):
                raise ValueError(
                    f"Unsupported mcp_servers['{name}'] in {scope or 'plugin'} config: expected object."
                )
            entry = dict(merged.get(name, {}))
            if "url" in raw_spec:
                for key in ("command", "args", "cwd", "env"):
                    entry.pop(key, None)
            elif "command" in raw_spec:
                for key in ("url", "headers", "transport", "type"):
                    entry.pop(key, None)
            prev_sandbox = entry.get("sandbox")
            next_sandbox = raw_spec.get("sandbox")
            entry.update(raw_spec)
            if isinstance(prev_sandbox, Mapping) and isinstance(next_sandbox, Mapping):
                entry["sandbox"] = {**prev_sandbox, **next_sandbox}
            if scope is not None:
                entry["scope"] = scope
            elif "scope" not in entry:
                entry["scope"] = "global"
            merged[name] = entry

    return {
        name: entry
        for name, entry in merged.items()
        if _coerce_bool(entry.get("enabled", True))
        and not _coerce_bool(entry.get("disabled", False))
    }
