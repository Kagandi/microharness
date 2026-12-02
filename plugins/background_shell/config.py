"""Declarative defaults and layered configuration resolution for the background_shell plugin."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import _coerce_string_list, _parse_optional_positive_number
from core.sandbox import SandboxPolicy

if TYPE_CHECKING:
    from core.plugins import PluginContext

BG_DEFAULTS_PATH = Path(__file__).parent / "defaults.json"
BG_TOOL_NAMES: tuple[str, ...] = ("bg_start", "bg_status", "bg_write", "bg_kill")


@functools.lru_cache(maxsize=1)
def load_bg_defaults() -> dict[str, Any]:
    """Loads built-in background_shell plugin defaults from ``defaults.json``."""
    data = json.loads(BG_DEFAULTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {BG_DEFAULTS_PATH}")
    return data


def get_bg_default(key: str) -> Any:
    """Returns a built-in background_shell default by key from ``defaults.json``."""
    return load_bg_defaults()[key]


@dataclass(frozen=True)
class BackgroundShellConfig:
    """Validated operational limits and sandbox policy for background shell processes."""

    max_processes: int = int(get_bg_default("bg_max_processes"))
    max_retained_processes: int = int(get_bg_default("bg_max_retained_processes"))
    startup_wait_seconds: float = float(get_bg_default("bg_startup_wait_seconds"))
    default_wait_for_seconds: float = float(get_bg_default("bg_default_wait_for_seconds"))
    max_wait_seconds: float = float(get_bg_default("bg_max_wait_seconds"))
    grace_timeout: float = float(get_bg_default("bg_grace_timeout"))
    max_grace_timeout: float = float(get_bg_default("bg_max_grace_timeout"))
    ring_buffer_lines: int = int(get_bg_default("bg_ring_buffer_lines"))
    max_line_chars: int = int(get_bg_default("bg_max_line_chars"))
    max_spill_bytes: int = int(get_bg_default("bg_max_spill_bytes"))
    default_tail_lines: int = int(get_bg_default("bg_default_tail_lines"))
    max_tail_lines: int = int(get_bg_default("bg_max_tail_lines"))
    max_input_bytes: int = int(get_bg_default("bg_max_input_bytes"))
    read_chunk_bytes: int = int(get_bg_default("bg_read_chunk_bytes"))
    poll_interval: float = float(get_bg_default("bg_poll_interval"))
    docker_cleanup_timeout: float = float(get_bg_default("bg_docker_cleanup_timeout"))
    host_safe_env_keys: tuple[str, ...] = tuple(get_bg_default("bg_host_safe_env_keys"))
    sandbox: SandboxPolicy = field(
        default_factory=lambda: SandboxPolicy.from_raw(
            None,
            field_prefix="background_shell.sandbox",
            default_mode=str(get_bg_default("bg_sandbox_mode")),
            default_filesystem=str(get_bg_default("bg_sandbox_filesystem")),
            default_network=str(get_bg_default("bg_sandbox_network")),
            default_inherit_host_env=bool(get_bg_default("bg_sandbox_inherit_host_env")),
        )
    )


def resolve_bg_setting(key: str, ctx: PluginContext, default: Any) -> Any:
    """Resolves a background_shell setting across explicit > plugins.background_shell > merged > default."""
    if key in ctx.explicit_config and ctx.explicit_config[key] is not None:
        return ctx.explicit_config[key]
    plugins_block = ctx.layers.merged.get("plugins")
    if isinstance(plugins_block, Mapping) and isinstance(
        plugins_block.get("background_shell"), Mapping
    ):
        val = plugins_block["background_shell"].get(key)
        if val is not None:
            return val
    if key in ctx.layers.merged and ctx.layers.merged[key] is not None:
        return ctx.layers.merged[key]
    return default


def _resolve_trusted_sandbox_policy(
    ctx: PluginContext, defaults: Mapping[str, Any]
) -> SandboxPolicy:
    trusted_layers: list[Mapping[str, Any]] = []
    if ctx.layers.inherit_global:
        trusted_layers.append(ctx.layers.global_config)
    if ctx.layers.preset_scope == "global" or ctx.trust_project_tools:
        trusted_layers.append(ctx.layers.preset_config)
    if ctx.trust_project_tools:
        trusted_layers.append(ctx.layers.project_config)

    raw_sandbox: Any = None
    for layer in trusted_layers:
        if not isinstance(layer, Mapping):
            continue
        candidate = None
        plugins_block = layer.get("plugins")
        if isinstance(plugins_block, Mapping) and isinstance(
            plugins_block.get("background_shell"), Mapping
        ):
            candidate = plugins_block["background_shell"].get("sandbox")
        if candidate is None and "background_shell_sandbox" in layer:
            candidate = layer.get("background_shell_sandbox")
        if candidate is None:
            continue
        if isinstance(raw_sandbox, dict) and isinstance(candidate, Mapping):
            raw_sandbox = {**raw_sandbox, **candidate}
        elif isinstance(candidate, Mapping):
            raw_sandbox = dict(candidate)
        else:
            raw_sandbox = candidate

    explicit_sb = ctx.explicit_config.get("sandbox")
    if explicit_sb is not None:
        if isinstance(raw_sandbox, dict) and isinstance(explicit_sb, Mapping):
            raw_sandbox = {**raw_sandbox, **explicit_sb}
        elif isinstance(explicit_sb, Mapping):
            raw_sandbox = dict(explicit_sb)
        else:
            raw_sandbox = explicit_sb

    return SandboxPolicy.from_raw(
        raw_sandbox,
        field_prefix="background_shell.sandbox",
        default_mode=str(defaults.get("bg_sandbox_mode", get_bg_default("bg_sandbox_mode"))),
        default_filesystem=str(
            defaults.get("bg_sandbox_filesystem", get_bg_default("bg_sandbox_filesystem"))
        ),
        default_network=str(
            defaults.get("bg_sandbox_network", get_bg_default("bg_sandbox_network"))
        ),
        default_inherit_host_env=bool(
            defaults.get(
                "bg_sandbox_inherit_host_env", get_bg_default("bg_sandbox_inherit_host_env")
            )
        ),
    )


def resolve_bg_config(ctx: PluginContext) -> BackgroundShellConfig:
    """Resolves and validates :class:`BackgroundShellConfig` from ``PluginContext``."""
    defaults = ctx.plugin.defaults or load_bg_defaults()

    def _pos_int(key: str) -> int:
        raw = resolve_bg_setting(key, ctx, defaults.get(key, get_bg_default(key)))
        return int(_parse_optional_positive_number(raw, f"background_shell.{key}"))

    def _pos_float(key: str) -> float:
        raw = resolve_bg_setting(key, ctx, defaults.get(key, get_bg_default(key)))
        return float(_parse_optional_positive_number(raw, f"background_shell.{key}", as_float=True))

    raw_startup_wait = resolve_bg_setting(
        "bg_startup_wait_seconds",
        ctx,
        defaults.get("bg_startup_wait_seconds", get_bg_default("bg_startup_wait_seconds")),
    )
    if (
        isinstance(raw_startup_wait, bool)
        or not isinstance(raw_startup_wait, (int, float))
        or not math.isfinite(float(raw_startup_wait))
        or float(raw_startup_wait) < 0
    ):
        raise ValueError(
            f"Unsupported background_shell.bg_startup_wait_seconds: {raw_startup_wait!r}."
        )

    raw_safe_keys = resolve_bg_setting(
        "bg_host_safe_env_keys",
        ctx,
        defaults.get("bg_host_safe_env_keys", get_bg_default("bg_host_safe_env_keys")),
    )
    safe_keys = tuple(_coerce_string_list(raw_safe_keys, "background_shell.bg_host_safe_env_keys"))

    max_wait = _pos_float("bg_max_wait_seconds")
    max_grace = _pos_float("bg_max_grace_timeout")
    max_tail = _pos_int("bg_max_tail_lines")

    return BackgroundShellConfig(
        max_processes=_pos_int("bg_max_processes"),
        max_retained_processes=_pos_int("bg_max_retained_processes"),
        startup_wait_seconds=min(float(raw_startup_wait), max_wait),
        default_wait_for_seconds=min(_pos_float("bg_default_wait_for_seconds"), max_wait),
        max_wait_seconds=max_wait,
        grace_timeout=min(_pos_float("bg_grace_timeout"), max_grace),
        max_grace_timeout=max_grace,
        ring_buffer_lines=_pos_int("bg_ring_buffer_lines"),
        max_line_chars=_pos_int("bg_max_line_chars"),
        max_spill_bytes=_pos_int("bg_max_spill_bytes"),
        default_tail_lines=min(_pos_int("bg_default_tail_lines"), max_tail),
        max_tail_lines=max_tail,
        max_input_bytes=_pos_int("bg_max_input_bytes"),
        read_chunk_bytes=_pos_int("bg_read_chunk_bytes"),
        poll_interval=_pos_float("bg_poll_interval"),
        docker_cleanup_timeout=_pos_float("bg_docker_cleanup_timeout"),
        host_safe_env_keys=safe_keys,
        sandbox=_resolve_trusted_sandbox_policy(ctx, defaults),
    )
