"""Declarative defaults and layered configuration resolution for the worktree plugin."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import (
    _coerce_bool,
    _coerce_string_list,
    _parse_optional_positive_number,
)

if TYPE_CHECKING:
    from core.plugins import PluginContext

WORKTREE_DEFAULTS_PATH = Path(__file__).parent / "defaults.json"
_BRANCH_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_PATCH_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@functools.lru_cache(maxsize=1)
def load_worktree_defaults() -> dict[str, Any]:
    """Loads built-in worktree plugin defaults from ``defaults.json``."""
    data = json.loads(WORKTREE_DEFAULTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {WORKTREE_DEFAULTS_PATH}")
    return data


def get_worktree_default(key: str) -> Any:
    """Returns a built-in worktree plugin default by key from ``defaults.json``."""
    return load_worktree_defaults()[key]


@dataclass(frozen=True)
class WorktreeConfig:
    """Validated configuration for git worktree subagent isolation."""

    base_dir: str | None = get_worktree_default("worktree_base_dir")
    branch_prefix: str = str(get_worktree_default("worktree_branch_prefix"))
    include_file: str = str(get_worktree_default("worktree_include_file"))
    copy_max_files: int = int(get_worktree_default("worktree_copy_max_files"))
    copy_max_bytes: int = int(get_worktree_default("worktree_copy_max_bytes"))
    apply_on_success: bool = bool(get_worktree_default("worktree_apply_on_success"))
    verify_command: str | None = get_worktree_default("worktree_verify_command")
    verify_timeout: float = float(get_worktree_default("worktree_verify_timeout"))
    git_timeout: float = float(get_worktree_default("worktree_git_timeout"))
    cleanup_timeout: float = float(get_worktree_default("worktree_cleanup_timeout"))
    max_active: int = int(get_worktree_default("worktree_max_active"))
    max_patch_preview_chars: int = int(get_worktree_default("worktree_max_patch_preview_chars"))
    allow_agents: tuple[str, ...] = tuple(get_worktree_default("worktree_allow_agents"))
    patch_filename: str = str(get_worktree_default("worktree_patch_filename"))
    include_untracked_in_patch: bool = bool(
        get_worktree_default("worktree_include_untracked_in_patch")
    )


def resolve_worktree_setting(key: str, ctx: PluginContext, default: Any) -> Any:
    """Resolves a worktree setting across explicit > plugins.worktree > merged > default."""
    if key in ctx.explicit_config and ctx.explicit_config[key] is not None:
        return ctx.explicit_config[key]
    plugins_block = ctx.layers.merged.get("plugins")
    if isinstance(plugins_block, Mapping) and isinstance(plugins_block.get("worktree"), Mapping):
        val = plugins_block["worktree"].get(key)
        if val is not None:
            return val
    if key in ctx.layers.merged and ctx.layers.merged[key] is not None:
        return ctx.layers.merged[key]
    return default


def _resolve_trusted_verify_command(ctx: PluginContext, defaults: Mapping[str, Any]) -> str | None:
    """Resolves ``worktree_verify_command`` only from trusted config layers."""
    trusted_layers: list[Mapping[str, Any]] = []
    if ctx.layers.inherit_global:
        trusted_layers.append(ctx.layers.global_config)
    if ctx.layers.preset_scope == "global" or ctx.trust_project_tools:
        trusted_layers.append(ctx.layers.preset_config)
    if ctx.trust_project_tools:
        trusted_layers.append(ctx.layers.project_config)

    raw_cmd: Any = defaults.get(
        "worktree_verify_command", get_worktree_default("worktree_verify_command")
    )
    for layer in trusted_layers:
        if not isinstance(layer, Mapping):
            continue
        candidate = None
        plugins_block = layer.get("plugins")
        if isinstance(plugins_block, Mapping) and isinstance(
            plugins_block.get("worktree"), Mapping
        ):
            candidate = plugins_block["worktree"].get("worktree_verify_command")
        if candidate is None and "worktree_verify_command" in layer:
            candidate = layer.get("worktree_verify_command")
        if candidate is not None:
            raw_cmd = candidate

    if "worktree_verify_command" in ctx.explicit_config:
        raw_cmd = ctx.explicit_config["worktree_verify_command"]

    if raw_cmd is None:
        return None
    if not isinstance(raw_cmd, str):
        raise ValueError(f"Unsupported worktree.worktree_verify_command: {raw_cmd!r}.")
    cleaned = raw_cmd.strip()
    return cleaned or None


def resolve_worktree_config(ctx: PluginContext) -> WorktreeConfig:
    """Resolves and validates :class:`WorktreeConfig` from ``PluginContext``."""
    defaults = ctx.plugin.defaults or load_worktree_defaults()

    def _pos_int(key: str) -> int:
        raw = resolve_worktree_setting(key, ctx, defaults.get(key, get_worktree_default(key)))
        return int(_parse_optional_positive_number(raw, f"worktree.{key}"))

    def _pos_float(key: str) -> float:
        raw = resolve_worktree_setting(key, ctx, defaults.get(key, get_worktree_default(key)))
        return float(_parse_optional_positive_number(raw, f"worktree.{key}", as_float=True))

    def _bool(key: str) -> bool:
        raw = resolve_worktree_setting(key, ctx, defaults.get(key, get_worktree_default(key)))
        return _coerce_bool(raw)

    raw_base_dir = resolve_worktree_setting(
        "worktree_base_dir",
        ctx,
        defaults.get("worktree_base_dir", get_worktree_default("worktree_base_dir")),
    )
    if raw_base_dir is None:
        base_dir: str | None = None
    elif isinstance(raw_base_dir, str):
        stripped = raw_base_dir.strip()
        base_dir = stripped or None
    else:
        raise ValueError(f"Unsupported worktree.worktree_base_dir: {raw_base_dir!r}.")

    raw_prefix = resolve_worktree_setting(
        "worktree_branch_prefix",
        ctx,
        defaults.get("worktree_branch_prefix", get_worktree_default("worktree_branch_prefix")),
    )
    if (
        not isinstance(raw_prefix, str)
        or not raw_prefix.strip()
        or ".." in raw_prefix
        or not _BRANCH_PREFIX_RE.match(raw_prefix.strip())
    ):
        raise ValueError(f"Invalid worktree.worktree_branch_prefix: {raw_prefix!r}.")
    branch_prefix = raw_prefix.strip()

    raw_include = resolve_worktree_setting(
        "worktree_include_file",
        ctx,
        defaults.get("worktree_include_file", get_worktree_default("worktree_include_file")),
    )
    if not isinstance(raw_include, str):
        raise ValueError(f"Invalid worktree.worktree_include_file: {raw_include!r}.")
    include_file = raw_include.strip()
    if include_file and (Path(include_file).is_absolute() or ".." in Path(include_file).parts):
        raise ValueError(
            f"worktree.worktree_include_file must be a relative path inside the repo: {raw_include!r}."
        )

    raw_patch_name = resolve_worktree_setting(
        "worktree_patch_filename",
        ctx,
        defaults.get("worktree_patch_filename", get_worktree_default("worktree_patch_filename")),
    )
    if not isinstance(raw_patch_name, str) or not _PATCH_FILENAME_RE.match(raw_patch_name.strip()):
        raise ValueError(f"Invalid worktree.worktree_patch_filename: {raw_patch_name!r}.")
    patch_filename = raw_patch_name.strip()

    raw_agents = resolve_worktree_setting(
        "worktree_allow_agents",
        ctx,
        defaults.get("worktree_allow_agents", get_worktree_default("worktree_allow_agents")),
    )
    allow_agents = tuple(
        name.lower() for name in _coerce_string_list(raw_agents, "worktree.worktree_allow_agents")
    )

    return WorktreeConfig(
        base_dir=base_dir,
        branch_prefix=branch_prefix,
        include_file=include_file,
        copy_max_files=_pos_int("worktree_copy_max_files"),
        copy_max_bytes=_pos_int("worktree_copy_max_bytes"),
        apply_on_success=_bool("worktree_apply_on_success"),
        verify_command=_resolve_trusted_verify_command(ctx, defaults),
        verify_timeout=_pos_float("worktree_verify_timeout"),
        git_timeout=_pos_float("worktree_git_timeout"),
        cleanup_timeout=_pos_float("worktree_cleanup_timeout"),
        max_active=_pos_int("worktree_max_active"),
        max_patch_preview_chars=_pos_int("worktree_max_patch_preview_chars"),
        allow_agents=allow_agents,
        patch_filename=patch_filename,
        include_untracked_in_patch=_bool("worktree_include_untracked_in_patch"),
    )
