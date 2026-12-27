"""Declarative defaults and layered configuration resolution for the knowledge plugin."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.config import _coerce_bool, _parse_optional_positive_number

if TYPE_CHECKING:
    from core.plugins import PluginContext

KNOWLEDGE_DEFAULTS_PATH = Path(__file__).parent / "defaults.json"
KNOWLEDGE_TOOL_NAMES: tuple[str, ...] = ("knowledge",)
_ARCHIVE_SUBDIR_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


@functools.lru_cache(maxsize=1)
def load_knowledge_defaults() -> dict[str, Any]:
    """Loads built-in knowledge plugin defaults from ``defaults.json``."""
    data = json.loads(KNOWLEDGE_DEFAULTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {KNOWLEDGE_DEFAULTS_PATH}")
    return data


def get_knowledge_default(key: str) -> Any:
    """Returns a built-in knowledge plugin default by key from ``defaults.json``."""
    return load_knowledge_defaults()[key]


@dataclass(frozen=True)
class KnowledgeConfig:
    """Validated configuration for cross-session repository knowledge."""

    knowledge_dir: str = str(get_knowledge_default("knowledge_dir"))
    archive_subdir: str = str(get_knowledge_default("knowledge_archive_subdir"))
    include_global: bool = bool(get_knowledge_default("knowledge_include_global"))
    allow_writes_in_sandbox: bool = bool(get_knowledge_default("knowledge_allow_writes_in_sandbox"))
    max_topics: int = int(get_knowledge_default("knowledge_max_topics"))
    max_topic_chars: int = int(get_knowledge_default("knowledge_max_topic_chars"))
    max_summary_chars: int = int(get_knowledge_default("knowledge_max_summary_chars"))
    max_index_topics: int = int(get_knowledge_default("knowledge_max_index_topics"))
    max_index_chars: int = int(get_knowledge_default("knowledge_max_index_chars"))
    max_search_results: int = int(get_knowledge_default("knowledge_max_search_results"))
    max_paths_per_topic: int = int(get_knowledge_default("knowledge_max_paths_per_topic"))
    max_tags_per_topic: int = int(get_knowledge_default("knowledge_max_tags_per_topic"))
    stale_after_days: int = int(get_knowledge_default("knowledge_stale_after_days"))
    auto_archive_dead_paths: bool = bool(get_knowledge_default("knowledge_auto_archive_dead_paths"))
    git_timeout: float = float(get_knowledge_default("knowledge_git_timeout"))


def resolve_knowledge_setting(key: str, ctx: PluginContext, default: Any) -> Any:
    """Resolves a knowledge setting across explicit > plugins.knowledge > merged > default."""
    if key in ctx.explicit_config and ctx.explicit_config[key] is not None:
        return ctx.explicit_config[key]
    plugins_block = ctx.layers.merged.get("plugins")
    if isinstance(plugins_block, Mapping) and isinstance(plugins_block.get("knowledge"), Mapping):
        val = plugins_block["knowledge"].get(key)
        if val is not None:
            return val
    if key in ctx.layers.merged and ctx.layers.merged[key] is not None:
        return ctx.layers.merged[key]
    return default


def _parse_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Unsupported {name}: {value!r}. Expected a non-negative integer.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
    else:
        raise ValueError(f"Unsupported {name}: {value!r}. Expected a non-negative integer.")
    if parsed < 0:
        raise ValueError(f"Unsupported {name}: {value!r}. Must be >= 0.")
    return parsed


def _validate_knowledge_dir(raw_dir: Any) -> str:
    if not isinstance(raw_dir, str) or not raw_dir.strip():
        raise ValueError(f"Invalid knowledge.knowledge_dir: {raw_dir!r}.")
    cleaned = raw_dir.strip().replace("\\", "/").strip("/")
    if not cleaned:
        raise ValueError(f"Invalid knowledge.knowledge_dir: {raw_dir!r}.")
    path = Path(cleaned)
    if (
        raw_dir.strip().startswith(("/", "\\"))
        or path.is_absolute()
        or ".." in path.parts
        or ".git" in path.parts
        or any(part.lower() == "agents.md" for part in path.parts)
    ):
        raise ValueError(
            f"knowledge.knowledge_dir must be a safe relative directory inside the workspace: {raw_dir!r}."
        )
    return path.as_posix()


def _validate_archive_subdir(raw_subdir: Any) -> str:
    if not isinstance(raw_subdir, str):
        raise ValueError(f"Invalid knowledge.knowledge_archive_subdir: {raw_subdir!r}.")
    cleaned = raw_subdir.strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
        or not _ARCHIVE_SUBDIR_RE.match(cleaned)
    ):
        raise ValueError(
            f"knowledge.knowledge_archive_subdir must be a single safe directory name: {raw_subdir!r}."
        )
    return cleaned


def resolve_knowledge_config(ctx: PluginContext) -> KnowledgeConfig:
    """Resolves and validates :class:`KnowledgeConfig` from ``PluginContext``."""
    defaults = ctx.plugin.defaults or load_knowledge_defaults()

    def _raw(key: str) -> Any:
        return resolve_knowledge_setting(key, ctx, defaults.get(key, get_knowledge_default(key)))

    def _pos_int(key: str) -> int:
        val = _parse_optional_positive_number(_raw(key), f"knowledge.{key}")
        assert val is not None
        return int(val)

    def _pos_float(key: str) -> float:
        val = _parse_optional_positive_number(_raw(key), f"knowledge.{key}", as_float=True)
        assert val is not None
        return float(val)

    def _bool(key: str) -> bool:
        return _coerce_bool(_raw(key))

    return KnowledgeConfig(
        knowledge_dir=_validate_knowledge_dir(_raw("knowledge_dir")),
        archive_subdir=_validate_archive_subdir(_raw("knowledge_archive_subdir")),
        include_global=_bool("knowledge_include_global"),
        allow_writes_in_sandbox=_bool("knowledge_allow_writes_in_sandbox"),
        max_topics=_pos_int("knowledge_max_topics"),
        max_topic_chars=_pos_int("knowledge_max_topic_chars"),
        max_summary_chars=_pos_int("knowledge_max_summary_chars"),
        max_index_topics=_pos_int("knowledge_max_index_topics"),
        max_index_chars=_pos_int("knowledge_max_index_chars"),
        max_search_results=_pos_int("knowledge_max_search_results"),
        max_paths_per_topic=_pos_int("knowledge_max_paths_per_topic"),
        max_tags_per_topic=_pos_int("knowledge_max_tags_per_topic"),
        stale_after_days=_parse_non_negative_int(
            _raw("knowledge_stale_after_days"), "knowledge.knowledge_stale_after_days"
        ),
        auto_archive_dead_paths=_bool("knowledge_auto_archive_dead_paths"),
        git_timeout=_pos_float("knowledge_git_timeout"),
    )
