"""Bundled opt-in cross-session repository knowledge plugin (``.microharness/knowledge/``)."""

from plugins.knowledge.config import (
    KNOWLEDGE_DEFAULTS_PATH,
    KNOWLEDGE_TOOL_NAMES,
    KnowledgeConfig,
    get_knowledge_default,
    load_knowledge_defaults,
    resolve_knowledge_config,
    resolve_knowledge_setting,
)
from plugins.knowledge.plugin import create_knowledge_plugin
from plugins.knowledge.provider import KnowledgeToolProvider
from plugins.knowledge.store import (
    KnowledgeNote,
    KnowledgeStatus,
    KnowledgeStore,
    assess_note_staleness,
    detect_secret_leak,
    get_git_head_short,
    git_paths_changed_since,
    normalize_anchor_paths,
    normalize_tags,
    parse_knowledge_file,
    serialize_knowledge_note,
    validate_topic_slug,
)
from plugins.knowledge.tools import KnowledgeTool

__all__ = [
    "KNOWLEDGE_DEFAULTS_PATH",
    "KNOWLEDGE_TOOL_NAMES",
    "KnowledgeConfig",
    "KnowledgeNote",
    "KnowledgeStatus",
    "KnowledgeStore",
    "KnowledgeTool",
    "KnowledgeToolProvider",
    "assess_note_staleness",
    "create_knowledge_plugin",
    "detect_secret_leak",
    "get_git_head_short",
    "get_knowledge_default",
    "git_paths_changed_since",
    "load_knowledge_defaults",
    "normalize_anchor_paths",
    "normalize_tags",
    "parse_knowledge_file",
    "resolve_knowledge_config",
    "resolve_knowledge_setting",
    "serialize_knowledge_note",
    "validate_topic_slug",
]
