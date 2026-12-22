"""Bundled optional plugin providing git worktree isolation for parallel worker subagents."""

from plugins.worktree.config import (
    WorktreeConfig,
    get_worktree_default,
    load_worktree_defaults,
    resolve_worktree_config,
)
from plugins.worktree.manager import (
    WorktreeHandle,
    WorktreeManager,
    WorktreeToolProvider,
    parse_worktreeinclude,
)
from plugins.worktree.plugin import create_worktree_plugin

__all__ = [
    "WorktreeConfig",
    "WorktreeHandle",
    "WorktreeManager",
    "WorktreeToolProvider",
    "create_worktree_plugin",
    "get_worktree_default",
    "load_worktree_defaults",
    "parse_worktreeinclude",
    "resolve_worktree_config",
]
