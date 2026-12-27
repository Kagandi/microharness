"""Lifecycle-managed ToolProvider exposing cross-session repository knowledge."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.environment import Environment, is_read_only_environment
from core.sandbox import unwrap_inner_env
from plugins.knowledge.config import KnowledgeConfig
from plugins.knowledge.store import KnowledgeStore
from plugins.knowledge.tools import KnowledgeTool


class KnowledgeToolProvider:
    """``ToolProvider`` managing ``.microharness/knowledge/`` index, reads, writes, and archival."""

    name = "knowledge"

    def __init__(
        self,
        *,
        config: KnowledgeConfig,
        global_dir: Path | None = None,
        sandboxed: bool = False,
        docker: bool = False,
        isolated_preset: bool = False,
        allow_global: bool = True,
    ) -> None:
        self.config = config
        self.global_dir = Path(global_dir).resolve() if global_dir is not None else None
        self.sandboxed = bool(sandboxed)
        self.docker = bool(docker)
        self.isolated_preset = bool(isolated_preset)
        self.allow_global = bool(allow_global) and not self.isolated_preset
        self._env: Environment | None = None
        self._store: KnowledgeStore | None = None
        self._prompt_summary: str = ""
        self._tools: tuple[Any, ...] = (KnowledgeTool(self),)

    @property
    def active_env(self) -> Environment | None:
        return self._env

    @property
    def store(self) -> KnowledgeStore | None:
        return self._store

    @property
    def writes_allowed(self) -> bool:
        if self._env is None or is_read_only_environment(self._env):
            return False
        if (self.sandboxed or self.docker) and not self.config.allow_writes_in_sandbox:
            return False
        return True

    @property
    def global_writes_allowed(self) -> bool:
        if not self.writes_allowed:
            return False
        if self.sandboxed or self.docker or not self.allow_global:
            return False
        return bool(self.config.include_global and self.global_dir is not None)

    def startup(self, env: Any) -> None:
        """Initializes the store, optionally auto-archives dead anchors, and caches the index once."""
        self._env = env
        global_knowledge_dir: Path | None = None
        if self.global_dir is not None and self.config.include_global and self.allow_global:
            global_knowledge_dir = (self.global_dir / "knowledge").resolve()
            inner = unwrap_inner_env(env)
            allowed_reads = getattr(inner, "allowed_read_dirs", None)
            if isinstance(allowed_reads, list) and global_knowledge_dir not in allowed_reads:
                allowed_reads.append(global_knowledge_dir)

        self._store = KnowledgeStore(
            workspace_dir=env.workspace_dir,
            config=self.config,
            global_knowledge_dir=global_knowledge_dir,
        )
        statuses = self._store.load_statuses(
            include_archived=False,
            auto_archive_dead=(self.config.auto_archive_dead_paths and self.writes_allowed),
        )
        self._prompt_summary = self._store.render_index(
            statuses,
            writes_allowed=self.writes_allowed,
        )

    def get_tools(self) -> Sequence[Any]:
        return self._tools

    def prompt_summary(self) -> str:
        return self._prompt_summary

    def teardown(self) -> None:
        self._env = None
        self._store = None
        self._prompt_summary = ""
