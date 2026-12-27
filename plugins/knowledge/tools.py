"""Single compact tool exposing save, delete/archive, and search over repository knowledge.

Reading individual topics uses the built-in ``read_file`` tool directly (matching
``skills/`` token discipline) via the readable paths printed in the startup index.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from core.environment import is_read_only_environment
from core.tracer import register_action_formatter

if TYPE_CHECKING:
    from core.environment import Environment
    from plugins.knowledge.provider import KnowledgeToolProvider

_VALID_ACTIONS: tuple[str, ...] = ("save", "delete", "search")


def _check_confirmation(active_env: Environment | None, action: str, detail: str) -> str | None:
    if active_env is None:
        return None
    confirm_fn = getattr(active_env, "confirm_action", None)
    if not callable(confirm_fn):
        return None
    res = confirm_fn(action, detail)
    if isinstance(res, tuple) and len(res) == 2:
        allowed, reason = res
        if not allowed:
            return str(reason) or f"Action '{action}' denied."
    return None


def _check_write_guards(provider: KnowledgeToolProvider, action: str, scope: str) -> str | None:
    active_env = provider.active_env
    if active_env is None or provider.store is None:
        return f"Error: Knowledge provider is not started for '{action}'."
    if is_read_only_environment(active_env):
        return f"Error: 'knowledge {action}' is blocked in read-only mode."
    if (provider.sandboxed or provider.docker) and not provider.config.allow_writes_in_sandbox:
        return (
            f"Error: 'knowledge {action}' is disabled in sandbox/docker runs "
            "(set knowledge_allow_writes_in_sandbox=true to allow)."
        )
    if scope not in ("project", "global"):
        return f"Error: Invalid scope {scope!r}. Expected 'project' or 'global'."
    if scope == "global" and not provider.global_writes_allowed:
        return (
            "Error: Writing global knowledge is not allowed in sandboxed/isolated runs "
            "or when global knowledge is disabled."
        )
    return None


class KnowledgeTool:
    """Compact tool for saving, archiving/deleting, and searching repository knowledge."""

    name = "knowledge"
    parallel_safe = False
    modifies_files = True
    description = (
        "Manage durable repository knowledge under .microharness/knowledge/ "
        "(use `read_file` to read indexed topic files). "
        "Actions: `save` (upsert ONLY: 1) user preferences, 2) short verified recipes for bigger "
        "solved problems, 3) resolved failures and how they were fixed, 4) infra/build/env/test "
        "quirks, or 5) confirmed business logic and unwritten domain terms. Never summarize code "
        "that is easy to `grep`/`read_file`, never save unverified guesses/unresolved diffs, "
        "transcripts, or secrets, and do not churn saves on routine tasks when no stored fact "
        "actually changed), `delete` (soft-archive to _archive/ by default), "
        "`search` (read-only lexical/path/tag search)."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["save", "delete", "search"],
                "description": "Operation to perform.",
            },
            "topic": {
                "type": "string",
                "description": "Topic slug (required for save/delete).",
            },
            "title": {
                "type": "string",
                "description": "Concise title (save).",
            },
            "summary": {
                "type": "string",
                "description": "One-line startup index summary (save).",
            },
            "content": {
                "type": "string",
                "description": "Concise Markdown body (save).",
            },
            "paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Existing workspace-relative anchor paths for staleness checks (save).",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional lowercase tags (save).",
            },
            "scope": {
                "type": "string",
                "enum": ["project", "global"],
                "description": "Storage scope for save/delete (default: 'project').",
            },
            "reason": {
                "type": "string",
                "description": "Verified reason for archiving/deleting (required for delete).",
            },
            "hard": {
                "type": "boolean",
                "description": "Permanently delete instead of archiving (delete, default: false).",
            },
            "query": {
                "type": "string",
                "description": "Search keywords, flags, or error fragments (search; empty lists all).",
            },
            "path": {
                "type": "string",
                "description": "Anchored path prefix filter (search).",
            },
            "tag": {
                "type": "string",
                "description": "Exact tag filter (search).",
            },
            "include_archived": {
                "type": "boolean",
                "description": "Include _archive/ notes (search, default: false).",
            },
            "limit": {
                "type": "integer",
                "description": "Max search results (search).",
            },
        },
        "required": ["action"],
    }

    def __init__(self, provider: KnowledgeToolProvider) -> None:
        self._provider = provider
        cfg = provider.config
        self.parameters = copy.deepcopy(self.__class__.parameters)
        self.parameters["properties"]["summary"]["description"] = (
            f"One-line startup index summary (save, max {cfg.max_summary_chars} chars)."
        )
        self.parameters["properties"]["content"]["description"] = (
            f"Concise Markdown body (save, max {cfg.max_topic_chars} chars)."
        )

    def _run_search(
        self,
        *,
        query: str = "",
        path: str | None = None,
        tag: str | None = None,
        include_archived: bool = False,
        limit: int | None = None,
    ) -> tuple[int, str]:
        store = self._provider.store
        if store is None:
            return 1, "Error: Knowledge provider has not been started."
        if not isinstance(query, str):
            return 1, "Error: 'query' must be a string."
        if path is not None and not isinstance(path, str):
            return 1, "Error: 'path' must be a string."
        if tag is not None and not isinstance(tag, str):
            return 1, "Error: 'tag' must be a string."
        if not isinstance(include_archived, bool):
            return 1, "Error: 'include_archived' must be a boolean."
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            return 1, "Error: 'limit' must be a positive integer."

        matches = store.search_notes(
            query=query,
            path_filter=path,
            tag=tag,
            include_archived=include_archived,
            limit=limit,
        )
        if not matches:
            return 0, "No matching knowledge topics found."

        lines: list[str] = []
        for ks, score in matches:
            note = ks.note
            status_label = f"{ks.status}: {ks.reason}" if ks.reason else ks.status
            read_path = (
                f"{self._provider.config.knowledge_dir}/"
                f"{self._provider.config.archive_subdir + '/' if note.archived else ''}"
                f"{note.slug}.md"
                if note.scope == "project"
                else str(note.path)
            )
            paths_str = f" [paths: {', '.join(note.paths[:3])}]" if note.paths else ""
            tags_str = f" [tags: {', '.join(note.tags[:3])}]" if note.tags else ""
            score_str = f" score={score:.1f}" if query.strip() else ""
            lines.append(
                f"- [{note.scope}] {note.slug} ({status_label}){score_str}: "
                f"{note.summary} (read `{read_path}`){paths_str}{tags_str}"
            )
        return 0, "\n".join(lines)

    def _run_save(
        self,
        *,
        topic: str = "",
        title: str = "",
        summary: str = "",
        content: str = "",
        paths: list[str] | None = None,
        tags: list[str] | None = None,
        scope: str = "project",
    ) -> tuple[int, str]:
        guard_err = _check_write_guards(self._provider, "save", scope)
        if guard_err is not None:
            return 1, guard_err
        denied = _check_confirmation(
            self._provider.active_env,
            "knowledge_save",
            f"Save knowledge topic '{topic}' ({scope})",
        )
        if denied is not None:
            return 1, denied
        assert self._provider.store is not None
        try:
            note, created = self._provider.store.save_note(
                slug=topic,
                title=title,
                summary=summary,
                content=content,
                paths=paths,
                tags=tags,
                scope=scope,
            )
        except (ValueError, PermissionError, OSError) as exc:
            return 1, f"Error: {exc}"

        verb = "Created" if created else "Updated"
        rel_display = (
            f"{self._provider.config.knowledge_dir}/{note.slug}.md"
            if note.scope == "project"
            else str(note.path)
        )
        commit_info = f", commit={note.last_verified_commit}" if note.last_verified_commit else ""
        return (
            0,
            f"{verb} knowledge topic '{note.slug}' ({note.scope}) at `{rel_display}`"
            f" (updated_at={note.updated_at}{commit_info}).",
        )

    def _run_delete(
        self,
        *,
        topic: str = "",
        reason: str = "",
        hard: bool = False,
        scope: str = "project",
    ) -> tuple[int, str]:
        if not isinstance(hard, bool):
            return 1, "Error: 'hard' must be a boolean."
        guard_err = _check_write_guards(self._provider, "delete", scope)
        if guard_err is not None:
            return 1, guard_err
        verb = "Delete" if hard else "Archive"
        denied = _check_confirmation(
            self._provider.active_env,
            "knowledge_delete",
            f"{verb} knowledge topic '{topic}' ({scope}): {reason}",
        )
        if denied is not None:
            return 1, denied
        assert self._provider.store is not None
        try:
            note = self._provider.store.archive_note(
                slug=topic,
                reason=reason,
                hard=hard,
                scope=scope,
            )
        except (ValueError, PermissionError, FileNotFoundError, OSError) as exc:
            return 1, f"Error: {exc}"

        if hard:
            return 0, f"Deleted knowledge topic '{note.slug}' ({note.scope})."
        rel_display = (
            f"{self._provider.config.knowledge_dir}/{self._provider.config.archive_subdir}/{note.slug}.md"
            if note.scope == "project"
            else str(note.path)
        )
        return (
            0,
            f"Archived knowledge topic '{note.slug}' ({note.scope}) to `{rel_display}`: "
            f"{note.archive_reason}",
        )

    def execute(
        self,
        action: str = "",
        topic: str = "",
        title: str = "",
        summary: str = "",
        content: str = "",
        paths: list[str] | None = None,
        tags: list[str] | None = None,
        scope: str = "project",
        reason: str = "",
        hard: bool = False,
        query: str = "",
        path: str | None = None,
        tag: str | None = None,
        include_archived: bool = False,
        limit: int | None = None,
    ) -> tuple[int, str]:
        if not isinstance(action, str):
            return 1, f"Error: 'action' must be one of {_VALID_ACTIONS}."
        act = action.strip().lower()
        if act == "search":
            return self._run_search(
                query=query,
                path=path,
                tag=tag,
                include_archived=include_archived,
                limit=limit,
            )
        if act == "save":
            return self._run_save(
                topic=topic,
                title=title,
                summary=summary,
                content=content,
                paths=paths,
                tags=tags,
                scope=scope,
            )
        if act == "delete":
            return self._run_delete(
                topic=topic,
                reason=reason,
                hard=hard,
                scope=scope,
            )
        return 1, f"Error: Unsupported action {action!r}. Expected one of {_VALID_ACTIONS}."


def _format_knowledge_action(args: dict[str, Any]) -> str:
    act = str(args.get("action") or "?").strip().lower()
    if act == "search":
        target = str(args.get("query") or "all").strip() or "all"
    elif act == "delete" and args.get("hard"):
        act = "delete (hard)"
        target = str(args.get("topic") or "?").strip()
    else:
        target = str(args.get("topic") or "?").strip()
    return f"● Knowledge {act} ({target})"


register_action_formatter("knowledge", _format_knowledge_action)
