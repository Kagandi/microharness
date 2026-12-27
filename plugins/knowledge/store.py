"""Pure-stdlib storage, frontmatter parsing, staleness checks, archival, and lexical search."""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plugins.knowledge.config import KnowledgeConfig

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_RESERVED_SLUGS: frozenset[str] = frozenset({"_archive", "archive", "agents", "index"})
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_./=:-]*", re.IGNORECASE)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private key block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "API secret key",
        re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "GitHub token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "AWS access key ID",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    ),
    (
        "Slack token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ),
    (
        "Bearer token literal",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}", re.IGNORECASE),
    ),
)
_FRONTMATTER_LIST_KEYS: frozenset[str] = frozenset({"tags", "paths"})
_YAML_SPECIAL_CHARS = (
    ":",
    "#",
    "[",
    "]",
    "{",
    "}",
    ",",
    "&",
    "*",
    "!",
    "|",
    ">",
    "%",
    "@",
    "`",
    '"',
    "'",
    "\\",
)


@dataclass(frozen=True)
class KnowledgeNote:
    """One repository knowledge topic loaded from Markdown with optional YAML frontmatter."""

    slug: str
    title: str
    summary: str
    content: str
    scope: str  # "project" | "global"
    path: Path
    tags: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    updated_at: str = ""
    last_verified_commit: str = ""
    archived: bool = False
    archived_at: str = ""
    archive_reason: str = ""


@dataclass(frozen=True)
class KnowledgeStatus:
    """A knowledge note paired with its dynamically computed freshness status."""

    note: KnowledgeNote
    status: str  # "active" | "needs_recheck" | "stale" | "archived"
    reason: str = ""


def validate_topic_slug(raw: Any) -> str:
    """Validates and normalizes a knowledge topic slug."""
    if not isinstance(raw, str):
        raise ValueError(f"Invalid knowledge topic slug {raw!r}: expected a string.")
    cleaned = raw.strip().lower()
    if cleaned.endswith(".md"):
        cleaned = cleaned[:-3]
    if not cleaned or not _SLUG_RE.match(cleaned):
        raise ValueError(
            f"Invalid topic slug {raw!r}. Use lowercase letters, digits, '_', or '-' (max 64 chars)."
        )
    if cleaned in _RESERVED_SLUGS:
        raise ValueError(f"Reserved topic slug '{cleaned}' cannot be used.")
    return cleaned


def detect_secret_leak(text: str) -> str | None:
    """Returns a descriptive label if ``text`` appears to contain a secret token, else None."""
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


def normalize_tags(raw_tags: Iterable[Any] | None, max_tags: int) -> tuple[str, ...]:
    """Normalizes, deduplicates, and bounds topic tags."""
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, (str, bytes)) or not isinstance(raw_tags, Iterable):
        raise ValueError("Expected 'tags' to be a list of strings, not a bare string.")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_tags:
        if not isinstance(item, str):
            raise ValueError(f"Invalid tag {item!r}: expected a string.")
        cleaned = item.strip().lower()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    if len(out) > max_tags:
        raise ValueError(f"Too many tags ({len(out)}); maximum allowed is {max_tags}.")
    return tuple(out)


def normalize_anchor_paths(
    raw_paths: Iterable[Any] | None,
    workspace_dir: Path | None,
    max_paths: int,
    *,
    require_existing: bool = False,
) -> tuple[str, ...]:
    """Validates and normalizes workspace-relative anchor paths."""
    if raw_paths is None:
        return ()
    if isinstance(raw_paths, (str, bytes)) or not isinstance(raw_paths, Iterable):
        raise ValueError("Expected 'paths' to be a list of strings, not a bare string.")
    resolved_ws = workspace_dir.resolve() if workspace_dir is not None else None
    out: list[str] = []
    seen: set[str] = set()
    missing: list[str] = []
    for item in raw_paths:
        if not isinstance(item, str):
            raise ValueError(f"Invalid anchor path {item!r}: expected a string.")
        raw_str = item.strip()
        if not raw_str:
            raise ValueError("Anchor paths must not contain empty strings.")
        normalized = raw_str.replace("\\", "/")
        if normalized.startswith("./"):
            normalized = normalized[2:]
        normalized = normalized.rstrip("/")
        if not normalized or normalized == ".":
            raise ValueError(f"Invalid anchor path {item!r}.")
        p = Path(normalized)
        if (
            raw_str.startswith(("/", "\\"))
            or p.is_absolute()
            or ".." in p.parts
            or ".git" in p.parts
        ):
            raise ValueError(
                f"Anchor path must stay inside the workspace (no '..'/'.git'): {item!r}"
            )
        posix = p.as_posix()
        if resolved_ws is not None:
            candidate = resolved_ws / p
            try:
                if candidate.is_symlink() and not candidate.resolve().is_relative_to(resolved_ws):
                    raise ValueError(f"Anchor path symlink escapes workspace: {item!r}")
                if not candidate.resolve().is_relative_to(resolved_ws):
                    raise ValueError(f"Anchor path resolves outside workspace: {item!r}")
            except OSError as exc:
                raise ValueError(f"Invalid anchor path {item!r}: {exc}") from exc
            if require_existing and not candidate.exists():
                missing.append(posix)
        if posix not in seen:
            seen.add(posix)
            out.append(posix)
    if missing:
        raise ValueError(
            f"Anchor path(s) do not exist in workspace: {', '.join(missing)}. "
            "Pass existing workspace-relative paths."
        )
    if len(out) > max_paths:
        raise ValueError(f"Too many anchor paths ({len(out)}); maximum allowed is {max_paths}.")
    return tuple(out)


def _unquote_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        quote = s[0]
        inner = s[1:-1]
        if quote == '"':
            return (
                inner.replace(r"\\", "\x00")
                .replace(r"\"", '"')
                .replace(r"\n", "\n")
                .replace(r"\t", "\t")
                .replace("\x00", "\\")
            )
        return inner.replace("''", "'")
    return re.sub(r"\s+#.*$", "", s).strip()


def _quote_yaml_scalar(value: str) -> str:
    cleaned = value.replace("\r\n", "\n").replace("\r", "\n")
    needs_quote = (
        not cleaned
        or cleaned != cleaned.strip()
        or "\n" in cleaned
        or cleaned[0] in ("'", '"', "-")
        or any(ch in cleaned for ch in _YAML_SPECIAL_CHARS)
        or cleaned.lower() in {"true", "false", "null", "none", "yes", "no", "on", "off"}
    )
    if not needs_quote:
        return cleaned
    escaped = (
        cleaned.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _split_frontmatter(text: str) -> tuple[list[str] | None, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text.strip()
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return lines[1:idx], "\n".join(lines[idx + 1 :]).strip()
    return None, text.strip()


def _parse_inline_list(raw: str) -> list[str]:
    inner = raw.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if quote == '"' and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            continue
        if ch == ",":
            token = _unquote_scalar("".join(buf))
            if token:
                items.append(token)
            buf = []
            continue
        buf.append(ch)
    token = _unquote_scalar("".join(buf))
    if token:
        items.append(token)
    return items


def _parse_frontmatter(lines: Sequence[str]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or line.startswith((" ", "\t")):
            i += 1
            continue
        key, sep, raw_val = stripped.partition(":")
        if not sep:
            i += 1
            continue
        key = key.strip().lower()
        val = raw_val.strip()
        if key in _FRONTMATTER_LIST_KEYS:
            if val.startswith("[") and val.endswith("]"):
                fields[key] = _parse_inline_list(val)
                i += 1
                continue
            if val:
                unquoted = _unquote_scalar(val)
                fields[key] = [p.strip() for p in unquoted.split(",") if p.strip()]
                i += 1
                continue
            items: list[str] = []
            j = i + 1
            while j < n:
                sub = lines[j]
                sub_stripped = sub.strip()
                if not sub_stripped or sub_stripped.startswith("#"):
                    j += 1
                    continue
                if sub_stripped.startswith("- "):
                    item = _unquote_scalar(sub_stripped[2:])
                    if item:
                        items.append(item)
                    j += 1
                    continue
                if sub.startswith((" ", "\t")) and ":" not in sub_stripped:
                    j += 1
                    continue
                break
            fields[key] = items
            i = j
            continue
        fields[key] = _unquote_scalar(val)
        i += 1
    return fields


def _first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def parse_knowledge_file(
    path: Path,
    *,
    scope: str,
    archived: bool = False,
) -> KnowledgeNote:
    """Reads and parses one Markdown knowledge file into a :class:`KnowledgeNote`."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    fm_lines, body = _split_frontmatter(raw)
    slug = path.stem.lower()
    if fm_lines is None:
        first = _first_nonempty_line(body)
        title = first.lstrip("#").strip() if first else slug
        summary = title
        return KnowledgeNote(
            slug=slug,
            title=title or slug,
            summary=summary or slug,
            content=body,
            scope=scope,
            path=path,
            archived=archived,
        )

    fields = _parse_frontmatter(fm_lines)
    first = _first_nonempty_line(body)
    fallback_title = first.lstrip("#").strip() if first else slug
    title = str(fields.get("title") or "").strip() or fallback_title or slug
    summary = str(fields.get("summary") or "").strip() or title
    raw_tags = fields.get("tags")
    tags = (
        tuple(str(t).strip().lower() for t in raw_tags if str(t).strip())
        if isinstance(raw_tags, list)
        else ()
    )
    raw_paths = fields.get("paths")
    paths = (
        tuple(str(p).strip().replace("\\", "/") for p in raw_paths if str(p).strip())
        if isinstance(raw_paths, list)
        else ()
    )
    return KnowledgeNote(
        slug=slug,
        title=title,
        summary=summary,
        content=body,
        scope=scope,
        path=path,
        tags=tags,
        paths=paths,
        updated_at=str(fields.get("updated_at") or "").strip(),
        last_verified_commit=str(fields.get("last_verified_commit") or "").strip(),
        archived=archived,
        archived_at=str(fields.get("archived_at") or "").strip(),
        archive_reason=str(fields.get("archive_reason") or "").strip(),
    )


def serialize_knowledge_note(note: KnowledgeNote) -> str:
    """Serializes a :class:`KnowledgeNote` with deterministic YAML frontmatter key order."""
    lines = [
        "---",
        f"title: {_quote_yaml_scalar(note.title)}",
        f"summary: {_quote_yaml_scalar(note.summary)}",
        f"tags: [{', '.join(_quote_yaml_scalar(t) for t in note.tags)}]",
        f"paths: [{', '.join(_quote_yaml_scalar(p) for p in note.paths)}]",
        f"updated_at: {_quote_yaml_scalar(note.updated_at)}",
        f"last_verified_commit: {_quote_yaml_scalar(note.last_verified_commit)}",
    ]
    if note.archived:
        lines.append(f"archived_at: {_quote_yaml_scalar(note.archived_at)}")
        lines.append(f"archive_reason: {_quote_yaml_scalar(note.archive_reason)}")
    lines.append("---")
    body = note.content.strip()
    return "\n".join(lines) + f"\n\n{body}\n" if body else "\n".join(lines) + "\n"


def _atomic_write_text(target: Path, text: str, *, root_dir: Path) -> None:
    root_resolved = root_dir.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    parent_resolved = target.parent.resolve()
    if not parent_resolved.is_relative_to(root_resolved):
        raise PermissionError(f"Refusing to write outside knowledge directory: {target}")
    if target.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink in knowledge directory: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(parent_resolved),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def get_git_head_short(workspace_dir: Path, timeout: float) -> str:
    """Returns the short HEAD commit SHA for ``workspace_dir``, or ``''`` outside git."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(workspace_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if res.returncode != 0:
        return ""
    return res.stdout.strip()


def check_git_paths_since(
    workspace_dir: Path,
    commit: str,
    paths: Sequence[str],
    timeout: float,
) -> tuple[str, tuple[str, ...]]:
    """Checks anchored path drift since ``commit`` against ``HEAD``.

    Returns ``(state, changed_paths)`` where ``state`` is one of:
    - ``"changed"``: ``commit`` is reachable and one or more anchored paths changed.
    - ``"unchanged"``: ``commit`` is reachable and none of the anchored paths changed.
    - ``"commit_missing"``: ``HEAD`` resolves in a git repo, but ``commit`` is unreachable.
    - ``"unavailable"``: not a git repo, empty inputs, or git execution error.
    """
    if not commit or not paths:
        return "unavailable", ()
    try:
        res = subprocess.run(
            ["git", "diff", "--name-only", f"{commit}..HEAD", "--", *paths],
            cwd=str(workspace_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable", ()
    if res.returncode == 0:
        changed = tuple(line.strip() for line in res.stdout.splitlines() if line.strip())
        return ("changed", changed) if changed else ("unchanged", ())
    try:
        head_res = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=str(workspace_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable", ()
    if head_res.returncode == 0:
        return "commit_missing", ()
    return "unavailable", ()


def git_paths_changed_since(
    workspace_dir: Path,
    commit: str,
    paths: Sequence[str],
    timeout: float,
) -> tuple[str, ...]:
    """Returns anchored paths modified between ``commit`` and ``HEAD``, or ``()`` on error."""
    state, changed = check_git_paths_since(workspace_dir, commit, paths, timeout)
    return changed if state == "changed" else ()


def _parse_iso_date(raw: str) -> dt.date | None:
    text = raw.strip()
    if len(text) >= 10:
        text = text[:10]
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        return None


def assess_note_staleness(
    note: KnowledgeNote,
    *,
    workspace_dir: Path,
    config: KnowledgeConfig,
    today: dt.date | None = None,
) -> KnowledgeStatus:
    """Evaluates freshness of ``note`` purely in memory (zero disk writes)."""
    if note.archived:
        return KnowledgeStatus(note=note, status="archived", reason=note.archive_reason)

    current_day = today or dt.date.today()
    if note.scope == "project" and note.paths:
        resolved_ws = workspace_dir.resolve()
        missing: list[str] = []
        existing: list[str] = []
        for rel in note.paths:
            candidate = resolved_ws / rel
            try:
                target = candidate.resolve()
                inside = target.is_relative_to(resolved_ws)
            except OSError:
                inside = False
                target = candidate
            if inside and target.exists():
                existing.append(rel)
            else:
                missing.append(rel)

        if not existing:
            return KnowledgeStatus(
                note=note,
                status="stale",
                reason="all anchored paths deleted",
            )
        if missing:
            return KnowledgeStatus(
                note=note,
                status="needs_recheck",
                reason=f"missing anchored path(s): {', '.join(missing[:3])}",
            )
        if note.last_verified_commit:
            git_state, changed = check_git_paths_since(
                resolved_ws,
                note.last_verified_commit,
                existing,
                config.git_timeout,
            )
            if git_state == "changed":
                return KnowledgeStatus(
                    note=note,
                    status="needs_recheck",
                    reason=(
                        f"anchored file(s) changed since {note.last_verified_commit}: "
                        f"{', '.join(changed[:3])}"
                    ),
                )
            if git_state == "commit_missing":
                return KnowledgeStatus(
                    note=note,
                    status="needs_recheck",
                    reason=(
                        f"last_verified_commit {note.last_verified_commit} not found in git history"
                    ),
                )

    if config.stale_after_days > 0 and note.updated_at:
        updated_date = _parse_iso_date(note.updated_at)
        if updated_date is not None and (current_day - updated_date).days > config.stale_after_days:
            return KnowledgeStatus(
                note=note,
                status="needs_recheck",
                reason=f"unverified for >{config.stale_after_days}d",
            )

    return KnowledgeStatus(note=note, status="active")


def _tokenize_search(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class KnowledgeStore:
    """File-backed store managing project/global knowledge notes and their archive."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        config: KnowledgeConfig,
        global_knowledge_dir: Path | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.config = config
        self.project_dir = self.workspace_dir / config.knowledge_dir
        self.project_archive_dir = self.project_dir / config.archive_subdir
        self.global_dir = (
            Path(global_knowledge_dir).resolve() if global_knowledge_dir is not None else None
        )
        self.global_archive_dir = (
            self.global_dir / config.archive_subdir if self.global_dir is not None else None
        )

    def _scope_dirs(self, scope: str) -> tuple[Path, Path]:
        if scope == "project":
            if self.project_dir.is_symlink() or not self.project_dir.resolve().is_relative_to(
                self.workspace_dir
            ):
                raise PermissionError(
                    "Access denied: project knowledge directory escapes the workspace."
                )
            if (
                self.project_archive_dir.is_symlink()
                or not self.project_archive_dir.resolve().is_relative_to(self.project_dir.resolve())
            ):
                raise PermissionError(
                    "Access denied: project knowledge archive directory escapes the knowledge directory."
                )
            return self.project_dir, self.project_archive_dir
        if scope == "global":
            if self.global_dir is None or self.global_archive_dir is None:
                raise PermissionError("Global knowledge store is disabled.")
            if (
                self.global_archive_dir.is_symlink()
                or not self.global_archive_dir.resolve().is_relative_to(self.global_dir.resolve())
            ):
                raise PermissionError(
                    "Access denied: global knowledge archive directory escapes the knowledge directory."
                )
            return self.global_dir, self.global_archive_dir
        raise ValueError(f"Unsupported scope '{scope}'. Expected 'project' or 'global'.")

    @staticmethod
    def _is_safe_note_path(path: Path, root_dir: Path) -> bool:
        try:
            if path.is_symlink() or not path.is_file():
                return False
            return path.resolve().is_relative_to(root_dir.resolve())
        except OSError:
            return False

    def _scan_dir(
        self,
        folder: Path | None,
        *,
        scope: str,
        archived: bool,
    ) -> dict[str, KnowledgeNote]:
        if folder is None or not folder.is_dir():
            return {}
        try:
            root_resolved = folder.resolve()
        except OSError:
            return {}
        notes: dict[str, KnowledgeNote] = {}
        for entry in sorted(folder.glob("*.md")):
            if not self._is_safe_note_path(entry, root_resolved):
                continue
            try:
                note = parse_knowledge_file(entry, scope=scope, archived=archived)
            except OSError:
                continue
            if note.slug in _RESERVED_SLUGS or not _SLUG_RE.match(note.slug):
                continue
            notes[note.slug] = note
        return notes

    def _archive_note_object(
        self,
        note: KnowledgeNote,
        *,
        reason: str,
        today: dt.date,
    ) -> KnowledgeNote:
        base_dir, archive_dir = self._scope_dirs(note.scope)
        archived_note = KnowledgeNote(
            slug=note.slug,
            title=note.title,
            summary=note.summary,
            content=note.content,
            scope=note.scope,
            path=archive_dir / f"{note.slug}.md",
            tags=note.tags,
            paths=note.paths,
            updated_at=note.updated_at,
            last_verified_commit=note.last_verified_commit,
            archived=True,
            archived_at=today.isoformat(),
            archive_reason=reason,
        )
        _atomic_write_text(
            archived_note.path,
            serialize_knowledge_note(archived_note),
            root_dir=base_dir,
        )
        if note.path.exists() and not note.path.is_symlink():
            note.path.unlink()
        return archived_note

    def load_statuses(
        self,
        *,
        include_archived: bool = False,
        auto_archive_dead: bool = False,
        today: dt.date | None = None,
    ) -> list[KnowledgeStatus]:
        """Loads notes, computes freshness statuses, and optionally auto-archives dead anchors."""
        current_day = today or dt.date.today()
        active_by_slug: dict[str, KnowledgeNote] = {}
        if self.global_dir is not None:
            active_by_slug.update(self._scan_dir(self.global_dir, scope="global", archived=False))
        if not self.project_dir.is_symlink() and self.project_dir.resolve().is_relative_to(
            self.workspace_dir
        ):
            active_by_slug.update(self._scan_dir(self.project_dir, scope="project", archived=False))

        active_statuses: list[KnowledgeStatus] = []
        archived_statuses: list[KnowledgeStatus] = []

        for note in active_by_slug.values():
            ks = assess_note_staleness(
                note,
                workspace_dir=self.workspace_dir,
                config=self.config,
                today=current_day,
            )
            if auto_archive_dead and note.scope == "project" and ks.status == "stale":
                archived_note = self._archive_note_object(
                    note,
                    reason=ks.reason or "all anchored paths deleted",
                    today=current_day,
                )
                if include_archived:
                    archived_statuses.append(
                        KnowledgeStatus(
                            note=archived_note,
                            status="archived",
                            reason=archived_note.archive_reason,
                        )
                    )
                continue
            active_statuses.append(ks)

        active_statuses.sort(key=lambda s: (0 if s.note.scope == "project" else 1, s.note.slug))

        if include_archived:
            arch_by_slug: dict[str, KnowledgeNote] = {}
            if (
                self.global_dir is not None
                and self.global_archive_dir is not None
                and not self.global_archive_dir.is_symlink()
                and self.global_archive_dir.resolve().is_relative_to(self.global_dir.resolve())
            ):
                arch_by_slug.update(
                    self._scan_dir(self.global_archive_dir, scope="global", archived=True)
                )
            if (
                not self.project_dir.is_symlink()
                and self.project_dir.resolve().is_relative_to(self.workspace_dir)
                and not self.project_archive_dir.is_symlink()
                and self.project_archive_dir.resolve().is_relative_to(self.project_dir.resolve())
            ):
                arch_by_slug.update(
                    self._scan_dir(self.project_archive_dir, scope="project", archived=True)
                )
            seen_archived = {s.note.slug for s in archived_statuses}
            for note in arch_by_slug.values():
                if note.slug in seen_archived:
                    continue
                archived_statuses.append(
                    KnowledgeStatus(note=note, status="archived", reason=note.archive_reason)
                )
            archived_statuses.sort(
                key=lambda s: (0 if s.note.scope == "project" else 1, s.note.slug)
            )

        return active_statuses + archived_statuses

    def read_note(
        self,
        slug: str,
        *,
        include_archived: bool = False,
        env: Any = None,
        today: dt.date | None = None,
    ) -> KnowledgeStatus:
        """Reads a single topic by slug with read-path sandboxing and zero disk mutation."""
        clean_slug = validate_topic_slug(slug)
        candidates: list[tuple[str, bool, Path, Path]] = [
            ("project", False, self.project_dir, self.project_dir / f"{clean_slug}.md"),
        ]
        if self.global_dir is not None:
            candidates.append(
                ("global", False, self.global_dir, self.global_dir / f"{clean_slug}.md")
            )
        if include_archived:
            candidates.append(
                (
                    "project",
                    True,
                    self.project_archive_dir,
                    self.project_archive_dir / f"{clean_slug}.md",
                )
            )
            if self.global_archive_dir is not None:
                candidates.append(
                    (
                        "global",
                        True,
                        self.global_archive_dir,
                        self.global_archive_dir / f"{clean_slug}.md",
                    )
                )

        for scope, archived, root_dir, candidate in candidates:
            if not (candidate.exists() or candidate.is_symlink()):
                continue
            scope_boundary = self.workspace_dir if scope == "project" else self.global_dir
            if scope_boundary is None:
                continue
            if root_dir.is_symlink() or not root_dir.resolve().is_relative_to(
                scope_boundary.resolve()
            ):
                raise PermissionError(
                    f"Access denied: knowledge store directory for '{clean_slug}' escapes its boundary."
                )
            if scope == "project" and (
                self.project_dir.is_symlink()
                or not self.project_dir.resolve().is_relative_to(self.workspace_dir)
            ):
                raise PermissionError(
                    f"Access denied: project knowledge directory for '{clean_slug}' escapes workspace."
                )
            if candidate.is_symlink():
                raise PermissionError(
                    f"Access denied: knowledge topic '{clean_slug}' is a symlink."
                )
            root_resolved = root_dir.resolve()
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root_resolved):
                raise PermissionError(
                    f"Access denied: knowledge topic '{clean_slug}' escapes its store directory."
                )
            if env is not None:
                resolve_read = getattr(env, "resolve_read_path", None)
                if callable(resolve_read):
                    checked = resolve_read(str(candidate))
                    if not Path(checked).resolve().is_relative_to(root_resolved):
                        raise PermissionError(
                            f"Access denied: knowledge topic '{clean_slug}' escapes its store directory."
                        )
            note = parse_knowledge_file(resolved, scope=scope, archived=archived)
            return assess_note_staleness(
                note,
                workspace_dir=self.workspace_dir,
                config=self.config,
                today=today,
            )

        hint = "" if include_archived else " (pass include_archived=true to check _archive/)"
        raise FileNotFoundError(f"Knowledge topic '{clean_slug}' not found{hint}.")

    def _oldest_slug_hint(self, notes: dict[str, KnowledgeNote], today: dt.date) -> str:
        ranked: list[tuple[int, str, str, str]] = []
        for note in notes.values():
            ks = assess_note_staleness(
                note,
                workspace_dir=self.workspace_dir,
                config=self.config,
                today=today,
            )
            priority = 0 if ks.status == "stale" else (1 if ks.status == "needs_recheck" else 2)
            ranked.append((priority, note.updated_at or "0000-00-00", note.slug, ks.status))
        ranked.sort()
        return ", ".join(f"{slug} ({date}, {status})" for _, date, slug, status in ranked[:5])

    def save_note(
        self,
        *,
        slug: str,
        title: str,
        summary: str,
        content: str,
        paths: Iterable[Any] | None = None,
        tags: Iterable[Any] | None = None,
        scope: str = "project",
        require_existing_paths: bool = True,
        today: dt.date | None = None,
    ) -> tuple[KnowledgeNote, bool]:
        """Creates or updates a knowledge topic (upsert-by-slug) with admission guards."""
        clean_slug = validate_topic_slug(slug)
        clean_title = title.strip() if isinstance(title, str) else ""
        clean_summary = " ".join(summary.split()) if isinstance(summary, str) else ""
        clean_content = content.strip() if isinstance(content, str) else ""

        if not clean_title:
            raise ValueError("Knowledge topic 'title' must be a non-empty string.")
        if not clean_summary:
            raise ValueError("Knowledge topic 'summary' must be a non-empty string.")
        if not clean_content:
            raise ValueError("Knowledge topic 'content' must be a non-empty string.")
        if len(clean_summary) > self.config.max_summary_chars:
            raise ValueError(
                f"Summary too long ({len(clean_summary)} chars; max {self.config.max_summary_chars})."
            )
        if len(clean_content) > self.config.max_topic_chars:
            raise ValueError(
                f"Content too long ({len(clean_content)} chars; max {self.config.max_topic_chars}). "
                "Keep topics concise and focused."
            )

        secret_hit = detect_secret_leak(f"{clean_title}\n{clean_summary}\n{clean_content}")
        if secret_hit is not None:
            raise ValueError(
                f"Refusing to save knowledge topic '{clean_slug}': detected possible {secret_hit}."
            )

        norm_tags = normalize_tags(tags, self.config.max_tags_per_topic)
        norm_paths = normalize_anchor_paths(
            paths,
            self.workspace_dir if scope == "project" else None,
            self.config.max_paths_per_topic,
            require_existing=(require_existing_paths and scope == "project"),
        )

        base_dir, archive_dir = self._scope_dirs(scope)
        current_day = today or dt.date.today()
        existing = self._scan_dir(base_dir, scope=scope, archived=False)
        created = clean_slug not in existing
        if created and len(existing) >= self.config.max_topics:
            candidates = self._oldest_slug_hint(existing, current_day)
            raise ValueError(
                f"Knowledge topic limit reached ({len(existing)}/{self.config.max_topics} in {scope} scope). "
                f"Consolidate into an existing topic or archive one first via knowledge_delete. "
                f"Oldest/stalest: {candidates}."
            )

        commit = (
            get_git_head_short(self.workspace_dir, self.config.git_timeout)
            if scope == "project"
            else ""
        )
        target_path = base_dir / f"{clean_slug}.md"
        note = KnowledgeNote(
            slug=clean_slug,
            title=clean_title,
            summary=clean_summary,
            content=clean_content,
            scope=scope,
            path=target_path,
            tags=norm_tags,
            paths=norm_paths,
            updated_at=current_day.isoformat(),
            last_verified_commit=commit,
            archived=False,
        )
        _atomic_write_text(target_path, serialize_knowledge_note(note), root_dir=base_dir)

        stale_archive = archive_dir / f"{clean_slug}.md"
        if stale_archive.exists() and not stale_archive.is_symlink():
            stale_archive.unlink()

        return note, created

    def archive_note(
        self,
        slug: str,
        *,
        reason: str,
        hard: bool = False,
        scope: str = "project",
        today: dt.date | None = None,
    ) -> KnowledgeNote:
        """Soft-archives (or permanently deletes when ``hard=True``) an active topic."""
        clean_slug = validate_topic_slug(slug)
        clean_reason = " ".join(reason.split()) if isinstance(reason, str) else ""
        if not clean_reason:
            raise ValueError("Archiving or deleting a topic requires a non-empty 'reason'.")

        base_dir, _ = self._scope_dirs(scope)
        active = self._scan_dir(base_dir, scope=scope, archived=False)
        note = active.get(clean_slug)
        if note is None:
            raise FileNotFoundError(f"Active {scope} knowledge topic '{clean_slug}' not found.")
        if hard:
            if note.path.exists() and not note.path.is_symlink():
                note.path.unlink()
            return note
        return self._archive_note_object(note, reason=clean_reason, today=today or dt.date.today())

    def restore_note(
        self,
        slug: str,
        *,
        scope: str = "project",
        today: dt.date | None = None,
    ) -> KnowledgeNote:
        """Restores an archived topic back into active knowledge storage."""
        clean_slug = validate_topic_slug(slug)
        base_dir, archive_dir = self._scope_dirs(scope)
        archived_notes = self._scan_dir(archive_dir, scope=scope, archived=True)
        note = archived_notes.get(clean_slug)
        if note is None:
            raise FileNotFoundError(f"Archived {scope} knowledge topic '{clean_slug}' not found.")
        restored, _ = self.save_note(
            slug=note.slug,
            title=note.title,
            summary=note.summary,
            content=note.content,
            paths=note.paths,
            tags=note.tags,
            scope=scope,
            require_existing_paths=False,
            today=today,
        )
        if note.path.exists() and not note.path.is_symlink():
            note.path.unlink()
        return restored

    def search_notes(
        self,
        *,
        query: str = "",
        path_filter: str | None = None,
        tag: str | None = None,
        include_archived: bool = False,
        limit: int | None = None,
        today: dt.date | None = None,
    ) -> list[tuple[KnowledgeStatus, float]]:
        """Performs pure-stdlib lexical, tag, and anchored-path search over knowledge notes."""
        statuses = self.load_statuses(
            include_archived=include_archived,
            auto_archive_dead=False,
            today=today,
        )
        max_results = self.config.max_search_results if limit is None else max(1, int(limit))
        norm_tag = tag.strip().lower() if isinstance(tag, str) and tag.strip() else ""
        norm_path = (
            path_filter.strip().replace("\\", "/").lstrip("./").lower()
            if isinstance(path_filter, str) and path_filter.strip()
            else ""
        )
        raw_query = query.strip().lower() if isinstance(query, str) else ""
        query_tokens = list(dict.fromkeys(_tokenize_search(raw_query)))

        matches: list[tuple[KnowledgeStatus, float]] = []
        for ks in statuses:
            note = ks.note
            if norm_tag and norm_tag not in note.tags:
                continue
            if norm_path and not any(
                norm_path in p.lower() or p.lower().startswith(norm_path) for p in note.paths
            ):
                continue

            if not raw_query:
                matches.append((ks, 0.0))
                continue

            score = 0.0
            slug_lower = note.slug.lower()
            title_lower = note.title.lower()
            summary_lower = note.summary.lower()
            body_lower = note.content.lower()
            tags_lower = " ".join(note.tags)
            paths_lower = " ".join(p.lower() for p in note.paths)

            if raw_query == slug_lower:
                score += 10.0
            elif raw_query in slug_lower:
                score += 6.0
            if raw_query in title_lower or raw_query in summary_lower or raw_query in body_lower:
                score += 6.0
            if raw_query in paths_lower:
                score += 4.0

            title_summary_tokens = set(_tokenize_search(f"{note.slug} {note.title} {note.summary}"))
            body_tokens = set(_tokenize_search(note.content))
            tag_tokens = set(note.tags) | set(_tokenize_search(tags_lower))
            path_tokens = set(_tokenize_search(paths_lower))

            for tok in query_tokens:
                if tok in tag_tokens:
                    score += 4.0
                if tok in path_tokens or any(tok in p.lower() for p in note.paths):
                    score += 4.0
                if tok in title_summary_tokens or tok in slug_lower:
                    score += 3.0
                if tok in body_tokens or tok in body_lower:
                    score += 1.0

            if score > 0.0:
                matches.append((ks, score))

        if raw_query:
            matches.sort(
                key=lambda item: (
                    -item[1],
                    1 if item[0].note.archived else 0,
                    0 if item[0].note.scope == "project" else 1,
                    item[0].note.slug,
                )
            )
        return matches[:max_results]

    def render_index(
        self,
        statuses: Sequence[KnowledgeStatus],
        *,
        writes_allowed: bool,
    ) -> str:
        """Renders a deterministic, strictly bounded 1-line-per-topic system prompt index."""
        visible = [s for s in statuses if s.status != "archived"]
        header = f"--- Repository Knowledge ({self.config.knowledge_dir}/) ---"
        if not visible:
            if not writes_allowed:
                return ""
            return (
                f"{header}\n"
                "No topics saved yet. Call `knowledge(action='save', ...)` ONLY for: "
                "(1) user preferences, (2) short verified recipes for bigger solved problems, "
                "(3) resolved failures and how they were fixed, (4) infra/build/env/test quirks, or "
                "(5) confirmed business logic/unwritten domain terms. Never summarize easily greppable "
                "code, and never save unverified guesses, unresolved diffs, transcripts, or secrets."
            )

        tip = (
            "Tip: `read_file` if needed; only save/delete on changed facts or verified non-greppable "
            "lessons (no save churn, guesses, or greppable summaries)."
        )
        max_topics = self.config.max_index_topics
        max_chars = self.config.max_index_chars

        lines: list[str] = [header]
        shown = 0
        total = len(visible)
        for idx, ks in enumerate(visible):
            if shown >= max_topics:
                break
            note = ks.note
            tag = ""
            if ks.status == "needs_recheck":
                tag = " (needs-recheck)"
            elif ks.status == "stale":
                tag = " (stale)"
            read_path = (
                f"{self.config.knowledge_dir}/{note.slug}.md"
                if note.scope == "project"
                else str(note.path)
            )
            read_suffix = f" (read `{read_path}`)"
            paths_suffix = f" [paths: {', '.join(note.paths[:3])}]" if note.paths else ""
            entry = f"- [{note.scope}] {note.slug}{tag}: {note.summary}{read_suffix}{paths_suffix}"
            remaining_after = total - (idx + 1)
            overflow_line = (
                f"- ... (+{remaining_after} more topics; use `knowledge(action='search')`)"
                if remaining_after > 0
                else ""
            )
            reserve = len("\n" + tip) + (len("\n" + overflow_line) if overflow_line else 0)
            candidate_len = len("\n".join(lines)) + 1 + len(entry) + reserve
            if candidate_len > max_chars:
                if shown > 0:
                    break
                # First drop [paths: ...], then (read ...), then truncate cleanly.
                entry_no_paths = f"- [{note.scope}] {note.slug}{tag}: {note.summary}{read_suffix}"
                entry_plain = f"- [{note.scope}] {note.slug}{tag}: {note.summary}"
                if len("\n".join(lines)) + 1 + len(entry_no_paths) + reserve <= max_chars:
                    entry = entry_no_paths
                elif len("\n".join(lines)) + 1 + len(entry_plain) + reserve <= max_chars:
                    entry = entry_plain
                else:
                    available = max_chars - (len("\n".join(lines)) + 1 + reserve)
                    if available >= 4:
                        entry = entry_plain[: available - 3].rstrip() + "..."
                    else:
                        entry = entry_plain[: max(16, available)] + "..."
            lines.append(entry)
            shown += 1

        omitted = total - shown
        if omitted > 0:
            lines.append(f"- ... (+{omitted} more topics; use `knowledge(action='search')`)")
        lines.append(tip)
        return "\n".join(lines)
