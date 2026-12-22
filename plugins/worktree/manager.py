"""Git worktree provisioning, .worktreeinclude copying, patch capture, and teardown."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import threading
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.environment import (
    ContainerEnvironment,
    Environment,
    GuardedEnvironment,
    is_read_only_environment,
)
from core.tools import Tool
from plugins.worktree.config import WorktreeConfig

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_UNWRAP_DEPTH = 16


def _sanitize_token(value: str, fallback: str) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("-", (value or "").strip()).strip("-.")
    return cleaned or fallback


def _unwrap_env(env: Any) -> Any:
    """Unwraps ``GuardedEnvironment`` layers to retrieve the base execution environment."""
    seen: set[int] = set()
    cur = env
    for _ in range(_MAX_UNWRAP_DEPTH):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, GuardedEnvironment):
            cur = cur._inner
            continue
        break
    return cur


def _run_git(
    args: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Executes a git command directly without shell expansion."""
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _run_git_bytes(
    args: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Executes a git command preserving raw stdout/stderr/stdin bytes (safe for non-UTF-8 diffs)."""
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def _probe_git_repo(workspace_dir: Path, *, timeout: float) -> tuple[Path, str] | None:
    """Returns ``(repo_root, head_commit)`` when ``workspace_dir`` is in a git repo with HEAD."""
    try:
        inside = _run_git(
            ["rev-parse", "--is-inside-work-tree"], cwd=workspace_dir, timeout=timeout
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return None
        top = _run_git(["rev-parse", "--show-toplevel"], cwd=workspace_dir, timeout=timeout)
        if top.returncode != 0 or not top.stdout.strip():
            return None
        head = _run_git(["rev-parse", "--verify", "HEAD"], cwd=workspace_dir, timeout=timeout)
        if head.returncode != 0 or not head.stdout.strip():
            return None
        return Path(top.stdout.strip()).resolve(), head.stdout.strip()
    except Exception:
        return None


def parse_worktreeinclude(repo_root: Path, include_file: str) -> list[str]:
    """Parses non-comment patterns from ``.worktreeinclude``, validating safety."""
    if not include_file:
        return []
    inc_path = Path(include_file)
    if inc_path.is_absolute() or ".." in inc_path.parts:
        raise ValueError(f"Invalid worktree include file path: {include_file!r}.")
    full_path = repo_root / inc_path
    if not full_path.exists():
        return []
    resolved = full_path.resolve()
    if not resolved.is_relative_to(repo_root) or not resolved.is_file():
        raise ValueError(
            f"Worktree include file '{include_file}' must be a regular file inside the repository."
        )

    patterns: list[str] = []
    for raw_line in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("/", "\\")) or Path(line).is_absolute():
            raise ValueError(
                f"Unsafe .worktreeinclude pattern {line!r}: absolute paths are not allowed."
            )
        normalized = line.replace("\\", "/")
        while normalized.startswith("./"):
            normalized = normalized[2:]
        parts = Path(normalized).parts
        if not parts or ".." in parts:
            raise ValueError(
                f"Unsafe .worktreeinclude pattern {line!r}: parent traversal is not allowed."
            )
        if parts[0] == ".git":
            raise ValueError(
                f"Unsafe .worktreeinclude pattern {line!r}: copying .git contents is not allowed."
            )
        patterns.append(normalized.rstrip("/"))
    return patterns


def _copy_worktree_includes(
    repo_root: Path,
    worktree_root: Path,
    *,
    include_file: str,
    max_files: int,
    max_bytes: int,
) -> tuple[str, ...]:
    """Copies files matching ``.worktreeinclude`` from ``repo_root`` into ``worktree_root``.

    Existing tracked files in ``worktree_root`` are never overwritten. Returns the
    tuple of copied relative POSIX paths so patch capture can exclude them even if
    they are not listed in ``.gitignore``.
    """
    patterns = parse_worktreeinclude(repo_root, include_file)
    if not patterns:
        return ()

    candidates: list[Path] = []
    seen_rel: set[str] = set()

    def _collect(path: Path) -> None:
        if path.is_symlink():
            try:
                target = path.resolve()
            except OSError:
                return
            if not target.is_relative_to(repo_root):
                return
            if not target.exists():
                return
        resolved = path.resolve()
        if not resolved.is_relative_to(repo_root):
            return
        try:
            rel = resolved.relative_to(repo_root)
        except ValueError:
            return
        if not rel.parts or rel.parts[0] == ".git":
            return
        if resolved.is_dir():
            for child in sorted(resolved.rglob("*")):
                if child.is_dir():
                    continue
                _collect(child)
            return
        if not resolved.is_file():
            return
        rel_posix = rel.as_posix()
        if rel_posix not in seen_rel:
            seen_rel.add(rel_posix)
            candidates.append(resolved)

    for pattern in patterns:
        has_magic = any(ch in pattern for ch in "*?[")
        if has_magic:
            for match in sorted(repo_root.glob(pattern)):
                _collect(match)
        else:
            target = repo_root / pattern
            if target.exists():
                _collect(target)

    copied: list[str] = []
    total_bytes = 0
    for src in candidates:
        rel = src.relative_to(repo_root)
        dst = (worktree_root / rel).resolve()
        if not dst.is_relative_to(worktree_root):
            raise ValueError(f"Worktree include destination escapes worktree: '{rel.as_posix()}'.")
        if dst.exists():
            # Never overwrite tracked files already checked out in the worktree.
            continue
        size = src.stat().st_size
        if len(copied) + 1 > max_files:
            raise RuntimeError(
                f".worktreeinclude copy exceeded worktree_copy_max_files ({max_files})."
            )
        if total_bytes + size > max_bytes:
            raise RuntimeError(
                f".worktreeinclude copy exceeded worktree_copy_max_bytes ({max_bytes} bytes)."
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total_bytes += size
        copied.append(rel.as_posix())

    return tuple(copied)


def _capture_worktree_patch(
    worktree_root: Path,
    *,
    base_commit: str,
    include_untracked: bool,
    excluded_rel_paths: frozenset[str],
    timeout: float,
) -> tuple[bytes, str]:
    """Captures ``(patch_bytes, diff_stat)`` relative to ``base_commit`` without lossy decoding."""
    untracked: list[str] = []
    if include_untracked:
        ls_res = _run_git(
            ["ls-files", "--others", "--exclude-standard", "-z"],
            cwd=worktree_root,
            timeout=timeout,
        )
        if ls_res.returncode == 0 and ls_res.stdout:
            for entry in ls_res.stdout.split("\0"):
                if not entry:
                    continue
                norm = entry.replace("\\", "/")
                if norm in excluded_rel_paths or norm.startswith(".logs/"):
                    continue
                untracked.append(entry)

    added_intent = False
    try:
        if untracked:
            add_res = _run_git(["add", "-N", "--", *untracked], cwd=worktree_root, timeout=timeout)
            added_intent = add_res.returncode == 0
        diff_res = _run_git_bytes(
            ["diff", "--binary", base_commit],
            cwd=worktree_root,
            timeout=timeout,
        )
        if diff_res.returncode != 0:
            err_text = diff_res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git diff failed in worktree '{worktree_root}': {err_text}")
        patch_bytes = diff_res.stdout
        if patch_bytes and not patch_bytes.endswith(b"\n"):
            patch_bytes += b"\n"
        stat_text = ""
        if patch_bytes.strip():
            stat_res = _run_git(
                ["diff", "--stat", base_commit],
                cwd=worktree_root,
                timeout=timeout,
            )
            if stat_res.returncode == 0:
                stat_text = stat_res.stdout.strip()
        return patch_bytes, stat_text
    finally:
        if added_intent and untracked:
            _run_git(["reset", "-q", "--", *untracked], cwd=worktree_root, timeout=timeout)


def _write_patch_atomic(patch_path: Path, content: bytes) -> None:
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = patch_path.with_name(f".{patch_path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp_path.write_bytes(content)
    os.replace(tmp_path, patch_path)


def _parse_numstat_paths(numstat_output: str) -> tuple[str, ...]:
    paths: list[str] = []
    for line in numstat_output.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            paths.append(parts[2].strip())
    return tuple(paths)


def _truncate_preview(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: max(0, limit - 3)]}..."


class WorktreeHandle:
    """Active isolated git worktree handle implementing ``SubagentWorkspaceHandle``."""

    def __init__(
        self,
        manager: WorktreeManager,
        *,
        worktree_id: str,
        agent: str,
        repo_root: Path,
        worktree_root: Path,
        branch: str,
        base_commit: str,
        env: Environment,
        copied_files: tuple[str, ...] = (),
        run_dir: Path | None = None,
    ):
        self._manager = manager
        self.worktree_id = worktree_id
        self.agent = agent
        self.repo_root = repo_root
        self.worktree_root = worktree_root
        self.branch = branch
        self.base_commit = base_commit
        self.env = env
        self.copied_files = copied_files
        self.run_dir = run_dir
        self.patch_path: Path | None = None
        self.patch_diff_bytes: bytes = b""
        self.patch_diff: str = ""
        self.diff_stat: str = ""
        self.verify_passed: bool | None = None
        self.verify_output: str = ""
        self.applied: bool = False
        self.applied_files: tuple[str, ...] = ()
        self._clean_lock = threading.Lock()
        self._cleaned = False

    def finish(
        self,
        *,
        succeeded: bool,
        exit_code: int,
        run_dir: Any = None,
    ) -> tuple[int, str]:
        """Runs optional verification, captures ``patch.diff``, and optionally applies on success."""
        cfg = self._manager.config
        effective_run_dir = Path(run_dir).resolve() if run_dir is not None else self.run_dir
        effective_exit = exit_code
        lines: list[str] = [f"[Worktree: {self.branch}]"]
        if self.copied_files:
            lines.append(f"Included via {cfg.include_file}: {len(self.copied_files)} file(s)")

        # 1. Optional post-run verification inside the isolated worktree (before patch capture/apply)
        verify_ok = True
        if cfg.verify_command and succeeded:
            v_code, v_out = self.env.execute_bash(cfg.verify_command, timeout=cfg.verify_timeout)
            self.verify_output = v_out
            verify_ok = v_code == 0
            self.verify_passed = verify_ok
            status = "passed" if verify_ok else f"failed (exit {v_code})"
            lines.append(f"Verification: {status}")
            if not verify_ok:
                effective_exit = 1
                snippet = _truncate_preview(v_out.strip(), cfg.max_patch_preview_chars)
                if snippet:
                    lines.append(snippet)

        # 2. Capture patch relative to base commit (covers committed + uncommitted + non-ignored untracked)
        patch_bytes, diff_stat = _capture_worktree_patch(
            self.worktree_root,
            base_commit=self.base_commit,
            include_untracked=cfg.include_untracked_in_patch,
            excluded_rel_paths=frozenset(self.copied_files),
            timeout=cfg.git_timeout,
        )
        self.patch_diff_bytes = patch_bytes
        self.patch_diff = patch_bytes.decode("utf-8", errors="replace")
        self.diff_stat = diff_stat

        if patch_bytes.strip():
            if effective_run_dir is not None:
                target_patch = effective_run_dir / cfg.patch_filename
                _write_patch_atomic(target_patch, patch_bytes)
                self.patch_path = target_patch
                lines.append(f"Patch saved: {target_patch}")
            else:
                lines.append(f"Patch captured: {len(patch_bytes)} bytes (no run_dir configured)")

            # 3. Optional apply-on-success onto parent repository (serialized per repo)
            if cfg.apply_on_success:
                if succeeded and verify_ok:
                    applied, applied_files, apply_msg = self._manager._apply_patch_to_parent(
                        self.repo_root,
                        patch_bytes,
                        patch_path=self.patch_path,
                    )
                    self.applied = applied
                    self.applied_files = applied_files
                    lines.append(apply_msg)
                    if not applied:
                        effective_exit = 1
                elif not verify_ok:
                    lines.append("Apply skipped: verification failed.")
                else:
                    lines.append("Apply skipped: subagent did not finish cleanly.")

            if diff_stat:
                lines.append(_truncate_preview(diff_stat, cfg.max_patch_preview_chars))
        else:
            lines.append("Patch: none (no changes)")

        return effective_exit, "\n".join(lines)

    def cleanup(self) -> None:
        """Idempotently removes the temporary git worktree and branch."""
        with self._clean_lock:
            if self._cleaned:
                return
            self._cleaned = True
        self._manager._remove_worktree(self)


class WorktreeManager:
    """Thread-safe lifecycle manager for temporary git worktrees across repositories."""

    def __init__(self, config: WorktreeConfig, *, global_dir: Path | None = None):
        self.config = config
        self.global_dir = global_dir
        self._state_lock = threading.Lock()
        self._repo_locks: dict[Path, threading.Lock] = {}
        self._active: dict[str, WorktreeHandle] = {}
        self._hooked_envs: set[int] = set()

    def _repo_lock(self, repo_root: Path) -> threading.Lock:
        with self._state_lock:
            lock = self._repo_locks.get(repo_root)
            if lock is None:
                lock = threading.Lock()
                self._repo_locks[repo_root] = lock
            return lock

    def _resolve_base_dir(self, repo_root: Path) -> Path:
        if self.config.base_dir:
            cand = Path(self.config.base_dir).expanduser()
            base = cand.resolve() if cand.is_absolute() else (repo_root / cand).resolve()
            if base == repo_root or repo_root in base.parents:
                # Explicitly configured path inside repo is allowed only when distinct from repo_root.
                if base == repo_root:
                    raise ValueError("worktree_base_dir cannot equal the repository root.")
            return base
        repo_hash = hashlib.sha256(str(repo_root).encode("utf-8")).hexdigest()[:12]
        slug = _sanitize_token(repo_root.name, "repo")
        anchor = (
            self.global_dir
            if self.global_dir is not None
            else (repo_root.parent / ".microharness-worktrees")
        )
        return (anchor / "worktrees" / f"{slug}-{repo_hash}").resolve()

    def active_count(self) -> int:
        with self._state_lock:
            return len(self._active)

    def can_isolate(self, env: Any, agent_name: str) -> bool:
        if env is None or is_read_only_environment(env):
            return False
        base_env = _unwrap_env(env)
        if not isinstance(base_env, Environment) or isinstance(base_env, ContainerEnvironment):
            return False
        if self.config.allow_agents and agent_name.strip().lower() not in self.config.allow_agents:
            return False
        return _probe_git_repo(base_env.workspace_dir, timeout=self.config.git_timeout) is not None

    def create(
        self,
        parent_env: Environment,
        *,
        agent: str = "worker",
        task: str = "",
        run_dir: Path | str | None = None,
    ) -> WorktreeHandle:
        """Provisions a temporary git worktree + branch and copies ``.worktreeinclude`` files."""
        del task
        if is_read_only_environment(parent_env):
            raise PermissionError("Cannot create a worktree from a read-only environment.")
        base_env = _unwrap_env(parent_env)
        if not isinstance(base_env, Environment) or isinstance(base_env, ContainerEnvironment):
            raise RuntimeError(
                "Git worktree isolation requires a local host Environment (Docker containers are unsupported)."
            )

        probe = _probe_git_repo(base_env.workspace_dir, timeout=self.config.git_timeout)
        if probe is None:
            raise RuntimeError(
                f"Workspace '{base_env.workspace_dir}' is not inside a git repository with an initial commit."
            )
        repo_root, base_commit = probe
        rel_subdir = base_env.workspace_dir.resolve().relative_to(repo_root)

        safe_agent = _sanitize_token(agent, "worker")
        uid = uuid.uuid4().hex[:8]
        wt_id = f"{safe_agent}-{uid}"
        branch = f"{self.config.branch_prefix}{wt_id}"
        base_dir = self._resolve_base_dir(repo_root)
        wt_root = (base_dir / wt_id).resolve()

        with self._state_lock:
            if len(self._active) >= self.config.max_active:
                raise RuntimeError(
                    f"Active worktree limit reached ({self.config.max_active}). "
                    "Wait for running subagents to complete before spawning more."
                )
            # Reserve slot early under lock so concurrent callers cannot overshoot max_active.
            placeholder = WorktreeHandle(
                self,
                worktree_id=wt_id,
                agent=agent,
                repo_root=repo_root,
                worktree_root=wt_root,
                branch=branch,
                base_commit=base_commit,
                env=base_env,
            )
            self._active[wt_id] = placeholder

        repo_lock = self._repo_lock(repo_root)
        worktree_created = False
        try:
            base_dir.mkdir(parents=True, exist_ok=True)
            with repo_lock:
                res = _run_git(
                    ["worktree", "add", "-b", branch, str(wt_root), base_commit],
                    cwd=repo_root,
                    timeout=self.config.git_timeout,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"git worktree add failed for '{wt_root}': {res.stderr.strip() or res.stdout.strip()}"
                    )
                worktree_created = True

            copied_files = _copy_worktree_includes(
                repo_root,
                wt_root,
                include_file=self.config.include_file,
                max_files=self.config.copy_max_files,
                max_bytes=self.config.copy_max_bytes,
            )
            resolved_run_dir = Path(run_dir).resolve() if run_dir is not None else None
            child_logs_dir = (
                (resolved_run_dir / "logs") if resolved_run_dir is not None else (wt_root / ".logs")
            )
            child_ws = (wt_root / rel_subdir).resolve() if str(rel_subdir) != "." else wt_root
            raw_child_env = Environment(
                workspace_dir=child_ws,
                logs_dir=child_logs_dir,
                allowed_read_dirs=base_env.allowed_read_dirs,
                cleanup_on_teardown=False,
            )
            child_env: Environment = (
                GuardedEnvironment(
                    raw_child_env,
                    mode=parent_env.mode,
                    confirm_handler=parent_env.confirm_handler,
                )
                if isinstance(parent_env, GuardedEnvironment)
                else raw_child_env
            )

            handle = WorktreeHandle(
                self,
                worktree_id=wt_id,
                agent=agent,
                repo_root=repo_root,
                worktree_root=wt_root,
                branch=branch,
                base_commit=base_commit,
                env=child_env,
                copied_files=copied_files,
                run_dir=resolved_run_dir,
            )
            with self._state_lock:
                # Guard against cleanup_all() tearing down the placeholder mid-create().
                aborted = self._active.get(wt_id) is not placeholder or placeholder._cleaned
                if not aborted:
                    self._active[wt_id] = handle
                    env_key = id(parent_env)
                    should_hook = env_key not in self._hooked_envs
                    if should_hook:
                        self._hooked_envs.add(env_key)
                else:
                    should_hook = False
            if aborted:
                handle.cleanup()
                raise RuntimeError("Worktree creation aborted by teardown.")
            if should_hook:
                parent_env.register_teardown_hook(self.cleanup_all)
            return handle
        except BaseException:
            if worktree_created:
                self._remove_worktree(placeholder)
            else:
                with self._state_lock:
                    self._active.pop(wt_id, None)
            raise

    def _apply_patch_to_parent(
        self,
        repo_root: Path,
        patch_bytes: bytes,
        *,
        patch_path: Path | None,
    ) -> tuple[bool, tuple[str, ...], str]:
        """Applies raw patch bytes onto ``repo_root`` atomically under the per-repo lock."""
        del patch_path
        with self._repo_lock(repo_root):
            check = _run_git_bytes(
                ["apply", "--check", "-"],
                cwd=repo_root,
                timeout=self.config.git_timeout,
                input_bytes=patch_bytes,
            )
            if check.returncode != 0:
                detail = (
                    check.stderr.decode("utf-8", errors="replace").strip()
                    or check.stdout.decode("utf-8", errors="replace").strip()
                    or "conflict"
                )
                return False, (), f"Apply failed (parent tree unchanged): {detail}"

            numstat = _run_git_bytes(
                ["apply", "--numstat", "-"],
                cwd=repo_root,
                timeout=self.config.git_timeout,
                input_bytes=patch_bytes,
            )
            applied_files = (
                _parse_numstat_paths(numstat.stdout.decode("utf-8", errors="replace"))
                if numstat.returncode == 0
                else ()
            )

            apply_res = _run_git_bytes(
                ["apply", "-"],
                cwd=repo_root,
                timeout=self.config.git_timeout,
                input_bytes=patch_bytes,
            )
            if apply_res.returncode != 0:
                detail = (
                    apply_res.stderr.decode("utf-8", errors="replace").strip()
                    or apply_res.stdout.decode("utf-8", errors="replace").strip()
                )
                return False, (), f"Apply failed: {detail}"
            return (
                True,
                applied_files,
                f"Applied to parent workspace ({len(applied_files)} file(s)).",
            )

    def _remove_worktree(self, handle: WorktreeHandle) -> None:
        """Removes the temporary worktree directory, prunes metadata, and deletes the branch."""
        repo_lock = self._repo_lock(handle.repo_root)
        try:
            with repo_lock:
                try:
                    _run_git(
                        ["worktree", "remove", "--force", str(handle.worktree_root)],
                        cwd=handle.repo_root,
                        timeout=self.config.cleanup_timeout,
                    )
                except Exception:
                    pass
                if handle.worktree_root.exists():
                    shutil.rmtree(handle.worktree_root, ignore_errors=True)
                try:
                    _run_git(
                        ["worktree", "prune"],
                        cwd=handle.repo_root,
                        timeout=self.config.cleanup_timeout,
                    )
                except Exception:
                    pass
                try:
                    _run_git(
                        ["branch", "-D", handle.branch],
                        cwd=handle.repo_root,
                        timeout=self.config.cleanup_timeout,
                    )
                except Exception:
                    pass
        finally:
            with self._state_lock:
                self._active.pop(handle.worktree_id, None)

    def cleanup_all(self) -> None:
        """Force-cleans all tracked active worktrees."""
        with self._state_lock:
            handles = list(self._active.values())
        for handle in handles:
            try:
                handle.cleanup()
            except Exception:
                pass


class WorktreeToolProvider:
    """Lifecycle-managed ``ToolProvider`` implementing ``SubagentWorkspaceProvider``."""

    name = "worktree"

    def __init__(self, config: WorktreeConfig, *, global_dir: Path | None = None):
        self.config = config
        self.manager = WorktreeManager(config, global_dir=global_dir)
        self._env: Environment | None = None

    def startup(self, env: Any) -> None:
        self._env = env if isinstance(env, Environment) else None
        if self._env is not None:
            self._env.register_teardown_hook(self.teardown)

    def get_tools(self) -> Sequence[Tool]:
        return ()

    def prompt_summary(self) -> str:
        mode = (
            "auto-applies clean patches to the parent workspace on success"
            if self.config.apply_on_success
            else "saves each worker's changes as patch.diff without modifying the parent tree"
        )
        return (
            "Git worktree isolation is enabled for write-capable subagents: "
            f"parallel `worker` calls run concurrently in isolated temporary checkouts and {mode}. "
            "Note: OS ports and global lockfiles outside the worktree are not isolated."
        )

    def can_isolate_subagent(self, env: Any, spec: Any) -> bool:
        agent_name = str(getattr(spec, "name", "") or "")
        return self.manager.can_isolate(env, agent_name)

    def create_isolated_subagent_workspace(
        self,
        parent_env: Any,
        *,
        agent: str,
        task: str,
        run_dir: Any = None,
    ) -> WorktreeHandle:
        return self.manager.create(parent_env, agent=agent, task=task, run_dir=run_dir)

    def teardown(self) -> None:
        self.manager.cleanup_all()
        self._env = None
