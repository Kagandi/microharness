"""Lifecycle-managed background shell processes for servers, watchers, and daemons."""

from __future__ import annotations

import codecs
import json
import math
import os
import posixpath
import re
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import IO, Any

from core.code_mode import CodeModeHelper
from core.environment import Environment, is_read_only_environment
from core.sandbox import (
    PreparedSandboxCommand,
    get_container_env,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
    unwrap_inner_env,
)
from core.tools import Tool
from core.tracer import register_action_formatter
from plugins.background_shell.config import BackgroundShellConfig

_HANDLE_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")

_BG_CLIENT_CODE = """\
import json as _json


class _BgShellClient:
    def start(self, command: str, cwd: str | None = None, name: str | None = None, env: dict | None = None, wait_seconds: float | None = None) -> dict:
        args = {"command": command}
        if cwd is not None:
            args["cwd"] = cwd
        if name is not None:
            args["name"] = name
        if env is not None:
            args["env"] = env
        if wait_seconds is not None:
            args["wait_seconds"] = wait_seconds
        return _json.loads(tools.call("bg_start", **args))

    def status(self, handle: str | None = None, tail_lines: int | None = None, wait_seconds: float | None = None, wait_for: str | None = None) -> dict:
        args = {}
        if handle is not None:
            args["handle"] = handle
        if tail_lines is not None:
            args["tail_lines"] = tail_lines
        if wait_seconds is not None:
            args["wait_seconds"] = wait_seconds
        if wait_for is not None:
            args["wait_for"] = wait_for
        return _json.loads(tools.call("bg_status", **args))

    def list(self) -> list:
        return self.status().get("processes", [])

    def write(self, handle: str, input: str = "", eof: bool = False) -> dict:
        return _json.loads(tools.call("bg_write", handle=handle, input=input, eof=eof))

    def kill(self, handle: str, force: bool = False, timeout: float | None = None) -> dict:
        args = {"handle": handle, "force": force}
        if timeout is not None:
            args["timeout"] = timeout
        return _json.loads(tools.call("bg_kill", **args))


bg = _BgShellClient()
"""

BG_CODE_MODE_HELPER = CodeModeHelper(
    name="bg",
    code=_BG_CLIENT_CODE,
    description=(
        "`bg.start(command, cwd=None, name=None, env=None, wait_seconds=None)`, "
        "`bg.status(handle=None, tail_lines=None, wait_seconds=None, wait_for=None)`, "
        "`bg.list()`, `bg.write(handle, input='', eof=False)`, `bg.kill(handle, force=False)`"
    ),
)


def _sanitize_handle_label(raw: str | None, fallback: str = "bg") -> str:
    cleaned = _HANDLE_SANITIZE_RE.sub("-", (raw or "").strip()).strip("-_")
    return (cleaned[:24] or fallback).lower()


def _reserve_bg_log_file(logs_dir: Path, handle: str) -> tuple[Path | None, IO[str] | None]:
    """Atomically creates a dedicated spillover log file under ``logs_dir``."""
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None, None

    candidates = [f"bg_{handle}.log", *(f"bg_{handle}_{idx}.log" for idx in range(1, 32))]
    for filename in candidates:
        candidate = logs_dir / filename
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            continue
        except OSError:
            return None, None
        try:
            stream = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
            return candidate, stream
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            return None, None
    return None, None


def _resolve_workspace_cwd(env: Environment, raw_cwd: Any) -> str:
    """Validates and resolves ``cwd`` strictly inside the workspace boundary."""
    inner_env = unwrap_inner_env(env)
    workspace_dir = inner_env.workspace_dir.resolve()
    container_env = get_container_env(env)

    if raw_cwd is None:
        return "/workspace" if container_env is not None else str(workspace_dir)

    if not isinstance(raw_cwd, str) or "\x00" in raw_cwd:
        raise ValueError("Invalid 'cwd': expected a string path inside the workspace.")

    cleaned = raw_cwd.strip()
    if not cleaned or cleaned == ".":
        return "/workspace" if container_env is not None else str(workspace_dir)

    if container_env is not None:
        prefixes = ["/workspace"]
        init_workdir = getattr(container_env, "init_workdir", None)
        if isinstance(init_workdir, str) and init_workdir.strip():
            norm_init = posixpath.normpath(init_workdir.strip())
            if norm_init and norm_init not in prefixes:
                prefixes.append(norm_init)

        norm_raw = posixpath.normpath(cleaned)
        for prefix in prefixes:
            if norm_raw == prefix or norm_raw.startswith(f"{prefix}/"):
                rel = norm_raw[len(prefix) :].lstrip("/")
                host_target = (workspace_dir / rel).resolve()
                if not host_target.is_relative_to(workspace_dir):
                    raise PermissionError(
                        f"Access denied: cwd '{raw_cwd}' resolves outside container workspace."
                    )
                if not host_target.is_dir():
                    raise FileNotFoundError(
                        f"Background process cwd does not exist or is not a directory: '{raw_cwd}'."
                    )
                rel_posix = host_target.relative_to(workspace_dir).as_posix()
                return "/workspace" if rel_posix == "." else f"/workspace/{rel_posix}"

        host_target = inner_env.resolve_path(cleaned)
        if not host_target.is_dir():
            raise FileNotFoundError(
                f"Background process cwd does not exist or is not a directory: '{raw_cwd}'."
            )
        rel_posix = host_target.relative_to(workspace_dir).as_posix()
        return "/workspace" if rel_posix == "." else f"/workspace/{rel_posix}"

    host_target = inner_env.resolve_path(cleaned)
    if not host_target.is_dir():
        raise FileNotFoundError(
            f"Background process cwd does not exist or is not a directory: '{raw_cwd}'."
        )
    return str(host_target)


def _validate_user_env(raw_env: Any) -> dict[str, str]:
    if raw_env is None:
        return {}
    if not isinstance(raw_env, Mapping):
        raise ValueError("Invalid 'env': expected an object mapping variable names to strings.")
    out: dict[str, str] = {}
    for k, v in raw_env.items():
        if not isinstance(k, str) or not k or "=" in k or "\x00" in k:
            raise ValueError(f"Invalid environment variable name: {k!r}.")
        if k == "_MH_EXEC_ID":
            raise ValueError("Environment variable '_MH_EXEC_ID' is reserved.")
        if not isinstance(v, str) or "\x00" in v:
            raise ValueError(f"Invalid value for environment variable '{k}': expected string.")
        out[k] = v
    return out


def _validate_non_negative_float(
    raw: Any,
    name: str,
    *,
    default: float,
    maximum: float,
) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Invalid '{name}': {raw!r}. Expected a non-negative number.")
    val = float(raw)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Invalid '{name}': {raw!r}. Expected a non-negative finite number.")
    return min(val, maximum)


def _write_all_bytes(stream: IO[bytes], data: bytes) -> None:
    mv = memoryview(data)
    offset = 0
    while offset < len(mv):
        written = stream.write(mv[offset:])
        if written is None or written <= 0:
            raise OSError("Short write to process stdin")
        offset += written
    stream.flush()


class BackgroundProcessHandle:
    """Thread-safe lifecycle handle and bounded log buffer for one background process."""

    def __init__(
        self,
        *,
        handle: str,
        name: str,
        command: str,
        cwd: str,
        backend: str,
        proc: subprocess.Popen[bytes],
        prepared: PreparedSandboxCommand | None,
        use_process_group: bool,
        container_env: Any,
        exec_id: str | None,
        log_path: Path | None,
        log_file: IO[str] | None,
        display_log_path: str | None,
        config: BackgroundShellConfig,
    ):
        self.handle = handle
        self.name = name
        self.command = command
        self.cwd = cwd
        self.backend = backend
        self.proc = proc
        self.prepared = prepared
        self.use_process_group = use_process_group
        self.container_env = container_env
        self.exec_id = exec_id
        self.log_path = log_path
        self.display_log_path = display_log_path
        self.config = config
        self.started_at = time.monotonic()
        self.ended_at: float | None = None
        self.exit_code: int | None = None
        self.terminated_by_user: bool = False

        self._cond = threading.Condition()
        self._kill_lock = threading.Lock()
        self._stdin_closed = proc.stdin is None
        self._lines: deque[str] = deque(maxlen=config.ring_buffer_lines)
        self._partial_line: str = ""
        self._total_lines: int = 0
        self._spill_bytes: int = 0
        self._spill_truncated: bool = False
        self._log_file: IO[str] | None = log_file
        self._eof: bool = proc.stdout is None
        self._reader_thread: threading.Thread | None = None
        self._resources_cleaned = False

    def start_reader(self) -> None:
        if self.proc.stdout is None:
            return
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            name=f"mh-bg-{self.handle}",
            daemon=True,
        )
        self._reader_thread.start()

    def _push_ring_line_locked(self, line: str) -> None:
        max_chars = self.config.max_line_chars
        if len(line) > max_chars:
            line = f"{line[:max_chars]}... [truncated]"
        self._lines.append(line)
        self._total_lines += 1

    def _append_text(self, text: str) -> None:
        with self._cond:
            if self._log_file is not None and not self._spill_truncated:
                encoded_len = len(text.encode("utf-8", errors="replace"))
                remaining = self.config.max_spill_bytes - self._spill_bytes
                if remaining <= 0:
                    self._spill_truncated = True
                elif encoded_len <= remaining:
                    try:
                        self._log_file.write(text)
                        self._log_file.flush()
                        self._spill_bytes += encoded_len
                    except OSError:
                        self._spill_truncated = True
                else:
                    clipped = text.encode("utf-8", errors="replace")[:remaining].decode(
                        "utf-8", errors="ignore"
                    )
                    notice = (
                        f"\n[... log spillover capped at {self.config.max_spill_bytes} bytes ...]\n"
                    )
                    try:
                        if clipped:
                            self._log_file.write(clipped)
                        self._log_file.write(notice)
                        self._log_file.flush()
                        self._spill_bytes = self.config.max_spill_bytes
                    except OSError:
                        pass
                    self._spill_truncated = True

            normalized = text.replace("\r\n", "\n")
            combined = self._partial_line + normalized
            parts = combined.split("\n")
            for complete in parts[:-1]:
                self._push_ring_line_locked(complete)
            partial = parts[-1]
            if len(partial) > self.config.max_line_chars:
                partial = f"{partial[: self.config.max_line_chars]}... [truncated]"
            self._partial_line = partial
            self._cond.notify_all()

    def _reader_loop(self) -> None:
        stdout = self.proc.stdout
        if stdout is None:
            with self._cond:
                self._eof = True
                self._cond.notify_all()
            return
        fd = stdout.fileno()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                try:
                    chunk = os.read(fd, self.config.read_chunk_bytes)
                except OSError:
                    break
                if not chunk:
                    break
                decoded = decoder.decode(chunk, final=False)
                if decoded:
                    self._append_text(decoded)
            tail_text = decoder.decode(b"", final=True)
            if tail_text:
                self._append_text(tail_text)
        finally:
            with self._cond:
                if self._partial_line:
                    self._push_ring_line_locked(self._partial_line)
                    self._partial_line = ""
                if self._log_file is not None:
                    try:
                        self._log_file.flush()
                        self._log_file.close()
                    except OSError:
                        pass
                    self._log_file = None
                self._eof = True
                self._cond.notify_all()

    def _close_stdin(self) -> None:
        if self._stdin_closed:
            return
        self._stdin_closed = True
        stdin = self.proc.stdin
        if stdin is not None:
            try:
                stdin.close()
            except OSError:
                pass

    def _cleanup_resources(self, *, join_timeout: float) -> None:
        thread = self._reader_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout)
        if self.proc.stdout is not None:
            try:
                self.proc.stdout.close()
            except OSError:
                pass
        self._close_stdin()
        with self._cond:
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None
        if not self._resources_cleaned:
            self._resources_cleaned = True
            if self.prepared is not None:
                self.prepared.cleanup()

    def refresh_exit_state(self) -> bool:
        """Polls subprocess exit state; returns True if the process has exited."""
        rc = self.proc.poll()
        if rc is None:
            return False
        if self.exit_code is None:
            self.exit_code = rc
            self.ended_at = time.monotonic()
        with self._cond:
            if not self._eof:
                self._cond.wait(timeout=min(self.config.grace_timeout, 0.5))
        if self._eof:
            self._cleanup_resources(join_timeout=0.5)
        return True

    def is_running(self) -> bool:
        return not self.refresh_exit_state()

    def _contains_locked(self, needle: str) -> bool:
        for line in self._lines:
            if needle in line:
                return True
        return bool(self._partial_line and needle in self._partial_line)

    def wait(self, *, wait_seconds: float, wait_for: str | None = None) -> bool:
        """Waits up to ``wait_seconds`` for ``wait_for`` output or process exit.

        Returns True if ``wait_for`` matched (False when ``wait_for`` is None or timed out).
        """
        if wait_for is not None:
            with self._cond:
                if self._contains_locked(wait_for):
                    return True

        deadline = time.monotonic() + wait_seconds
        while True:
            exited = self.refresh_exit_state()
            with self._cond:
                if wait_for is not None and self._contains_locked(wait_for):
                    return True
                if exited and self._eof:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(remaining, self.config.poll_interval))

    def snapshot(
        self, *, tail_lines: int | None = None, include_tail: bool = True
    ) -> dict[str, Any]:
        self.refresh_exit_state()
        now = time.monotonic()
        end_ref = self.ended_at if self.ended_at is not None else now
        uptime_s = round(max(0.0, end_ref - self.started_at), 3)
        if self.exit_code is None:
            status = "running"
        elif self.terminated_by_user:
            status = "killed"
        else:
            status = "exited"

        with self._cond:
            all_lines = list(self._lines)
            if self._partial_line:
                all_lines.append(self._partial_line)
            total_lines = self._total_lines + (1 if self._partial_line else 0)
            ring_count = len(all_lines)
            spill_bytes = self._spill_bytes
            spill_truncated = self._spill_truncated

        effective_tail = (
            self.config.default_tail_lines if tail_lines is None else max(0, tail_lines)
        )
        effective_tail = min(effective_tail, self.config.max_tail_lines)

        payload: dict[str, Any] = {
            "handle": self.handle,
            "name": self.name,
            "command": self.command,
            "status": status,
            "exit_code": self.exit_code,
            "pid": self.proc.pid,
            "backend": self.backend,
            "cwd": self.cwd,
            "uptime_s": uptime_s,
            "log_path": self.display_log_path,
            "total_lines": total_lines,
            "ring_lines": ring_count,
            "spill_bytes": spill_bytes,
            "spill_truncated": spill_truncated,
        }
        if include_tail:
            if effective_tail == 0 or not all_lines:
                payload["tail"] = ""
            else:
                payload["tail"] = "\n".join(all_lines[-effective_tail:])
        return payload

    def write_input(self, data: str, *, eof: bool = False) -> tuple[bool, int, str]:
        with self._kill_lock:
            if self.refresh_exit_state():
                return False, 0, f"Background process '{self.handle}' has already exited."
            if self._stdin_closed or self.proc.stdin is None:
                return False, 0, f"Background process '{self.handle}' stdin is already closed."
            encoded = data.encode("utf-8")
            if len(encoded) > self.config.max_input_bytes:
                return (
                    False,
                    0,
                    f"Input size ({len(encoded)} bytes) exceeds bg_max_input_bytes ({self.config.max_input_bytes}).",
                )
            try:
                if encoded:
                    _write_all_bytes(self.proc.stdin, encoded)
                if eof:
                    self._close_stdin()
            except OSError as exc:
                return False, 0, f"Failed writing to stdin of '{self.handle}': {exc}"
            return True, len(encoded), ""

    def _pgid_has_live_processes(self) -> bool:
        if not self.use_process_group or os.name != "posix":
            return False
        try:
            os.killpg(self.proc.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def send_sigterm(self) -> None:
        """Sends graceful SIGTERM to the process group or container exec tree."""
        self.terminated_by_user = True
        self._close_stdin()
        if self.backend == "docker" and self.exec_id and self.container_env is not None:
            sig_fn = getattr(self.container_env, "signal_exec", None)
            if callable(sig_fn):
                sig_fn(
                    self.exec_id,
                    signal.SIGTERM,
                    timeout=self.config.docker_cleanup_timeout,
                )
            else:
                cleanup_fn = getattr(self.container_env, "_cleanup_timed_out_exec", None)
                if callable(cleanup_fn):
                    cleanup_fn(self.exec_id)
            return

        if self.use_process_group and os.name == "posix":
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            return

        try:
            self.proc.terminate()
        except OSError:
            pass

    def wait_for_group_exit(self, timeout: float) -> bool:
        """Waits up to ``timeout`` seconds for the process and its group to exit."""
        deadline = time.monotonic() + max(0.0, timeout)
        if self.proc.poll() is None:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                self.proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                return False

        if self.use_process_group and os.name == "posix":
            while self._pgid_has_live_processes():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(remaining, self.config.poll_interval))
        return True

    def send_sigkill_and_reap(self) -> None:
        """Escalates to SIGKILL across the process group/container tree and cleans up."""
        self.terminated_by_user = True
        self._close_stdin()
        if self.backend == "docker" and self.exec_id and self.container_env is not None:
            sig_fn = getattr(self.container_env, "signal_exec", None)
            if callable(sig_fn):
                sig_fn(
                    self.exec_id,
                    signal.SIGKILL,
                    timeout=self.config.docker_cleanup_timeout,
                )
            else:
                cleanup_fn = getattr(self.container_env, "_cleanup_timed_out_exec", None)
                if callable(cleanup_fn):
                    cleanup_fn(self.exec_id)

        if self.use_process_group and os.name == "posix":
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass

        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=min(self.config.grace_timeout, 2.0))
            except subprocess.TimeoutExpired:
                pass

        if self.exit_code is None:
            self.exit_code = self.proc.poll()
            self.ended_at = time.monotonic()
        self._cleanup_resources(join_timeout=min(self.config.grace_timeout, 2.0))

    def terminate(
        self, *, force: bool = False, grace_timeout: float | None = None
    ) -> dict[str, Any]:
        """Deterministically stops the process tree and returns its final snapshot."""
        eff_grace = self.config.grace_timeout if grace_timeout is None else grace_timeout
        with self._kill_lock:
            already_exited = self.proc.poll() is not None
            if already_exited:
                if self.exit_code is None:
                    self.exit_code = self.proc.poll()
                    self.ended_at = time.monotonic()
                # Ensure any detached descendants are cleaned up even after leader exited.
                if self.backend == "docker" or self._pgid_has_live_processes():
                    self.send_sigkill_and_reap()
                else:
                    self._cleanup_resources(join_timeout=min(eff_grace, 1.0))
                snap = self.snapshot()
                snap["already_exited"] = True
                snap["force"] = force
                return snap

            if not force:
                self.send_sigterm()
                clean = self.wait_for_group_exit(eff_grace)
                if clean:
                    if self.exit_code is None:
                        self.exit_code = self.proc.poll()
                        self.ended_at = time.monotonic()
                    if self.backend == "docker":
                        # Sweep any detached grandchildren in the container with _MH_EXEC_ID.
                        self.send_sigkill_and_reap()
                    else:
                        self._cleanup_resources(join_timeout=min(eff_grace, 2.0))
                    snap = self.snapshot()
                    snap["already_exited"] = False
                    snap["force"] = False
                    return snap

            self.send_sigkill_and_reap()
            snap = self.snapshot()
            snap["already_exited"] = False
            snap["force"] = force
            return snap


def _finalize_live_handles(handles_ref: dict[str, BackgroundProcessHandle]) -> None:
    """Last-resort GC finalizer ensuring no background process groups outlive the provider."""
    handles = list(handles_ref.values())
    handles_ref.clear()
    for handle in handles:
        try:
            handle.send_sigkill_and_reap()
        except Exception:
            pass


class BackgroundShellToolProvider:
    """``ToolProvider`` managing lifecycle-bounded background shell processes."""

    name = "background_shell"

    def __init__(
        self,
        *,
        config: BackgroundShellConfig | None = None,
        sandboxed: bool = False,
        docker: bool = False,
        allow_network_tools: bool = True,
    ):
        self.config = config or BackgroundShellConfig()
        self.sandboxed = bool(sandboxed)
        self.docker = bool(docker)
        self.allow_network_tools = bool(allow_network_tools)
        self._env: Environment | None = None
        self._handles: dict[str, BackgroundProcessHandle] = {}
        self._counter: int = 0
        self._lock = threading.Lock()
        self._teardown_lock = threading.Lock()
        self._bwrap_spawner: ThreadPoolExecutor | None = None
        self._finalizer = weakref.finalize(self, _finalize_live_handles, self._handles)

    @property
    def env(self) -> Environment | None:
        return self._env

    def startup(self, env: Any) -> None:
        self.teardown()
        self._env = env if isinstance(env, Environment) else None
        if self._env is not None and hasattr(self._env, "register_teardown_hook"):
            self._env.register_teardown_hook(self.teardown)

    def get_tools(self) -> Sequence[Tool]:
        return [
            BgStartTool(self, env=self._env),
            BgStatusTool(self, env=self._env),
            BgWriteTool(self, env=self._env),
            BgKillTool(self, env=self._env),
        ]

    def get_code_mode_helpers(self) -> Sequence[CodeModeHelper]:
        return [BG_CODE_MODE_HELPER]

    def prompt_summary(self) -> str:
        return (
            "Background shell tools available (`bg_start`, `bg_status`, `bg_write`, `bg_kill`): "
            "launch long-running servers/daemons, tail bounded logs, and clean up automatically on exit."
        )

    def _prune_exited_locked(self) -> None:
        if len(self._handles) <= self.config.max_retained_processes:
            return
        exited_keys = [key for key, item in self._handles.items() if not item.is_running()]
        overflow = len(self._handles) - self.config.max_retained_processes
        for key in exited_keys[: max(0, overflow)]:
            self._handles.pop(key, None)

    def _active_env(self, env: Environment | None) -> Environment | None:
        return env if env is not None else self._env

    @staticmethod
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

    def start_process(
        self,
        *,
        command: str,
        cwd: str | None = None,
        name: str | None = None,
        env_vars: Mapping[str, str] | None = None,
        wait_seconds: float | None = None,
        env: Environment | None = None,
    ) -> tuple[int, str]:
        if not isinstance(command, str) or not command.strip():
            return 1, "Error: 'command' must be a non-empty string."
        if name is not None and not isinstance(name, str):
            return 1, "Error: 'name' must be a string."

        active_env = self._active_env(env)
        if active_env is None:
            return 1, "Error: Background shell provider has not been started with an Environment."

        if is_read_only_environment(active_env):
            return 1, "Error: Background shell 'bg_start' is blocked in read-only mode."

        try:
            resolved_cwd = _resolve_workspace_cwd(active_env, cwd)
            validated_env = _validate_user_env(env_vars)
            eff_wait = _validate_non_negative_float(
                wait_seconds,
                "wait_seconds",
                default=self.config.startup_wait_seconds,
                maximum=self.config.max_wait_seconds,
            )
        except (ValueError, PermissionError, FileNotFoundError) as exc:
            return 1, f"Error: {exc}"

        denied_reason = self._check_confirmation(
            active_env, "bg_start", f"Start background process: {command}"
        )
        if denied_reason is not None:
            return 1, f"Error: {denied_reason}"

        container_env = get_container_env(active_env)
        effective_docker = bool(self.docker or container_env is not None)
        if effective_docker and (container_env is None or not container_env.is_running):
            return 1, "Error: Docker container environment is not running."

        policy = self.config.sandbox
        backend, reason = resolve_sandbox_backend(
            policy,
            env=active_env,
            sandboxed=self.sandboxed,
            docker=effective_docker,
            allow_in_sandbox=False,
        )
        if backend is None:
            if (
                policy.mode == "auto"
                and self.sandboxed
                and not policy.explicit
                and not effective_docker
                and container_env is None
            ):
                print(
                    f"⚠️ Warning: background_shell OS sandbox unavailable ({reason}); "
                    "falling back to host execution with stripped env.",
                    file=sys.stderr,
                )
                backend = "host"
            else:
                return 1, f"Error: Background shell sandbox setup failed: {reason}."

        with self._lock:
            running_count = sum(1 for h in self._handles.values() if h.is_running())
            if running_count >= self.config.max_processes:
                return (
                    1,
                    f"Error: Maximum concurrent background processes ({self.config.max_processes}) "
                    "reached. Stop an existing process with `bg_kill` first.",
                )
            self._counter += 1
            label = _sanitize_handle_label(name, fallback="bg")
            handle_id = f"{label}-{self._counter}"

        inner_env = unwrap_inner_env(active_env)
        logs_dir = getattr(inner_env, "logs_dir", None)
        log_path: Path | None = None
        log_file: IO[str] | None = None
        display_log_path: str | None = None
        if isinstance(logs_dir, Path):
            log_path, log_file = _reserve_bg_log_file(logs_dir, handle_id)
            if log_path is not None:
                raw_agent_logs = getattr(active_env, "agent_logs_dir", None)
                if isinstance(raw_agent_logs, (str, Path)) and str(raw_agent_logs):
                    display_log_path = f"{str(raw_agent_logs).rstrip('/')}/{log_path.name}"
                else:
                    display_log_path = str(log_path)

        prepared: PreparedSandboxCommand | None = None
        proc: subprocess.Popen[bytes]
        try:
            if backend == "docker":
                shell_cmd = [
                    "/bin/sh",
                    "-c",
                    'if command -v bash >/dev/null 2>&1; then exec bash -c "$1"; else exec sh -c "$1"; fi',
                    "_",
                    command,
                ]
            elif os.name == "posix":
                shell_cmd = ["/bin/sh", "-c", command]
            else:
                shell_cmd = [os.environ.get("COMSPEC", "cmd.exe"), "/c", command]

            extra_env: dict[str, str] = {}
            if backend == "host" and not policy.inherit_host_env:
                for key in self.config.host_safe_env_keys:
                    if key in os.environ:
                        extra_env[key] = os.environ[key]

            prepared = prepare_sandboxed_command(
                shell_cmd,
                backend=backend,
                policy=policy,
                env=active_env,
                cwd=resolved_cwd,
                explicit_env=validated_env,
                extra_env=extra_env or None,
                allow_network_tools=self.allow_network_tools,
                inherit_host_env_when_unsandboxed=False,
            )

            use_pg = os.name == "posix" and prepared.backend != "docker"
            if os.name == "posix":
                proc = self._spawn_posix_process(prepared, use_process_group=use_pg)
            else:
                creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                proc = subprocess.Popen(
                    prepared.cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=prepared.cwd,
                    env=prepared.env,
                    bufsize=0,
                    creationflags=creation_flags,
                )
        except Exception as exc:
            if log_file is not None:
                try:
                    log_file.close()
                except OSError:
                    pass
            if prepared is not None:
                prepared.cleanup()
            return 1, f"Error starting background process: {exc}"

        bg_handle = BackgroundProcessHandle(
            handle=handle_id,
            name=name.strip() if isinstance(name, str) and name.strip() else handle_id,
            command=command,
            cwd=resolved_cwd,
            backend=prepared.backend,
            proc=proc,
            prepared=prepared,
            use_process_group=use_pg,
            container_env=container_env,
            exec_id=prepared.exec_id,
            log_path=log_path,
            log_file=log_file,
            display_log_path=display_log_path,
            config=self.config,
        )
        bg_handle.start_reader()

        with self._lock:
            self._handles[handle_id] = bg_handle
            self._prune_exited_locked()

        if eff_wait > 0:
            bg_handle.wait(wait_seconds=eff_wait)

        return 0, json.dumps(bg_handle.snapshot(), indent=2)

    def get_status(
        self,
        *,
        handle: str | None = None,
        tail_lines: int | None = None,
        wait_seconds: float | None = None,
        wait_for: str | None = None,
    ) -> tuple[int, str]:
        if tail_lines is not None and (
            isinstance(tail_lines, bool) or not isinstance(tail_lines, int) or tail_lines < 0
        ):
            return 1, "Error: 'tail_lines' must be a non-negative integer."

        if wait_for is not None:
            if not isinstance(wait_for, str) or not wait_for:
                return 1, "Error: 'wait_for' must be a non-empty string."
            if handle is None:
                return 1, "Error: 'wait_for' requires a specific 'handle'."

        default_wait = self.config.default_wait_for_seconds if wait_for is not None else 0.0
        try:
            eff_wait = _validate_non_negative_float(
                wait_seconds,
                "wait_seconds",
                default=default_wait,
                maximum=self.config.max_wait_seconds,
            )
        except ValueError as exc:
            return 1, f"Error: {exc}"

        if handle is None:
            with self._lock:
                handles = list(self._handles.values())
            summaries = [h.snapshot(include_tail=False) for h in handles]
            return 0, json.dumps({"processes": summaries}, indent=2)

        if not isinstance(handle, str) or not handle.strip():
            return 1, "Error: 'handle' must be a non-empty string."

        with self._lock:
            bg_handle = self._handles.get(handle.strip())
            known = sorted(self._handles.keys())

        if bg_handle is None:
            known_str = ", ".join(known) if known else "none"
            return 1, f"Error: Unknown background process handle '{handle}'. Known: {known_str}."

        matched: bool | None = None
        if eff_wait > 0 or wait_for is not None:
            matched = bg_handle.wait(wait_seconds=eff_wait, wait_for=wait_for)

        snap = bg_handle.snapshot(tail_lines=tail_lines, include_tail=True)
        if wait_for is not None:
            snap["matched"] = bool(matched)
        return 0, json.dumps(snap, indent=2)

    def write_input(
        self,
        *,
        handle: str,
        data: str = "",
        eof: bool = False,
        env: Environment | None = None,
    ) -> tuple[int, str]:
        active_env = self._active_env(env)
        if is_read_only_environment(active_env):
            return 1, "Error: Background shell 'bg_write' is blocked in read-only mode."

        if not isinstance(handle, str) or not handle.strip():
            return 1, "Error: 'handle' must be a non-empty string."
        if not isinstance(data, str):
            return 1, "Error: 'input' must be a string."
        if not isinstance(eof, bool):
            return 1, "Error: 'eof' must be a boolean."

        with self._lock:
            bg_handle = self._handles.get(handle.strip())
            known = sorted(self._handles.keys())

        if bg_handle is None:
            known_str = ", ".join(known) if known else "none"
            return 1, f"Error: Unknown background process handle '{handle}'. Known: {known_str}."

        denied_reason = self._check_confirmation(
            active_env, "bg_write", f"Send input to background process '{bg_handle.handle}'"
        )
        if denied_reason is not None:
            return 1, f"Error: {denied_reason}"

        ok, bytes_written, err = bg_handle.write_input(data, eof=eof)
        if not ok:
            return 1, f"Error: {err}"
        return 0, json.dumps(
            {
                "handle": bg_handle.handle,
                "bytes_written": bytes_written,
                "eof": eof,
                "status": "running" if bg_handle.is_running() else "exited",
            },
            indent=2,
        )

    def kill_process(
        self,
        *,
        handle: str,
        force: bool = False,
        timeout: float | None = None,
        env: Environment | None = None,
    ) -> tuple[int, str]:
        active_env = self._active_env(env)
        if is_read_only_environment(active_env):
            return 1, "Error: Background shell 'bg_kill' is blocked in read-only mode."

        if not isinstance(handle, str) or not handle.strip():
            return 1, "Error: 'handle' must be a non-empty string."
        if not isinstance(force, bool):
            return 1, "Error: 'force' must be a boolean."
        try:
            eff_timeout = _validate_non_negative_float(
                timeout,
                "timeout",
                default=self.config.grace_timeout,
                maximum=self.config.max_grace_timeout,
            )
        except ValueError as exc:
            return 1, f"Error: {exc}"

        with self._lock:
            bg_handle = self._handles.get(handle.strip())
            known = sorted(self._handles.keys())

        if bg_handle is None:
            known_str = ", ".join(known) if known else "none"
            return 1, f"Error: Unknown background process handle '{handle}'. Known: {known_str}."

        denied_reason = self._check_confirmation(
            active_env,
            "bg_kill",
            f"Terminate background process '{bg_handle.handle}' ({bg_handle.command})",
        )
        if denied_reason is not None:
            return 1, f"Error: {denied_reason}"

        snap = bg_handle.terminate(force=force, grace_timeout=eff_timeout)
        return 0, json.dumps(snap, indent=2)

    def _spawn_posix_process(
        self,
        prepared: PreparedSandboxCommand,
        *,
        use_process_group: bool,
    ) -> subprocess.Popen[bytes]:
        def _spawn() -> subprocess.Popen[bytes]:
            return subprocess.Popen(
                prepared.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=prepared.cwd,
                env=prepared.env,
                bufsize=0,
                start_new_session=use_process_group,
            )

        # Linux `bwrap --die-with-parent` binds PR_SET_PDEATHSIG to the spawning OS thread.
        # Spawning on a persistent provider thread avoids early child death when invoked from
        # short-lived worker threads (such as code_mode's RPC server thread).
        if (
            prepared.backend == "bwrap"
            and threading.current_thread() is not threading.main_thread()
        ):
            with self._lock:
                if self._bwrap_spawner is None:
                    self._bwrap_spawner = ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="mh-bg-bwrap",
                    )
                spawner = self._bwrap_spawner
            return spawner.submit(_spawn).result()
        return _spawn()

    def teardown(self) -> None:
        """Deterministically stops all background process trees (`SIGTERM -> grace -> SIGKILL`)."""
        with self._teardown_lock:
            with self._lock:
                handles = list(self._handles.values())
                self._handles.clear()
                spawner = self._bwrap_spawner
                self._bwrap_spawner = None
            try:
                if not handles:
                    return

                # Phase 1: send graceful SIGTERM to all active processes in parallel.
                live: list[BackgroundProcessHandle] = []
                for h in handles:
                    if h.proc.poll() is None:
                        try:
                            h.send_sigterm()
                        except Exception:
                            pass
                        live.append(h)
                    else:
                        if h.exit_code is None:
                            h.exit_code = h.proc.poll()
                            h.ended_at = time.monotonic()
                        if h.backend == "docker" or h._pgid_has_live_processes():
                            h.send_sigkill_and_reap()
                        else:
                            h._cleanup_resources(join_timeout=min(self.config.grace_timeout, 1.0))

                # Phase 2: share one bounded grace window across all terminating handles.
                deadline = time.monotonic() + self.config.grace_timeout
                for h in live:
                    remaining = max(0.0, deadline - time.monotonic())
                    h.wait_for_group_exit(remaining)

                # Phase 3: escalate any survivors to SIGKILL and reap all resources.
                for h in live:
                    try:
                        h.send_sigkill_and_reap()
                    except Exception:
                        pass
            finally:
                if spawner is not None:
                    spawner.shutdown(wait=True)


class BgStartTool:
    name = "bg_start"
    modifies_files = True
    handles_confirmation = True
    parallel_safe = False
    description = (
        "Start a long-running background shell command (e.g. a dev server, watcher, or daemon) "
        "inside the workspace and return a process handle for log inspection and cleanup."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to run in the background.",
            },
            "cwd": {
                "type": "string",
                "description": "Optional working directory relative to (or inside) the workspace.",
            },
            "name": {
                "type": "string",
                "description": "Optional short label prefix for the returned handle.",
            },
            "env": {
                "type": "object",
                "additionalProperties": {"type": "string"},
                "description": "Optional environment variables to pass to the process.",
            },
            "wait_seconds": {
                "type": "number",
                "description": "Optional initial wait in seconds to capture early startup logs or crashes.",
            },
        },
        "required": ["command"],
    }

    def __init__(self, provider: BackgroundShellToolProvider, env: Environment | None = None):
        self._provider = provider
        self.env = env

    def execute(
        self,
        command: str,
        cwd: str | None = None,
        name: str | None = None,
        env: dict[str, str] | None = None,
        wait_seconds: float | None = None,
    ) -> tuple[int, str]:
        return self._provider.start_process(
            command=command,
            cwd=cwd,
            name=name,
            env_vars=env,
            wait_seconds=wait_seconds,
            env=self.env,
        )


class BgStatusTool:
    name = "bg_status"
    modifies_files = False
    parallel_safe = True
    description = (
        "Inspect status and tail bounded stdout/stderr logs for a background process handle "
        "(or omit `handle` to list all tracked background processes)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "handle": {
                "type": "string",
                "description": "Background process handle from `bg_start` (omit to list all).",
            },
            "tail_lines": {
                "type": "integer",
                "description": "Number of recent combined stdout/stderr lines to return.",
            },
            "wait_seconds": {
                "type": "number",
                "description": "Optional seconds to wait for `wait_for` output or process exit.",
            },
            "wait_for": {
                "type": "string",
                "description": "Optional substring to wait for in process logs before returning.",
            },
        },
    }

    def __init__(self, provider: BackgroundShellToolProvider, env: Environment | None = None):
        self._provider = provider
        self.env = env

    def execute(
        self,
        handle: str | None = None,
        tail_lines: int | None = None,
        wait_seconds: float | None = None,
        wait_for: str | None = None,
    ) -> tuple[int, str]:
        return self._provider.get_status(
            handle=handle,
            tail_lines=tail_lines,
            wait_seconds=wait_seconds,
            wait_for=wait_for,
        )


class BgWriteTool:
    name = "bg_write"
    modifies_files = True
    handles_confirmation = True
    parallel_safe = False
    description = (
        "Write bounded text to a running background process's stdin (and optionally close stdin)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "handle": {
                "type": "string",
                "description": "Background process handle from `bg_start`.",
            },
            "input": {
                "type": "string",
                "description": "Text to write to stdin (include trailing '\\n' if sending a line).",
            },
            "eof": {
                "type": "boolean",
                "description": "Whether to close stdin after writing (default: false).",
            },
        },
        "required": ["handle"],
    }

    def __init__(self, provider: BackgroundShellToolProvider, env: Environment | None = None):
        self._provider = provider
        self.env = env

    def execute(
        self,
        handle: str,
        input: str = "",
        eof: bool = False,
    ) -> tuple[int, str]:
        return self._provider.write_input(
            handle=handle,
            data=input,
            eof=eof,
            env=self.env,
        )


class BgKillTool:
    name = "bg_kill"
    modifies_files = True
    handles_confirmation = True
    parallel_safe = False
    description = "Terminate a background process and its process group (`SIGTERM` then `SIGKILL` after grace timeout)."
    parameters = {
        "type": "object",
        "properties": {
            "handle": {
                "type": "string",
                "description": "Background process handle from `bg_start`.",
            },
            "force": {
                "type": "boolean",
                "description": "Send SIGKILL immediately without waiting for SIGTERM grace period.",
            },
            "timeout": {
                "type": "number",
                "description": "Optional grace timeout in seconds between SIGTERM and SIGKILL.",
            },
        },
        "required": ["handle"],
    }

    def __init__(self, provider: BackgroundShellToolProvider, env: Environment | None = None):
        self._provider = provider
        self.env = env

    def execute(
        self,
        handle: str,
        force: bool = False,
        timeout: float | None = None,
    ) -> tuple[int, str]:
        return self._provider.kill_process(
            handle=handle,
            force=force,
            timeout=timeout,
            env=self.env,
        )


def _format_bg_start_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● BG start ({args})"
    cmd = str(args.get("command") or "").strip()
    if len(cmd) > 65:
        cmd = f"{cmd[:65]}..."
    return f"● BG start: {cmd}"


def _format_bg_status_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● BG status ({args})"
    handle = str(args.get("handle") or "").strip()
    return f"● BG status ({handle})" if handle else "● BG list"


def _format_bg_write_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● BG write ({args})"
    handle = str(args.get("handle") or "?").strip()
    return f"● BG write ({handle})"


def _format_bg_kill_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● BG kill ({args})"
    handle = str(args.get("handle") or "?").strip()
    return f"● BG kill ({handle})"


register_action_formatter("bg_start", _format_bg_start_action)
register_action_formatter("bg_status", _format_bg_status_action)
register_action_formatter("bg_write", _format_bg_write_action)
register_action_formatter("bg_kill", _format_bg_kill_action)


def create_background_shell_provider(
    *,
    config: BackgroundShellConfig | None = None,
    sandboxed: bool = False,
    docker: bool = False,
    allow_network_tools: bool = True,
) -> BackgroundShellToolProvider:
    """Factory creating a configured :class:`BackgroundShellToolProvider`."""
    return BackgroundShellToolProvider(
        config=config,
        sandboxed=sandboxed,
        docker=docker,
        allow_network_tools=allow_network_tools,
    )
