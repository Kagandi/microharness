"""Client-bridged Environment implementation and tool hook helpers for ACP."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.acp.rpc import (
    ACP_SESSION_NOT_FOUND,
    DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    DEFAULT_ACP_TERMINAL_CLEANUP_TIMEOUT,
    JSONRPC_METHOD_NOT_FOUND,
    AcpTransport,
    JsonRpcError,
)
from core.editing import apply_text_edit, apply_text_edits
from core.environment import Environment
from core.hooks import HookContext, HookDecision
from core.protocols import ModelCancelledError


class AcpClientEnvironment(Environment):
    """Optional Environment wrapper delegating fs/terminal operations to ACP client callbacks.

    All path resolution (workspace sandboxing, ``logs_dir``, ``allowed_read_dirs``)
    and ``GuardedEnvironment`` permission checks stay intact on the agent side
    before any client RPC is issued.
    """

    def __init__(
        self,
        inner: Environment,
        *,
        transport: AcpTransport,
        session_id: str,
        fs_read: bool = False,
        fs_write: bool = False,
        terminal: bool = False,
        cancel_event: threading.Event | None = None,
        cleanup_timeout: float = DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
        terminal_cleanup_timeout: float = DEFAULT_ACP_TERMINAL_CLEANUP_TIMEOUT,
        on_terminal_created: Callable[[str], None] | None = None,
    ):
        self._inner = inner
        self._transport = transport
        self._session_id = session_id
        self._fs_read = bool(fs_read)
        self._fs_write = bool(fs_write)
        self._terminal = bool(terminal)
        self._cancel_event = cancel_event
        self._cleanup_timeout = cleanup_timeout
        self._terminal_cleanup_timeout = terminal_cleanup_timeout
        self._on_terminal_created = on_terminal_created
        self._terminal_shell = "/bin/bash"
        self._diff_local = threading.local()
        self.workspace_dir = inner.workspace_dir
        self.logs_dir = inner.logs_dir
        self.allowed_read_dirs = list(inner.allowed_read_dirs)
        self.cleanup_on_teardown = False
        self._is_temp = False
        self._teardown_hooks = []

    @property
    def is_running(self) -> bool:
        return self._inner.is_running

    @property
    def agent_logs_dir(self) -> str:
        return self._inner.agent_logs_dir

    def populate_files(self, files: dict[str, str]) -> None:
        self._inner.populate_files(files)

    def resolve_path(self, rel_path: str) -> Path:
        return self._inner.resolve_path(rel_path)

    def resolve_read_path(self, path_str: str) -> Path:
        return self._inner.resolve_read_path(path_str)

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise ModelCancelledError("Session cancelled.")

    def _read_text_via_client(self, path: Path) -> str:
        self._check_cancelled()
        res = self._transport.send_request(
            "fs/read_text_file",
            {"sessionId": self._session_id, "path": str(path)},
            session_id=self._session_id,
        )
        if not isinstance(res, Mapping) or not isinstance(res.get("content"), str):
            raise RuntimeError("Client fs/read_text_file returned invalid response.")
        return res["content"]

    def _write_text_via_client(self, path: Path, content: str) -> None:
        self._check_cancelled()
        self._transport.send_request(
            "fs/write_text_file",
            {"sessionId": self._session_id, "path": str(path), "content": content},
            session_id=self._session_id,
        )

    @staticmethod
    def _slice_numbered_lines(text: str, path_str: str, start_line: int, end_line: int) -> str:
        lines = text.splitlines(keepends=True)
        total_lines = len(lines)
        start = max(1, start_line)
        end = total_lines if end_line == -1 else min(total_lines, end_line)
        if start > total_lines:
            return f"[File has {total_lines} lines; start_line {start} is beyond end of file]"
        selected = lines[start - 1 : end]
        return "".join(f"{start + i:4d} | {line}" for i, line in enumerate(selected))

    def read_file(self, path_str: str, start_line: int = 1, end_line: int = -1) -> str:
        path = self._inner.resolve_read_path(path_str)
        if not self._fs_read or not path.is_relative_to(self.workspace_dir):
            return self._inner.read_file(path_str, start_line=start_line, end_line=end_line)
        try:
            content = self._read_text_via_client(path)
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                return self._inner.read_file(path_str, start_line=start_line, end_line=end_line)
            raise FileNotFoundError(
                f"File not found or unreadable ({path_str}): {exc.message}"
            ) from exc
        return self._slice_numbered_lines(content, path_str, start_line, end_line)

    def _read_existing_text_for_diff(self, path: Path) -> str | None:
        """Reads existing file content from client buffer or disk for diff generation."""
        if not path.is_file():
            return None
        if self._fs_read:
            try:
                return self._read_text_via_client(path)
            except ModelCancelledError:
                raise
            except Exception:
                pass
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def write_file(self, rel_path: str, content: str) -> None:
        path = self._inner.resolve_path(rel_path)
        if path.is_dir():
            raise IsADirectoryError(f"Target path is a directory: {rel_path}")
        if not self._fs_write:
            self._inner.write_file(rel_path, content)
            return
        old_text = self._read_existing_text_for_diff(path)
        try:
            self._write_text_via_client(path, content)
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                self._inner.write_file(rel_path, content)
                return
            raise PermissionError(f"Client failed to write '{rel_path}': {exc.message}") from exc
        self._diff_local.last = (str(path), old_text, content)

    def edit_file(
        self,
        rel_path: str,
        old_str: str = "",
        new_str: str = "",
        *,
        edits: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[int, str]:
        if not (self._fs_read and self._fs_write):
            return self._inner.edit_file(rel_path, old_str, new_str, edits=edits)
        if edits is None and not old_str:
            raise ValueError("old_str cannot be empty.")
        path = self._inner.resolve_path(rel_path)
        if path.is_dir():
            raise IsADirectoryError(f"Path is a directory: {rel_path}")
        try:
            content = self._read_text_via_client(path)
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                return self._inner.edit_file(rel_path, old_str, new_str, edits=edits)
            raise FileNotFoundError(f"File not found ({rel_path}): {exc.message}") from exc
        if edits is not None:
            updated, message = apply_text_edits(content, edits, path_label=rel_path)
            edit_count = len(edits)
        else:
            updated, message = apply_text_edit(content, old_str, new_str, path_label=rel_path)
            edit_count = 1
        try:
            self._write_text_via_client(path, updated)
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                self._inner.write_file(rel_path, updated)
                self._diff_local.last = (str(path), content, updated)
                return edit_count, message
            raise PermissionError(f"Client failed to write '{rel_path}': {exc.message}") from exc
        self._diff_local.last = (str(path), content, updated)
        return edit_count, message

    def pop_last_diff(self, abs_path: str) -> tuple[str | None, str] | None:
        """Returns and clears the latest ``(old_text, new_text)`` recorded for ``abs_path``."""
        last = getattr(self._diff_local, "last", None)
        self._diff_local.last = None
        if isinstance(last, tuple) and len(last) == 3 and last[0] == abs_path:
            return last[1], last[2]
        return None

    def _kill_terminal(self, terminal_id: str) -> None:
        if self._transport.closed:
            return
        try:
            self._transport.send_request(
                "terminal/kill",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
                timeout=self._terminal_cleanup_timeout,
            )
        except Exception:
            pass

    def _release_terminal(self, terminal_id: str) -> None:
        if self._transport.closed:
            return
        try:
            self._transport.send_request(
                "terminal/release",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
                timeout=self._terminal_cleanup_timeout,
            )
        except Exception:
            pass

    def _send_terminal_create(self, shell: str, command: str) -> Any:
        return self._transport.send_request(
            "terminal/create",
            {
                "sessionId": self._session_id,
                "command": shell,
                "args": ["-c", command],
                "cwd": str(self.workspace_dir),
            },
            session_id=self._session_id,
        )

    def _create_client_terminal(self, command: str) -> str | None:
        self._check_cancelled()
        shell = self._terminal_shell
        try:
            created = self._send_terminal_create(shell, command)
        except JsonRpcError as exc:
            err_lower = exc.message.lower()
            if shell == "/bin/bash" and (
                exc.code == ACP_SESSION_NOT_FOUND
                or "not found" in err_lower
                or "enoent" in err_lower
                or "no such file" in err_lower
            ):
                created = self._send_terminal_create("/bin/sh", command)
                self._terminal_shell = "/bin/sh"
            else:
                raise
        if not isinstance(created, Mapping) or not isinstance(created.get("terminalId"), str):
            return None
        terminal_id = created["terminalId"]
        if self._on_terminal_created is not None:
            try:
                self._on_terminal_created(terminal_id)
            except Exception:
                pass
        return terminal_id

    @staticmethod
    def _extract_terminal_exit_code(wait_res: Any, out_res: Any) -> int:
        exit_code = 0
        if isinstance(wait_res, Mapping):
            raw_wait_code = wait_res.get("exitCode")
            if isinstance(raw_wait_code, int) and not isinstance(raw_wait_code, bool):
                exit_code = raw_wait_code
            elif wait_res.get("signal"):
                exit_code = 1
        if (
            exit_code == 0
            and isinstance(out_res, Mapping)
            and isinstance(out_res.get("exitStatus"), Mapping)
        ):
            exit_status = out_res["exitStatus"]
            raw_code = exit_status.get("exitCode")
            if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                return raw_code
            if exit_status.get("signal"):
                return 1
        return exit_code

    def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
        if not self._terminal:
            return self._inner.execute_bash(command, timeout=timeout)

        terminal_id: str | None = None
        try:
            terminal_id = self._create_client_terminal(command)
            if terminal_id is None:
                return 1, "[Error: client terminal/create returned invalid response]"

            try:
                self._check_cancelled()
                wait_res = self._transport.send_request(
                    "terminal/wait_for_exit",
                    {"sessionId": self._session_id, "terminalId": terminal_id},
                    session_id=self._session_id,
                    timeout=timeout,
                )
            except TimeoutError:
                self._kill_terminal(terminal_id)
                out_text = self._read_terminal_output(terminal_id)
                return 124, f"{out_text}\n[Command timed out after {timeout} seconds]"
            except ModelCancelledError:
                self._kill_terminal(terminal_id)
                raise

            self._check_cancelled()
            out_res = self._transport.send_request(
                "terminal/output",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
            )
            output = str(out_res.get("output", "")) if isinstance(out_res, Mapping) else ""
            return self._extract_terminal_exit_code(wait_res, out_res), output
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                return self._inner.execute_bash(command, timeout=timeout)
            return 1, f"[Terminal execution error: {exc.message}]"
        except ModelCancelledError:
            raise
        except Exception as exc:
            return 1, f"[Terminal execution error: {exc}]"
        finally:
            if terminal_id is not None:
                self._release_terminal(terminal_id)

    def _read_terminal_output(self, terminal_id: str) -> str:
        if self._transport.closed:
            return ""
        try:
            out_res = self._transport.send_request(
                "terminal/output",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
                timeout=self._terminal_cleanup_timeout,
            )
            if isinstance(out_res, Mapping):
                return str(out_res.get("output", ""))
        except Exception:
            pass
        return ""

    def get_git_head(self) -> str | None:
        return self._inner.get_git_head()

    def get_git_patch(self, base_ref: str | None = None) -> str | None:
        return self._inner.get_git_patch(base_ref=base_ref)

    def register_teardown_hook(self, callback: Callable[[], None]) -> None:
        self._inner.register_teardown_hook(callback)

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        setter = getattr(self._inner, "set_cancel_probe", None)
        if callable(setter):
            setter(probe)

    def teardown(self) -> None:
        self._inner.teardown()


def _read_workspace_file_state(env: Environment, rel_path: str) -> tuple[str | None, str | None]:
    """Resolves a workspace file path and reads its raw on-disk text content if present."""
    inner: Environment = getattr(env, "_inner", env)
    try:
        resolved = inner.resolve_path(rel_path)
    except Exception:
        return None, None
    abs_path = str(resolved)
    if resolved.is_file():
        try:
            return abs_path, resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return abs_path, None
    return abs_path, None


@dataclass
class _ActiveToolContext:
    """Thread-local active tool invocation used to correlate permission prompts."""

    tool_call_id: str
    tool_name: str
    title: str
    kind: str
    raw_input: dict[str, Any]
    diff_path: str | None = None
    old_text: str | None = None
    is_child: bool = False


class _AcpToolHook:
    """Lifecycle hook registered on a session's HookRegistry to emit live tool updates."""

    def __init__(
        self, name: str, event: str, callback: Callable[[HookContext], HookDecision | None]
    ):
        self.name = name
        self.event = event
        self._callback = callback

    def matches(self, ctx: HookContext) -> bool:
        return ctx.event == self.event

    def run(self, ctx: HookContext) -> HookDecision | None:
        return self._callback(ctx)
