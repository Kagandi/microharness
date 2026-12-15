"""Python Code Mode: programmatic multi-tool batching over an authenticated bridge.

Exposes a single ``code_mode`` tool that executes a short Python script inside
a sandboxed subprocess or Docker container bound to the active workspace,
providing a ``tools`` helper (plus any plugin-contributed helpers) that
dispatch back through :class:`~core.tools.ToolRegistry` over either a
newline-delimited JSON-RPC ``stdio`` bridge (safe under ``--docker-network none``
and OS sandboxes) or a host loopback HTTP bridge.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.defaults import get_default
from core.environment import Environment, is_read_only_environment
from core.sandbox import (
    PreparedSandboxCommand,
    SandboxPolicy,
    get_container_env,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
    unwrap_inner_env,
)
from core.tools import DEFAULT_TOOL_SEARCH_MAX_RESULTS, _strip_schema_meta, search_tools_by_query
from core.types import ToolCall

if TYPE_CHECKING:
    from core.tools import ToolRegistry

DEFAULT_CODE_MODE_TIMEOUT: float = float(get_default("code_mode_timeout"))
DEFAULT_CODE_MODE_MAX_TIMEOUT: float = float(get_default("code_mode_max_timeout"))
DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT: float = float(get_default("code_mode_teardown_timeout"))
DEFAULT_CODE_MODE_BRIDGE: str = str(get_default("code_mode_bridge"))
DEFAULT_CODE_MODE_SANDBOX_MODE: str = str(get_default("code_mode_sandbox_mode"))
DEFAULT_CODE_MODE_SANDBOX_FILESYSTEM: str = str(get_default("code_mode_sandbox_filesystem"))
DEFAULT_CODE_MODE_SANDBOX_NETWORK: str = str(get_default("code_mode_sandbox_network"))

_VALID_BRIDGE_MODES: frozenset[str] = frozenset({"auto", "stdio", "http"})
_BRIDGE_BLOCKED_TOOLS: frozenset[str] = frozenset({"code_mode", "finish", "subagent"})
_SAFE_SUBPROCESS_ENV_KEYS: tuple[str, ...] = tuple(get_default("sandbox_safe_env_keys")) + (
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
)

_RESERVED_HELPER_NAMES: frozenset[str] = frozenset(
    {"tools", "ToolExecutionError", "__name__", "__builtins__"}
)


@dataclass(frozen=True)
class CodeModeHelper:
    """A Python helper client contributed to the ``code_mode`` execution namespace."""

    name: str
    code: str
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError(
                f"Invalid CodeModeHelper name {self.name!r}: must be a Python identifier."
            )
        if self.name in _RESERVED_HELPER_NAMES:
            raise ValueError(f"CodeModeHelper name {self.name!r} is reserved.")
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError(f"CodeModeHelper '{self.name}' must provide non-empty Python code.")


# Minimal Python preamble executed in host HTTP-bridge child processes before user code.
_RUNNER_PREAMBLE = """\
import json
import os
import sys
import urllib.error
import urllib.request

_BRIDGE_URL = os.environ["MICROHARNESS_CODE_BRIDGE_URL"]
_BRIDGE_TOKEN = os.environ["MICROHARNESS_CODE_BRIDGE_TOKEN"]
_USER_CODE = os.environ["MICROHARNESS_CODE_SOURCE"]
_HELPERS_RAW = os.environ.get("MICROHARNESS_CODE_HELPERS", "[]")


class ToolExecutionError(RuntimeError):
    def __init__(self, message: str, exit_code: int = 1):
        super().__init__(message)
        self.exit_code = exit_code


def _bridge_post(path: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{_BRIDGE_URL}{path}",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_BRIDGE_TOKEN}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Bridge HTTP {exc.code}: {detail}") from exc


class _ToolsClient:
    def list(self) -> list:
        return _bridge_post("/list", {}).get("tools", [])

    def search(self, query: str = "", limit: int | None = None) -> list:
        payload = {"query": query}
        if limit is not None:
            payload["limit"] = limit
        return _bridge_post("/search", payload).get("tools", [])

    def try_call(self, name: str, **kwargs) -> tuple:
        res = _bridge_post("/call", {"name": name, "arguments": kwargs})
        return int(res.get("exit_code", 0)), str(res.get("output", ""))

    def call(self, name: str, **kwargs) -> str:
        code, output = self.try_call(name, **kwargs)
        if code != 0:
            raise ToolExecutionError(output or f"Tool '{name}' failed with exit code {code}", code)
        return output


tools = _ToolsClient()

_exec_globals = {
    "__name__": "__main__",
    "tools": tools,
    "ToolExecutionError": ToolExecutionError,
}

for _helper in json.loads(_HELPERS_RAW):
    _helper_name = _helper["name"]
    _helper_code = _helper["code"]
    exec(compile(_helper_code, f"<code_mode_helper:{_helper_name}>", "exec"), _exec_globals)

exec(compile(_USER_CODE, "<code_mode>", "exec"), _exec_globals)
"""


# Stdio JSON-RPC preamble used inside Docker containers (including --docker-network none) and OS sandboxes.
_STDIO_RUNNER_PREAMBLE = """\
def _bootstrap():
    import io
    import json
    import os
    import sys
    import threading

    _proto_in_fd = os.dup(0)
    _proto_out_fd = os.dup(1)
    os.dup2(2, 1)
    _devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(_devnull_fd, 0)
    os.close(_devnull_fd)

    _proto_in = os.fdopen(_proto_in_fd, "r", encoding="utf-8", errors="replace", buffering=1)
    _proto_out = os.fdopen(_proto_out_fd, "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdin = io.StringIO("")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    class ToolExecutionError(RuntimeError):
        def __init__(self, message: str, exit_code: int = 1):
            super().__init__(message)
            self.exit_code = exit_code

    try:
        init_line = _proto_in.readline()
        if not init_line:
            raise RuntimeError("Missing code_mode/exec payload on stdio bridge.")
        init_msg = json.loads(init_line)
        params = init_msg.get("params") or {}
        bridge_token = str(params["token"])
        user_code = str(params["code"])
        helpers = params.get("helpers") or []

        next_id = 0
        _rpc_lock = threading.Lock()

        def _bridge_rpc(method: str, payload: dict) -> dict:
            nonlocal next_id
            with _rpc_lock:
                next_id += 1
                req_id = next_id
                req = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": {**payload, "token": bridge_token},
                }
                _proto_out.write(json.dumps(req, separators=(",", ":")) + "\\n")
                _proto_out.flush()
                resp_line = _proto_in.readline()
                if not resp_line:
                    raise RuntimeError("Code Mode stdio bridge closed unexpectedly.")
                resp = json.loads(resp_line)
                if resp.get("id") != req_id:
                    raise RuntimeError(
                        f"Bridge response id mismatch: expected {req_id}, got {resp.get('id')!r}."
                    )
                if "error" in resp and resp["error"] is not None:
                    err = resp["error"]
                    msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                    raise RuntimeError(f"Bridge error: {msg}")
                res = resp.get("result")
                return res if isinstance(res, dict) else {}

        class _ToolsClient:
            def list(self) -> list:
                return _bridge_rpc("tools/list", {}).get("tools", [])

            def search(self, query: str = "", limit: int | None = None) -> list:
                payload = {"query": query}
                if limit is not None:
                    payload["limit"] = limit
                return _bridge_rpc("tools/search", payload).get("tools", [])

            def try_call(self, name: str, **kwargs) -> tuple:
                res = _bridge_rpc("tools/call", {"name": name, "arguments": kwargs})
                return int(res.get("exit_code", 0)), str(res.get("output", ""))

            def call(self, name: str, **kwargs) -> str:
                code, output = self.try_call(name, **kwargs)
                if code != 0:
                    raise ToolExecutionError(
                        output or f"Tool '{name}' failed with exit code {code}", code
                    )
                return output

        exec_globals = {
            "__name__": "__main__",
            "tools": _ToolsClient(),
            "ToolExecutionError": ToolExecutionError,
        }
        for helper in helpers:
            exec(
                compile(helper["code"], f"<code_mode_helper:{helper['name']}>", "exec"),
                exec_globals,
            )
        exec(compile(user_code, "<code_mode>", "exec"), exec_globals)
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            sys.stderr.flush()
        except Exception:
            pass
        try:
            _proto_out.close()
        except Exception:
            pass
        try:
            _proto_in.close()
        except Exception:
            pass


_bootstrap()
"""


def _unwrap_inner_env(env: Any) -> Any:
    return unwrap_inner_env(env)


class _ToolBridgeDispatcher:
    """Shared authenticated dispatcher routing Code Mode calls through ``ToolRegistry``."""

    def __init__(self, registry_getter: Any):
        self._registry_getter = registry_getter
        self._token = secrets.token_urlsafe(32)
        self._step_counter = 0
        self._lock = threading.Lock()

    def authorize(self, token: Any) -> bool:
        return isinstance(token, str) and hmac.compare_digest(token, self._token)

    def dispatch_action(self, action: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        registry: ToolRegistry | None = self._registry_getter()
        if registry is None:
            return 503, {"error": "Tool registry is not initialized"}

        norm_action = action.strip()
        if norm_action in ("/list", "list", "tools/list"):
            items = [
                {
                    "name": t.name,
                    "description": t.description,
                    "deferred": registry.is_deferred(t.name),
                }
                for t in registry.registered_tools().values()
                if t.name not in _BRIDGE_BLOCKED_TOOLS
            ]
            return 200, {"tools": items}

        if norm_action in ("/search", "search", "tools/search"):
            query = body.get("query", "")
            if not isinstance(query, str):
                return 400, {"error": "'query' must be a string"}
            raw_limit = body.get("limit")
            limit = DEFAULT_TOOL_SEARCH_MAX_RESULTS
            if raw_limit is not None:
                if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit <= 0:
                    return 400, {"error": "'limit' must be a positive integer"}
                limit = min(raw_limit, DEFAULT_TOOL_SEARCH_MAX_RESULTS)
            candidates = [
                t
                for t in registry.registered_tools().values()
                if t.name not in _BRIDGE_BLOCKED_TOOLS
            ]
            matches = search_tools_by_query(candidates, query=query)[:limit]
            items = [
                {
                    "name": t.name,
                    "description": t.description,
                    "deferred": registry.is_deferred(t.name),
                    "modifies_files": bool(getattr(t, "modifies_files", False)),
                    "parallel_safe": bool(getattr(t, "parallel_safe", False)),
                    "parameters": _strip_schema_meta(t.parameters),
                }
                for t in matches
            ]
            return 200, {"tools": items}

        if norm_action in ("/call", "call", "tools/call"):
            tool_name = body.get("name")
            arguments = body.get("arguments")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return 400, {"error": "'name' must be a non-empty string"}
            clean_name = tool_name.strip()
            if clean_name in _BRIDGE_BLOCKED_TOOLS:
                return 200, {
                    "exit_code": 1,
                    "output": f"Error: Tool '{clean_name}' cannot be called from code_mode.",
                }
            if arguments is None:
                args_dict: dict[str, Any] = {}
            elif isinstance(arguments, dict):
                args_dict = arguments
            else:
                return 400, {"error": "'arguments' must be a JSON object"}

            with self._lock:
                self._step_counter += 1
                call_num = self._step_counter
            res = registry.dispatch(
                ToolCall(id=f"cm_{call_num}", name=clean_name, arguments=args_dict),
                step_index=call_num,
                truncate_output=False,
            )
            return 200, {"exit_code": res.exit_code, "output": res.output}

        return 404, {"error": f"Unknown path: {action}"}


class _ToolBridgeServer:
    """Loopback HTTP JSON bridge dispatching tool calls through ``ToolRegistry``."""

    def __init__(
        self,
        registry_getter: Any = None,
        *,
        dispatcher: _ToolBridgeDispatcher | None = None,
    ):
        self._dispatcher = (
            dispatcher if dispatcher is not None else _ToolBridgeDispatcher(registry_getter)
        )
        self._token = self._dispatcher._token
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str = ""

    def start(self) -> None:
        if self._httpd is not None:
            return
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def _authorized(self) -> bool:
                actual = self.headers.get("Authorization") or ""
                if not actual.startswith("Bearer "):
                    return False
                return parent._dispatcher.authorize(actual[len("Bearer ") :])

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if not self._authorized():
                    self._send_json(401, {"error": "Unauthorized"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return
                if length < 0:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return
                try:
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw) if raw else {}
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "Expected JSON object"})
                    return

                status, resp_payload = parent._dispatcher.dispatch_action(self.path, body)
                self._send_json(status, resp_payload)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="microharness-code-mode-bridge",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        httpd = self._httpd
        self._httpd = None
        self.url = ""
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass


class _StdioProcessSession:
    """Manages stdio pipes, JSON-RPC dispatching, and reader threads for one child process."""

    def __init__(self, proc: subprocess.Popen[str], dispatcher: _ToolBridgeDispatcher):
        self.proc = proc
        self.dispatcher = dispatcher
        self._stdin_lock = threading.Lock()
        self._stdin_closed = False
        self.stderr_lines: list[str] = []
        self.stderr_thread = threading.Thread(
            target=self._stderr_reader,
            args=(proc.stderr,),
            name="code-mode-stderr",
            daemon=True,
        )
        self.rpc_thread = threading.Thread(
            target=self._rpc_loop,
            args=(proc.stdout,),
            name="code-mode-stdio-rpc",
            daemon=True,
        )

    def start(self) -> None:
        self.stderr_thread.start()
        self.rpc_thread.start()

    def close_stdin(self) -> None:
        with self._stdin_lock:
            self._stdin_closed = True
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass

    def write_rpc(self, payload: dict[str, Any]) -> bool:
        encoded = json.dumps(payload, separators=(",", ":")) + "\n"
        with self._stdin_lock:
            if self._stdin_closed or self.proc.stdin is None:
                return False
            try:
                self.proc.stdin.write(encoded)
                self.proc.stdin.flush()
                return True
            except (OSError, ValueError):
                return False

    def _stderr_reader(self, pipe: Any) -> None:
        try:
            for line in pipe:
                self.stderr_lines.append(line)
        except (OSError, ValueError):
            pass

    def _handle_rpc_line(self, raw_line: str) -> None:
        stripped = raw_line.strip()
        if not stripped:
            return
        try:
            msg = json.loads(stripped)
        except json.JSONDecodeError:
            return
        if not isinstance(msg, dict) or "id" not in msg:
            return

        req_id = msg["id"]
        method = str(msg.get("method") or "")
        raw_params = msg.get("params")
        params: dict[str, Any] = dict(raw_params) if isinstance(raw_params, Mapping) else {}
        if not self.dispatcher.authorize(params.get("token")):
            self.write_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32001, "message": "Unauthorized"},
                }
            )
            return

        status, resp_payload = self.dispatcher.dispatch_action(method, params)
        if status >= 400:
            self.write_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32000 - status,
                        "message": str(resp_payload.get("error") or "Bridge error"),
                    },
                }
            )
            return
        self.write_rpc({"jsonrpc": "2.0", "id": req_id, "result": resp_payload})

    def _rpc_loop(self, pipe: Any) -> None:
        try:
            for raw_line in pipe:
                self._handle_rpc_line(raw_line)
        except (OSError, ValueError):
            pass

    def join_threads(self) -> None:
        self.stderr_thread.join(timeout=DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT)
        self.rpc_thread.join(timeout=DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT)

    def close(self) -> None:
        self.close_stdin()
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _spawn_code_mode_process(
    prepared: PreparedSandboxCommand,
    dispatcher: _ToolBridgeDispatcher,
    *,
    code: str,
    helpers: Sequence[CodeModeHelper],
) -> _StdioProcessSession:
    """Starts the sandboxed Code Mode subprocess, reader threads, and initial exec RPC."""
    proc = subprocess.Popen(
        prepared.cmd,
        cwd=prepared.cwd,
        env=prepared.env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=(os.name == "posix" and prepared.backend != "docker"),
    )
    session = _StdioProcessSession(proc, dispatcher)
    session.start()
    init_payload = {
        "jsonrpc": "2.0",
        "method": "code_mode/exec",
        "params": {
            "token": dispatcher._token,
            "code": code,
            "helpers": [{"name": h.name, "code": h.code} for h in helpers],
        },
    }
    session.write_rpc(init_payload)
    return session


def _terminate_timed_out_process(
    session: _StdioProcessSession, prepared: PreparedSandboxCommand
) -> None:
    if prepared.backend == "docker":
        prepared.cleanup_container_exec()
    elif os.name == "posix":
        try:
            os.killpg(session.proc.pid, signal.SIGKILL)
        except OSError:
            session.proc.kill()
    else:
        session.proc.kill()

    session.close_stdin()
    try:
        session.proc.wait(timeout=DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT)
    except subprocess.TimeoutExpired:
        try:
            session.proc.kill()
        except OSError:
            pass
        try:
            session.proc.wait(timeout=DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT)
        except (subprocess.TimeoutExpired, OSError):
            pass


def _collect_process_output(
    session: _StdioProcessSession,
    prepared: PreparedSandboxCommand,
    *,
    timeout: float,
) -> tuple[int, bool, str]:
    """Waits for subprocess completion or timeout, tears down pipes/threads, and returns output."""
    try:
        returncode = session.proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _terminate_timed_out_process(session, prepared)
        session.join_threads()
        return 124, True, "".join(session.stderr_lines)

    session.close_stdin()
    session.join_threads()
    return returncode, False, "".join(session.stderr_lines)


def _normalize_code_mode_result(
    returncode: int,
    raw_output: str,
    *,
    timed_out: bool,
    timeout: float,
) -> tuple[int, str]:
    """Formats the final ``(exit_code, output)`` tuple for completed or timed-out Code Mode runs."""
    if timed_out:
        partial = raw_output.rstrip()
        msg = f"[code_mode timed out after {timeout} seconds]"
        return 124, f"{partial}\n{msg}".strip()

    output = raw_output.strip()
    if returncode == 0 and not output:
        output = "(code_mode completed with no output; use print(...) to return results)"
    return returncode, output


def _execute_stdio_code_mode(
    prepared: PreparedSandboxCommand,
    dispatcher: _ToolBridgeDispatcher,
    *,
    code: str,
    helpers: Sequence[CodeModeHelper],
    timeout: float,
) -> tuple[int, str]:
    """Runs a Code Mode child over newline-delimited JSON-RPC ``stdio``."""
    session: _StdioProcessSession | None = None
    try:
        session = _spawn_code_mode_process(prepared, dispatcher, code=code, helpers=helpers)
        returncode, timed_out, raw_output = _collect_process_output(
            session, prepared, timeout=timeout
        )
        return _normalize_code_mode_result(
            returncode, raw_output, timed_out=timed_out, timeout=timeout
        )
    finally:
        if session is not None:
            session.close()
        prepared.cleanup()


class CodeModeTool:
    """Executes a Python script that batches and filters tool calls via a local bridge."""

    name = "code_mode"
    modifies_files = True
    _BASE_DESCRIPTION = (
        "Run a Python script to batch, loop, filter, and orchestrate multiple tool calls "
        "in one turn. Available globals: `tools.list()`, `tools.search(query='')`, "
        "`tools.call(name, **kwargs)`, `tools.try_call(name, **kwargs)`"
    )

    def __init__(
        self,
        provider: CodeModeToolProvider,
        env: Environment | None = None,
        *,
        timeout: float = DEFAULT_CODE_MODE_TIMEOUT,
        max_timeout: float = DEFAULT_CODE_MODE_MAX_TIMEOUT,
        helpers: Sequence[CodeModeHelper] = (),
    ):
        self._provider = provider
        self.env = env
        self.timeout = timeout
        self.max_timeout = max(max_timeout, timeout)
        self._helpers = tuple(helpers)
        helper_docs = [h.description.strip() for h in self._helpers if h.description.strip()]
        extra_globals = f", {', '.join(helper_docs)}" if helper_docs else ""
        self.description = (
            f"{self._BASE_DESCRIPTION}{extra_globals}. "
            "Print only the final concise output you need back in context."
        )
        helper_names = ", ".join(f"`{h.name}`" for h in self._helpers)
        code_desc = (
            f"Python 3 script body using `tools` (and {helper_names}) helpers and `print(...)`."
            if helper_names
            else "Python 3 script body using `tools` helper and `print(...)`."
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": code_desc,
                },
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in seconds.",
                },
            },
            "required": ["code"],
        }

    def execute(self, code: str, timeout: float | None = None) -> tuple[int, str]:
        if not isinstance(code, str) or not code.strip():
            return 1, "Error: 'code' must be a non-empty Python script string."

        if timeout is None:
            effective_timeout = self.timeout
        elif (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return 1, f"Error: invalid code_mode timeout {timeout!r}. Must be a positive number."
        else:
            effective_timeout = min(float(timeout), self.max_timeout)

        active_env = self.env or self._provider.env
        if is_read_only_environment(active_env):
            return 1, "Error: code_mode is not allowed in read-only mode."

        container = get_container_env(active_env)
        if container is not None and not container.is_running:
            return 1, "Error: Docker container is not running."

        policy = self._provider.sandbox_policy
        effective_docker = bool(self._provider.docker or container is not None)
        backend, reason = resolve_sandbox_backend(
            policy,
            env=active_env,
            sandboxed=self._provider.sandboxed,
            docker=effective_docker,
            allow_in_sandbox=False,
        )
        if backend is None:
            if (
                policy.mode == "auto"
                and self._provider.sandboxed
                and not policy.explicit
                and not effective_docker
                and container is None
            ):
                print(
                    f"Warning: code_mode OS sandbox unavailable ({reason}); "
                    "falling back to host execution with stdio bridge and stripped env.",
                    file=sys.stderr,
                )
                backend = "host"
            else:
                return 1, f"Error: code_mode sandbox unavailable: {reason}"

        helpers = self._provider.get_helpers()
        use_stdio = (
            backend != "host" or self._provider.bridge == "stdio" or self._provider.sandboxed
        )

        if use_stdio:
            dispatcher = self._provider.get_dispatcher()
            py_exe = "python3" if backend == "docker" else sys.executable
            try:
                prepared = prepare_sandboxed_command(
                    [py_exe, "-c", _STDIO_RUNNER_PREAMBLE],
                    backend=backend,
                    policy=policy,
                    env=active_env,
                    extra_env={"PYTHONIOENCODING": "utf-8"},
                    allow_network_tools=self._provider.allow_network_tools,
                    inherit_host_env_when_unsandboxed=False,
                )
            except Exception as exc:
                return 1, f"Error preparing code_mode sandbox: {exc}"

            returncode, output = _execute_stdio_code_mode(
                prepared,
                dispatcher,
                code=code,
                helpers=helpers,
                timeout=effective_timeout,
            )
            if (
                backend == "docker"
                and returncode == 127
                and "python3" in output
                and "not found" in output
            ):
                try:
                    retry_prepared = prepare_sandboxed_command(
                        ["python", "-c", _STDIO_RUNNER_PREAMBLE],
                        backend=backend,
                        policy=policy,
                        env=active_env,
                        extra_env={"PYTHONIOENCODING": "utf-8"},
                        allow_network_tools=self._provider.allow_network_tools,
                        inherit_host_env_when_unsandboxed=False,
                    )
                except Exception as exc:
                    return 1, f"Error preparing code_mode sandbox: {exc}"
                return _execute_stdio_code_mode(
                    retry_prepared,
                    dispatcher,
                    code=code,
                    helpers=helpers,
                    timeout=effective_timeout,
                )
            return returncode, output

        # Host HTTP loopback bridge path (default when not sandboxed/docker and bridge != 'stdio')
        bridge_url, bridge_token = self._provider.ensure_bridge()
        # Strip inherited host API keys/tokens; bridged tools keep parent env access.
        proc_env = {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}
        proc_env["MICROHARNESS_CODE_BRIDGE_URL"] = bridge_url
        proc_env["MICROHARNESS_CODE_BRIDGE_TOKEN"] = bridge_token
        proc_env["MICROHARNESS_CODE_SOURCE"] = code
        proc_env["MICROHARNESS_CODE_HELPERS"] = json.dumps(
            [{"name": h.name, "code": h.code} for h in helpers]
        )
        proc_env["PYTHONIOENCODING"] = "utf-8"

        inner_env = _unwrap_inner_env(active_env)
        cwd = (
            str(inner_env.workspace_dir) if isinstance(inner_env, Environment) else str(Path.cwd())
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RUNNER_PREAMBLE],
                cwd=cwd,
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
            )
            return _normalize_code_mode_result(
                proc.returncode, proc.stdout, timed_out=False, timeout=effective_timeout
            )
        except subprocess.TimeoutExpired as exc:
            out_raw = exc.stdout
            partial = (
                out_raw.decode("utf-8", errors="replace")
                if isinstance(out_raw, bytes)
                else (out_raw or "")
            )
            return _normalize_code_mode_result(
                124, partial, timed_out=True, timeout=effective_timeout
            )


class CodeModeToolProvider:
    """``ToolProvider`` managing the local/sandboxed tool bridge for :class:`CodeModeTool`."""

    name = "code_mode"

    def __init__(
        self,
        registry_getter: Any,
        helpers: Sequence[CodeModeHelper] | Callable[[], Sequence[CodeModeHelper]] = (),
        *,
        sandboxed: bool = False,
        docker: bool = False,
        allow_network_tools: bool = True,
        sandbox_policy: SandboxPolicy | Mapping[str, Any] | str | bool | None = None,
        bridge: str = DEFAULT_CODE_MODE_BRIDGE,
    ):
        norm_bridge = str(bridge or DEFAULT_CODE_MODE_BRIDGE).strip().lower()
        if norm_bridge not in _VALID_BRIDGE_MODES:
            raise ValueError(
                f"Unsupported code_mode bridge {bridge!r}. Valid options: {sorted(_VALID_BRIDGE_MODES)}."
            )
        self._registry_getter = registry_getter
        self._helpers_source = helpers
        self.sandboxed = bool(sandboxed)
        self.docker = bool(docker)
        self.allow_network_tools = bool(allow_network_tools)
        self.bridge = norm_bridge
        self.sandbox_policy = (
            sandbox_policy
            if isinstance(sandbox_policy, SandboxPolicy)
            else SandboxPolicy.from_raw(
                sandbox_policy,
                field_prefix="code_mode.sandbox",
                default_mode=DEFAULT_CODE_MODE_SANDBOX_MODE,
                default_filesystem=DEFAULT_CODE_MODE_SANDBOX_FILESYSTEM,
                default_network=DEFAULT_CODE_MODE_SANDBOX_NETWORK,
                default_inherit_host_env=False,
            )
        )
        self.env: Environment | None = None
        self._dispatcher: _ToolBridgeDispatcher | None = None
        self._bridge: _ToolBridgeServer | None = None

    def get_helpers(self) -> list[CodeModeHelper]:
        if isinstance(self._helpers_source, Sequence):
            raw = self._helpers_source
        else:
            raw = self._helpers_source()
        seen: dict[str, CodeModeHelper] = {}
        for item in raw:
            if isinstance(item, CodeModeHelper):
                seen[item.name] = item
        return list(seen.values())

    def startup(self, env: Any) -> None:
        self.teardown()
        self.env = env if isinstance(env, Environment) else None

    def get_dispatcher(self) -> _ToolBridgeDispatcher:
        if self._dispatcher is None:
            self._dispatcher = _ToolBridgeDispatcher(self._registry_getter)
        return self._dispatcher

    def ensure_bridge(self) -> tuple[str, str]:
        if self._bridge is None:
            bridge = _ToolBridgeServer(dispatcher=self.get_dispatcher())
            bridge.start()
            self._bridge = bridge
        return self._bridge.url, self._bridge._token

    def get_tools(self) -> list[CodeModeTool]:
        return [CodeModeTool(self, env=self.env, helpers=self.get_helpers())]

    def prompt_summary(self) -> str:
        helpers = self.get_helpers()
        helper_calls = ", ".join(f"`{h.name}`" for h in helpers)
        extra = f" and {helper_calls}" if helper_calls else ""
        return (
            f"Code Mode enabled: use `code_mode` to run a Python script calling `tools.call(...)`"
            f"{extra} in batches and print only the distilled result."
        )

    def teardown(self) -> None:
        bridge = self._bridge
        self._bridge = None
        self._dispatcher = None
        if bridge is not None:
            bridge.close()
