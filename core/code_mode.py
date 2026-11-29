"""Python Code Mode: programmatic multi-tool batching over a local authenticated bridge.

Exposes a single ``code_mode`` tool that executes a short Python script inside
a subprocess bound to the active workspace, providing ``tools`` and ``mcp``
helpers that dispatch back through :class:`~core.tools.ToolRegistry` so all
hooks, permission checks, read-only boundaries, and output spillover apply.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.defaults import get_default
from core.environment import ContainerEnvironment, Environment, is_read_only_environment
from core.types import ToolCall

if TYPE_CHECKING:
    from core.tools import ToolRegistry

DEFAULT_CODE_MODE_TIMEOUT: float = float(get_default("code_mode_timeout"))
DEFAULT_CODE_MODE_MAX_TIMEOUT: float = float(get_default("code_mode_max_timeout"))

_BRIDGE_BLOCKED_TOOLS: frozenset[str] = frozenset({"code_mode", "finish", "subagent"})
_SAFE_SUBPROCESS_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "SYSTEMROOT",
)

# Minimal Python preamble executed in the child process before user code.
_RUNNER_PREAMBLE = """\
import json
import os
import sys
import urllib.error
import urllib.request

_BRIDGE_URL = os.environ["MICROHARNESS_CODE_BRIDGE_URL"]
_BRIDGE_TOKEN = os.environ["MICROHARNESS_CODE_BRIDGE_TOKEN"]
_USER_CODE = os.environ["MICROHARNESS_CODE_SOURCE"]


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

    def try_call(self, name: str, **kwargs) -> tuple:
        res = _bridge_post("/call", {"name": name, "arguments": kwargs})
        return int(res.get("exit_code", 0)), str(res.get("output", ""))

    def call(self, name: str, **kwargs) -> str:
        code, output = self.try_call(name, **kwargs)
        if code != 0:
            raise ToolExecutionError(output or f"Tool '{name}' failed with exit code {code}", code)
        return output


class _McpClient:
    def search(self, query: str = "", server: str | None = None, limit: int | None = None) -> list:
        args = {"query": query}
        if server is not None:
            args["server"] = server
        if limit is not None:
            args["limit"] = limit
        out = tools.call("mcp_search", **args)
        if out.startswith("No MCP tools matched"):
            return []
        raw_json = out.split("\\n[Showing ", 1)[0]
        return json.loads(raw_json)

    def call(self, server: str, tool: str, **kwargs) -> str:
        return tools.call("mcp_call", server=server, tool=tool, arguments=kwargs)

    def call_json(self, server: str, tool: str, **kwargs):
        return json.loads(self.call(server, tool, **kwargs))


tools = _ToolsClient()
mcp = _McpClient()

_exec_globals = {
    "__name__": "__main__",
    "tools": tools,
    "mcp": mcp,
    "ToolExecutionError": ToolExecutionError,
}
exec(compile(_USER_CODE, "<code_mode>", "exec"), _exec_globals)
"""


def _unwrap_inner_env(env: Any) -> Any:
    seen: set[int] = set()
    cur = env
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "_inner", None)
        if inner is None:
            break
        cur = inner
    return cur


class _ToolBridgeServer:
    """Loopback HTTP JSON bridge dispatching tool calls through ``ToolRegistry``."""

    def __init__(self, registry_getter: Any):
        self._registry_getter = registry_getter
        self._token = secrets.token_urlsafe(32)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._step_counter = 0
        self._lock = threading.Lock()
        self.url: str = ""

    def start(self) -> None:
        if self._httpd is not None:
            return
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def _authorized(self) -> bool:
                expected = f"Bearer {parent._token}"
                actual = self.headers.get("Authorization") or ""
                return hmac.compare_digest(actual, expected)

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
                registry: ToolRegistry | None = parent._registry_getter()
                if registry is None:
                    self._send_json(503, {"error": "Tool registry is not initialized"})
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

                if self.path == "/list":
                    items = [
                        {
                            "name": t.name,
                            "description": t.description,
                            "deferred": registry.is_deferred(t.name),
                        }
                        for t in registry.registered_tools().values()
                        if t.name not in _BRIDGE_BLOCKED_TOOLS
                    ]
                    self._send_json(200, {"tools": items})
                    return

                if self.path == "/call":
                    tool_name = body.get("name")
                    arguments = body.get("arguments")
                    if not isinstance(tool_name, str) or not tool_name.strip():
                        self._send_json(400, {"error": "'name' must be a non-empty string"})
                        return
                    clean_name = tool_name.strip()
                    if clean_name in _BRIDGE_BLOCKED_TOOLS:
                        self._send_json(
                            200,
                            {
                                "exit_code": 1,
                                "output": f"Error: Tool '{clean_name}' cannot be called from code_mode.",
                            },
                        )
                        return
                    if arguments is None:
                        args_dict: dict[str, Any] = {}
                    elif isinstance(arguments, dict):
                        args_dict = arguments
                    else:
                        self._send_json(400, {"error": "'arguments' must be a JSON object"})
                        return

                    with parent._lock:
                        parent._step_counter += 1
                        call_num = parent._step_counter
                    res = registry.dispatch(
                        ToolCall(id=f"cm_{call_num}", name=clean_name, arguments=args_dict),
                        step_index=call_num,
                    )
                    self._send_json(200, {"exit_code": res.exit_code, "output": res.output})
                    return

                self._send_json(404, {"error": f"Unknown path: {self.path}"})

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


class CodeModeTool:
    """Executes a Python script that batches and filters tool/MCP calls via a local bridge."""

    name = "code_mode"
    modifies_files = True
    description = (
        "Run a Python script to batch, loop, filter, and orchestrate multiple tool or MCP calls "
        "in one turn. Available globals: `tools.list()`, `tools.call(name, **kwargs)`, "
        "`tools.try_call(name, **kwargs)`, `mcp.search(query, server=None)`, "
        "`mcp.call(server, tool, **kwargs)`, and `mcp.call_json(server, tool, **kwargs)`. "
        "Print only the final concise output you need back in context."
    )
    parameters = {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python 3 script body using `tools` and/or `mcp` helpers and `print(...)`.",
            },
            "timeout": {
                "type": "number",
                "description": "Optional timeout in seconds.",
            },
        },
        "required": ["code"],
    }

    def __init__(
        self,
        provider: CodeModeToolProvider,
        env: Environment | None = None,
        *,
        timeout: float = DEFAULT_CODE_MODE_TIMEOUT,
        max_timeout: float = DEFAULT_CODE_MODE_MAX_TIMEOUT,
    ):
        self._provider = provider
        self.env = env
        self.timeout = timeout
        self.max_timeout = max(max_timeout, timeout)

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
        if isinstance(_unwrap_inner_env(active_env), ContainerEnvironment):
            return 1, "Error: code_mode cannot run inside a Docker container environment."

        bridge_url, bridge_token = self._provider.ensure_bridge()
        # Strip inherited host API keys/tokens; bridged tools keep parent env access.
        proc_env = {k: os.environ[k] for k in _SAFE_SUBPROCESS_ENV_KEYS if k in os.environ}
        proc_env["MICROHARNESS_CODE_BRIDGE_URL"] = bridge_url
        proc_env["MICROHARNESS_CODE_BRIDGE_TOKEN"] = bridge_token
        proc_env["MICROHARNESS_CODE_SOURCE"] = code
        proc_env["PYTHONIOENCODING"] = "utf-8"

        cwd = (
            str(active_env.workspace_dir)
            if isinstance(active_env, Environment)
            else str(Path.cwd())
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
            output = proc.stdout.strip()
            if proc.returncode == 0 and not output:
                output = "(code_mode completed with no output; use print(...) to return results)"
            return proc.returncode, output
        except subprocess.TimeoutExpired as exc:
            out_raw = exc.stdout
            partial = (
                out_raw.decode("utf-8", errors="replace")
                if isinstance(out_raw, bytes)
                else (out_raw or "")
            )
            msg = f"[code_mode timed out after {effective_timeout} seconds]"
            return 124, f"{partial.rstrip()}\n{msg}".strip()


class CodeModeToolProvider:
    """``ToolProvider`` managing the local tool bridge for :class:`CodeModeTool`."""

    name = "code_mode"

    def __init__(self, registry_getter: Any):
        self._registry_getter = registry_getter
        self.env: Environment | None = None
        self._bridge: _ToolBridgeServer | None = None

    def startup(self, env: Any) -> None:
        self.teardown()
        self.env = env if isinstance(env, Environment) else None

    def ensure_bridge(self) -> tuple[str, str]:
        if self._bridge is None:
            bridge = _ToolBridgeServer(self._registry_getter)
            bridge.start()
            self._bridge = bridge
        return self._bridge.url, self._bridge._token

    def get_tools(self) -> list[CodeModeTool]:
        return [CodeModeTool(self, env=self.env)]

    def prompt_summary(self) -> str:
        return (
            "Code Mode enabled: use `code_mode` to run a Python script calling `tools.call(...)` "
            "or `mcp.search(...)`/`mcp.call(...)` in batches and print only the distilled result."
        )

    def teardown(self) -> None:
        bridge = self._bridge
        self._bridge = None
        if bridge is not None:
            bridge.close()
