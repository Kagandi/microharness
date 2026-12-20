"""First-party zero-dependency Model Context Protocol (MCP) tool provider.

Implements JSON-RPC 2.0 over ``stdio`` (``subprocess.Popen``, optionally inside
Docker ``exec -i`` or OS sandboxes ``sandbox-exec`` / ``bwrap``), Streamable HTTP,
and legacy HTTP+SSE using only Python's standard library. Exposes configured MCP
servers via progressive disclosure (``mcp_search`` + ``mcp_call``) by default,
or directly as ``mcp__<server>__<tool>`` tools when ``direct`` mode is enabled.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core import __version__ as _CORE_VERSION
from core.code_mode import CodeModeHelper
from core.config import _coerce_bool, _parse_optional_positive_number
from core.environment import Environment, is_read_only_environment
from core.protocols import ModelCancelledError
from core.sandbox import (
    PreparedSandboxCommand,
    SandboxPolicy,
    is_workspace_local_command,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
    unwrap_inner_env,
    validate_url_allowed_hosts,
)
from core.tools import Tool
from core.tracer import register_action_formatter
from core.types import (
    ContentPart,
    ToolOutput,
    build_image_part_from_base64,
    describe_image_part,
)
from plugins.mcp.config import (
    get_mcp_default,
    normalize_mcp_auto_direct_max_tools,
    normalize_mcp_mode,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_STARTUP_TIMEOUT: float = float(get_mcp_default("mcp_startup_timeout"))
DEFAULT_MCP_CALL_TIMEOUT: float = float(get_mcp_default("mcp_call_timeout"))
DEFAULT_MCP_TEARDOWN_TIMEOUT: float = float(get_mcp_default("mcp_teardown_timeout"))
DEFAULT_MCP_CANCEL_POLL_INTERVAL: float = float(get_mcp_default("mcp_cancel_poll_interval"))
DEFAULT_MCP_MAX_SEARCH_RESULTS: int = int(get_mcp_default("mcp_max_search_results"))
DEFAULT_MCP_AUTO_DIRECT_MAX_TOOLS: int = normalize_mcp_auto_direct_max_tools(
    get_mcp_default("mcp_auto_direct_max_tools")
)
DEFAULT_MCP_SANDBOX_MODE: str = str(get_mcp_default("mcp_sandbox_mode"))
DEFAULT_MCP_SANDBOX_FILESYSTEM: str = str(get_mcp_default("mcp_sandbox_filesystem"))
DEFAULT_MCP_SANDBOX_NETWORK: str = str(get_mcp_default("mcp_sandbox_network"))
DEFAULT_MCP_SANDBOX_INHERIT_HOST_ENV: bool = bool(get_mcp_default("mcp_sandbox_inherit_host_env"))

_MCP_CLIENT_CODE = """\
import json as _json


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
        return _json.loads(raw_json)

    def call(self, server: str, tool: str, **kwargs) -> str:
        return tools.call("mcp_call", server=server, tool=tool, arguments=kwargs)

    def call_json(self, server: str, tool: str, **kwargs):
        return _json.loads(self.call(server, tool, **kwargs))


mcp = _McpClient()
"""

MCP_CODE_MODE_HELPER = CodeModeHelper(
    name="mcp",
    code=_MCP_CLIENT_CODE,
    description=(
        "`mcp.search(query, server=None)`, `mcp.call(server, tool, **kwargs)`, "
        "`mcp.call_json(server, tool, **kwargs)`"
    ),
)

_TOOL_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SEARCH_TOKEN_SPLIT_RE = re.compile(r"[\s_/.-]+")
_SEARCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
    }
)


def _sanitize_identifier(value: str, fallback: str = "item") -> str:
    cleaned = _TOOL_NAME_SANITIZE_RE.sub("_", value).strip("_")
    return cleaned or fallback


def _resolve_env_reference(value: str) -> str:
    """Resolves ``env:VAR`` and ``Bearer env:VAR`` references from ``os.environ``."""
    stripped = value.strip()
    if stripped.startswith("env:"):
        return os.environ.get(stripped[4:].strip(), "")
    if stripped.lower().startswith("bearer env:"):
        var_name = stripped[len("bearer env:") :].strip()
        token = os.environ.get(var_name, "")
        return f"Bearer {token}" if token else ""
    return value


def _resolve_env_map(
    raw_map: Mapping[str, Any] | None, *, drop_empty_resolved: bool = False
) -> dict[str, str]:
    if not raw_map:
        return {}
    out: dict[str, str] = {}
    for k, v in raw_map.items():
        if v is None:
            continue
        raw_str = str(v)
        resolved = _resolve_env_reference(raw_str)
        if (
            drop_empty_resolved
            and resolved == ""
            and raw_str.strip().lower().startswith(("env:", "bearer env:"))
        ):
            continue
        out[str(k)] = resolved
    return out


def _normalize_input_schema(raw_schema: Any) -> dict[str, Any]:
    """Ensures an MCP tool ``inputSchema`` is safe for ``ToolRegistry`` introspection."""
    if not isinstance(raw_schema, dict):
        return {"type": "object", "properties": {}}
    schema = {str(k): v for k, v in raw_schema.items() if k != "$schema"}
    raw_props = schema.get("properties")
    if isinstance(raw_props, dict):
        schema["properties"] = {
            str(k): dict(v) if isinstance(v, dict) else {"type": "any"}
            for k, v in raw_props.items()
        }
    else:
        schema["properties"] = {}
    return schema


@dataclass(frozen=True)
class McpToolDescriptor:
    """Normalized metadata for one tool advertised by an MCP server."""

    server: str
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = False


@dataclass(frozen=True)
class McpServerConfig:
    """Validated MCP server entry parsed from layered configuration."""

    name: str
    transport: str  # "stdio" | "http" | "sse"
    scope: str = "global"
    description: str = ""
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    mode: str | None = None
    required: bool = False
    allow_in_sandbox: bool = False
    startup_timeout: float = DEFAULT_MCP_STARTUP_TIMEOUT
    call_timeout: float = DEFAULT_MCP_CALL_TIMEOUT
    sandbox: SandboxPolicy = field(default_factory=SandboxPolicy)

    @classmethod
    def from_mapping(cls, name: str, raw: Mapping[str, Any]) -> McpServerConfig:
        raw_cmd = raw.get("command")
        raw_url = raw.get("url")
        has_cmd = raw_cmd is not None and raw_cmd != ""
        has_url = raw_url is not None and raw_url != ""
        if has_cmd and has_url:
            raise ValueError(
                f"MCP server '{name}' cannot specify both 'command' (stdio) and 'url' (http)."
            )
        if not has_cmd and not has_url:
            raise ValueError(
                f"MCP server '{name}' must specify either 'command' (stdio) or 'url' (http)."
            )

        raw_mode = raw.get("mode")
        if raw_mode is None and _coerce_bool(raw.get("direct", False)):
            raw_mode = "direct"
        mode = normalize_mcp_mode(str(raw_mode)) if raw_mode is not None else None

        startup_timeout = _parse_optional_positive_number(
            raw.get("startup_timeout"),
            f"mcp_servers['{name}'].startup_timeout",
            as_float=True,
            default=DEFAULT_MCP_STARTUP_TIMEOUT,
        )
        call_timeout = _parse_optional_positive_number(
            raw.get("call_timeout"),
            f"mcp_servers['{name}'].call_timeout",
            as_float=True,
            default=DEFAULT_MCP_CALL_TIMEOUT,
        )
        required = _coerce_bool(raw.get("required", False))
        allow_in_sandbox = _coerce_bool(raw.get("allow_in_sandbox", False))

        if has_cmd:
            if not isinstance(raw_cmd, str) or not raw_cmd.strip():
                raise ValueError(f"MCP server '{name}' 'command' must be a non-empty string.")
            raw_args = raw.get("args")
            if raw_args is None:
                raw_args = ()
            elif isinstance(raw_args, str) or not isinstance(raw_args, Sequence):
                raise ValueError(f"MCP server '{name}' 'args' must be a list of strings.")
            for arg in raw_args:
                if not isinstance(arg, str):
                    raise ValueError(f"MCP server '{name}' 'args' items must be strings.")
            raw_env = raw.get("env")
            if raw_env is not None and not isinstance(raw_env, Mapping):
                raise ValueError(f"MCP server '{name}' 'env' must be an object.")
            raw_cwd = raw.get("cwd")
            if raw_cwd is not None and not isinstance(raw_cwd, str):
                raise ValueError(f"MCP server '{name}' 'cwd' must be a string.")
            sandbox = SandboxPolicy.from_raw(
                raw.get("sandbox"),
                field_prefix=f"mcp_servers['{name}'].sandbox",
                default_mode=DEFAULT_MCP_SANDBOX_MODE,
                default_filesystem=DEFAULT_MCP_SANDBOX_FILESYSTEM,
                default_network=DEFAULT_MCP_SANDBOX_NETWORK,
                default_inherit_host_env=DEFAULT_MCP_SANDBOX_INHERIT_HOST_ENV,
            )
            return cls(
                name=name,
                transport="stdio",
                scope=str(raw.get("scope", "global")),
                description=str(raw.get("description") or "").strip(),
                command=raw_cmd.strip(),
                args=tuple(raw_args),
                env=_resolve_env_map(raw_env),
                cwd=raw_cwd.strip() if isinstance(raw_cwd, str) and raw_cwd.strip() else None,
                mode=mode,
                required=required,
                allow_in_sandbox=allow_in_sandbox,
                startup_timeout=startup_timeout,
                call_timeout=call_timeout,
                sandbox=sandbox,
            )

        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ValueError(f"MCP server '{name}' 'url' must be a non-empty string.")
        url = raw_url.strip()
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"MCP server '{name}' url must be an absolute http(s) URL, got: {url!r}"
            )
        raw_transport = (
            raw.get("transport") if raw.get("transport") is not None else raw.get("type")
        )
        if raw_transport is not None:
            transport = str(raw_transport).strip().lower()
            if transport in ("streamable-http", "streamable_http"):
                transport = "http"
            if transport not in ("http", "sse"):
                raise ValueError(
                    f"MCP server '{name}' unsupported HTTP transport {raw_transport!r}."
                )
        elif parsed.path.rstrip("/").endswith("/sse"):
            transport = "sse"
        else:
            transport = "http"
        raw_headers = raw.get("headers")
        if raw_headers is not None and not isinstance(raw_headers, Mapping):
            raise ValueError(f"MCP server '{name}' 'headers' must be an object.")
        sandbox = SandboxPolicy.from_raw(
            raw.get("sandbox"),
            field_prefix=f"mcp_servers['{name}'].sandbox",
            default_mode=DEFAULT_MCP_SANDBOX_MODE,
            default_filesystem=DEFAULT_MCP_SANDBOX_FILESYSTEM,
            default_network="inherit",
            default_inherit_host_env=DEFAULT_MCP_SANDBOX_INHERIT_HOST_ENV,
        )
        return cls(
            name=name,
            transport=transport,
            scope=str(raw.get("scope", "global")),
            description=str(raw.get("description") or "").strip(),
            url=url,
            headers=_resolve_env_map(raw_headers, drop_empty_resolved=True),
            mode=mode,
            required=required,
            allow_in_sandbox=allow_in_sandbox,
            startup_timeout=startup_timeout,
            call_timeout=call_timeout,
            sandbox=sandbox,
        )


def _extract_rpc_result(payload: dict[str, Any]) -> Any:
    if "error" in payload and payload["error"] is not None:
        err = payload["error"]
        if isinstance(err, dict):
            code = err.get("code", "")
            msg = err.get("message", str(err))
            raise RuntimeError(f"MCP JSON-RPC error {code}: {msg}".strip())
        raise RuntimeError(f"MCP JSON-RPC error: {err}")
    return payload.get("result")


class _AllowlistRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents HTTP redirects from escaping ``sandbox.allowed_hosts``."""

    def __init__(self, allowed_hosts: tuple[str, ...]):
        self._allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        ok, reason = validate_url_allowed_hosts(newurl, self._allowed_hosts)
        if not ok:
            raise urllib.error.URLError(
                f"Redirect to {newurl!r} blocked by sandbox allowed_hosts: {reason}"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_http_opener(allowed_hosts: tuple[str, ...]) -> urllib.request.OpenerDirector:
    if allowed_hosts:
        return urllib.request.build_opener(_AllowlistRedirectHandler(allowed_hosts))
    return urllib.request.build_opener()


def _wait_queue_with_cancel(
    waiter: queue.Queue[dict[str, Any]],
    timeout: float,
    cancel_probe: Callable[[], bool] | None,
    *,
    poll_interval: float = DEFAULT_MCP_CANCEL_POLL_INTERVAL,
) -> dict[str, Any]:
    """Waits on ``waiter`` up to ``timeout`` seconds, aborting promptly when cancelled."""
    if cancel_probe is None:
        return waiter.get(timeout=timeout)
    deadline = time.monotonic() + max(0.0, timeout)
    interval = max(0.01, float(poll_interval))
    while True:
        if cancel_probe():
            raise ModelCancelledError("MCP request cancelled.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise queue.Empty
        try:
            return waiter.get(timeout=min(interval, remaining))
        except queue.Empty:
            continue


class _StdioMcpTransport:
    """Newline-delimited JSON-RPC 2.0 transport over subprocess stdio."""

    def __init__(
        self,
        config: McpServerConfig,
        logs_dir: Path | None = None,
        prepared: PreparedSandboxCommand | None = None,
    ):
        self.config = config
        self._logs_dir = logs_dir
        self._prepared = prepared
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_file: Any = None
        self._reader_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._closed = False
        self._use_process_group = False
        self._cancel_probe: Callable[[], bool] | None = None

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        self._cancel_probe = probe

    def start(self) -> None:
        if self._prepared is not None:
            cmd = self._prepared.cmd
            merged_env: dict[str, str] | None = self._prepared.env
            cwd = self._prepared.cwd
            self._use_process_group = os.name == "posix" and self._prepared.backend != "docker"
        else:
            cmd = [self.config.command, *self.config.args]
            merged_env = dict(os.environ)
            merged_env.update(self.config.env)
            cwd = self.config.cwd
            self._use_process_group = os.name == "posix"

        stderr_target: Any = subprocess.DEVNULL
        if self._logs_dir is not None:
            try:
                self._logs_dir.mkdir(parents=True, exist_ok=True)
                safe_name = _sanitize_identifier(self.config.name, "server")
                self._stderr_file = (self._logs_dir / f"mcp_{safe_name}.stderr.log").open(
                    "a", encoding="utf-8", errors="replace"
                )
                stderr_target = self._stderr_file
            except OSError:
                self._stderr_file = None
                stderr_target = subprocess.DEVNULL

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            cwd=cwd,
            env=merged_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=self._use_process_group,
        )
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"mcp-stdio-{self.config.name}",
            daemon=True,
        )
        self._reader_thread.start()

    def _read_loop(self) -> None:
        proc = self._proc
        stdout = proc.stdout if proc is not None else None
        if stdout is None:
            return
        try:
            for line in stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                req_id = msg.get("id")
                if isinstance(req_id, int) and ("result" in msg or "error" in msg):
                    with self._lock:
                        waiter = self._pending.pop(req_id, None)
                    if waiter is not None:
                        waiter.put(msg)
        except (OSError, ValueError):
            pass
        finally:
            self._fail_pending("MCP server stdout closed")

    def _fail_pending(self, reason: str) -> None:
        with self._lock:
            pending = dict(self._pending)
            self._pending.clear()
        for waiter in pending.values():
            waiter.put({"error": {"code": -32000, "message": reason}})

    def _write_message(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, separators=(",", ":")) + "\n"
        with self._write_lock:
            with self._lock:
                closed = self._closed
                proc = self._proc
            if closed or proc is None or proc.stdin is None or proc.poll() is not None:
                raise RuntimeError(f"MCP server '{self.config.name}' is not running.")
            try:
                proc.stdin.write(encoded)
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"MCP server '{self.config.name}' write failed: {exc}") from exc

    def request(self, method: str, params: dict[str, Any] | None, timeout: float) -> Any:
        cancel_probe = self._cancel_probe
        if cancel_probe is not None and cancel_probe():
            raise ModelCancelledError("MCP request cancelled.")

        with self._lock:
            if self._closed:
                raise RuntimeError(f"MCP server '{self.config.name}' is closed.")
            req_id = self._next_id
            self._next_id += 1
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = waiter

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            self._write_message(payload)
            response = _wait_queue_with_cancel(waiter, timeout, cancel_probe)
        except ModelCancelledError:
            with self._lock:
                self._pending.pop(req_id, None)
            try:
                self.notify(
                    "notifications/cancelled",
                    {"requestId": req_id, "reason": "Session cancelled."},
                )
            except Exception:
                pass
            raise
        except queue.Empty as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(
                f"MCP server '{self.config.name}' timed out on '{method}' after {timeout}s."
            ) from exc
        except Exception:
            with self._lock:
                self._pending.pop(req_id, None)
            raise
        return _extract_rpc_result(response)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._write_message(payload)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            stderr_file = self._stderr_file
            self._stderr_file = None
            prepared = self._prepared
            self._prepared = None
        if proc is not None:
            with self._write_lock:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except OSError:
                    pass
            if prepared is not None and prepared.backend == "docker":
                prepared.cleanup_container_exec()
            if proc.poll() is None:
                try:
                    if self._use_process_group:
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=DEFAULT_MCP_TEARDOWN_TIMEOUT)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        if self._use_process_group:
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                        proc.wait(timeout=DEFAULT_MCP_TEARDOWN_TIMEOUT)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except OSError:
                pass
        if stderr_file is not None:
            try:
                stderr_file.close()
            except OSError:
                pass
        if prepared is not None:
            prepared.cleanup()
        self._fail_pending("MCP client closed")


def _read_sse_rpc_response(lines: Sequence[str] | Any, req_id: int | None) -> dict[str, Any]:
    """Streams SSE lines and returns the first JSON-RPC payload matching ``req_id``."""
    data_lines: list[str] = []

    def _flush_event() -> dict[str, Any] | None:
        nonlocal data_lines
        if not data_lines:
            return None
        joined = "\n".join(data_lines).strip()
        data_lines = []
        if not joined or joined == "[DONE]":
            return None
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    for raw_line in lines:
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line)
        ).rstrip("\r\n")
        if not line:
            event_obj = _flush_event()
            if event_obj is not None and (req_id is None or event_obj.get("id") == req_id):
                return event_obj
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    event_obj = _flush_event()
    if event_obj is not None and (req_id is None or event_obj.get("id") == req_id):
        return event_obj

    raise RuntimeError("MCP HTTP SSE response contained no matching JSON-RPC payload.")


def _parse_sse_rpc_payload(text: str, req_id: int | None) -> dict[str, Any]:
    """Extracts the JSON-RPC response object from a Streamable HTTP SSE body."""
    return _read_sse_rpc_response(text.split("\n"), req_id)


class _HttpMcpTransport:
    """Streamable HTTP JSON-RPC 2.0 transport built on ``urllib.request``."""

    def __init__(self, config: McpServerConfig):
        self.config = config
        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: str | None = None
        self._opener = _build_http_opener(config.sandbox.allowed_hosts)
        self._cancel_probe: Callable[[], bool] | None = None

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        self._cancel_probe = probe

    def start(self) -> None:
        if self.config.sandbox.allowed_hosts:
            ok, reason = validate_url_allowed_hosts(
                self.config.url, self.config.sandbox.allowed_hosts
            )
            if not ok:
                raise RuntimeError(
                    f"MCP HTTP server '{self.config.name}' blocked by sandbox allowed_hosts: {reason}"
                )
        return None

    def _post(
        self,
        payload: dict[str, Any],
        timeout: float,
        *,
        expect_response: bool,
        req_id: int | None = None,
    ) -> dict[str, Any] | None:
        if self.config.sandbox.allowed_hosts:
            ok, reason = validate_url_allowed_hosts(
                self.config.url, self.config.sandbox.allowed_hosts
            )
            if not ok:
                raise RuntimeError(
                    f"MCP HTTP request to '{self.config.name}' blocked by sandbox allowed_hosts: {reason}"
                )
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.config.headers,
        }
        with self._lock:
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.config.url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                session_header = resp.headers.get("Mcp-Session-Id")
                if session_header:
                    with self._lock:
                        self._session_id = session_header
                if not expect_response:
                    return None
                content_type = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in content_type:
                    return _read_sse_rpc_response(resp, req_id)
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            detail = f": {err_body[:300]}" if err_body else ""
            raise RuntimeError(f"MCP HTTP {exc.code} from '{self.config.name}'{detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"MCP HTTP request to '{self.config.name}' failed: {exc}") from exc

        if not raw_bytes.strip():
            return None

        text = raw_bytes.decode("utf-8", errors="replace")
        if text.lstrip().startswith(("event:", "data:")):
            return _parse_sse_rpc_payload(text, req_id)

        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"MCP HTTP response from '{self.config.name}' was not an object.")
        return parsed

    def request(self, method: str, params: dict[str, Any] | None, timeout: float) -> Any:
        cancel_probe = self._cancel_probe
        if cancel_probe is not None and cancel_probe():
            raise ModelCancelledError("MCP request cancelled.")
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        response = self._post(payload, timeout, expect_response=True, req_id=req_id)
        if response is None:
            raise RuntimeError(f"MCP HTTP '{method}' returned empty response.")
        return _extract_rpc_result(response)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post(payload, self.config.startup_timeout, expect_response=False)

    def close(self) -> None:
        with self._lock:
            session_id = self._session_id
            self._session_id = None
        if not session_id:
            return
        headers = {"Mcp-Session-Id": session_id, **self.config.headers}
        req = urllib.request.Request(self.config.url, headers=headers, method="DELETE")
        try:
            with self._opener.open(req, timeout=DEFAULT_MCP_TEARDOWN_TIMEOUT):
                pass
        except Exception:
            pass


class _SseMcpTransport:
    """Legacy HTTP+SSE JSON-RPC 2.0 transport (GET SSE stream + POST message endpoint)."""

    def __init__(self, config: McpServerConfig):
        self.config = config
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._post_url: str | None = None
        self._endpoint_ready = threading.Event()
        self._connect_error: Exception | None = None
        self._resp: Any = None
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        self._opener = _build_http_opener(config.sandbox.allowed_hosts)
        self._cancel_probe: Callable[[], bool] | None = None

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        self._cancel_probe = probe

    def start(self) -> None:
        if self.config.sandbox.allowed_hosts:
            ok, reason = validate_url_allowed_hosts(
                self.config.url, self.config.sandbox.allowed_hosts
            )
            if not ok:
                raise RuntimeError(
                    f"MCP SSE server '{self.config.name}' blocked by sandbox allowed_hosts: {reason}"
                )
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"mcp-sse-{self.config.name}",
            daemon=True,
        )
        self._reader_thread.start()
        if not self._endpoint_ready.wait(timeout=self.config.startup_timeout):
            self.close()
            if self._connect_error is not None:
                raise self._connect_error
            raise TimeoutError(
                f"MCP SSE server '{self.config.name}' did not send endpoint event within "
                f"{self.config.startup_timeout}s."
            )
        if self._connect_error is not None or not self._post_url:
            err = self._connect_error or RuntimeError(
                f"MCP SSE server '{self.config.name}' closed before sending endpoint."
            )
            self.close()
            raise err

    def _read_loop(self) -> None:
        headers = {"Accept": "text/event-stream", **self.config.headers}
        req = urllib.request.Request(self.config.url, headers=headers, method="GET")
        resp: Any = None
        try:
            resp = self._opener.open(req)
            with self._lock:
                if self._closed:
                    return
                self._resp = resp

            event_name = "message"
            data_lines: list[str] = []

            def _handle_event() -> bool:
                nonlocal event_name, data_lines
                if not data_lines:
                    event_name = "message"
                    return True
                data = "\n".join(data_lines).strip()
                curr_event = event_name
                event_name = "message"
                data_lines = []
                if not data:
                    return True
                if curr_event == "endpoint" or (
                    self._post_url is None and not data.startswith("{")
                ):
                    post_url = urllib.parse.urljoin(self.config.url, data)
                    if self.config.sandbox.allowed_hosts:
                        ok, reason = validate_url_allowed_hosts(
                            post_url, self.config.sandbox.allowed_hosts
                        )
                        if not ok:
                            self._connect_error = RuntimeError(
                                f"MCP SSE endpoint {post_url!r} blocked by sandbox allowed_hosts: {reason}"
                            )
                            self._endpoint_ready.set()
                            return False
                    self._post_url = post_url
                    self._endpoint_ready.set()
                    return True
                try:
                    msg = json.loads(data)
                except json.JSONDecodeError:
                    return True
                if isinstance(msg, dict):
                    req_id = msg.get("id")
                    if isinstance(req_id, int) and ("result" in msg or "error" in msg):
                        with self._lock:
                            waiter = self._pending.pop(req_id, None)
                        if waiter is not None:
                            waiter.put(msg)
                return True

            for raw_line in resp:
                if self._closed:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if not _handle_event():
                        break
                elif line.startswith("event:"):
                    event_name = line[6:].strip() or "message"
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            else:
                _handle_event()
        except Exception as exc:
            if not self._closed:
                self._connect_error = RuntimeError(
                    f"MCP SSE connection to '{self.config.name}' failed: {exc}"
                )
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            with self._lock:
                self._resp = None
            self._endpoint_ready.set()
            self._fail_pending("MCP SSE stream closed")

    def _fail_pending(self, reason: str) -> None:
        with self._lock:
            pending = dict(self._pending)
            self._pending.clear()
        for waiter in pending.values():
            waiter.put({"error": {"code": -32000, "message": reason}})

    def _post_message(self, payload: dict[str, Any], timeout: float) -> dict[str, Any] | None:
        if self._closed or not self._post_url:
            raise RuntimeError(f"MCP SSE server '{self.config.name}' is not connected.")
        if self.config.sandbox.allowed_hosts:
            ok, reason = validate_url_allowed_hosts(
                self._post_url, self.config.sandbox.allowed_hosts
            )
            if not ok:
                raise RuntimeError(
                    f"MCP SSE POST to {self._post_url!r} blocked by sandbox allowed_hosts: {reason}"
                )
        headers = {"Content-Type": "application/json", **self.config.headers}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self._post_url, data=body, headers=headers, method="POST")
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            detail = f": {err_body[:300]}" if err_body else ""
            raise RuntimeError(
                f"MCP SSE POST HTTP {exc.code} from '{self.config.name}'{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"MCP SSE POST to '{self.config.name}' failed: {exc}") from exc

        if raw_bytes.strip():
            try:
                parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                return parsed
        return None

    def request(self, method: str, params: dict[str, Any] | None, timeout: float) -> Any:
        cancel_probe = self._cancel_probe
        if cancel_probe is not None and cancel_probe():
            raise ModelCancelledError("MCP request cancelled.")

        with self._lock:
            if self._closed:
                raise RuntimeError(f"MCP server '{self.config.name}' is closed.")
            req_id = self._next_id
            self._next_id += 1
            waiter: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            self._pending[req_id] = waiter

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            direct = self._post_message(payload, timeout)
            if direct is not None:
                with self._lock:
                    self._pending.pop(req_id, None)
                return _extract_rpc_result(direct)
            response = _wait_queue_with_cancel(waiter, timeout, cancel_probe)
        except ModelCancelledError:
            with self._lock:
                self._pending.pop(req_id, None)
            raise
        except queue.Empty as exc:
            with self._lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(
                f"MCP SSE server '{self.config.name}' timed out on '{method}' after {timeout}s."
            ) from exc
        except Exception:
            with self._lock:
                self._pending.pop(req_id, None)
            raise
        return _extract_rpc_result(response)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post_message(payload, self.config.startup_timeout)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            resp = self._resp
            reader = self._reader_thread
            self._resp = None
            self._reader_thread = None
        if resp is not None:
            raw = getattr(getattr(resp, "fp", None), "raw", None)
            sock = getattr(raw, "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            else:
                try:
                    resp.close()
                except Exception:
                    pass
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=DEFAULT_MCP_TEARDOWN_TIMEOUT)
        self._endpoint_ready.set()
        self._fail_pending("MCP SSE client closed")


def _extract_mcp_image_block(
    raw_data: Any,
    raw_mime: Any,
    parts: list[str],
    images: list[ContentPart],
) -> None:
    """Validates an MCP base64 image block, appending a placeholder and optional image part."""
    try:
        image_part = build_image_part_from_base64(
            str(raw_data or ""),
            str(raw_mime) if raw_mime is not None else None,
        )
    except ValueError as exc:
        parts.append(f"[image omitted: {exc}]")
        return
    images.append(image_part)
    parts.append(describe_image_part(image_part))


def _format_mcp_call_result(result: Any) -> tuple[int, str]:
    """Formats an MCP ``tools/call`` result payload into ``(exit_code, text)``.

    Valid MCP ``image`` blocks are converted to concise ``[image: ...]`` text
    placeholders and attached to a :class:`core.types.ToolOutput` so downstream
    vision-capable models receive the image without breaking ``str`` callers.
    """
    if not isinstance(result, dict):
        return 0, str(result) if result is not None else ""

    is_error = bool(result.get("isError", False))
    content = result.get("content")
    parts: list[str] = []
    images: list[ContentPart] = []

    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "image":
                _extract_mcp_image_block(
                    block.get("data"),
                    block.get("mimeType") or block.get("mime_type"),
                    parts,
                    images,
                )
            elif btype == "resource":
                res = block.get("resource")
                if isinstance(res, dict):
                    res_mime = (
                        str(res.get("mimeType") or res.get("mime_type") or "").strip().lower()
                    )
                    if "text" in res:
                        parts.append(str(res["text"]))
                    elif "blob" in res and res_mime.startswith("image/"):
                        _extract_mcp_image_block(res.get("blob"), res_mime, parts, images)
                    elif "uri" in res:
                        parts.append(f"[resource: {res['uri']}]")
                    else:
                        parts.append(json.dumps(res))
                else:
                    parts.append(json.dumps(block))
            else:
                parts.append(json.dumps(block))
    elif content is not None:
        parts.append(str(content))

    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], indent=2))

    rendered = "\n".join(p for p in parts if p)
    if not rendered and result:
        rendered = json.dumps(result)
    exit_code = 1 if is_error else 0
    if images:
        return exit_code, ToolOutput(rendered, images=images)
    return exit_code, rendered


class _McpServerConnection:
    """Manages one connected MCP server session and its advertised tools."""

    def __init__(
        self,
        config: McpServerConfig,
        logs_dir: Path | None = None,
        prepared: PreparedSandboxCommand | None = None,
    ):
        self.config = config
        self.sandbox_backend: str = prepared.backend if prepared is not None else config.transport
        self._transport: _StdioMcpTransport | _HttpMcpTransport | _SseMcpTransport = (
            _StdioMcpTransport(config, logs_dir=logs_dir, prepared=prepared)
            if config.transport == "stdio"
            else (
                _SseMcpTransport(config) if config.transport == "sse" else _HttpMcpTransport(config)
            )
        )
        self.tools: dict[str, McpToolDescriptor] = {}
        self.instructions: str = ""

    def start(self) -> None:
        self._transport.start()
        init_res = self._transport.request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "microharness", "version": _CORE_VERSION},
            },
            timeout=self.config.startup_timeout,
        )
        if isinstance(init_res, dict) and isinstance(init_res.get("instructions"), str):
            self.instructions = init_res["instructions"].strip()
        self._transport.notify("notifications/initialized")
        self.tools = self._list_all_tools()

    def _list_all_tools(self) -> dict[str, McpToolDescriptor]:
        discovered: dict[str, McpToolDescriptor] = {}
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor else {}
            res = self._transport.request(
                "tools/list",
                params,
                timeout=self.config.startup_timeout,
            )
            if not isinstance(res, dict):
                break
            raw_tools = res.get("tools") or []
            if isinstance(raw_tools, list):
                for item in raw_tools:
                    if not isinstance(item, dict):
                        continue
                    t_name = str(item.get("name") or "").strip()
                    if not t_name:
                        continue
                    schema = _normalize_input_schema(item.get("inputSchema"))
                    annotations = item.get("annotations")
                    read_only = (
                        bool(annotations.get("readOnlyHint", False))
                        if isinstance(annotations, dict)
                        else False
                    )
                    discovered[t_name] = McpToolDescriptor(
                        server=self.config.name,
                        name=t_name,
                        description=str(item.get("description") or "").strip(),
                        input_schema=schema,
                        read_only=read_only,
                    )
            next_cursor = res.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return discovered

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> tuple[int, str]:
        result = self._transport.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout=self.config.call_timeout,
        )
        return _format_mcp_call_result(result)

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        self._transport.set_cancel_probe(probe)

    def close(self) -> None:
        self._transport.close()


class McpSearchTool:
    """Searches connected MCP servers for matching tools and JSON schemas."""

    name = "mcp_search"
    parallel_safe = True
    description = (
        "Search available MCP server tools by keyword and inspect their JSON argument schemas."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query matching tool name or description (empty string lists tools).",
            },
            "server": {
                "type": "string",
                "description": "Optional MCP server name filter.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of matching tools to return.",
            },
        },
        "required": ["query"],
    }

    def __init__(
        self,
        provider: McpToolProvider,
        max_results: int = DEFAULT_MCP_MAX_SEARCH_RESULTS,
    ):
        self._provider = provider
        self._max_results = max_results

    def execute(
        self,
        query: str = "",
        server: str | None = None,
        limit: int | None = None,
    ) -> tuple[int, str]:
        if not isinstance(query, str):
            return 1, "Error: 'query' must be a string."
        if server is not None and not isinstance(server, str):
            return 1, "Error: 'server' must be a string."
        effective_limit = self._max_results
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                return 1, "Error: 'limit' must be a positive integer."
            effective_limit = min(limit, self._max_results)

        matches = self._provider.search_tools(query=query, server=server)
        if not matches:
            available = ", ".join(sorted(self._provider.connections)) or "none"
            return 0, f"No MCP tools matched query {query!r}. Connected servers: {available}."

        sliced = matches[:effective_limit]
        payload = [
            {
                "server": d.server,
                "tool": d.name,
                "description": d.description,
                "readOnlyHint": d.read_only,
                "inputSchema": d.input_schema,
            }
            for d in sliced
        ]
        note = (
            f"\n[Showing {len(sliced)} of {len(matches)} matches]"
            if len(matches) > len(sliced)
            else ""
        )
        return 0, json.dumps(payload, separators=(",", ":")) + note


class McpCallTool:
    """Invokes a discovered MCP tool by server and tool name."""

    name = "mcp_call"
    may_mutate = True
    description = (
        "Invoke an MCP tool on a connected server. Use `mcp_search` first to check schemas."
    )
    parameters = {
        "type": "object",
        "properties": {
            "server": {
                "type": "string",
                "description": "Connected MCP server name.",
            },
            "tool": {
                "type": "string",
                "description": "Tool name exposed by that MCP server.",
            },
            "arguments": {
                "type": "object",
                "description": "JSON arguments matching the tool's inputSchema.",
            },
        },
        "required": ["server", "tool"],
    }

    def __init__(
        self,
        provider: McpToolProvider,
        env: Environment | None = None,
        *,
        deferred: bool = False,
    ):
        self._provider = provider
        self.env = env
        self.deferred = bool(deferred)
        self.discoverable = not bool(deferred)

    @property
    def requires_network(self) -> bool:
        return any(
            conn.config.transport in ("http", "sse") for conn in self._provider.connections.values()
        )

    def execute(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[int, str]:
        if not isinstance(server, str) or not server.strip():
            return 1, "Error: 'server' must be a non-empty string."
        if not isinstance(tool, str) or not tool.strip():
            return 1, "Error: 'tool' must be a non-empty string."
        if arguments is None:
            args_dict: dict[str, Any] = {}
        elif isinstance(arguments, dict):
            args_dict = arguments
        else:
            return 1, "Error: 'arguments' must be a JSON object."

        return self._provider.invoke_tool(
            server.strip(),
            tool.strip(),
            args_dict,
            env=self.env,
            check_confirm=True,
        )


class McpBoundTool:
    """Direct-mode wrapper exposing a single MCP tool as ``mcp__<server>__<tool>``."""

    def __init__(
        self,
        provider: McpToolProvider,
        descriptor: McpToolDescriptor,
        *,
        requires_network: bool,
        env: Environment | None = None,
        tool_name: str | None = None,
    ):
        self._provider = provider
        self._descriptor = descriptor
        self.env = env
        self.name = tool_name or (
            f"mcp__{_sanitize_identifier(descriptor.server, 'server')}"
            f"__{_sanitize_identifier(descriptor.name, 'tool')}"
        )
        prefix = f"[MCP {descriptor.server}] "
        self.description = (
            f"{prefix}{descriptor.description}"
            if descriptor.description
            else f"{prefix}{descriptor.name}"
        )
        self.parameters = descriptor.input_schema
        self.modifies_files = not descriptor.read_only
        self.requires_network = requires_network
        self.parallel_safe = descriptor.read_only

    def execute(self_, /, **kwargs: Any) -> tuple[int, str]:
        # ToolRegistry.dispatch already invokes env.confirm_action when modifies_files=True.
        return self_._provider.invoke_tool(
            self_._descriptor.server,
            self_._descriptor.name,
            dict(kwargs),
            env=self_.env,
            check_confirm=False,
        )


class McpToolProvider:
    """``ToolProvider`` managing configured MCP servers and their exposed tools."""

    name = "mcp"

    def __init__(
        self,
        servers: Mapping[str, Mapping[str, Any]],
        *,
        mode: str = "progressive",
        trust_project_tools: bool = False,
        allow_network_tools: bool = True,
        sandboxed: bool = False,
        docker: bool = False,
        max_search_results: int = DEFAULT_MCP_MAX_SEARCH_RESULTS,
        auto_direct_max_tools: int = DEFAULT_MCP_AUTO_DIRECT_MAX_TOOLS,
        code_mode_capable: bool = True,
    ):
        self.mode = normalize_mcp_mode(mode)
        self.trust_project_tools = bool(trust_project_tools)
        self.allow_network_tools = bool(allow_network_tools)
        self.sandboxed = bool(sandboxed)
        self.docker = bool(docker)
        self.max_search_results = max_search_results
        self.auto_direct_max_tools = normalize_mcp_auto_direct_max_tools(auto_direct_max_tools)
        self.code_mode_capable = bool(code_mode_capable)
        self._raw_servers = {str(k): dict(v) for k, v in servers.items()}
        self.connections: dict[str, _McpServerConnection] = {}
        self._registered_modes: dict[str, str] = {}
        self._server_statuses: dict[str, dict[str, Any]] = {
            name: self._initial_server_status(name, raw) for name, raw in self._raw_servers.items()
        }
        self._env: Environment | None = None
        self._cancel_probe: Callable[[], bool] | None = None

    def _initial_server_status(self, name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
        transport = "http" if raw.get("url") else "stdio"
        raw_transport = raw.get("transport") or raw.get("type")
        if isinstance(raw_transport, str) and raw_transport.strip():
            transport = raw_transport.strip().lower()
        scope = str(raw.get("scope") or raw.get("_scope") or "global")
        desc = str(raw.get("description") or "").strip()
        configured_mode = str(raw.get("mode") or self.mode).strip().lower()
        return {
            "name": name,
            "status": "disconnected",
            "transport": transport,
            "scope": scope,
            "mode": configured_mode,
            "configured_mode": configured_mode,
            "tool_count": 0,
            "tools": [],
            "description": desc,
            "detail": "",
        }

    @staticmethod
    def _serialize_conn_tools(conn: _McpServerConnection) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "read_only": bool(tool.read_only),
            }
            for _key, tool in sorted(conn.tools.items())
        ]

    def _record_server_status(
        self,
        name: str,
        *,
        status: str,
        cfg: McpServerConfig | None = None,
        raw: Mapping[str, Any] | None = None,
        conn: _McpServerConnection | None = None,
        detail: str = "",
    ) -> None:
        base = self._initial_server_status(name, raw or {})
        if cfg is not None:
            base["transport"] = cfg.transport
            base["scope"] = cfg.scope
            base["configured_mode"] = cfg.mode or self.mode
            base["mode"] = cfg.mode or self.mode
            base["description"] = cfg.description
        if conn is not None:
            desc = (
                conn.config.description or conn.instructions.splitlines()[0]
                if (conn.config.description or conn.instructions)
                else ""
            )
            base["description"] = desc
            base["mode"] = self._effective_server_mode(conn)
            base["tool_count"] = len(conn.tools)
            base["tools"] = self._serialize_conn_tools(conn)
        base["status"] = status
        base["detail"] = detail
        self._server_statuses[name] = base

    def get_server_statuses(self) -> list[dict[str, Any]]:
        """Returns structured status snapshots for all configured MCP servers."""
        results: list[dict[str, Any]] = []
        for name, entry in self._server_statuses.items():
            snap = dict(entry)
            conn = self.connections.get(name)
            if conn is not None:
                snap["status"] = "connected"
                snap["mode"] = self._reported_server_mode(conn)
                snap["tool_count"] = len(conn.tools)
                snap["tools"] = self._serialize_conn_tools(conn)
            else:
                snap["tools"] = [
                    dict(t) if isinstance(t, Mapping) else t for t in (entry.get("tools") or [])
                ]
            results.append(snap)
        return results

    def _code_mode_usable(self) -> bool:
        """Returns whether ``code_mode`` can run safely in the active environment and preset."""
        return self.code_mode_capable and not is_read_only_environment(self._env)

    def _effective_server_mode(self, conn: _McpServerConnection) -> str:
        """Resolves a connected server's exposure mode (``'direct'``, ``'progressive'``, or ``'code_mode'``)."""
        raw_mode = conn.config.mode or self.mode
        if raw_mode == "auto":
            if len(conn.tools) <= self.auto_direct_max_tools:
                return "direct"
            return "code_mode" if self._code_mode_usable() else "progressive"
        if raw_mode == "code_mode":
            return "code_mode" if self._code_mode_usable() else "progressive"
        return raw_mode

    def _reported_server_mode(self, conn: _McpServerConnection) -> str:
        """Reports the exposure mode actually registered in ToolRegistry, noting read-only blocks."""
        registered = self._registered_modes.get(conn.config.name)
        if registered is None:
            return self._effective_server_mode(conn)
        if registered == "code_mode" and not self._code_mode_usable():
            return "code_mode (blocked in read-only)"
        return registered

    def wants_code_mode(self) -> bool:
        """Returns ``True`` when at least one connected server resolves to ``'code_mode'``."""
        return any(
            self._effective_server_mode(conn) == "code_mode" for conn in self.connections.values()
        )

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        """Installs or clears a cooperative cancellation probe across active MCP servers."""
        self._cancel_probe = probe
        for conn in self.connections.values():
            conn.set_cancel_probe(probe)

    def _fail_or_warn(self, required: bool, message: str) -> None:
        if required:
            self.teardown()
            raise RuntimeError(message)
        print(f"⚠️ Warning: {message}", file=sys.stderr)

    def startup(self, env: Any) -> None:
        self.teardown()
        self._env = env if isinstance(env, Environment) else None
        logs_dir = getattr(env, "logs_dir", None)
        self._server_statuses = {
            name: self._initial_server_status(name, raw) for name, raw in self._raw_servers.items()
        }

        for name, raw_spec in self._raw_servers.items():
            try:
                cfg = McpServerConfig.from_mapping(name, raw_spec)
            except Exception as exc:
                self._record_server_status(
                    name, status="invalid", raw=raw_spec, detail=f"Invalid config: {exc}"
                )
                print(f"⚠️ Warning: Invalid MCP server '{name}' config: {exc}", file=sys.stderr)
                continue

            if cfg.scope not in ("global", "explicit") and not self.trust_project_tools:
                self._record_server_status(
                    name,
                    status="skipped",
                    cfg=cfg,
                    raw=raw_spec,
                    detail=f"Untrusted {cfg.scope} server (pass --trust-project-tools)",
                )
                print(
                    f"⚠️ Warning: Skipping untrusted {cfg.scope}-scoped MCP server '{name}'. "
                    "Pass --trust-project-tools to enable.",
                    file=sys.stderr,
                )
                continue

            prepared: PreparedSandboxCommand | None = None
            if cfg.transport in ("http", "sse"):
                if not self.allow_network_tools:
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail="Network tools disabled",
                    )
                    print(
                        f"⚠️ Warning: Skipping network MCP server '{name}' because network tools are disabled.",
                        file=sys.stderr,
                    )
                    continue
                if cfg.sandbox.network == "none":
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail="Sandbox network policy is 'none'",
                    )
                    self._fail_or_warn(
                        cfg.required,
                        f"Skipping network MCP server '{name}' because sandbox network policy is 'none'.",
                    )
                    continue
                if cfg.sandbox.allowed_hosts:
                    ok, reason = validate_url_allowed_hosts(cfg.url, cfg.sandbox.allowed_hosts)
                    if not ok:
                        self._record_server_status(
                            name,
                            status="skipped",
                            cfg=cfg,
                            raw=raw_spec,
                            detail=f"Denied by sandbox allowed_hosts: {reason}",
                        )
                        self._fail_or_warn(
                            cfg.required,
                            f"MCP HTTP server '{name}' denied by sandbox allowed_hosts: {reason}",
                        )
                        continue
                if self.docker and not cfg.allow_in_sandbox and not cfg.sandbox.allowed_hosts:
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail="Skipped in Docker mode (set allow_in_sandbox or sandbox.allowed_hosts)",
                    )
                    print(
                        f"⚠️ Warning: Skipping host HTTP MCP server '{name}' in Docker mode.",
                        file=sys.stderr,
                    )
                    continue
            else:
                inner_env = unwrap_inner_env(env)
                workspace_dir = (
                    inner_env.workspace_dir if isinstance(inner_env, Environment) else None
                )
                is_sandbox_capable = (
                    cfg.sandbox.explicit
                    or cfg.scope == "project"
                    or is_workspace_local_command([cfg.command, *cfg.args], workspace_dir)
                )
                if (
                    (self.sandboxed or self.docker)
                    and not is_sandbox_capable
                    and not cfg.allow_in_sandbox
                ):
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail="Skipped in sandbox/Docker mode (set sandbox policy or allow_in_sandbox)",
                    )
                    print(
                        f"⚠️ Warning: Skipping host stdio MCP server '{name}' in sandbox/Docker mode "
                        "(configure 'sandbox' policy or 'allow_in_sandbox: true' to enable).",
                        file=sys.stderr,
                    )
                    continue
                if cfg.sandbox.network in ("full", "allowlist") and not self.allow_network_tools:
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail=f"Requires network ({cfg.sandbox.network}) but network tools disabled",
                    )
                    self._fail_or_warn(
                        cfg.required,
                        f"MCP stdio server '{name}' requires network ({cfg.sandbox.network}) "
                        "but network tools are disabled.",
                    )
                    continue
                backend, reason = resolve_sandbox_backend(
                    cfg.sandbox,
                    env=env,
                    sandboxed=self.sandboxed,
                    docker=self.docker,
                    allow_in_sandbox=cfg.allow_in_sandbox,
                )
                if backend is None:
                    self._record_server_status(
                        name,
                        status="skipped",
                        cfg=cfg,
                        raw=raw_spec,
                        detail=str(reason),
                    )
                    self._fail_or_warn(
                        cfg.required,
                        f"Skipping stdio MCP server '{name}': {reason}.",
                    )
                    continue
                try:
                    prepared = prepare_sandboxed_command(
                        [cfg.command, *cfg.args],
                        backend=backend,
                        policy=cfg.sandbox,
                        env=env,
                        cwd=cfg.cwd,
                        explicit_env=cfg.env,
                        allow_network_tools=self.allow_network_tools,
                        inherit_host_env_when_unsandboxed=True,
                    )
                except Exception as exc:
                    self._record_server_status(
                        name,
                        status="failed",
                        cfg=cfg,
                        raw=raw_spec,
                        detail=f"Sandbox setup failed: {exc}",
                    )
                    self._fail_or_warn(
                        cfg.required,
                        f"MCP server '{name}' failed sandbox setup: {exc}",
                    )
                    continue

            conn = _McpServerConnection(
                cfg,
                logs_dir=logs_dir if isinstance(logs_dir, Path) else None,
                prepared=prepared,
            )
            try:
                conn.start()
            except Exception as exc:
                conn.close()
                self._record_server_status(
                    name,
                    status="failed",
                    cfg=cfg,
                    raw=raw_spec,
                    detail=str(exc),
                )
                if cfg.required:
                    self.teardown()
                    raise RuntimeError(
                        f"Required MCP server '{name}' failed to start: {exc}"
                    ) from exc
                print(
                    f"⚠️ Warning: MCP server '{name}' failed to start: {exc}",
                    file=sys.stderr,
                )
                continue

            conn.set_cancel_probe(self._cancel_probe)
            self.connections[name] = conn
            self._record_server_status(name, status="connected", cfg=cfg, raw=raw_spec, conn=conn)

    def get_tools(self) -> Sequence[Tool]:
        if not self.connections:
            return []

        tools: list[Tool] = []
        used_names: set[str] = set()
        has_progressive = False
        has_code_mode = False
        self._registered_modes.clear()
        for conn in self.connections.values():
            server_mode = self._effective_server_mode(conn)
            self._registered_modes[conn.config.name] = server_mode
            if server_mode == "direct":
                for descriptor in conn.tools.values():
                    base_name = (
                        f"mcp__{_sanitize_identifier(descriptor.server, 'server')}"
                        f"__{_sanitize_identifier(descriptor.name, 'tool')}"
                    )
                    tool_name = base_name
                    if tool_name in used_names:
                        suffix = hashlib.sha1(
                            f"{descriptor.server}\0{descriptor.name}".encode("utf-8")
                        ).hexdigest()[:4]
                        tool_name = f"{base_name}_{suffix}"
                    used_names.add(tool_name)
                    tools.append(
                        McpBoundTool(
                            self,
                            descriptor,
                            requires_network=(conn.config.transport in ("http", "sse")),
                            env=self._env,
                            tool_name=tool_name,
                        )
                    )
            elif server_mode == "code_mode":
                has_code_mode = True
            else:
                has_progressive = True

        if has_progressive or has_code_mode:
            tools.insert(
                0,
                McpCallTool(self, env=self._env, deferred=(has_code_mode and not has_progressive)),
            )
            tools.insert(0, McpSearchTool(self, max_results=self.max_search_results))

        return tools

    def prompt_summary(self) -> str:
        resolved_modes = {
            name: self._effective_server_mode(conn) for name, conn in self.connections.items()
        }
        search_conns = [
            conn
            for name, conn in self.connections.items()
            if resolved_modes[name] in ("progressive", "code_mode")
        ]
        if not search_conns:
            return ""
        all_code_mode = all(
            resolved_modes[conn.config.name] == "code_mode" for conn in search_conns
        )
        any_code_mode = any(
            resolved_modes[conn.config.name] == "code_mode" for conn in search_conns
        )
        if all_code_mode:
            guidance = "use `mcp_search` to inspect tool schemas, then `code_mode` (`mcp.call(...)`) to execute"
        elif any_code_mode:
            guidance = (
                "use `mcp_search` to inspect tool schemas, then `mcp_call` or `code_mode` "
                "(`mcp.call(...)`) to invoke"
            )
        else:
            guidance = "use `mcp_search` to inspect tool schemas, then `mcp_call` to invoke"
        lines = [f"Available MCP servers ({guidance}):"]
        for conn in search_conns:
            desc = (
                conn.config.description or conn.instructions.splitlines()[0]
                if (conn.config.description or conn.instructions)
                else ""
            )
            count = len(conn.tools)
            suffix = f": {desc}" if desc else ""
            lines.append(f"- {conn.config.name} ({count} tools){suffix}")
        return "\n".join(lines)

    def search_tools(
        self,
        *,
        query: str = "",
        server: str | None = None,
    ) -> list[McpToolDescriptor]:
        raw_tokens = [tok for tok in _SEARCH_TOKEN_SPLIT_RE.split(query.strip().lower()) if tok]
        meaningful = [tok for tok in raw_tokens if tok not in _SEARCH_STOPWORDS]
        tokens = meaningful or raw_tokens
        target_server = server.strip() if isinstance(server, str) and server.strip() else None

        if not tokens:
            return [
                desc
                for srv_name, conn in self.connections.items()
                if target_server is None or srv_name == target_server
                for desc in conn.tools.values()
            ]

        scored: list[tuple[int, int, int, McpToolDescriptor]] = []
        order = 0
        for srv_name, conn in self.connections.items():
            if target_server is not None and srv_name != target_server:
                continue
            srv_lower = srv_name.lower()
            for desc in conn.tools.values():
                name_lower = desc.name.lower()
                name_parts = set(_SEARCH_TOKEN_SPLIT_RE.split(name_lower))
                desc_lower = desc.description.lower()
                matched_count = 0
                points = 0
                for tok in tokens:
                    if tok == name_lower:
                        matched_count += 1
                        points += 10
                    elif tok in name_parts:
                        matched_count += 1
                        points += 5
                    elif tok in name_lower:
                        matched_count += 1
                        points += 3
                    elif tok in desc_lower or tok in srv_lower:
                        matched_count += 1
                        points += 1
                if matched_count > 0:
                    scored.append((matched_count, points, -order, desc))
                order += 1

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored]

    def invoke_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        env: Environment | None = None,
        check_confirm: bool = True,
    ) -> tuple[int, str]:
        conn = self.connections.get(server_name)
        if conn is None:
            available = ", ".join(sorted(self.connections)) or "none"
            return 1, f"Error: Unknown MCP server '{server_name}'. Connected: {available}."

        descriptor = conn.tools.get(tool_name)
        if descriptor is None:
            return 1, f"Error: Unknown tool '{tool_name}' on MCP server '{server_name}'."

        active_env = env if env is not None else self._env
        if is_read_only_environment(active_env) and not descriptor.read_only:
            return (
                1,
                f"Error: MCP tool '{server_name}/{tool_name}' is not marked readOnlyHint=true "
                "and is blocked in read-only mode.",
            )

        if check_confirm and not descriptor.read_only and active_env is not None:
            confirm_fn = getattr(active_env, "confirm_action", None)
            if callable(confirm_fn):
                res = confirm_fn(
                    f"mcp:{server_name}/{tool_name}",
                    json.dumps(arguments, sort_keys=True),
                )
                if isinstance(res, tuple) and len(res) == 2:
                    allowed, reason = res
                    if not allowed:
                        return 1, f"Error: {reason}"

        try:
            return conn.call_tool(tool_name, arguments)
        except Exception as exc:
            return 1, f"Error executing MCP tool '{server_name}/{tool_name}': {exc}"

    def get_code_mode_helpers(self) -> list[CodeModeHelper]:
        return [MCP_CODE_MODE_HELPER]

    def teardown(self) -> None:
        connections = list(self.connections.values())
        self.connections.clear()
        self._registered_modes.clear()
        for entry in self._server_statuses.values():
            if entry.get("status") == "connected":
                entry["status"] = "disconnected"
                entry["tool_count"] = 0
                entry["tools"] = []
        for conn in connections:
            try:
                conn.close()
            except Exception:
                pass


def _format_mcp_search_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● MCP search ({args})"
    query = str(args.get("query", "")).strip()
    server = str(args.get("server") or "").strip()
    scope = f" [{server}]" if server else ""
    if len(query) > 50:
        query = f"{query[:50]}..."
    return f"● MCP search{scope} {query!r}"


def _format_mcp_call_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● MCP call ({args})"
    server = str(args.get("server") or "?").strip()
    tool = str(args.get("tool") or "?").strip()
    return f"● MCP {server}.{tool}"


register_action_formatter("mcp_search", _format_mcp_search_action)
register_action_formatter("mcp_call", _format_mcp_call_action)


def create_mcp_provider(
    *,
    servers: Mapping[str, Mapping[str, Any]],
    mode: str = "progressive",
    trust_project_tools: bool = False,
    allow_network_tools: bool = True,
    sandboxed: bool = False,
    docker: bool = False,
    auto_direct_max_tools: int = DEFAULT_MCP_AUTO_DIRECT_MAX_TOOLS,
    code_mode_capable: bool = True,
) -> McpToolProvider:
    """Factory creating a configured :class:`McpToolProvider`."""
    return McpToolProvider(
        servers=servers,
        mode=mode,
        trust_project_tools=trust_project_tools,
        allow_network_tools=allow_network_tools,
        sandboxed=sandboxed,
        docker=docker,
        auto_direct_max_tools=auto_direct_max_tools,
        code_mode_capable=code_mode_capable,
    )
