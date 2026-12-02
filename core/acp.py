"""Zero-dependency Agent Client Protocol (ACP) stdio server adapter.

Implements newline-delimited JSON-RPC 2.0 over ``stdin``/``stdout`` on top of
:class:`~core.harness.Harness`, :class:`~core.loop.AgentLoop`,
:class:`~core.environment.GuardedEnvironment`, and the streaming/cancellation
protocols (:class:`~core.protocols.StreamingModel`,
:class:`~core.protocols.CancellableModel`) while keeping ``AgentLoop``
completely protocol-agnostic.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from core import __version__ as _PACKAGE_VERSION
from core.defaults import load_defaults
from core.editing import apply_text_edit, apply_text_edits
from core.environment import Environment, GuardedEnvironment
from core.hooks import POST_TOOL, PRE_TOOL, HookContext, HookDecision, HookOutcome
from core.interactive import format_model_desc
from core.loop import AgentLoop
from core.memory import Memory
from core.model import NonRetryableModelError, RateLimitError
from core.protocols import (
    CancellableModel,
    Model,
    ModelCancelledError,
    StreamingModel,
)
from core.session import load_session
from core.tracer import Tracer, _format_action_summary
from core.types import (
    DOOM_LOOP,
    HOOK_BLOCKED,
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    ContentPart,
    Message,
    MessageContent,
    StepTrace,
    StreamEvent,
    build_image_part_from_base64,
    describe_image_part,
    extract_text,
    is_image_part,
    normalize_image_part,
    parse_image_data_uri,
    render_content_text,
)

_DEFAULTS = load_defaults()

ACP_PROTOCOL_VERSION: int = int(_DEFAULTS["acp_protocol_version"])
DEFAULT_ACP_REQUEST_TIMEOUT: float = float(_DEFAULTS["acp_request_timeout"])
DEFAULT_ACP_MAX_STEPS_PER_TURN: int = int(_DEFAULTS["acp_max_steps_per_turn"])
DEFAULT_ACP_MAX_SESSIONS: int = int(_DEFAULTS["acp_max_sessions"])
DEFAULT_ACP_MAX_MESSAGE_BYTES: int = int(_DEFAULTS["acp_max_message_bytes"])
DEFAULT_ACP_CANCEL_JOIN_TIMEOUT: float = float(_DEFAULTS["acp_cancel_join_timeout"])

# Standard JSON-RPC 2.0 & ACP error codes
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
ACP_SERVER_ERROR = -32000
ACP_SESSION_NOT_FOUND = -32002
ACP_REQUEST_CANCELLED = -32800

_RESERVED_INTERNAL_MCP_KEYS: frozenset[str] = frozenset(
    {"scope", "allow_in_sandbox", "sandbox", "required"}
)

_THOUGHT_LEVEL_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "value": "off",
        "name": "Off",
        "description": "Disable explicit reasoning effort",
    },
    {
        "value": "low",
        "name": "Low",
        "description": "Light reasoning effort",
    },
    {
        "value": "medium",
        "name": "Medium",
        "description": "Balanced reasoning effort",
    },
    {
        "value": "high",
        "name": "High",
        "description": "Deep reasoning effort",
    },
    {
        "value": "xhigh",
        "name": "Extra High",
        "description": "Extended reasoning effort",
    },
    {
        "value": "max",
        "name": "Max",
        "description": "Maximum reasoning effort",
    },
)

_PERMISSION_MODE_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "value": "auto",
        "name": "Auto",
        "description": "Execute workspace tools automatically",
    },
    {
        "value": "ask",
        "name": "Ask",
        "description": "Prompt for confirmation before mutating files or running commands",
    },
    {
        "value": "read-only",
        "name": "Read-Only",
        "description": "Block file edits and mutating commands",
    },
)

_TOOL_KIND_MAP: dict[str, str] = {
    "read_file": "read",
    "write_file": "edit",
    "edit_file": "edit",
    "grep": "search",
    "glob": "search",
    "git_read": "search",
    "tool_search": "search",
    "mcp_search": "search",
    "bash": "execute",
    "code_mode": "execute",
    "bg_start": "execute",
    "bg_status": "execute",
    "bg_write": "execute",
    "bg_kill": "execute",
    "subagent": "think",
    "web_fetch": "fetch",
    "web_search": "fetch",
    "fetch_url": "fetch",
    "http_request": "fetch",
    "finish": "other",
}


class JsonRpcError(Exception):
    """Structured JSON-RPC 2.0 protocol error."""

    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            err["data"] = self.data
        return err


def _is_valid_request_id(value: Any) -> bool:
    """ACP/JSON-RPC request IDs must be string or integer (never bool or null)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (str, int))


def _tool_kind(tool_name: str) -> str:
    return _TOOL_KIND_MAP.get(tool_name, "other")


def _extract_reasoning_text(extra_fields: Mapping[str, Any] | None) -> str:
    """Extracts human-readable reasoning text from opaque assistant replay fields."""
    if not extra_fields:
        return ""
    rc = extra_fields.get("reasoning_content")
    if isinstance(rc, str) and rc:
        return rc
    r = extra_fields.get("reasoning")
    if isinstance(r, str) and r:
        return r
    rd = extra_fields.get("reasoning_details")
    if isinstance(rd, list):
        parts: list[str] = []
        for item in rd:
            if not isinstance(item, Mapping):
                continue
            for key in ("text", "summary"):
                val = item.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
        return "".join(parts)
    return ""


def _tool_locations(tool_name: str, args: Any) -> list[dict[str, Any]] | None:
    """Extracts ACP ToolCallLocation entries from file-oriented tool arguments."""
    if not isinstance(args, Mapping):
        return None
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    if tool_name not in ("read_file", "write_file", "edit_file", "grep", "glob"):
        return None
    loc: dict[str, Any] = {"path": raw_path.strip()}
    start_line = args.get("start_line")
    if isinstance(start_line, int) and not isinstance(start_line, bool) and start_line >= 1:
        loc["line"] = start_line
    return [loc]


def _normalize_kv_entries(raw: Any, field_name: str, server_name: str) -> dict[str, str]:
    """Normalizes ACP [{name, value}] arrays or {k: v} dicts into a plain string dict."""
    if raw is None:
        return {}
    out: dict[str, str] = {}
    if isinstance(raw, Mapping):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = []
        for entry in raw:
            if not isinstance(entry, Mapping):
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"mcpServers['{server_name}'].{field_name} entries must be objects.",
                )
            k = entry.get("name")
            v = entry.get("value")
            if not isinstance(k, str) or not k.strip():
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"mcpServers['{server_name}'].{field_name} entry missing string 'name'.",
                )
            if not isinstance(v, str):
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"mcpServers['{server_name}'].{field_name}['{k}'] value must be a string.",
                )
            items.append((k, v))
    else:
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"mcpServers['{server_name}'].{field_name} must be an array or object.",
        )

    for raw_k, raw_v in items:
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"mcpServers['{server_name}'].{field_name} keys must be non-empty strings.",
            )
        if not isinstance(raw_v, str):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"mcpServers['{server_name}'].{field_name}['{raw_k}'] value must be a string.",
            )
        stripped_val = raw_v.strip().lower()
        if stripped_val.startswith("env:") or stripped_val.startswith("bearer env:"):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"mcpServers['{server_name}'].{field_name}['{raw_k}'] cannot use env: indirection.",
            )
        out[raw_k.strip()] = raw_v
    return out


def sanitize_acp_mcp_servers(raw_servers: Any) -> dict[str, dict[str, Any]]:
    """Validates and normalizes ACP ``mcpServers`` array into safe microharness specs.

    Strips/rejects internal privilege-escalation fields (``scope``,
    ``allow_in_sandbox``, ``sandbox``, ``required``) and ``env:`` secret
    indirections so untrusted client payloads cannot bypass ``McpToolProvider``
    trust, sandbox, or network guards.
    """
    if raw_servers is None:
        return {}
    if not isinstance(raw_servers, list):
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            "Invalid 'mcpServers': expected an array of MCP server definitions.",
        )

    result: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_servers):
        if not isinstance(entry, Mapping):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid mcpServers[{idx}]: expected an object.",
            )
        for reserved in _RESERVED_INTERNAL_MCP_KEYS:
            if reserved in entry:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Invalid mcpServers[{idx}]: reserved internal field '{reserved}' is not permitted.",
                )

        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid mcpServers[{idx}]: 'name' must be a non-empty string.",
            )
        name = raw_name.strip()
        if name in result:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Duplicate MCP server name '{name}' in 'mcpServers'.",
            )

        raw_type = entry.get("type")
        server_type = str(raw_type).strip().lower() if raw_type is not None else ""
        has_cmd = "command" in entry and entry.get("command") is not None
        has_url = "url" in entry and entry.get("url") is not None

        if has_cmd and has_url:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"MCP server '{name}' cannot specify both 'command' and 'url'.",
            )

        if server_type in ("http", "sse") or (has_url and not server_type):
            raw_url = entry.get("url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"MCP server '{name}' requires a non-empty string 'url'.",
                )
            url = raw_url.strip()
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"MCP server '{name}' url must be an absolute http(s) URL.",
                )
            transport = (
                server_type
                if server_type in ("http", "sse")
                else ("sse" if parsed.path.rstrip("/").endswith("/sse") else "http")
            )
            headers = _normalize_kv_entries(entry.get("headers"), "headers", name)
            spec: dict[str, Any] = {"transport": transport, "url": url}
            if headers:
                spec["headers"] = headers
            result[name] = spec
            continue

        if server_type not in ("", "stdio"):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"MCP server '{name}' has unsupported transport type '{raw_type}'.",
            )

        raw_cmd = entry.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"MCP server '{name}' requires a non-empty string 'command' or 'url'.",
            )
        raw_args = entry.get("args")
        if raw_args is None:
            args_list: list[str] = []
        elif isinstance(raw_args, list) and all(isinstance(a, str) for a in raw_args):
            args_list = list(raw_args)
        else:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"MCP server '{name}' 'args' must be an array of strings.",
            )
        env_map = _normalize_kv_entries(entry.get("env"), "env", name)
        spec = {
            "command": raw_cmd.strip(),
            "args": args_list,
        }
        if env_map:
            spec["env"] = env_map
        raw_cwd = entry.get("cwd")
        if raw_cwd is not None:
            if not isinstance(raw_cwd, str) or not raw_cwd.strip():
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"MCP server '{name}' 'cwd' must be a non-empty string.",
                )
            spec["cwd"] = raw_cwd.strip()
        result[name] = spec

    return result


def _parse_acp_image_block(block: Mapping[str, Any], idx: int) -> ContentPart:
    """Validates an ACP ``image`` content block into a normalized ``image_url`` part."""
    raw_data = block.get("data")
    raw_mime = block.get("mimeType")
    raw_uri = block.get("uri")

    if raw_mime is not None and not isinstance(raw_mime, str):
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid prompt[{idx}]: 'image' 'mimeType' must be a string.",
        )

    if raw_data is not None:
        if not isinstance(raw_data, str) or not raw_data.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid prompt[{idx}]: 'image' 'data' must be a non-empty base64 string.",
            )
        try:
            return build_image_part_from_base64(raw_data, raw_mime)
        except ValueError as exc:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid prompt[{idx}]: {exc}",
            ) from exc

    if isinstance(raw_uri, str) and raw_uri.strip():
        try:
            return normalize_image_part(
                {"type": "image_url", "image_url": {"url": raw_uri.strip()}},
                validate_images=True,
            )
        except ValueError as exc:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid prompt[{idx}]: {exc}",
            ) from exc

    raise JsonRpcError(
        JSONRPC_INVALID_PARAMS,
        f"Invalid prompt[{idx}]: 'image' block requires a non-empty base64 'data' string or 'uri'.",
    )


def _content_to_acp_blocks(content: Any) -> list[dict[str, Any]]:
    """Converts internal ``Message.content`` (``str`` or parts) into ACP content blocks."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        rendered = render_content_text(content)
        return [{"type": "text", "text": rendered}] if rendered else []

    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, Mapping):
            continue
        if is_image_part(dict(part)):
            part_dict = dict(part)
            img_obj = part_dict.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, Mapping) else None
            if isinstance(url, str):
                parsed = parse_image_data_uri(url)
                if parsed is not None:
                    mime, clean_b64, _ = parsed
                    blocks.append({"type": "image", "data": clean_b64, "mimeType": mime})
                    continue
            raw_data = part_dict.get("data")
            raw_mime = part_dict.get("mimeType")
            if isinstance(raw_data, str) and raw_data.strip():
                try:
                    normalized = build_image_part_from_base64(
                        raw_data,
                        str(raw_mime) if isinstance(raw_mime, str) else None,
                    )
                    parsed = parse_image_data_uri(normalized["image_url"]["url"])
                    if parsed is not None:
                        mime, clean_b64, _ = parsed
                        blocks.append({"type": "image", "data": clean_b64, "mimeType": mime})
                        continue
                except ValueError:
                    pass
            blocks.append({"type": "text", "text": describe_image_part(part_dict)})
            continue
        if part.get("type", "text") == "text":
            text = part.get("text")
            if isinstance(text, str) and text:
                blocks.append({"type": "text", "text": text})
    return blocks


def prompt_blocks_to_content(prompt: Any) -> MessageContent:
    """Converts ACP ``session/prompt`` content blocks into ``MessageContent``.

    Supports ``text``, ``resource`` (embedded text or binary summary),
    ``resource_link``, and ``image`` blocks. Plain text-only prompts preserve a
    ``str`` result, while prompts with images return normalized multimodal parts.
    """
    if not isinstance(prompt, list) or not prompt:
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            "Invalid 'prompt': expected a non-empty array of content blocks.",
        )

    parts: list[ContentPart] = []
    pending_texts: list[str] = []
    has_image = False

    def _flush_pending_text() -> None:
        if not pending_texts:
            return
        combined = "\n\n".join(segment for segment in pending_texts if segment)
        pending_texts.clear()
        if combined:
            parts.append({"type": "text", "text": combined})

    for idx, block in enumerate(prompt):
        if not isinstance(block, Mapping):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid prompt[{idx}]: expected a content block object.",
            )
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Invalid prompt[{idx}]: 'text' block requires a string 'text' field.",
                )
            if text:
                pending_texts.append(text)
        elif block_type == "resource":
            res = block.get("resource")
            if not isinstance(res, Mapping):
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Invalid prompt[{idx}]: 'resource' block requires a 'resource' object.",
                )
            uri = str(res.get("uri") or "").strip()
            res_text = res.get("text")
            if isinstance(res_text, str):
                header = f"[Resource: {uri}]\n" if uri else ""
                pending_texts.append(f"{header}{res_text}")
            elif isinstance(res.get("blob"), str):
                mime = str(res.get("mimeType") or "application/octet-stream")
                label = uri or "embedded"
                pending_texts.append(f"[Binary resource: {label} ({mime})]")
            else:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Invalid prompt[{idx}]: 'resource' must include 'text' or 'blob'.",
                )
        elif block_type == "resource_link":
            uri = block.get("uri")
            if not isinstance(uri, str) or not uri.strip():
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Invalid prompt[{idx}]: 'resource_link' requires a non-empty 'uri'.",
                )
            name = str(block.get("name") or uri).strip()
            desc = block.get("description")
            suffix = f" - {desc}" if isinstance(desc, str) and desc.strip() else ""
            pending_texts.append(f"[Resource link: {name} ({uri.strip()}){suffix}]")
        elif block_type == "image":
            _flush_pending_text()
            parts.append(_parse_acp_image_block(block, idx))
            has_image = True
        else:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Unsupported prompt[{idx}] content block type: {block_type!r}.",
            )

    if not has_image:
        combined = "\n\n".join(segment for segment in pending_texts if segment)
        if not combined.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'prompt': prompt content cannot be empty.",
            )
        return combined

    _flush_pending_text()
    if not parts:
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            "Invalid 'prompt': prompt content cannot be empty.",
        )
    return parts


def prompt_blocks_to_text(prompt: Any) -> str:
    """Converts ACP ``session/prompt`` content blocks into plain text display input."""
    return render_content_text(prompt_blocks_to_content(prompt))


def _validate_session_cwd(raw_cwd: Any) -> Path:
    """Validates and resolves a ``session/new`` or ``session/load`` ``cwd`` path."""
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            "Invalid 'cwd': expected a non-empty absolute directory path.",
        )
    candidate = Path(raw_cwd.strip())
    if not candidate.is_absolute():
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid 'cwd': path '{raw_cwd}' must be absolute.",
        )
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid 'cwd': directory '{raw_cwd}' does not exist.",
        )
    return resolved


@dataclass
class _PendingRpcCall:
    """Tracks an in-flight server-to-client JSON-RPC request awaiting its response."""

    req_id: str
    session_id: str | None
    event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: dict[str, Any] | None = None
    cancelled: bool = False


class JsonRpcTransport:
    """Thread-safe newline-delimited JSON-RPC 2.0 transport over stdio streams.

    Supports concurrent server-to-client requests (``send_request``) correlated
    by ``id`` while the main reader loop continues processing incoming responses,
    notifications (such as ``session/cancel``), and new requests without deadlocking.
    """

    def __init__(
        self,
        stdin: TextIO,
        stdout: TextIO,
        stderr: TextIO | None = None,
        *,
        max_message_bytes: int = DEFAULT_ACP_MAX_MESSAGE_BYTES,
        request_timeout: float = DEFAULT_ACP_REQUEST_TIMEOUT,
    ):
        self._stdin = stdin
        self._stdout = stdout
        self._stderr = stderr if stderr is not None else sys.stderr
        self._max_message_bytes = max_message_bytes
        self._default_timeout = request_timeout
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, _PendingRpcCall] = {}
        self._next_id = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def log_stderr(self, message: str) -> None:
        """Writes a diagnostic line strictly to stderr, never stdout."""
        try:
            self._stderr.write(f"{message}\n")
            self._stderr.flush()
        except Exception:
            pass

    def _write_message(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"), default=str) + "\n"
        with self._write_lock:
            if self._closed:
                raise ConnectionError("ACP stdio transport is closed.")
            self._stdout.write(line)
            self._stdout.flush()

    def send_response(self, req_id: str | int, result: Any) -> None:
        self._write_message({"jsonrpc": "2.0", "id": req_id, "result": result})

    def send_error(
        self, req_id: str | int | None, code: int, message: str, data: Any = None
    ) -> None:
        err: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        self._write_message({"jsonrpc": "2.0", "id": req_id, "error": err})

    def send_notification(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = dict(params)
        self._write_message(msg)

    def send_request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> Any:
        """Sends a reverse JSON-RPC request to the client and waits for its response."""
        effective_timeout = self._default_timeout if timeout is None else timeout
        with self._pending_lock:
            if self._closed:
                raise ConnectionError("ACP stdio transport is closed.")
            self._next_id += 1
            req_id = f"srv-{self._next_id}"
            pending = _PendingRpcCall(req_id=req_id, session_id=session_id)
            self._pending[req_id] = pending

        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = dict(params)

        try:
            self._write_message(msg)
            if not pending.event.wait(timeout=effective_timeout):
                raise TimeoutError(
                    f"Timed out waiting for client response to '{method}' after {effective_timeout}s."
                )
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if pending.cancelled:
            raise ModelCancelledError(f"Client request '{method}' cancelled.")
        if pending.error is not None:
            err = pending.error
            raise JsonRpcError(
                int(err.get("code", ACP_SERVER_ERROR)),
                str(err.get("message", f"Client error on '{method}'")),
                data=err.get("data"),
            )
        return pending.result

    def cancel_pending_for_session(self, session_id: str) -> None:
        """Wakes any reverse requests waiting on behalf of ``session_id``."""
        with self._pending_lock:
            targets = [p for p in self._pending.values() if p.session_id == session_id]
        for pending in targets:
            pending.cancelled = True
            pending.error = {"code": ACP_REQUEST_CANCELLED, "message": "Session cancelled."}
            pending.event.set()

    def close(self) -> None:
        """Marks transport closed and wakes all waiting reverse-request callers."""
        with self._pending_lock:
            self._closed = True
            pending_list = list(self._pending.values())
        for pending in pending_list:
            pending.error = {"code": ACP_SERVER_ERROR, "message": "Transport closed."}
            pending.event.set()

    def handle_incoming_response(self, msg: Mapping[str, Any]) -> bool:
        """Delivers a client response to a waiting ``send_request`` call.

        Returns True when ``msg`` was a response (with or without a matching waiter).
        """
        if "id" not in msg or "method" in msg:
            return False
        raw_id = msg.get("id")
        key = str(raw_id) if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else ""
        with self._pending_lock:
            pending = self._pending.get(key)
        if pending is None:
            return True
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            pending.error = (
                dict(err)
                if isinstance(err, Mapping)
                else {"code": ACP_SERVER_ERROR, "message": str(err)}
            )
        else:
            pending.result = msg.get("result")
        pending.event.set()
        return True

    def read_next_line(self) -> str | None:
        """Reads one line from ``stdin``, returning ``None`` on EOF."""
        line = self._stdin.readline()
        if line == "":
            return None
        return line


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
        transport: JsonRpcTransport,
        session_id: str,
        fs_read: bool = False,
        fs_write: bool = False,
        terminal: bool = False,
        cancel_event: threading.Event | None = None,
        cleanup_timeout: float = DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    ):
        self._inner = inner
        self._transport = transport
        self._session_id = session_id
        self._fs_read = bool(fs_read)
        self._fs_write = bool(fs_write)
        self._terminal = bool(terminal)
        self._cancel_event = cancel_event
        self._cleanup_timeout = cleanup_timeout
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

    def _read_text_via_client(self, path: Path) -> str:
        res = self._transport.send_request(
            "fs/read_text_file",
            {"sessionId": self._session_id, "path": str(path)},
            session_id=self._session_id,
        )
        if not isinstance(res, Mapping) or not isinstance(res.get("content"), str):
            raise RuntimeError("Client fs/read_text_file returned invalid response.")
        return res["content"]

    def _write_text_via_client(self, path: Path, content: str) -> None:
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
            raise FileNotFoundError(f"File not found or unreadable ({path_str}): {exc.message}")
        return self._slice_numbered_lines(content, path_str, start_line, end_line)

    def write_file(self, rel_path: str, content: str) -> None:
        path = self._inner.resolve_path(rel_path)
        if path.is_dir():
            raise IsADirectoryError(f"Target path is a directory: {rel_path}")
        if not self._fs_write:
            self._inner.write_file(rel_path, content)
            return
        try:
            self._write_text_via_client(path, content)
        except JsonRpcError as exc:
            if exc.code == JSONRPC_METHOD_NOT_FOUND:
                self._inner.write_file(rel_path, content)
                return
            raise PermissionError(f"Client failed to write '{rel_path}': {exc.message}")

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
            raise FileNotFoundError(f"File not found: {rel_path}")
        if edits is not None:
            updated, message = apply_text_edits(content, edits, path_label=rel_path)
            edit_count = len(edits)
        else:
            updated, message = apply_text_edit(content, old_str, new_str, path_label=rel_path)
            edit_count = 1
        try:
            self._write_text_via_client(path, updated)
        except JsonRpcError as exc:
            raise PermissionError(f"Client failed to write '{rel_path}': {exc.message}")
        return edit_count, message

    def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
        if not self._terminal:
            return self._inner.execute_bash(command, timeout=timeout)

        terminal_id: str | None = None
        try:
            created = self._transport.send_request(
                "terminal/create",
                {
                    "sessionId": self._session_id,
                    "command": command,
                    "cwd": str(self.workspace_dir),
                },
                session_id=self._session_id,
            )
            if not isinstance(created, Mapping) or not isinstance(created.get("terminalId"), str):
                return 1, "[Error: client terminal/create returned invalid response]"
            terminal_id = created["terminalId"]

            try:
                wait_res = self._transport.send_request(
                    "terminal/wait_for_exit",
                    {"sessionId": self._session_id, "terminalId": terminal_id},
                    session_id=self._session_id,
                    timeout=timeout,
                )
            except TimeoutError:
                try:
                    self._transport.send_request(
                        "terminal/kill",
                        {"sessionId": self._session_id, "terminalId": terminal_id},
                        session_id=self._session_id,
                        timeout=self._cleanup_timeout,
                    )
                except Exception:
                    pass
                out_text = self._read_terminal_output(terminal_id)
                return 124, f"{out_text}\n[Command timed out after {timeout} seconds]"
            except ModelCancelledError:
                try:
                    self._transport.send_request(
                        "terminal/kill",
                        {"sessionId": self._session_id, "terminalId": terminal_id},
                        session_id=self._session_id,
                        timeout=self._cleanup_timeout,
                    )
                except Exception:
                    pass
                raise

            out_res = self._transport.send_request(
                "terminal/output",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
            )
            output = str(out_res.get("output", "")) if isinstance(out_res, Mapping) else ""
            exit_code = 0
            if isinstance(wait_res, Mapping) and isinstance(wait_res.get("exitCode"), int):
                exit_code = int(wait_res["exitCode"])
            elif isinstance(out_res, Mapping) and isinstance(out_res.get("exitStatus"), Mapping):
                raw_code = out_res["exitStatus"].get("exitCode")
                if isinstance(raw_code, int):
                    exit_code = raw_code
            return exit_code, output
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
                try:
                    self._transport.send_request(
                        "terminal/release",
                        {"sessionId": self._session_id, "terminalId": terminal_id},
                        session_id=self._session_id,
                        timeout=self._cleanup_timeout,
                    )
                except Exception:
                    pass

    def _read_terminal_output(self, terminal_id: str) -> str:
        try:
            out_res = self._transport.send_request(
                "terminal/output",
                {"sessionId": self._session_id, "terminalId": terminal_id},
                session_id=self._session_id,
                timeout=self._cleanup_timeout,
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

    def teardown(self) -> None:
        self._inner.teardown()


@dataclass
class _ActiveToolContext:
    """Thread-local active tool invocation used to correlate permission prompts."""

    tool_call_id: str
    tool_name: str
    title: str
    kind: str
    raw_input: dict[str, Any]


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


class AcpSession:
    """One active ACP conversation session bound to a Harness runtime."""

    def __init__(
        self,
        *,
        session_id: str,
        cwd: Path,
        harness: Any,
        env: Environment,
        memory: Memory,
        tracer: Tracer,
        loop: AgentLoop,
        run_dir: Path,
        transport: JsonRpcTransport,
        step_index: int = 1,
        max_steps_per_turn: int = DEFAULT_ACP_MAX_STEPS_PER_TURN,
        cancel_join_timeout: float = DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    ):
        self.session_id = session_id
        self.cwd = cwd
        self.harness = harness
        self.env = env
        self.memory = memory
        self.tracer = tracer
        self.loop = loop
        self.run_dir = run_dir
        self.transport = transport
        self.step_index = step_index
        self.max_steps_per_turn = max_steps_per_turn
        self.cancel_join_timeout = cancel_join_timeout

        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.turn_thread: threading.Thread | None = None
        self.turn_active = False
        self.closed = False

        self.always_allow_actions: set[str] = set()
        self.always_reject_actions: set[str] = set()

        self._tool_local = threading.local()
        self._step_announced_tools: set[str] = set()
        self._step_completed_tools: set[str] = set()
        self._stream_tool_ids: dict[int, str] = {}
        self._stream_tool_names: dict[int, str] = {}
        self._stream_emitted_text = False
        self._stream_emitted_reasoning = False

        self._install_hooks()

    def _install_hooks(self) -> None:
        hooks = getattr(self.loop, "hooks", None)
        if hooks is None:
            return
        hooks.register(_AcpToolHook("acp_pre_tool_notify", PRE_TOOL, self._on_pre_tool))
        hooks.register(_AcpToolHook("acp_post_tool_notify", POST_TOOL, self._on_post_tool))

    def emit_update(self, update: dict[str, Any]) -> None:
        """Emits a ``session/update`` JSON-RPC notification for this session."""
        if self.transport.closed:
            return
        try:
            self.transport.send_notification(
                "session/update",
                {"sessionId": self.session_id, "update": update},
            )
        except Exception:
            pass

    def _on_pre_tool(self, ctx: HookContext) -> HookDecision | None:
        call = ctx.tool_call
        call_id = call.id if call is not None and call.id else f"call_{uuid.uuid4().hex[:8]}"
        args = dict(ctx.tool_args) if ctx.tool_args is not None else {}
        title = _format_action_summary(ctx.tool_name, args, color=False)
        kind = _tool_kind(ctx.tool_name)
        locations = _tool_locations(ctx.tool_name, args)

        self._tool_local.current = _ActiveToolContext(
            tool_call_id=call_id,
            tool_name=ctx.tool_name,
            title=title,
            kind=kind,
            raw_input=args,
        )

        with self.lock:
            already_announced = call_id in self._step_announced_tools
            self._step_announced_tools.add(call_id)

        payload: dict[str, Any] = {
            "sessionUpdate": "tool_call_update" if already_announced else "tool_call",
            "toolCallId": call_id,
            "title": title,
            "kind": kind,
            "status": "in_progress",
            "rawInput": args,
        }
        if locations:
            payload["locations"] = locations
        self.emit_update(payload)
        return None

    def _on_post_tool(self, ctx: HookContext) -> HookDecision | None:
        call = ctx.tool_call
        active: _ActiveToolContext | None = getattr(self._tool_local, "current", None)
        call_id = (
            call.id
            if call is not None and call.id
            else (active.tool_call_id if active is not None else f"call_{uuid.uuid4().hex[:8]}")
        )
        self._tool_local.current = None

        with self.lock:
            self._step_completed_tools.add(call_id)

        exit_code = int(ctx.exit_code or 0)
        status = "completed" if exit_code == 0 else "failed"
        output = ctx.output or ""
        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": call_id,
            "status": status,
            "rawOutput": {"output": output, "exitCode": exit_code},
        }
        if output:
            update["content"] = [
                {
                    "type": "content",
                    "content": {"type": "text", "text": output},
                }
            ]
        self.emit_update(update)
        return None

    def confirm_action(self, action: str, detail: str) -> bool:
        """Bridges ``GuardedEnvironment`` ``ask`` mode to ACP ``session/request_permission``.

        Fails closed (returns ``False``) on user rejection, cancellation,
        malformed client response, timeout, or transport disconnect.
        """
        if self.cancel_event.is_set() or self.transport.closed or self.closed:
            return False

        with self.lock:
            if action in self.always_reject_actions:
                return False
            if action in self.always_allow_actions:
                return True

        active: _ActiveToolContext | None = getattr(self._tool_local, "current", None)
        tool_call_id = active.tool_call_id if active else f"perm_{uuid.uuid4().hex[:8]}"
        tool_title = active.title if active else f"{action}: {detail}"
        tool_kind = active.kind if active else _tool_kind(action)
        raw_input = active.raw_input if active else {"action": action, "detail": detail}

        options = [
            {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
            {"optionId": "allow_always", "name": "Always allow", "kind": "allow_always"},
            {"optionId": "reject_once", "name": "Reject", "kind": "reject_once"},
            {"optionId": "reject_always", "name": "Always reject", "kind": "reject_always"},
        ]

        try:
            response = self.transport.send_request(
                "session/request_permission",
                {
                    "sessionId": self.session_id,
                    "toolCall": {
                        "toolCallId": tool_call_id,
                        "title": tool_title,
                        "kind": tool_kind,
                        "status": "pending",
                        "rawInput": raw_input,
                    },
                    "options": options,
                },
                session_id=self.session_id,
            )
        except (ModelCancelledError, TimeoutError, ConnectionError, JsonRpcError):
            return False
        except Exception:
            return False

        if not isinstance(response, Mapping):
            return False

        outcome = response.get("outcome")
        if isinstance(outcome, str):
            norm = outcome.strip().lower()
            if norm in ("allow", "allow_once"):
                return True
            if norm == "allow_always":
                with self.lock:
                    self.always_allow_actions.add(action)
                return True
            if norm == "reject_always":
                with self.lock:
                    self.always_reject_actions.add(action)
                return False
            return False

        if not isinstance(outcome, Mapping):
            return False
        if outcome.get("outcome") != "selected":
            return False

        option_id = outcome.get("optionId")
        if option_id == "allow_once":
            return True
        if option_id == "allow_always":
            with self.lock:
                self.always_allow_actions.add(action)
            return True
        if option_id == "reject_always":
            with self.lock:
                self.always_reject_actions.add(action)
            return False
        return False

    def _on_stream_event(self, event: StreamEvent) -> None:
        if self.cancel_event.is_set():
            return
        if event.kind == STREAM_REASONING and event.text:
            self._stream_emitted_reasoning = True
            self.emit_update(
                {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": event.text},
                }
            )
        elif event.kind == STREAM_TEXT and event.text:
            self._stream_emitted_text = True
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": event.text},
                }
            )
        elif event.kind == STREAM_TOOL_CALL and event.tool_index is not None:
            idx = event.tool_index
            if event.tool_call_id:
                self._stream_tool_ids[idx] = event.tool_call_id
            if event.tool_name:
                self._stream_tool_names[idx] = event.tool_name
            call_id = self._stream_tool_ids.get(idx)
            tool_name = self._stream_tool_names.get(idx)
            if call_id and tool_name:
                with self.lock:
                    if call_id in self._step_announced_tools:
                        return
                    self._step_announced_tools.add(call_id)
                self.emit_update(
                    {
                        "sessionUpdate": "tool_call",
                        "toolCallId": call_id,
                        "title": tool_name,
                        "kind": _tool_kind(tool_name),
                        "status": "pending",
                    }
                )
        elif event.kind == STREAM_DONE:
            self._stream_tool_ids.clear()
            self._stream_tool_names.clear()

    def _flush_unclosed_step_tools(self) -> None:
        with self.lock:
            unclosed = sorted(self._step_announced_tools - self._step_completed_tools)
            self._step_completed_tools.update(unclosed)
        for call_id in unclosed:
            self.emit_update(
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": "failed",
                }
            )

    def _emit_non_streamed_step_text(self, step_trace: StepTrace) -> None:
        if not self._stream_emitted_reasoning:
            reasoning = _extract_reasoning_text(step_trace.model_response)
            if reasoning:
                self.emit_update(
                    {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": reasoning},
                    }
                )
        if not self._stream_emitted_text:
            content = step_trace.model_response.get("content") or ""
            if isinstance(content, str) and content:
                self.emit_update(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": content},
                    }
                )

    def run_prompt_turn(self, prompt_content: MessageContent) -> dict[str, Any]:
        """Executes one multi-step ``session/prompt`` turn and returns ``{stopReason}``."""
        if self.harness.checkpoint_manager is not None:
            label_text = extract_text(prompt_content) or render_content_text(prompt_content)
            self.harness.checkpoint_manager.create(
                label=label_text.strip()[:60],
                memory_len=len(self.memory.messages),
                modified_files=frozenset(self.memory.modified_files),
            )
        self.memory.add_user(prompt_content)

        model: Model = self.harness.model
        use_stream = bool(getattr(self.harness, "stream", True)) and isinstance(
            model, StreamingModel
        )
        prev_on_stream = getattr(self.loop, "on_stream", None)

        if isinstance(model, CancellableModel):
            model.set_cancel_probe(self.cancel_event.is_set)

        hooks = getattr(self.loop, "hooks", None)
        if hooks is not None:
            from core.hooks import POST_TURN, PRE_TURN

            pre_turn = hooks.run(
                PRE_TURN,
                HookContext(event=PRE_TURN, env=self.env, step_index=self.step_index),
            )
            if pre_turn.blocked:
                detail = pre_turn.combined_message or "Turn blocked by pre_turn hook."
                self.emit_update(
                    {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": detail},
                    }
                )
                return {"stopReason": "refusal"}

        turn_start = self.step_index
        stop_reason = "end_turn"
        try:
            while (self.step_index - turn_start) < self.max_steps_per_turn:
                if self.cancel_event.is_set():
                    stop_reason = "cancelled"
                    break

                with self.lock:
                    self._step_announced_tools.clear()
                    self._step_completed_tools.clear()
                self._stream_tool_ids.clear()
                self._stream_tool_names.clear()
                self._stream_emitted_text = False
                self._stream_emitted_reasoning = False

                self.loop.on_stream = self._on_stream_event if use_stream else None
                try:
                    is_finished, step_trace = self.loop.step(step_index=self.step_index)
                except ModelCancelledError:
                    self._flush_unclosed_step_tools()
                    self.memory.drop_incomplete_tool_turn()
                    return {"stopReason": "cancelled"}
                finally:
                    self.loop.on_stream = prev_on_stream

                self._flush_unclosed_step_tools()
                self.tracer.record_step(step_trace)
                self.step_index += 1
                self._emit_non_streamed_step_text(step_trace)

                post_outcome = getattr(self.loop, "last_post_step_outcome", None)
                if isinstance(post_outcome, HookOutcome) and post_outcome.messages:
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": post_outcome.combined_message},
                        }
                    )

                trace_stop = getattr(step_trace, "stop_reason", None)
                if isinstance(trace_stop, str) and trace_stop:
                    detail = getattr(step_trace, "stop_detail", None) or f"Stopped ({trace_stop})."
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": detail},
                        }
                    )
                    stop_reason = "refusal" if trace_stop == HOOK_BLOCKED else "end_turn"
                    if trace_stop == DOOM_LOOP:
                        stop_reason = "end_turn"
                    break

                if self.cancel_event.is_set():
                    stop_reason = "cancelled"
                    break

                if is_finished:
                    stop_reason = "end_turn"
                    break
            else:
                stop_reason = "max_turn_requests"
        except (NonRetryableModelError, RateLimitError, TimeoutError, Exception) as exc:
            self._flush_unclosed_step_tools()
            self.memory.drop_incomplete_tool_turn()
            if self.cancel_event.is_set():
                return {"stopReason": "cancelled"}
            raise JsonRpcError(ACP_SERVER_ERROR, f"Prompt execution failed: {exc}") from exc
        finally:
            if isinstance(model, CancellableModel):
                model.set_cancel_probe(None)
            self.loop.on_stream = prev_on_stream
            if hooks is not None:
                from core.hooks import POST_TURN

                hooks.run(
                    POST_TURN,
                    HookContext(
                        event=POST_TURN,
                        env=self.env,
                        step_index=self.step_index,
                        metadata={"reason": stop_reason, "finished": stop_reason == "end_turn"},
                    ),
                )

        if stop_reason == "cancelled":
            self.memory.drop_incomplete_tool_turn()
        return {"stopReason": stop_reason}

    def build_session_state(self) -> dict[str, Any]:
        """Builds ACP ``models``, ``modes``, and ``configOptions`` payloads for this session."""
        raw_models = self.harness.get_available_models()
        active_raw = (self.harness.active_model_name() or "").strip()
        active_lower = active_raw.lower()

        model_entries: list[dict[str, str]] = []
        matched_id: str | None = None
        for entry in raw_models:
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            desc = format_model_desc(entry)
            model_entries.append({"modelId": name, "name": name, "description": desc})
            if matched_id is None and active_lower:
                underlying = str(entry.get("model") or "").strip().lower()
                if name.lower() == active_lower or (underlying and underlying == active_lower):
                    matched_id = name

        if matched_id is not None:
            current_model_id = matched_id
        elif active_raw:
            model_entries.insert(
                0,
                {
                    "modelId": active_raw,
                    "name": active_raw,
                    "description": f"Active model ({active_raw})",
                },
            )
            current_model_id = active_raw
        elif model_entries:
            current_model_id = model_entries[0]["modelId"]
        else:
            model_entries = [
                {
                    "modelId": "default",
                    "name": "default",
                    "description": "Default configured model",
                }
            ]
            current_model_id = "default"

        raw_effort = self.harness.get_reasoning_effort()
        current_effort = raw_effort if isinstance(raw_effort, str) and raw_effort else "off"
        effort_options = [dict(opt) for opt in _THOUGHT_LEVEL_OPTIONS]
        if all(opt["value"] != current_effort for opt in effort_options):
            effort_options.append(
                {
                    "value": current_effort,
                    "name": f"{current_effort} tokens",
                    "description": "Custom reasoning token budget",
                }
            )

        current_mode = self.harness.get_permission_mode()
        mode_options = [dict(opt) for opt in _PERMISSION_MODE_OPTIONS]

        config_options = [
            {
                "id": "model",
                "name": "Model",
                "description": "Select the active model",
                "category": "model",
                "type": "select",
                "currentValue": current_model_id,
                "options": [
                    {
                        "value": m["modelId"],
                        "name": m["name"],
                        "description": m["description"],
                    }
                    for m in model_entries
                ],
            },
            {
                "id": "thought_level",
                "name": "Effort",
                "description": "Reasoning / thinking effort level",
                "category": "thought_level",
                "type": "select",
                "currentValue": current_effort,
                "options": effort_options,
            },
            {
                "id": "mode",
                "name": "Permission Mode",
                "description": "Host execution permission policy",
                "category": "mode",
                "type": "select",
                "currentValue": current_mode,
                "options": mode_options,
            },
        ]

        return {
            "models": {
                "currentModelId": current_model_id,
                "availableModels": model_entries,
            },
            "modes": {
                "currentModeId": current_mode,
                "availableModes": [
                    {
                        "id": opt["value"],
                        "name": opt["name"],
                        "description": opt["description"],
                    }
                    for opt in mode_options
                ],
            },
            "configOptions": config_options,
        }

    def apply_config_option(self, config_id: str, value: str) -> list[dict[str, Any]]:
        """Updates a session config option (model, thought_level, or mode) and notifies client."""
        if config_id == "model":
            ok, msg, _ = self.harness.switch_model(value)
            if not ok:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, msg)
        elif config_id in ("thought_level", "reasoning", "effort"):
            try:
                self.harness.set_reasoning_effort(value)
            except ValueError as exc:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
        elif config_id == "mode":
            try:
                normalized = self.harness.set_permission_mode(value)
            except ValueError as exc:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
            self.emit_update(
                {
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": normalized,
                }
            )
        else:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Unknown session config option '{config_id}'.",
            )

        config_options = self.build_session_state()["configOptions"]
        self.emit_update(
            {
                "sessionUpdate": "config_option_update",
                "configOptions": config_options,
            }
        )
        return config_options

    def replay_history(self, messages: Sequence[Message]) -> None:
        """Replays persisted messages to the ACP client during ``session/load``."""
        tool_results_by_id: dict[str, Message] = {
            m.tool_call_id: m for m in messages if m.role == "tool" and m.tool_call_id
        }
        for msg in messages:
            if msg.role == "system":
                continue
            if msg.role == "user":
                for block in _content_to_acp_blocks(msg.content):
                    self.emit_update(
                        {
                            "sessionUpdate": "user_message_chunk",
                            "content": block,
                        }
                    )
            elif msg.role == "assistant":
                reasoning = _extract_reasoning_text(msg.extra_fields)
                if reasoning:
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": reasoning},
                        }
                    )
                assistant_text = render_content_text(msg.content)
                if assistant_text:
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": assistant_text},
                        }
                    )
                for call in msg.tool_calls or []:
                    args = call.arguments if isinstance(call.arguments, dict) else {}
                    t_msg = tool_results_by_id.get(call.id)
                    status = "completed" if t_msg is not None else "failed"
                    update: dict[str, Any] = {
                        "sessionUpdate": "tool_call",
                        "toolCallId": call.id,
                        "title": _format_action_summary(call.name, args, color=False),
                        "kind": _tool_kind(call.name),
                        "status": status,
                        "rawInput": args,
                    }
                    locations = _tool_locations(call.name, args)
                    if locations:
                        update["locations"] = locations
                    if t_msg is not None:
                        t_text = render_content_text(t_msg.content)
                        update["rawOutput"] = {"output": t_text}
                        if t_text:
                            update["content"] = [
                                {
                                    "type": "content",
                                    "content": {"type": "text", "text": t_text},
                                }
                            ]
                    self.emit_update(update)

    def cancel(self) -> None:
        """Signals cooperative cancellation for any active prompt turn."""
        self.cancel_event.set()
        self.transport.cancel_pending_for_session(self.session_id)

    def close(self) -> None:
        """Cancels active work, tears down providers/environment, and finalizes trace."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            worker = self.turn_thread
        self.cancel()
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=self.cancel_join_timeout)

        try:
            if self.harness.checkpoint_manager is not None:
                self.harness.checkpoint_manager.cleanup()
        except Exception:
            pass

        patch_diff: str | None = None
        try:
            patch_diff = self.env.get_git_patch(base_ref=self.harness._initial_git_head)
        except Exception:
            pass

        try:
            self.harness._teardown_tool_providers()
        except Exception:
            pass

        try:
            self.env.teardown()
        except Exception:
            pass

        try:
            c_stats = self.harness.get_cache_stats()
            self.tracer.finalize(
                finish_reason="session_ended",
                patch_diff=patch_diff,
                telemetry=c_stats if isinstance(c_stats, dict) else None,
            )
        except Exception:
            pass


class AcpServer:
    """Agent Client Protocol (ACP) JSON-RPC 2.0 server running over stdio."""

    def __init__(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        stderr: TextIO | None = None,
        harness_factory: Callable[[Path, dict[str, dict[str, Any]]], Any] | None = None,
        default_cwd: Path | None = None,
        runs_dir: Path | None = None,
        max_steps_per_turn: int = DEFAULT_ACP_MAX_STEPS_PER_TURN,
        request_timeout: float = DEFAULT_ACP_REQUEST_TIMEOUT,
        cancel_join_timeout: float = DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
        max_sessions: int = DEFAULT_ACP_MAX_SESSIONS,
        max_message_bytes: int = DEFAULT_ACP_MAX_MESSAGE_BYTES,
    ):
        self.transport = JsonRpcTransport(
            stdin=stdin if stdin is not None else sys.stdin,
            stdout=stdout if stdout is not None else sys.stdout,
            stderr=stderr if stderr is not None else sys.stderr,
            max_message_bytes=max_message_bytes,
            request_timeout=request_timeout,
        )
        self._harness_factory = harness_factory
        self._default_cwd = default_cwd.resolve() if default_cwd else Path.cwd().resolve()
        self._runs_dir = runs_dir.resolve() if runs_dir else None
        self._max_steps_per_turn = max_steps_per_turn
        self._cancel_join_timeout = cancel_join_timeout
        self._max_sessions = max_sessions

        self.initialized = False
        self.client_capabilities: dict[str, Any] = {}
        self.client_info: dict[str, Any] = {}
        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, AcpSession] = {}

    def _build_harness(self, cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Any:
        if self._harness_factory is not None:
            return self._harness_factory(cwd, mcp_servers)
        raise RuntimeError("No harness_factory configured for AcpServer.")

    def _capability_flags(self) -> tuple[bool, bool, bool]:
        fs_caps = self.client_capabilities.get("fs")
        fs_read = bool(fs_caps.get("readTextFile")) if isinstance(fs_caps, Mapping) else False
        fs_write = bool(fs_caps.get("writeTextFile")) if isinstance(fs_caps, Mapping) else False
        terminal = bool(self.client_capabilities.get("terminal"))
        return fs_read, fs_write, terminal

    def _create_session_runtime(
        self,
        *,
        session_id: str,
        cwd: Path,
        mcp_servers: dict[str, dict[str, Any]],
        task_id: str,
    ) -> AcpSession:
        harness = self._build_harness(cwd, mcp_servers)
        env, _, memory, tracer, loop, run_dir = harness._setup_run(
            task_id=task_id,
            system_prompt=harness._default_system_prompt(),
            initial_instruction="",
            initial_files={},
        )
        tracer.verbose = False
        tracer.compact = True

        fs_read, fs_write, terminal = self._capability_flags()
        cancel_event = threading.Event()

        session = AcpSession(
            session_id=session_id,
            cwd=cwd,
            harness=harness,
            env=env,
            memory=memory,
            tracer=tracer,
            loop=loop,
            run_dir=run_dir,
            transport=self.transport,
            max_steps_per_turn=self._max_steps_per_turn,
            cancel_join_timeout=self._cancel_join_timeout,
        )
        session.cancel_event = cancel_event

        if isinstance(env, GuardedEnvironment):
            env.confirm_handler = session.confirm_action
            if (
                (fs_read or fs_write or terminal)
                and not bool(getattr(harness, "sandbox", False))
                and not bool(getattr(harness, "docker", False))
            ):
                acp_env = AcpClientEnvironment(
                    env._inner,
                    transport=self.transport,
                    session_id=session_id,
                    fs_read=fs_read,
                    fs_write=fs_write,
                    terminal=terminal,
                    cancel_event=cancel_event,
                    cleanup_timeout=self._cancel_join_timeout,
                )
                env._inner = acp_env
                env._ro._inner = acp_env

        return session

    def handle_initialize(self, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_version = params.get("protocolVersion")
        if raw_version is not None and (
            isinstance(raw_version, bool) or not isinstance(raw_version, int) or raw_version < 1
        ):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'protocolVersion': expected a positive integer.",
            )
        raw_caps = params.get("clientCapabilities")
        if raw_caps is not None and not isinstance(raw_caps, Mapping):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'clientCapabilities': expected an object.",
            )
        raw_info = params.get("clientInfo")
        if raw_info is not None and not isinstance(raw_info, Mapping):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'clientInfo': expected an object.",
            )

        self.client_capabilities = dict(raw_caps) if isinstance(raw_caps, Mapping) else {}
        self.client_info = dict(raw_info) if isinstance(raw_info, Mapping) else {}
        self.initialized = True

        return {
            "protocolVersion": ACP_PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": True,
                "sessionCapabilities": {"close": {}},
                "promptCapabilities": {
                    "image": True,
                    "audio": False,
                    "embeddedContext": True,
                },
                "mcpCapabilities": {
                    "http": True,
                    "sse": True,
                },
            },
            "agentInfo": {
                "name": "microharness",
                "title": "microharness",
                "version": _PACKAGE_VERSION,
            },
            "authMethods": [],
        }

    def handle_session_new(self, params: Mapping[str, Any]) -> dict[str, Any]:
        cwd = _validate_session_cwd(params.get("cwd"))
        mcp_servers = sanitize_acp_mcp_servers(params.get("mcpServers"))

        with self._sessions_lock:
            if len(self._sessions) >= self._max_sessions:
                raise JsonRpcError(
                    ACP_SERVER_ERROR,
                    f"Maximum active ACP sessions ({self._max_sessions}) reached.",
                )

        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        session = self._create_session_runtime(
            session_id=session_id,
            cwd=cwd,
            mcp_servers=mcp_servers,
            task_id=f"acp_{session_id}",
        )
        with self._sessions_lock:
            self._sessions[session_id] = session
        return {"sessionId": session_id, **session.build_session_state()}

    def handle_session_load(self, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'sessionId': expected a non-empty string.",
            )
        session_id = raw_sid.strip()
        mcp_servers = sanitize_acp_mcp_servers(params.get("mcpServers"))

        raw_cwd = params.get("cwd")
        explicit_cwd = _validate_session_cwd(raw_cwd) if raw_cwd is not None else None

        with self._sessions_lock:
            existing = self._sessions.get(session_id)
        if existing is not None:
            with existing.lock:
                if existing.turn_active:
                    raise JsonRpcError(
                        JSONRPC_INVALID_REQUEST,
                        f"Session '{session_id}' has an active prompt turn.",
                    )
                messages_copy = existing.memory.get_messages()
            existing.replay_history(messages_copy)
            return existing.build_session_state()

        probe_cwd = explicit_cwd or self._default_cwd
        runs_dir = self._runs_dir
        if runs_dir is None:
            probe_harness = self._build_harness(probe_cwd, {})
            runs_dir = probe_harness.runs_dir

        messages, meta = load_session(runs_dir, explicit_cwd, session_id)
        if not messages or meta.get("error"):
            raise JsonRpcError(
                ACP_SESSION_NOT_FOUND,
                str(meta.get("error") or f"Session '{session_id}' not found."),
            )

        target_cwd = explicit_cwd
        if target_cwd is None:
            meta_ws = meta.get("workspace")
            if isinstance(meta_ws, str) and meta_ws.strip() and Path(meta_ws).is_dir():
                target_cwd = Path(meta_ws).resolve()
            else:
                target_cwd = self._default_cwd

        with self._sessions_lock:
            if len(self._sessions) >= self._max_sessions:
                raise JsonRpcError(
                    ACP_SERVER_ERROR,
                    f"Maximum active ACP sessions ({self._max_sessions}) reached.",
                )

        session = self._create_session_runtime(
            session_id=session_id,
            cwd=target_cwd,
            mcp_servers=mcp_servers,
            task_id=f"acp_load_{uuid.uuid4().hex[:8]}",
        )
        session.memory.restore_messages(
            messages, refresh_system_prompt=session.memory.system_prompt
        )
        session.step_index = int(meta.get("total_steps") or 0) + 1
        with self._sessions_lock:
            self._sessions[session_id] = session

        session.replay_history(messages)
        return session.build_session_state()

    def _get_idle_session(self, raw_sid: Any) -> AcpSession:
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'sessionId': expected a non-empty string.",
            )
        session_id = raw_sid.strip()
        with self._sessions_lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise JsonRpcError(ACP_SESSION_NOT_FOUND, f"Unknown session '{session_id}'.")
        with session.lock:
            if session.closed:
                raise JsonRpcError(ACP_SESSION_NOT_FOUND, f"Session '{session_id}' is closed.")
            if session.turn_active:
                raise JsonRpcError(
                    JSONRPC_INVALID_REQUEST,
                    f"Session '{session_id}' has an active prompt turn.",
                )
        return session

    def handle_session_set_config_option(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session = self._get_idle_session(params.get("sessionId"))
        config_id = params.get("configId")
        value = params.get("value")
        if not isinstance(config_id, str) or not config_id.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'configId': expected a non-empty string.",
            )
        if not isinstance(value, str) or not value.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'value': expected a non-empty string.",
            )
        config_options = session.apply_config_option(config_id.strip(), value.strip())
        return {"configOptions": config_options}

    def handle_session_set_model(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session = self._get_idle_session(params.get("sessionId"))
        model_id = params.get("modelId")
        if not isinstance(model_id, str) or not model_id.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'modelId': expected a non-empty string.",
            )
        session.apply_config_option("model", model_id.strip())
        return {}

    def handle_session_set_mode(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session = self._get_idle_session(params.get("sessionId"))
        mode_id = params.get("modeId")
        if not isinstance(mode_id, str) or not mode_id.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'modeId': expected a non-empty string.",
            )
        session.apply_config_option("mode", mode_id.strip())
        return {}

    def handle_session_close(self, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'sessionId': expected a non-empty string.",
            )
        session_id = raw_sid.strip()
        with self._sessions_lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise JsonRpcError(ACP_SESSION_NOT_FOUND, f"Unknown session '{session_id}'.")
        session.close()
        return {}

    def handle_session_cancel(self, params: Mapping[str, Any]) -> None:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            return
        with self._sessions_lock:
            session = self._sessions.get(raw_sid.strip())
        if session is not None:
            session.cancel()

    def _start_prompt_turn(self, req_id: str | int, params: Mapping[str, Any]) -> None:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'sessionId': expected a non-empty string.",
            )
        session_id = raw_sid.strip()
        prompt_content = prompt_blocks_to_content(params.get("prompt"))

        with self._sessions_lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise JsonRpcError(ACP_SESSION_NOT_FOUND, f"Unknown session '{session_id}'.")

        with session.lock:
            if session.closed:
                raise JsonRpcError(ACP_SESSION_NOT_FOUND, f"Session '{session_id}' is closed.")
            if session.turn_active:
                raise JsonRpcError(
                    JSONRPC_INVALID_REQUEST,
                    f"Session '{session_id}' already has an active prompt turn.",
                )
            session.turn_active = True
            session.cancel_event.clear()

            def _worker() -> None:
                try:
                    result = session.run_prompt_turn(prompt_content)
                    if not self.transport.closed:
                        self.transport.send_response(req_id, result)
                except JsonRpcError as exc:
                    if not self.transport.closed:
                        self.transport.send_error(req_id, exc.code, exc.message, exc.data)
                except Exception as exc:
                    if not self.transport.closed:
                        self.transport.send_error(req_id, JSONRPC_INTERNAL_ERROR, str(exc))
                finally:
                    with session.lock:
                        session.turn_active = False
                        session.turn_thread = None

            worker = threading.Thread(
                target=_worker,
                name=f"acp-prompt-{session_id}",
                daemon=True,
            )
            session.turn_thread = worker
            worker.start()

    def _dispatch_message(self, raw_line: str) -> None:
        if len(raw_line.encode("utf-8", errors="replace")) > self.transport._max_message_bytes:
            self.transport.send_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: message exceeds maximum allowed byte size.",
            )
            return

        try:
            msg = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            self.transport.send_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}")
            return

        if not isinstance(msg, Mapping):
            self.transport.send_error(
                None, JSONRPC_INVALID_REQUEST, "Invalid Request: expected JSON object."
            )
            return

        if msg.get("jsonrpc") != "2.0":
            raw_id = msg.get("id")
            err_id = raw_id if _is_valid_request_id(raw_id) else None
            self.transport.send_error(
                err_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'.",
            )
            return

        # Incoming response to a server-to-client request
        if "method" not in msg:
            if "id" in msg:
                self.transport.handle_incoming_response(msg)
            else:
                self.transport.send_error(
                    None, JSONRPC_INVALID_REQUEST, "Invalid Request: missing 'method'."
                )
            return

        method = msg.get("method")
        if not isinstance(method, str) or not method:
            raw_id = msg.get("id")
            err_id = raw_id if _is_valid_request_id(raw_id) else None
            self.transport.send_error(
                err_id, JSONRPC_INVALID_REQUEST, "Invalid Request: 'method' must be a string."
            )
            return

        is_request = "id" in msg
        req_id = msg.get("id")
        if is_request and not _is_valid_request_id(req_id):
            self.transport.send_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string or integer.",
            )
            return

        raw_params = msg.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            if is_request:
                assert isinstance(req_id, (str, int))
                self.transport.send_error(
                    req_id,
                    JSONRPC_INVALID_PARAMS,
                    "Invalid params: expected an object.",
                )
            return

        if not is_request:
            if method == "session/cancel":
                self.handle_session_cancel(params)
            return

        assert isinstance(req_id, (str, int))
        try:
            if method == "initialize":
                self.transport.send_response(req_id, self.handle_initialize(params))
            elif method == "session/new":
                self.transport.send_response(req_id, self.handle_session_new(params))
            elif method == "session/load":
                self.transport.send_response(req_id, self.handle_session_load(params))
            elif method == "session/set_config_option":
                self.transport.send_response(req_id, self.handle_session_set_config_option(params))
            elif method == "session/set_model":
                self.transport.send_response(req_id, self.handle_session_set_model(params))
            elif method == "session/set_mode":
                self.transport.send_response(req_id, self.handle_session_set_mode(params))
            elif method == "session/close":
                self.transport.send_response(req_id, self.handle_session_close(params))
            elif method == "session/prompt":
                self._start_prompt_turn(req_id, params)
            else:
                self.transport.send_error(
                    req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}"
                )
        except JsonRpcError as exc:
            self.transport.send_error(req_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            self.transport.send_error(req_id, JSONRPC_INTERNAL_ERROR, str(exc))

    def shutdown(self) -> None:
        """Closes transport and tears down all active ACP sessions."""
        self.transport.close()
        with self._sessions_lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.close()

    def serve_forever(self) -> None:
        """Reads newline-delimited JSON-RPC 2.0 frames until EOF, then cleans up."""
        try:
            while True:
                line = self.transport.read_next_line()
                if line is None:
                    break
                if not line.strip():
                    continue
                self._dispatch_message(line)
        finally:
            self.shutdown()
