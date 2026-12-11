"""JSON-RPC 2.0 transport, protocol constants, and ACP payload sanitizers."""

from __future__ import annotations

import json
import sys
import threading
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TextIO, runtime_checkable

from core.defaults import load_defaults
from core.protocols import ModelCancelledError
from core.types import (
    ContentPart,
    MessageContent,
    build_image_part_from_base64,
    describe_image_part,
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
DEFAULT_ACP_TERMINAL_CLEANUP_TIMEOUT: float = float(_DEFAULTS["acp_terminal_cleanup_timeout"])
DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES: int = int(_DEFAULTS["acp_subagent_progress_max_lines"])
ACP_USAGE_COST_CURRENCY: str = str(_DEFAULTS["acp_usage_cost_currency"])
DEFAULT_ACP_SESSION_LIST_LIMIT: int = int(_DEFAULTS["acp_session_list_limit"])
DEFAULT_ACP_SESSION_SCAN_LIMIT: int = int(_DEFAULTS["acp_session_scan_limit"])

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


@runtime_checkable
class AcpTransport(Protocol):
    """Minimal bidirectional JSON-RPC transport protocol for ACP environments and sessions."""

    @property
    def closed(self) -> bool: ...

    def send_notification(self, method: str, params: Mapping[str, Any] | None = None) -> None: ...

    def send_request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> Any: ...

    def cancel_pending_for_session(self, session_id: str) -> None: ...


def _is_valid_request_id(value: Any) -> bool:
    """ACP/JSON-RPC request IDs must be string or integer (never bool or null)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (str, int))


def _tool_kind(tool_name: str) -> str:
    """Maps an internal tool name to its ACP tool kind category."""
    return _TOOL_KIND_MAP.get(tool_name, "other")


def _extract_reasoning_text(extra_fields: Mapping[str, Any] | None) -> str:
    """Extracts human-readable reasoning text from opaque assistant replay fields."""
    if not extra_fields:
        return ""
    for key in ("reasoning_content", "reasoning"):
        val = extra_fields.get(key)
        if isinstance(val, str) and val:
            return val
    rd = extra_fields.get("reasoning_details")
    if not isinstance(rd, list):
        return ""
    parts: list[str] = []
    for item in rd:
        if not isinstance(item, Mapping):
            continue
        for key in ("text", "summary"):
            val = item.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
    return "".join(parts)


def _tool_locations(
    tool_name: str,
    args: Any,
    *,
    workspace_dir: Path | None = None,
) -> list[dict[str, Any]] | None:
    """Extracts ACP ToolCallLocation entries from file-oriented tool arguments."""
    if not isinstance(args, Mapping):
        return None
    raw_path = args.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    if tool_name not in ("read_file", "write_file", "edit_file", "grep", "glob"):
        return None
    clean_path = raw_path.strip()
    if workspace_dir is not None:
        candidate = Path(clean_path).expanduser()
        if not candidate.is_absolute():
            candidate = workspace_dir / candidate
        try:
            resolved_path = str(candidate.resolve())
        except OSError:
            resolved_path = str(candidate)
    else:
        resolved_path = clean_path
    loc: dict[str, Any] = {"path": resolved_path}
    start_line = args.get("start_line")
    if isinstance(start_line, int) and not isinstance(start_line, bool) and start_line >= 1:
        loc["line"] = start_line
    return [loc]


def _extract_kv_pairs(raw: Any, field_name: str, server_name: str) -> list[tuple[Any, Any]]:
    """Extracts raw (key, value) pairs from an ACP object or [{name, value}] array."""
    if isinstance(raw, Mapping):
        return list(raw.items())
    if not isinstance(raw, list):
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"mcpServers['{server_name}'].{field_name} must be an array or object.",
        )
    items: list[tuple[Any, Any]] = []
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
    return items


def _normalize_kv_entries(raw: Any, field_name: str, server_name: str) -> dict[str, str]:
    """Normalizes ACP [{name, value}] arrays or {k: v} dicts into a plain string dict."""
    if raw is None:
        return {}
    out: dict[str, str] = {}
    for raw_k, raw_v in _extract_kv_pairs(raw, field_name, server_name):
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


def _sanitize_http_mcp_server(
    name: str, entry: Mapping[str, Any], server_type: str
) -> dict[str, Any]:
    """Validates and normalizes an HTTP/SSE ACP MCP server entry."""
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
    return spec


def _sanitize_stdio_mcp_server(name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """Validates and normalizes a stdio ACP MCP server entry."""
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
    spec: dict[str, Any] = {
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
    return spec


def _sanitize_single_mcp_server(
    idx: int, entry: Any, seen_names: Mapping[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """Validates a single entry from ACP ``mcpServers`` and returns ``(name, spec)``."""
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
    if name in seen_names:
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
        return name, _sanitize_http_mcp_server(name, entry, server_type)
    if server_type not in ("", "stdio"):
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"MCP server '{name}' has unsupported transport type '{raw_type}'.",
        )
    return name, _sanitize_stdio_mcp_server(name, entry)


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
        name, spec = _sanitize_single_mcp_server(idx, entry, result)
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


def _image_part_to_acp_block(part_dict: dict[str, Any]) -> dict[str, Any]:
    """Converts a single internal image part dict into an ACP ``image`` or ``text`` block."""
    img_obj = part_dict.get("image_url")
    url = img_obj.get("url") if isinstance(img_obj, Mapping) else None
    if isinstance(url, str):
        parsed = parse_image_data_uri(url)
        if parsed is not None:
            mime, clean_b64, _ = parsed
            return {"type": "image", "data": clean_b64, "mimeType": mime}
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
                return {"type": "image", "data": clean_b64, "mimeType": mime}
        except ValueError:
            pass
    return {"type": "text", "text": describe_image_part(part_dict)}


def _part_to_acp_block(part: Any) -> dict[str, Any] | None:
    """Converts one internal message content part into an ACP content block."""
    if isinstance(part, str):
        return {"type": "text", "text": part} if part else None
    if not isinstance(part, Mapping):
        return None
    if is_image_part(dict(part)):
        return _image_part_to_acp_block(dict(part))
    if part.get("type", "text") == "text":
        text = part.get("text")
        if isinstance(text, str) and text:
            return {"type": "text", "text": text}
    return None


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
        block = _part_to_acp_block(part)
        if block is not None:
            blocks.append(block)
    return blocks


def _text_block_to_str(block: Mapping[str, Any], idx: int) -> str:
    text = block.get("text")
    if not isinstance(text, str):
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid prompt[{idx}]: 'text' block requires a string 'text' field.",
        )
    return text


def _resource_block_to_text(block: Mapping[str, Any], idx: int) -> str:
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
        return f"{header}{res_text}"
    if isinstance(res.get("blob"), str):
        mime = str(res.get("mimeType") or "application/octet-stream")
        label = uri or "embedded"
        return f"[Binary resource: {label} ({mime})]"
    raise JsonRpcError(
        JSONRPC_INVALID_PARAMS,
        f"Invalid prompt[{idx}]: 'resource' must include 'text' or 'blob'.",
    )


def _resource_link_block_to_text(block: Mapping[str, Any], idx: int) -> str:
    uri = block.get("uri")
    if not isinstance(uri, str) or not uri.strip():
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid prompt[{idx}]: 'resource_link' requires a non-empty 'uri'.",
        )
    name = str(block.get("name") or uri).strip()
    desc = block.get("description")
    suffix = f" - {desc}" if isinstance(desc, str) and desc.strip() else ""
    return f"[Resource link: {name} ({uri.strip()}){suffix}]"


def _flush_pending_prompt_text(parts: list[ContentPart], pending_texts: list[str]) -> None:
    if not pending_texts:
        return
    combined = "\n\n".join(segment for segment in pending_texts if segment)
    pending_texts.clear()
    if combined:
        parts.append({"type": "text", "text": combined})


def _finalize_prompt_content(
    parts: list[ContentPart], pending_texts: list[str], has_image: bool
) -> MessageContent:
    if not has_image:
        combined = "\n\n".join(segment for segment in pending_texts if segment)
        if not combined.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'prompt': prompt content cannot be empty.",
            )
        return combined

    _flush_pending_prompt_text(parts, pending_texts)
    if not parts:
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            "Invalid 'prompt': prompt content cannot be empty.",
        )
    return parts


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

    text_converters = {
        "text": _text_block_to_str,
        "resource": _resource_block_to_text,
        "resource_link": _resource_link_block_to_text,
    }

    for idx, block in enumerate(prompt):
        if not isinstance(block, Mapping):
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Invalid prompt[{idx}]: expected a content block object.",
            )
        block_type = block.get("type")
        if block_type == "image":
            _flush_pending_prompt_text(parts, pending_texts)
            parts.append(_parse_acp_image_block(block, idx))
            has_image = True
            continue
        converter = text_converters.get(str(block_type)) if isinstance(block_type, str) else None
        if converter is None:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Unsupported prompt[{idx}] content block type: {block_type!r}.",
            )
        segment = converter(block, idx)
        if segment:
            pending_texts.append(segment)

    return _finalize_prompt_content(parts, pending_texts, has_image)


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
    def max_message_bytes(self) -> int:
        return self._max_message_bytes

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
