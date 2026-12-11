"""Zero-dependency Agent Client Protocol (ACP) stdio server adapter.

Implements newline-delimited JSON-RPC 2.0 over ``stdin``/``stdout`` on top of
:class:`~core.harness.Harness`, :class:`~core.loop.AgentLoop`,
:class:`~core.environment.GuardedEnvironment`, and the streaming/cancellation
protocols (:class:`~core.protocols.StreamingModel`,
:class:`~core.protocols.CancellableModel`) while keeping ``AgentLoop``
completely protocol-agnostic.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from core import __version__ as _PACKAGE_VERSION
from core.commands import resolve_slash_input, split_slash_input
from core.config import normalize_cache_ttl, normalize_reasoning_effort
from core.defaults import load_defaults
from core.editing import apply_text_edit, apply_text_edits
from core.environment import Environment, GuardedEnvironment
from core.hooks import POST_TOOL, PRE_TOOL, HookContext, HookDecision, HookOutcome
from core.interactive import format_model_desc, render_context_breakdown
from core.loop import AgentLoop
from core.memory import Memory
from core.model import NonRetryableModelError, RateLimitError
from core.protocols import (
    CacheAwareModel,
    CancellableModel,
    Model,
    ModelCancelledError,
    ReasoningAwareModel,
    StreamingModel,
)
from core.session import (
    TurnContinuationState,
    extract_finish_tool_output,
    find_recent_sessions,
    load_session,
)
from core.skills import resolve_skill_command
from core.subagents import SubagentTool, resolve_subagent_command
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
    build_multimodal_content,
    describe_image_part,
    extract_text,
    is_image_part,
    normalize_image_part,
    parse_image_data_uri,
    render_content_text,
)
from core.usage import TokenUsage, extract_usage_cost, normalize_usage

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

_CACHE_TTL_OPTIONS: tuple[dict[str, str], ...] = (
    {
        "value": "5m",
        "name": "5 Minutes",
        "description": "Standard ephemeral prompt cache TTL",
    },
    {
        "value": "1h",
        "name": "1 Hour",
        "description": "Extended prompt cache TTL",
    },
    {
        "value": "off",
        "name": "Off",
        "description": "Disable prompt caching",
    },
)

_ACP_BUILTIN_COMMANDS: tuple[dict[str, Any], ...] = (
    {
        "name": "compact",
        "description": "Manually collapse older observations to free context",
    },
    {
        "name": "undo",
        "description": "Revert workspace changes from the last agent turn",
    },
    {
        "name": "status",
        "description": "Show context window size, message breakdown, and budget",
    },
    {
        "name": "new",
        "description": "Clear conversation history while keeping workspace files",
    },
    {
        "name": "skill",
        "description": "Show available skills or activate one into conversation",
        "input": {"hint": "<name> [task]"},
    },
    {
        "name": "agent",
        "description": "Show available subagents or delegate a task to one",
        "input": {"hint": "<name> <task>"},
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

    def write_file(self, rel_path: str, content: str) -> None:
        path = self._inner.resolve_path(rel_path)
        if path.is_dir():
            raise IsADirectoryError(f"Target path is a directory: {rel_path}")
        if not self._fs_write:
            self._inner.write_file(rel_path, content)
            return
        old_text: str | None = None
        if path.is_file():
            if self._fs_read:
                try:
                    old_text = self._read_text_via_client(path)
                except ModelCancelledError:
                    raise
                except Exception:
                    old_text = None
            if old_text is None:
                try:
                    old_text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    old_text = None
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

    def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
        if not self._terminal:
            return self._inner.execute_bash(command, timeout=timeout)

        terminal_id: str | None = None
        try:
            self._check_cancelled()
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
            if self._on_terminal_created is not None:
                try:
                    self._on_terminal_created(terminal_id)
                except Exception:
                    pass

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
                    exit_code = raw_code
                elif exit_status.get("signal"):
                    exit_code = 1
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
            if terminal_id is not None and not self._transport.closed:
                try:
                    self._transport.send_request(
                        "terminal/release",
                        {"sessionId": self._session_id, "terminalId": terminal_id},
                        session_id=self._session_id,
                        timeout=self._terminal_cleanup_timeout,
                    )
                except Exception:
                    pass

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
        require_finish_tool: bool = False,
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
        self.require_finish_tool = bool(require_finish_tool)

        self.lock = threading.RLock()
        self.cancel_event = threading.Event()
        self.turn_thread: threading.Thread | None = None
        self.turn_active = False
        self.closed = False
        self.title: str | None = None
        self.updated_at: float = time.time()
        self.active_model_spec: str | None = None

        self.always_allow_actions: set[str] = set()
        self.always_reject_actions: set[str] = set()

        self._tool_local = threading.local()
        self._step_announced_tools: set[str] = set()
        self._step_completed_tools: set[str] = set()
        self._stream_tool_ids: dict[int, str] = {}
        self._stream_tool_names: dict[int, str] = {}
        self._stream_emitted_text = False
        self._stream_emitted_reasoning = False
        self._active_subagent_call_id: str | None = None
        self._subagent_progress_lines: list[str] = []
        self._tool_exit_codes: dict[str, int] = {}
        self._prior_models_cost_usd: float = 0.0
        self._prior_models_has_cost: bool = False
        self._reported_cost_usd: float = 0.0
        self._has_reported_cost: bool = False
        self._cost_offset_usd: float = 0.0
        self._cost_cleared_until_next_report: bool = False

        self._install_hooks()

    def _install_hooks(self) -> None:
        hooks = getattr(self.loop, "hooks", None)
        if hooks is not None:
            hooks.register(_AcpToolHook("acp_pre_tool_notify", PRE_TOOL, self._on_pre_tool))
            hooks.register(_AcpToolHook("acp_post_tool_notify", POST_TOOL, self._on_post_tool))
        tools_reg = getattr(self.loop, "tools", None)
        subagent_tool = tools_reg.get("subagent") if tools_reg is not None else None
        if isinstance(subagent_tool, SubagentTool):
            subagent_tool.on_step = self._on_subagent_step

    def _config_workspace(self) -> Path:
        getter = getattr(self.harness, "_config_workspace", None)
        if callable(getter):
            try:
                ws = getter(self.cwd)
                if isinstance(ws, Path):
                    return ws
            except Exception:
                pass
        return self.cwd

    def _discover_commands(self) -> dict[str, Any]:
        discover = getattr(self.harness, "_discover_commands", None)
        if callable(discover):
            try:
                res = discover(self._config_workspace())
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return {}

    def _discover_skills(self) -> dict[str, Any]:
        discover = getattr(self.harness, "_discover_skills", None)
        if callable(discover):
            try:
                res = discover(self._config_workspace(), path_base=self.env.workspace_dir)
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return {}

    def _discover_subagents(self) -> dict[str, Any]:
        discover = getattr(self.harness, "_discover_subagents", None)
        if callable(discover):
            try:
                res = discover(self._config_workspace())
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return {}

    def build_available_commands(self) -> list[dict[str, Any]]:
        """Builds the ACP ``availableCommands`` list for built-in, custom, and skill commands."""
        entries: list[dict[str, Any]] = [dict(cmd) for cmd in _ACP_BUILTIN_COMMANDS]
        seen = {str(cmd["name"]) for cmd in entries}

        for cmd_name, cmd in sorted(self._discover_commands().items()):
            clean = str(cmd_name).strip()
            if not clean or any(ch.isspace() for ch in clean) or clean in seen:
                continue
            seen.add(clean)
            desc = str(getattr(cmd, "description", "") or clean)
            scope = str(getattr(cmd, "scope", "") or "")
            label = f"[{scope}] {desc}" if scope else desc
            entries.append(
                {
                    "name": clean,
                    "description": label,
                    "input": {"hint": "optional arguments"},
                }
            )

        for skill_name, skill in sorted(self._discover_skills().items()):
            clean = str(skill_name).strip()
            if not clean or any(ch.isspace() for ch in clean) or clean in seen:
                continue
            seen.add(clean)
            desc = str(getattr(skill, "description", "") or clean)
            scope = str(getattr(skill, "scope", "") or "")
            label = f"[{scope}] {desc}" if scope else desc
            entries.append(
                {
                    "name": clean,
                    "description": label,
                    "input": {"hint": "optional task or instructions"},
                }
            )
        return entries

    def emit_available_commands(self) -> None:
        """Emits an ACP ``available_commands_update`` notification for this session."""
        self.emit_update(
            {
                "sessionUpdate": "available_commands_update",
                "availableCommands": self.build_available_commands(),
            }
        )

    def _tool_stack(self) -> list[_ActiveToolContext]:
        stack = getattr(self._tool_local, "stack", None)
        if not isinstance(stack, list):
            stack = []
            self._tool_local.stack = stack
        return stack

    def _current_tool(self) -> _ActiveToolContext | None:
        stack = self._tool_stack()
        return stack[-1] if stack else None

    def _on_terminal_created(self, terminal_id: str) -> None:
        active = self._current_tool()
        if active is None or active.tool_name != "bash":
            return
        self.emit_update(
            {
                "sessionUpdate": "tool_call_update",
                "toolCallId": active.tool_call_id,
                "content": [{"type": "terminal", "terminalId": terminal_id}],
            }
        )

    def _on_subagent_step(self, agent_name: str, step_trace: StepTrace) -> None:
        tool_calls = step_trace.model_response.get("tool_calls") or []
        if not tool_calls:
            return
        new_lines: list[str] = []
        for call in tool_calls:
            if not isinstance(call, Mapping):
                continue
            summary = _format_action_summary(
                str(call.get("name", "")), call.get("arguments", {}), color=False
            )
            new_lines.append(f"↳ [{agent_name}] {summary}")
        if not new_lines:
            return

        with self.lock:
            parent_call_id = self._active_subagent_call_id
            if parent_call_id is not None:
                self._subagent_progress_lines.extend(new_lines)
                if len(self._subagent_progress_lines) > DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES:
                    overflow = (
                        len(self._subagent_progress_lines) - DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES
                    )
                    del self._subagent_progress_lines[:overflow]
                progress_text = "\n".join(self._subagent_progress_lines)
            else:
                progress_text = ""

        if parent_call_id is not None:
            self.emit_update(
                {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": parent_call_id,
                    "status": "in_progress",
                    "content": [
                        {
                            "type": "content",
                            "content": {"type": "text", "text": progress_text},
                        }
                    ],
                }
            )
            return

        self.emit_update(
            {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": "\n".join(new_lines) + "\n"},
            }
        )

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

    def emit_session_info_update(self) -> None:
        """Emits an ACP ``session_info_update`` notification with title and ``updatedAt``."""
        self.emit_update(
            {
                "sessionUpdate": "session_info_update",
                "title": self.title,
                "updatedAt": datetime.fromtimestamp(self.updated_at, tz=timezone.utc).isoformat(),
            }
        )

    def _current_model_cost(self) -> tuple[bool, float]:
        c_stats = self.harness.get_cache_stats() if hasattr(self.harness, "get_cache_stats") else {}
        if isinstance(c_stats, Mapping) and "total_cost_usd" in c_stats:
            raw_cost = c_stats.get("total_cost_usd")
            if (
                isinstance(raw_cost, (int, float))
                and not isinstance(raw_cost, bool)
                and math.isfinite(raw_cost)
                and raw_cost >= 0.0
            ):
                return True, float(raw_cost)
        if self._has_reported_cost:
            return True, self._reported_cost_usd
        return False, 0.0

    def _raw_session_cost(self) -> tuple[bool, float]:
        has_cur, cur_cost = self._current_model_cost()
        if not (self._prior_models_has_cost or has_cur):
            return False, 0.0
        total = (self._prior_models_cost_usd if self._prior_models_has_cost else 0.0) + cur_cost
        return True, total

    def _session_cost_usd(self) -> float | None:
        has_cost, raw_total = self._raw_session_cost()
        if not has_cost:
            return None
        net = max(0.0, raw_total - self._cost_offset_usd)
        if self._cost_cleared_until_next_report and net <= 0.0:
            return None
        return round(net, 8)

    def _record_step_cost(
        self,
        model: Model,
        step_usage: Any,
        *,
        subagent_tool: Any = None,
        sub_cost_before: float = 0.0,
    ) -> None:
        reported = False
        if not isinstance(model, CacheAwareModel):
            cost = extract_usage_cost(step_usage if isinstance(step_usage, Mapping) else None)
            if cost is None:
                cost = extract_usage_cost(getattr(model, "last_usage", None))
            if cost is not None:
                self._has_reported_cost = True
                self._reported_cost_usd += cost
                reported = True
            if subagent_tool is not None and getattr(subagent_tool, "has_reported_cost", False):
                sub_after = float(getattr(subagent_tool, "total_cost_usd", 0.0) or 0.0)
                sub_delta = max(0.0, sub_after - sub_cost_before)
                if sub_delta > 0.0 or not self._has_reported_cost:
                    self._has_reported_cost = True
                    self._reported_cost_usd += sub_delta
                    reported = True
        else:
            has_cur, cur_cost = self._current_model_cost()
            if has_cur and (cur_cost > self._cost_offset_usd or step_usage):
                reported = True
        if reported:
            self._cost_cleared_until_next_report = False

    def emit_usage_update(self) -> None:
        """Emits an ACP ``usage_update`` notification with context occupancy and limit."""
        used = max(0, int(self.memory.estimated_tokens() or 0))
        size = max(0, int(self.memory.max_context_tokens or 0))
        if size <= 0:
            return
        payload: dict[str, Any] = {
            "sessionUpdate": "usage_update",
            "used": used,
            "size": size,
        }
        cost_usd = self._session_cost_usd()
        if cost_usd is not None:
            payload["cost"] = {"amount": cost_usd, "currency": ACP_USAGE_COST_CURRENCY}
        self.emit_update(payload)

    def _on_pre_tool(self, ctx: HookContext) -> HookDecision | None:
        call = ctx.tool_call
        raw_call_id = call.id if call is not None and call.id else f"call_{uuid.uuid4().hex[:8]}"
        stack = self._tool_stack()
        is_child = bool(stack)
        call_id = f"{stack[-1].tool_call_id}:{raw_call_id}" if is_child else raw_call_id
        args = dict(ctx.tool_args) if ctx.tool_args is not None else {}
        title = _format_action_summary(ctx.tool_name, args, color=False)
        kind = _tool_kind(ctx.tool_name)
        locations = _tool_locations(ctx.tool_name, args)

        diff_path: str | None = None
        old_text: str | None = None
        if ctx.tool_name in ("edit_file", "write_file"):
            raw_path = args.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                diff_path, old_text = _read_workspace_file_state(self.env, raw_path.strip())

        stack.append(
            _ActiveToolContext(
                tool_call_id=call_id,
                tool_name=ctx.tool_name,
                title=title,
                kind=kind,
                raw_input=args,
                diff_path=diff_path,
                old_text=old_text,
                is_child=is_child,
            )
        )

        already_announced = False
        if not is_child:
            with self.lock:
                already_announced = call_id in self._step_announced_tools
                self._step_announced_tools.add(call_id)
                if ctx.tool_name == "subagent":
                    self._active_subagent_call_id = call_id
                    self._subagent_progress_lines.clear()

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
        stack = self._tool_stack()
        active: _ActiveToolContext | None = stack.pop() if stack else None
        if active is not None:
            call_id = active.tool_call_id
        elif call is not None and call.id:
            call_id = call.id
        else:
            call_id = f"call_{uuid.uuid4().hex[:8]}"

        exit_code = int(ctx.exit_code or 0)
        if active is None or not active.is_child:
            with self.lock:
                self._step_completed_tools.add(call_id)
                self._tool_exit_codes[call_id] = exit_code
                if (
                    active is not None
                    and active.tool_name == "subagent"
                    and self._active_subagent_call_id == call_id
                ):
                    self._active_subagent_call_id = None
                    self._subagent_progress_lines.clear()

        status = "completed" if exit_code == 0 else "failed"
        output = ctx.output or ""
        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": call_id,
            "status": status,
            "rawOutput": {"output": output, "exitCode": exit_code},
        }
        content_blocks: list[dict[str, Any]] = []
        if (
            exit_code == 0
            and active is not None
            and active.tool_name in ("edit_file", "write_file")
            and active.diff_path is not None
        ):
            inner_env = getattr(self.env, "_inner", self.env)
            client_diff = (
                inner_env.pop_last_diff(active.diff_path)
                if isinstance(inner_env, AcpClientEnvironment)
                else None
            )
            if client_diff is not None:
                diff_old, new_text = client_diff
            else:
                diff_old = active.old_text
                new_text = None
                if active.tool_name == "write_file":
                    raw_content = active.raw_input.get("content")
                    if isinstance(raw_content, str):
                        new_text = raw_content
                if new_text is None:
                    raw_path = active.raw_input.get("path")
                    if isinstance(raw_path, str) and raw_path.strip():
                        _, new_text = _read_workspace_file_state(self.env, raw_path.strip())
            if new_text is not None:
                content_blocks.append(
                    {
                        "type": "diff",
                        "path": active.diff_path,
                        "oldText": diff_old,
                        "newText": new_text,
                    }
                )
        if output:
            content_blocks.append(
                {
                    "type": "content",
                    "content": {"type": "text", "text": output},
                }
            )
        if content_blocks:
            update["content"] = content_blocks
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

        active = self._current_tool()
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
        self._tool_stack().clear()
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
            else:
                finish_output = extract_finish_tool_output(step_trace)
                if finish_output:
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": finish_output},
                        }
                    )

    @staticmethod
    def _build_prompt_response(
        stop_reason: str,
        turn_usage: TokenUsage,
        subagent_tool: Any,
        sub_start: TokenUsage | None,
    ) -> dict[str, Any]:
        """Builds the ACP ``session/prompt`` response with optional turn token usage."""
        total_usage = turn_usage
        sub_end = getattr(subagent_tool, "total_usage", None) if subagent_tool is not None else None
        if sub_start is not None and isinstance(sub_end, TokenUsage):
            total_usage = total_usage + TokenUsage(
                prompt_tokens=max(0, sub_end.prompt_tokens - sub_start.prompt_tokens),
                completion_tokens=max(0, sub_end.completion_tokens - sub_start.completion_tokens),
                cached_tokens=max(0, sub_end.cached_tokens - sub_start.cached_tokens),
            )

        result: dict[str, Any] = {"stopReason": stop_reason}
        if (
            total_usage.prompt_tokens > 0
            or total_usage.completion_tokens > 0
            or total_usage.cached_tokens > 0
        ):
            usage_payload: dict[str, int] = {
                "inputTokens": total_usage.prompt_tokens,
                "outputTokens": total_usage.completion_tokens,
                "totalTokens": total_usage.prompt_tokens + total_usage.completion_tokens,
            }
            if total_usage.cached_tokens > 0:
                usage_payload["cachedReadTokens"] = total_usage.cached_tokens
            result["usage"] = usage_payload
        return result

    def _emit_local_reply(
        self,
        prompt_content: MessageContent,
        reply: str,
        *,
        emit_usage: bool = True,
    ) -> tuple[bool, MessageContent]:
        self.emit_update(
            {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
        )
        if emit_usage:
            self.emit_usage_update()
        return True, prompt_content

    @staticmethod
    def _with_extra_images(prompt_text: str, extra_images: Sequence[ContentPart]) -> MessageContent:
        return build_multimodal_content(prompt_text, extra_images) if extra_images else prompt_text

    def _resolve_prompt_slash_command(
        self, prompt_content: MessageContent
    ) -> tuple[bool, MessageContent]:
        """Handles local ACP slash commands and expands custom commands / skills.

        Returns ``(handled_locally, effective_prompt_content)``. Unknown leading
        slash tokens (such as file paths like ``/Users/...``) pass through
        unchanged so normal prompts are never rejected.
        """
        raw_text = (
            prompt_content if isinstance(prompt_content, str) else extract_text(prompt_content)
        )
        stripped = raw_text.strip()
        if not stripped.startswith("/"):
            return False, prompt_content

        key, args = split_slash_input(stripped)
        if not key:
            return False, prompt_content

        has_args = bool(args.strip())
        extra_images = (
            [
                part
                for part in prompt_content
                if isinstance(part, Mapping) and is_image_part(dict(part))
            ]
            if isinstance(prompt_content, list)
            else []
        )

        if not has_args and key == "compact":
            before = self.memory.estimated_tokens()
            compacted = self.memory.compact_if_needed(force=True)
            after = self.memory.estimated_tokens()
            reply = (
                f"Compaction applied: freed ~{before - after:,} tokens "
                f"(~{before:,} -> ~{after:,} tokens)."
                if compacted
                else "No older observations eligible for compaction at this time."
            )
            return self._emit_local_reply(prompt_content, reply)

        if not has_args and key == "undo":
            if self.harness.get_permission_mode() == "read-only":
                reply = "Workspace is read-only; /undo is not permitted."
            elif self.harness.checkpoint_manager is None:
                reply = (
                    "Undo checkpoints are disabled in sandbox mode."
                    if getattr(self.harness, "sandbox", False) is True
                    else "No workspace checkpoints available."
                )
            else:
                reply = self.harness.undo().message
            return self._emit_local_reply(prompt_content, reply)

        if not has_args and key in ("status", "context"):
            lines = render_context_breakdown(
                self.memory.stats(),
                self.harness.get_reasoning_effort(),
                self.harness.get_cache_stats(),
            )
            return self._emit_local_reply(prompt_content, "\n".join(lines))

        if not has_args and key in ("new", "reset"):
            self.memory.reset()
            self.title = None
            self.updated_at = time.time()
            with self.lock:
                self._tool_exit_codes.clear()
            has_cost, raw_total = self._raw_session_cost()
            if has_cost:
                self._cost_offset_usd = raw_total
                self._cost_cleared_until_next_report = True
            res = self._emit_local_reply(
                prompt_content,
                "Started a fresh conversation context (workspace files preserved).",
            )
            self.emit_session_info_update()
            return res

        if key in ("skill", "skills"):
            outcome = resolve_skill_command(stripped, self._discover_skills())
            if outcome.action == "skip" or outcome.prompt is None:
                return self._emit_local_reply(prompt_content, outcome.message, emit_usage=False)
            return False, self._with_extra_images(outcome.prompt, extra_images)

        if key in ("agent", "agents", "subagent", "subagents"):
            outcome = resolve_subagent_command(stripped, self._discover_subagents())
            if outcome.action == "skip" or outcome.prompt is None:
                return self._emit_local_reply(prompt_content, outcome.message, emit_usage=False)
            return False, self._with_extra_images(outcome.prompt, extra_images)

        slash_outcome = resolve_slash_input(
            stripped,
            self._discover_commands(),
            self._discover_skills(),
            allow_skills=True,
        )
        if not slash_outcome.is_error and slash_outcome.prompt is not None:
            return False, self._with_extra_images(slash_outcome.prompt, extra_images)

        return False, prompt_content

    def run_prompt_turn(self, prompt_content: MessageContent) -> dict[str, Any]:
        """Executes one multi-step ``session/prompt`` turn and returns ``{stopReason, usage?}``."""
        self.updated_at = time.time()
        raw_label = extract_text(prompt_content) or render_content_text(prompt_content)
        handled_locally, effective_prompt = self._resolve_prompt_slash_command(prompt_content)
        if handled_locally:
            self.updated_at = time.time()
            return {"stopReason": "end_turn"}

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

        title_assigned = False
        if self.title is None and raw_label.strip():
            self.title = raw_label.strip()[:60]
            title_assigned = True
        if self.harness.checkpoint_manager is not None:
            label_text = extract_text(effective_prompt) or render_content_text(effective_prompt)
            self.harness.checkpoint_manager.create(
                label=label_text.strip()[:60],
                memory_len=len(self.memory.messages),
                modified_files=frozenset(self.memory.modified_files),
            )
        self.memory.add_user(effective_prompt)

        model: Model = self.harness.model
        use_stream = bool(getattr(self.harness, "stream", True)) and isinstance(
            model, StreamingModel
        )
        prev_on_stream = getattr(self.loop, "on_stream", None)

        if isinstance(model, CancellableModel):
            model.set_cancel_probe(self.cancel_event.is_set)

        turn_start = self.step_index
        stop_reason = "end_turn"
        turn_usage = TokenUsage()
        continuation = TurnContinuationState(require_finish_tool=self.require_finish_tool)
        tools_reg = getattr(self.loop, "tools", None)
        subagent_tool = tools_reg.get("subagent") if tools_reg is not None else None
        raw_sub_start = (
            getattr(subagent_tool, "total_usage", None) if subagent_tool is not None else None
        )
        sub_start = raw_sub_start if isinstance(raw_sub_start, TokenUsage) else None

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
                sub_cost_before = (
                    float(getattr(subagent_tool, "total_cost_usd", 0.0) or 0.0)
                    if subagent_tool is not None
                    else 0.0
                )

                self.loop.on_stream = self._on_stream_event if use_stream else None
                try:
                    is_finished, step_trace = self.loop.step(step_index=self.step_index)
                except ModelCancelledError:
                    self._flush_unclosed_step_tools()
                    self.memory.drop_incomplete_tool_turn()
                    self._record_step_cost(
                        model,
                        None,
                        subagent_tool=subagent_tool,
                        sub_cost_before=sub_cost_before,
                    )
                    self.emit_usage_update()
                    return self._build_prompt_response(
                        "cancelled", turn_usage, subagent_tool, sub_start
                    )
                finally:
                    self.loop.on_stream = prev_on_stream

                self._flush_unclosed_step_tools()
                self.tracer.record_step(step_trace)
                completed_step = self.step_index
                self.step_index += 1
                self._emit_non_streamed_step_text(step_trace)
                turn_usage = turn_usage + normalize_usage(getattr(step_trace, "usage", None))
                self._record_step_cost(
                    model,
                    getattr(step_trace, "usage", None),
                    subagent_tool=subagent_tool,
                    sub_cost_before=sub_cost_before,
                )
                self.emit_usage_update()
                if title_assigned:
                    self.updated_at = time.time()
                    self.emit_session_info_update()
                    title_assigned = False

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

                decision = continuation.evaluate(
                    is_finished=is_finished,
                    step_trace=step_trace,
                    completed_step=completed_step,
                    has_remaining_steps=(self.step_index - turn_start) < self.max_steps_per_turn,
                )
                if decision.action == "finished":
                    stop_reason = "end_turn"
                    break
                if decision.action == "max_steps":
                    stop_reason = "max_turn_requests"
                    break
                if decision.action == "stop_empty":
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": f"⚠️ {decision.message}\n"},
                        }
                    )
                    stop_reason = "end_turn"
                    break
                if decision.action == "stop_runaway":
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": decision.message},
                        }
                    )
                    stop_reason = "end_turn"
                    break
                if decision.action in ("nudge_empty", "nudge_runaway"):
                    prefix = "⚠️" if decision.action == "nudge_runaway" else "↪️"
                    self.emit_update(
                        {
                            "sessionUpdate": "agent_thought_chunk",
                            "content": {"type": "text", "text": f"{prefix} {decision.message}\n"},
                        }
                    )
                    self.memory.add_user(decision.nudge_prompt)
            else:
                stop_reason = "max_turn_requests"
        except (NonRetryableModelError, RateLimitError, TimeoutError, Exception) as exc:
            self._flush_unclosed_step_tools()
            self.memory.drop_incomplete_tool_turn()
            if self.cancel_event.is_set():
                self.emit_usage_update()
                return self._build_prompt_response(
                    "cancelled", turn_usage, subagent_tool, sub_start
                )
            raise JsonRpcError(ACP_SERVER_ERROR, f"Prompt execution failed: {exc}") from exc
        finally:
            self._tool_stack().clear()
            with self.lock:
                self._active_subagent_call_id = None
                self._subagent_progress_lines.clear()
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
            self.emit_usage_update()
        return self._build_prompt_response(stop_reason, turn_usage, subagent_tool, sub_start)

    def _model_capability_profile(self) -> tuple[bool, str | None, bool, str | None]:
        """Returns ``(supports_reasoning, reasoning_format, supports_cache, cache_strategy)``."""
        model = getattr(self.harness, "model", None)
        supports_reasoning = isinstance(model, ReasoningAwareModel)
        supports_cache = isinstance(model, CacheAwareModel)

        raw_rf = getattr(model, "reasoning_format", None)
        reasoning_format = (
            raw_rf.strip().lower() if isinstance(raw_rf, str) and raw_rf.strip() else None
        )
        raw_cs = getattr(model, "cache_strategy", None)
        cache_strategy = (
            raw_cs.strip().lower() if isinstance(raw_cs, str) and raw_cs.strip() else None
        )

        if reasoning_format is None or cache_strategy is None:
            provider_raw = getattr(model, "provider", None)
            registry = getattr(self.harness, "provider_registry", None)
            if isinstance(provider_raw, str) and isinstance(registry, Mapping):
                profile = registry.get(provider_raw.strip().lower())
                if isinstance(profile, Mapping):
                    if reasoning_format is None:
                        prof_rf = profile.get("reasoning_format")
                        if isinstance(prof_rf, str) and prof_rf.strip():
                            reasoning_format = prof_rf.strip().lower()
                    if cache_strategy is None:
                        prof_cs = profile.get("cache_strategy")
                        if isinstance(prof_cs, str) and prof_cs.strip():
                            cache_strategy = prof_cs.strip().lower()

        return supports_reasoning, reasoning_format, supports_cache, cache_strategy

    def _allowed_thought_values(
        self, supports_reasoning: bool, reasoning_format: str | None
    ) -> tuple[str, ...] | None:
        if not supports_reasoning or reasoning_format == "none":
            return None
        if reasoning_format in ("standard", "explicit_none"):
            return ("off", "low", "medium", "high")
        return tuple(opt["value"] for opt in _THOUGHT_LEVEL_OPTIONS)

    def _allowed_cache_values(
        self, supports_cache: bool, cache_strategy: str | None
    ) -> tuple[str, ...] | None:
        if not supports_cache or cache_strategy == "none":
            return None
        if cache_strategy in ("gateway_auto", "openai_breakpoint", "implicit"):
            return ("5m", "off")
        return tuple(opt["value"] for opt in _CACHE_TTL_OPTIONS)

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

        supports_reasoning, reasoning_format, supports_cache, cache_strategy = (
            self._model_capability_profile()
        )
        allowed_thoughts = self._allowed_thought_values(supports_reasoning, reasoning_format)
        allowed_cache = self._allowed_cache_values(supports_cache, cache_strategy)

        raw_effort = self.harness.get_reasoning_effort()
        current_effort = raw_effort if isinstance(raw_effort, str) and raw_effort else "off"
        effort_options: list[dict[str, str]] = []
        if allowed_thoughts is not None:
            allowed_thought_set = set(allowed_thoughts)
            effort_options = [
                dict(opt) for opt in _THOUGHT_LEVEL_OPTIONS if opt["value"] in allowed_thought_set
            ]
            if all(opt["value"] != current_effort for opt in effort_options):
                if current_effort.isdigit():
                    effort_options.append(
                        {
                            "value": current_effort,
                            "name": f"{current_effort} tokens",
                            "description": "Custom reasoning token budget",
                        }
                    )
                else:
                    current_effort = "high" if "high" in allowed_thought_set else "off"

        current_mode = self.harness.get_permission_mode()
        mode_options = [dict(opt) for opt in _PERMISSION_MODE_OPTIONS]

        cache_stats = (
            self.harness.get_cache_stats() if hasattr(self.harness, "get_cache_stats") else {}
        )
        raw_cache_ttl = (
            cache_stats.get("cache_ttl")
            if isinstance(cache_stats, Mapping)
            else getattr(self.harness, "cache_ttl", None)
        )
        current_cache_ttl = (
            raw_cache_ttl if isinstance(raw_cache_ttl, str) and raw_cache_ttl else "off"
        )
        cache_options: list[dict[str, str]] = []
        if allowed_cache is not None:
            allowed_cache_set = set(allowed_cache)
            cache_options = [
                dict(opt) for opt in _CACHE_TTL_OPTIONS if opt["value"] in allowed_cache_set
            ]
            if all(opt["value"] != current_cache_ttl for opt in cache_options):
                if current_cache_ttl not in ("5m", "1h", "off"):
                    cache_options.append(
                        {
                            "value": current_cache_ttl,
                            "name": current_cache_ttl,
                            "description": "Custom prompt cache TTL",
                        }
                    )
                else:
                    current_cache_ttl = "5m" if "5m" in allowed_cache_set else "off"

        config_options: list[dict[str, Any]] = [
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
            }
        ]
        if allowed_thoughts is not None:
            config_options.append(
                {
                    "id": "thought_level",
                    "name": "Effort",
                    "description": "Reasoning / thinking effort level",
                    "category": "thought_level",
                    "type": "select",
                    "currentValue": current_effort,
                    "options": effort_options,
                }
            )
        config_options.append(
            {
                "id": "mode",
                "name": "Permission Mode",
                "description": "Host execution permission policy",
                "category": "mode",
                "type": "select",
                "currentValue": current_mode,
                "options": mode_options,
            }
        )
        if allowed_cache is not None:
            config_options.append(
                {
                    "id": "cache_ttl",
                    "name": "Prompt Cache",
                    "description": "Prompt caching TTL duration",
                    "category": "cache_ttl",
                    "type": "select",
                    "currentValue": current_cache_ttl,
                    "options": cache_options,
                }
            )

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
            has_cost, cur_cost = self._current_model_cost()
            ok, msg, _ = self.harness.switch_model(value)
            if not ok:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, msg)
            self.active_model_spec = value
            if has_cost:
                self._prior_models_cost_usd += cur_cost
                self._prior_models_has_cost = True
                self._reported_cost_usd = 0.0
                self._has_reported_cost = False
            supports_reasoning, reasoning_format, supports_cache, cache_strategy = (
                self._model_capability_profile()
            )
            allowed_thoughts = self._allowed_thought_values(supports_reasoning, reasoning_format)
            cur_effort = self.harness.get_reasoning_effort()
            if (
                allowed_thoughts is not None
                and isinstance(cur_effort, str)
                and cur_effort
                and cur_effort not in allowed_thoughts
                and not cur_effort.isdigit()
            ):
                clamped_effort = "high" if "high" in allowed_thoughts else "off"
                self.harness.set_reasoning_effort(clamped_effort)
            allowed_cache = self._allowed_cache_values(supports_cache, cache_strategy)
            cur_cache_stats = (
                self.harness.get_cache_stats() if hasattr(self.harness, "get_cache_stats") else {}
            )
            cur_ttl = (
                cur_cache_stats.get("cache_ttl")
                if isinstance(cur_cache_stats, Mapping)
                else getattr(self.harness, "cache_ttl", None)
            )
            if (
                allowed_cache is not None
                and isinstance(cur_ttl, str)
                and cur_ttl not in allowed_cache
            ):
                clamped_ttl = "5m" if "5m" in allowed_cache else "off"
                self.harness.set_cache_ttl(clamped_ttl)
        elif config_id in ("thought_level", "reasoning", "effort"):
            supports_reasoning, reasoning_format, _, _ = self._model_capability_profile()
            allowed_thoughts = self._allowed_thought_values(supports_reasoning, reasoning_format)
            if allowed_thoughts is None:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    "Active model does not support configurable 'thought_level'.",
                )
            try:
                normalized_effort = normalize_reasoning_effort(value)
            except ValueError as exc:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
            canonical_effort = normalized_effort if normalized_effort is not None else "off"
            if canonical_effort not in allowed_thoughts and not canonical_effort.isdigit():
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Unsupported thought_level '{value}' for active model; allowed: {', '.join(allowed_thoughts)}.",
                )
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
        elif config_id in ("cache_ttl", "cache"):
            _, _, supports_cache, cache_strategy = self._model_capability_profile()
            allowed_cache = self._allowed_cache_values(supports_cache, cache_strategy)
            if allowed_cache is None:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    "Active model does not support configurable 'cache_ttl'.",
                )
            try:
                normalized_ttl = normalize_cache_ttl(value)
            except ValueError as exc:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
            canonical_ttl = normalized_ttl if normalized_ttl is not None else "off"
            if canonical_ttl not in allowed_cache:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    f"Unsupported cache_ttl '{value}' for active model; allowed: {', '.join(allowed_cache)}.",
                )
            try:
                self.harness.set_cache_ttl(value)
            except ValueError as exc:
                raise JsonRpcError(JSONRPC_INVALID_PARAMS, str(exc)) from exc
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
        if config_id == "model":
            self.emit_usage_update()
        return config_options

    def replay_history(
        self,
        messages: Sequence[Message],
        *,
        tool_exit_codes: Mapping[str, int] | None = None,
    ) -> None:
        """Replays persisted messages to the ACP client during ``session/load``."""
        with self.lock:
            merged_exit_codes: dict[str, int] = dict(self._tool_exit_codes)
        if tool_exit_codes:
            for k, v in tool_exit_codes.items():
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                    merged_exit_codes[k] = v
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
                    exit_code = merged_exit_codes.get(call.id)
                    if t_msg is None:
                        status = "failed"
                    elif exit_code is not None and exit_code != 0:
                        status = "failed"
                    else:
                        status = "completed"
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
                        raw_out: dict[str, Any] = {"output": t_text}
                        if exit_code is not None:
                            raw_out["exitCode"] = exit_code
                        update["rawOutput"] = raw_out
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
        require_finish = bool(getattr(harness, "require_finish_tool", False))
        env, _, memory, tracer, loop, run_dir = harness._setup_run(
            task_id=task_id,
            system_prompt=harness._default_system_prompt(),
            initial_instruction="",
            initial_files={},
            require_finish_tool=require_finish,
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
            require_finish_tool=require_finish,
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
                    on_terminal_created=session._on_terminal_created,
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
                "sessionCapabilities": {"close": {}, "fork": {}, "list": {}},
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

    def _resolve_persisted_session_meta(
        self,
        messages: Sequence[Message],
        meta: Mapping[str, Any],
        explicit_cwd: Path | None,
    ) -> tuple[Path, str, dict[str, int] | None]:
        """Extracts resolved workspace ``cwd``, title, and recorded tool exit codes."""
        target_cwd = explicit_cwd
        if target_cwd is None:
            meta_ws = meta.get("workspace")
            if isinstance(meta_ws, str) and meta_ws.strip() and Path(meta_ws).is_dir():
                target_cwd = Path(meta_ws).resolve()
            else:
                target_cwd = self._default_cwd

        task_meta = meta.get("task")
        loaded_title = (
            str(task_meta.get("instruction") or "").strip()
            if isinstance(task_meta, Mapping)
            else ""
        )
        if not loaded_title:
            for msg in messages:
                if msg.role == "user":
                    loaded_title = (extract_text(msg.content) or "").strip()
                    if loaded_title:
                        break

        raw_exit_codes = meta.get("tool_exit_codes")
        tool_exit_codes = (
            {
                k: v
                for k, v in raw_exit_codes.items()
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            }
            if isinstance(raw_exit_codes, Mapping)
            else None
        )
        return target_cwd, loaded_title, tool_exit_codes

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
        runs_dir = self._resolve_runs_dir(probe_cwd)

        messages, meta = load_session(
            runs_dir,
            explicit_cwd,
            session_id,
            search_limit=DEFAULT_ACP_SESSION_SCAN_LIMIT,
        )
        if not messages or meta.get("error"):
            raise JsonRpcError(
                ACP_SESSION_NOT_FOUND,
                str(meta.get("error") or f"Session '{session_id}' not found."),
            )

        target_cwd, loaded_title, tool_exit_codes = self._resolve_persisted_session_meta(
            messages, meta, explicit_cwd
        )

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
        if loaded_title:
            session.title = loaded_title[:60]
        if tool_exit_codes:
            with session.lock:
                session._tool_exit_codes.update(tool_exit_codes)
        with self._sessions_lock:
            self._sessions[session_id] = session

        session.replay_history(messages, tool_exit_codes=tool_exit_codes)
        return session.build_session_state()

    @staticmethod
    def _forked_title(base_title: str | None) -> str | None:
        if not base_title:
            return None
        clean = base_title.strip()
        if not clean:
            return None
        if clean.endswith(" (fork)"):
            return clean[:60]
        suffix = " (fork)"
        return f"{clean[: max(0, 60 - len(suffix))]}{suffix}"

    def _ensure_session_capacity(self) -> None:
        with self._sessions_lock:
            if len(self._sessions) >= self._max_sessions:
                raise JsonRpcError(
                    ACP_SERVER_ERROR,
                    f"Maximum active ACP sessions ({self._max_sessions}) reached.",
                )

    def _fork_active_session(
        self,
        existing: AcpSession,
        *,
        source_session_id: str,
        explicit_cwd: Path | None,
        mcp_servers: dict[str, dict[str, Any]],
        checkpoint_id: int | None,
    ) -> tuple[str, AcpSession]:
        with existing.lock:
            if existing.closed:
                raise JsonRpcError(
                    ACP_SESSION_NOT_FOUND, f"Session '{source_session_id}' is closed."
                )
            if existing.turn_active:
                raise JsonRpcError(
                    JSONRPC_INVALID_REQUEST,
                    f"Session '{source_session_id}' has an active prompt turn.",
                )
            messages = [copy.deepcopy(m) for m in existing.memory.get_messages()]
            modified_files = set(existing.memory.modified_files)
            calibrated_prompt = existing.memory._calibrated_prompt_tokens
            calibrated_raw = existing.memory._calibrated_raw_tokens
            if checkpoint_id is not None:
                cp_mgr = getattr(existing.harness, "checkpoint_manager", None)
                cp = cp_mgr.get_checkpoint(checkpoint_id) if cp_mgr is not None else None
                if cp is None:
                    raise JsonRpcError(
                        JSONRPC_INVALID_PARAMS,
                        f"Checkpoint '{checkpoint_id}' not found on session '{source_session_id}'.",
                    )
                if cp.memory_len is not None:
                    messages = messages[: cp.memory_len]
                modified_files = set(cp.modified_files)
                calibrated_prompt = None
                calibrated_raw = None
            target_cwd = explicit_cwd or existing.cwd
            source_title = existing.title
            if not source_title:
                derived = self._session_title_from_memory(existing)
                source_title = None if derived == "New session" else derived
            source_step_index = existing.step_index
            source_model_spec = existing.active_model_spec
            source_effort = existing.harness.get_reasoning_effort()
            source_mode = existing.harness.get_permission_mode()
            source_cache_stats = (
                existing.harness.get_cache_stats()
                if hasattr(existing.harness, "get_cache_stats")
                else {}
            )
            source_cache_ttl = (
                source_cache_stats.get("cache_ttl")
                if isinstance(source_cache_stats, Mapping)
                else getattr(existing.harness, "cache_ttl", None)
            )
            always_allow = set(existing.always_allow_actions)
            always_reject = set(existing.always_reject_actions)
            tool_exit_codes = dict(existing._tool_exit_codes)

        self._ensure_session_capacity()
        new_session_id = f"sess_{uuid.uuid4().hex[:12]}"
        forked = self._create_session_runtime(
            session_id=new_session_id,
            cwd=target_cwd,
            mcp_servers=mcp_servers,
            task_id=f"acp_fork_{new_session_id}",
        )
        if source_model_spec:
            ok_sw, _, _ = forked.harness.switch_model(source_model_spec)
            if ok_sw:
                forked.active_model_spec = source_model_spec
        if source_effort is not None:
            try:
                forked.harness.set_reasoning_effort(source_effort)
            except ValueError:
                pass
        try:
            forked.harness.set_permission_mode(source_mode)
        except ValueError:
            pass
        if source_cache_ttl is not None:
            try:
                forked.harness.set_cache_ttl(source_cache_ttl)
            except ValueError:
                pass
        forked.memory.restore_messages(messages, refresh_system_prompt=forked.memory.system_prompt)
        forked.memory.modified_files = modified_files
        forked.memory._calibrated_prompt_tokens = calibrated_prompt
        forked.memory._calibrated_raw_tokens = calibrated_raw
        forked.step_index = source_step_index
        forked.title = self._forked_title(source_title)
        forked.always_allow_actions = always_allow
        forked.always_reject_actions = always_reject
        forked._tool_exit_codes = tool_exit_codes
        return new_session_id, forked

    def _fork_persisted_session(
        self,
        *,
        source_session_id: str,
        explicit_cwd: Path | None,
        mcp_servers: dict[str, dict[str, Any]],
    ) -> tuple[str, AcpSession]:
        probe_cwd = explicit_cwd or self._default_cwd
        runs_dir = self._resolve_runs_dir(probe_cwd)
        messages, meta = load_session(
            runs_dir,
            explicit_cwd,
            source_session_id,
            search_limit=DEFAULT_ACP_SESSION_SCAN_LIMIT,
        )
        if not messages or meta.get("error"):
            raise JsonRpcError(
                ACP_SESSION_NOT_FOUND,
                str(meta.get("error") or f"Session '{source_session_id}' not found."),
            )
        target_cwd, loaded_title, tool_exit_codes = self._resolve_persisted_session_meta(
            messages, meta, explicit_cwd
        )
        self._ensure_session_capacity()
        new_session_id = f"sess_{uuid.uuid4().hex[:12]}"
        forked = self._create_session_runtime(
            session_id=new_session_id,
            cwd=target_cwd,
            mcp_servers=mcp_servers,
            task_id=f"acp_fork_{new_session_id}",
        )
        forked.memory.restore_messages(messages, refresh_system_prompt=forked.memory.system_prompt)
        forked.step_index = int(meta.get("total_steps") or 0) + 1
        forked.title = self._forked_title(loaded_title)
        if tool_exit_codes:
            forked._tool_exit_codes.update(tool_exit_codes)
        return new_session_id, forked

    def handle_session_fork(self, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_sid = params.get("sessionId")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'sessionId': expected a non-empty string.",
            )
        source_session_id = raw_sid.strip()
        mcp_servers = sanitize_acp_mcp_servers(params.get("mcpServers"))

        raw_cwd = params.get("cwd")
        explicit_cwd = _validate_session_cwd(raw_cwd) if raw_cwd is not None else None

        raw_cp = params.get("checkpointId")
        checkpoint_id: int | None = None
        if raw_cp is not None:
            if isinstance(raw_cp, bool) or not isinstance(raw_cp, int) or raw_cp < 1:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    "Invalid 'checkpointId': expected a positive integer.",
                )
            checkpoint_id = raw_cp

        with self._sessions_lock:
            existing = self._sessions.get(source_session_id)

        if existing is not None:
            new_session_id, forked = self._fork_active_session(
                existing,
                source_session_id=source_session_id,
                explicit_cwd=explicit_cwd,
                mcp_servers=mcp_servers,
                checkpoint_id=checkpoint_id,
            )
        else:
            if checkpoint_id is not None:
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    "Invalid 'checkpointId': checkpoint forking is only supported on active sessions.",
                )
            new_session_id, forked = self._fork_persisted_session(
                source_session_id=source_session_id,
                explicit_cwd=explicit_cwd,
                mcp_servers=mcp_servers,
            )

        with self._sessions_lock:
            if len(self._sessions) >= self._max_sessions:
                forked.close()
                raise JsonRpcError(
                    ACP_SERVER_ERROR,
                    f"Maximum active ACP sessions ({self._max_sessions}) reached.",
                )
            self._sessions[new_session_id] = forked

        return {"sessionId": new_session_id, **forked.build_session_state()}

    def _resolve_runs_dir(self, probe_cwd: Path | None = None) -> Path:
        if self._runs_dir is not None:
            return self._runs_dir
        probe_harness = self._build_harness(probe_cwd or self._default_cwd, {})
        return probe_harness.runs_dir

    @staticmethod
    def _session_title_from_memory(session: AcpSession) -> str:
        if session.title:
            return session.title
        for msg in session.memory.get_messages():
            if msg.role == "user":
                text = (extract_text(msg.content) or render_content_text(msg.content)).strip()
                if text:
                    return text[:60]
        return "New session"

    def handle_session_list(self, params: Mapping[str, Any]) -> dict[str, Any]:
        raw_cwd = params.get("cwd")
        target_cwd: Path | None = None
        if raw_cwd is not None:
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
            target_cwd = candidate.resolve()

        raw_cursor = params.get("cursor")
        offset = 0
        if raw_cursor is not None:
            cursor_str = raw_cursor.strip() if isinstance(raw_cursor, str) else ""
            if (
                not isinstance(raw_cursor, str)
                or not cursor_str.isascii()
                or not cursor_str.isdigit()
            ):
                raise JsonRpcError(
                    JSONRPC_INVALID_PARAMS,
                    "Invalid 'cursor': expected a valid pagination cursor.",
                )
            offset = int(cursor_str)

        with self._sessions_lock:
            active_sessions = [s for s in self._sessions.values() if not s.closed]

        active_run_dirs: set[Path] = set()
        active_ids: set[str] = set()
        ranked_entries: list[tuple[float, dict[str, Any]]] = []

        for session in active_sessions:
            try:
                active_run_dirs.add(session.run_dir.resolve())
            except Exception:
                pass
            active_ids.add(session.session_id)
            if target_cwd is not None and session.cwd.resolve() != target_cwd:
                continue
            updated_at = datetime.fromtimestamp(session.updated_at, tz=timezone.utc).isoformat()
            ranked_entries.append(
                (
                    session.updated_at,
                    {
                        "sessionId": session.session_id,
                        "cwd": str(session.cwd),
                        "title": self._session_title_from_memory(session),
                        "updatedAt": updated_at,
                    },
                )
            )

        runs_dir = self._resolve_runs_dir(target_cwd)
        records = find_recent_sessions(runs_dir, target_cwd, limit=DEFAULT_ACP_SESSION_SCAN_LIMIT)
        for record in records:
            run_id = str(record.get("run_id") or "")
            if not run_id or run_id in active_ids:
                continue
            raw_run_dir = record.get("run_dir")
            if isinstance(raw_run_dir, str) and raw_run_dir:
                try:
                    if Path(raw_run_dir).resolve() in active_run_dirs:
                        continue
                except Exception:
                    pass
            ws_str = record.get("workspace")
            if target_cwd is not None:
                if not isinstance(ws_str, str) or not ws_str.strip():
                    continue
                try:
                    if Path(ws_str).resolve() != target_cwd:
                        continue
                except Exception:
                    continue
            resolved_ws = (
                ws_str.strip()
                if isinstance(ws_str, str) and ws_str.strip()
                else str(self._default_cwd)
            )
            mtime = float(record.get("mtime") or 0.0)
            updated_at = datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            ranked_entries.append(
                (
                    mtime,
                    {
                        "sessionId": run_id,
                        "cwd": resolved_ws,
                        "title": str(record.get("preview") or run_id),
                        "updatedAt": updated_at,
                    },
                )
            )

        ranked_entries.sort(key=lambda item: (item[0], item[1]["sessionId"]), reverse=True)
        page_limit = DEFAULT_ACP_SESSION_LIST_LIMIT
        page = [item[1] for item in ranked_entries[offset : offset + page_limit]]
        result: dict[str, Any] = {"sessions": page}
        if offset + page_limit < len(ranked_entries):
            result["nextCursor"] = str(offset + page_limit)
        return result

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
                result: dict[str, Any] | None = None
                err: tuple[int, str, Any] | None = None
                try:
                    result = session.run_prompt_turn(prompt_content)
                except JsonRpcError as exc:
                    err = (exc.code, exc.message, exc.data)
                except Exception as exc:
                    err = (JSONRPC_INTERNAL_ERROR, str(exc), None)
                finally:
                    with session.lock:
                        session.turn_active = False
                        session.turn_thread = None

                if self.transport.closed:
                    return
                if err is not None:
                    self.transport.send_error(req_id, err[0], err[1], err[2])
                elif result is not None:
                    self.transport.send_response(req_id, result)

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
                res = self.handle_session_new(params)
                self.transport.send_response(req_id, res)
                with self._sessions_lock:
                    created_session = self._sessions.get(res["sessionId"])
                if created_session is not None:
                    created_session.emit_available_commands()
                    created_session.emit_usage_update()
            elif method == "session/load":
                res = self.handle_session_load(params)
                self.transport.send_response(req_id, res)
                sid = str(params.get("sessionId") or "").strip()
                with self._sessions_lock:
                    loaded_session = self._sessions.get(sid)
                if loaded_session is not None:
                    loaded_session.emit_available_commands()
                    loaded_session.emit_usage_update()
            elif method == "session/fork":
                res = self.handle_session_fork(params)
                self.transport.send_response(req_id, res)
                with self._sessions_lock:
                    forked_session = self._sessions.get(res["sessionId"])
                if forked_session is not None:
                    forked_session.emit_available_commands()
                    forked_session.emit_usage_update()
                    forked_session.emit_session_info_update()
            elif method == "session/list":
                self.transport.send_response(req_id, self.handle_session_list(params))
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
