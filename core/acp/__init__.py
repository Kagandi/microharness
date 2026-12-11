"""Zero-dependency Agent Client Protocol (ACP) stdio server subpackage.

Implements newline-delimited JSON-RPC 2.0 over ``stdin``/``stdout`` on top of
:class:`~core.harness.Harness`, :class:`~core.loop.AgentLoop`,
:class:`~core.environment.GuardedEnvironment`, and the streaming/cancellation
protocols (:class:`~core.protocols.StreamingModel`,
:class:`~core.protocols.CancellableModel`) while keeping ``AgentLoop``
completely protocol-agnostic.

This package preserves backwards-compatible facade re-exports for all public
and internal symbols previously hosted in ``core/acp.py``.
"""

from __future__ import annotations

from core.acp.env import (
    AcpClientEnvironment,
)
from core.acp.env import (
    _AcpToolHook as _AcpToolHook,
)
from core.acp.env import (
    _ActiveToolContext as _ActiveToolContext,
)
from core.acp.env import (
    _read_workspace_file_state as _read_workspace_file_state,
)
from core.acp.rpc import (
    _RESERVED_INTERNAL_MCP_KEYS as _RESERVED_INTERNAL_MCP_KEYS,
)
from core.acp.rpc import (
    _TOOL_KIND_MAP as _TOOL_KIND_MAP,
)
from core.acp.rpc import (
    ACP_PROTOCOL_VERSION,
    ACP_REQUEST_CANCELLED,
    ACP_SERVER_ERROR,
    ACP_SESSION_NOT_FOUND,
    ACP_USAGE_COST_CURRENCY,
    DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    DEFAULT_ACP_MAX_MESSAGE_BYTES,
    DEFAULT_ACP_MAX_SESSIONS,
    DEFAULT_ACP_MAX_STEPS_PER_TURN,
    DEFAULT_ACP_REQUEST_TIMEOUT,
    DEFAULT_ACP_SESSION_LIST_LIMIT,
    DEFAULT_ACP_SESSION_SCAN_LIMIT,
    DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES,
    DEFAULT_ACP_TERMINAL_CLEANUP_TIMEOUT,
    JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    AcpTransport,
    JsonRpcError,
    JsonRpcTransport,
    prompt_blocks_to_content,
    prompt_blocks_to_text,
    sanitize_acp_mcp_servers,
)
from core.acp.rpc import (
    _content_to_acp_blocks as _content_to_acp_blocks,
)
from core.acp.rpc import (
    _extract_reasoning_text as _extract_reasoning_text,
)
from core.acp.rpc import (
    _is_valid_request_id as _is_valid_request_id,
)
from core.acp.rpc import (
    _normalize_kv_entries as _normalize_kv_entries,
)
from core.acp.rpc import (
    _parse_acp_image_block as _parse_acp_image_block,
)
from core.acp.rpc import (
    _PendingRpcCall as _PendingRpcCall,
)
from core.acp.rpc import (
    _tool_kind as _tool_kind,
)
from core.acp.rpc import (
    _tool_locations as _tool_locations,
)
from core.acp.rpc import (
    _validate_session_cwd as _validate_session_cwd,
)
from core.acp.server import AcpServer
from core.acp.session import (
    _ACP_BUILTIN_COMMANDS as _ACP_BUILTIN_COMMANDS,
)
from core.acp.session import (
    _CACHE_TTL_OPTIONS as _CACHE_TTL_OPTIONS,
)
from core.acp.session import (
    _PERMISSION_MODE_OPTIONS as _PERMISSION_MODE_OPTIONS,
)
from core.acp.session import (
    _THOUGHT_LEVEL_OPTIONS as _THOUGHT_LEVEL_OPTIONS,
)
from core.acp.session import AcpSession

__all__ = [
    "ACP_PROTOCOL_VERSION",
    "ACP_REQUEST_CANCELLED",
    "ACP_SERVER_ERROR",
    "ACP_SESSION_NOT_FOUND",
    "ACP_USAGE_COST_CURRENCY",
    "DEFAULT_ACP_CANCEL_JOIN_TIMEOUT",
    "DEFAULT_ACP_MAX_MESSAGE_BYTES",
    "DEFAULT_ACP_MAX_SESSIONS",
    "DEFAULT_ACP_MAX_STEPS_PER_TURN",
    "DEFAULT_ACP_REQUEST_TIMEOUT",
    "DEFAULT_ACP_SESSION_LIST_LIMIT",
    "DEFAULT_ACP_SESSION_SCAN_LIMIT",
    "DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES",
    "DEFAULT_ACP_TERMINAL_CLEANUP_TIMEOUT",
    "JSONRPC_INTERNAL_ERROR",
    "JSONRPC_INVALID_PARAMS",
    "JSONRPC_INVALID_REQUEST",
    "JSONRPC_METHOD_NOT_FOUND",
    "JSONRPC_PARSE_ERROR",
    "AcpClientEnvironment",
    "AcpServer",
    "AcpSession",
    "AcpTransport",
    "JsonRpcError",
    "JsonRpcTransport",
    "prompt_blocks_to_content",
    "prompt_blocks_to_text",
    "sanitize_acp_mcp_servers",
]
