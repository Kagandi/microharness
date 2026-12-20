"""Multi-session ACP JSON-RPC 2.0 server and declarative method router."""

from __future__ import annotations

import copy
import json
import re
import sys
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from core import __version__ as _PACKAGE_VERSION
from core.acp.env import AcpClientEnvironment
from core.acp.rpc import (
    ACP_PROTOCOL_VERSION,
    ACP_SERVER_ERROR,
    ACP_SESSION_NOT_FOUND,
    DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    DEFAULT_ACP_MAX_MESSAGE_BYTES,
    DEFAULT_ACP_MAX_SESSIONS,
    DEFAULT_ACP_MAX_STEPS_PER_TURN,
    DEFAULT_ACP_REQUEST_TIMEOUT,
    DEFAULT_ACP_SESSION_LIST_LIMIT,
    DEFAULT_ACP_SESSION_SCAN_LIMIT,
    JSONRPC_INTERNAL_ERROR,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    JsonRpcError,
    JsonRpcTransport,
    _is_valid_request_id,
    _validate_session_cwd,
    prompt_blocks_to_content,
    sanitize_acp_mcp_servers,
)
from core.acp.session import AcpSession
from core.environment import GuardedEnvironment
from core.session import extract_session_title, find_recent_sessions, load_session
from core.types import Message, extract_text, render_content_text


@dataclass(frozen=True)
class _RpcRoute:
    """Declarative JSON-RPC request routing entry."""

    handler: Callable[..., Any]
    after_response: Callable[[Mapping[str, Any], dict[str, Any]], None] | None = None
    async_response: bool = False


def _require_non_empty_str(params: Mapping[str, Any], field_name: str) -> str:
    """Extracts and validates a required non-empty string parameter."""
    raw_val = params.get(field_name)
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise JsonRpcError(
            JSONRPC_INVALID_PARAMS,
            f"Invalid '{field_name}': expected a non-empty string.",
        )
    return raw_val.strip()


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

        self._request_handlers: dict[str, _RpcRoute] = {
            "initialize": _RpcRoute(self.handle_initialize),
            "session/new": _RpcRoute(
                self.handle_session_new, after_response=self._after_session_new
            ),
            "session/load": _RpcRoute(
                self.handle_session_load, after_response=self._after_session_load
            ),
            "session/fork": _RpcRoute(
                self.handle_session_fork, after_response=self._after_session_fork
            ),
            "session/list": _RpcRoute(self.handle_session_list),
            "session/set_config_option": _RpcRoute(self.handle_session_set_config_option),
            "session/set_model": _RpcRoute(self.handle_session_set_model),
            "session/set_mode": _RpcRoute(self.handle_session_set_mode),
            "session/close": _RpcRoute(self.handle_session_close),
            "session/prompt": _RpcRoute(self._start_prompt_turn, async_response=True),
        }
        self._notification_handlers: dict[str, Callable[[Mapping[str, Any]], None]] = {
            "session/cancel": self.handle_session_cancel,
        }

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
        set_session_id = getattr(getattr(harness, "model", None), "set_session_id", None)
        if callable(set_session_id):
            set_session_id(session_id)
        require_finish = bool(getattr(harness, "require_finish_tool", False))
        guard_incomplete = bool(getattr(harness, "guard_incomplete_turns", False))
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
            guard_incomplete_turns=guard_incomplete,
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
        self._ensure_session_capacity()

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

        loaded_title = extract_session_title(messages, meta) or ""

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
        session_id = _require_non_empty_str(params, "sessionId")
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
        self._ensure_session_capacity()

        load_task_id = self._load_task_id(session_id)
        session = self._create_session_runtime(
            session_id=session_id,
            cwd=target_cwd,
            mcp_servers=mcp_servers,
            task_id=load_task_id,
        )
        session.memory.restore_messages(
            messages, refresh_system_prompt=session.memory.system_prompt
        )
        resumed_steps = int(meta.get("total_steps") or 0)
        session.step_index = resumed_steps + 1
        if loaded_title:
            session.title = loaded_title[:60]
        if hasattr(session.tracer, "set_restored_messages"):
            session.tracer.set_restored_messages(messages)
        session.sync_meta(step_count_offset=resumed_steps)
        if tool_exit_codes:
            with session.lock:
                session._tool_exit_codes.update(tool_exit_codes)
        with self._sessions_lock:
            self._sessions[session_id] = session

        session.replay_history(messages, tool_exit_codes=tool_exit_codes)
        return session.build_session_state()

    @staticmethod
    def _load_task_id(session_id: str) -> str:
        """Builds a safe run ``task_id`` retaining ``session_id`` so subsequent reloads find the newest turn."""
        clean = session_id.strip()
        if match := re.search(r"(sess_[A-Za-z0-9]+)", clean):
            return f"acp_load_{match.group(1)}"
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", clean).strip("._-")
        if not safe:
            return "acp_load_session"
        if safe.startswith("acp_load_"):
            return safe
        if safe.startswith("acp_"):
            return f"acp_load_{safe[4:]}"
        return f"acp_load_{safe}"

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

    def _snapshot_active_session(
        self,
        existing: AcpSession,
        *,
        source_session_id: str,
        explicit_cwd: Path | None,
        checkpoint_id: int | None,
    ) -> dict[str, Any]:
        """Captures an isolated state snapshot of an idle active session for forking."""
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

            source_title = existing.title
            if not source_title:
                derived = self._session_title_from_memory(existing)
                source_title = None if derived == "New session" else derived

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
            return {
                "target_cwd": explicit_cwd or existing.cwd,
                "messages": messages,
                "modified_files": modified_files,
                "calibrated_prompt": calibrated_prompt,
                "calibrated_raw": calibrated_raw,
                "title": source_title,
                "step_index": existing.step_index,
                "model_spec": existing.active_model_spec,
                "effort": existing.harness.get_reasoning_effort(),
                "mode": existing.harness.get_permission_mode(),
                "cache_ttl": source_cache_ttl,
                "always_allow": set(existing.always_allow_actions),
                "always_reject": set(existing.always_reject_actions),
                "tool_exit_codes": dict(existing._tool_exit_codes),
            }

    def _apply_forked_active_snapshot(
        self, forked: AcpSession, snapshot: Mapping[str, Any]
    ) -> None:
        """Applies an active-session snapshot onto a newly created forked runtime."""
        model_spec = snapshot["model_spec"]
        if model_spec:
            ok_sw, _, _ = forked.harness.switch_model(model_spec)
            if ok_sw:
                forked.active_model_spec = model_spec
        if snapshot["effort"] is not None:
            try:
                forked.harness.set_reasoning_effort(snapshot["effort"])
            except ValueError:
                pass
        try:
            forked.harness.set_permission_mode(snapshot["mode"])
        except ValueError:
            pass
        if snapshot["cache_ttl"] is not None:
            try:
                forked.harness.set_cache_ttl(snapshot["cache_ttl"])
            except ValueError:
                pass
        forked.memory.restore_messages(
            snapshot["messages"], refresh_system_prompt=forked.memory.system_prompt
        )
        forked.memory.modified_files = snapshot["modified_files"]
        forked.memory._calibrated_prompt_tokens = snapshot["calibrated_prompt"]
        forked.memory._calibrated_raw_tokens = snapshot["calibrated_raw"]
        forked.step_index = snapshot["step_index"]
        forked.title = self._forked_title(snapshot["title"])
        forked.always_allow_actions = snapshot["always_allow"]
        forked.always_reject_actions = snapshot["always_reject"]
        forked._tool_exit_codes = snapshot["tool_exit_codes"]
        if hasattr(forked.tracer, "set_restored_messages"):
            forked.tracer.set_restored_messages(snapshot["messages"])
        forked.sync_meta(step_count_offset=max(0, forked.step_index - 1))

    def _fork_active_session(
        self,
        existing: AcpSession,
        *,
        source_session_id: str,
        explicit_cwd: Path | None,
        mcp_servers: dict[str, dict[str, Any]],
        checkpoint_id: int | None,
    ) -> tuple[str, AcpSession]:
        snapshot = self._snapshot_active_session(
            existing,
            source_session_id=source_session_id,
            explicit_cwd=explicit_cwd,
            checkpoint_id=checkpoint_id,
        )
        self._ensure_session_capacity()
        new_session_id = f"sess_{uuid.uuid4().hex[:12]}"
        forked = self._create_session_runtime(
            session_id=new_session_id,
            cwd=snapshot["target_cwd"],
            mcp_servers=mcp_servers,
            task_id=f"acp_fork_{new_session_id}",
        )
        self._apply_forked_active_snapshot(forked, snapshot)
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
        resumed_steps = int(meta.get("total_steps") or 0)
        forked.step_index = resumed_steps + 1
        forked.title = self._forked_title(loaded_title)
        if tool_exit_codes:
            forked._tool_exit_codes.update(tool_exit_codes)
        if hasattr(forked.tracer, "set_restored_messages"):
            forked.tracer.set_restored_messages(messages)
        forked.sync_meta(step_count_offset=resumed_steps)
        return new_session_id, forked

    def handle_session_fork(self, params: Mapping[str, Any]) -> dict[str, Any]:
        source_session_id = _require_non_empty_str(params, "sessionId")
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

    @staticmethod
    def _parse_list_cwd(raw_cwd: Any) -> Path | None:
        if raw_cwd is None:
            return None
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
        return candidate.resolve()

    @staticmethod
    def _parse_list_cursor(raw_cursor: Any) -> int:
        if raw_cursor is None:
            return 0
        cursor_str = raw_cursor.strip() if isinstance(raw_cursor, str) else ""
        if not isinstance(raw_cursor, str) or not cursor_str.isascii() or not cursor_str.isdigit():
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                "Invalid 'cursor': expected a valid pagination cursor.",
            )
        return int(cursor_str)

    def _collect_active_session_entries(
        self, target_cwd: Path | None
    ) -> tuple[list[tuple[float, dict[str, Any]]], set[str], set[Path]]:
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
        return ranked_entries, active_ids, active_run_dirs

    def _collect_persisted_session_entries(
        self,
        target_cwd: Path | None,
        active_ids: set[str],
        active_run_dirs: set[Path],
    ) -> list[tuple[float, dict[str, Any]]]:
        runs_dir = self._resolve_runs_dir(target_cwd)
        records = find_recent_sessions(runs_dir, target_cwd, limit=DEFAULT_ACP_SESSION_SCAN_LIMIT)
        entries: list[tuple[float, dict[str, Any]]] = []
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
            raw_updated = record.get("updated_at")
            updated_at = (
                raw_updated.strip()
                if isinstance(raw_updated, str) and raw_updated.strip()
                else datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat()
            )
            entries.append(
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
        return entries

    def handle_session_list(self, params: Mapping[str, Any]) -> dict[str, Any]:
        target_cwd = self._parse_list_cwd(params.get("cwd"))
        offset = self._parse_list_cursor(params.get("cursor"))

        ranked_entries, active_ids, active_run_dirs = self._collect_active_session_entries(
            target_cwd
        )
        ranked_entries.extend(
            self._collect_persisted_session_entries(target_cwd, active_ids, active_run_dirs)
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
        config_id = _require_non_empty_str(params, "configId")
        value = _require_non_empty_str(params, "value")
        return {"configOptions": session.apply_config_option(config_id, value)}

    def handle_session_set_model(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session = self._get_idle_session(params.get("sessionId"))
        model_id = _require_non_empty_str(params, "modelId")
        session.apply_config_option("model", model_id)
        return {}

    def handle_session_set_mode(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session = self._get_idle_session(params.get("sessionId"))
        mode_id = _require_non_empty_str(params, "modeId")
        session.apply_config_option("mode", mode_id)
        return {}

    def handle_session_close(self, params: Mapping[str, Any]) -> dict[str, Any]:
        session_id = _require_non_empty_str(params, "sessionId")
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
        session_id = _require_non_empty_str(params, "sessionId")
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

    def _after_session_new(self, _params: Mapping[str, Any], res: dict[str, Any]) -> None:
        with self._sessions_lock:
            created = self._sessions.get(res["sessionId"])
        if created is not None:
            created.emit_available_commands()
            created.emit_usage_update()

    def _after_session_load(self, params: Mapping[str, Any], _res: dict[str, Any]) -> None:
        sid = str(params.get("sessionId") or "").strip()
        with self._sessions_lock:
            loaded = self._sessions.get(sid)
        if loaded is not None:
            loaded.emit_available_commands()
            loaded.emit_usage_update()

    def _after_session_fork(self, _params: Mapping[str, Any], res: dict[str, Any]) -> None:
        with self._sessions_lock:
            forked = self._sessions.get(res["sessionId"])
        if forked is not None:
            forked.emit_available_commands()
            forked.emit_usage_update()
            forked.emit_session_info_update()

    def _parse_jsonrpc_frame(self, raw_line: str) -> Mapping[str, Any] | None:
        """Parses and validates the outer JSON-RPC 2.0 envelope; sends error if invalid."""
        if len(raw_line.encode("utf-8", errors="replace")) > self.transport.max_message_bytes:
            self.transport.send_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: message exceeds maximum allowed byte size.",
            )
            return None

        try:
            msg = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            self.transport.send_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}")
            return None

        if not isinstance(msg, Mapping):
            self.transport.send_error(
                None, JSONRPC_INVALID_REQUEST, "Invalid Request: expected JSON object."
            )
            return None

        if msg.get("jsonrpc") != "2.0":
            raw_id = msg.get("id")
            err_id = raw_id if _is_valid_request_id(raw_id) else None
            self.transport.send_error(
                err_id,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'jsonrpc' must be '2.0'.",
            )
            return None
        return msg

    def _parse_rpc_invocation(
        self, msg: Mapping[str, Any]
    ) -> tuple[bool, str | int | None, str, Mapping[str, Any]] | None:
        """Validates method, id, and params for a JSON-RPC request or notification."""
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            raw_id = msg.get("id")
            err_id = raw_id if _is_valid_request_id(raw_id) else None
            self.transport.send_error(
                err_id, JSONRPC_INVALID_REQUEST, "Invalid Request: 'method' must be a string."
            )
            return None

        is_request = "id" in msg
        req_id = msg.get("id")
        if is_request and not _is_valid_request_id(req_id):
            self.transport.send_error(
                None,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string or integer.",
            )
            return None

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
            return None

        validated_id = req_id if isinstance(req_id, (str, int)) else None
        return is_request, validated_id, method, params

    def _dispatch_request(self, req_id: str | int, method: str, params: Mapping[str, Any]) -> None:
        route = self._request_handlers.get(method)
        if route is None:
            self.transport.send_error(
                req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}"
            )
            return

        try:
            if route.async_response:
                route.handler(req_id, params)
                return
            res = route.handler(params)
            self.transport.send_response(req_id, res)
            if route.after_response is not None:
                route.after_response(params, res)
        except JsonRpcError as exc:
            self.transport.send_error(req_id, exc.code, exc.message, exc.data)
        except Exception as exc:
            self.transport.send_error(req_id, JSONRPC_INTERNAL_ERROR, str(exc))

    def _dispatch_message(self, raw_line: str) -> None:
        msg = self._parse_jsonrpc_frame(raw_line)
        if msg is None:
            return

        if "method" not in msg:
            if "id" in msg:
                self.transport.handle_incoming_response(msg)
            else:
                self.transport.send_error(
                    None, JSONRPC_INVALID_REQUEST, "Invalid Request: missing 'method'."
                )
            return

        invocation = self._parse_rpc_invocation(msg)
        if invocation is None:
            return
        is_request, req_id, method, params = invocation

        if not is_request:
            notif_handler = self._notification_handlers.get(method)
            if notif_handler is not None:
                notif_handler(params)
            return

        assert req_id is not None
        self._dispatch_request(req_id, method, params)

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
