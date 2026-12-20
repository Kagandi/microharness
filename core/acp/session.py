"""Per-session ACP runtime, tool/stream notifications, config options, and history replay."""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.acp.env import (
    AcpClientEnvironment,
    _AcpToolHook,
    _ActiveToolContext,
    _read_workspace_file_state,
)
from core.acp.rpc import (
    ACP_SERVER_ERROR,
    ACP_USAGE_COST_CURRENCY,
    DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
    DEFAULT_ACP_MAX_STEPS_PER_TURN,
    DEFAULT_ACP_SUBAGENT_PROGRESS_MAX_LINES,
    JSONRPC_INVALID_PARAMS,
    AcpTransport,
    JsonRpcError,
    _content_to_acp_blocks,
    _extract_reasoning_text,
    _tool_kind,
    _tool_locations,
)
from core.commands import resolve_slash_input, split_slash_input
from core.config import normalize_cache_ttl, normalize_reasoning_effort
from core.environment import Environment
from core.hooks import (
    POST_TOOL,
    POST_TURN,
    PRE_TOOL,
    PRE_TURN,
    HookContext,
    HookDecision,
    HookOutcome,
)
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
from core.session import TurnContinuationState, extract_finish_tool_output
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
    build_multimodal_content,
    extract_text,
    is_image_part,
    render_content_text,
)
from core.usage import TokenUsage, extract_usage_cost, normalize_usage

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

_CONFIG_OPTION_ALIASES: dict[str, str] = {
    "model": "model",
    "thought_level": "thought_level",
    "reasoning": "thought_level",
    "effort": "thought_level",
    "mode": "mode",
    "cache_ttl": "cache_ttl",
    "cache": "cache_ttl",
}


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
        transport: AcpTransport,
        step_index: int = 1,
        max_steps_per_turn: int = DEFAULT_ACP_MAX_STEPS_PER_TURN,
        cancel_join_timeout: float = DEFAULT_ACP_CANCEL_JOIN_TIMEOUT,
        require_finish_tool: bool = False,
        guard_incomplete_turns: bool = False,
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
        self.guard_incomplete_turns = bool(guard_incomplete_turns)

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

    @staticmethod
    def _collect_discovered_commands(
        items: Mapping[str, Any],
        seen: set[str],
        input_hint: str,
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for raw_name, item in sorted(items.items()):
            clean = str(raw_name).strip()
            if not clean or any(ch.isspace() for ch in clean) or clean in seen:
                continue
            seen.add(clean)
            desc = str(getattr(item, "description", "") or clean)
            scope = str(getattr(item, "scope", "") or "")
            label = f"[{scope}] {desc}" if scope else desc
            collected.append(
                {
                    "name": clean,
                    "description": label,
                    "input": {"hint": input_hint},
                }
            )
        return collected

    def build_available_commands(self) -> list[dict[str, Any]]:
        """Builds the ACP ``availableCommands`` list for built-in, custom, and skill commands."""
        entries: list[dict[str, Any]] = [dict(cmd) for cmd in _ACP_BUILTIN_COMMANDS]
        seen = {str(cmd["name"]) for cmd in entries}
        entries.extend(
            self._collect_discovered_commands(self._discover_commands(), seen, "optional arguments")
        )
        entries.extend(
            self._collect_discovered_commands(
                self._discover_skills(), seen, "optional task or instructions"
            )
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

    def sync_meta(self, *, step_count_offset: int | None = None) -> None:
        """Synchronizes live ACP session metadata (title, model, step count) to ``meta.json``."""
        if not hasattr(self.tracer, "update_meta"):
            return
        active_model = (
            self.harness.active_model_name() if hasattr(self.harness, "active_model_name") else None
        )
        self.tracer.update_meta(
            title=self.title,
            model=active_model if isinstance(active_model, str) and active_model.strip() else None,
            step_count_offset=step_count_offset,
        )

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
        locations = _tool_locations(
            ctx.tool_name,
            args,
            workspace_dir=getattr(self.env, "workspace_dir", self.cwd),
        )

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

    def _build_tool_diff_block(self, active: _ActiveToolContext) -> dict[str, Any] | None:
        """Builds an ACP ``diff`` content block for a completed ``edit_file`` / ``write_file``."""
        if active.tool_name not in ("edit_file", "write_file") or active.diff_path is None:
            return None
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
        if new_text is None:
            return None
        return {
            "type": "diff",
            "path": active.diff_path,
            "oldText": diff_old,
            "newText": new_text,
        }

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

        output = ctx.output or ""
        update: dict[str, Any] = {
            "sessionUpdate": "tool_call_update",
            "toolCallId": call_id,
            "status": "completed" if exit_code == 0 else "failed",
            "rawOutput": {"output": output, "exitCode": exit_code},
        }
        content_blocks: list[dict[str, Any]] = []
        if exit_code == 0 and active is not None:
            diff_block = self._build_tool_diff_block(active)
            if diff_block is not None:
                content_blocks.append(diff_block)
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

    def _parse_permission_outcome(self, response: Any, action: str) -> bool:
        """Evaluates a client ``session/request_permission`` response, failing closed."""
        if not isinstance(response, Mapping):
            return False

        outcome = response.get("outcome")
        if isinstance(outcome, str):
            norm = outcome.strip().lower()
            decision_id = "allow_once" if norm == "allow" else norm
        elif isinstance(outcome, Mapping) and outcome.get("outcome") == "selected":
            raw_opt = outcome.get("optionId")
            decision_id = raw_opt if isinstance(raw_opt, str) else ""
        else:
            return False

        if decision_id == "allow_once":
            return True
        if decision_id == "allow_always":
            with self.lock:
                self.always_allow_actions.add(action)
            return True
        if decision_id == "reject_always":
            with self.lock:
                self.always_reject_actions.add(action)
            return False
        return False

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

        return self._parse_permission_outcome(response, action)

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
        content = step_trace.model_response.get("content") or ""
        emitted_content = self._stream_emitted_text or (isinstance(content, str) and bool(content))
        if not self._stream_emitted_text and isinstance(content, str) and content:
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": content},
                }
            )
        finish_output = extract_finish_tool_output(step_trace)
        if finish_output and (
            not isinstance(content, str) or finish_output.strip() != content.strip()
        ):
            chunk_text = f"\n\n{finish_output}" if emitted_content else finish_output
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": chunk_text},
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

    def _handle_builtin_slash_command(
        self, key: str, prompt_content: MessageContent
    ) -> tuple[bool, MessageContent] | None:
        """Executes zero-argument local ACP commands (``/compact``, ``/undo``, ``/status``, ``/new``)."""
        if key == "compact":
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

        if key == "undo":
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

        if key in ("status", "context"):
            lines = render_context_breakdown(
                self.memory.stats(),
                self.harness.get_reasoning_effort(),
                self.harness.get_cache_stats(),
            )
            return self._emit_local_reply(prompt_content, "\n".join(lines))

        if key in ("new", "reset"):
            self.memory.reset()
            self.title = None
            self.step_index = 1
            self.updated_at = time.time()
            if hasattr(self.tracer, "reset_session"):
                active_model = (
                    self.harness.active_model_name()
                    if hasattr(self.harness, "active_model_name")
                    else None
                )
                self.tracer.reset_session(
                    title=None,
                    model=(
                        active_model
                        if isinstance(active_model, str) and active_model.strip()
                        else None
                    ),
                )
            else:
                self.sync_meta(step_count_offset=0)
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

        return None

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

        if not args.strip():
            builtin_res = self._handle_builtin_slash_command(key, prompt_content)
            if builtin_res is not None:
                return builtin_res

        extra_images = (
            [
                part
                for part in prompt_content
                if isinstance(part, Mapping) and is_image_part(dict(part))
            ]
            if isinstance(prompt_content, list)
            else []
        )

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

    def _run_pre_turn_hook(self, hooks: Any) -> bool:
        """Runs ``PRE_TURN`` hook if configured; returns False and emits refusal when blocked."""
        if hooks is None:
            return True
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
            return False
        return True

    def _prepare_turn_input(self, raw_label: str, effective_prompt: MessageContent) -> bool:
        """Assigns initial session title, creates checkpoint, and appends the user message."""
        title_assigned = False
        if self.title is None and raw_label.strip():
            self.title = raw_label.strip()[:60]
            title_assigned = True
            self.sync_meta()
        if self.harness.checkpoint_manager is not None:
            label_text = extract_text(effective_prompt) or render_content_text(effective_prompt)
            self.harness.checkpoint_manager.create(
                label=label_text.strip()[:60],
                memory_len=len(self.memory.messages),
                modified_files=frozenset(self.memory.modified_files),
            )
        self.memory.add_user(effective_prompt)
        return title_assigned

    def _reset_step_tracking(self, subagent_tool: Any) -> float:
        with self.lock:
            self._step_announced_tools.clear()
            self._step_completed_tools.clear()
        self._stream_tool_ids.clear()
        self._stream_tool_names.clear()
        self._stream_emitted_text = False
        self._stream_emitted_reasoning = False
        if subagent_tool is None:
            return 0.0
        return float(getattr(subagent_tool, "total_cost_usd", 0.0) or 0.0)

    def _process_completed_step(
        self,
        step_trace: StepTrace,
        model: Model,
        subagent_tool: Any,
        sub_cost_before: float,
        title_assigned: bool,
    ) -> tuple[TokenUsage, bool]:
        self.tracer.record_step(step_trace)
        self.step_index += 1
        self._emit_non_streamed_step_text(step_trace)
        step_delta = normalize_usage(getattr(step_trace, "usage", None))
        self._record_step_cost(
            model,
            getattr(step_trace, "usage", None),
            subagent_tool=subagent_tool,
            sub_cost_before=sub_cost_before,
        )
        self.emit_usage_update()
        if title_assigned:
            self.updated_at = time.time()
            self.sync_meta()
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
        return step_delta, title_assigned

    def _evaluate_step_stop_reason(
        self,
        *,
        is_finished: bool,
        step_trace: StepTrace,
        completed_step: int,
        turn_start: int,
        continuation: TurnContinuationState,
    ) -> str | None:
        """Evaluates loop-stop traces and finish continuation rules; returns stopReason or None."""
        trace_stop = getattr(step_trace, "stop_reason", None)
        if isinstance(trace_stop, str) and trace_stop:
            detail = getattr(step_trace, "stop_detail", None) or f"Stopped ({trace_stop})."
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": detail},
                }
            )
            if trace_stop == HOOK_BLOCKED:
                return "refusal"
            if trace_stop == DOOM_LOOP:
                return "end_turn"
            return "end_turn"

        if self.cancel_event.is_set():
            return "cancelled"

        decision = continuation.evaluate(
            is_finished=is_finished,
            step_trace=step_trace,
            completed_step=completed_step,
            has_remaining_steps=(self.step_index - turn_start) < self.max_steps_per_turn,
        )
        if decision.action == "finished":
            return "end_turn"
        if decision.action == "max_steps":
            return "max_turn_requests"
        if decision.action == "stop_empty":
            if self.require_finish_tool:
                self.emit_update(
                    {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": f"⚠️ {decision.message}\n"},
                    }
                )
            else:
                self.tracer.log(f"⚠️ {decision.message}")
            return "end_turn"
        if decision.action == "stop_runaway":
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": decision.message},
                }
            )
            return "end_turn"
        if decision.action in ("nudge_empty", "nudge_runaway"):
            if decision.action == "nudge_runaway" or self.require_finish_tool:
                prefix = "⚠️" if decision.action == "nudge_runaway" else "↪️"
                self.emit_update(
                    {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": f"{prefix} {decision.message}\n"},
                    }
                )
            else:
                self.tracer.log(f"↪️ {decision.message}")
            self.memory.add_user(decision.nudge_prompt)
        return None

    def _set_cancel_probe(self, model: Model, probe: Callable[[], bool] | None) -> None:
        if isinstance(model, CancellableModel):
            model.set_cancel_probe(probe)
        if hasattr(self.harness, "set_cancel_probe"):
            self.harness.set_cancel_probe(probe, env=self.env, loop=self.loop)
        else:
            self.loop.cancel_probe = probe
            setter = getattr(self.env, "set_cancel_probe", None)
            if callable(setter):
                setter(probe)

    def _finalize_prompt_turn(
        self,
        model: Model,
        prev_on_stream: Any,
        hooks: Any,
        stop_reason: str,
    ) -> None:
        self._tool_stack().clear()
        with self.lock:
            self._active_subagent_call_id = None
            self._subagent_progress_lines.clear()
        self._set_cancel_probe(model, None)
        self.loop.on_stream = prev_on_stream
        if hooks is not None:
            hooks.run(
                POST_TURN,
                HookContext(
                    event=POST_TURN,
                    env=self.env,
                    step_index=self.step_index,
                    metadata={"reason": stop_reason, "finished": stop_reason == "end_turn"},
                ),
            )

    def _execute_turn_loop(
        self,
        *,
        model: Model,
        use_stream: bool,
        prev_on_stream: Any,
        turn_start: int,
        continuation: TurnContinuationState,
        subagent_tool: Any,
        title_assigned: bool,
    ) -> tuple[str, TokenUsage]:
        turn_usage = TokenUsage()
        while (self.step_index - turn_start) < self.max_steps_per_turn:
            if self.cancel_event.is_set():
                return "cancelled", turn_usage

            sub_cost_before = self._reset_step_tracking(subagent_tool)
            self.loop.on_stream = self._on_stream_event if use_stream else None
            try:
                is_finished, step_trace = self.loop.step(step_index=self.step_index)
            except ModelCancelledError:
                self._flush_unclosed_step_tools()
                self.memory.drop_incomplete_tool_turn()
                self._record_step_cost(
                    model, None, subagent_tool=subagent_tool, sub_cost_before=sub_cost_before
                )
                return "cancelled", turn_usage
            finally:
                self.loop.on_stream = prev_on_stream

            self._flush_unclosed_step_tools()
            completed_step = self.step_index
            step_delta, title_assigned = self._process_completed_step(
                step_trace, model, subagent_tool, sub_cost_before, title_assigned
            )
            turn_usage = turn_usage + step_delta

            next_stop = self._evaluate_step_stop_reason(
                is_finished=is_finished,
                step_trace=step_trace,
                completed_step=completed_step,
                turn_start=turn_start,
                continuation=continuation,
            )
            if next_stop is not None:
                return next_stop, turn_usage
        return "max_turn_requests", turn_usage

    def run_prompt_turn(self, prompt_content: MessageContent) -> dict[str, Any]:
        """Executes one multi-step ``session/prompt`` turn and returns ``{stopReason, usage?}``."""
        self.updated_at = time.time()
        raw_label = extract_text(prompt_content) or render_content_text(prompt_content)
        handled_locally, effective_prompt = self._resolve_prompt_slash_command(prompt_content)
        if handled_locally:
            self.updated_at = time.time()
            return {"stopReason": "end_turn"}

        hooks = getattr(self.loop, "hooks", None)
        if not self._run_pre_turn_hook(hooks):
            return {"stopReason": "refusal"}

        title_assigned = self._prepare_turn_input(raw_label, effective_prompt)
        model: Model = self.harness.model
        use_stream = bool(getattr(self.harness, "stream", True)) and isinstance(
            model, StreamingModel
        )
        prev_on_stream = getattr(self.loop, "on_stream", None)
        self._set_cancel_probe(model, self.cancel_event.is_set)

        stop_reason = "end_turn"
        turn_usage = TokenUsage()
        continuation = TurnContinuationState(
            require_finish_tool=self.require_finish_tool,
            guard_incomplete_turns=self.guard_incomplete_turns,
        )
        tools_reg = getattr(self.loop, "tools", None)
        subagent_tool = tools_reg.get("subagent") if tools_reg is not None else None
        raw_sub_start = (
            getattr(subagent_tool, "total_usage", None) if subagent_tool is not None else None
        )
        sub_start = raw_sub_start if isinstance(raw_sub_start, TokenUsage) else None

        try:
            stop_reason, turn_usage = self._execute_turn_loop(
                model=model,
                use_stream=use_stream,
                prev_on_stream=prev_on_stream,
                turn_start=self.step_index,
                continuation=continuation,
                subagent_tool=subagent_tool,
                title_assigned=title_assigned,
            )
        except (NonRetryableModelError, RateLimitError, TimeoutError, Exception) as exc:
            self._flush_unclosed_step_tools()
            self.memory.drop_incomplete_tool_turn()
            if self.cancel_event.is_set():
                stop_reason = "cancelled"
                self.emit_usage_update()
                return self._build_prompt_response(
                    "cancelled", turn_usage, subagent_tool, sub_start
                )
            stop_reason = "error"
            raise JsonRpcError(ACP_SERVER_ERROR, f"Prompt execution failed: {exc}") from exc
        finally:
            self._finalize_prompt_turn(model, prev_on_stream, hooks, stop_reason)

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

    def _resolve_model_catalog(self) -> tuple[str, list[dict[str, str]]]:
        """Resolves the active model ID and formatted ACP ``availableModels`` entries."""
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
            return matched_id, model_entries
        if active_raw:
            model_entries.insert(
                0,
                {
                    "modelId": active_raw,
                    "name": active_raw,
                    "description": f"Active model ({active_raw})",
                },
            )
            return active_raw, model_entries
        if model_entries:
            return model_entries[0]["modelId"], model_entries
        return (
            "default",
            [
                {
                    "modelId": "default",
                    "name": "default",
                    "description": "Default configured model",
                }
            ],
        )

    def _resolve_thought_level_config(
        self, allowed_thoughts: tuple[str, ...] | None
    ) -> tuple[str, list[dict[str, str]]]:
        """Resolves current ``thought_level`` and compatible select options."""
        if allowed_thoughts is None:
            return "off", []
        raw_effort = self.harness.get_reasoning_effort()
        current_effort = raw_effort if isinstance(raw_effort, str) and raw_effort else "off"
        allowed_set = set(allowed_thoughts)
        effort_options = [
            dict(opt) for opt in _THOUGHT_LEVEL_OPTIONS if opt["value"] in allowed_set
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
                current_effort = "high" if "high" in allowed_set else "off"
        return current_effort, effort_options

    def _resolve_cache_ttl_config(
        self, allowed_cache: tuple[str, ...] | None
    ) -> tuple[str, list[dict[str, str]]]:
        """Resolves current ``cache_ttl`` and compatible select options."""
        if allowed_cache is None:
            return "off", []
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
        allowed_set = set(allowed_cache)
        cache_options = [dict(opt) for opt in _CACHE_TTL_OPTIONS if opt["value"] in allowed_set]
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
                current_cache_ttl = "5m" if "5m" in allowed_set else "off"
        return current_cache_ttl, cache_options

    def build_session_state(self) -> dict[str, Any]:
        """Builds ACP ``models``, ``modes``, and ``configOptions`` payloads for this session."""
        current_model_id, model_entries = self._resolve_model_catalog()
        supports_reasoning, reasoning_format, supports_cache, cache_strategy = (
            self._model_capability_profile()
        )
        allowed_thoughts = self._allowed_thought_values(supports_reasoning, reasoning_format)
        allowed_cache = self._allowed_cache_values(supports_cache, cache_strategy)

        current_effort, effort_options = self._resolve_thought_level_config(allowed_thoughts)
        current_mode = self.harness.get_permission_mode()
        mode_options = [dict(opt) for opt in _PERMISSION_MODE_OPTIONS]
        current_cache_ttl, cache_options = self._resolve_cache_ttl_config(allowed_cache)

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

    def _apply_model_config_option(self, value: str) -> None:
        clean_value = value.strip()
        active_raw = (self.harness.active_model_name() or "").strip()
        current_catalog_id = self._resolve_model_catalog()[0]
        if clean_value and clean_value in {
            v for v in (active_raw, (self.active_model_spec or "").strip(), current_catalog_id) if v
        }:
            self.active_model_spec = clean_value
            return

        has_cost, cur_cost = self._current_model_cost()
        ok, msg, _ = self.harness.switch_model(value)
        if not ok:
            raise JsonRpcError(JSONRPC_INVALID_PARAMS, msg)
        set_session_id = getattr(getattr(self.harness, "model", None), "set_session_id", None)
        if callable(set_session_id):
            set_session_id(self.session_id)
        self.active_model_spec = value
        self.sync_meta()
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
        if allowed_cache is not None and isinstance(cur_ttl, str) and cur_ttl not in allowed_cache:
            clamped_ttl = "5m" if "5m" in allowed_cache else "off"
            self.harness.set_cache_ttl(clamped_ttl)

    def _apply_thought_level_config_option(self, value: str) -> None:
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

    def _apply_mode_config_option(self, value: str) -> None:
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

    def _apply_cache_ttl_config_option(self, value: str) -> None:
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

    def apply_config_option(self, config_id: str, value: str) -> list[dict[str, Any]]:
        """Updates a session config option (model, thought_level, mode, or cache_ttl) and notifies client."""
        canonical = _CONFIG_OPTION_ALIASES.get(config_id)
        handlers: dict[str, Callable[[str], None]] = {
            "model": self._apply_model_config_option,
            "thought_level": self._apply_thought_level_config_option,
            "mode": self._apply_mode_config_option,
            "cache_ttl": self._apply_cache_ttl_config_option,
        }
        handler = handlers.get(canonical) if canonical is not None else None
        if handler is None:
            raise JsonRpcError(
                JSONRPC_INVALID_PARAMS,
                f"Unknown session config option '{config_id}'.",
            )
        handler(value)

        config_options = self.build_session_state()["configOptions"]
        self.emit_update(
            {
                "sessionUpdate": "config_option_update",
                "configOptions": config_options,
            }
        )
        if canonical == "model":
            self.emit_usage_update()
        return config_options

    def _merge_tool_exit_codes(self, tool_exit_codes: Mapping[str, int] | None) -> dict[str, int]:
        with self.lock:
            merged: dict[str, int] = dict(self._tool_exit_codes)
        if tool_exit_codes:
            for k, v in tool_exit_codes.items():
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                    merged[k] = v
        return merged

    def _replay_tool_call(
        self,
        call: Any,
        t_msg: Message | None,
        exit_code: int | None,
    ) -> None:
        args = call.arguments if isinstance(call.arguments, dict) else {}
        if t_msg is None or (exit_code is not None and exit_code != 0):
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
        locations = _tool_locations(
            call.name,
            args,
            workspace_dir=getattr(self.env, "workspace_dir", self.cwd),
        )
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

    def _replay_assistant_message(
        self,
        msg: Message,
        tool_results_by_id: Mapping[str, Message],
        merged_exit_codes: Mapping[str, int],
    ) -> None:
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
        finish_outputs: list[str] = []
        for call in msg.tool_calls or []:
            t_msg = tool_results_by_id.get(call.id)
            exit_code = merged_exit_codes.get(call.id)
            self._replay_tool_call(call, t_msg, exit_code)
            if (
                getattr(call, "name", None) == "finish"
                and t_msg is not None
                and exit_code in (None, 0)
            ):
                finish_text = render_content_text(t_msg.content)
                if finish_text and finish_text.strip() != assistant_text.strip():
                    finish_outputs.append(finish_text)
        for finish_text in finish_outputs:
            chunk = f"\n\n{finish_text}" if assistant_text else finish_text
            self.emit_update(
                {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": chunk},
                }
            )

    def replay_history(
        self,
        messages: Sequence[Message],
        *,
        tool_exit_codes: Mapping[str, int] | None = None,
    ) -> None:
        """Replays persisted messages to the ACP client during ``session/load``."""
        merged_exit_codes = self._merge_tool_exit_codes(tool_exit_codes)
        tool_results_by_id: dict[str, Message] = {
            m.tool_call_id: m for m in messages if m.role == "tool" and m.tool_call_id
        }
        for msg in messages:
            if msg.role == "user":
                for block in _content_to_acp_blocks(msg.content):
                    self.emit_update(
                        {
                            "sessionUpdate": "user_message_chunk",
                            "content": block,
                        }
                    )
            elif msg.role == "assistant":
                self._replay_assistant_message(msg, tool_results_by_id, merged_exit_codes)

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
