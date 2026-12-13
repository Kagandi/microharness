from __future__ import annotations

import copy
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core.defaults import load_defaults
from core.hooks import POST_STEP, PRE_STEP, HookContext, HookOutcome, HookRegistry
from core.memory import Memory
from core.model import AssistantMetadataModel, Model, UsageReportingModel
from core.protocols import ModelCancelledError, StreamCallback, StreamingModel
from core.tools import ToolRegistry
from core.types import (
    ENVIRONMENT_ERROR,
    HOOK_BLOCKED,
    STREAM_DONE,
    ContentPart,
    StepTrace,
    StreamEvent,
    ToolResult,
)
from core.usage import normalize_usage

_MAX_RUNAWAY_MEMORY_CHARS: int = int(load_defaults()["max_runaway_memory_chars"])


def _truncate_runaway_text(text: str, reason: str, limit: int = _MAX_RUNAWAY_MEMORY_CHARS) -> str:
    """Compacts a runaway generation before committing it to Memory."""
    marker = f"\n\n[Truncated by harness: {reason}]"
    if len(text) <= limit:
        return f"{text}{marker}"
    return f"{text[:limit]}{marker}"


def _env_stopped_detail(env: Any) -> str | None:
    """Returns a non-empty failure detail when the execution environment is no longer running."""
    if env is not None and not getattr(env, "is_running", True):
        return "Container or execution environment is no longer running."
    return None


class AgentLoop:
    """The native tool-calling agent loop.

    Agnostic to sandboxing, benchmarks, and evaluation.
    Drives the structured LLM generation -> tool dispatch -> observation cycle.
    """

    def __init__(
        self,
        model: Model,
        memory: Memory,
        tools: ToolRegistry,
        *,
        hooks: HookRegistry | None = None,
        on_stream: StreamCallback | None = None,
        cancel_probe: Callable[[], bool] | None = None,
    ):
        self.model = model
        self.memory = memory
        self.tools = tools
        resolved_hooks = hooks if hooks is not None else getattr(tools, "hooks", None)
        self.hooks: HookRegistry | None = (
            resolved_hooks if isinstance(resolved_hooks, HookRegistry) else None
        )
        self.on_stream: StreamCallback | None = on_stream
        self.cancel_probe: Callable[[], bool] | None = cancel_probe
        self._hook_state: dict[str, Any] = {}
        bind_fn = getattr(tools, "bind_hook_state", None)
        if callable(bind_fn):
            bind_fn(self._hook_state)
        bind_memory_fn = getattr(tools, "bind_memory", None)
        if callable(bind_memory_fn):
            bind_memory_fn(memory)
        self.last_post_step_outcome: HookOutcome | None = None

    def _raise_if_cancelled(self, context: str) -> None:
        probe = self.cancel_probe or getattr(self.model, "_cancel_probe", None)
        if callable(probe) and probe():
            raise ModelCancelledError(f"Turn cancelled ({context}).")

    def step(
        self,
        step_index: int,
        *,
        on_stream: StreamCallback | None = None,
    ) -> tuple[bool, StepTrace]:
        """Executes a single tool-calling turn.

        Returns:
            (is_finished, step_trace)
        """
        start_time = time.time()
        self.last_post_step_outcome = None
        env = getattr(self.tools, "env", None)

        stopped_detail = _env_stopped_detail(env)
        if stopped_detail is not None:
            trace = StepTrace(
                step_index=step_index,
                prompt_messages=[msg.to_dict() for msg in self.memory.get_messages()],
                model_response={"content": stopped_detail, "tool_calls": []},
                tool_results=[],
                compaction_applied=False,
                duration_s=time.time() - start_time,
                stop_reason=ENVIRONMENT_ERROR,
                stop_detail=stopped_detail,
            )
            return True, trace

        if self.hooks is not None:
            pre_step = self.hooks.run(
                PRE_STEP,
                HookContext(
                    event=PRE_STEP,
                    env=env,
                    memory=self.memory,
                    step_index=step_index,
                    state=self._hook_state,
                ),
            )
            if pre_step.blocked:
                trace = StepTrace(
                    step_index=step_index,
                    prompt_messages=[msg.to_dict() for msg in self.memory.get_messages()],
                    model_response={"content": pre_step.combined_message, "tool_calls": []},
                    tool_results=[],
                    compaction_applied=False,
                    duration_s=time.time() - start_time,
                    stop_reason=pre_step.stop_reason or HOOK_BLOCKED,
                    stop_detail=pre_step.combined_message or "Step blocked by pre_step hook.",
                )
                return True, trace

        # 1. Compaction check before sending context to LLM
        compaction_applied = self.memory.compact_if_needed()

        # 2. Snapshot current prompt state & raw token estimate for calibration
        prompt_messages = self.memory.get_messages()
        prompt_raw_tokens = self.memory.raw_estimated_tokens()
        prompt_snapshot = [msg.to_dict() for msg in prompt_messages]

        # 3. Model generation
        stream_cb = on_stream if on_stream is not None else self.on_stream
        if stream_cb is not None and isinstance(self.model, StreamingModel):
            content, tool_calls = self.model.generate_stream(
                messages=prompt_messages,
                tools=self.tools.to_openai_schemas(),
                on_event=stream_cb,
            )
            stream_cb(StreamEvent(kind=STREAM_DONE))
        else:
            content, tool_calls = self.model.generate(
                messages=prompt_messages,
                tools=self.tools.to_openai_schemas(),
            )
        assistant_fields = (
            self.model.get_last_assistant_fields()
            if isinstance(self.model, AssistantMetadataModel)
            else {}
        )
        abort_probe = getattr(self.model, "get_last_runaway_abort", None)
        runaway_abort: str | None = abort_probe() if callable(abort_probe) else None
        finish_reason_probe = getattr(self.model, "get_last_finish_reason", None)
        raw_finish_reason = finish_reason_probe() if callable(finish_reason_probe) else None
        finish_reason: str | None = (
            raw_finish_reason if isinstance(raw_finish_reason, str) and raw_finish_reason else None
        )

        # 4. Record assistant thought / intent into memory (compacting runaway prose)
        memory_content = content
        memory_extra_fields: dict[str, Any] | None = assistant_fields or None
        if runaway_abort and not tool_calls:
            memory_content = _truncate_runaway_text(content, runaway_abort)
            if assistant_fields:
                sanitized_fields = dict(assistant_fields)
                for key in ("reasoning", "reasoning_content"):
                    val = sanitized_fields.get(key)
                    if isinstance(val, str) and len(val) > _MAX_RUNAWAY_MEMORY_CHARS:
                        sanitized_fields[key] = _truncate_runaway_text(val, runaway_abort)
                memory_extra_fields = sanitized_fields

        self.memory.add_assistant(
            content=memory_content,
            tool_calls=tool_calls,
            extra_fields=memory_extra_fields,
        )

        step_usage: dict[str, Any] = {}
        if isinstance(self.model, UsageReportingModel):
            step_usage = self.model.get_last_step_usage()
        elif hasattr(self.model, "last_usage"):
            step_usage = dict(getattr(self.model, "last_usage", {}) or {})

        actual_prompt_tokens = normalize_usage(step_usage).prompt_tokens
        if actual_prompt_tokens > 0:
            self.memory.calibrate_tokens(
                actual_prompt_tokens,
                baseline_raw_tokens=prompt_raw_tokens,
            )

        # 5. Stop condition: If no tools called, the agent has finished reasoning
        if not tool_calls:
            if self.hooks is not None:
                self.last_post_step_outcome = self.hooks.run(
                    POST_STEP,
                    HookContext(
                        event=POST_STEP,
                        env=env,
                        memory=self.memory,
                        step_index=step_index,
                        state=self._hook_state,
                        metadata={"terminated": True},
                    ),
                )
            trace_response: dict[str, Any] = {
                "content": memory_content if runaway_abort else content,
                "tool_calls": [],
                **assistant_fields,
            }
            if runaway_abort:
                trace_response["runaway_abort"] = runaway_abort
            if finish_reason:
                trace_response["finish_reason"] = finish_reason
            trace = StepTrace(
                step_index=step_index,
                prompt_messages=prompt_snapshot,
                model_response=trace_response,
                tool_results=[],
                compaction_applied=compaction_applied,
                duration_s=time.time() - start_time,
                usage=step_usage,
            )
            return True, trace

        # 6. Execute actions and record observations
        self._raise_if_cancelled("before tool dispatch")
        tool_results: list[ToolResult] = []
        terminated = False
        stop_reason: str | None = None
        stop_detail: str | None = None

        if len(tool_calls) > 1 and all(self.tools.is_parallel_safe(c.name) for c in tool_calls):
            with ThreadPoolExecutor(max_workers=min(len(tool_calls), 4)) as pool:
                dispatched = list(
                    pool.map(lambda c: self.tools.dispatch(c, step_index=step_index), tool_calls)
                )
        else:
            dispatched = []
            for call in tool_calls:
                self._raise_if_cancelled("before tool call")
                dispatched.append(self.tools.dispatch(call, step_index=step_index))

        tool_image_parts: list[ContentPart] = []
        tool_image_sources: list[str] = []
        for call, result in zip(tool_calls, dispatched, strict=True):
            if result.exit_code == 0 and self.tools.modifies_files(call.name):
                target_path = call.arguments.get("path")
                if target_path:
                    self.memory.record_modified_file(str(target_path))
            if result.exit_code == 0 and self.tools.terminates_loop(call.name):
                terminated = True
            self.memory.add_tool_result(result)
            if result.images:
                tool_image_sources.append(f"{call.name} ({call.id})")
                tool_image_parts.extend(copy.deepcopy(result.images))
            tool_results.append(result)

        if tool_image_parts:
            self.memory.add_tool_images(tool_image_parts, sources=tool_image_sources)

        post_stopped_detail = _env_stopped_detail(env)
        if post_stopped_detail is not None:
            terminated = True
            stop_reason = ENVIRONMENT_ERROR
            stop_detail = post_stopped_detail
        elif not terminated and self.hooks is not None:
            post_outcome = self.hooks.run(
                POST_STEP,
                HookContext(
                    event=POST_STEP,
                    env=env,
                    memory=self.memory,
                    step_index=step_index,
                    tool_calls=tool_calls,
                    tool_results=tool_results,
                    modifies_files_fn=self.tools.modifies_files,
                    state=self._hook_state,
                ),
            )
            self.last_post_step_outcome = post_outcome
            if post_outcome.blocked:
                terminated = True
                stop_reason = post_outcome.stop_reason or HOOK_BLOCKED
                stop_detail = post_outcome.combined_message

        trace = StepTrace(
            step_index=step_index,
            prompt_messages=prompt_snapshot,
            model_response={
                "content": content,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in tool_calls
                ],
                **assistant_fields,
            },
            tool_results=[tr.to_dict() for tr in tool_results],
            compaction_applied=compaction_applied,
            duration_s=time.time() - start_time,
            usage=step_usage,
            stop_reason=stop_reason,
            stop_detail=stop_detail,
        )

        return terminated, trace
