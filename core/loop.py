from __future__ import annotations

import copy
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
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
    ToolCall,
    ToolResult,
)
from core.usage import normalize_usage

_DEFAULTS = load_defaults()
_MAX_RUNAWAY_MEMORY_CHARS: int = int(_DEFAULTS["max_runaway_memory_chars"])
_MAX_PARALLEL_TOOL_WORKERS: int = max(1, int(_DEFAULTS["max_parallel_tool_workers"]))
_DISJOINT_WRITE_TOOL_NAMES: frozenset[str] = frozenset({"edit_file", "write_file"})
_ASK_SERIALIZED_PARALLEL_TOOLS: frozenset[str] = frozenset({"git_read", "subagent"})


@dataclass(frozen=True)
class _ToolBatch:
    """Ordered group of tool calls sharing a single execution mode."""

    calls: tuple[ToolCall, ...]
    parallel: bool


_MAX_ENV_UNWRAP_DEPTH: int = 16


def _requires_interactive_confirmation(env: Any) -> bool:
    """Returns True when ``env`` (or a wrapped inner env) is in interactive ``ask`` mode."""
    seen: set[int] = set()
    current = env
    for _ in range(_MAX_ENV_UNWRAP_DEPTH):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        mode = getattr(current, "permission_mode", None)
        if not isinstance(mode, str):
            mode = getattr(current, "mode", None)
        if isinstance(mode, str) and mode.strip().lower() == "ask":
            return True
        if mode is None and getattr(current, "confirm_handler", None) is not None:
            return True
        attrs = getattr(current, "__dict__", None)
        current = attrs.get("_inner") if isinstance(attrs, dict) else None
    return False


def _resolve_disjoint_write_path(call: ToolCall, env: Any) -> Path | None:
    """Resolves a workspace write target path for disjoint-edit batching, or ``None`` if unsafe."""
    if env is None or not isinstance(call.arguments, dict):
        return None
    if "_raw_arguments" in call.arguments:
        return None
    raw_path = call.arguments.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    resolve_fn = getattr(env, "resolve_path", None)
    if not callable(resolve_fn):
        return None
    try:
        resolved = resolve_fn(raw_path)
    except Exception:
        return None
    if isinstance(resolved, Path):
        return resolved
    if isinstance(resolved, str) and resolved:
        return Path(resolved)
    return None


def _is_case_insensitive_dir(directory: Path) -> bool:
    """Best-effort check for whether ``directory`` resides on a case-insensitive filesystem."""
    if os.name == "nt":
        return True
    probe = directory
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    if probe.name and probe.name.swapcase() != probe.name:
        alt = probe.parent / probe.name.swapcase()
        try:
            return os.path.samefile(probe, alt)
        except OSError:
            return False
    try:
        with os.scandir(probe) as entries:
            for entry in entries:
                swapped = entry.name.swapcase()
                if swapped == entry.name:
                    continue
                alt = probe / swapped
                try:
                    return os.path.samefile(entry.path, alt)
                except OSError:
                    return False
    except OSError:
        pass
    return sys.platform == "darwin"


def _same_existing_path(a: Path, b: Path) -> bool:
    if a == b:
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _canonical_overlap_key(path: Path) -> tuple[Path, tuple[str, ...]]:
    """Splits ``path`` into its deepest existing prefix and normalized non-existent tail."""
    existing = path
    tail: list[str] = []
    while not existing.exists() and existing.parent != existing:
        tail.append(existing.name)
        existing = existing.parent
    case_insensitive = _is_case_insensitive_dir(existing)
    norm_tail = tuple(part.casefold() if case_insensitive else part for part in reversed(tail))
    return existing, norm_tail


def _paths_overlap_pair(candidate: Path, path: Path) -> bool:
    if candidate == path or candidate in path.parents or path in candidate.parents:
        return True
    if os.path.normcase(str(candidate)) == os.path.normcase(str(path)):
        return True
    cand_base, cand_tail = _canonical_overlap_key(candidate)
    path_base, path_tail = _canonical_overlap_key(path)
    if _same_existing_path(cand_base, path_base):
        min_len = min(len(cand_tail), len(path_tail))
        if cand_tail[:min_len] == path_tail[:min_len]:
            return True
    if not cand_tail and any(_same_existing_path(cand_base, anc) for anc in path_base.parents):
        return True
    if not path_tail and any(_same_existing_path(path_base, anc) for anc in cand_base.parents):
        return True
    return False


def _paths_overlap(candidate: Path, existing: list[Path]) -> bool:
    """Returns True when ``candidate`` equals or aliases/overlaps any path in ``existing``."""
    return any(_paths_overlap_pair(candidate, path) for path in existing)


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


def _resolve_effective_call(tools: Any, call: ToolCall) -> ToolCall:
    """Resolves a valid ``tool_call`` indirection to its target call, or returns ``call``."""
    resolver = getattr(tools, "resolve_effective_call", None)
    if callable(resolver):
        resolved = resolver(call)
        if isinstance(resolved, ToolCall):
            return resolved
    return call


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
        max_parallel_tool_workers: int | None = None,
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
        if max_parallel_tool_workers is not None:
            if (
                isinstance(max_parallel_tool_workers, bool)
                or not isinstance(max_parallel_tool_workers, int)
                or max_parallel_tool_workers < 1
            ):
                raise ValueError(
                    f"Unsupported max_parallel_tool_workers: {max_parallel_tool_workers!r}. "
                    "Must be a positive integer."
                )
            self.max_parallel_tool_workers: int = max_parallel_tool_workers
        else:
            self.max_parallel_tool_workers = _MAX_PARALLEL_TOOL_WORKERS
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

    def _is_parallel_safe_call(self, call: ToolCall, *, interactive_ask: bool) -> bool:
        effective = _resolve_effective_call(self.tools, call)
        if not self.tools.is_parallel_safe(effective.name):
            return False
        if self.tools.terminates_loop(effective.name):
            return False
        if interactive_ask and (
            effective.name in _ASK_SERIALIZED_PARALLEL_TOOLS
            or self.tools.modifies_files(effective.name)
        ):
            return False
        tool_lookup = getattr(self.tools, "registered_tools", None)
        if callable(tool_lookup):
            tool = tool_lookup().get(effective.name)
            call_safe_fn = getattr(tool, "is_call_parallel_safe", None)
            if callable(call_safe_fn) and not call_safe_fn(effective.arguments):
                return False
        return True

    def _resolve_disjoint_write_call(
        self,
        call: ToolCall,
        env: Any,
        *,
        interactive_ask: bool,
    ) -> Path | None:
        if interactive_ask or call.name not in _DISJOINT_WRITE_TOOL_NAMES:
            return None
        if not self.tools.modifies_files(call.name) or self.tools.terminates_loop(call.name):
            return None
        return _resolve_disjoint_write_path(call, env)

    def _partition_tool_calls(
        self,
        tool_calls: list[ToolCall],
        env: Any,
    ) -> list[_ToolBatch]:
        """Partitions tool calls into ordered parallel-safe, disjoint-write, and barrier batches."""
        interactive_ask = _requires_interactive_confirmation(env)
        batches: list[_ToolBatch] = []
        current_kind: str | None = None
        current_calls: list[ToolCall] = []
        current_write_paths: list[Path] = []

        def _flush() -> None:
            nonlocal current_kind
            if current_calls:
                batches.append(
                    _ToolBatch(
                        calls=tuple(current_calls),
                        parallel=current_kind in ("parallel_safe", "disjoint_write")
                        and len(current_calls) > 1,
                    )
                )
                current_calls.clear()
                current_write_paths.clear()
            current_kind = None

        for call in tool_calls:
            if self._is_parallel_safe_call(call, interactive_ask=interactive_ask):
                if current_kind != "parallel_safe":
                    _flush()
                    current_kind = "parallel_safe"
                current_calls.append(call)
                continue

            write_path = self._resolve_disjoint_write_call(
                call, env, interactive_ask=interactive_ask
            )
            if write_path is not None:
                if current_kind != "disjoint_write" or _paths_overlap(
                    write_path, current_write_paths
                ):
                    _flush()
                    current_kind = "disjoint_write"
                current_calls.append(call)
                current_write_paths.append(write_path)
                continue

            _flush()
            batches.append(_ToolBatch(calls=(call,), parallel=False))

        _flush()
        return batches

    def _execute_parallel_batch(
        self,
        batch: _ToolBatch,
        *,
        step_index: int,
    ) -> list[ToolResult]:
        """Executes a parallel batch in a bounded pool while preserving order and cancellation."""
        worker_count = min(len(batch.calls), self.max_parallel_tool_workers)
        if worker_count <= 1:
            results: list[ToolResult] = []
            for idx, call in enumerate(batch.calls):
                if idx > 0:
                    self._raise_if_cancelled("before tool call")
                results.append(self.tools.dispatch(call, step_index=step_index))
            return results

        batch_cancelled = threading.Event()

        def _dispatch_call(call: ToolCall) -> ToolResult:
            if batch_cancelled.is_set():
                raise ModelCancelledError("Turn cancelled (before tool call).")
            try:
                self._raise_if_cancelled("before tool call")
                return self.tools.dispatch(call, step_index=step_index)
            except ModelCancelledError:
                batch_cancelled.set()
                raise

        pool = ThreadPoolExecutor(max_workers=worker_count)
        futures = [pool.submit(_dispatch_call, call) for call in batch.calls]
        try:
            return [fut.result() for fut in futures]
        except BaseException:
            batch_cancelled.set()
            for fut in futures:
                fut.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _dispatch_tool_calls(
        self,
        tool_calls: list[ToolCall],
        *,
        step_index: int,
        env: Any,
    ) -> list[ToolResult]:
        """Dispatches partitioned tool batches in order with cooperative cancellation checks."""
        batches = self._partition_tool_calls(tool_calls, env)
        dispatched: list[ToolResult] = []
        for batch in batches:
            self._raise_if_cancelled("before tool batch")
            if batch.parallel:
                dispatched.extend(self._execute_parallel_batch(batch, step_index=step_index))
            else:
                for idx, call in enumerate(batch.calls):
                    if idx > 0:
                        self._raise_if_cancelled("before tool call")
                    dispatched.append(self.tools.dispatch(call, step_index=step_index))
        return dispatched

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

        dispatched = self._dispatch_tool_calls(tool_calls, step_index=step_index, env=env)

        tool_image_parts: list[ContentPart] = []
        tool_image_sources: list[str] = []
        effective_calls: list[ToolCall] = []
        for call, result in zip(tool_calls, dispatched, strict=True):
            effective = _resolve_effective_call(self.tools, call)
            effective_calls.append(effective)
            if result.exit_code == 0 and self.tools.modifies_files(effective.name):
                target_path = (
                    effective.arguments.get("path")
                    if isinstance(effective.arguments, dict)
                    else None
                )
                if target_path:
                    self.memory.record_modified_file(str(target_path))
            if result.exit_code == 0 and self.tools.terminates_loop(effective.name):
                terminated = True
            self.memory.add_tool_result(result)
            if result.images:
                tool_image_sources.append(f"{effective.name} ({call.id})")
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
                    tool_calls=effective_calls,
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
