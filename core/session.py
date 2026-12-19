"""Run lifecycle: the step driver, session discovery, and resumption.

The step driver owns the retry-and-give-up policy for a single turn. The session
half owns "which previous run do I mean, what does it contain, and how do I load
it" — including rebuilding a conversation from a persisted trace. Both are pure
bookkeeping around :class:`~core.loop.AgentLoop`, so batch runs, the CLI
session, and the TUI all share one policy.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TextIO

from core.defaults import load_defaults
from core.hooks import POST_TURN, PRE_TURN, HookContext, HookOutcome, HookRegistry
from core.loop import AgentLoop
from core.model import NonRetryableModelError, RateLimitError
from core.protocols import (
    DeadlineAwareModel,
    Model,
    ModelCancelledError,
    RateLimitAwareModel,
    StreamCallback,
)
from core.types import (
    ASSISTANT_EXTRA_KEYS,
    ENVIRONMENT_ERROR,
    HOOK_BLOCKED,
    RUNAWAY_GENERATION,
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    Message,
    StreamEvent,
    render_content_text,
)
from core.types import DOOM_LOOP as DOOM_LOOP

if TYPE_CHECKING:
    from core.tracer import Tracer

_DEFAULTS = load_defaults()

# finish_reason values, matching RunResult.finish_reason
COMPLETED = "completed"
MAX_STEPS_EXCEEDED = "max_steps_exceeded"
TIMEOUT = "timeout"
COST_LIMIT = "cost_limit"
INTERRUPTED = "interrupted"
RATE_LIMITED = "rate_limited"
ERROR = "error"

NOT_FOUND = "Session not found: no resumable session available"

# Enough history for numeric / substring session selectors to resolve.
SEARCH_LIMIT: int = int(_DEFAULTS["session_search_limit"])
SESSION_META_FILENAME: str = str(_DEFAULTS["session_meta_filename"])
SESSION_META_SCHEMA_VERSION: int = int(_DEFAULTS["session_meta_schema_version"])
_META_MAX_BYTES: int = int(_DEFAULTS["session_meta_max_bytes"])
_META_TITLE_MAX_CHARS: int = int(_DEFAULTS["session_meta_title_max_chars"])
PREVIEW_MAX_CHARS: int = int(_DEFAULTS["session_preview_max_chars"])
_TRACE_FULL_READ_MAX_BYTES: int = int(_DEFAULTS["session_trace_full_read_max_bytes"])
_TRACE_HEADER_MAX_BYTES: int = int(_DEFAULTS["session_trace_header_max_bytes"])
_JSONL_TAIL_CHUNK_BYTES: int = int(_DEFAULTS["session_jsonl_tail_chunk_bytes"])


DEFAULT_MAX_EMPTY_NUDGES: int = int(_DEFAULTS["max_empty_nudges"])
DEFAULT_MAX_TURN_NUDGES: int = int(_DEFAULTS["max_turn_nudges"])
DEFAULT_MAX_RUNAWAY_ABORTS: int = int(_DEFAULTS["max_runaway_aborts"])
_INCOMPLETE_NARRATION_MAX_CHARS: int = int(_DEFAULTS["incomplete_narration_max_chars"])
DEFAULT_FINISH_NUDGE = (
    "You did not call any tool in your last response. If you still have work, edits, "
    "or verification to do, continue using your tools now. Only when the entire task "
    "is complete and verified, call the `finish` tool with your final summary."
)
DEFAULT_INCOMPLETE_NUDGE = (
    "Your previous message stopped mid-action without a tool call or complete answer. "
    "Emit your next tool call now, or provide your complete answer or question directly."
)
DEFAULT_RUNAWAY_NUDGE = (
    "[Harness guard] Your previous response was aborted due to repetitive or runaway text "
    "without a tool call. Do not write commentary or repeat plans—emit your next tool call (or "
    "`finish` if the task is complete and verified) immediately."
)
DEFAULT_INTERACTIVE_RUNAWAY_NUDGE = (
    "[Harness guard] Your previous response was aborted due to repetitive or runaway text "
    "without a tool call. Do not write commentary or repeat plans—emit your next tool call "
    "directly, or provide a concise final answer if the task is complete."
)


@dataclass(frozen=True)
class StepOutcome:
    """Where a turn stopped, and which step index to continue from."""

    finished: bool
    reason: str
    next_step: int
    detail: str | None = None


@dataclass(frozen=True)
class StepContinuationDecision:
    """Decision on whether a completed step ends the turn, continues, or needs a nudge."""

    action: str
    message: str = ""
    nudge_prompt: str = ""
    stop_reason: str | None = None


def _looks_like_trailing_colon_announcement(text: str) -> bool:
    """Returns True when short prose ends with ':' as a mid-turn lead-in without a tool call."""
    stripped = text.strip()
    if not stripped or len(stripped) > _INCOMPLETE_NARRATION_MAX_CHARS:
        return False
    if stripped.endswith("?") or stripped.endswith("://") or "```" in stripped:
        return False
    return stripped.endswith(":")


def _classify_incomplete_no_tool_turn(step_trace: Any) -> str | None:
    """Classifies clearly incomplete no-tool turns for interactive guard mode, or returns None."""
    model_resp = getattr(step_trace, "model_response", None)
    resp = model_resp if isinstance(model_resp, dict) else {}
    if resp.get("finish_reason") == "length":
        return "length"
    text = render_content_text(resp.get("content"))
    if not text.strip():
        return "empty"
    if _looks_like_trailing_colon_announcement(text):
        return "narration"
    return None


class TurnContinuationState:
    """Tracks empty-turn, incomplete-turn, and runaway-generation nudges across one turn."""

    def __init__(
        self,
        *,
        require_finish_tool: bool = False,
        guard_incomplete_turns: bool = False,
        max_empty_nudges: int = DEFAULT_MAX_EMPTY_NUDGES,
        max_turn_nudges: int | None = None,
        max_runaway_aborts: int = DEFAULT_MAX_RUNAWAY_ABORTS,
        finish_nudge: str = DEFAULT_FINISH_NUDGE,
        incomplete_nudge: str = DEFAULT_INCOMPLETE_NUDGE,
        runaway_nudge: str | None = None,
    ):
        self.require_finish_tool = bool(require_finish_tool)
        self.guard_incomplete_turns = bool(guard_incomplete_turns)
        self.max_empty_nudges = max_empty_nudges
        if max_turn_nudges is not None:
            self.max_turn_nudges: int | None = max_turn_nudges
        elif self.guard_incomplete_turns and not self.require_finish_tool:
            self.max_turn_nudges = DEFAULT_MAX_TURN_NUDGES
        else:
            self.max_turn_nudges = None
        self.max_runaway_aborts = max_runaway_aborts
        self.finish_nudge = finish_nudge
        self.incomplete_nudge = incomplete_nudge
        self.runaway_nudge = (
            runaway_nudge
            if runaway_nudge is not None
            else (
                DEFAULT_RUNAWAY_NUDGE
                if self.require_finish_tool
                else DEFAULT_INTERACTIVE_RUNAWAY_NUDGE
            )
        )
        self.consecutive_empty_nudges = 0
        self.total_empty_nudges = 0
        self.runaway_aborts = 0

    def evaluate(
        self,
        *,
        is_finished: bool,
        step_trace: Any,
        completed_step: int,
        has_remaining_steps: bool,
    ) -> StepContinuationDecision:
        """Evaluates whether the turn finished, continues, or requires a continuation nudge."""
        tool_calls = step_trace.model_response.get("tool_calls") or []
        if tool_calls:
            self.consecutive_empty_nudges = 0

        if not is_finished:
            return StepContinuationDecision(action="continue")

        if tool_calls or not (self.require_finish_tool or self.guard_incomplete_turns):
            return StepContinuationDecision(action="finished")

        runaway_abort = step_trace.model_response.get("runaway_abort")
        if isinstance(runaway_abort, str) and runaway_abort:
            self.runaway_aborts += 1
            if self.runaway_aborts > self.max_runaway_aborts:
                detail = (
                    f"Aborted after {self.runaway_aborts} runaway no-tool generations "
                    f"(last: {runaway_abort})."
                )
                return StepContinuationDecision(
                    action="stop_runaway",
                    message=detail,
                    stop_reason=RUNAWAY_GENERATION,
                )
            if not has_remaining_steps:
                return StepContinuationDecision(
                    action="max_steps",
                    stop_reason=MAX_STEPS_EXCEEDED,
                )
            return StepContinuationDecision(
                action="nudge_runaway",
                message=(
                    f"Step {completed_step} aborted ({runaway_abort}); nudging model to "
                    f"emit a tool call ({self.runaway_aborts}/{self.max_runaway_aborts})..."
                ),
                nudge_prompt=self.runaway_nudge,
            )

        incomplete_kind: str | None = None
        if not self.require_finish_tool:
            incomplete_kind = _classify_incomplete_no_tool_turn(step_trace)
            if incomplete_kind is None:
                return StepContinuationDecision(action="finished")

        self.consecutive_empty_nudges += 1
        self.total_empty_nudges += 1
        if self.consecutive_empty_nudges > self.max_empty_nudges:
            msg = (
                f"Model stopped without calling finish after {self.max_empty_nudges} "
                "continuation prompts; ending run."
                if self.require_finish_tool
                else (
                    f"Model returned {self.max_empty_nudges} consecutive incomplete responses "
                    "without tools; ending turn."
                )
            )
            return StepContinuationDecision(action="stop_empty", message=msg)
        if self.max_turn_nudges is not None and self.total_empty_nudges > self.max_turn_nudges:
            return StepContinuationDecision(
                action="stop_empty",
                message=(
                    f"Reached per-turn continuation nudge limit ({self.max_turn_nudges}); "
                    "ending turn."
                ),
            )
        if not has_remaining_steps:
            return StepContinuationDecision(
                action="max_steps",
                stop_reason=MAX_STEPS_EXCEEDED,
            )
        if self.require_finish_tool:
            return StepContinuationDecision(
                action="nudge_empty",
                message=(
                    f"No tool call at step {completed_step}; prompting model to continue or call "
                    f"finish ({self.consecutive_empty_nudges}/{self.max_empty_nudges})..."
                ),
                nudge_prompt=self.finish_nudge,
            )
        cap = self.max_turn_nudges or self.max_empty_nudges
        return StepContinuationDecision(
            action="nudge_empty",
            message=(
                f"Incomplete no-tool turn ({incomplete_kind}) at step {completed_step}; "
                f"prompting model to continue ({self.total_empty_nudges}/{cap})..."
            ),
            nudge_prompt=self.incomplete_nudge,
        )


class CliStreamRenderer:
    """Streams incremental reasoning, assistant prose, and tool-call announcements to stdout."""

    def __init__(self, out: TextIO | None = None):
        self.out = out
        self._in_reasoning: bool = False
        self._in_text: bool = False
        self._emitted_text: bool = False
        self._pending_tools: dict[int, str] = {}
        self._announced_tools: set[int] = set()
        self._needs_newline: bool = False

    def _stream(self) -> TextIO:
        return self.out if self.out is not None else sys.stdout

    @staticmethod
    def _dim(out: TextIO, text: str) -> str:
        if not os.environ.get("NO_COLOR") and hasattr(out, "isatty") and out.isatty():
            return f"\033[2m{text}\033[0m"
        return text

    def _flush_pending_tools(self, out: TextIO) -> None:
        if not self._pending_tools:
            return
        wrote = False
        for idx, name in sorted(self._pending_tools.items()):
            if idx in self._announced_tools:
                continue
            self._announced_tools.add(idx)
            if self._needs_newline:
                out.write("\n")
                self._needs_newline = False
            self._in_reasoning = False
            self._in_text = False
            out.write(self._dim(out, f"⏳ Calling {name}...\n"))
            wrote = True
        self._pending_tools.clear()
        if wrote:
            out.flush()

    def handle_event(self, event: StreamEvent) -> None:
        """Writes one incremental stream event and flushes immediately."""
        out = self._stream()
        if event.kind == STREAM_REASONING:
            if not event.text:
                return
            if not self._in_reasoning:
                if self._needs_newline:
                    out.write("\n")
                out.write(self._dim(out, "💭 "))
                self._in_reasoning = True
                self._in_text = False
            out.write(self._dim(out, event.text))
            self._needs_newline = not event.text.endswith("\n")
            out.flush()
        elif event.kind == STREAM_TEXT:
            if not event.text:
                return
            if self._in_reasoning:
                if self._needs_newline:
                    out.write("\n")
                self._in_reasoning = False
            self._in_text = True
            out.write(event.text)
            self._emitted_text = True
            self._needs_newline = not event.text.endswith("\n")
            out.flush()
        elif event.kind == STREAM_TOOL_CALL:
            if event.tool_index is not None and event.tool_name:
                self._pending_tools[event.tool_index] = event.tool_name
        elif event.kind == STREAM_DONE:
            self._flush_pending_tools(out)
            if self._needs_newline:
                out.write("\n")
                self._needs_newline = False
                out.flush()

    def __call__(self, event: StreamEvent) -> None:
        self.handle_event(event)

    def finish_step(self) -> bool:
        """Ends the active streamed step cleanly and returns whether assistant prose was printed."""
        out = self._stream()
        self._flush_pending_tools(out)
        if self._needs_newline:
            out.write("\n")
            out.flush()
        emitted_text = self._emitted_text
        self._in_reasoning = False
        self._in_text = False
        self._emitted_text = False
        self._pending_tools.clear()
        self._announced_tools.clear()
        self._needs_newline = False
        return emitted_text


def rate_limit_wait(model: Model) -> float:
    """Cumulative seconds ``model`` has spent honouring provider rate limits."""
    raw = (
        model.total_rate_limit_wait_s
        if isinstance(model, RateLimitAwareModel)
        else getattr(model, "total_rate_limit_wait_s", 0.0)
    )
    try:
        return float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0


def extract_finish_tool_output(step_trace: Any) -> str | None:
    """Returns the output from a successful ``finish`` tool call in ``step_trace``, if any."""
    results = getattr(step_trace, "tool_results", None) or []
    tool_calls = step_trace.model_response.get("tool_calls") or []
    finish_ids = {
        tc.get("id")
        for tc in tool_calls
        if isinstance(tc, dict) and tc.get("name") == "finish" and tc.get("id")
    }
    if finish_ids:
        for res in results:
            if isinstance(res, dict) and res.get("call_id") in finish_ids:
                if int(res.get("exit_code", 0) or 0) == 0:
                    return str(res.get("output", ""))
                return None
    for idx, tc in enumerate(tool_calls):
        if (
            isinstance(tc, dict)
            and tc.get("name") == "finish"
            and idx < len(results)
            and isinstance(results[idx], dict)
        ):
            if int(results[idx].get("exit_code", 0) or 0) == 0:
                return str(results[idx].get("output", ""))
            return None
    return None


def _final_response_text(step_trace: Any) -> str:
    content = step_trace.model_response.get("content", "")
    if isinstance(content, str) and content.strip():
        return content
    finish_output = extract_finish_tool_output(step_trace)
    if finish_output is not None:
        return finish_output
    results = getattr(step_trace, "tool_results", None) or []
    if results and isinstance(results[-1], dict):
        return str(results[-1].get("output", ""))
    return content if isinstance(content, str) else ""


@dataclass
class _RunLoopState:
    """Mutable step-loop state shared across helpers within ``run_steps``."""

    start_step: int
    max_steps: int | None
    step_idx: int
    continuation: TurnContinuationState
    step_attempts: int = 0
    turn_outcome: StepOutcome | None = None
    max_cost_usd: float | None = None
    cost_getter: Callable[[], float | None] | None = None

    def has_remaining_steps(self) -> bool:
        return self.max_steps is None or (self.step_idx - self.start_step) < self.max_steps

    def advance_step(self) -> int:
        completed_step = self.step_idx
        self.step_attempts = 0
        self.step_idx += 1
        return completed_step

    def finish_with(self, outcome: StepOutcome) -> StepOutcome:
        self.turn_outcome = outcome
        return outcome


@dataclass(frozen=True)
class _StepExecutionResult:
    """Result of a single ``loop.step`` attempt inside ``_execute_step_with_retry``."""

    status: str  # "ok", "retry", or "stop"
    is_finished: bool = False
    step_trace: Any = None
    outcome: StepOutcome | None = None


def _finish_stream_step(on_stream: StreamCallback | None) -> bool:
    finish_fn = getattr(on_stream, "finish_step", None) if on_stream is not None else None
    if callable(finish_fn):
        return bool(finish_fn())
    return False


def _check_cost_limit(state: _RunLoopState, tracer: Tracer) -> StepOutcome | None:
    if state.max_cost_usd is None or state.cost_getter is None:
        return None
    spent = state.cost_getter()
    if spent is not None and spent >= state.max_cost_usd:
        detail = f"Cost limit reached (${spent:.4f} >= ${state.max_cost_usd:.4f})."
        tracer.log(f"\n🛑 {detail}")
        return StepOutcome(False, COST_LIMIT, state.step_idx, detail=detail)
    return None


def _check_pre_turn_guards(
    env: Any, hooks: Any, start_step: int, tracer: Tracer
) -> StepOutcome | None:
    if env is not None and not getattr(env, "is_running", True):
        detail = "Container or execution environment is no longer running."
        tracer.log(f"\n🛑 Stopping loop ({ENVIRONMENT_ERROR}): {detail}")
        return StepOutcome(False, ENVIRONMENT_ERROR, start_step, detail=detail)

    if isinstance(hooks, HookRegistry):
        pre_turn = hooks.run(PRE_TURN, HookContext(event=PRE_TURN, env=env, step_index=start_step))
        if pre_turn.blocked:
            detail = pre_turn.combined_message or "Turn blocked by pre_turn hook."
            tracer.log(f"\n🛑 {detail}")
            return StepOutcome(
                False, pre_turn.stop_reason or HOOK_BLOCKED, start_step, detail=detail
            )
    return None


def _check_step_budget(
    model: Model,
    state: _RunLoopState,
    tracer: Tracer,
    deadline: float | None,
) -> StepOutcome | None:
    effective_deadline = (deadline + rate_limit_wait(model)) if deadline else None
    if effective_deadline and time.time() > effective_deadline:
        tracer.log("\n⚠️ Task reached maximum allowed timeout.")
        return StepOutcome(False, TIMEOUT, state.step_idx)

    cost_outcome = _check_cost_limit(state, tracer)
    if cost_outcome is not None:
        return cost_outcome

    if effective_deadline and isinstance(model, DeadlineAwareModel):
        model.set_deadline(effective_deadline)
    return None


def _execute_step_with_retry(
    loop: AgentLoop,
    state: _RunLoopState,
    tracer: Tracer,
    *,
    max_retries: int,
    retry_delay: float,
    propagate_interrupts: bool,
    on_stream: StreamCallback | None,
) -> _StepExecutionResult:
    """Runs one ``loop.step`` call and classifies cancellation, terminal errors, and retries."""
    try:
        is_finished, step_trace = loop.step(step_index=state.step_idx)
    except KeyboardInterrupt:
        _finish_stream_step(on_stream)
        if propagate_interrupts:
            raise
        tracer.log("\n⚠️ Interrupted by user (Ctrl+C).")
        return _StepExecutionResult("stop", outcome=StepOutcome(False, INTERRUPTED, state.step_idx))
    except ModelCancelledError:
        _finish_stream_step(on_stream)
        if propagate_interrupts:
            raise
        tracer.log("\n⚠️ Cancelled by user (Esc).")
        return _StepExecutionResult("stop", outcome=StepOutcome(False, INTERRUPTED, state.step_idx))
    except TimeoutError as exc:
        _finish_stream_step(on_stream)
        tracer.log(f"\n⚠️ Task reached maximum allowed timeout: {exc}")
        return _StepExecutionResult("stop", outcome=StepOutcome(False, TIMEOUT, state.step_idx))
    except RateLimitError as exc:
        _finish_stream_step(on_stream)
        tracer.log(
            f"\n🛑 Step {state.step_idx} rate limited (HTTP 429): {exc}\n"
            "Progress has been saved. You can resume this benchmark with --resume once rate limits reset."
        )
        return _StepExecutionResult(
            "stop", outcome=StepOutcome(False, RATE_LIMITED, state.step_idx)
        )
    except NonRetryableModelError as exc:
        _finish_stream_step(on_stream)
        tracer.log(f"\n❌ Step {state.step_idx} failed with non-retryable model error: {exc}")
        return _StepExecutionResult("stop", outcome=StepOutcome(False, ERROR, state.step_idx))
    except Exception as exc:
        _finish_stream_step(on_stream)
        if _retry_step(
            exc, state.step_idx, state.step_attempts + 1, max_retries, retry_delay, tracer
        ):
            state.step_attempts += 1
            return _StepExecutionResult("retry")
        return _StepExecutionResult("stop", outcome=StepOutcome(False, ERROR, state.step_idx))

    return _StepExecutionResult("ok", is_finished=is_finished, step_trace=step_trace)


def _record_completed_step(
    loop: AgentLoop,
    state: _RunLoopState,
    tracer: Tracer,
    step_trace: Any,
    on_stream: StreamCallback | None,
) -> tuple[int, StepOutcome | None]:
    streamed_text = _finish_stream_step(on_stream)
    if streamed_text and hasattr(tracer, "_suppress_next_text"):
        tracer._suppress_next_text = True
    tracer.record_step(step_trace)
    completed_step = state.advance_step()

    stop_reason = getattr(step_trace, "stop_reason", None)
    if isinstance(stop_reason, str) and stop_reason:
        raw_detail = getattr(step_trace, "stop_detail", None)
        detail = raw_detail if isinstance(raw_detail, str) and raw_detail else stop_reason
        tracer.log(f"\n🛑 Stopping loop ({stop_reason}): {detail}")
        return completed_step, StepOutcome(False, stop_reason, state.step_idx, detail=detail)

    post_outcome = getattr(loop, "last_post_step_outcome", None)
    if isinstance(post_outcome, HookOutcome) and post_outcome.messages:
        tracer.log(f"\n↪️ {post_outcome.combined_message}")
    return completed_step, None


def _handle_no_tool_calls(
    loop: AgentLoop,
    state: _RunLoopState,
    tracer: Tracer,
    *,
    is_finished: bool,
    step_trace: Any,
    completed_step: int,
    on_finish: Callable[[str], None] | None,
) -> StepOutcome | None:
    """Evaluates continuation/nudge policy and cost limits after a completed step."""
    decision = state.continuation.evaluate(
        is_finished=is_finished,
        step_trace=step_trace,
        completed_step=completed_step,
        has_remaining_steps=state.has_remaining_steps(),
    )
    if decision.action == "finished":
        if on_finish:
            on_finish(_final_response_text(step_trace))
        return StepOutcome(True, COMPLETED, state.step_idx)
    if decision.action == "stop_runaway":
        tracer.log(f"\n🛑 {decision.message}")
        return StepOutcome(False, RUNAWAY_GENERATION, state.step_idx, detail=decision.message)
    if decision.action == "stop_empty":
        tracer.log(f"\n⚠️ {decision.message}")
        if on_finish:
            on_finish(_final_response_text(step_trace))
        return StepOutcome(True, COMPLETED, state.step_idx)

    cost_outcome = _check_cost_limit(state, tracer)
    if cost_outcome is not None:
        return cost_outcome
    if decision.action == "max_steps":
        return StepOutcome(False, MAX_STEPS_EXCEEDED, state.step_idx)

    if decision.action == "nudge_runaway":
        tracer.log(f"\n⚠️ {decision.message}")
        loop.memory.add_user(decision.nudge_prompt)
    elif decision.action == "nudge_empty":
        tracer.log(f"\n↪️ {decision.message}")
        loop.memory.add_user(decision.nudge_prompt)
    return None


def _cleanup_run_steps(
    loop: AgentLoop,
    hooks: Any,
    env: Any,
    state: _RunLoopState,
    on_stream: StreamCallback | None,
    prev_on_stream: Any,
) -> None:
    if on_stream is not None:
        loop.on_stream = prev_on_stream
    if isinstance(hooks, HookRegistry):
        outcome = state.turn_outcome
        post_step_idx = outcome.next_step if outcome is not None else state.step_idx
        post_meta = (
            {"reason": outcome.reason, "finished": outcome.finished} if outcome is not None else {}
        )
        hooks.run(
            POST_TURN,
            HookContext(event=POST_TURN, env=env, step_index=post_step_idx, metadata=post_meta),
        )


def run_steps(
    model: Model,
    loop: AgentLoop,
    tracer: Tracer,
    start_step: int,
    max_steps: int | None,
    *,
    deadline: float | None = None,
    max_retries: int = 3,
    retry_delay: float = 5.0,
    on_finish: Callable[[str], None] | None = None,
    require_finish_tool: bool = False,
    max_empty_nudges: int = DEFAULT_MAX_EMPTY_NUDGES,
    max_runaway_aborts: int = DEFAULT_MAX_RUNAWAY_ABORTS,
    finish_nudge: str = DEFAULT_FINISH_NUDGE,
    propagate_interrupts: bool = False,
    on_stream: StreamCallback | None = None,
    max_cost_usd: float | None = None,
    cost_getter: Callable[[], float | None] | None = None,
) -> StepOutcome:
    """Drives the agent loop for up to ``max_steps`` steps, retrying transient errors.

    Time spent waiting out provider rate limits is added back to the deadline, so
    a throttled run is not charged for the provider's own backoff. When
    ``require_finish_tool`` is enabled, a plain-text turn with no tool calls is
    treated as a pause rather than completion and nudged to continue or call
    ``finish`` (up to ``max_empty_nudges`` consecutive times).
    """
    hooks = getattr(loop, "hooks", None) if isinstance(loop, AgentLoop) else None
    env = (
        getattr(getattr(loop, "tools", None), "env", None) if isinstance(loop, AgentLoop) else None
    )
    guard_outcome = _check_pre_turn_guards(env, hooks, start_step, tracer)
    if guard_outcome is not None:
        return guard_outcome

    state = _RunLoopState(
        start_step=start_step,
        max_steps=max_steps,
        step_idx=start_step,
        continuation=TurnContinuationState(
            require_finish_tool=require_finish_tool,
            max_empty_nudges=max_empty_nudges,
            max_runaway_aborts=max_runaway_aborts,
            finish_nudge=finish_nudge,
        ),
        max_cost_usd=max_cost_usd,
        cost_getter=cost_getter,
    )
    prev_on_stream = getattr(loop, "on_stream", None) if on_stream is not None else None
    if on_stream is not None:
        loop.on_stream = on_stream

    try:
        while state.has_remaining_steps():
            budget_outcome = _check_step_budget(model, state, tracer, deadline)
            if budget_outcome is not None:
                return state.finish_with(budget_outcome)

            attempt = _execute_step_with_retry(
                loop,
                state,
                tracer,
                max_retries=max_retries,
                retry_delay=retry_delay,
                propagate_interrupts=propagate_interrupts,
                on_stream=on_stream,
            )
            if attempt.outcome is not None:
                return state.finish_with(attempt.outcome)
            if attempt.status == "retry":
                continue

            completed_step, stop_outcome = _record_completed_step(
                loop, state, tracer, attempt.step_trace, on_stream
            )
            if stop_outcome is not None:
                return state.finish_with(stop_outcome)

            decision_outcome = _handle_no_tool_calls(
                loop,
                state,
                tracer,
                is_finished=attempt.is_finished,
                step_trace=attempt.step_trace,
                completed_step=completed_step,
                on_finish=on_finish,
            )
            if decision_outcome is not None:
                return state.finish_with(decision_outcome)

        return state.finish_with(StepOutcome(False, MAX_STEPS_EXCEEDED, state.step_idx))
    finally:
        _cleanup_run_steps(loop, hooks, env, state, on_stream, prev_on_stream)


def _retry_step(
    exc: Exception,
    step_idx: int,
    attempt: int,
    max_retries: int,
    retry_delay: float,
    tracer: Tracer,
) -> bool:
    """Logs and sleeps before a step retry. Returns False once retries run out."""
    if attempt > max_retries:
        tracer.log(f"\n❌ Step {step_idx} failed after {max_retries} retries: {exc}")
        return False
    sleep_s = retry_delay * attempt
    tracer.log(
        f"\n⚠️ Step {step_idx} encountered an error: {exc}\n"
        f"⏳ Sleeping {sleep_s:.1f}s and retrying step ({attempt}/{max_retries})..."
    )
    time.sleep(sleep_s)
    return True


def resolve_session_dir(
    runs_dir: Path,
    selector: str | Path | None,
    sessions: list[dict],
) -> tuple[Path | None, str]:
    """Resolves a session selector to a run directory.

    Accepts a run directory path, a run id, a 1-based index into ``sessions``,
    or a substring of a run id. ``None`` selects the most recent session.

    Returns:
        ``(run_dir, error)``; exactly one of the two is set.
    """
    if not selector:
        return (Path(sessions[0]["run_dir"]) if sessions else None), ""

    candidate = Path(selector)
    if candidate.is_dir():
        return candidate, ""
    if (runs_dir / str(selector)).is_dir():
        return runs_dir / str(selector), ""

    text = str(selector).strip()
    if text.isdigit():
        index = int(text) - 1
        if not 0 <= index < len(sessions):
            return None, f"Invalid session index: {selector} (found {len(sessions)} sessions)"
        return Path(sessions[index]["run_dir"]), ""

    for session in sessions:
        if text in session["run_id"]:
            return Path(session["run_dir"]), ""
    return None, NOT_FOUND


def load_session(
    runs_dir: Path,
    workspace: Path | None,
    selector: str | Path | None,
    *,
    search_limit: int = SEARCH_LIMIT,
) -> tuple[list[Message], dict]:
    """Loads a previous session's messages and metadata.

    Returns ``([], {"error": ...})`` when the selector cannot be resolved.
    """
    sessions = find_recent_sessions(runs_dir, workspace, limit=search_limit)
    target, error = resolve_session_dir(runs_dir, selector, sessions)
    if target is None or not target.is_dir():
        return [], {"error": error or NOT_FOUND}

    raw_messages, meta = load_session_messages(target)
    return [Message.from_dict(m) for m in raw_messages], meta


# --------------------------------------------------------------------------
# Reading persisted sessions & meta.json sidecars
# --------------------------------------------------------------------------

_ELLIPSIS = "..."


def normalize_session_title(
    text: str | None,
    max_chars: int = _META_TITLE_MAX_CHARS,
) -> str | None:
    """Normalizes a session title into a single bounded line, or returns ``None`` if empty."""
    if not isinstance(text, str):
        return None
    cleaned = " ".join(line.strip() for line in text.splitlines() if line.strip()).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned


def extract_session_title(
    messages: Sequence[Message | Mapping[str, Any]],
    meta: Mapping[str, Any] | None = None,
) -> str | None:
    """Extracts the best session title from sidecar metadata, task instruction, or first user turn."""
    if isinstance(meta, Mapping):
        if title := normalize_session_title(
            meta.get("title") if isinstance(meta.get("title"), str) else None
        ):
            return title
        task_meta = meta.get("task")
        if isinstance(task_meta, Mapping):
            raw_instr = task_meta.get("instruction")
            if title := normalize_session_title(raw_instr if isinstance(raw_instr, str) else None):
                return title
    for msg in messages:
        if isinstance(msg, Message):
            role = msg.role
            content: Any = msg.content
        elif isinstance(msg, Mapping):
            role = msg.get("role")
            content = msg.get("content")
        else:
            continue
        if role == "user" and content:
            if title := normalize_session_title(render_content_text(content)):
                return title
    return None


def write_session_meta(run_dir: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically writes ``<run_dir>/meta.json`` using a same-directory temp file and ``os.replace``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / SESSION_META_FILENAME
    encoded = json.dumps(dict(payload), separators=(",", ":"), ensure_ascii=False, default=str)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=run_dir,
            prefix=f".{SESSION_META_FILENAME}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(encoded + "\n")
            tmp.flush()
        os.replace(tmp_path, meta_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return meta_path


def read_session_meta(
    meta_path: Path,
    max_bytes: int = _META_MAX_BYTES,
) -> dict[str, Any] | None:
    """Reads and validates a lightweight ``meta.json`` sidecar, returning ``None`` if invalid."""
    try:
        size = meta_path.stat().st_size
        if size <= 0 or size > max_bytes:
            return None
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != SESSION_META_SCHEMA_VERSION:
        return None
    if not isinstance(data.get("task_id"), str):
        return None
    step_count = data.get("step_count")
    if isinstance(step_count, bool) or not isinstance(step_count, int) or step_count < 0:
        return None
    workspace = data.get("workspace")
    if workspace is not None and not isinstance(workspace, str):
        return None
    model = data.get("model")
    if model is not None and not isinstance(model, str):
        return None
    title = data.get("title")
    if title is not None and not isinstance(title, str):
        return None
    started_at = data.get("started_at")
    if not isinstance(started_at, str) or not started_at.strip():
        return None
    updated_at = data.get("updated_at")
    if not isinstance(updated_at, str) or not updated_at.strip():
        return None
    if not isinstance(data.get("finish_reason"), str):
        return None
    if "passed" in data and data["passed"] is not None and not isinstance(data["passed"], bool):
        return None
    return data


def _read_json(path: Path) -> dict[str, Any] | None:
    """Reads a JSON object, returning ``None`` for missing, unreadable, or malformed files."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _read_trace_header(
    path: Path,
    chunk_bytes: int = _TRACE_HEADER_MAX_BYTES,
    max_scan_bytes: int = _TRACE_FULL_READ_MAX_BYTES,
) -> dict[str, Any] | None:
    """Reads top-level metadata from ``trace.json`` without loading ``messages`` or ``steps``."""
    raw_chunks: list[bytes] = []
    total_read = 0
    text = ""
    found_cut: int | None = None
    try:
        with path.open("rb") as f:
            while total_read < max_scan_bytes:
                chunk = f.read(min(chunk_bytes, max_scan_bytes - total_read))
                if not chunk:
                    break
                raw_chunks.append(chunk)
                total_read += len(chunk)
                text = b"".join(raw_chunks).decode("utf-8", errors="ignore")
                cuts = [
                    idx
                    for marker in ('\n  "messages":', '\n  "steps":')
                    if (idx := text.find(marker)) != -1
                ]
                if cuts:
                    found_cut = min(cuts)
                    break
    except Exception:
        return None
    if found_cut is None:
        if not text:
            return None
        patch_cut = text.find('\n  "patch_diff":')
        if patch_cut == -1:
            return None
        found_cut = patch_cut
    prefix = text[:found_cut].rstrip().rstrip(",") + "\n}"
    try:
        data = json.loads(prefix)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _read_jsonl_steps(path: Path) -> list[dict[str, Any]]:
    """Streams an append-only trajectory into step records, skipping unreadable lines."""
    steps: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except Exception:
                    continue
                if isinstance(record, dict):
                    steps.append(record)
    except Exception:
        return steps
    return steps


def _read_first_jsonl_step(path: Path) -> dict[str, Any] | None:
    """Reads the first valid step record from ``trajectory.jsonl`` without scanning the whole file."""
    fallback: dict[str, Any] | None = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except Exception:
                    continue
                if not isinstance(record, dict):
                    continue
                if fallback is None:
                    fallback = record
                if not record.get("serialization_error") and record.get("prompt_messages"):
                    return record
    except Exception:
        return fallback
    return fallback


def _read_last_jsonl_step(
    path: Path, chunk_size: int = _JSONL_TAIL_CHUNK_BYTES
) -> dict[str, Any] | None:
    """Tail-reads ``trajectory.jsonl`` from EOF to find the latest valid step with prompts."""
    fallback: dict[str, Any] | None = None
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            pos = f.tell()
            carry = b""
            while pos > 0:
                read_size = min(chunk_size, pos)
                pos -= read_size
                f.seek(pos)
                buf = f.read(read_size) + carry
                lines = buf.split(b"\n")
                if pos > 0:
                    carry = lines[0]
                    candidate_lines = lines[1:]
                else:
                    carry = b""
                    candidate_lines = lines
                for raw_line in reversed(candidate_lines):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        record = json.loads(stripped.decode("utf-8", errors="replace"))
                    except Exception:
                        continue
                    if not isinstance(record, dict):
                        continue
                    if fallback is None:
                        fallback = record
                    if not record.get("serialization_error") and record.get("prompt_messages"):
                        return record
    except Exception:
        return fallback
    return fallback


def _count_jsonl_steps(path: Path, chunk_size: int = _JSONL_TAIL_CHUNK_BYTES) -> int:
    """Counts non-empty lines in ``trajectory.jsonl`` using bounded binary reads."""
    count = 0
    try:
        with path.open("rb") as f:
            carry = b""
            while chunk := f.read(chunk_size):
                buf = carry + chunk
                lines = buf.split(b"\n")
                carry = lines[-1]
                for line in lines[:-1]:
                    if line.strip():
                        count += 1
            if carry.strip():
                count += 1
    except Exception:
        return count
    return count


def _first_user_text(messages: Any) -> str:
    """Returns the first user message content, or ``""`` when there is none."""
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "user" and message.get("content"):
            return render_content_text(message["content"]).strip()
    return ""


def _preview_from_step(step: dict[str, Any] | None) -> str:
    """Returns the user prompt that opened a step, which is the session's first user turn."""
    return _first_user_text((step or {}).get("prompt_messages"))


def _clip_preview(text: str) -> str:
    """Bounds a preview to one display line."""
    if len(text) <= PREVIEW_MAX_CHARS:
        return text
    return text[: PREVIEW_MAX_CHARS - len(_ELLIPSIS)] + _ELLIPSIS


def _describe_session_from_meta(
    meta_file: Path,
    entry: Path,
    mtime: float,
    target_ws: str | None,
) -> dict[str, Any] | None:
    """Builds a session listing record directly from a validated ``meta.json`` sidecar."""
    meta = read_session_meta(meta_file)
    if meta is None:
        return None

    workspace_raw = meta.get("workspace")
    workspace = workspace_raw if isinstance(workspace_raw, str) and workspace_raw else None
    raw_title = (meta.get("title") or "").strip()
    record: dict[str, Any] = {
        "run_id": entry.name,
        "run_dir": str(entry),
        "task_id": meta["task_id"] or entry.name,
        "total_steps": meta["step_count"],
        "preview": _clip_preview(raw_title) or "(no user prompt)",
        "workspace": workspace,
        "mtime": mtime,
        "finish_reason": meta["finish_reason"],
        "matches_workspace": bool(target_ws and workspace and target_ws == workspace),
        "started_at": meta["started_at"],
        "updated_at": meta["updated_at"],
    }
    if meta.get("model") is not None:
        record["model"] = meta["model"]
    if isinstance(meta.get("passed"), bool):
        record["passed"] = meta["passed"]
    return record


def _describe_session(entry: Path, mtime: float, target_ws: str | None) -> dict[str, Any] | None:
    """Summarizes one run directory, or returns ``None`` when it is not a session.

    Prefers the lightweight ``meta.json`` sidecar when present and valid without
    opening ``trace.json`` or ``trajectory.jsonl``. Falls back to ``trace.json``
    (complete) and ``trajectory.jsonl`` (crashed) when ``meta.json`` is missing
    or corrupt.
    """
    trace_file = entry / "trace.json"
    jsonl_file = entry / "trajectory.jsonl"
    if not (trace_file.is_file() or jsonl_file.is_file()):
        return None

    meta_file = entry / SESSION_META_FILENAME
    if meta_file.is_file():
        meta_record = _describe_session_from_meta(meta_file, entry, mtime, target_ws)
        if meta_record is not None:
            return meta_record

    total_steps = 0
    preview = ""
    workspace: str | None = None
    finish_reason = ""
    task_id = entry.name

    if trace_file.is_file():
        try:
            trace_size = trace_file.stat().st_size
        except OSError:
            trace_size = 0
        data = (
            _read_json(trace_file)
            if trace_size <= _TRACE_FULL_READ_MAX_BYTES
            else (_read_trace_header(trace_file) or {})
        ) or {}
        total_steps = int(data.get("total_steps") or 0)
        workspace = data.get("workspace")
        finish_reason = data.get("finish_reason", "")
        task = data.get("task") or {}
        task_id = task.get("id") or entry.name
        preview = (task.get("instruction") or "").strip()
        if not preview and data.get("messages"):
            preview = _first_user_text(data["messages"])
        elif not preview and data.get("steps"):
            preview = _preview_from_step(data["steps"][-1])

    if (not preview or total_steps == 0) and jsonl_file.is_file():
        if total_steps == 0:
            total_steps = _count_jsonl_steps(jsonl_file)
        if not preview:
            first_step = _read_first_jsonl_step(jsonl_file)
            preview = _preview_from_step(first_step)
            if not preview:
                preview = _preview_from_step(_read_last_jsonl_step(jsonl_file))

    return {
        "run_id": entry.name,
        "run_dir": str(entry),
        "task_id": task_id,
        "total_steps": total_steps,
        "preview": _clip_preview(preview) or "(no user prompt)",
        "workspace": workspace,
        "mtime": mtime,
        "finish_reason": finish_reason,
        "matches_workspace": bool(target_ws and workspace and target_ws == workspace),
    }


def _pass1_ceiling(limit: int, target_ws: str | None) -> int:
    """How many recent runs the cheap first pass may inspect.

    Without a workspace to match there is nothing to search for, so the limit is
    the ceiling and the expensive second pass never runs.
    """
    return max(limit * 5, 50) if target_ws else limit


def _scan_for_matches(
    candidates: list[tuple[float, Path]],
    target_ws: str | None,
    limit: int,
    *,
    scan_all: bool,
    cheap_ceiling: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One pass over candidates, splitting them into workspace matches and the rest."""
    matching: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []

    for index, (mtime, entry) in enumerate(candidates):
        if scan_all:
            if index < cheap_ceiling:
                continue  # the cheap pass already inspected this one
        elif index >= cheap_ceiling:
            break  # the cheap pass stops at its ceiling
        record = _describe_session(entry, mtime, target_ws)
        if record is None:
            continue
        if record["matches_workspace"]:
            if len(matching) >= limit:
                break
            matching.append(record)
        elif not scan_all:
            others.append(record)

    return matching, others


def find_recent_sessions(
    runs_dir: Path | str,
    workspace: Path | str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Discovers previous sessions from ``runs_dir``, newest first, workspace matches first.

    Scans a cheap window of recent runs first and only walks the full history when
    that window contains no match, so an older session for the same repository
    stays reachable instead of being hidden by the scan ceiling.
    """
    base = Path(runs_dir)
    if not base.is_dir():
        return []

    target_ws = str(Path(workspace).resolve()) if workspace else None

    candidates: list[tuple[float, Path]] = []
    for entry in base.iterdir():
        if not entry.is_dir():
            continue
        try:
            mtime = entry.stat().st_mtime
        except Exception:
            mtime = 0.0
        candidates.append((mtime, entry))
    candidates.sort(key=lambda c: c[0], reverse=True)

    ceiling = _pass1_ceiling(limit, target_ws)
    matching: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for scan_all in (False, True):
        matching, found_others = _scan_for_matches(
            candidates, target_ws, limit, scan_all=scan_all, cheap_ceiling=ceiling
        )
        if not scan_all:
            others = found_others
        if matching or not target_ws:
            break

    combined = matching + others
    combined.sort(key=lambda s: (1 if s["matches_workspace"] else 0, s["mtime"]), reverse=True)
    return combined[:limit]


def _select_reconstruction_step(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """Returns the most recent step that actually recorded conversation state.

    When a step cannot be serialized, :meth:`core.tracer.Tracer.record_step`
    writes a placeholder carrying ``serialization_error`` and an empty
    ``prompt_messages``. Because reconstruction is driven by a single step's
    prompt snapshot, picking such a placeholder would silently discard the entire
    conversation on resume. We therefore walk backwards to the last step that
    recorded a real prompt.
    """
    for step in reversed(steps):
        if step.get("serialization_error"):
            continue
        if step.get("prompt_messages"):
            return step
    return steps[-1]


def _rebuild_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Restores OpenAI-shaped tool calls, keeping provider ``extra_content`` intact."""
    rebuilt = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        args = function.get("arguments") or call.get("arguments") or {}
        if not isinstance(args, str):
            args = json.dumps(args, default=str) if isinstance(args, dict) else str(args)
        entry: dict[str, Any] = {
            "id": call.get("id", ""),
            "type": "function",
            "function": {"name": function.get("name") or call.get("name", ""), "arguments": args},
        }
        if call.get("extra_content"):
            entry["extra_content"] = call["extra_content"]
        rebuilt.append(entry)
    return rebuilt


def _rebuild_assistant_message(response: dict[str, Any]) -> dict[str, Any]:
    """Rebuilds the assistant turn a step recorded, if it recorded anything."""
    content = response.get("content") or ""
    tool_calls = response.get("tool_calls") or []
    if not content and not tool_calls:
        return {}

    message: dict[str, Any] = {"role": "assistant", "content": content}
    for key in ASSISTANT_EXTRA_KEYS:
        if response.get(key) is not None:
            message[key] = response[key]
    if tool_calls and (rebuilt := _rebuild_tool_calls(tool_calls)):
        message["tool_calls"] = rebuilt
    return message


def reconstruct_messages_from_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconstructs the full conversation from a list of persisted step records."""
    if not steps:
        return []
    last_step = _select_reconstruction_step(steps)

    messages: list[dict[str, Any]] = [dict(m) for m in (last_step.get("prompt_messages") or [])]
    if assistant := _rebuild_assistant_message(last_step.get("model_response") or {}):
        messages.append(assistant)
    for result in last_step.get("tool_results") or []:
        if isinstance(result, dict) and "call_id" in result:
            messages.append(
                {
                    "role": "tool",
                    "content": result.get("output", ""),
                    "tool_call_id": result.get("call_id"),
                    "raw_log_path": result.get("raw_log_path"),
                }
            )
    return messages


def _extract_tool_exit_codes(steps: Any) -> dict[str, int]:
    """Extracts a ``call_id -> exit_code`` map from persisted trace/trajectory steps."""
    if not isinstance(steps, list):
        return {}
    exit_codes: dict[str, int] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        for result in step.get("tool_results") or []:
            if not isinstance(result, dict):
                continue
            call_id = result.get("call_id")
            raw_code = result.get("exit_code")
            if (
                isinstance(call_id, str)
                and call_id
                and isinstance(raw_code, int)
                and not isinstance(raw_code, bool)
            ):
                exit_codes[call_id] = raw_code
    return exit_codes


def load_session_messages(run_dir: Path | str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads reconstructed messages and metadata from a session directory.

    Prefers ``trace.json`` and falls back to ``trajectory.jsonl``, which is all a
    run that crashed mid-turn left behind.
    """
    dir_path = Path(run_dir)
    metadata: dict[str, Any] = {
        "run_id": dir_path.name,
        "run_dir": str(dir_path),
        "total_steps": 0,
        "workspace": None,
        "finish_reason": "unknown",
    }

    trace_file = dir_path / "trace.json"
    jsonl_file = dir_path / "trajectory.jsonl"
    meta_file = dir_path / SESSION_META_FILENAME
    sidecar = read_session_meta(meta_file) if meta_file.is_file() else None

    def _merge_sidecar(meta_dict: dict[str, Any]) -> dict[str, Any]:
        if sidecar is None:
            return meta_dict
        if sidecar.get("title"):
            meta_dict["title"] = sidecar["title"]
        if sidecar.get("model") is not None:
            meta_dict["model"] = sidecar["model"]
        if meta_dict.get("workspace") is None and sidecar.get("workspace"):
            meta_dict["workspace"] = sidecar["workspace"]
        if meta_dict.get("finish_reason") == "unknown" and sidecar.get("finish_reason"):
            meta_dict["finish_reason"] = sidecar["finish_reason"]
        meta_dict["total_steps"] = max(
            int(meta_dict.get("total_steps") or 0), sidecar["step_count"]
        )
        if isinstance(sidecar.get("passed"), bool):
            meta_dict["passed"] = sidecar["passed"]
        return meta_dict

    if trace_file.is_file():
        try:
            trace_size = trace_file.stat().st_size
        except OSError:
            trace_size = 0
        data: dict[str, Any] | None = None
        if trace_size <= _TRACE_FULL_READ_MAX_BYTES or not jsonl_file.is_file():
            data = _read_json(trace_file)
        else:
            data = _read_trace_header(trace_file)
            if data is None:
                data = _read_json(trace_file)

        if data is not None:
            metadata["total_steps"] = int(data.get("total_steps") or 0)
            metadata["workspace"] = data.get("workspace")
            metadata["finish_reason"] = data.get("finish_reason", "unknown")
            metadata["task"] = data.get("task", {})
            exit_codes = _extract_tool_exit_codes(data.get("steps"))
            if exit_codes:
                metadata["tool_exit_codes"] = exit_codes
            if isinstance(data.get("messages"), list) and data["messages"]:
                return data["messages"], _merge_sidecar(metadata)
            if data.get("steps"):
                return reconstruct_messages_from_steps(data["steps"]), _merge_sidecar(metadata)

    if jsonl_file.is_file():
        try:
            jsonl_size = jsonl_file.stat().st_size
        except OSError:
            jsonl_size = 0
        if jsonl_size <= _TRACE_FULL_READ_MAX_BYTES:
            steps = _read_jsonl_steps(jsonl_file)
            if steps:
                if not metadata["total_steps"]:
                    metadata["total_steps"] = len(steps)
                exit_codes = _extract_tool_exit_codes(steps)
                if exit_codes:
                    metadata["tool_exit_codes"] = exit_codes
                return reconstruct_messages_from_steps(steps), _merge_sidecar(metadata)
        else:
            last_step = _read_last_jsonl_step(jsonl_file)
            if last_step is not None:
                if not metadata["total_steps"]:
                    metadata["total_steps"] = _count_jsonl_steps(jsonl_file)
                exit_codes = _extract_tool_exit_codes([last_step])
                if exit_codes:
                    metadata["tool_exit_codes"] = exit_codes
                return reconstruct_messages_from_steps([last_step]), _merge_sidecar(metadata)

    return [], _merge_sidecar(metadata)
