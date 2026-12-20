"""Running an agent turn inside the full-screen TUI.

The TUI maintains its own turn loop because it must stay responsive, probe
for cooperative cancellation, and redraw between individual steps. This module
holds that TUI-specific runner: step rendering, cancellation probes, and
turn abort handling.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from core.defaults import load_defaults
from core.hooks import POST_TURN, PRE_TURN, HookContext, HookOutcome, HookRegistry
from core.loop import AgentLoop
from core.memory import Memory
from core.protocols import CancellableModel, Model, ModelCancelledError, StreamingModel
from core.session import TurnContinuationState, extract_finish_tool_output
from core.tracer import Tracer, _format_action_summary, _pair_calls_with_results, _preview
from core.types import (
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    Message,
    StepTrace,
    StreamEvent,
    render_content_text,
)

_DEFAULTS = load_defaults()
DEFAULT_STREAM: bool = bool(_DEFAULTS["stream"])
STREAM_REDRAW_INTERVAL: float = float(_DEFAULTS["stream_redraw_interval"])
MAX_STEPS_PER_TURN: int = int(_DEFAULTS["tui_max_steps_per_turn"])
THOUGHT_PREVIEW_CHARS = 80
ERROR_PREVIEW_CHARS = 60


def replay_messages(state: Any, messages: list[Message]) -> None:
    """Re-renders a restored conversation into the TUI transcript."""
    tool_outputs_by_id = {
        msg.tool_call_id: render_content_text(msg.content)
        for msg in messages
        if msg.role == "tool" and msg.tool_call_id
    }
    for message in messages:
        if message.role == "user" and message.content:
            rendered = render_content_text(message.content)
            if rendered:
                state.add_user(rendered)
        elif message.role == "assistant":
            rendered = render_content_text(message.content) if message.content else ""
            if rendered:
                state.add_agent(rendered)
            for call in message.tool_calls or []:
                state.add_action(_format_action_summary(call.name, call.arguments, color=False))
                if call.name == "finish" and not rendered.strip():
                    finish_text = tool_outputs_by_id.get(call.id, "").strip()
                    if finish_text:
                        state.add_agent(finish_text)


class TuiTurnRunner:
    """Executes agent turns for the TUI, redrawing the screen after every step."""

    def __init__(
        self,
        *,
        model: Model,
        loop: AgentLoop,
        memory: Memory,
        tracer: Tracer,
        state: Any,
        tui: Any,
        cache_stats: Callable[[], dict[str, Any]],
        step_index: int = 1,
        stream: bool = DEFAULT_STREAM,
        require_finish_tool: bool = False,
        guard_incomplete_turns: bool = False,
        cancel_probe_setter: Callable[[Callable[[], bool] | None], None] | None = None,
    ):
        self.model = model
        self.loop = loop
        self.memory = memory
        self.tracer = tracer
        self.state = state
        self.tui = tui
        self.cache_stats = cache_stats
        self.step_index = step_index
        self.stream = bool(stream)
        self.require_finish_tool = bool(require_finish_tool)
        self.guard_incomplete_turns = bool(guard_incomplete_turns)
        self.cancel_probe_setter = cancel_probe_setter
        self._last_stream_redraw: float = 0.0
        self._hit_max_steps: bool = False
        self._cancel_lock = threading.Lock()
        self._turn_cancelled = threading.Event()
        self._cancel_notice_emitted: bool = False

    def _reset_turn_cancel(self) -> None:
        with self._cancel_lock:
            self._turn_cancelled.clear()
            self._cancel_notice_emitted = False

    def _poll_cancel(self, *, notify: bool = False) -> bool:
        """Latches ``tui.check_cancel_requested()`` for the rest of the active turn."""
        emit_notice = False
        with self._cancel_lock:
            if not self._turn_cancelled.is_set() and self.tui.check_cancel_requested():
                self._turn_cancelled.set()
            if not self._turn_cancelled.is_set():
                return False
            if notify and not self._cancel_notice_emitted:
                self._cancel_notice_emitted = True
                emit_notice = True
        if emit_notice:
            self.state.add_system("⚠️ Cancelling… aborting the active request.")
            self.refresh()
        return True

    def refresh(self) -> None:
        """Updates the status area and requests a redraw from the main UI thread."""
        self.state.update_status(self.memory.stats(), self.cache_stats())
        if hasattr(self.tui, "request_redraw"):
            self.tui.request_redraw()
        elif getattr(self.tui, "stdscr", None):
            self.tui.draw(self.tui.stdscr)

    def run_turn(self, max_steps: int = MAX_STEPS_PER_TURN) -> None:
        """Runs one agent turn, honouring Esc cancellation and Ctrl+C interrupts."""
        turn_start = self.step_index
        self._hit_max_steps = False
        self._reset_turn_cancel()
        continuation = TurnContinuationState(
            require_finish_tool=self.require_finish_tool,
            guard_incomplete_turns=self.guard_incomplete_turns,
        )
        self.state.turn_active = True
        self._install_cancel_probe()
        self._install_status_reporter()
        hooks = getattr(self.loop, "hooks", None)
        env = getattr(getattr(self.loop, "tools", None), "env", None)
        try:
            if isinstance(hooks, HookRegistry):
                pre_turn = hooks.run(
                    PRE_TURN,
                    HookContext(event=PRE_TURN, env=env, step_index=self.step_index),
                )
                if pre_turn.blocked:
                    detail = pre_turn.combined_message or "Turn blocked by pre_turn hook."
                    self.state.add_system(f"⚠️ {detail}")
                    return
            stopped_early = False
            while (self.step_index - turn_start) < max_steps:
                if self._poll_cancel(notify=False):
                    self.abort_turn("cancelled by user (Esc)", at_step=self.step_index)
                    stopped_early = True
                    break
                has_remaining = (self.step_index + 1 - turn_start) < max_steps
                if not self._step_once(
                    continuation=continuation,
                    has_remaining_steps=has_remaining,
                ):
                    stopped_early = not self._hit_max_steps
                    break
            if not stopped_early:
                self.state.add_system(
                    f"⚠️ Stopped turn (max_steps): Reached {max_steps} steps without finishing."
                )
        finally:
            if isinstance(hooks, HookRegistry):
                hooks.run(
                    POST_TURN, HookContext(event=POST_TURN, env=env, step_index=self.step_index)
                )
            self.state.turn_active = False
            self._remove_status_reporter()
            self._remove_cancel_probe()
            self._reset_turn_cancel()
            self.refresh()

    def _on_stream_event(self, event: StreamEvent) -> None:
        """Routes incremental model stream events into TUIState and schedules throttled redraws."""
        if event.kind == STREAM_REASONING:
            if hasattr(self.state, "append_stream_reasoning"):
                self.state.append_stream_reasoning(event.text)
        elif event.kind == STREAM_TEXT:
            if hasattr(self.state, "append_stream_text"):
                self.state.append_stream_text(event.text)
        elif event.kind == STREAM_TOOL_CALL:
            if hasattr(self.state, "update_stream_tool") and event.tool_index is not None:
                self.state.update_stream_tool(
                    event.tool_index, event.tool_name, len(event.arguments_delta)
                )
        elif event.kind == STREAM_DONE:
            if hasattr(self.state, "end_stream"):
                self.state.end_stream()
            if hasattr(self.tui, "request_redraw"):
                self.tui.request_redraw()
            elif getattr(self.tui, "stdscr", None):
                self.tui.draw(self.tui.stdscr)
            return
        else:
            return

        now = time.monotonic()
        if (
            self._last_stream_redraw == 0.0
            or (now - self._last_stream_redraw) >= STREAM_REDRAW_INTERVAL
        ):
            self._last_stream_redraw = now
            if hasattr(self.tui, "request_redraw"):
                self.tui.request_redraw()
            elif getattr(self.tui, "stdscr", None):
                self.tui.draw(self.tui.stdscr)

    def _step_once(
        self,
        continuation: TurnContinuationState | None = None,
        *,
        has_remaining_steps: bool = True,
    ) -> bool:
        """Runs a single step and renders it. Returns False when the turn should stop."""
        use_stream = self.stream and isinstance(self.model, StreamingModel)
        prev_on_stream = getattr(self.loop, "on_stream", None) if use_stream else None
        if use_stream:
            self._last_stream_redraw = 0.0
            if hasattr(self.state, "begin_stream"):
                self.state.begin_stream()
            self.loop.on_stream = self._on_stream_event

        step_result: tuple[bool, StepTrace] | None = None
        step_exc: BaseException | None = None
        try:
            step_result = self.loop.step(step_index=self.step_index)
        except BaseException as exc:
            step_exc = exc
        finally:
            if use_stream:
                self.loop.on_stream = prev_on_stream
                if hasattr(self.state, "end_stream"):
                    self.state.end_stream()

        if step_exc is not None:
            if isinstance(step_exc, ModelCancelledError):
                self.abort_turn("cancelled by user (Esc)", at_step=self.step_index)
                return False
            if isinstance(step_exc, KeyboardInterrupt):
                self.abort_turn("interrupted by user (Ctrl+C)", at_step=self.step_index)
                return False
            if isinstance(step_exc, Exception):
                dropped = self.memory.drop_incomplete_tool_turn()
                suffix = f" Dropped {dropped} incomplete message(s)." if dropped else ""
                self.state.add_error(f"Step {self.step_index} error: {step_exc}{suffix}")
                return False
            raise step_exc

        assert step_result is not None
        is_finished, step_trace = step_result

        self.tracer.record_step(step_trace)
        completed_step = self.step_index
        self.step_index += 1
        self.render_step(step_trace)

        post_outcome = getattr(self.loop, "last_post_step_outcome", None)
        if isinstance(post_outcome, HookOutcome) and post_outcome.messages:
            self.state.add_system(f"↪️ {post_outcome.combined_message}")

        stop_reason = getattr(step_trace, "stop_reason", None)
        if isinstance(stop_reason, str) and stop_reason:
            detail = getattr(step_trace, "stop_detail", None) or f"Stopped ({stop_reason})."
            self.state.add_system(f"⚠️ Stopped turn ({stop_reason}): {detail}")
            self.refresh()
            return False

        self.refresh()

        if self._poll_cancel(notify=False):
            self.abort_turn("cancelled by user (Esc)", at_step=self.step_index)
            return False

        active_continuation = continuation or TurnContinuationState(
            require_finish_tool=self.require_finish_tool,
            guard_incomplete_turns=self.guard_incomplete_turns,
        )
        decision = active_continuation.evaluate(
            is_finished=is_finished,
            step_trace=step_trace,
            completed_step=completed_step,
            has_remaining_steps=has_remaining_steps,
        )
        if decision.action == "finished":
            return False
        if decision.action == "max_steps":
            self._hit_max_steps = True
            return False
        if decision.action in ("stop_empty", "stop_runaway"):
            prefix = "🛑" if decision.action == "stop_runaway" else "⚠️"
            self.state.add_system(f"{prefix} {decision.message}")
            self.refresh()
            return False
        if decision.action in ("nudge_empty", "nudge_runaway"):
            prefix = "⚠️" if decision.action == "nudge_runaway" else "↪️"
            self.state.add_system(f"{prefix} {decision.message}")
            self.memory.add_user(decision.nudge_prompt)
            self.refresh()

        return True

    def render_step(self, step_trace: StepTrace) -> None:
        """Renders one completed step: thoughts and actions, or the final answer."""
        text = render_content_text(step_trace.model_response.get("content"))
        tool_calls = step_trace.model_response.get("tool_calls") or []

        if not tool_calls:
            if text.strip():
                self.state.add_agent(text.strip())
            return

        if text.strip():
            self.state.add_thought(_preview(text, THOUGHT_PREVIEW_CHARS))
        for call, result in _pair_calls_with_results(tool_calls, step_trace.tool_results):
            self._render_action(call, result, step_trace.duration_s)
        finish_output = extract_finish_tool_output(step_trace)
        if finish_output and finish_output.strip():
            self.state.add_agent(finish_output.strip())

    def _render_action(
        self, call: dict[str, Any] | None, result: dict[str, Any] | None, duration: float
    ) -> None:
        """Renders one tool call, surfacing the first output line on failure."""
        summary = _format_action_summary(
            (call or {}).get("name", ""), (call or {}).get("arguments", {}), color=False
        )
        exit_code = (result or {}).get("exit_code", 0)
        if exit_code == 0:
            self.state.add_action(f"{summary} ({duration:.1f}s)")
            return

        lines = (result or {}).get("output", "").strip().splitlines()
        detail = _preview("\n".join(lines[:1]), ERROR_PREVIEW_CHARS) or "Failed"
        self.state.add_error(f"{summary} (exit {exit_code}: {detail})")

    def abort_turn(self, reason: str, at_step: int) -> None:
        """Ends the turn cleanly, dropping any half-finished tool exchange.

        Shared by the boundary check and the in-flight cancel probe so both
        report identically and leave the session in the same state.
        """
        dropped = self.memory.drop_incomplete_tool_turn()
        suffix = f" Dropped {dropped} incomplete message(s)." if dropped else ""
        self.state.add_system(
            f"⚠️ Turn {reason} at step {at_step}. Session is still active.{suffix}"
        )
        self.refresh()

    def cancel_probe(self) -> bool:
        """Non-blocking Esc/Ctrl+C check polled across in-flight HTTP requests, retries, and tools.

        Latches cancellation in a turn-scoped Event so every concurrent worker in
        a parallel tool batch or subagent sees ``True`` once requested, while
        emitting the cancellation notice at most once per turn.
        """
        return self._poll_cancel(notify=True)

    def _set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        if self.cancel_probe_setter is not None:
            self.cancel_probe_setter(probe)
            return
        if isinstance(self.model, CancellableModel):
            self.model.set_cancel_probe(probe)
        self.loop.cancel_probe = probe
        env = getattr(getattr(self.loop, "tools", None), "env", None)
        setter = getattr(env, "set_cancel_probe", None)
        if callable(setter):
            setter(probe)

    def _install_cancel_probe(self) -> None:
        self._set_cancel_probe(self.cancel_probe)

    def _remove_cancel_probe(self) -> None:
        self._set_cancel_probe(None)

    def _report_model_status(self, message: str) -> None:
        self.state.add_system(message)
        self.refresh()

    def _install_status_reporter(self) -> None:
        setter = getattr(self.model, "set_status_reporter", None)
        if callable(setter):
            setter(self._report_model_status)

    def _remove_status_reporter(self) -> None:
        setter = getattr(self.model, "set_status_reporter", None)
        if callable(setter):
            setter(None)
