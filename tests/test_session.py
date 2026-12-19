import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.model import MockModel, NonRetryableModelError, RateLimitError
from core.session import (
    DOOM_LOOP,
    ERROR,
    MAX_STEPS_EXCEEDED,
    TIMEOUT,
    find_recent_sessions,
    load_session,
    load_session_messages,
    rate_limit_wait,
    reconstruct_messages_from_steps,
    resolve_session_dir,
    run_steps,
)


class FakeTracer:
    """Minimal tracer double recording only what the step driver reports."""

    def __init__(self):
        self.steps: list[object] = []
        self.logs: list[str] = []

    def log(self, text: str) -> None:
        self.logs.append(text)

    def record_step(self, step_trace) -> None:
        self.steps.append(step_trace)


def _traced_loop(*results):
    """A loop double whose step() returns the given (finished, trace) pairs in order."""
    loop = MagicMock()
    loop.step.side_effect = results
    return loop


class _Trace:
    """Stand-in for a StepTrace, exposing only the attributes the driver reads."""

    def __init__(self, content="done"):
        self.model_response = {"content": content, "tool_calls": []}
        self.tool_results: list[dict] = []
        self.duration_s = 0.0


def _trace(content="done"):
    return _Trace(content)


class TestRateLimitWait(unittest.TestCase):
    def test_reads_the_counter_off_a_capable_model(self):
        """Invariant: a model's cumulative throttle time is reported as a float."""
        model = MockModel([])
        model.total_rate_limit_wait_s = 2.5
        self.assertEqual(rate_limit_wait(model), 2.5)

    def test_missing_counter_defaults_to_zero(self):
        """Invariant: a model without the capability reports no throttling at all."""
        self.assertEqual(rate_limit_wait(object()), 0.0)

    def test_unparsable_counter_defaults_to_zero(self):
        """Invariant: telemetry garbage never breaks a run."""
        model = MagicMock()
        model.total_rate_limit_wait_s = "not a number"
        self.assertEqual(rate_limit_wait(model), 0.0)


class TestRunSteps(unittest.TestCase):
    def test_runs_until_the_model_finishes(self):
        """Invariant: a finishing step ends the turn and reports 'completed'."""
        tracer = FakeTracer()
        loop = _traced_loop((False, _trace("a")), (True, _trace("b")))

        outcome = run_steps(MockModel([]), loop, tracer, start_step=1, max_steps=5)

        self.assertTrue(outcome.finished)
        self.assertEqual(outcome.reason, "completed")
        self.assertEqual(outcome.next_step, 3)
        self.assertEqual(len(tracer.steps), 2)

    def test_stops_at_max_steps(self):
        """Invariant: the step budget is a hard ceiling."""
        loop = _traced_loop(*[(False, _trace()) for _ in range(3)])
        outcome = run_steps(MockModel([]), loop, FakeTracer(), start_step=1, max_steps=3)
        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, MAX_STEPS_EXCEEDED)
        self.assertEqual(outcome.next_step, 4)

    def test_expired_deadline_stops_before_the_first_step(self):
        """Invariant: an already-exhausted budget prevents any model call."""
        loop = MagicMock()
        outcome = run_steps(
            MockModel([]), loop, FakeTracer(), start_step=1, max_steps=5, deadline=time.time() - 1
        )
        self.assertEqual(outcome.reason, TIMEOUT)
        loop.step.assert_not_called()

    def test_transient_errors_are_retried_with_backoff(self):
        """Invariant: a failing step is retried with growing delays before giving up."""
        loop = MagicMock()
        loop.step.side_effect = [RuntimeError("boom"), (True, _trace())]
        tracer = FakeTracer()

        with patch("time.sleep") as sleep:
            outcome = run_steps(
                MockModel([]), loop, tracer, start_step=1, max_steps=3, retry_delay=2.0
            )

        self.assertTrue(outcome.finished)
        sleep.assert_called_once_with(2.0)

    def test_retries_are_bounded_then_reported_as_error(self):
        """Invariant: exhausting retries ends the run with reason 'error'."""
        loop = MagicMock()
        loop.step.side_effect = RuntimeError("boom")
        tracer = FakeTracer()

        with patch("time.sleep"):
            outcome = run_steps(
                MockModel([]), loop, tracer, start_step=1, max_steps=9, max_retries=2
            )

        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, ERROR)
        self.assertEqual(loop.step.call_count, 3)
        self.assertTrue(any("failed after 2 retries" in line for line in tracer.logs))

    def test_rate_limit_error_stops_without_retrying(self):
        """Invariant: a 429 is terminal for the turn so the caller can resume later."""
        loop = MagicMock()
        loop.step.side_effect = RateLimitError("HTTP 429", retry_after=30)
        outcome = run_steps(MockModel([]), loop, FakeTracer(), start_step=1, max_steps=5)
        self.assertEqual(outcome.reason, "rate_limited")
        self.assertEqual(loop.step.call_count, 1)

    def test_non_retryable_model_error_stops_without_retrying(self):
        """Invariant: permanent HTTP 4xx errors stop immediately without step retries or sleep."""
        loop = MagicMock()
        loop.step.side_effect = NonRetryableModelError("HTTP 404 Not Found", status_code=404)
        tracer = FakeTracer()

        with patch("time.sleep") as sleep:
            outcome = run_steps(
                MockModel([]),
                loop,
                tracer,
                start_step=1,
                max_steps=5,
                max_retries=3,
                retry_delay=5.0,
            )

        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, ERROR)
        self.assertEqual(outcome.next_step, 1)
        self.assertEqual(loop.step.call_count, 1)
        sleep.assert_not_called()
        self.assertTrue(any("non-retryable model error" in line for line in tracer.logs))

    def test_timeout_error_is_not_retried(self):
        """Invariant: an expired task deadline must surface immediately."""
        loop = MagicMock()
        loop.step.side_effect = TimeoutError("Task timeout reached during model request")
        outcome = run_steps(MockModel([]), loop, FakeTracer(), start_step=1, max_steps=5)
        self.assertEqual(outcome.reason, TIMEOUT)
        self.assertEqual(loop.step.call_count, 1)

    def test_keyboard_interrupt_is_reported_not_raised(self):
        """Invariant: Ctrl+C ends the turn cleanly so the session can save its trace."""
        loop = MagicMock()
        loop.step.side_effect = KeyboardInterrupt
        outcome = run_steps(MockModel([]), loop, FakeTracer(), start_step=1, max_steps=5)
        self.assertEqual(outcome.reason, "interrupted")

    def test_on_finish_receives_the_final_text(self):
        """Invariant: the completion callback gets the model's last response text."""
        seen: list[str] = []
        loop = _traced_loop((True, _trace("all done")))
        run_steps(
            MockModel([]), loop, FakeTracer(), start_step=1, max_steps=1, on_finish=seen.append
        )
        self.assertEqual(seen, ["all done"])

    def test_rate_limit_wait_extends_the_effective_deadline(self):
        """Invariant: time spent honouring provider backoff is not charged to the task."""
        model = MockModel([])
        model.total_rate_limit_wait_s = 600.0
        loop = _traced_loop((True, _trace()))
        deadline = time.time() + 1.0

        outcome = run_steps(model, loop, FakeTracer(), start_step=1, max_steps=1, deadline=deadline)

        self.assertTrue(outcome.finished)

    def test_require_finish_tool_nudges_on_empty_tool_calls_until_finish_tool(self):
        """Invariant: plain-text pauses are nudged when require_finish_tool=True until a tool ends the loop."""
        empty_pause = _Trace("Now implementing the fix.")
        tool_step = _Trace("Editing file.")
        tool_step.model_response["tool_calls"] = [
            {"id": "c1", "name": "edit_file", "arguments": {}}
        ]
        finish_step = _Trace("")
        finish_step.model_response["tool_calls"] = [
            {"id": "f1", "name": "finish", "arguments": {"summary": "Fixed and verified"}}
        ]
        finish_step.tool_results = [
            {"call_id": "f1", "output": "Fixed and verified", "exit_code": 0}
        ]

        loop = _traced_loop(
            (True, empty_pause),
            (False, tool_step),
            (True, empty_pause),
            (True, finish_step),
        )
        loop.memory = MagicMock()
        tracer = FakeTracer()
        seen: list[str] = []

        outcome = run_steps(
            MockModel([]),
            loop,
            tracer,
            start_step=1,
            max_steps=10,
            on_finish=seen.append,
            require_finish_tool=True,
            max_empty_nudges=1,
            finish_nudge="Keep going or call finish.",
        )

        self.assertTrue(outcome.finished)
        self.assertEqual(outcome.reason, "completed")
        self.assertEqual(outcome.next_step, 5)
        self.assertEqual(len(tracer.steps), 4)
        # Counter reset after tool_step allowed a second empty pause even with max_empty_nudges=1
        self.assertEqual(loop.memory.add_user.call_count, 2)
        loop.memory.add_user.assert_called_with("Keep going or call finish.")
        self.assertEqual(seen, ["Fixed and verified"])

    def test_final_response_text_prefers_finish_tool_over_trailing_tool_result(self):
        """Invariant: When multiple tools run in the finishing step with empty content, finish's output wins."""
        multi_step = _Trace("")
        multi_step.model_response["tool_calls"] = [
            {"id": "f1", "name": "finish", "arguments": {"summary": "Final summary"}},
            {"id": "b1", "name": "bash", "arguments": {"command": "echo trailing"}},
        ]
        multi_step.tool_results = [
            {"call_id": "f1", "output": "Final summary", "exit_code": 0},
            {"call_id": "b1", "output": "trailing stdout", "exit_code": 0},
        ]

        loop = _traced_loop((True, multi_step))
        seen: list[str] = []
        outcome = run_steps(
            MockModel([]),
            loop,
            FakeTracer(),
            start_step=1,
            max_steps=5,
            on_finish=seen.append,
            require_finish_tool=True,
        )
        self.assertTrue(outcome.finished)
        self.assertEqual(seen, ["Final summary"])

    def test_require_finish_tool_stops_after_max_empty_nudges(self):
        """Invariant: consecutive plain-text turns stop once max_empty_nudges is exceeded."""
        loop = _traced_loop(
            (True, _Trace("pause 1")),
            (True, _Trace("pause 2")),
            (True, _Trace("pause 3")),
        )
        loop.memory = MagicMock()
        tracer = FakeTracer()
        seen: list[str] = []

        outcome = run_steps(
            MockModel([]),
            loop,
            tracer,
            start_step=1,
            max_steps=10,
            on_finish=seen.append,
            require_finish_tool=True,
            max_empty_nudges=2,
        )

        self.assertTrue(outcome.finished)
        self.assertEqual(outcome.reason, "completed")
        self.assertEqual(outcome.next_step, 4)
        self.assertEqual(loop.memory.add_user.call_count, 2)
        self.assertEqual(seen, ["pause 3"])
        self.assertTrue(any("without calling finish after 2" in line for line in tracer.logs))

    def test_require_finish_tool_hits_max_steps_without_orphan_nudge(self):
        """Invariant: running out of step budget on a plain-text pause reports max_steps_exceeded."""
        loop = _traced_loop((True, _Trace("still thinking")))
        loop.memory = MagicMock()

        outcome = run_steps(
            MockModel([]),
            loop,
            FakeTracer(),
            start_step=1,
            max_steps=1,
            require_finish_tool=True,
            max_empty_nudges=3,
        )

        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, MAX_STEPS_EXCEEDED)
        self.assertEqual(outcome.next_step, 2)
        loop.memory.add_user.assert_not_called()

    def test_run_steps_surfaces_hook_stop_reason_and_detail(self):
        """Invariant: run_steps surfaces StepTrace.stop_reason and stop_detail cleanly."""
        tr = _Trace("blocked")
        tr.stop_reason = DOOM_LOOP  # type: ignore[attr-defined]
        tr.stop_detail = "Repeated identical failing bash call."  # type: ignore[attr-defined]
        loop = _traced_loop((True, tr))
        tracer = FakeTracer()

        outcome = run_steps(MockModel([]), loop, tracer, start_step=1, max_steps=5)

        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, DOOM_LOOP)
        self.assertEqual(outcome.next_step, 2)
        self.assertEqual(outcome.detail, "Repeated identical failing bash call.")
        self.assertEqual(len(tracer.steps), 1)

    def test_run_steps_enforces_max_cost_usd_and_ignores_missing_cost(self):
        """Invariant: run_steps stops cleanly with cost_limit once spend >= max_cost_usd, and ignores None cost."""
        from core.session import COST_LIMIT

        loop = _traced_loop(
            (False, _Trace("step 1")),
            (False, _Trace("step 2")),
            (True, _Trace("step 3")),
        )
        tracer = FakeTracer()
        spend = [0.02, 0.055]
        checks = 0

        def _cost_getter():
            nonlocal checks
            checks += 1
            return spend[min(len(tracer.steps) - 1, len(spend) - 1)] if tracer.steps else 0.0

        outcome = run_steps(
            MockModel([]),
            loop,
            tracer,
            start_step=1,
            max_steps=5,
            max_cost_usd=0.05,
            cost_getter=_cost_getter,
        )
        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, COST_LIMIT)
        self.assertEqual(len(tracer.steps), 2)
        self.assertEqual(loop.step.call_count, 2)
        self.assertTrue(any("Cost limit reached" in line for line in tracer.logs))

        # Negative case: unreported cost (None) lets run complete normally under max_cost_usd.
        loop_none = _traced_loop((False, _Trace("s1")), (True, _Trace("done")))
        tracer_none = FakeTracer()
        ok = run_steps(
            MockModel([]),
            loop_none,
            tracer_none,
            start_step=1,
            max_steps=5,
            max_cost_usd=0.05,
            cost_getter=lambda: None,
        )
        self.assertTrue(ok.finished)
        self.assertEqual(ok.reason, "completed")

    def test_run_steps_compacts_runaway_memory_and_stops_after_max_runaway_aborts(self):
        """Invariant: AgentLoop truncates runaway content in Memory and run_steps stops after max_runaway_aborts."""
        from core.environment import Environment
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.session import DEFAULT_RUNAWAY_NUDGE
        from core.tools import ToolRegistry
        from core.types import RUNAWAY_GENERATION, ToolCall

        class _RunawayModel(MockModel):
            def __init__(self, script_with_aborts):
                super().__init__([(txt, tcs) for txt, tcs, _ in script_with_aborts])
                self._aborts = [ab for _, _, ab in script_with_aborts]
                self._last_abort: str | None = None

            def generate(self, messages, tools):
                idx = self.step_idx
                self._last_abort = self._aborts[idx] if idx < len(self._aborts) else None
                return super().generate(messages, tools)

            def get_last_runaway_abort(self) -> str | None:
                return self._last_abort

        huge_loop = "Call write_file now. " * 200  # 4200 chars > 1500 memory cap
        model = _RunawayModel(
            [
                (huge_loop, [], "repetitive text generation"),
                ("Recovered", [ToolCall(id="t1", name="echo_ok", arguments={})], None),
                (huge_loop, [], "repetitive text generation"),
            ]
        )

        class _EchoTool:
            name = "echo_ok"
            description = "ok"
            parameters = {"type": "object", "properties": {}, "required": []}

            def execute(self):
                return 0, "ok"

        with tempfile.TemporaryDirectory() as tmp_dir:
            env = Environment(workspace_dir=Path(tmp_dir))
            reg = ToolRegistry(env=env)
            reg.register(_EchoTool())
            mem = Memory(system_prompt="sys", user_prompt="task")
            loop = AgentLoop(model=model, memory=mem, tools=reg)
            tracer = FakeTracer()

            outcome = run_steps(
                model,
                loop,
                tracer,
                start_step=1,
                max_steps=10,
                require_finish_tool=True,
                max_runaway_aborts=1,
            )

            self.assertFalse(outcome.finished)
            self.assertEqual(outcome.reason, RUNAWAY_GENERATION)
            self.assertEqual(len(tracer.steps), 3)
            self.assertEqual(
                tracer.steps[0].model_response["runaway_abort"], "repetitive text generation"
            )
            # Memory must contain truncated marker (not full 4200 chars) and the sharp runaway nudge
            assistant_msgs = [m for m in mem.get_messages() if m.role == "assistant"]
            self.assertIn(
                "[Truncated by harness: repetitive text generation]", assistant_msgs[0].content
            )
            self.assertLess(len(assistant_msgs[0].content), 1600)
            user_msgs = [m for m in mem.get_messages() if m.role == "user"]
            self.assertEqual(user_msgs[1].content, DEFAULT_RUNAWAY_NUDGE)

            # Negative case: require_finish_tool=False ends immediately on single step without runaway nudge
            mem_free = Memory(system_prompt="sys", user_prompt="chat")
            m_free = _RunawayModel([(huge_loop, [], "repetitive text generation")])
            ok_free = run_steps(
                m_free,
                AgentLoop(model=m_free, memory=mem_free, tools=ToolRegistry(env=env)),
                FakeTracer(),
                start_step=1,
                max_steps=5,
                require_finish_tool=False,
                max_runaway_aborts=1,
            )
            self.assertTrue(ok_free.finished)
            self.assertEqual(ok_free.reason, "completed")

    def test_propagate_interrupts_runs_cleanup_and_reraises_cancel_and_keyboard_interrupt(self):
        """Invariant: propagate_interrupts=True restores stream, finishes stream step, and runs POST_TURN before re-raising."""
        from core.environment import Environment
        from core.hooks import POST_TURN, HookRegistry
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.protocols import ModelCancelledError
        from core.session import INTERRUPTED
        from core.tools import ToolRegistry

        post_events: list[tuple[int, dict]] = []

        class _PostHook:
            name = "post"
            event = POST_TURN

            def matches(self, ctx) -> bool:
                return True

            def run(self, ctx):
                post_events.append((ctx.step_index, dict(ctx.metadata)))
                return None

        class _StreamSpy:
            def __init__(self) -> None:
                self.finished_calls = 0

            def __call__(self, event) -> None:
                return None

            def finish_step(self) -> bool:
                self.finished_calls += 1
                return False

        for exc_cls, expected_reason in (
            (ModelCancelledError, INTERRUPTED),
            (KeyboardInterrupt, INTERRUPTED),
        ):
            post_events.clear()
            with tempfile.TemporaryDirectory() as tmp_dir:
                env = Environment(workspace_dir=Path(tmp_dir))
                hooks = HookRegistry([_PostHook()])
                loop = AgentLoop(
                    model=MockModel([]),
                    memory=Memory(system_prompt="sys", user_prompt="go"),
                    tools=ToolRegistry(env=env, hooks=hooks),
                    hooks=hooks,
                )
                prev_stream = object()
                loop.on_stream = prev_stream  # type: ignore[assignment]
                stream_spy = _StreamSpy()

                def _raising_step(*, step_index: int):
                    raise exc_cls("stop")

                loop.step = _raising_step  # type: ignore[method-assign]

                with self.assertRaises(exc_cls):
                    run_steps(
                        MockModel([]),
                        loop,
                        FakeTracer(),
                        start_step=2,
                        max_steps=5,
                        propagate_interrupts=True,
                        on_stream=stream_spy,
                    )
                self.assertEqual(stream_spy.finished_calls, 1)
                self.assertIs(loop.on_stream, prev_stream)
                self.assertEqual(post_events, [(2, {})])

                # Negative case: propagate_interrupts=False returns INTERRUPTED cleanly
                post_events.clear()
                outcome = run_steps(
                    MockModel([]),
                    loop,
                    FakeTracer(),
                    start_step=2,
                    max_steps=5,
                    propagate_interrupts=False,
                    on_stream=stream_spy,
                )
                self.assertFalse(outcome.finished)
                self.assertEqual(outcome.reason, expected_reason)
                self.assertEqual(outcome.next_step, 2)
                self.assertEqual(post_events, [(2, {"reason": INTERRUPTED, "finished": False})])

    def test_step_retry_counter_resets_after_each_successful_step(self):
        """Invariant: transient step failures reset their retry counter once a step succeeds."""
        loop = MagicMock()
        loop.step.side_effect = [
            RuntimeError("flaky 1"),
            (False, _trace("step 1")),
            RuntimeError("flaky 2"),
            (True, _trace("step 2")),
        ]
        tracer = FakeTracer()

        with patch("time.sleep") as sleep:
            outcome = run_steps(
                MockModel([]),
                loop,
                tracer,
                start_step=1,
                max_steps=5,
                max_retries=1,
                retry_delay=1.5,
            )

        self.assertTrue(outcome.finished)
        self.assertEqual(outcome.reason, "completed")
        self.assertEqual(outcome.next_step, 3)
        self.assertEqual(len(tracer.steps), 2)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [1.5, 1.5])

    def test_stopped_environment_aborts_before_step_without_post_turn_hook(self):
        """Invariant: an already-stopped environment fails pre-turn with ENVIRONMENT_ERROR."""
        from core.hooks import POST_TURN, HookRegistry
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.session import ENVIRONMENT_ERROR
        from core.tools import ToolRegistry

        post_calls = 0

        class _PostHook:
            name = "post"
            event = POST_TURN

            def matches(self, ctx) -> bool:
                return True

            def run(self, ctx):
                nonlocal post_calls
                post_calls += 1
                return None

        class _StoppedEnv:
            is_running = False

        hooks = HookRegistry([_PostHook()])
        loop = AgentLoop(
            model=MockModel([]),
            memory=Memory(system_prompt="sys", user_prompt="go"),
            tools=ToolRegistry(env=_StoppedEnv(), hooks=hooks),  # type: ignore[arg-type]
            hooks=hooks,
        )
        tracer = FakeTracer()

        outcome = run_steps(MockModel([]), loop, tracer, start_step=3, max_steps=5)
        self.assertFalse(outcome.finished)
        self.assertEqual(outcome.reason, ENVIRONMENT_ERROR)
        self.assertEqual(outcome.next_step, 3)
        self.assertEqual(post_calls, 0)
        self.assertTrue(any(ENVIRONMENT_ERROR in line for line in tracer.logs))


class TestSessionResolution(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs_dir = self.tmp / "runs"
        self.runs_dir.mkdir()
        self.sessions = [
            {"run_id": "alpha_1", "run_dir": str(self.runs_dir / "alpha_1"), "total_steps": 2},
            {"run_id": "beta_2", "run_dir": str(self.runs_dir / "beta_2"), "total_steps": 5},
        ]

    def test_exact_directory_path(self):
        """Invariant: passing a run directory loads exactly that run."""
        Path(self.sessions[0]["run_dir"]).mkdir()
        target, error = resolve_session_dir(
            self.runs_dir, self.sessions[0]["run_dir"], self.sessions
        )
        self.assertEqual(target, Path(self.sessions[0]["run_dir"]))
        self.assertEqual(error, "")

    def test_exact_run_id(self):
        """Invariant: passing a run id resolves inside the runs directory."""
        (self.runs_dir / "alpha_1").mkdir()
        target, error = resolve_session_dir(self.runs_dir, "alpha_1", self.sessions)
        self.assertEqual(target, self.runs_dir / "alpha_1")
        self.assertEqual(error, "")

    def test_one_based_index(self):
        """Invariant: indices are 1-based, matching the listing the user sees."""
        target, _ = resolve_session_dir(self.runs_dir, "2", self.sessions)
        self.assertEqual(target, Path(self.sessions[1]["run_dir"]))

    def test_substring_match(self):
        """Invariant: a partial run id still selects the right session."""
        target, _ = resolve_session_dir(self.runs_dir, "beta", self.sessions)
        self.assertEqual(target, Path(self.sessions[1]["run_dir"]))

    def test_no_selector_picks_the_most_recent(self):
        """Invariant: resuming with no argument continues the latest session."""
        target, _ = resolve_session_dir(self.runs_dir, None, self.sessions)
        self.assertEqual(target, Path(self.sessions[0]["run_dir"]))

    def test_out_of_range_index_reports_the_valid_range(self):
        """Invariant: an impossible index says how many sessions exist."""
        target, error = resolve_session_dir(self.runs_dir, "99", self.sessions)
        self.assertIsNone(target)
        self.assertIn("Invalid session index: 99", error)
        self.assertIn("found 2 sessions", error)

    def test_unknown_id_reports_not_found(self):
        """Invariant: an unrecognized selector is reported as a missing session."""
        target, error = resolve_session_dir(self.runs_dir, "nonexistent", self.sessions)
        self.assertIsNone(target)
        self.assertIn("not found", error)

    def test_no_sessions_and_no_selector(self):
        """Invariant: with nothing to resume, resolution defers the message to load_session."""
        target, error = resolve_session_dir(self.runs_dir, None, [])
        self.assertIsNone(target)
        self.assertEqual(error, "")
        self.assertEqual(
            load_session(self.runs_dir, None, None),
            ([], {"error": "Session not found: no resumable session available"}),
        )


class TestLoadSession(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs_dir = self.tmp / "runs"
        run_dir = self.runs_dir / "session_a"
        run_dir.mkdir(parents=True)
        (run_dir / "trace.json").write_text(
            json.dumps(
                {
                    "task_id": "session_a",
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                    ],
                }
            ),
            encoding="utf-8",
        )

    def test_loads_messages_and_metadata(self):
        """Invariant: a resumed session restores real Message objects, not raw dicts."""
        messages, meta = load_session(self.runs_dir, None, "session_a")
        self.assertEqual([m.role for m in messages], ["user", "assistant"])
        self.assertEqual(messages[0].content, "hello")
        self.assertEqual(meta["run_id"], "session_a")

    def test_unknown_selector_returns_an_error_not_an_exception(self):
        """Invariant: /resume with a bad argument reports rather than crashes."""
        messages, meta = load_session(self.runs_dir, None, "nope")
        self.assertEqual(messages, [])
        self.assertIn("not found", meta["error"])


if __name__ == "__main__":
    unittest.main()


class TestSessionIndex(unittest.TestCase):
    """Scanning a runs directory into the /resume listing."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs = self.tmp / "runs"
        self.runs.mkdir()

    def _write_session(self, name, workspace="/repo", age_days=0.0, steps=1, instruction="do work"):
        entry = self.runs / name
        entry.mkdir()
        (entry / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": name, "instruction": instruction},
                    "total_steps": steps,
                    "workspace": workspace,
                    "finish_reason": "completed",
                    "messages": [],
                    "steps": [],
                }
            ),
            encoding="utf-8",
        )
        stamp = time.time() - age_days * 86400
        os.utime(entry, (stamp, stamp))
        return entry

    def test_missing_runs_dir_yields_nothing(self):
        """Invariant: a runs directory that does not exist is not an error."""
        self.assertEqual(find_recent_sessions(self.tmp / "absent"), [])

    def test_directory_without_a_trace_is_not_a_session(self):
        """Invariant: stray directories in runs/ are ignored rather than listed."""
        (self.runs / "not-a-run").mkdir()
        self._write_session("real")
        self.assertEqual([s["run_id"] for s in find_recent_sessions(self.runs)], ["real"])

    def test_newest_first_when_no_workspace_is_given(self):
        """Invariant: without a workspace filter, recency alone decides the order."""
        self._write_session("older", age_days=2.0)
        self._write_session("newer", age_days=1.0)
        self.assertEqual([s["run_id"] for s in find_recent_sessions(self.runs)], ["newer", "older"])

    def test_matching_workspace_sorts_ahead_of_newer_sessions(self):
        """Invariant: sessions from this repository outrank newer ones from elsewhere."""
        self._write_session("mine", workspace="/repo", age_days=5.0)
        self._write_session("theirs", workspace="/elsewhere", age_days=1.0)
        sessions = find_recent_sessions(self.runs, workspace="/repo")
        self.assertEqual([s["run_id"] for s in sessions], ["mine", "theirs"])
        self.assertEqual([s["matches_workspace"] for s in sessions], [True, False])

    def test_session_fields_are_read_from_the_trace(self):
        """Invariant: the listing carries what /resume needs to show and restore."""
        self._write_session("abc", steps=7, instruction="Fix the bug in auth.py")
        record = find_recent_sessions(self.runs)[0]
        self.assertEqual(record["task_id"], "abc")
        self.assertEqual(record["total_steps"], 7)
        self.assertEqual(record["preview"], "Fix the bug in auth.py")
        self.assertEqual(record["finish_reason"], "completed")
        self.assertEqual(record["run_dir"], str(self.runs / "abc"))

    def test_preview_falls_back_to_the_first_user_message(self):
        """Invariant: a run with no task instruction still previews its first prompt."""
        entry = self.runs / "noinstr"
        entry.mkdir()
        (entry / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "noinstr", "instruction": "   "},
                    "total_steps": 1,
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "the real ask"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(find_recent_sessions(self.runs)[0]["preview"], "the real ask")

    def test_preview_is_clipped_to_one_line(self):
        """Invariant: an enormous instruction cannot flood the /resume listing."""
        self._write_session("long", instruction="x" * 400)
        preview = find_recent_sessions(self.runs)[0]["preview"]
        self.assertEqual(len(preview), 60)
        self.assertTrue(preview.endswith("..."))

    def test_missing_preview_is_reported_explicitly(self):
        """Invariant: a session with no user text shows a placeholder, not a blank row."""
        entry = self.runs / "silent"
        entry.mkdir()
        (entry / "trace.json").write_text(json.dumps({"total_steps": 0}), encoding="utf-8")
        self.assertEqual(find_recent_sessions(self.runs)[0]["preview"], "(no user prompt)")

    def test_corrupt_trace_does_not_abort_the_scan(self):
        """Invariant: one unreadable trace does not hide the sessions behind it.

        The corrupt run still appears (it has a trace file), but with empty
        summary fields rather than fabricated ones.
        """
        broken = self.runs / "broken"
        broken.mkdir()
        (broken / "trace.json").write_text("{ not json", encoding="utf-8")
        self._write_session("healthy")

        by_id = {s["run_id"]: s for s in find_recent_sessions(self.runs)}
        self.assertIn("healthy", by_id)
        self.assertEqual(by_id["broken"]["total_steps"], 0)
        self.assertEqual(by_id["broken"]["workspace"], None)
        self.assertEqual(by_id["broken"]["preview"], "(no user prompt)")

    def test_jsonl_only_run_is_discovered(self):
        """Invariant: a run that crashed before writing trace.json is still resumable."""
        entry = self.runs / "crashed"
        entry.mkdir()
        lines = [
            json.dumps({"prompt_messages": [{"role": "user", "content": "first ask"}]}),
            json.dumps({"prompt_messages": [{"role": "user", "content": "first ask"}]}),
        ]
        (entry / "trajectory.jsonl").write_text("\n".join(lines), encoding="utf-8")

        record = find_recent_sessions(self.runs)[0]
        self.assertEqual(record["run_id"], "crashed")
        self.assertEqual(record["total_steps"], 2)
        self.assertEqual(record["preview"], "first ask")

    def test_older_match_is_still_found_beyond_the_cheap_window(self):
        """Invariant: the two-pass scan reaches an older session for the same repository."""
        self._write_session("old_match", workspace="/repo", age_days=90.0)
        for index in range(80):
            self._write_session(f"noise_{index:03d}", workspace="/elsewhere", age_days=1.0 + index)

        sessions = find_recent_sessions(self.runs, workspace="/repo", limit=5)
        self.assertEqual(sessions[0]["run_id"], "old_match")
        self.assertTrue(sessions[0]["matches_workspace"])

    def test_limit_caps_the_result(self):
        """Invariant: /resume never returns more sessions than it asked for."""
        for index in range(6):
            self._write_session(f"s{index}", age_days=float(index))
        self.assertEqual(len(find_recent_sessions(self.runs, limit=3)), 3)


class TestReconstructMessages(unittest.TestCase):
    """Rebuilding a conversation from persisted step records."""

    def test_empty_input_yields_no_messages(self):
        """Invariant: a run with no steps reconstructs to nothing."""
        self.assertEqual(reconstruct_messages_from_steps([]), [])

    def test_prompt_plus_assistant_reply(self):
        """Invariant: the last step's prompt and its own response are both restored."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "hi"}],
                "model_response": {"content": "hello", "tool_calls": []},
                "tool_results": [],
            }
        ]
        self.assertEqual(
            reconstruct_messages_from_steps(steps),
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        )

    def test_tool_calls_and_results_are_restored_in_order(self):
        """Invariant: an interrupted tool exchange is replayed with its result attached."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "list files"}],
                "model_response": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"command": "ls"}}],
                },
                "tool_results": [{"call_id": "c1", "output": "a.py", "raw_log_path": None}],
            }
        ]
        messages = reconstruct_messages_from_steps(steps)
        self.assertEqual(
            messages[1]["tool_calls"],
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                }
            ],
        )
        self.assertEqual(messages[2]["role"], "tool")
        self.assertEqual(messages[2]["tool_call_id"], "c1")

    def test_serialization_placeholder_is_skipped(self):
        """Invariant: a step that failed to serialize does not wipe the conversation."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "real history"}],
                "model_response": {"content": "kept", "tool_calls": []},
                "tool_results": [],
            },
            {
                "prompt_messages": [],
                "model_response": {"content": "lost"},
                "serialization_error": True,
            },
        ]
        messages = reconstruct_messages_from_steps(steps)
        self.assertEqual(messages[0]["content"], "real history")
        self.assertEqual(messages[1]["content"], "kept")

    def test_latest_step_with_state_wins(self):
        """Invariant: reconstruction uses the most recent usable step, not the first."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "one"}],
                "model_response": {"content": "a"},
                "tool_results": [],
            },
            {
                "prompt_messages": [{"role": "user", "content": "two"}],
                "model_response": {"content": "b"},
                "tool_results": [],
            },
        ]
        self.assertEqual(reconstruct_messages_from_steps(steps)[0]["content"], "two")

    def test_unusable_arguments_are_preserved_as_strings(self):
        """Invariant: non-dict arguments are still replayable after a round trip."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "x"}],
                "model_response": {
                    "content": "",
                    "tool_calls": [{"id": "1", "name": "bash", "arguments": "not json at all"}],
                },
                "tool_results": [],
            }
        ]
        call = reconstruct_messages_from_steps(steps)[1]["tool_calls"][0]
        self.assertEqual(call["function"]["arguments"], "not json at all")

    def test_provider_extra_content_is_preserved(self):
        """Invariant: provider-specific call metadata survives a resume."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "x"}],
                "model_response": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "1",
                            "function": {"name": "bash", "arguments": "{}"},
                            "extra_content": {"provider": "x"},
                        }
                    ],
                },
                "tool_results": [],
            }
        ]
        call = reconstruct_messages_from_steps(steps)[1]["tool_calls"][0]
        self.assertEqual(call["extra_content"], {"provider": "x"})

    def test_assistant_reasoning_fields_survive_resume(self):
        """Invariant: reasoning_content, reasoning, and reasoning_details survive reconstruction."""
        steps = [
            {
                "prompt_messages": [{"role": "user", "content": "x"}],
                "model_response": {
                    "content": "",
                    "reasoning": "step think",
                    "reasoning_content": "raw think",
                    "reasoning_details": [{"type": "reasoning.text", "text": "step think"}],
                    "tool_calls": [
                        {
                            "id": "1",
                            "function": {"name": "bash", "arguments": "{}"},
                        }
                    ],
                },
                "tool_results": [],
            }
        ]
        rebuilt = reconstruct_messages_from_steps(steps)[1]
        self.assertEqual(rebuilt["reasoning"], "step think")
        self.assertEqual(rebuilt["reasoning_content"], "raw think")
        self.assertEqual(
            rebuilt["reasoning_details"], [{"type": "reasoning.text", "text": "step think"}]
        )


class TestLoadSessionMessagesFallbacks(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_trace_messages_are_preferred(self):
        """Invariant: a complete trace replays its own recorded messages."""
        run = self.tmp / "run"
        run.mkdir()
        (run / "trace.json").write_text(
            json.dumps({"total_steps": 2, "messages": [{"role": "user", "content": "hi"}]}),
            encoding="utf-8",
        )
        messages, meta = load_session_messages(run)
        self.assertEqual(messages, [{"role": "user", "content": "hi"}])
        self.assertEqual(meta["total_steps"], 2)

    def test_falls_back_to_trace_steps_when_messages_are_absent(self):
        """Invariant: a trace without a messages block is rebuilt from its steps."""
        run = self.tmp / "steps_only"
        run.mkdir()
        (run / "trace.json").write_text(
            json.dumps(
                {
                    "total_steps": 1,
                    "steps": [
                        {
                            "prompt_messages": [{"role": "user", "content": "q"}],
                            "model_response": {"content": "a"},
                            "tool_results": [],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        messages, _ = load_session_messages(run)
        self.assertEqual([m["content"] for m in messages], ["q", "a"])

    def test_falls_back_to_jsonl_when_trace_is_corrupt(self):
        """Invariant: a truncated trace.json still leaves a resumable session."""
        run = self.tmp / "corrupt"
        run.mkdir()
        (run / "trace.json").write_text("{ truncated", encoding="utf-8")
        (run / "trajectory.jsonl").write_text(
            json.dumps(
                {
                    "prompt_messages": [{"role": "user", "content": "q"}],
                    "model_response": {"content": "a"},
                    "tool_results": [],
                }
            ),
            encoding="utf-8",
        )
        messages, meta = load_session_messages(run)
        self.assertEqual([m["content"] for m in messages], ["q", "a"])
        self.assertEqual(meta["total_steps"], 1)

    def test_unreadable_session_reports_metadata_without_messages(self):
        """Invariant: a directory with no trace at all yields empty messages, not an error."""
        run = self.tmp / "empty"
        run.mkdir()
        messages, meta = load_session_messages(run)
        self.assertEqual(messages, [])
        self.assertEqual(meta["finish_reason"], "unknown")
        self.assertEqual(meta["run_id"], "empty")

    def test_oversized_trace_uses_header_and_tail_jsonl_without_loading_full_trace(self):
        """Invariant: huge trace.json/trajectory.jsonl sessions load via trace header + tail JSONL without full JSON parse."""
        from unittest.mock import patch

        import core.session as session_mod

        run = self.tmp / "huge_run"
        run.mkdir()
        trace_payload = {
            "task": {"id": "huge_task", "instruction": "", "max_steps": 500},
            "workspace": "/repo/huge",
            "started_at": "2026-12-11T15:00:00Z",
            "finished_at": "2026-12-11T16:00:00Z",
            "finish_reason": "max_steps_exceeded",
            "total_steps": 3,
            "telemetry": {"total_prompt_tokens": 999},
            "patch_diff": "diff --git a/x b/x\n" + ("+line\n" * 40),
            "eval_result": {"passed": None, "score": None, "feedback": None},
            "messages": [{"role": "user", "content": "should_not_be_parsed_from_trace"}],
            "steps": [{"padding": "x" * 2048}],
        }
        (run / "trace.json").write_text(json.dumps(trace_payload, indent=2), encoding="utf-8")

        jsonl_lines = [
            json.dumps(
                {
                    "step_index": 1,
                    "prompt_messages": [{"role": "user", "content": "first prompt"}],
                    "model_response": {"content": "step1", "tool_calls": []},
                    "tool_results": [],
                }
            ),
            json.dumps(
                {
                    "step_index": 2,
                    "prompt_messages": [
                        {"role": "user", "content": "first prompt"},
                        {"role": "assistant", "content": "step1"},
                        {"role": "user", "content": "follow up"},
                    ],
                    "model_response": {
                        "content": "final answer",
                        "tool_calls": [
                            {"id": "c_fail", "name": "bash", "arguments": {"command": "false"}}
                        ],
                    },
                    "tool_results": [{"call_id": "c_fail", "output": "boom", "exit_code": 2}],
                }
            ),
            json.dumps(
                {
                    "step_index": 3,
                    "prompt_messages": [],
                    "model_response": {"content": "broken"},
                    "serialization_error": True,
                }
            ),
            "{truncated_corrupt_tail",
        ]
        (run / "trajectory.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

        with (
            patch.object(session_mod, "_TRACE_FULL_READ_MAX_BYTES", 512),
            patch.object(session_mod, "_TRACE_HEADER_MAX_BYTES", 128),
            patch.object(session_mod, "_JSONL_TAIL_CHUNK_BYTES", 64),
            patch.object(
                session_mod,
                "_read_json",
                side_effect=AssertionError("must not read full trace.json"),
            ),
            patch.object(
                session_mod,
                "_read_jsonl_steps",
                side_effect=AssertionError("must not read full trajectory.jsonl"),
            ),
        ):
            messages, meta = load_session_messages(run)
            listed = find_recent_sessions(self.tmp, workspace="/repo/huge", limit=5)

        self.assertEqual(meta["workspace"], "/repo/huge")
        self.assertEqual(meta["finish_reason"], "max_steps_exceeded")
        self.assertEqual(meta["total_steps"], 3)
        self.assertEqual(meta["tool_exit_codes"], {"c_fail": 2})
        self.assertEqual(
            [m["content"] for m in messages[:4]],
            ["first prompt", "step1", "follow up", "final answer"],
        )
        self.assertEqual(messages[4]["role"], "tool")
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["task_id"], "huge_task")
        self.assertEqual(listed[0]["preview"], "first prompt")
        self.assertEqual(listed[0]["total_steps"], 3)
        self.assertTrue(listed[0]["matches_workspace"])


class TestGuardIncompleteTurns(unittest.TestCase):
    def test_guard_incomplete_turns_nudges_narration_length_and_empty_but_allows_answers(self):
        """Invariant: guard_incomplete_turns nudges broken/trailing-colon turns and passes valid answers."""
        from core.session import TurnContinuationState

        state = TurnContinuationState(require_finish_tool=False, guard_incomplete_turns=True)

        # Runaway abort in interactive guard mode omits `finish` tool guidance
        from core.session import DEFAULT_INTERACTIVE_RUNAWAY_NUDGE, DEFAULT_RUNAWAY_NUDGE

        runaway_trace = _Trace("aborted loop")
        runaway_trace.model_response["runaway_abort"] = "repetitive text generation"
        d_runaway = state.evaluate(
            is_finished=True,
            step_trace=runaway_trace,
            completed_step=1,
            has_remaining_steps=True,
        )
        self.assertEqual(d_runaway.action, "nudge_runaway")
        self.assertEqual(d_runaway.nudge_prompt, DEFAULT_INTERACTIVE_RUNAWAY_NUDGE)
        self.assertNotIn("`finish`", d_runaway.nudge_prompt)

        req_state = TurnContinuationState(require_finish_tool=True)
        d_req_runaway = req_state.evaluate(
            is_finished=True,
            step_trace=runaway_trace,
            completed_step=1,
            has_remaining_steps=True,
        )
        self.assertEqual(d_req_runaway.action, "nudge_runaway")
        self.assertEqual(d_req_runaway.nudge_prompt, DEFAULT_RUNAWAY_NUDGE)
        self.assertIn("`finish`", d_req_runaway.nudge_prompt)

        # Normal complete prose, questions, and waiting status finish cleanly
        for text in (
            "All tests pass.",
            "Which database engine should I target?",
            "Waiting for the delegated child to complete.",
            "See https://example.com",
        ):
            d = state.evaluate(
                is_finished=True,
                step_trace=_Trace(text),
                completed_step=1,
                has_remaining_steps=True,
            )
            self.assertEqual(d.action, "finished")

        # Trailing-colon narration is nudged
        d_colon = state.evaluate(
            is_finished=True,
            step_trace=_Trace("Checking the verifier:"),
            completed_step=2,
            has_remaining_steps=True,
        )
        self.assertEqual(d_colon.action, "nudge_empty")
        self.assertIn("Incomplete no-tool turn (narration)", d_colon.message)

        # Tool call resets consecutive count, and finish_reason='length' is nudged
        length_trace = _Trace("Partial output")
        length_trace.model_response["finish_reason"] = "length"
        d_len = state.evaluate(
            is_finished=True,
            step_trace=length_trace,
            completed_step=3,
            has_remaining_steps=True,
        )
        self.assertEqual(d_len.action, "nudge_empty")
        self.assertIn("(length)", d_len.message)

        # Empty response is nudged
        d_empty = state.evaluate(
            is_finished=True,
            step_trace=_Trace("   "),
            completed_step=4,
            has_remaining_steps=True,
        )
        self.assertEqual(d_empty.action, "nudge_empty")
        self.assertIn("(empty)", d_empty.message)

        # Negative case: disabled guard allows trailing colon and length without nudging
        off = TurnContinuationState(require_finish_tool=False, guard_incomplete_turns=False)
        self.assertEqual(
            off.evaluate(
                is_finished=True,
                step_trace=_Trace("Checking:"),
                completed_step=1,
                has_remaining_steps=True,
            ).action,
            "finished",
        )
        self.assertEqual(
            off.evaluate(
                is_finished=True,
                step_trace=length_trace,
                completed_step=2,
                has_remaining_steps=True,
            ).action,
            "finished",
        )

    def test_guard_incomplete_turns_caps_total_nudges_across_interleaved_tool_calls(self):
        """Invariant: per-turn nudge cap stops repeated narration loops even when tools run between nudges."""
        from core.session import TurnContinuationState

        state = TurnContinuationState(
            require_finish_tool=False,
            guard_incomplete_turns=True,
            max_empty_nudges=3,
            max_turn_nudges=2,
        )
        tool_trace = _Trace("ok")
        tool_trace.model_response["tool_calls"] = [{"id": "t1", "name": "bash", "arguments": {}}]

        # Nudge 1 -> tool call (resets consecutive) -> Nudge 2 -> tool call -> 3rd triggers cap
        d1 = state.evaluate(
            is_finished=True,
            step_trace=_Trace("Step A:"),
            completed_step=1,
            has_remaining_steps=True,
        )
        self.assertEqual(d1.action, "nudge_empty")
        self.assertEqual(
            state.evaluate(
                is_finished=False,
                step_trace=tool_trace,
                completed_step=2,
                has_remaining_steps=True,
            ).action,
            "continue",
        )
        d2 = state.evaluate(
            is_finished=True,
            step_trace=_Trace("Step B:"),
            completed_step=3,
            has_remaining_steps=True,
        )
        self.assertEqual(d2.action, "nudge_empty")
        self.assertEqual(
            state.evaluate(
                is_finished=False,
                step_trace=tool_trace,
                completed_step=4,
                has_remaining_steps=True,
            ).action,
            "continue",
        )
        d3 = state.evaluate(
            is_finished=True,
            step_trace=_Trace("Step C:"),
            completed_step=5,
            has_remaining_steps=True,
        )
        self.assertEqual(d3.action, "stop_empty")
        self.assertIn("per-turn continuation nudge limit (2)", d3.message)

    def test_agent_loop_aborts_sequential_multi_tool_step_on_cancel_probe(self):
        """Invariant: AgentLoop.step aborts between sequential tool calls when cancel_probe fires."""
        from core.environment import Environment
        from core.loop import AgentLoop
        from core.memory import Memory
        from core.protocols import ModelCancelledError
        from core.tools import ToolRegistry
        from core.types import ToolCall

        calls_seen: list[str] = []
        cancelled = False

        class _SeqTool:
            name = "seq_tool"
            description = "seq"
            parameters = {"type": "object", "properties": {"label": {"type": "string"}}}

            def execute(self, label: str = ""):
                nonlocal cancelled
                calls_seen.append(label)
                if label == "first":
                    cancelled = True
                return 0, f"ran:{label}"

        class _TwoToolModel(MockModel):
            def get_last_finish_reason(self):
                return "tool_calls"

        with tempfile.TemporaryDirectory() as tmp:
            env = Environment(workspace_dir=tmp)
            reg = ToolRegistry(env)
            reg.register(_SeqTool())
            model = _TwoToolModel(
                [
                    (
                        "Running two tools",
                        [
                            ToolCall(id="c1", name="seq_tool", arguments={"label": "first"}),
                            ToolCall(id="c2", name="seq_tool", arguments={"label": "second"}),
                        ],
                    )
                ]
            )
            loop = AgentLoop(
                model,
                Memory(system_prompt="sys", user_prompt="go"),
                reg,
                cancel_probe=lambda: cancelled,
            )
            with self.assertRaises(ModelCancelledError):
                loop.step(step_index=1)
            self.assertEqual(calls_seen, ["first"])


class TestSessionMetaSidecar(unittest.TestCase):
    """O(1) meta.json sidecar fast path, atomic writes, and corrupt/missing fallbacks."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.runs = self.tmp / "runs"
        self.runs.mkdir()

    def _valid_meta(self, **overrides):
        base = {
            "schema_version": 1,
            "task_id": "task_meta",
            "workspace": "/repo/fast",
            "model": "anthropic/claude-sonnet-4",
            "title": "Fast sidecar title",
            "started_at": "2026-12-20T00:00:00.000Z",
            "updated_at": "2026-12-20T00:05:00.000Z",
            "step_count": 4,
            "finish_reason": "completed",
        }
        base.update(overrides)
        return base

    def test_write_session_meta_is_atomic_and_cleans_up_on_replace_failure(self):
        """Invariant: write_session_meta writes a same-dir temp file + os.replace and never corrupts existing meta on failure."""
        from unittest.mock import patch

        from core.session import SESSION_META_FILENAME, read_session_meta, write_session_meta

        run_dir = self.runs / "atomic_run"
        run_dir.mkdir()
        initial = self._valid_meta(step_count=1, title="Initial title")

        replace_calls: list[tuple[Path, Path]] = []
        real_replace = os.replace

        def tracking_replace(src, dst):
            replace_calls.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        with patch("core.session.os.replace", side_effect=tracking_replace):
            written = write_session_meta(run_dir, initial)

        self.assertEqual(written, run_dir / SESSION_META_FILENAME)
        self.assertEqual(len(replace_calls), 1)
        src_path, dst_path = replace_calls[0]
        self.assertEqual(src_path.parent, run_dir)
        self.assertEqual(dst_path, run_dir / SESSION_META_FILENAME)
        self.assertNotEqual(src_path.name, dst_path.name)
        self.assertEqual(list(run_dir.glob("*.tmp")), [])
        self.assertLess(written.stat().st_size, 1024)
        self.assertEqual(read_session_meta(written), initial)

        # Negative case: if os.replace fails, temp file is unlinked and prior meta.json stays intact
        with (
            patch("core.session.os.replace", side_effect=OSError("simulated disk error")),
            self.assertRaises(OSError),
        ):
            write_session_meta(run_dir, self._valid_meta(step_count=99, title="Failed write"))

        self.assertEqual(list(run_dir.glob("*.tmp")), [])
        self.assertEqual(read_session_meta(written), initial)

    def test_describe_session_uses_meta_without_opening_trace_or_jsonl(self):
        """Invariant: valid meta.json satisfies _describe_session and find_recent_sessions without opening trace.json or trajectory.jsonl."""
        from unittest.mock import patch

        from core.session import _describe_session, write_session_meta

        run_dir = self.runs / "fast_run"
        run_dir.mkdir()
        (run_dir / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "stale_trace", "instruction": "should never be read"},
                    "total_steps": 999,
                    "workspace": "/wrong/ws",
                    "finish_reason": "error",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "trajectory.jsonl").write_text(
            json.dumps({"prompt_messages": [{"role": "user", "content": "never read"}]}) + "\n",
            encoding="utf-8",
        )
        write_session_meta(
            run_dir,
            self._valid_meta(
                task_id="fast_task",
                workspace="/repo/fast",
                model="openai/gpt-5",
                title="Sidecar title wins",
                step_count=7,
                finish_reason="completed",
                passed=True,
            ),
        )

        # Crashed run: trajectory.jsonl + meta.json only (no trace.json)
        crashed_dir = self.runs / "crashed_fast"
        crashed_dir.mkdir()
        (crashed_dir / "trajectory.jsonl").write_text(
            json.dumps({"prompt_messages": [{"role": "user", "content": "never scanned"}]}) + "\n",
            encoding="utf-8",
        )
        write_session_meta(
            crashed_dir,
            self._valid_meta(
                task_id="crashed_task",
                workspace="/repo/fast",
                title="Mid-run crashed session",
                step_count=3,
                finish_reason="running",
            ),
        )

        # Fresh empty run dir with meta.json ONLY (no trace.json or trajectory.jsonl) must be ignored
        empty_dir = self.runs / "empty_init"
        empty_dir.mkdir()
        write_session_meta(
            empty_dir,
            self._valid_meta(
                task_id="empty_task",
                workspace="/repo/fast",
                title=None,
                step_count=0,
                finish_reason="running",
            ),
        )

        opened_names: list[str] = []
        real_open = Path.open
        real_read_text = Path.read_text
        real_read_bytes = Path.read_bytes

        def spy_open(path_self, *args, **kwargs):
            if path_self.name in ("trace.json", "trajectory.jsonl"):
                raise AssertionError(f"must not open {path_self.name} when meta.json is valid")
            opened_names.append(path_self.name)
            return real_open(path_self, *args, **kwargs)

        def spy_read_text(path_self, *args, **kwargs):
            if path_self.name in ("trace.json", "trajectory.jsonl"):
                raise AssertionError(f"must not read {path_self.name} when meta.json is valid")
            opened_names.append(path_self.name)
            return real_read_text(path_self, *args, **kwargs)

        def spy_read_bytes(path_self, *args, **kwargs):
            if path_self.name in ("trace.json", "trajectory.jsonl"):
                raise AssertionError(f"must not read {path_self.name} when meta.json is valid")
            opened_names.append(path_self.name)
            return real_read_bytes(path_self, *args, **kwargs)

        with (
            patch.object(Path, "open", spy_open),
            patch.object(Path, "read_text", spy_read_text),
            patch.object(Path, "read_bytes", spy_read_bytes),
        ):
            self.assertIsNone(_describe_session(empty_dir, time.time(), "/repo/fast"))
            listed = find_recent_sessions(self.runs, workspace="/repo/fast", limit=10)

        self.assertEqual(len(listed), 2)
        by_id = {row["run_id"]: row for row in listed}
        self.assertEqual(by_id["fast_run"]["task_id"], "fast_task")
        self.assertEqual(by_id["fast_run"]["total_steps"], 7)
        self.assertEqual(by_id["fast_run"]["preview"], "Sidecar title wins")
        self.assertEqual(by_id["fast_run"]["workspace"], "/repo/fast")
        self.assertEqual(by_id["fast_run"]["model"], "openai/gpt-5")
        self.assertEqual(by_id["fast_run"]["finish_reason"], "completed")
        self.assertIs(by_id["fast_run"]["passed"], True)
        self.assertTrue(by_id["fast_run"]["matches_workspace"])

        self.assertEqual(by_id["crashed_fast"]["task_id"], "crashed_task")
        self.assertEqual(by_id["crashed_fast"]["total_steps"], 3)
        self.assertEqual(by_id["crashed_fast"]["preview"], "Mid-run crashed session")
        self.assertEqual(by_id["crashed_fast"]["finish_reason"], "running")
        self.assertTrue(by_id["crashed_fast"]["matches_workspace"])
        self.assertNotIn("passed", by_id["crashed_fast"])
        self.assertTrue(all(name == "meta.json" for name in opened_names))

    def test_corrupt_or_invalid_meta_cleanly_falls_back_to_trace_and_jsonl(self):
        """Invariant: malformed, wrong-schema, oversized, or wrong-typed meta.json falls back to trace.json/trajectory.jsonl."""
        from core.session import SESSION_META_FILENAME, _describe_session

        bad_payloads = [
            "",  # empty file
            "{not valid json",  # syntax error
            "[]",  # non-object JSON
            json.dumps(self._valid_meta(schema_version=99)),  # unsupported schema version
            json.dumps(self._valid_meta(schema_version=True)),  # bool schema version
            json.dumps(self._valid_meta(step_count=-1)),  # negative step_count
            json.dumps(self._valid_meta(step_count="3")),  # non-int step_count
            json.dumps(self._valid_meta(step_count=True)),  # bool step_count
            json.dumps(self._valid_meta(workspace=123)),  # non-str workspace
            json.dumps(self._valid_meta(passed="yes")),  # non-bool passed
            json.dumps(self._valid_meta(started_at="")),  # blank timestamp
            "x" * 5000,  # oversized beyond session_meta_max_bytes
        ]

        for idx, raw_meta in enumerate(bad_payloads):
            run_dir = self.runs / f"fallback_trace_{idx}"
            run_dir.mkdir()
            (run_dir / SESSION_META_FILENAME).write_text(raw_meta, encoding="utf-8")
            (run_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {"id": f"task_{idx}", "instruction": f"Recovered trace {idx}"},
                        "total_steps": 5,
                        "workspace": "/repo/fallback",
                        "finish_reason": "completed",
                        "messages": [],
                        "steps": [],
                    }
                ),
                encoding="utf-8",
            )
            record = _describe_session(run_dir, time.time(), "/repo/fallback")
            self.assertIsNotNone(record, f"expected fallback for case {idx}")
            assert record is not None
            self.assertEqual(record["task_id"], f"task_{idx}")
            self.assertEqual(record["total_steps"], 5)
            self.assertEqual(record["preview"], f"Recovered trace {idx}")
            self.assertEqual(record["workspace"], "/repo/fallback")
            self.assertTrue(record["matches_workspace"])

        # Corrupt meta.json with only trajectory.jsonl falls back to JSONL recovery
        crashed_corrupt = self.runs / "fallback_jsonl"
        crashed_corrupt.mkdir()
        (crashed_corrupt / SESSION_META_FILENAME).write_text("{corrupt", encoding="utf-8")
        (crashed_corrupt / "trajectory.jsonl").write_text(
            json.dumps({"prompt_messages": [{"role": "user", "content": "JSONL fallback ask"}]})
            + "\n",
            encoding="utf-8",
        )
        crashed_rec = _describe_session(crashed_corrupt, time.time(), None)
        self.assertIsNotNone(crashed_rec)
        assert crashed_rec is not None
        self.assertEqual(crashed_rec["total_steps"], 1)
        self.assertEqual(crashed_rec["preview"], "JSONL fallback ask")

    def test_load_session_messages_merges_sidecar_metadata_for_crashed_and_forked_runs(self):
        """Invariant: load_session_messages enriches metadata with meta.json title, model, workspace, and cumulative step count."""
        from core.session import write_session_meta

        crashed = self.runs / "crashed_with_meta"
        crashed.mkdir()
        (crashed / "trajectory.jsonl").write_text(
            json.dumps(
                {
                    "step_index": 5,
                    "prompt_messages": [{"role": "user", "content": "Original ask"}],
                    "model_response": {"content": "Working on it", "tool_calls": []},
                    "tool_results": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        write_session_meta(
            crashed,
            self._valid_meta(
                workspace="/repo/crashed",
                model="anthropic/claude-sonnet-4",
                title="Custom forked title (fork)",
                step_count=5,
                finish_reason="running",
            ),
        )

        messages, meta = load_session_messages(crashed)
        self.assertEqual(len(messages), 2)
        self.assertEqual(meta["workspace"], "/repo/crashed")
        self.assertEqual(meta["title"], "Custom forked title (fork)")
        self.assertEqual(meta["model"], "anthropic/claude-sonnet-4")
        self.assertEqual(meta["total_steps"], 5)
        self.assertEqual(meta["finish_reason"], "running")

    def test_session_meta_defaults_are_declared_in_defaults_json(self):
        """Invariant: meta.json filename, schema version, and limits are loaded declaratively from core/defaults.json."""
        from core.defaults import load_defaults
        from core.session import (
            _META_MAX_BYTES,
            _META_TITLE_MAX_CHARS,
            PREVIEW_MAX_CHARS,
            SESSION_META_FILENAME,
            SESSION_META_SCHEMA_VERSION,
        )

        defaults = load_defaults()
        self.assertEqual(SESSION_META_FILENAME, defaults["session_meta_filename"])
        self.assertEqual(SESSION_META_SCHEMA_VERSION, defaults["session_meta_schema_version"])
        self.assertEqual(_META_MAX_BYTES, defaults["session_meta_max_bytes"])
        self.assertEqual(_META_TITLE_MAX_CHARS, defaults["session_meta_title_max_chars"])
        self.assertEqual(PREVIEW_MAX_CHARS, defaults["session_preview_max_chars"])
