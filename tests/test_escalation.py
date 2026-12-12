from __future__ import annotations

import csv
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from benchmarks.experiments import (
    RUN_COLUMNS,
    TASK_COLUMNS,
    CsvExperimentTracker,
    backfill_runs,
)
from benchmarks.runner import run_benchmark_suite
from core.config import (
    ConfigLayers,
    HarnessConfig,
    normalize_escalate_model,
    normalize_escalate_on,
)
from core.defaults import load_defaults
from core.environment import Environment
from core.escalation import (
    AttemptMetrics,
    build_escalation_handoff_prompt,
    build_run_telemetry,
    check_escalation_guards,
    evaluate_run,
    extract_attempt_failure_output,
    merge_escalated_attempts,
    select_escalation_reason,
    truncate_handoff_text,
    write_run_patch,
)
from core.evaluator import FileContentEvaluator
from core.harness import Harness
from core.model import MockModel
from core.presets import load_preset
from core.protocols import StreamCallback
from core.types import EvalResult, Message, StepTrace, StreamEvent, Task, ToolCall
from core.usage import RunAttribution, TokenUsage
from main import _benchmark_metadata, _build_arg_parser, _resolve_cli_context


class _RecordingTelemetryModel(MockModel):
    """MockModel recording seen prompt messages, reasoning efforts, and per-step costs."""

    def __init__(
        self,
        name: str,
        script: list[tuple[str, list[ToolCall]]],
        *,
        step_usage: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        stream_runaway: str | None = None,
    ):
        super().__init__(script=script, cache_ttl="5m", reasoning_effort=reasoning_effort)
        self.model = name
        self.provider = "mock"
        self.seen_prompts: list[list[Message]] = []
        self.seen_efforts: list[str | None] = []
        self.step_usage_template = dict(step_usage or {})
        self.stream_runaway = stream_runaway
        self._last_abort: str | None = None

    def get_last_runaway_abort(self) -> str | None:
        return self._last_abort

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        self.seen_prompts.append(list(messages))
        self.seen_efforts.append(self.reasoning_effort)
        self._last_abort = None
        if self.step_usage_template:
            self._update_usage(dict(self.step_usage_template))
        content, calls = super().generate(messages, tools)
        if self.stream_runaway and not calls:
            self._last_abort = self.stream_runaway
        return content, calls

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None = None,
    ) -> tuple[str, list[ToolCall]]:
        content, calls = self.generate(messages, tools)
        if self.stream_runaway and not calls:
            self._last_abort = self.stream_runaway
        if on_event is not None and content:
            on_event(StreamEvent(kind="text", text=content))
        return content, calls


def _init_git_repo(path: Path, files: dict[str, str]) -> None:
    """Initializes a deterministic local git repo with an initial commit."""
    path.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=path,
        check=True,
        capture_output=True,
    )


class TestTaskBoundaryEscalation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="mh_escalation_"))
        self.global_dir = self.tmp_dir / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir = self.tmp_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = self.tmp_dir / "workspace"
        self.workspace.mkdir(parents=True, exist_ok=True)

    def test_config_escalation_defaults_precedence_and_validation(self) -> None:
        """Invariant: escalation defaults live in defaults.json, cascade cleanly, and reject invalid values."""
        defaults = load_defaults()
        self.assertIsNone(defaults["escalate_model"])
        self.assertIsNone(defaults["escalate_reasoning_effort"])
        self.assertEqual(
            defaults["escalate_on"],
            [
                "doom_loop",
                "max_steps_exceeded",
                "runaway_generation",
                "finish_gate_blocked",
            ],
        )
        self.assertFalse(defaults["escalate_clean_workspace"])
        self.assertEqual(defaults["escalate_max_handoff_diff_chars"], 12000)
        self.assertEqual(defaults["escalate_max_handoff_output_chars"], 4000)

        resolved_default = HarnessConfig().resolve(ConfigLayers.of({}, {}))
        self.assertIsNone(resolved_default.escalate_model)
        self.assertIsNone(resolved_default.escalate_reasoning_effort)
        self.assertEqual(
            resolved_default.escalate_on,
            (
                "doom_loop",
                "max_steps_exceeded",
                "runaway_generation",
                "finish_gate_blocked",
            ),
        )
        self.assertFalse(resolved_default.escalate_clean_workspace)
        self.assertEqual(resolved_default.escalate_max_handoff_diff_chars, 12000)
        self.assertEqual(resolved_default.escalate_max_handoff_output_chars, 4000)

        layers = ConfigLayers.of(
            global_config={
                "escalate_model": "global-model",
                "escalate_reasoning_effort": "medium",
                "escalate_on": ["doom_loop"],
                "escalate_clean_workspace": False,
            },
            preset_config={
                "escalate_model": "preset-model",
                "escalate_on": ["max_steps", "eval_fail"],
            },
            project_config={
                "escalate_reasoning_effort": "high",
                "escalate_clean_workspace": True,
                "escalate_max_handoff_diff_chars": 2500,
                "escalate_max_handoff_output_chars": 900,
            },
        )
        resolved = HarnessConfig().resolve(layers)
        self.assertEqual(resolved.escalate_model, "preset-model")
        self.assertEqual(resolved.escalate_reasoning_effort, "high")
        self.assertEqual(resolved.escalate_on, ("max_steps_exceeded", "eval_failed"))
        self.assertTrue(resolved.escalate_clean_workspace)
        self.assertEqual(resolved.escalate_max_handoff_diff_chars, 2500)
        self.assertEqual(resolved.escalate_max_handoff_output_chars, 900)

        # Explicit empty triggers and explicit disable values override inherited config.
        explicit_disabled = HarnessConfig(
            escalate_model="",
            escalate_reasoning_effort="off",
            escalate_on=[],
        ).resolve(layers)
        self.assertIsNone(explicit_disabled.escalate_model)
        self.assertIsNone(explicit_disabled.escalate_reasoning_effort)
        self.assertEqual(explicit_disabled.escalate_on, ())

        self.assertEqual(
            normalize_escalate_on("user_cancelled,finish_gate,max_steps"),
            ("interrupted", "finish_gate_blocked", "max_steps_exceeded"),
        )
        self.assertEqual(normalize_escalate_on("none"), ())
        self.assertEqual(
            normalize_escalate_model({"provider": "openai", "model": "gpt-5"}),
            {"provider": "openai", "model": "gpt-5"},
        )

        with self.assertRaises(ValueError):
            normalize_escalate_on(["not_a_real_trigger"])
        with self.assertRaises(ValueError):
            normalize_escalate_model(123)
        with self.assertRaises(ValueError):
            HarnessConfig(escalate_max_handoff_diff_chars=-1).resolve(ConfigLayers.of({}, {}))
        with self.assertRaises(ValueError):
            HarnessConfig(escalate_max_handoff_output_chars=True).resolve(ConfigLayers.of({}, {}))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HarnessConfig(escalate_reasoning_effort="bogus").resolve(ConfigLayers.of({}, {}))

    def test_preset_frontmatter_and_config_escalation(self) -> None:
        """Invariant: presets expose escalation options in both agent.md frontmatter and config.json."""
        preset_dir = self.tmp_dir / "escalating-preset"
        preset_dir.mkdir(parents=True, exist_ok=True)
        (preset_dir / "config.json").write_text(
            json.dumps(
                {
                    "escalate_model": "from-config",
                    "escalate_max_handoff_diff_chars": 9000,
                }
            ),
            encoding="utf-8",
        )
        (preset_dir / "agent.md").write_text(
            (
                "---\n"
                "name: Escalating Preset\n"
                "escalate_model: anthropic/claude-sonnet-4\n"
                "escalate_effort: high\n"
                "escalate_on: [doom_loop, max_steps, finish_gate]\n"
                "escalate_clean_workspace: true\n"
                "escalate_max_handoff_output_chars: 1500\n"
                "---\n"
                "You are a focused coder.\n"
            ),
            encoding="utf-8",
        )
        preset = load_preset(preset_dir)
        self.assertEqual(preset.config["escalate_model"], "anthropic/claude-sonnet-4")
        self.assertEqual(preset.config["escalate_reasoning_effort"], "high")
        self.assertEqual(
            preset.config["escalate_on"],
            ["doom_loop", "max_steps_exceeded", "finish_gate_blocked"],
        )
        self.assertTrue(preset.config["escalate_clean_workspace"])
        self.assertEqual(preset.config["escalate_max_handoff_diff_chars"], 9000)
        self.assertEqual(preset.config["escalate_max_handoff_output_chars"], 1500)

        harness = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            preset=preset,
            verbose=False,
        )
        self.assertEqual(harness.escalate_model, "anthropic/claude-sonnet-4")
        self.assertEqual(harness.escalate_reasoning_effort, "high")
        self.assertEqual(
            harness.escalate_on,
            ("doom_loop", "max_steps_exceeded", "finish_gate_blocked"),
        )
        self.assertTrue(harness.escalate_clean_workspace)
        self.assertEqual(harness.escalate_max_handoff_diff_chars, 9000)
        self.assertEqual(harness.escalate_max_handoff_output_chars, 1500)

    def test_cli_flags_thread_into_context_harness_and_benchmark_metadata(self) -> None:
        """Invariant: --escalate-* CLI flags thread into CliContext, Harness, and _benchmark_metadata."""
        argv = [
            "--dir",
            str(self.workspace),
            "--global-dir",
            str(self.global_dir),
            "--runs-dir",
            str(self.runs_dir),
            "--escalate-model",
            "openai/gpt-5",
            "--escalate-reasoning-effort",
            "xhigh",
            "--escalate-on",
            "doom_loop,max_steps",
            "--escalate-on",
            "eval_failed",
            "--escalate-clean-workspace",
            "--escalate-max-handoff-diff-chars",
            "0",
            "--escalate-max-handoff-output-chars",
            "2500",
        ]
        parser = _build_arg_parser(argv)
        args = parser.parse_args(argv)
        ctx = _resolve_cli_context(args)
        self.assertEqual(ctx.escalate_model, "openai/gpt-5")
        self.assertEqual(ctx.escalate_reasoning_effort, "xhigh")
        self.assertEqual(
            ctx.escalate_on,
            ("doom_loop", "max_steps_exceeded", "eval_failed"),
        )
        self.assertTrue(ctx.escalate_clean_workspace)
        self.assertEqual(ctx.escalate_max_handoff_diff_chars, 0)
        self.assertEqual(ctx.escalate_max_handoff_output_chars, 2500)

        harness = ctx.harness(verbose_override=False)
        self.assertEqual(harness.escalate_model, "openai/gpt-5")
        self.assertEqual(harness.escalate_reasoning_effort, "xhigh")
        self.assertEqual(
            harness.escalate_on,
            ("doom_loop", "max_steps_exceeded", "eval_failed"),
        )
        self.assertTrue(harness.escalate_clean_workspace)
        self.assertEqual(harness.escalate_max_handoff_diff_chars, 0)
        self.assertEqual(harness.escalate_max_handoff_output_chars, 2500)

        meta = _benchmark_metadata(ctx)
        self.assertEqual(meta["escalate_model"], "openai/gpt-5")
        self.assertEqual(meta["escalate_reasoning_effort"], "xhigh")
        self.assertEqual(
            meta["escalate_on"],
            ["doom_loop", "max_steps_exceeded", "eval_failed"],
        )
        self.assertTrue(meta["escalate_clean_workspace"])
        self.assertEqual(meta["escalate_max_handoff_diff_chars"], 0)
        self.assertEqual(meta["escalate_max_handoff_output_chars"], 2500)

        # Negative case: negative handoff char caps are rejected cleanly.
        for bad_flag in (
            "--escalate-max-handoff-diff-chars",
            "--escalate-max-handoff-output-chars",
        ):
            with self.subTest(bad_flag=bad_flag):
                bad_argv = [
                    "--dir",
                    str(self.workspace),
                    "--global-dir",
                    str(self.global_dir),
                    bad_flag,
                    "-1",
                ]
                bad_args = _build_arg_parser(bad_argv).parse_args(bad_argv)
                with self.assertRaises(ValueError):
                    _resolve_cli_context(bad_args)

        # Default handoff settings populate benchmark metadata whenever escalation is configured.
        default_argv = [
            "--dir",
            str(self.workspace),
            "--global-dir",
            str(self.global_dir),
            "--escalate-reasoning-effort",
            "max",
        ]
        default_ctx = _resolve_cli_context(_build_arg_parser(default_argv).parse_args(default_argv))
        default_meta = _benchmark_metadata(default_ctx)
        self.assertFalse(default_meta["escalate_clean_workspace"])
        self.assertEqual(default_meta["escalate_max_handoff_diff_chars"], 12000)
        self.assertEqual(default_meta["escalate_max_handoff_output_chars"], 4000)

    def test_no_escalation_when_attempt_one_passes(self) -> None:
        """Negative case: passing Attempt 1 never invokes escalation model or Attempt 2."""
        base = _RecordingTelemetryModel(
            "fast-model",
            [
                (
                    "Writing answer",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "ok.txt", "content": "PASS"},
                        )
                    ],
                ),
                ("Done", []),
            ],
            step_usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01},
        )
        esc = _RecordingTelemetryModel(
            "strong-model",
            [("Should not run", [])],
            step_usage={"prompt_tokens": 999, "completion_tokens": 99, "cost": 0.99},
        )
        harness = Harness(
            model=base,
            escalate_model=esc,
            escalate_reasoning_effort="high",
            evaluator=FileContentEvaluator("ok.txt", must_contain=["PASS"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        result = harness.run(Task(id="pass_t1", instruction="Write PASS to ok.txt", max_steps=5))
        self.assertTrue(result.passed)
        self.assertFalse(result.escalated)
        self.assertIsNone(result.escalation_reason)
        self.assertIsNone(result.escalated_from)
        self.assertIsNone(result.escalated_to)
        self.assertEqual(len(esc.seen_prompts), 0)
        self.assertEqual(result.total_steps, 2)
        self.assertEqual(result.prompt_tokens, 200)
        self.assertEqual(result.total_cost_usd, 0.02)

    def test_no_escalation_on_non_matching_or_excluded_triggers(self) -> None:
        """Negative cases: cost_limit, environment_error, interrupted, and non-matching triggers never escalate."""
        # 3. Default escalate_on excludes eval_failed (must be explicitly opted in).
        default_eval_fail = select_escalation_reason(
            passed=False,
            finish_reason="completed",
            escalate_on=load_defaults()["escalate_on"],
            has_target=True,
            eval_result=EvalResult(passed=False, score=0.5, feedback="assert failed"),
            hook_state=None,
        )
        self.assertIsNone(default_eval_fail)

        # 4. Non-matching trigger: escalate_on=["eval_failed"] while Attempt 1 hits doom_loop.
        doom_script = [
            (
                f"Repeat {i}",
                [ToolCall(id=f"r{i}", name="read_file", arguments={"path": "missing.txt"})],
            )
            for i in range(6)
        ]
        base_doom = _RecordingTelemetryModel("fast", doom_script)
        esc_unused = _RecordingTelemetryModel("strong", [("Nope", [])])
        h_non_match = Harness(
            model=base_doom,
            escalate_model=esc_unused,
            escalate_on=["eval_failed"],
            evaluator=FileContentEvaluator("out.txt", must_contain=["DONE"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_non_match = h_non_match.run(
            Task(id="non_match_doom", instruction="Create out.txt", max_steps=10)
        )
        self.assertFalse(res_non_match.passed)
        self.assertEqual(res_non_match.finish_reason, "doom_loop")
        self.assertFalse(res_non_match.escalated)
        self.assertEqual(len(esc_unused.seen_prompts), 0)

        # 2. cost_limit with default escalate_on + failing evaluator must NOT escalate.
        cost_script = [
            (f"Step {i}", [ToolCall(id=f"b{i}", name="bash", arguments={"command": "echo hi"})])
            for i in range(4)
        ]
        base_cost = _RecordingTelemetryModel(
            "fast",
            cost_script,
            step_usage={"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.05},
        )
        h_cost = Harness(
            model=base_cost,
            escalate_model=esc_unused,
            max_cost_usd=0.05,
            evaluator=FileContentEvaluator("out.txt", must_contain=["DONE"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_cost = h_cost.run(Task(id="cost_stop", instruction="Create out.txt", max_steps=5))
        self.assertFalse(res_cost.passed)
        self.assertEqual(res_cost.finish_reason, "cost_limit")
        self.assertFalse(res_cost.escalated)
        self.assertEqual(len(esc_unused.seen_prompts), 0)

        # 3. environment_error (stopped env) with failing evaluator must NOT escalate.
        class _StoppedHookModel(_RecordingTelemetryModel):
            def __init__(self) -> None:
                super().__init__("fast", [("Step", [])])

        # Trigger environment_error via pre_step hook stop_reason="environment_error"
        h_env = Harness(
            model=_StoppedHookModel(),
            escalate_model=esc_unused,
            evaluator=FileContentEvaluator("out.txt", must_contain=["DONE"]),
            hooks=[
                {
                    "name": "env_fail",
                    "event": "pre_step",
                    "fn": lambda _ctx: __import__(
                        "core.hooks", fromlist=["HookDecision"]
                    ).HookDecision(
                        block=True,
                        stop_reason="environment_error",
                        message="Container died",
                    ),
                }
            ],
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_env = h_env.run(Task(id="env_err", instruction="Create out.txt", max_steps=5))
        self.assertFalse(res_env.passed)
        self.assertEqual(res_env.finish_reason, "environment_error")
        self.assertFalse(res_env.escalated)
        self.assertEqual(len(esc_unused.seen_prompts), 0)

        # 4. interrupted (KeyboardInterrupt) must NOT escalate.
        class _InterruptModel(_RecordingTelemetryModel):
            def generate(self, messages: list[Message], tools: list[dict[str, Any]]):
                raise KeyboardInterrupt()

        h_int = Harness(
            model=_InterruptModel("fast", []),
            escalate_model=esc_unused,
            evaluator=FileContentEvaluator("out.txt", must_contain=["DONE"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_int = h_int.run(Task(id="user_int", instruction="Create out.txt", max_steps=5))
        self.assertFalse(res_int.passed)
        self.assertEqual(res_int.finish_reason, "interrupted")
        self.assertFalse(res_int.escalated)
        self.assertEqual(len(esc_unused.seen_prompts), 0)

    def test_escalates_on_all_default_triggers_and_bounds_to_two_attempts(self) -> None:
        """Invariant: doom_loop, max_steps, runaway_generation, finish_gate_blocked, and eval_failed trigger Attempt 2 (max 2 attempts)."""
        # A. eval_failed -> Attempt 2 receives fresh Memory and passes.
        base_eval = _RecordingTelemetryModel(
            "fast-model",
            [
                (
                    "Attempt 1 secret thought",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "ans.txt", "content": "WRONG"},
                        )
                    ],
                ),
                ("Attempt 1 done", []),
            ],
            reasoning_effort="low",
        )
        esc_eval = _RecordingTelemetryModel(
            "smart-model",
            [
                (
                    "Fixing",
                    [
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "ans.txt", "content": "RIGHT"},
                        )
                    ],
                ),
                ("Fixed", []),
            ],
        )
        h_eval = Harness(
            model=base_eval,
            escalate_model=esc_eval,
            escalate_reasoning_effort="high",
            reasoning_effort="low",
            escalate_on=["eval_failed"],
            evaluator=FileContentEvaluator("ans.txt", must_contain=["RIGHT"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_eval = h_eval.run(
            Task(id="esc_eval", instruction="Write RIGHT to ans.txt", max_steps=5)
        )
        self.assertTrue(res_eval.passed)
        self.assertTrue(res_eval.escalated)
        self.assertEqual(res_eval.escalation_reason, "eval_failed")
        self.assertEqual(res_eval.escalated_from, "fast-model (low)")
        self.assertEqual(res_eval.escalated_to, "smart-model (high)")
        # Fresh Memory check: Attempt 2 step 1 prompt has only [system, handoff_user], and no Attempt 1 assistant text.
        self.assertEqual(len(esc_eval.seen_prompts[0]), 2)
        self.assertEqual(esc_eval.seen_prompts[0][0].role, "system")
        self.assertEqual(esc_eval.seen_prompts[0][1].role, "user")
        handoff_text = str(esc_eval.seen_prompts[0][1].content)
        self.assertIn("Write RIGHT to ans.txt", handoff_text)
        self.assertIn("Finish reason: `completed`", handoff_text)
        self.assertNotIn("Attempt 1 secret thought", handoff_text)
        # Mid-loop invariance: base saw only "low", esc saw only "high", harness restored to base afterwards.
        self.assertEqual(base_eval.seen_efforts, ["low", "low"])
        self.assertEqual(esc_eval.seen_efforts, ["high", "high"])
        self.assertIs(h_eval.model, base_eval)
        self.assertEqual(h_eval.reasoning_effort, "low")

        # B. max_steps_exceeded + bounded to max 1 escalation (Attempt 2 also fails -> stops after Attempt 2).
        base_steps = _RecordingTelemetryModel(
            "fast",
            [
                (
                    f"Loop {i}",
                    [ToolCall(id=f"b{i}", name="bash", arguments={"command": f"echo {i}"})],
                )
                for i in range(4)
            ],
        )
        esc_steps = _RecordingTelemetryModel(
            "strong",
            [
                (
                    f"Esc {i}",
                    [ToolCall(id=f"e{i}", name="bash", arguments={"command": f"echo e{i}"})],
                )
                for i in range(4)
            ],
        )
        h_steps = Harness(
            model=base_steps,
            escalate_model=esc_steps,
            escalate_on=["max_steps"],
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_steps = h_steps.run(
            Task(id="esc_max_steps", instruction="Finish in 2 steps", max_steps=2)
        )
        self.assertFalse(res_steps.passed)
        self.assertEqual(res_steps.finish_reason, "max_steps_exceeded")
        self.assertTrue(res_steps.escalated)
        self.assertEqual(res_steps.escalation_reason, "max_steps_exceeded")
        self.assertEqual(
            res_steps.total_steps, 4
        )  # 2 steps Attempt 1 + 2 steps Attempt 2 (no Attempt 3)
        self.assertEqual(len(esc_steps.seen_prompts), 2)

        # C. runaway_generation trigger.
        base_runaway = _RecordingTelemetryModel(
            "fast",
            [("looping text " * 20, []) for _ in range(6)],
            stream_runaway="repetitive_loop",
        )
        esc_runaway = _RecordingTelemetryModel(
            "strong",
            [("Clean finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})])],
        )
        h_runaway = Harness(
            model=base_runaway,
            escalate_model=esc_runaway,
            escalate_on=["runaway_generation"],
            require_finish_tool=True,
            stream=True,
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_runaway = h_runaway.run(Task(id="esc_runaway", instruction="Call finish", max_steps=10))
        self.assertTrue(res_runaway.passed)
        self.assertTrue(res_runaway.escalated)
        self.assertEqual(res_runaway.escalation_reason, "runaway_generation")

        # D2. doom_loop positive trigger.
        base_doom = _RecordingTelemetryModel(
            "fast",
            [
                (
                    f"Repeat {i}",
                    [ToolCall(id=f"r{i}", name="read_file", arguments={"path": "nope.txt"})],
                )
                for i in range(6)
            ],
        )
        esc_doom = _RecordingTelemetryModel(
            "strong",
            [
                (
                    "Write it",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "ok.txt", "content": "FIXED"},
                        )
                    ],
                ),
                ("Finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Fixed"})]),
            ],
        )
        h_doom = Harness(
            model=base_doom,
            escalate_model=esc_doom,
            escalate_on=["doom_loop"],
            require_finish_tool=True,
            evaluator=FileContentEvaluator("ok.txt", must_contain=["FIXED"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_doom = h_doom.run(
            Task(id="esc_doom", instruction="Write FIXED to ok.txt", max_steps=10)
        )
        self.assertTrue(res_doom.passed)
        self.assertTrue(res_doom.escalated)
        self.assertEqual(res_doom.escalation_reason, "doom_loop")

        # D. finish_gate_blocked trigger.
        base_gate = _RecordingTelemetryModel(
            "fast",
            [
                (
                    "Edit",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "out.txt", "content": "BAD"},
                        )
                    ],
                ),
                (
                    "Premature finish",
                    [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})],
                ),
                (
                    "Second finish",
                    [ToolCall(id="f2", name="finish", arguments={"summary": "Force"})],
                ),
            ],
        )
        esc_gate = _RecordingTelemetryModel(
            "strong",
            [
                (
                    "Fix",
                    [
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "out.txt", "content": "GOOD"},
                        )
                    ],
                ),
                ("Verify", [ToolCall(id="b1", name="bash", arguments={"command": "cat out.txt"})]),
                ("Finish", [ToolCall(id="f3", name="finish", arguments={"summary": "Verified"})]),
            ],
        )
        h_gate = Harness(
            model=base_gate,
            escalate_model=esc_gate,
            escalate_on=["finish_gate_blocked"],
            finish_verification_gate=True,
            require_finish_tool=True,
            evaluator=FileContentEvaluator("out.txt", must_contain=["GOOD"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_gate = h_gate.run(Task(id="esc_gate", instruction="Write GOOD to out.txt", max_steps=6))
        self.assertTrue(res_gate.passed)
        self.assertTrue(res_gate.escalated)
        self.assertEqual(res_gate.escalation_reason, "finish_gate_blocked")

    def test_effort_only_escalation_restores_base_effort(self) -> None:
        """Invariant: effort-only escalation runs Attempt 1 at base effort, Attempt 2 at escalated effort, then restores base effort."""
        script = [
            # Attempt 1 (2 steps -> max_steps_exceeded)
            ("S1", [ToolCall(id="c1", name="bash", arguments={"command": "echo s1"})]),
            ("S2", [ToolCall(id="c2", name="bash", arguments={"command": "echo s2"})]),
            # Attempt 2 (writes answer and finishes)
            (
                "S3",
                [
                    ToolCall(
                        id="w1", name="write_file", arguments={"path": "ok.txt", "content": "YES"}
                    )
                ],
            ),
            ("Done", []),
        ]
        model = _RecordingTelemetryModel("single-model", script, reasoning_effort="low")
        harness = Harness(
            model=model,
            reasoning_effort="low",
            escalate_reasoning_effort="high",
            evaluator=FileContentEvaluator("ok.txt", must_contain=["YES"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res = harness.run(Task(id="effort_only", instruction="Write YES to ok.txt", max_steps=2))
        self.assertTrue(res.passed)
        self.assertTrue(res.escalated)
        self.assertEqual(res.escalation_reason, "max_steps_exceeded")
        self.assertEqual(res.escalated_from, "single-model (low)")
        self.assertEqual(res.escalated_to, "single-model (high)")
        self.assertEqual(model.seen_efforts, ["low", "low", "high", "high"])
        self.assertEqual(harness.reasoning_effort, "low")
        self.assertEqual(model.get_reasoning_effort(), "low")

    def test_workspace_preservation_vs_clean_reset(self) -> None:
        """Invariant: partial Attempt 1 edits persist by default and reset cleanly when escalate_clean_workspace=True."""
        # 1. Default (escalate_clean_workspace=False): Attempt 2 observes Attempt 1's partial edit.
        repo_keep = self.tmp_dir / "repo_keep"
        _init_git_repo(repo_keep, {"app.py": "VALUE = 'initial'\n"})
        base_keep = _RecordingTelemetryModel(
            "fast",
            [
                (
                    "Partial edit",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "app.py", "content": "VALUE = 'partial'\n"},
                        )
                    ],
                ),
                ("Done early", []),
            ],
        )
        esc_keep = _RecordingTelemetryModel(
            "strong",
            [
                (
                    "Append marker",
                    [
                        ToolCall(
                            id="e1",
                            name="edit_file",
                            arguments={
                                "path": "app.py",
                                "old_str": "VALUE = 'partial'",
                                "new_str": "VALUE = 'partial_fixed'",
                            },
                        )
                    ],
                ),
                ("Done", []),
            ],
        )
        h_keep = Harness(
            model=base_keep,
            escalate_model=esc_keep,
            escalate_on=["eval_failed"],
            escalate_clean_workspace=False,
            evaluator=FileContentEvaluator("app.py", must_contain=["partial_fixed"]),
            workspace_dir=repo_keep,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
        )
        res_keep = h_keep.run(Task(id="keep_ws", instruction="Fix app.py", max_steps=5))
        self.assertTrue(res_keep.passed)
        self.assertTrue(res_keep.escalated)
        self.assertIn("VALUE = 'partial_fixed'", (repo_keep / "app.py").read_text(encoding="utf-8"))

        # 2. Clean workspace (escalate_clean_workspace=True): Attempt 1 edits/untracked files are reverted before Attempt 2,
        # while Attempt 2 still receives Attempt 1's diff in the handoff prompt.
        repo_clean = self.tmp_dir / "repo_clean"
        _init_git_repo(repo_clean, {"app.py": "VALUE = 'initial'\n"})
        base_clean = _RecordingTelemetryModel(
            "fast",
            [
                (
                    "Bad edit and junk file",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "app.py", "content": "VALUE = 'broken'\n"},
                        ),
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "junk.tmp", "content": "trash\n"},
                        ),
                    ],
                ),
                ("Done early", []),
            ],
        )
        esc_clean = _RecordingTelemetryModel(
            "strong",
            [
                (
                    "Edit from clean initial",
                    [
                        ToolCall(
                            id="e1",
                            name="edit_file",
                            arguments={
                                "path": "app.py",
                                "old_str": "VALUE = 'initial'",
                                "new_str": "VALUE = 'clean_fixed'",
                            },
                        )
                    ],
                ),
                ("Done", []),
            ],
        )
        h_clean = Harness(
            model=base_clean,
            escalate_model=esc_clean,
            escalate_on=["eval_failed"],
            escalate_clean_workspace=True,
            evaluator=FileContentEvaluator("app.py", must_contain=["clean_fixed"]),
            workspace_dir=repo_clean,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
        )
        res_clean = h_clean.run(Task(id="clean_ws", instruction="Fix app.py", max_steps=5))
        self.assertTrue(res_clean.passed)
        self.assertTrue(res_clean.escalated)
        self.assertFalse((repo_clean / "junk.tmp").exists())
        self.assertEqual(
            (repo_clean / "app.py").read_text(encoding="utf-8"), "VALUE = 'clean_fixed'\n"
        )
        handoff_prompt = str(esc_clean.seen_prompts[0][1].content)
        self.assertIn("VALUE = 'broken'", handoff_prompt)

    def test_compact_handoff_truncates_diff_and_error_output(self) -> None:
        """Invariant: handoff prompt truncates oversized error output and git diff cleanly to configured limits."""
        long_err = "HEADER_ERR\n" + ("X" * 500) + "\nTAIL_ASSERTION_FAILURE"
        long_diff = "diff --git a/a.py b/a.py\n" + ("+line\n" * 100)
        prompt = build_escalation_handoff_prompt(
            original_instruction="Solve bug in a.py",
            finish_reason="completed",
            step_count=4,
            eval_result=EvalResult(passed=False, score=0.0, feedback=long_err),
            steps=[
                StepTrace(
                    step_index=1,
                    prompt_messages=[],
                    model_response={"content": "intermediate noise"},
                    tool_results=[{"call_id": "c1", "output": "failing cmd", "exit_code": 1}],
                )
            ],
            patch_diff=long_diff,
            clean_workspace=True,
            max_output_chars=120,
            max_diff_chars=90,
        )
        self.assertIn("Solve bug in a.py", prompt)
        self.assertIn("Finish reason: `completed`", prompt)
        self.assertIn("Steps executed: 4", prompt)
        self.assertIn("TAIL_ASSERTION_FAILURE", prompt)
        self.assertIn("[truncated]", prompt)
        self.assertNotIn("intermediate noise", prompt)
        self.assertLessEqual(len(truncate_handoff_text(long_diff, 90)), 90)
        self.assertLessEqual(len(truncate_handoff_text(long_err, 120, preserve_tail=True)), 120)

        # Zero caps omit diff body and failure detail cleanly.
        omitted = build_escalation_handoff_prompt(
            original_instruction="Task",
            finish_reason="doom_loop",
            step_count=2,
            eval_result=EvalResult(passed=False, score=0.0, feedback=long_err),
            patch_diff=long_diff,
            max_output_chars=0,
            max_diff_chars=0,
        )
        self.assertIn("Omitted: max handoff diff chars is 0", omitted)
        self.assertNotIn("TAIL_ASSERTION_FAILURE", omitted)

    def test_budget_guard_and_combined_telemetry_and_reports(self) -> None:
        """Invariant: max_cost_usd guards Attempt 2, remaining budget is forwarded, and Attempt 1+2 telemetry aggregates across all reports."""
        # 1. Budget already exhausted in Attempt 1 -> Attempt 2 must NOT run.
        base_exhausted = _RecordingTelemetryModel(
            "fast",
            [
                (
                    "Fail",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "a.txt", "content": "BAD"},
                        )
                    ],
                ),
                ("Done", []),
            ],
            step_usage={"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.05},
        )
        esc_blocked = _RecordingTelemetryModel("strong", [("Should not run", [])])
        h_exhausted = Harness(
            model=base_exhausted,
            escalate_model=esc_blocked,
            escalate_on=["eval_failed"],
            max_cost_usd=0.10,
            evaluator=FileContentEvaluator("a.txt", must_contain=["GOOD"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_exhausted = h_exhausted.run(
            Task(id="budget_hit", instruction="Write GOOD", max_steps=5)
        )
        self.assertFalse(res_exhausted.passed)
        self.assertFalse(res_exhausted.escalated)
        self.assertEqual(len(esc_blocked.seen_prompts), 0)
        self.assertEqual(res_exhausted.total_cost_usd, 0.10)

        # 2. Remaining budget passed to Attempt 2 stops Attempt 2 when combined spend hits max_cost_usd.
        base_partial = _RecordingTelemetryModel(
            "fast",
            [
                (
                    "Attempt 1",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "a.txt", "content": "BAD"},
                        )
                    ],
                ),
                ("Done", []),
            ],
            step_usage={"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.02},
        )
        esc_budgeted = _RecordingTelemetryModel(
            "strong",
            [
                ("Esc step 1", [ToolCall(id="b1", name="bash", arguments={"command": "echo 1"})]),
                ("Esc step 2", [ToolCall(id="b2", name="bash", arguments={"command": "echo 2"})]),
                ("Esc step 3", [ToolCall(id="b3", name="bash", arguments={"command": "echo 3"})]),
            ],
            step_usage={"prompt_tokens": 200, "completion_tokens": 30, "cost": 0.03},
        )
        h_budgeted = Harness(
            model=base_partial,
            escalate_model=esc_budgeted,
            escalate_on=["eval_failed"],
            max_cost_usd=0.07,  # Attempt 1 spends 0.04, Attempt 2 gets 0.03 remaining -> stops after 1 step (0.03 >= 0.03)
            evaluator=FileContentEvaluator("a.txt", must_contain=["GOOD"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_budgeted = h_budgeted.run(Task(id="budget_rem", instruction="Write GOOD", max_steps=5))
        self.assertFalse(res_budgeted.passed)
        self.assertTrue(res_budgeted.escalated)
        self.assertEqual(res_budgeted.finish_reason, "cost_limit")
        self.assertEqual(res_budgeted.total_steps, 3)  # 2 Attempt 1 + 1 Attempt 2
        self.assertAlmostEqual(res_budgeted.total_cost_usd or 0.0, 0.07, places=8)

        # 3. Successful Attempt 2 aggregates tokens, steps, cost, trace.json, trace.md, BenchmarkReport, and CSVs.
        def _factory(_evaluator):
            m1 = _RecordingTelemetryModel(
                "fast-model",
                [
                    (
                        "Attempt 1",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "res.txt", "content": "NO"},
                            )
                        ],
                    ),
                    ("Done", []),
                ],
                step_usage={
                    "prompt_tokens": 150,
                    "completion_tokens": 25,
                    "cached_tokens": 50,
                    "cost": 0.01,
                },
                reasoning_effort="low",
            )
            m2 = _RecordingTelemetryModel(
                "strong-model",
                [
                    (
                        "Attempt 2",
                        [
                            ToolCall(
                                id="w2",
                                name="write_file",
                                arguments={"path": "res.txt", "content": "OK"},
                            )
                        ],
                    ),
                    ("Done", []),
                ],
                step_usage={
                    "prompt_tokens": 300,
                    "completion_tokens": 40,
                    "cached_tokens": 150,
                    "cost": 0.04,
                },
            )
            return Harness(
                model=m1,
                escalate_model=m2,
                escalate_reasoning_effort="high",
                escalate_on=["eval_failed"],
                reasoning_effort="low",
                evaluator=_evaluator,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                sandbox=True,
                verbose=False,
            )

        task = Task(id="agg_task", instruction="Write OK to res.txt", max_steps=5)
        evaluator = FileContentEvaluator("res.txt", must_contain=["OK"])
        suite_out = self.tmp_dir / "bench_out"
        tracker = CsvExperimentTracker(self.global_dir)
        report = run_benchmark_suite(
            harness_factory=_factory,
            tasks=[(task, evaluator)],
            suite_name="Esc-Suite",
            output_dir=suite_out,
            verbose=False,
            config={
                "model": "fast-model",
                "reasoning_effort": "low",
                "escalate_model": "strong-model",
                "escalate_reasoning_effort": "high",
            },
            tracker=tracker,
        )

        self.assertEqual(report.total_tasks, 1)
        self.assertEqual(report.passed_tasks, 1)
        self.assertEqual(report.escalated_tasks, 1)
        self.assertEqual(report.total_prompt_tokens, 900)  # 2*150 + 2*300
        self.assertEqual(report.total_completion_tokens, 130)  # 2*25 + 2*40
        self.assertEqual(report.total_cached_tokens, 400)  # 2*50 + 2*150
        self.assertAlmostEqual(report.total_cost_usd or 0.0, 0.10, places=8)  # 2*0.01 + 2*0.04

        task_rep = report.tasks[0]
        self.assertTrue(task_rep.passed)
        self.assertEqual(task_rep.total_steps, 4)
        self.assertTrue(task_rep.escalated)
        self.assertEqual(task_rep.escalation_reason, "eval_failed")
        self.assertEqual(task_rep.escalated_from, "fast-model (low)")
        self.assertEqual(task_rep.escalated_to, "strong-model (high)")

        # Verify trace.json and trace.md
        trace_json = json.loads(Path(task_rep.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_json["total_steps"], 4)
        self.assertTrue(trace_json["telemetry"]["escalated"])
        self.assertEqual(trace_json["telemetry"]["escalation_reason"], "eval_failed")
        self.assertEqual(trace_json["telemetry"]["escalated_from"], "fast-model (low)")
        self.assertEqual(trace_json["telemetry"]["escalated_to"], "strong-model (high)")
        self.assertEqual(len(trace_json["telemetry"]["attempts"]), 2)
        self.assertEqual(trace_json["telemetry"]["attempts"][0]["steps"], 2)
        self.assertEqual(trace_json["telemetry"]["attempts"][1]["steps"], 2)
        self.assertAlmostEqual(trace_json["telemetry"]["total_cost_usd"], 0.10, places=8)

        trace_md = (Path(task_rep.trace_path).parent / "trace.md").read_text(encoding="utf-8")
        self.assertIn("**Escalated**: `True`", trace_md)
        self.assertIn("**Attempt 1**:", trace_md)
        self.assertIn("**Attempt 2**:", trace_md)

        # Verify BenchmarkReport markdown and scorecard
        md = report.to_markdown()
        self.assertIn("**Escalated Tasks:** 1/1", md)
        self.assertIn("| Escalation |", md)
        self.assertIn("eval_failed", md)
        buf = io.StringIO()
        with redirect_stdout(buf):
            report.print_scorecard()
        scorecard_out = buf.getvalue()
        self.assertIn("Escalated: 1", scorecard_out)
        self.assertIn("Escalate: strong-model (HIGH)", scorecard_out)

        # Verify CSV tracking
        with tracker.runs_csv_path.open("r", encoding="utf-8", newline="") as f:
            run_rows = list(csv.DictReader(f))
        self.assertEqual(tuple(run_rows[0].keys()), RUN_COLUMNS)
        self.assertEqual(run_rows[0]["escalated_tasks"], "1")
        self.assertEqual(run_rows[0]["escalate_model"], "strong-model")
        self.assertEqual(run_rows[0]["escalate_reasoning_effort"], "high")

        with tracker.tasks_csv_path.open("r", encoding="utf-8", newline="") as f:
            task_rows = list(csv.DictReader(f))
        self.assertEqual(tuple(task_rows[0].keys()), TASK_COLUMNS)
        self.assertEqual(task_rows[0]["escalated"], "true")
        self.assertEqual(task_rows[0]["escalation_reason"], "eval_failed")
        self.assertEqual(task_rows[0]["escalated_from"], "fast-model (low)")
        self.assertEqual(task_rows[0]["escalated_to"], "strong-model (high)")

        # Verify backfill from saved report + standalone trace preserves escalation metadata
        backfill_global = self.tmp_dir / "backfill_global"
        backfill_tracker = CsvExperimentTracker(backfill_global)
        imported = backfill_runs(suite_out, backfill_tracker)
        self.assertEqual(imported, 1)
        with backfill_tracker.tasks_csv_path.open("r", encoding="utf-8", newline="") as f:
            bf_rows = list(csv.DictReader(f))
        self.assertEqual(bf_rows[0]["escalated"], "true")
        self.assertEqual(bf_rows[0]["escalation_reason"], "eval_failed")

        # Verify standalone trace backfill
        standalone_global = self.tmp_dir / "standalone_global"
        standalone_tracker = CsvExperimentTracker(standalone_global)
        standalone_runs = self.tmp_dir / "standalone_runs"
        run_copy = standalone_runs / Path(task_rep.trace_path).parent.name
        run_copy.mkdir(parents=True, exist_ok=True)
        (run_copy / "trace.json").write_text(
            Path(task_rep.trace_path).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        standalone_count = backfill_runs(standalone_runs, standalone_tracker)
        self.assertEqual(standalone_count, 1)
        with standalone_tracker.tasks_csv_path.open("r", encoding="utf-8", newline="") as f:
            st_rows = list(csv.DictReader(f))
        self.assertEqual(st_rows[0]["escalated"], "true")
        self.assertEqual(st_rows[0]["escalation_reason"], "eval_failed")
        self.assertEqual(st_rows[0]["escalated_from"], "fast-model (low)")
        self.assertEqual(st_rows[0]["escalated_to"], "strong-model (high)")

    def test_spec_based_escalate_model_provider_and_invalid_spec_fallback(self) -> None:
        """Invariant: string escalate_model resolves via config/ModelProvider, restores base model, and skips invalid specs gracefully."""

        class _FakeProvider:
            name = "fake-prov"

            def supports(self, connection: Any) -> bool:
                return connection.provider == "fake" or connection.model == "smart-spec"

            def create_model(
                self,
                connection: Any,
                *,
                cache_ttl: str | None = None,
                reasoning_effort: str | None = None,
                global_dir: Any = None,
                config: Any = None,
            ) -> MockModel:
                m = _RecordingTelemetryModel(
                    f"built:{connection.model}",
                    [
                        (
                            "Fix",
                            [
                                ToolCall(
                                    id="w1",
                                    name="write_file",
                                    arguments={"path": "ok.txt", "content": "SPEC_OK"},
                                )
                            ],
                        ),
                        ("Done", []),
                    ],
                    reasoning_effort=reasoning_effort,
                )
                m.provider = connection.provider or "fake"
                return m

        (self.global_dir / "config.json").write_text(
            json.dumps(
                {
                    "models": {
                        "smart": {
                            "model": "smart-spec",
                            "provider": "fake",
                            "endpoint": "https://fake.invalid/v1",
                            "api_key": "fake-key",
                        }
                    },
                    "providers": {
                        "fake": {
                            "endpoint": "https://fake.invalid/v1",
                            "env_keys": [],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        base = _RecordingTelemetryModel(
            "base-spec",
            [
                (
                    "Write bad",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "ok.txt", "content": "BAD"},
                        )
                    ],
                ),
                ("Done", []),
            ],
        )
        h = Harness(
            model=base,
            escalate_model="smart",
            escalate_reasoning_effort="high",
            escalate_on=["eval_failed"],
            model_providers=[_FakeProvider()],  # type: ignore[list-item]
            evaluator=FileContentEvaluator("ok.txt", must_contain=["SPEC_OK"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res = h.run(Task(id="spec_esc", instruction="Write SPEC_OK", max_steps=5))
        self.assertTrue(res.passed)
        self.assertTrue(res.escalated)
        self.assertEqual(res.escalated_to, "fake/built:smart-spec (high)")
        self.assertIs(h.model, base)

        # Unresolvable escalate_model spec skips escalation gracefully and preserves Attempt 1 result.
        base_bad = _RecordingTelemetryModel("base-spec", [("Fail", [])])
        h_bad = Harness(
            model=base_bad,
            escalate_model="nonexistent-model-alias",
            evaluator=FileContentEvaluator("ok.txt", must_contain=["SPEC_OK"]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
        )
        res_bad = h_bad.run(Task(id="bad_spec_esc", instruction="Write SPEC_OK", max_steps=3))
        self.assertFalse(res_bad.passed)
        self.assertFalse(res_bad.escalated)
        self.assertIsNone(res_bad.escalation_reason)

    def test_finalization_and_guard_helpers_positive_and_negative(self) -> None:
        """Invariant: evaluate_run, write_run_patch, check_escalation_guards, and build_run_telemetry enforce strict invariants."""
        logs_dir = self.runs_dir / "helper_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        env = Environment(workspace_dir=self.workspace, logs_dir=logs_dir)
        (self.workspace / "target.txt").write_text("EXPECTED", encoding="utf-8")

        self.assertIsNone(evaluate_run(None, env, [], verbose=False))
        ev_res = evaluate_run(
            FileContentEvaluator("target.txt", must_contain=["EXPECTED"]),
            env,
            [],
            verbose=False,
        )
        assert ev_res is not None
        self.assertTrue(ev_res.passed)
        self.assertEqual(ev_res.score, 1.0)

        patch_dir = self.runs_dir / "patch_dir"
        patch_dir.mkdir(parents=True, exist_ok=True)
        self.assertIsNone(write_run_patch(None, patch_dir, verbose=False))
        self.assertIsNone(write_run_patch("", patch_dir, verbose=False))
        self.assertFalse((patch_dir / "patch.diff").exists())

        written_path = write_run_patch("diff --git a/x b/x\n", patch_dir, verbose=False)
        self.assertEqual(written_path, str(patch_dir / "patch.diff"))
        self.assertEqual(
            (patch_dir / "patch.diff").read_text(encoding="utf-8"), "diff --git a/x b/x\n"
        )

        logs: list[str] = []
        # Exhausted budget blocks escalation.
        r1, rem1 = check_escalation_guards(
            "eval_failed",
            attempt1_cost_usd=0.50,
            max_cost_usd=0.50,
            deadline=None,
            now=100.0,
            log_fn=logs.append,
        )
        self.assertIsNone(r1)
        self.assertEqual(rem1, 0.50)
        self.assertTrue(any("already reached" in msg for msg in logs))

        # Expired deadline blocks escalation.
        logs.clear()
        r2, rem2 = check_escalation_guards(
            "eval_failed",
            attempt1_cost_usd=0.10,
            max_cost_usd=0.50,
            deadline=100.0,
            now=100.0,
            log_fn=logs.append,
        )
        self.assertIsNone(r2)
        self.assertEqual(rem2, 0.40)
        self.assertTrue(any("task timeout already reached" in msg for msg in logs))

        # Under budget and before deadline passes through with remaining budget.
        r3, rem3 = check_escalation_guards(
            "doom_loop",
            attempt1_cost_usd=0.125,
            max_cost_usd=0.50,
            deadline=200.0,
            now=100.0,
            log_fn=logs.append,
        )
        self.assertEqual(r3, "doom_loop")
        self.assertEqual(rem3, 0.375)

        # build_run_telemetry strips stale total_cost_usd when attribution reports None on escalated/offset runs.
        no_cost_attr = RunAttribution(
            total_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cached_tokens=2),
            parent_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cached_tokens=2),
            subagent_usage=TokenUsage(),
            total_cost_usd=None,
            parent_cost_usd=None,
            subagent_cost_usd=None,
        )
        telemetry = build_run_telemetry(
            cache_stats={"cache_ttl": "5m", "total_cost_usd": 99.0},
            attribution=no_cost_attr,
            total_steps=1,
            subagent_steps=0,
            compactions=0,
            start_cost=1.0,
            escalated=True,
            escalation_reason="eval_failed",
            escalated_from="m1",
            escalated_to="m2",
        )
        self.assertNotIn("total_cost_usd", telemetry)
        self.assertEqual(telemetry["total_prompt_tokens"], 10)
        self.assertEqual(telemetry["total_completion_tokens"], 5)
        self.assertEqual(telemetry["total_cached_tokens"], 2)
        self.assertTrue(telemetry["escalated"])

        # merge_escalated_attempts rolls up attempts and attributions accurately.
        a1 = AttemptMetrics(
            finish_reason="completed",
            steps=[],
            duration_s=1.25,
            eval_result=EvalResult(passed=False, score=0.0, feedback="fail"),
            patch_diff=None,
            attribution=RunAttribution(
                total_usage=TokenUsage(prompt_tokens=10, completion_tokens=2),
                parent_usage=TokenUsage(prompt_tokens=10, completion_tokens=2),
                subagent_usage=TokenUsage(),
                total_cost_usd=0.01,
                parent_cost_usd=0.01,
                subagent_cost_usd=None,
            ),
            subagent_steps=1,
            rate_limit_wait_s=0.5,
            cache_stats={},
            start_cost=None,
        )
        a2 = AttemptMetrics(
            finish_reason="completed",
            steps=[],
            duration_s=2.5,
            eval_result=EvalResult(passed=True, score=1.0, feedback="pass"),
            patch_diff=None,
            attribution=RunAttribution(
                total_usage=TokenUsage(prompt_tokens=20, completion_tokens=4),
                parent_usage=TokenUsage(prompt_tokens=20, completion_tokens=4),
                subagent_usage=TokenUsage(),
                total_cost_usd=0.03,
                parent_cost_usd=0.03,
                subagent_cost_usd=None,
            ),
            subagent_steps=2,
            rate_limit_wait_s=1.0,
            cache_stats={},
            start_cost=None,
        )
        merged_attr, merged_sub_steps, merged_rl, attempts_meta = merge_escalated_attempts(
            first=a1,
            second=a2,
            escalated_from="m1",
            escalated_to="m2",
            base_effort="low",
            esc_effort="high",
        )
        self.assertAlmostEqual(merged_attr.total_cost_usd or 0.0, 0.04, places=8)
        self.assertEqual(merged_sub_steps, 3)
        self.assertEqual(merged_rl, 1.5)
        self.assertEqual(len(attempts_meta), 2)
        self.assertFalse(attempts_meta[0]["passed"])
        self.assertTrue(attempts_meta[1]["passed"])

    def test_handoff_preserves_middle_failure_headers_across_truncation(self) -> None:
        """Invariant: oversized failure output pins every unique failing test line up top while staying bounded."""
        feedback = "\n".join(
            [
                "Score: 0.99 | Partial: 0.99 | F2P: 67/69 | P2P: 280/282",
                "[verifier] ===== FAILURES (4) =====",
                "[verifier] ✗ [p2p] tests.test_one",
                "    " + ("traceback_one " * 30),
                "[verifier] ✗ [p2p] tests.test_two_middle_hidden",
                "    " + ("traceback_two " * 80),
                "[verifier] ✗ [f2p] tests.test_three",
                "    " + ("traceback_three " * 30),
                "[verifier] ✗ [f2p] tests.test_four",
                "    TAIL_ASSERTION_MARKER",
            ]
        )
        extracted = extract_attempt_failure_output(
            finish_reason="completed",
            eval_result=EvalResult(passed=False, score=0.99, feedback=feedback),
            max_output_chars=500,
        )
        self.assertLessEqual(len(extracted), 500)
        self.assertTrue(extracted.startswith("Failure summary:"))
        self.assertIn("[verifier] ✗ [p2p] tests.test_one", extracted)
        self.assertIn("[verifier] ✗ [p2p] tests.test_two_middle_hidden", extracted)
        self.assertIn("[verifier] ✗ [f2p] tests.test_three", extracted)
        self.assertIn("[verifier] ✗ [f2p] tests.test_four", extracted)
        self.assertIn("TAIL_ASSERTION_MARKER", extracted)

        # Negative / overflow guard: when failing lines exceed half budget, truncates gracefully within max_chars.
        many_failures = "\n".join(
            f"FAILED tests/test_mod.py::test_case_{idx:03d} - assertion details {idx}"
            for idx in range(40)
        )
        bounded = extract_attempt_failure_output(
            finish_reason="completed",
            eval_result=EvalResult(passed=False, score=0.0, feedback=many_failures),
            max_output_chars=260,
        )
        self.assertLessEqual(len(bounded), 260)
        self.assertIn("FAILED tests/test_mod.py::test_case_000", bounded)
        self.assertIn("more)", bounded)

    def test_handoff_includes_changed_files_summary_and_workspace_mode_guidance(self) -> None:
        """Invariant: truncated multi-file diffs prepend a changed-files summary and Attempt 2 instructions distinguish dirty vs clean workspace."""
        multi_diff = "\n".join(
            [
                "diff --git a/alpha.py b/alpha.py",
                "--- a/alpha.py",
                "+++ b/alpha.py",
                "@@ -1,2 +1,3 @@",
                "-old_a",
                "+new_a1",
                "+new_a2",
                "+ " + ("A" * 240),
                "diff --git a/zeta/csv_stream.go b/zeta/csv_stream.go",
                "--- a/zeta/csv_stream.go",
                "+++ b/zeta/csv_stream.go",
                "@@ -10,1 +10,2 @@",
                "+added_stream_fix",
            ]
        )
        dirty_prompt = build_escalation_handoff_prompt(
            original_instruction="Fix csv stream",
            finish_reason="completed",
            step_count=12,
            eval_result=EvalResult(passed=False, score=0.9, feedback="FAIL\tpkg/stream"),
            patch_diff=multi_diff,
            clean_workspace=False,
            max_output_chars=400,
            max_diff_chars=360,
        )
        self.assertIn("Changed files in Attempt 1 diff (2):", dirty_prompt)
        self.assertIn("- `alpha.py` (+3 / -1)", dirty_prompt)
        self.assertIn("- `zeta/csv_stream.go` (+1 / -0)", dirty_prompt)
        self.assertIn("Do NOT repeat greenfield discovery", dirty_prompt)

        clean_prompt = build_escalation_handoff_prompt(
            original_instruction="Fix csv stream",
            finish_reason="completed",
            step_count=12,
            eval_result=EvalResult(passed=False, score=0.9, feedback="FAIL\tpkg/stream"),
            patch_diff=multi_diff,
            clean_workspace=True,
            max_output_chars=400,
            max_diff_chars=360,
        )
        self.assertIn("workspace was reset to its clean pre-task state", clean_prompt)
        self.assertNotIn("Do NOT repeat greenfield discovery", clean_prompt)


if __name__ == "__main__":
    unittest.main()
