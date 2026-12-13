from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from core.config import ConfigLayers, HarnessConfig, ResolvedConfig
from core.defaults import load_defaults
from core.environment import Environment
from core.evaluator import FileContentEvaluator
from core.finalization import (
    bind_subagent_budget,
    build_run_telemetry,
    evaluate_run,
    make_run_cost_getter,
    truncate_preserving_matching_lines,
    truncate_text,
    write_run_patch,
)
from core.harness import Harness
from core.model import MockModel
from core.types import Message, RunResult, Task, ToolCall
from core.usage import RunAttribution, TokenUsage

_LEGACY_ESCALATE_KEYS = (
    "escalate_model",
    "escalate_reasoning_effort",
    "escalate_on",
    "escalate_clean_workspace",
    "escalate_max_handoff_diff_chars",
    "escalate_max_handoff_output_chars",
)


class _UsageModel(MockModel):
    """MockModel reporting fixed per-step usage and cost."""

    def __init__(self, script: list[tuple[str, list[ToolCall]]], usage: dict[str, Any]):
        super().__init__(script=script, cache_ttl="5m")
        self.model = "fast-model"
        self.provider = "mock"
        self._usage_template = dict(usage)

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        self._update_usage(dict(self._usage_template))
        return super().generate(messages, tools)


class TestRunFinalization(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="mh_finalization_"))
        self.global_dir = self.tmp_dir / "global"
        self.global_dir.mkdir()
        self.runs_dir = self.tmp_dir / "runs"
        self.runs_dir.mkdir()
        self.workspace = self.tmp_dir / "workspace"
        self.workspace.mkdir()

    def _harness(self, model: MockModel, **kwargs: Any) -> Harness:
        return Harness(
            model=model,
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=True,
            verbose=False,
            **kwargs,
        )

    def test_single_run_has_no_escalation_metadata_and_rolls_up_usage(self) -> None:
        """Invariant: one run executes exactly once and records parent usage/cost without escalation fields."""
        model = _UsageModel(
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
            {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01},
        )
        harness = self._harness(
            model, evaluator=FileContentEvaluator("ok.txt", must_contain=["PASS"])
        )
        result = harness.run(Task(id="single", instruction="Write PASS to ok.txt", max_steps=5))

        self.assertTrue(result.passed)
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(result.total_steps, 2)
        self.assertEqual(result.prompt_tokens, 200)
        self.assertEqual(result.completion_tokens, 40)
        self.assertEqual(result.total_cost_usd, 0.02)
        self.assertFalse(hasattr(result, "escalated"))
        self.assertFalse(hasattr(result, "escalation_reason"))

        trace = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        telemetry = trace["telemetry"]
        self.assertEqual(telemetry["total_prompt_tokens"], 200)
        self.assertEqual(telemetry["parent"]["steps"], 2)
        self.assertEqual(telemetry["subagents"]["steps"], 0)
        for key in ("escalated", "escalation_reason", "escalated_from", "escalated_to", "attempts"):
            self.assertNotIn(key, telemetry)

    def test_failed_run_is_not_retried_and_reports_failure(self) -> None:
        """Negative case: a failing evaluation is reported once; no second attempt is launched."""
        model = _UsageModel(
            [("Done without writing", [])],
            {"prompt_tokens": 10, "completion_tokens": 2},
        )
        harness = self._harness(
            model, evaluator=FileContentEvaluator("ok.txt", must_contain=["PASS"])
        )
        result = harness.run(Task(id="fails", instruction="Write PASS to ok.txt", max_steps=5))

        self.assertFalse(result.passed)
        self.assertEqual(result.finish_reason, "completed")
        self.assertEqual(result.total_steps, 1)

    def test_escalate_settings_are_removed_from_harness_and_config(self) -> None:
        """Invariant: no escalate_* kwarg, config field, or default remains."""
        init_params = set(inspect.signature(Harness.__init__).parameters)
        config_fields = set(HarnessConfig.__dataclass_fields__)
        resolved_fields = set(ResolvedConfig.__dataclass_fields__)
        defaults = load_defaults()
        for key in _LEGACY_ESCALATE_KEYS:
            self.assertNotIn(key, init_params)
            self.assertNotIn(key, config_fields)
            self.assertNotIn(key, resolved_fields)
            self.assertNotIn(key, defaults)
        with self.assertRaises(TypeError):
            Harness(model=MockModel(script=[]), escalate_model="x")  # type: ignore[call-arg]

    def test_legacy_escalate_keys_in_config_are_ignored(self) -> None:
        """Negative case: stale escalate_* keys in config.json do not break resolution."""
        layers = ConfigLayers.of(
            {"escalate_on": ["bogus_trigger"], "escalate_model": "m", "max_steps": 7}, {}, {}
        )
        cfg = HarnessConfig().resolve(layers)
        self.assertFalse(hasattr(cfg, "escalate_on"))
        self.assertFalse(hasattr(cfg, "escalate_model"))

    def test_evaluate_run_and_write_run_patch(self) -> None:
        logs_dir = self.runs_dir / "helper_logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        env = Environment(workspace_dir=self.workspace, logs_dir=logs_dir)
        (self.workspace / "target.txt").write_text("EXPECTED", encoding="utf-8")

        self.assertIsNone(evaluate_run(None, env, [], verbose=False))
        passing = evaluate_run(
            FileContentEvaluator("target.txt", must_contain=["EXPECTED"]), env, [], verbose=False
        )
        assert passing is not None
        self.assertTrue(passing.passed)
        self.assertEqual(passing.score, 1.0)
        failing = evaluate_run(
            FileContentEvaluator("target.txt", must_contain=["MISSING"]), env, [], verbose=False
        )
        assert failing is not None
        self.assertFalse(failing.passed)

        patch_dir = self.runs_dir / "patch_dir"
        patch_dir.mkdir()
        self.assertIsNone(write_run_patch(None, patch_dir, verbose=False))
        self.assertIsNone(write_run_patch("", patch_dir, verbose=False))
        self.assertFalse((patch_dir / "patch.diff").exists())
        written = write_run_patch("diff --git a/x b/x\n", patch_dir, verbose=False)
        self.assertEqual(written, str(patch_dir / "patch.diff"))
        self.assertEqual(
            (patch_dir / "patch.diff").read_text(encoding="utf-8"), "diff --git a/x b/x\n"
        )

    def test_build_run_telemetry_cost_handling(self) -> None:
        usage = TokenUsage(prompt_tokens=10, completion_tokens=5, cached_tokens=2)
        no_cost = RunAttribution(
            total_usage=usage,
            parent_usage=usage,
            subagent_usage=TokenUsage(),
            total_cost_usd=None,
            parent_cost_usd=None,
            subagent_cost_usd=None,
        )
        telemetry = build_run_telemetry(
            cache_stats={"cache_ttl": "5m", "total_cost_usd": 99.0},
            attribution=no_cost,
            total_steps=1,
            subagent_steps=0,
            compactions=0,
            start_cost=1.0,
        )
        self.assertNotIn("total_cost_usd", telemetry)
        self.assertEqual(telemetry["total_prompt_tokens"], 10)
        self.assertEqual(telemetry["total_completion_tokens"], 5)
        self.assertEqual(telemetry["total_cached_tokens"], 2)
        self.assertEqual(telemetry["parent"]["steps"], 1)
        self.assertNotIn("escalated", telemetry)

        with_cost = RunAttribution(
            total_usage=usage,
            parent_usage=usage,
            subagent_usage=TokenUsage(),
            total_cost_usd=0.25,
            parent_cost_usd=0.25,
            subagent_cost_usd=None,
        )
        telemetry = build_run_telemetry(
            cache_stats={},
            attribution=with_cost,
            total_steps=2,
            subagent_steps=0,
            compactions=1,
            start_cost=None,
        )
        self.assertEqual(telemetry["total_cost_usd"], 0.25)
        self.assertEqual(telemetry["compactions"], 1)

    def test_subagent_budget_binding(self) -> None:
        class _Sub:
            remaining_cost_getter = None
            total_usage = TokenUsage()
            total_steps = 0
            total_cost_usd = 0.0
            has_reported_cost = False

        sub = _Sub()
        bind_subagent_budget(sub, lambda: 0.4, 1.0)
        self.assertAlmostEqual(sub.remaining_cost_getter() or 0.0, 0.6)  # type: ignore[misc]
        bind_subagent_budget(sub, lambda: 5.0, 1.0)
        self.assertEqual(sub.remaining_cost_getter(), 0.0)  # type: ignore[misc]
        bind_subagent_budget(sub, lambda: None, 1.0)
        self.assertEqual(sub.remaining_cost_getter(), 1.0)  # type: ignore[misc]
        bind_subagent_budget(sub, lambda: 0.4, None)
        self.assertIsNone(sub.remaining_cost_getter)
        # Objects without the attribute are ignored rather than mutated.
        bind_subagent_budget(object(), lambda: 0.4, 1.0)
        bind_subagent_budget(None, lambda: 0.4, 1.0)

        getter = make_run_cost_getter(lambda: [], lambda: {}, None, 0, None)
        self.assertIsNone(getter())

    def test_truncate_text_is_bounded(self) -> None:
        self.assertEqual(truncate_text("  hello  ", 100), "hello")
        self.assertEqual(truncate_text("hello", 0), "")
        self.assertEqual(truncate_text("   ", 10), "")
        head = truncate_text("x" * 100, 40)
        self.assertEqual(len(head), 40)
        self.assertTrue(head.endswith("... [truncated]"))
        tail = truncate_text("a" * 50 + "MID" + "z" * 50, 60, preserve_tail=True)
        self.assertLessEqual(len(tail), 60)
        self.assertIn("... [truncated] ...", tail)
        self.assertTrue(tail.endswith("z"))

    def test_truncate_preserving_matching_lines_keeps_failing_headers(self) -> None:
        feedback = "\n".join(
            [
                "Score: 0.99",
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
        out = truncate_preserving_matching_lines(
            feedback, 500, prefixes=("[verifier] ✗",), heading="Failing checks:"
        )
        self.assertLessEqual(len(out), 500)
        self.assertTrue(out.startswith("Failing checks:"))
        for name in (
            "tests.test_one",
            "tests.test_two_middle_hidden",
            "tests.test_three",
            "tests.test_four",
        ):
            self.assertIn(name, out)
        self.assertIn("TAIL_ASSERTION_MARKER", out)

        many = "\n".join(
            f"FAILED tests/test_mod.py::test_case_{i:03d} - detail {i}" for i in range(40)
        )
        bounded = truncate_preserving_matching_lines(
            many, 260, prefixes=("FAILED ",), heading="Failing checks:"
        )
        self.assertLessEqual(len(bounded), 260)
        self.assertIn("FAILED tests/test_mod.py::test_case_000", bounded)
        self.assertIn("more)", bounded)

        # Short input is returned untouched; non-positive budget yields empty text.
        self.assertEqual(
            truncate_preserving_matching_lines(
                "short", 100, prefixes=("FAILED ",), heading="Failing checks:"
            ),
            "short",
        )
        self.assertEqual(
            truncate_preserving_matching_lines(
                many, 0, prefixes=("FAILED ",), heading="Failing checks:"
            ),
            "",
        )

    def test_run_result_has_no_escalation_fields(self) -> None:
        names = set(RunResult.__dataclass_fields__)
        for key in ("escalated", "escalation_reason", "escalated_from", "escalated_to"):
            self.assertNotIn(key, names)


if __name__ == "__main__":
    unittest.main()
