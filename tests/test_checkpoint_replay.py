"""Tests for generalized checkpoint loading, mid-run branching, replay execution, and lineage tracking."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from benchmarks.checkpoint_replay import (
    load_suite_checkpoints,
    resolve_checkpoint_task_context,
    run_checkpoint_suite,
)
from benchmarks.experiments import (
    RUN_COLUMNS,
    TASK_COLUMNS,
    CsvExperimentTracker,
    backfill_runs,
    format_experiments_markdown,
    load_experiment_runs,
    load_experiment_tasks,
)
from benchmarks.harbor import HarborEvaluator
from core.checkpoint_replay import (
    WORKSPACE_SNAPSHOT_DIRNAME,
    bash_references_outside_workspace,
    load_run_checkpoint,
)
from core.environment import ContainerEnvironment, Environment
from core.evaluator import CommandTestEvaluator
from core.harness import Harness
from core.model import MockModel
from core.types import EvalResult, ToolCall

PATCH_V1_TO_V2 = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-value = 1
+value = 2
"""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _make_repo(root: Path, *, name: str = "repo", text: str = "value = 1\n") -> Path:
    repo = root / name
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "app.py").write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _step_record(
    step_index: int,
    *,
    prompt_messages: list[dict],
    content: str = "",
    tool_calls: list[dict] | None = None,
    tool_results: list[dict] | None = None,
) -> dict:
    return {
        "step_index": step_index,
        "timestamp": "2026-12-14T10:00:00.000Z",
        "duration_s": 0.1,
        "compaction_applied": False,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "prompt_messages": prompt_messages,
        "model_response": {
            "content": content,
            "tool_calls": tool_calls or [],
        },
        "tool_results": tool_results or [],
    }


def _write_jsonl(path: Path, steps: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")


class TestCheckpointLoadingAndMidRun(unittest.TestCase):
    def test_loads_crashed_run_from_trajectory_jsonl_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "crashed_run"
            run_dir.mkdir()
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fix the bug in app.py"},
                    ],
                    tool_calls=[{"id": "c1", "name": "read_file", "arguments": {"path": "app.py"}}],
                    tool_results=[{"call_id": "c1", "output": "value = 1\n", "exit_code": 0}],
                )
            ]
            _write_jsonl(run_dir / "trajectory.jsonl", steps)

            cp = load_run_checkpoint(run_dir)
            self.assertEqual(cp.task_id, "crashed_run")
            self.assertEqual(cp.instruction, "Fix the bug in app.py")
            self.assertEqual(cp.total_steps, 1)
            self.assertIsNone(cp.from_step)
            self.assertEqual(len(cp.messages), 4)
            self.assertEqual(cp.messages[-1]["role"], "tool")
            self.assertEqual(cp.workspace_reconstruction_mode, "end_patch")

    def test_mid_run_clean_readonly_prefix_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            run_dir.mkdir()
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Update app.py"},
                    ],
                    tool_calls=[
                        {"id": "c1", "name": "read_file", "arguments": {"path": "app.py"}},
                        {"id": "c2", "name": "bash", "arguments": {"command": "git status"}},
                    ],
                    tool_results=[
                        {"call_id": "c1", "output": "value = 1\n", "exit_code": 0},
                        {"call_id": "c2", "output": "clean", "exit_code": 0},
                    ],
                ),
                _step_record(
                    2,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Update app.py"},
                    ],
                    tool_calls=[
                        {
                            "id": "c3",
                            "name": "write_file",
                            "arguments": {"path": "app.py", "content": "value = 99\n"},
                        }
                    ],
                    tool_results=[{"call_id": "c3", "output": "wrote", "exit_code": 0}],
                ),
            ]
            _write_jsonl(run_dir / "trajectory.jsonl", steps)

            cp = load_run_checkpoint(run_dir, from_step=1)
            self.assertEqual(cp.from_step, 1)
            self.assertEqual(cp.workspace_reconstruction_mode, "mid_run_clean_base")
            assert cp.mid_run_analysis is not None
            self.assertTrue(cp.mid_run_analysis.exact)
            self.assertEqual(cp.messages[-1]["tool_call_id"], "c2")

    def test_mid_run_deterministic_edit_replay_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            run_dir.mkdir()
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Update app.py"},
                    ],
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "edit_file",
                            "arguments": {
                                "path": "/app/app.py",
                                "old_str": "value = 1",
                                "new_str": "value = 2",
                            },
                        },
                        {
                            "id": "c2",
                            "name": "write_file",
                            "arguments": {"path": "/workspace/extra.txt", "content": "step1\n"},
                        },
                        {
                            "id": "c_fail",
                            "name": "write_file",
                            "arguments": {"path": "should_not_exist.txt", "content": "bad"},
                        },
                    ],
                    tool_results=[
                        {"call_id": "c1", "output": "ok", "exit_code": 0},
                        {"call_id": "c2", "output": "ok", "exit_code": 0},
                        {"call_id": "c_fail", "output": "denied", "exit_code": 1},
                    ],
                ),
                _step_record(
                    2,
                    prompt_messages=[{"role": "system", "content": "sys"}],
                    tool_calls=[
                        {
                            "id": "c3",
                            "name": "write_file",
                            "arguments": {"path": "app.py", "content": "value = 999\n"},
                        }
                    ],
                    tool_results=[{"call_id": "c3", "output": "ok", "exit_code": 0}],
                ),
            ]
            _write_jsonl(run_dir / "trajectory.jsonl", steps)

            cp = load_run_checkpoint(run_dir, from_step=1)
            self.assertEqual(cp.workspace_reconstruction_mode, "mid_run_replay_edits")
            assert cp.mid_run_analysis is not None
            self.assertTrue(cp.mid_run_analysis.exact)
            self.assertEqual(cp.mid_run_analysis.prefix_file_edits, 2)

            repo = _make_repo(root)
            harness = Harness(
                model=MockModel(
                    [("Checked", [ToolCall(id="f1", name="finish", arguments={"summary": "ok"})])]
                ),
                workspace_dir=repo,
                global_dir=root / "global",
                runs_dir=root / "out",
                verbose=False,
                require_finish_tool=True,
            )
            res = harness.run_from_checkpoint(cp, agent="parent")
            ws = Path(res.workspace_path)
            self.assertEqual((ws / "app.py").read_text(encoding="utf-8"), "value = 2\n")
            self.assertEqual((ws / "extra.txt").read_text(encoding="utf-8"), "step1\n")
            self.assertFalse((ws / "should_not_exist.txt").exists())
            # Base repo remained pristine.
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "value = 1\n")

    def test_mid_run_unchanged_suffix_uses_end_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            snap = run_dir / WORKSPACE_SNAPSHOT_DIRNAME
            snap.mkdir(parents=True)
            (snap / "app.py").write_text("generated_by_bash = True\n", encoding="utf-8")
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Generate file"},
                    ],
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "bash",
                            "arguments": {"command": "echo 'generated_by_bash = True' > app.py"},
                        }
                    ],
                    tool_results=[{"call_id": "c1", "output": "", "exit_code": 0}],
                ),
                _step_record(
                    2,
                    prompt_messages=[{"role": "system", "content": "sys"}],
                    tool_calls=[
                        {"id": "c2", "name": "bash", "arguments": {"command": "git status"}}
                    ],
                    tool_results=[{"call_id": "c2", "output": "clean", "exit_code": 0}],
                ),
            ]
            _write_jsonl(run_dir / "trajectory.jsonl", steps)

            cp = load_run_checkpoint(run_dir, from_step=1)
            self.assertEqual(cp.workspace_reconstruction_mode, "mid_run_end_unchanged")
            assert cp.mid_run_analysis is not None
            self.assertTrue(cp.mid_run_analysis.exact)
            self.assertFalse(cp.needs_base_workspace())

    def test_mid_run_ambiguous_bash_rejects_auto_and_allows_explicit_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run1"
            snap = run_dir / WORKSPACE_SNAPSHOT_DIRNAME
            snap.mkdir(parents=True)
            (snap / "app.py").write_text("end_state = True\n", encoding="utf-8")
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Mutate"},
                    ],
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "bash",
                            "arguments": {"command": "echo hi > out.txt"},
                        }
                    ],
                    tool_results=[{"call_id": "c1", "output": "", "exit_code": 0}],
                ),
                _step_record(
                    2,
                    prompt_messages=[{"role": "system", "content": "sys"}],
                    tool_calls=[
                        {
                            "id": "c2",
                            "name": "bash",
                            "arguments": {"command": "rm -f out.txt"},
                        }
                    ],
                    tool_results=[{"call_id": "c2", "output": "", "exit_code": 0}],
                ),
            ]
            _write_jsonl(run_dir / "trajectory.jsonl", steps)

            with self.assertRaises(ValueError):
                load_run_checkpoint(run_dir, from_step=1, mid_run_workspace="auto")

            for mode, expected_ws_mode in (
                ("replay-edits", "mid_run_best_effort_replay"),
                ("end", "mid_run_best_effort_end"),
                ("base", "mid_run_best_effort_base"),
            ):
                cp = load_run_checkpoint(run_dir, from_step=1, mid_run_workspace=mode)
                self.assertEqual(cp.workspace_reconstruction_mode, expected_ws_mode)
                assert cp.mid_run_analysis is not None
                self.assertFalse(cp.mid_run_analysis.exact)
                self.assertEqual(len(cp.mid_run_analysis.warnings), 1)

    def test_invalid_from_step_and_mid_run_mode_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            run_dir.mkdir()
            _write_jsonl(
                run_dir / "trajectory.jsonl",
                [
                    _step_record(
                        1,
                        prompt_messages=[{"role": "user", "content": "Task"}],
                        content="Done",
                    )
                ],
            )
            for bad_step in (0, -1, True, 2):
                with self.subTest(bad_step=bad_step):
                    with self.assertRaises(ValueError):
                        load_run_checkpoint(run_dir, from_step=bad_step)
            with self.assertRaises(ValueError):
                load_run_checkpoint(run_dir, from_step=1, mid_run_workspace="invalid-mode")


class TestSuiteCheckpointLoading(unittest.TestCase):
    def test_loads_relocated_suite_report_with_task_and_only_failed_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_dir = Path(tmp) / "suite_run"
            suite_dir.mkdir()
            for tid, passed in (("t_pass", True), ("t_fail_a", False), ("t_fail_b", False)):
                tdir = suite_dir / f"{tid}_20261214_abc123"
                tdir.mkdir()
                (tdir / "trace.json").write_text(
                    json.dumps(
                        {
                            "task": {"id": tid, "instruction": f"Solve {tid}"},
                            "eval_result": {"passed": passed, "score": 1.0 if passed else 0.0},
                            "finish_reason": "completed",
                            "total_steps": 3,
                        }
                    ),
                    encoding="utf-8",
                )

            # Simulate trace_path pointing to an old moved location while leaf dir exists under suite_dir.
            report_payload = {
                "suite_name": "Mini-SWE",
                "config": {"model": "old-model", "provider": "openrouter"},
                "tasks": [
                    {
                        "task_id": "t_pass",
                        "passed": True,
                        "score": 1.0,
                        "trace_path": "/old/host/t_pass_20261214_abc123/trace.json",
                    },
                    {
                        "task_id": "t_fail_a",
                        "passed": False,
                        "score": 0.0,
                        "trace_path": "/old/host/t_fail_a_20261214_abc123/trace.json",
                    },
                    {
                        "task_id": "t_fail_b",
                        "passed": False,
                        "score": 0.0,
                        "trace_path": "/old/host/t_fail_b_20261214_abc123/trace.json",
                    },
                ],
            }
            (suite_dir / "mini_swe_report.json").write_text(
                json.dumps(report_payload), encoding="utf-8"
            )

            all_loaded = load_suite_checkpoints(suite_dir)
            self.assertTrue(all_loaded.is_suite)
            self.assertEqual(all_loaded.suite_name, "Mini-SWE")
            self.assertEqual(
                [c.task_id for c in all_loaded.checkpoints], ["t_pass", "t_fail_a", "t_fail_b"]
            )

            failed_only = load_suite_checkpoints(suite_dir, only_failed=True)
            self.assertEqual([c.task_id for c in failed_only.checkpoints], ["t_fail_a", "t_fail_b"])

            filtered = load_suite_checkpoints(suite_dir, only_failed=True, task_filter="fail_b")
            self.assertEqual([c.task_id for c in filtered.checkpoints], ["t_fail_b"])
            self.assertEqual(filtered.checkpoints[0].source_model, "old-model")

    def test_loads_suite_without_report_from_child_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            suite_dir = Path(tmp) / "raw_suite"
            suite_dir.mkdir()
            for name in ("task_a", "task_b"):
                sub = suite_dir / name
                sub.mkdir()
                (sub / "trace.json").write_text(
                    json.dumps({"task": {"id": name, "instruction": f"Do {name}"}}),
                    encoding="utf-8",
                )
            (suite_dir / "reviews").mkdir()  # ignored

            loaded = load_suite_checkpoints(suite_dir)
            self.assertTrue(loaded.is_suite)
            self.assertEqual([c.task_id for c in loaded.checkpoints], ["task_a", "task_b"])


class TestHarnessCheckpointReplay(unittest.TestCase):
    def test_parent_continuation_swaps_preset_and_appends_followup_with_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            global_dir = root / "global"
            preset_dir = global_dir / "presets" / "fixer-pro"
            (preset_dir / "skills" / "strict-check").mkdir(parents=True)
            (preset_dir / "skills" / "strict-check" / "SKILL.md").write_text(
                "---\nname: strict-check\ndescription: Verify everything strictly\n---\nRun tests.\n",
                encoding="utf-8",
            )
            (preset_dir / "agent.md").write_text(
                "---\nname: Fixer Pro\n---\nYou are Fixer Pro.\n",
                encoding="utf-8",
            )

            run_dir = root / "runs" / "orig"
            run_dir.mkdir(parents=True)
            steps = [
                _step_record(
                    1,
                    prompt_messages=[
                        {"role": "system", "content": "Old system prompt"},
                        {"role": "user", "content": "Set value to 2 in app.py"},
                    ],
                    tool_calls=[
                        {
                            "id": "w1",
                            "name": "write_file",
                            "arguments": {"path": "app.py", "content": "value = 2\n"},
                        }
                    ],
                    tool_results=[{"call_id": "w1", "output": "ok", "exit_code": 0}],
                )
            ]
            (run_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {"id": "host_task", "instruction": "Set value to 2 in app.py"},
                        "steps": steps,
                        "total_steps": 1,
                        "finish_reason": "max_steps_exceeded",
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "patch.diff").write_text(PATCH_V1_TO_V2, encoding="utf-8")

            cp = load_run_checkpoint(run_dir)
            seen_prompts: list[list[dict]] = []

            class _InspectingMock(MockModel):
                def generate(self, messages, tools=None):
                    seen_prompts.append([m.to_dict() for m in messages])
                    return super().generate(messages, tools)

            model = _InspectingMock(
                [
                    (
                        "Updating to 3",
                        [
                            ToolCall(
                                id="w2",
                                name="write_file",
                                arguments={"path": "app.py", "content": "value = 3\n"},
                            )
                        ],
                    ),
                    ("Done", [ToolCall(id="f1", name="finish", arguments={"summary": "Updated"})]),
                ]
            )
            evaluator = CommandTestEvaluator(
                command='python3 -c "import app; assert app.value == 3"'
            )
            harness = Harness(
                model=model,
                workspace_dir=repo,
                global_dir=global_dir,
                runs_dir=root / "branch_runs",
                preset="fixer-pro",
                evaluator=evaluator,
                verbose=False,
                require_finish_tool=True,
            )
            result = harness.run_from_checkpoint(
                cp,
                agent="parent",
                followup_instruction="Actually set value = 3 instead.",
            )
            self.assertTrue(result.passed)
            self.assertEqual(result.score, 1.0)
            self.assertEqual(result.total_steps, 2)
            # Refreshed system prompt uses the swapped preset & skills, while preserving prior history + followup.
            first_call = seen_prompts[0]
            self.assertIn("You are Fixer Pro.", first_call[0]["content"])
            self.assertIn("strict-check", first_call[0]["content"])
            self.assertEqual(first_call[1]["content"], "Set value to 2 in app.py")
            self.assertEqual(first_call[3]["role"], "tool")
            self.assertEqual(first_call[4]["role"], "user")
            self.assertEqual(first_call[4]["content"], "Actually set value = 3 instead.")
            # Base repo untouched; cumulative patch captured.
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "value = 1\n")
            trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
            self.assertEqual(trace_data["checkpoint"]["agent"], "parent")
            self.assertIn("+value = 3", trace_data["patch_diff"])

    def test_subagent_replay_with_custom_preset_subagent_and_leak_guard_eval_unwrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            global_dir = root / "global"
            preset_dir = global_dir / "presets" / "custom-ops"
            (preset_dir / "subagents").mkdir(parents=True)
            (preset_dir / "agent.md").write_text(
                "---\nname: Custom Ops\ntools: [read_file, write_file, bash]\n---\nBase.\n",
                encoding="utf-8",
            )
            (preset_dir / "subagents" / "auditor.md").write_text(
                "---\nname: auditor\nmodel: stale-frontmatter-model\ntools: [read_file, write_file, bash]\n---\nAudit and fix.\n",
                encoding="utf-8",
            )

            run_dir = root / "runs" / "orig"
            run_dir.mkdir(parents=True)
            (run_dir / "trace.json").write_text(
                json.dumps({"task": {"id": "t1", "instruction": "Set value to 4"}}),
                encoding="utf-8",
            )
            (run_dir / "patch.diff").write_text(PATCH_V1_TO_V2, encoding="utf-8")
            cp = load_run_checkpoint(run_dir)

            # Evaluator uses a command containing "verifier" — leak guard MUST be unwrapped before eval runs!
            class _VerifierWordEvaluator:
                def evaluate(self, env: Environment, steps: list) -> EvalResult:
                    code, out = env.execute_bash(
                        "python3 -c \"import app; print('verifier', app.value); assert app.value == 4\""
                    )
                    return EvalResult(
                        passed=(code == 0), score=1.0 if code == 0 else 0.0, feedback=out
                    )

            # Subagent attempts to leak ../trace.json (blocked), then writes value = 4.
            model = MockModel(
                [
                    (
                        "Try leak",
                        [
                            ToolCall(
                                id="b1",
                                name="bash",
                                arguments={"command": "cat ../trace.json"},
                            )
                        ],
                    ),
                    (
                        "Fix value",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "app.py", "content": "value = 4\n"},
                            )
                        ],
                    ),
                    ("VERDICT: FIXED", []),
                ]
            )
            harness = Harness(
                model=model,
                workspace_dir=repo,
                global_dir=global_dir,
                runs_dir=root / "branch_runs",
                preset="custom-ops",
                evaluator=_VerifierWordEvaluator(),
                verbose=False,
            )
            res = harness.run_from_checkpoint(
                cp,
                agent="auditor",
                leak_guard=True,
                override_subagent_model=True,
            )
            self.assertTrue(res.passed)
            self.assertEqual(res.total_steps, 3)
            self.assertEqual(res.subagent_steps, 3)
            self.assertIn("verifier 4", res.eval_result.feedback if res.eval_result else "")

    def test_unknown_subagent_raises_before_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            run_dir = root / "runs" / "orig"
            run_dir.mkdir(parents=True)
            (run_dir / "trace.json").write_text(
                json.dumps({"task": {"id": "t1", "instruction": "Do x"}}),
                encoding="utf-8",
            )
            cp = load_run_checkpoint(run_dir)
            model = MockModel([("Should not be called", [])])
            harness = Harness(
                model=model,
                workspace_dir=repo,
                global_dir=root / "global",
                runs_dir=root / "out",
                verbose=False,
            )
            with self.assertRaises(ValueError):
                harness.run_from_checkpoint(cp, agent="nonexistent-agent")
            self.assertEqual(model.step_idx, 0)

    def test_docker_harbor_checkpoint_replay_and_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = root / "harbor_tasks" / "termenv-preserve-ansi-resets"
            (task_dir / "tests").mkdir(parents=True)
            (task_dir / "instruction.md").write_text("Fix ansi resets", encoding="utf-8")
            (task_dir / "task.toml").write_text(
                """[metadata]
task_id = "termenv-preserve-ansi-resets"
base_commit_hash = "abc123"

[environment]
docker_image = "example/termenv:v1"

[agent]
network_mode = "none"
""",
                encoding="utf-8",
            )
            run_dir = root / "orig_run"
            snap = run_dir / WORKSPACE_SNAPSHOT_DIRNAME
            snap.mkdir(parents=True)
            (snap / "app.py").write_text("value = 2\n", encoding="utf-8")
            (run_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {
                            "id": "termenv-preserve-ansi-resets",
                            "instruction": "Fix ansi resets",
                        }
                    }
                ),
                encoding="utf-8",
            )
            cp = load_run_checkpoint(run_dir)
            task, evaluator = resolve_checkpoint_task_context(cp, harbor_task=task_dir)
            self.assertIsInstance(evaluator, HarborEvaluator)
            self.assertEqual(task.docker_image, "example/termenv:v1")
            self.assertEqual(task.docker_network, "none")

            created_envs: list = []

            class _FakeDockerEnv(Environment):
                container_name = "fake_harbor_ctr"

                def __init__(self, **kwargs):
                    super().__init__(
                        workspace_dir=kwargs["workspace_dir"],
                        logs_dir=kwargs["logs_dir"],
                    )
                    self.init_kwargs = kwargs
                    self._running = True
                    self.torn_down = False
                    self.commands: list[str] = []
                    # Simulate image /app contents synced into workspace_dir.
                    (self.workspace_dir / "app.py").write_text("value = 1\n", encoding="utf-8")
                    created_envs.append(self)

                @property
                def is_running(self) -> bool:
                    return self._running

                def get_git_head(self) -> str | None:
                    return "abc123"

                def get_git_patch(self, base_ref: str | None = None) -> str | None:
                    return "diff --git a/app.py b/app.py\n+value = 5\n"

                def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                    self.commands.append(command)
                    if "cat /logs/verifier/reward.json" in command:
                        return 0, json.dumps(
                            {
                                "reward": 1,
                                "f2p_passed": 2,
                                "f2p_total": 2,
                                "p2p_passed": 5,
                                "p2p_total": 5,
                            }
                        )
                    return 0, "ok"

                def teardown(self) -> None:
                    self.torn_down = True
                    self._running = False
                    super().teardown()

            assert isinstance(_FakeDockerEnv, type)
            model = MockModel(
                [
                    (
                        "Apply fix",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "/app/app.py", "content": "value = 5\n"},
                            )
                        ],
                    ),
                    ("Done", [ToolCall(id="f1", name="finish", arguments={"summary": "Fixed"})]),
                ]
            )
            with (
                patch("core.harness.DockerEnvironment", _FakeDockerEnv),
                patch("benchmarks.harbor.subprocess.run"),
            ):
                harness = Harness(
                    model=model,
                    global_dir=root / "global",
                    runs_dir=root / "branch_runs",
                    evaluator=evaluator,
                    verbose=False,
                    require_finish_tool=True,
                )
                result = harness.run_from_checkpoint(cp, task=task, agent="parent")

            self.assertTrue(result.passed)
            self.assertEqual(result.score, 1.0)
            self.assertEqual(len(created_envs), 1)
            fake_env = created_envs[0]
            self.assertIsInstance(fake_env, ContainerEnvironment)
            self.assertEqual(fake_env.init_kwargs["network"], "none")
            self.assertEqual(fake_env.init_kwargs["init_workdir"], "/app")
            self.assertTrue(fake_env.torn_down)
            self.assertTrue(any("bash /tests/test.sh" in c for c in fake_env.commands))


class TestSuiteReplayAndExperimentsLineage(unittest.TestCase):
    def test_suite_replay_upgrades_failed_task_and_logs_lineage_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_dir = root / "global"
            source_suite_dir = root / "source_suite"
            source_suite_dir.mkdir()

            # Build a failing Mini-SWE rate-limiter checkpoint run.
            t_fail_dir = source_suite_dir / "mini_swe_rate_limiter_run"
            t_fail_dir.mkdir()
            bad_limiter = (
                "import time\nclass TokenBucketLimiter:\n"
                "    def __init__(self, c, r): pass\n"
                "    def allow_request(self, t=1.0): return False\n"
            )
            (t_fail_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {
                            "id": "mini_swe_rate_limiter",
                            "instruction": "Fix src/limiter.py",
                        },
                        "eval_result": {"passed": False, "score": 0.0},
                        "finish_reason": "max_steps_exceeded",
                        "total_steps": 2,
                    }
                ),
                encoding="utf-8",
            )
            ws_snap = t_fail_dir / WORKSPACE_SNAPSHOT_DIRNAME
            (ws_snap / "src").mkdir(parents=True)
            (ws_snap / "src" / "limiter.py").write_text(bad_limiter, encoding="utf-8")

            t_pass_dir = source_suite_dir / "mini_swe_circular_serializer_run"
            t_pass_dir.mkdir()
            (t_pass_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {
                            "id": "mini_swe_circular_serializer",
                            "instruction": "Fix src/serializer.py",
                        },
                        "eval_result": {"passed": True, "score": 1.0},
                        "finish_reason": "completed",
                        "total_steps": 2,
                    }
                ),
                encoding="utf-8",
            )

            (source_suite_dir / "mini_swe_report.json").write_text(
                json.dumps(
                    {
                        "suite_name": "Mini-SWE",
                        "config": {"model": "weak-model", "provider": "openrouter"},
                        "tasks": [
                            {
                                "task_id": "mini_swe_rate_limiter",
                                "passed": False,
                                "score": 0.0,
                                "trace_path": str(t_fail_dir / "trace.json"),
                            },
                            {
                                "task_id": "mini_swe_circular_serializer",
                                "passed": True,
                                "score": 1.0,
                                "trace_path": str(t_pass_dir / "trace.json"),
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            suite = load_suite_checkpoints(source_suite_dir, only_failed=True)
            self.assertEqual([c.task_id for c in suite.checkpoints], ["mini_swe_rate_limiter"])

            fixed_limiter = (
                "import time\n\n"
                "class TokenBucketLimiter:\n"
                "    def __init__(self, capacity: float, refill_rate: float):\n"
                "        self.capacity = float(capacity)\n"
                "        self.refill_rate = float(refill_rate)\n"
                "        self.tokens = float(capacity)\n"
                "        self.last_refill = time.time()\n\n"
                "    def allow_request(self, tokens: float = 1.0) -> bool:\n"
                "        now = time.time()\n"
                "        elapsed = max(0.0, now - self.last_refill)\n"
                "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)\n"
                "        self.last_refill = now\n"
                "        if self.tokens >= tokens:\n"
                "            self.tokens -= tokens\n"
                "            return True\n"
                "        return False\n"
            )
            model = MockModel(
                [
                    (
                        "Fix fractional refill",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "src/limiter.py", "content": fixed_limiter},
                            )
                        ],
                    ),
                    ("Done", [ToolCall(id="f1", name="finish", arguments={"summary": "Fixed"})]),
                ]
            )
            tracker = CsvExperimentTracker(global_dir)
            out_dir = root / "replay_out"

            def _factory(evaluator):
                return Harness(
                    model=model,
                    global_dir=global_dir,
                    runs_dir=out_dir,
                    evaluator=evaluator,
                    verbose=False,
                    require_finish_tool=True,
                )

            report = run_checkpoint_suite(
                suite=suite,
                harness_factory=_factory,
                out_dir=out_dir,
                agent="worker",
                config={"model": "strong-model", "provider": "openai", "preset": "skilled-solo"},
                tracker=tracker,
                jobs=1,
                verbose=False,
            )
            self.assertEqual(report.passed_tasks, 1)
            self.assertEqual(report.total_tasks, 1)
            self.assertEqual(report.tasks[0].checkpoint_source, str(t_fail_dir))
            self.assertEqual(report.tasks[0].checkpoint_step, "end")
            self.assertEqual(report.tasks[0].replay_agent, "worker")
            self.assertFalse(report.tasks[0].checkpoint_source_passed)

            runs = load_experiment_runs(tracker.runs_csv_path)
            self.assertEqual(len(runs), 1)
            self.assertEqual(tuple(runs[0].keys()), RUN_COLUMNS)
            self.assertEqual(runs[0]["checkpoint_source"], str(source_suite_dir.resolve()))
            self.assertEqual(runs[0]["checkpoint_step"], "end")
            self.assertEqual(runs[0]["replay_agent"], "worker")
            self.assertEqual(runs[0]["passed_tasks"], "1")

            tasks = load_experiment_tasks(tracker.tasks_csv_path)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tuple(tasks[0].keys()), TASK_COLUMNS)
            self.assertEqual(tasks[0]["checkpoint_source"], str(t_fail_dir))
            self.assertEqual(tasks[0]["checkpoint_source_passed"], "false")

            md = format_experiments_markdown(runs, tasks)
            self.assertIn("| Checkpoint |", md)
            self.assertIn("`worker` @end from `source_suite`", md)

            # Backfill from a fresh global dir preserves checkpoint lineage too.
            backfill_global = root / "backfill_global"
            backfill_tracker = CsvExperimentTracker(backfill_global)
            imported = backfill_runs(out_dir, backfill_tracker)
            self.assertEqual(imported, 1)
            backfilled_runs = load_experiment_runs(backfill_tracker.runs_csv_path)
            self.assertEqual(backfilled_runs[0]["replay_agent"], "worker")
            self.assertEqual(
                backfilled_runs[0]["checkpoint_source"], str(source_suite_dir.resolve())
            )


class TestCheckpointReplayCli(unittest.TestCase):
    def test_cli_parses_generalized_checkpoint_flags_and_rejects_conflict(self):
        parser = main._build_arg_parser([])
        args = parser.parse_args(
            [
                "--from-run",
                "runs/base",
                "--from-step",
                "12",
                "--mid-run-workspace",
                "replay-edits",
                "--subagent",
                "worker",
                "--variant-model",
                "deepseek",
                "--variant-model",
                "openai/gpt-4o",
                "--only-failed",
                "--harbor-suite",
                "datasets/deep-swe/tasks",
                "--eval-cmd",
                "pytest -q",
                "--no-eval",
                "--replay-out",
                "runs/out",
                "Check edge cases",
            ]
        )
        self.assertEqual(args.from_run, "runs/base")
        self.assertEqual(args.from_step, 12)
        self.assertEqual(args.mid_run_workspace, "replay-edits")
        self.assertEqual(args.subagent, "worker")
        self.assertEqual(args.variant_model, ["deepseek", "openai/gpt-4o"])
        self.assertTrue(args.only_failed)
        self.assertEqual(args.harbor_suite, "datasets/deep-swe/tasks")
        self.assertEqual(args.eval_cmd, "pytest -q")
        self.assertFalse(args.checkpoint_eval)
        self.assertEqual(args.replay_out, "runs/out")
        self.assertEqual(args.instruction, "Check edge cases")

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                main.main(["--from-run", "runs/a", "--review-from-run", "runs/b"])
            self.assertEqual(cm.exception.code, 2)

    def test_core_leak_guard_stays_generic_until_benchmark_markers_supplied(self):
        from benchmarks.checkpoint_replay import BENCHMARK_LEAK_MARKERS

        ws = Path("/tmp/work/ws")
        self.assertTrue(bash_references_outside_workspace("cat ../trace.json", ws))
        self.assertFalse(bash_references_outside_workspace("ls reward.json", ws))
        self.assertTrue(
            bash_references_outside_workspace(
                "ls reward.json", ws, extra_markers=BENCHMARK_LEAK_MARKERS
            )
        )

    def test_end_to_end_cli_variant_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            global_dir = root / "global"
            global_dir.mkdir()
            run_dir = root / "runs" / "t1"
            run_dir.mkdir(parents=True)
            (run_dir / "trace.json").write_text(
                json.dumps({"task": {"id": "custom_t1", "instruction": "Set value to 2"}}),
                encoding="utf-8",
            )
            (run_dir / "patch.diff").write_text(PATCH_V1_TO_V2, encoding="utf-8")
            out_dir = root / "branches"

            stdout_buf = io.StringIO()
            with (
                patch(
                    "main._resolve_model",
                    side_effect=lambda *a, **kw: MockModel([("Checked value", [])]),
                ),
                contextlib.redirect_stdout(stdout_buf),
            ):
                main.main(
                    [
                        "--from-run",
                        str(run_dir),
                        "-d",
                        str(repo),
                        "--global-dir",
                        str(global_dir),
                        "--variant-model",
                        "m1",
                        "--variant-model",
                        "m2",
                        "--eval-cmd",
                        'python3 -c "import app; assert app.value == 2"',
                        "--replay-out",
                        str(out_dir),
                    ]
                )

            summary = json.loads((out_dir / "variants_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["variants"]), 2)
            self.assertEqual([v["passed_tasks"] for v in summary["variants"]], [1, 1])
            with (global_dir / "experiments.csv").open(encoding="utf-8", newline="") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[0]["replay_agent"], "parent")


class TestCheckpointReplayExecutionHelpers(unittest.TestCase):
    def test_parse_subagent_finish_reason(self):
        from core.checkpoint_replay import parse_subagent_finish_reason

        self.assertEqual(parse_subagent_finish_reason(0, "anything"), "completed")
        self.assertEqual(
            parse_subagent_finish_reason(1, "[Subagent:review-fix] (cost_limit in 4 steps)"),
            "cost_limit",
        )
        self.assertEqual(
            parse_subagent_finish_reason(1, "[Subagent:worker] (max_steps_exceeded in 10 steps)"),
            "max_steps_exceeded",
        )
        self.assertEqual(parse_subagent_finish_reason(1, "unstructured error"), "error")
        self.assertEqual(parse_subagent_finish_reason(2, ""), "error")

    def test_resolve_checkpoint_task_defaults_and_isolation(self):
        from core.checkpoint_replay import RunCheckpoint, resolve_checkpoint_task
        from core.types import Task

        cp = RunCheckpoint(
            task_id="cp_task",
            instruction="Original task instruction",
            patch_diff=None,
            run_dir=Path("/tmp/fake_run"),
        )
        default_task = resolve_checkpoint_task(cp, None, default_require_finish_tool=True)
        self.assertEqual(default_task.id, "cp_task")
        self.assertEqual(default_task.instruction, "Original task instruction")
        self.assertTrue(default_task.require_finish_tool)

        caller_files = {"a.py": "x = 1\n"}
        override = Task(id="custom_id", instruction="   ", initial_files=caller_files)
        resolved = resolve_checkpoint_task(cp, override, default_require_finish_tool=False)
        self.assertEqual(resolved.id, "custom_id")
        self.assertEqual(resolved.instruction, "Original task instruction")
        resolved.initial_files["b.py"] = "y = 2\n"
        self.assertEqual(caller_files, {"a.py": "x = 1\n"})

    def test_restore_parent_checkpoint_memory_and_step_calculation(self):
        from core.checkpoint_replay import (
            DEFAULT_CONTINUATION_PROMPT,
            RunCheckpoint,
            restore_parent_checkpoint_memory,
        )
        from core.memory import Memory

        cp = RunCheckpoint(
            task_id="t_mem",
            instruction="Solve",
            patch_diff=None,
            run_dir=Path("/tmp/fake_run"),
            from_step=3,
            total_steps=7,
            messages=(
                {"role": "system", "content": "old sys"},
                {"role": "user", "content": "Solve"},
                {"role": "assistant", "content": "Partial answer"},
            ),
        )
        mem = Memory(system_prompt="new sys", user_prompt="Solve")
        next_step = restore_parent_checkpoint_memory(mem, cp, followup_instruction=None)
        self.assertEqual(next_step, 4)
        self.assertEqual(mem.messages[0].content, "new sys")
        self.assertEqual(mem.messages[-1].role, "user")
        self.assertEqual(mem.messages[-1].content, DEFAULT_CONTINUATION_PROMPT)

        cp_end = RunCheckpoint(
            task_id="t_end",
            instruction="Solve",
            patch_diff=None,
            run_dir=Path("/tmp/fake_run"),
            from_step=None,
            total_steps=5,
            messages=cp.messages,
        )
        mem2 = Memory(system_prompt="sys2", user_prompt="Solve")
        next_step2 = restore_parent_checkpoint_memory(mem2, cp_end, followup_instruction="Try B")
        self.assertEqual(next_step2, 6)
        self.assertEqual(mem2.messages[-1].content, "Try B")

    def test_build_subagent_replay_task_and_tracer_metadata(self):
        from core.checkpoint_replay import (
            RunCheckpoint,
            build_checkpoint_tracer_metadata,
            build_subagent_replay_task,
        )

        self.assertEqual(build_subagent_replay_task("Base", None), "Base")
        self.assertEqual(build_subagent_replay_task("", "Only followup"), "Only followup")
        self.assertEqual(
            build_subagent_replay_task("Base", "Extra"),
            "Base\n\nFollow-up instruction:\nExtra",
        )

        cp = RunCheckpoint(
            task_id="t_meta",
            instruction="Base",
            patch_diff=None,
            run_dir=Path("/tmp/run_1"),
            from_step=2,
            workspace_reconstruction_mode="mid_run_replay_edits",
            source_passed=False,
            source_score=0.5,
            source_finish_reason="max_steps_exceeded",
        )
        meta = build_checkpoint_tracer_metadata(
            cp,
            agent_name="review-fix",
            workspace_source="mid_run_replay_edits",
            followup_instruction="   ",
        )
        self.assertEqual(meta["source_run_dir"], "/tmp/run_1")
        self.assertEqual(meta["task_id"], "t_meta")
        self.assertEqual(meta["from_step"], 2)
        self.assertEqual(meta["agent"], "review-fix")
        self.assertEqual(meta["workspace_source"], "mid_run_replay_edits")
        self.assertEqual(meta["source_passed"], False)
        self.assertEqual(meta["source_score"], 0.5)
        self.assertEqual(meta["source_finish_reason"], "max_steps_exceeded")
        self.assertIsNone(meta["followup_instruction"])


if __name__ == "__main__":
    unittest.main()
