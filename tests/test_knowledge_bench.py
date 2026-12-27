from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.experiments import CsvExperimentTracker
from benchmarks.knowledge_bench import (
    KNOWLEDGE_SCENARIOS,
    _init_scenario_repo,
    _prepare_s2_commit,
    _prepare_s3_drift_commit,
    get_knowledge_scenarios,
    run_knowledge_benchmark,
)
from benchmarks.mini_swe import PristineTestEvaluator
from core.environment import Environment
from core.harness import Harness
from core.model import MockModel
from core.types import ToolCall


def _apply_patch(repo: Path, patch: dict[str, str]) -> None:
    for rel, content in patch.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


class TestKnowledgeBenchmarkScenarios(unittest.TestCase):
    def test_scenario_filtering(self):
        self.assertEqual(
            [s.id for s in get_knowledge_scenarios()],
            [
                "sanity_retry_trap",
                "term_freeze_semantics",
                "term_soft_void_ledger",
                "term_quarantine_envelope",
            ],
        )
        self.assertEqual(
            [s.id for s in get_knowledge_scenarios("freeze")],
            ["term_freeze_semantics"],
        )
        self.assertEqual(
            [s.id for s in get_knowledge_scenarios("!sanity")],
            [
                "term_freeze_semantics",
                "term_soft_void_ledger",
                "term_quarantine_envelope",
            ],
        )

    def test_all_scenarios_held_out_fail_baseline_pass_reference_and_block_cheating(self):
        for scenario in KNOWLEDGE_SCENARIOS:
            with self.subTest(scenario=scenario.id):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    repo = tmp_path / scenario.id
                    kb_dir = repo / ".microharness" / "knowledge"
                    c1 = _init_scenario_repo(repo, scenario)
                    env = Environment(workspace_dir=repo, logs_dir=tmp_path / "logs")

                    # S1 held-out test not present before evaluate()
                    for rel in scenario.s1_test_files:
                        self.assertFalse((repo / rel).exists())
                    s1_eval = PristineTestEvaluator(scenario.s1_eval_cmd, scenario.s1_test_files)
                    self.assertFalse(s1_eval.evaluate(env, []).passed)
                    for rel in scenario.s1_test_files:
                        (repo / rel).write_text("import unittest\n", encoding="utf-8")
                    self.assertFalse(s1_eval.evaluate(env, []).passed)
                    _apply_patch(repo, scenario.s1_reference_patch)
                    s1_ok = s1_eval.evaluate(env, [])
                    self.assertTrue(s1_ok.passed, msg=s1_ok.feedback)
                    self.assertEqual(s1_ok.score, 1.0)

                    # S2 clean reset: held-out test absent, baseline fails, reference passes
                    c2 = _prepare_s2_commit(repo, c1, scenario, kb_dir)
                    for rel in scenario.s2_test_files:
                        self.assertFalse((repo / rel).exists())
                    s2_eval = PristineTestEvaluator(scenario.s2_eval_cmd, scenario.s2_test_files)
                    self.assertFalse(s2_eval.evaluate(env, []).passed)
                    for rel in scenario.s2_test_files:
                        (repo / rel).write_text("import unittest\n", encoding="utf-8")
                    self.assertFalse(s2_eval.evaluate(env, []).passed)
                    _apply_patch(repo, scenario.s2_reference_patch)
                    s2_ok = s2_eval.evaluate(env, [])
                    self.assertTrue(s2_ok.passed, msg=s2_ok.feedback)
                    self.assertEqual(s2_ok.score, 1.0)

                    # S3 drift removes legacy anchor, held-out test absent, baseline fails, ref passes
                    _prepare_s3_drift_commit(repo, c2, c1, scenario, kb_dir, arm="knowledge")
                    for removed in scenario.s3_drift_remove:
                        self.assertFalse((repo / removed).exists())
                    for rel in scenario.s3_test_files:
                        self.assertFalse((repo / rel).exists())
                    git_status = subprocess.run(
                        ["git", "status", "--porcelain"],
                        cwd=str(repo),
                        stdout=subprocess.PIPE,
                        text=True,
                        check=True,
                    ).stdout.strip()
                    self.assertEqual(git_status, "")
                    s3_eval = PristineTestEvaluator(scenario.s3_eval_cmd, scenario.s3_test_files)
                    self.assertFalse(s3_eval.evaluate(env, []).passed)
                    for rel in scenario.s3_test_files:
                        (repo / rel).write_text("import unittest\n", encoding="utf-8")
                    self.assertFalse(s3_eval.evaluate(env, []).passed)
                    _apply_patch(repo, scenario.s3_reference_patch)
                    s3_ok = s3_eval.evaluate(env, [])
                    self.assertTrue(s3_ok.passed, msg=s3_ok.feedback)
                    self.assertEqual(s3_ok.score, 1.0)

    def test_run_knowledge_benchmark_arms_reanchor_and_drift_archival(self):
        scenario = get_knowledge_scenarios("freeze")[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            global_dir = tmp_path / "global"
            global_dir.mkdir()
            tracker = CsvExperimentTracker(global_dir)

            # Arm: stale_seed verifies pre-drift note is auto-archived on S3 startup
            seen_prompts: list[str] = []
            call_idx = {"n": 0}

            def _stale_factory(evaluator, workspace_dir: Path, plugin_opts: dict) -> Harness:
                idx = call_idx["n"]
                call_idx["n"] += 1

                class _CaptureModel(MockModel):
                    def generate(self, messages, tools):
                        seen_prompts.append(messages[0].content)
                        return super().generate(messages, tools)

                return Harness(
                    model=_CaptureModel([("done", [])]),
                    workspace_dir=workspace_dir,
                    global_dir=global_dir,
                    runs_dir=tmp_path / f"runs_stale_{idx}",
                    evaluator=evaluator,
                    sandbox=False,
                    plugin_options=plugin_opts,
                    verbose=False,
                )

            stale_out = tmp_path / "out_stale"
            report_stale = run_knowledge_benchmark(
                scenarios=[scenario],
                harness_factory=_stale_factory,
                output_dir=stale_out,
                arm="stale_seed",
                verbose=False,
                tracker=tracker,
            )
            self.assertEqual(report_stale.suite_name, "Knowledge-Transfer")
            self.assertEqual(report_stale.total_tasks, 3)
            self.assertEqual(report_stale.passed_tasks, 0)
            parsed = json.loads((stale_out / "knowledge_transfer_report.json").read_text())
            self.assertEqual(parsed["config"]["knowledge_arm"], "stale_seed")
            self.assertNotIn("old-clock-note", seen_prompts[2])
            ws_stale = stale_out / "knowledge_workspaces" / "term_freeze_semantics_stale_seed_a1"
            self.assertTrue(
                (
                    ws_stale / ".microharness" / "knowledge" / "_archive" / "old-clock-note.md"
                ).is_file()
            )
            self.assertEqual(
                parsed["config"]["knowledge_topics"]["term_freeze_semantics_a1"][
                    "s3_archived_topics"
                ],
                1,
            )

            # Arm: knowledge saves in S1 (after local commit), reads via read_file in S2, auto-archives in S3
            k_prompts: list[str] = []
            k_idx = {"n": 0}

            def _knowledge_factory(evaluator, workspace_dir: Path, plugin_opts: dict) -> Harness:
                idx = k_idx["n"]
                k_idx["n"] += 1
                if idx == 0:
                    responses = [
                        (
                            "committing locally",
                            [
                                ToolCall(
                                    id="gc1",
                                    name="bash",
                                    arguments={
                                        "command": (
                                            "git config user.email test@example.com && "
                                            "git config user.name Test && "
                                            "echo '# note' >> src/old_clock.py && "
                                            "git add src/old_clock.py && git commit -m 's1 local commit'"
                                        )
                                    },
                                )
                            ],
                        ),
                        (
                            "saving",
                            [
                                ToolCall(
                                    id="sv1",
                                    name="knowledge",
                                    arguments={
                                        "action": "save",
                                        "topic": "freeze-rule",
                                        "title": "Freeze semantics",
                                        "summary": "status='LOCKED', frozen_at=tenant_clock(), append audit_log",
                                        "content": "Set status='LOCKED' and use src/old_clock.py.",
                                        "paths": ["src/old_clock.py"],
                                        "tags": ["domain"],
                                    },
                                )
                            ],
                        ),
                        ("done", []),
                    ]
                elif idx == 1:
                    responses = [
                        (
                            "reading",
                            [
                                ToolCall(
                                    id="rd1",
                                    name="read_file",
                                    arguments={"path": ".microharness/knowledge/freeze-rule.md"},
                                )
                            ],
                        ),
                        ("done", []),
                    ]
                else:
                    responses = [("done", [])]

                class _CaptureModel(MockModel):
                    def generate(self, messages, tools):
                        k_prompts.append(messages[0].content)
                        return super().generate(messages, tools)

                return Harness(
                    model=_CaptureModel(responses),
                    workspace_dir=workspace_dir,
                    global_dir=global_dir,
                    runs_dir=tmp_path / f"runs_k_{idx}",
                    evaluator=evaluator,
                    sandbox=False,
                    plugin_options=plugin_opts,
                    verbose=False,
                )

            k_out = tmp_path / "out_knowledge"
            report_k = run_knowledge_benchmark(
                scenarios=[scenario],
                harness_factory=_knowledge_factory,
                output_dir=k_out,
                arm="knowledge",
                repeat=2,
                verbose=False,
            )
            self.assertEqual(report_k.total_tasks, 6)
            self.assertEqual(report_k.pass_at_k, 0.0)
            self.assertEqual(report_k.pass_pow_k, 0.0)
            self.assertIn("freeze-rule: status='LOCKED'", k_prompts[3])
            self.assertNotIn("(needs-recheck)", k_prompts[3])
            self.assertNotIn("freeze-rule", k_prompts[5])
            k_parsed = json.loads((k_out / "knowledge_transfer_report.json").read_text())
            self.assertEqual(
                k_parsed["config"]["knowledge_phases"]["s1_discover"]["knowledge_tool_calls"][
                    "knowledge_save"
                ],
                1,
            )
            self.assertEqual(
                k_parsed["config"]["knowledge_phases"]["s2_transfer"]["knowledge_tool_calls"][
                    "knowledge_read"
                ],
                1,
            )
            self.assertEqual(
                k_parsed["config"]["knowledge_topics"]["term_freeze_semantics_a1"][
                    "s1_active_topics"
                ],
                1,
            )
            self.assertEqual(
                k_parsed["config"]["knowledge_topics"]["term_freeze_semantics_a1"][
                    "s2_active_topics"
                ],
                1,
            )
            self.assertEqual(
                k_parsed["config"]["knowledge_topics"]["term_freeze_semantics_a1"][
                    "s3_archived_topics"
                ],
                1,
            )

            # Arm: control disables knowledge tool completely
            ctrl_tools: list[set[str]] = []
            c_idx = {"n": 0}

            def _control_factory(evaluator, workspace_dir: Path, plugin_opts: dict) -> Harness:
                idx = c_idx["n"]
                c_idx["n"] += 1

                class _CaptureModel(MockModel):
                    def generate(self, messages, tools):
                        ctrl_tools.append({t["function"]["name"] for t in tools})
                        return super().generate(messages, tools)

                return Harness(
                    model=_CaptureModel([("done", [])]),
                    workspace_dir=workspace_dir,
                    global_dir=global_dir,
                    runs_dir=tmp_path / f"runs_ctrl_{idx}",
                    evaluator=evaluator,
                    sandbox=False,
                    plugin_options=plugin_opts,
                    verbose=False,
                )

            run_knowledge_benchmark(
                scenarios=[scenario],
                harness_factory=_control_factory,
                output_dir=tmp_path / "out_control",
                arm="control",
                verbose=False,
            )
            for tool_names in ctrl_tools:
                self.assertNotIn("knowledge", tool_names)

            self.assertTrue((global_dir / "experiments.csv").is_file())
            self.assertTrue((global_dir / "experiments_tasks.csv").is_file())

    def test_docker_mode_scenario_commands_and_session_isolation(self):
        host_scenarios = get_knowledge_scenarios("sanity", docker=False)
        docker_scenarios = get_knowledge_scenarios("sanity", docker=True)
        quoted_py = shlex.quote(sys.executable)
        self.assertTrue(host_scenarios[0].s1_eval_cmd.startswith(f"{quoted_py} -m unittest "))
        self.assertTrue(docker_scenarios[0].s1_eval_cmd.startswith("python3 -m unittest "))
        self.assertTrue(docker_scenarios[0].s2_eval_cmd.startswith("python3 -m unittest "))
        self.assertTrue(docker_scenarios[0].s3_eval_cmd.startswith("python3 -m unittest "))

        scenario = docker_scenarios[0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            global_dir = tmp_path / "global"
            global_dir.mkdir()
            out_dir = tmp_path / "out_docker"
            repo_dir = out_dir / "knowledge_workspaces" / "sanity_retry_trap_knowledge_a1"
            seen_tasks = []
            seen_dirs: list[Path] = []
            s2_saw_saved: list[bool] = []
            s3_saw_deleted: list[bool] = []
            idx = {"n": 0}

            class _FakeDockerHarness:
                def __init__(self, evaluator, session_dir: Path, step_idx: int) -> None:
                    self._evaluator = evaluator
                    self._session_dir = session_dir
                    self._step_idx = step_idx

                def run(self, task):
                    seen_tasks.append(task)
                    seen_dirs.append(self._session_dir)
                    kb_file = self._session_dir / ".microharness" / "knowledge" / "s1-rule.md"
                    if self._step_idx == 0:
                        kb_file.parent.mkdir(parents=True, exist_ok=True)
                        kb_file.write_text(
                            "---\ntitle: Rule\nsummary: rule\ntags: []\npaths: []\nupdated_at: 2026-12-27\n---\nbody\n",
                            encoding="utf-8",
                        )
                    elif self._step_idx == 1:
                        s2_saw_saved.append(kb_file.is_file())
                        kb_file.unlink()
                    elif self._step_idx == 2:
                        s3_saw_deleted.append(not kb_file.exists())

                    env = Environment(
                        workspace_dir=self._session_dir,
                        logs_dir=tmp_path / f"logs_{self._step_idx}",
                    )
                    eval_result = self._evaluator.evaluate(env, [])
                    # Simulate DockerEnvironment teardown deleting session_dir after evaluate()
                    shutil.rmtree(self._session_dir)
                    from types import SimpleNamespace

                    return SimpleNamespace(
                        passed=eval_result.passed,
                        score=eval_result.score,
                        total_steps=1,
                        duration_s=0.1,
                        finish_reason="completed",
                        trace_path=str(tmp_path / "missing_trace.json"),
                        workspace_path=str(self._session_dir),
                        patch_path=None,
                        eval_result=eval_result,
                        prompt_tokens=0,
                        completion_tokens=0,
                        cached_tokens=0,
                        cache_hit_rate_pct=0.0,
                        rate_limit_wait_s=0.0,
                        total_cost_usd=None,
                    )

            def _fake_factory(evaluator, session_dir: Path, plugin_opts: dict):
                step_idx = idx["n"]
                idx["n"] += 1
                self.assertNotEqual(session_dir, repo_dir)
                return _FakeDockerHarness(evaluator, session_dir, step_idx)

            run_knowledge_benchmark(
                scenarios=[scenario],
                harness_factory=_fake_factory,  # type: ignore[arg-type]
                output_dir=out_dir,
                arm="knowledge",
                docker=True,
                docker_image="python:3.11",
                docker_network="none",
                verbose=False,
            )

            self.assertEqual(len(seen_tasks), 3)
            self.assertEqual(len(set(seen_dirs)), 3)
            for task in seen_tasks:
                self.assertEqual(task.docker_image, "python:3.11")
                self.assertEqual(task.docker_network, "none")
            self.assertEqual(s2_saw_saved, [True])
            self.assertEqual(s3_saw_deleted, [True])
            for session_dir in seen_dirs:
                self.assertFalse(session_dir.exists())
            # Held-out test files never leak back into persistent repo_dir
            for rel in (*scenario.s1_test_files, *scenario.s2_test_files, *scenario.s3_test_files):
                self.assertFalse((repo_dir / rel).exists())
            self.assertFalse((repo_dir / ".microharness" / "knowledge" / "s1-rule.md").exists())
            report_json = json.loads((out_dir / "knowledge_transfer_report.json").read_text())
            self.assertTrue(report_json["config"]["docker"])
            self.assertEqual(report_json["config"]["docker_image"], "python:3.11")
            self.assertEqual(report_json["config"]["docker_network"], "none")


if __name__ == "__main__":
    unittest.main()
