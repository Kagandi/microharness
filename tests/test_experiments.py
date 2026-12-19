import csv
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock

import main
from benchmarks.experiments import (
    BENCHMARK_RESULTS_END,
    BENCHMARK_RESULTS_START,
    DEFAULT_RUNS_CSV,
    DEFAULT_TASKS_CSV,
    RUN_COLUMNS,
    TASK_COLUMNS,
    CsvExperimentTracker,
    ExperimentTracker,
    _short_x_label,
    backfill_runs,
    collect_agent_metadata,
    collect_subagents_summary,
    derive_run_id,
    format_experiments_markdown,
    format_experiments_svg,
    load_experiment_runs,
    load_experiment_tasks,
    merge_experiment_cohort,
    resolve_export_data,
    select_experiment_runs,
    update_markdown_results_block,
)
from benchmarks.mini_swe import create_rate_limiter_task
from benchmarks.runner import BenchmarkReport, TaskReport, run_benchmark_suite
from core import __version__
from core.defaults import load_defaults
from core.types import RunResult


class TestExperimentTracking(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp())

    def test_defaults_and_protocol(self):
        defaults = load_defaults()
        self.assertEqual(defaults["experiments_runs_csv"], DEFAULT_RUNS_CSV)
        self.assertEqual(defaults["experiments_tasks_csv"], DEFAULT_TASKS_CSV)
        tracker = CsvExperimentTracker(self.tmp_dir)
        self.assertIsInstance(tracker, ExperimentTracker)

    def test_collect_agent_metadata_outside_git_repo(self):
        non_git = self.tmp_dir / "not_a_repo"
        non_git.mkdir()
        meta = collect_agent_metadata(non_git)
        self.assertEqual(meta["harness_version"], __version__)
        self.assertEqual(meta["git_commit"], "")
        self.assertIsNone(meta["git_dirty"])

    def test_collect_subagents_summary_includes_project_overrides(self):
        global_dir = self.tmp_dir / "global"
        project_dir = self.tmp_dir / "project"
        (project_dir / ".microharness" / "agents").mkdir(parents=True)
        (project_dir / ".microharness" / "agents" / "reviewer.md").write_text(
            "---\n"
            "name: reviewer\n"
            "description: Custom reviewer\n"
            "model: deepseek-flash\n"
            "effort: high\n"
            "max_steps: 60\n"
            "tools: read_file, grep\n"
            "read_only: true\n"
            "---\nReview strictly.\n",
            encoding="utf-8",
        )
        summary = collect_subagents_summary(global_dir=global_dir, target_dir=project_dir)
        self.assertEqual(
            summary["reviewer"],
            {
                "scope": "project",
                "read_only": True,
                "model": "deepseek-flash",
                "effort": "high",
                "max_steps": 60,
                "tools": ["read_file", "grep"],
            },
        )
        self.assertEqual(summary["explore"]["scope"], "builtin")
        self.assertTrue(summary["explore"]["read_only"])

    def test_collect_subagents_summary_and_metadata_for_preset(self):
        global_dir = self.tmp_dir / "global"
        project_dir = self.tmp_dir / "project"
        preset_dir = global_dir / "presets" / "paper-researcher"
        (preset_dir / "subagents").mkdir(parents=True)
        (preset_dir / "agent.md").write_text(
            "---\nname: Paper Researcher\nisolated: true\n---\nResearch papers.\n",
            encoding="utf-8",
        )
        (preset_dir / "subagents" / "summarizer.md").write_text(
            "---\ndescription: Summarizes papers\ntools: [read_file]\nread_only: true\n---\nSummarize.\n",
            encoding="utf-8",
        )
        (project_dir / ".microharness" / "agents").mkdir(parents=True)
        (project_dir / ".microharness" / "agents" / "proj-helper.md").write_text(
            "---\ndescription: Project helper\n---\nHelp.\n",
            encoding="utf-8",
        )

        summary = collect_subagents_summary(
            global_dir=global_dir,
            target_dir=project_dir,
            preset="paper-researcher",
        )
        self.assertEqual(
            summary,
            {
                "summarizer": {
                    "scope": "preset",
                    "read_only": True,
                    "tools": ["read_file"],
                }
            },
        )

        from core.model import MockModel
        from core.presets import resolve_preset

        preset = resolve_preset("paper-researcher", workspace=project_dir, global_dir=global_dir)
        ctx = main.CliContext(
            model=MockModel(script=[]),
            global_dir=global_dir,
            runs_dir=self.tmp_dir / "runs",
            target_dir=project_dir,
            preset=preset,
        )
        meta = main._benchmark_metadata(ctx)
        self.assertEqual(meta["preset"], "paper-researcher")
        self.assertEqual(meta["subagents"], summary)

    def test_record_run_writes_and_upserts_csv_without_duplicates(self):
        tracker = CsvExperimentTracker(self.tmp_dir / "global")
        run_dir = self.tmp_dir / "runs" / "exp-alpha"

        report_step1 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=1,
            pass_rate=50.0,
            mean_score=0.5,
            total_duration_s=12.5,
            total_prompt_tokens=1000,
            total_completion_tokens=100,
            total_cached_tokens=800,
            cache_hit_rate_pct=80.0,
            total_rate_limit_wait_s=1.5,
            config={
                "timestamp_utc": "2026-11-26T10:00:00Z",
                "harness_version": "0.1.22",
                "git_commit": "abc1234",
                "git_dirty": False,
                "provider": "vercel",
                "model": "tencent/hy4-flash",
                "reasoning_effort": "high",
                "max_steps": 500,
                "max_context_tokens": 262144,
                "trigger_ratio": 0.8,
                "bash_timeout": 300.0,
                "docker": True,
                "task_filter": "koota,bandit",
                "preset": "developer-1",
                "subagents": {"reviewer": {"model": "deepseek-flash"}},
            },
            tasks=[
                TaskReport(
                    task_id="koota",
                    passed=True,
                    score=1.0,
                    total_steps=40,
                    duration_s=12.5,
                    finish_reason="completed",
                    trace_path="/tmp/koota/trace.json",
                    workspace_path="/tmp/koota/ws",
                    patch_path="/tmp/koota/patch.diff",
                    prompt_tokens=1000,
                    completion_tokens=100,
                    cached_tokens=800,
                    cache_hit_rate_pct=80.0,
                    rate_limit_wait_s=1.5,
                )
            ],
        )
        runs_csv, tasks_csv = tracker.record_run(report_step1, output_dir=run_dir)

        # Resume / second task completes in the same run_dir
        report_step2 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=2,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=30.0,
            total_prompt_tokens=2500,
            total_completion_tokens=250,
            total_cached_tokens=2000,
            cache_hit_rate_pct=80.0,
            total_rate_limit_wait_s=1.5,
            config=dict(report_step1.config),
            tasks=[
                report_step1.tasks[0],
                TaskReport(
                    task_id="bandit",
                    passed=True,
                    score=1.0,
                    total_steps=50,
                    duration_s=17.5,
                    finish_reason="completed",
                    trace_path="/tmp/bandit/trace.json",
                    workspace_path="/tmp/bandit/ws",
                    patch_path=None,
                    prompt_tokens=1500,
                    completion_tokens=150,
                    cached_tokens=1200,
                    cache_hit_rate_pct=80.0,
                    rate_limit_wait_s=0.0,
                ),
            ],
        )
        tracker.record_run(report_step2, output_dir=run_dir)

        with runs_csv.open("r", encoding="utf-8", newline="") as handle:
            run_rows = list(csv.DictReader(handle))
            self.assertEqual(tuple(run_rows[0].keys()), RUN_COLUMNS)
        self.assertEqual(len(run_rows), 1)
        expected_run_id, expected_run_name = derive_run_id("DeepSWE-mini", output_dir=run_dir)
        self.assertEqual(run_rows[0]["run_id"], expected_run_id)
        self.assertEqual(run_rows[0]["run_name"], expected_run_name)
        self.assertEqual(run_rows[0]["timestamp_utc"], "2026-11-26T10:00:00Z")
        self.assertEqual(run_rows[0]["harness_version"], "0.1.22")
        self.assertEqual(run_rows[0]["git_commit"], "abc1234")
        self.assertEqual(run_rows[0]["git_dirty"], "false")
        self.assertEqual(run_rows[0]["docker"], "true")
        self.assertEqual(run_rows[0]["passed_tasks"], "2")
        self.assertEqual(run_rows[0]["total_steps"], "90")
        self.assertEqual(run_rows[0]["mean_score"], "1.0000")
        self.assertEqual(run_rows[0]["preset"], "developer-1")
        self.assertEqual(run_rows[0]["subagents"], '{"reviewer":{"model":"deepseek-flash"}}')

        with tasks_csv.open("r", encoding="utf-8", newline="") as handle:
            task_rows = list(csv.DictReader(handle))
            self.assertEqual(tuple(task_rows[0].keys()), TASK_COLUMNS)
        self.assertEqual(len(task_rows), 2)
        self.assertEqual([r["task_id"] for r in task_rows], ["koota", "bandit"])
        self.assertEqual(task_rows[1]["patch_path"], "")

    def test_distinct_directories_with_same_leaf_name_do_not_collide(self):
        tracker = CsvExperimentTracker(self.tmp_dir / "global")
        dir_a = self.tmp_dir / "a" / "runs"
        dir_b = self.tmp_dir / "b" / "runs"

        report = BenchmarkReport(
            suite_name="Mini-SWE",
            total_tasks=1,
            passed_tasks=1,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=1.0,
            tasks=[],
            config={"model": "m1"},
        )
        tracker.record_run(report, output_dir=dir_a)
        tracker.record_run(report, output_dir=dir_b)

        rows = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(len(rows), 2)
        self.assertNotEqual(rows[0]["run_id"], rows[1]["run_id"])

    def test_run_benchmark_suite_records_to_tracker(self):
        task1, eval1 = create_rate_limiter_task()
        mock_harness = MagicMock()
        mock_harness.run.return_value = RunResult(
            task_id=task1.id,
            passed=True,
            score=1.0,
            total_steps=4,
            duration_s=3.2,
            finish_reason="completed",
            trace_path="trace.json",
            workspace_path="ws",
            prompt_tokens=900,
            completion_tokens=80,
            cached_tokens=600,
            cache_hit_rate_pct=66.7,
        )
        tracker = CsvExperimentTracker(self.tmp_dir / "global")
        run_out = self.tmp_dir / "runs" / "smoke"

        run_benchmark_suite(
            harness_factory=lambda _ev: mock_harness,
            tasks=[(task1, eval1)],
            suite_name="Mini-SWE",
            output_dir=run_out,
            verbose=False,
            config={"model": "test-model", "provider": "mock", "harness_version": "0.1.22"},
            tracker=tracker,
        )

        rows = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_name"], "smoke")
        self.assertEqual(rows[0]["passed_tasks"], "1")
        self.assertEqual(rows[0]["total_steps"], "4")
        self.assertEqual(rows[0]["model"], "test-model")

    def test_backfill_runs_imports_valid_reports_and_skips_corrupt_files(self):
        runs_dir = self.tmp_dir / "runs"
        exp1 = runs_dir / "legacy-exp"
        trace_dir = exp1 / "task_a_20261124"
        trace_dir.mkdir(parents=True)
        trace_file = trace_dir / "trace.json"
        trace_file.write_text(
            json.dumps({"started_at": "2026-11-24T12:00:00Z"}),
            encoding="utf-8",
        )
        (exp1 / "deepswe_mini_report.json").write_text(
            json.dumps(
                {
                    "suite_name": "DeepSWE-mini",
                    "total_tasks": 1,
                    "passed_tasks": 1,
                    "pass_rate": 100.0,
                    "mean_score": 1.0,
                    "total_duration_s": 50.0,
                    "total_prompt_tokens": 2000,
                    "total_completion_tokens": 150,
                    "total_cached_tokens": 1800,
                    "cache_hit_rate_pct": 90.0,
                    "total_rate_limit_wait_s": 0.0,
                    "config": {"model": "tencent/hy4-flash", "provider": "vercel"},
                    "tasks": [
                        {
                            "task_id": "task_a",
                            "passed": True,
                            "score": 1.0,
                            "total_steps": 12,
                            "duration_s": 50.0,
                            "finish_reason": "completed",
                            "trace_path": str(trace_file),
                            "workspace_path": str(trace_dir / "workspace"),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Standalone Sept-style benchmark trace (no *_report.json) must also be backfilled
        old_run = runs_dir / "bandit-structured-nosec-directives_20260926_235402_eab89a"
        old_run.mkdir(parents=True)
        (old_run / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "bandit-structured-nosec-directives", "max_steps": 15},
                    "finish_reason": "completed",
                    "total_steps": 124,
                    "eval_result": {
                        "passed": True,
                        "score": 1.0,
                        "feedback": "Harbor/DeepSWE Verification PASSED ✅",
                    },
                    "telemetry": {
                        "total_prompt_tokens": 9300768,
                        "total_completion_tokens": 63840,
                        "total_cached_tokens": 9213952,
                        "cache_hit_rate_pct": 99.1,
                    },
                    "steps": [{"duration_s": 12.5}, {"duration_s": 7.5}],
                }
            ),
            encoding="utf-8",
        )

        # Interactive sessions must be ignored by backfill
        interactive_dir = runs_dir / "interactive_session_20260926_120000_abcd12"
        interactive_dir.mkdir(parents=True)
        (interactive_dir / "trace.json").write_text(
            json.dumps({"task": {"id": "interactive_session"}, "steps": []}),
            encoding="utf-8",
        )

        # Negative cases: corrupt JSON and unrelated JSON must be ignored gracefully.
        bad_dir = runs_dir / "corrupt-exp"
        bad_dir.mkdir(parents=True)
        (bad_dir / "deepswe_mini_report.json").write_text("{not json", encoding="utf-8")
        (bad_dir / "other_report.json").write_text(
            json.dumps({"not": "a report"}), encoding="utf-8"
        )

        tracker = CsvExperimentTracker(self.tmp_dir / "global")
        imported = backfill_runs(runs_dir, tracker)
        self.assertEqual(imported, 2)

        rows = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(len(rows), 2)
        by_name = {r["run_name"]: r for r in rows}
        self.assertEqual(by_name["legacy-exp"]["timestamp_utc"], "2026-11-24T12:00:00Z")
        # Historical runs without saved version metadata must stay blank rather than fake current version.
        self.assertEqual(by_name["legacy-exp"]["harness_version"], "")
        self.assertEqual(by_name["legacy-exp"]["git_commit"], "")
        old_row = by_name["bandit-structured-nosec-directives_20260926_235402_eab89a"]
        self.assertEqual(old_row["suite_name"], "DeepSWE-mini")
        self.assertEqual(old_row["total_steps"], "124")
        self.assertEqual(old_row["duration_s"], "20.00")
        self.assertEqual(old_row["report_path"], "")

    def test_experiments_cli_backfill_and_list(self):
        global_dir = self.tmp_dir / "global"
        runs_dir = self.tmp_dir / "runs"
        exp_dir = runs_dir / "cli-exp"
        exp_dir.mkdir(parents=True)
        (exp_dir / "mini_swe_report.json").write_text(
            json.dumps(
                {
                    "suite_name": "Mini-SWE",
                    "total_tasks": 1,
                    "passed_tasks": 0,
                    "pass_rate": 0.0,
                    "mean_score": 0.5,
                    "total_duration_s": 9.0,
                    "config": {
                        "timestamp_utc": "2026-11-26T15:00:00Z",
                        "harness_version": "0.1.22",
                        "model": "deepseek-flash",
                    },
                    "tasks": [
                        {
                            "task_id": "t1",
                            "passed": False,
                            "score": 0.5,
                            "total_steps": 7,
                            "duration_s": 9.0,
                            "finish_reason": "completed",
                            "trace_path": "",
                            "workspace_path": "",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            main.main(
                [
                    "experiments",
                    "backfill",
                    "--global-dir",
                    str(global_dir),
                    "--runs-dir",
                    str(runs_dir),
                ]
            )
            main.main(["experiments", "list", "--global-dir", str(global_dir), "--limit", "5"])

        out = buf.getvalue()
        self.assertIn("Imported 1 benchmark run(s)", out)
        self.assertIn("cli-exp", out)
        self.assertIn("deepseek-flash", out)
        self.assertIn("0/1", out)

    def test_export_experiments_markdown_and_cli_write(self):
        global_dir = self.tmp_dir / "global"
        tracker = CsvExperimentTracker(global_dir)
        tracker.auto_collect_agent_metadata = False

        report_a = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=1,
            pass_rate=50.0,
            mean_score=0.75,
            total_duration_s=120.5,
            total_prompt_tokens=1000,
            total_completion_tokens=100,
            total_cached_tokens=900,
            cache_hit_rate_pct=90.0,
            config={
                "timestamp_utc": "2026-11-27T10:00:00Z",
                "harness_version": "0.1.23",
                "model": "tencent/hy4-flash",
                "reasoning_effort": "high",
                "preset": "hy4-solo",
            },
            tasks=[
                TaskReport(
                    task_id="task-a",
                    passed=True,
                    score=1.0,
                    total_steps=20,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="/secret/local/trace-a.json",
                    workspace_path="/secret/local/ws-a",
                    patch_path="/secret/local/patch-a.diff",
                ),
                TaskReport(
                    task_id="task-b",
                    passed=False,
                    score=0.5,
                    total_steps=40,
                    duration_s=70.5,
                    finish_reason="max_steps",
                    trace_path="/secret/local/trace-b.json",
                    workspace_path="/secret/local/ws-b",
                ),
            ],
        )
        report_b = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=2,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=95.0,
            total_prompt_tokens=800,
            total_completion_tokens=80,
            total_cached_tokens=780,
            cache_hit_rate_pct=97.5,
            config={
                "timestamp_utc": "2026-11-28T10:00:00Z",
                "harness_version": "0.1.23",
                "model": "tencent/hy4-flash",
                "reasoning_effort": "high",
                "preset": "hy4-skilled",
            },
            tasks=[
                TaskReport(
                    task_id="task-a",
                    passed=True,
                    score=1.0,
                    total_steps=15,
                    duration_s=45.0,
                    finish_reason="completed",
                    trace_path="/secret/local/trace-a2.json",
                    workspace_path="/secret/local/ws-a2",
                ),
                TaskReport(
                    task_id="task-b",
                    passed=True,
                    score=1.0,
                    total_steps=25,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="/secret/local/trace-b2.json",
                    workspace_path="/secret/local/ws-b2",
                ),
            ],
        )
        report_small = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=1,
            passed_tasks=1,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=10.0,
            config={"timestamp_utc": "2026-11-29T10:00:00Z", "model": "m-small"},
            tasks=[],
        )

        tracker.record_run(report_a, output_dir=self.tmp_dir / "runs" / "solo-run")
        tracker.record_run(report_b, output_dir=self.tmp_dir / "runs" / "skilled-run")
        tracker.record_run(report_small, output_dir=self.tmp_dir / "runs" / "smoke-run")

        selected = select_experiment_runs(
            tracker.runs_csv_path,
            suite="DeepSWE-mini",
            run_names=["solo-run", "skilled-run"],
            min_tasks=2,
        )
        self.assertEqual([r["run_name"] for r in selected], ["solo-run", "skilled-run"])

        tasks = load_experiment_tasks(
            tracker.tasks_csv_path,
            run_ids=[r["run_id"] for r in selected],
        )
        rendered = format_experiments_markdown(selected, tasks)
        expected = "\n".join(
            [
                "| Run | Version | Model | Preset | Pass Rate | Mean Score | Steps | Duration | Cache Hit |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                "| `solo-run` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-solo` | **1/2 (50.00%)** | `0.7500` | `60` | 120.5s | `90.0%` |",
                "| `skilled-run` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-skilled` | **2/2 (100.00%)** | `1.0000` | `40` | 95.0s | `97.5%` |",
                "",
                "### Per-Task Breakdown",
                "",
                "| Task | `solo-run` | `skilled-run` |",
                "| :--- | :--- | :--- |",
                "| `task-a` | PASS (1.00) | PASS (1.00) |",
                "| `task-b` | FAIL (0.50) | PASS (1.00) |",
            ]
        )
        self.assertEqual(rendered, expected)
        self.assertNotIn("/secret/local", rendered)

        doc_file = self.tmp_dir / "benchmarks.md"
        doc_file.write_text(
            f"# Benchmarks\n\n{BENCHMARK_RESULTS_START}\nold\n{BENCHMARK_RESULTS_END}\n",
            encoding="utf-8",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            main.main(
                [
                    "experiments",
                    "export",
                    "--global-dir",
                    str(global_dir),
                    "--suite",
                    "DeepSWE-mini",
                    "--run",
                    "solo-run",
                    "--run",
                    "skilled-run",
                    "--min-tasks",
                    "2",
                    "--write",
                    str(doc_file),
                ]
            )
        self.assertEqual(
            doc_file.read_text(encoding="utf-8"),
            f"# Benchmarks\n\n{BENCHMARK_RESULTS_START}\n{expected}\n{BENCHMARK_RESULTS_END}\n",
        )

        # Negative cases: unknown run name and missing markdown markers
        with self.assertRaises(ValueError):
            select_experiment_runs(tracker.runs_csv_path, run_names=["does-not-exist"])
        with self.assertRaises(SystemExit) as exc_ctx:
            main.main(
                [
                    "experiments",
                    "export",
                    "--global-dir",
                    str(global_dir),
                    "--run",
                    "does-not-exist",
                ]
            )
        self.assertEqual(exc_ctx.exception.code, 1)
        bad_doc = self.tmp_dir / "no_markers.md"
        bad_doc.write_text("# No Markers\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            update_markdown_results_block(bad_doc, expected)
        self.assertEqual(format_experiments_markdown([]), "_No matching experiment runs found._")

    def test_total_cost_usd_csv_backfill_from_trace_list_and_export(self):
        """Invariant: total_cost_usd persists to CSV, backfills from trace telemetry, and appears in list/export only when present."""
        global_dir = self.tmp_dir / "global"
        runs_dir = self.tmp_dir / "runs"
        exp_dir = runs_dir / "cost-exp"
        t1_dir = exp_dir / "t1_run"
        t2_dir = exp_dir / "t2_run"
        t1_dir.mkdir(parents=True)
        t2_dir.mkdir(parents=True)

        # Trace 1 carries gateway total_cost_usd; Trace 2 omits it; report JSON predates top-level cost.
        (t1_dir / "trace.json").write_text(
            json.dumps(
                {
                    "started_at": "2026-12-06T20:23:07Z",
                    "telemetry": {"total_prompt_tokens": 1000, "total_cost_usd": 0.028466},
                }
            ),
            encoding="utf-8",
        )
        (t2_dir / "trace.json").write_text(
            json.dumps(
                {
                    "started_at": "2026-12-06T20:30:00Z",
                    "telemetry": {"total_prompt_tokens": 500},
                }
            ),
            encoding="utf-8",
        )
        (exp_dir / "deepswe_mini_report.json").write_text(
            json.dumps(
                {
                    "suite_name": "DeepSWE-mini",
                    "total_tasks": 2,
                    "passed_tasks": 1,
                    "pass_rate": 50.0,
                    "mean_score": 0.95,
                    "total_duration_s": 300.0,
                    "total_prompt_tokens": 1500,
                    "total_completion_tokens": 200,
                    "total_cached_tokens": 1200,
                    "cache_hit_rate_pct": 80.0,
                    "config": {
                        "timestamp_utc": "2026-12-06T20:23:07Z",
                        "harness_version": "0.5.0",
                        "model": "alibaba/qwen4-35b-a3b",
                        "reasoning_effort": "high",
                        "preset": "hy4-skilled",
                    },
                    "tasks": [
                        {
                            "task_id": "t1",
                            "passed": True,
                            "score": 1.0,
                            "total_steps": 40,
                            "duration_s": 100.0,
                            "finish_reason": "completed",
                            "trace_path": str(t1_dir / "trace.json"),
                            "workspace_path": "",
                        },
                        {
                            "task_id": "t2",
                            "passed": False,
                            "score": 0.9,
                            "total_steps": 20,
                            "duration_s": 200.0,
                            "finish_reason": "completed",
                            "trace_path": str(t2_dir / "trace.json"),
                            "workspace_path": "",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Standalone trace with telemetry total_cost_usd and second run without cost.
        standalone_dir = runs_dir / "standalone_20261206_210000_ab12cd"
        standalone_dir.mkdir(parents=True)
        (standalone_dir / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "bandit-structured-nosec-directives"},
                    "finish_reason": "completed",
                    "total_steps": 10,
                    "eval_result": {"passed": True, "score": 1.0},
                    "telemetry": {
                        "total_prompt_tokens": 800,
                        "total_completion_tokens": 50,
                        "total_cached_tokens": 600,
                        "total_cost_usd": 0.011534,
                    },
                    "steps": [{"duration_s": 12.0}],
                }
            ),
            encoding="utf-8",
        )

        nocost_dir = runs_dir / "nocost-exp"
        nocost_dir.mkdir(parents=True)
        (nocost_dir / "deepswe_mini_report.json").write_text(
            json.dumps(
                {
                    "suite_name": "DeepSWE-mini",
                    "total_tasks": 1,
                    "passed_tasks": 0,
                    "pass_rate": 0.0,
                    "mean_score": 0.5,
                    "total_duration_s": 40.0,
                    "total_prompt_tokens": 500,
                    "total_completion_tokens": 25,
                    "total_cached_tokens": 400,
                    "cache_hit_rate_pct": 80.0,
                    "config": {
                        "timestamp_utc": "2026-12-05T10:00:00Z",
                        "harness_version": "0.4.1",
                        "model": "alibaba/qwen4-35b-a3b",
                    },
                    "tasks": [
                        {
                            "task_id": "t1",
                            "passed": False,
                            "score": 0.5,
                            "total_steps": 15,
                            "duration_s": 40.0,
                            "finish_reason": "completed",
                            "trace_path": "",
                            "workspace_path": "",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        tracker = CsvExperimentTracker(global_dir)
        imported = backfill_runs(runs_dir, tracker)
        self.assertEqual(imported, 3)

        runs = {r["run_name"]: r for r in load_experiment_runs(tracker.runs_csv_path)}
        self.assertEqual(runs["cost-exp"]["total_cost_usd"], "0.028466")
        self.assertEqual(runs["standalone_20261206_210000_ab12cd"]["total_cost_usd"], "0.011534")
        # Unreported historical run must remain blank rather than synthetic 0.0.
        self.assertEqual(runs["nocost-exp"]["total_cost_usd"], "")

        tasks = {
            (r["run_name"], r["task_id"]): r for r in load_experiment_tasks(tracker.tasks_csv_path)
        }
        self.assertEqual(tasks[("cost-exp", "t1")]["total_cost_usd"], "0.028466")
        self.assertEqual(tasks[("cost-exp", "t2")]["total_cost_usd"], "")
        self.assertEqual(tasks[("nocost-exp", "t1")]["total_cost_usd"], "")

        selected = select_experiment_runs(
            tracker.runs_csv_path,
            suite="DeepSWE-mini",
            run_names=["cost-exp", "nocost-exp"],
        )
        exported_md = format_experiments_markdown(selected, include_tasks=False)
        self.assertEqual(
            exported_md,
            "\n".join(
                [
                    "| Run | Version | Model | Preset | Pass Rate | Mean Score | Steps | Duration | Cache Hit | Cost |",
                    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                    "| `cost-exp` | `0.5.0` | `alibaba/qwen4-35b-a3b` (`high`) | `hy4-skilled` | **1/2 (50.00%)** | `0.9500` | `60` | 300.0s | `80.0%` | `$0.0285` |",
                    "| `nocost-exp` | `0.4.1` | `alibaba/qwen4-35b-a3b` | — | **0/1 (0.00%)** | `0.5000` | `15` | 40.0s | `80.0%` | — |",
                ]
            ),
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            main.main(["experiments", "list", "--global-dir", str(global_dir), "--limit", "5"])
        list_out = buf.getvalue()
        self.assertIn("Cost", list_out)
        self.assertIn("$0.0285", list_out)

    def test_repeat_columns_legacy_attempt_dedup_and_markdown_grouping(self):
        """Invariant: multi-attempt runs record pass@k/pass^k, migrate missing attempt keys cleanly, and format N/K PASS."""
        tracker = CsvExperimentTracker(self.tmp_dir / "global")
        run_dir = self.tmp_dir / "rep-exp"

        # Seed a legacy tasks CSV row lacking the 'attempt' column to verify deduplicated migration.
        tracker.tasks_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with tracker.tasks_csv_path.open("w", encoding="utf-8", newline="") as handle:
            legacy_cols = [c for c in TASK_COLUMNS if c != "attempt"]
            writer = csv.DictWriter(handle, fieldnames=legacy_cols)
            writer.writeheader()
            writer.writerow(
                {
                    "run_id": "rep-1",
                    "run_name": "rep-exp",
                    "timestamp_utc": "2026-12-08T10:00:00Z",
                    "suite_name": "Mini-SWE",
                    "task_id": "rate_limiter",
                    "passed": "false",
                    "score": "0.0000",
                    "total_steps": "3",
                    "duration_s": "1.00",
                    "finish_reason": "completed",
                }
            )

        report = BenchmarkReport(
            suite_name="Mini-SWE",
            total_tasks=4,
            passed_tasks=3,
            pass_rate=75.0,
            mean_score=0.75,
            total_duration_s=10.0,
            repeat=2,
            unique_tasks=2,
            pass_at_k=100.0,
            pass_pow_k=50.0,
            tasks=[
                TaskReport(
                    task_id="rate_limiter",
                    attempt=1,
                    passed=False,
                    score=0.0,
                    total_steps=3,
                    duration_s=2.0,
                    finish_reason="completed",
                    trace_path="t1_1.json",
                    workspace_path="",
                ),
                TaskReport(
                    task_id="rate_limiter",
                    attempt=2,
                    passed=True,
                    score=1.0,
                    total_steps=2,
                    duration_s=2.0,
                    finish_reason="completed",
                    trace_path="t1_2.json",
                    workspace_path="",
                ),
                TaskReport(
                    task_id="query_builder",
                    attempt=1,
                    passed=True,
                    score=1.0,
                    total_steps=2,
                    duration_s=2.0,
                    finish_reason="completed",
                    trace_path="t2_1.json",
                    workspace_path="",
                ),
                TaskReport(
                    task_id="query_builder",
                    attempt=2,
                    passed=True,
                    score=1.0,
                    total_steps=2,
                    duration_s=2.0,
                    finish_reason="completed",
                    trace_path="t2_2.json",
                    workspace_path="",
                ),
            ],
            config={"model": "m1", "timestamp_utc": "2026-12-08T10:00:00Z"},
        )
        tracker.record_run(report, output_dir=run_dir, run_id="rep-1")

        runs = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["repeat"], "2")
        self.assertEqual(runs[0]["pass_at_k"], "100.00")
        self.assertEqual(runs[0]["pass_pow_k"], "50.00")

        task_rows = load_experiment_tasks(tracker.tasks_csv_path, run_ids=["rep-1"])
        self.assertEqual(len(task_rows), 4)
        self.assertEqual(
            [(r["task_id"], r["attempt"], r["passed"]) for r in task_rows],
            [
                ("rate_limiter", "1", "false"),
                ("rate_limiter", "2", "true"),
                ("query_builder", "1", "true"),
                ("query_builder", "2", "true"),
            ],
        )

        md = format_experiments_markdown(runs, task_rows)
        self.assertIn("pass@k / pass^k", md)
        self.assertIn("`100.00%` / `50.00%`", md)
        self.assertIn("| `rate_limiter` | 1/2 PASS |", md)
        self.assertIn("| `query_builder` | 2/2 PASS |", md)

    def test_parent_subagent_attribution_and_max_cost_csv_backfill(self):
        """Invariant: max_cost_usd, subagent step/token rollups, and parent/subagent USD costs persist and backfill cleanly."""
        runs_root = self.tmp_dir / "runs"
        global_dir = self.tmp_dir / "global"
        tracker = CsvExperimentTracker(global_dir)

        exp_dir = runs_root / "attr-exp"
        trace_file = exp_dir / "t1_dir" / "trace.json"
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        trace_file.write_text(
            json.dumps(
                {
                    "task": {"id": "t1", "max_steps": 10},
                    "finish_reason": "cost_limit",
                    "total_steps": 3,
                    "telemetry": {
                        "total_prompt_tokens": 1200,
                        "total_completion_tokens": 250,
                        "total_cached_tokens": 300,
                        "total_cost_usd": 0.055,
                        "parent": {
                            "steps": 3,
                            "prompt_tokens": 800,
                            "completion_tokens": 150,
                            "cached_tokens": 200,
                            "total_cost_usd": 0.035,
                        },
                        "subagents": {
                            "steps": 4,
                            "prompt_tokens": 400,
                            "completion_tokens": 100,
                            "cached_tokens": 100,
                            "total_cost_usd": 0.02,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        report_payload = {
            "suite_name": "Mini-SWE",
            "total_tasks": 1,
            "passed_tasks": 0,
            "pass_rate": 0.0,
            "mean_score": 0.0,
            "total_duration_s": 5.0,
            "total_prompt_tokens": 1200,
            "total_completion_tokens": 250,
            "total_cached_tokens": 300,
            "cache_hit_rate_pct": 25.0,
            "config": {
                "timestamp_utc": "2026-12-08T18:00:00Z",
                "model": "test-model",
                "max_cost_usd": 0.05,
            },
            "tasks": [
                {
                    "task_id": "t1",
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 3,
                    "duration_s": 5.0,
                    "finish_reason": "cost_limit",
                    "trace_path": str(trace_file),
                    "workspace_path": "",
                    "prompt_tokens": 1200,
                    "completion_tokens": 250,
                    "cached_tokens": 300,
                    "cache_hit_rate_pct": 25.0,
                }
            ],
        }
        (exp_dir / "mini_swe_report.json").write_text(json.dumps(report_payload), encoding="utf-8")

        standalone_dir = runs_root / "standalone_attr_20261208_190000_aa11bb"
        standalone_dir.mkdir(parents=True, exist_ok=True)
        (standalone_dir / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "s1", "max_steps": 5},
                    "started_at": "2026-12-08T19:00:00Z",
                    "finished_at": "2026-12-08T19:00:04Z",
                    "finish_reason": "completed",
                    "total_steps": 2,
                    "eval_result": {"passed": True, "score": 1.0, "feedback": "ok"},
                    "telemetry": {
                        "total_prompt_tokens": 500,
                        "total_completion_tokens": 80,
                        "total_cached_tokens": 100,
                        "total_cost_usd": 0.018,
                        "parent": {"steps": 2, "total_cost_usd": 0.012},
                        "subagents": {
                            "steps": 2,
                            "prompt_tokens": 200,
                            "completion_tokens": 30,
                            "cached_tokens": 50,
                            "total_cost_usd": 0.006,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        imported = backfill_runs(runs_root, tracker=tracker)
        self.assertEqual(imported, 2)

        runs = {r["run_name"]: r for r in load_experiment_runs(tracker.runs_csv_path)}
        self.assertEqual(runs["attr-exp"]["max_cost_usd"], "0.05")
        self.assertEqual(runs["attr-exp"]["total_cost_usd"], "0.055000")

        tasks = {
            (t["run_name"], t["task_id"]): t for t in load_experiment_tasks(tracker.tasks_csv_path)
        }
        t1 = tasks[("attr-exp", "t1")]
        self.assertEqual(t1["finish_reason"], "cost_limit")
        self.assertEqual(t1["subagent_steps"], "4")
        self.assertEqual(t1["subagent_prompt_tokens"], "400")
        self.assertEqual(t1["subagent_cached_tokens"], "100")
        self.assertEqual(t1["subagent_completion_tokens"], "100")
        self.assertEqual(t1["parent_cost_usd"], "0.035000")
        self.assertEqual(t1["subagent_cost_usd"], "0.020000")
        self.assertEqual(t1["total_cost_usd"], "0.055000")

        s1 = tasks[("standalone_attr_20261208_190000_aa11bb", "s1")]
        self.assertEqual(s1["subagent_steps"], "2")
        self.assertEqual(s1["subagent_prompt_tokens"], "200")
        self.assertEqual(s1["parent_cost_usd"], "0.012000")
        self.assertEqual(s1["subagent_cost_usd"], "0.006000")

    def test_backfill_and_queries_exclude_acp_and_interactive_sessions(self):
        global_dir = self.tmp_dir / "global"
        runs_dir = self.tmp_dir / "runs"

        # ACP session directories produced by core/acp.py must be skipped cleanly.
        for dirname, tid in (
            ("acp_sess_0123456789ab_20261208_120000_aa11bb", "acp_sess_0123456789ab"),
            ("acp_load_deadbeef_20261208_120100_cc22dd", "acp_load_deadbeef"),
            ("acp_fork_sess_0123456789ab_20261208_120200_ee33ff", "acp_fork_sess_0123456789ab"),
            ("tui_session_20261208_120300_112233", "tui_session"),
            ("renamed_acp_dir", "acp_sess_999999999999"),
            ("renamed_demo_calc", "fix_calculator_bug"),
            ("renamed_demo_greet", "write_greeting"),
        ):
            d = runs_dir / dirname
            d.mkdir(parents=True)
            (d / "trace.json").write_text(
                json.dumps({"task": {"id": tid}, "eval_result": {"passed": None}, "steps": []}),
                encoding="utf-8",
            )

        # Legitimate standalone compaction-stress trace must still be imported accurately.
        valid_dir = runs_dir / "compaction_stress_log_cascade_20261208_121000_ab12cd"
        valid_dir.mkdir(parents=True)
        (valid_dir / "trace.json").write_text(
            json.dumps(
                {
                    "task": {"id": "compaction_stress_log_cascade"},
                    "finish_reason": "completed",
                    "total_steps": 6,
                    "eval_result": {"passed": True, "score": 1.0, "feedback": "ok"},
                    "telemetry": {
                        "total_prompt_tokens": 9000,
                        "total_completion_tokens": 300,
                        "total_cached_tokens": 6000,
                        "compactions": 1,
                    },
                    "steps": [{"duration_s": 5.0}],
                }
            ),
            encoding="utf-8",
        )

        tracker = CsvExperimentTracker(global_dir)
        imported = backfill_runs(runs_dir, tracker)
        self.assertEqual(imported, 1)

        loaded = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(
            [r["run_name"] for r in loaded],
            ["compaction_stress_log_cascade_20261208_121000_ab12cd"],
        )
        self.assertEqual(loaded[0]["suite_name"], "Compaction-Stress")

        # Even if older CSV files already contain leaked acp_sess_* rows, default reads hide them.
        leaked_row = {col: "" for col in RUN_COLUMNS}
        leaked_row.update(
            {
                "run_id": "acp_sess_leaked@deadbeef",
                "run_name": "acp_sess_leaked",
                "timestamp_utc": "2026-12-08T01:00:00Z",
                "suite_name": "Standalone",
            }
        )
        with tracker.runs_csv_path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=list(RUN_COLUMNS)).writerow(leaked_row)

        filtered = load_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(
            [r["run_name"] for r in filtered],
            ["compaction_stress_log_cascade_20261208_121000_ab12cd"],
        )
        exported_sel = select_experiment_runs(tracker.runs_csv_path)
        self.assertEqual(len(exported_sel), 1)
        all_rows = load_experiment_runs(tracker.runs_csv_path, include_interactive=True)
        self.assertEqual(
            [r["run_name"] for r in all_rows],
            ["compaction_stress_log_cascade_20261208_121000_ab12cd", "acp_sess_leaked"],
        )

    def test_experiments_svg_export_and_cohort_merging(self):
        """Invariant: cohorts deduplicate overlapping tasks accurately and --write-svg generates valid self-contained SVG."""
        global_dir = self.tmp_dir / "global_svg"
        tracker = CsvExperimentTracker(global_dir)

        batch1 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=1,
            pass_rate=50.0,
            mean_score=0.75,
            total_duration_s=100.0,
            config={
                "timestamp_utc": "2026-11-26T10:00:00Z",
                "harness_version": "0.1.22",
                "model": "tencent/hy4-flash",
                "preset": "hy4-skilled",
            },
            tasks=[
                TaskReport(
                    task_id="t1",
                    passed=True,
                    score=1.0,
                    total_steps=30,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1000000,
                    cached_tokens=970000,
                    completion_tokens=40000,
                    cache_hit_rate_pct=97.0,
                    total_cost_usd=0.05,
                ),
                TaskReport(
                    task_id="t2",
                    passed=False,
                    score=0.5,
                    total_steps=30,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1000000,
                    cached_tokens=970000,
                    completion_tokens=60000,
                    cache_hit_rate_pct=97.0,
                    total_cost_usd=0.05,
                ),
            ],
        )
        # Batch 2 overlaps t2 (now passes!) and adds t3.
        batch2 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=2,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=120.0,
            config={
                "timestamp_utc": "2026-11-27T10:00:00Z",
                "harness_version": "0.1.22",
                "model": "tencent/hy4-flash",
                "preset": "hy4-skilled",
            },
            tasks=[
                TaskReport(
                    task_id="t2",
                    passed=True,
                    score=1.0,
                    total_steps=20,
                    duration_s=60.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=2000000,
                    cached_tokens=1960000,
                    completion_tokens=30000,
                    cache_hit_rate_pct=98.0,
                    total_cost_usd=0.04,
                ),
                TaskReport(
                    task_id="t3",
                    passed=False,
                    score=0.5,
                    total_steps=40,
                    duration_s=60.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1000000,
                    cached_tokens=970000,
                    completion_tokens=50000,
                    cache_hit_rate_pct=97.0,
                    total_cost_usd=0.03,
                ),
            ],
        )
        full_next = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=3,
            passed_tasks=3,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=150.0,
            config={
                "timestamp_utc": "2026-12-10T10:00:00Z",
                "harness_version": "0.6.0",
                "model": "meta/muse-ember-1.1",
                "preset": "skilled-solo",
            },
            tasks=[
                TaskReport(
                    task_id=tid,
                    passed=True,
                    score=1.0,
                    total_steps=25,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1500000,
                    cached_tokens=1275000,
                    completion_tokens=20000,
                    cache_hit_rate_pct=85.0,
                    total_cost_usd=0.0,
                )
                for tid in ("t1", "t2", "t3")
            ],
        )

        tracker.record_run(batch1, output_dir=self.tmp_dir / "r" / "hy4-b1")
        tracker.record_run(batch2, output_dir=self.tmp_dir / "r" / "hy4-b2")
        tracker.record_run(full_next, output_dir=self.tmp_dir / "r" / "ember-v060")

        # Cohort merge passes min_tasks=3 only after combining batches and deduplicating t2.
        runs, tasks = resolve_export_data(
            tracker.runs_csv_path,
            tracker.tasks_csv_path,
            suite="DeepSWE-mini",
            run_names=["hy4-v0.1.22=hy4-b1,hy4-b2", "ember-v060"],
            min_tasks=3,
        )
        self.assertEqual([r["run_name"] for r in runs], ["hy4-v0.1.22", "ember-v060"])
        self.assertEqual(runs[0]["total_tasks"], "3")
        self.assertEqual(runs[0]["passed_tasks"], "2")
        self.assertEqual(runs[0]["pass_rate"], "66.67")
        self.assertEqual(runs[0]["total_steps"], "90")
        self.assertEqual(runs[0]["completion_tokens"], "120000")
        self.assertEqual(runs[0]["total_cost_usd"], "0.120000")
        cohort_tasks = [t for t in tasks if t["run_id"] == "cohort:hy4-v0.1.22"]
        self.assertEqual(len(cohort_tasks), 3)

        svg_out = self.tmp_dir / "charts" / "prog.svg"
        buf = io.StringIO()
        with redirect_stdout(buf):
            main.main(
                [
                    "experiments",
                    "export",
                    "--global-dir",
                    str(global_dir),
                    "--suite",
                    "DeepSWE-mini",
                    "--min-tasks",
                    "3",
                    "--run",
                    "hy4-b1+hy4-b2",
                    "--run",
                    "ember-v060",
                    "--write-svg",
                    str(svg_out),
                    "--svg-title",
                    "DeepSWE <Prog & Bench>",
                ]
            )
        svg_text = svg_out.read_text(encoding="utf-8")
        root = ET.fromstring(svg_text)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("DeepSWE &lt;Prog &amp; Bench&gt;", svg_text)
        self.assertIn("66.7% (2/3)", svg_text)
        self.assertIn("100.0% (3/3)", svg_text)
        self.assertNotIn("var(--", svg_text)

        # Negative cases: empty SVG, empty cohort args, missing cohort component.
        empty_svg = format_experiments_svg([])
        self.assertEqual(ET.fromstring(empty_svg).tag, "{http://www.w3.org/2000/svg}svg")
        with self.assertRaises(ValueError):
            merge_experiment_cohort([], [], label="empty")
        for bad_spec in ("=hy4-b1", "hy4-b1+does-not-exist", "lbl=hy4-b1,missing"):
            with self.subTest(bad_spec=bad_spec):
                with self.assertRaises(ValueError):
                    resolve_export_data(
                        tracker.runs_csv_path,
                        tracker.tasks_csv_path,
                        run_names=[bad_spec],
                    )

        # Multi-run / repeat expansion: same-(model, x_label) runs and repeat>1 attempts render as a box + per-run dots under one X-slot.
        stacked_runs = [
            {
                "run_id": "ember-v050",
                "suite_name": "DeepSWE-mini",
                "harness_version": "0.5.0",
                "model": "meta/muse-ember-1.1",
                "preset": "",
                "total_tasks": "15",
                "passed_tasks": "11",
                "pass_rate": "73.33",
                "repeat": "1",
                "total_steps": "1100",
                "prompt_tokens": "139180000",
                "completion_tokens": "2520000",
                "cache_hit_rate_pct": "80.4",
            },
            {
                "run_id": "ember-v060-solo",
                "suite_name": "DeepSWE-mini",
                "harness_version": "0.6.0",
                "model": "meta/muse-ember-1.1",
                "preset": "skilled-solo",
                "total_tasks": "15",
                "passed_tasks": "12",
                "pass_rate": "80.00",
                "repeat": "1",
                "total_steps": "1126",
                "prompt_tokens": "120810000",
                "completion_tokens": "863100",
                "cache_hit_rate_pct": "85.6",
            },
            {
                "run_id": "ember-v060-rep3",
                "suite_name": "DeepSWE-mini",
                "harness_version": "0.6.0",
                "model": "meta/muse-ember-1.1",
                "preset": "skilled-solo",
                "total_tasks": "45",
                "passed_tasks": "33",
                "pass_rate": "73.33",
                "repeat": "3",
                "total_steps": "3438",
                "prompt_tokens": "348830000",
                "completion_tokens": "2620000",
                "cache_hit_rate_pct": "83.8",
            },
        ]
        rep_task_rows = [
            {
                "run_id": "ember-v060-rep3",
                "task_id": f"t{tid}",
                "attempt": str(att),
                "passed": "true" if passed else "false",
                "total_steps": "75",
                "prompt_tokens": "7800000",
                "cached_tokens": "6500000",
                "completion_tokens": "58000",
            }
            for att, pass_count in ((1, 12), (2, 10), (3, 11))
            for tid in range(15)
            for passed in (tid < pass_count,)
        ]
        stacked_svg = format_experiments_svg(stacked_runs, rep_task_rows)
        self.assertEqual(ET.fromstring(stacked_svg).tag, "{http://www.w3.org/2000/svg}svg")
        self.assertEqual(stacked_svg.count(">v0.6.0 (sk-solo)<"), 1)
        self.assertIn("75.0% (n=4)", stacked_svg)
        self.assertIn("[67–80%]", stacked_svg)
        self.assertIn('fill-opacity="0.16"', stacked_svg)

    def test_legacy_escalation_columns_still_load_merge_and_export(self):
        """Invariant: historical escalation columns survive upserts, cohort merges recompute escalated_tasks and repeat metrics, and exports still render them, while live configs no longer write escalate_* columns."""
        global_dir = self.tmp_dir / "global"
        tracker = CsvExperimentTracker(global_dir)

        b1 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=2,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=120.0,
            total_prompt_tokens=2_000_000,
            total_cached_tokens=1_800_000,
            total_completion_tokens=20_000,
            cache_hit_rate_pct=90.0,
            total_cost_usd=0.20,
            escalated_tasks=1,
            tasks=[
                TaskReport(
                    task_id="t1",
                    passed=True,
                    score=1.0,
                    total_steps=30,
                    duration_s=50.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=800_000,
                    cached_tokens=720_000,
                    completion_tokens=8_000,
                    cache_hit_rate_pct=90.0,
                    total_cost_usd=0.08,
                ),
                TaskReport(
                    task_id="t2",
                    passed=True,
                    score=1.0,
                    total_steps=50,
                    duration_s=70.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1_200_000,
                    cached_tokens=1_080_000,
                    completion_tokens=12_000,
                    cache_hit_rate_pct=90.0,
                    total_cost_usd=0.12,
                    escalated=True,
                    escalation_reason="eval_failed",
                    escalated_from="meta/muse-ember-1.1 (high)",
                    escalated_to="meta/muse-ember-1.1 (max)",
                ),
            ],
            config={
                "harness_version": "0.7.0",
                "model": "meta/muse-ember-1.1",
                "reasoning_effort": "high",
                "preset": "skilled-solo",
                "timestamp_utc": "2026-12-12T08:00:00Z",
            },
        )
        b2 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=1,
            passed_tasks=1,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=80.0,
            total_prompt_tokens=1_500_000,
            total_cached_tokens=1_200_000,
            total_completion_tokens=15_000,
            cache_hit_rate_pct=80.0,
            total_cost_usd=0.10,
            escalated_tasks=1,
            tasks=[
                TaskReport(
                    task_id="t3",
                    passed=True,
                    score=1.0,
                    total_steps=40,
                    duration_s=80.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    prompt_tokens=1_500_000,
                    cached_tokens=1_200_000,
                    completion_tokens=15_000,
                    cache_hit_rate_pct=80.0,
                    total_cost_usd=0.10,
                    escalated=True,
                    escalation_reason="eval_failed",
                    escalated_from="meta/muse-ember-1.1 (high)",
                    escalated_to="meta/muse-ember-1.1 (max)",
                ),
            ],
            config={
                "harness_version": "0.7.0",
                "model": "meta/muse-ember-1.1",
                "reasoning_effort": "high",
                "preset": "skilled-solo",
                "timestamp_utc": "2026-12-12T09:00:00Z",
            },
        )
        solo_zero_pass = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=3,
            passed_tasks=0,
            pass_rate=0.0,
            mean_score=0.5,
            total_duration_s=60.0,
            total_prompt_tokens=600_000,
            total_cached_tokens=300_000,
            total_completion_tokens=6_000,
            cache_hit_rate_pct=50.0,
            total_cost_usd=0.06,
            tasks=[
                TaskReport(
                    task_id=tid,
                    passed=False,
                    score=0.5,
                    total_steps=10,
                    duration_s=20.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    total_cost_usd=0.02,
                )
                for tid in ("t1", "t2", "t3")
            ],
            config={
                "harness_version": "0.7.0",
                "model": "meta/muse-ember-1.1",
                "reasoning_effort": "low",
                "timestamp_utc": "2026-12-12T07:00:00Z",
            },
        )
        tracker.record_run(b1, output_dir=self.tmp_dir / "runs" / "esc-b1", run_id="esc-b1")
        tracker.record_run(b2, output_dir=self.tmp_dir / "runs" / "esc-b2", run_id="esc-b2")

        # Live runs no longer write escalate_* config columns.
        with tracker.runs_csv_path.open(encoding="utf-8", newline="") as handle:
            header = list(csv.DictReader(handle).fieldnames or [])
        self.assertEqual([c for c in header if c.startswith("escalate_")], [])
        self.assertEqual([c for c in RUN_COLUMNS if c.startswith("escalate_")], [])

        # Simulate a historical runs CSV that recorded escalation settings.
        legacy_columns = {
            "escalate_model": {"esc-b1": "", "esc-b2": ""},
            "escalate_reasoning_effort": {"esc-b1": "max", "esc-b2": "max"},
            "escalate_clean_workspace": {"esc-b1": "false", "esc-b2": "true"},
            "escalate_max_handoff_diff_chars": {"esc-b1": "12000", "esc-b2": "0"},
            "escalate_max_handoff_output_chars": {"esc-b1": "4000", "esc-b2": "2000"},
        }
        rows = load_experiment_runs(tracker.runs_csv_path)
        with tracker.runs_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*header, *legacy_columns])
            writer.writeheader()
            for row in rows:
                for col, by_run in legacy_columns.items():
                    row[col] = by_run.get(row["run_id"], "")
                writer.writerow(row)

        tracker.record_run(
            solo_zero_pass, output_dir=self.tmp_dir / "runs" / "solo-0", run_id="solo-0"
        )

        stored_runs = {r["run_id"]: r for r in load_experiment_runs(tracker.runs_csv_path)}
        self.assertEqual(stored_runs["esc-b1"]["escalate_clean_workspace"], "false")
        self.assertEqual(stored_runs["esc-b1"]["escalate_max_handoff_diff_chars"], "12000")
        self.assertEqual(stored_runs["esc-b1"]["escalate_max_handoff_output_chars"], "4000")
        self.assertEqual(stored_runs["esc-b2"]["escalate_clean_workspace"], "true")
        self.assertEqual(stored_runs["esc-b2"]["escalate_max_handoff_diff_chars"], "0")
        self.assertEqual(stored_runs["esc-b2"]["escalate_max_handoff_output_chars"], "2000")
        self.assertEqual(stored_runs["solo-0"]["escalate_reasoning_effort"], "")
        self.assertEqual(stored_runs["solo-0"]["escalated_tasks"], "0")

        runs, tasks = resolve_export_data(
            tracker.runs_csv_path,
            tracker.tasks_csv_path,
            suite="DeepSWE-mini",
            run_names=["esc-cohort=esc-b1,esc-b2", "solo-0"],
            min_tasks=3,
        )
        self.assertEqual(runs[0]["escalated_tasks"], "2")

        compact_md = format_experiments_markdown(runs, tasks, detailed=False)
        self.assertIn("| Escalation |", compact_md)
        self.assertIn("`same` (`max`) 2/3 [clean]", compact_md)
        self.assertNotIn("Steps/Task", compact_md)

        buf = io.StringIO()
        with redirect_stdout(buf):
            main.main(
                [
                    "experiments",
                    "export",
                    "--global-dir",
                    str(global_dir),
                    "--suite",
                    "DeepSWE-mini",
                    "--min-tasks",
                    "3",
                    "--run",
                    "esc-cohort=esc-b1,esc-b2",
                    "--run",
                    "solo-0",
                    "--detailed",
                ]
            )
        detailed_md = buf.getvalue().strip()
        expected_detailed = "\n".join(
            [
                "| Run | Version | Model | Preset | Escalation | Pass Rate | Mean Score | Steps | Steps/Task | Duration | Prompt / Output | Cache Hit | Cost | Cost / Pass |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                "| `esc-cohort` | `0.7.0` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | `same` (`max`) 2/3 [clean] | **3/3 (100.00%)** | `1.0000` | `120` | `40.0` | 200.0s | `3.50M` / `35.0k` | `85.7%` | `$0.3000` | `$0.1000` |",
                "| `solo-0` | `0.7.0` | `meta/muse-ember-1.1` (`low`) | — | — | **0/3 (0.00%)** | `0.5000` | `30` | `10.0` | 60.0s | `600.0k` / `6.0k` | `50.0%` | `$0.0600` | — |",
                "",
                "### Per-Task Breakdown",
                "",
                "| Task | `esc-cohort` | `solo-0` |",
                "| :--- | :--- | :--- |",
                "| `t1` | PASS (1.00) | FAIL (0.50) |",
                "| `t2` | PASS (1.00) (esc: eval_failed) | FAIL (0.50) |",
                "| `t3` | PASS (1.00) (esc: eval_failed) | FAIL (0.50) |",
            ]
        )
        self.assertEqual(detailed_md, expected_detailed)

        # Cohort merging preserves repeat attempts and recomputes pass@k / pass^k.
        rep_b1 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=1,
            pass_rate=50.0,
            mean_score=0.5,
            total_duration_s=10.0,
            repeat=2,
            tasks=[
                TaskReport(
                    task_id="r1",
                    attempt=1,
                    passed=False,
                    score=0.0,
                    total_steps=5,
                    duration_s=5.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                ),
                TaskReport(
                    task_id="r1",
                    attempt=2,
                    passed=True,
                    score=1.0,
                    total_steps=5,
                    duration_s=5.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                    escalated=True,
                    escalation_reason="eval_failed",
                ),
            ],
            config={"model": "m", "timestamp_utc": "2026-12-12T10:00:00Z"},
        )
        rep_b2 = BenchmarkReport(
            suite_name="DeepSWE-mini",
            total_tasks=2,
            passed_tasks=2,
            pass_rate=100.0,
            mean_score=1.0,
            total_duration_s=10.0,
            repeat=2,
            tasks=[
                TaskReport(
                    task_id="r2",
                    attempt=1,
                    passed=True,
                    score=1.0,
                    total_steps=4,
                    duration_s=5.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                ),
                TaskReport(
                    task_id="r2",
                    attempt=2,
                    passed=True,
                    score=1.0,
                    total_steps=4,
                    duration_s=5.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                ),
            ],
            config={"model": "m", "timestamp_utc": "2026-12-12T10:05:00Z"},
        )
        tracker.record_run(rep_b1, output_dir=self.tmp_dir / "runs" / "rep-b1", run_id="rep-b1")
        tracker.record_run(rep_b2, output_dir=self.tmp_dir / "runs" / "rep-b2", run_id="rep-b2")
        rep_runs, rep_tasks = resolve_export_data(
            tracker.runs_csv_path,
            tracker.tasks_csv_path,
            run_names=["rep-cohort=rep-b1,rep-b2"],
        )
        self.assertEqual(len(rep_tasks), 4)
        self.assertEqual(rep_runs[0]["repeat"], "2")
        self.assertEqual(rep_runs[0]["pass_at_k"], "100.00")
        self.assertEqual(rep_runs[0]["pass_pow_k"], "50.00")
        self.assertEqual(rep_runs[0]["escalated_tasks"], "1")
        rep_md = format_experiments_markdown(rep_runs, rep_tasks, detailed=True)
        self.assertIn("| `r1` | 1/2 PASS (1 esc) |", rep_md)
        self.assertIn("| `r2` | 2/2 PASS |", rep_md)

    def test_short_x_label_maps_solo_presets(self):
        cases = [
            ({"harness_version": "0.8.0", "preset": "solo"}, "v0.8.0 (solo)", ".8.0s"),
            ({"harness_version": "0.8.0", "preset": "hy4-solo"}, "v0.8.0 (solo)", ".8.0s"),
            ({"harness_version": "0.8.0", "preset": "skilled-solo"}, "v0.8.0 (sk-solo)", ".8.0sk"),
            ({"harness_version": "0.8.0", "preset": ""}, "v0.8.0 (bare)", ".8.0"),
        ]
        for run, expected_full, expected_compact in cases:
            self.assertEqual(_short_x_label(run), expected_full)
            self.assertEqual(_short_x_label(run, compact=True), expected_compact)


if __name__ == "__main__":
    unittest.main()
