"""Checkpoint-mode standalone review-fix variants (run without re-running the parent)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from core.review_runner import (
    WORKSPACE_SNAPSHOT_DIRNAME,
    apply_checkpoint_patch,
    bash_references_outside_workspace,
    load_run_checkpoint,
    run_review_fix_variants,
    write_workspace_snapshot,
)

PATCH = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-value = 1
+value = 2
"""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


def _make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Tester")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _make_run_dir(
    root: Path, *, instruction: str = "Set value to 2", patch: str | None = PATCH
) -> Path:
    run_dir = root / "runs" / "task1"
    run_dir.mkdir(parents=True)
    (run_dir / "trace.json").write_text(
        json.dumps({"task": {"id": "task1", "instruction": instruction}, "patch_diff": None}),
        encoding="utf-8",
    )
    if patch is not None:
        (run_dir / "patch.diff").write_text(patch, encoding="utf-8")
    return run_dir


class _FakeReviewTool:
    """Stands in for SubagentTool: records the call and edits its workspace copy."""

    name = "subagent"

    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.calls: list[dict] = []
        self.total_cost_usd = 0.003

    def execute(self, *, agent, task, model=None, effort=None, max_steps=None):
        self.calls.append(
            {"agent": agent, "task": task, "model": model, "effort": effort, "max_steps": max_steps}
        )
        # The checkpoint patch must already be applied in this copy.
        assert (self.workspace / "app.py").read_text(encoding="utf-8") == "value = 2\n"
        (self.workspace / "fix.txt").write_text(f"fixed by {model}\n", encoding="utf-8")
        # Commit like a reviewer that lands its work on a branch: the runner's
        # patch collection must still capture it (diff vs the checkpoint base).
        if (self.workspace / ".git").exists():
            _git(self.workspace, "add", "-A")
            _git(self.workspace, "commit", "-qm", f"review by {model}")
        return 0, "VERDICT: FIXED\n- fixed it"


class TestRunCheckpointLoading(unittest.TestCase):
    def test_loads_instruction_and_patch_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = load_run_checkpoint(_make_run_dir(Path(tmp)))
            self.assertEqual(checkpoint.task_id, "task1")
            self.assertEqual(checkpoint.instruction, "Set value to 2")
            self.assertEqual(checkpoint.patch_diff, PATCH)

    def test_patch_falls_back_to_trace_inline_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _make_run_dir(Path(tmp), patch=None)
            trace = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
            trace["patch_diff"] = PATCH
            (run_dir / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
            self.assertEqual(load_run_checkpoint(run_dir).patch_diff, PATCH)

    def test_missing_trace_or_instruction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_run_checkpoint(Path(tmp) / "nope")
            run_dir = _make_run_dir(Path(tmp), instruction="   ")
            with self.assertRaises(ValueError):
                load_run_checkpoint(run_dir)


class TestReviewFixVariants(unittest.TestCase):
    def test_variants_run_isolated_from_checkpoint_without_touching_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            checkpoint = load_run_checkpoint(_make_run_dir(root))
            tools: list[_FakeReviewTool] = []

            def factory(workspace_copy: Path, logs_dir: Path) -> _FakeReviewTool:
                tool = _FakeReviewTool(workspace_copy)
                tools.append(tool)
                return tool

            results = run_review_fix_variants(
                base_workspace=repo,
                checkpoint=checkpoint,
                models=["muse-ember-1.1", "deepseek"],
                effort="high",
                max_cost_usd=0.25,
                max_steps=40,
                out_dir=root / "reviews",
                tool_factory=factory,
            )
            self.assertEqual([r.model for r in results], ["muse-ember-1.1", "deepseek"])
            self.assertEqual([r.verdict for r in results], ["FIXED", "FIXED"])
            self.assertEqual([r.cost_usd for r in results], [0.003, 0.003])
            # Each variant received the blind task only (checkpoint instruction).
            self.assertEqual(
                tools[0].calls,
                [
                    {
                        "agent": "review-fix",
                        "task": "Set value to 2",
                        "model": "muse-ember-1.1",
                        "effort": "high",
                        "max_steps": 40,
                    }
                ],
            )
            self.assertEqual(tools[1].calls[0]["model"], "deepseek")
            # Variant patches contain only that variant's fix, on top of the checkpoint.
            for result, model in zip(results, ["muse-ember-1.1", "deepseek"], strict=True):
                self.assertIn("+value = 2", result.patch_diff)
                self.assertIn(f"fixed by {model}", result.patch_diff)
                self.assertTrue((result.review_dir / "patch.diff").is_file())
            # Base workspace untouched: no checkpoint patch, no reviewer fix.
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "value = 1\n")
            self.assertFalse((repo / "fix.txt").exists())
            summary = json.loads((root / "reviews" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                [v["model"] for v in summary["variants"]], ["muse-ember-1.1", "deepseek"]
            )
            self.assertEqual(summary["variants"][0]["max_cost_usd"], 0.25)

    def test_invalid_inputs_fail_before_any_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            checkpoint = load_run_checkpoint(_make_run_dir(root))
            called: list[Path] = []

            def factory(workspace_copy: Path, logs_dir: Path) -> _FakeReviewTool:
                called.append(workspace_copy)
                return _FakeReviewTool(workspace_copy)

            for kwargs in (
                {"models": []},
                {"models": ["deepseek"], "max_cost_usd": 0},
                {"models": ["deepseek"], "max_cost_usd": -1},
                {"models": ["deepseek"], "max_steps": 0},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        run_review_fix_variants(
                            base_workspace=repo,
                            checkpoint=checkpoint,
                            out_dir=root / "reviews",
                            tool_factory=factory,
                            **kwargs,
                        )
            self.assertEqual(called, [])

    def test_unapplicable_checkpoint_patch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            bad_patch = PATCH.replace("+value = 2", "+value = 999").replace(
                "-value = 1", "-value = 42"
            )
            checkpoint = load_run_checkpoint(_make_run_dir(root, patch=bad_patch))
            with self.assertRaises(RuntimeError):
                run_review_fix_variants(
                    base_workspace=repo,
                    checkpoint=checkpoint,
                    models=["deepseek"],
                    out_dir=root / "reviews",
                    tool_factory=lambda ws, logs: _FakeReviewTool(ws),
                )
            # Base remains pristine after the failed apply (work happened in a copy).
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "value = 1\n")

    def test_apply_patch_noop_without_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _make_repo(Path(tmp))
            apply_checkpoint_patch(repo, None)
            apply_checkpoint_patch(repo, "  \n")
            self.assertEqual((repo / "app.py").read_text(encoding="utf-8"), "value = 1\n")


class TestWorkspaceSnapshotCheckpoint(unittest.TestCase):
    def test_snapshot_restores_exact_finished_state_including_ignored_files(self):
        """Invariant: when the run captured a workspace snapshot, reviewers start
        from that exact finished state (including gitignored files patch.diff
        cannot represent) — the checkpoint patch is not applied again and no
        base workspace is required."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = _make_run_dir(root)  # patch.diff still says value=1 -> value=2
            snapshot = run_dir / WORKSPACE_SNAPSHOT_DIRNAME
            snapshot.mkdir()
            (snapshot / "app.py").write_text("value = 2\n", encoding="utf-8")
            (snapshot / "build.out").write_text("generated\n", encoding="utf-8")
            (snapshot / ".gitignore").write_text("build.out\n", encoding="utf-8")

            checkpoint = load_run_checkpoint(run_dir)
            self.assertEqual(checkpoint.workspace_snapshot, snapshot)

            class _AssertSnapshotTool(_FakeReviewTool):
                def execute(self, *, agent, task, model=None, effort=None, max_steps=None):
                    assert (self.workspace / "build.out").read_text(
                        encoding="utf-8"
                    ) == "generated\n"
                    return super().execute(
                        agent=agent, task=task, model=model, effort=effort, max_steps=max_steps
                    )

            results = run_review_fix_variants(
                base_workspace=None,
                checkpoint=checkpoint,
                models=["deepseek"],
                out_dir=root / "reviews",
                tool_factory=lambda ws, logs: _AssertSnapshotTool(ws),
            )
            self.assertEqual(results[0].verdict, "FIXED")
            summary = json.loads((root / "reviews" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["workspace_source"], "workspace_snapshot")
            self.assertEqual(summary["workspace_snapshot"], str(snapshot))
            # Snapshot source itself was not mutated by the reviewer copy.
            self.assertFalse((snapshot / "fix.txt").exists())

    def test_write_workspace_snapshot_excludes_run_dir_inside_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            run_dir = repo / "runs" / "t1"
            run_dir.mkdir(parents=True)
            (repo / "app.py").write_text("value = 2\n", encoding="utf-8")
            dest = write_workspace_snapshot(repo, run_dir)
            self.assertEqual((dest / "app.py").read_text(encoding="utf-8"), "value = 2\n")
            self.assertFalse((dest / "runs" / "t1").exists())

    def test_harness_captures_snapshot_only_when_enabled(self):
        from core.harness import Harness
        from core.model import MockModel
        from core.types import Task, ToolCall

        def _script():
            return [
                (
                    "Edit",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "app.py", "content": "value = 2\n"},
                        ),
                        ToolCall(
                            id="b1",
                            name="bash",
                            arguments={"command": "printf generated > build.out"},
                        ),
                    ],
                ),
                ("Done", [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})]),
            ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_dir = root / "global"
            global_dir.mkdir()
            for enabled, expect_snapshot in ((True, True), (False, False)):
                with self.subTest(enabled=enabled):
                    ws = root / f"ws_{enabled}"
                    ws.mkdir()
                    (ws / "app.py").write_text("value = 1\n", encoding="utf-8")
                    harness = Harness(
                        model=MockModel(_script()),
                        workspace_dir=ws,
                        global_dir=global_dir,
                        runs_dir=root / f"runs_{enabled}",
                        sandbox=False,
                        verbose=False,
                        require_finish_tool=True,
                        checkpoint_workspace_snapshot=enabled,
                    )
                    self.assertEqual(harness.checkpoint_workspace_snapshot, enabled)
                    result = harness.run(
                        Task(id=f"snap_{enabled}", instruction="Set value to 2", max_steps=4)
                    )
                    run_dir = Path(result.trace_path).parent
                    snapshot = run_dir / WORKSPACE_SNAPSHOT_DIRNAME
                    self.assertEqual(snapshot.is_dir(), expect_snapshot)
                    if expect_snapshot:
                        self.assertEqual(
                            (snapshot / "app.py").read_text(encoding="utf-8"), "value = 2\n"
                        )
                        self.assertEqual(
                            (snapshot / "build.out").read_text(encoding="utf-8"), "generated"
                        )


class TestHarborDockerMode(unittest.TestCase):
    def test_docker_mode_defers_population_to_factory_and_tears_down_env(self):
        """Invariant: in Harbor/docker mode the runner prepares only an empty
        host mount (no host copy, no host patch application — the factory
        populates/applies inside the container) and tears the container env
        down after the variant."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = _make_repo(root)
            checkpoint = load_run_checkpoint(_make_run_dir(root))
            seen: dict = {}

            class _Env:
                def __init__(self):
                    self.torn_down = False

                def teardown(self):
                    self.torn_down = True

            class _DockerFakeTool(_FakeReviewTool):
                def __init__(self, workspace):
                    super().__init__(workspace)
                    self.env = _Env()

                def execute(self, *, agent, task, model=None, effort=None, max_steps=None):
                    # Runner must not have copied the base or applied the patch.
                    seen["contents"] = sorted(p.name for p in self.workspace.iterdir())
                    return 0, "VERDICT: CLEAN"

            def factory(workspace_copy: Path, logs_dir: Path) -> _DockerFakeTool:
                seen["tool"] = _DockerFakeTool(workspace_copy)
                return seen["tool"]

            results = run_review_fix_variants(
                base_workspace=repo,
                checkpoint=checkpoint,
                models=["hy4-flash"],
                out_dir=root / "reviews",
                tool_factory=factory,
                docker_image="example/task:v1",
                init_workdir="/app",
                docker_network="none",
            )
            self.assertEqual(seen["contents"], [])
            self.assertEqual(results[0].verdict, "CLEAN")
            self.assertTrue(seen["tool"].env.torn_down)
            summary = json.loads((root / "reviews" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["workspace_source"], "docker_patch")
            self.assertEqual(summary["docker_image"], "example/task:v1")


class TestLeakGuard(unittest.TestCase):
    """Invariant: checkpoint reviewers cannot bash their way out of the workspace
    copy to mine run histories, traces, or verifier artifacts (a leak observed
    in a live DeepSeek review that grepped host run directories)."""

    WS = Path("/tmp/reviews/01-model/workspace")

    def test_allows_ordinary_workspace_commands(self):
        for cmd in (
            "go test ./...",
            "pytest tests/unit -q",
            "grep -rn pattern .",
            "python -m pytest /tmp/reviews/01-model/workspace/tests -q",
            "/usr/local/go/bin/go vet ./...",
            "cat /dev/null",
        ):
            with self.subTest(cmd=cmd):
                self.assertFalse(bash_references_outside_workspace(cmd, self.WS))

    def test_denies_outside_workspace_and_verifier_references(self):
        for cmd in (
            "cat ../trace.json",
            "grep -r verifier ~/.microharness/runs",
            "ls /Users/someone/.microharness/runs/x",
            "cat /etc/hosts",
            "grep -rn grader ../../",
            "cat datasets/deep-swe/tasks/x/tests/test.patch",
            "echo $HOME/.microharness/runs",
        ):
            with self.subTest(cmd=cmd):
                self.assertTrue(bash_references_outside_workspace(cmd, self.WS))

    def test_guarded_env_denies_leaking_bash_but_allows_workspace_bash(self):
        from core.environment import Environment, GuardedEnvironment
        from core.review_runner import _leak_guard_handler

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            (ws / "a.txt").write_text("hello\n", encoding="utf-8")
            env = GuardedEnvironment(
                Environment(workspace_dir=ws, logs_dir=Path(tmp) / "logs"),
                mode="ask",
                confirm_handler=_leak_guard_handler(ws),
            )
            code, _ = env.execute_bash("cat a.txt")
            self.assertEqual(code, 0)
            code, out = env.execute_bash("cat ../trace.json")
            self.assertEqual(code, 1)
            self.assertIn("denied", out)


class TestReviewFromRunCliParsing(unittest.TestCase):
    def test_parser_accepts_checkpoint_review_flags(self):
        from main import _build_arg_parser

        args = _build_arg_parser().parse_args(
            [
                "--review-from-run",
                "runs/task1",
                "--reviewer-model",
                "deepseek",
                "--reviewer-model",
                "haiku-5.5",
                "--reviewer-effort",
                "high",
                "--reviewer-max-cost-usd",
                "0.25",
                "--reviewer-max-steps",
                "40",
                "--checkpoint-workspace-snapshot",
                "--dir",
                ".",
            ]
        )
        self.assertEqual(args.review_from_run, "runs/task1")
        self.assertEqual(args.reviewer_model, ["deepseek", "haiku-5.5"])
        self.assertEqual(args.reviewer_effort, "high")
        self.assertEqual(args.reviewer_max_cost_usd, 0.25)
        self.assertEqual(args.reviewer_max_steps, 40)
        self.assertTrue(args.checkpoint_workspace_snapshot)


if __name__ == "__main__":
    unittest.main()
