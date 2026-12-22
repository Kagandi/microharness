from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks.harbor import (
    DEEPSWE_MINI_TASKS,
    HarborEvaluator,
    get_deepswe_mini_suite,
    load_harbor_task,
)
from core.environment import Environment


class TestHarborBenchmark(unittest.TestCase):
    def test_deepswe_mini_tasks_constant(self):
        self.assertEqual(len(DEEPSWE_MINI_TASKS), 16)
        self.assertEqual(len(set(DEEPSWE_MINI_TASKS)), 16)
        self.assertIn("aiomonitor-task-snapshots-diff", DEEPSWE_MINI_TASKS)
        self.assertIn("bandit-structured-nosec-directives", DEEPSWE_MINI_TASKS)
        self.assertIn("yaegi-go-embed-directives", DEEPSWE_MINI_TASKS)

    def test_load_harbor_task_success(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            toml_content = (
                'schema_version = "1.3"\n'
                "[metadata]\n"
                'task_id = "test-sample-task"\n'
                'base_commit_hash = "abc12345"\n'
                "[environment]\n"
                'docker_image = "python:3.11-slim"\n'
            )
            (td / "task.toml").write_text(toml_content)
            (td / "instruction.md").write_text("Fix the sample bug in auth.")

            task, evaluator = load_harbor_task(td, max_steps=12, timeout_seconds=180.0)

            self.assertEqual(task.id, "test-sample-task")
            self.assertEqual(task.instruction, "Fix the sample bug in auth.")
            self.assertEqual(task.docker_image, "python:3.11-slim")
            self.assertEqual(task.init_workdir, "/app")
            self.assertEqual(task.max_steps, 12)
            self.assertEqual(task.timeout_seconds, 180.0)

            self.assertIsInstance(evaluator, HarborEvaluator)
            self.assertEqual(evaluator.base_commit, "abc12345")
            self.assertEqual(evaluator.task_dir, td.resolve())

    def test_load_harbor_task_missing_toml_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "instruction.md").write_text("Do something")
            with self.assertRaises(FileNotFoundError):
                load_harbor_task(td)

    def test_load_harbor_task_missing_instruction_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "task.toml").write_text(
                '[metadata]\ntask_id = "t1"\n[environment]\ndocker_image = "img"\n'
            )
            with self.assertRaises(FileNotFoundError):
                load_harbor_task(td)

    def test_load_harbor_task_missing_docker_image_fails(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "task.toml").write_text('[metadata]\ntask_id = "t1"\n[environment]\n')
            (td / "instruction.md").write_text("Do something")
            with self.assertRaises(ValueError) as ctx:
                load_harbor_task(td)
            self.assertIn("has no docker_image", str(ctx.exception))

    def test_harbor_evaluator_rejects_non_docker_env(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            env = Environment(workspace_dir=td)
            evaluator = HarborEvaluator(task_dir=td, base_commit="HEAD")
            res = evaluator.evaluate(env, steps=[])
            self.assertFalse(res.passed)
            self.assertEqual(res.score, 0.0)
            self.assertIn("active DockerEnvironment", res.feedback)

    def test_get_deepswe_mini_suite_filter(self):
        dataset_path = Path("datasets/deep-swe/tasks").resolve()
        if not dataset_path.is_dir():
            self.skipTest("datasets/deep-swe/tasks not cloned")

        suite = get_deepswe_mini_suite(dataset_dir=dataset_path, task_filter="aiomonitor")
        self.assertEqual(len(suite), 1)
        task, evaluator = suite[0]
        self.assertEqual(task.id, "aiomonitor-task-snapshots-diff")
        self.assertEqual(task.init_workdir, "/app")
        self.assertIn("aiomonitor", evaluator.task_dir.name)

    def test_harbor_evaluator_partial_score(self):
        """Invariant: When reward=0 but partial score is supplied, HarborEvaluator captures the partial score."""
        import json
        from unittest.mock import MagicMock

        from core.environment import DockerEnvironment

        mock_docker_env = MagicMock(spec=DockerEnvironment)
        mock_docker_env.is_running = True
        mock_docker_env.container_name = "test_container"
        mock_docker_env.execute_bash.side_effect = [
            (0, "patch applied"),
            (1, "1 test failed, 3 tests passed"),
            (
                0,
                json.dumps(
                    {
                        "reward": 0,
                        "partial": 0.75,
                        "f2p_passed": 3,
                        "f2p_total": 4,
                        "p2p_passed": 5,
                        "p2p_total": 5,
                    }
                ),
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            evaluator = HarborEvaluator(task_dir=Path(tmpdir), base_commit="HEAD")
            res = evaluator.evaluate(mock_docker_env, steps=[])

            self.assertFalse(res.passed)
            self.assertEqual(res.score, 0.75)
            self.assertIn("Partial: 0.75", res.feedback)
            self.assertIn("F2P: 3/4", res.feedback)

    def test_harbor_evaluator_accepts_pluggable_container_env_not_docker_subclass(self):
        """Invariant: HarborEvaluator accepts any ContainerEnvironment protocol implementer without requiring DockerEnvironment inheritance."""
        import json

        from core.environment import ContainerEnvironment, DockerEnvironment

        class PluggableContainerEnv:
            container_name = "custom_podman_container"
            is_running = True

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                if "/logs/verifier/reward.json" in command:
                    return 0, json.dumps({"reward": 1, "f2p_passed": 2, "f2p_total": 2})
                return 0, "ok"

        custom_env = PluggableContainerEnv()
        self.assertTrue(isinstance(custom_env, ContainerEnvironment))
        self.assertFalse(isinstance(custom_env, DockerEnvironment))

        with tempfile.TemporaryDirectory() as tmpdir:
            evaluator = HarborEvaluator(task_dir=Path(tmpdir), base_commit="HEAD")
            res = evaluator.evaluate(custom_env, steps=[])

            self.assertTrue(res.passed)
            self.assertEqual(res.score, 1.0)
            self.assertIn("PASSED ✅", res.feedback)

    def test_harbor_evaluator_preserves_full_raw_output_and_writes_verifier_log(self):
        """Invariant: HarborEvaluator retains full untruncated verifier output in raw_output and write_run_verifier_log persists it under logs/verifier.log."""
        from core.finalization import write_run_verifier_log
        from core.types import EvalResult

        long_output = "HEADER_START\n" + ("x" * 12000) + "\nTAIL_SENTINEL_124\n"

        class FakeContainerEnv:
            container_name = "fake_harbor"
            is_running = True

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                if "bash /tests/test.sh" in command:
                    return 124, long_output
                if "/logs/verifier/reward.json" in command:
                    return 0, ""
                return 0, ""

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            evaluator = HarborEvaluator(task_dir=td, base_commit="HEAD")
            res = evaluator.evaluate(FakeContainerEnv(), steps=[])

            self.assertFalse(res.passed)
            self.assertEqual(res.score, 0.0)
            self.assertIsNotNone(res.raw_output)
            assert res.raw_output is not None
            self.assertIn("exit_code=124", res.raw_output)
            self.assertIn("reward=(missing)", res.raw_output)
            self.assertIn("HEADER_START", res.raw_output)
            self.assertIn("TAIL_SENTINEL_124", res.raw_output)
            self.assertGreater(len(res.raw_output), len(res.feedback))

            run_dir = td / "run"
            run_dir.mkdir()
            saved = write_run_verifier_log(res, run_dir, verbose=False)
            self.assertEqual(saved, str(run_dir / "logs" / "verifier.log"))
            self.assertEqual((run_dir / "logs" / "verifier.log").read_text(), res.raw_output)

            # Negative case: no raw_output -> no log directory created.
            empty_dir = td / "empty"
            empty_dir.mkdir()
            self.assertIsNone(write_run_verifier_log(None, empty_dir, verbose=False))
            self.assertIsNone(
                write_run_verifier_log(
                    EvalResult(passed=True, score=1.0, feedback="ok"),
                    empty_dir,
                    verbose=False,
                )
            )
            self.assertFalse((empty_dir / "logs").exists())

            self.assertFalse((empty_dir / "logs").exists())

    def test_harbor_evaluator_collect_patch_false_and_reward_txt(self):
        """Invariant: Terminal-Bench mode (collect_patch=False) skips git staging/reset and falls back to /logs/verifier/reward.txt while preserving reward.json precedence."""
        import json

        from benchmarks.harbor import (
            TERMINAL_BENCH_MINI_TASKS,
            get_terminal_bench_mini_suite,
        )

        # 1. reward.txt = 1 -> passed=True, score=1.0, and no git commit/checkout/clean ran.
        seen_cmds: list[str] = []

        class RewardTxtEnv:
            container_name = "tb_container"
            is_running = True

            def __init__(self, reward_payload: str, exit_code: int = 0) -> None:
                self.reward_payload = reward_payload
                self.exit_code = exit_code

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                seen_cmds.append(command)
                if "bash /tests/test.sh" in command:
                    return self.exit_code, "pytest passed"
                if "reward.txt" in command:
                    return 0, self.reward_payload
                return 0, ""

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            ev = HarborEvaluator(task_dir=td, base_commit="HEAD", collect_patch=False)

            res_pass = ev.evaluate(RewardTxtEnv("__MH_REWARD_TXT__\n1\n"), steps=[])
            self.assertTrue(res_pass.passed)
            self.assertEqual(res_pass.score, 1.0)
            self.assertIn("Reward: 1.00", res_pass.feedback)
            self.assertNotIn("F2P:", res_pass.feedback)
            self.assertTrue(
                all("git checkout" not in c and "git clean" not in c for c in seen_cmds)
            )

            # 2. reward.txt = 0.5 -> passed=False, score=0.5.
            res_partial = ev.evaluate(RewardTxtEnv("__MH_REWARD_TXT__\n0.5\n"), steps=[])
            self.assertFalse(res_partial.passed)
            self.assertEqual(res_partial.score, 0.5)

            # 3. reward.txt = invalid -> passed=False, score=0.0.
            res_bad = ev.evaluate(RewardTxtEnv("__MH_REWARD_TXT__\nnot-a-number\n"), steps=[])
            self.assertFalse(res_bad.passed)
            self.assertEqual(res_bad.score, 0.0)

            # 4. reward.json takes precedence when present.
            res_json = ev.evaluate(
                RewardTxtEnv(json.dumps({"reward": 1, "f2p_passed": 3, "f2p_total": 3})),
                steps=[],
            )
            self.assertTrue(res_json.passed)
            self.assertEqual(res_json.score, 1.0)
            self.assertIn("F2P: 3/3", res_json.feedback)

            # 5. load_harbor_task auto-detects collect_patch=False, verifier.timeout_sec, and allow_internet.
            task_dir = td / "regex-log"
            task_dir.mkdir()
            (task_dir / "instruction.md").write_text("Write the regex.")
            (task_dir / "task.toml").write_text(
                '[metadata]\ncategory = "data-processing"\n'
                "[verifier]\ntimeout_sec = 420.0\n"
                '[environment]\ndocker_image = "alexgshaw/regex-log:20251031"\nallow_internet = true\n'
            )
            task, evaluator = load_harbor_task(task_dir)
            self.assertEqual(task.id, "regex-log")
            self.assertEqual(task.docker_image, "alexgshaw/regex-log:20251031")
            self.assertIsNone(task.docker_network)
            self.assertTrue(task.allow_network_tools)
            self.assertFalse(evaluator.collect_patch)
            self.assertEqual(evaluator.timeout, 420.0)

            # allow_internet = false disables network tools and sets docker_network="none".
            offline_dir = td / "bn-fit-modify"
            offline_dir.mkdir()
            (offline_dir / "instruction.md").write_text("Fit offline.")
            (offline_dir / "task.toml").write_text(
                '[environment]\ndocker_image = "example/bn:1"\nallow_internet = false\n'
            )
            offline_task, offline_ev = load_harbor_task(offline_dir)
            self.assertEqual(offline_task.docker_network, "none")
            self.assertFalse(offline_task.allow_network_tools)
            self.assertFalse(offline_ev.collect_patch)

            # 6. get_terminal_bench_mini_suite loads matching curated tasks and respects filter.
            self.assertEqual(len(TERMINAL_BENCH_MINI_TASKS), 14)
            loaded = get_terminal_bench_mini_suite(dataset_dir=td, task_filter="regex-log")
            self.assertEqual([t.id for t, _ in loaded], ["regex-log"])
            self.assertFalse(loaded[0][1].collect_patch)

    def test_terminal_bench_mini_cli_preserves_task_network_and_warns_when_missing(self):
        """Invariant: --benchmark terminal-bench-mini preserves allow_internet=true unless --docker-network is explicitly passed and prints clone tip when dataset is missing."""
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        import benchmarks.cli as benchmarks_cli
        import main as cli_main

        parser = cli_main._build_arg_parser()
        args = parser.parse_args(["--benchmark", "terminal-bench-mini"])
        ctx = cli_main._resolve_cli_context(args)

        buf = io.StringIO()
        with redirect_stdout(buf):
            benchmarks_cli._run_terminal_bench_mini(ctx, dataset_resolver=lambda _p: None)
        self.assertIn("laude-institute/terminal-bench-2", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            task_dir = td / "regex-log"
            task_dir.mkdir()
            (task_dir / "instruction.md").write_text("Write the regex.")
            (task_dir / "task.toml").write_text(
                '[environment]\ndocker_image = "alexgshaw/regex-log:20251031"\nallow_internet = true\n'
            )
            captured_tasks = []
            with patch("benchmarks.runner.run_benchmark_suite") as mock_run:
                benchmarks_cli._run_terminal_bench_mini(ctx, dataset_resolver=lambda _p: td)
                mock_run.assert_called_once()
                captured_tasks = mock_run.call_args.kwargs["tasks"]
                self.assertEqual(mock_run.call_args.kwargs["suite_name"], "Terminal-Bench-mini")
            self.assertEqual(len(captured_tasks), 1)
            self.assertIsNone(captured_tasks[0][0].docker_network)
            self.assertTrue(captured_tasks[0][0].allow_network_tools)

            # Explicit --docker-network overrides task default.
            net_args = parser.parse_args(
                ["--benchmark", "terminal-bench-mini", "--docker-network", "none"]
            )
            net_ctx = cli_main._resolve_cli_context(net_args)
            with patch("benchmarks.runner.run_benchmark_suite") as mock_run:
                benchmarks_cli._run_terminal_bench_mini(net_ctx, dataset_resolver=lambda _p: td)
                override_tasks = mock_run.call_args.kwargs["tasks"]
            self.assertEqual(override_tasks[0][0].docker_network, "none")

    def test_harbor_evaluator_reconnects_bridge_for_internal_network_verifier(self):
        """Invariant: collect_patch=False attaches bridge during test.sh only for internal-only containers and always disconnects afterward."""
        from subprocess import CompletedProcess
        from unittest.mock import patch

        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(list(cmd))
            if cmd[:3] == ["docker", "container", "inspect"]:
                return CompletedProcess(cmd, 0, stdout="mh_offline \n", stderr="")
            if cmd[:3] == ["docker", "network", "inspect"]:
                return CompletedProcess(cmd, 0, stdout="true\n", stderr="")
            return CompletedProcess(cmd, 0, stdout="", stderr="")

        class FailingVerifyEnv:
            container_name = "tb_offline"
            is_running = True

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                if "bash /tests/test.sh" in command:
                    raise RuntimeError("boom")
                return 0, ""

        with tempfile.TemporaryDirectory() as tmpdir:
            ev = HarborEvaluator(task_dir=Path(tmpdir), base_commit="HEAD", collect_patch=False)
            with patch("benchmarks.harbor.subprocess.run", side_effect=fake_run):
                with self.assertRaises(RuntimeError):
                    ev.evaluate(FailingVerifyEnv(), steps=[])

        self.assertIn(["docker", "network", "connect", "bridge", "tb_offline"], calls)
        self.assertIn(["docker", "network", "disconnect", "bridge", "tb_offline"], calls)
        self.assertLess(
            calls.index(["docker", "network", "connect", "bridge", "tb_offline"]),
            calls.index(["docker", "network", "disconnect", "bridge", "tb_offline"]),
        )

    def test_load_harbor_task_parses_network_mode(self):
        """Invariant: task.toml [agent].network_mode='no-network' enforces docker_network='none' and disables network tools."""
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            (td / "instruction.md").write_text("Solve task offline.")

            # 1. no-network -> isolated container + no network tools
            (td / "task.toml").write_text(
                '[metadata]\ntask_id = "offline-task"\n'
                '[agent]\nnetwork_mode = "no-network"\n'
                '[environment]\ndocker_image = "python:3.11"\n'
            )
            task_offline, _ = load_harbor_task(td)
            self.assertEqual(task_offline.docker_network, "none")
            self.assertFalse(task_offline.allow_network_tools)

            # 2. bridge -> bridge network, network tools permitted unless blocked
            (td / "task.toml").write_text(
                '[metadata]\ntask_id = "online-task"\n'
                '[agent]\nnetwork_mode = "bridge"\n'
                '[environment]\ndocker_image = "python:3.11"\n'
            )
            task_online, _ = load_harbor_task(td)
            self.assertEqual(task_online.docker_network, "bridge")
            self.assertTrue(task_online.allow_network_tools)

            # 3. omitted -> defaults to None and True
            (td / "task.toml").write_text(
                '[metadata]\ntask_id = "default-task"\n'
                '[environment]\ndocker_image = "python:3.11"\n'
            )
            task_default, _ = load_harbor_task(td)
            self.assertIsNone(task_default.docker_network)
            self.assertTrue(task_default.allow_network_tools)

    def test_get_deepswe_mini_suite_multi_task_filter(self):
        """Invariant: get_deepswe_mini_suite supports comma-separated task filters and rejects unknown ones."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for tid in (
                "bandit-structured-nosec-directives",
                "termenv-preserve-ansi-resets",
                "textual-kitty-key-phases",
            ):
                tdir = root / tid
                tdir.mkdir()
                (tdir / "task.toml").write_text(
                    f'[metadata]\ntask_id = "{tid}"\n[environment]\ndocker_image = "python:3.11"\n',
                    encoding="utf-8",
                )
                (tdir / "instruction.md").write_text(f"Solve {tid}", encoding="utf-8")

            selected = get_deepswe_mini_suite(dataset_dir=root, task_filter="textual, bandit")
            self.assertEqual(
                [t.id for t, _ in selected],
                ["bandit-structured-nosec-directives", "textual-kitty-key-phases"],
            )
            self.assertEqual(
                [t.id for t, _ in get_deepswe_mini_suite(dataset_dir=root, task_filter=" , ")],
                [
                    "bandit-structured-nosec-directives",
                    "termenv-preserve-ansi-resets",
                    "textual-kitty-key-phases",
                ],
            )
            self.assertEqual(
                get_deepswe_mini_suite(dataset_dir=root, task_filter="no_such_task"),
                [],
            )
            self.assertEqual(
                get_deepswe_mini_suite(dataset_dir=root, task_filter="textual-kitty-key-phases-v2"),
                [],
            )

    def test_get_deepswe_mini_suite_exclusions_and_arm64_narwhals_skip(self):
        """Invariant: !/- excludes tasks and arm64 skips narwhals unless explicitly selected."""
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for tid in (
                "bandit-structured-nosec-directives",
                "narwhals-rolling-window-suite",
                "textual-kitty-key-phases",
            ):
                tdir = root / tid
                tdir.mkdir()
                (tdir / "task.toml").write_text(
                    f'[metadata]\ntask_id = "{tid}"\n[environment]\ndocker_image = "python:3.11"\n',
                    encoding="utf-8",
                )
                (tdir / "instruction.md").write_text(f"Solve {tid}", encoding="utf-8")

            with patch("benchmarks.harbor.platform.machine", return_value="arm64"):
                default_arm64 = get_deepswe_mini_suite(dataset_dir=root)
                self.assertEqual(
                    [t.id for t, _ in default_arm64],
                    ["bandit-structured-nosec-directives", "textual-kitty-key-phases"],
                )

                forced_arm64 = get_deepswe_mini_suite(dataset_dir=root, task_filter="narwhals")
                self.assertEqual(
                    [t.id for t, _ in forced_arm64],
                    ["narwhals-rolling-window-suite"],
                )

            with patch("benchmarks.harbor.platform.machine", return_value="x86_64"):
                default_x86 = get_deepswe_mini_suite(dataset_dir=root)
                self.assertEqual(
                    [t.id for t, _ in default_x86],
                    [
                        "bandit-structured-nosec-directives",
                        "narwhals-rolling-window-suite",
                        "textual-kitty-key-phases",
                    ],
                )

                excluded_x86 = get_deepswe_mini_suite(dataset_dir=root, task_filter="!narwhals")
                self.assertEqual(
                    [t.id for t, _ in excluded_x86],
                    ["bandit-structured-nosec-directives", "textual-kitty-key-phases"],
                )

    def test_harbor_evaluator_clears_verifier_state_and_restores_workspace(self):
        """Invariant: HarborEvaluator clears prior /logs/verifier artifacts and restores /workspace so multi-attempt evaluation neither re-reads stale rewards nor leaks test.patch."""
        import json

        commands: list[str] = []

        class RecordingContainerEnv:
            container_name = "recording_container"
            is_running = True

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                commands.append(command)
                if "bash /tests/test.sh" in command:
                    return 1, "test_foo FAILED"
                if "/logs/verifier/reward.json" in command:
                    return 0, json.dumps(
                        {"reward": 0, "partial": 0.5, "f2p_passed": 1, "f2p_total": 2}
                    )
                return 0, "ok"

        with tempfile.TemporaryDirectory() as tmpdir:
            evaluator = HarborEvaluator(task_dir=Path(tmpdir), base_commit="abc123")
            res = evaluator.evaluate(RecordingContainerEnv(), steps=[])

        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.5)
        self.assertEqual(len(commands), 3)
        collect_cmd, test_cmd, reward_cmd = commands
        self.assertIn("rm -rf /logs/artifacts/* /logs/verifier/* /tmp/_mh_ws_backup", collect_cmd)
        self.assertIn("cp -a /workspace/. /tmp/_mh_ws_backup/", collect_cmd)
        self.assertEqual(test_cmd, "bash /tests/test.sh")
        self.assertIn("cat /logs/verifier/reward.json", reward_cmd)
        self.assertIn("cp -a /tmp/_mh_ws_backup/. /workspace/", reward_cmd)
        self.assertIn("rm -rf /tmp/_mh_ws_backup", reward_cmd)

    def test_harbor_evaluator_multi_attempt_isolation_with_real_git_repo(self):
        """Invariant: Running evaluate() twice against a simulated Harbor layout refreshes reward.json and preserves Attempt 1 edits without leaking test.patch into Attempt 2."""
        import shutil
        import subprocess

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            app = root / "app"
            ws = root / "workspace"
            logs_art = root / "logs" / "artifacts"
            logs_ver = root / "logs" / "verifier"
            backup = root / "tmp_backup"
            ws.mkdir(parents=True)
            logs_art.mkdir(parents=True)
            logs_ver.mkdir(parents=True)
            app.symlink_to(ws)

            # Initialize base repo
            subprocess.run(["git", "init"], cwd=ws, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=ws, check=True)
            subprocess.run(["git", "config", "user.name", "Dev"], cwd=ws, check=True)
            (ws / "solution.py").write_text("VALUE = 0\n", encoding="utf-8")
            subprocess.run(["git", "add", "solution.py"], cwd=ws, check=True)
            subprocess.run(
                ["git", "commit", "-m", "base"], cwd=ws, check=True, stdout=subprocess.DEVNULL
            )
            base_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ws, text=True
            ).strip()

            # Attempt 1 leaves partial solution (VALUE = 1)
            (ws / "solution.py").write_text("VALUE = 1\n", encoding="utf-8")

            test_script = root / "test.sh"
            test_script.write_text(
                "#!/bin/bash\n"
                "set -e\n"
                f"cd {app}\n"
                # Mimic Harbor test.sh skipping if reward.json already exists!
                f"[ -f {logs_ver}/reward.json ] && exit 0\n"
                f"git apply {logs_art}/model.patch\n"
                # Simulate hidden test.patch written into /app
                f"echo 'SECRET_TEST = True' > {app}/hidden_test.py\n"
                "val=$(python3 -c 'import solution; print(solution.VALUE)')\n"
                'if [ "$val" = "2" ]; then\n'
                f'  echo \'{{"reward": 1, "partial": 1.0, "f2p_passed": 1, "f2p_total": 1}}\' > {logs_ver}/reward.json\n'
                "else\n"
                f'  echo \'{{"reward": 0, "partial": 0.5, "f2p_passed": 0, "f2p_total": 1}}\' > {logs_ver}/reward.json\n'
                "fi\n",
                encoding="utf-8",
            )

            class LocalSimulatedContainerEnv:
                container_name = "sim_container"
                is_running = True

                def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                    rewritten = (
                        command.replace("/logs/artifacts", str(logs_art))
                        .replace("/logs/verifier", str(logs_ver))
                        .replace("/tmp/_mh_ws_backup", str(backup))
                        .replace("/workspace", str(ws))
                        .replace("/app", str(app))
                        .replace("/tests/test.sh", str(test_script))
                    )
                    res = subprocess.run(
                        ["bash", "-c", rewritten],
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
                    return res.returncode, res.stdout + res.stderr

            evaluator = HarborEvaluator(task_dir=root, base_commit=base_sha)
            sim_env = LocalSimulatedContainerEnv()

            # Attempt 1 -> fails with 0.5, must restore Attempt 1 edit and NOT leak hidden_test.py
            res1 = evaluator.evaluate(sim_env, steps=[])
            self.assertFalse(res1.passed)
            self.assertEqual(res1.score, 0.5)
            self.assertEqual((ws / "solution.py").read_text(encoding="utf-8"), "VALUE = 1\n")
            self.assertFalse((ws / "hidden_test.py").exists())
            self.assertFalse(backup.exists())

            # Attempt 2 updates solution to VALUE = 2 -> must re-run tests fresh and PASS!
            (ws / "solution.py").write_text("VALUE = 2\n", encoding="utf-8")
            res2 = evaluator.evaluate(sim_env, steps=[])
            self.assertTrue(res2.passed)
            self.assertEqual(res2.score, 1.0)
            self.assertFalse((ws / "hidden_test.py").exists())
            shutil.rmtree(backup, ignore_errors=True)

    def test_format_harbor_output_preview_preserves_grade_and_failing_checks(self) -> None:
        """Invariant: Harbor output preview drops build preamble and retains all [verifier] failure headers within max_chars."""
        from benchmarks.harbor import format_harbor_output_preview

        self.assertEqual(format_harbor_output_preview("   \n"), "(no output)")
        self.assertEqual(format_harbor_output_preview("short ok", max_chars=0), "")

        preamble = "PREAMBLE_NOISE\n" * 60
        grade_small = (
            "===== grade =====\n"
            "[verifier] ===== FAILURES (1) =====\n"
            "[verifier] ✗ [p2p] tests.test_alpha\n"
            "P2P 9/10 pass 1 fail; F2P 2/2 pass 0 fail"
        )
        focused = format_harbor_output_preview(preamble + grade_small, max_chars=300)
        self.assertEqual(focused, grade_small)

        oversized_grade = "\n".join(
            [
                "===== grade =====",
                "[verifier] ===== FAILURES (3) =====",
                "[verifier] ✗ [p2p] tests.test_first",
                "    " + ("trace_first " * 40),
                "[verifier] ✗ [p2p] tests.test_middle",
                "    " + ("trace_middle " * 40),
                "[verifier] ✗ [f2p] tests.test_last",
                "    " + ("trace_last " * 40),
                "FINAL_GRADE_LINE",
            ]
        )
        bounded = format_harbor_output_preview(preamble + oversized_grade, max_chars=450)
        self.assertLessEqual(len(bounded), 450)
        self.assertTrue(bounded.startswith("Failing checks:"))
        self.assertIn("[verifier] ✗ [p2p] tests.test_first", bounded)
        self.assertIn("[verifier] ✗ [p2p] tests.test_middle", bounded)
        self.assertIn("[verifier] ✗ [f2p] tests.test_last", bounded)
        self.assertIn("FINAL_GRADE_LINE", bounded)


if __name__ == "__main__":
    unittest.main()
