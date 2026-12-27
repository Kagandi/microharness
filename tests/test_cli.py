"""Unit tests for the modular CLI subpackages (`core/cli/`, `benchmarks/cli.py`, and `main.py`)."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import tomllib

import benchmarks.cli as benchmarks_cli
import core.cli as core_cli
import main as cli_main
from core.model import MockModel
from core.types import ToolCall


class TestCliRefactorArchitecture(unittest.TestCase):
    """Validates subpackage boundaries, explicit entrypoints, and backward-compatible re-exports."""

    def test_reexports_match_extracted_modules(self):
        self.assertIs(cli_main.CliContext, core_cli.CliContext)
        self.assertIs(cli_main._run_auth_cli, core_cli.run_auth_cli)
        self.assertIs(cli_main._run_plugin_cli, core_cli.run_plugin_cli)
        self.assertIs(cli_main._run_experiments_cli, benchmarks_cli.run_experiments_cli)
        self.assertIs(
            cli_main.create_benchmark_harness_factory,
            benchmarks_cli.create_benchmark_harness_factory,
        )
        self.assertEqual(
            set(cli_main.BENCHMARK_RUNNERS),
            {
                "mini-swe",
                "compaction-stress",
                "mcp-mode",
                "knowledge",
                "all",
                "deepswe-mini",
                "terminal-bench-mini",
                "calculator",
                "greeting",
            },
        )
        self.assertEqual(
            set(benchmarks_cli.BENCHMARK_RUNNERS),
            {
                "mini-swe",
                "compaction-stress",
                "mcp-mode",
                "knowledge",
                "all",
                "deepswe-mini",
                "terminal-bench-mini",
                "calculator",
                "greeting",
            },
        )

    def test_extracted_modules_do_not_import_main_at_module_scope(self):
        repo_root = Path(__file__).resolve().parent.parent
        for rel in (
            "core/cli/__init__.py",
            "core/cli/context.py",
            "core/cli/auth.py",
            "core/cli/plugin.py",
            "core/cli/acp.py",
            "benchmarks/cli.py",
        ):
            src = (repo_root / rel).read_text(encoding="utf-8")
            top_lines = [line for line in src.splitlines() if not line.startswith((" ", "\t"))]
            for line in top_lines:
                self.assertNotRegex(line, r"^(from|import)\s+main\b", msg=f"{rel}: {line}")

    def test_pyproject_wheel_packages_cover_extracted_cli_modules(self):
        repo_root = Path(__file__).resolve().parent.parent
        pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
        wheel_pkgs = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
        self.assertIn("core", wheel_pkgs)
        self.assertIn("benchmarks", wheel_pkgs)
        self.assertEqual(pyproject["project"]["scripts"]["microharness"], "main:main")
        for rel in (
            "core/cli/__init__.py",
            "core/cli/context.py",
            "core/cli/auth.py",
            "core/cli/plugin.py",
            "core/cli/acp.py",
            "benchmarks/cli.py",
        ):
            self.assertTrue((repo_root / rel).is_file(), msg=f"Missing {rel}")


class TestCoreCliSubcommands(unittest.TestCase):
    """Tests direct execution of `run_auth_cli`, `run_plugin_cli`, and `run_acp_cli`."""

    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.global_dir = self.tmp / "global"
        self.ws_dir = self.tmp / "ws"
        self.runs_dir = self.tmp / "runs"
        self.global_dir.mkdir()
        self.ws_dir.mkdir()
        self.runs_dir.mkdir()

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_run_auth_cli_list_help_and_negative_login(self):
        help_out = io.StringIO()
        with redirect_stdout(help_out):
            self.assertEqual(core_cli.run_auth_cli([]), 0)
        self.assertIn("microharness auth", help_out.getvalue())

        list_out = io.StringIO()
        with redirect_stdout(list_out):
            code = core_cli.run_auth_cli(
                ["list", "--global-dir", str(self.global_dir), "-d", str(self.ws_dir)]
            )
        self.assertEqual(code, 0)
        self.assertIn("Credential store:", list_out.getvalue())

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            fail_code = core_cli.run_auth_cli(
                [
                    "login",
                    "unknown-provider",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.ws_dir),
                ]
            )
        self.assertEqual(fail_code, 1)
        self.assertIn("Unknown provider", err_buf.getvalue())

    def test_run_plugin_cli_list_json_help_and_negative_remove(self):
        help_out = io.StringIO()
        with redirect_stdout(help_out):
            self.assertEqual(core_cli.run_plugin_cli([]), 1)
        self.assertIn("microharness plugin", help_out.getvalue())

        list_out = io.StringIO()
        with redirect_stdout(list_out):
            code = core_cli.run_plugin_cli(
                ["list", "--json", "--global-dir", str(self.global_dir), "-d", str(self.ws_dir)]
            )
        self.assertEqual(code, 0)
        parsed = json.loads(list_out.getvalue())
        self.assertIsInstance(parsed, list)

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            fail_code = core_cli.run_plugin_cli(
                [
                    "remove",
                    "missing-plugin",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.ws_dir),
                ]
            )
        self.assertEqual(fail_code, 1)
        self.assertIn("not found", err_buf.getvalue().lower())

    def test_run_acp_cli_streams_jsonrpc_and_handles_help(self):
        help_out = io.StringIO()
        with redirect_stdout(help_out), self.assertRaises(SystemExit) as cm:
            core_cli.run_acp_cli(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("microharness", help_out.getvalue())

        rpc_in = io.StringIO(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            + "\n"
        )
        rpc_out = io.StringIO()
        rpc_err = io.StringIO()
        prev_stdin = sys.stdin
        try:
            sys.stdin = rpc_in
            code = core_cli.run_acp_cli(
                [
                    "-d",
                    str(self.ws_dir),
                    "--global-dir",
                    str(self.global_dir),
                    "--runs-dir",
                    str(self.runs_dir),
                ],
                stdin=rpc_in,
                stdout=rpc_out,
                stderr=rpc_err,
            )
        finally:
            sys.stdin = prev_stdin

        self.assertEqual(code, 0)
        lines = [line for line in rpc_out.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        payload = json.loads(lines[0])
        self.assertEqual(payload["id"], 1)
        self.assertEqual(payload["result"]["agentInfo"]["name"], "microharness")


class TestBenchmarksCli(unittest.TestCase):
    """Tests direct execution of `benchmarks.cli.run_experiments_cli` and `dispatch_benchmark`."""

    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.global_dir = self.tmp / "global"
        self.runs_dir = self.tmp / "runs"
        self.global_dir.mkdir()
        self.runs_dir.mkdir()

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_run_experiments_cli_help_list_and_negative_export(self):
        help_out = io.StringIO()
        with redirect_stdout(help_out):
            self.assertEqual(benchmarks_cli.run_experiments_cli([]), 1)
        self.assertIn("microharness experiments", help_out.getvalue())

        list_out = io.StringIO()
        with redirect_stdout(list_out):
            code = benchmarks_cli.run_experiments_cli(
                ["list", "--global-dir", str(self.global_dir), "--runs-dir", str(self.runs_dir)]
            )
        self.assertEqual(code, 0)
        self.assertIn("No experiments recorded yet", list_out.getvalue())

        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            fail_code = benchmarks_cli.run_experiments_cli(
                [
                    "export",
                    "--global-dir",
                    str(self.global_dir),
                    "--run",
                    "missing-run-id",
                ]
            )
        self.assertEqual(fail_code, 1)
        self.assertIn("Error:", err_buf.getvalue())

    def test_dispatch_benchmark_runs_greeting_demo_and_returns_false_when_unset(self):
        noop_ctx = core_cli.CliContext(
            model=MockModel([]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            args=argparse.Namespace(benchmark=None, demo=None),
        )
        self.assertFalse(benchmarks_cli.dispatch_benchmark(noop_ctx))

        script = [
            (
                "Writing greeting file.",
                [
                    ToolCall(
                        id="g1",
                        name="write_file",
                        arguments={"path": "greeting.txt", "content": "Hello from Harness"},
                    )
                ],
            ),
            ("Done.", []),
        ]
        demo_ctx = core_cli.CliContext(
            model=MockModel(script),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            args=argparse.Namespace(benchmark=None, demo="greeting"),
            verbose=False,
        )
        out = io.StringIO()
        with redirect_stdout(out):
            handled = benchmarks_cli.dispatch_benchmark(demo_ctx)
        self.assertTrue(handled)
        self.assertIn("PASSED ✅", out.getvalue())

    def test_knowledge_bench_rejects_preset_excluding_knowledge_tools(self):
        from core.presets import AgentPreset

        restrictive = AgentPreset(
            id="solo-only",
            name="solo-only",
            description="Restrictive preset",
            path=self.tmp / "preset",
            scope="path",
            tools=("bash", "read_file", "write_file", "edit_file"),
        )
        ctx = core_cli.CliContext(
            model=MockModel([]),
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            preset=restrictive,
            plugin_args={"enable_knowledge": True},
            args=argparse.Namespace(
                benchmark="knowledge",
                demo=None,
                task="term_freeze_semantics",
                jobs=1,
                repeat=1,
                max_steps=None,
                timeout=None,
                resume=False,
            ),
        )
        out = io.StringIO()
        with redirect_stdout(out):
            handled = benchmarks_cli.dispatch_benchmark(ctx)
        self.assertTrue(handled)
        self.assertIn("excludes knowledge tools", out.getvalue())
        self.assertFalse((self.runs_dir / "knowledge_transfer_report.json").exists())


if __name__ == "__main__":
    unittest.main()
