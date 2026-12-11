import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from core.environment import Environment
from core.harness import Harness
from core.hooks import (
    DOOM_LOOP_HOOK_NAME,
    POST_STEP,
    POST_TURN,
    PRE_STEP,
    PRE_TOOL,
    PRE_TURN,
    PYTHON_SYNTAX_HOOK_NAME,
    Hook,
    HookDecision,
    HookRegistry,
)
from core.loop import AgentLoop
from core.memory import Memory
from core.model import MockModel
from core.session import HOOK_BLOCKED, run_steps
from core.tools import BashTool, ReadFileTool, ToolRegistry, WriteFileTool
from core.tracer import Tracer
from core.tui import TUIState
from core.tui_session import TuiTurnRunner
from core.types import Task, ToolCall


class _DummyTui:
    stdscr = None

    def check_cancel_requested(self) -> bool:
        return False

    def request_redraw(self) -> None:
        return None


class TestGenericHooks(unittest.TestCase):
    def setUp(self):
        self.global_dir = Path(tempfile.mkdtemp(prefix="test_hooks_global_"))
        self.workspace = Path(tempfile.mkdtemp(prefix="test_hooks_ws_"))
        self.runs_dir = Path(tempfile.mkdtemp(prefix="test_hooks_runs_"))
        self.env = Environment(workspace_dir=self.workspace, cleanup_on_teardown=True)

    def tearDown(self):
        self.env.teardown()

    def test_default_hooks_registered_and_removable_via_api_or_config(self):
        """Invariant: default hooks register automatically and can be removed by name."""
        reg = HookRegistry.with_defaults()
        self.assertIn(PYTHON_SYNTAX_HOOK_NAME, reg)
        self.assertIn(DOOM_LOOP_HOOK_NAME, reg)
        self.assertTrue(reg.unregister(PYTHON_SYNTAX_HOOK_NAME))
        self.assertNotIn(PYTHON_SYNTAX_HOOK_NAME, reg)
        self.assertFalse(reg.unregister(PYTHON_SYNTAX_HOOK_NAME))

        (self.workspace / ".microharness").mkdir()
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps({"disabled_hooks": [PYTHON_SYNTAX_HOOK_NAME]}),
            encoding="utf-8",
        )
        script = [
            (
                "Write bad python",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "bad.py", "content": "def broken(\n"},
                    )
                ],
            ),
            ("Done", []),
        ]
        harness = Harness(
            model=MockModel(script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
        )
        self.assertNotIn(PYTHON_SYNTAX_HOOK_NAME, harness.hooks)
        result = harness.run(Task(id="no_syntax_hook", instruction="Write bad.py", max_steps=5))
        trace = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        self.assertNotIn("[Post-edit diagnostics]", trace["steps"][0]["tool_results"][0]["output"])

        # Also disable via {"enabled": false} inside hooks config
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {"hooks": {"post_tool": [{"name": PYTHON_SYNTAX_HOOK_NAME, "enabled": False}]}}
            ),
            encoding="utf-8",
        )
        harness2 = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
        )
        self.assertNotIn(PYTHON_SYNTAX_HOOK_NAME, harness2.hooks)

        harness3 = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            include_default_hooks=False,
        )
        self.assertEqual(harness3.hooks.list_hooks(), [])

    def test_pre_tool_hook_blocks_execution_via_callable_or_command(self):
        """Invariant: pre_tool hooks returning block=True or non-zero command exit prevent tool execution."""
        hooks = HookRegistry.empty()
        hooks.register(
            Hook(
                name="block_rm",
                event=PRE_TOOL,
                matcher="bash",
                fn=lambda ctx: (
                    HookDecision(message="Blocked dangerous rm command", block=True)
                    if "rm -rf" in str((ctx.tool_args or {}).get("command", ""))
                    else None
                ),
            )
        )
        reg = ToolRegistry(env=self.env, hooks=hooks)
        reg.register(BashTool(self.env))

        blocked = reg.dispatch(
            ToolCall(id="b1", name="bash", arguments={"command": "rm -rf /tmp/nope"}),
            step_index=1,
        )
        self.assertEqual(blocked.exit_code, 1)
        self.assertEqual(blocked.output, "Blocked dangerous rm command")

        allowed = reg.dispatch(
            ToolCall(id="b2", name="bash", arguments={"command": "echo safe"}),
            step_index=2,
        )
        self.assertEqual(allowed.exit_code, 0)
        self.assertEqual(allowed.output.strip(), "safe")

        cmd_hooks = HookRegistry.empty()
        cmd_hooks.register(
            Hook(
                name="guard_cmd",
                event=PRE_TOOL,
                matcher="write_file",
                path_glob="*.secret",
                command="python -c \"import sys; print('Refused:' + sys.argv[1]); sys.exit(2)\" {path}",
            )
        )
        reg2 = ToolRegistry(env=self.env, hooks=cmd_hooks)
        reg2.register(WriteFileTool(self.env))
        secret_res = reg2.dispatch(
            ToolCall(
                id="w1", name="write_file", arguments={"path": "api.secret", "content": "leak"}
            ),
            step_index=1,
        )
        self.assertEqual(secret_res.exit_code, 1)
        self.assertEqual(secret_res.output, "Refused:api.secret")
        self.assertFalse((self.workspace / "api.secret").exists())

    def test_turn_and_step_lifecycle_hooks_and_pre_turn_block(self):
        """Invariant: pre_turn, pre_step, post_step, and post_turn fire in order and support blocking."""
        events: list[str] = []
        hooks = HookRegistry.empty()
        hooks.register(Hook("h1", PRE_TURN, fn=lambda _c: events.append("pre_turn") and None))
        hooks.register(
            Hook("h2", PRE_STEP, fn=lambda c: events.append(f"pre_step:{c.step_index}") and None)
        )
        hooks.register(
            Hook("h3", POST_STEP, fn=lambda c: events.append(f"post_step:{c.step_index}") and None)
        )
        hooks.register(Hook("h4", POST_TURN, fn=lambda _c: events.append("post_turn") and None))

        reg = ToolRegistry(env=self.env, hooks=hooks)
        reg.register(ReadFileTool(self.env))
        self.env.write_file("f.txt", "ok\n")
        model = MockModel(
            [
                ("Read", [ToolCall(id="r1", name="read_file", arguments={"path": "f.txt"})]),
                ("Done", []),
            ]
        )
        mem = Memory(system_prompt="sys", user_prompt="go")
        loop = AgentLoop(model=model, memory=mem, tools=reg)
        tracer = Tracer(
            task=Task(id="hooks_order", instruction="go"), output_dir=self.runs_dir, verbose=False
        )
        outcome = run_steps(model, loop, tracer, start_step=1, max_steps=5)

        self.assertTrue(outcome.finished)
        self.assertEqual(
            events,
            ["pre_turn", "pre_step:1", "post_step:1", "pre_step:2", "post_step:2", "post_turn"],
        )

        block_hooks = HookRegistry.empty()
        block_hooks.register(
            Hook(
                "stop_turn",
                PRE_TURN,
                fn=lambda _c: HookDecision(message="Workspace dirty; commit first", block=True),
            )
        )
        reg_b = ToolRegistry(env=self.env, hooks=block_hooks)
        loop_b = AgentLoop(model=MockModel([("Unreachable", [])]), memory=mem, tools=reg_b)
        out_b = run_steps(loop_b.model, loop_b, tracer, start_step=1, max_steps=5)
        self.assertFalse(out_b.finished)
        self.assertEqual(out_b.reason, HOOK_BLOCKED)
        self.assertEqual(out_b.detail, "Workspace dirty; commit first")

        state = TUIState(title="test")
        runner = TuiTurnRunner(
            model=loop_b.model,
            loop=loop_b,
            memory=mem,
            tracer=tracer,
            state=state,
            tui=_DummyTui(),
            cache_stats=lambda: {},
        )
        runner.run_turn(max_steps=5)
        self.assertTrue(any("Workspace dirty" in line.text for line in state.lines))

    def test_project_config_command_hook_requires_trust_while_global_runs(self):
        """Invariant: project config command hooks are ignored unless trust_project_tools=True; global hooks are trusted."""
        (self.global_dir / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "post_tool": [
                            {
                                "name": "global_echo",
                                "matcher": "write_file",
                                "command": "python -c \"print('GLOBAL_HOOK'); raise SystemExit(1)\"",
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        (self.workspace / ".microharness").mkdir()
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "post_tool": [
                            {
                                "name": "proj_echo",
                                "matcher": "write_file",
                                "command": "python -c \"print('PROJECT_HOOK'); raise SystemExit(1)\"",
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        script = [
            (
                "Write",
                [
                    ToolCall(
                        id="w1", name="write_file", arguments={"path": "a.txt", "content": "hi"}
                    )
                ],
            ),
            ("Done", []),
        ]

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            untrusted = Harness(
                model=MockModel(script),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                sandbox=False,
                verbose=False,
            )
        self.assertIn("global_echo", untrusted.hooks)
        self.assertNotIn("proj_echo", untrusted.hooks)
        self.assertIn("Skipping untrusted project hook", stderr.getvalue())

        res_untrusted = untrusted.run(Task(id="untrusted", instruction="Write a.txt", max_steps=4))
        trace_u = json.loads(Path(res_untrusted.trace_path).read_text(encoding="utf-8"))
        out_u = trace_u["steps"][0]["tool_results"][0]["output"]
        self.assertIn("GLOBAL_HOOK", out_u)
        self.assertNotIn("PROJECT_HOOK", out_u)

        trusted = Harness(
            model=MockModel(script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            trust_project_tools=True,
        )
        self.assertIn("proj_echo", trusted.hooks)
        res_trusted = trusted.run(Task(id="trusted", instruction="Write a.txt", max_steps=4))
        trace_t = json.loads(Path(res_trusted.trace_path).read_text(encoding="utf-8"))
        out_t = trace_t["steps"][0]["tool_results"][0]["output"]
        self.assertIn("GLOBAL_HOOK", out_t)
        self.assertIn("PROJECT_HOOK", out_t)

    def test_finish_verification_gate_blocks_unverified_and_failed_states(self):
        """Invariant: finish_verification_gate blocks unverified edits and failed checks until verified, respects max_blocks, and leaves edit-free runs unblocked."""
        from core.hooks import FINISH_VERIFICATION_HOOK_NAME, make_finish_verification_hook
        from main import _build_arg_parser, _resolve_cli_context

        for bad in (-1, True, False):
            with self.subTest(bad_max_blocks=bad):
                with self.assertRaises(ValueError):
                    make_finish_verification_hook(max_blocks=bad)  # type: ignore[arg-type]

        # 1. Edit-free Q&A finishes immediately without gate block.
        qa_model = MockModel(
            [
                ("Read", [ToolCall(id="r1", name="read_file", arguments={"path": "README.md"})]),
                ("Done", [ToolCall(id="f1", name="finish", arguments={"summary": "Read it."})]),
            ]
        )
        (self.workspace / "README.md").write_text("hi\n", encoding="utf-8")
        qa_harness = Harness(
            model=qa_model,
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            require_finish_tool=True,
        )
        self.assertIn(FINISH_VERIFICATION_HOOK_NAME, qa_harness.hooks)
        qa_res = qa_harness.run(Task(id="qa_clean", instruction="Read README", max_steps=5))
        self.assertEqual(qa_res.finish_reason, "completed")
        self.assertEqual(qa_res.total_steps, 2)

        # 2. Edits followed by premature finish -> blocked; failing verify -> still blocked via fresh max_blocks=2; passing bash -> finishes cleanly.
        gate_script = [
            (
                "Edit",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "print('fixed')\n"},
                    )
                ],
            ),
            ("Premature finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})]),
            (
                "Run failing check",
                [
                    ToolCall(
                        id="b1",
                        name="bash",
                        arguments={"command": 'python -c "raise SystemExit(1)"'},
                    )
                ],
            ),
            (
                "Finish while failing",
                [ToolCall(id="f2", name="finish", arguments={"summary": "Still done?"})],
            ),
            (
                "Run passing check",
                [ToolCall(id="b2", name="bash", arguments={"command": "python app.py"})],
            ),
            (
                "Final finish",
                [ToolCall(id="f3", name="finish", arguments={"summary": "Verified!"})],
            ),
        ]
        (self.workspace / ".microharness").mkdir(exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "finish_verification_gate": True,
                    "hooks": {
                        "pre_tool": [
                            {"name": FINISH_VERIFICATION_HOOK_NAME, "max_blocks": 2},
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        gated_harness = Harness(
            model=MockModel(gate_script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            require_finish_tool=True,
        )
        gated_res = gated_harness.run(Task(id="gated_run", instruction="Fix app.py", max_steps=10))
        self.assertEqual(gated_res.finish_reason, "completed")
        self.assertEqual(gated_res.total_steps, 6)

        trace = json.loads(Path(gated_res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace["steps"][1]["tool_results"][0]["exit_code"], 1)
        self.assertIn("[Verification gate]", trace["steps"][1]["tool_results"][0]["output"])
        self.assertIn("app.py", trace["steps"][1]["tool_results"][0]["output"])
        self.assertEqual(trace["steps"][3]["tool_results"][0]["exit_code"], 1)
        self.assertIn("exited with code 1", trace["steps"][3]["tool_results"][0]["output"])
        self.assertEqual(trace["steps"][5]["tool_results"][0]["exit_code"], 0)

        # 3. CLI flag --finish-gate wires through to Harness
        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--finish-gate",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        ctx = _resolve_cli_context(args)
        cli_harness = ctx.harness()
        self.assertTrue(cli_harness.finish_verification_gate)
        self.assertIn(FINISH_VERIFICATION_HOOK_NAME, cli_harness.hooks)

        # 4. verify_tools passed as bare string 'bash' and blocks_sent reset across multiple edit cycles
        cycle_script = [
            (
                "Edit cycle 1",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "cycle.py", "content": "x = 1\n"},
                    )
                ],
            ),
            ("Premature finish 1", [ToolCall(id="f1", name="finish", arguments={"summary": "1"})]),
            (
                "Verify cycle 1",
                [ToolCall(id="b1", name="bash", arguments={"command": "python cycle.py"})],
            ),
            (
                "Edit cycle 2",
                [
                    ToolCall(
                        id="w2",
                        name="write_file",
                        arguments={"path": "cycle.py", "content": "x = 2\n"},
                    )
                ],
            ),
            ("Premature finish 2", [ToolCall(id="f2", name="finish", arguments={"summary": "2"})]),
            (
                "Verify cycle 2",
                [ToolCall(id="b2", name="bash", arguments={"command": "python cycle.py"})],
            ),
            ("Final finish", [ToolCall(id="f3", name="finish", arguments={"summary": "done"})]),
        ]
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "pre_tool": [
                            {
                                "name": FINISH_VERIFICATION_HOOK_NAME,
                                "max_blocks": 1,
                                "verify_tools": "bash",
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        cycle_harness = Harness(
            model=MockModel(cycle_script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            require_finish_tool=True,
        )
        cycle_res = cycle_harness.run(
            Task(id="multi_cycle_gate", instruction="Fix cycle.py", max_steps=12)
        )
        self.assertEqual(cycle_res.finish_reason, "completed")
        self.assertEqual(cycle_res.total_steps, 7)
        cycle_trace = json.loads(Path(cycle_res.trace_path).read_text(encoding="utf-8"))
        # Both premature finishes (steps 2 and 5) must be blocked because passing verification resets blocks_sent.
        self.assertEqual(cycle_trace["steps"][1]["tool_results"][0]["exit_code"], 1)
        self.assertEqual(cycle_trace["steps"][4]["tool_results"][0]["exit_code"], 1)
        self.assertEqual(cycle_trace["steps"][6]["tool_results"][0]["exit_code"], 0)

    def test_finish_verification_gate_ignores_non_verification_bash_commands(self):
        """Invariant: git housekeeping and inspection bash commands never clear dirty_files or mark verify failed."""
        from core.hooks import FINISH_VERIFICATION_HOOK_NAME

        script = [
            (
                "Edit code",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "mod.py", "content": "x = 42\n"},
                    )
                ],
            ),
            (
                "Git commit without tests",
                [
                    ToolCall(
                        id="b1",
                        name="bash",
                        arguments={"command": "git status --short && ls -la && echo done"},
                    )
                ],
            ),
            (
                "Premature finish after git/ls",
                [ToolCall(id="f1", name="finish", arguments={"summary": "committed"})],
            ),
            (
                "Failing grep should not count as verify failure",
                [
                    ToolCall(
                        id="b2",
                        name="bash",
                        arguments={"command": "grep -q NONEXISTENT mod.py"},
                    )
                ],
            ),
            (
                "Compound test + git status clears gate",
                [
                    ToolCall(
                        id="b3",
                        name="bash",
                        arguments={"command": "python -c 'import mod' && git status --short"},
                    )
                ],
            ),
            ("Final finish", [ToolCall(id="f2", name="finish", arguments={"summary": "verified"})]),
        ]
        harness = Harness(
            model=MockModel(script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            require_finish_tool=True,
        )
        self.assertIn(FINISH_VERIFICATION_HOOK_NAME, harness.hooks)
        res = harness.run(Task(id="non_verify_ignored", instruction="Fix mod.py", max_steps=10))
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(res.total_steps, 6)

        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        # Step 3 finish must still be blocked because git status/ls did not clear dirty_files
        self.assertEqual(trace["steps"][2]["tool_results"][0]["exit_code"], 1)
        self.assertIn("mod.py", trace["steps"][2]["tool_results"][0]["output"])
        # Step 5 compound command clears the gate so step 6 finish succeeds
        self.assertEqual(trace["steps"][5]["tool_results"][0]["exit_code"], 0)

    def test_finish_gate_filtered_command_detection_rules(self):
        """Invariant: declarative finish_gate_filter_rules detect subset/filter commands across runners without false positives on unfiltered runs."""
        from core.hooks import _is_filtered_verification_command

        filtered_cases = [
            "pytest -k test_foo",
            "pytest -k=test_foo",
            "pytest -ktest_foo",
            "uv run --frozen pytest -k 'test_a or test_b'",
            "python3 -m pytest tests/test_hooks.py::TestHooks::test_one",
            "pytest --lf",
            "pytest --last-failed",
            "uv run ruff check . && uv run pytest -k test_foo",
            "pytest -k test_foo | tee test.log",
            "pytest -k test_foo || pytest",
            "GOWORK=off go test ./cmd/prometheus/ -run 'TestFeaturesAPI|TestReload' -count=1",
            "go test -run=TestFeaturesAPI ./...",
            "python -m unittest tests.test_hooks.TestHooks.test_one",
            "python3 -m unittest test_hooks",
            "python -m unittest -k test_one",
            "python -m unittest discover -k test_one",
            "stestr run tests.test_foo",
            "stestr run --failing",
            "stestr last",
            "stestr -c /tmp/stestr.conf last",
            "cargo test my_filter",
            "cargo test -p my_crate my_filter",
            "cargo test -- my_filter",
            "cargo +nightly test -- --exact my_filter",
            'jest -t "renders"',
            'npx vitest run -t "renders"',
            "vitest --testNamePattern=renders",
            'npm test -- -t "renders"',
            "tox -e py311 -- -k test_foo",
            "tox -e py311 -- tests/test_a.py::test_b",
        ]
        for cmd in filtered_cases:
            with self.subTest(filtered=cmd):
                self.assertTrue(_is_filtered_verification_command(cmd))

        unfiltered_cases = [
            "pytest",
            "uv run pytest",
            "pytest tests/test_hooks.py",
            "pytest -x --maxfail=1 -o filterwarnings=ignore",
            "python app.py",
            "go test ./cmd/prometheus/ -count=1",
            "go test ./util/reloadstatus/... ./web/api/v1/ ./web/ -count=1",
            "go test ./...",
            "python -m unittest",
            "python -m unittest discover",
            "python -m unittest discover -s tests -p 'test_*.py'",
            "python -m unittest discover tests",
            "python -m unittest tests/test_hooks.py",
            "stestr run",
            "stestr run --concurrency 4",
            "cargo test",
            "cargo test --workspace",
            "cargo test -p my_crate",
            "cargo test -- --nocapture",
            "jest",
            "npx vitest run",
            "npm test",
            "tox -e py311 -- tests/test_hooks.py",
            "git status --short",
            "grep -q NONEXISTENT mod.py",
        ]
        for cmd in unfiltered_cases:
            with self.subTest(unfiltered=cmd):
                self.assertFalse(_is_filtered_verification_command(cmd))

    def test_finish_verification_gate_enforces_unfiltered_when_enabled(self):
        """Invariant: finish_gate_require_unfiltered keeps dirty_files uncleared after filtered passes, emits an actionable block message, and allows opt-out."""
        from core.hooks import FINISH_VERIFICATION_HOOK_NAME, make_finish_verification_hook
        from main import _build_arg_parser, _resolve_cli_context

        with self.assertRaises(ValueError):
            make_finish_verification_hook(require_unfiltered="yes")  # type: ignore[arg-type]

        # 1. Filtered pass keeps dirty_files uncleared and blocks finish until unfiltered run passes.
        (self.workspace / "test_app.py").write_text(
            "import unittest\n\n"
            "class TestApp(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertEqual(1, 1)\n"
            "    def test_other(self):\n"
            "        self.assertEqual(2, 2)\n",
            encoding="utf-8",
        )
        strict_script = [
            (
                "Edit code",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "app.py", "content": "def ok():\n    return 1\n"},
                    )
                ],
            ),
            (
                "Run filtered test",
                [
                    ToolCall(
                        id="b1",
                        name="bash",
                        arguments={"command": "python -m unittest test_app.TestApp.test_ok"},
                    )
                ],
            ),
            (
                "VCS check does not clear filtered state",
                [ToolCall(id="b2", name="bash", arguments={"command": "git status --short"})],
            ),
            (
                "Premature finish after filtered check",
                [ToolCall(id="f1", name="finish", arguments={"summary": "Subset passed."})],
            ),
            (
                "Run unfiltered check",
                [ToolCall(id="b3", name="bash", arguments={"command": "python -m unittest"})],
            ),
            (
                "Final finish",
                [ToolCall(id="f2", name="finish", arguments={"summary": "All tests passed."})],
            ),
        ]
        strict_harness = Harness(
            model=MockModel(strict_script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            finish_gate_require_unfiltered=True,
            require_finish_tool=True,
        )
        self.assertTrue(strict_harness.finish_gate_require_unfiltered)
        strict_res = strict_harness.run(
            Task(id="strict_unfiltered", instruction="Fix app.py", max_steps=10)
        )
        self.assertEqual(strict_res.finish_reason, "completed")
        self.assertEqual(strict_res.total_steps, 6)

        strict_trace = json.loads(Path(strict_res.trace_path).read_text(encoding="utf-8"))
        # Step 4 finish must be blocked with the filtered command and file name in the message.
        step4_res = strict_trace["steps"][3]["tool_results"][0]
        self.assertEqual(step4_res["exit_code"], 1)
        self.assertIn("[Verification gate]", step4_res["output"])
        self.assertIn("python -m unittest test_app.TestApp.test_ok", step4_res["output"])
        self.assertIn("filtered/subset check", step4_res["output"])
        self.assertIn("app.py", step4_res["output"])
        self.assertIn("unfiltered", step4_res["output"])
        # Step 6 finish succeeds after unfiltered `python -m unittest` ran at step 5.
        self.assertEqual(strict_trace["steps"][5]["tool_results"][0]["exit_code"], 0)

        # 2. Default finish_gate_require_unfiltered=False allows filtered check to clear dirty_files.
        lenient_script = [
            (
                "Edit",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "lenient.py", "content": "x = 1\n"},
                    )
                ],
            ),
            (
                "Filtered check",
                [
                    ToolCall(
                        id="b1",
                        name="bash",
                        arguments={"command": "python -m unittest -k test_ok"},
                    )
                ],
            ),
            ("Finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})]),
        ]
        lenient_harness = Harness(
            model=MockModel(lenient_script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            require_finish_tool=True,
        )
        self.assertFalse(lenient_harness.finish_gate_require_unfiltered)
        lenient_res = lenient_harness.run(
            Task(id="lenient_filtered", instruction="Fix lenient.py", max_steps=6)
        )
        self.assertEqual(lenient_res.finish_reason, "completed")
        self.assertEqual(lenient_res.total_steps, 3)

        # 3. Extra filtered run AFTER an unfiltered pass (no new edits) does not block finish.
        post_clean_script = [
            (
                "Edit",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "clean.py", "content": "x = 1\n"},
                    )
                ],
            ),
            (
                "Unfiltered check",
                [ToolCall(id="b1", name="bash", arguments={"command": "python -c 'print(1)'"})],
            ),
            (
                "Follow-up filtered spot check",
                [
                    ToolCall(
                        id="b2",
                        name="bash",
                        arguments={"command": "python -m unittest -k test_ok"},
                    )
                ],
            ),
            ("Finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Done"})]),
        ]
        post_clean_harness = Harness(
            model=MockModel(post_clean_script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            finish_gate_require_unfiltered=True,
            require_finish_tool=True,
        )
        post_clean_res = post_clean_harness.run(
            Task(id="post_clean_filtered", instruction="Fix clean.py", max_steps=6)
        )
        self.assertEqual(post_clean_res.finish_reason, "completed")
        self.assertEqual(post_clean_res.total_steps, 4)

        # 4. Failing unfiltered check after filtered pass clears filtered marker and reports exit code.
        fail_after_filtered = [
            (
                "Edit",
                [
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "broken.py", "content": "x = 1\n"},
                    )
                ],
            ),
            (
                "Filtered pass",
                [
                    ToolCall(
                        id="b1",
                        name="bash",
                        arguments={"command": "python -m unittest -k test_ok"},
                    )
                ],
            ),
            (
                "Unfiltered failure",
                [
                    ToolCall(
                        id="b2",
                        name="bash",
                        arguments={"command": 'python -c "raise SystemExit(2)"'},
                    )
                ],
            ),
            ("Finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Try finish"})]),
        ]
        fail_harness = Harness(
            model=MockModel(fail_after_filtered),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_verification_gate=True,
            finish_gate_require_unfiltered=True,
            require_finish_tool=True,
        )
        fail_res = fail_harness.run(Task(id="fail_after_filtered", instruction="Fix", max_steps=5))
        self.assertEqual(fail_res.finish_reason, "max_steps_exceeded")
        fail_trace = json.loads(Path(fail_res.trace_path).read_text(encoding="utf-8"))
        step4_out = fail_trace["steps"][3]["tool_results"][0]["output"]
        self.assertEqual(fail_trace["steps"][3]["tool_results"][0]["exit_code"], 1)
        self.assertIn("exited with code 2", step4_out)
        self.assertNotIn("filtered/subset check", step4_out)

        # 5. CLI flag --finish-gate-require-unfiltered / --no-finish-gate-require-unfiltered and custom filter_rules wire through.
        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--finish-gate",
                "--finish-gate-require-unfiltered",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        cli_harness = _resolve_cli_context(args).harness()
        self.assertTrue(cli_harness.finish_verification_gate)
        self.assertTrue(cli_harness.finish_gate_require_unfiltered)

        no_unfiltered_args = parser.parse_args(
            [
                "--finish-gate",
                "--no-finish-gate-require-unfiltered",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        no_unfiltered_harness = _resolve_cli_context(no_unfiltered_args).harness()
        self.assertTrue(no_unfiltered_harness.finish_verification_gate)
        self.assertFalse(no_unfiltered_harness.finish_gate_require_unfiltered)

        runner_path = self.workspace / "myrunner"
        runner_path.write_text(
            "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n", encoding="utf-8"
        )
        runner_path.chmod(0o755)
        (self.workspace / ".microharness").mkdir(exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "pre_tool": [
                            {
                                "name": FINISH_VERIFICATION_HOOK_NAME,
                                "require_unfiltered": True,
                                "filter_rules": [
                                    {"command": ["myrunner"], "filter_flags": ["--only"]}
                                ],
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        custom_harness = Harness(
            model=MockModel(
                [
                    (
                        "Edit",
                        [
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "c.py", "content": "1\n"},
                            )
                        ],
                    ),
                    (
                        "Custom filtered",
                        [
                            ToolCall(
                                id="b1", name="bash", arguments={"command": "./myrunner --only a"}
                            )
                        ],
                    ),
                    ("Finish", [ToolCall(id="f1", name="finish", arguments={"summary": "Try"})]),
                    (
                        "Custom unfiltered",
                        [ToolCall(id="b2", name="bash", arguments={"command": "./myrunner"})],
                    ),
                    ("Done", [ToolCall(id="f2", name="finish", arguments={"summary": "Done"})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            require_finish_tool=True,
        )
        custom_res = custom_harness.run(Task(id="custom_rule", instruction="Fix c.py", max_steps=8))
        self.assertEqual(custom_res.finish_reason, "completed")
        self.assertEqual(custom_res.total_steps, 5)
        custom_trace = json.loads(Path(custom_res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(custom_trace["steps"][2]["tool_results"][0]["exit_code"], 1)
        self.assertIn("./myrunner --only a", custom_trace["steps"][2]["tool_results"][0]["output"])
        self.assertEqual(custom_trace["steps"][4]["tool_results"][0]["exit_code"], 0)


if __name__ == "__main__":
    unittest.main()
