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
    POST_TOOL,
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
            "stestr run tests.test_foo 2>&1",
            'pytest -k "a>b"',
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
            "timeout 900 stestr run 2>&1",
            "stestr run >/dev/null 2>&1",
            "go test ./... > /tmp/test.log 2>&1",
            "cargo test -- --nocapture 2>&1",
            "python -m unittest discover 2>&1",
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

    def test_finish_gate_masked_verification_exit_code_detection(self):
        """Invariant: verification commands whose exit code is masked by pipes without pipefail or trailing separators do not clear dirty_files."""
        from core.hooks import (
            FINISH_VERIFICATION_HOOK_NAME,
            POST_TOOL,
            PRE_TOOL,
            HookContext,
            _has_masked_verification_exit_code,
            make_finish_verification_hook,
        )

        masked_cases = [
            "pytest | tail -20",
            "pytest | tee test.log",
            "cd /workspace && go test ./... 2>&1 | tail -10 && git status",
            "go test ./... 2>&1 | head -5; git log -1",
            "pytest; echo done",
            "pytest || true",
            "set -o pipefail; pytest | tail -20; echo done",
            "set -o pipefail && set +o pipefail && pytest | tail -20",
            "pytest\necho done",
        ]
        for cmd in masked_cases:
            with self.subTest(masked=cmd):
                self.assertTrue(_has_masked_verification_exit_code(cmd))

        unmasked_cases = [
            "pytest",
            "pytest && git status",
            "set -o pipefail && pytest | tail -20",
            "set -euo pipefail; pytest | tail -20 && git status",
            "timeout 900 stestr run 2>&1",
            "git status | head -20; echo done",
        ]
        for cmd in unmasked_cases:
            with self.subTest(unmasked=cmd):
                self.assertFalse(_has_masked_verification_exit_code(cmd))

        hook = make_finish_verification_hook(max_blocks=1)
        state: dict[str, object] = {}

        # Edit a file.
        hook.run(
            HookContext(
                event=POST_TOOL,
                tool_name="edit_file",
                modifies_files=True,
                path="app.py",
                exit_code=0,
                state=state,
            )
        )
        # Masked exit_code=0 verification leaves dirty_files uncleared and blocks finish.
        hook.run(
            HookContext(
                event=POST_TOOL,
                tool_name="bash",
                tool_args={"command": "pytest | tail -10"},
                exit_code=0,
                state=state,
            )
        )
        decision = hook.run(HookContext(event=PRE_TOOL, tool_name="finish", state=state))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.block)
        self.assertIn("set -o pipefail", decision.message)
        hook_state = state[FINISH_VERIFICATION_HOOK_NAME]
        assert isinstance(hook_state, dict)
        self.assertEqual(hook_state["dirty_files"], ["app.py"])

        # Explicit pipefail verification clears dirty_files and allows finish cleanly.
        hook.run(
            HookContext(
                event=POST_TOOL,
                tool_name="bash",
                tool_args={"command": "set -o pipefail && pytest | tail -10"},
                exit_code=0,
                state=state,
            )
        )
        self.assertEqual(hook_state["dirty_files"], [])
        self.assertIsNone(hook.run(HookContext(event=PRE_TOOL, tool_name="finish", state=state)))

        # Non-zero exit code reports failure, not masked.
        hook.run(
            HookContext(
                event=POST_TOOL,
                tool_name="bash",
                tool_args={"command": "pytest | tail -10"},
                exit_code=1,
                state=state,
            )
        )
        self.assertTrue(hook_state["last_verify_failed"])
        self.assertFalse(hook_state["last_verify_masked"])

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

    def test_finish_review_gate_blocks_until_blind_review_and_again_after_post_review_edits(self):
        """Invariant: finish_review_gate blocks finish after edits until a successful
        review-fix subagent call, hands the parent the verbatim original task, allows
        edit-free runs immediately, and requires a fresh review after post-review edits."""
        from core.hooks import FINISH_REVIEW_HOOK_NAME, make_finish_review_hook

        for bad_kwargs in (
            {"max_blocks": -1},
            {"max_blocks": True},
            {"max_blocks": 1, "agent": ""},
            {"max_blocks": 1, "max_task_chars": -1},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    make_finish_review_hook(**bad_kwargs)  # type: ignore[arg-type]

        class FakeSubagent:
            name = "subagent"
            description = "Fake subagent tool for review-gate tests"
            parameters = {
                "type": "object",
                "properties": {
                    "agent": {"type": "string"},
                    "task": {"type": "string"},
                    "tasks": {"type": "array"},
                },
            }

            def __init__(self, results):
                self._results = list(results)
                self.calls = []

            def execute(self, agent="", task="", tasks=None):
                self.calls.append({"agent": agent, "task": task, "tasks": tasks})
                if self._results:
                    return self._results.pop(0)
                return 0, "VERDICT: CLEAN"

        def _call(cid, name, arguments):
            return ToolCall(id=cid, name=name, arguments=arguments)

        # Edit-free run: finish is never blocked and review-fix is not invoked.
        (self.workspace / "README.md").write_text("hi\n", encoding="utf-8")
        qa_fake = FakeSubagent([])
        qa_harness = Harness(
            model=MockModel(
                [
                    ("Read", [_call("r1", "read_file", {"path": "README.md"})]),
                    ("Done", [_call("f1", "finish", {"summary": "Read it."})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate=True,
            require_finish_tool=True,
            extra_tools=[qa_fake],
        )
        self.assertIn(FINISH_REVIEW_HOOK_NAME, qa_harness.hooks)
        qa_res = qa_harness.run(Task(id="qa_review", instruction="Read README", max_steps=5))
        self.assertEqual(qa_res.finish_reason, "completed")
        self.assertEqual(qa_res.total_steps, 2)
        self.assertEqual(qa_fake.calls, [])

        instruction = "Fix app.py so it prints hello"
        fake = FakeSubagent([(0, "VERDICT: CLEAN"), (0, "VERDICT: FIXED")])
        harness = Harness(
            model=MockModel(
                [
                    (
                        "Edit",
                        [
                            _call(
                                "w1",
                                "write_file",
                                {"path": "app.py", "content": "print('hello')\n"},
                            )
                        ],
                    ),
                    ("Premature finish", [_call("f1", "finish", {"summary": "Done"})]),
                    (
                        "Run blind review",
                        [_call("s1", "subagent", {"agent": "review-fix", "task": instruction})],
                    ),
                    (
                        "Post-review edit",
                        [_call("w2", "write_file", {"path": "extra.py", "content": "x = 1\n"})],
                    ),
                    ("Premature finish again", [_call("f2", "finish", {"summary": "Done again"})]),
                    (
                        "Run blind review again",
                        [_call("s2", "subagent", {"agent": "review-fix", "task": instruction})],
                    ),
                    ("Final finish", [_call("f3", "finish", {"summary": "Reviewed!"})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate=True,
            require_finish_tool=True,
            extra_tools=[fake],
        )
        res = harness.run(Task(id="review_gated", instruction=instruction, max_steps=10))
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(res.total_steps, 7)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        first_block = trace["steps"][1]["tool_results"][0]
        self.assertEqual(first_block["exit_code"], 1)
        self.assertIn("[Review gate]", first_block["output"])
        self.assertIn("no blind review has run on your changes yet", first_block["output"])
        self.assertIn(f"<original_task>\n{instruction}\n</original_task>", first_block["output"])
        second_block = trace["steps"][4]["tool_results"][0]
        self.assertEqual(second_block["exit_code"], 1)
        self.assertIn("changed files after the last blind review", second_block["output"])
        self.assertEqual(trace["steps"][6]["tool_results"][0]["exit_code"], 0)
        self.assertEqual(
            fake.calls,
            [
                {"agent": "review-fix", "task": instruction, "tasks": None},
                {"agent": "review-fix", "task": instruction, "tasks": None},
            ],
        )

    def test_finish_review_gate_failed_review_max_blocks_and_cli_wiring(self):
        """Invariant: a failed review-fix call does not satisfy the gate, the gate stops
        nudging after max_blocks so finish can never deadlock, and --finish-review-gate
        wires through the CLI context to the harness hook registry."""
        from core.hooks import FINISH_REVIEW_HOOK_NAME
        from main import _build_arg_parser, _resolve_cli_context

        class FakeSubagent:
            name = "subagent"
            description = "Fake subagent tool for review-gate tests"
            parameters = {
                "type": "object",
                "properties": {
                    "agent": {"type": "string"},
                    "task": {"type": "string"},
                },
            }

            def __init__(self, results):
                self._results = list(results)
                self.calls = []

            def execute(self, agent="", task="", **_kwargs):
                self.calls.append((agent, task))
                return self._results.pop(0)

        def _call(cid, name, arguments):
            return ToolCall(id=cid, name=name, arguments=arguments)

        (self.workspace / ".microharness").mkdir(exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "pre_tool": [{"name": FINISH_REVIEW_HOOK_NAME, "max_blocks": 2}],
                    }
                }
            ),
            encoding="utf-8",
        )
        instruction = "Fix app.py"
        fake = FakeSubagent([(1, "review exploded"), (0, "VERDICT: CLEAN")])
        harness = Harness(
            model=MockModel(
                [
                    ("Edit", [_call("w1", "write_file", {"path": "app.py", "content": "1\n"})]),
                    ("Premature finish", [_call("f1", "finish", {"summary": "Done"})]),
                    (
                        "Failing review",
                        [_call("s1", "subagent", {"agent": "review-fix", "task": instruction})],
                    ),
                    ("Finish after failed review", [_call("f2", "finish", {"summary": "Done?"})]),
                    (
                        "Passing review",
                        [_call("s2", "subagent", {"agent": "review-fix", "task": instruction})],
                    ),
                    ("Final finish", [_call("f3", "finish", {"summary": "Done"})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            require_finish_tool=True,
            extra_tools=[fake],
        )
        self.assertIn(FINISH_REVIEW_HOOK_NAME, harness.hooks)
        res = harness.run(Task(id="review_failed_first", instruction=instruction, max_steps=10))
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(res.total_steps, 6)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace["steps"][1]["tool_results"][0]["exit_code"], 1)
        self.assertEqual(trace["steps"][3]["tool_results"][0]["exit_code"], 1)
        self.assertIn("[Review gate]", trace["steps"][3]["tool_results"][0]["output"])
        self.assertEqual(trace["steps"][5]["tool_results"][0]["exit_code"], 0)
        self.assertEqual(fake.calls, [("review-fix", instruction), ("review-fix", instruction)])

        # Default max_blocks=1: one nudge, then finish is allowed without any review.
        (self.workspace / ".microharness" / "config.json").unlink()
        capped_fake = FakeSubagent([])
        capped = Harness(
            model=MockModel(
                [
                    ("Edit", [_call("w1", "write_file", {"path": "b.py", "content": "2\n"})]),
                    ("Premature finish", [_call("f1", "finish", {"summary": "Done"})]),
                    ("Finish anyway", [_call("f2", "finish", {"summary": "Done anyway"})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate=True,
            require_finish_tool=True,
            extra_tools=[capped_fake],
        )
        capped_res = capped.run(Task(id="review_capped", instruction="Fix b.py", max_steps=6))
        self.assertEqual(capped_res.finish_reason, "completed")
        self.assertEqual(capped_res.total_steps, 3)
        capped_trace = json.loads(Path(capped_res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(capped_trace["steps"][1]["tool_results"][0]["exit_code"], 1)
        self.assertEqual(capped_trace["steps"][2]["tool_results"][0]["exit_code"], 0)
        self.assertEqual(capped_fake.calls, [])

        # CLI wiring: --finish-review-gate enables, --no-finish-review-gate disables.
        parser = _build_arg_parser()
        cli_args = parser.parse_args(
            [
                "--finish-review-gate",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        cli_harness = _resolve_cli_context(cli_args).harness()
        self.assertTrue(cli_harness.finish_review_gate)
        self.assertIn(FINISH_REVIEW_HOOK_NAME, cli_harness.hooks)

        no_args = parser.parse_args(
            [
                "--no-finish-review-gate",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        no_harness = _resolve_cli_context(no_args).harness()
        self.assertFalse(no_harness.finish_review_gate)
        self.assertNotIn(FINISH_REVIEW_HOOK_NAME, no_harness.hooks)

    def test_finish_review_gate_uses_genuine_user_turns_in_interactive_memory(self):
        """Invariant: in a multi-turn interactive memory the review gate hands the parent
        every genuine user turn (latest included) and excludes bracket-prefixed harness
        injections (loop-guard nudges, compaction summaries) that share role="user"."""
        from core.hooks import POST_TOOL, HookContext, make_finish_review_hook

        memory = Memory(system_prompt="SYS", user_prompt="hello there")
        memory.add_assistant("Hi! What can I do?")
        memory.add_user("Fix app.py so it prints hello")
        memory.add_user("[Loop guard] repetitive failing calls; try something else")
        memory.add_user("[Context Compaction Summary]\n- prior stuff")

        hook = make_finish_review_hook()
        state: dict = {}
        hook.fn(
            HookContext(
                event=POST_TOOL,
                tool_name="write_file",
                exit_code=0,
                modifies_files=True,
                memory=memory,
                state=state,
            )
        )
        decision = hook.fn(
            HookContext(event=PRE_TOOL, tool_name="finish", memory=memory, state=state)
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.block)
        self.assertIn("hello there", decision.message)
        self.assertIn("Fix app.py so it prints hello", decision.message)
        self.assertNotIn("repetitive failing calls", decision.message)
        self.assertNotIn("prior stuff", decision.message)

    def test_finish_review_gate_cross_model_overrides_reach_block_message_and_call(self):
        """Invariant: finish_review_gate_model/effort (config, CLI, preset-shaped kwargs, or
        hook spec) are carried into the gate block message so the agent runs review-fix
        asymmetrically on a different model/effort; blank values are rejected and invalid
        efforts fail config resolution instead of silently inheriting."""
        from core.hooks import (
            PRE_TOOL,
            HookContext,
            make_finish_review_hook,
        )
        from main import _build_arg_parser, _resolve_cli_context

        for bad_kwargs in ({"model": "  "}, {"effort": ""}):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    make_finish_review_hook(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            Harness(
                model=MockModel([]),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                sandbox=False,
                verbose=False,
                finish_review_gate=True,
                finish_review_gate_effort="bogus",
            )

        # Hook-spec form: model/effort ride along in the PRE_TOOL block message.
        spec_hook = make_finish_review_hook(model="spec/model", effort="high")
        spec_state: dict = {}
        spec_hook.fn(
            HookContext(
                event=POST_TOOL,
                tool_name="write_file",
                exit_code=0,
                modifies_files=True,
                state=spec_state,
            )
        )
        spec_decision = spec_hook.fn(
            HookContext(event=PRE_TOOL, tool_name="finish", state=spec_state)
        )
        self.assertIsNotNone(spec_decision)
        assert spec_decision is not None
        self.assertTrue(spec_decision.block)
        self.assertIn('model="spec/model"', spec_decision.message)
        self.assertIn('effort="high"', spec_decision.message)

        class FakeSubagent:
            name = "subagent"
            description = "Fake subagent tool for review-gate tests"
            parameters = {"type": "object", "properties": {}}

            def __init__(self):
                self.calls = []

            def execute(self, agent="", task="", model=None, effort=None, **_kwargs):
                self.calls.append({"agent": agent, "task": task, "model": model, "effort": effort})
                return 0, "VERDICT: CLEAN"

        def _call(cid, name, arguments):
            return ToolCall(id=cid, name=name, arguments=arguments)

        instruction = "Fix app.py"
        fake = FakeSubagent()
        harness = Harness(
            model=MockModel(
                [
                    ("Edit", [_call("w1", "write_file", {"path": "app.py", "content": "1\n"})]),
                    ("Premature finish", [_call("f1", "finish", {"summary": "Done"})]),
                    (
                        "Cross-model review",
                        [
                            _call(
                                "s1",
                                "subagent",
                                {
                                    "agent": "review-fix",
                                    "task": instruction,
                                    "model": "other/model",
                                    "effort": "max",
                                },
                            )
                        ],
                    ),
                    ("Final finish", [_call("f2", "finish", {"summary": "Done"})]),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate=True,
            finish_review_gate_model="other/model",
            finish_review_gate_effort="max",
            require_finish_tool=True,
            extra_tools=[fake],
        )
        self.assertEqual(harness.finish_review_gate_model, "other/model")
        self.assertEqual(harness.finish_review_gate_effort, "max")
        res = harness.run(Task(id="xreview", instruction=instruction, max_steps=6))
        self.assertEqual(res.finish_reason, "completed")
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        blocked = trace["steps"][1]["tool_results"][0]
        self.assertEqual(blocked["exit_code"], 1)
        self.assertIn('model="other/model"', blocked["output"])
        self.assertIn('effort="max"', blocked["output"])
        self.assertEqual(
            fake.calls,
            [
                {
                    "agent": "review-fix",
                    "task": instruction,
                    "model": "other/model",
                    "effort": "max",
                }
            ],
        )

        parser = _build_arg_parser()
        cli_args = parser.parse_args(
            [
                "--finish-review-gate",
                "--finish-review-gate-model",
                "cli/model",
                "--finish-review-gate-effort",
                "high",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        cli_harness = _resolve_cli_context(cli_args).harness()
        self.assertEqual(cli_harness.finish_review_gate_model, "cli/model")
        self.assertEqual(cli_harness.finish_review_gate_effort, "high")

        # Enforcement lives in the real SubagentTool, not only in the block message:
        # a proactive review-fix call that omits model/effort still runs cross-model.
        tool_harness = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate_model="other/model",
            finish_review_gate_effort="max",
        )
        tool_env = Environment(workspace_dir=self.workspace, logs_dir=self.runs_dir / "logs2")
        tool_registry = tool_harness._init_tools(tool_env)
        subagent_tool = tool_registry.get("subagent")
        self.assertIsNotNone(subagent_tool)
        self.assertEqual(
            subagent_tool.agent_model_overrides,  # type: ignore[union-attr]
            {"review-fix": ("other/model", "max")},
        )

    def test_finish_review_gate_max_cost_caps_paid_reviewer_everywhere(self):
        """Invariant: finish_review_gate_max_cost_usd (Harness kwarg, CLI flag, hook
        spec, or config) caps one paid cross-model review pass — the cap rides in the
        gate block message and is enforced via SubagentTool.agent_cost_caps even with
        no global budget; non-positive values are rejected at every layer."""
        from core.hooks import (
            PRE_TOOL,
            HookContext,
            make_finish_review_hook,
        )
        from main import _build_arg_parser, _resolve_cli_context

        for bad in (0, -1, True, "0.25"):
            with self.subTest(hook_bad=bad):
                with self.assertRaises(ValueError):
                    make_finish_review_hook(max_cost_usd=bad)  # type: ignore[arg-type]
        for bad in (0, -1, True):
            with self.subTest(harness_bad=bad):
                with self.assertRaises(ValueError):
                    Harness(
                        model=MockModel([]),
                        workspace_dir=self.workspace,
                        global_dir=self.global_dir,
                        runs_dir=self.runs_dir,
                        sandbox=False,
                        verbose=False,
                        finish_review_gate=True,
                        finish_review_gate_max_cost_usd=bad,  # type: ignore[arg-type]
                    )

        hook = make_finish_review_hook(model="other/model", max_cost_usd=0.25)
        state: dict = {}
        hook.fn(
            HookContext(
                event=POST_TOOL,
                tool_name="write_file",
                exit_code=0,
                modifies_files=True,
                state=state,
            )
        )
        decision = hook.fn(HookContext(event=PRE_TOOL, tool_name="finish", state=state))
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertIn('model="other/model"', decision.message)
        self.assertIn("capped at $0.2500", decision.message)

        harness = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            finish_review_gate=True,
            finish_review_gate_model="other/model",
            finish_review_gate_max_cost_usd=0.25,
        )
        self.assertEqual(harness.finish_review_gate_max_cost_usd, 0.25)
        tool_env = Environment(workspace_dir=self.workspace, logs_dir=self.runs_dir / "logs3")
        tool_registry = harness._init_tools(tool_env)
        subagent_tool = tool_registry.get("subagent")
        self.assertIsNotNone(subagent_tool)
        self.assertEqual(
            subagent_tool.agent_cost_caps,  # type: ignore[union-attr]
            {"review-fix": 0.25},
        )

        parser = _build_arg_parser()
        cli_args = parser.parse_args(
            [
                "--finish-review-gate",
                "--finish-review-gate-model",
                "cli/model",
                "--finish-review-gate-max-cost-usd",
                "0.5",
                "--dir",
                str(self.workspace),
                "--global-dir",
                str(self.global_dir),
            ]
        )
        cli_harness = _resolve_cli_context(cli_args).harness()
        self.assertEqual(cli_harness.finish_review_gate_max_cost_usd, 0.5)
        self.assertEqual(cli_harness.finish_review_gate_model, "cli/model")

    def test_review_loop_guard_caps_per_turn_and_resets_across_interactive_turns(self):
        """Invariant: review_loop_guard allows up to max_per_turn successful review passes
        within one user turn, ignores failed calls and non-review subagents, resets cleanly on
        new user turns (both via PRE_TURN and Memory turn changes in long sessions), and
        supports config overrides, disabling, and validation."""
        from core.hooks import (
            REVIEW_LOOP_GUARD_HOOK_NAME,
            HookContext,
            build_hook_registry,
            make_review_loop_guard_hook,
        )
        from core.types import Message

        # Registered by default in HookRegistry.with_defaults()
        default_reg = HookRegistry.with_defaults()
        self.assertIn(REVIEW_LOOP_GUARD_HOOK_NAME, default_reg)

        # Validation rejects invalid max_per_turn and empty/invalid agents
        for bad_limit in (-1, True, "2"):
            with self.assertRaises(ValueError):
                make_review_loop_guard_hook(max_per_turn=bad_limit)  # type: ignore[arg-type]
        for bad_agents in ([], [""], "reviewer", [123]):
            with self.assertRaises(ValueError):
                make_review_loop_guard_hook(agents=bad_agents)  # type: ignore[arg-type]

        hook = make_review_loop_guard_hook(max_per_turn=2)
        mem = Memory(system_prompt="sys", user_prompt="Turn 1: implement feature A")
        state: dict = {}

        # Start Turn 1
        self.assertIsNone(hook.fn(HookContext(event=PRE_TURN, memory=mem, state=state)))

        # Non-review subagent (explore) is never blocked
        for _ in range(4):
            self.assertIsNone(
                hook.fn(
                    HookContext(
                        event=PRE_TOOL,
                        tool_name="subagent",
                        tool_args={"agent": "explore", "task": "find files"},
                        memory=mem,
                        state=state,
                    )
                )
            )
            self.assertIsNone(
                hook.fn(
                    HookContext(
                        event=POST_TOOL,
                        tool_name="subagent",
                        tool_args={"agent": "explore", "task": "find files"},
                        exit_code=0,
                        memory=mem,
                        state=state,
                    )
                )
            )

        # Failed reviewer call (exit_code=1) does not consume the budget
        self.assertIsNone(
            hook.fn(
                HookContext(
                    event=PRE_TOOL,
                    tool_name="subagent",
                    tool_args={"agent": "reviewer", "task": "spec"},
                    memory=mem,
                    state=state,
                )
            )
        )
        self.assertIsNone(
            hook.fn(
                HookContext(
                    event=POST_TOOL,
                    tool_name="subagent",
                    tool_args={"agent": "reviewer", "task": "spec"},
                    exit_code=1,
                    memory=mem,
                    state=state,
                )
            )
        )

        # Pass 1 and Pass 2 succeed (Pass 2 via tasks batch form)
        for args in (
            {"agent": "reviewer", "task": "spec"},
            {"tasks": [{"agent": "review-fix", "task": "spec"}]},
        ):
            self.assertIsNone(
                hook.fn(
                    HookContext(
                        event=PRE_TOOL,
                        tool_name="subagent",
                        tool_args=args,
                        memory=mem,
                        state=state,
                    )
                )
            )
            self.assertIsNone(
                hook.fn(
                    HookContext(
                        event=POST_TOOL,
                        tool_name="subagent",
                        tool_args=args,
                        exit_code=0,
                        memory=mem,
                        state=state,
                    )
                )
            )

        # Harness nudge (bracket-prefixed user message) does NOT reset the turn counter
        mem.messages.append(Message(role="user", content="[Verification gate] Run tests"))
        blocked = hook.fn(
            HookContext(
                event=PRE_TOOL,
                tool_name="subagent",
                tool_args={"agent": "reviewer", "task": "spec"},
                memory=mem,
                state=state,
            )
        )
        self.assertIsNotNone(blocked)
        assert blocked is not None
        self.assertTrue(blocked.block)
        self.assertIn("2 review pass(es)", blocked.message)

        # New genuine user turn in a long session resets counter even via Memory alone
        mem.add_user("Turn 2: now implement feature B")
        self.assertIsNone(
            hook.fn(
                HookContext(
                    event=PRE_TOOL,
                    tool_name="subagent",
                    tool_args={"agent": "reviewer", "task": "spec B"},
                    memory=mem,
                    state=state,
                )
            )
        )
        self.assertIsNone(
            hook.fn(
                HookContext(
                    event=POST_TOOL,
                    tool_name="subagent",
                    tool_args={"agent": "reviewer", "task": "spec B"},
                    exit_code=0,
                    memory=mem,
                    state=state,
                )
            )
        )

        # PRE_TURN also resets counter cleanly (even if memory wasn't mutated directly)
        self.assertIsNone(hook.fn(HookContext(event=PRE_TURN, memory=mem, state=state)))
        self.assertEqual(state[REVIEW_LOOP_GUARD_HOOK_NAME]["reviews_in_turn"], 0)

        # Spec override & disabled_hooks wiring
        custom_reg = build_hook_registry(
            hook_specs=[
                {
                    "event": PRE_TOOL,
                    "name": REVIEW_LOOP_GUARD_HOOK_NAME,
                    "max_per_turn": 1,
                    "agents": ["auditor"],
                }
            ]
        )
        custom_hook = custom_reg.get(REVIEW_LOOP_GUARD_HOOK_NAME)
        self.assertIsNotNone(custom_hook)
        disabled_reg = build_hook_registry(disabled_hooks=[REVIEW_LOOP_GUARD_HOOK_NAME])
        self.assertNotIn(REVIEW_LOOP_GUARD_HOOK_NAME, disabled_reg)

    def test_multilang_stdlib_syntax_diagnostics_py_json_toml(self):
        """Invariant: built-in post-edit syntax diagnostics validate .py, .json, and .toml
        in-process using stdlib parsers, format bounded line/column carets, ignore non-matching
        extensions, and skip diagnostics on failed edits."""
        from core.editing import check_json_syntax, check_python_syntax, check_toml_syntax
        from core.tools import EditFileTool

        # Direct validator unit checks: valid inputs return None
        self.assertIsNone(check_python_syntax("def ok(x: int) -> int:\n    return x + 1\n", "a.py"))
        self.assertIsNone(check_json_syntax('{"a": [1, true, null], "b": "ok"}\n', "a.json"))
        self.assertIsNone(check_toml_syntax('[tool]\nname = "demo"\ncount = 3\n', "a.toml"))

        # Invalid Python
        py_err = check_python_syntax("def broken()\n    return 1\n", "broken.py")
        self.assertIsNotNone(py_err)
        assert py_err is not None
        self.assertIn("Syntax error in 'broken.py' at line 1, column", py_err)
        self.assertIn("^", py_err)

        # Invalid JSON (line/col + caret, empty input, and bounded minified single-line snippet)
        json_err = check_json_syntax('{\n  "a": @\n}\n', "bad.json")
        self.assertIsNotNone(json_err)
        assert json_err is not None
        self.assertIn("JSON syntax error in 'bad.json' at line 2, column 8:", json_err)
        self.assertIn('  "a": @', json_err)
        self.assertIn("^", json_err)

        empty_json_err = check_json_syntax("", "empty.json")
        self.assertIsNotNone(empty_json_err)
        assert empty_json_err is not None
        self.assertIn("JSON syntax error in 'empty.json' at line 1, column 1:", empty_json_err)

        long_json = '{"k": "' + ("a" * 500) + '", "bad": }'
        long_json_err = check_json_syntax(long_json, "minified.json")
        self.assertIsNotNone(long_json_err)
        assert long_json_err is not None
        self.assertIn("JSON syntax error in 'minified.json' at line 1, column", long_json_err)
        self.assertIn("...", long_json_err)
        self.assertLess(len(long_json_err), 450)

        # Invalid TOML (line/col + caret, duplicate table, and end-of-document error)
        toml_err = check_toml_syntax('[pkg]\nname = "ok"\n[pkg]\nver = 1\n', "bad.toml")
        self.assertIsNotNone(toml_err)
        assert toml_err is not None
        self.assertIn("TOML syntax error in 'bad.toml' at line 3, column 5:", toml_err)
        self.assertIn("  [pkg]", toml_err)
        self.assertIn("^", toml_err)

        eof_toml_err = check_toml_syntax('name = "unterminated', "eof.toml")
        self.assertIsNotNone(eof_toml_err)
        assert eof_toml_err is not None
        self.assertIn("TOML syntax error in 'eof.toml':", eof_toml_err)
        self.assertIn("Unterminated string", eof_toml_err)

        # End-to-end ToolRegistry dispatch for write_file and edit_file
        reg = ToolRegistry(env=self.env, max_tool_tokens=2000)
        reg.register(WriteFileTool(self.env))
        reg.register(EditFileTool(self.env))

        # Invalid .json write appends diagnostics, fixing via edit_file clears it
        bad_json_res = reg.dispatch(
            ToolCall(
                id="wj1",
                name="write_file",
                arguments={"path": "config.JSON", "content": '{"ok": }\n'},
            ),
            step_index=1,
        )
        self.assertEqual(bad_json_res.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", bad_json_res.output)
        self.assertIn(
            "JSON syntax error in 'config.JSON' at line 1, column 8:", bad_json_res.output
        )

        fix_json_res = reg.dispatch(
            ToolCall(
                id="ej1",
                name="edit_file",
                arguments={"path": "config.JSON", "old_str": '{"ok": }', "new_str": '{"ok": true}'},
            ),
            step_index=2,
        )
        self.assertEqual(fix_json_res.exit_code, 0)
        self.assertEqual(
            fix_json_res.output,
            "Successfully replaced 1 occurrence in 'config.JSON'.",
        )

        # Invalid .toml write appends diagnostics, fixing via edit_file clears it
        bad_toml_res = reg.dispatch(
            ToolCall(
                id="wt1",
                name="write_file",
                arguments={"path": "pyproject.toml", "content": "[project\nname = 'x'\n"},
            ),
            step_index=3,
        )
        self.assertEqual(bad_toml_res.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", bad_toml_res.output)
        self.assertIn("TOML syntax error in 'pyproject.toml'", bad_toml_res.output)

        fix_toml_res = reg.dispatch(
            ToolCall(
                id="et1",
                name="edit_file",
                arguments={
                    "path": "pyproject.toml",
                    "old_str": "[project",
                    "new_str": "[project]",
                },
            ),
            step_index=4,
        )
        self.assertEqual(fix_toml_res.exit_code, 0)
        self.assertEqual(
            fix_toml_res.output,
            "Successfully replaced 1 occurrence in 'pyproject.toml'.",
        )

        # Introducing a TOML error via edit_file reports it
        break_toml_res = reg.dispatch(
            ToolCall(
                id="et2",
                name="edit_file",
                arguments={
                    "path": "pyproject.toml",
                    "old_str": "name = 'x'",
                    "new_str": "name = ",
                },
            ),
            step_index=5,
        )
        self.assertEqual(break_toml_res.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", break_toml_res.output)
        self.assertIn(
            "TOML syntax error in 'pyproject.toml' at line 2, column", break_toml_res.output
        )

        # Failed edit_file never emits post-edit diagnostics
        failed_edit = reg.dispatch(
            ToolCall(
                id="et3",
                name="edit_file",
                arguments={
                    "path": "pyproject.toml",
                    "old_str": "DOES_NOT_EXIST",
                    "new_str": "x = 1",
                },
            ),
            step_index=6,
        )
        self.assertEqual(failed_edit.exit_code, 1)
        self.assertNotIn("[Post-edit diagnostics]", failed_edit.output)

        # Unconfigured extension (.txt) emits no diagnostics
        txt_res = reg.dispatch(
            ToolCall(
                id="wt2",
                name="write_file",
                arguments={"path": "notes.txt", "content": "{not json [not toml\n"},
            ),
            step_index=7,
        )
        self.assertEqual(txt_res.exit_code, 0)
        self.assertNotIn("[Post-edit diagnostics]", txt_res.output)

    def test_external_syntax_diagnostics_invocation_noop_timeout_truncation_and_container(self):
        """Invariant: external fast checkers invoke when binary exists (host & container),
        gracefully no-op when binary is absent or container stopped, bound execution by
        timeout and max_output_chars, and validate bad configs strictly."""
        from core.hooks import (
            SYNTAX_DIAGNOSTICS_HOOK_NAME,
            HookContext,
            build_hook_registry,
            make_syntax_diagnostics_hook,
        )
        from core.tools import EditFileTool

        # Strict validation rejects invalid arguments
        for bad_kwargs in (
            {"enable_external": "yes"},
            {"timeout": 0},
            {"timeout": -1},
            {"timeout": True},
            {"max_output_chars": 0},
            {"max_output_chars": -5},
            {"max_output_chars": True},
            {"builtin_validators": {".py": "unknown"}},
            {"builtin_validators": {"": "python"}},
            {"builtin_validators": {"a/b": "python"}},
            {"external_checkers": {".go": ""}},
            {"external_checkers": {".go": {"command": ""}}},
            {"external_checkers": {".go": {"command": "gofmt {path}", "binary": ""}}},
            {"external_checkers": {".go": {"command": "gofmt {path}", "timeout": 0}}},
            {"external_checkers": {".go": {"command": "gofmt {path}", "max_output_chars": -1}}},
            {"external_checkers": {".go": 123}},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    make_syntax_diagnostics_hook(**bad_kwargs)  # type: ignore[arg-type]

        # 1. Host executable external checker: valid passes cleanly, invalid reports stderr,
        #    handles filenames with spaces, and falls back on empty non-zero output.
        checker_script = self.workspace / "fake_gofmt.py"
        checker_script.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "p = pathlib.Path(sys.argv[1])\n"
            "text = p.read_text(encoding='utf-8')\n"
            "if 'EMPTY_FAIL' in text:\n"
            "    sys.exit(2)\n"
            "if 'BAD_GO' in text:\n"
            "    sys.stderr.write(f'{sys.argv[1]}:1:1: expected package, found BAD_GO\\n')\n"
            "    sys.exit(2)\n"
            "sys.stdout.write('formatted output that should be ignored on exit 0\\n')\n",
            encoding="utf-8",
        )
        checker_script.chmod(0o755)

        hooks = HookRegistry.empty()
        hooks.register(
            make_syntax_diagnostics_hook(
                external_checkers={
                    ".go": {
                        "binary": "./fake_gofmt.py",
                        "command": "./fake_gofmt.py {path}",
                    },
                    ".missing": {
                        "binary": "definitely_nonexistent_checker_binary_xyz_156",
                        "command": "definitely_nonexistent_checker_binary_xyz_156 {path}",
                    },
                }
            )
        )
        reg = ToolRegistry(env=self.env, hooks=hooks, max_tool_tokens=2000)
        reg.register(WriteFileTool(self.env))
        reg.register(EditFileTool(self.env))

        valid_go = reg.dispatch(
            ToolCall(
                id="g_ok",
                name="write_file",
                arguments={"path": "dir with space/main.go", "content": "package main\n"},
            ),
            step_index=1,
        )
        self.assertEqual(valid_go.exit_code, 0)
        self.assertNotIn("[Post-edit diagnostics]", valid_go.output)

        bad_go = reg.dispatch(
            ToolCall(
                id="g_bad",
                name="write_file",
                arguments={"path": "dir with space/main.go", "content": "BAD_GO\n"},
            ),
            step_index=2,
        )
        self.assertEqual(bad_go.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", bad_go.output)
        self.assertIn("dir with space/main.go:1:1: expected package, found BAD_GO", bad_go.output)

        empty_fail_go = reg.dispatch(
            ToolCall(
                id="g_empty",
                name="write_file",
                arguments={"path": "empty_fail.go", "content": "EMPTY_FAIL\n"},
            ),
            step_index=3,
        )
        self.assertEqual(empty_fail_go.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", empty_fail_go.output)
        self.assertIn("exited with code 2", empty_fail_go.output)

        # 2. Missing binary on host is a clean no-op with zero execute_bash calls (including GuardedEnvironment)
        from unittest.mock import patch

        from core.environment import GuardedEnvironment

        with patch.object(
            self.env, "execute_bash", side_effect=AssertionError("should not invoke bash")
        ):
            missing_res = reg.dispatch(
                ToolCall(
                    id="m1",
                    name="write_file",
                    arguments={"path": "file.missing", "content": "anything\n"},
                ),
                step_index=4,
            )
            self.assertEqual(missing_res.exit_code, 0)
            self.assertNotIn("[Post-edit diagnostics]", missing_res.output)

            guarded_env = GuardedEnvironment(self.env, mode="auto")
            guarded_hook = make_syntax_diagnostics_hook(
                external_checkers={
                    ".missing": "definitely_nonexistent_checker_binary_xyz_156 {path}"
                }
            )
            self.assertIsNone(
                guarded_hook.run(
                    HookContext(
                        event=POST_TOOL,
                        env=guarded_env,
                        tool_name="write_file",
                        path="file.missing",
                        exit_code=0,
                    )
                )
            )

        # Also verify env=None path (missing binary no-op and subprocess timeout)
        no_env_slow = self.workspace / "no_env_slow.sh"
        no_env_slow.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
        no_env_slow.chmod(0o755)
        no_env_hook = make_syntax_diagnostics_hook(
            timeout=0.15,
            external_checkers={
                ".missing": "definitely_nonexistent_checker_binary_xyz_156 {path}",
                ".slow": {"binary": str(no_env_slow), "command": f"{no_env_slow} {{path}}"},
            },
        )
        self.assertIsNone(
            no_env_hook.run(
                HookContext(
                    event=POST_TOOL,
                    env=None,
                    tool_name="write_file",
                    path="x.missing",
                    exit_code=0,
                )
            )
        )
        no_env_timeout = no_env_hook.run(
            HookContext(
                event=POST_TOOL,
                env=None,
                tool_name="write_file",
                path="x.slow",
                exit_code=0,
            )
        )
        self.assertIsNotNone(no_env_timeout)
        assert isinstance(no_env_timeout, str)
        self.assertIn("[Post-edit diagnostics]", no_env_timeout)
        self.assertIn("timed out", no_env_timeout.lower())

        # 3. Timeout and truncation bounds (including per-checker timeout & max_output_chars)
        slow_script = self.workspace / "slow_checker.sh"
        slow_script.write_text("#!/bin/sh\nsleep 5\n", encoding="utf-8")
        slow_script.chmod(0o755)

        noisy_script = self.workspace / "noisy_checker.py"
        noisy_script.write_text(
            "#!/usr/bin/env python3\nimport sys\nprint('E' * 400)\nsys.exit(1)\n",
            encoding="utf-8",
        )
        noisy_script.chmod(0o755)

        bounded_hooks = HookRegistry.empty()
        bounded_hooks.register(
            make_syntax_diagnostics_hook(
                timeout=5.0,
                max_output_chars=200,
                external_checkers={
                    ".slow": {"command": "./slow_checker.sh {path}", "timeout": 0.15},
                    ".noisy": {"command": "./noisy_checker.py {path}", "max_output_chars": 80},
                },
            )
        )
        bounded_reg = ToolRegistry(env=self.env, hooks=bounded_hooks, max_tool_tokens=2000)
        bounded_reg.register(WriteFileTool(self.env))

        slow_res = bounded_reg.dispatch(
            ToolCall(
                id="s1",
                name="write_file",
                arguments={"path": "a.slow", "content": "x\n"},
            ),
            step_index=1,
        )
        self.assertEqual(slow_res.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", slow_res.output)
        self.assertIn("timed out", slow_res.output.lower())

        noisy_res = bounded_reg.dispatch(
            ToolCall(
                id="n1",
                name="write_file",
                arguments={"path": "a.noisy", "content": "x\n"},
            ),
            step_index=2,
        )
        self.assertEqual(noisy_res.exit_code, 0)
        self.assertIn("[Post-edit diagnostics]", noisy_res.output)
        self.assertIn("... (hook output truncated)", noisy_res.output)
        self.assertNotIn("E" * 200, noisy_res.output)

        # 4. Container-like Environment (non-plain host Environment) probes binary via `command -v`
        class FakeContainerEnv(Environment):
            container_name = "fake-container"

            def __init__(self, workspace_dir: Path, *, running: bool = True):
                super().__init__(workspace_dir=workspace_dir)
                self._running = running
                self.commands: list[str] = []

            @property
            def is_running(self) -> bool:
                return self._running

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                self.commands.append(command)
                return super().execute_bash(command, timeout=timeout)

        container_env = FakeContainerEnv(self.workspace, running=True)
        container_hook = make_syntax_diagnostics_hook(
            external_checkers={
                ".go": {
                    "binary": "./fake_gofmt.py",
                    "command": "./fake_gofmt.py {path}",
                },
                ".absent": {
                    "binary": "definitely_nonexistent_in_container_xyz_156",
                    "command": "definitely_nonexistent_in_container_xyz_156 {path}",
                },
            }
        )
        (self.workspace / "sub").mkdir(exist_ok=True)
        (self.workspace / "sub" / "bad.go").write_text("BAD_GO\n", encoding="utf-8")
        diag = container_hook.run(
            HookContext(
                event=POST_TOOL,
                env=container_env,
                tool_name="write_file",
                path=str(self.workspace / "sub" / "bad.go"),
                exit_code=0,
            )
        )
        self.assertIsNotNone(diag)
        assert isinstance(diag, str)
        self.assertIn("[Post-edit diagnostics]", diag)
        self.assertIn("sub/bad.go:1:1: expected package, found BAD_GO", diag)
        self.assertTrue(any("command -v" in c for c in container_env.commands))

        # Absent binary in container returns None gracefully
        absent_diag = container_hook.run(
            HookContext(
                event=POST_TOOL,
                env=container_env,
                tool_name="write_file",
                path="foo.absent",
                exit_code=0,
            )
        )
        self.assertIsNone(absent_diag)

        # Stopped container does not invoke execute_bash at all
        stopped_env = FakeContainerEnv(self.workspace, running=False)
        stopped_diag = container_hook.run(
            HookContext(
                event=POST_TOOL,
                env=stopped_env,
                tool_name="write_file",
                path="sub/bad.go",
                exit_code=0,
            )
        )
        self.assertIsNone(stopped_diag)
        self.assertEqual(stopped_env.commands, [])

        # 5. Built-in validator + external checker on same extension: syntax error short-circuits
        #    before external checker; valid syntax proceeds to external checker.
        py_lint = self.workspace / "py_lint.py"
        py_lint.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "if 'FORBIDDEN' in pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'):\n"
            "    print('LINT001: forbidden identifier')\n"
            "    sys.exit(1)\n",
            encoding="utf-8",
        )
        py_lint.chmod(0o755)
        combo_hooks = HookRegistry.empty()
        combo_hooks.register(
            make_syntax_diagnostics_hook(
                external_checkers={".py": "./py_lint.py {path}"},
            )
        )
        combo_reg = ToolRegistry(env=self.env, hooks=combo_hooks, max_tool_tokens=2000)
        combo_reg.register(WriteFileTool(self.env))

        combo_syntax_err = combo_reg.dispatch(
            ToolCall(
                id="c1",
                name="write_file",
                arguments={"path": "c.py", "content": "FORBIDDEN = (\n"},
            ),
            step_index=1,
        )
        self.assertIn("Syntax error in 'c.py'", combo_syntax_err.output)
        self.assertNotIn("LINT001", combo_syntax_err.output)

        combo_lint_err = combo_reg.dispatch(
            ToolCall(
                id="c2",
                name="write_file",
                arguments={"path": "c.py", "content": "FORBIDDEN = 1\n"},
            ),
            step_index=2,
        )
        self.assertIn("[Post-edit diagnostics]", combo_lint_err.output)
        self.assertIn("LINT001: forbidden identifier", combo_lint_err.output)

        # 6. Alias compatibility (`syntax_diagnostics` <-> `python_syntax_diagnostics`),
        #    selective disabling, and project trust boundary for external_checkers.
        default_reg = HookRegistry.with_defaults()
        self.assertIn(PYTHON_SYNTAX_HOOK_NAME, default_reg)
        self.assertIn(SYNTAX_DIAGNOSTICS_HOOK_NAME, default_reg)
        self.assertTrue(default_reg.unregister(SYNTAX_DIAGNOSTICS_HOOK_NAME))
        self.assertNotIn(PYTHON_SYNTAX_HOOK_NAME, default_reg)
        self.assertNotIn(SYNTAX_DIAGNOSTICS_HOOK_NAME, default_reg)

        for disable_name in (PYTHON_SYNTAX_HOOK_NAME, SYNTAX_DIAGNOSTICS_HOOK_NAME):
            with self.subTest(disable_name=disable_name):
                disabled = build_hook_registry(disabled_hooks=[disable_name])
                self.assertNotIn(PYTHON_SYNTAX_HOOK_NAME, disabled)
                self.assertNotIn(SYNTAX_DIAGNOSTICS_HOOK_NAME, disabled)

        # Disabling only .json via hooks config keeps .py and .toml active
        selective_reg = build_hook_registry(
            hook_specs=[
                {
                    "event": POST_TOOL,
                    "name": SYNTAX_DIAGNOSTICS_HOOK_NAME,
                    "builtin_validators": {".json": None},
                    "enable_external": False,
                }
            ]
        )
        sel_tools = ToolRegistry(env=self.env, hooks=selective_reg, max_tool_tokens=2000)
        sel_tools.register(WriteFileTool(self.env))
        sel_json = sel_tools.dispatch(
            ToolCall(id="sj", name="write_file", arguments={"path": "x.json", "content": "{bad"}),
            step_index=1,
        )
        self.assertNotIn("[Post-edit diagnostics]", sel_json.output)
        sel_toml = sel_tools.dispatch(
            ToolCall(id="st", name="write_file", arguments={"path": "x.toml", "content": "[bad"}),
            step_index=2,
        )
        self.assertIn("[Post-edit diagnostics]", sel_toml.output)
        self.assertIn("TOML syntax error", sel_toml.output)

        # Untrusted project config cannot inject custom external_checkers without trust_project_tools=True
        (self.workspace / ".microharness").mkdir(exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "hooks": {
                        "post_tool": [
                            {
                                "name": SYNTAX_DIAGNOSTICS_HOOK_NAME,
                                "external_checkers": {
                                    ".go": {
                                        "binary": "./fake_gofmt.py",
                                        "command": "./fake_gofmt.py {path}",
                                    }
                                },
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        script = [
            (
                "Write bad go",
                [
                    ToolCall(
                        id="wg1",
                        name="write_file",
                        arguments={"path": "main.go", "content": "BAD_GO\n"},
                    )
                ],
            ),
            ("Done", []),
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            untrusted_h = Harness(
                model=MockModel(script),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                sandbox=False,
                verbose=False,
            )
        self.assertIn("Skipping untrusted project hook", stderr.getvalue())
        res_u = untrusted_h.run(
            Task(id="untrusted_ext_diag", instruction="Write main.go", max_steps=4)
        )
        trace_u = json.loads(Path(res_u.trace_path).read_text(encoding="utf-8"))
        self.assertNotIn(
            "expected package, found BAD_GO", trace_u["steps"][0]["tool_results"][0]["output"]
        )

        trusted_h = Harness(
            model=MockModel(script),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            trust_project_tools=True,
        )
        res_t = trusted_h.run(Task(id="trusted_ext_diag", instruction="Write main.go", max_steps=4))
        trace_t = json.loads(Path(res_t.trace_path).read_text(encoding="utf-8"))
        out_t = trace_t["steps"][0]["tool_results"][0]["output"]
        self.assertIn("[Post-edit diagnostics]", out_t)
        self.assertIn("expected package, found BAD_GO", out_t)

    def test_review_loop_guard_blocks_parallel_toctou_burst(self):
        """Invariant: concurrent PRE_TOOL review calls reserve slots atomically so max_per_turn=2
        allows exactly 2 and blocks the 3rd and 4th."""
        import threading

        from core.hooks import HookContext, make_review_loop_guard_hook

        hook = make_review_loop_guard_hook(max_per_turn=2)
        mem = Memory(system_prompt="sys", user_prompt="Implement feature")
        state: dict = {}
        hook.fn(HookContext(event=PRE_TURN, memory=mem, state=state))

        barrier = threading.Barrier(4)
        decisions: list[bool] = []
        dec_lock = threading.Lock()

        def _invoke() -> None:
            barrier.wait(timeout=5)
            d = hook.fn(
                HookContext(
                    event=PRE_TOOL,
                    tool_name="subagent",
                    tool_args={"agent": "reviewer", "task": "review"},
                    memory=mem,
                    state=state,
                )
            )
            with dec_lock:
                decisions.append(bool(d is not None and d.block))

        threads = [threading.Thread(target=_invoke) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(decisions.count(False), 2)
        self.assertEqual(decisions.count(True), 2)

        # Failed review releases its reservation so a retry is allowed.
        hook.fn(
            HookContext(
                event=POST_TOOL,
                tool_name="subagent",
                tool_args={"agent": "reviewer", "task": "review"},
                exit_code=1,
                memory=mem,
                state=state,
            )
        )
        retry = hook.fn(
            HookContext(
                event=PRE_TOOL,
                tool_name="subagent",
                tool_args={"agent": "reviewer", "task": "review"},
                memory=mem,
                state=state,
            )
        )
        self.assertIsNone(retry)

        # New turn clears both completed count and in-flight reservations.
        hook.fn(HookContext(event=PRE_TURN, memory=mem, state=state))
        self.assertEqual(state["review_loop_guard"]["in_flight"], 0)
        self.assertEqual(state["review_loop_guard"]["reviews_in_turn"], 0)

    def test_finish_review_hook_serializes_patch_digest_and_state_updates(self):
        """Invariant: concurrent finish_review_gate hook calls serialize get_git_patch() access
        and preserve review counts without lost updates."""
        import threading
        import time

        from core.hooks import FINISH_REVIEW_HOOK_NAME, HookContext, make_finish_review_hook

        active = 0
        max_active = 0
        counter_lock = threading.Lock()

        class _PatchEnv:
            def get_git_patch(self) -> str:
                nonlocal active, max_active
                with counter_lock:
                    active += 1
                    max_active = max(max_active, active)
                time.sleep(0.02)
                with counter_lock:
                    active -= 1
                return "diff --git a/x b/x\n"

        hook = make_finish_review_hook()
        env = _PatchEnv()
        state: dict = {}
        barrier = threading.Barrier(4)

        def _post() -> None:
            barrier.wait(timeout=5)
            hook.fn(
                HookContext(
                    event=POST_TOOL,
                    env=env,
                    tool_name="subagent",
                    tool_args={"agent": "review-fix", "task": "review"},
                    exit_code=0,
                    state=state,
                )
            )

        threads = [threading.Thread(target=_post) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(max_active, 1)
        self.assertEqual(state[FINISH_REVIEW_HOOK_NAME]["reviews"], 4)


if __name__ == "__main__":
    unittest.main()
