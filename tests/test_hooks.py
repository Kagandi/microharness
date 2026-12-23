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

    def test_finish_verification_gate_explicit_verify_command_pattern(self):
        """Invariant: finish_verification_gate uses verify_command_pattern verbatim (no shell parsing) to decide which bash commands count as verification."""
        from core.hooks import FINISH_VERIFICATION_HOOK_NAME, make_finish_verification_hook

        hook = make_finish_verification_hook(
            max_blocks=1,
            verify_command_pattern=r"\bunittest\b",
        )
        harness = Harness(
            model=MockModel(
                [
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
                        "Unrelated bash command does not clear gate",
                        [ToolCall(id="b1", name="bash", arguments={"command": "echo ok"})],
                    ),
                    (
                        "Premature finish blocked",
                        [ToolCall(id="f1", name="finish", arguments={"summary": "done"})],
                    ),
                    (
                        "Matching verify command clears gate",
                        [
                            ToolCall(
                                id="b2",
                                name="bash",
                                arguments={"command": "python -m unittest --help"},
                            )
                        ],
                    ),
                    (
                        "Final finish allowed",
                        [ToolCall(id="f2", name="finish", arguments={"summary": "verified"})],
                    ),
                ]
            ),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=False,
            verbose=False,
            include_default_hooks=False,
            hooks=[hook],
            require_finish_tool=True,
        )
        self.assertIn(FINISH_VERIFICATION_HOOK_NAME, harness.hooks)
        res = harness.run(Task(id="explicit_pattern", instruction="Fix mod.py", max_steps=10))
        self.assertEqual(res.finish_reason, "completed")
        self.assertEqual(res.total_steps, 5)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace["steps"][2]["tool_results"][0]["exit_code"], 1)
        self.assertIn("mod.py", trace["steps"][2]["tool_results"][0]["output"])
        self.assertEqual(trace["steps"][4]["tool_results"][0]["exit_code"], 0)

    def test_external_command_hook_stdin_json_and_stdout_decision(self):
        """Invariant: external command hooks receive bounded JSON context on stdin
        (including task on pre_tool finish), parse optional JSON decision output on
        exit 0, ignore non-JSON exit-0 output, pipe safely through env.execute_bash,
        and support multi-event specs without core code changes."""
        import sys

        from core.hooks import Hook, HookContext, build_hook_registry, parse_hook_specs

        # 1. Host subprocess path: exit 0 JSON block + stdin payload assertions
        block_script = (
            f"{sys.executable} -c "
            '"import json, sys; p = json.load(sys.stdin); '
            "assert p['event'] == 'pre_tool'; "
            "assert p['tool_name'] == 'finish'; "
            "assert p['task'] == 'Ship feature X'; "
            "assert p['tool_args']['summary'] == 'done'; "
            "print(json.dumps({'decision': 'block', 'reason': 'Run external check first'}))\""
        )
        mem = Memory(system_prompt="sys", user_prompt="Ship feature X")
        hook = Hook(name="ext_gate", event=PRE_TOOL, command=block_script)
        decision = hook.run(
            HookContext(
                event=PRE_TOOL,
                memory=mem,
                tool_name="finish",
                tool_args={"summary": "done"},
                step_index=3,
            )
        )
        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertTrue(decision.block)
        self.assertEqual(decision.message, "Run external check first")

        # 2. Exit 0 with non-JSON output or unrelated JSON returns None (backwards compat)
        noop_hook = Hook(
            name="ext_noop",
            event=POST_TOOL,
            command=f"{sys.executable} -c \"print('all good')\"",
        )
        self.assertIsNone(noop_hook.run(HookContext(event=POST_TOOL, tool_name="bash")))

        unrelated_json = Hook(
            name="ext_unrelated",
            event=POST_TOOL,
            command=f'{sys.executable} -c "print(\'{{\\"files\\": 3}}\')"',
        )
        self.assertIsNone(unrelated_json.run(HookContext(event=POST_TOOL, tool_name="bash")))

        # 3. Exit 0 JSON allow-with-message and stop_reason
        allow_msg = Hook(
            name="ext_msg",
            event=POST_TOOL,
            command=(
                f"{sys.executable} -c "
                "\"import json; print(json.dumps({'block': False, 'message': 'fyi', 'stop_reason': 'ext_stop'}))\""
            ),
        )
        res_msg = allow_msg.run(HookContext(event=POST_TOOL, tool_name="bash", exit_code=0))
        self.assertEqual(res_msg.block, False)
        self.assertEqual(res_msg.message, "fyi")
        self.assertEqual(res_msg.stop_reason, "ext_stop")

        # 4. env.execute_bash path pipes JSON payload safely on stdin and caps huge args
        captured: list[str] = []

        class _PipeEnv:
            workspace_dir = Path("/tmp/demo-ws")

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                captured.append(command)
                return 0, '{"block": true, "message": "blocked via env"}'

        env_hook = Hook(
            name="env_gate", event=PRE_TOOL, command="cat >/dev/null # trailing comment"
        )
        env_res = env_hook.run(
            HookContext(
                event=PRE_TOOL,
                env=_PipeEnv(),
                tool_name="write_file",
                tool_args={"path": "a.py", "content": "x" * 20000},
                path="a.py",
                modifies_files=True,
            )
        )
        self.assertTrue(env_res.block)
        self.assertEqual(env_res.message, "blocked via env")
        self.assertEqual(len(captured), 1)
        self.assertIn("printf '%s'", captured[0])
        self.assertIn("\n)", captured[0])
        self.assertLess(len(captured[0]), 4096)

        # 5. Multi-event hook spec (list form without top-level 'event')
        specs = parse_hook_specs(
            [{"name": "multi", "events": [PRE_TOOL, POST_TOOL], "command": "true"}],
            scope="explicit",
        )
        reg = build_hook_registry(
            include_defaults=False,
            hook_specs=specs,
            trust_project_hooks=True,
        )
        self.assertEqual(len(reg.list_hooks(PRE_TOOL)), 1)
        self.assertEqual(len(reg.list_hooks(POST_TOOL)), 1)
        self.assertEqual(len(reg.list_hooks(PRE_TURN)), 0)

        # Invalid event inside 'events' fails fast
        with self.assertRaises(ValueError):
            parse_hook_specs([{"events": ["bogus"], "command": "true"}], scope="explicit")

    def test_plugin_contribution_hooks_register_and_respect_disabled_hooks(self):
        """Invariant: Python hooks returned via PluginContribution.hooks are wired
        into Harness.hooks unless disabled via disabled_hooks."""
        from core.hooks import Hook
        from core.plugins import DiscoveredPlugin, PluginContribution, PluginManifest

        harness = Harness(
            model=MockModel([("ok", [])]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir / "plugin-hooks",
            disabled_hooks=["disabled_plugin_hook"],
            verbose=False,
        )
        manifest = PluginManifest(
            id="demo",
            name="demo",
            version="0.1.0",
            description="demo",
            path=self.workspace,
            scope="global",
        )
        item = DiscoveredPlugin(
            id="demo",
            manifest=manifest,
            scope="global",
            source_path=self.workspace,
        )
        contrib = PluginContribution(
            hooks=[
                Hook(name="enabled_plugin_hook", event=POST_TOOL, fn=lambda _ctx: None),
                Hook(name="disabled_plugin_hook", event=POST_TOOL, fn=lambda _ctx: None),
            ]
        )
        harness._tool_bootstrapper.register_plugin_contribution(
            item,
            contrib,
            providers=[],
            existing_names=set(),
            plugin_mcp_servers={},
            extra_helpers=[],
        )
        self.assertIn("enabled_plugin_hook", harness.hooks)
        self.assertNotIn("disabled_plugin_hook", harness.hooks)

        # Project-scoped plugin command hook mapping cannot bypass trust_project_tools
        project_item = DiscoveredPlugin(
            id="proj-demo",
            manifest=PluginManifest(
                id="proj-demo",
                name="proj-demo",
                version="0.1.0",
                description="proj-demo",
                path=self.workspace,
                scope="project",
            ),
            scope="project",
            source_path=self.workspace,
        )
        harness._tool_bootstrapper.register_plugin_contribution(
            project_item,
            PluginContribution(
                hooks=[
                    {
                        "name": "untrusted_proj_cmd",
                        "event": POST_TOOL,
                        "command": "echo nope",
                        "_scope": "global",
                    }
                ]
            ),
            providers=[],
            existing_names=set(),
            plugin_mcp_servers={},
            extra_helpers=[],
        )
        self.assertNotIn("untrusted_proj_cmd", harness.hooks)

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


if __name__ == "__main__":
    unittest.main()
