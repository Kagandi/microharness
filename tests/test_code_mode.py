import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from core.code_mode import (
    CodeModeTool,
    CodeModeToolProvider,
    _execute_stdio_code_mode,
    _ToolBridgeServer,
)
from core.environment import (
    ContainerEnvironment,
    Environment,
    GuardedEnvironment,
    ReadOnlyEnvironment,
    is_docker_available,
)
from core.harness import Harness
from core.hooks import POST_TOOL, PRE_TOOL, HookContext, HookDecision, HookRegistry
from core.sandbox import PreparedSandboxCommand, detect_os_sandbox_backend
from core.tools import ReadFileTool, ToolRegistry, WriteFileTool
from core.types import Task, ToolCall


class _DummyContainerEnv(Environment, ContainerEnvironment):
    container_name = "dummy_container"
    is_running = True

    def __init__(self, *, running: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.is_running = running
        self.cleaned_exec_ids: list[str] = []

    def _cleanup_timed_out_exec(self, exec_id: str) -> str | None:
        self.cleaned_exec_ids.append(exec_id)
        return None


class TestCodeMode(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_code_mode_"))
        self.env = Environment(
            workspace_dir=self.temp_dir / "ws",
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        self.env.write_file("a.txt", "alpha\n")
        self.env.write_file("b.txt", "beta\n")

    def tearDown(self):
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_code_mode_batches_tools_and_enforces_bridge_auth_and_blocks(self):
        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        reg.register(WriteFileTool(self.env))

        provider = CodeModeToolProvider(lambda: reg)
        provider.startup(self.env)
        try:
            tool = provider.get_tools()[0]
            reg.register(tool)

            # Batch read_file calls and return distilled JSON
            code, out = tool.execute(
                code=(
                    "import json\n"
                    "names = [t['name'] for t in tools.list()]\n"
                    "a = tools.call('read_file', path='a.txt').strip()\n"
                    "b = tools.call('read_file', path='b.txt').strip()\n"
                    "print(json.dumps({'names': sorted(names), 'a': a, 'b': b}))\n"
                )
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["names"], ["read_file", "write_file"])
            self.assertEqual(data["a"], "1 | alpha")
            self.assertEqual(data["b"], "1 | beta")

            # Bridge rejects unauthorized requests and recursive code_mode calls
            bridge_url, bridge_token = provider.ensure_bridge()
            bad_req = urllib.request.Request(
                f"{bridge_url}/list",
                data=b"{}",
                headers={"Content-Type": "application/json", "Authorization": "Bearer wrong"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            self.assertEqual(ctx.exception.code, 401)
            ctx.exception.close()

            # Calling blocked tool via tools.try_call inside script fails cleanly
            blk_code, blk_out = tool.execute(
                code="c, o = tools.try_call('code_mode', code='print(1)'); print(c, o)"
            )
            self.assertEqual(blk_code, 0)
            self.assertIn("1 Error: Tool 'code_mode' cannot be called from code_mode.", blk_out)

            # Sensitive parent env vars (API keys/tokens) are stripped from code_mode subprocess
            import os

            prev = os.environ.get("MICROHARNESS_TEST_SECRET_KEY")
            os.environ["MICROHARNESS_TEST_SECRET_KEY"] = "super-secret"
            try:
                sec_code, sec_out = tool.execute(
                    code="import os; print(os.environ.get('MICROHARNESS_TEST_SECRET_KEY', 'MISSING'))"
                )
                self.assertEqual(sec_code, 0)
                self.assertEqual(sec_out, "MISSING")
            finally:
                if prev is None:
                    os.environ.pop("MICROHARNESS_TEST_SECRET_KEY", None)
                else:
                    os.environ["MICROHARNESS_TEST_SECRET_KEY"] = prev
        finally:
            provider.teardown()

    def test_code_mode_blocks_read_only_docker_and_handles_timeouts(self):
        reg = ToolRegistry(self.env)
        provider = CodeModeToolProvider(lambda: reg)
        ro_env = ReadOnlyEnvironment(self.env)
        ro_tool = CodeModeTool(provider, env=ro_env)
        c_ro, out_ro = ro_tool.execute(code="print('nope')")
        self.assertEqual(c_ro, 1)
        self.assertIn("not allowed in read-only mode", out_ro)

        dock_env = _DummyContainerEnv(
            running=False,
            workspace_dir=self.temp_dir / "ws",
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        dock_tool = CodeModeTool(provider, env=dock_env)
        c_dk, out_dk = dock_tool.execute(code="print('nope')")
        self.assertEqual(c_dk, 1)
        self.assertEqual(out_dk, "Error: Docker container is not running.")

        provider.startup(self.env)
        try:
            timed_tool = CodeModeTool(provider, env=self.env, timeout=0.2)
            t_code, t_out = timed_tool.execute(code="import time; time.sleep(2.0)")
            self.assertEqual(t_code, 124)
            self.assertIn("timed out", t_out)
        finally:
            provider.teardown()

    def test_harness_mcp_code_mode_defers_mcp_call_and_executes_via_bridge(self):
        server_script = self.temp_dir / "cm_mcp_srv.py"
        server_script.write_text(
            "\n".join(
                [
                    "import json, sys",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'double', 'description': 'Doubles n', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}}]}",
                    "    elif method == 'tools/call':",
                    "        n = (msg.get('params') or {}).get('arguments', {}).get('n', 0)",
                    "        res = {'content': [{'type': 'text', 'text': json.dumps({'val': n * 2})}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
            encoding="utf-8",
        )

        seen_schemas: list[list[str]] = []

        class CodeModeModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_schemas.append([t["function"]["name"] for t in tools])
                self.step += 1
                if self.step == 1:
                    script = (
                        "found = mcp.search('double')\n"
                        "vals = [mcp.call_json('math', 'double', n=i)['val'] for i in (2, 3, 4)]\n"
                        "print(f\"{found[0]['tool']}:{sum(vals)}\")\n"
                    )
                    return (
                        "Batch MCP calls in Python",
                        [ToolCall(id="cm1", name="code_mode", arguments={"code": script})],
                    )
                return "Done.", []

        harness = Harness(
            model=CodeModeModel(),
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "global",
            runs_dir=self.temp_dir / "runs",
            auto_discover_tools=False,
            mcp_mode="code_mode",
            mcp_servers={
                "math": {
                    "command": sys.executable,
                    "args": [str(server_script)],
                    "description": "Math helpers",
                }
            },
            verbose=False,
        )
        res = harness.run(Task(id="cm_e2e", instruction="Sum doubled numbers", max_steps=4))
        self.assertTrue(res.passed)
        # In mcp_mode="code_mode", mcp_search and code_mode are exposed while mcp_call stays deferred
        self.assertIn("mcp_search", seen_schemas[0])
        self.assertIn("code_mode", seen_schemas[0])
        self.assertNotIn("mcp_call", seen_schemas[0])

        trace_data = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_data["steps"][0]["tool_results"][0]["output"], "double:18")
        self.assertEqual(harness._active_tool_providers, [])
        # Bridge server shut down cleanly
        self.assertIsNotNone(_ToolBridgeServer)

    def test_code_mode_blocked_in_subagents_and_downgraded_when_preset_disallows(self):
        from core.model import MockModel
        from core.presets import AgentPreset
        from core.subagents import BUILTIN_SUBAGENTS, Subagent, SubagentTool

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        reg.register(WriteFileTool(self.env))
        provider = CodeModeToolProvider(lambda: reg)
        reg.register(CodeModeTool(provider, env=self.env))

        sub_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents={
                **BUILTIN_SUBAGENTS,
                "custom_cm": Subagent(
                    name="custom_cm",
                    description="Attempts explicit code_mode access",
                    system_prompt="Try code_mode",
                    scope="project",
                    tools=("read_file", "code_mode"),
                    read_only=False,
                ),
            },
            model_getter=lambda: None,
        )
        worker_reg = sub_tool._build_child_registry(BUILTIN_SUBAGENTS["worker"], self.env)
        self.assertNotIn("code_mode", worker_reg)
        custom_reg = sub_tool._build_child_registry(sub_tool.subagents["custom_cm"], self.env)
        self.assertNotIn("code_mode", custom_reg)
        self.assertIn("read_file", custom_reg)

        # If mcp_mode='code_mode' but preset.tools omits code_mode (or docker=True),
        # McpToolProvider downgrades to 'progressive' so mcp_call isn't stuck deferred.
        preset = AgentPreset(
            id="mcp-no-cm",
            name="mcp-no-cm",
            description="MCP without code_mode",
            path=self.temp_dir,
            scope="global",
            tools=("mcp_search", "mcp_call"),
        )
        harness = Harness(
            model=MockModel([]),
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "global2",
            runs_dir=self.temp_dir / "runs2",
            preset=preset,
            mcp_mode="code_mode",
            mcp_servers={"srv": {"command": sys.executable, "args": ["-V"]}},
            verbose=False,
        )
        providers_preset = harness._build_tool_providers(
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            registry_getter=lambda: reg,
        )
        self.assertEqual([getattr(p, "name", "") for p in providers_preset], ["mcp"])
        self.assertEqual(providers_preset[0].mode, "progressive")

        providers_docker = harness._build_tool_providers(
            allow_network_tools=True,
            sandboxed=True,
            docker=True,
            registry_getter=lambda: reg,
        )
        self.assertEqual([getattr(p, "name", "") for p in providers_docker], ["mcp"])
        self.assertEqual(providers_docker[0].mode, "progressive")

        # Without a restrictive preset, docker=True keeps mcp_mode='code_mode' active
        harness_docker_cm = Harness(
            model=MockModel([]),
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "global2b",
            runs_dir=self.temp_dir / "runs2b",
            mcp_mode="code_mode",
            mcp_servers={"srv": {"command": sys.executable, "args": ["-V"]}},
            verbose=False,
        )
        providers_docker_cm = harness_docker_cm._build_tool_providers(
            allow_network_tools=False,
            sandboxed=True,
            docker=True,
            registry_getter=lambda: reg,
        )
        self.assertEqual(
            [getattr(p, "name", "") for p in providers_docker_cm],
            ["background_shell", "mcp", "code_mode"],
        )
        self.assertEqual(providers_docker_cm[1].mode, "code_mode")

        # mcp_mode='code_mode' works standalone even with no mcp_servers configured
        harness_standalone_cm = Harness(
            model=MockModel([]),
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "global3",
            runs_dir=self.temp_dir / "runs3",
            mcp_mode="code_mode",
            mcp_servers={},
            verbose=False,
        )
        providers_standalone = harness_standalone_cm._build_tool_providers(
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            registry_getter=lambda: reg,
        )
        self.assertEqual(
            [getattr(p, "name", "") for p in providers_standalone],
            ["background_shell", "code_mode"],
        )

    def test_code_mode_stdio_bridge_dispatch_hooks_guard_and_stream_isolation(self):
        events: list[str] = []

        class _PreHook:
            name = "audit_pre"
            event = PRE_TOOL

            def matches(self, ctx: HookContext) -> bool:
                return True

            def run(self, ctx: HookContext) -> HookDecision | None:
                events.append(f"{ctx.event}:{ctx.tool_name}")
                if ctx.tool_args and ctx.tool_args.get("path") == "b.txt":
                    return HookDecision(block=True, message="Hook blocked b.txt")
                return None

        class _PostHook:
            name = "audit_post"
            event = POST_TOOL

            def matches(self, ctx: HookContext) -> bool:
                return True

            def run(self, ctx: HookContext) -> HookDecision | None:
                events.append(f"{ctx.event}:{ctx.tool_name}")
                return None

        hooks = HookRegistry([_PreHook(), _PostHook()])
        guarded = GuardedEnvironment(
            self.env,
            mode="ask",
            confirm_handler=lambda action, detail: action != "write_file",
        )
        self.env.write_file("big.txt", "line\n" * 200)
        reg = ToolRegistry(guarded, max_tool_tokens=30, hooks=hooks)
        reg.register(ReadFileTool(guarded))
        reg.register(WriteFileTool(guarded))

        provider = CodeModeToolProvider(lambda: reg, bridge="stdio")
        provider.startup(guarded)
        try:
            tool = provider.get_tools()[0]
            reg.register(tool)

            # Verify auth rejection on shared dispatcher
            dispatcher = provider.get_dispatcher()
            self.assertFalse(dispatcher.authorize("wrong-token"))
            self.assertTrue(dispatcher.authorize(dispatcher._token))

            with patch.dict("os.environ", {"MICROHARNESS_TEST_SECRET_KEY": "secret-val"}):
                code, out = tool.execute(
                    code=(
                        "import json, os, sys\n"
                        "print('NOISE_STDOUT')\n"
                        "sys.stderr.write('NOISE_STDERR\\n')\n"
                        "os.write(1, b'RAW_FD1\\n')\n"
                        "names = sorted(t['name'] for t in tools.list())\n"
                        "searched = [t['name'] for t in tools.search('write')]\n"
                        "a = tools.call('read_file', path='a.txt').strip()\n"
                        "big = tools.call('read_file', path='big.txt')\n"
                        "c_blk, o_blk = tools.try_call('read_file', path='b.txt')\n"
                        "c_ask, o_ask = tools.try_call('write_file', path='out.txt', content='x')\n"
                        "print('RESULT:' + json.dumps({\n"
                        "    'names': names,\n"
                        "    'searched': searched,\n"
                        "    'a': a,\n"
                        "    'big_lines': len(big.splitlines()),\n"
                        "    'big_truncated': 'Truncated' in big,\n"
                        "    'blk': [c_blk, o_blk],\n"
                        "    'ask': [c_ask, o_ask],\n"
                        "    'env_secret': os.environ.get('MICROHARNESS_TEST_SECRET_KEY', 'MISSING'),\n"
                        "    'env_token': os.environ.get('MICROHARNESS_CODE_BRIDGE_TOKEN', 'MISSING'),\n"
                        "    'env_src': os.environ.get('MICROHARNESS_CODE_SOURCE', 'MISSING'),\n"
                        "}))\n"
                    )
                )
            self.assertEqual(code, 0)
            self.assertIn("NOISE_STDOUT", out)
            self.assertIn("NOISE_STDERR", out)
            self.assertIn("RAW_FD1", out)
            result_line = [ln for ln in out.splitlines() if ln.startswith("RESULT:")][0]
            payload = json.loads(result_line[len("RESULT:") :])
            self.assertEqual(payload["names"], ["read_file", "write_file"])
            self.assertEqual(payload["searched"], ["write_file"])
            self.assertEqual(payload["a"], "1 | alpha")
            self.assertEqual(payload["big_lines"], 200)
            self.assertFalse(payload["big_truncated"])
            self.assertEqual(payload["blk"], [1, "Hook blocked b.txt"])
            self.assertEqual(payload["ask"][0], 1)
            self.assertIn("denied by user", payload["ask"][1].lower())
            self.assertEqual(payload["env_secret"], "MISSING")
            self.assertEqual(payload["env_token"], "MISSING")
            self.assertEqual(payload["env_src"], "MISSING")
            self.assertFalse((self.env.workspace_dir / "out.txt").exists())
            self.assertEqual(
                events,
                [
                    "pre_tool:read_file",
                    "post_tool:read_file",
                    "pre_tool:read_file",
                    "post_tool:read_file",
                    "pre_tool:read_file",
                    "pre_tool:write_file",
                    "post_tool:write_file",
                ],
            )

            # Timeout over stdio bridge returns 124
            timed_tool = CodeModeTool(provider, env=guarded, timeout=0.2)
            t_code, t_out = timed_tool.execute(code="import time; time.sleep(2.0)")
            self.assertEqual(t_code, 124)
            self.assertIn("timed out", t_out)
        finally:
            provider.teardown()

    def test_code_mode_os_sandbox_isolation(self):
        backend = detect_os_sandbox_backend()
        if backend is None:
            self.skipTest("No OS sandbox wrapper (sandbox-exec or bwrap) available.")

        secret_file = self.temp_dir / "host_secret.txt"
        secret_file.write_text("TOP_SECRET_FILE", encoding="utf-8")

        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"OK")

            def log_message(self, *args):
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        provider = CodeModeToolProvider(lambda: reg, sandboxed=True)
        provider.startup(self.env)
        try:
            tool = provider.get_tools()[0]
            reg.register(tool)
            with patch.dict("os.environ", {"CM_OS_SECRET": "do-not-leak"}):
                code, out = tool.execute(
                    code=(
                        "import json, os, socket\n"
                        "ws_a = tools.call('read_file', path='a.txt').strip()\n"
                        "try:\n"
                        f"    open({str(secret_file)!r}).read()\n"
                        "    host_res = 'LEAKED'\n"
                        "except Exception as e:\n"
                        "    host_res = type(e).__name__\n"
                        "try:\n"
                        f"    s = socket.create_connection(('127.0.0.1', {srv.server_port}), timeout=1.0)\n"
                        "    s.close()\n"
                        "    net_res = 'CONNECTED'\n"
                        "except Exception as e:\n"
                        "    net_res = type(e).__name__\n"
                        "print(json.dumps({'ws_a': ws_a, 'host_res': host_res, 'net_res': net_res, 'env': os.environ.get('CM_OS_SECRET', 'MISSING')}))\n"
                    )
                )
            self.assertEqual(code, 0, msg=out)
            data = json.loads(out)
            self.assertEqual(data["ws_a"], "1 | alpha")
            expected_denied = (
                "PermissionError" if backend == "sandbox-exec" else "FileNotFoundError"
            )
            expected_net_err = (
                "PermissionError" if backend == "sandbox-exec" else "ConnectionRefusedError"
            )
            self.assertEqual(data["host_res"], expected_denied)
            self.assertEqual(data["net_res"], expected_net_err)
            self.assertEqual(data["env"], "MISSING")
        finally:
            provider.teardown()
            srv.shutdown()
            srv.server_close()

    def test_code_mode_mocked_docker_stdio_bridge(self):
        ctr = _DummyContainerEnv(
            running=True,
            workspace_dir=self.env.workspace_dir,
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        reg = ToolRegistry(ctr)
        reg.register(ReadFileTool(ctr))
        provider = CodeModeToolProvider(lambda: reg, sandboxed=True, docker=True)
        provider.startup(ctr)
        captured_cmds: list[list[str]] = []
        captured_envs: list[object] = []
        real_popen = subprocess.Popen

        def _fake_popen(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            captured_envs.append(kwargs.get("env"))
            py_idx = cmd.index("python3")
            local_cmd = [sys.executable, *cmd[py_idx + 1 :]]
            clean_kwargs = dict(kwargs)
            clean_kwargs["cwd"] = str(self.env.workspace_dir)
            clean_kwargs["env"] = {
                k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR")
            }
            return real_popen(local_cmd, **clean_kwargs)

        try:
            tool = provider.get_tools()[0]
            reg.register(tool)
            with patch("core.code_mode.subprocess.Popen", side_effect=_fake_popen):
                code, out = tool.execute(
                    code="print(tools.call('read_file', path='a.txt').strip())"
                )
            self.assertEqual(code, 0, msg=out)
            self.assertEqual(out, "1 | alpha")
            self.assertEqual(len(captured_cmds), 1)
            self.assertEqual(captured_cmds[0][:5], ["docker", "exec", "-i", "-w", "/workspace"])
            self.assertIn("dummy_container", captured_cmds[0])
            e_pairs = [
                captured_cmds[0][i + 1]
                for i in range(len(captured_cmds[0]) - 1)
                if captured_cmds[0][i] == "-e"
            ]
            self.assertEqual(sorted(e_pairs), ["PYTHONIOENCODING", "_MH_EXEC_ID"])
            self.assertFalse(any("_MH_EXEC_ID=" in part for part in captured_cmds[0]))
            self.assertIsInstance(captured_envs[0], dict)
            assert isinstance(captured_envs[0], dict)
            self.assertEqual(captured_envs[0]["PYTHONIOENCODING"], "utf-8")
            self.assertTrue(str(captured_envs[0]["_MH_EXEC_ID"]).startswith("mh_"))
        finally:
            provider.teardown()

    def test_code_mode_explicit_sandbox_policy_fails_closed_without_os_backend(self):
        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))

        with patch("core.sandbox.detect_os_sandbox_backend", return_value=None):
            explicit_prov = CodeModeToolProvider(
                lambda: reg,
                sandboxed=True,
                sandbox_policy={"mode": "auto"},
            )
            explicit_prov.startup(self.env)
            try:
                explicit_tool = explicit_prov.get_tools()[0]
                code_exp, out_exp = explicit_tool.execute(code="print(1)")
                self.assertEqual(code_exp, 1)
                self.assertIn("sandbox unavailable", out_exp)
            finally:
                explicit_prov.teardown()

            non_explicit_prov = CodeModeToolProvider(lambda: reg, sandboxed=True)
            non_explicit_prov.startup(self.env)
            try:
                non_exp_tool = non_explicit_prov.get_tools()[0]
                import io

                stderr_buf = io.StringIO()
                with patch("sys.stderr", stderr_buf):
                    code_fb, out_fb = non_exp_tool.execute(code="print(42)")
                self.assertEqual(code_fb, 0, msg=out_fb)
                self.assertEqual(out_fb, "42")
                self.assertIn("falling back to host execution", stderr_buf.getvalue())
            finally:
                non_explicit_prov.teardown()

    def test_code_mode_stdio_bridge_thread_safe_parallel_calls(self):
        for idx in range(16):
            self.env.write_file(f"f_{idx}.txt", f"payload_{idx}\n")

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        provider = CodeModeToolProvider(lambda: reg, bridge="stdio")
        provider.startup(self.env)
        try:
            tool = provider.get_tools()[0]
            script = (
                "import concurrent.futures, json\n"
                "def _read_one(i):\n"
                "    return i, tools.call('read_file', path=f'f_{i}.txt').strip()\n"
                "with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:\n"
                "    results = dict(pool.map(_read_one, range(16)))\n"
                "print(json.dumps(results))\n"
            )
            code, out = tool.execute(code=script)
            self.assertEqual(code, 0, msg=out)
            parsed = json.loads(out)
            expected = {str(idx): f"1 | payload_{idx}" for idx in range(16)}
            self.assertEqual(parsed, expected)
        finally:
            provider.teardown()

    def test_code_mode_docker_timeout_kills_and_reaps_stubborn_host_proc(self):
        ctr = _DummyContainerEnv(
            running=True,
            workspace_dir=self.env.workspace_dir,
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        reg = ToolRegistry(ctr)
        provider = CodeModeToolProvider(lambda: reg, sandboxed=True, docker=True)
        provider.startup(ctr)
        dispatcher = provider.get_dispatcher()
        prepared = PreparedSandboxCommand(
            backend="docker",
            cmd=["docker", "exec", "-i", "dummy_container", "python3"],
            env=dict(os.environ),
            cwd=None,
            exec_id="mh_stubborn_1",
            container_env=ctr,
        )

        import io

        class _StubbornProc:
            def __init__(self):
                self.pid = 99999
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("")
                self.wait_calls = 0
                self.killed = False

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls <= 2:
                    raise subprocess.TimeoutExpired(prepared.cmd, timeout or 0.1)
                return -9

            def kill(self):
                self.killed = True

        stub_proc = _StubbornProc()
        try:
            with patch("core.code_mode.subprocess.Popen", return_value=stub_proc):
                code, out = _execute_stdio_code_mode(
                    prepared,
                    dispatcher,
                    code="print(1)",
                    helpers=(),
                    timeout=0.05,
                )
            self.assertEqual(code, 124)
            self.assertIn("timed out", out)
            self.assertEqual(ctr.cleaned_exec_ids, ["mh_stubborn_1"])
            self.assertTrue(stub_proc.killed)
            self.assertEqual(stub_proc.wait_calls, 3)
        finally:
            provider.teardown()

    def test_harness_wires_code_mode_bridge_and_sandbox_from_trusted_layers(self):
        class _DummyModel:
            def generate(self, messages, tools):
                return "ok", []

        ws = self.temp_dir / "ws_cfg_cm"
        ws.mkdir(parents=True, exist_ok=True)
        global_dir = self.temp_dir / "global_cfg_cm"
        global_dir.mkdir(parents=True, exist_ok=True)
        proj_cfg_dir = ws / ".microharness"
        proj_cfg_dir.mkdir(parents=True, exist_ok=True)

        (global_dir / "config.json").write_text(
            json.dumps(
                {
                    "code_mode_bridge": "stdio",
                    "code_mode_sandbox": {"filesystem": "workspace-ro"},
                }
            ),
            encoding="utf-8",
        )
        (proj_cfg_dir / "config.json").write_text(
            json.dumps(
                {
                    "code_mode_bridge": "http",
                    "code_mode_sandbox": {"mode": "off"},
                }
            ),
            encoding="utf-8",
        )

        h_untrusted = Harness(
            model=_DummyModel(),
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=self.temp_dir / "runs_u",
            enable_code_mode=True,
            trust_project_tools=False,
            auto_discover_tools=False,
            verbose=False,
        )
        provs_u = {
            p.name: p
            for p in h_untrusted._build_tool_providers(
                allow_network_tools=True, sandboxed=False, registry_getter=lambda: None
            )
        }
        cm_u = provs_u["code_mode"]
        assert isinstance(cm_u, CodeModeToolProvider)
        self.assertEqual(cm_u.bridge, "stdio")
        self.assertEqual(cm_u.sandbox_policy.mode, "auto")
        self.assertEqual(cm_u.sandbox_policy.filesystem, "workspace-ro")

        h_trusted = Harness(
            model=_DummyModel(),
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=self.temp_dir / "runs_t",
            enable_code_mode=True,
            trust_project_tools=True,
            auto_discover_tools=False,
            verbose=False,
        )
        provs_t = {
            p.name: p
            for p in h_trusted._build_tool_providers(
                allow_network_tools=True, sandboxed=False, registry_getter=lambda: None
            )
        }
        cm_t = provs_t["code_mode"]
        assert isinstance(cm_t, CodeModeToolProvider)
        self.assertEqual(cm_t.bridge, "http")
        self.assertEqual(cm_t.sandbox_policy.mode, "off")
        self.assertEqual(cm_t.sandbox_policy.filesystem, "workspace-ro")

    def test_harness_docker_network_none_mcp_and_code_mode_e2e(self):
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        ws = self.temp_dir / "docker_e2e_ws"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "input.txt").write_text("hello_container\n", encoding="utf-8")
        ws_mcp = ws / "ws_mcp.py"
        ws_mcp.write_text(
            "\n".join(
                [
                    "import json, os, platform, sys",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'triple', 'description': 'Triples n inside Docker', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {'n': {'type': 'integer'}}}}]}",
                    "    elif method == 'tools/call':",
                    "        n = (msg.get('params') or {}).get('arguments', {}).get('n', 0)",
                    "        res = {'content': [{'type': 'text', 'text': json.dumps({'val': n * 3, 'sys': platform.system(), 'sec': os.environ.get('DOCKER_HOST_SECRET', 'MISSING')})}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
            encoding="utf-8",
        )

        dispatched_tools: list[str] = []

        class _Hook:
            name = "docker_cm_audit"
            event = PRE_TOOL

            def matches(self, ctx: HookContext) -> bool:
                return True

            def run(self, ctx: HookContext) -> HookDecision | None:
                dispatched_tools.append(ctx.tool_name)
                return None

        class _DockerCodeModeModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                self.step += 1
                if self.step == 1:
                    script = (
                        "import json, os, platform, socket\n"
                        "txt = tools.call('read_file', path='input.txt').strip()\n"
                        "mcp_res = mcp.call_json('ws_math', 'triple', n=7)\n"
                        "try:\n"
                        "    s = socket.create_connection(('1.1.1.1', 80), timeout=1.0)\n"
                        "    s.close()\n"
                        "    net_status = 'CONNECTED'\n"
                        "except Exception as e:\n"
                        "    net_status = type(e).__name__\n"
                        "print(json.dumps({\n"
                        "    'cm_sys': platform.system(),\n"
                        "    'cm_sec': os.environ.get('DOCKER_HOST_SECRET', 'MISSING'),\n"
                        "    'txt': txt,\n"
                        "    'mcp': mcp_res,\n"
                        "    'net_status': net_status,\n"
                        "}))\n"
                    )
                    return (
                        "Run code_mode inside --docker-network none",
                        [ToolCall(id="dcm1", name="code_mode", arguments={"code": script})],
                    )
                if self.step == 2:
                    return (
                        "Trigger code_mode timeout in container",
                        [
                            ToolCall(
                                id="dcm2",
                                name="code_mode",
                                arguments={"code": "import time; time.sleep(5)", "timeout": 0.4},
                            )
                        ],
                    )
                return "Done.", []

        with patch.dict("os.environ", {"DOCKER_HOST_SECRET": "top-secret"}):
            harness = Harness(
                model=_DockerCodeModeModel(),
                workspace_dir=ws,
                global_dir=self.temp_dir / "global_dk",
                runs_dir=self.temp_dir / "runs_dk",
                docker=True,
                docker_image="python:3.11",
                docker_network="none",
                trust_project_tools=True,
                auto_discover_tools=False,
                hooks=[_Hook()],
                mcp_mode="code_mode",
                mcp_servers={
                    "ws_math": {
                        "command": "python3",
                        "args": [str(ws_mcp)],
                        "description": "Workspace math inside Docker",
                    }
                },
                verbose=False,
            )
            res = harness.run(Task(id="docker_cm_e2e", instruction="Run code_mode", max_steps=5))

        self.assertTrue(res.passed)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        out1 = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual(out1["cm_sys"], "Linux")
        self.assertEqual(out1["cm_sec"], "MISSING")
        self.assertEqual(out1["txt"], "1 | hello_container")
        self.assertEqual(out1["mcp"], {"val": 21, "sys": "Linux", "sec": "MISSING"})
        self.assertEqual(out1["net_status"], "OSError")

        res2 = trace["steps"][1]["tool_results"][0]
        self.assertEqual(res2["exit_code"], 124)
        self.assertIn("timed out", res2["output"])
        self.assertEqual(dispatched_tools, ["code_mode", "read_file", "mcp_call", "code_mode"])

    def test_normalize_code_mode_result_variants_and_spawn_failure_cleanup(self):
        """Invariant: _normalize_code_mode_result formats empty/timeout/error outputs deterministically and spawn failures still run prepared.cleanup()."""
        from core.code_mode import _normalize_code_mode_result

        self.assertEqual(
            _normalize_code_mode_result(0, "   \n", timed_out=False, timeout=5.0),
            (0, "(code_mode completed with no output; use print(...) to return results)"),
        )
        self.assertEqual(
            _normalize_code_mode_result(2, "   \n", timed_out=False, timeout=5.0),
            (2, ""),
        )
        self.assertEqual(
            _normalize_code_mode_result(0, "  hello\n", timed_out=False, timeout=5.0),
            (0, "hello"),
        )
        self.assertEqual(
            _normalize_code_mode_result(124, "partial line\n", timed_out=True, timeout=1.5),
            (124, "partial line\n[code_mode timed out after 1.5 seconds]"),
        )
        self.assertEqual(
            _normalize_code_mode_result(124, "", timed_out=True, timeout=1.5),
            (124, "[code_mode timed out after 1.5 seconds]"),
        )

        reg = ToolRegistry(self.env)
        provider = CodeModeToolProvider(lambda: reg, bridge="stdio")
        provider.startup(self.env)
        sandbox_tmp = self.temp_dir / "cm_cleanup_dir"
        sandbox_tmp.mkdir()
        prepared = PreparedSandboxCommand(
            backend="host",
            cmd=[sys.executable, "-c", "pass"],
            env={},
            cwd=str(self.env.workspace_dir),
            _temp_dir=sandbox_tmp,
        )
        try:
            with patch("core.code_mode.subprocess.Popen", side_effect=OSError("spawn failed")):
                with self.assertRaises(OSError):
                    _execute_stdio_code_mode(
                        prepared,
                        provider.get_dispatcher(),
                        code="print(1)",
                        helpers=(),
                        timeout=1.0,
                    )
            self.assertFalse(sandbox_tmp.exists())
        finally:
            provider.teardown()

    def test_stdio_bridge_ignores_malformed_json_and_notifications_before_valid_rpc(self):
        """Invariant: malformed JSON lines, notifications, and unauthorized RPCs do not break subsequent valid JSON-RPC calls."""
        import io

        from core.code_mode import _StdioProcessSession

        reg = ToolRegistry(self.env)
        reg.register(ReadFileTool(self.env))
        provider = CodeModeToolProvider(lambda: reg, bridge="stdio")
        provider.startup(self.env)
        try:
            dispatcher = provider.get_dispatcher()

            class _PipeProc:
                def __init__(self, stdout_text: str):
                    self.stdin = io.StringIO()
                    self.stdout = io.StringIO(stdout_text)
                    self.stderr = io.StringIO("")

            rpc_input = (
                "\n".join(
                    [
                        "{not-json",
                        json.dumps({"jsonrpc": "2.0", "method": "noop"}),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": "tools/list",
                                "params": {"token": "wrong"},
                            }
                        ),
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/list",
                                "params": {"token": dispatcher._token},
                            }
                        ),
                    ]
                )
                + "\n"
            )
            fake_proc = _PipeProc(rpc_input)
            session = _StdioProcessSession(fake_proc, dispatcher)  # type: ignore[arg-type]
            session.start()
            session.join_threads()

            responses = [
                json.loads(line) for line in fake_proc.stdin.getvalue().splitlines() if line.strip()
            ]
            self.assertEqual(len(responses), 2)
            self.assertEqual(responses[0]["id"], 1)
            self.assertEqual(responses[0]["error"]["code"], -32001)
            self.assertEqual(responses[1]["id"], 2)
            self.assertEqual([t["name"] for t in responses[1]["result"]["tools"]], ["read_file"])
            session.close()
        finally:
            provider.teardown()

    def test_code_mode_bridge_delivers_untruncated_large_tool_outputs(self) -> None:
        from core.code_mode import CodeModeTool, CodeModeToolProvider

        marker = "TARGET_TAIL_SENTINEL_998877"
        big_payload = ("A" * 45_000) + "\n" + marker

        class _BigPayloadTool:
            name = "big_payload"
            description = "Returns a >45KB payload"
            parameters = {"type": "object", "properties": {}}
            modifies_files = False
            parallel_safe = True

            def execute(self) -> tuple[int, str]:
                return 0, big_payload

        reg = ToolRegistry(self.env, max_tool_tokens=1_000)
        reg.register(_BigPayloadTool())

        # Direct dispatch truncates at max_tool_tokens and omits the tail sentinel.
        direct_res = reg.dispatch(ToolCall(id="d1", name="big_payload", arguments={}), step_index=1)
        self.assertTrue(direct_res.was_truncated)
        self.assertIsNotNone(direct_res.raw_log_path)

        # Bridge dispatch_action passes truncate_output=False so Python sees the full payload,
        # while code_mode's own oversized stdout is still truncated by ToolRegistry.dispatch.
        for bridge_mode in ("stdio", "http"):
            bridge_reg = ToolRegistry(self.env, max_tool_tokens=1_000)
            bridge_reg.register(_BigPayloadTool())
            provider = CodeModeToolProvider(lambda r=bridge_reg: r, bridge=bridge_mode)
            provider.startup(self.env)
            try:
                cm_tool = CodeModeTool(provider, self.env)
                bridge_reg.register(cm_tool)
                code = (
                    "out = tools.call('big_payload')\n"
                    f"found = {marker!r} in out\n"
                    "print(f'len={len(out)} found={found}')\n"
                )
                cm_res = bridge_reg.dispatch(
                    ToolCall(id=f"cm_{bridge_mode}", name="code_mode", arguments={"code": code}),
                    step_index=2,
                )
                self.assertEqual(cm_res.exit_code, 0, cm_res.output)
                self.assertFalse(cm_res.was_truncated)
                self.assertIn(f"len={len(big_payload)} found=True", cm_res.output)

                noisy_res = bridge_reg.dispatch(
                    ToolCall(
                        id=f"cm_noisy_{bridge_mode}",
                        name="code_mode",
                        arguments={"code": "print('Z' * 12_000)"},
                    ),
                    step_index=3,
                )
                self.assertEqual(noisy_res.exit_code, 0, noisy_res.output)
                self.assertTrue(noisy_res.was_truncated)
                self.assertIsNotNone(noisy_res.raw_log_path)
            finally:
                provider.teardown()

    def test_mcp_mode_auto_routes_by_catalog_size_and_environment(self) -> None:
        from core.presets import AgentPreset
        from main import _build_arg_parser

        parsed = _build_arg_parser().parse_args(["--mcp-mode", "auto"])
        self.assertEqual(parsed.mcp_mode, "auto")

        small_srv = {
            "command": sys.executable,
            "args": ["-m", "benchmarks.mcp_bench_server", "--catalog", "small"],
        }
        large_srv = {
            "command": sys.executable,
            "args": ["-m", "benchmarks.mcp_bench_server", "--catalog", "large"],
        }

        class _CaptureSchemaModel:
            def __init__(self, script: list[tuple[str, list[ToolCall]]] | None = None):
                self.script = list(script or [])
                self.step = 0
                self.seen_schemas: list[list[str]] = []

            def generate(self, messages, tools):
                self.seen_schemas.append([t["function"]["name"] for t in tools])
                if self.step < len(self.script):
                    out = self.script[self.step]
                    self.step += 1
                    return out
                return "Done.", []

        # 1. Small catalog (4 tools <= 6): auto chooses direct (no mcp_search/mcp_call/code_mode)
        small_model = _CaptureSchemaModel()
        h_small = Harness(
            model=small_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_small",
            runs_dir=self.temp_dir / "r_small",
            auto_discover_tools=False,
            mcp_mode="auto",
            mcp_servers={"small": small_srv},
            verbose=False,
        )
        res_small = h_small.run(Task(id="auto_small", instruction="Check small", max_steps=2))
        self.assertTrue(res_small.passed)
        self.assertIn("mcp__small__lookup_service_owner", small_model.seen_schemas[0])
        self.assertNotIn("mcp_search", small_model.seen_schemas[0])
        self.assertNotIn("mcp_call", small_model.seen_schemas[0])
        self.assertNotIn("code_mode", small_model.seen_schemas[0])
        trace_small = json.loads(Path(res_small.trace_path).read_text(encoding="utf-8"))
        self.assertNotIn(
            "Available MCP servers", trace_small["steps"][0]["prompt_messages"][0]["content"]
        )

        # 2. Boundary threshold: mcp_auto_direct_max_tools=3 flips 4-tool server to code_mode
        thresh_model = _CaptureSchemaModel()
        h_thresh = Harness(
            model=thresh_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_thresh",
            runs_dir=self.temp_dir / "r_thresh",
            auto_discover_tools=False,
            mcp_mode="auto",
            plugin_options={"mcp_auto_direct_max_tools": 3},
            mcp_servers={"small": small_srv},
            verbose=False,
        )
        res_thresh = h_thresh.run(Task(id="auto_thresh", instruction="Check thresh", max_steps=2))
        self.assertTrue(res_thresh.passed)
        self.assertIn("mcp_search", thresh_model.seen_schemas[0])
        self.assertIn("code_mode", thresh_model.seen_schemas[0])
        self.assertNotIn("mcp_call", thresh_model.seen_schemas[0])
        self.assertNotIn("mcp__small__lookup_service_owner", thresh_model.seen_schemas[0])

        # 3. Large catalog (40 tools > 6): auto chooses code_mode and batches via mcp.call(...)
        large_model = _CaptureSchemaModel(
            script=[
                (
                    "Batch via auto-selected code_mode",
                    [
                        ToolCall(
                            id="cm1",
                            name="code_mode",
                            arguments={
                                "code": "print(mcp.call_json('large', 'lookup_service_owner', service_id='checkout-api')['owner_team'])"
                            },
                        )
                    ],
                )
            ]
        )
        h_large = Harness(
            model=large_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_large",
            runs_dir=self.temp_dir / "r_large",
            auto_discover_tools=False,
            mcp_mode="auto",
            mcp_servers={"large": large_srv},
            verbose=False,
        )
        res_large = h_large.run(Task(id="auto_large", instruction="Batch large", max_steps=4))
        self.assertTrue(res_large.passed)
        self.assertIn("mcp_search", large_model.seen_schemas[0])
        self.assertIn("code_mode", large_model.seen_schemas[0])
        self.assertNotIn("mcp_call", large_model.seen_schemas[0])
        trace_large = json.loads(Path(res_large.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace_large["steps"][0]["tool_results"][0]["exit_code"], 0)
        self.assertEqual(trace_large["steps"][0]["tool_results"][0]["output"], "payments-core")

        # 4. Read-only mode and preset without code_mode downgrade large server to progressive
        ro_model = _CaptureSchemaModel()
        h_ro = Harness(
            model=ro_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_ro",
            runs_dir=self.temp_dir / "r_ro",
            auto_discover_tools=False,
            permission_mode="read-only",
            mcp_mode="auto",
            mcp_servers={"large": large_srv},
            verbose=False,
        )
        res_ro = h_ro.run(Task(id="auto_ro", instruction="Read-only large", max_steps=2))
        self.assertTrue(res_ro.passed)
        self.assertIn("mcp_search", ro_model.seen_schemas[0])
        self.assertIn("mcp_call", ro_model.seen_schemas[0])
        self.assertNotIn("code_mode", ro_model.seen_schemas[0])

        no_cm_preset = AgentPreset(
            id="mcp-prog-only",
            name="mcp-prog-only",
            description="No code_mode",
            path=self.temp_dir,
            scope="global",
            tools=("read_file", "mcp_search", "mcp_call"),
        )
        preset_model = _CaptureSchemaModel()
        h_preset = Harness(
            model=preset_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_preset",
            runs_dir=self.temp_dir / "r_preset",
            auto_discover_tools=False,
            preset=no_cm_preset,
            mcp_mode="auto",
            mcp_servers={"large": large_srv},
            verbose=False,
        )
        res_preset = h_preset.run(Task(id="auto_preset", instruction="Preset large", max_steps=2))
        self.assertTrue(res_preset.passed)
        self.assertIn("mcp_search", preset_model.seen_schemas[0])
        self.assertIn("mcp_call", preset_model.seen_schemas[0])
        self.assertNotIn("code_mode", preset_model.seen_schemas[0])

        # 5. Mixed small + large servers under auto (and per-server progressive override)
        mixed_model = _CaptureSchemaModel()
        h_mixed = Harness(
            model=mixed_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_mixed",
            runs_dir=self.temp_dir / "r_mixed",
            auto_discover_tools=False,
            mcp_mode="auto",
            mcp_servers={
                "small": small_srv,
                "large": large_srv,
            },
            verbose=False,
        )
        res_mixed = h_mixed.run(Task(id="auto_mixed", instruction="Mixed auto", max_steps=2))
        self.assertTrue(res_mixed.passed)
        self.assertIn("mcp__small__lookup_service_owner", mixed_model.seen_schemas[0])
        self.assertIn("mcp_search", mixed_model.seen_schemas[0])
        self.assertIn("code_mode", mixed_model.seen_schemas[0])
        self.assertNotIn("mcp_call", mixed_model.seen_schemas[0])
        trace_mixed = json.loads(Path(res_mixed.trace_path).read_text(encoding="utf-8"))
        mixed_prompt = trace_mixed["steps"][0]["prompt_messages"][0]["content"]
        self.assertIn("- large (40 tools)", mixed_prompt)
        self.assertNotIn("- small (4 tools)", mixed_prompt)

        # 6. Per-server mode="auto" under default global mcp_mode="progressive" activates code_mode
        per_srv_model = _CaptureSchemaModel()
        h_per_srv = Harness(
            model=per_srv_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_persrv",
            runs_dir=self.temp_dir / "r_persrv",
            auto_discover_tools=False,
            mcp_servers={"large": {**large_srv, "mode": "auto"}},
            verbose=False,
        )
        res_per_srv = h_per_srv.run(
            Task(id="auto_persrv", instruction="Per server auto", max_steps=2)
        )
        self.assertTrue(res_per_srv.passed)
        self.assertIn("mcp_search", per_srv_model.seen_schemas[0])
        self.assertIn("code_mode", per_srv_model.seen_schemas[0])
        self.assertNotIn("mcp_call", per_srv_model.seen_schemas[0])

        # 7. Auto with 0 MCP servers does not inject standalone code_mode, and per-server
        # mode="progressive" overrides auto cleanly without starting code_mode.
        no_srv_model = _CaptureSchemaModel()
        h_no_srv = Harness(
            model=no_srv_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_nosrv",
            runs_dir=self.temp_dir / "r_nosrv",
            auto_discover_tools=False,
            mcp_mode="auto",
            mcp_servers={},
            verbose=False,
        )
        res_no_srv = h_no_srv.run(Task(id="auto_nosrv", instruction="No servers", max_steps=2))
        self.assertTrue(res_no_srv.passed)
        self.assertNotIn("code_mode", no_srv_model.seen_schemas[0])

        override_model = _CaptureSchemaModel()
        h_override = Harness(
            model=override_model,
            workspace_dir=self.env.workspace_dir,
            global_dir=self.temp_dir / "g_override",
            runs_dir=self.temp_dir / "r_override",
            auto_discover_tools=False,
            mcp_mode="auto",
            mcp_servers={"large": {**large_srv, "mode": "progressive"}},
            verbose=False,
        )
        res_override = h_override.run(
            Task(id="auto_override", instruction="Override progressive", max_steps=2)
        )
        self.assertTrue(res_override.passed)
        self.assertIn("mcp_search", override_model.seen_schemas[0])
        self.assertIn("mcp_call", override_model.seen_schemas[0])
        self.assertNotIn("code_mode", override_model.seen_schemas[0])


if __name__ == "__main__":
    unittest.main()
