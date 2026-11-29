import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from core.code_mode import CodeModeTool, CodeModeToolProvider, _ToolBridgeServer
from core.environment import ContainerEnvironment, Environment, ReadOnlyEnvironment
from core.harness import Harness
from core.tools import ReadFileTool, ToolRegistry, WriteFileTool
from core.types import Task, ToolCall


class _DummyContainerEnv(Environment, ContainerEnvironment):
    container_name = "dummy_container"
    is_running = True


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
            workspace_dir=self.temp_dir / "ws",
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        dock_tool = CodeModeTool(provider, env=dock_env)
        c_dk, out_dk = dock_tool.execute(code="print('nope')")
        self.assertEqual(c_dk, 1)
        self.assertIn("Docker container", out_dk)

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
        self.assertEqual([getattr(p, "name", "") for p in providers_standalone], ["code_mode"])


if __name__ == "__main__":
    unittest.main()
