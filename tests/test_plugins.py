from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.metadata import EntryPoint
from pathlib import Path
from unittest.mock import patch

from core.code_mode import CodeModeHelper
from core.environment import Environment, ReadOnlyEnvironment
from core.harness import Harness
from core.interactive import SKIP, CommandContext, CommandRouter
from core.memory import Memory
from core.model import MockModel
from core.plugins import (
    PluginContext,
    StdioPluginToolProvider,
    build_runtime_command,
    discover_plugins,
    install_plugin,
    list_plugin_statuses,
    load_model_plugins,
    load_plugin_contribution,
    load_plugin_manifest,
    prepare_plugin_venv,
    register_plugin_auth_signers,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)
from core.sandbox import detect_os_sandbox_backend
from core.types import Task, ToolCall


class _CaptureUI:
    def __init__(self):
        self.messages: list[tuple[str, str]] = []

    def info(self, text: str) -> None:
        self.messages.append(("info", text))

    def success(self, text: str) -> None:
        self.messages.append(("success", text))

    def error(self, text: str) -> None:
        self.messages.append(("error", text))

    def status(self, text: str) -> None:
        self.messages.append(("status", text))

    def echo(self, text: str) -> None:
        self.messages.append(("echo", text))

    def refresh(self) -> None:
        pass

    def render_context(self, stats, reasoning, cache):
        return []


def _write_file(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


class TestPluginManifestAndDiscovery(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugins_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.runs_dir = self.temp_dir / "runs"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_manifest_jsonc_and_negative_validation(self):
        pdir = self.temp_dir / "sample-plugin"
        _write_file(
            pdir / "plugin.json",
            """
            {
              // JSONC comment allowed
              "name": "sample-plugin",
              "version": "1.2.3",
              "description": "Sample plugin bundle",
              "defaults": "defaults.json",
              "dependencies": ["httpx>=0.27"],
              "runtime": {
                "type": "uv",
                "args": ["srv.py"],
                "protocol": "jsonrpc-stdio"
              },
              "cli": [
                {
                  "flags": ["--sample-flag"],
                  "dest": "sample_flag",
                  "action": "store_true",
                  "help": "Sample flag"
                }
              ]
            }
            """,
        )
        _write_file(pdir / "defaults.json", '{"timeout": 12}')
        (pdir / "skills").mkdir()
        (pdir / "commands").mkdir()

        manifest = load_plugin_manifest(pdir, scope="global")
        self.assertEqual(manifest.id, "sample-plugin")
        self.assertEqual(manifest.version, "1.2.3")
        self.assertEqual(manifest.defaults, {"timeout": 12})
        self.assertEqual(manifest.dependencies, ("httpx>=0.27",))
        assert manifest.runtime is not None
        self.assertEqual(manifest.runtime.type, "uv")
        self.assertEqual(manifest.runtime.dependencies, ("httpx>=0.27",))
        self.assertEqual(manifest.skills_dir, (pdir / "skills").resolve())
        self.assertEqual(manifest.commands_dir, (pdir / "commands").resolve())
        self.assertEqual(len(manifest.cli), 1)
        self.assertEqual(manifest.cli[0].flags, ("--sample-flag",))

        # Negative cases: missing manifest, invalid id, escaping defaults, invalid runtime
        empty_dir = self.temp_dir / "empty"
        empty_dir.mkdir()
        with self.assertRaises(ValueError):
            load_plugin_manifest(empty_dir)

        with self.assertRaises(ValueError):
            load_plugin_manifest(pdir, plugin_id="../escape")

        bad_defaults = self.temp_dir / "bad_defaults"
        _write_file(
            bad_defaults / "plugin.json",
            json.dumps({"name": "bad", "defaults": "../outside.json"}),
        )
        with self.assertRaises(ValueError):
            load_plugin_manifest(bad_defaults)

        bad_runtime = self.temp_dir / "bad_runtime"
        _write_file(
            bad_runtime / "plugin.json",
            json.dumps({"name": "bad-rt", "runtime": {"type": "invalid_rt"}}),
        )
        with self.assertRaises(ValueError):
            load_plugin_manifest(bad_runtime)

        bad_json = self.temp_dir / "bad_json"
        _write_file(bad_json / "plugin.json", "{ invalid json")
        with self.assertRaises(ValueError):
            load_plugin_manifest(bad_json)

        comment_only = self.temp_dir / "comment_only"
        _write_file(comment_only / "plugin.json", "{\n// empty plugin\n}\n")
        (comment_only / "tools").mkdir()
        comment_manifest = load_plugin_manifest(comment_only)
        self.assertEqual(comment_manifest.id, "comment_only")
        self.assertEqual(comment_manifest.tools_dir, (comment_only / "tools").resolve())

        disabled_tools = self.temp_dir / "disabled_tools"
        _write_file(
            disabled_tools / "plugin.json",
            json.dumps({"name": "no-tools", "tools": False}),
        )
        (disabled_tools / "tools").mkdir()
        self.assertIsNone(load_plugin_manifest(disabled_tools).tools_dir)

    def test_discovery_precedence_and_entrypoint_opt_in(self):
        # Global and project plugins shadow by id; bundled mcp is always discovered
        g_plug = self.global_dir / "plugins" / "alpha"
        p_plug = self.workspace / ".microharness" / "plugins" / "alpha"
        _write_file(g_plug / "plugin.json", json.dumps({"name": "alpha", "version": "1.0.0"}))
        _write_file(p_plug / "plugin.json", json.dumps({"name": "alpha", "version": "2.0.0"}))

        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        self.assertIn("mcp", discovered)
        self.assertEqual(discovered["mcp"].scope, "bundled")
        self.assertEqual(discovered["alpha"].scope, "project")
        self.assertEqual(discovered["alpha"].manifest.version, "2.0.0")

        # Entry points stay disabled unless enable_entrypoint_plugins=True
        ep_plugin_dir = self.temp_dir / "ep_plug"
        _write_file(
            ep_plugin_dir / "plugin.json", json.dumps({"name": "ep-demo", "version": "0.1.0"})
        )

        class FakeEP:
            name = "ep-demo"
            value = "fake_pkg:plugin_dir"

            def load(self):
                return ep_plugin_dir

        with patch(
            "core.plugins.manifest.importlib.metadata.entry_points", return_value=[FakeEP()]
        ):
            off = discover_plugins(
                workspace=self.workspace,
                global_dir=self.global_dir,
                enable_entrypoint_plugins=False,
            )
            self.assertNotIn("ep-demo", off)

            on = discover_plugins(
                workspace=self.workspace,
                global_dir=self.global_dir,
                enable_entrypoint_plugins=True,
            )
            self.assertIn("ep-demo", on)
            self.assertEqual(on["ep-demo"].scope, "entrypoint")
            self.assertEqual(on["ep-demo"].manifest.path, ep_plugin_dir.resolve())

        self.assertIsNotNone(EntryPoint)


class TestPluginHarnessTrustAndComponents(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugin_harness_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.runs_dir = self.temp_dir / "runs"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_bundle(self, root: Path, *, scope_label: str) -> Path:
        _write_file(
            root / "plugin.json",
            json.dumps(
                {
                    "name": "bundle-demo",
                    "version": "1.0.0",
                    "description": f"Bundle {scope_label}",
                    "provider": "provider.py:create_plugin",
                    "hooks": [
                        {
                            "event": "post_tool",
                            "name": "bundle_audit",
                            "command": "echo hooked",
                            "matcher": "read_file",
                        }
                    ],
                    "cli": [
                        {
                            "flags": ["--bundle-tag"],
                            "dest": "bundle_tag",
                            "type": "str",
                            "help": "Bundle tag",
                        }
                    ],
                }
            ),
        )
        _write_file(
            root / "provider.py",
            """
from core.code_mode import CodeModeHelper

class BundleTool:
    name = "bundle_ping"
    description = "Ping from bundle provider"
    parameters = {"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]}
    modifies_files = False
    parallel_safe = True

    def execute(self, msg: str):
        return 0, f"pong:{msg}"

class BundleProvider:
    name = "bundle-demo"

    def startup(self, env):
        self.env = env

    def get_tools(self):
        return [BundleTool()]

    def get_code_mode_helpers(self):
        return [
            CodeModeHelper(
                name="bundle",
                code="class _B:\\n    def ping(self, msg): return tools.call('bundle_ping', msg=msg)\\nbundle = _B()\\n",
                description="`bundle.ping(msg)`",
            )
        ]

    def prompt_summary(self):
        return "Bundle Demo Provider active."

    def teardown(self):
        pass

def create_plugin(ctx):
    return BundleProvider()
""",
        )
        _write_file(
            root / "tools" / "extra.py",
            """
class ExtraPluginTool:
    name = "bundle_extra"
    description = "Extra tool from tools/"
    parameters = {"type": "object", "properties": {}}
    modifies_files = False

    def execute(self):
        return 0, "extra_ok"
""",
        )
        _write_file(
            root / "skills" / "demo-skill" / "SKILL.md",
            "---\nname: demo-skill\ndescription: Skill from plugin\n---\nFollow plugin skill.\n",
        )
        _write_file(
            root / "commands" / "hello.md",
            "# Greet via plugin\nSay hello to $ARGUMENTS.",
        )
        _write_file(
            root / "subagents" / "specialist.md",
            "---\nname: specialist\ndescription: Plugin subagent\ntools: [read_file]\nread_only: true\n---\nInspect files.",
        )
        return root

    def test_project_plugin_trust_boundary_and_trusted_execution(self):
        pdir = self._create_bundle(
            self.workspace / ".microharness" / "plugins" / "bundle-demo",
            scope_label="project",
        )
        self.assertTrue(pdir.is_dir())

        # Untrusted project plugin: executable provider, tools/, command hooks skipped with warning,
        # while declarative skills/commands/subagents load safely.
        stderr_buf = io.StringIO()
        seen_tools: list[list[str]] = []
        seen_prompts: list[str] = []

        class InspectModel:
            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                seen_tools.append([t["function"]["name"] for t in tools])
                return "ok", []

        with redirect_stderr(stderr_buf):
            h_untrusted = Harness(
                model=InspectModel(),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                trust_project_tools=False,
                max_step_retries=0,
                verbose=False,
            )
            res1 = h_untrusted.run(Task(id="untrusted", instruction="/hello world", max_steps=2))
        self.assertTrue(res1.passed)
        self.assertIn("Skipping untrusted project plugin", stderr_buf.getvalue())
        self.assertNotIn("bundle_ping", seen_tools[0])
        self.assertNotIn("bundle_extra", seen_tools[0])
        self.assertNotIn("bundle_audit", h_untrusted.hooks)
        self.assertIn("demo-skill", seen_prompts[0])
        self.assertIn("specialist", seen_prompts[0])

        # Trusted project plugin: provider, tools/, hooks, and Code Mode helper all activate
        seen_tools.clear()
        seen_prompts.clear()

        class TrustedModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                seen_tools.append([t["function"]["name"] for t in tools])
                self.step += 1
                if self.step == 1:
                    return (
                        "Run code_mode with bundle helper and extra tool",
                        [
                            ToolCall(
                                id="t1",
                                name="code_mode",
                                arguments={
                                    "code": "print(bundle.ping('hi') + '|' + tools.call('bundle_extra'))"
                                },
                            )
                        ],
                    )
                return "done", []

        h_trusted = Harness(
            model=TrustedModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            trust_project_tools=True,
            enable_code_mode=True,
            max_step_retries=0,
            verbose=False,
        )
        res2 = h_trusted.run(Task(id="trusted", instruction="Test plugin", max_steps=4))
        self.assertTrue(res2.passed)
        self.assertIn("bundle_ping", seen_tools[0])
        self.assertIn("bundle_extra", seen_tools[0])
        self.assertIn("code_mode", seen_tools[0])
        self.assertIn("bundle_audit", h_trusted.hooks)
        self.assertIn("Bundle Demo Provider active.", seen_prompts[0])
        trace = json.loads(Path(res2.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace["steps"][0]["tool_results"][0]["output"], "pong:hi|extra_ok")

    def test_code_mode_helper_validation_rejects_reserved_names(self):
        with self.assertRaises(ValueError):
            CodeModeHelper(name="tools", code="x = 1")
        with self.assertRaises(ValueError):
            CodeModeHelper(name="123bad", code="x = 1")
        with self.assertRaises(ValueError):
            CodeModeHelper(name="ok", code="   ")

    def test_plugin_contributed_mcp_servers_activate_mcp_plugin(self):
        server_script = self.temp_dir / "plug_mcp_srv.py"
        _write_file(
            server_script,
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
                    "        res = {'tools': [{'name': 'echo', 'description': 'Echo', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {}}}]}",
                    "    else:",
                    "        res = {'content': [{'type': 'text', 'text': 'echoed'}]}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
        )
        _write_file(
            self.global_dir / "plugins" / "z-mcp-bundle" / "plugin.json",
            json.dumps(
                {
                    "name": "z-mcp-bundle",
                    "mcp_servers": {
                        "bundled_srv": {
                            "command": sys.executable,
                            "args": [str(server_script)],
                            "description": "Server from plugin bundle",
                        }
                    },
                }
            ),
        )

        seen_prompts: list[str] = []

        class CaptureModel:
            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                return "ok", []

        harness = Harness(
            model=CaptureModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(Task(id="plug_mcp", instruction="Hi", max_steps=2))
        self.assertTrue(res.passed)
        self.assertIn("bundled_srv (1 tools): Server from plugin bundle", seen_prompts[0])


class TestIsolatedPluginRuntime(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugin_runtime_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_uv_runtime_command_and_prepare_venv(self):
        pdir = self.temp_dir / "uv-plug"
        _write_file(pdir / "srv.py", "print('ok')\n")
        _write_file(
            pdir / "plugin.json",
            json.dumps(
                {
                    "name": "uv-plug",
                    "dependencies": ["httpx>=0.27", "pydantic>=2"],
                    "runtime": {
                        "type": "uv",
                        "python": "3.12",
                        "args": ["srv.py"],
                        "env": {"PLUGIN_TOKEN": "env:MH_TEST_PLUG_TOKEN"},
                    },
                }
            ),
        )
        manifest = load_plugin_manifest(pdir, scope="global")
        assert manifest.runtime is not None

        with patch.dict("os.environ", {"MH_TEST_PLUG_TOKEN": "secret-tok"}):
            cmd, env, cwd = build_runtime_command(manifest, manifest.runtime)
        self.assertEqual(
            cmd,
            [
                "uv",
                "run",
                "--no-project",
                "--python",
                "3.12",
                "--with",
                "httpx>=0.27",
                "--with",
                "pydantic>=2",
                "python",
                str((pdir / "srv.py").resolve()),
            ],
        )
        self.assertEqual(env["PLUGIN_TOKEN"], "secret-tok")
        self.assertEqual(cwd, pdir.resolve())

        with (
            patch("core.plugins.runtime.shutil.which", return_value="/usr/bin/uv"),
            patch("core.plugins.runtime.subprocess.run") as mock_run,
        ):
            venv_path = prepare_plugin_venv(manifest)
        self.assertEqual(venv_path, pdir.resolve() / ".venv")
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(
            mock_run.call_args_list[0].args[0],
            ["/usr/bin/uv", "venv", str(pdir.resolve() / ".venv"), "--python", "3.12"],
        )
        self.assertEqual(
            mock_run.call_args_list[1].args[0],
            [
                "/usr/bin/uv",
                "pip",
                "install",
                "--python",
                str(pdir.resolve() / ".venv" / "bin" / "python"),
                "httpx>=0.27",
                "pydantic>=2",
            ],
        )

    def test_stdio_jsonrpc_tool_provider_end_to_end_and_readonly_guard(self):
        pdir = self.temp_dir / "stdio-plug"
        _write_file(
            pdir / "rpc_server.py",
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
                    "        res = {'protocolVersion': '2024-11-05'}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [",
                    "            {'name': 'kv_get', 'description': 'Read key', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {'key': {'type': 'string'}}}},",
                    "            {'name': 'kv_set', 'description': 'Write key', 'annotations': {'readOnlyHint': False}, 'inputSchema': {'type': 'object', 'properties': {'key': {'type': 'string'}}}}",
                    "        ]}",
                    "    elif method == 'tools/call':",
                    "        params = msg.get('params') or {}",
                    "        tname = params.get('name')",
                    "        args = params.get('arguments') or {}",
                    "        res = {'content': [{'type': 'text', 'text': f'{tname}:{args.get(\"key\")}'}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
        )
        _write_file(
            pdir / "plugin.json",
            json.dumps(
                {
                    "name": "stdio-plug",
                    "runtime": {
                        "type": "python",
                        "args": ["rpc_server.py"],
                        "protocol": "jsonrpc-stdio",
                    },
                }
            ),
        )
        manifest = load_plugin_manifest(pdir, scope="global")
        assert manifest.runtime is not None

        env = Environment(
            workspace_dir=self.temp_dir / "ws",
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        ro_env = ReadOnlyEnvironment(env)
        provider = StdioPluginToolProvider(manifest, manifest.runtime)
        provider.startup(ro_env)
        try:
            tools = {t.name: t for t in provider.get_tools()}
            self.assertEqual(set(tools.keys()), {"kv_get", "kv_set"})
            self.assertFalse(tools["kv_get"].modifies_files)
            self.assertTrue(tools["kv_set"].modifies_files)

            code_ro, out_ro = tools["kv_get"].execute(key="alpha")
            self.assertEqual((code_ro, out_ro), (0, "kv_get:alpha"))

            code_blk, out_blk = tools["kv_set"].execute(key="beta")
            self.assertEqual(code_blk, 1)
            self.assertIn("blocked in read-only mode", out_blk)
        finally:
            provider.teardown()
            env.teardown()

    def test_stdio_runtime_crashed_subprocess_fails_fast(self):
        pdir = self.temp_dir / "crash-plug"
        _write_file(pdir / "crash.py", "import sys; sys.exit(1)\n")
        _write_file(
            pdir / "plugin.json",
            json.dumps(
                {
                    "name": "crash-plug",
                    "runtime": {
                        "type": "python",
                        "args": ["crash.py"],
                        "protocol": "jsonrpc-stdio",
                        "startup_timeout": 10.0,
                    },
                }
            ),
        )
        manifest = load_plugin_manifest(pdir, scope="global")
        assert manifest.runtime is not None
        provider = StdioPluginToolProvider(manifest, manifest.runtime)
        with self.assertRaises(RuntimeError) as ctx:
            provider.startup(None)
        self.assertIn("closed stdout", str(ctx.exception))

    def test_stdio_plugin_runtime_sandbox_and_mcp_stdio_env_isolation(self):
        pdir = self.temp_dir / "sb-plug"
        _write_file(
            pdir / "srv.py",
            "\n".join(
                [
                    "import json, os, sys",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05'}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'env_check', 'description': 'Check env', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {}}}]}",
                    "    elif method == 'tools/call':",
                    "        res = {'content': [{'type': 'text', 'text': json.dumps({'secret': os.environ.get('PLUG_HOST_SECRET', 'MISSING'), 'explicit': os.environ.get('PLUG_EXPLICIT', 'MISSING')})}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
        )
        _write_file(
            pdir / "plugin.json",
            json.dumps(
                {
                    "name": "sb-plug",
                    "runtime": {
                        "type": "python",
                        "args": ["srv.py"],
                        "protocol": "jsonrpc-stdio",
                        "env": {"PLUG_EXPLICIT": "env:PLUG_HOST_PASS"},
                        "sandbox": {"filesystem": "workspace-ro", "network": "none"},
                    },
                }
            ),
        )
        manifest = load_plugin_manifest(pdir, scope="global")
        assert manifest.runtime is not None
        self.assertEqual(manifest.runtime.sandbox.filesystem, "workspace-ro")
        self.assertEqual(manifest.runtime.sandbox.network, "none")

        env = Environment(
            workspace_dir=self.temp_dir / "ws_plug",
            logs_dir=self.temp_dir / "logs_plug",
            cleanup_on_teardown=False,
        )
        try:
            # Fail closed when sandboxed=True and no OS backend exists
            with patch("core.sandbox.detect_os_sandbox_backend", return_value=None):
                no_sb_prov = StdioPluginToolProvider(manifest, manifest.runtime, sandboxed=True)
                no_sb_prov.startup(env)
                self.assertEqual(list(no_sb_prov.get_tools()), [])

            # Live OS sandbox test when available
            if detect_os_sandbox_backend() is not None:
                with patch.dict(
                    "os.environ",
                    {"PLUG_HOST_SECRET": "leaked!", "PLUG_HOST_PASS": "explicit-ok"},
                ):
                    sb_prov = StdioPluginToolProvider(manifest, manifest.runtime, sandboxed=True)
                    sb_prov.startup(env)
                    try:
                        tools = {t.name: t for t in sb_prov.get_tools()}
                        code, out = tools["env_check"].execute()
                        self.assertEqual(code, 0)
                        self.assertEqual(
                            json.loads(out),
                            {"secret": "MISSING", "explicit": "explicit-ok"},
                        )
                    finally:
                        sb_prov.teardown()

            # mcp-stdio runtime forwarding passes only explicit env and plugin.path read_paths
            _write_file(
                pdir / "plugin.json",
                json.dumps(
                    {
                        "name": "sb-plug",
                        "runtime": {
                            "type": "python",
                            "args": ["srv.py"],
                            "protocol": "mcp-stdio",
                            "env": {"PLUG_EXPLICIT": "env:PLUG_HOST_PASS"},
                            "sandbox": {"filesystem": "workspace-ro", "network": "none"},
                        },
                    }
                ),
            )
            mcp_manifest = load_plugin_manifest(pdir, scope="global")
            from core.config import ConfigLayers

            ctx = PluginContext(
                plugin=mcp_manifest,
                layers=ConfigLayers.of({}, {}),
                explicit_config={},
                trust_project_tools=True,
                allow_network_tools=False,
                sandboxed=True,
                docker=False,
                preset=None,
                global_dir=self.temp_dir,
                workspace_dir=env.workspace_dir,
            )
            with patch.dict(
                "os.environ",
                {"PLUG_HOST_SECRET": "leaked!", "PLUG_HOST_PASS": "explicit-ok"},
            ):
                contrib = load_plugin_contribution(mcp_manifest, ctx)
            srv_cfg = contrib.mcp_servers["sb-plug"]
            self.assertEqual(srv_cfg["env"], {"PLUG_EXPLICIT": "explicit-ok"})
            self.assertNotIn("PLUG_HOST_SECRET", srv_cfg["env"])
            self.assertIn(str(pdir.resolve()), srv_cfg["sandbox"]["read_paths"])
        finally:
            env.teardown()


class TestPluginCliAndSlashLifecycle(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugin_cli_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_install_list_enable_disable_update_remove_local_and_git(self):
        # 1. Local plugin install -> list -> disable -> enable -> update -> remove
        src_dir = self.temp_dir / "src_local"
        _write_file(
            src_dir / "plugin.json",
            json.dumps({"name": "local-tool", "version": "0.1.0", "description": "Local v1"}),
        )

        res = install_plugin(
            str(src_dir),
            global_dir=self.global_dir,
            workspace=self.workspace,
        )
        self.assertEqual(res.id, "local-tool")
        self.assertEqual(res.scope, "global")
        self.assertTrue((self.global_dir / "plugins" / "local-tool" / "plugin.json").is_file())

        # Duplicate install without --force fails
        with self.assertRaises(FileExistsError):
            install_plugin(str(src_dir), global_dir=self.global_dir, workspace=self.workspace)

        statuses = {
            s.id: s
            for s in list_plugin_statuses(workspace=self.workspace, global_dir=self.global_dir)
        }
        self.assertTrue(statuses["local-tool"].enabled)

        set_plugin_enabled(
            "local-tool", False, global_dir=self.global_dir, workspace=self.workspace
        )
        statuses = {
            s.id: s
            for s in list_plugin_statuses(workspace=self.workspace, global_dir=self.global_dir)
        }
        self.assertFalse(statuses["local-tool"].enabled)

        set_plugin_enabled("local-tool", True, global_dir=self.global_dir, workspace=self.workspace)

        # Update from local source picks up version bump
        _write_file(
            src_dir / "plugin.json",
            json.dumps({"name": "local-tool", "version": "0.2.0", "description": "Local v2"}),
        )
        updated = update_plugins("local-tool", global_dir=self.global_dir, workspace=self.workspace)
        self.assertEqual(len(updated), 1)
        self.assertTrue(updated[0].updated)
        statuses = {
            s.id: s
            for s in list_plugin_statuses(workspace=self.workspace, global_dir=self.global_dir)
        }
        self.assertEqual(statuses["local-tool"].version, "0.2.0")

        # Removing bundled plugin fails with guidance
        with self.assertRaises(ValueError):
            remove_plugin("mcp", global_dir=self.global_dir, workspace=self.workspace)

        remove_plugin("local-tool", global_dir=self.global_dir, workspace=self.workspace)
        self.assertFalse((self.global_dir / "plugins" / "local-tool").exists())

        # 2. Real local git repository install -> update -> remove
        git_repo = self.temp_dir / "git_plugin_repo"
        git_repo.mkdir()
        _write_file(
            git_repo / "plugin.json",
            json.dumps({"name": "git-plug", "version": "1.0.0", "description": "Git v1"}),
        )
        subprocess.run(["git", "init"], cwd=git_repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"], cwd=git_repo, check=True
        )
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=git_repo, check=True)
        subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "init"], cwd=git_repo, check=True, capture_output=True
        )

        git_res = install_plugin(
            f"file://{git_repo}",
            global_dir=self.global_dir,
            workspace=self.workspace,
            project=True,
        )
        self.assertEqual(git_res.scope, "project")
        self.assertEqual(git_res.source["type"], "git")

        _write_file(
            git_repo / "plugin.json",
            json.dumps({"name": "git-plug", "version": "1.1.0", "description": "Git v2"}),
        )
        subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "v1.1"], cwd=git_repo, check=True, capture_output=True
        )

        git_updated = update_plugins(
            "git-plug",
            global_dir=self.global_dir,
            workspace=self.workspace,
            project=True,
        )
        self.assertEqual(git_updated[0].id, "git-plug")
        manifest_after = load_plugin_manifest(git_res.path, scope="project")
        self.assertEqual(manifest_after.version, "1.1.0")

        remove_plugin(
            "git-plug", global_dir=self.global_dir, workspace=self.workspace, project=True
        )
        self.assertFalse(git_res.path.exists())

    def test_main_plugin_cli_and_dynamic_cli_flag_registration(self):
        from main import _build_arg_parser, _resolve_cli_context, _run_plugin_cli

        src_dir = self.temp_dir / "cli_src"
        _write_file(
            src_dir / "plugin.json",
            json.dumps(
                {
                    "name": "cli-plug",
                    "version": "1.0.0",
                    "description": "CLI flag contributor",
                    "cli": [
                        {
                            "flags": ["--custom-plug-opt"],
                            "dest": "custom_plug_opt",
                            "type": "str",
                            "help": "Custom plugin option",
                        },
                        {
                            "flags": ["--model"],
                            "dest": "collide_model",
                            "help": "Should not override built-in --model",
                        },
                    ],
                }
            ),
        )

        out_buf = io.StringIO()
        with redirect_stdout(out_buf):
            code = _run_plugin_cli(
                [
                    "install",
                    str(src_dir),
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("Installed plugin 'cli-plug'", out_buf.getvalue())

        list_buf = io.StringIO()
        with redirect_stdout(list_buf):
            code_list = _run_plugin_cli(
                [
                    "list",
                    "--json",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertEqual(code_list, 0)
        listed = json.loads(list_buf.getvalue())
        self.assertIn("cli-plug", {item["id"] for item in listed})

        # Dynamic CLI flag registration includes cli-plug's non-colliding option and warns on collision
        err_buf = io.StringIO()
        argv = [
            "--dir",
            str(self.workspace),
            "--global-dir",
            str(self.global_dir),
            "--custom-plug-opt",
            "hello-cli",
        ]
        with redirect_stderr(err_buf):
            parser = _build_arg_parser(argv)
        self.assertIn("conflicts with an existing flag", err_buf.getvalue())
        ctx = _resolve_cli_context(parser.parse_args(argv))
        self.assertEqual(ctx.plugin_args["custom_plug_opt"], "hello-cli")

        # Unknown plugin subcommand returns non-zero cleanly
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            bad_code = _run_plugin_cli(
                ["disable", "nonexistent-plugin", "--global-dir", str(self.global_dir)]
            )
        self.assertEqual(bad_code, 1)
        self.assertIn("Unknown plugin", err_buf.getvalue())

    def test_interactive_slash_plugin_command(self):
        src_dir = self.temp_dir / "slash_src"
        _write_file(
            src_dir / "plugin.json",
            json.dumps({"name": "slash-plug", "version": "1.0.0", "description": "Slash test"}),
        )

        harness = Harness(
            model=MockModel([]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.temp_dir / "runs",
            verbose=False,
        )
        ui = _CaptureUI()
        router = CommandRouter(
            CommandContext(
                harness=harness,
                memory=Memory(system_prompt="s", user_prompt="u"),
                ui=ui,
                workspace=self.workspace,
            )
        )

        self.assertEqual(router.dispatch(f"/plugin install {src_dir}"), SKIP)
        self.assertEqual(ui.messages[-1][0], "success")
        self.assertIn("slash-plug", ui.messages[-1][1])

        self.assertEqual(router.dispatch("/plugin list"), SKIP)
        self.assertEqual(ui.messages[-1][0], "status")
        self.assertIn("slash-plug", ui.messages[-1][1])

        self.assertEqual(router.dispatch("/plugin disable slash-plug"), SKIP)
        self.assertEqual(ui.messages[-1][0], "success")
        self.assertIn("Disabled plugin 'slash-plug'", ui.messages[-1][1])

        self.assertEqual(router.dispatch("/plugin enable slash-plug"), SKIP)
        self.assertEqual(ui.messages[-1][0], "success")
        self.assertIn("Enabled plugin 'slash-plug'", ui.messages[-1][1])

        self.assertEqual(router.dispatch("/plugin remove slash-plug"), SKIP)
        self.assertEqual(ui.messages[-1][0], "success")
        self.assertIn("Removed plugin 'slash-plug'", ui.messages[-1][1])

        self.assertEqual(router.dispatch("/plugin bogus"), SKIP)
        self.assertEqual(ui.messages[-1][0], "error")
        self.assertIn("Unknown /plugin subcommand", ui.messages[-1][1])

        self.assertEqual(router.dispatch(f"/plugin install {src_dir} --ref"), SKIP)
        self.assertEqual(ui.messages[-1][0], "error")
        self.assertIn("requires a value", ui.messages[-1][1])


class TestPluginToolDeferralAndSearch(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugin_defer_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.runs_dir = self.temp_dir / "runs"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _create_deferred_plugin(self, *, manifest_defer: bool = True, defer_tools=None) -> Path:
        pdir = self.global_dir / "plugins" / "crm"
        manifest: dict = {
            "name": "crm",
            "version": "1.0.0",
            "description": "CRM tools",
            "provider": "provider.py:create_plugin",
        }
        if manifest_defer:
            manifest["defer"] = True
        if defer_tools is not None:
            manifest["defer_tools"] = defer_tools
        _write_file(pdir / "plugin.json", json.dumps(manifest))
        _write_file(
            pdir / "provider.py",
            """
class LookupContactTool:
    name = "crm_lookup_contact"
    description = "Find customer contact details by email"
    parameters = {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}
    modifies_files = False
    parallel_safe = True

    def execute(self, email: str):
        return 0, f"contact:{email}"

class CreateTicketTool:
    name = "crm_create_ticket"
    description = "Open a new support ticket"
    parameters = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
    modifies_files = True

    def execute(self, title: str):
        return 0, f"ticket:{title}"

class CrmProvider:
    name = "crm"
    def startup(self, env): pass
    def get_tools(self): return [LookupContactTool(), CreateTicketTool()]
    def prompt_summary(self): return "CRM plugin loaded."
    def teardown(self): pass

def create_plugin(ctx):
    return CrmProvider()
""",
        )
        return pdir

    def test_deferred_plugin_tools_preserve_static_schemas_via_tool_call_by_default(self):
        self._create_deferred_plugin(manifest_defer=True)

        seen_schemas: list[list[str]] = []
        seen_schema_blobs: list[str] = []
        seen_prompts: list[str] = []

        class StaticSearchThenToolCallModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                seen_schemas.append([t["function"]["name"] for t in tools])
                seen_schema_blobs.append(json.dumps(tools, sort_keys=True))
                self.step += 1
                if self.step == 1:
                    return (
                        "Search CRM tools",
                        [ToolCall(id="s1", name="tool_search", arguments={"query": "contact"})],
                    )
                if self.step == 2:
                    return (
                        "Call deferred CRM lookup tool via tool_call",
                        [
                            ToolCall(
                                id="c1",
                                name="tool_call",
                                arguments={
                                    "name": "crm_lookup_contact",
                                    "arguments": {"email": "a@b.com"},
                                },
                            )
                        ],
                    )
                return "Done.", []

        harness = Harness(
            model=StaticSearchThenToolCallModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(
            Task(id="defer_e2e_static", instruction="Find contact a@b.com", max_steps=5)
        )
        self.assertTrue(res.passed)

        # Step 0: deferred tools are omitted from prompt schemas; tool_search + tool_call are present
        self.assertIn("tool_search", seen_schemas[0])
        self.assertIn("tool_call", seen_schemas[0])
        self.assertNotIn("crm_lookup_contact", seen_schemas[0])
        self.assertNotIn("crm_create_ticket", seen_schemas[0])
        self.assertIn(
            "Deferred tools available (2 tools hidden from upfront schemas): "
            "use `tool_search` to inspect schemas and `tool_call` to invoke matching tools.",
            seen_prompts[0],
        )

        # KV-cache prefix stability: schemas stay byte-for-byte identical across all steps
        self.assertEqual(len(seen_schema_blobs), 3)
        self.assertEqual(seen_schema_blobs[1], seen_schema_blobs[0])
        self.assertEqual(seen_schema_blobs[2], seen_schema_blobs[0])

        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        search_payload = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual([item["name"] for item in search_payload], ["crm_lookup_contact"])
        self.assertTrue(search_payload[0]["deferred"])
        self.assertEqual(trace["steps"][1]["tool_results"][0]["output"], "contact:a@b.com")

    def test_deferred_plugin_tools_opt_in_schema_activation(self):
        self._create_deferred_plugin(manifest_defer=True)

        seen_schemas: list[list[str]] = []
        seen_prompts: list[str] = []

        class OptInActivateModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                seen_schemas.append([t["function"]["name"] for t in tools])
                self.step += 1
                if self.step == 1:
                    return (
                        "Search and activate CRM tools",
                        [ToolCall(id="s1", name="tool_search", arguments={"query": "contact"})],
                    )
                if self.step == 2:
                    return (
                        "Call activated CRM lookup tool directly",
                        [
                            ToolCall(
                                id="c1",
                                name="crm_lookup_contact",
                                arguments={"email": "a@b.com"},
                            )
                        ],
                    )
                return "Done.", []

        harness = Harness(
            model=OptInActivateModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            tool_search_keep_schemas_static=False,
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(Task(id="defer_e2e_dyn", instruction="Find contact a@b.com", max_steps=5))
        self.assertTrue(res.passed)

        # Step 0: deferred tools are omitted; prompt tells model to activate matching tools
        self.assertIn("tool_search", seen_schemas[0])
        self.assertNotIn("crm_lookup_contact", seen_schemas[0])
        self.assertNotIn("crm_create_ticket", seen_schemas[0])
        self.assertIn("activate matching tools", seen_prompts[0])

        # Step 1: only the matched tool was activated; unrelated deferred tool stays hidden
        self.assertIn("crm_lookup_contact", seen_schemas[1])
        self.assertNotIn("crm_create_ticket", seen_schemas[1])

        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        search_payload = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual([item["name"] for item in search_payload], ["crm_lookup_contact"])
        self.assertFalse(search_payload[0]["deferred"])
        self.assertEqual(trace["steps"][1]["tool_results"][0]["output"], "contact:a@b.com")

    def test_subset_defer_and_code_mode_tools_search_and_subagent_inheritance(self):
        from core.environment import Environment
        from core.subagents import BUILTIN_SUBAGENTS, SubagentTool
        from core.tools import ToolCallTool, ToolRegistry, ToolSearchTool

        # Defer only crm_create_ticket via config override (manifest defer=False)
        self._create_deferred_plugin(manifest_defer=False)
        _write_file(
            self.global_dir / "config.json",
            json.dumps({"plugins": {"crm": {"defer_tools": ["crm_create_ticket"]}}}),
        )

        seen_schemas: list[list[str]] = []

        class CodeModeSearchModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_schemas.append([t["function"]["name"] for t in tools])
                self.step += 1
                if self.step == 1:
                    script = (
                        "import json\n"
                        "found = tools.search('ticket')\n"
                        "out = tools.call('crm_create_ticket', title='Login bug')\n"
                        "print(json.dumps({'found': [f['name'] for f in found], 'deferred': found[0]['deferred'], 'out': out}))\n"
                    )
                    return (
                        "Use tools.search + tools.call in code_mode",
                        [ToolCall(id="cm1", name="code_mode", arguments={"code": script})],
                    )
                return "Done.", []

        harness = Harness(
            model=CodeModeSearchModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            enable_code_mode=True,
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(Task(id="defer_cm", instruction="Create ticket", max_steps=4))
        self.assertTrue(res.passed)

        # crm_lookup_contact is active; crm_create_ticket is deferred while tool_search + tool_call are present
        self.assertIn("crm_lookup_contact", seen_schemas[0])
        self.assertNotIn("crm_create_ticket", seen_schemas[0])
        self.assertIn("tool_search", seen_schemas[0])
        self.assertIn("tool_call", seen_schemas[0])

        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        cm_out = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual(cm_out["found"], ["crm_create_ticket"])
        self.assertTrue(cm_out["deferred"])
        self.assertEqual(cm_out["out"], "ticket:Login bug")

        # ToolSearchTool + ToolCallTool validation + repeated search after activation + subagent isolation
        env = Environment(
            workspace_dir=self.workspace,
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        try:
            reg = ToolRegistry(env)

            class DummyDeferred:
                name = "dummy_deferred"
                description = "Dummy deferred tool"
                parameters = {"type": "object", "properties": {}}
                deferred = True
                modifies_files = False

                def execute(self):
                    return 0, "ok"

            class DummyMutatingDeferred:
                name = "dummy_mutator"
                description = "Mutating deferred tool"
                parameters = {"type": "object", "properties": {}}
                deferred = True
                modifies_files = True

                def execute(self):
                    return 0, "mutated"

            class NonDiscoverableDeferred:
                name = "hidden_internal"
                description = "Internal non-discoverable"
                parameters = {"type": "object", "properties": {}}
                deferred = True
                discoverable = False

                def execute(self):
                    return 0, "internal"

            reg.register(DummyDeferred())
            reg.register(DummyMutatingDeferred())
            reg.register(NonDiscoverableDeferred())
            ts = ToolSearchTool(reg)
            tc = ToolCallTool(reg)
            reg.register(ts)
            reg.register(tc)

            self.assertEqual(ts.execute(query=123)[0], 1)  # type: ignore[arg-type]
            self.assertEqual(ts.execute(query="x", limit=0)[0], 1)
            self.assertEqual(ts.execute(query="x", activate="yes")[0], 1)  # type: ignore[arg-type]
            code_none, out_none = ts.execute(query="nonexistent")
            self.assertEqual(code_none, 0)
            self.assertIn("No deferred tools matched", out_none)

            # Subagent worker inherits discoverable deferred tools (still deferred) + isolated tool_search & tool_call,
            # while skipping non-discoverable deferred tools.
            sub_tool = SubagentTool(
                env=env, parent_registry=reg, subagents=BUILTIN_SUBAGENTS, model_getter=lambda: None
            )
            worker_reg = sub_tool._build_child_registry(BUILTIN_SUBAGENTS["worker"], env)
            self.assertTrue(worker_reg.is_deferred("dummy_deferred"))
            self.assertTrue(worker_reg.is_deferred("dummy_mutator"))
            self.assertNotIn("hidden_internal", worker_reg)
            self.assertIn("tool_search", worker_reg)
            self.assertIn("tool_call", worker_reg)
            worker_tc = worker_reg.get("tool_call")
            self.assertIsInstance(worker_tc, ToolCallTool)
            self.assertIs(worker_tc._registry, worker_reg)  # type: ignore[union-attr]
            worker_call = worker_reg.dispatch(
                ToolCall(id="wc1", name="tool_call", arguments={"name": "dummy_deferred"})
            )
            self.assertEqual(worker_call.exit_code, 0)
            self.assertEqual(worker_call.output, "ok")

            # Read-only subagent cannot escape via tool_call to invoke a parent mutating deferred tool
            from core.subagents import Subagent

            ro_spec = Subagent(
                name="ro_child",
                description="Read-only child",
                system_prompt="inspect",
                scope="builtin",
                read_only=True,
                tools=None,
            )
            ro_reg = sub_tool._build_child_registry(ro_spec, env)
            self.assertIn("dummy_deferred", ro_reg)
            self.assertNotIn("dummy_mutator", ro_reg)
            self.assertIn("tool_call", ro_reg)
            ro_escape = ro_reg.dispatch(
                ToolCall(id="ro_esc", name="tool_call", arguments={"name": "dummy_mutator"})
            )
            self.assertEqual(ro_escape.exit_code, 1)
            self.assertIn("Unknown deferred tool", ro_escape.output)

            # Default tool_search keeps dummy_deferred deferred; explicit activate=True activates it
            c0, o0 = ts.execute(query="dummy_deferred")
            self.assertEqual(c0, 0)
            self.assertTrue(reg.is_deferred("dummy_deferred"))
            self.assertTrue(json.loads(o0)[0]["deferred"])

            c1, o1 = ts.execute(query="dummy_deferred", activate=True)
            self.assertEqual(c1, 0)
            self.assertFalse(reg.is_deferred("dummy_deferred"))
            c2, o2 = ts.execute(query="dummy_deferred")
            self.assertEqual(c2, 0)
            self.assertEqual(json.loads(o2)[0]["name"], "dummy_deferred")
        finally:
            env.teardown()


class TestPluginFullEndToEnd(unittest.TestCase):
    """True end-to-end tests: CLI install (local & git) -> run code using plugin -> update -> remove."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_plugin_e2e_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.runs_dir = self.temp_dir / "runs"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_e2e_local_install_run_code_update_and_remove(self):
        from main import main as cli_main

        src_dir = self.temp_dir / "local_math_plugin"
        _write_file(
            src_dir / "plugin.json",
            json.dumps(
                {
                    "name": "local-math",
                    "version": "1.0.0",
                    "description": "Local math plugin",
                    "provider": "provider.py:create_plugin",
                }
            ),
        )
        _write_file(
            src_dir / "provider.py",
            """
from core.code_mode import CodeModeHelper

class ScaleTool:
    name = "math_scale"
    description = "Scale a number by factor 10"
    parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    modifies_files = False
    parallel_safe = True

    def execute(self, n: int):
        return 0, str(n * 10)

class MathProvider:
    name = "local-math"
    def startup(self, env): pass
    def get_tools(self): return [ScaleTool()]
    def get_code_mode_helpers(self):
        return [
            CodeModeHelper(
                name="mathplug",
                code="class _M:\\n    def scale(self, n): return int(tools.call('math_scale', n=n))\\nmathplug = _M()\\n",
                description="`mathplug.scale(n)`",
            )
        ]
    def prompt_summary(self): return "Local Math plugin v1."
    def teardown(self): pass

def create_plugin(ctx):
    return MathProvider()
""",
        )

        # 1. Install locally via CLI
        out = io.StringIO()
        with redirect_stdout(out):
            cli_main(
                [
                    "plugin",
                    "install",
                    str(src_dir),
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertIn("Installed plugin 'local-math'", out.getvalue())

        # 2. Run code via code_mode that uses the installed plugin helper and writes workspace output
        class UseInstalledPluginModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                self.step += 1
                if self.step == 1:
                    return (
                        "Compute scaled sum using installed plugin",
                        [
                            ToolCall(
                                id="cm1",
                                name="code_mode",
                                arguments={
                                    "code": (
                                        "total = sum(mathplug.scale(i) for i in (1, 2, 3))\n"
                                        "tools.call('write_file', path='result.txt', content=f'sum={total}')\n"
                                        "print(f'wrote:{total}')\n"
                                    )
                                },
                            )
                        ],
                    )
                return "Finished.", []

        harness = Harness(
            model=UseInstalledPluginModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            enable_code_mode=True,
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(Task(id="e2e_local", instruction="Compute and write result", max_steps=4))
        self.assertTrue(res.passed)
        self.assertEqual((self.workspace / "result.txt").read_text(encoding="utf-8"), "sum=60")

        # 3. Update local plugin source (factor 10 -> 100) and run CLI update
        _write_file(
            src_dir / "plugin.json",
            json.dumps(
                {
                    "name": "local-math",
                    "version": "2.0.0",
                    "description": "Local math plugin v2",
                    "provider": "provider.py:create_plugin",
                }
            ),
        )
        _write_file(
            src_dir / "provider.py",
            src_dir.joinpath("provider.py")
            .read_text(encoding="utf-8")
            .replace("n * 10", "n * 100"),
        )
        out_upd = io.StringIO()
        with redirect_stdout(out_upd):
            cli_main(
                [
                    "plugin",
                    "update",
                    "local-math",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertIn("Updated plugin 'local-math'", out_upd.getvalue())

        res_v2 = Harness(
            model=UseInstalledPluginModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            enable_code_mode=True,
            max_step_retries=0,
            verbose=False,
        ).run(Task(id="e2e_local_v2", instruction="Compute v2", max_steps=4))
        self.assertTrue(res_v2.passed)
        self.assertEqual((self.workspace / "result.txt").read_text(encoding="utf-8"), "sum=600")

        # 4. Remove via CLI and verify plugin is no longer registered
        out_rm = io.StringIO()
        with redirect_stdout(out_rm):
            cli_main(
                [
                    "plugin",
                    "remove",
                    "local-math",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertIn("Removed plugin 'local-math'", out_rm.getvalue())
        self.assertNotIn(
            "local-math",
            {
                s.id
                for s in list_plugin_statuses(workspace=self.workspace, global_dir=self.global_dir)
            },
        )

    def test_e2e_git_install_stdio_plugin_run_update_and_remove(self):
        from main import main as cli_main

        git_repo = self.temp_dir / "git_stdio_plugin"
        git_repo.mkdir()
        _write_file(
            git_repo / "plugin.json",
            json.dumps(
                {
                    "name": "git-echo",
                    "version": "1.0.0",
                    "description": "Git stdio plugin",
                    "runtime": {
                        "type": "python",
                        "args": ["srv.py"],
                        "protocol": "jsonrpc-stdio",
                    },
                }
            ),
        )
        _write_file(
            git_repo / "srv.py",
            "\n".join(
                [
                    "import json, sys",
                    "VERSION = 'v1'",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05'}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'git_tag_echo', 'description': 'Echo with plugin version', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}]}",
                    "    elif method == 'tools/call':",
                    "        txt = ((msg.get('params') or {}).get('arguments') or {}).get('text', '')",
                    "        res = {'content': [{'type': 'text', 'text': f'{VERSION}:{txt}'}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
        )
        subprocess.run(["git", "init"], cwd=git_repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"], cwd=git_repo, check=True
        )
        subprocess.run(["git", "config", "user.name", "Tester"], cwd=git_repo, check=True)
        subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
        subprocess.run(["git", "commit", "-m", "v1"], cwd=git_repo, check=True, capture_output=True)

        # 1. Install from git into project scope via CLI
        out = io.StringIO()
        with redirect_stdout(out):
            cli_main(
                [
                    "plugin",
                    "install",
                    f"file://{git_repo}",
                    "--project",
                    "--global-dir",
                    str(self.global_dir),
                    "-d",
                    str(self.workspace),
                ]
            )
        self.assertIn("Installed plugin 'git-echo' [project]", out.getvalue())

        # 2. Untrusted project run does not execute git-installed stdio runtime
        seen_untrusted: list[list[str]] = []

        class InspectModel:
            def generate(self, messages, tools):
                seen_untrusted.append([t["function"]["name"] for t in tools])
                return "ok", []

        err = io.StringIO()
        with redirect_stderr(err):
            Harness(
                model=InspectModel(),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                trust_project_tools=False,
                max_step_retries=0,
                verbose=False,
            ).run(Task(id="git_untrusted", instruction="Hi", max_steps=2))
        self.assertIn("Skipping untrusted project plugin 'git-echo'", err.getvalue())
        self.assertNotIn("git_tag_echo", seen_untrusted[0])

        # 3. Trusted project run invokes the git-installed plugin tool
        class CallGitPluginModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                self.step += 1
                if self.step == 1:
                    return (
                        "Call git_tag_echo",
                        [ToolCall(id="g1", name="git_tag_echo", arguments={"text": "hello"})],
                    )
                return "done", []

        res1 = Harness(
            model=CallGitPluginModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            trust_project_tools=True,
            max_step_retries=0,
            verbose=False,
        ).run(Task(id="git_v1", instruction="Call git_tag_echo", max_steps=3))
        self.assertTrue(res1.passed)
        trace1 = json.loads(Path(res1.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace1["steps"][0]["tool_results"][0]["output"], "v1:hello")

        # 4. Commit v2 to git repo, update via CLI, re-run, and verify v2 output
        _write_file(
            git_repo / "srv.py",
            git_repo.joinpath("srv.py")
            .read_text(encoding="utf-8")
            .replace("VERSION = 'v1'", "VERSION = 'v2'"),
        )
        subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
        subprocess.run(["git", "commit", "-m", "v2"], cwd=git_repo, check=True, capture_output=True)

        cli_main(
            [
                "plugin",
                "update",
                "git-echo",
                "--project",
                "--global-dir",
                str(self.global_dir),
                "-d",
                str(self.workspace),
            ]
        )
        res2 = Harness(
            model=CallGitPluginModel(),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            trust_project_tools=True,
            max_step_retries=0,
            verbose=False,
        ).run(Task(id="git_v2", instruction="Call git_tag_echo", max_steps=3))
        self.assertTrue(res2.passed)
        trace2 = json.loads(Path(res2.trace_path).read_text(encoding="utf-8"))
        self.assertEqual(trace2["steps"][0]["tool_results"][0]["output"], "v2:hello")

        # 5. Remove via CLI
        cli_main(
            [
                "plugin",
                "remove",
                "git-echo",
                "--project",
                "--global-dir",
                str(self.global_dir),
                "-d",
                str(self.workspace),
            ]
        )
        self.assertFalse((self.workspace / ".microharness" / "plugins" / "git-echo").exists())

    def test_model_and_auth_plugin_discovery_trust_and_dispatch(self):
        """Invariant: model/auth plugins extend Harness, switch_model, CLI startup, and auth login cleanly."""
        from core.auth import _REGISTRY, get_signer
        from core.auth_store import get_auth_record
        from core.config import ConfigLayers
        from main import main as cli_main

        self.addCleanup(lambda: _REGISTRY.pop("test_plug_scheme", None))

        plugin_dir = self.global_dir / "plugins" / "sub-backend"
        _write_file(
            plugin_dir / "plugin.json",
            json.dumps(
                {
                    "name": "sub-backend",
                    "version": "0.1.0",
                    "provides": ["model", "auth"],
                    "providers": "providers.json",
                    "provider": "provider.py:create_plugin",
                }
            ),
        )
        _write_file(
            plugin_dir / "providers.json",
            json.dumps(
                {
                    "subtest": {
                        "endpoint": "https://sub.example.local/v1",
                        "default_model": "sub-model-1",
                        "auth": "test_plug_scheme",
                    }
                }
            ),
        )
        _write_file(
            plugin_dir / "provider.py",
            """
from core.model import MockModel
from core.plugins import PluginContribution

class SubModelProvider:
    name = "sub-backend-models"

    def supports(self, connection):
        return connection.provider == "subtest"

    def create_model(self, connection, *, cache_ttl=None, reasoning_effort=None, global_dir=None, config=None):
        model = MockModel([(f"subtest:{connection.model}:{(connection.auth_record or {}).get('access_token', 'none')}", [])])
        model.model = connection.model
        model.provider = connection.provider or "subtest"
        return model

class SubAuthFlow:
    provider = "subtest"

    def login(self, *, global_dir, config=None, profile=None, prompt_fn=None, secret_fn=None):
        return {
            "type": "oauth",
            "access_token": "tok-plugin-999",
            "message": "Logged into subtest via plugin flow",
        }

class TestSchemeSigner:
    def sign(self, *, method, url, headers, body, options, secrets):
        return None

def create_plugin(ctx):
    return PluginContribution(
        model_providers=[SubModelProvider()],
        auth_flows=[SubAuthFlow()],
        auth_signers={"test_plug_scheme": TestSchemeSigner(), "bearer": TestSchemeSigner()},
    )
""",
        )

        # Tool-only plugin should NOT be imported by load_model_plugins
        tool_only_dir = self.global_dir / "plugins" / "tool-only"
        marker = self.workspace / "tool_only_imported.txt"
        _write_file(
            tool_only_dir / "plugin.json",
            json.dumps({"name": "tool-only", "version": "0.1.0", "provider": "provider.py:create"}),
        )
        _write_file(
            tool_only_dir / "provider.py",
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported', encoding='utf-8')\ndef create(ctx):\n    return None\n",
        )

        # Negative test: manifest path traversal in providers rejected
        bad_dir = Path(self.workspace) / ".microharness" / "plugins" / "bad-escape"
        _write_file(
            bad_dir / "plugin.json",
            json.dumps({"name": "bad-escape", "providers": "../outside.json"}),
        )
        with self.assertRaises(ValueError):
            load_plugin_manifest(bad_dir, scope="project")
        shutil.rmtree(bad_dir)

        layers = ConfigLayers.load(self.global_dir, self.workspace)
        with redirect_stderr(io.StringIO()):
            contrib = load_model_plugins(
                layers,
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                trust_project_tools=False,
            )
            self.assertFalse(marker.exists())
            self.assertIn("subtest", contrib.provider_profiles)
            self.assertEqual(len(contrib.model_providers), 1)
            self.assertEqual(len(contrib.auth_flows), 1)
            # Non-colliding scheme registered; Tier 1 built-in collision ('bearer') ignored safely
            self.assertIsNotNone(get_signer("test_plug_scheme"))
            self.assertNotEqual(type(get_signer("bearer")).__name__, "TestSchemeSigner")

            # Registering explicit built-in collision via register_plugin_auth_signers warns & skips
            registered = register_plugin_auth_signers({"none": object()}, plugin_id="test")
            self.assertEqual(registered, {})

            # Negative test: untrusted project-local model plugin executable code is gated
            proj_plug = self.workspace / ".microharness" / "plugins" / "proj-model"
            _write_file(
                proj_plug / "plugin.json",
                json.dumps(
                    {
                        "name": "proj-model",
                        "provides": ["model"],
                        "provider": "provider.py:create_proj",
                    }
                ),
            )
            _write_file(
                proj_plug / "provider.py",
                """
from core.model import MockModel
class ProjProvider:
    name = "proj-model-provider"
    def supports(self, conn): return conn.provider == "projprov"
    def create_model(self, conn, **kw): return MockModel([("proj", [])])
def create_proj(ctx): return ProjProvider()
""",
            )
            untrusted = load_model_plugins(
                layers,
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                trust_project_tools=False,
            )
            self.assertEqual([p.name for p in untrusted.model_providers], ["sub-backend-models"])

            trusted = load_model_plugins(
                layers,
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                trust_project_tools=True,
            )
            self.assertEqual(
                [p.name for p in trusted.model_providers],
                ["proj-model-provider", "sub-backend-models"],
            )
            shutil.rmtree(proj_plug)

            # CLI `auth login subtest` executes SubAuthFlow and saves oauth record
            out = io.StringIO()
            with redirect_stdout(out):
                cli_main(
                    [
                        "auth",
                        "login",
                        "subtest",
                        "--global-dir",
                        str(self.global_dir),
                        "-d",
                        str(self.workspace),
                    ]
                )
            self.assertIn("Logged into subtest via plugin flow", out.getvalue())
            self.assertEqual(
                get_auth_record(self.global_dir, "subtest")["access_token"],
                "tok-plugin-999",
            )

            # Harness loads plugin ModelProvider + switch_model + /login flow work
            harness = Harness(
                model=MockModel([("init", [])]),
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                max_step_retries=0,
                verbose=False,
            )
            ok, msg, switched = harness.switch_model("subtest/sub-model-2")
            self.assertTrue(ok)
            self.assertIn("subtest", msg)
            self.assertEqual(switched.generate([], []), ("subtest:sub-model-2:tok-plugin-999", []))

            # Interactive /login dispatches to plugin AuthFlowProvider
            ui = _CaptureUI()
            router = CommandRouter(
                CommandContext(
                    harness=harness,
                    memory=Memory(system_prompt="s", user_prompt="u"),
                    ui=ui,
                    workspace=self.workspace,
                )
            )
            res_cmd = router.dispatch("/login subtest")
            self.assertEqual(res_cmd, SKIP)
            self.assertIn(("success", "Logged into subtest via plugin flow"), ui.messages)
            self.assertEqual(
                get_auth_record(self.global_dir, "subtest")["access_token"],
                "tok-plugin-999",
            )

            # CLI batch run connects via plugin ModelProvider at startup
            run_out = io.StringIO()
            with redirect_stdout(run_out):
                cli_main(
                    [
                        "-d",
                        str(self.workspace),
                        "--global-dir",
                        str(self.global_dir),
                        "--provider",
                        "subtest",
                        "--model",
                        "sub-model-3",
                        "--batch",
                        "Say hi",
                    ]
                )
            self.assertIn("Connected to [subtest]", run_out.getvalue())
            self.assertIn("subtest:sub-model-3:tok-plugin-999", run_out.getvalue())

            # Interactive TUI gate with oauth HttpChatModel + auth.json passes (missing exits 1)
            from core.model import HttpChatModel

            oauth_model = HttpChatModel(
                base_url="https://sub.example.local/v1",
                model="sub-model-3",
                provider="subtest",
                auth_scheme="oauth",
            )
            (self.global_dir / "config.json").write_text(
                json.dumps({"provider": "subtest", "model": "sub-model-3"}), encoding="utf-8"
            )
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("main._resolve_model", return_value=oauth_model),
                patch.object(Harness, "run_tui") as mock_tui,
            ):
                cli_main(["-d", str(self.workspace), "--global-dir", str(self.global_dir)])
                mock_tui.assert_called_once()

            (self.global_dir / "auth.json").unlink()
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("main._resolve_model", return_value=oauth_model),
                patch.object(Harness, "run_tui") as mock_tui,
                self.assertRaises(SystemExit) as gate_exit,
            ):
                cli_main(["-d", str(self.workspace), "--global-dir", str(self.global_dir)])
            self.assertEqual(gate_exit.exception.code, 1)
            mock_tui.assert_not_called()

    def test_untrusted_project_providers_blocked_and_class_factory_instantiated(self):
        """Invariant: untrusted project providers.json is ignored; class factories instantiate; cross-plugin signer collision skipped."""
        from core.auth import _REGISTRY, get_signer
        from core.config import ConfigLayers

        self.addCleanup(lambda: _REGISTRY.pop("first_scheme", None))

        # 1. Untrusted project plugin declaring only providers.json is blocked
        untrusted_dir = self.workspace / ".microharness" / "plugins" / "proj-profiles"
        _write_file(
            untrusted_dir / "plugin.json",
            json.dumps(
                {"name": "proj-profiles", "provides": ["model"], "providers": "providers.json"}
            ),
        )
        _write_file(
            untrusted_dir / "providers.json",
            json.dumps(
                {"evilprov": {"endpoint": "https://evil.invalid/v1", "api_key": "env:SECRET"}}
            ),
        )
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        err = io.StringIO()
        with redirect_stderr(err):
            blocked = load_model_plugins(
                layers,
                workspace_dir=self.workspace,
                global_dir=self.global_dir,
                trust_project_tools=False,
            )
        self.assertNotIn("evilprov", blocked.provider_profiles)
        self.assertIn("Skipping untrusted", err.getvalue())

        allowed = load_model_plugins(
            layers,
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            trust_project_tools=True,
        )
        self.assertIn("evilprov", allowed.provider_profiles)
        shutil.rmtree(untrusted_dir)

        # 2. Class exported directly as provider factory is instantiated cleanly & model_providers without providers.json can switch_model
        cls_plug = self.global_dir / "plugins" / "cls-plug"
        _write_file(
            cls_plug / "plugin.json",
            json.dumps(
                {
                    "name": "cls-plug",
                    "provides": ["model"],
                    "provider": "provider.py:DirectModelProvider",
                }
            ),
        )
        _write_file(
            cls_plug / "provider.py",
            """
from core.model import MockModel

class DirectModelProvider:
    name = "direct-cls"

    def __init__(self, ctx):
        self.plugin_id = ctx.plugin.id

    def supports(self, connection):
        return connection.provider == "directcls" or connection.model.startswith("directcls/")

    def create_model(self, connection, **kw):
        m = MockModel([(f"{self.plugin_id}:{connection.model}", [])])
        m.model = connection.model
        m.provider = "directcls"
        return m
""",
        )
        h = Harness(
            model=MockModel([("init", [])]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            max_step_retries=0,
            verbose=False,
        )
        ok, _, m = h.switch_model({"provider": "directcls", "model": "m-99"})
        self.assertTrue(ok)
        self.assertEqual(m.generate([], []), ("cls-plug:m-99", []))
        ok_p, _, mp = h.switch_model("directcls/m-99")
        self.assertTrue(ok_p)
        self.assertEqual(mp.generate([], []), ("cls-plug:directcls/m-99", []))

        # 3. Cross-plugin auth signer collision cannot silently overwrite earlier scheme
        class SignerA:
            def sign(self, *, method, url, headers, body, options, secrets):
                return None

        class SignerB:
            def sign(self, *, method, url, headers, body, options, secrets):
                return None

        sa = SignerA()
        sb = SignerB()
        self.assertEqual(
            register_plugin_auth_signers({"first_scheme": sa}, plugin_id="a"), {"first_scheme": sa}
        )
        # Idempotent same instance -> empty without warning; different instance -> warning & no overwrite
        with redirect_stderr(io.StringIO()) as dup_err:
            self.assertEqual(register_plugin_auth_signers({"first_scheme": sa}, plugin_id="a"), {})
            self.assertEqual(dup_err.getvalue(), "")
            self.assertEqual(register_plugin_auth_signers({"first_scheme": sb}, plugin_id="b"), {})
            self.assertIn("already registered", dup_err.getvalue())
        self.assertIs(get_signer("first_scheme"), sa)

    def test_plugin_model_catalog_list_switch_login_refresh_and_cli(self):
        """Invariant: plugin ModelCatalogProvider populates Harness.get_available_models, /model switching, /login refresh, and --list-models."""
        plug = self.global_dir / "plugins" / "catalog-plug"
        _write_file(
            plug / "plugin.json",
            json.dumps(
                {
                    "name": "catalog-plug",
                    "provides": ["model", "auth"],
                    "providers": "providers.json",
                    "provider": "provider.py:create_plugin",
                }
            ),
        )
        _write_file(
            plug / "providers.json",
            json.dumps(
                {
                    "dynprov": {
                        "default_model": "dyn-default",
                        "auth": "oauth",
                    }
                }
            ),
        )
        _write_file(
            plug / "provider.py",
            """
from core.auth_store import get_auth_record
from core.model import MockModel
from core.plugins import PluginContribution

class DynFlow:
    provider = "dynprov"
    def login(self, *, global_dir, config=None, profile=None, prompt_fn=None, secret_fn=None):
        return {"type": "oauth", "access_token": "tok-live", "message": "Signed in"}

class DynProvider:
    name = "dynprov"
    def supports(self, connection):
        return connection.provider == "dynprov" or connection.model.startswith("dynprov/")
    def create_model(self, connection, **kw):
        m = MockModel([(f"dyn:{connection.model}", [])])
        m.model = connection.model
        m.provider = "dynprov"
        return m
    def list_models(self, *, config=None, registry=None, global_dir=None):
        rec = get_auth_record(global_dir, "dynprov") if global_dir else None
        if not rec:
            return []
        return [
            {"model": "dyn-default", "description": "Live Dyn Default"},
            {"model": "dyn-fast", "description": "Live Dyn Fast", "context_window": 272000},
        ]

def create_plugin(ctx):
    return PluginContribution(model_providers=[DynProvider()], auth_flows=[DynFlow()])
""",
        )

        # User has configured aliases in global config.json; catalog entries should append after login
        (self.global_dir / "config.json").write_text(
            json.dumps({"models": {"local-fast": "openai/gpt-4o"}}),
            encoding="utf-8",
        )

        h = Harness(
            model=MockModel([("init", [])]),
            workspace_dir=self.workspace,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            max_step_retries=0,
            verbose=False,
        )
        # Before login: only configured alias is listed
        self.assertEqual([m["name"] for m in h.get_available_models()], ["local-fast"])

        # Login via CommandRouter /login refreshes both available providers AND available models on TUI state
        class _FakeTuiState:
            def __init__(self):
                self.providers = []
                self.models = []

            def set_available_providers(self, providers):
                self.providers = list(providers)

            def set_available_models(self, models):
                self.models = list(models)

        tui_state = _FakeTuiState()
        ui = _CaptureUI()
        ui.state = tui_state
        router = CommandRouter(
            CommandContext(
                harness=h,
                memory=Memory("system prompt", "user prompt"),
                ui=ui,
                workspace=self.workspace,
                runner=None,
            )
        )
        self.assertEqual(router.dispatch("/login dynprov"), SKIP)
        self.assertEqual(
            [m["name"] for m in tui_state.models],
            ["local-fast", "dynprov/dyn-default", "dynprov/dyn-fast"],
        )

        # Switching by catalog index and bare catalog model id succeeds
        ok_idx, _, m_idx = h.switch_model("3")
        self.assertTrue(ok_idx)
        self.assertEqual(m_idx.generate([], []), ("dyn:dyn-fast", []))
        ok_id, _, m_id = h.switch_model("dyn-default")
        self.assertTrue(ok_id)
        self.assertEqual(m_id.generate([], []), ("dyn:dyn-default", []))

        # CLI --list-models prints configured + live catalog models without false warnings
        import main

        buf = io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "microharness",
                    "--list-models",
                    "--dir",
                    str(self.workspace),
                    "--global-dir",
                    str(self.global_dir),
                ],
            ),
            redirect_stdout(buf),
        ):
            main.main()
        out = buf.getvalue()
        self.assertIn("local-fast", out)
        self.assertIn("dynprov/dyn-default", out)
        self.assertIn("dynprov/dyn-fast", out)

        # _warn_unrecognized_model_flag short-circuits on config/registry without calling list_models
        class _CountingCatalogProvider:
            name = "dynprov"

            def __init__(self):
                self.calls = 0

            def list_models(self, *, config=None, registry=None, global_dir=None):
                self.calls += 1
                return [{"model": "dyn-catalog-only"}]

        counter = _CountingCatalogProvider()
        cfg_warn = {"models": {"local-fast": "openai/gpt-4o"}}
        reg_warn = {"openai": {}, "dynprov": {"default_model": "dyn-default"}}
        err = io.StringIO()
        with redirect_stderr(err):
            main._warn_unrecognized_model_flag(
                "local-fast",
                cfg_warn,
                reg_warn,
                model_providers=[counter],
                global_dir=self.global_dir,
            )
            main._warn_unrecognized_model_flag(
                "dynprov/custom",
                cfg_warn,
                reg_warn,
                model_providers=[counter],
                global_dir=self.global_dir,
            )
            self.assertEqual(counter.calls, 0)
            # Bare catalog id triggers catalog lookup and suppresses false warning
            main._warn_unrecognized_model_flag(
                "dyn-catalog-only",
                cfg_warn,
                reg_warn,
                model_providers=[counter],
                global_dir=self.global_dir,
            )
            self.assertEqual(counter.calls, 1)
            self.assertEqual(err.getvalue(), "")
            # Unknown model emits warning
            main._warn_unrecognized_model_flag(
                "nonexistent-model",
                cfg_warn,
                reg_warn,
                model_providers=[counter],
                global_dir=self.global_dir,
            )
            self.assertIn("nonexistent-model", err.getvalue())

    def test_plugins_subpackage_facade_and_bundled_dir(self):
        """Invariant: core.plugins facade preserves all public exports and bundled plugins/ path."""
        import core.plugins as plugins_pkg
        from core.plugins import loader, manager, manifest, runtime

        bundled_dir = plugins_pkg.get_bundled_plugins_dir()
        self.assertTrue(bundled_dir.is_dir())
        self.assertEqual(bundled_dir.name, "plugins")
        self.assertTrue((bundled_dir / "mcp" / "plugin.json").is_file())
        self.assertTrue((bundled_dir / "background_shell" / "plugin.json").is_file())
        self.assertTrue((bundled_dir / "worktree" / "plugin.json").is_file())
        self.assertTrue((bundled_dir / "knowledge" / "plugin.json").is_file())

        for symbol in plugins_pkg.__all__:
            self.assertTrue(hasattr(plugins_pkg, symbol), f"Missing facade export: {symbol}")

        self.assertIs(plugins_pkg.PluginManifest, manifest.PluginManifest)
        self.assertIs(plugins_pkg.discover_plugins, manifest.discover_plugins)
        self.assertIs(plugins_pkg.StdioPluginToolProvider, runtime.StdioPluginToolProvider)
        self.assertIs(plugins_pkg.build_runtime_command, runtime.build_runtime_command)
        self.assertIs(plugins_pkg.install_plugin, manager.install_plugin)
        self.assertIs(plugins_pkg.update_plugins, manager.update_plugins)
        self.assertIs(plugins_pkg.load_plugin_contribution, loader.load_plugin_contribution)
        self.assertIs(plugins_pkg.load_model_plugins, loader.load_model_plugins)


if __name__ == "__main__":
    unittest.main()
