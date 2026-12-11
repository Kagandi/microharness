from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from core.config import ConfigLayers
from core.environment import (
    ContainerEnvironment,
    DockerEnvironment,
    Environment,
    GuardedEnvironment,
    ReadOnlyEnvironment,
    is_docker_available,
)
from core.harness import Harness
from core.model import MockModel
from core.plugins import PluginContext, discover_plugins, load_plugin_manifest
from core.protocols import CodeModeHelperProvider, ModelCancelledError, ToolProvider
from core.tools import ToolRegistry
from core.types import Task, ToolCall
from plugins.background_shell import (
    BackgroundShellConfig,
    BackgroundShellToolProvider,
    get_bg_default,
    load_bg_defaults,
)
from plugins.background_shell.config import resolve_bg_config
from plugins.background_shell.plugin import create_background_shell_plugin


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _is_pid_alive(pid)


def _force_reap_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


class _FakeDockerContainerEnv(Environment, ContainerEnvironment):
    container_name = "fake_bg_container"
    is_running = True

    def __init__(self, *, running: bool = True, init_workdir: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.is_running = running
        self.init_workdir = init_workdir
        self.signals_sent: list[tuple[str, int | str]] = []

    def signal_exec(
        self,
        exec_id: str,
        sig: str | int = signal.SIGTERM,
        timeout: float = 5.0,
    ) -> int:
        self.signals_sent.append((exec_id, sig))
        return 1


class TestBackgroundShellConfigAndPlugin(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_bg_cfg_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "ws"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_bundled_plugin_discovery_and_defaults(self):
        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        self.assertIn("background_shell", discovered)
        item = discovered["background_shell"]
        self.assertEqual(item.scope, "bundled")

        defaults = load_bg_defaults()
        self.assertEqual(defaults["enable_background_shell"], True)
        self.assertEqual(get_bg_default("bg_max_processes"), defaults["bg_max_processes"])
        self.assertGreater(defaults["bg_grace_timeout"], 0)
        self.assertGreater(defaults["bg_ring_buffer_lines"], 0)
        self.assertGreater(defaults["bg_max_spill_bytes"], 0)

        manifest = load_plugin_manifest(item.manifest.path, scope="bundled")
        self.assertEqual(manifest.id, "background_shell")
        self.assertEqual(
            [opt.dest for opt in manifest.cli],
            ["enable_background_shell", "enable_background_shell"],
        )

    def test_config_precedence_validation_and_untrusted_sandbox_guard(self):
        (self.global_dir / "config.json").write_text(
            json.dumps(
                {
                    "plugins": {
                        "background_shell": {
                            "bg_max_processes": 4,
                            "sandbox": {"mode": "os", "network": "none"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        proj_cfg = self.workspace / ".microharness"
        proj_cfg.mkdir(parents=True, exist_ok=True)
        (proj_cfg / "config.json").write_text(
            json.dumps(
                {
                    "plugins": {
                        "background_shell": {
                            "bg_max_processes": 6,
                            "sandbox": {"mode": "off", "inherit_host_env": True},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        manifest = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)[
            "background_shell"
        ].manifest

        ctx_untrusted = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config={},
            trust_project_tools=False,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )
        cfg_u = resolve_bg_config(ctx_untrusted)
        self.assertEqual(cfg_u.max_processes, 6)
        self.assertEqual(cfg_u.sandbox.mode, "os")
        self.assertEqual(cfg_u.sandbox.network, "none")
        self.assertFalse(cfg_u.sandbox.inherit_host_env)

        ctx_trusted = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config={"bg_max_processes": 3},
            trust_project_tools=True,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )
        cfg_t = resolve_bg_config(ctx_trusted)
        self.assertEqual(cfg_t.max_processes, 3)
        self.assertEqual(cfg_t.sandbox.mode, "off")
        self.assertTrue(cfg_t.sandbox.inherit_host_env)

        # Negative validation: invalid numeric settings raise ValueError
        bad_ctx = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config={"bg_max_processes": 0},
            trust_project_tools=False,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )
        with self.assertRaises(ValueError):
            resolve_bg_config(bad_ctx)

        bad_wait_ctx = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config={"bg_startup_wait_seconds": -1.0},
            trust_project_tools=False,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )
        with self.assertRaises(ValueError):
            resolve_bg_config(bad_wait_ctx)

        # Disabled via explicit config returns empty contribution
        off_ctx = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config={"enable_background_shell": False},
            trust_project_tools=False,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )
        contrib = create_background_shell_plugin(off_ctx)
        self.assertEqual(list(contrib.tool_providers), [])

        # Provider conforms to ToolProvider and CodeModeHelperProvider
        prov = BackgroundShellToolProvider()
        self.assertIsInstance(prov, ToolProvider)
        self.assertIsInstance(prov, CodeModeHelperProvider)


class TestBackgroundShellLifecycleAndBounds(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_bg_life_"))
        self.ws = self.temp_dir / "ws"
        self.logs = self.temp_dir / "logs"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.env = Environment(workspace_dir=self.ws, logs_dir=self.logs, cleanup_on_teardown=False)
        self.provider = BackgroundShellToolProvider()
        self.provider.startup(self.env)

    def tearDown(self):
        self.provider.teardown()
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _tools(self):
        return {t.name: t for t in self.provider.get_tools()}

    def test_start_http_server_wait_for_readiness_logs_and_kill(self):
        tools = self._tools()
        server_script = (
            "import http.server, socketserver, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200)\n"
            "        self.end_headers()\n"
            "        self.wfile.write(b'ok_from_bg')\n"
            "    def log_message(self, *args): pass\n"
            "srv = socketserver.TCPServer(('127.0.0.1', 0), H)\n"
            "print(f'READY:{srv.server_address[1]}', flush=True)\n"
            "sys.stderr.write('STDERR_BOOT_LINE\\n'); sys.stderr.flush()\n"
            "srv.serve_forever()\n"
        )
        code, start_out = tools["bg_start"].execute(
            command=f"{shlex.quote(sys.executable)} -c {shlex.quote(server_script)}",
            name="api",
            wait_seconds=0.05,
        )
        self.assertEqual(code, 0)
        start_data = json.loads(start_out)
        handle = start_data["handle"]
        self.assertTrue(handle.startswith("api-"))
        self.assertEqual(start_data["status"], "running")

        # Wait for readiness line via bg_status(wait_for=...)
        st_code, st_out = tools["bg_status"].execute(
            handle=handle,
            wait_for="STDERR_BOOT_LINE",
            wait_seconds=5.0,
        )
        self.assertEqual(st_code, 0)
        st_data = json.loads(st_out)
        self.assertEqual(st_data["status"], "running")
        self.assertTrue(st_data["matched"])
        self.assertIn("READY:", st_data["tail"])
        self.assertIn("STDERR_BOOT_LINE", st_data["tail"])

        # Extract ephemeral port and query the live server
        ready_line = next(
            line for line in st_data["tail"].splitlines() if line.startswith("READY:")
        )
        port = int(ready_line.split(":", 1)[1].strip())
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.read().decode("utf-8"), "ok_from_bg")

        # List all tracked handles
        list_code, list_out = tools["bg_status"].execute()
        self.assertEqual(list_code, 0)
        listed = json.loads(list_out)["processes"]
        self.assertEqual([p["handle"] for p in listed], [handle])

        # Kill cleanly and verify status + dead PID
        pid = st_data["pid"]
        kill_code, kill_out = tools["bg_kill"].execute(handle=handle, timeout=1.0)
        self.assertEqual(kill_code, 0)
        kill_data = json.loads(kill_out)
        self.assertEqual(kill_data["status"], "killed")
        self.assertFalse(kill_data["already_exited"])
        self.assertTrue(_wait_pid_dead(pid))

        # Second kill is idempotent
        kill2_code, kill2_out = tools["bg_kill"].execute(handle=handle)
        self.assertEqual(kill2_code, 0)
        self.assertTrue(json.loads(kill2_out)["already_exited"])

    def test_write_stdin_eof_and_nonzero_exit_capture(self):
        tools = self._tools()
        script = (
            "import sys; "
            "sys.stdout.write('PROMPT>'); sys.stdout.flush(); "
            "line = sys.stdin.readline().strip(); "
            "print(f'ECHO:{line}', flush=True); "
            "sys.exit(7)"
        )
        code, start_out = tools["bg_start"].execute(
            command=f"{sys.executable} -c {script!r}",
            wait_seconds=0.05,
        )
        self.assertEqual(code, 0)
        handle = json.loads(start_out)["handle"]

        # Partial line without newline is visible immediately
        st_code, st_out = tools["bg_status"].execute(
            handle=handle, wait_for="PROMPT>", wait_seconds=3.0
        )
        self.assertEqual(st_code, 0)
        self.assertTrue(json.loads(st_out)["matched"])

        w_code, w_out = tools["bg_write"].execute(handle=handle, input="hello_daemon\n", eof=True)
        self.assertEqual(w_code, 0)
        w_data = json.loads(w_out)
        self.assertEqual(w_data["bytes_written"], len(b"hello_daemon\n"))
        self.assertTrue(w_data["eof"])

        st2_code, st2_out = tools["bg_status"].execute(
            handle=handle, wait_for="ECHO:hello_daemon", wait_seconds=3.0
        )
        self.assertEqual(st2_code, 0)
        st2 = json.loads(st2_out)
        self.assertTrue(st2["matched"])
        # Wait briefly for exit code 7
        deadline = time.monotonic() + 2.0
        while st2["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
            _, s_raw = tools["bg_status"].execute(handle=handle)
            st2 = json.loads(s_raw)
        self.assertEqual(st2["status"], "exited")
        self.assertEqual(st2["exit_code"], 7)

        # Writing to exited process fails cleanly
        w_fail_code, w_fail_out = tools["bg_write"].execute(handle=handle, input="more\n")
        self.assertEqual(w_fail_code, 1)
        self.assertIn("already exited", w_fail_out)

    def test_bounded_ring_buffer_and_spillover_limits(self):
        cfg = BackgroundShellConfig(
            max_processes=2,
            ring_buffer_lines=4,
            max_line_chars=30,
            max_spill_bytes=160,
            default_tail_lines=10,
            max_tail_lines=10,
            max_input_bytes=16,
        )
        prov = BackgroundShellToolProvider(config=cfg)
        prov.startup(self.env)
        try:
            tools = {t.name: t for t in prov.get_tools()}
            script = "for i in range(15):\n    print(f'LINE_{i:02d}_' + ('X' * 50), flush=True)\n"
            code, out = tools["bg_start"].execute(
                command=f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}",
                wait_seconds=2.0,
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            handle = data["handle"]
            # Wait until exited
            deadline = time.monotonic() + 2.0
            while data["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.05)
                _, raw = tools["bg_status"].execute(handle=handle)
                data = json.loads(raw)

            self.assertEqual(data["status"], "exited")
            self.assertEqual(data["exit_code"], 0)
            self.assertEqual(data["total_lines"], 15)
            self.assertEqual(data["ring_lines"], 4)
            self.assertTrue(data["spill_truncated"])
            self.assertEqual(data["spill_bytes"], 160)

            tail_lines = data["tail"].splitlines()
            self.assertEqual(len(tail_lines), 4)
            self.assertTrue(tail_lines[0].startswith("LINE_11_"))
            self.assertTrue(tail_lines[-1].startswith("LINE_14_"))
            self.assertTrue(all(line.endswith("... [truncated]") for line in tail_lines))

            log_file = Path(data["log_path"])
            self.assertTrue(log_file.is_file())
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("log spillover capped at 160 bytes", log_text)
            self.assertLessEqual(len(log_text.encode("utf-8")), 240)
            # Spill file is readable via Environment.read_file
            self.assertIn("LINE_00_", self.env.read_file(str(log_file)))

            # Negative: bg_write input exceeding max_input_bytes
            c2, o2 = tools["bg_start"].execute(
                command=f"{sys.executable} -c 'import time; time.sleep(5)'",
                wait_seconds=0.05,
            )
            self.assertEqual(c2, 0)
            h2 = json.loads(o2)["handle"]
            w_err, w_msg = tools["bg_write"].execute(handle=h2, input="A" * 32)
            self.assertEqual(w_err, 1)
            self.assertIn("exceeds bg_max_input_bytes", w_msg)
        finally:
            prov.teardown()

    def test_negative_validation_max_processes_and_cwd_trapping(self):
        cfg = BackgroundShellConfig(max_processes=1, startup_wait_seconds=0.0)
        prov = BackgroundShellToolProvider(config=cfg)
        prov.startup(self.env)
        try:
            tools = {t.name: t for t in prov.get_tools()}

            # Validation failures
            self.assertEqual(tools["bg_start"].execute(command="   ")[0], 1)
            self.assertEqual(tools["bg_start"].execute(command="echo hi", env={"A=B": "1"})[0], 1)
            self.assertEqual(
                tools["bg_start"].execute(command="echo hi", env={"_MH_EXEC_ID": "x"})[0], 1
            )
            self.assertEqual(tools["bg_start"].execute(command="echo hi", wait_seconds=-1)[0], 1)
            self.assertEqual(
                tools["bg_start"].execute(command="echo hi", wait_seconds=True)[0],
                1,  # type: ignore[arg-type]
            )
            self.assertEqual(tools["bg_status"].execute(handle="missing-1")[0], 1)
            self.assertEqual(tools["bg_status"].execute(wait_for="ready")[0], 1)
            self.assertEqual(tools["bg_status"].execute(tail_lines=-1)[0], 1)
            self.assertEqual(tools["bg_kill"].execute(handle="missing-1")[0], 1)
            self.assertEqual(tools["bg_write"].execute(handle="missing-1", input="x")[0], 1)

            # Workspace cwd trapping: traversal, absolute outside, missing dir, symlink escape
            outside = self.temp_dir / "outside"
            outside.mkdir()
            (self.ws / "escape_link").symlink_to(outside)
            (self.ws / "valid_sub").mkdir()

            for bad_cwd in ("../outside", str(outside), "/etc", "escape_link", "does_not_exist"):
                with self.subTest(bad_cwd=bad_cwd):
                    c_bad, msg_bad = tools["bg_start"].execute(command="pwd", cwd=bad_cwd)
                    self.assertEqual(c_bad, 1)
                    self.assertIn("Error:", msg_bad)

            # Valid subdir inside workspace succeeds
            c_sub, out_sub = tools["bg_start"].execute(
                command="pwd", cwd="valid_sub", wait_seconds=1.0
            )
            self.assertEqual(c_sub, 0)
            h_sub = json.loads(out_sub)["handle"]
            _, st_sub = tools["bg_status"].execute(
                handle=h_sub, wait_for="valid_sub", wait_seconds=2.0
            )
            self.assertIn(str((self.ws / "valid_sub").resolve()), json.loads(st_sub)["tail"])

            # Max concurrent processes limit
            c_run, out_run = tools["bg_start"].execute(
                command=f"{sys.executable} -c 'import time; time.sleep(10)'",
                wait_seconds=0.05,
            )
            self.assertEqual(c_run, 0)
            h_run = json.loads(out_run)["handle"]

            c_cap, msg_cap = tools["bg_start"].execute(command="echo blocked")
            self.assertEqual(c_cap, 1)
            self.assertIn("Maximum concurrent background processes (1)", msg_cap)

            # Killing active process frees the slot
            self.assertEqual(tools["bg_kill"].execute(handle=h_run, force=True)[0], 0)
            c_after, _ = tools["bg_start"].execute(command="echo freed", wait_seconds=0.5)
            self.assertEqual(c_after, 0)
        finally:
            prov.teardown()

    def test_host_env_strips_sensitive_secrets_while_preserving_explicit_env(self):
        tools = self._tools()
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-secret-openai",
                "MICROHARNESS_TEST_SECRET": "top-secret-value",
            },
        ):
            script = (
                "import json, os; "
                "print(json.dumps({"
                "'openai': os.environ.get('OPENAI_API_KEY', 'MISSING'), "
                "'secret': os.environ.get('MICROHARNESS_TEST_SECRET', 'MISSING'), "
                "'custom': os.environ.get('APP_PORT', 'MISSING')"
                "}), flush=True)"
            )
            code, out = tools["bg_start"].execute(
                command=f"{sys.executable} -c {script!r}",
                env={"APP_PORT": "9090"},
                wait_seconds=2.0,
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            if data["status"] == "running":
                _, out2 = tools["bg_status"].execute(
                    handle=data["handle"], wait_for="APP_PORT", wait_seconds=2.0
                )
                data = json.loads(out2)
            payload = json.loads(data["tail"].strip())
            self.assertEqual(payload, {"openai": "MISSING", "secret": "MISSING", "custom": "9090"})


class TestBackgroundShellSecurityAndCleanup(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_bg_sec_"))
        self.ws = self.temp_dir / "ws"
        self.logs = self.temp_dir / "logs"
        self.runs = self.temp_dir / "runs"
        self.global_dir = self.temp_dir / "global"
        for d in (self.ws, self.logs, self.runs, self.global_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.env = Environment(workspace_dir=self.ws, logs_dir=self.logs, cleanup_on_teardown=False)

    def tearDown(self):
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_read_only_and_guarded_ask_mode_enforcement(self):
        # 1. ReadOnlyEnvironment blocks start, write, kill; allows bg_status
        ro_env = ReadOnlyEnvironment(self.env)
        prov_ro = BackgroundShellToolProvider()
        prov_ro.startup(ro_env)
        try:
            ro_tools = {t.name: t for t in prov_ro.get_tools()}
            self.assertTrue(ro_tools["bg_start"].modifies_files)
            self.assertTrue(ro_tools["bg_write"].modifies_files)
            self.assertTrue(ro_tools["bg_kill"].modifies_files)
            self.assertFalse(ro_tools["bg_status"].modifies_files)
            self.assertTrue(ro_tools["bg_status"].parallel_safe)

            c_s, o_s = ro_tools["bg_start"].execute(command="echo nope")
            self.assertEqual(c_s, 1)
            self.assertIn("read-only mode", o_s)

            c_w, o_w = ro_tools["bg_write"].execute(handle="bg-1", input="x")
            self.assertEqual(c_w, 1)
            self.assertIn("read-only mode", o_w)

            c_k, o_k = ro_tools["bg_kill"].execute(handle="bg-1")
            self.assertEqual(c_k, 1)
            self.assertIn("read-only mode", o_k)

            c_l, o_l = ro_tools["bg_status"].execute()
            self.assertEqual(c_l, 0)
            self.assertEqual(json.loads(o_l), {"processes": []})
        finally:
            prov_ro.teardown()

        # 2. GuardedEnvironment in ask mode prompts once per mutating tool call via ToolRegistry
        prompts: list[tuple[str, str]] = []

        def confirm(action: str, detail: str) -> bool:
            prompts.append((action, detail))
            return "DENY" not in detail

        guarded = GuardedEnvironment(self.env, mode="ask", confirm_handler=confirm)
        prov_ask = BackgroundShellToolProvider()
        prov_ask.startup(guarded)
        try:
            reg = ToolRegistry(guarded)
            for t in prov_ask.get_tools():
                reg.register(t)

            # Denied start
            res_deny = reg.dispatch(
                ToolCall(id="1", name="bg_start", arguments={"command": "echo DENY"}),
                step_index=1,
            )
            self.assertEqual(res_deny.exit_code, 1)
            self.assertIn("denied by user", res_deny.output.lower())
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0][0], "bg_start")

            # Approved start
            res_ok = reg.dispatch(
                ToolCall(
                    id="2",
                    name="bg_start",
                    arguments={
                        "command": f"{sys.executable} -c 'import sys, time; sys.stdin.readline(); time.sleep(5)'",
                        "wait_seconds": 0.05,
                    },
                ),
                step_index=2,
            )
            self.assertEqual(res_ok.exit_code, 0)
            self.assertEqual(len(prompts), 2)
            handle = json.loads(res_ok.output)["handle"]

            # bg_status does NOT prompt
            res_st = reg.dispatch(
                ToolCall(id="3", name="bg_status", arguments={"handle": handle}),
                step_index=3,
            )
            self.assertEqual(res_st.exit_code, 0)
            self.assertEqual(len(prompts), 2)

            # bg_write prompts once
            res_w = reg.dispatch(
                ToolCall(id="4", name="bg_write", arguments={"handle": handle, "input": "hi\n"}),
                step_index=4,
            )
            self.assertEqual(res_w.exit_code, 0)
            self.assertEqual(len(prompts), 3)
            self.assertEqual(prompts[2][0], "bg_write")

            # bg_kill prompts once
            res_k = reg.dispatch(
                ToolCall(id="5", name="bg_kill", arguments={"handle": handle, "force": True}),
                step_index=5,
            )
            self.assertEqual(res_k.exit_code, 0)
            self.assertEqual(len(prompts), 4)
            self.assertEqual(prompts[3][0], "bg_kill")

            # Switching GuardedEnvironment to read-only blocks subsequent starts
            guarded.mode = "read-only"
            res_ro = reg.dispatch(
                ToolCall(id="6", name="bg_start", arguments={"command": "echo blocked"}),
                step_index=6,
            )
            self.assertEqual(res_ro.exit_code, 1)
            self.assertIn("read-only mode", res_ro.output)
        finally:
            prov_ask.teardown()

    @unittest.skipUnless(os.name == "posix", "POSIX process group teardown test")
    def test_sigterm_to_sigkill_escalation_kills_grandchild_process_groups_zero_leaks(self):
        # Spawn a parent -> child -> grandchild where child & grandchild ignore SIGTERM.
        cfg = BackgroundShellConfig(grace_timeout=0.25, startup_wait_seconds=0.05)
        prov = BackgroundShellToolProvider(config=cfg)
        prov.startup(self.env)
        recorded_pids: list[int] = []
        try:
            tools = {t.name: t for t in prov.get_tools()}
            pid_file = self.ws / "pids.json"
            gc_pid_file = self.ws / "gc.pid"
            (self.ws / "grandchild.py").write_text(
                "import signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            (self.ws / "child.py").write_text(
                "import signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"g = subprocess.Popen([sys.executable, {str(self.ws / 'grandchild.py')!r}])\n"
                f"open({str(gc_pid_file)!r}, 'w').write(str(g.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            (self.ws / "parent.py").write_text(
                "import json, os, signal, subprocess, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                f"c = subprocess.Popen([sys.executable, {str(self.ws / 'child.py')!r}])\n"
                f"open({str(pid_file)!r}, 'w').write(json.dumps([os.getpid(), c.pid]))\n"
                "print('SPAWNED', flush=True)\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            code, out = tools["bg_start"].execute(
                command=f"{shlex.quote(sys.executable)} {shlex.quote(str(self.ws / 'parent.py'))}",
                wait_seconds=0.1,
            )
            self.assertEqual(code, 0)
            handle = json.loads(out)["handle"]
            _, st_out = tools["bg_status"].execute(
                handle=handle, wait_for="SPAWNED", wait_seconds=5.0
            )
            self.assertTrue(json.loads(st_out)["matched"])

            deadline = time.monotonic() + 3.0
            while not (self.ws / "gc.pid").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(pid_file.exists())
            self.assertTrue((self.ws / "gc.pid").exists())
            recorded_pids = json.loads(pid_file.read_text(encoding="utf-8"))
            recorded_pids.append(int((self.ws / "gc.pid").read_text(encoding="utf-8").strip()))
            self.assertTrue(all(_is_pid_alive(p) for p in recorded_pids))

            # bg_kill escalates SIGTERM -> SIGKILL after grace_timeout and kills all 3 PIDs
            k_code, k_out = tools["bg_kill"].execute(handle=handle, timeout=0.2)
            self.assertEqual(k_code, 0)
            self.assertEqual(json.loads(k_out)["status"], "killed")
            for p in recorded_pids:
                self.assertTrue(_wait_pid_dead(p), f"PID {p} leaked after bg_kill")
        finally:
            prov.teardown()
            for p in recorded_pids:
                _force_reap_pid(p)

    @unittest.skipUnless(os.name == "posix", "POSIX Environment.teardown hook test")
    def test_environment_teardown_cleans_up_background_processes_automatically(self):
        env2 = Environment(
            workspace_dir=self.temp_dir / "ws2",
            logs_dir=self.temp_dir / "logs2",
            cleanup_on_teardown=False,
        )
        prov = BackgroundShellToolProvider(config=BackgroundShellConfig(grace_timeout=0.2))
        prov.startup(env2)
        tools = {t.name: t for t in prov.get_tools()}
        pid_file = env2.workspace_dir / "child.pid"
        code, out = tools["bg_start"].execute(
            command=f"{sys.executable} -c \"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); print('UP', flush=True); time.sleep(60)\"",
            wait_seconds=0.1,
        )
        self.assertEqual(code, 0)
        handle = json.loads(out)["handle"]
        tools["bg_status"].execute(handle=handle, wait_for="UP", wait_seconds=3.0)
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        self.assertTrue(_is_pid_alive(child_pid))

        # Calling env2.teardown() without calling prov.teardown() still cleans up!
        env2.teardown()
        try:
            self.assertTrue(_wait_pid_dead(child_pid), "PID leaked after env.teardown()")
        finally:
            _force_reap_pid(child_pid)

    @unittest.skipUnless(os.name == "posix", "POSIX Harness teardown test")
    def test_harness_exit_exception_cancel_and_timeout_cleanup_zero_leaked_pids(self):
        spawned_pids: list[int] = []
        try:
            for mode in ("normal", "exception", "cancelled", "timeout"):
                with self.subTest(mode=mode):
                    pid_file = self.ws / f"pid_{mode}.txt"
                    if pid_file.exists():
                        pid_file.unlink()
                    cmd = (
                        f'{sys.executable} -c "import os, signal, time; '
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                        "print('STARTED', flush=True); "
                        'time.sleep(60)"'
                    )

                    class _LifecycleModel:
                        def __init__(self, test_mode: str, command: str = cmd):
                            self.step = 0
                            self.mode = test_mode
                            self.command = command

                        def generate(self, messages, tools):
                            self.step += 1
                            if self.step == 1:
                                return (
                                    "Start background daemon",
                                    [
                                        ToolCall(
                                            id="bg1",
                                            name="bg_start",
                                            arguments={
                                                "command": self.command,
                                                "wait_seconds": 0.5,
                                            },
                                        )
                                    ],
                                )
                            if self.step == 2:
                                return (
                                    "Check status",
                                    [
                                        ToolCall(
                                            id="bg2",
                                            name="bg_status",
                                            arguments={
                                                "handle": "bg-1",
                                                "wait_for": "STARTED",
                                                "wait_seconds": 3.0,
                                            },
                                        )
                                    ],
                                )
                            if self.mode == "exception":
                                raise RuntimeError("simulated model crash")
                            if self.mode == "cancelled":
                                raise ModelCancelledError("Esc pressed")
                            if self.mode == "timeout":
                                time.sleep(0.3)
                                return "still working", [
                                    ToolCall(id="bg3", name="bg_status", arguments={})
                                ]
                            return "All done", []

                    harness = Harness(
                        model=_LifecycleModel(mode),
                        workspace_dir=self.ws,
                        global_dir=self.global_dir,
                        runs_dir=self.runs,
                        max_step_retries=0,
                        step_retry_delay=0.0,
                        plugin_options={"bg_grace_timeout": 0.2},
                        verbose=False,
                    )
                    res = harness.run(
                        Task(
                            id=f"bg_{mode}",
                            instruction="Start daemon",
                            max_steps=5,
                            timeout_seconds=0.25 if mode == "timeout" else None,
                        )
                    )
                    if mode == "normal":
                        self.assertEqual(res.finish_reason, "completed")
                    elif mode == "exception":
                        self.assertEqual(res.finish_reason, "error")
                    elif mode == "cancelled":
                        self.assertEqual(res.finish_reason, "interrupted")
                    else:
                        self.assertEqual(res.finish_reason, "timeout")

                    self.assertTrue(pid_file.exists(), f"Missing pid file for {mode}")
                    pid = int(pid_file.read_text(encoding="utf-8").strip())
                    spawned_pids.append(pid)
                    self.assertTrue(
                        _wait_pid_dead(pid),
                        f"Background PID {pid} leaked after Harness.run ({mode})",
                    )
        finally:
            for p in spawned_pids:
                _force_reap_pid(p)

    def test_sandbox_mode_and_code_mode_helper_integration(self):
        model = MockModel(
            [
                (
                    "Start and stop via bg code_mode helper",
                    [
                        ToolCall(
                            id="cm1",
                            name="code_mode",
                            arguments={
                                "code": (
                                    "import json\n"
                                    f"res = bg.start(command={shlex.quote(sys.executable)!r} + ' -c \"import time; print(\\'CM_OK\\', flush=True); time.sleep(30)\"', wait_seconds=0.1)\n"
                                    "st = bg.status(handle=res['handle'], wait_for='CM_OK', wait_seconds=3.0)\n"
                                    "listed = bg.list()\n"
                                    "killed = bg.kill(handle=res['handle'])\n"
                                    "print(json.dumps({'matched': st['matched'], 'count': len(listed), 'status': killed['status'], 'tail': st.get('output_tail', ''), 'exit_code': st.get('exit_code')}))\n"
                                )
                            },
                        )
                    ],
                ),
                ("Done.", []),
            ]
        )
        harness = Harness(
            model=model,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs,
            sandbox=True,
            enable_code_mode=True,
            plugin_options={"bg_grace_timeout": 0.3},
            verbose=False,
        )
        res = harness.run(Task(id="bg_cm_sandbox", instruction="Test bg in code_mode", max_steps=4))
        self.assertTrue(res.passed)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        out = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual(
            {
                "matched": out["matched"],
                "count": out["count"],
                "status": out["status"],
            },
            {"matched": True, "count": 1, "status": "killed"},
            msg=f"Unexpected code_mode bg output: {out!r}",
        )

    def test_subagent_tool_isolation_and_cli_disable_flag(self):
        from main import _build_arg_parser

        # CLI exposes --background-shell / --no-background-shell
        parser = _build_arg_parser([])
        ns_off = parser.parse_args(["--no-background-shell"])
        self.assertFalse(ns_off.enable_background_shell)
        ns_on = parser.parse_args(["--background-shell"])
        self.assertTrue(ns_on.enable_background_shell)

        # Harness with enable_background_shell=False omits bg_* tools
        seen_off: list[list[str]] = []

        class _CaptureModel:
            def generate(self, messages, tools):
                seen_off.append([t["function"]["name"] for t in tools])
                return "ok", []

        h_off = Harness(
            model=_CaptureModel(),
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs,
            plugin_options={"enable_background_shell": False},
            verbose=False,
        )
        h_off.run(Task(id="bg_off", instruction="hi", max_steps=2))
        for name in ("bg_start", "bg_status", "bg_write", "bg_kill"):
            self.assertNotIn(name, seen_off[0])

        # Worker subagent inherits bg_* tools and parent Harness teardown kills worker-started process
        pid_file = self.ws / "worker_bg.pid"
        seen_by_step: list[list[str]] = []
        child_cmd = (
            f'{shlex.quote(sys.executable)} -c "import os, time; '
            f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "print('WORKER_BG', flush=True); time.sleep(60)\""
        )

        class _DelegationModel:
            def __init__(self):
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                seen_by_step.append([t["function"]["name"] for t in tools])
                if self.calls == 1:
                    return (
                        "Delegate to worker",
                        [
                            ToolCall(
                                id="sub1",
                                name="subagent",
                                arguments={"agent": "worker", "task": "Start bg process"},
                            )
                        ],
                    )
                if self.calls == 2:
                    return (
                        "Worker starts bg",
                        [
                            ToolCall(
                                id="w_bg",
                                name="bg_start",
                                arguments={"command": child_cmd, "wait_seconds": 0.5},
                            )
                        ],
                    )
                if self.calls == 3:
                    return (
                        "Worker checks status",
                        [
                            ToolCall(
                                id="w_st",
                                name="bg_status",
                                arguments={
                                    "handle": "bg-1",
                                    "wait_for": "WORKER_BG",
                                    "wait_seconds": 3.0,
                                },
                            )
                        ],
                    )
                return "Done", []

        h_sub = Harness(
            model=_DelegationModel(),
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs,
            plugin_options={"bg_grace_timeout": 0.2},
            verbose=False,
        )
        res_sub = h_sub.run(Task(id="bg_subagent", instruction="Delegate", max_steps=5))
        self.assertTrue(res_sub.passed)
        worker_tools = seen_by_step[1]
        for name in ("bg_start", "bg_status", "bg_write", "bg_kill"):
            self.assertIn(name, worker_tools)

        self.assertTrue(pid_file.exists())
        worker_pid = int(pid_file.read_text(encoding="utf-8").strip())
        try:
            self.assertTrue(_wait_pid_dead(worker_pid), "Worker-started bg PID leaked")
        finally:
            _force_reap_pid(worker_pid)


class TestBackgroundShellDockerIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_bg_docker_"))
        self.ws = self.temp_dir / "ws"
        self.logs = self.temp_dir / "logs"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_docker_mock_execution_never_escapes_to_host_and_signals_container(self):
        # 1. Stopped container fails closed without touching host
        stopped_env = _FakeDockerContainerEnv(
            running=False, workspace_dir=self.ws, logs_dir=self.logs, cleanup_on_teardown=False
        )
        prov_stopped = BackgroundShellToolProvider(docker=True)
        prov_stopped.startup(stopped_env)
        try:
            tools = {t.name: t for t in prov_stopped.get_tools()}
            c_stop, msg_stop = tools["bg_start"].execute(command="echo host_escape")
            self.assertEqual(c_stop, 1)
            self.assertEqual(msg_stop, "Error: Docker container environment is not running.")
        finally:
            prov_stopped.teardown()

        # 2. Running container executes via `docker exec` and signals container on kill
        running_env = _FakeDockerContainerEnv(
            running=True,
            init_workdir="/app",
            workspace_dir=self.ws,
            logs_dir=self.logs,
            cleanup_on_teardown=False,
        )
        (self.ws / "sub").mkdir()
        prov = BackgroundShellToolProvider(
            config=BackgroundShellConfig(grace_timeout=0.2, startup_wait_seconds=0.0),
            docker=True,
        )
        prov.startup(running_env)
        try:
            tools = {t.name: t for t in prov.get_tools()}

            # /workspace/../etc must be rejected
            c_esc, msg_esc = tools["bg_start"].execute(command="echo nope", cwd="/workspace/../etc")
            self.assertEqual(c_esc, 1)
            self.assertIn("outside workspace", msg_esc)

            captured_cmd: list[list[str]] = []

            class _FakePopen:
                def __init__(self, cmd, **kwargs):
                    captured_cmd.append(list(cmd))
                    self.pid = 99999
                    self.stdin = None
                    self.stdout = None
                    self._rc: int | None = None

                def poll(self):
                    return self._rc

                def wait(self, timeout=None):
                    if self._rc is None:
                        raise subprocess.TimeoutExpired(cmd=captured_cmd[0], timeout=timeout or 0)
                    return self._rc

                def kill(self):
                    self._rc = -9

            with patch("plugins.background_shell.manager.subprocess.Popen", side_effect=_FakePopen):
                c_ok, out_ok = tools["bg_start"].execute(
                    command="python3 -m http.server 8000",
                    cwd="/app/sub",
                )
            self.assertEqual(c_ok, 0)
            data = json.loads(out_ok)
            self.assertEqual(data["backend"], "docker")
            self.assertEqual(data["cwd"], "/workspace/sub")
            self.assertEqual(captured_cmd[0][:4], ["docker", "exec", "-i", "-w"])
            self.assertEqual(captured_cmd[0][4], "/workspace/sub")
            self.assertIn("fake_bg_container", captured_cmd[0])

            # Killing sends SIGTERM then SIGKILL via container.signal_exec
            k_code, k_out = tools["bg_kill"].execute(handle=data["handle"], timeout=0.05)
            self.assertEqual(k_code, 0)
            self.assertEqual(json.loads(k_out)["status"], "killed")
            self.assertEqual(len(running_env.signals_sent), 2)
            self.assertEqual(running_env.signals_sent[0][1], signal.SIGTERM)
            self.assertEqual(running_env.signals_sent[1][1], signal.SIGKILL)
        finally:
            prov.teardown()

    def test_docker_environment_signal_exec_and_teardown_hook_order(self):
        d_env = DockerEnvironment.__new__(DockerEnvironment)
        Environment.__init__(
            d_env, workspace_dir=self.ws, logs_dir=self.logs, cleanup_on_teardown=False
        )
        d_env.container_name = "unit_test_ctr"
        d_env._container_started = True

        with self.assertRaises(ValueError):
            d_env.signal_exec("mh_123", "INVALID_SIG")

        with patch("core.environment.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="2\n", stderr=""
            )
            count = d_env.signal_exec("mh_abc", signal.SIGTERM, timeout=2.0)
            self.assertEqual(count, 2)
            self.assertEqual(mock_run.call_args.args[0][:3], ["docker", "exec", "unit_test_ctr"])

            # Verify teardown hooks run before `docker rm -f`
            events: list[str] = []
            d_env.register_teardown_hook(lambda: events.append("hook_ran"))

            def _fake_rm(cmd, **kwargs):
                events.append(f"cmd:{' '.join(cmd[:3])}")
                return subprocess.CompletedProcess(args=cmd, returncode=0)

            mock_run.side_effect = _fake_rm
            d_env.teardown()
            self.assertEqual(events, ["hook_ran", "cmd:docker rm -f"])

    @unittest.skipUnless(is_docker_available(), "Docker daemon not available")
    def test_real_docker_background_process_execution_and_cleanup(self):
        d_env = DockerEnvironment(
            image="python:3.11",
            workspace_dir=self.ws,
            logs_dir=self.logs,
            network="none",
            cleanup_on_teardown=False,
        )
        prov = BackgroundShellToolProvider(
            config=BackgroundShellConfig(grace_timeout=0.5),
            docker=True,
        )
        prov.startup(d_env)
        try:
            tools = {t.name: t for t in prov.get_tools()}
            code, out = tools["bg_start"].execute(
                command=(
                    'python3 -c "import os, time; '
                    "print(f'CTR_PID:{os.getpid()}', flush=True); "
                    'time.sleep(60)"'
                ),
                wait_seconds=0.2,
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            handle = data["handle"]
            self.assertEqual(data["backend"], "docker")
            self.assertEqual(data["log_path"], f"/var/log/microharness/bg_{handle}.log")

            st_code, st_out = tools["bg_status"].execute(
                handle=handle, wait_for="CTR_PID:", wait_seconds=5.0
            )
            self.assertEqual(st_code, 0)
            st_data = json.loads(st_out)
            self.assertTrue(st_data["matched"])
            ctr_pid = int(st_data["tail"].split("CTR_PID:", 1)[1].splitlines()[0].strip())

            # Process is alive inside container
            rc_alive, _ = d_env.execute_bash(f"kill -0 {ctr_pid}")
            self.assertEqual(rc_alive, 0)

            # Kill inside container cleanly
            k_code, k_out = tools["bg_kill"].execute(handle=handle, timeout=0.5)
            self.assertEqual(k_code, 0)
            self.assertEqual(json.loads(k_out)["status"], "killed")

            rc_dead, _ = d_env.execute_bash(f"kill -0 {ctr_pid}")
            self.assertNotEqual(rc_dead, 0)
        finally:
            prov.teardown()
            d_env.teardown()


if __name__ == "__main__":
    unittest.main()
