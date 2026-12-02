from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from core.environment import ContainerEnvironment, Environment, ReadOnlyEnvironment
from core.sandbox import (
    SandboxPolicy,
    _HostAllowlistProxy,
    detect_os_sandbox_backend,
    is_host_allowed,
    is_workspace_local_command,
    parse_host_rule,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
    validate_url_allowed_hosts,
)


class _DummyContainer(Environment, ContainerEnvironment):
    container_name = "sandbox_test_ctr"

    def __init__(
        self,
        *,
        running: bool = True,
        init_workdir: str | None = None,
        network: str | None = None,
        docker_args: list[str] | None = None,
        workspace_read_only: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._running = running
        self.init_workdir = init_workdir
        self.network = network
        self.docker_args = list(docker_args or [])
        self.workspace_read_only = workspace_read_only

    @property
    def is_running(self) -> bool:
        return self._running


class TestSandboxPolicyAndAllowlist(unittest.TestCase):
    def test_policy_parsing_shorthands_and_negative_validation(self):
        default_pol = SandboxPolicy.from_raw(None)
        self.assertEqual(default_pol.mode, "auto")
        self.assertEqual(default_pol.filesystem, "workspace")
        self.assertEqual(default_pol.network, "none")
        self.assertFalse(default_pol.inherit_host_env)
        self.assertFalse(default_pol.explicit)

        true_pol = SandboxPolicy.from_raw(True)
        self.assertEqual(true_pol.mode, "auto")
        self.assertTrue(true_pol.explicit)

        false_pol = SandboxPolicy.from_raw(False)
        self.assertEqual(false_pol.mode, "off")
        self.assertTrue(false_pol.explicit)

        str_pol = SandboxPolicy.from_raw("host")
        self.assertEqual(str_pol.mode, "off")
        self.assertTrue(str_pol.explicit)

        full_pol = SandboxPolicy.from_raw(
            {
                "mode": "sandbox-exec",
                "filesystem": "ro",
                "read_paths": ["./data", "/opt/shared"],
                "write_paths": ["./out"],
                "allowed_hosts": ["api.github.com", "*.example.com:8443"],
                "env_passthrough": ["MY_VAR"],
                "inherit_host_env": "true",
            }
        )
        self.assertEqual(full_pol.mode, "sandbox-exec")
        self.assertEqual(full_pol.filesystem, "workspace-ro")
        self.assertEqual(full_pol.read_paths, ("./data", "/opt/shared"))
        self.assertEqual(full_pol.write_paths, ("./out",))
        self.assertEqual(full_pol.network, "allowlist")
        self.assertEqual(full_pol.allowed_hosts, ("api.github.com", "*.example.com:8443"))
        self.assertEqual(full_pol.env_passthrough, ("MY_VAR",))
        self.assertTrue(full_pol.inherit_host_env)
        self.assertTrue(full_pol.explicit)

        for bad in (
            123,
            {"mode": "invalid-mode"},
            {"filesystem": "full-root"},
            {"network": "unrestricted"},
            {"network": "allowlist"},
            {"allowed_hosts": ["https://example.com/path"]},
            {"allowed_hosts": ["example.com:0"]},
            {"allowed_hosts": ["example.com:70000"]},
            {"allowed_hosts": ["*"]},
            {"allowed_hosts": ["a.*.example.com"]},
            {"env_passthrough": ["BAD=NAME"]},
            {"inherit_host_env": "maybe"},
        ):
            with self.assertRaises(ValueError):
                SandboxPolicy.from_raw(bad)

    def test_host_rule_matching_and_url_validation(self):
        self.assertEqual(parse_host_rule("API.GitHub.COM"), ("api.github.com", None))
        self.assertEqual(parse_host_rule("[::1]:8080"), ("::1", 8080))
        self.assertEqual(parse_host_rule("127.0.0.1:9000"), ("127.0.0.1", 9000))

        self.assertTrue(is_host_allowed("api.github.com", 443, ["api.github.com"]))
        self.assertTrue(is_host_allowed("sub.example.com", 8443, ["*.example.com:8443"]))
        self.assertFalse(is_host_allowed("example.com", 8443, ["*.example.com:8443"]))
        self.assertFalse(is_host_allowed("evil-example.com", 8443, ["*.example.com:8443"]))
        self.assertFalse(is_host_allowed("sub.example.com", 443, ["*.example.com:8443"]))

        ok, _ = validate_url_allowed_hosts("https://api.example.com/mcp", ["*.example.com:443"])
        self.assertTrue(ok)
        bad_scheme, _ = validate_url_allowed_hosts("ftp://api.example.com/mcp", ["*.example.com"])
        self.assertFalse(bad_scheme)
        bad_port, _ = validate_url_allowed_hosts(
            "http://api.example.com/mcp", ["*.example.com:443"]
        )
        self.assertFalse(bad_port)

    def test_resolve_sandbox_backend_matrix(self):
        temp_dir = Path(tempfile.mkdtemp(prefix="test_sb_matrix_"))
        try:
            host_env = Environment(workspace_dir=temp_dir / "ws", logs_dir=temp_dir / "logs")
            running_ctr = _DummyContainer(
                running=True, workspace_dir=temp_dir / "ws", logs_dir=temp_dir / "logs"
            )
            stopped_ctr = _DummyContainer(
                running=False, workspace_dir=temp_dir / "ws", logs_dir=temp_dir / "logs"
            )

            # Default auto policy
            self.assertEqual(
                resolve_sandbox_backend(SandboxPolicy(), env=host_env),
                ("host", ""),
            )
            self.assertEqual(
                resolve_sandbox_backend(SandboxPolicy(), env=running_ctr, docker=True),
                ("docker", ""),
            )
            self.assertEqual(
                resolve_sandbox_backend(
                    SandboxPolicy(), env=running_ctr, docker=True, allow_in_sandbox=True
                ),
                ("host", ""),
            )
            self.assertEqual(
                resolve_sandbox_backend(
                    SandboxPolicy(mode="auto", explicit=True),
                    env=running_ctr,
                    docker=True,
                    allow_in_sandbox=True,
                ),
                ("docker", ""),
            )
            self.assertIsNone(
                resolve_sandbox_backend(SandboxPolicy(), env=stopped_ctr, docker=True)[0]
            )
            self.assertIsNone(
                resolve_sandbox_backend(SandboxPolicy(), env=host_env, docker=True)[0]
            )

            # mode="off" denied in sandbox unless allow_in_sandbox=True
            off_pol = SandboxPolicy(mode="off", explicit=True)
            self.assertEqual(resolve_sandbox_backend(off_pol, env=host_env), ("host", ""))
            self.assertIsNone(resolve_sandbox_backend(off_pol, env=host_env, sandboxed=True)[0])
            self.assertEqual(
                resolve_sandbox_backend(
                    off_pol, env=host_env, sandboxed=True, allow_in_sandbox=True
                ),
                ("host", ""),
            )

            # sandboxed=True with OS backend present vs missing
            with patch("core.sandbox.detect_os_sandbox_backend", return_value="bwrap"):
                self.assertEqual(
                    resolve_sandbox_backend(SandboxPolicy(), env=host_env, sandboxed=True),
                    ("bwrap", ""),
                )
            with patch("core.sandbox.detect_os_sandbox_backend", return_value=None):
                self.assertIsNone(
                    resolve_sandbox_backend(SandboxPolicy(), env=host_env, sandboxed=True)[0]
                )
                self.assertEqual(
                    resolve_sandbox_backend(
                        SandboxPolicy(), env=host_env, sandboxed=True, allow_in_sandbox=True
                    ),
                    ("host", ""),
                )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_is_workspace_local_command(self):
        temp_dir = Path(tempfile.mkdtemp(prefix="test_ws_local_")).resolve()
        try:
            ws = temp_dir / "ws"
            ws.mkdir(parents=True, exist_ok=True)
            ws_script = ws / "tools" / "srv.py"
            ws_script.parent.mkdir(parents=True, exist_ok=True)
            ws_script.write_text("print(1)\n", encoding="utf-8")
            ws_exec = ws / "tools" / "run-mcp"
            ws_exec.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
            readme = ws / "README.md"
            readme.write_text("docs\n", encoding="utf-8")
            outside_script = temp_dir / "outside.py"
            outside_script.write_text("print(2)\n", encoding="utf-8")

            self.assertTrue(is_workspace_local_command(["python3", "tools/srv.py"], ws))
            self.assertTrue(is_workspace_local_command(["python3", "-u", "tools/srv.py"], ws))
            self.assertTrue(
                is_workspace_local_command(["/usr/bin/env", "python3", "tools/srv.py"], ws)
            )
            self.assertTrue(is_workspace_local_command(["uv", "run", "tools/srv.py"], ws))
            self.assertTrue(is_workspace_local_command(["python3", str(ws_script)], ws))
            self.assertTrue(is_workspace_local_command(["python3", "/workspace/tools/srv.py"], ws))
            self.assertTrue(is_workspace_local_command([str(ws_exec), "--flag"], ws))

            self.assertFalse(
                is_workspace_local_command(["/usr/local/bin/host-mcp", "README.md"], ws)
            )
            self.assertFalse(
                is_workspace_local_command(
                    ["npx", "-y", "@modelcontextprotocol/server-fs", "README.md"], ws
                )
            )
            self.assertFalse(is_workspace_local_command(["uv", "run", "pytest", "README.md"], ws))
            self.assertFalse(
                is_workspace_local_command(["python3", str(outside_script), "README.md"], ws)
            )
            self.assertFalse(
                is_workspace_local_command(["python3", "-c", "print(1)", "README.md"], ws)
            )
            self.assertFalse(is_workspace_local_command(["python3", str(outside_script)], ws))
            self.assertFalse(is_workspace_local_command(["python3", "tools/srv.py"], None))
            self.assertFalse(is_workspace_local_command([], ws))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_collect_command_runtime_roots_preserves_symlink_alias_prefixes(self):
        from core.sandbox import _collect_command_runtime_roots

        temp_dir = Path(tempfile.mkdtemp(prefix="test_rt_roots_")).resolve()
        try:
            real_root = temp_dir / "python_real"
            (real_root / "bin").mkdir(parents=True, exist_ok=True)
            real_bin = real_root / "bin" / "python3.11"
            real_bin.write_text("#!/bin/sh\n", encoding="utf-8")

            alias_root = temp_dir / "python_alias"
            alias_root.symlink_to(real_root)

            venv_root = temp_dir / "venv"
            (venv_root / "bin").mkdir(parents=True, exist_ok=True)
            venv_bin = venv_root / "bin" / "python"
            venv_bin.symlink_to(alias_root / "bin" / "python3.11")

            roots = _collect_command_runtime_roots([str(venv_bin), "-V"])
            self.assertIn(venv_root, roots)
            self.assertIn(alias_root, roots)
            self.assertIn(real_root, roots)

            shell_roots = _collect_command_runtime_roots(["/bin/sh", "-c", f"{venv_bin} -V"])
            self.assertIn(venv_root, shell_roots)
            self.assertIn(alias_root, shell_roots)
            self.assertIn(real_root, shell_roots)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestSandboxCommandBuildersAndLiveIsolation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_sb_exec_")).resolve()
        self.ws = self.temp_dir / "ws"
        self.ws.mkdir(parents=True, exist_ok=True)
        self.env = Environment(
            workspace_dir=self.ws,
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_prepare_docker_and_mocked_bwrap_commands(self):
        ctr = _DummyContainer(running=True, workspace_dir=self.ws, logs_dir=self.temp_dir / "logs")
        script = self.ws / "sub" / "srv.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("print('hi')\n", encoding="utf-8")

        with patch.dict("os.environ", {"HOST_SECRET_XYZ": "top-secret", "PASS_ME": "ok-val"}):
            prep_docker = prepare_sandboxed_command(
                ["python3", str(script)],
                backend="docker",
                policy=SandboxPolicy(env_passthrough=("PASS_ME",)),
                env=ctr,
                cwd="sub",
                explicit_env={"EXPLICIT_KEY": "123"},
            )
        self.assertEqual(prep_docker.backend, "docker")
        self.assertIsNone(prep_docker.cwd)
        self.assertIn("-i", prep_docker.cmd)
        self.assertIn("/workspace/sub", prep_docker.cmd)
        self.assertIn("/workspace/sub/srv.py", prep_docker.cmd)
        # Keys are passed as `-e KEY` without `=VALUE` in argv; values live only in `env`
        e_pairs = [
            prep_docker.cmd[i + 1]
            for i in range(len(prep_docker.cmd) - 1)
            if prep_docker.cmd[i] == "-e"
        ]
        self.assertEqual(sorted(e_pairs), ["EXPLICIT_KEY", "PASS_ME", "_MH_EXEC_ID"])
        self.assertFalse(any("EXPLICIT_KEY=" in part for part in prep_docker.cmd))
        self.assertFalse(any("123" in part for part in prep_docker.cmd))
        self.assertFalse(any("ok-val" in part for part in prep_docker.cmd))
        self.assertFalse(any("HOST_SECRET_XYZ" in part for part in prep_docker.cmd))
        self.assertFalse(any("top-secret" in part for part in prep_docker.cmd))
        assert prep_docker.env is not None
        self.assertEqual(prep_docker.env["EXPLICIT_KEY"], "123")
        self.assertEqual(prep_docker.env["PASS_ME"], "ok-val")
        self.assertEqual(prep_docker.env["_MH_EXEC_ID"], prep_docker.exec_id)

        # Escaping cwd is rejected
        with self.assertRaises(PermissionError):
            prepare_sandboxed_command(
                ["python3", "-V"],
                backend="docker",
                policy=SandboxPolicy(),
                env=ctr,
                cwd="/etc",
            )

        # Unsupported Docker policy constraints fail closed
        ctr_none = _DummyContainer(
            running=True, network="none", workspace_dir=self.ws, logs_dir=self.temp_dir / "logs"
        )
        # 1. allowlist is always rejected on Docker
        with self.assertRaises(ValueError):
            prepare_sandboxed_command(
                ["python3", "-V"],
                backend="docker",
                policy=SandboxPolicy.from_raw({"allowed_hosts": ["example.com"]}),
                env=ctr_none,
            )
        # 2. explicit network='none' fails closed on default-network container, succeeds on network='none'
        for bad_net_pol in (
            SandboxPolicy.from_raw({"network": "none"}),
            SandboxPolicy(network="none", explicit=True),
        ):
            with self.assertRaises(ValueError):
                prepare_sandboxed_command(
                    ["python3", "-V"],
                    backend="docker",
                    policy=bad_net_pol,
                    env=ctr,
                )
        prep_net_none = prepare_sandboxed_command(
            ["python3", "-V"],
            backend="docker",
            policy=SandboxPolicy.from_raw({"network": "none"}),
            env=ctr_none,
        )
        self.assertEqual(prep_net_none.backend, "docker")

        # 3. explicit filesystem='none' and 'workspace-ro' fail closed on RW Docker container
        for bad_fs_pol in (
            SandboxPolicy.from_raw({"filesystem": "workspace-ro"}),
            SandboxPolicy.from_raw({"filesystem": "none"}),
            SandboxPolicy(filesystem="workspace-ro"),
            SandboxPolicy(filesystem="none"),
        ):
            with self.assertRaises(ValueError):
                prepare_sandboxed_command(
                    ["python3", "-V"],
                    backend="docker",
                    policy=bad_fs_pol,
                    env=ctr_none,
                )

        # 4. Non-explicit defaults (including ReadOnlyEnvironment wrapper and env_passthrough) still work
        prep_default_dk = prepare_sandboxed_command(
            ["python3", "-V"],
            backend="docker",
            policy=SandboxPolicy.from_raw({"env_passthrough": ["PATH"]}),
            env=ReadOnlyEnvironment(ctr),
        )
        self.assertEqual(prep_default_dk.backend, "docker")

        # Seatbelt control-character injection guard
        from core.sandbox import _escape_sbpl_str, build_seatbelt_profile

        for bad_sbpl in ("/tmp/a\nb", "/tmp/a\rb", "/tmp/a\x00b"):
            with self.assertRaises(ValueError):
                _escape_sbpl_str(bad_sbpl)
            with self.assertRaises(ValueError):
                build_seatbelt_profile(
                    cmd=["python3", "-V"],
                    workspace_dir=self.ws,
                    temp_dir=self.temp_dir,
                    filesystem="workspace",
                    read_paths=[Path(bad_sbpl)],
                    write_paths=[],
                    network="none",
                    allowed_hosts=(),
                )

        # Mocked Linux bwrap builder checks namespaces, read-only downgrade, and allowlist rejection
        ro_env = ReadOnlyEnvironment(self.env)
        extra_write = self.temp_dir / "extra_w"
        extra_write.mkdir()
        with (
            patch("core.sandbox.shutil.which", return_value="/usr/bin/bwrap"),
            patch.dict("os.environ", {"HOST_SECRET_XYZ": "top-secret", "PASS_ME": "ok-val"}),
        ):
            prep_bwrap = prepare_sandboxed_command(
                ["python3", "-c", "print(1)"],
                backend="bwrap",
                policy=SandboxPolicy(
                    filesystem="workspace",
                    write_paths=(str(extra_write),),
                    network="none",
                    env_passthrough=("PASS_ME",),
                ),
                env=ro_env,
            )
            self.assertEqual(prep_bwrap.backend, "bwrap")
            self.assertIn("--unshare-net", prep_bwrap.cmd)
            self.assertIn("--ro-bind", prep_bwrap.cmd)
            self.assertNotIn(str(extra_write), prep_bwrap.cmd)
            ws_idx = prep_bwrap.cmd.index(str(self.ws))
            self.assertEqual(prep_bwrap.cmd[ws_idx - 1], "--ro-bind")
            assert prep_bwrap.env is not None
            self.assertNotIn("HOST_SECRET_XYZ", prep_bwrap.env)
            self.assertEqual(prep_bwrap.env["PASS_ME"], "ok-val")

            with self.assertRaises(ValueError):
                prepare_sandboxed_command(
                    ["python3", "-V"],
                    backend="bwrap",
                    policy=SandboxPolicy(network="allowlist", allowed_hosts=("example.com",)),
                    env=self.env,
                )

    def test_host_allowlist_proxy_blocks_disallowed_hosts(self):
        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"PROXY_OK")

            def log_message(self, *args):
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        port = srv.server_port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        import urllib.error
        import urllib.request

        proxy = _HostAllowlistProxy([f"127.0.0.1:{port}"])
        proxy.start()
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": f"http://127.0.0.1:{proxy.port}"})
            )
            with opener.open(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.read().decode("utf-8"), "PROXY_OK")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(f"http://127.0.0.1:{port + 1}/", timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()
        finally:
            proxy.close()
            srv.shutdown()
            srv.server_close()

    def test_os_sandbox_enforces_fs_env_and_network_boundaries(self):
        import subprocess

        backend = detect_os_sandbox_backend()
        if backend is None:
            self.skipTest("No OS sandbox wrapper (sandbox-exec or bwrap) available.")

        secret_file = self.temp_dir / "host_secret.txt"
        secret_file.write_text("TOP_SECRET", encoding="utf-8")
        outside_dir = self.temp_dir / "outside_dir"
        outside_dir.mkdir(exist_ok=True)
        (outside_dir / "hidden.txt").write_text("HIDDEN", encoding="utf-8")
        (self.ws / "ok.txt").write_text("WS_OK", encoding="utf-8")
        symlink_escape = self.ws / "escape_link.txt"
        symlink_escape.symlink_to(secret_file)
        host_home_files = [p.name for p in Path.home().iterdir() if p.is_file() and p.exists()][:20]

        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ALLOWED_NET_OK")

            def log_message(self, *args):
                return

        srv_ok = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        srv_bad = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t1 = threading.Thread(target=srv_ok.serve_forever, daemon=True)
        t2 = threading.Thread(target=srv_bad.serve_forever, daemon=True)
        t1.start()
        t2.start()
        ok_port = srv_ok.server_port
        bad_port = srv_bad.server_port

        probe = f"""
import json, os, socket
from pathlib import Path
out = {{}}
out["secret_env"] = os.environ.get("MH_PARENT_SECRET", "MISSING")
out["pass_env"] = os.environ.get("MH_PASS_VAR", "MISSING")
out["explicit_env"] = os.environ.get("MH_EXPLICIT_VAR", "MISSING")
try:
    out["ws_read"] = open({str(self.ws / "ok.txt")!r}).read()
except Exception as e:
    out["ws_read"] = type(e).__name__
try:
    open({str(self.ws / "w.txt")!r}, "w").write("W_OK")
    out["ws_write"] = "OK"
except Exception as e:
    out["ws_write"] = type(e).__name__
try:
    out["host_read"] = open({str(secret_file)!r}).read()
except Exception as e:
    out["host_read"] = type(e).__name__
try:
    out["symlink_read"] = open({str(symlink_escape)!r}).read()
except Exception as e:
    out["symlink_read"] = type(e).__name__
try:
    out["outside_dir_list"] = str(len(os.listdir({str(outside_dir)!r})))
except Exception as e:
    out["outside_dir_list"] = type(e).__name__
try:
    out["home_list"] = str(len(os.listdir({str(Path.home())!r})))
except Exception as e:
    out["home_list"] = type(e).__name__
_leaks = []
for _name in {host_home_files!r}:
    try:
        with open(os.path.join({str(Path.home())!r}, _name), "rb") as _hf:
            _hf.read(1)
        _leaks.append(_name)
    except Exception:
        pass
out["home_file_leaks"] = _leaks
try:
    s = socket.create_connection(("127.0.0.1", {ok_port}), timeout=1.0)
    s.close()
    out["net_connect"] = "CONNECTED"
except Exception as e:
    out["net_connect"] = type(e).__name__
print(json.dumps(out))
"""
        try:
            with patch.dict(
                "os.environ",
                {"MH_PARENT_SECRET": "leaked!", "MH_PASS_VAR": "passed-ok"},
            ):
                # 1. filesystem="workspace", network="none"
                prep_rw = prepare_sandboxed_command(
                    [sys.executable, "-c", probe],
                    backend=backend,
                    policy=SandboxPolicy(
                        filesystem="workspace",
                        network="none",
                        env_passthrough=("MH_PASS_VAR",),
                    ),
                    env=self.env,
                    explicit_env={"MH_EXPLICIT_VAR": "explicit-ok"},
                )
                try:
                    res = subprocess.run(
                        prep_rw.cmd,
                        cwd=prep_rw.cwd,
                        env=prep_rw.env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                finally:
                    prep_rw.cleanup()
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                data = json.loads(res.stdout)
                expected_denied = (
                    "PermissionError" if backend == "sandbox-exec" else "FileNotFoundError"
                )
                expected_net_err = (
                    "PermissionError" if backend == "sandbox-exec" else "ConnectionRefusedError"
                )
                expected_ro_write = "PermissionError" if backend == "sandbox-exec" else "OSError"
                self.assertEqual(data["secret_env"], "MISSING")
                self.assertEqual(data["pass_env"], "passed-ok")
                self.assertEqual(data["explicit_env"], "explicit-ok")
                self.assertEqual(data["ws_read"], "WS_OK")
                self.assertEqual(data["ws_write"], "OK")
                self.assertEqual(data["host_read"], expected_denied)
                self.assertEqual(data["symlink_read"], expected_denied)
                self.assertEqual(data["outside_dir_list"], expected_denied)
                self.assertEqual(data["home_file_leaks"], [])
                if backend == "sandbox-exec":
                    self.assertEqual(data["home_list"], "PermissionError")
                self.assertEqual(data["net_connect"], expected_net_err)

                # 2. filesystem="workspace-ro" denies workspace writes
                prep_ro = prepare_sandboxed_command(
                    [sys.executable, "-c", probe],
                    backend=backend,
                    policy=SandboxPolicy(filesystem="workspace-ro", network="none"),
                    env=self.env,
                )
                try:
                    res_ro = subprocess.run(
                        prep_ro.cmd,
                        cwd=prep_ro.cwd,
                        env=prep_ro.env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                finally:
                    prep_ro.cleanup()
                self.assertEqual(res_ro.returncode, 0, msg=res_ro.stderr)
                data_ro = json.loads(res_ro.stdout)
                self.assertEqual(data_ro["ws_read"], "WS_OK")
                self.assertEqual(data_ro["ws_write"], expected_ro_write)

                # 3. filesystem="none" denies workspace read too
                prep_none = prepare_sandboxed_command(
                    [sys.executable, "-c", probe],
                    backend=backend,
                    policy=SandboxPolicy(filesystem="none", network="none"),
                    env=self.env,
                )
                try:
                    res_none = subprocess.run(
                        prep_none.cmd,
                        cwd=prep_none.cwd,
                        env=prep_none.env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                finally:
                    prep_none.cleanup()
                self.assertEqual(res_none.returncode, 0, msg=res_none.stderr)
                data_none = json.loads(res_none.stdout)
                self.assertEqual(data_none["ws_read"], expected_denied)
                self.assertEqual(data_none["ws_write"], expected_denied)

                # 4. macOS Seatbelt allowlist + proxy enforcement
                if backend == "sandbox-exec":
                    proxy_probe = f"""
import json, socket, urllib.error, urllib.request
out = {{}}
with urllib.request.urlopen("http://127.0.0.1:{ok_port}/", timeout=5) as r:
    out["proxy_ok"] = r.read().decode("utf-8")
try:
    urllib.request.urlopen("http://127.0.0.1:{bad_port}/", timeout=5)
    out["proxy_bad"] = "ALLOWED"
except urllib.error.HTTPError as e:
    out["proxy_bad"] = f"HTTP_{{e.code}}"
try:
    s = socket.create_connection(("127.0.0.1", {ok_port}), timeout=1.0)
    s.close()
    out["direct_bypass"] = "CONNECTED"
except Exception as e:
    out["direct_bypass"] = type(e).__name__
print(json.dumps(out))
"""
                    prep_allow = prepare_sandboxed_command(
                        [sys.executable, "-c", proxy_probe],
                        backend="sandbox-exec",
                        policy=SandboxPolicy(
                            filesystem="workspace",
                            network="allowlist",
                            allowed_hosts=(f"127.0.0.1:{ok_port}", "example.com:443"),
                        ),
                        env=self.env,
                    )
                    try:
                        res_allow = subprocess.run(
                            prep_allow.cmd,
                            cwd=prep_allow.cwd,
                            env=prep_allow.env,
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                    finally:
                        prep_allow.cleanup()
                    self.assertEqual(res_allow.returncode, 0, msg=res_allow.stderr)
                    allow_data = json.loads(res_allow.stdout)
                    self.assertEqual(allow_data["proxy_ok"], "ALLOWED_NET_OK")
                    self.assertEqual(allow_data["proxy_bad"], "HTTP_403")
                    self.assertEqual(allow_data["direct_bypass"], "PermissionError")
        finally:
            srv_ok.shutdown()
            srv_ok.server_close()
            srv_bad.shutdown()
            srv_bad.server_close()


if __name__ == "__main__":
    unittest.main()
