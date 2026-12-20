import tempfile
import unittest
from pathlib import Path

from core.environment import (
    DockerEnvironment,
    Environment,
    GuardedEnvironment,
    ReadOnlyEnvironment,
    is_docker_available,
    validate_read_only_bash,
)


class TestEnvironment(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.env = Environment(workspace_dir=self.temp_dir, cleanup_on_teardown=True)

    def tearDown(self):
        self.env.teardown()

    def test_populate_and_read_files(self):
        self.env.populate_files(
            {
                "a.txt": "Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
                "nested/b.py": "x = 42",
            }
        )

        content = self.env.read_file("a.txt")
        self.assertIn("Line 1", content)
        self.assertIn("Line 5", content)

        # Slice lines 2 to 4
        slice_content = self.env.read_file("a.txt", start_line=2, end_line=4)
        self.assertNotIn("Line 1", slice_content)
        self.assertIn("Line 2", slice_content)
        self.assertIn("Line 4", slice_content)
        self.assertNotIn("Line 5", slice_content)

        # Slice beyond file length returns informative message
        out_of_bounds = self.env.read_file("a.txt", start_line=10)
        self.assertIn("beyond end of file", out_of_bounds)

    def test_read_missing_file_raises_not_found(self):
        with self.assertRaises(FileNotFoundError):
            self.env.read_file("does_not_exist.txt")

    def test_sandbox_path_traversal_prevention(self):
        # 1. Relative traversal
        with self.assertRaises(PermissionError):
            self.env.resolve_path("../../etc/passwd")

        # 2. Absolute path outside sandbox
        with self.assertRaises(PermissionError):
            self.env.resolve_path("/etc/passwd")

        # 3. Hidden trick traversal
        with self.assertRaises(PermissionError):
            self.env.resolve_path("sub/../../../../etc/shadow")

    def test_bash_nonzero_exit_and_stderr(self):
        # Verify stderr is captured and non-zero exit codes are preserved
        exit_code, output = self.env.execute_bash(
            "python3 -c 'import sys; sys.stderr.write(\"CRASH_TRACE\"); sys.exit(42)'"
        )
        self.assertEqual(exit_code, 42)
        self.assertIn("CRASH_TRACE", output)

    def test_bash_timeout_kill(self):
        exit_code, output = self.env.execute_bash(
            "python3 -c 'import time; time.sleep(5)'", timeout=0.1
        )
        self.assertEqual(exit_code, 124)
        self.assertIn("timed out after 0.1", output)

    def test_bash_timeout_kills_process_group_and_captures_partial_output(self):
        """Invariant: Host POSIX timeout sends SIGKILL to the entire process group and preserves flushed output."""
        import os
        import signal
        import time

        pid_file = Path(self.temp_dir) / "grandchild.pid"
        cmd = (
            "python3 -c "
            f'"import os, subprocess, sys, time; '
            f"p = subprocess.Popen(['sleep', '60']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
            "print('PARTIAL_BEFORE_TIMEOUT', flush=True); "
            'time.sleep(60)"'
        )
        exit_code, output = self.env.execute_bash(cmd, timeout=0.35)
        self.assertEqual(exit_code, 124)
        self.assertIn("timed out after 0.35", output)
        self.assertIn("PARTIAL_BEFORE_TIMEOUT", output)

        if pid_file.exists():
            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Give the kernel a brief moment to reap the killed child process
            alive = True
            for _ in range(20):
                try:
                    os.kill(grandchild_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    alive = False
                    break
            if alive:
                try:
                    os.kill(grandchild_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.assertFalse(alive, f"Grandchild pid {grandchild_pid} survived timeout killpg")

    def test_allowed_read_dirs_permits_external_read(self):
        allowed_dir = Path(tempfile.mkdtemp(prefix="allowed_dir_"))
        external_file = allowed_dir / "global_skill.md"
        external_file.write_text("global skill body", encoding="utf-8")

        env = Environment(workspace_dir=self.temp_dir, allowed_read_dirs=[allowed_dir])
        content = env.read_file(str(external_file))
        self.assertIn("global skill body", content)

    def test_write_outside_workspace_strictly_denied_even_in_allowed_read_dirs(self):
        allowed_dir = Path(tempfile.mkdtemp(prefix="allowed_dir_"))
        env = Environment(workspace_dir=self.temp_dir, allowed_read_dirs=[allowed_dir])

        with self.assertRaises(PermissionError):
            env.write_file(str(allowed_dir / "overwrite.txt"), "malicious write")

    def test_read_outside_workspace_and_allowed_read_dirs_raises_permission_error(self):
        unauthorized_dir = Path(tempfile.mkdtemp(prefix="unauthorized_"))
        unauth_file = unauthorized_dir / "private.txt"
        unauth_file.write_text("private", encoding="utf-8")

        env = Environment(workspace_dir=self.temp_dir, allowed_read_dirs=[])
        with self.assertRaises(PermissionError):
            env.read_file(str(unauth_file))

    def test_sibling_directory_prefix_traversal_prevention(self):
        # Sibling directory starting with same prefix must be denied
        sibling_dir = Path(f"{self.temp_dir}_sibling")
        sibling_dir.mkdir(exist_ok=True)
        sibling_file = sibling_dir / "secret.txt"
        sibling_file.write_text("secret", encoding="utf-8")

        with self.assertRaises(PermissionError):
            self.env.resolve_path(str(sibling_file))
        with self.assertRaises(PermissionError):
            self.env.resolve_read_path(str(sibling_file))

    def test_edit_file_exact_replacement_success(self):
        self.env.write_file("code.py", "def compute():\n    return 41\n")
        count, msg = self.env.edit_file("code.py", "return 41", "return 42")
        self.assertEqual(count, 1)
        self.assertIn("Successfully replaced", msg)
        self.assertEqual(
            self.env.read_file("code.py"), "   1 | def compute():\n   2 |     return 42\n"
        )

    def test_edit_file_not_found_raises_value_error(self):
        self.env.write_file("code.py", "x = 1\n")
        with self.assertRaises(ValueError) as ctx:
            self.env.edit_file("code.py", "x = 99", "x = 2")
        self.assertIn("Target string not found", str(ctx.exception))

    def test_edit_file_ambiguous_multiple_matches_raises_value_error(self):
        self.env.write_file("code.py", "alpha\nline = 10\nbeta\nline = 10\ngamma\n")
        with self.assertRaises(ValueError) as ctx:
            self.env.edit_file("code.py", "line = 10", "line = 20")
        msg = str(ctx.exception)
        self.assertIn("found 2 times", msg)
        self.assertIn("at lines: 2, 4", msg)
        self.assertIn("must be unique", msg)
        self.assertEqual(
            Path(self.temp_dir, "code.py").read_text(encoding="utf-8"),
            "alpha\nline = 10\nbeta\nline = 10\ngamma\n",
        )

    def test_edit_file_trailing_whitespace_and_crlf_fallback(self):
        self.env.write_file("code.py", "def greet():\n    msg = 'hi'   \n    return msg\n")
        count, msg = self.env.edit_file(
            "code.py",
            "    msg = 'hi'\r\n    return msg",
            "    msg = 'hello'\r\n    return msg",
        )
        self.assertEqual(count, 1)
        self.assertIn("Successfully replaced", msg)
        self.assertIn("whitespace normalization", msg)
        self.assertEqual(
            Path(self.temp_dir, "code.py").read_text(encoding="utf-8"),
            "def greet():\n    msg = 'hello'\n    return msg\n",
        )

    def test_edit_file_dedent_reindent_fallback(self):
        original = (
            "class Calc:\n    def add(self, a, b):\n        res = a + b\n        return res\n"
        )
        self.env.write_file("calc.py", original)
        count, msg = self.env.edit_file(
            "calc.py",
            "def add(self, a, b):\n    res = a + b\n    return res",
            "def add(self, a, b):\n    res = a + b + 1\n    return res",
        )
        self.assertEqual(count, 1)
        self.assertIn("Successfully replaced", msg)
        self.assertEqual(
            Path(self.temp_dir, "calc.py").read_text(encoding="utf-8"),
            (
                "class Calc:\n"
                "    def add(self, a, b):\n"
                "        res = a + b + 1\n"
                "        return res\n"
            ),
        )

    def test_edit_file_stripped_line_fallback_mixed_indent(self):
        self.env.write_file("mixed.py", "def f():\n    if True:\n        return 1\n")
        count, _ = self.env.edit_file(
            "mixed.py",
            "  if True:\n    return 1",
            "  if True:\n      return 2",
        )
        self.assertEqual(count, 1)
        self.assertEqual(
            Path(self.temp_dir, "mixed.py").read_text(encoding="utf-8"),
            "def f():\n    if True:\n        return 2\n",
        )

    def test_edit_file_normalized_ambiguous_rejected(self):
        original = "def a():\n    x = 1\n    return x\n\ndef b():\n    x = 1\n    return x   \n"
        self.env.write_file("dup.py", original)
        with self.assertRaises(ValueError) as ctx:
            self.env.edit_file("dup.py", "x = 1\nreturn x", "x = 2\nreturn x")
        msg = str(ctx.exception)
        self.assertIn("matched 2 times", msg)
        self.assertIn("at lines: 2, 6", msg)
        self.assertIn("must be unique", msg)
        self.assertEqual(Path(self.temp_dir, "dup.py").read_text(encoding="utf-8"), original)

    def test_edit_file_zero_matches_includes_closest_block_and_lines(self):
        self.env.write_file(
            "orders.py",
            (
                "def subtotal(price, qty):\n"
                "    if qty <= 0:\n"
                "        return 0\n"
                "    # compute\n"
                "    total = price * qty\n"
                "    return total\n"
                "\n"
                "def done():\n"
                "    pass\n"
            ),
        )
        with self.assertRaises(ValueError) as ctx:
            self.env.edit_file(
                "orders.py",
                "    total = price * quantity\n    return total",
                "    total = price * quantity\n    return total + 1",
            )
        msg = str(ctx.exception)
        self.assertIn("Target string not found", msg)
        self.assertIn("lines 5-6", msg)
        self.assertIn("   5 |     total = price * qty", msg)
        self.assertIn("   6 |     return total", msg)

    def test_edit_file_zero_matches_negative_cases(self):
        # Empty file
        self.env.write_file("empty.py", "")
        with self.assertRaises(ValueError) as ctx_empty:
            self.env.edit_file("empty.py", "x = 1", "x = 2")
        self.assertIn("File is empty", str(ctx_empty.exception))

        # Completely unrelated target string
        self.env.write_file("small.py", "x = 1\n")
        with self.assertRaises(ValueError) as ctx_unrel:
            self.env.edit_file("small.py", "zzzzzzzzzzzz", "y = 2")
        self.assertIn("No close match found", str(ctx_unrel.exception))

        # Whitespace-only target must never match blank lines via normalization
        self.env.write_file("blanks.py", "a = 1\n\nb = 2\n")
        with self.assertRaises(ValueError) as ctx_ws:
            self.env.edit_file("blanks.py", "   \n", "c = 3\n")
        self.assertIn("Target string not found", str(ctx_ws.exception))

    def test_edit_file_normalized_deletion_and_no_trailing_newline(self):
        self.env.write_file("no_eol.py", "a = 1\n    b = 2  ")
        count, _ = self.env.edit_file("no_eol.py", "      b = 2", "      b = 3")
        self.assertEqual(count, 1)
        self.assertEqual(
            Path(self.temp_dir, "no_eol.py").read_text(encoding="utf-8"), "a = 1\n    b = 3"
        )

        self.env.write_file("del.py", "a = 1\n    b = 2\nc = 3\n")
        count_del, _ = self.env.edit_file("del.py", "      b = 2", "")
        self.assertEqual(count_del, 1)
        self.assertEqual(
            Path(self.temp_dir, "del.py").read_text(encoding="utf-8"), "a = 1\nc = 3\n"
        )

    def test_edit_file_empty_target_raises_value_error(self):
        self.env.write_file("code.py", "data = 'hello'\n")
        with self.assertRaises(ValueError):
            self.env.edit_file("code.py", "", "new")

    def test_edit_file_multi_edits_atomic(self):
        self.env.write_file("multi.py", "one = 1\ntwo = 2\nthree = 3\n")
        count, msg = self.env.edit_file(
            "multi.py",
            edits=[("one = 1", "one = 11"), ("three = 3", "three = 33")],
        )
        self.assertEqual(count, 2)
        self.assertEqual(msg, "Successfully applied 2 edits in 'multi.py'.")
        self.assertEqual(
            Path(self.temp_dir, "multi.py").read_text(encoding="utf-8"),
            "one = 11\ntwo = 2\nthree = 33\n",
        )
        with self.assertRaises(ValueError):
            self.env.edit_file("multi.py", edits=[("one = 11", "one = 0"), ("missing", "x")])
        self.assertEqual(
            Path(self.temp_dir, "multi.py").read_text(encoding="utf-8"),
            "one = 11\ntwo = 2\nthree = 33\n",
        )

    def test_edit_file_path_traversal_denied(self):
        with self.assertRaises(PermissionError):
            self.env.edit_file("../../etc/passwd", "root", "toor")

    def test_write_file_on_directory_raises_error(self):
        # Create a directory inside the workspace
        (Path(self.temp_dir) / "somedir").mkdir()
        with self.assertRaises(IsADirectoryError):
            self.env.write_file("somedir", "data")

    def test_is_docker_available(self):
        result = is_docker_available()
        self.assertIsInstance(result, bool)

    def test_docker_environment_lifecycle_and_execution(self):
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        temp_workspace = tempfile.mkdtemp(prefix="test_docker_ws_")
        docker_env = DockerEnvironment(
            image="python:3.11",
            workspace_dir=temp_workspace,
            cleanup_on_teardown=True,
        )

        try:
            # 1. Write file on host, execute in container
            docker_env.write_file("script.py", "import sys\nprint('HELLO_DOCKER')\n")
            code, out = docker_env.execute_bash("python3 script.py")
            self.assertEqual(code, 0)
            self.assertEqual(out.strip(), "HELLO_DOCKER")

            # 2. Strict OS isolation check: Host is Darwin (macOS), container must be Linux
            code_os, out_os = docker_env.execute_bash("uname -s")
            self.assertEqual(code_os, 0)
            self.assertEqual(out_os.strip(), "Linux")

            # 3. Container writes file in /workspace, host sees it
            code_write, _ = docker_env.execute_bash("echo 'FROM_CONTAINER' > out.txt")
            self.assertEqual(code_write, 0)
            content = docker_env.read_file("out.txt")
            self.assertIn("FROM_CONTAINER", content)

            # 4. Timeout handling in container
            code_t, out_t = docker_env.execute_bash("sleep 5", timeout=0.5)
            self.assertEqual(code_t, 124)
            self.assertIn("timed out", out_t)
        finally:
            docker_env.teardown()

    def test_docker_environment_context_manager(self):
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        temp_workspace = tempfile.mkdtemp(prefix="test_docker_ctx_")
        with DockerEnvironment(image="python:3.11", workspace_dir=temp_workspace) as d_env:
            code, out = d_env.execute_bash("echo 'CTX_TEST'")
            self.assertEqual(code, 0)
            self.assertEqual(out.strip(), "CTX_TEST")

    def test_get_git_patch_preserves_staged_changes(self):
        # Initialize real git repository
        self.env.execute_bash("git init")
        self.env.execute_bash("git config user.name 'Test'")
        self.env.execute_bash("git config user.email 'test@test.com'")
        self.env.write_file("committed.txt", "v1\n")
        self.env.execute_bash("git add committed.txt && git commit -m 'init'")

        # 1. User pre-stages staged.txt
        self.env.write_file("staged.txt", "staged_content\n")
        self.env.execute_bash("git add staged.txt")

        # 2. Untracked file
        self.env.write_file("untracked.txt", "untracked_content\n")

        # 3. Capture patch
        patch = self.env.get_git_patch()
        self.assertIsNotNone(patch)
        assert patch is not None
        self.assertTrue(patch.endswith("\n"))
        self.assertIn("staged_content", patch)
        self.assertIn("untracked_content", patch)

        # Patch must be directly applicable by git apply without corrupt-patch errors
        patch_file = Path(self.temp_dir) / ".tmp_check.patch"
        patch_file.write_text(patch, encoding="utf-8")
        try:
            stat_code, stat_out = self.env.execute_bash(f"git apply --stat {patch_file.name}")
            self.assertEqual(stat_code, 0, f"git apply --stat failed: {stat_out}")
        finally:
            patch_file.unlink(missing_ok=True)

        # 4. CRITICAL: staged.txt must STILL be staged in git index
        _, status_out = self.env.execute_bash("git status --porcelain")
        status_lines = [line.strip() for line in status_out.splitlines()]
        self.assertIn("A  staged.txt", status_lines)
        self.assertIn("?? untracked.txt", status_lines)

    def test_get_git_head_and_base_ref_patch_captures_commits(self):
        # Non-git workspace returns None cleanly
        self.assertIsNone(self.env.get_git_head())
        self.assertIsNone(self.env.get_git_patch(base_ref="HEAD"))

        self.env.execute_bash("git init")
        self.env.execute_bash("git config user.name 'Test'")
        self.env.execute_bash("git config user.email 'test@test.com'")

        # Unborn HEAD returns empty-tree OID so first commits are still captured
        unborn_ref = self.env.get_git_head()
        self.assertIsNotNone(unborn_ref)
        assert unborn_ref is not None
        self.assertEqual(len(unborn_ref), 40)

        self.env.write_file("app.py", "v = 1\n")
        self.env.execute_bash("git add app.py && git commit -m 'base'")

        unborn_patch = self.env.get_git_patch(base_ref=unborn_ref)
        self.assertIsNotNone(unborn_patch)
        assert unborn_patch is not None
        self.assertIn("+v = 1", unborn_patch)

        base_sha = self.env.get_git_head()
        self.assertIsNotNone(base_sha)
        assert base_sha is not None
        self.assertNotEqual(base_sha, unborn_ref)
        self.assertEqual(len(base_sha), 40)

        # Agent commits a change and also creates an untracked file
        self.env.write_file("app.py", "v = 2\n")
        self.env.execute_bash("git add app.py && git commit -m 'agent commit'")
        self.env.write_file("extra.py", "extra = True\n")

        # Default HEAD diff omits the committed change, whereas base_ref preserves both
        head_only = self.env.get_git_patch()
        self.assertIsNotNone(head_only)
        assert head_only is not None
        self.assertNotIn("+v = 2", head_only)
        self.assertIn("extra = True", head_only)

        full_patch = self.env.get_git_patch(base_ref=base_sha)
        self.assertIsNotNone(full_patch)
        assert full_patch is not None
        self.assertIn("-v = 1", full_patch)
        self.assertIn("+v = 2", full_patch)
        self.assertIn("extra = True", full_patch)

        # Invalid base_ref falls back cleanly to working-tree diff
        fallback = self.env.get_git_patch(base_ref="nonexistent_ref_xyz")
        self.assertIsNotNone(fallback)
        assert fallback is not None
        self.assertIn("extra = True", fallback)

    def test_docker_sh_fallback_argv_index(self):
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "test_container_xyz"
        d_env._container_started = True

        first_res = MagicMock(returncode=127, stdout="bash: not found")
        second_res = MagicMock(returncode=0, stdout="success")

        with patch("subprocess.run", side_effect=[first_res, second_res]) as mock_run:
            code, out = d_env.execute_bash("echo hi")
            self.assertEqual(code, 0)
            self.assertEqual(mock_run.call_count, 2)
            second_cmd = mock_run.call_args_list[1][0][0]
            self.assertEqual(second_cmd[2], "-e")
            self.assertTrue(second_cmd[3].startswith("_MH_EXEC_ID=mh_"))
            container_idx = second_cmd.index("test_container_xyz")
            self.assertEqual(container_idx, 6)
            self.assertEqual(second_cmd[container_idx + 1], "/bin/sh")
            self.assertEqual(second_cmd[container_idx + 2 :], ["-c", "echo hi"])

    def test_is_running_property(self):
        self.assertTrue(self.env.is_running)
        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env._container_started = False
        self.assertFalse(d_env.is_running)
        d_env._container_started = True
        self.assertTrue(d_env.is_running)

    def test_docker_env_teardown_on_start_failure(self):
        from unittest.mock import patch

        temp_ws = tempfile.mkdtemp()
        temp_logs = tempfile.mkdtemp()
        self.assertTrue(Path(temp_ws).exists())

        with patch.object(
            DockerEnvironment,
            "_start_container",
            side_effect=RuntimeError("Container startup error"),
        ):
            with self.assertRaises(RuntimeError):
                DockerEnvironment(
                    workspace_dir=temp_ws,
                    logs_dir=temp_logs,
                    cleanup_on_teardown=True,
                )
        # Verify teardown cleaned up the directory
        self.assertFalse(Path(temp_ws).exists())

    def test_container_environment_protocol(self):
        """Invariant: ContainerEnvironment protocol is @runtime_checkable and identifies container backends."""
        from core.environment import ContainerEnvironment

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "test_cont"
        d_env._container_started = True

        self.assertTrue(isinstance(d_env, ContainerEnvironment))

        # Plain host Environment lacks container_name and is not a ContainerEnvironment
        self.assertFalse(isinstance(self.env, ContainerEnvironment))

        # Custom container backend conforming to protocol without inheriting DockerEnvironment
        class CustomContainerEnv:
            container_name = "podman_123"
            is_running = True

            def execute_bash(self, command: str, timeout: float = 30.0) -> tuple[int, str]:
                return 0, "podman execution"

        self.assertTrue(isinstance(CustomContainerEnv(), ContainerEnvironment))

    def test_docker_environment_network_arg_and_dedup(self):
        """Invariant: DockerEnvironment applies --network when configured unless docker_args already sets it."""
        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.network = "none"
        d_env.docker_args = ["--cpus", "2"]
        self.assertEqual(d_env._effective_docker_args(), ["--network", "none", "--cpus", "2"])

        d_env_dup = DockerEnvironment.__new__(DockerEnvironment)
        d_env_dup.network = "none"
        d_env_dup.docker_args = ["--network=bridge", "--cpus", "2"]
        self.assertEqual(d_env_dup._effective_docker_args(), ["--network=bridge", "--cpus", "2"])

        d_env_short = DockerEnvironment.__new__(DockerEnvironment)
        d_env_short.network = "none"
        d_env_short.docker_args = ["--net", "host"]
        self.assertEqual(d_env_short._effective_docker_args(), ["--net", "host"])

    def test_docker_execute_bash_timeout_cleans_up_container_process(self):
        """Invariant: On TimeoutExpired, DockerEnvironment cleans up matching _MH_EXEC_ID processes inside the container."""
        import subprocess
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "test_container_timeout"
        d_env._container_started = True

        timeout_exc = subprocess.TimeoutExpired(
            cmd=["docker", "exec"], timeout=1.0, output="partial"
        )
        cleanup_res = MagicMock(returncode=0, stdout="")

        with patch("subprocess.run", side_effect=[timeout_exc, cleanup_res]) as mock_run:
            code, out = d_env.execute_bash("sleep 10", timeout=1.0)

        self.assertEqual(code, 124)
        self.assertIn("timed out after 1.0 seconds", out)
        self.assertIn("partial", out)
        self.assertEqual(mock_run.call_count, 2)

        exec_cmd = mock_run.call_args_list[0][0][0]
        cleanup_cmd = mock_run.call_args_list[1][0][0]
        self.assertEqual(
            cleanup_cmd[:6],
            ["docker", "exec", "test_container_timeout", "/bin/sh", "-c", cleanup_cmd[5]],
        )
        # Extract exec_id from "-e _MH_EXEC_ID=mh_..." and confirm cleanup targets the exact ID
        self.assertEqual(exec_cmd[2], "-e")
        env_pair = exec_cmd[3]
        self.assertTrue(env_pair.startswith("_MH_EXEC_ID=mh_"))
        exec_id = env_pair.split("=", 1)[1]
        self.assertIn(f"_MH_EXEC_ID={exec_id}", cleanup_cmd[5])

    def test_docker_execute_bash_timeout_restarts_unresponsive_container(self):
        """Invariant: If cleanup exec itself times out, DockerEnvironment restarts the container and reports it."""
        import subprocess
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "wedged_container"
        d_env._container_started = True

        exec_timeout = subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=1.0)
        cleanup_timeout = subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=5.0)
        restart_ok = MagicMock(returncode=0)

        with patch(
            "subprocess.run", side_effect=[exec_timeout, cleanup_timeout, restart_ok]
        ) as mock_run:
            code, out = d_env.execute_bash("echo hi", timeout=1.0)

        self.assertEqual(code, 124)
        self.assertIn("container became unresponsive and was restarted", out)
        self.assertTrue(d_env.is_running)
        self.assertEqual(
            mock_run.call_args_list[2][0][0],
            ["docker", "restart", "-t", "2", "wedged_container"],
        )

    def test_docker_execute_bash_timeout_marks_stopped_when_restart_fails(self):
        """Invariant: If container restart fails after unresponsive timeout, is_running becomes False."""
        import subprocess
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "dead_container"
        d_env._container_started = True

        exec_timeout = subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=1.0)
        cleanup_timeout = subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=5.0)
        restart_fail = MagicMock(returncode=1)

        with patch("subprocess.run", side_effect=[exec_timeout, cleanup_timeout, restart_fail]):
            code, out = d_env.execute_bash("echo hi", timeout=1.0)

        self.assertEqual(code, 124)
        self.assertIn("restart failed", out)
        self.assertFalse(d_env.is_running)

    def test_docker_environment_network_none_and_timeout_process_kill(self):
        """Integration invariant: --network none blocks outbound HTTP and timeout kills child & pure-shell processes."""
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        temp_workspace = tempfile.mkdtemp(prefix="test_docker_net_none_")
        with DockerEnvironment(
            image="python:3.11",
            workspace_dir=temp_workspace,
            cleanup_on_teardown=True,
            network="none",
        ) as d_env:
            # 1. Verify outbound network is blocked inside container
            code_net, _ = d_env.execute_bash(
                "python3 -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=2)\""
            )
            self.assertNotEqual(code_net, 0)

            # 2. Verify timed-out child process is terminated and not orphaned
            code_t, out_t = d_env.execute_bash(
                'python3 -c "import time; time.sleep(60)" # ORPHAN_CANARY_MARKER',
                timeout=0.5,
            )
            self.assertEqual(code_t, 124)
            self.assertIn("timed out", out_t)

            code_ps, out_ps = d_env.execute_bash(
                "ps -ef | grep -v grep | grep ORPHAN_CANARY_MARKER || echo NO_ORPHAN"
            )
            self.assertEqual(code_ps, 0)
            self.assertEqual(out_ps.strip(), "NO_ORPHAN")

            # 3. Verify pure-shell infinite loop (no child exec) is also terminated
            code_sh, out_sh = d_env.execute_bash(
                "while true; do :; done # PURE_SHELL_CANARY",
                timeout=0.5,
            )
            self.assertEqual(code_sh, 124)
            self.assertIn("timed out", out_sh)

            code_ps_sh, out_ps_sh = d_env.execute_bash(
                "ps -ef | grep -v grep | grep PURE_SHELL_CANARY || echo NO_SHELL_ORPHAN"
            )
            self.assertEqual(code_ps_sh, 0)
            self.assertEqual(out_ps_sh.strip(), "NO_SHELL_ORPHAN")

    def test_docker_mounts_logs_dir_read_only_and_resolves_container_log_paths(self):
        """Invariant: DockerEnvironment mounts logs_dir at CONTAINER_LOGS_DIR:ro and resolves log reads safely."""
        from unittest.mock import MagicMock, patch

        logs_mount = DockerEnvironment.CONTAINER_LOGS_DIR
        self.assertEqual(logs_mount, "/var/log/microharness")

        temp_ws = tempfile.mkdtemp(prefix="docker_logs_ws_")
        temp_logs = tempfile.mkdtemp(prefix="docker_logs_dir_")
        log_file = Path(temp_logs) / "step_01_bash_abc123.log"
        log_file.write_text("line1\nMATCH_TOKEN\nline3\n", encoding="utf-8")

        with patch(
            "subprocess.run", return_value=MagicMock(returncode=0, stdout="cid", stderr="")
        ) as mock_run:
            d_env = DockerEnvironment(
                image="python:3.11",
                workspace_dir=temp_ws,
                logs_dir=temp_logs,
                cleanup_on_teardown=True,
            )
            try:
                docker_run_cmd = mock_run.call_args_list[0][0][0]
                self.assertIn(f"{Path(temp_logs).resolve()}:{logs_mount}:ro", docker_run_cmd)
                self.assertEqual(d_env.agent_logs_dir, logs_mount)

                # read_file works on CONTAINER_LOGS_DIR/<file>
                content = d_env.read_file(f"{logs_mount}/step_01_bash_abc123.log")
                self.assertEqual(content, "   1 | line1\n   2 | MATCH_TOKEN\n   3 | line3\n")

                # Negative cases: traversal and writes into CONTAINER_LOGS_DIR are denied
                with self.assertRaises(PermissionError):
                    d_env.read_file(f"{logs_mount}/../../etc/passwd")
                with self.assertRaises(PermissionError):
                    d_env.read_file(f"{logs_mount}_evil/secret.txt")
                with self.assertRaises(PermissionError):
                    d_env.write_file(f"{logs_mount}/evil.log", "nope")

                # ReadOnlyEnvironment wrapping DockerEnvironment delegates log access & grep
                from core.environment import ReadOnlyEnvironment

                ro_env = ReadOnlyEnvironment(d_env)
                self.assertEqual(ro_env.agent_logs_dir, logs_mount)
                self.assertEqual(
                    ro_env.read_file(f"{logs_mount}/step_01_bash_abc123.log"),
                    "   1 | line1\n   2 | MATCH_TOKEN\n   3 | line3\n",
                )
                with self.assertRaises(PermissionError):
                    ro_env.write_file(f"{logs_mount}/evil.log", "nope")
                code_rm, out_rm = ro_env.execute_bash(f"rm {logs_mount}/step_01_bash_abc123.log")
                self.assertEqual(code_rm, 1)
                self.assertIn("blocked bash command", out_rm)
            finally:
                d_env.teardown()

    def test_docker_resolves_container_workspace_and_init_workdir_paths(self):
        """Invariant: /workspace and init_workdir paths resolve to host workspace_dir while blocking traversal."""
        from unittest.mock import MagicMock, patch

        from core.environment import ReadOnlyEnvironment

        temp_ws = tempfile.mkdtemp(prefix="docker_cpath_ws_")
        target_dir = Path(temp_ws) / "aiomonitor"
        target_dir.mkdir(parents=True)
        monitor_file = target_dir / "monitor.py"
        monitor_file.write_text("line_one = 1\n", encoding="utf-8")

        with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="cid", stderr="")):
            d_env = DockerEnvironment(
                image="python:3.11",
                workspace_dir=temp_ws,
                init_workdir="/app/",
                cleanup_on_teardown=True,
            )
            try:
                expected_resolved = monitor_file.resolve()
                self.assertEqual(
                    d_env.resolve_path("/workspace/aiomonitor/monitor.py"), expected_resolved
                )
                self.assertEqual(
                    d_env.resolve_path("/app/aiomonitor/monitor.py"), expected_resolved
                )
                self.assertEqual(
                    d_env.resolve_read_path("/workspace/aiomonitor/monitor.py"), expected_resolved
                )
                self.assertEqual(
                    d_env.resolve_read_path("/app/aiomonitor/monitor.py"), expected_resolved
                )
                self.assertEqual(d_env.resolve_path("/workspace"), Path(temp_ws).resolve())
                self.assertEqual(d_env.resolve_path("/app"), Path(temp_ws).resolve())

                # read_file, edit_file, write_file, and ReadOnlyEnvironment work with container paths
                self.assertEqual(
                    d_env.read_file("/workspace/aiomonitor/monitor.py"),
                    "   1 | line_one = 1\n",
                )
                d_env.edit_file("/workspace/aiomonitor/monitor.py", "line_one = 1", "line_one = 2")
                self.assertEqual(
                    d_env.read_file("/app/aiomonitor/monitor.py"),
                    "   1 | line_one = 2\n",
                )
                d_env.write_file("/app/aiomonitor/new_file.py", "created = True\n")
                self.assertEqual(
                    (target_dir / "new_file.py").read_text(encoding="utf-8"), "created = True\n"
                )

                ro_env = ReadOnlyEnvironment(d_env)
                self.assertEqual(
                    ro_env.read_file("/workspace/aiomonitor/new_file.py"),
                    "   1 | created = True\n",
                )
                with self.assertRaises(PermissionError):
                    ro_env.write_file("/workspace/aiomonitor/new_file.py", "blocked")

                # Negative cases: traversal and prefix-spoofed paths are denied
                for bad_path in (
                    "/workspace/../../etc/passwd",
                    "/workspace_evil/secret.txt",
                    "/app/../../etc/passwd",
                    "/app_evil/secret.txt",
                ):
                    with self.assertRaises(PermissionError):
                        d_env.resolve_path(bad_path)
                    with self.assertRaises(PermissionError):
                        d_env.read_file(bad_path)
                    with self.assertRaises(PermissionError):
                        d_env.write_file(bad_path, "nope")
            finally:
                d_env.teardown()

        # Edge case: init_workdir="/" must never turn arbitrary host paths into workspace paths
        with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="cid", stderr="")):
            root_wd_env = DockerEnvironment(
                image="python:3.11",
                workspace_dir=temp_ws,
                init_workdir="/",
                cleanup_on_teardown=True,
            )
            try:
                with self.assertRaises(PermissionError):
                    root_wd_env.resolve_path("/etc/passwd")
                with self.assertRaises(PermissionError):
                    root_wd_env.read_file("/etc/passwd")
            finally:
                root_wd_env.teardown()

    def test_docker_spilled_logs_accessible_via_grep_and_read_file(self):
        """Integration invariant: in-container grep and host read_file both access spilled logs at CONTAINER_LOGS_DIR."""
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        from core.tools import ReadFileTool, ToolRegistry

        temp_ws = tempfile.mkdtemp(prefix="docker_spill_ws_")
        temp_logs = tempfile.mkdtemp(prefix="docker_spill_logs_")
        with DockerEnvironment(
            image="python:3.11",
            workspace_dir=temp_ws,
            logs_dir=temp_logs,
            cleanup_on_teardown=True,
        ) as d_env:

            class BigTool:
                name = "big_tool"
                description = "Emits big output"
                parameters = {"type": "object", "properties": {}}

                def execute(self):
                    return 0, (
                        "HEAD\n" + ("noise line\n" * 40) + "NEEDLE_LINE\n" + ("tail line\n" * 40)
                    )

            reg = ToolRegistry(env=d_env, max_tool_tokens=30)
            reg.register(BigTool())
            reg.register(ReadFileTool(d_env))

            res = reg.dispatch(
                type("TC", (), {"id": "call123456", "name": "big_tool", "arguments": {}})(),
                step_index=1,
            )
            expected_path = f"{DockerEnvironment.CONTAINER_LOGS_DIR}/step_01_big_tool_call12.log"
            self.assertTrue(res.was_truncated)
            self.assertEqual(res.raw_log_path, expected_path)
            self.assertIn(expected_path, res.output)

            # In-container grep works on res.raw_log_path
            code, grep_out = d_env.execute_bash(f"grep NEEDLE_LINE {res.raw_log_path}")
            self.assertEqual(code, 0)
            self.assertEqual(grep_out.strip(), "NEEDLE_LINE")

            # read_file works on the exact same path
            read_out = d_env.read_file(res.raw_log_path)
            self.assertIn("NEEDLE_LINE", read_out)

            # Mount is read-only inside container
            ro_code, _ = d_env.execute_bash(
                f"touch {DockerEnvironment.CONTAINER_LOGS_DIR}/should_fail.log"
            )
            self.assertNotEqual(ro_code, 0)


class TestReadOnlyEnvironment(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.inner = Environment(workspace_dir=self.temp_dir, cleanup_on_teardown=True)
        self.inner.populate_files({"sample.txt": "alpha\nbeta\ngamma\n"})
        self.ro = ReadOnlyEnvironment(self.inner)

    def tearDown(self):
        self.inner.teardown()

    def test_reads_succeed_and_writes_are_rejected(self):
        """Invariant: ReadOnlyEnvironment allows reads and blocks write_file/edit_file/populate_files/teardown."""
        self.assertEqual(self.ro.workspace_dir, self.inner.workspace_dir)
        self.assertEqual(self.ro.logs_dir, self.inner.logs_dir)
        self.assertTrue(self.ro.is_running)
        self.assertEqual(
            self.ro.read_file("sample.txt"),
            "   1 | alpha\n   2 | beta\n   3 | gamma\n",
        )

        with self.assertRaises(PermissionError):
            self.ro.resolve_path("new.txt")
        with self.assertRaises(PermissionError):
            self.ro.write_file("new.txt", "blocked")
        with self.assertRaises(PermissionError):
            self.ro.edit_file("sample.txt", "alpha", "omega")
        with self.assertRaises(PermissionError):
            self.ro.populate_files({"a.txt": "1"})

        self.assertFalse((self.inner.workspace_dir / "new.txt").exists())
        self.assertEqual(
            (self.inner.workspace_dir / "sample.txt").read_text(encoding="utf-8"),
            "alpha\nbeta\ngamma\n",
        )
        self.assertEqual(self.ro.get_git_head(), self.inner.get_git_head())
        self.assertIsNone(self.ro.get_git_patch())
        self.assertIsNone(self.ro.get_git_patch(base_ref="HEAD"))

        # teardown on wrapper must not destroy parent's workspace
        self.ro.teardown()
        self.assertTrue(self.inner.workspace_dir.exists())

    def test_validate_read_only_bash_allows_safe_commands_and_blocks_mutations(self):
        """Invariant: read-only bash allows inspection commands/pipelines and blocks mutating or arbitrary commands."""
        for cmd in [
            "ls -la",
            "cat sample.txt | head -n 2",
            'grep -n "alpha > beta" sample.txt',
            "find . -name '*.txt' 2>&1",
            "find . \\( -name '*.txt' -o -name '*.py' \\)",
            "git status",
            "git status && git diff",
            "ls -la || pwd",
            "git -C . log -n 5 --oneline",
            "git diff HEAD",
            "git branch -a",
            "git branch --merged main",
            "git tag -l",
            "sort sample.txt >/dev/null",
        ]:
            ok, err = validate_read_only_bash(cmd)
            self.assertTrue(ok, f"expected allowed for {cmd!r}, got error: {err}")

        for bad_cmd in [
            "",
            "   ",
            "rm sample.txt",
            "touch new.txt",
            "sed -i 's/alpha/omega/' sample.txt",
            "echo hacked > hacked.txt",
            "echo hacked >> sample.txt",
            "cat sample.txt | tee copy.txt",
            "ls && rm sample.txt",
            "ls && echo hacked > hacked.txt",
            "git status || rm sample.txt",
            "echo $(rm sample.txt)",
            'echo "$(touch x)"',
            "echo `touch x`",
            "(rm sample.txt)",
            "cat <<EOF\nhi\nEOF",
            "ls &",
            "find . -delete",
            "find . -exec rm {} +",
            "fd -x rm",
            "sort -o sample.txt sample.txt",
            "rg --pre=sh alpha",
            "python3 -c \"open('x','w').write('y')\"",
            "./local_script.sh",
            "git checkout -- sample.txt",
            "git commit -m test",
            "git branch new-branch",
            "git branch -D main",
            "git tag v1.0",
            "git diff --output=patch.diff",
            "git -c core.fsmonitor=evil status",
            "FOO=bar",
            "ls 'unterminated",
        ]:
            ok, reason = validate_read_only_bash(bad_cmd)
            self.assertFalse(ok, f"expected blocked for {bad_cmd!r}")
            self.assertNotEqual(reason, "")

    def test_execute_bash_in_read_only_environment(self):
        """Invariant: ReadOnlyEnvironment executes allowed bash commands and blocks mutating ones without touching disk."""
        code_ok, out_ok = self.ro.execute_bash("cat sample.txt | wc -l")
        self.assertEqual(code_ok, 0)
        self.assertEqual(out_ok.strip(), "3")

        code_bad, out_bad = self.ro.execute_bash("echo pwn > pwn.txt")
        self.assertEqual(code_bad, 1)
        self.assertIn("Read-only environment blocked bash command", out_bad)
        self.assertFalse((self.inner.workspace_dir / "pwn.txt").exists())


class TestDockerResourceLimitsAndGuardedEnvironment(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.inner = Environment(workspace_dir=self.temp_dir, cleanup_on_teardown=True)
        self.inner.populate_files({"sample.txt": "alpha\nbeta\n"})

    def tearDown(self):
        self.inner.teardown()

    def test_docker_resource_limits_and_dedup(self):
        """Invariant: DockerEnvironment injects --memory/--cpus/--pids-limit unless already present in docker_args."""
        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.network = "none"
        d_env.memory_limit = "2g"
        d_env.cpu_limit = 1.5
        d_env.pids_limit = 128
        d_env.docker_args = []
        self.assertEqual(
            d_env._effective_docker_args(),
            ["--network", "none", "--memory", "2g", "--cpus", "1.5", "--pids-limit", "128"],
        )

        # Explicit docker_args flags take precedence without duplicating flags
        d_env.docker_args = ["-m", "4g", "--cpus=2", "--pids-limit=64"]
        self.assertEqual(
            d_env._effective_docker_args(),
            ["--network", "none", "-m", "4g", "--cpus=2", "--pids-limit=64"],
        )

    def test_guarded_environment_modes_and_ask_confirmation(self):
        """Invariant: GuardedEnvironment enforces auto, read-only, and ask modes cleanly."""
        prompts: list[tuple[str, str]] = []
        allow = False

        def confirm(action: str, detail: str) -> bool:
            prompts.append((action, detail))
            return allow

        guarded = GuardedEnvironment(self.inner, mode="ask", confirm_handler=confirm)
        # Reads are never prompted
        self.assertEqual(guarded.read_file("sample.txt"), "   1 | alpha\n   2 | beta\n")
        self.assertEqual(prompts, [])

        # Denied write/edit/bash leave workspace untouched
        with self.assertRaises(PermissionError):
            guarded.write_file("new.txt", "nope")
        with self.assertRaises(PermissionError):
            guarded.edit_file("sample.txt", "alpha", "omega")
        code_denied, out_denied = guarded.execute_bash("echo hi")
        self.assertEqual(code_denied, 1)
        self.assertIn("denied by user", out_denied)
        self.assertEqual([p[0] for p in prompts], ["write_file", "edit_file", "bash"])
        self.assertFalse((self.inner.workspace_dir / "new.txt").exists())

        # Approved actions execute normally
        allow = True
        guarded.write_file("new.txt", "yes\n")
        self.assertEqual(
            (self.inner.workspace_dir / "new.txt").read_text(encoding="utf-8"), "yes\n"
        )
        code_ok, out_ok = guarded.execute_bash("echo allowed")
        self.assertEqual(code_ok, 0)
        self.assertEqual(out_ok.strip(), "allowed")

        # Switching to read-only reuses ReadOnlyEnvironment
        guarded.mode = "read-only"
        self.assertEqual(guarded.mode, "read-only")
        with self.assertRaises(PermissionError):
            guarded.write_file("blocked.txt", "x")
        code_ro, out_ro = guarded.execute_bash("rm new.txt")
        self.assertEqual(code_ro, 1)
        self.assertIn("Read-only environment blocked bash command", out_ro)
        self.assertEqual(guarded.get_git_head(), self.inner.get_git_head())
        self.assertIsNone(guarded.get_git_patch())
        self.assertIsNone(guarded.get_git_patch(base_ref="HEAD"))

        # Ask mode without confirm_handler fails closed
        no_handler = GuardedEnvironment(self.inner, mode="ask", confirm_handler=None)
        code_no_cb, out_no_cb = no_handler.execute_bash("echo hi")
        self.assertEqual(code_no_cb, 1)
        self.assertIn("no interactive confirmation handler", out_no_cb)

        self.assertEqual(GuardedEnvironment(self.inner, mode="ro").mode, "read-only")
        with self.assertRaises(ValueError):
            GuardedEnvironment(self.inner, mode="")
        with self.assertRaises(ValueError):
            GuardedEnvironment(self.inner, mode="invalid")

    def test_guarded_environment_preserves_container_protocol(self):
        """Invariant: GuardedEnvironment wrapping ContainerEnvironment preserves ContainerEnvironment protocol."""
        from core.environment import ContainerEnvironment

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "c1"
        d_env._container_started = True
        d_env.workspace_dir = self.inner.workspace_dir
        d_env.logs_dir = self.inner.logs_dir
        d_env.allowed_read_dirs = []

        self.assertTrue(isinstance(GuardedEnvironment(d_env, mode="auto"), ContainerEnvironment))
        self.assertFalse(
            isinstance(GuardedEnvironment(self.inner, mode="auto"), ContainerEnvironment)
        )

    def test_docker_execute_bash_marks_stopped_on_daemon_error(self):
        """Invariant: Docker daemon/exec errors verified by docker inspect flip is_running to False."""
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "dead_mid_run"
        d_env._container_started = True

        exec_fail = MagicMock(
            returncode=125,
            stdout="Error response from daemon: Container dead_mid_run is not running\n",
        )
        inspect_stopped = MagicMock(returncode=0, stdout="false\n")

        with patch("subprocess.run", side_effect=[exec_fail, inspect_stopped]) as mock_run:
            code, out = d_env.execute_bash("pytest")

        self.assertEqual(code, 125)
        self.assertIn("[Error: Docker container is not running]", out)
        self.assertFalse(d_env.is_running)
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(
            mock_run.call_args_list[1][0][0],
            ["docker", "inspect", "-f", "{{.State.Running}}", "dead_mid_run"],
        )

        # Subsequent calls short-circuit without invoking subprocess again.
        with patch("subprocess.run") as no_call:
            code2, out2 = d_env.execute_bash("pytest")
        self.assertEqual(code2, 1)
        self.assertEqual(out2, "[Error: Docker container is not running]")
        no_call.assert_not_called()

    def test_docker_execute_bash_does_not_false_positive_when_inspect_running(self):
        """Invariant: In-container stderr matching fatal markers leaves is_running=True if inspect reports running."""
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "healthy_container"
        d_env._container_started = True

        cmd_fail = MagicMock(returncode=1, stdout="No such container")
        inspect_running = MagicMock(returncode=0, stdout="true\n")

        with patch("subprocess.run", side_effect=[cmd_fail, inspect_running]) as mock_run:
            code, out = d_env.execute_bash("echo 'No such container' && exit 1")

        self.assertEqual(code, 1)
        self.assertEqual(out, "No such container")
        self.assertTrue(d_env.is_running)
        self.assertEqual(mock_run.call_count, 2)

    def test_docker_cleanup_timeout_marks_stopped_on_exit_125(self):
        """Invariant: Cleanup exec returning Docker exit 125 marks container stopped when inspect confirms."""
        import subprocess
        from unittest.mock import MagicMock, patch

        d_env = DockerEnvironment.__new__(DockerEnvironment)
        d_env.container_name = "vanished_container"
        d_env._container_started = True

        exec_timeout = subprocess.TimeoutExpired(cmd=["docker", "exec"], timeout=1.0)
        cleanup_125 = MagicMock(returncode=125)
        inspect_missing = MagicMock(returncode=1, stdout="")

        with patch("subprocess.run", side_effect=[exec_timeout, cleanup_125, inspect_missing]):
            code, out = d_env.execute_bash("sleep 5", timeout=1.0)

        self.assertEqual(code, 124)
        self.assertIn("container is no longer running", out)
        self.assertFalse(d_env.is_running)

    def test_local_execute_bash_aborts_promptly_on_cancel_probe(self):
        """Invariant: Environment.execute_bash kills the subprocess tree and raises ModelCancelledError when cancelled."""
        import threading
        import time

        from core.environment import Environment, GuardedEnvironment
        from core.protocols import ModelCancelledError

        with tempfile.TemporaryDirectory() as tmp:
            env = Environment(workspace_dir=tmp)
            guarded = GuardedEnvironment(env)
            cancel_event = threading.Event()
            guarded.set_cancel_probe(cancel_event.is_set)

            # Negative case: non-cancelled command runs and returns normally
            code, out = guarded.execute_bash("echo hello-ok", timeout=5.0)
            self.assertEqual(code, 0)
            self.assertEqual(out.strip(), "hello-ok")

            # Positive case: long-running command cancels promptly once cancel_event is set
            timer = threading.Timer(0.15, cancel_event.set)
            timer.start()
            t0 = time.monotonic()
            try:
                with self.assertRaises(ModelCancelledError):
                    guarded.execute_bash("sleep 30", timeout=30.0)
            finally:
                timer.cancel()
            self.assertLess(time.monotonic() - t0, 3.0)

    def test_docker_execute_bash_aborts_promptly_on_cancel_probe(self):
        """Invariant: DockerEnvironment.execute_bash honors cancel_probe, signals container exec, and preserves timeout/fallback/infra semantics."""
        import signal
        import subprocess
        import sys
        import threading
        import time
        from unittest.mock import MagicMock, patch

        from core.environment import DockerEnvironment, GuardedEnvironment
        from core.protocols import ModelCancelledError

        def _make_docker_env() -> DockerEnvironment:
            d_env = DockerEnvironment.__new__(DockerEnvironment)
            d_env.container_name = "cancel_test_container"
            d_env._container_started = True
            d_env.workspace_dir = self.inner.workspace_dir
            d_env.logs_dir = self.inner.logs_dir
            d_env.allowed_read_dirs = []
            d_env._cancel_probe = None
            return d_env

        real_popen = subprocess.Popen

        # 1. Pre-cancelled probe aborts immediately before spawning docker exec.
        d_pre = _make_docker_env()
        guarded_pre = GuardedEnvironment(d_pre)
        guarded_pre.set_cancel_probe(lambda: True)
        with (
            patch("subprocess.Popen") as mock_popen,
            patch.object(d_pre, "signal_exec") as mock_sig,
        ):
            with self.assertRaises(ModelCancelledError):
                guarded_pre.execute_bash("echo never", timeout=10.0)
        mock_popen.assert_not_called()
        mock_sig.assert_not_called()

        # 2. Normal non-cancelled command runs and returns output with cancel_probe installed.
        d_ok = _make_docker_env()
        d_ok.set_cancel_probe(lambda: False)

        def fake_popen_ok(cmd, **kwargs):
            return real_popen([sys.executable, "-c", "print('docker-ok')"], **kwargs)

        with patch("subprocess.Popen", side_effect=fake_popen_ok):
            code, out = d_ok.execute_bash("echo docker-ok", timeout=5.0)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "docker-ok")

        # 3. Mid-execution cancel signals exec_id (SIGTERM -> SIGKILL when still alive),
        #    terminates host process, and raises ModelCancelledError promptly.
        d_mid = _make_docker_env()
        guarded_mid = GuardedEnvironment(d_mid)
        cancel_event = threading.Event()
        guarded_mid.set_cancel_probe(cancel_event.is_set)
        observed_signals: list[tuple[str, int | str]] = []
        observed_exec_ids: list[str] = []

        def fake_popen_sleep(cmd, **kwargs):
            env_idx = cmd.index("-e") + 1
            observed_exec_ids.append(cmd[env_idx].split("=", 1)[1])
            return real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

        def fake_signal_exec(exec_id, sig=signal.SIGTERM, timeout=5.0):
            observed_signals.append((exec_id, sig))
            return 1

        timer = threading.Timer(0.15, cancel_event.set)
        timer.start()
        t0 = time.monotonic()
        try:
            with (
                patch("subprocess.Popen", side_effect=fake_popen_sleep),
                patch.object(d_mid, "signal_exec", side_effect=fake_signal_exec),
            ):
                with self.assertRaises(ModelCancelledError):
                    guarded_mid.execute_bash("sleep 30", timeout=30.0)
        finally:
            timer.cancel()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)
        self.assertEqual(len(observed_exec_ids), 1)
        self.assertEqual(
            observed_signals,
            [
                (observed_exec_ids[0], signal.SIGTERM),
                (observed_exec_ids[0], signal.SIGKILL),
            ],
        )

        # 4. /bin/bash exit 127 ("bash: not found") falls back to /bin/sh when cancel_probe is set.
        d_sh = _make_docker_env()
        d_sh.set_cancel_probe(lambda: False)
        seen_shells: list[str] = []

        def fake_popen_fallback(cmd, **kwargs):
            shell_bin = cmd[cmd.index("-c") - 1]
            seen_shells.append(shell_bin)
            if shell_bin == "/bin/bash":
                return real_popen(
                    [sys.executable, "-c", "import sys; print('bash: not found'); sys.exit(127)"],
                    **kwargs,
                )
            return real_popen([sys.executable, "-c", "print('sh-fallback-ok')"], **kwargs)

        with patch("subprocess.Popen", side_effect=fake_popen_fallback):
            code_sh, out_sh = d_sh.execute_bash("echo hi", timeout=5.0)
        self.assertEqual(seen_shells, ["/bin/bash", "/bin/sh"])
        self.assertEqual(code_sh, 0)
        self.assertEqual(out_sh.strip(), "sh-fallback-ok")

        # 5. Timeout under cancellable mode returns exit 124 and runs _cleanup_timed_out_exec.
        d_to = _make_docker_env()
        d_to.set_cancel_probe(lambda: False)
        cleanup_calls: list[str] = []

        def fake_popen_to(cmd, **kwargs):
            return real_popen([sys.executable, "-c", "import time; time.sleep(10)"], **kwargs)

        with (
            patch("subprocess.Popen", side_effect=fake_popen_to),
            patch.object(
                d_to,
                "_cleanup_timed_out_exec",
                side_effect=lambda eid: (cleanup_calls.append(eid), None)[1],
            ),
        ):
            code_to, out_to = d_to.execute_bash("sleep 10", timeout=0.15)
        self.assertEqual(code_to, 124)
        self.assertIn("timed out", out_to)
        self.assertEqual(len(cleanup_calls), 1)

        # 6. Docker daemon exit 125 triggers _confirm_container_stopped under cancellable mode.
        d_dead = _make_docker_env()
        d_dead.set_cancel_probe(lambda: False)

        def fake_popen_125(cmd, **kwargs):
            return real_popen(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('Container is not running'); sys.exit(125)",
                ],
                **kwargs,
            )

        with (
            patch("subprocess.Popen", side_effect=fake_popen_125),
            patch("subprocess.run", return_value=MagicMock(returncode=0, stdout="false\n")),
        ):
            code_dead, out_dead = d_dead.execute_bash("pytest", timeout=5.0)
        self.assertEqual(code_dead, 125)
        self.assertIn("[Error: Docker container is not running]", out_dead)
        self.assertFalse(d_dead.is_running)

    def test_docker_cancel_retries_on_startup_race_and_closes_stdout_on_timeout(self):
        import signal
        import subprocess
        import threading
        from unittest.mock import MagicMock, patch

        d_env = object.__new__(DockerEnvironment)
        d_env._container_started = True
        d_env.container_name = "test-cancel-race"
        d_env.workspace_dir = self.inner.workspace_dir
        d_env.logs_dir = self.inner.logs_dir
        d_env.allowed_read_dirs = []
        d_env._cancel_probe = None

        # 1. When initial signal_exec(SIGTERM) returns 0 (startup race), retry SIGTERM then SIGKILL.
        signals_zero: list[tuple[str, int | str]] = []
        fake_proc = MagicMock()
        fake_proc.poll.return_value = None
        fake_proc.wait.side_effect = subprocess.TimeoutExpired(cmd="docker", timeout=0.05)

        def sig_zero_then_kill(exec_id, sig=signal.SIGTERM, timeout=5.0):
            signals_zero.append((exec_id, sig))
            return 0 if sig == signal.SIGTERM and len(signals_zero) == 1 else 1

        with (
            patch.object(d_env, "signal_exec", side_effect=sig_zero_then_kill),
            patch.object(d_env, "_kill_process_tree") as mock_kill_tree,
        ):
            d_env._cancel_container_exec(fake_proc, "mh_race")
        self.assertEqual(
            signals_zero,
            [
                ("mh_race", signal.SIGTERM),
                ("mh_race", signal.SIGTERM),
                ("mh_race", signal.SIGKILL),
            ],
        )
        mock_kill_tree.assert_called_once_with(fake_proc)

        # 2. When initial signal_exec(SIGTERM) returns -1 (transient error), still retry and SIGKILL.
        signals_err: list[tuple[str, int | str]] = []
        fake_proc_err = MagicMock()
        fake_proc_err.poll.return_value = None
        fake_proc_err.wait.side_effect = subprocess.TimeoutExpired(cmd="docker", timeout=0.05)

        with (
            patch.object(
                d_env,
                "signal_exec",
                side_effect=lambda eid, sig=signal.SIGTERM, timeout=5.0: (
                    signals_err.append((eid, sig)),
                    -1,
                )[1],
            ),
            patch.object(d_env, "_kill_process_tree"),
        ):
            d_env._cancel_container_exec(fake_proc_err, "mh_err")
        self.assertEqual(
            signals_err,
            [
                ("mh_err", signal.SIGTERM),
                ("mh_err", signal.SIGTERM),
                ("mh_err", signal.SIGKILL),
            ],
        )

        # 3. proc.stdout is closed in finally on timeout in both host and docker cancellable runners.
        stdout_host = MagicMock()
        stdout_host.read.return_value = ""
        proc_host = MagicMock()
        proc_host.stdout = stdout_host
        proc_host.wait.side_effect = subprocess.TimeoutExpired(cmd="sleep", timeout=0.05)
        with (
            patch("subprocess.Popen", return_value=proc_host),
            patch.object(self.inner, "_kill_process_tree"),
        ):
            code_h, _ = self.inner._run_cancellable_popen(
                "sleep 10", timeout=0.01, cancel_probe=lambda: False
            )
        self.assertEqual(code_h, 124)
        stdout_host.close.assert_called()

        stdout_docker = MagicMock()
        stdout_docker.read.return_value = ""
        proc_docker = MagicMock()
        proc_docker.stdout = stdout_docker
        proc_docker.wait.side_effect = subprocess.TimeoutExpired(cmd=["docker"], timeout=0.05)
        with (
            patch("subprocess.Popen", return_value=proc_docker),
            patch.object(d_env, "_kill_process_tree"),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            d_env._run_cancellable_docker_exec(
                ["docker", "exec"],
                exec_id="mh_to",
                timeout=0.01,
                cancel_probe=lambda: False,
            )
        stdout_docker.close.assert_called()

        # 4. If reader thread is still stuck in read() after timeout, main thread must NOT
        #    call proc.stdout.close() (which would deadlock on CPython's TextIOWrapper lock).
        release_reader = threading.Event()
        main_thread_id = threading.get_ident()
        closed_on_main: list[bool] = []

        class _BlockedStdout:
            def read(self) -> str:
                release_reader.wait(timeout=2.0)
                return ""

            def close(self) -> None:
                if threading.get_ident() == main_thread_id:
                    closed_on_main.append(True)

        proc_stuck = MagicMock()
        proc_stuck.stdout = _BlockedStdout()
        proc_stuck.wait.side_effect = subprocess.TimeoutExpired(cmd="sleep", timeout=0.05)
        try:
            with (
                patch("subprocess.Popen", return_value=proc_stuck),
                patch.object(self.inner, "_kill_process_tree"),
            ):
                code_stuck, _ = self.inner._run_cancellable_popen(
                    "sleep 10", timeout=0.01, cancel_probe=lambda: False
                )
            self.assertEqual(code_stuck, 124)
            self.assertEqual(closed_on_main, [])
        finally:
            release_reader.set()


if __name__ == "__main__":
    unittest.main()
