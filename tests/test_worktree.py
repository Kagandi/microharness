from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from core.config import ConfigLayers
from core.environment import (
    ContainerEnvironment,
    Environment,
    GuardedEnvironment,
    ReadOnlyEnvironment,
)
from core.harness import Harness
from core.loop import AgentLoop
from core.memory import Memory
from core.model import MockModel
from core.plugins import (
    PluginContext,
    discover_plugins,
    load_plugin_manifest,
    register_plugin_cli_options,
    should_activate_plugin,
)
from core.protocols import (
    ModelCancelledError,
    SubagentWorkspaceProvider,
    ToolProvider,
)
from core.subagents import BUILTIN_SUBAGENTS, SubagentTool
from core.tools import BashTool, EditFileTool, ReadFileTool, ToolRegistry, WriteFileTool
from core.types import Task, ToolCall
from plugins.worktree import (
    WorktreeConfig,
    WorktreeManager,
    WorktreeToolProvider,
    create_worktree_plugin,
    get_worktree_default,
    load_worktree_defaults,
    parse_worktreeinclude,
    resolve_worktree_config,
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )


def _init_git_repo(repo: Path, files: dict[str, str] | None = None) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel, content in (
        files or {"app.py": "VALUE = 1\n", ".gitignore": "*.pyc\ndist/\n.env\n"}
    ).items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _list_branches(repo: Path) -> list[str]:
    res = _git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/")
    return sorted(line.strip() for line in res.stdout.splitlines() if line.strip())


def _list_worktrees(repo: Path) -> list[Path]:
    res = _git(repo, "worktree", "list", "--porcelain")
    out: list[Path] = []
    for line in res.stdout.splitlines():
        if line.startswith("worktree "):
            out.append(Path(line[len("worktree ") :].strip()).resolve())
    return out


class _FakeContainerEnv(Environment, ContainerEnvironment):
    container_name = "fake_wt_container"
    is_running = True


class _CallbackModel:
    """Minimal pluggable Model calling a user-provided callback per turn."""

    def __init__(self, handler):
        self._handler = handler
        self._cancel_probe = None

    def set_cancel_probe(self, probe):
        self._cancel_probe = probe

    def generate(self, messages, tools):
        return self._handler(messages, tools)


class TestWorktreePluginConfig(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_wt_cfg_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "ws"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _ctx(
        self,
        *,
        global_cfg: dict | None = None,
        project_cfg: dict | None = None,
        explicit_cfg: dict | None = None,
        trust_project_tools: bool = False,
    ) -> PluginContext:
        if global_cfg is not None:
            (self.global_dir / "config.json").write_text(json.dumps(global_cfg), encoding="utf-8")
        if project_cfg is not None:
            proj_dir = self.workspace / ".microharness"
            proj_dir.mkdir(parents=True, exist_ok=True)
            (proj_dir / "config.json").write_text(json.dumps(project_cfg), encoding="utf-8")
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        manifest = discovered["worktree"].manifest
        return PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config=dict(explicit_cfg or {}),
            trust_project_tools=trust_project_tools,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=None,
            global_dir=self.global_dir,
            workspace_dir=self.workspace,
        )

    def test_bundled_discovery_defaults_lazy_activation_and_cli_flags(self):
        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        self.assertIn("worktree", discovered)
        item = discovered["worktree"]
        self.assertEqual(item.scope, "bundled")

        defaults = load_worktree_defaults()
        self.assertEqual(defaults["enable_worktree_isolation"], False)
        self.assertEqual(get_worktree_default("worktree_apply_on_success"), True)
        self.assertEqual(get_worktree_default("worktree_patch_filename"), "patch.diff")

        manifest = load_plugin_manifest(item.manifest.path, scope="bundled")
        self.assertEqual(manifest.id, "worktree")
        self.assertEqual(
            manifest.activate_on_config_keys,
            ("enable_worktree_isolation", "worktree_isolation"),
        )
        self.assertEqual(
            [opt.dest for opt in manifest.cli],
            ["enable_worktree_isolation", "enable_worktree_isolation"],
        )

        # Disabled by default and skipped for lazy loading
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        self.assertFalse(should_activate_plugin(manifest, layers, {}))
        self.assertTrue(
            should_activate_plugin(manifest, layers, {"enable_worktree_isolation": True})
        )
        self.assertTrue(should_activate_plugin(manifest, layers, {"worktree_isolation": True}))

        # Disabled factory returns empty contribution
        empty_contrib = create_worktree_plugin(self._ctx())
        self.assertEqual(list(empty_contrib.tool_providers), [])

        # Explicit enable_worktree_isolation=False overrides worktree_isolation=True alias
        override_ctx = self._ctx(
            global_cfg={"worktree_isolation": True},
            explicit_cfg={"enable_worktree_isolation": False},
        )
        self.assertEqual(list(create_worktree_plugin(override_ctx).tool_providers), [])

        # CLI flags wire cleanly
        parser = argparse.ArgumentParser()
        sandbox_group = parser.add_argument_group("sandbox")
        register_plugin_cli_options(
            parser,
            {"sandbox": sandbox_group},
            discovered,
            layers=layers,
        )
        self.assertIsNone(parser.parse_args([]).enable_worktree_isolation)
        self.assertTrue(parser.parse_args(["--worktree-isolation"]).enable_worktree_isolation)
        self.assertFalse(parser.parse_args(["--no-worktree-isolation"]).enable_worktree_isolation)

    def test_verify_command_trust_boundary_and_validation(self):
        # Untrusted project config MUST NOT inject arbitrary worktree_verify_command
        untrusted = self._ctx(
            project_cfg={"worktree_verify_command": "echo hacked"},
            explicit_cfg={"enable_worktree_isolation": True},
            trust_project_tools=False,
        )
        self.assertIsNone(resolve_worktree_config(untrusted).verify_command)

        # Trusted project config CAN supply worktree_verify_command
        trusted = self._ctx(
            project_cfg={"worktree_verify_command": "pytest -q"},
            explicit_cfg={"enable_worktree_isolation": True},
            trust_project_tools=True,
        )
        self.assertEqual(resolve_worktree_config(trusted).verify_command, "pytest -q")

        # Validation rejects unsafe or malformed settings
        with self.assertRaises(ValueError):
            resolve_worktree_config(self._ctx(explicit_cfg={"worktree_branch_prefix": "../bad"}))
        with self.assertRaises(ValueError):
            resolve_worktree_config(self._ctx(explicit_cfg={"worktree_include_file": "../escape"}))
        with self.assertRaises(ValueError):
            resolve_worktree_config(
                self._ctx(explicit_cfg={"worktree_include_file": "/etc/passwd"})
            )
        with self.assertRaises(ValueError):
            resolve_worktree_config(
                self._ctx(explicit_cfg={"worktree_patch_filename": "sub/patch.diff"})
            )
        with self.assertRaises(ValueError):
            resolve_worktree_config(self._ctx(explicit_cfg={"worktree_max_active": 0}))
        with self.assertRaises(ValueError):
            resolve_worktree_config(self._ctx(explicit_cfg={"worktree_copy_max_files": -1}))

        # Enabled plugin returns provider conforming to both protocols
        enabled_contrib = create_worktree_plugin(
            self._ctx(explicit_cfg={"worktree_isolation": True})
        )
        self.assertEqual(len(enabled_contrib.tool_providers), 1)
        prov = enabled_contrib.tool_providers[0]
        self.assertIsInstance(prov, ToolProvider)
        self.assertIsInstance(prov, SubagentWorkspaceProvider)
        self.assertEqual(prov.name, "worktree")
        self.assertEqual(list(prov.get_tools()), [])


class TestWorktreeManagerAndSafety(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_wt_mgr_"))
        self.global_dir = self.temp_dir / "global"
        self.repo = self.temp_dir / "repo"
        self.run_dir = self.temp_dir / "run"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.base_commit = _init_git_repo(self.repo)
        self.env = Environment(workspace_dir=self.repo, logs_dir=self.run_dir / "logs")

    def tearDown(self):
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _manager(self, **overrides) -> WorktreeManager:
        cfg = WorktreeConfig(**overrides)
        return WorktreeManager(cfg, global_dir=self.global_dir)

    def test_worktreeinclude_copy_leading_dot_and_security_rejections(self):
        # Create ignored files, nested local config, untracked file, and escaping symlink
        (self.repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
        (self.repo / "config").mkdir(exist_ok=True)
        (self.repo / "config" / "local.json").write_text('{"debug": true}\n', encoding="utf-8")
        (self.repo / "extra.local").write_text("LOCAL=yes\n", encoding="utf-8")
        outside = self.temp_dir / "outside.txt"
        outside.write_text("DO_NOT_COPY\n", encoding="utf-8")
        (self.repo / "escape.local").symlink_to(outside)

        (self.repo / ".worktreeinclude").write_text(
            "\n# comments ignored\n./.env\nconfig/local.json\n*.local\napp.py\n",
            encoding="utf-8",
        )

        mgr = self._manager()
        handle = mgr.create(self.env, agent="worker", run_dir=self.run_dir / "w1")
        try:
            wt = handle.worktree_root
            self.assertNotEqual(wt, self.repo.resolve())
            self.assertEqual((wt / ".env").read_text(encoding="utf-8"), "SECRET=1\n")
            self.assertEqual(
                (wt / "config" / "local.json").read_text(encoding="utf-8"),
                '{"debug": true}\n',
            )
            self.assertEqual((wt / "extra.local").read_text(encoding="utf-8"), "LOCAL=yes\n")
            # Escaping symlink must NOT be copied
            self.assertFalse((wt / "escape.local").exists())
            # Existing tracked file (app.py) must NOT be counted as copied/overwritten
            self.assertEqual(
                sorted(handle.copied_files),
                [".env", "config/local.json", "extra.local"],
            )

            # Even non-gitignored .worktreeinclude copies (extra.local, config/local.json)
            # must be excluded from patch.diff
            (wt / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
            exit_code, footer = handle.finish(succeeded=True, exit_code=0)
            self.assertEqual(exit_code, 0)
            self.assertIn("Included via .worktreeinclude: 3 file(s)", footer)
            assert handle.patch_path is not None
            patch_text = handle.patch_path.read_text(encoding="utf-8")
            self.assertIn("diff --git a/app.py b/app.py", patch_text)
            self.assertNotIn("extra.local", patch_text)
            self.assertNotIn("config/local.json", patch_text)
            self.assertNotIn(".env", patch_text)
        finally:
            handle.cleanup()

        self.assertEqual(mgr.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        # Negative security validation on .worktreeinclude patterns
        for bad_pattern in ("/etc/passwd", "../secret", ".git/config"):
            (self.repo / ".worktreeinclude").write_text(f"{bad_pattern}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_worktreeinclude(self.repo.resolve(), ".worktreeinclude")

    def test_worktreeinclude_limits_cleanup_on_failure(self):
        (self.repo / "a.env").write_text("12345", encoding="utf-8")
        (self.repo / "b.env").write_text("67890", encoding="utf-8")
        (self.repo / ".worktreeinclude").write_text("*.env\n", encoding="utf-8")

        mgr_files = self._manager(copy_max_files=1)
        with self.assertRaises(RuntimeError):
            mgr_files.create(self.env, agent="worker")
        self.assertEqual(mgr_files.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        mgr_bytes = self._manager(copy_max_bytes=6)
        with self.assertRaises(RuntimeError):
            mgr_bytes.create(self.env, agent="worker")
        self.assertEqual(mgr_bytes.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

    def test_patch_capture_covers_commits_untracked_spaces_and_ignores_artifacts(self):
        mgr = self._manager(apply_on_success=False)
        handle = mgr.create(self.env, agent="worker", run_dir=self.run_dir / "w_patch")
        try:
            wt = handle.worktree_root
            # 1. Commit change to tracked file inside temporary branch
            (wt / "app.py").write_text("VALUE = 42\n", encoding="utf-8")
            _git(wt, "add", "app.py")
            _git(wt, "commit", "-m", "worker commit")
            # 2. Add untracked file with spaces
            (wt / "new file.txt").write_text("hello world\n", encoding="utf-8")
            # 3. Create gitignored build artifacts
            (wt / "dist").mkdir()
            (wt / "dist" / "bundle.js").write_text("ignored\n", encoding="utf-8")
            (wt / "cache.pyc").write_text("ignored\n", encoding="utf-8")

            exit_code, footer = handle.finish(succeeded=True, exit_code=0)
            self.assertEqual(exit_code, 0)
            assert handle.patch_path is not None
            self.assertEqual(handle.patch_path, (self.run_dir / "w_patch" / "patch.diff").resolve())
            patch_text = handle.patch_path.read_text(encoding="utf-8")
            self.assertIn("VALUE = 42", patch_text)
            self.assertIn("new file.txt", patch_text)
            self.assertIn("hello world", patch_text)
            self.assertNotIn("dist/bundle.js", patch_text)
            self.assertNotIn("cache.pyc", patch_text)
            self.assertIn("Patch saved:", footer)
            # Parent repository remains untouched
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 1\n")
            self.assertFalse((self.repo / "new file.txt").exists())
        finally:
            handle.cleanup()

        self.assertFalse(handle.worktree_root.exists())
        self.assertEqual(_list_branches(self.repo), ["main"])
        # Idempotent cleanup
        handle.cleanup()
        self.assertEqual(mgr.active_count(), 0)

    def test_no_changes_writes_no_patch_file(self):
        mgr = self._manager()
        handle = mgr.create(self.env, agent="worker", run_dir=self.run_dir / "w_empty")
        try:
            exit_code, footer = handle.finish(succeeded=True, exit_code=0)
            self.assertEqual(exit_code, 0)
            self.assertIsNone(handle.patch_path)
            self.assertFalse((self.run_dir / "w_empty" / "patch.diff").exists())
            self.assertIn("Patch: none (no changes)", footer)
        finally:
            handle.cleanup()

    def test_subdirectory_workspace_maps_inside_worktree(self):
        sub = self.repo / "services" / "api"
        sub.mkdir(parents=True)
        (sub / "handler.py").write_text("OK = True\n", encoding="utf-8")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-m", "add subdir")

        sub_env = Environment(workspace_dir=sub, logs_dir=self.run_dir / "sub_logs")
        mgr = self._manager()
        handle = mgr.create(sub_env, agent="worker", run_dir=self.run_dir / "w_sub")
        try:
            self.assertEqual(
                handle.env.workspace_dir,
                (handle.worktree_root / "services" / "api").resolve(),
            )
            handle.env.write_file("handler.py", "OK = False\n")
            exit_code, _ = handle.finish(succeeded=True, exit_code=0)
            self.assertEqual(exit_code, 0)
            assert handle.patch_path is not None
            patch = handle.patch_path.read_text(encoding="utf-8")
            self.assertIn("services/api/handler.py", patch)
        finally:
            handle.cleanup()
            sub_env.teardown()

    def test_apply_on_success_verify_failure_and_conflict(self):
        # 1. Passing verify + apply_on_success applies patch cleanly
        mgr_ok = self._manager(
            apply_on_success=True,
            verify_command="grep -q 'VALUE = 99' app.py",
        )
        h1 = mgr_ok.create(self.env, agent="worker", run_dir=self.run_dir / "apply_ok")
        try:
            (h1.worktree_root / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
            code, footer = h1.finish(succeeded=True, exit_code=0)
            self.assertEqual(code, 0)
            self.assertTrue(h1.verify_passed)
            self.assertTrue(h1.applied)
            self.assertEqual(h1.applied_files, ("app.py",))
            self.assertIn("Applied to parent workspace (1 file(s)).", footer)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 99\n")
        finally:
            h1.cleanup()

        # Reset parent repo
        _git(self.repo, "checkout", "--", "app.py")

        # 2. Failing verify saves patch, returns exit 1, and skips apply
        mgr_fail = self._manager(
            apply_on_success=True,
            verify_command="grep -q 'EXPECTED' app.py",
        )
        h2 = mgr_fail.create(self.env, agent="worker", run_dir=self.run_dir / "verify_fail")
        try:
            (h2.worktree_root / "app.py").write_text("VALUE = 7\n", encoding="utf-8")
            code, footer = h2.finish(succeeded=True, exit_code=0)
            self.assertEqual(code, 1)
            self.assertFalse(h2.verify_passed)
            self.assertFalse(h2.applied)
            assert h2.patch_path is not None and h2.patch_path.is_file()
            self.assertIn("Verification: failed (exit 1)", footer)
            self.assertIn("Apply skipped: verification failed.", footer)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 1\n")
        finally:
            h2.cleanup()

        # 3. Conflict against dirty parent leaves parent unchanged and returns exit 1
        (self.repo / "app.py").write_text("VALUE = 500\n", encoding="utf-8")
        h3 = mgr_ok.create(self.env, agent="worker", run_dir=self.run_dir / "apply_conflict")
        try:
            (h3.worktree_root / "app.py").write_text("VALUE = 99\n", encoding="utf-8")
            code, footer = h3.finish(succeeded=True, exit_code=0)
            self.assertEqual(code, 1)
            self.assertFalse(h3.applied)
            self.assertIn("Apply failed (parent tree unchanged)", footer)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 500\n")
        finally:
            h3.cleanup()

        # 4. Unfinished subagent skips apply
        _git(self.repo, "checkout", "--", "app.py")
        h4 = self._manager(apply_on_success=True).create(
            self.env, agent="worker", run_dir=self.run_dir / "unfinished"
        )
        try:
            (h4.worktree_root / "app.py").write_text("VALUE = 3\n", encoding="utf-8")
            code, footer = h4.finish(succeeded=False, exit_code=1)
            self.assertEqual(code, 1)
            self.assertFalse(h4.applied)
            self.assertIn("Apply skipped: subagent did not finish cleanly.", footer)
            self.assertEqual((self.repo / "app.py").read_text(encoding="utf-8"), "VALUE = 1\n")
        finally:
            h4.cleanup()

    def test_guards_non_git_unborn_readonly_container_allowlist_and_max_active(self):
        non_git = self.temp_dir / "plain"
        non_git.mkdir()
        plain_env = Environment(workspace_dir=non_git)
        unborn = self.temp_dir / "unborn"
        unborn.mkdir()
        _git(unborn, "init", "-b", "main")
        unborn_env = Environment(workspace_dir=unborn)
        ro_env = ReadOnlyEnvironment(self.env)
        guarded_ro = GuardedEnvironment(self.env, mode="read-only")
        container_env = _FakeContainerEnv(workspace_dir=self.repo)
        guarded_ask = GuardedEnvironment(self.env, mode="ask", confirm_handler=lambda a, d: True)

        mgr = self._manager(allow_agents=("worker",), max_active=1)
        try:
            self.assertFalse(mgr.can_isolate(plain_env, "worker"))
            self.assertFalse(mgr.can_isolate(unborn_env, "worker"))
            self.assertFalse(mgr.can_isolate(ro_env, "worker"))
            self.assertFalse(mgr.can_isolate(guarded_ro, "worker"))
            self.assertFalse(mgr.can_isolate(container_env, "worker"))
            self.assertFalse(mgr.can_isolate(self.env, "review-fix"))
            self.assertTrue(mgr.can_isolate(self.env, "worker"))
            self.assertTrue(mgr.can_isolate(guarded_ask, "worker"))

            # GuardedEnvironment mode and confirm_handler are preserved on child env
            h = mgr.create(guarded_ask, agent="worker")
            try:
                self.assertIsInstance(h.env, GuardedEnvironment)
                self.assertEqual(h.env.mode, "ask")
                with self.assertRaises(RuntimeError) as ctx:
                    mgr.create(self.env, agent="worker")
                self.assertIn("Active worktree limit reached (1)", str(ctx.exception))
            finally:
                h.cleanup()
            self.assertEqual(mgr.active_count(), 0)
        finally:
            plain_env.teardown()
            unborn_env.teardown()

    def test_verify_command_cancellation_and_timeout_cleanup(self):
        # 1. Cancel probe interrupts running verify command immediately
        cancel_event = threading.Event()
        mgr = self._manager(verify_command="sleep 10", verify_timeout=20.0)
        handle = mgr.create(self.env, agent="worker", run_dir=self.run_dir / "verify_cancel")
        handle.env.set_cancel_probe(cancel_event.is_set)
        timer = threading.Timer(0.15, cancel_event.set)
        timer.start()
        t0 = time.monotonic()
        try:
            with self.assertRaises(ModelCancelledError):
                handle.finish(succeeded=True, exit_code=0)
        finally:
            timer.cancel()
            handle.env.set_cancel_probe(None)
            handle.cleanup()
        self.assertLess(time.monotonic() - t0, 3.0)
        self.assertEqual(mgr.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        # 2. Timeout during verify command returns exit 1 and cleans up
        mgr_to = self._manager(verify_command="sleep 5", verify_timeout=0.2)
        h_to = mgr_to.create(self.env, agent="worker", run_dir=self.run_dir / "verify_timeout")
        try:
            code, footer = h_to.finish(succeeded=True, exit_code=0)
            self.assertEqual(code, 1)
            self.assertFalse(h_to.verify_passed)
            self.assertIn("Verification: failed (exit 124)", footer)
        finally:
            h_to.cleanup()
        self.assertEqual(mgr_to.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])


class TestParallelWorkersAndCancellation(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_wt_par_"))
        self.global_dir = self.temp_dir / "global"
        self.repo = self.temp_dir / "repo"
        self.run_dir = self.temp_dir / "run"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _init_git_repo(self.repo, {"solution.py": "def solve():\n    return 0\n"})
        self.env = Environment(workspace_dir=self.repo, logs_dir=self.run_dir / "logs")

    def tearDown(self):
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_registry(self, env: Environment) -> ToolRegistry:
        reg = ToolRegistry(env=env)
        reg.register(BashTool(env))
        reg.register(ReadFileTool(env))
        reg.register(WriteFileTool(env))
        reg.register(EditFileTool(env))
        return reg

    def test_concurrent_best_of_n_workers_use_barrier_without_races(self):
        provider = WorktreeToolProvider(
            WorktreeConfig(apply_on_success=False), global_dir=self.global_dir
        )
        provider.startup(self.env)

        barrier = threading.Barrier(2, timeout=5.0)
        observed_workspaces: list[str] = []
        obs_lock = threading.Lock()

        def handler(messages, tools):
            # Each worker runs 2 steps: first step edits solution.py, second finishes.
            has_tool_result = any(m.role == "tool" for m in messages)
            user_prompt = next(m.content for m in messages if m.role == "user")
            if not has_tool_result:
                # Extract workspace path from system prompt to prove distinct checkouts
                sys_text = str(messages[0].content)
                ws_line = next(
                    (ln for ln in sys_text.splitlines() if "existing project directory at" in ln),
                    "",
                )
                with obs_lock:
                    observed_workspaces.append(ws_line)
                # Barrier proves BOTH write-capable workers execute concurrently!
                barrier.wait()
                val = "1" if "attempt A" in str(user_prompt) else "2"
                return (
                    f"Writing {val}",
                    [
                        ToolCall(
                            id=f"c_{val}",
                            name="write_file",
                            arguments={
                                "path": "solution.py",
                                "content": f"def solve():\n    return {val}\n",
                            },
                        )
                    ],
                )
            return f"Done with {user_prompt}", []

        model = _CallbackModel(handler)
        reg = self._make_registry(self.env)
        sub_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: model,
            run_dir_getter=lambda: self.run_dir,
            workspace_isolator=provider,
        )

        # Call-level parallel safety is now True for isolated worker calls
        self.assertTrue(sub_tool.is_call_parallel_safe({"agent": "worker", "task": "x"}))
        self.assertTrue(
            sub_tool.is_call_parallel_safe(
                {"tasks": [{"agent": "worker", "task": "a"}, {"agent": "worker", "task": "b"}]}
            )
        )

        # Execute Best-of-N competing workers editing the SAME file concurrently
        code, output = sub_tool.execute(
            tasks=[
                {"agent": "worker", "task": "attempt A"},
                {"agent": "worker", "task": "attempt B"},
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(set(observed_workspaces)), 2)

        # Parent file is completely untouched
        self.assertEqual(
            (self.repo / "solution.py").read_text(encoding="utf-8"),
            "def solve():\n    return 0\n",
        )

        # Both distinct patch.diff artifacts were saved
        patches = sorted((self.run_dir / "subagents").glob("worker_*/patch.diff"))
        self.assertEqual(len(patches), 2)
        contents = sorted(p.read_text(encoding="utf-8") for p in patches)
        self.assertIn("return 1", contents[0])
        self.assertIn("return 2", contents[1])
        self.assertIn("Patch saved:", output)

        # All temp worktrees and branches were cleaned up deterministically
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        # Same parent without isolator still blocks parallel workers (existing safety contract)
        unisolated_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: model,
            run_dir_getter=lambda: self.run_dir,
        )
        self.assertFalse(unisolated_tool.is_call_parallel_safe({"agent": "worker", "task": "x"}))
        err_code, err_out = unisolated_tool.execute(
            tasks=[
                {"agent": "worker", "task": "attempt A"},
                {"agent": "worker", "task": "attempt B"},
            ]
        )
        self.assertEqual(err_code, 1)
        self.assertIn("cannot run write-capable subagent(s)", err_out)

    def test_parallel_agent_loop_subagent_calls_and_cleanup_on_cancel_and_error(self):
        provider = WorktreeToolProvider(
            WorktreeConfig(apply_on_success=False), global_dir=self.global_dir
        )
        provider.startup(self.env)

        barrier = threading.Barrier(2, timeout=5.0)

        def child_handler(messages, tools):
            barrier.wait()
            return "ok", []

        child_model = _CallbackModel(child_handler)
        reg = self._make_registry(self.env)
        sub_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: child_model,
            run_dir_getter=lambda: self.run_dir,
            workspace_isolator=provider,
        )
        reg.register(sub_tool)

        parent_model = MockModel(
            [
                (
                    "Fan out two workers",
                    [
                        ToolCall(
                            id="w1", name="subagent", arguments={"agent": "worker", "task": "t1"}
                        ),
                        ToolCall(
                            id="w2", name="subagent", arguments={"agent": "worker", "task": "t2"}
                        ),
                    ],
                )
            ]
        )
        mem = Memory(system_prompt="sys", user_prompt="go")
        loop = AgentLoop(model=parent_model, memory=mem, tools=reg)
        terminated, trace = loop.step(1)
        self.assertFalse(terminated)
        self.assertEqual(len(trace.tool_results), 2)
        self.assertEqual(trace.tool_results[0]["exit_code"], 0)
        self.assertEqual(trace.tool_results[1]["exit_code"], 0)
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])

        # Failure cleanup: worker raising RuntimeError
        def failing_handler(messages, tools):
            raise RuntimeError("boom")

        fail_model = _CallbackModel(failing_handler)
        fail_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: fail_model,
            run_dir_getter=lambda: self.run_dir,
            max_retries=0,
            retry_delay=0.0,
            workspace_isolator=provider,
        )
        # Failure cleanup: worker encountering model error
        code, err_out = fail_tool.execute(agent="worker", task="crash")
        self.assertEqual(code, 1)
        self.assertIn("error", err_out.lower())
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        # Cancel cleanup: worker raising ModelCancelledError
        def cancel_handler(messages, tools):
            raise ModelCancelledError("Esc pressed")

        cancel_model = _CallbackModel(cancel_handler)
        cancel_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: cancel_model,
            run_dir_getter=lambda: self.run_dir,
            workspace_isolator=provider,
        )
        with self.assertRaises(ModelCancelledError):
            cancel_tool.execute(agent="worker", task="abort")
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

        # Pre-cancelled probe prevents worktree creation entirely
        cancel_model.set_cancel_probe(lambda: True)
        with self.assertRaises(ModelCancelledError):
            cancel_tool.execute(agent="worker", task="already cancelled")
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])

    def test_harness_end_to_end_worktree_plugin_integration(self):
        # Verify Harness wires WorktreeToolProvider -> SubagentTool + prompt summary + teardown
        step_idx = {"n": 0}

        def model_handler(messages, tools):
            if any(m.role == "user" and "worker-edit" in str(m.content) for m in messages):
                if not any(m.role == "tool" for m in messages):
                    return (
                        "editing",
                        [
                            ToolCall(
                                id="e1",
                                name="write_file",
                                arguments={
                                    "path": "solution.py",
                                    "content": "def solve():\n    return 77\n",
                                },
                            )
                        ],
                    )
                return "worker done", []
            step_idx["n"] += 1
            if step_idx["n"] == 1:
                sys_prompt = str(messages[0].content)
                self.assertIn("Git worktree isolation is enabled", sys_prompt)
                return (
                    "delegate",
                    [
                        ToolCall(
                            id="s1",
                            name="subagent",
                            arguments={"agent": "worker", "task": "worker-edit"},
                        )
                    ],
                )
            return "all done", []

        model = _CallbackModel(model_handler)
        harness = Harness(
            model=model,
            workspace_dir=self.repo,
            global_dir=self.global_dir,
            runs_dir=self.temp_dir / "runs",
            plugin_options={"enable_worktree_isolation": True},
        )
        result = harness.run(Task(id="wt_e2e", instruction="Run worker isolated", max_steps=5))
        self.assertEqual(result.finish_reason, "completed")
        # Parent repo updated automatically under default apply_on_success=True
        self.assertEqual(
            (self.repo / "solution.py").read_text(encoding="utf-8"),
            "def solve():\n    return 77\n",
        )
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])
        worker_patches = list((self.temp_dir / "runs").rglob("subagents/worker_*/patch.diff"))
        self.assertEqual(len(worker_patches), 1)
        self.assertIn("return 77", worker_patches[0].read_text(encoding="utf-8"))
        run_patches = list((self.temp_dir / "runs").glob("wt_e2e_*/patch.diff"))
        self.assertEqual(len(run_patches), 1)
        self.assertIn("return 77", run_patches[0].read_text(encoding="utf-8"))

    def test_non_utf8_patch_round_trip_and_teardown_cleanup(self):
        raw_before = b"header\n\x80\xff\xfe\n"
        raw_after = b"header\n\x80\xff\xfd\nnew\n"
        (self.repo / "latin.dat").write_bytes(raw_before)
        _git(self.repo, "add", "latin.dat")
        _git(self.repo, "commit", "-m", "add non-utf8 file")

        mgr = WorktreeManager(WorktreeConfig(apply_on_success=True), global_dir=self.global_dir)
        handle = mgr.create(self.env, agent="worker", run_dir=self.run_dir / "non_utf8")
        try:
            (handle.worktree_root / "latin.dat").write_bytes(raw_after)
            code, footer = handle.finish(succeeded=True, exit_code=0)
            self.assertEqual(code, 0)
            self.assertTrue(handle.applied)
            self.assertEqual(handle.applied_files, ("latin.dat",))
            self.assertIn("Applied to parent workspace (1 file(s)).", footer)
            self.assertEqual((self.repo / "latin.dat").read_bytes(), raw_after)
            assert handle.patch_path is not None
            self.assertEqual(handle.patch_path.read_bytes(), handle.patch_diff_bytes)
        finally:
            handle.cleanup()

        # Provider / parent_env teardown cleans up any leaked active worktrees
        provider = WorktreeToolProvider(
            WorktreeConfig(apply_on_success=False), global_dir=self.global_dir
        )
        local_env = Environment(workspace_dir=self.repo, logs_dir=self.run_dir / "teardown_logs")
        provider.startup(local_env)
        leaked = provider.create_isolated_subagent_workspace(
            local_env, agent="worker", task="leak", run_dir=self.run_dir / "leaked"
        )
        self.assertEqual(provider.manager.active_count(), 1)
        self.assertTrue(leaked.worktree_root.exists())
        local_env.teardown()
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertFalse(leaked.worktree_root.exists())
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

    def test_concurrent_apply_on_success_disjoint_and_conflict(self):
        # 1. Disjoint parallel workers both apply cleanly and notify on_file_modified
        provider = WorktreeToolProvider(
            WorktreeConfig(apply_on_success=True), global_dir=self.global_dir
        )
        provider.startup(self.env)
        modified_events: list[str] = []
        mod_lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5.0)

        def disjoint_handler(messages, tools):
            has_tool_result = any(m.role == "tool" for m in messages)
            user_prompt = str(next(m.content for m in messages if m.role == "user"))
            if not has_tool_result:
                barrier.wait()
                fname = "a.py" if "slice A" in user_prompt else "b.py"
                return (
                    f"write {fname}",
                    [
                        ToolCall(
                            id=f"c_{fname}",
                            name="write_file",
                            arguments={"path": fname, "content": f"FROM = '{fname}'\n"},
                        )
                    ],
                )
            return "done", []

        reg = self._make_registry(self.env)
        model = _CallbackModel(disjoint_handler)

        def on_mod(path: str) -> None:
            with mod_lock:
                modified_events.append(path)

        sub_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: model,
            run_dir_getter=lambda: self.run_dir / "disjoint",
            on_file_modified=on_mod,
            workspace_isolator=provider,
        )
        code, _ = sub_tool.execute(
            tasks=[
                {"agent": "worker", "task": "slice A"},
                {"agent": "worker", "task": "slice B"},
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual((self.repo / "a.py").read_text(encoding="utf-8"), "FROM = 'a.py'\n")
        self.assertEqual((self.repo / "b.py").read_text(encoding="utf-8"), "FROM = 'b.py'\n")
        self.assertEqual(sorted(modified_events), ["a.py", "b.py"])
        self.assertEqual(provider.manager.active_count(), 0)

        # 2. Same-file conflict: exactly one applies, the other returns exit 1 and keeps patch.diff
        barrier_c = threading.Barrier(2, timeout=5.0)

        def conflict_handler(messages, tools):
            has_tool_result = any(m.role == "tool" for m in messages)
            user_prompt = str(next(m.content for m in messages if m.role == "user"))
            if not has_tool_result:
                barrier_c.wait()
                val = "10" if "one" in user_prompt else "20"
                return (
                    f"set {val}",
                    [
                        ToolCall(
                            id=f"c_{val}",
                            name="write_file",
                            arguments={
                                "path": "solution.py",
                                "content": f"def solve():\n    return {val}\n",
                            },
                        )
                    ],
                )
            return "done", []

        conflict_model = _CallbackModel(conflict_handler)
        conflict_tool = SubagentTool(
            env=self.env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: conflict_model,
            run_dir_getter=lambda: self.run_dir / "conflict",
            workspace_isolator=provider,
        )
        c_code, c_out = conflict_tool.execute(
            tasks=[
                {"agent": "worker", "task": "one"},
                {"agent": "worker", "task": "two"},
            ]
        )
        self.assertEqual(c_code, 1)
        self.assertIn("Applied to parent workspace (1 file(s)).", c_out)
        self.assertIn("Apply failed (parent tree unchanged)", c_out)
        final_val = (self.repo / "solution.py").read_text(encoding="utf-8")
        self.assertTrue(
            final_val == "def solve():\n    return 10\n"
            or final_val == "def solve():\n    return 20\n"
        )
        patches = sorted((self.run_dir / "conflict" / "subagents").glob("worker_*/patch.diff"))
        self.assertEqual(len(patches), 2)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])

    def test_ask_mode_still_serializes_isolated_workers(self):
        ask_env = GuardedEnvironment(self.env, mode="ask", confirm_handler=lambda a, d: True)
        provider = WorktreeToolProvider(
            WorktreeConfig(apply_on_success=False), global_dir=self.global_dir
        )
        provider.startup(ask_env)

        in_flight = 0
        max_in_flight = 0
        lock = threading.Lock()

        def handler(messages, tools):
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                time.sleep(0.05)
                return "ok", []
            finally:
                with lock:
                    in_flight -= 1

        model = _CallbackModel(handler)
        reg = self._make_registry(ask_env)
        sub_tool = SubagentTool(
            env=ask_env,
            parent_registry=reg,
            subagents=dict(BUILTIN_SUBAGENTS),
            model_getter=lambda: model,
            run_dir_getter=lambda: self.run_dir / "ask",
            workspace_isolator=provider,
        )
        code, _ = sub_tool.execute(
            tasks=[
                {"agent": "worker", "task": "first"},
                {"agent": "worker", "task": "second"},
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(max_in_flight, 1)
        self.assertEqual(provider.manager.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])

    def test_create_aborted_by_concurrent_cleanup_all_leaves_no_worktree(self):
        from unittest.mock import patch

        mgr = WorktreeManager(WorktreeConfig(apply_on_success=False), global_dir=self.global_dir)
        real_copy = __import__(
            "plugins.worktree.manager", fromlist=["_copy_worktree_includes"]
        )._copy_worktree_includes

        def copy_with_teardown(*args, **kwargs):
            # Simulate parent teardown calling cleanup_all() right after git worktree add
            mgr.cleanup_all()
            return real_copy(*args, **kwargs)

        with patch(
            "plugins.worktree.manager._copy_worktree_includes", side_effect=copy_with_teardown
        ):
            with self.assertRaises(RuntimeError) as ctx:
                mgr.create(self.env, agent="worker", run_dir=self.run_dir / "race")
        self.assertIn("aborted by teardown", str(ctx.exception))
        self.assertEqual(mgr.active_count(), 0)
        self.assertEqual(_list_branches(self.repo), ["main"])
        self.assertEqual(_list_worktrees(self.repo), [self.repo.resolve()])


if __name__ == "__main__":
    unittest.main()
