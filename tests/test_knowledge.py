from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from core.config import ConfigLayers
from core.environment import Environment, GuardedEnvironment, ReadOnlyEnvironment
from core.harness import Harness
from core.model import MockModel
from core.plugins import (
    PluginContext,
    discover_plugins,
    load_plugin_manifest,
    register_plugin_cli_options,
    should_activate_plugin,
)
from core.presets import AgentPreset
from core.protocols import ToolProvider
from core.types import Task, ToolCall
from plugins.knowledge import (
    KNOWLEDGE_TOOL_NAMES,
    KnowledgeConfig,
    KnowledgeNote,
    KnowledgeStatus,
    KnowledgeStore,
    KnowledgeToolProvider,
    assess_note_staleness,
    create_knowledge_plugin,
    detect_secret_leak,
    get_knowledge_default,
    load_knowledge_defaults,
    normalize_anchor_paths,
    normalize_tags,
    parse_knowledge_file,
    resolve_knowledge_config,
    serialize_knowledge_note,
    validate_topic_slug,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo(repo: Path, files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "HEAD")


def _make_ctx(
    tmp: Path,
    *,
    global_cfg: dict | None = None,
    project_cfg: dict | None = None,
    preset_cfg: dict | None = None,
    explicit_cfg: dict | None = None,
    preset: AgentPreset | None = None,
    sandboxed: bool = False,
    docker: bool = False,
) -> PluginContext:
    manifest = load_plugin_manifest(
        Path(__file__).resolve().parent.parent / "plugins" / "knowledge",
        scope="bundled",
    )
    g_cfg = global_cfg or {}
    pr_cfg = preset_cfg or {}
    p_cfg = project_cfg or {}
    merged = {**g_cfg, **pr_cfg, **p_cfg}
    layers = ConfigLayers(
        global_config=g_cfg,
        project_config=p_cfg,
        preset_config=pr_cfg,
        merged=merged,
    )
    return PluginContext(
        plugin=manifest,
        layers=layers,
        explicit_config=explicit_cfg or {},
        trust_project_tools=False,
        allow_network_tools=True,
        global_dir=tmp / "global",
        workspace_dir=tmp / "ws",
        preset=preset,
        sandboxed=sandboxed,
        docker=docker,
    )


class TestKnowledgeConfigAndGuards(unittest.TestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        (self.tmp / "ws").mkdir()
        (self.tmp / "global").mkdir()

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_defaults_and_config_precedence(self):
        defaults = load_knowledge_defaults()
        self.assertEqual(defaults["enable_knowledge"], False)
        self.assertEqual(defaults["knowledge_dir"], ".microharness/knowledge")
        self.assertEqual(defaults["knowledge_archive_subdir"], "_archive")
        self.assertEqual(get_knowledge_default("knowledge_max_topics"), 12)
        self.assertEqual(get_knowledge_default("knowledge_max_topic_chars"), 3000)
        self.assertEqual(get_knowledge_default("knowledge_max_summary_chars"), 320)
        self.assertEqual(get_knowledge_default("knowledge_stale_after_days"), 90)
        self.assertEqual(get_knowledge_default("knowledge_auto_archive_dead_paths"), True)

        ctx = _make_ctx(
            self.tmp,
            global_cfg={"knowledge_max_topics": 5},
            project_cfg={"plugins": {"knowledge": {"knowledge_max_topics": 7}}},
            explicit_cfg={"knowledge_max_topics": 9, "knowledge_stale_after_days": 0},
        )
        cfg = resolve_knowledge_config(ctx)
        self.assertEqual(cfg.max_topics, 9)
        self.assertEqual(cfg.stale_after_days, 0)

        ctx_plugin_layer = _make_ctx(
            self.tmp,
            global_cfg={"knowledge_max_topics": 5},
            project_cfg={"plugins": {"knowledge": {"knowledge_max_topics": 7}}},
        )
        self.assertEqual(resolve_knowledge_config(ctx_plugin_layer).max_topics, 7)

    def test_config_rejects_invalid_values(self):
        invalid_cases = [
            {"knowledge_max_topics": 0},
            {"knowledge_max_topics": True},
            {"knowledge_max_topics": -3},
            {"knowledge_stale_after_days": -1},
            {"knowledge_stale_after_days": True},
            {"knowledge_git_timeout": 0},
            {"knowledge_dir": "/abs/path"},
            {"knowledge_dir": "../escape"},
            {"knowledge_dir": ".git/knowledge"},
            {"knowledge_dir": "AGENTS.md"},
            {"knowledge_archive_subdir": ".."},
            {"knowledge_archive_subdir": "a/b"},
            {"knowledge_archive_subdir": ".hidden"},
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                ctx = _make_ctx(self.tmp, explicit_cfg=bad)
                with self.assertRaises(ValueError):
                    resolve_knowledge_config(ctx)

    def test_slug_path_tag_and_secret_validation(self):
        self.assertEqual(validate_topic_slug(" Build-And_Test.md "), "build-and_test")
        for bad_slug in ("", "..", "../x", "a/b", "_archive", "archive", "AGENTS", "index", "A B"):
            with self.subTest(slug=bad_slug):
                with self.assertRaises(ValueError):
                    validate_topic_slug(bad_slug)

        ws = self.tmp / "ws"
        (ws / "src").mkdir()
        (ws / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
        self.assertEqual(
            normalize_anchor_paths(["./src/app.py", "src\\app.py"], ws, 4),
            ("src/app.py",),
        )
        outside = self.tmp / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        link = ws / "escape.txt"
        link.symlink_to(outside)

        for bad_path in (
            ["/etc/passwd"],
            ["../outside.txt"],
            [".git/config"],
            ["escape.txt"],
            [""],
        ):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError):
                    normalize_anchor_paths(bad_path, ws, 4)

        self.assertEqual(normalize_tags(["Tests", "tests", " CodeGen "], 3), ("tests", "codegen"))
        with self.assertRaises(ValueError):
            normalize_tags(["a", "b", "c"], 2)
        with self.assertRaises(ValueError):
            normalize_tags("tests", 5)
        with self.assertRaises(ValueError):
            normalize_anchor_paths("src/app.py", ws, 5)
        with self.assertRaises(ValueError) as missing_err:
            normalize_anchor_paths(["src/does_not_exist.py"], ws, 5, require_existing=True)
        self.assertIn("src/does_not_exist.py", str(missing_err.exception))

        self.assertIsNone(
            detect_secret_leak("Run `CGO_ENABLED=0 go test ./...` with pytest -k foo")
        )
        leaks = [
            "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIE",
            "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop",
            "token=ghp_1234567890abcdefghijklmnopqrstuv",
            "key=AKIAIOSFODNN7EXAMPLE",
            "slack=xoxb-1234567890-abcdef",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz12345",
        ]
        for text in leaks:
            with self.subTest(text=text[:20]):
                self.assertIsNotNone(detect_secret_leak(text))


class TestKnowledgeStoreLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.ws = self.tmp / "repo"
        self.global_kb = self.tmp / "global" / "knowledge"
        self.head = _init_repo(
            self.ws,
            {
                "Makefile": "test:\n\tpytest\n",
                "src/auth.py": "TOKEN = 1\n",
                "src/db.py": "DB = 1\n",
                "AGENTS.md": "# Keep untouched\n",
            },
        )
        self.cfg = KnowledgeConfig()
        self.store = KnowledgeStore(
            workspace_dir=self.ws,
            config=self.cfg,
            global_knowledge_dir=self.global_kb,
        )

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_frontmatter_round_trip_and_plain_markdown(self):
        note = KnowledgeNote(
            slug="auth-quirks",
            title="Auth: header ordering",
            summary="Always normalize # lowercase before signing",
            content="Line 1\n\nLine 2",
            scope="project",
            path=self.ws / ".microharness" / "knowledge" / "auth-quirks.md",
            tags=("auth", "http"),
            paths=("src/auth.py",),
            updated_at="2026-12-27",
            last_verified_commit=self.head[:7],
        )
        serialized = serialize_knowledge_note(note)
        note.path.parent.mkdir(parents=True, exist_ok=True)
        note.path.write_text(serialized, encoding="utf-8")

        parsed = parse_knowledge_file(note.path, scope="project")
        self.assertEqual(parsed.slug, "auth-quirks")
        self.assertEqual(parsed.title, "Auth: header ordering")
        self.assertEqual(parsed.summary, "Always normalize # lowercase before signing")
        self.assertEqual(parsed.tags, ("auth", "http"))
        self.assertEqual(parsed.paths, ("src/auth.py",))
        self.assertEqual(parsed.content, "Line 1\n\nLine 2")

        plain_path = self.ws / ".microharness" / "knowledge" / "hand-written.md"
        plain_path.write_text("# Build Notes\nUse make test.\n", encoding="utf-8")
        plain = parse_knowledge_file(plain_path, scope="project")
        self.assertEqual(plain.title, "Build Notes")
        self.assertEqual(plain.summary, "Build Notes")
        self.assertEqual(plain.content, "# Build Notes\nUse make test.")

        # Embedded double quotes, single quotes, and backslashes round-trip cleanly
        quoted_note = KnowledgeNote(
            slug="quoted-quirks",
            title='Run python -c "print(1)"',
            summary="Don't break paths like a\\b",
            content="Body text.",
            scope="project",
            path=self.ws / ".microharness" / "knowledge" / "quoted-quirks.md",
            tags=("it's", "cmd"),
            paths=("src/auth.py",),
            updated_at="2026-12-27",
            last_verified_commit=self.head[:7],
        )
        quoted_note.path.write_text(serialize_knowledge_note(quoted_note), encoding="utf-8")
        reparsed = parse_knowledge_file(quoted_note.path, scope="project")
        self.assertEqual(reparsed.title, 'Run python -c "print(1)"')
        self.assertEqual(reparsed.summary, "Don't break paths like a\\b")
        self.assertEqual(reparsed.tags, ("it's", "cmd"))

    def test_zero_mutation_reads_and_upsert_dedup_and_capacity(self):
        note, created = self.store.save_note(
            slug="build-test",
            title="Build and test",
            summary="Use CGO_ENABLED=0 make test",
            content="Run `CGO_ENABLED=0 make test`.",
            paths=["Makefile"],
            tags=["build", "tests"],
            today=dt.date(2026, 12, 20),
        )
        self.assertTrue(created)
        self.assertEqual(note.last_verified_commit, self.head[:7])

        before_bytes = note.path.read_bytes()
        before_mtime = note.path.stat().st_mtime_ns
        statuses = self.store.load_statuses(include_archived=False, auto_archive_dead=False)
        self.assertEqual([s.status for s in statuses], ["active"])
        read_status = self.store.read_note("build-test")
        self.assertEqual(read_status.status, "active")
        self.store.search_notes(query="CGO_ENABLED=0")
        self.assertEqual(note.path.read_bytes(), before_bytes)
        self.assertEqual(note.path.stat().st_mtime_ns, before_mtime)

        # Upsert updates in place
        updated, created_again = self.store.save_note(
            slug="build-test",
            title="Build and test v2",
            summary="Use CGO_ENABLED=0 make test-fast",
            content="Run `CGO_ENABLED=0 make test-fast`.",
            paths=["Makefile"],
            tags=["tests"],
            today=dt.date(2026, 12, 21),
        )
        self.assertFalse(created_again)
        self.assertEqual(updated.summary, "Use CGO_ENABLED=0 make test-fast")

        # Capacity cap rejects new slug but allows updating existing slug
        small_store = KnowledgeStore(
            workspace_dir=self.ws,
            config=KnowledgeConfig(max_topics=2),
        )
        small_store.save_note(
            slug="topic-b",
            title="B",
            summary="B sum",
            content="B body",
            today=dt.date(2026, 12, 1),
        )
        with self.assertRaises(ValueError) as ctx_err:
            small_store.save_note(
                slug="topic-c",
                title="C",
                summary="C sum",
                content="C body",
                today=dt.date(2026, 12, 22),
            )
        self.assertIn("2/2", str(ctx_err.exception))
        self.assertIn("topic-b", str(ctx_err.exception))
        self.assertIn("build-test", str(ctx_err.exception))
        # Updating existing slug still succeeds at cap
        small_store.save_note(
            slug="topic-b",
            title="B2",
            summary="B2 sum",
            content="B2 body",
            today=dt.date(2026, 12, 22),
        )

        # save_note rejects nonexistent project paths and bare strings
        with self.assertRaises(ValueError) as bad_save:
            self.store.save_note(
                slug="typo-path",
                title="Typo",
                summary="Typo path",
                content="body",
                paths=["src/does_not_exist.py"],
                today=dt.date(2026, 12, 27),
            )
        self.assertIn("src/does_not_exist.py", str(bad_save.exception))
        with self.assertRaises(ValueError):
            self.store.save_note(
                slug="bare-str",
                title="Bare",
                summary="Bare path",
                content="body",
                paths="src/auth.py",
                today=dt.date(2026, 12, 27),
            )

        # AGENTS.md untouched
        self.assertEqual((self.ws / "AGENTS.md").read_text(encoding="utf-8"), "# Keep untouched\n")

    def test_staleness_git_drift_dead_anchors_age_ttl_and_archive_restore(self):
        today = dt.date(2026, 12, 27)
        self.store.save_note(
            slug="auth-note",
            title="Auth",
            summary="Auth flow invariant",
            content="Header order matters.",
            paths=["src/auth.py", "src/db.py"],
            today=today,
        )
        self.store.save_note(
            slug="make-note",
            title="Make",
            summary="Makefile quirk",
            content="Use make test.",
            paths=["Makefile"],
            today=today,
        )

        # Commit modifying src/auth.py -> needs_recheck on auth-note, active on make-note
        (self.ws / "src" / "auth.py").write_text("TOKEN = 2\n", encoding="utf-8")
        _git(self.ws, "add", "src/auth.py")
        _git(self.ws, "commit", "-m", "update auth")

        statuses = {
            s.note.slug: s for s in self.store.load_statuses(auto_archive_dead=False, today=today)
        }
        self.assertEqual(statuses["auth-note"].status, "needs_recheck")
        self.assertIn("src/auth.py", statuses["auth-note"].reason)
        self.assertEqual(statuses["make-note"].status, "active")

        # Partial anchor deletion -> needs_recheck
        (self.ws / "src" / "db.py").unlink()
        auth_status = assess_note_staleness(
            statuses["auth-note"].note,
            workspace_dir=self.ws,
            config=self.cfg,
            today=today,
        )
        self.assertEqual(auth_status.status, "needs_recheck")
        self.assertIn("missing anchored path", auth_status.reason)

        # Delete ALL anchored paths of make-note
        (self.ws / "Makefile").unlink()
        # With auto_archive_dead=False -> flagged stale without mutating disk
        no_auto = {
            s.note.slug: s for s in self.store.load_statuses(auto_archive_dead=False, today=today)
        }
        self.assertEqual(no_auto["make-note"].status, "stale")
        self.assertTrue((self.ws / ".microharness" / "knowledge" / "make-note.md").is_file())

        # With auto_archive_dead=True -> moved to _archive/ and omitted from active index
        with_auto = self.store.load_statuses(auto_archive_dead=True, today=today)
        self.assertEqual([s.note.slug for s in with_auto], ["auth-note"])
        arch_path = self.ws / ".microharness" / "knowledge" / "_archive" / "make-note.md"
        self.assertTrue(arch_path.is_file())
        self.assertFalse((self.ws / ".microharness" / "knowledge" / "make-note.md").exists())

        # Age TTL marks needs_recheck
        future_day = today + dt.timedelta(days=91)
        aged = self.store.read_note("auth-note", today=future_day)
        self.assertEqual(aged.status, "needs_recheck")

        # Unreachable commit SHA in a git repo flags needs_recheck (and appears in render_index)
        dead_note = KnowledgeNote(
            slug="dead-commit-note",
            title="Dead commit",
            summary="Saved on another git history",
            content="Check before trusting.",
            scope="project",
            path=self.ws / ".microharness" / "knowledge" / "dead-commit-note.md",
            paths=("src/auth.py",),
            updated_at=today.isoformat(),
            last_verified_commit="deadbee",
        )
        dead_note.path.write_text(serialize_knowledge_note(dead_note), encoding="utf-8")
        dead_status = assess_note_staleness(
            dead_note,
            workspace_dir=self.ws,
            config=self.cfg,
            today=today,
        )
        self.assertEqual(dead_status.status, "needs_recheck")
        self.assertIn("not found in git history", dead_status.reason)
        self.assertIn(
            "dead-commit-note (needs-recheck):",
            self.store.render_index([dead_status], writes_allowed=True),
        )
        dead_note.path.unlink()

        # Negative case: in a non-git directory, missing commit SHA does NOT falsely trigger needs_recheck
        non_git_ws = self.tmp / "non_git_repo"
        (non_git_ws / "src").mkdir(parents=True)
        (non_git_ws / "src" / "auth.py").write_text("TOKEN = 1\n", encoding="utf-8")
        non_git_status = assess_note_staleness(
            dead_note,
            workspace_dir=non_git_ws,
            config=self.cfg,
            today=today,
        )
        self.assertEqual(non_git_status.status, "active")

        # Restore archived note back into active
        restored = self.store.restore_note("make-note", today=today)
        self.assertFalse(restored.archived)
        self.assertFalse(arch_path.exists())
        self.assertTrue((self.ws / ".microharness" / "knowledge" / "make-note.md").is_file())

        # Hard delete removes permanently
        self.store.archive_note("make-note", reason="obsolete", hard=True, today=today)
        self.assertFalse((self.ws / ".microharness" / "knowledge" / "make-note.md").exists())
        self.assertFalse(arch_path.exists())

    def test_shadowing_index_bounds_and_lexical_search(self):
        # Global topic shadowed by project topic of same slug
        self.store.save_note(
            slug="shared",
            title="Global Shared",
            summary="Global summary",
            content="global body",
            scope="global",
            today=dt.date(2026, 12, 27),
        )
        self.store.save_note(
            slug="global-only",
            title="Global Only",
            summary="Always use uv run",
            content="uv run pytest flag",
            tags=["uv"],
            scope="global",
            today=dt.date(2026, 12, 27),
        )
        self.store.save_note(
            slug="shared",
            title="Project Shared",
            summary="Project summary CGO_ENABLED=0",
            content="Go build needs CGO_ENABLED=0",
            paths=["src/auth.py"],
            tags=["go"],
            scope="project",
            today=dt.date(2026, 12, 27),
        )

        # Lexical search exact flag match, tag filter, path filter
        flag_hits = self.store.search_notes(query="CGO_ENABLED=0")
        self.assertEqual([s.note.slug for s, _ in flag_hits], ["shared"])
        self.assertEqual(flag_hits[0][0].note.scope, "project")
        self.assertEqual(
            [s.note.slug for s, _ in self.store.search_notes(tag="uv")],
            ["global-only"],
        )
        self.assertEqual(
            [s.note.slug for s, _ in self.store.search_notes(path_filter="src/auth")],
            ["shared"],
        )
        self.assertEqual(self.store.search_notes(query="nonexistent_zzz_token"), [])

        # Archived notes excluded unless include_archived=True
        self.store.archive_note("shared", reason="moved to _archive", today=dt.date(2026, 12, 27))
        self.assertEqual(self.store.search_notes(query="CGO_ENABLED=0"), [])
        arch_hits = self.store.search_notes(query="CGO_ENABLED=0", include_archived=True)
        self.assertEqual([s.note.slug for s, _ in arch_hits], ["shared"])
        self.assertEqual(arch_hits[0][0].status, "archived")

        # Index bounds truncation
        bounded_store = KnowledgeStore(
            workspace_dir=self.ws,
            config=KnowledgeConfig(max_index_topics=2, max_index_chars=320),
            global_knowledge_dir=self.global_kb,
        )
        for idx in range(4):
            bounded_store.save_note(
                slug=f"t{idx}",
                title=f"Topic {idx}",
                summary=f"Summary text for topic {idx} with details",
                content="body",
                today=dt.date(2026, 12, 27),
            )
        # Archive search & index bounds truncation
        self.assertIn(
            "knowledge(action='search')",
            bounded_store.render_index(bounded_store.load_statuses(), writes_allowed=True),
        )

        # Single long topic strictly stays within max_index_chars
        tight_store = KnowledgeStore(
            workspace_dir=self.ws,
            config=KnowledgeConfig(max_index_topics=5, max_index_chars=300),
            global_knowledge_dir=self.global_kb,
        )
        long_note = KnowledgeStatus(
            note=KnowledgeNote(
                slug="very-long-topic",
                title="Very Long Topic",
                summary="A" * 150,
                content="body",
                scope="project",
                path=self.ws / ".microharness" / "knowledge" / "very-long-topic.md",
                paths=("src/auth.py", "src/db.py", "Makefile"),
            ),
            status="active",
        )
        tight_rendered = tight_store.render_index([long_note], writes_allowed=True)
        self.assertLessEqual(len(tight_rendered), 300)
        self.assertIn("...", tight_rendered)


class TestKnowledgeSecurityAndHarnessIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_obj = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmp_obj.name)
        self.ws = self.tmp / "repo"
        self.global_dir = self.tmp / "global"
        self.runs_dir = self.tmp / "runs"
        self.global_dir.mkdir(parents=True)
        self.runs_dir.mkdir(parents=True)
        _init_repo(self.ws, {"Makefile": "test:\n\t@true\n", "src/mod.py": "VAL = 1\n"})

    def tearDown(self):
        self.tmp_obj.cleanup()

    def test_single_tool_guards_and_read_only_search(self):
        env = Environment(workspace_dir=self.ws, logs_dir=self.runs_dir / "logs")
        provider = KnowledgeToolProvider(
            config=KnowledgeConfig(),
            global_dir=self.global_dir,
        )
        self.assertIsInstance(provider, ToolProvider)
        provider.startup(env)
        tools = list(provider.get_tools())
        self.assertEqual([t.name for t in tools], ["knowledge"])
        kb_tool = tools[0]
        for phrase in (
            "user preferences",
            "short verified recipes",
            "resolved failures",
            "infra/build/env/test quirks",
            "confirmed business logic",
            "Never summarize code",
            "never save unverified guesses",
            "do not churn saves",
        ):
            self.assertIn(phrase, kb_tool.description)
        empty_summary = provider.prompt_summary()
        for phrase in (
            "user preferences",
            "short verified recipes",
            "resolved failures",
            "infra/build/env/test quirks",
            "confirmed business logic/unwritten domain terms",
            "Never summarize easily greppable",
            "never save unverified guesses",
        ):
            self.assertIn(phrase, empty_summary)

        # KnowledgeTool schema dynamically states configured char limits
        custom_provider = KnowledgeToolProvider(
            config=KnowledgeConfig(max_summary_chars=222, max_topic_chars=3333),
            global_dir=self.global_dir,
        )
        custom_tool = custom_provider.get_tools()[0]
        self.assertIn(
            "max 222 chars", custom_tool.parameters["properties"]["summary"]["description"]
        )
        self.assertIn(
            "max 3333 chars", custom_tool.parameters["properties"]["content"]["description"]
        )

        # Invalid action fails cleanly
        rc, msg = kb_tool.execute(action="bogus")
        self.assertEqual(rc, 1)
        self.assertIn("Unsupported action", msg)

        # Symlink escape blocked via KnowledgeStore.read_note
        secret_file = self.tmp / "host_secret.md"
        secret_file.write_text("# Secret\nhost secret", encoding="utf-8")
        kb_dir = self.ws / ".microharness" / "knowledge"
        kb_dir.mkdir(parents=True, exist_ok=True)
        (kb_dir / "evil.md").symlink_to(secret_file)
        assert provider.store is not None
        with self.assertRaises(PermissionError):
            provider.store.read_note("evil", env=env)

        # ReadOnlyEnvironment returns empty summary when store has no notes
        ro_empty = KnowledgeToolProvider(config=KnowledgeConfig(), global_dir=self.global_dir)
        ro_empty.startup(ReadOnlyEnvironment(env))
        self.assertEqual(ro_empty.prompt_summary(), "")

        # Save a valid note so search can find it
        rc, msg = kb_tool.execute(
            action="save",
            topic="good-note",
            title="Good",
            summary="Good summary",
            content="Good body",
            paths=["src/mod.py"],
        )
        self.assertEqual(rc, 0, msg=msg)

        # ReadOnlyEnvironment exposes existing notes in index, blocks save/delete, and PERMITS search
        ro_provider = KnowledgeToolProvider(
            config=KnowledgeConfig(),
            global_dir=self.global_dir,
        )
        ro_provider.startup(ReadOnlyEnvironment(env))
        ro_tool = ro_provider.get_tools()[0]
        ro_summary = ro_provider.prompt_summary()
        self.assertIn("no save churn", ro_summary)
        self.assertIn("non-greppable", ro_summary)
        self.assertIn("good-note", ro_provider.prompt_summary())
        rc, msg = ro_tool.execute(
            action="save", topic="ro-note", title="RO", summary="RO", content="body"
        )
        self.assertEqual(rc, 1)
        self.assertIn("read-only", msg.lower())
        rc, msg = ro_tool.execute(action="delete", topic="ro-note", reason="test")
        self.assertEqual(rc, 1)
        self.assertIn("read-only", msg.lower())
        rc, search_out = ro_tool.execute(action="search", query="Good")
        self.assertEqual(rc, 0, msg=search_out)
        self.assertIn("good-note", search_out)
        self.assertIn(".microharness/knowledge/good-note.md", search_out)

        # Ask mode prompts on save/delete, does NOT prompt on search
        prompts: list[tuple[str, str]] = []

        def _deny(action: str, detail: str) -> bool:
            prompts.append((action, detail))
            return False

        ask_provider = KnowledgeToolProvider(
            config=KnowledgeConfig(),
            global_dir=self.global_dir,
        )
        ask_provider.startup(GuardedEnvironment(env, mode="ask", confirm_handler=_deny))
        ask_tool = ask_provider.get_tools()[0]
        rc, _ = ask_tool.execute(action="search", query="Good")
        self.assertEqual(rc, 0)
        self.assertEqual(prompts, [])
        rc, msg = ask_tool.execute(
            action="save", topic="ask-note", title="Ask", summary="Ask", content="body"
        )
        self.assertEqual(rc, 1)
        self.assertEqual(prompts[0][0], "knowledge_save")
        self.assertFalse((kb_dir / "ask-note.md").exists())

        # Sandbox/Docker blocks writes by default and always blocks global writes
        sb_provider = KnowledgeToolProvider(
            config=KnowledgeConfig(allow_writes_in_sandbox=False),
            global_dir=self.global_dir,
            sandboxed=True,
        )
        sb_provider.startup(env)
        sb_tool = sb_provider.get_tools()[0]
        rc, msg = sb_tool.execute(
            action="save", topic="sb-note", title="SB", summary="SB", content="body"
        )
        self.assertEqual(rc, 1)
        self.assertIn("sandbox/docker", msg.lower())

        sb_allow_provider = KnowledgeToolProvider(
            config=KnowledgeConfig(allow_writes_in_sandbox=True),
            global_dir=self.global_dir,
            sandboxed=True,
        )
        sb_allow_provider.startup(env)
        sb_allow_tool = sb_allow_provider.get_tools()[0]
        rc, _ = sb_allow_tool.execute(
            action="save", topic="sb-ok", title="OK", summary="OK", content="body", scope="project"
        )
        self.assertEqual(rc, 0)
        rc, msg = sb_allow_tool.execute(
            action="save", topic="sb-global", title="G", summary="G", content="body", scope="global"
        )
        self.assertEqual(rc, 1)
        self.assertIn("global", msg.lower())

    def test_isolated_preset_opt_out_and_cli_flags(self):
        discovered = discover_plugins(workspace=self.ws, global_dir=self.global_dir)
        self.assertIn("knowledge", discovered)
        self.assertEqual(discovered["knowledge"].scope, "bundled")

        empty_layers = ConfigLayers(global_config={}, project_config={}, merged={})
        # Lazy activation: inactive unless enable_knowledge or knowledge key present
        self.assertFalse(
            should_activate_plugin(
                discovered["knowledge"].manifest,
                empty_layers,
                {},
            )
        )
        self.assertTrue(
            should_activate_plugin(
                discovered["knowledge"].manifest,
                empty_layers,
                {"enable_knowledge": True},
            )
        )

        # CLI flags registered
        parser = argparse.ArgumentParser()
        plugin_group = parser.add_argument_group("plugin")
        register_plugin_cli_options(parser, {"plugin": plugin_group}, discovered)
        parsed_on = parser.parse_args(["--knowledge"])
        parsed_off = parser.parse_args(["--no-knowledge"])
        self.assertIs(parsed_on.enable_knowledge, True)
        self.assertIs(parsed_off.enable_knowledge, False)

        # Isolated preset ignores global enable_knowledge and never attaches global dir
        isolated = AgentPreset(
            id="iso",
            name="iso",
            description="iso",
            path=self.tmp / "iso",
            scope="path",
            isolated=True,
        )
        iso_ctx = _make_ctx(
            self.tmp,
            global_cfg={"enable_knowledge": True},
            preset=isolated,
        )
        self.assertEqual(create_knowledge_plugin(iso_ctx).tool_providers, ())

        iso_explicit = _make_ctx(
            self.tmp,
            preset_cfg={"enable_knowledge": True},
            preset=isolated,
        )
        contrib = create_knowledge_plugin(iso_explicit)
        self.assertEqual(len(contrib.tool_providers), 1)
        self.assertTrue(contrib.tool_providers[0].isolated_preset)
        self.assertFalse(contrib.tool_providers[0].allow_global)

        # Non-isolated preset with inherit_global=False must also block global knowledge
        no_global_preset = AgentPreset(
            id="no-global",
            name="no-global",
            description="no-global",
            path=self.tmp / "no-global",
            scope="path",
            isolated=False,
            inherit_global=False,
        )
        ng_ctx = _make_ctx(
            self.tmp,
            preset_cfg={"enable_knowledge": True},
            preset=no_global_preset,
        )
        ng_contrib = create_knowledge_plugin(ng_ctx)
        self.assertEqual(len(ng_contrib.tool_providers), 1)
        self.assertFalse(ng_contrib.tool_providers[0].allow_global)
        ng_prov = ng_contrib.tool_providers[0]
        global_kb = self.tmp / "global" / "knowledge"
        global_kb.mkdir(parents=True, exist_ok=True)
        (global_kb / "host-global.md").write_text("# Host Global\nsecret\n", encoding="utf-8")
        env = Environment(workspace_dir=self.ws, logs_dir=self.runs_dir / "logs")
        ng_prov.startup(env)
        self.assertNotIn("host-global", ng_prov.prompt_summary())
        self.assertFalse(ng_prov.global_writes_allowed)
        self.assertNotIn(global_kb.resolve(), env.allowed_read_dirs)

    def test_harness_inactive_by_default_and_3_session_flow(self):
        class _RecordingMock(MockModel):
            def __init__(self, responses):
                super().__init__(responses)
                self.seen_tools: list[list[dict]] = []
                self.seen_messages: list[list] = []

            def generate(self, messages, tools):
                self.seen_messages.append(list(messages))
                self.seen_tools.append(list(tools))
                return super().generate(messages, tools)

        # Default Harness does not load knowledge tools
        default_model = _RecordingMock([("done", [])])
        h_default = Harness(
            model=default_model,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            verbose=False,
        )
        h_default.run(Task(id="default_check", instruction="Say done", max_steps=2))
        default_schema_names = {t["function"]["name"] for t in default_model.seen_tools[0]}
        for name in KNOWLEDGE_TOOL_NAMES:
            self.assertNotIn(name, default_schema_names)

        # Session 1: enabled via plugin_options -> saves durable note + discovers /knowledge command
        m1 = _RecordingMock(
            [
                (
                    "Saving discovered quirk",
                    [
                        ToolCall(
                            id="c1",
                            name="knowledge",
                            arguments={
                                "action": "save",
                                "topic": "mod-quirk",
                                "title": "Module quirk",
                                "summary": "VAL must stay positive in src/mod.py",
                                "content": "Verify `src/mod.py` keeps `VAL > 0`.",
                                "paths": ["src/mod.py"],
                                "tags": ["invariant"],
                            },
                        )
                    ],
                ),
                ("Saved.", []),
            ]
        )
        h1 = Harness(
            model=m1,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            plugin_options={"enable_knowledge": True},
            verbose=False,
        )
        cmds = h1._discover_commands(self.ws)
        self.assertIn("knowledge", cmds)
        res1 = h1.run(Task(id="s1", instruction="Discover quirk", max_steps=4))
        self.assertEqual(res1.finish_reason, "completed")
        self.assertTrue((self.ws / ".microharness" / "knowledge" / "mod-quirk.md").is_file())
        s1_schemas = {t["function"]["name"] for t in m1.seen_tools[0]}
        self.assertIn("knowledge", s1_schemas)
        self.assertNotIn("knowledge_read", s1_schemas)
        self.assertNotIn("knowledge_save", s1_schemas)

        # Session 2: fresh Harness receives 1-line index with readable path and reads via read_file
        m2 = _RecordingMock(
            [
                (
                    "Reading note",
                    [
                        ToolCall(
                            id="r1",
                            name="read_file",
                            arguments={"path": ".microharness/knowledge/mod-quirk.md"},
                        )
                    ],
                ),
                ("Done.", []),
            ]
        )
        h2 = Harness(
            model=m2,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            plugin_options={"enable_knowledge": True},
            verbose=False,
        )
        res2 = h2.run(Task(id="s2", instruction="Check module", max_steps=4))
        self.assertEqual(res2.finish_reason, "completed")
        sys_prompt_s2 = m2.seen_messages[0][0].content
        self.assertIn("mod-quirk: VAL must stay positive in src/mod.py", sys_prompt_s2)
        self.assertIn("read `.microharness/knowledge/mod-quirk.md`", sys_prompt_s2)
        self.assertNotIn("(needs-recheck)", sys_prompt_s2)
        self.assertIn("VAL > 0", m2.seen_messages[1][-1].content)

        # Session 3a: git edit to anchored file -> (needs-recheck) in index
        (self.ws / "src" / "mod.py").write_text("VAL = 2\n", encoding="utf-8")
        _git(self.ws, "add", "src/mod.py")
        _git(self.ws, "commit", "-m", "drift edit")

        m3 = _RecordingMock([("Checked.", [])])
        h3 = Harness(
            model=m3,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            plugin_options={"enable_knowledge": True},
            verbose=False,
        )
        h3.run(Task(id="s3a", instruction="After drift", max_steps=2))
        self.assertIn("mod-quirk (needs-recheck)", m3.seen_messages[0][0].content)

        # Session 3b: deleting anchored file auto-archives to _archive/ and removes from index
        os.unlink(self.ws / "src" / "mod.py")
        _git(self.ws, "add", "-A")
        _git(self.ws, "commit", "-m", "remove mod.py")

        m4 = _RecordingMock([("Checked.", [])])
        h4 = Harness(
            model=m4,
            workspace_dir=self.ws,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            plugin_options={"enable_knowledge": True},
            verbose=False,
        )
        h4.run(Task(id="s3b", instruction="After deletion", max_steps=2))
        self.assertNotIn("mod-quirk", m4.seen_messages[0][0].content)
        self.assertTrue(
            (self.ws / ".microharness" / "knowledge" / "_archive" / "mod-quirk.md").is_file()
        )


if __name__ == "__main__":
    unittest.main()
