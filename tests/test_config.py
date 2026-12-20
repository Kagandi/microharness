import json
import tempfile
import unittest
from pathlib import Path

from core.config import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_TRIGGER_RATIO,
    PROJECT_TRUST_NOTICE,
    ConfigLayers,
    HarnessConfig,
    get_default_global_dir,
    load_global_config,
    load_project_config,
    normalize_cache_ttl,
    normalize_permission_mode,
    normalize_reasoning_effort,
    read_jsonc,
    resolve_project_tool_trust,
    strip_json_comments,
)


class TestJsonc(unittest.TestCase):
    def test_strips_line_comments_outside_strings(self):
        """Invariant: # and // comments are removed but string contents are preserved verbatim."""
        raw = '{\n  // a comment\n  "url": "https://x.dev/#frag", # trailing\n  "n": 1\n}'
        cleaned = strip_json_comments(raw)
        self.assertEqual(json.loads(cleaned), {"url": "https://x.dev/#frag", "n": 1})
        self.assertNotIn("a comment", cleaned)

    def test_preserves_escaped_quotes_and_backslashes(self):
        """Invariant: escaped quotes and backslashes inside strings do not end the string early."""
        raw = r'{"a": "he said \"hi\" // not a comment", "b": "C:\\path\\to"}'
        self.assertEqual(
            json.loads(strip_json_comments(raw)),
            {"a": 'he said "hi" // not a comment', "b": r"C:\path\to"},
        )

    def test_unterminated_string_is_left_alone(self):
        """Invariant: malformed input is not silently truncated into valid JSON."""
        self.assertEqual(strip_json_comments('{"a": "unterminated'), '{"a": "unterminated')

    def test_read_jsonc_missing_path_returns_empty(self):
        """Invariant: a missing file yields {} rather than raising."""
        self.assertEqual(read_jsonc(Path("/nonexistent/nope.json")), {})
        self.assertEqual(read_jsonc(None), {})

    def test_read_jsonc_non_object_payload_returns_empty(self):
        """Invariant: a JSON array at the root is rejected, not returned as config."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(read_jsonc(path), {})

    def test_read_jsonc_invalid_json_returns_empty(self):
        """Invariant: malformed JSON degrades to {} so a bad config cannot crash startup."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(read_jsonc(path), {})


class TestConfigLayers(unittest.TestCase):
    def test_project_keys_shadow_global_keys(self):
        """Invariant: merged config lets the project layer win over the global one."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_dir = root / "global"
            workspace = root / "ws"
            (global_dir).mkdir()
            (workspace / ".microharness").mkdir(parents=True)
            (global_dir / "config.json").write_text(
                json.dumps({"sandbox": True, "max_context_tokens": 100}), encoding="utf-8"
            )
            (workspace / ".microharness" / "config.json").write_text(
                json.dumps({"max_context_tokens": 200}), encoding="utf-8"
            )

            layers = ConfigLayers.load(global_dir, workspace)
            self.assertEqual(layers.global_config["sandbox"], True)
            self.assertEqual(layers.merged["max_context_tokens"], 200)
            self.assertEqual(layers.merged["sandbox"], True)

    def test_load_helpers_return_empty_for_absent_files(self):
        """Invariant: absent config files produce {} from both loaders."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(load_global_config(root), {})
            self.assertEqual(load_project_config(root), {})

    def test_load_global_config_reads_json_with_comments(self):
        """Invariant: the global config file supports # comments like the provider registry."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(
                '{\n  // tuned for laptops\n  "max_tool_tokens": 500\n}', encoding="utf-8"
            )
            self.assertEqual(load_global_config(path), {"max_tool_tokens": 500})


class TestHarnessConfigCascade(unittest.TestCase):
    def setUp(self):
        self.global_dir = Path(tempfile.mkdtemp())
        self.workspace = Path(tempfile.mkdtemp())

    def _resolve(self, explicit: HarnessConfig, global_cfg=None, project_cfg=None):
        (self.global_dir / "config.json").write_text(json.dumps(global_cfg or {}), encoding="utf-8")
        (self.workspace / ".microharness").mkdir(parents=True, exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(project_cfg or {}), encoding="utf-8"
        )
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        return explicit.resolve(layers)

    def test_defaults_when_nothing_is_configured(self):
        """Invariant: an unconfigured harness resolves to the documented defaults."""
        cfg = self._resolve(HarnessConfig())
        self.assertEqual(cfg.sandbox, False)
        self.assertEqual(cfg.docker, False)
        self.assertEqual(cfg.docker_image, "python:3.11")
        self.assertIsNone(cfg.docker_network)
        self.assertEqual(cfg.auto_discover_tools, True)
        self.assertEqual(cfg.allow_network_tools, True)
        self.assertEqual(cfg.disable_default_tools, False)
        self.assertEqual(cfg.runs_dir, None)
        self.assertEqual(cfg.max_tool_tokens, 8000)
        self.assertEqual(cfg.max_context_tokens, 262144)
        self.assertEqual(cfg.trigger_ratio, 0.80)
        self.assertEqual(cfg.cache_ttl, "5m")
        self.assertEqual(cfg.reasoning_effort, None)
        self.assertEqual(cfg.max_step_retries, 3)
        self.assertEqual(cfg.step_retry_delay, 5.0)
        self.assertEqual(cfg.bash_timeout, 300.0)
        self.assertIsNone(cfg.subagent_max_steps)
        self.assertEqual(cfg.hooks, ())
        self.assertEqual(cfg.disabled_hooks, ())
        self.assertEqual(cfg.include_default_hooks, True)
        self.assertEqual(cfg.include_tool_docs, True)
        self.assertEqual(cfg.include_inspection_tools, False)
        self.assertEqual(cfg.permission_mode, "auto")
        self.assertEqual(cfg.checkpoints, True)
        self.assertIsNone(cfg.docker_memory)
        self.assertIsNone(cfg.docker_cpus)
        self.assertIsNone(cfg.docker_pids_limit)
        self.assertEqual(cfg.stream, True)

    def test_stream_setting_cascade_and_bool_coercion(self):
        """Invariant: stream resolves via explicit > project > global > defaults.json."""
        self.assertEqual(
            self._resolve(HarnessConfig(), global_cfg={"stream": False}).stream,
            False,
        )
        self.assertEqual(
            self._resolve(
                HarnessConfig(),
                global_cfg={"stream": "false"},
                project_cfg={"stream": "true"},
            ).stream,
            True,
        )
        self.assertEqual(
            self._resolve(
                HarnessConfig(stream=False),
                project_cfg={"stream": True},
            ).stream,
            False,
        )

    def test_explicit_beats_config_file(self):
        """Invariant: explicit arguments win over both config layers."""
        cfg = self._resolve(
            HarnessConfig(max_context_tokens=999),
            global_cfg={"max_context_tokens": 111},
            project_cfg={"max_context_tokens": 222},
        )
        self.assertEqual(cfg.max_context_tokens, 999)

    def test_project_beats_global(self):
        """Invariant: project config shadows the global default."""
        cfg = self._resolve(
            HarnessConfig(),
            global_cfg={"max_context_tokens": 111},
            project_cfg={"max_context_tokens": 222},
        )
        self.assertEqual(cfg.max_context_tokens, 222)

    def test_falsy_runs_dir_falls_back_to_default(self):
        """Invariant: an empty explicit value means 'unspecified' and yields the built-in default.

        An explicit value always outranks the config file, so an empty string drops
        straight to the default rather than being replaced by a configured path.
        """
        cfg = self._resolve(HarnessConfig(runs_dir=""), global_cfg={"runs_dir": "/from/config"})
        self.assertIsNone(cfg.runs_dir)

    def test_falsy_docker_image_falls_back_to_default(self):
        """Invariant: an empty docker_image cannot disable the default image."""
        cfg = self._resolve(HarnessConfig(docker_image=""))
        self.assertEqual(cfg.docker_image, "python:3.11")

    def test_falsy_explicit_false_is_honoured(self):
        """Invariant: an explicit False disables a feature that defaults to on."""
        cfg = self._resolve(HarnessConfig(auto_discover_tools=False))
        self.assertEqual(cfg.auto_discover_tools, False)

    def test_numeric_strings_are_cast(self):
        """Invariant: string config values are cast to the declared type."""
        cfg = self._resolve(
            HarnessConfig(), global_cfg={"max_step_retries": "7", "trigger_ratio": "0.5"}
        )
        self.assertEqual(cfg.max_step_retries, 7)
        self.assertEqual(cfg.trigger_ratio, 0.5)

    def test_cache_ttl_is_normalized_during_resolution(self):
        """Invariant: '300' from a config file resolves to the canonical '5m'."""
        cfg = self._resolve(HarnessConfig(), global_cfg={"cache_ttl": "300"})
        self.assertEqual(cfg.cache_ttl, "5m")

    def test_invalid_cache_ttl_raises_value_error(self):
        """Invariant: an unsupported TTL is rejected loudly rather than silently ignored."""
        with self.assertRaises(ValueError) as ctx:
            self._resolve(HarnessConfig(cache_ttl="17m"))
        self.assertIn("Unsupported cache TTL", str(ctx.exception))

    def test_legacy_tool_chars_ignored_uses_default_and_warns(self):
        """Invariant: max_tool_chars is ignored; defaults apply and a removal warning is emitted."""
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            cfg = self._resolve(HarnessConfig(), global_cfg={"max_tool_chars": 4000})
        self.assertEqual(cfg.max_tool_tokens, 8000)
        self.assertEqual(cfg.max_context_tokens, 262144)
        self.assertNotEqual(cfg.max_tool_tokens, 1000)
        warning = buf.getvalue()
        self.assertIn("max_tool_chars", warning)
        self.assertIn("max_tool_tokens", warning)

    def test_legacy_context_chars_ignored_uses_default_and_warns(self):
        """Invariant: max_context_chars is ignored; defaults apply and a removal warning is emitted."""
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            cfg = self._resolve(HarnessConfig(), global_cfg={"max_context_chars": 40000})
        self.assertEqual(cfg.max_tool_tokens, 8000)
        self.assertEqual(cfg.max_context_tokens, 262144)
        self.assertNotEqual(cfg.max_context_tokens, 10000)
        warning = buf.getvalue()
        self.assertIn("max_context_chars", warning)
        self.assertIn("max_context_tokens", warning)

    def test_legacy_chars_do_not_override_token_settings(self):
        """Invariant: legacy chars never win over explicit token settings and warn once."""
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            cfg = self._resolve(
                HarnessConfig(),
                global_cfg={
                    "max_tool_chars": 4000,
                    "max_context_chars": 40000,
                    "max_tool_tokens": 1234,
                    "max_context_tokens": 5678,
                },
            )
        self.assertEqual(cfg.max_tool_tokens, 1234)
        self.assertEqual(cfg.max_context_tokens, 5678)
        warning = buf.getvalue()
        self.assertIn("max_tool_chars", warning)
        self.assertIn("max_context_chars", warning)
        self.assertEqual(warning.strip().count("\n"), 0)

    def test_no_warning_without_legacy_chars(self):
        """Invariant: token-only configs resolve silently on stderr."""
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            cfg = self._resolve(HarnessConfig(), global_cfg={"max_tool_tokens": 1234})
        self.assertEqual(cfg.max_tool_tokens, 1234)
        self.assertEqual(buf.getvalue(), "")

    def test_get_default_global_dir_falls_back_to_legacy_mini_harness(self):
        """Invariant: falls back to ~/.mini-harness if ~/.microharness does not exist."""
        from unittest.mock import patch

        from core.config import get_default_global_dir

        with tempfile.TemporaryDirectory() as tmp_dir:
            fake_home = Path(tmp_dir)
            legacy = fake_home / ".mini-harness"
            legacy.mkdir()
            with patch("pathlib.Path.home", return_value=fake_home):
                self.assertEqual(get_default_global_dir(), legacy)

    def test_network_isolation_and_bash_timeout_cascade_and_validation(self):
        """Invariant: docker_network, allow_network_tools, and bash_timeout follow cascade precedence and validate bounds."""
        cfg_project = self._resolve(
            HarnessConfig(),
            global_cfg={
                "docker_network": "bridge",
                "allow_network_tools": True,
                "bash_timeout": 60,
            },
            project_cfg={
                "docker_network": "none",
                "allow_network_tools": False,
                "bash_timeout": 90,
            },
        )
        self.assertEqual(cfg_project.docker_network, "none")
        self.assertEqual(cfg_project.allow_network_tools, False)
        self.assertEqual(cfg_project.bash_timeout, 90.0)

        cfg_explicit = self._resolve(
            HarnessConfig(docker_network="host", allow_network_tools=True, bash_timeout=45.0),
            project_cfg={
                "docker_network": "none",
                "allow_network_tools": False,
                "bash_timeout": 90,
            },
        )
        self.assertEqual(cfg_explicit.docker_network, "host")
        self.assertEqual(cfg_explicit.allow_network_tools, True)
        self.assertEqual(cfg_explicit.bash_timeout, 45.0)

        cfg_empty_network = self._resolve(HarnessConfig(docker_network=""))
        self.assertIsNone(cfg_empty_network.docker_network)

        cfg_ws_and_null = self._resolve(
            HarnessConfig(),
            project_cfg={
                "docker_network": "   ",
                "allow_network_tools": None,
            },
        )
        self.assertIsNone(cfg_ws_and_null.docker_network)
        self.assertTrue(cfg_ws_and_null.allow_network_tools)

        cfg_str_false = self._resolve(
            HarnessConfig(),
            project_cfg={"allow_network_tools": "false"},
        )
        self.assertFalse(cfg_str_false.allow_network_tools)

        for bad_timeout in (0, -1.5):
            with self.subTest(bad_timeout=bad_timeout):
                with self.assertRaises(ValueError) as ctx:
                    self._resolve(HarnessConfig(bash_timeout=bad_timeout))
                self.assertIn("bash_timeout", str(ctx.exception))

    def test_subagent_max_steps_cascade_and_validation(self):
        """Invariant: subagent_max_steps follows cascade precedence and rejects non-positive/non-int values."""
        cfg_project = self._resolve(
            HarnessConfig(),
            global_cfg={"subagent_max_steps": 20},
            project_cfg={"subagent_max_steps": "12"},
        )
        self.assertEqual(cfg_project.subagent_max_steps, 12)

        cfg_explicit = self._resolve(
            HarnessConfig(subagent_max_steps=8),
            project_cfg={"subagent_max_steps": 12},
        )
        self.assertEqual(cfg_explicit.subagent_max_steps, 8)

        for bad_steps in (0, -3, True, False, 2.5, "abc"):
            with self.subTest(bad_steps=bad_steps):
                with self.assertRaises(ValueError) as ctx:
                    self._resolve(HarnessConfig(subagent_max_steps=bad_steps))  # type: ignore[arg-type]
                self.assertIn("subagent_max_steps", str(ctx.exception))

    def test_hooks_cascade_and_validation(self):
        """Invariant: hooks, disabled_hooks, and include_default_hooks resolve and validate cleanly."""
        cfg_project = self._resolve(
            HarnessConfig(),
            global_cfg={
                "hooks": {
                    "post_tool": [
                        {"name": "ruff", "matcher": "write_file", "command": "ruff check {path}"}
                    ]
                },
                "disabled_hooks": ["hook_a"],
            },
            project_cfg={
                "include_default_hooks": "false",
                "hooks": [{"name": "ty", "event": "post_tool", "command": "ty check"}],
                "disabled_hooks": ["hook_b", "hook_a"],
            },
        )
        self.assertEqual(cfg_project.include_default_hooks, False)
        self.assertEqual(cfg_project.disabled_hooks, ("hook_a", "hook_b"))
        self.assertEqual(len(cfg_project.hooks), 2)
        self.assertEqual(cfg_project.hooks[0]["_scope"], "global")
        self.assertEqual(cfg_project.hooks[0]["event"], "post_tool")
        self.assertEqual(cfg_project.hooks[1]["_scope"], "project")

        cfg_explicit = self._resolve(
            HarnessConfig(include_default_hooks=True, disabled_hooks=["hook_c"]),
            project_cfg={"include_default_hooks": False},
        )
        self.assertEqual(cfg_explicit.include_default_hooks, True)
        self.assertEqual(cfg_explicit.disabled_hooks, ("hook_c",))

        with self.assertRaises(ValueError):
            self._resolve(HarnessConfig(), project_cfg={"hooks": {"bad_event": []}})
        with self.assertRaises(ValueError):
            self._resolve(HarnessConfig(), project_cfg={"disabled_hooks": [123]})

    def test_include_tool_docs_cascade(self):
        """Invariant: include_tool_docs respects explicit > project > global > default(True)."""
        cfg_project = self._resolve(
            HarnessConfig(),
            global_cfg={"include_tool_docs": True},
            project_cfg={"include_tool_docs": "false"},
        )
        self.assertEqual(cfg_project.include_tool_docs, False)

        cfg_explicit = self._resolve(
            HarnessConfig(include_tool_docs=True),
            project_cfg={"include_tool_docs": False},
        )
        self.assertEqual(cfg_explicit.include_tool_docs, True)

    def test_include_inspection_tools_cascade(self):
        """Invariant: include_inspection_tools defaults to False and respects explicit > project > global."""
        cfg_project = self._resolve(
            HarnessConfig(),
            global_cfg={"include_inspection_tools": False},
            project_cfg={"include_inspection_tools": "true"},
        )
        self.assertEqual(cfg_project.include_inspection_tools, True)

        cfg_explicit = self._resolve(
            HarnessConfig(include_inspection_tools=False),
            project_cfg={"include_inspection_tools": True},
        )
        self.assertEqual(cfg_explicit.include_inspection_tools, False)


class TestProjectToolTrust(unittest.TestCase):
    def _layers(self, global_cfg=None, project_cfg=None):
        return ConfigLayers.of(global_cfg or {}, project_cfg or {})

    def test_explicit_true_grants_trust(self):
        """Invariant: the CLI flag grants trust outright."""
        trusted, ignored = resolve_project_tool_trust(True, self._layers())
        self.assertEqual((trusted, ignored), (True, False))

    def test_explicit_false_overrides_global_grant(self):
        """Invariant: --trust-project-tools=false wins over a global grant."""
        layers = self._layers(global_cfg={"trust_project_tools": True})
        trusted, ignored = resolve_project_tool_trust(False, layers)
        self.assertEqual((trusted, ignored), (False, False))

    def test_global_config_grants_trust(self):
        """Invariant: the user's own global config may grant trust."""
        layers = self._layers(global_cfg={"trust_project_tools": True})
        self.assertEqual(resolve_project_tool_trust(None, layers), (True, False))

    def test_project_config_cannot_self_grant_trust(self):
        """Invariant: a repo cannot trust its own plugins; the claim is reported as ignored."""
        layers = self._layers(project_cfg={"trust_project_tools": True})
        self.assertEqual(resolve_project_tool_trust(None, layers), (False, True))

    def test_notice_names_the_trusted_sources(self):
        """Invariant: the warning tells the user where trust may legitimately come from."""
        self.assertIn("--trust-project-tools", PROJECT_TRUST_NOTICE)
        self.assertIn("~/.microharness/config.json", PROJECT_TRUST_NOTICE)


class TestNormalizers(unittest.TestCase):
    def test_cache_ttl_aliases(self):
        """Invariant: documented TTL spellings collapse to the two canonical values."""
        for raw, expected in [
            ("5m", "5m"),
            ("5min", "5m"),
            ("300", "5m"),
            ("300s", "5m"),
            ("1h", "1h"),
            ("1hour", "1h"),
            ("60m", "1h"),
            ("3600", "1h"),
            (" 1H ", "1h"),
        ]:
            self.assertEqual(normalize_cache_ttl(raw), expected, raw)

    def test_cache_ttl_disabled_values(self):
        """Invariant: every 'off' spelling disables caching."""
        for raw in ("off", "none", "disable", "disabled", "false", "0", "", None):
            self.assertIsNone(normalize_cache_ttl(raw))

    def test_cache_ttl_rejects_unknown(self):
        """Invariant: a typo raises instead of defaulting to a cache the user did not ask for."""
        with self.assertRaises(ValueError):
            normalize_cache_ttl("17m")

    def test_reasoning_levels_and_budgets(self):
        """Invariant: named levels and numeric token budgets pass through lowercased."""
        self.assertEqual(normalize_reasoning_effort("LOW"), "low")
        self.assertEqual(normalize_reasoning_effort("Medium"), "medium")
        self.assertEqual(normalize_reasoning_effort("high"), "high")
        self.assertEqual(normalize_reasoning_effort("xhigh"), "xhigh")
        self.assertEqual(normalize_reasoning_effort("max"), "max")
        self.assertEqual(normalize_reasoning_effort("2048"), "2048")

    def test_reasoning_disabled_values(self):
        """Invariant: 'off' spellings disable reasoning effort."""
        for raw in ("off", "none", "disable", "false", "0", "", None):
            self.assertIsNone(normalize_reasoning_effort(raw))

    def test_reasoning_rejects_unknown(self):
        """Invariant: an unsupported effort raises instead of silently disabling reasoning."""
        with self.assertRaises(ValueError):
            normalize_reasoning_effort("extreme")

    def test_permission_mode_normalization_and_validation(self):
        """Invariant: permission_mode normalizes aliases and rejects invalid modes loudly."""
        self.assertEqual(normalize_permission_mode(None), "auto")
        self.assertEqual(normalize_permission_mode(""), "auto")
        self.assertEqual(normalize_permission_mode("AUTO"), "auto")
        self.assertEqual(normalize_permission_mode("Ask"), "ask")
        self.assertEqual(normalize_permission_mode("read-only"), "read-only")
        self.assertEqual(normalize_permission_mode("readonly"), "read-only")
        self.assertEqual(normalize_permission_mode("read_only"), "read-only")
        self.assertEqual(normalize_permission_mode("ro"), "read-only")
        with self.assertRaises(ValueError):
            normalize_permission_mode("yolo")


class TestGuardrailAndDockerResourceConfig(unittest.TestCase):
    def setUp(self):
        self.global_dir = Path(tempfile.mkdtemp())
        self.workspace = Path(tempfile.mkdtemp())

    def _resolve(self, explicit: HarnessConfig, global_cfg=None, project_cfg=None):
        (self.global_dir / "config.json").write_text(json.dumps(global_cfg or {}), encoding="utf-8")
        (self.workspace / ".microharness").mkdir(parents=True, exist_ok=True)
        (self.workspace / ".microharness" / "config.json").write_text(
            json.dumps(project_cfg or {}), encoding="utf-8"
        )
        layers = ConfigLayers.load(self.global_dir, self.workspace)
        return explicit.resolve(layers)

    def test_permission_checkpoints_and_docker_limits_cascade(self):
        """Invariant: permission_mode, checkpoints, and Docker resource limits follow explicit > project > global."""
        cfg = self._resolve(
            HarnessConfig(docker_cpus=1.5),
            global_cfg={
                "permission_mode": "ask",
                "checkpoints": True,
                "docker_memory": "1g",
                "docker_cpus": 4.0,
                "docker_pids_limit": 128,
            },
            project_cfg={
                "permission_mode": "read_only",
                "checkpoints": False,
                "docker_memory": " 2g ",
                "docker_pids_limit": "256",
            },
        )
        self.assertEqual(cfg.permission_mode, "read-only")
        self.assertEqual(cfg.checkpoints, False)
        self.assertEqual(cfg.docker_memory, "2g")
        self.assertEqual(cfg.docker_cpus, 1.5)
        self.assertEqual(cfg.docker_pids_limit, 256)

    def test_invalid_docker_resource_limits_raise_value_error(self):
        """Invariant: non-positive or boolean Docker CPU/PID limits are rejected."""
        for bad_cpus in (0, -1.0, True, "nan", "inf", "abc"):
            with self.assertRaises(ValueError):
                self._resolve(HarnessConfig(), project_cfg={"docker_cpus": bad_cpus})

        for bad_pids in (0, -10, True, 1.5, "abc"):
            with self.assertRaises(ValueError):
                self._resolve(HarnessConfig(), project_cfg={"docker_pids_limit": bad_pids})

        with self.assertRaises(ValueError):
            self._resolve(HarnessConfig(permission_mode="unsafe"))


class TestGlobalDir(unittest.TestCase):
    def test_returns_a_directory_ending_in_microharness_by_default(self):
        """Invariant: the resolved global dir is a Path (never cached at import time)."""
        resolved = get_default_global_dir()
        self.assertIsInstance(resolved, Path)
        self.assertEqual(resolved.parent, Path.home())
        self.assertEqual(resolved.name, ".microharness")


class TestDeclarativeDefaults(unittest.TestCase):
    def test_defaults_json_syncs_across_core_modules(self):
        """Invariant: core modules read their built-in defaults from core/defaults.json."""
        from core.checkpoints import DEFAULT_MAX_SNAPSHOT_BYTES, DEFAULT_MAX_SNAPSHOT_FILES
        from core.defaults import DEFAULTS_PATH, get_default, load_defaults
        from core.discovery import DEFAULT_GIT_IGNORE_TIMEOUT, DEFAULT_MAX_DISCOVERY_FILES
        from core.hooks import (
            DEFAULT_DOOM_LOOP_MAX_NUDGES,
            DEFAULT_DOOM_LOOP_THRESHOLD,
            DEFAULT_HOOK_COMMAND_TIMEOUT,
            DEFAULT_MAX_HOOK_OUTPUT_CHARS,
            DEFAULT_SYNTAX_DIAGNOSTICS_BUILTIN_VALIDATORS,
            DEFAULT_SYNTAX_DIAGNOSTICS_ENABLE_EXTERNAL,
            DEFAULT_SYNTAX_DIAGNOSTICS_EXTERNAL_CHECKERS,
        )
        from core.memory import Memory
        from core.model import HttpChatModel
        from core.session import DEFAULT_MAX_EMPTY_NUDGES, SEARCH_LIMIT
        from core.tools import (
            DEFAULT_GREP_BINARY_SNIFF_BYTES,
            DEFAULT_MAX_GREP_FILE_BYTES,
            DEFAULT_MAX_TOOL_TOKENS,
            DEFAULT_TOOL_SEARCH_KEEP_SCHEMAS_STATIC,
            DEFAULT_TOOL_SEARCH_MAX_RESULTS,
        )
        from core.tui_session import DEFAULT_STREAM, STREAM_REDRAW_INTERVAL

        raw = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
        loaded = load_defaults()
        self.assertEqual(loaded, raw)
        self.assertEqual(DEFAULT_MAX_CONTEXT_TOKENS, 262144)
        self.assertEqual(get_default("max_context_tokens"), 262144)
        self.assertEqual(DEFAULT_TRIGGER_RATIO, raw["trigger_ratio"])
        self.assertEqual(DEFAULT_MAX_TOOL_TOKENS, raw["max_tool_tokens"])
        self.assertEqual(DEFAULT_TOOL_SEARCH_MAX_RESULTS, raw["tool_search_max_results"])
        self.assertEqual(
            DEFAULT_TOOL_SEARCH_KEEP_SCHEMAS_STATIC,
            raw["tool_search_keep_schemas_static"],
        )
        self.assertTrue(DEFAULT_TOOL_SEARCH_KEEP_SCHEMAS_STATIC)
        self.assertTrue(
            HarnessConfig().resolve(ConfigLayers.of({}, {})).tool_search_keep_schemas_static
        )
        self.assertFalse(
            HarnessConfig()
            .resolve(ConfigLayers.of({"tool_search_keep_schemas_static": False}, {}))
            .tool_search_keep_schemas_static
        )
        self.assertTrue(
            HarnessConfig(tool_search_keep_schemas_static=True)
            .resolve(ConfigLayers.of({"tool_search_keep_schemas_static": False}, {}))
            .tool_search_keep_schemas_static
        )
        self.assertEqual(DEFAULT_MAX_SNAPSHOT_FILES, raw["max_snapshot_files"])
        self.assertEqual(DEFAULT_MAX_SNAPSHOT_BYTES, raw["max_snapshot_bytes"])
        self.assertEqual(DEFAULT_MAX_DISCOVERY_FILES, raw["max_discovery_files"])
        self.assertEqual(DEFAULT_GIT_IGNORE_TIMEOUT, raw["git_ignore_timeout"])
        self.assertEqual(DEFAULT_MAX_GREP_FILE_BYTES, raw["max_grep_file_bytes"])
        self.assertEqual(DEFAULT_GREP_BINARY_SNIFF_BYTES, raw["grep_binary_sniff_bytes"])
        self.assertEqual(DEFAULT_DOOM_LOOP_THRESHOLD, raw["doom_loop_threshold"])
        self.assertEqual(DEFAULT_DOOM_LOOP_MAX_NUDGES, raw["doom_loop_max_nudges"])
        self.assertEqual(DEFAULT_HOOK_COMMAND_TIMEOUT, raw["hook_command_timeout"])
        self.assertEqual(DEFAULT_MAX_HOOK_OUTPUT_CHARS, raw["max_hook_output_chars"])
        self.assertEqual(
            DEFAULT_SYNTAX_DIAGNOSTICS_BUILTIN_VALIDATORS,
            raw["syntax_diagnostics_builtin_validators"],
        )
        self.assertEqual(
            DEFAULT_SYNTAX_DIAGNOSTICS_EXTERNAL_CHECKERS,
            raw["syntax_diagnostics_external_checkers"],
        )
        self.assertEqual(
            DEFAULT_SYNTAX_DIAGNOSTICS_ENABLE_EXTERNAL,
            raw["syntax_diagnostics_enable_external"],
        )
        self.assertEqual(DEFAULT_MAX_EMPTY_NUDGES, raw["max_empty_nudges"])
        self.assertEqual(SEARCH_LIMIT, raw["session_search_limit"])
        self.assertEqual(DEFAULT_STREAM, raw["stream"])
        self.assertEqual(STREAM_REDRAW_INTERVAL, raw["stream_redraw_interval"])
        default_http = HttpChatModel(base_url="http://localhost:8000/v1", model="test")
        self.assertEqual(default_http.supports_streaming, raw["stream"])
        self.assertEqual(default_http.supports_stream_usage, raw["stream_include_usage"])
        from core.code_mode import (
            DEFAULT_CODE_MODE_BRIDGE,
            DEFAULT_CODE_MODE_MAX_TIMEOUT,
            DEFAULT_CODE_MODE_SANDBOX_FILESYSTEM,
            DEFAULT_CODE_MODE_SANDBOX_MODE,
            DEFAULT_CODE_MODE_SANDBOX_NETWORK,
            DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT,
            DEFAULT_CODE_MODE_TIMEOUT,
        )
        from core.plugins import DEFAULT_PLUGIN_INSTALL_TIMEOUT, DEFAULT_PLUGIN_RUNTIME_TIMEOUT
        from core.sandbox import (
            DEFAULT_SANDBOX_PROXY_TIMEOUT,
            DEFAULT_SANDBOX_SAFE_ENV_KEYS,
            DEFAULT_SANDBOX_TEARDOWN_TIMEOUT,
        )
        from plugins.mcp import (
            DEFAULT_MCP_AUTO_DIRECT_MAX_TOOLS,
            DEFAULT_MCP_CALL_TIMEOUT,
            DEFAULT_MCP_MAX_SEARCH_RESULTS,
            DEFAULT_MCP_SANDBOX_FILESYSTEM,
            DEFAULT_MCP_SANDBOX_INHERIT_HOST_ENV,
            DEFAULT_MCP_SANDBOX_MODE,
            DEFAULT_MCP_SANDBOX_NETWORK,
            DEFAULT_MCP_STARTUP_TIMEOUT,
            DEFAULT_MCP_TEARDOWN_TIMEOUT,
        )
        from plugins.mcp.config import MCP_DEFAULTS_PATH, load_mcp_defaults

        self.assertEqual(DEFAULT_CODE_MODE_TIMEOUT, raw["code_mode_timeout"])
        self.assertEqual(DEFAULT_CODE_MODE_MAX_TIMEOUT, raw["code_mode_max_timeout"])
        self.assertEqual(DEFAULT_CODE_MODE_TEARDOWN_TIMEOUT, raw["code_mode_teardown_timeout"])
        self.assertEqual(DEFAULT_CODE_MODE_BRIDGE, raw["code_mode_bridge"])
        self.assertEqual(DEFAULT_CODE_MODE_SANDBOX_MODE, raw["code_mode_sandbox_mode"])
        self.assertEqual(DEFAULT_CODE_MODE_SANDBOX_FILESYSTEM, raw["code_mode_sandbox_filesystem"])
        self.assertEqual(DEFAULT_CODE_MODE_SANDBOX_NETWORK, raw["code_mode_sandbox_network"])
        self.assertEqual(DEFAULT_SANDBOX_SAFE_ENV_KEYS, tuple(raw["sandbox_safe_env_keys"]))
        self.assertEqual(DEFAULT_SANDBOX_PROXY_TIMEOUT, raw["sandbox_proxy_timeout"])
        self.assertEqual(DEFAULT_SANDBOX_TEARDOWN_TIMEOUT, raw["sandbox_teardown_timeout"])
        self.assertEqual(DEFAULT_PLUGIN_INSTALL_TIMEOUT, raw["plugin_install_timeout"])
        self.assertEqual(DEFAULT_PLUGIN_RUNTIME_TIMEOUT, raw["plugin_runtime_timeout"])
        self.assertNotIn("mcp_startup_timeout", raw)
        self.assertNotIn("mcp_mode", raw)

        mcp_raw = json.loads(MCP_DEFAULTS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(load_mcp_defaults(), mcp_raw)
        self.assertEqual(DEFAULT_MCP_STARTUP_TIMEOUT, mcp_raw["mcp_startup_timeout"])
        self.assertEqual(DEFAULT_MCP_CALL_TIMEOUT, mcp_raw["mcp_call_timeout"])
        self.assertEqual(DEFAULT_MCP_TEARDOWN_TIMEOUT, mcp_raw["mcp_teardown_timeout"])
        self.assertEqual(DEFAULT_MCP_MAX_SEARCH_RESULTS, mcp_raw["mcp_max_search_results"])
        self.assertEqual(DEFAULT_MCP_AUTO_DIRECT_MAX_TOOLS, mcp_raw["mcp_auto_direct_max_tools"])
        self.assertEqual(DEFAULT_MCP_SANDBOX_MODE, mcp_raw["mcp_sandbox_mode"])
        self.assertEqual(DEFAULT_MCP_SANDBOX_FILESYSTEM, mcp_raw["mcp_sandbox_filesystem"])
        self.assertEqual(DEFAULT_MCP_SANDBOX_NETWORK, mcp_raw["mcp_sandbox_network"])
        self.assertEqual(
            DEFAULT_MCP_SANDBOX_INHERIT_HOST_ENV, mcp_raw["mcp_sandbox_inherit_host_env"]
        )
        mem = Memory(system_prompt="s", user_prompt="u")
        self.assertEqual(mem.max_context_tokens, 262144)
        self.assertEqual(mem.trigger_ratio, 0.80)

    def test_get_default_unknown_key_raises_key_error(self):
        """Negative case: unknown default keys fail loudly instead of returning None."""
        from core.defaults import get_default

        with self.assertRaises(KeyError):
            get_default("nonexistent_setting_key")

    def test_plugin_config_layering_and_mcp_plugin_config_resolution(self):
        from core.config import ConfigLayers, HarnessConfig
        from plugins.mcp.config import (
            normalize_mcp_auto_direct_max_tools,
            normalize_mcp_mode,
            resolve_mcp_server_configs,
        )

        # Generic plugin config layering and disabled_plugins merging in core/config.py
        plugin_layers = ConfigLayers.of(
            global_config={
                "plugins": {"alpha": {"timeout": 10, "flag": True}},
                "disabled_plugins": ["beta"],
            },
            project_config={
                "plugins": {"alpha": {"timeout": 20}, "gamma": {"mode": "fast"}},
                "disabled_plugins": ["gamma"],
            },
        )
        cfg_resolved = HarnessConfig(enable_code_mode=True).resolve(plugin_layers)
        self.assertTrue(cfg_resolved.enable_plugins)
        self.assertFalse(cfg_resolved.enable_entrypoint_plugins)
        self.assertTrue(cfg_resolved.enable_code_mode)
        self.assertEqual(cfg_resolved.plugins["alpha"], {"timeout": 20, "flag": True})
        self.assertEqual(cfg_resolved.plugins["gamma"], {"mode": "fast"})
        self.assertEqual(cfg_resolved.disabled_plugins, ("beta", "gamma"))

        # MCP plugin config resolution lives in plugins/mcp/config.py
        layers = ConfigLayers.of(
            global_config={
                "mcp_servers": {
                    "srv_a": {"command": "echo", "args": ["a"]},
                    "srv_b": {"command": "echo", "args": ["b"]},
                }
            },
            project_config={
                "mcp_servers": {
                    "srv_a": {"enabled": False},
                    "srv_c": {"command": "echo", "args": ["c"]},
                }
            },
        )
        resolved_servers = resolve_mcp_server_configs(layers)
        self.assertEqual(set(resolved_servers.keys()), {"srv_b", "srv_c"})
        self.assertEqual(resolved_servers["srv_b"]["scope"], "global")
        self.assertEqual(resolved_servers["srv_c"]["scope"], "project")

        self.assertEqual(normalize_mcp_mode("DIRECT"), "direct")
        self.assertEqual(normalize_mcp_mode("code_mode"), "code_mode")
        self.assertEqual(normalize_mcp_mode("AUTO"), "auto")
        with self.assertRaises(ValueError):
            normalize_mcp_mode("invalid_mode")

        self.assertEqual(normalize_mcp_auto_direct_max_tools(None), 6)
        self.assertEqual(normalize_mcp_auto_direct_max_tools(0), 0)
        self.assertEqual(normalize_mcp_auto_direct_max_tools("4"), 4)
        for bad in (True, -1, "abc", 1.5):
            with self.assertRaises(ValueError):
                normalize_mcp_auto_direct_max_tools(bad)

        # Cross-transport override cleanly drops previous transport fields
        cross_layers = ConfigLayers.of(
            global_config={
                "mcp_servers": {
                    "srv": {"command": "npx", "args": ["a"]},
                    "srv_cmd": {"url": "http://127.0.0.1:8000/sse", "transport": "sse"},
                }
            },
            project_config={
                "mcp_servers": {
                    "srv": {"url": "https://example.com/mcp"},
                    "srv_cmd": {"command": "python3", "args": ["srv.py"]},
                }
            },
        )
        cross_resolved = resolve_mcp_server_configs(cross_layers)
        self.assertEqual(cross_resolved["srv"]["url"], "https://example.com/mcp")
        self.assertNotIn("command", cross_resolved["srv"])
        self.assertNotIn("args", cross_resolved["srv"])
        self.assertEqual(cross_resolved["srv_cmd"]["command"], "python3")
        self.assertNotIn("url", cross_resolved["srv_cmd"])
        self.assertNotIn("transport", cross_resolved["srv_cmd"])

        # Standard Claude/Cursor camelCase 'mcpServers' alias and 'disabled' flag
        alias_layers = ConfigLayers.of(
            global_config={
                "mcpServers": {
                    "chrome-devtools": {
                        "command": "npx",
                        "args": ["-y", "chrome-devtools-mcp@latest"],
                    },
                    "off_srv": {"command": "echo", "disabled": True},
                }
            },
            project_config={
                "mcp_servers": {
                    "chrome-devtools": {"args": ["-y", "chrome-devtools-mcp@pinned"]},
                }
            },
        )
        alias_resolved = resolve_mcp_server_configs(alias_layers)
        self.assertEqual(set(alias_resolved.keys()), {"chrome-devtools"})
        self.assertEqual(
            alias_resolved["chrome-devtools"]["args"],
            ["-y", "chrome-devtools-mcp@pinned"],
        )
        self.assertEqual(alias_resolved["chrome-devtools"]["scope"], "project")

    def test_max_cost_usd_cascade_and_negative_validation(self):
        """Invariant: max_cost_usd resolves global < preset < project < explicit and rejects <= 0 or non-numeric values."""
        from core.config import ConfigLayers, HarnessConfig

        default_resolved = HarnessConfig().resolve(ConfigLayers.of({}, {}))
        self.assertIsNone(default_resolved.max_cost_usd)

        layered = ConfigLayers.of(
            global_config={"max_cost_usd": 2.5},
            preset_config={"max_cost_usd": 1.25},
            project_config={"max_cost_usd": "0.75"},
        )
        self.assertEqual(HarnessConfig().resolve(layered).max_cost_usd, 0.75)
        self.assertEqual(HarnessConfig(max_cost_usd=0.2).resolve(layered).max_cost_usd, 0.2)
        self.assertIsNone(
            HarnessConfig().resolve(ConfigLayers.of({}, {"max_cost_usd": ""})).max_cost_usd
        )

        for bad_val in (0, 0.0, -0.5, True, "free", float("nan"), float("inf")):
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError) as ctx:
                    HarnessConfig(max_cost_usd=bad_val).resolve(ConfigLayers.of({}, {}))
                self.assertIn("max_cost_usd", str(ctx.exception))


class TestDeclarativeSettingSpecs(unittest.TestCase):
    def test_scalar_specs_cover_all_non_composite_config_fields(self):
        """Invariant: declarative _SCALAR_SETTING_SPECS + explicit helpers cover every HarnessConfig/ResolvedConfig field."""
        import dataclasses

        from core.config import _SCALAR_SETTING_SPECS, ResolvedConfig
        from core.defaults import load_defaults

        harness_fields = [f.name for f in dataclasses.fields(HarnessConfig)]
        resolved_fields = [f.name for f in dataclasses.fields(ResolvedConfig)]
        self.assertEqual(harness_fields, resolved_fields)

        scalar_names = [spec.field_name for spec in _SCALAR_SETTING_SPECS]
        self.assertEqual(len(scalar_names), len(set(scalar_names)))

        composite_fields = {
            "hooks",
            "disabled_hooks",
            "permission_mode",
            "plugins",
            "disabled_plugins",
            "plugin_options",
        }
        self.assertEqual(set(scalar_names) & composite_fields, set())
        self.assertEqual(set(scalar_names) | composite_fields, set(resolved_fields))

        defaults = load_defaults()
        for spec in _SCALAR_SETTING_SPECS:
            if spec.default_key is not None:
                self.assertIn(spec.default_key, defaults)

    def test_declarative_scalar_precedence_aliases_and_path_coercion(self):
        """Invariant: scalar specs preserve explicit > project > preset > global > default and alias fallback."""
        layers = ConfigLayers.of(
            global_config={
                "runs_dir": "/global/runs",
                "context_tokens": 64000,
                "step_retry_delay": 1.5,
                "finish_verification_gate": False,
                "finish_gate_require_unfiltered": False,
                "max_completion_tokens": 1024,
            },
            preset_config={
                "runs_dir": "/preset/runs",
                "max_tokens": 128000,
                "step_retry_delay": "2.5",
                "finish_verification_gate": True,
                "finish_gate_require_unfiltered": True,
                "max_completion_tokens": "2048",
            },
            project_config={
                "runs_dir": "/project/runs",
                "docker_memory": "  4g  ",
                "max_completion_tokens": "",
            },
        )
        cfg = HarnessConfig(step_retry_delay=3.25).resolve(layers)
        self.assertEqual(cfg.runs_dir, Path("/project/runs"))
        self.assertEqual(cfg.max_context_tokens, 128000)
        self.assertEqual(cfg.step_retry_delay, 3.25)
        self.assertEqual(cfg.finish_verification_gate, True)
        self.assertEqual(cfg.finish_gate_require_unfiltered, True)
        self.assertEqual(cfg.docker_memory, "4g")
        self.assertIsNone(cfg.max_completion_tokens)

        explicit_runs = HarnessConfig(
            runs_dir="/explicit/runs",
            max_context_tokens=4096,
            finish_gate_require_unfiltered=False,
        ).resolve(layers)
        self.assertEqual(explicit_runs.runs_dir, Path("/explicit/runs"))
        self.assertEqual(explicit_runs.max_context_tokens, 4096)
        self.assertEqual(explicit_runs.finish_gate_require_unfiltered, False)
        self.assertEqual(
            HarnessConfig().resolve(ConfigLayers.of({}, {})).finish_gate_require_unfiltered, False
        )

        plugin_opts = {"mcp_mode": "direct"}
        resolved_opts = HarnessConfig(plugin_options=plugin_opts).resolve(ConfigLayers.of({}, {}))
        plugin_opts["mcp_mode"] = "mutated"
        self.assertEqual(resolved_opts.plugin_options, {"mcp_mode": "direct"})

    def test_negative_validation_reports_winning_scope_and_field(self):
        """Negative case: invalid values raise ValueError naming both setting and winning scope."""
        cases = [
            (
                "global_bad_int",
                HarnessConfig(),
                ConfigLayers.of(global_config={"max_tool_tokens": "not-an-int"}, project_config={}),
                "max_tool_tokens",
                "global",
            ),
            (
                "preset_bool_rejected_for_int",
                HarnessConfig(),
                ConfigLayers.of(
                    global_config={"max_context_tokens": 4096},
                    preset_config={"max_context_tokens": True},
                    project_config={},
                ),
                "max_context_tokens",
                "preset",
            ),
            (
                "preset_bad_max_completion_tokens",
                HarnessConfig(),
                ConfigLayers.of(
                    global_config={},
                    preset_config={"max_completion_tokens": 1.5},
                    project_config={},
                ),
                "max_completion_tokens",
                "preset",
            ),
            (
                "project_bad_bash_timeout",
                HarnessConfig(),
                ConfigLayers.of(
                    global_config={"bash_timeout": 60},
                    project_config={"bash_timeout": -5},
                ),
                "bash_timeout",
                "project",
            ),
            (
                "explicit_bad_trigger_ratio_nan",
                HarnessConfig(trigger_ratio=float("nan")),
                ConfigLayers.of({}, {}),
                "trigger_ratio",
                "explicit",
            ),
            (
                "explicit_bad_trigger_ratio_bool",
                HarnessConfig(trigger_ratio=True),  # type: ignore[arg-type]
                ConfigLayers.of({}, {}),
                "trigger_ratio",
                "explicit",
            ),
            (
                "explicit_bad_runs_dir_type",
                HarnessConfig(runs_dir=123),  # type: ignore[arg-type]
                ConfigLayers.of({}, {}),
                "runs_dir",
                "explicit",
            ),
            (
                "explicit_bad_cache_ttl",
                HarnessConfig(cache_ttl="17m"),
                ConfigLayers.of({}, {}),
                "Unsupported cache TTL",
                "explicit",
            ),
            (
                "project_bad_permission_mode",
                HarnessConfig(),
                ConfigLayers.of({}, {"permission_mode": "yolo"}),
                "permission_mode",
                "project",
            ),
            (
                "project_bad_disabled_hooks",
                HarnessConfig(),
                ConfigLayers.of({}, {"disabled_hooks": [123]}),
                "disabled_hooks",
                "project",
            ),
            (
                "global_bad_disabled_plugins",
                HarnessConfig(),
                ConfigLayers.of({"disabled_plugins": [123]}, {}),
                "disabled_plugins",
                "global",
            ),
        ]
        for label, explicit_cfg, layers, expected_field, expected_scope in cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError) as ctx:
                    explicit_cfg.resolve(layers)
                msg = str(ctx.exception)
                self.assertIn(expected_field, msg)
                self.assertIn(f"in {expected_scope} config", msg)


if __name__ == "__main__":
    unittest.main()
