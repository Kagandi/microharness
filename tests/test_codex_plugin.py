"""Unit tests for the external ChatGPT Codex plugin & git subdirectory installation."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

from core.auth_store import AUTH_TYPE_OAUTH, get_auth_record, save_auth_record
from core.config import ConfigLayers
from core.plugins import (
    _parse_git_plugin_source,
    discover_plugins,
    install_plugin,
    load_model_plugins,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)
from core.protocols import (
    CacheAwareModel,
    ModelCancelledError,
    StreamingModel,
    UsageReportingModel,
)
from core.providers import (
    Connection,
    get_available_models_from_config,
    inspect_provider_auth_statuses,
    load_provider_registry,
)
from core.types import (
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_USAGE,
    Message,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CODEX_EXAMPLE_DIR = REPO_ROOT / "examples" / "plugins" / "codex"


def _load_codex_module() -> Any:
    mod_name = "test_codex_example_provider"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, CODEX_EXAMPLE_DIR / "provider.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_CODEX_MOD = _load_codex_module()
CodexAuthFlow = _CODEX_MOD.CodexAuthFlow
CodexModelProvider = _CODEX_MOD.CodexModelProvider
CodexResponsesModel = _CODEX_MOD.CodexResponsesModel


def _make_jwt(claims: dict[str, Any]) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"none"}').rstrip(b"=").decode("ascii")
    body = base64.urlsafe_b64encode(json.dumps(claims).encode("utf-8")).rstrip(b"=").decode("ascii")
    return f"{header}.{body}.sig"


class _CaseInsensitiveHeaders(dict[str, str]):
    def get(self, key: str, default: str | None = None) -> str | None:
        target = key.lower()
        for k, v in self.items():
            if k.lower() == target:
                return v
        return default


class _FakeHTTPResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.headers = _CaseInsensitiveHeaders(headers or {})

    def read(self) -> bytes:
        return self._buf.read()

    def readline(self) -> bytes:
        return self._buf.readline()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _load_codex_defaults() -> dict[str, Any]:
    return json.loads((CODEX_EXAMPLE_DIR / "defaults.json").read_text(encoding="utf-8"))


class TestCodexPluginInstallationAndLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_codex_install_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.layers = ConfigLayers.load(self.global_dir, self.workspace)

    def test_not_bundled_and_installs_manually_then_updates_and_removes(self) -> None:
        # Must NOT be bundled in plugins/ out of the box.
        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        self.assertNotIn("codex", discovered)

        before_contrib = load_model_plugins(
            self.layers, workspace_dir=self.workspace, global_dir=self.global_dir
        )
        self.assertEqual(before_contrib.model_providers, [])
        self.assertNotIn("codex", before_contrib.provider_profiles)

        # Bare unknown name without a directory/URL must still fail cleanly.
        with self.assertRaises(FileNotFoundError):
            install_plugin("codex", global_dir=self.global_dir, workspace=self.workspace)

        # Installing from examples/plugins/codex activates it under global_dir/plugins/codex.
        installed = install_plugin(
            str(CODEX_EXAMPLE_DIR),
            global_dir=self.global_dir,
            workspace=self.workspace,
        )
        self.assertEqual(installed.id, "codex")
        self.assertEqual(installed.scope, "global")
        self.assertEqual(installed.path, (self.global_dir / "plugins" / "codex").resolve())
        self.assertTrue((installed.path / "plugin.json").is_file())

        after_contrib = load_model_plugins(
            self.layers, workspace_dir=self.workspace, global_dir=self.global_dir
        )
        self.assertEqual(len(after_contrib.model_providers), 1)
        self.assertEqual(len(after_contrib.auth_flows), 1)
        self.assertIn("codex", after_contrib.provider_profiles)
        self.assertEqual(after_contrib.provider_profiles["codex"]["context_tokens"], 272000)

        registry = load_provider_registry({}, plugin_providers=after_contrib.provider_profiles)
        available = get_available_models_from_config(
            {},
            registry=registry,
            model_providers=after_contrib.model_providers,
            global_dir=self.global_dir,
        )
        self.assertIn("codex/gpt-6-luna", {m["name"] for m in available})

        statuses = inspect_provider_auth_statuses(
            registry,
            {},
            global_dir=self.global_dir,
            auth_flows=after_contrib.auth_flows,
        )
        codex_status = next(st for st in statuses if st["provider"] == "codex")
        self.assertFalse(codex_status["configured"])
        self.assertEqual(codex_status["auth_scheme"], "oauth")
        self.assertTrue(codex_status["has_login_flow"])

        # Can disable, re-enable, and remove cleanly.
        disabled = set_plugin_enabled(
            "codex", False, global_dir=self.global_dir, workspace=self.workspace
        )
        self.assertFalse(disabled.enabled)
        removed_path = remove_plugin("codex", global_dir=self.global_dir, workspace=self.workspace)
        self.assertEqual(removed_path, (self.global_dir / "plugins" / "codex").resolve())
        self.assertFalse(removed_path.exists())
        self.assertNotIn(
            "codex", discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        )

    def test_git_subdirectory_parsing_install_and_update(self) -> None:
        self.assertEqual(
            _parse_git_plugin_source(
                "https://github.com/Kagandi/microharness.git#subdirectory=examples/plugins/codex"
            ),
            (
                "https://github.com/Kagandi/microharness.git",
                None,
                "examples/plugins/codex",
                "https://github.com/Kagandi/microharness.git#subdirectory=examples/plugins/codex",
            ),
        )
        self.assertEqual(
            _parse_git_plugin_source(
                "https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex"
            ),
            (
                "https://github.com/Kagandi/microharness.git",
                "main",
                "examples/plugins/codex",
                "https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex",
            ),
        )
        with self.assertRaises(ValueError):
            _parse_git_plugin_source("https://github.com/org/repo.git#subdirectory=../escape")
        with self.assertRaises(ValueError):
            _parse_git_plugin_source("https://github.com/org/repo.git#subdirectory=")

        # Build a local monorepo git repository with examples/plugins/codex/
        mono_repo = self.temp_dir / "mono_repo"
        sub_dest = mono_repo / "examples" / "plugins" / "codex"
        sub_dest.mkdir(parents=True, exist_ok=True)
        for fname in ("plugin.json", "defaults.json", "providers.json", "provider.py"):
            (sub_dest / fname).write_text(
                (CODEX_EXAMPLE_DIR / fname).read_text(encoding="utf-8"), encoding="utf-8"
            )
        subprocess.run(["git", "-C", str(mono_repo), "init"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(mono_repo), "config", "user.email", "test@example.com"],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(mono_repo), "config", "user.name", "Test User"],
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "-C", str(mono_repo), "add", "."], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(mono_repo), "commit", "-m", "initial"],
            check=True,
            capture_output=True,
        )

        # Missing subdirectory fails clearly without leaving partial install.
        with self.assertRaises(FileNotFoundError):
            install_plugin(
                f"{mono_repo.as_uri()}#subdirectory=examples/plugins/missing",
                global_dir=self.global_dir,
                workspace=self.workspace,
            )

        res = install_plugin(
            f"{mono_repo.as_uri()}#subdirectory=examples/plugins/codex",
            global_dir=self.global_dir,
            workspace=self.workspace,
        )
        self.assertEqual(res.id, "codex")
        self.assertEqual(res.source["type"], "git")
        self.assertEqual(res.source["subpath"], "examples/plugins/codex")
        self.assertFalse((res.path / ".git").exists())

        # Modify upstream subdirectory commit and verify `plugin update codex` pulls the update.
        manifest_path = sub_dest / "plugin.json"
        updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        updated_manifest["version"] = "0.2.0"
        manifest_path.write_text(json.dumps(updated_manifest), encoding="utf-8")
        subprocess.run(["git", "-C", str(mono_repo), "add", "."], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(mono_repo), "commit", "-m", "bump codex"],
            check=True,
            capture_output=True,
        )

        updates = update_plugins("codex", global_dir=self.global_dir, workspace=self.workspace)
        self.assertEqual(len(updates), 1)
        self.assertTrue(updates[0].updated)
        installed_manifest = json.loads((res.path / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(installed_manifest["version"], "0.2.0")


class TestCodexModelCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_codex_catalog_"))
        self.global_dir = self.temp_dir / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.settings = _load_codex_defaults()

    def test_unauthenticated_returns_empty_without_network(self) -> None:
        provider = CodexModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen") as mock_open:
            self.assertEqual(provider.list_models(global_dir=self.global_dir), [])
            save_auth_record(
                self.global_dir, "codex", {"type": "api_key", "api_key": "sk-not-oauth"}
            )
            self.assertEqual(provider.list_models(global_dir=self.global_dir), [])
        mock_open.assert_not_called()

    def test_catalog_fetch_filter_sort_disk_cache_invalidation_and_offline_fallback(self) -> None:
        save_auth_record(
            self.global_dir,
            "codex",
            {
                "type": AUTH_TYPE_OAUTH,
                "access_token": "access-1",
                "refresh_token": "refresh-1",
                "expires_at": int(time.time()) + 3600,
                "account_id": "acct-1",
            },
        )
        payload = {
            "models": [
                {
                    "slug": "gpt-unsupported",
                    "priority": 1,
                    "visibility": "list",
                    "supported_in_api": False,
                },
                {
                    "slug": "gpt-hidden",
                    "priority": 2,
                    "visibility": "hide",
                    "supported_in_api": True,
                },
                {
                    "slug": "gpt-5.6-luna",
                    "display_name": "GPT-5.6 Luna",
                    "description": "Fast coding model",
                    "priority": 20,
                    "visibility": "list",
                    "supported_in_api": True,
                    "context_window": 272000,
                    "input_modalities": ["text"],
                },
                {
                    "slug": "gpt-6-luna",
                    "display_name": "GPT-6 Luna",
                    "description": "GPT-6 Luna flagship",
                    "priority": 10,
                    "visibility": "list",
                    "supported_in_api": True,
                    "context_window": 400000,
                    "input_modalities": ["text", "image"],
                },
            ]
        }

        calls: list[str] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            calls.append(req.full_url)
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        provider = CodexModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            models = provider.list_models(global_dir=self.global_dir)

        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0], "https://chatgpt.com/backend-api/codex/models?client_version=1.0.0"
        )
        self.assertEqual([m["name"] for m in models], ["codex/gpt-6-luna", "codex/gpt-5.6-luna"])
        self.assertEqual(models[0]["max_context_tokens"], 400000)
        self.assertTrue(models[0]["supports_vision"])
        self.assertEqual(models[0]["description"], "GPT-6 Luna flagship")
        self.assertEqual(models[1]["description"], "GPT-5.6 Luna — Fast coding model")
        self.assertFalse(models[1]["supports_vision"])

        cache_file = self.global_dir / "cache" / "codex_models.json"
        self.assertTrue(cache_file.is_file())
        if os.name != "nt":
            self.assertEqual(cache_file.stat().st_mode & 0o777, 0o600)

        fresh_provider = CodexModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            disk_models = fresh_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(disk_models, models)
        created = fresh_provider.create_model(
            Connection(provider="codex", model="gpt-6-luna", endpoint="https://example.invalid")
        )
        self.assertEqual(created.get_context_window(), 400000)

        save_auth_record(
            self.global_dir,
            "codex",
            {
                "type": AUTH_TYPE_OAUTH,
                "access_token": "access-2",
                "refresh_token": "refresh-2",
                "expires_at": int(time.time()) + 3600,
                "account_id": "acct-2",
            },
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            switched_models = fresh_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            [m["name"] for m in switched_models], ["codex/gpt-6-luna", "codex/gpt-5.6-luna"]
        )

        stale_settings = {**self.settings, "codex_models_cache_ttl_s": 0.0}
        offline_provider = CodexModelProvider(stale_settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            fallback_models = offline_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(fallback_models, switched_models)


class TestCodexResponsesModelAndAuthFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_codex_runtime_"))
        self.global_dir = self.temp_dir / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.settings = _load_codex_defaults()
        save_auth_record(
            self.global_dir,
            "codex",
            {
                "type": AUTH_TYPE_OAUTH,
                "access_token": "tok-initial",
                "refresh_token": "ref-initial",
                "expires_at": int(time.time()) + 3600,
                "account_id": "acct-1",
            },
        )

    def _build_model(self, *, cache_ttl: str | None = "5m") -> Any:
        return CodexResponsesModel(
            connection=Connection(
                provider="codex",
                model="gpt-6-luna",
                endpoint="https://chatgpt.com/backend-api/codex/responses",
                supports_vision=True,
                auth_record=get_auth_record(self.global_dir, "codex"),
            ),
            settings=self.settings,
            cache_ttl=cache_ttl,
            reasoning_effort="high",
            global_dir=self.global_dir,
            context_window=272000,
        )

    def test_turn_state_sticky_routing_streaming_and_usage_telemetry(self) -> None:
        model = self._build_model(cache_ttl="5m")
        self.assertIsInstance(model, CacheAwareModel)
        self.assertIsInstance(model, StreamingModel)
        self.assertIsInstance(model, UsageReportingModel)
        self.assertEqual(model.get_context_window(), 272000)

        sse_body = "\n".join(
            [
                'data: {"type":"response.reasoning_summary_text.delta","delta":"Checking"}',
                "",
                'data: {"type":"response.output_text.delta","delta":"microharness"}',
                "",
                'data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read_file"}}',
                "",
                'data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\\"path\\":\\"pyproject.toml\\"}"}',
                "",
                'data: {"type":"response.completed","response":{"usage":{"input_tokens":2910,"output_tokens":98,"input_tokens_details":{"cached_tokens":2688}}}}',
                "",
                "data: [DONE]",
                "",
            ]
        ).encode("utf-8")

        captured_headers: list[dict[str, str]] = []
        captured_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            captured_headers.append({k.lower(): v for k, v in req.header_items()})
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            resp_headers = (
                {"x-codex-turn-state": "sticky-state-1"} if len(captured_headers) == 1 else {}
            )
            return _FakeHTTPResponse(sse_body, headers=resp_headers)

        events: list[str] = []
        messages = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Read pyproject.toml"),
        ]
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            text, calls = model.generate_stream(
                messages, [], on_event=lambda ev: events.append(ev.kind)
            )
            self.assertEqual(text, "microharness")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].id, "call_1")
            self.assertEqual(calls[0].name, "read_file")
            self.assertEqual(calls[0].arguments, {"path": "pyproject.toml"})
            self.assertEqual(
                events,
                [
                    STREAM_REASONING,
                    STREAM_TEXT,
                    STREAM_TOOL_CALL,
                    STREAM_TOOL_CALL,
                    STREAM_USAGE,
                    STREAM_DONE,
                ],
            )
            self.assertEqual(
                model.get_last_step_usage(),
                {
                    "prompt_tokens": 2910,
                    "completion_tokens": 98,
                    "cached_tokens": 2688,
                    "cache_hit_rate_pct": 92.4,
                },
            )
            self.assertEqual(model.get_cache_stats()["cache_hit_rate_pct"], 92.4)
            self.assertNotIn("x-codex-turn-state", captured_headers[0])
            self.assertIn("prompt_cache_key", captured_payloads[0])

            model.generate(messages, [])
            self.assertEqual(captured_headers[1].get("x-codex-turn-state"), "sticky-state-1")
            self.assertEqual(
                captured_headers[1].get("session_id"), captured_headers[0].get("session_id")
            )

            self.assertIsNone(model.set_cache_ttl("off"))
            model.generate(messages, [])
            self.assertNotIn("x-codex-turn-state", captured_headers[2])
            self.assertNotIn("prompt_cache_key", captured_payloads[2])

            first_sid = captured_headers[0]["session_id"]
            model.set_cache_ttl("5m")
            model.reset()
            self.assertEqual(model.get_cache_stats()["total_prompt_tokens"], 0)
            model.generate(messages, [])
            self.assertNotEqual(captured_headers[3]["session_id"], first_sid)

    def test_401_triggers_single_refresh_and_missing_credentials_raises(self) -> None:
        model = self._build_model()
        sse_ok = (
            'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
            'data: {"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":2}}}\n\n'
        ).encode("utf-8")

        new_jwt = _make_jwt(
            {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-refreshed"}}
        )
        req_count = 0

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            nonlocal req_count
            req_count += 1
            if req.full_url == self.settings["codex_token_url"]:
                return _FakeHTTPResponse(
                    json.dumps(
                        {
                            "access_token": new_jwt,
                            "refresh_token": "ref-2",
                            "expires_in": 3600,
                        }
                    ).encode("utf-8")
                )
            if req_count == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(b"expired"),  # type: ignore[arg-type]
                )
            return _FakeHTTPResponse(sse_ok)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out_text, _ = model.generate([Message(role="user", content="hi")], [])
        self.assertEqual(out_text, "ok")
        stored = get_auth_record(self.global_dir, "codex")
        assert stored is not None
        self.assertEqual(stored["access_token"], new_jwt)
        self.assertEqual(stored["account_id"], "acct-refreshed")

        empty_dir = self.temp_dir / "empty_global"
        empty_dir.mkdir()
        unauth_model = CodexResponsesModel(
            connection=Connection(provider="codex", model="gpt-6-luna"),
            settings=self.settings,
            global_dir=empty_dir,
        )
        with self.assertRaises(RuntimeError):
            unauth_model.generate([Message(role="user", content="hi")], [])

    def test_auth_flow_state_mismatch_and_cache_invalidation(self) -> None:
        flow = CodexAuthFlow(self.settings)
        with self.assertRaises(RuntimeError):
            flow._parse_code_and_state(
                "http://localhost:1455/auth/callback?error=access_denied", "s1"
            )
        with self.assertRaises(RuntimeError):
            flow._parse_code_and_state("http://localhost:1455/auth/callback?no_code=1", "s1")

        cache_file = self.global_dir / "cache" / "codex_models.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text('{"models":[]}', encoding="utf-8")

        def fail_bind(*args: Any, **kwargs: Any) -> Any:
            raise OSError("port busy")

        def prompt_bad_state(_: str) -> str:
            return "http://localhost:1455/auth/callback?code=abc&state=wrong"

        with (
            patch.object(_CODEX_MOD, "_ReuseAddrHTTPServer", side_effect=fail_bind),
            patch("webbrowser.open"),
            self.assertRaisesRegex(RuntimeError, "OAuth state mismatch"),
        ):
            flow.login(global_dir=self.global_dir, prompt_fn=prompt_bad_state)

        seen_state: dict[str, str] = {}

        def fake_post(url: str, form: dict[str, str], timeout_s: float) -> dict[str, Any]:
            return {
                "access_token": _make_jwt(
                    {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-z"}}
                ),
                "refresh_token": "ref-z",
                "expires_in": 3600,
            }

        def fake_open(url: str) -> bool:
            q = dict(item.split("=", 1) for item in url.split("?", 1)[1].split("&"))
            seen_state["state"] = q["state"]
            return True

        with (
            patch.object(_CODEX_MOD, "_ReuseAddrHTTPServer", side_effect=fail_bind),
            patch("webbrowser.open", side_effect=fake_open),
            patch.object(_CODEX_MOD, "_post_form_json", side_effect=fake_post),
        ):
            rec = flow.login(
                global_dir=self.global_dir,
                prompt_fn=lambda _: (
                    f"http://localhost:1455/auth/callback?code=good&state={seen_state['state']}"
                ),
            )
        self.assertEqual(rec["type"], AUTH_TYPE_OAUTH)
        self.assertEqual(rec["account_id"], "acct-z")
        self.assertFalse(cache_file.exists())

    def test_deadline_uses_epoch_time_and_active_cancel_routes_through_http_transport(self) -> None:
        model = self._build_model()
        # Deadline in the past (epoch time) raises TimeoutError immediately.
        model.set_deadline(time.time() - 1.0)
        with self.assertRaises(TimeoutError):
            model._effective_timeout()

        # Future epoch deadline clamps timeout to remaining seconds (not monotonic delta).
        model.set_deadline(time.time() + 2.5)
        eff = model._effective_timeout()
        self.assertGreater(eff, 0.0)
        self.assertLessEqual(eff, 2.5)

        # With cancel_probe active, generate_stream routes through open_http_request.
        sse_ok = (
            'data: {"type":"response.output_text.delta","delta":"hey"}\n\n'
            'data: {"type":"response.completed","response":{"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
        ).encode("utf-8")
        cancel_event = threading.Event()
        model.set_deadline(time.time() + 30.0)
        model.set_cancel_probe(cancel_event.is_set)
        with patch.object(
            _CODEX_MOD, "open_http_request", return_value=_FakeHTTPResponse(sse_ok)
        ) as mock_open:
            text, _ = model.generate([Message(role="user", content="hi")], [])
        self.assertEqual(text, "hey")
        mock_open.assert_called_once()
        _, kwargs = mock_open.call_args
        self.assertIsNotNone(kwargs["cancel_probe"])
        self.assertEqual(kwargs["deadline"], model._deadline)

        # Cancelled probe raises ModelCancelledError.
        cancel_event.set()
        with self.assertRaises(ModelCancelledError):
            model.generate([Message(role="user", content="hi")], [])


if __name__ == "__main__":
    unittest.main()
