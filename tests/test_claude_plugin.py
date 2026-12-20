"""Unit tests for the external Claude subscription plugin."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any
from unittest.mock import patch

from core.auth_store import AUTH_TYPE_OAUTH, get_auth_record, save_auth_record
from core.config import ConfigLayers
from core.plugins import (
    discover_plugins,
    install_plugin,
    load_model_plugins,
    remove_plugin,
    set_plugin_enabled,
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
    ToolCall,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLAUDE_EXAMPLE_DIR = REPO_ROOT / "examples" / "plugins" / "claude"
PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _load_claude_module() -> Any:
    mod_name = "test_claude_example_provider"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, CLAUDE_EXAMPLE_DIR / "provider.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_CLAUDE_MOD = _load_claude_module()
ClaudeAuthFlow = _CLAUDE_MOD.ClaudeAuthFlow
ClaudeMessagesModel = _CLAUDE_MOD.ClaudeMessagesModel
ClaudeModelProvider = _CLAUDE_MOD.ClaudeModelProvider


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


def _load_claude_defaults() -> dict[str, Any]:
    return json.loads((CLAUDE_EXAMPLE_DIR / "defaults.json").read_text(encoding="utf-8"))


def _save_oauth_record(
    global_dir: Path,
    *,
    access_token: str = "tok-initial",
    refresh_token: str = "ref-initial",
    account_id: str = "acct-1",
) -> None:
    save_auth_record(
        global_dir,
        "claude",
        {
            "type": AUTH_TYPE_OAUTH,
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": int(time.time()) + 3600,
            "account_id": account_id,
        },
    )


class TestClaudePluginInstallationAndLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_claude_install_"))
        self.global_dir = self.temp_dir / "global"
        self.workspace = self.temp_dir / "workspace"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.layers = ConfigLayers.load(self.global_dir, self.workspace)

    def test_not_bundled_and_installs_manually_then_removes(self) -> None:
        discovered = discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        self.assertNotIn("claude", discovered)

        before_contrib = load_model_plugins(
            self.layers, workspace_dir=self.workspace, global_dir=self.global_dir
        )
        self.assertEqual(before_contrib.model_providers, [])
        self.assertEqual(before_contrib.auth_flows, [])
        self.assertNotIn("claude", before_contrib.provider_profiles)

        with self.assertRaises(FileNotFoundError):
            install_plugin("claude", global_dir=self.global_dir, workspace=self.workspace)

        installed = install_plugin(
            str(CLAUDE_EXAMPLE_DIR),
            global_dir=self.global_dir,
            workspace=self.workspace,
        )
        self.assertEqual(installed.id, "claude")
        self.assertEqual(installed.scope, "global")
        self.assertEqual(installed.path, (self.global_dir / "plugins" / "claude").resolve())
        self.assertTrue((installed.path / "plugin.json").is_file())

        after_contrib = load_model_plugins(
            self.layers, workspace_dir=self.workspace, global_dir=self.global_dir
        )
        self.assertEqual(len(after_contrib.model_providers), 1)
        self.assertEqual(len(after_contrib.auth_flows), 1)
        self.assertIn("claude", after_contrib.provider_profiles)
        self.assertEqual(after_contrib.provider_profiles["claude"]["context_tokens"], 1000000)

        registry = load_provider_registry({}, plugin_providers=after_contrib.provider_profiles)
        available = get_available_models_from_config(
            {},
            registry=registry,
            model_providers=after_contrib.model_providers,
            global_dir=self.global_dir,
        )
        self.assertIn("claude/claude-sonnet-5-5", {m["name"] for m in available})

        statuses = inspect_provider_auth_statuses(
            registry,
            {},
            global_dir=self.global_dir,
            auth_flows=after_contrib.auth_flows,
        )
        claude_status = next(st for st in statuses if st["provider"] == "claude")
        self.assertFalse(claude_status["configured"])
        self.assertEqual(claude_status["auth_scheme"], "oauth")
        self.assertTrue(claude_status["has_login_flow"])

        disabled = set_plugin_enabled(
            "claude", False, global_dir=self.global_dir, workspace=self.workspace
        )
        self.assertFalse(disabled.enabled)
        removed_path = remove_plugin("claude", global_dir=self.global_dir, workspace=self.workspace)
        self.assertEqual(removed_path, (self.global_dir / "plugins" / "claude").resolve())
        self.assertFalse(removed_path.exists())
        self.assertNotIn(
            "claude", discover_plugins(workspace=self.workspace, global_dir=self.global_dir)
        )


class TestClaudeModelCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_claude_catalog_"))
        self.global_dir = self.temp_dir / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.settings = _load_claude_defaults()

    def test_unauthenticated_returns_empty_without_network(self) -> None:
        provider = ClaudeModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen") as mock_open:
            self.assertEqual(provider.list_models(global_dir=self.global_dir), [])
            save_auth_record(
                self.global_dir, "claude", {"type": "api_key", "api_key": "sk-not-oauth"}
            )
            self.assertEqual(provider.list_models(global_dir=self.global_dir), [])
        mock_open.assert_not_called()

    def test_catalog_fetch_parse_disk_cache_invalidation_and_offline_fallback(self) -> None:
        _save_oauth_record(self.global_dir, account_id="acct-1")
        payload = {
            "data": [
                {
                    "id": "claude-opus-4-6",
                    "display_name": "Claude Opus 4.6",
                    "max_input_tokens": 1000000,
                },
                {
                    "id": "claude-haiku-4-5",
                    "display_name": "Claude Haiku 4.5",
                    "max_input_tokens": 200000,
                },
                {"display_name": "Missing id"},
            ]
        }
        calls: list[str] = []
        headers: list[dict[str, str]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            calls.append(req.full_url)
            headers.append({k.lower(): v for k, v in req.header_items()})
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        provider = ClaudeModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            models = provider.list_models(global_dir=self.global_dir)

        self.assertEqual(calls, ["https://api.anthropic.com/v1/models?limit=1000"])
        self.assertEqual(
            [m["name"] for m in models],
            ["claude/claude-opus-4-6", "claude/claude-haiku-4-5"],
        )
        self.assertEqual(models[0]["description"], "Claude Opus 4.6")
        self.assertEqual(models[0]["max_context_tokens"], 1000000)
        self.assertTrue(models[0]["supports_vision"])
        self.assertEqual(models[1]["max_context_tokens"], 200000)
        self.assertEqual(headers[0]["authorization"], "Bearer tok-initial")
        self.assertEqual(headers[0]["anthropic-version"], "2023-06-01")
        self.assertEqual(headers[0]["x-app"], "cli")
        self.assertEqual(headers[0]["anthropic-dangerous-direct-browser-access"], "true")
        self.assertIn("oauth-2025-04-20", headers[0]["anthropic-beta"])
        self.assertNotIn("x-api-key", headers[0])

        cache_file = self.global_dir / "cache" / "claude_models.json"
        self.assertTrue(cache_file.is_file())
        if os.name != "nt":
            self.assertEqual(cache_file.stat().st_mode & 0o777, 0o600)

        fresh_provider = ClaudeModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            disk_models = fresh_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(disk_models, models)
        created = fresh_provider.create_model(
            Connection(
                provider="claude",
                model="claude-opus-4-6",
                endpoint="https://api.anthropic.com/v1/messages",
            )
        )
        self.assertEqual(created.get_context_window(), 1000000)

        _save_oauth_record(
            self.global_dir, access_token="tok-2", refresh_token="ref-2", account_id="acct-2"
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            switched_models = fresh_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(len(calls), 2)
        self.assertEqual(switched_models, models)

        stale_settings = {**self.settings, "claude_models_cache_ttl_s": 0.0}
        offline_provider = ClaudeModelProvider(stale_settings, default_global_dir=self.global_dir)
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            fallback_models = offline_provider.list_models(global_dir=self.global_dir)
        self.assertEqual(fallback_models, switched_models)

    def test_offline_without_cache_falls_back_to_registry_default(self) -> None:
        _save_oauth_record(self.global_dir)
        provider = ClaudeModelProvider(self.settings, default_global_dir=self.global_dir)
        registry = {"claude": {"default_model": "claude-sonnet-5-5"}}
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
            models = provider.list_models(registry=registry, global_dir=self.global_dir)
        self.assertEqual(
            models,
            [
                {
                    "name": "claude/claude-sonnet-5-5",
                    "model": "claude-sonnet-5-5",
                    "provider": "claude",
                    "description": "Claude default (claude-sonnet-5-5)",
                    "supports_vision": True,
                    "max_context_tokens": 1000000,
                }
            ],
        )

    def test_malformed_catalog_payload_returns_empty(self) -> None:
        _save_oauth_record(self.global_dir)
        provider = ClaudeModelProvider(self.settings, default_global_dir=self.global_dir)
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(json.dumps({"data": "not-a-list"}).encode("utf-8")),
        ):
            self.assertEqual(provider.list_models(global_dir=self.global_dir), [])


class TestClaudeMessagesModelAndAuthFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_claude_runtime_"))
        self.global_dir = self.temp_dir / "global"
        self.global_dir.mkdir(parents=True, exist_ok=True)
        self.settings = _load_claude_defaults()
        _save_oauth_record(self.global_dir)

    def _build_model(
        self, *, cache_ttl: str | None = "5m", model: str = "claude-sonnet-5-5"
    ) -> Any:
        return ClaudeMessagesModel(
            connection=Connection(
                provider="claude",
                model=model,
                endpoint="https://api.anthropic.com/v1/messages",
                supports_vision=True,
                auth_record=get_auth_record(self.global_dir, "claude"),
            ),
            settings=self.settings,
            cache_ttl=cache_ttl,
            global_dir=self.global_dir,
            context_window=1000000,
        )

    def test_streaming_thinking_tool_calls_usage_headers_and_payload(self) -> None:
        model = self._build_model(cache_ttl="5m")
        self.assertIsInstance(model, CacheAwareModel)
        self.assertIsInstance(model, StreamingModel)
        self.assertIsInstance(model, UsageReportingModel)
        self.assertEqual(model.get_context_window(), 1000000)

        sse_events = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "usage": {
                        "input_tokens": 100,
                        "cache_creation_input_tokens": 50,
                        "cache_read_input_tokens": 200,
                        "output_tokens": 1,
                    },
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Let me check."},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "sig-1"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "Hello"},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {},
                },
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": '{"path":'},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": '"README.md"}'},
            },
            {"type": "content_block_stop", "index": 2},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 42},
            },
            {"type": "message_stop"},
        ]
        sse_body = (
            "\n\n".join(f"data: {json.dumps(event)}" for event in sse_events) + "\n\n"
        ).encode("utf-8")

        captured_headers: list[dict[str, str]] = []
        captured_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            captured_headers.append({k.lower(): v for k, v in req.header_items()})
            captured_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(sse_body)

        events: list[str] = []
        messages = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Read README.md"),
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ]
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            text, calls = model.generate_stream(
                messages, tools, on_event=lambda ev: events.append(ev.kind)
            )

        self.assertEqual(text, "Hello")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].id, "toolu_1")
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "README.md"})
        self.assertEqual(
            events,
            [
                STREAM_REASONING,
                STREAM_TEXT,
                STREAM_TOOL_CALL,
                STREAM_TOOL_CALL,
                STREAM_TOOL_CALL,
                STREAM_USAGE,
                STREAM_DONE,
            ],
        )
        self.assertEqual(
            model.get_last_step_usage(),
            {
                "prompt_tokens": 350,
                "completion_tokens": 42,
                "cached_tokens": 200,
                "cache_hit_rate_pct": 57.1,
            },
        )
        self.assertEqual(
            model.get_last_assistant_fields(),
            {
                "reasoning_details": [
                    {"type": "thinking", "thinking": "Let me check.", "signature": "sig-1"},
                    {"type": "text", "text": "Hello"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "README.md"},
                    },
                ]
            },
        )

        headers = captured_headers[0]
        self.assertEqual(headers["authorization"], "Bearer tok-initial")
        self.assertEqual(headers["accept"], "application/json")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(headers["x-app"], "cli")
        self.assertEqual(headers["anthropic-dangerous-direct-browser-access"], "true")
        self.assertEqual(headers["user-agent"], self.settings["claude_user_agent"])
        self.assertIn("oauth-2025-04-20", headers["anthropic-beta"])
        self.assertNotIn("x-api-key", headers)

        payload = captured_payloads[0]
        self.assertEqual(payload["model"], "claude-sonnet-5-5")
        self.assertEqual(payload["max_tokens"], 32000)
        self.assertTrue(payload["stream"])
        self.assertEqual(
            payload["system"],
            [
                {"type": "text", "text": self.settings["claude_system_spoof"]},
                {
                    "type": "text",
                    "text": "System rules",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        )
        self.assertEqual(
            payload["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Read README.md",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
        )
        self.assertEqual(
            payload["tools"],
            [
                {
                    "name": "read_file",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        )
        self.assertEqual(payload["tool_choice"], {"type": "auto"})
        self.assertEqual(payload["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertNotIn("output_config", payload)

        model.set_reasoning_effort("max")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            model.generate(messages, tools)
        effort_payload = captured_payloads[1]
        self.assertEqual(effort_payload["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(effort_payload["output_config"], {"effort": "max"})
        self.assertEqual(effort_payload["max_tokens"], 32000)
        self.assertEqual(
            captured_headers[1]["anthropic-beta"],
            f"{self.settings['claude_anthropic_beta']},{self.settings['claude_effort_beta']}",
        )

        model.set_reasoning_effort(None)
        model.set_cache_ttl("off")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            model.generate(messages, tools)
        uncached_payload = captured_payloads[2]
        self.assertEqual(
            uncached_payload["system"],
            [
                {"type": "text", "text": self.settings["claude_system_spoof"]},
                {"type": "text", "text": "System rules"},
            ],
        )
        self.assertNotIn("cache_control", uncached_payload["tools"][0])
        self.assertNotIn("cache_control", uncached_payload["messages"][0]["content"][0])
        self.assertNotIn(
            self.settings["claude_extended_cache_beta"], captured_headers[2]["anthropic-beta"]
        )

        model.set_cache_ttl("1h")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            model.generate(messages, tools)
        long_payload = captured_payloads[3]
        self.assertEqual(
            long_payload["system"][1]["cache_control"],
            {"type": "ephemeral", "ttl": "1h"},
        )
        self.assertEqual(
            long_payload["messages"][0]["content"][0]["cache_control"],
            {"type": "ephemeral", "ttl": "1h"},
        )
        self.assertEqual(
            captured_headers[3]["anthropic-beta"],
            f"{self.settings['claude_anthropic_beta']},{self.settings['claude_extended_cache_beta']}",
        )

        model.set_cache_ttl("5m")
        model.reset()
        self.assertEqual(model.get_cache_stats()["total_prompt_tokens"], 0)
        self.assertEqual(model.get_last_assistant_fields(), {})

    def test_message_conversion_merges_tool_results_and_images(self) -> None:
        model = self._build_model(cache_ttl="off")
        messages = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Read a file"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="toolu_1", name="read_file", arguments={"path": "x"})],
            ),
            Message(role="tool", content="contents", tool_call_id="toolu_1"),
            Message(role="user", content="Now summarize"),
        ]
        payload = model._build_payload(messages, [])
        self.assertEqual(
            payload["messages"],
            [
                {"role": "user", "content": [{"type": "text", "text": "Read a file"}]},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_file",
                            "input": {"path": "x"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "contents",
                        },
                        {"type": "text", "text": "Now summarize"},
                    ],
                },
            ],
        )

        image_payload = model._build_payload(
            [
                Message(
                    role="user",
                    content=[
                        {"type": "text", "text": "Look"},
                        {"type": "image_url", "image_url": {"url": PNG_DATA_URI}},
                    ],
                )
            ],
            [],
        )
        self.assertEqual(
            image_payload["messages"],
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": PNG_DATA_URI.split(",", 1)[1],
                            },
                        },
                    ],
                }
            ],
        )

    def test_empty_conversation_gets_placeholder_user_turn(self) -> None:
        model = self._build_model(cache_ttl="off")
        payload = model._build_payload([Message(role="system", content="rules only")], [])
        self.assertEqual(
            payload["messages"],
            [{"role": "user", "content": [{"type": "text", "text": "Continue."}]}],
        )
        self.assertEqual(
            payload["system"],
            [
                {"type": "text", "text": self.settings["claude_system_spoof"]},
                {"type": "text", "text": "rules only"},
            ],
        )
        # Even with cache_ttl enabled, synthetic placeholder does not receive rolling breakpoint.
        model_cached = self._build_model(cache_ttl="5m")
        cached_placeholder = model_cached._build_payload(
            [Message(role="system", content="rules only")], []
        )
        self.assertNotIn("cache_control", cached_placeholder["messages"][0]["content"][0])

    def test_rolling_cache_breakpoints_advance_and_stay_within_cap(self) -> None:
        def count_cc(obj: Any) -> int:
            if isinstance(obj, dict):
                return (1 if "cache_control" in obj else 0) + sum(count_cc(v) for v in obj.values())
            if isinstance(obj, list):
                return sum(count_cc(item) for item in obj)
            return 0

        model = self._build_model(cache_ttl="5m")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        ephemeral = {"type": "ephemeral"}

        # Step 1: [system, user1] -> system + tool + user1 = 3.
        step1 = [
            Message(role="system", content="System rules"),
            Message(role="user", content="Read a.py"),
        ]
        p1 = model._build_payload(step1, tools)
        self.assertEqual(count_cc(p1), 3)
        self.assertEqual(p1["messages"][0]["content"][0]["cache_control"], ephemeral)

        # Step 2: [system, user1, asst1, tool1] -> system + tool + user1 + tool1 = 4.
        step2 = [
            *step1,
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="toolu_1", name="read_file", arguments={"path": "a.py"})],
                extra_fields={
                    "reasoning_details": [
                        {"type": "thinking", "thinking": "Checking a.py", "signature": "sig-1"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "read_file",
                            "input": {"path": "a.py"},
                        },
                    ]
                },
            ),
            Message(role="tool", content="print('a')", tool_call_id="toolu_1"),
        ]
        p2 = model._build_payload(step2, tools)
        self.assertEqual(count_cc(p2), 4)
        self.assertEqual(p2["messages"][0]["content"][0]["cache_control"], ephemeral)
        self.assertEqual(count_cc(p2["messages"][1]), 0)
        self.assertEqual(p2["messages"][2]["content"][0]["cache_control"], ephemeral)

        # Step 3 (parallel tool results): user1 rolls off; turn 2 tool_result and turn 3 last tool_result marked.
        step3 = [
            *step2,
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="toolu_2a", name="read_file", arguments={"path": "b.py"}),
                    ToolCall(id="toolu_2b", name="read_file", arguments={"path": "c.py"}),
                ],
            ),
            Message(role="tool", content="print('b')", tool_call_id="toolu_2a"),
            Message(role="tool", content="print('c')", tool_call_id="toolu_2b"),
        ]
        p3 = model._build_payload(step3, tools)
        self.assertEqual(count_cc(p3), 4)
        self.assertNotIn("cache_control", p3["messages"][0]["content"][0])
        self.assertEqual(p3["messages"][2]["content"][0]["cache_control"], ephemeral)
        self.assertNotIn("cache_control", p3["messages"][4]["content"][0])
        self.assertEqual(p3["messages"][4]["content"][1]["cache_control"], ephemeral)

        # Without tools: system (1) + 2 rolling = 3 <= 4.
        p3_no_tools = model._build_payload(step3, [])
        self.assertEqual(count_cc(p3_no_tools), 3)
        self.assertEqual(p3_no_tools["messages"][2]["content"][0]["cache_control"], ephemeral)
        self.assertEqual(p3_no_tools["messages"][4]["content"][1]["cache_control"], ephemeral)

        # Respects 1h and off TTLs.
        model.set_cache_ttl("1h")
        p3_1h = model._build_payload(step3, tools)
        expected_1h = {"type": "ephemeral", "ttl": "1h"}
        self.assertEqual(count_cc(p3_1h), 4)
        self.assertEqual(p3_1h["system"][1]["cache_control"], expected_1h)
        self.assertEqual(p3_1h["tools"][0]["cache_control"], expected_1h)
        self.assertEqual(p3_1h["messages"][2]["content"][0]["cache_control"], expected_1h)
        self.assertEqual(p3_1h["messages"][4]["content"][1]["cache_control"], expected_1h)

        model.set_cache_ttl("off")
        self.assertEqual(count_cc(model._build_payload(step3, tools)), 0)

        # Hard 4-breakpoint cap holds even if plugin settings request more rolling breakpoints.
        over_model = ClaudeMessagesModel(
            connection=Connection(
                provider="claude",
                model="claude-sonnet-5-5",
                endpoint="https://api.anthropic.com/v1/messages",
                supports_vision=True,
                auth_record=get_auth_record(self.global_dir, "claude"),
            ),
            settings={
                **self.settings,
                "claude_cache_max_breakpoints": 4,
                "claude_cache_rolling_breakpoints": 6,
            },
            cache_ttl="5m",
            global_dir=self.global_dir,
        )
        self.assertEqual(count_cc(over_model._build_payload(step3, tools)), 4)
        self.assertEqual(count_cc(over_model._build_payload(step3, [])), 4)

    def test_rolling_cache_skips_thinking_blocks_handles_multimodal_and_does_not_mutate(
        self,
    ) -> None:
        model = self._build_model(cache_ttl="5m")
        # Trailing assistant containing ONLY thinking/redacted_thinking must never get cache_control.
        thinking_only_msgs = [
            Message(role="system", content="System rules"),
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "Inspect image"},
                    {"type": "image_url", "image_url": {"url": PNG_DATA_URI}},
                ],
            ),
            Message(
                role="assistant",
                content="",
                extra_fields={
                    "reasoning_details": [
                        {"type": "thinking", "thinking": "Internal thought", "signature": "sig-1"},
                        {"type": "redacted_thinking", "data": "opaque"},
                    ]
                },
            ),
        ]
        before = copy.deepcopy(thinking_only_msgs)
        payload = model._build_payload(thinking_only_msgs, [])

        # User turn's trailing image block gets cache_control; assistant thinking blocks stay clean.
        self.assertEqual(
            payload["messages"][0]["content"][1]["cache_control"],
            {"type": "ephemeral"},
        )
        self.assertNotIn("cache_control", payload["messages"][0]["content"][0])
        for block in payload["messages"][1]["content"]:
            self.assertNotIn("cache_control", block)
        # Original Memory messages (including list content and reasoning_details) are unmutated.
        self.assertEqual(thinking_only_msgs, before)

        # Trailing assistant with [thinking, text] attaches cache_control to text, never thinking.
        asst_with_text = [
            Message(role="user", content="Hi"),
            Message(
                role="assistant",
                content="Hello",
                extra_fields={
                    "reasoning_details": [
                        {"type": "thinking", "thinking": "Thinking...", "signature": "sig-2"},
                        {"type": "text", "text": "Hello"},
                    ]
                },
            ),
        ]
        p_asst = model._build_payload(asst_with_text, [])
        self.assertNotIn("cache_control", p_asst["messages"][1]["content"][0])
        self.assertEqual(
            p_asst["messages"][1]["content"][1]["cache_control"],
            {"type": "ephemeral"},
        )

    def test_invalid_claude_cache_breakpoint_settings_rejected(self) -> None:
        conn = Connection(
            provider="claude",
            model="claude-sonnet-5-5",
            endpoint="https://api.anthropic.com/v1/messages",
            supports_vision=True,
            auth_record=get_auth_record(self.global_dir, "claude"),
        )
        for bad in (-1, True, False, 1.5, "2"):
            with self.assertRaises(ValueError):
                ClaudeMessagesModel(
                    connection=conn,
                    settings={**self.settings, "claude_cache_max_breakpoints": bad},
                    cache_ttl="5m",
                    global_dir=self.global_dir,
                )
            with self.assertRaises(ValueError):
                ClaudeMessagesModel(
                    connection=conn,
                    settings={**self.settings, "claude_cache_rolling_breakpoints": bad},
                    cache_ttl="5m",
                    global_dir=self.global_dir,
                )

    def test_non_adaptive_model_omits_thinking_but_sends_effort(self) -> None:
        model = self._build_model(cache_ttl="off", model="claude-opus-4-5-20251101")
        payload = model._build_payload([Message(role="user", content="hi")], [])
        self.assertNotIn("thinking", payload)
        self.assertNotIn("output_config", payload)

        model.set_reasoning_effort("medium")
        effort_payload = model._build_payload([Message(role="user", content="hi")], [])
        self.assertNotIn("thinking", effort_payload)
        self.assertEqual(effort_payload["output_config"], {"effort": "medium"})

        model.set_reasoning_effort("2048")
        numeric_payload = model._build_payload([Message(role="user", content="hi")], [])
        self.assertNotIn("output_config", numeric_payload)
        self.assertNotIn(
            self.settings["claude_effort_beta"],
            model._build_headers("tok")["anthropic-beta"],
        )

    def test_redacted_thinking_blocks_are_parsed_and_replayed(self) -> None:
        stored = [
            {"type": "redacted_thinking", "data": "opaque-data"},
            {"type": "text", "text": "Hi"},
        ]
        self.assertEqual(
            _CLAUDE_MOD._assistant_blocks(
                Message(
                    role="assistant",
                    content="ignored",
                    extra_fields={"reasoning_details": stored},
                )
            ),
            stored,
        )

        model = self._build_model(cache_ttl="off")
        sse = (
            'data: {"type":"content_block_start","index":0,'
            '"content_block":{"type":"redacted_thinking","data":"opaque-data"}}\n\n'
            'data: {"type":"content_block_stop","index":0}\n\n'
            'data: {"type":"content_block_start","index":1,'
            '"content_block":{"type":"text","text":""}}\n\n'
            'data: {"type":"content_block_delta","index":1,'
            '"delta":{"type":"text_delta","text":"Hi"}}\n\n'
            'data: {"type":"content_block_stop","index":1}\n\n'
            'data: {"type":"message_delta","usage":{"output_tokens":2}}\n\n'
        ).encode("utf-8")
        text, calls = model._parse_sse(_FakeHTTPResponse(sse), None)
        self.assertEqual(text, "Hi")
        self.assertEqual(calls, [])
        self.assertEqual(
            model.get_last_assistant_fields(),
            {"reasoning_details": stored},
        )

    def test_assistant_blocks_replay_thinking_or_rebuild_without_it(self) -> None:
        stored = [
            {"type": "thinking", "thinking": "t", "signature": "s"},
            {"type": "text", "text": "Hello"},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "read_file",
                "input": {"path": "x"},
            },
        ]
        self.assertEqual(
            _CLAUDE_MOD._assistant_blocks(
                Message(
                    role="assistant",
                    content="ignored",
                    extra_fields={"reasoning_details": stored},
                )
            ),
            stored,
        )
        self.assertEqual(
            _CLAUDE_MOD._assistant_blocks(
                Message(
                    role="assistant",
                    content="Hi",
                    tool_calls=[ToolCall(id="toolu_1", name="read_file", arguments={"path": "x"})],
                )
            ),
            [
                {"type": "text", "text": "Hi"},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "read_file",
                    "input": {"path": "x"},
                },
            ],
        )

    def test_401_triggers_single_refresh_and_missing_credentials_raises(self) -> None:
        model = self._build_model()
        sse_ok = (
            'data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}\n\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
            'data: {"type":"message_delta","usage":{"output_tokens":2}}\n\n'
        ).encode("utf-8")

        requests: list[Any] = []
        refresh_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            requests.append(req)
            if req.full_url == self.settings["claude_token_url"]:
                refresh_payloads.append(json.loads(req.data.decode("utf-8")))
                return _FakeHTTPResponse(
                    json.dumps(
                        {
                            "access_token": "sk-ant-oat01-refreshed",
                            "refresh_token": "sk-ant-ort01-refreshed",
                            "expires_in": 28800,
                            "account": {"uuid": "acct-refreshed"},
                        }
                    ).encode("utf-8")
                )
            if len(requests) == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(b"expired"),
                )
            return _FakeHTTPResponse(sse_ok)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            out_text, _ = model.generate([Message(role="user", content="hi")], [])
        self.assertEqual(out_text, "ok")
        self.assertEqual(
            refresh_payloads,
            [
                {
                    "grant_type": "refresh_token",
                    "refresh_token": "ref-initial",
                    "client_id": self.settings["claude_client_id"],
                }
            ],
        )
        stored = get_auth_record(self.global_dir, "claude")
        assert stored is not None
        self.assertEqual(stored["access_token"], "sk-ant-oat01-refreshed")
        self.assertEqual(stored["refresh_token"], "sk-ant-ort01-refreshed")
        self.assertEqual(stored["account_id"], "acct-refreshed")

        empty_dir = self.temp_dir / "empty_global"
        empty_dir.mkdir()
        unauth_model = ClaudeMessagesModel(
            connection=Connection(provider="claude", model="claude-sonnet-5-5"),
            settings=self.settings,
            global_dir=empty_dir,
        )
        with self.assertRaises(RuntimeError):
            unauth_model.generate([Message(role="user", content="hi")], [])

    def test_auth_flow_parsing_state_mismatch_and_cache_invalidation(self) -> None:
        parse = _CLAUDE_MOD._parse_callback_input
        self.assertEqual(parse("CODE#STATE", "fallback"), ("CODE", "STATE"))
        self.assertEqual(
            parse(
                "https://platform.claude.com/oauth/code/callback?code=abc&state=xyz",
                "fallback",
            ),
            ("abc", "xyz"),
        )
        self.assertEqual(parse("code=abc&state=xyz", "fallback"), ("abc", "xyz"))
        self.assertEqual(parse("justacode", "fallback"), ("justacode", "fallback"))
        with self.assertRaises(RuntimeError):
            parse("https://example.com/callback?error=access_denied", "fallback")
        with self.assertRaises(RuntimeError):
            parse("https://example.com/callback?no_code=1", "fallback")
        with self.assertRaises(RuntimeError):
            parse("", "fallback")

        flow = ClaudeAuthFlow(self.settings)
        with (
            patch("webbrowser.open"),
            self.assertRaisesRegex(RuntimeError, "OAuth state mismatch"),
        ):
            flow.login(
                global_dir=self.global_dir,
                prompt_fn=lambda _: "code#wrong",
            )

        cache_file = self.global_dir / "cache" / "claude_models.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text('{"models":[]}', encoding="utf-8")

        seen: dict[str, str] = {}
        exchange: dict[str, Any] = {}

        def fake_open(url: str) -> bool:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            seen["url"] = url
            seen["state"] = query["state"][0]
            return True

        def fake_post(
            url: str, payload: dict[str, Any], *, timeout_s: float, user_agent: str
        ) -> dict[str, Any]:
            exchange["url"] = url
            exchange["payload"] = payload
            exchange["timeout_s"] = timeout_s
            exchange["user_agent"] = user_agent
            return {
                "access_token": "sk-ant-oat01-login",
                "refresh_token": "sk-ant-ort01-login",
                "expires_in": 28800,
                "account": {"uuid": "acct-login", "email_address": "user@example.com"},
                "organization": {"uuid": "org-login"},
                "scope": "org:create_api_key user:profile user:inference",
            }

        with (
            patch("webbrowser.open", side_effect=fake_open),
            patch.object(_CLAUDE_MOD, "_post_json", side_effect=fake_post),
        ):
            record = flow.login(
                global_dir=self.global_dir,
                prompt_fn=lambda _: f"good-code#{seen['state']}",
            )

        self.assertEqual(record["type"], AUTH_TYPE_OAUTH)
        self.assertEqual(record["access_token"], "sk-ant-oat01-login")
        self.assertEqual(record["refresh_token"], "sk-ant-ort01-login")
        self.assertEqual(record["account_id"], "acct-login")
        self.assertEqual(record["account_email"], "user@example.com")
        self.assertEqual(record["organization_id"], "org-login")
        self.assertEqual(record["scope"], "org:create_api_key user:profile user:inference")
        self.assertEqual(
            record["message"],
            "Authenticated Claude subscription (account: user@example.com).",
        )
        self.assertGreater(record["expires_at"], int(time.time()))
        self.assertEqual(exchange["url"], self.settings["claude_token_url"])
        self.assertEqual(exchange["payload"]["grant_type"], "authorization_code")
        self.assertEqual(exchange["payload"]["code"], "good-code")
        self.assertEqual(exchange["payload"]["state"], seen["state"])
        self.assertEqual(exchange["payload"]["client_id"], self.settings["claude_client_id"])
        self.assertEqual(exchange["payload"]["redirect_uri"], self.settings["claude_redirect_uri"])
        self.assertIn("code_verifier", exchange["payload"])
        self.assertEqual(exchange["user_agent"], self.settings["claude_token_user_agent"])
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
            'data: {"type":"message_start","message":{"usage":{"input_tokens":1}}}\n\n'
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
            'data: {"type":"message_delta","usage":{"output_tokens":1}}\n\n'
        ).encode("utf-8")
        cancel_event = threading.Event()
        model.set_deadline(time.time() + 30.0)
        model.set_cancel_probe(cancel_event.is_set)
        with patch.object(
            _CLAUDE_MOD, "open_http_request", return_value=_FakeHTTPResponse(sse_ok)
        ) as mock_open:
            text, _ = model.generate([Message(role="user", content="hi")], [])
        self.assertEqual(text, "hi")
        mock_open.assert_called_once()
        _, kwargs = mock_open.call_args
        self.assertIsNotNone(kwargs["cancel_probe"])
        self.assertEqual(kwargs["deadline"], model._deadline)

        # Cancelled probe raises ModelCancelledError before/during request.
        cancel_event.set()
        with self.assertRaises(ModelCancelledError):
            model.generate([Message(role="user", content="hi")], [])


if __name__ == "__main__":
    unittest.main()
