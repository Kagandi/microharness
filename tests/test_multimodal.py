from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from core.code_mode import _ToolBridgeDispatcher
from core.defaults import load_defaults
from core.discovery import discover_workspace_files, extract_inline_image_paths
from core.harness import Harness
from core.interactive import SKIP, TURN, CommandContext, CommandRouter, NullUI
from core.loop import AgentLoop
from core.memory import COMPACTION_BRIDGE_CONTENT, COMPACTION_SUMMARY_HEADER, Memory
from core.model import HttpChatModel, MockModel
from core.providers import (
    build_model_from_spec,
    load_builtin_providers,
    resolve_connection,
)
from core.session import find_recent_sessions
from core.tools import ToolRegistry
from core.tracer import Tracer
from core.tui import CursesTUI, TUIState
from core.tui_session import replay_messages
from core.types import (
    ALLOWED_IMAGE_MIME_TYPES,
    DEFAULT_IMAGE_TOKEN_ESTIMATE,
    DEFAULT_MAX_IMAGE_BYTES,
    Message,
    StepTrace,
    Task,
    ToolCall,
    ToolOutput,
    ToolResult,
    build_image_data_uri,
    build_image_part_from_base64,
    build_multimodal_content,
    decode_base64_image,
    describe_image_part,
    extract_text,
    load_image_file,
    normalize_content_parts,
    normalize_image_mime_type,
    parse_image_data_uri,
    read_clipboard_image,
    render_content_text,
    sniff_image_mime_type,
)
from main import main as cli_main
from plugins.mcp import (
    McpBoundTool,
    McpCallTool,
    McpToolDescriptor,
    McpToolProvider,
    _format_mcp_call_result,
)

_PNG_HEADER = b"\x89PNG\r\n\x1a\n"
_SAMPLE_PNG_BYTES = _PNG_HEADER + b"IHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
_SAMPLE_PNG_B64 = base64.b64encode(_SAMPLE_PNG_BYTES).decode("ascii")
_SAMPLE_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
_SAMPLE_JPEG_B64 = base64.b64encode(_SAMPLE_JPEG_BYTES).decode("ascii")
_SAMPLE_GIF_BYTES = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
_SAMPLE_WEBP_BYTES = b"RIFF\x14\x00\x00\x00WEBPVP8 \x08\x00\x00\x00\x00\x00\x00\x00"


class TestImageHelpersAndMessageTypes(unittest.TestCase):
    def test_defaults_define_declarative_image_limits(self):
        defaults = load_defaults()
        self.assertEqual(defaults["supports_vision"], False)
        self.assertEqual(defaults["max_image_bytes"], DEFAULT_MAX_IMAGE_BYTES)
        self.assertEqual(defaults["image_token_estimate"], DEFAULT_IMAGE_TOKEN_ESTIMATE)
        self.assertEqual(
            frozenset(defaults["allowed_image_mime_types"]),
            ALLOWED_IMAGE_MIME_TYPES,
        )

    def test_sniff_image_mime_type_supports_png_jpeg_gif_webp_and_rejects_unknown(self):
        self.assertEqual(sniff_image_mime_type(_SAMPLE_PNG_BYTES), "image/png")
        self.assertEqual(sniff_image_mime_type(_SAMPLE_JPEG_BYTES), "image/jpeg")
        self.assertEqual(sniff_image_mime_type(_SAMPLE_GIF_BYTES), "image/gif")
        self.assertEqual(sniff_image_mime_type(b"GIF87a..."), "image/gif")
        self.assertEqual(sniff_image_mime_type(_SAMPLE_WEBP_BYTES), "image/webp")
        self.assertIsNone(sniff_image_mime_type(b"<svg></svg>"))
        self.assertIsNone(sniff_image_mime_type(b"plain text"))

    def test_normalize_image_mime_type_and_rejects_disallowed(self):
        self.assertEqual(normalize_image_mime_type("image/jpg"), "image/jpeg")
        self.assertEqual(normalize_image_mime_type("IMAGE/PNG; charset=utf-8"), "image/png")
        for bad in ("image/svg+xml", "text/plain", "application/pdf", ""):
            with self.assertRaises(ValueError):
                normalize_image_mime_type(bad)

    def test_decode_base64_image_handles_whitespace_data_uri_and_wildcard(self):
        spaced = f"  {_SAMPLE_PNG_B64[:8]}\n{_SAMPLE_PNG_B64[8:]}  "
        raw, mime, clean = decode_base64_image(spaced, "image/png")
        self.assertEqual(raw, _SAMPLE_PNG_BYTES)
        self.assertEqual(mime, "image/png")
        self.assertEqual(clean, _SAMPLE_PNG_B64)

        uri = f"data:image/jpg;base64,{_SAMPLE_JPEG_B64}"
        raw2, mime2, clean2 = decode_base64_image(uri)
        self.assertEqual(raw2, _SAMPLE_JPEG_BYTES)
        self.assertEqual(mime2, "image/jpeg")
        self.assertEqual(clean2, _SAMPLE_JPEG_B64)

        raw3, mime3, _ = decode_base64_image(_SAMPLE_PNG_B64, "image/*")
        self.assertEqual(raw3, _SAMPLE_PNG_BYTES)
        self.assertEqual(mime3, "image/png")

    def test_decode_base64_image_rejects_invalid_and_oversized_payloads(self):
        with self.assertRaises(ValueError):
            decode_base64_image("", "image/png")
        with self.assertRaises(ValueError):
            decode_base64_image("not!valid!base64", "image/png")
        with self.assertRaises(ValueError):
            decode_base64_image("data:image/png,hello", "image/png")
        with self.assertRaises(ValueError):
            decode_base64_image(base64.b64encode(b"not-an-image").decode("ascii"), "image/*")
        with self.assertRaises(ValueError):
            decode_base64_image(_SAMPLE_PNG_B64, "image/svg+xml")
        with self.assertRaises(ValueError):
            decode_base64_image(_SAMPLE_PNG_B64, "image/png", max_bytes=8)

    def test_parse_and_build_image_data_uri(self):
        self.assertIsNone(parse_image_data_uri("https://example.com/a.png"))
        uri = build_image_data_uri(_SAMPLE_PNG_B64, "image/png")
        self.assertEqual(uri, f"data:image/png;base64,{_SAMPLE_PNG_B64}")
        parsed = parse_image_data_uri(uri)
        self.assertEqual(parsed, ("image/png", _SAMPLE_PNG_B64, len(_SAMPLE_PNG_BYTES)))

    def test_load_image_file_validation_and_negative_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_path = tmp_dir / "shot.png"
            png_path.write_bytes(_SAMPLE_PNG_BYTES)
            part = load_image_file(png_path, detail="high")
            self.assertEqual(
                part,
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{_SAMPLE_PNG_B64}",
                        "detail": "high",
                    },
                },
            )

            txt_path = tmp_dir / "fake.png"
            txt_path.write_text("not an image", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_image_file(txt_path)

            empty_path = tmp_dir / "empty.png"
            empty_path.write_bytes(b"")
            with self.assertRaises(ValueError):
                load_image_file(empty_path)

            with self.assertRaises(ValueError):
                load_image_file(png_path, max_bytes=8)

            with self.assertRaises(FileNotFoundError):
                load_image_file(tmp_dir / "missing.png")

    def test_message_multimodal_round_trip_and_invalid_url_rejection(self):
        img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
        msg = Message(
            role="user",
            content=[
                {"type": "text", "text": "Inspect this"},
                img_part,
                {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
            ],
        )
        serialized = msg.to_dict()
        restored = Message.from_dict(serialized)
        self.assertEqual(restored, msg)
        self.assertEqual(restored.to_dict(), serialized)
        self.assertEqual(extract_text(restored.content), "Inspect this")

        mcp_msg = Message.from_dict(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "From MCP"},
                    {"type": "image", "data": _SAMPLE_JPEG_B64, "mimeType": "image/jpg"},
                ],
            }
        )
        self.assertEqual(
            mcp_msg.content,
            [
                {"type": "text", "text": "From MCP"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_SAMPLE_JPEG_B64}"},
                },
            ],
        )

        for bad_url in ("javascript:alert(1)", "file:///etc/passwd", ""):
            with self.assertRaises(ValueError):
                Message.from_dict(
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": bad_url}}],
                    }
                )

    def test_tool_output_and_tool_result_serialization(self):
        img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
        out = ToolOutput("Captured\n[image: image/png, 25 B]", images=[img_part])
        self.assertIsInstance(out, str)
        self.assertEqual(out, "Captured\n[image: image/png, 25 B]")
        self.assertEqual(len(out.images), 1)

        tr_plain = ToolResult(call_id="c1", output="ok")
        self.assertEqual(
            tr_plain.to_dict(),
            {
                "call_id": "c1",
                "output": "ok",
                "exit_code": 0,
                "was_truncated": False,
                "raw_log_path": None,
            },
        )

        tr_img = ToolResult(
            call_id="c2",
            output=f"inline data:image/png;base64,{'A' * 80}",
            images=[img_part],
        )
        tr_dict = tr_img.to_dict()
        self.assertEqual(tr_dict["call_id"], "c2")
        self.assertNotIn("A" * 80, json.dumps(tr_dict))
        self.assertEqual(
            tr_dict["images"],
            [
                {
                    "type": "image_url",
                    "mime_type": "image/png",
                    "size_bytes": len(_SAMPLE_PNG_BYTES),
                }
            ],
        )

    def test_normalize_content_parts_and_describe_image_part(self):
        parts = normalize_content_parts(["hello", {"type": "text", "text": "world"}])
        self.assertEqual(
            parts, [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
        )
        big_b64 = base64.b64encode(_PNG_HEADER + b"X" * 2048).decode("ascii")
        desc = describe_image_part(build_image_part_from_base64(big_b64, "image/png"))
        self.assertEqual(desc, "[image: image/png, 2.0 KB]")
        self.assertEqual(
            render_content_text(
                [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ]
            ),
            "Look\n[image: https://example.com/a.png]",
        )


class TestMultimodalMemory(unittest.TestCase):
    def test_image_token_estimation_uses_fixed_budget_not_base64_length(self):
        large_bytes = _PNG_HEADER + b"Z" * 150_000
        large_b64 = base64.b64encode(large_bytes).decode("ascii")
        img_part = build_image_part_from_base64(large_b64, "image/png")

        mem = Memory(
            system_prompt="SYS",
            user_prompt=build_multimodal_content("Check image", [img_part]),
        )
        tokens = mem.raw_estimated_tokens()
        # "SYS" (3) + "Check image" (11) + 1 image (DEFAULT_IMAGE_TOKEN_ESTIMATE * 4)
        expected = (3 + 11 + DEFAULT_IMAGE_TOKEN_ESTIMATE * 4) // 4
        self.assertEqual(tokens, expected)

    def test_compaction_with_multimodal_turns_never_leaks_base64(self):
        large_bytes = _PNG_HEADER + b"Q" * 16_000
        large_b64 = base64.b64encode(large_bytes).decode("ascii")
        img_part = build_image_part_from_base64(large_b64, "image/png")

        mem = Memory(
            system_prompt="SYS",
            user_prompt=build_multimodal_content("Initial task", [img_part]),
            max_context_tokens=40,
            keep_recent_turns=1,
        )
        mem.add_assistant([{"type": "text", "text": "<thinking>secret</thinking>Saw initial"}])
        mem.add_user(build_multimodal_content("Followup screenshot", [img_part]))
        mem.add_assistant(
            "Working on it", [ToolCall(id="c1", name="mcp_call", arguments={"tool": "shot"})]
        )
        mem.add_tool_result(
            ToolResult(call_id="c1", output="Screenshot [image: image/png, 15.6 KB]")
        )
        mem.add_tool_images([img_part], sources=["mcp_call (c1)"])
        mem.add_assistant("Final recent reply")

        compacted = mem.compact_if_needed(force=True)
        self.assertTrue(compacted)
        self.assertEqual(mem.messages[0].content, "SYS")
        self.assertEqual(
            mem.messages[1].content, build_multimodal_content("Initial task", [img_part])
        )
        self.assertEqual(mem.messages[2].role, "assistant")
        self.assertEqual(mem.messages[2].content, COMPACTION_BRIDGE_CONTENT)
        self.assertEqual(mem.messages[3].role, "user")
        summary = mem.messages[3].content
        self.assertIsInstance(summary, str)
        assert isinstance(summary, str)
        self.assertTrue(summary.startswith(COMPACTION_SUMMARY_HEADER))
        self.assertIn("[image: image/png, 15.6 KB]", summary)
        self.assertNotIn(large_b64[:64], summary)
        self.assertEqual(mem.messages[-1].content, "Final recent reply")


class TestVisionCapabilitiesAndModelSerialization(unittest.TestCase):
    def test_builtin_providers_declare_supports_vision(self):
        registry = load_builtin_providers()
        self.assertEqual(registry["openai"]["supports_vision"], True)
        self.assertEqual(registry["anthropic"]["supports_vision"], True)
        self.assertEqual(registry["google-ai-studio"]["supports_vision"], True)
        self.assertEqual(registry["openrouter"]["supports_vision"], True)
        self.assertEqual(registry["vercel"]["supports_vision"], True)
        self.assertEqual(registry["bedrock"]["supports_vision"], True)
        self.assertEqual(registry["deepseek"]["supports_vision"], False)
        self.assertEqual(registry["ollama"]["supports_vision"], False)
        self.assertEqual(registry["lmstudio"]["supports_vision"], False)
        self.assertEqual(registry["vllm"]["supports_vision"], False)
        self.assertEqual(registry["llamacpp"]["supports_vision"], False)
        self.assertEqual(registry["local"]["supports_vision"], False)
        self.assertEqual(registry["groq"]["supports_vision"], False)

    def test_resolve_connection_and_build_model_vision_override_precedence(self):
        registry = load_builtin_providers()
        # Local provider defaults to non-vision
        conn_local = resolve_connection("lmstudio", {}, registry=registry)
        self.assertEqual(conn_local.supports_vision, False)

        # Model alias can opt into vision on a non-vision provider
        cfg = {
            "models": {
                "local-vl": {
                    "model": "qwen2.5-vl-7b",
                    "provider": "lmstudio",
                    "supports_vision": True,
                }
            }
        }
        model_vl = build_model_from_spec("local-vl", config=cfg, registry=registry)
        assert isinstance(model_vl, HttpChatModel)
        self.assertEqual(model_vl.supports_vision, True)

        # Direct spec dict overrides config/provider defaults
        cfg_global = {"supports_vision": True}
        conn_override = resolve_connection(
            {"model": "gpt-4o", "provider": "openai", "supports_vision": False},
            config=cfg_global,
            registry=registry,
        )
        self.assertEqual(conn_override.supports_vision, False)

    def test_http_chat_model_payload_vision_vs_non_vision_fallback(self):
        img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
        messages = [
            Message(role="system", content="Be helpful"),
            Message(role="user", content=build_multimodal_content("Describe", [img_part])),
        ]

        vision_model = HttpChatModel(
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key="sk-test",
        )
        self.assertEqual(vision_model.supports_vision, True)
        vision_payload = vision_model._build_payload(messages, [])
        self.assertEqual(
            vision_payload["messages"][1],
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                    },
                ],
            },
        )

        text_model = HttpChatModel(
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key="sk-test",
        )
        self.assertEqual(text_model.supports_vision, False)
        text_payload = text_model._build_payload(messages, [])
        self.assertEqual(
            text_payload["messages"][1],
            {
                "role": "user",
                "content": f"Describe\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
            },
        )
        self.assertNotIn("image_url", json.dumps(text_payload))

    def test_http_chat_model_hoists_direct_tool_role_images_after_contiguous_tools(self):
        img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
        vision_model = HttpChatModel(
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key="sk-test",
            supports_vision=True,
        )
        messages = [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="shot", arguments={}),
                    ToolCall(id="c2", name="echo", arguments={}),
                ],
            ),
            Message(
                role="tool", content=[{"type": "text", "text": "Shot"}, img_part], tool_call_id="c1"
            ),
            Message(role="tool", content="Echo ok", tool_call_id="c2"),
        ]
        payload = vision_model._build_payload(messages, [])
        roles = [m["role"] for m in payload["messages"]]
        self.assertEqual(roles, ["assistant", "tool", "tool", "user"])
        self.assertEqual(
            payload["messages"][1]["content"],
            f"Shot\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
        )
        self.assertEqual(payload["messages"][3]["content"][1], img_part)

    def test_http_chat_model_anthropic_cache_control_with_multimodal_system(self):
        model = HttpChatModel(
            base_url="https://api.anthropic.com/v1",
            model="claude-5.5-sonnet",
            api_key="sk-ant",
            cache_ttl="5m",
            cache_strategy="anthropic_block",
            supports_vision=True,
        )
        payload = model._build_payload(
            [Message(role="system", content=[{"type": "text", "text": "System"}])],
            [],
        )
        self.assertEqual(
            payload["messages"][0]["content"],
            [{"type": "text", "text": "System", "cache_control": {"type": "ephemeral"}}],
        )


class TestMcpImagePassthroughAndLoop(unittest.TestCase):
    def test_format_mcp_call_result_valid_image_and_resource_blob(self):
        code, out = _format_mcp_call_result(
            {
                "content": [
                    {"type": "text", "text": "Page captured"},
                    {"type": "image", "data": _SAMPLE_PNG_B64, "mimeType": "image/png"},
                ],
                "isError": False,
            }
        )
        self.assertEqual(code, 0)
        self.assertIsInstance(out, ToolOutput)
        self.assertIsInstance(out, str)
        self.assertEqual(out, f"Page captured\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]")
        assert isinstance(out, ToolOutput)
        self.assertEqual(
            list(out.images),
            [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                }
            ],
        )

        # Embedded image resource blob
        code_res, out_res = _format_mcp_call_result(
            {
                "content": [
                    {
                        "type": "resource",
                        "resource": {
                            "uri": "file:///shot.jpg",
                            "mimeType": "image/jpg",
                            "blob": _SAMPLE_JPEG_B64,
                        },
                    }
                ]
            }
        )
        self.assertEqual(code_res, 0)
        assert isinstance(out_res, ToolOutput)
        self.assertEqual(
            list(out_res.images),
            [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_SAMPLE_JPEG_B64}"},
                }
            ],
        )

    def test_format_mcp_call_result_degrades_invalid_or_oversized_images(self):
        # Unsupported MIME
        code_mime, out_mime = _format_mcp_call_result(
            {"content": [{"type": "image", "data": _SAMPLE_PNG_B64, "mimeType": "image/svg+xml"}]}
        )
        self.assertEqual(code_mime, 0)
        self.assertNotIsInstance(out_mime, ToolOutput)
        self.assertIn("[image omitted:", out_mime)

        # Invalid base64
        code_b64, out_b64 = _format_mcp_call_result(
            {"content": [{"type": "image", "data": "bad!b64", "mimeType": "image/png"}]}
        )
        self.assertEqual(code_b64, 0)
        self.assertNotIsInstance(out_b64, ToolOutput)
        self.assertIn("[image omitted:", out_b64)

        # Oversized image
        huge_bytes = _PNG_HEADER + b"A" * (DEFAULT_MAX_IMAGE_BYTES + 32)
        huge_b64 = base64.b64encode(huge_bytes).decode("ascii")
        code_big, out_big = _format_mcp_call_result(
            {"content": [{"type": "image", "data": huge_b64, "mimeType": "image/png"}]}
        )
        self.assertEqual(code_big, 0)
        self.assertNotIsInstance(out_big, ToolOutput)
        self.assertIn("[image omitted:", out_big)
        self.assertNotIn(huge_b64[:40], out_big)

    def test_agent_loop_forwards_parallel_tool_images_after_all_tool_messages(self):
        class ScreenshotTool:
            name = "take_screenshot"
            parallel_safe = True
            description = "Take screenshot"
            parameters = {"type": "object", "properties": {}}

            def execute(self) -> tuple[int, str]:
                return _format_mcp_call_result(
                    {
                        "content": [
                            {"type": "text", "text": "Captured view"},
                            {"type": "image", "data": _SAMPLE_PNG_B64, "mimeType": "image/png"},
                        ]
                    }
                )

        class PingTool:
            name = "ping"
            parallel_safe = True
            description = "Ping"
            parameters = {"type": "object", "properties": {}}

            def execute(self) -> tuple[int, str]:
                return 0, "pong"

        model = HttpChatModel(
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key="sk-test",
        )
        seen_payloads: list[dict[str, Any]] = []
        responses = [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "take_screenshot", "arguments": "{}"},
                                },
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                },
                            ],
                        }
                    }
                ],
                "usage": {},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "I see the screenshot."}}],
                "usage": {},
            },
        ]

        def fake_send(payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
            seen_payloads.append(payload)
            return responses[len(seen_payloads) - 1]

        model._send_request = fake_send  # type: ignore[method-assign]
        memory = Memory(system_prompt="SYS", user_prompt="Check UI")
        registry = ToolRegistry(env=MagicMock())
        registry.register(ScreenshotTool())
        registry.register(PingTool())
        loop = AgentLoop(model=model, memory=memory, tools=registry)

        done1, trace1 = loop.step(1)
        self.assertFalse(done1)
        self.assertEqual(
            trace1.tool_results[0]["output"],
            f"Captured view\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
        )
        self.assertEqual(
            [m.role for m in memory.get_messages()],
            ["system", "user", "assistant", "tool", "tool", "user"],
        )

        # code_mode bridge sees only clean text output
        dispatcher = _ToolBridgeDispatcher(lambda: registry)
        status, bridge_res = dispatcher.dispatch_action(
            "tools/call", {"name": "take_screenshot", "arguments": {}}
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            bridge_res,
            {
                "exit_code": 0,
                "output": f"Captured view\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
            },
        )

        done2, _ = loop.step(2)
        self.assertTrue(done2)
        sent_roles = [m["role"] for m in seen_payloads[1]["messages"]]
        self.assertEqual(sent_roles, ["system", "user", "assistant", "tool", "tool", "user"])
        self.assertEqual(
            seen_payloads[1]["messages"][3]["content"],
            f"Captured view\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
        )
        self.assertEqual(
            seen_payloads[1]["messages"][5]["content"],
            [
                {"type": "text", "text": "Image(s) returned by tool call(s): take_screenshot (c1)"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                },
            ],
        )

    def test_mcp_call_and_bound_tool_passthrough_and_non_vision_stream_fallback(self):
        provider = McpToolProvider(servers={})
        fake_conn = MagicMock()
        fake_conn.config = MagicMock(transport="stdio")
        fake_conn.tools = {
            "screenshot": McpToolDescriptor(
                server="browser",
                name="screenshot",
                description="Capture browser viewport",
                input_schema={"type": "object", "properties": {}},
                read_only=True,
            )
        }
        fake_conn.call_tool.return_value = _format_mcp_call_result(
            {
                "content": [
                    {"type": "text", "text": "Viewport ready"},
                    {"type": "image", "data": _SAMPLE_PNG_B64, "mimeType": "image/png"},
                ]
            }
        )
        provider.connections["browser"] = fake_conn

        mcp_call = McpCallTool(provider)
        mcp_bound = McpBoundTool(
            provider,
            fake_conn.tools["screenshot"],
            requires_network=False,
        )

        registry = ToolRegistry(env=MagicMock())
        registry.register(mcp_call)
        registry.register(mcp_bound)

        res_call = registry.dispatch(
            ToolCall(
                id="call_mcp_1",
                name="mcp_call",
                arguments={"server": "browser", "tool": "screenshot"},
            ),
            step_index=1,
        )
        self.assertEqual(res_call.exit_code, 0)
        self.assertEqual(
            res_call.output,
            f"Viewport ready\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
        )
        self.assertEqual(
            res_call.images,
            [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                }
            ],
        )

        res_bound = registry.dispatch(
            ToolCall(id="call_mcp_2", name="mcp__browser__screenshot", arguments={}),
            step_index=2,
        )
        self.assertEqual(res_bound.images, res_call.images)

        # Verify non-vision model degrades the follow-up user image message in streaming mode too
        non_vision = HttpChatModel(
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key="sk-test",
            supports_streaming=False,
        )
        mem = Memory(system_prompt="SYS", user_prompt="Go")
        mem.add_assistant("", [ToolCall(id="call_mcp_1", name="mcp_call", arguments={})])
        mem.add_tool_result(res_call)
        mem.add_tool_images(res_call.images, sources=["mcp_call (call_mcp_1)"])

        captured: list[dict[str, Any]] = []

        def fake_send(payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
            captured.append(payload)
            return {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": {}}

        non_vision._send_request = fake_send  # type: ignore[method-assign]
        text, _ = non_vision.generate_stream(mem.get_messages(), [])
        self.assertEqual(text, "ok")
        self.assertEqual(
            captured[0]["messages"][-1],
            {
                "role": "user",
                "content": (
                    "Image(s) returned by tool call(s): mcp_call (call_mcp_1)\n"
                    f"[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]"
                ),
            },
        )
        self.assertNotIn("image_url", json.dumps(captured[0]))


class TestTracerSessionAndCliImages(unittest.TestCase):
    def test_tracer_and_session_strip_base64_and_replay_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_001"
            img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
            task = Task(id="img_task", instruction="Inspect screenshot", images=[img_part])
            tracer = Tracer(task=task, output_dir=run_dir, verbose=False)

            step = StepTrace(
                step_index=1,
                prompt_messages=[
                    {"role": "system", "content": "SYS"},
                    {"role": "user", "content": [{"type": "text", "text": "Inspect"}, img_part]},
                ],
                model_response={"content": "Looks good", "tool_calls": []},
                tool_results=[
                    ToolResult(
                        call_id="c1",
                        output=f"Shot\n[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]",
                        images=[img_part],
                    ).to_dict()
                ],
            )
            tracer.record_step(step)
            json_path, md_path = tracer.finalize(finish_reason="completed")

            jsonl_raw = (run_dir / "trajectory.jsonl").read_text(encoding="utf-8")
            trace_raw = json_path.read_text(encoding="utf-8")
            md_raw = md_path.read_text(encoding="utf-8")

            self.assertNotIn(_SAMPLE_PNG_B64, jsonl_raw)
            self.assertNotIn(_SAMPLE_PNG_B64, trace_raw)
            self.assertNotIn(_SAMPLE_PNG_B64, md_raw)
            self.assertIn(f"[image: image/png, {len(_SAMPLE_PNG_BYTES)} B]", trace_raw)

            # Session listing preview renders cleanly
            sessions = find_recent_sessions(Path(tmp))
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["preview"], "Inspect screenshot")

            # TUI replay handles multimodal Message safely
            tui_state = TUIState()
            replay_messages(
                tui_state,
                [
                    Message(role="user", content=[{"type": "text", "text": "Inspect"}, img_part]),
                    Message(role="assistant", content=[{"type": "text", "text": "Done"}]),
                ],
            )
            rendered_lines = [line.text for line in tui_state.lines]
            self.assertIn(f"  [image: image/png, {len(_SAMPLE_PNG_BYTES)} B]", rendered_lines)
            self.assertIn("Done", rendered_lines)

    def test_harness_run_attaches_task_images_to_initial_user_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")
            seen_messages: list[list[Message]] = []

            class CapturingModel(MockModel):
                def generate(
                    self, messages: list[Message], tools: list[dict[str, Any]]
                ) -> tuple[str, list[ToolCall]]:
                    seen_messages.append(list(messages))
                    return super().generate(messages, tools)

            harness = Harness(
                model=CapturingModel([("Analyzed image.", [])]),
                runs_dir=Path(tmp),
                sandbox=True,
                verbose=False,
                enable_plugins=False,
            )
            result = harness.run(
                Task(id="vision_demo", instruction="What is in this image?", images=[img_part])
            )
            self.assertTrue(result.passed)
            self.assertEqual(
                seen_messages[0][1].content,
                [
                    {"type": "text", "text": "What is in this image?"},
                    img_part,
                ],
            )

    def test_cli_image_flag_batch_and_invalid_path_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_path = tmp_dir / "ui.png"
            png_path.write_bytes(_SAMPLE_PNG_BYTES)
            runs_dir = tmp_dir / "runs"

            seen_payloads: list[dict[str, Any]] = []

            class FakeResponse:
                def __init__(self, body: dict[str, Any]):
                    self._body = json.dumps(body).encode("utf-8")

                def read(self) -> bytes:
                    return self._body

                def __enter__(self) -> FakeResponse:
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            def fake_urlopen(req: Any, timeout: float | None = None) -> FakeResponse:
                seen_payloads.append(json.loads(req.data.decode("utf-8")))
                return FakeResponse(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_fin",
                                            "type": "function",
                                            "function": {
                                                "name": "finish",
                                                "arguments": '{"summary": "Looked at image"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {},
                    }
                )

            with (
                patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test"}, clear=True),
                patch("urllib.request.urlopen", side_effect=fake_urlopen),
            ):
                cli_main(
                    [
                        "Describe the screenshot",
                        "--batch",
                        "--sandbox",
                        "--no-stream",
                        "--provider",
                        "openai",
                        "--model",
                        "gpt-4o",
                        "--runs-dir",
                        str(runs_dir),
                        "--global-dir",
                        str(tmp_dir / "global"),
                        "--image",
                        str(png_path),
                    ]
                )

            self.assertEqual(len(seen_payloads), 1)
            user_msg = seen_payloads[0]["messages"][1]
            self.assertEqual(user_msg["role"], "user")
            self.assertEqual(
                user_msg["content"],
                [
                    {"type": "text", "text": "Describe the screenshot"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                    },
                ],
            )

            # Negative: invalid image file exits non-zero cleanly
            with self.assertRaises(SystemExit) as cm:
                cli_main(
                    [
                        "Describe",
                        "--batch",
                        "--sandbox",
                        "--runs-dir",
                        str(runs_dir),
                        "--global-dir",
                        str(tmp_dir / "global"),
                        "--image",
                        str(tmp_dir / "nonexistent.png"),
                    ]
                )
            self.assertEqual(cm.exception.code, 1)


class TestTuiImageTaggingAndPasting(unittest.TestCase):
    def test_workspace_discovery_and_tui_autocomplete_label_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "app.py").write_text("print('ok')\n", encoding="utf-8")
            (ws / "shot.png").write_bytes(_SAMPLE_PNG_BYTES)

            self.assertEqual(discover_workspace_files(ws), ["app.py"])
            self.assertEqual(
                discover_workspace_files(ws, include_images=True), ["app.py", "shot.png"]
            )

            state = TUIState()
            state.set_workspace_files(discover_workspace_files(ws, include_images=True))
            state.input_buffer = "Inspect @"
            state.cursor_pos = len(state.input_buffer)
            self.assertEqual(
                state.get_matching_file_tags(),
                [("@app.py", "[file]"), ("@shot.png", "[image]")],
            )
            state.selected_command_idx = 1
            completed = state.complete_selected_file_tag()
            self.assertEqual(completed, "@shot.png")
            self.assertEqual(state.input_buffer, "Inspect @shot.png ")

    def test_command_router_at_tag_image_command_paste_and_inline_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "app.py").write_text("x = 1\n", encoding="utf-8")
            png_path = ws / "screen shot.png"
            png_path.write_bytes(_SAMPLE_PNG_BYTES)
            bad_png = ws / "corrupt.png"
            bad_png.write_text("not really a png", encoding="utf-8")
            outside_png = Path(tmp) / "outside.jpg"
            outside_png.write_bytes(_SAMPLE_JPEG_BYTES)

            memory = Memory(system_prompt="SYS", user_prompt="")
            state = TUIState()

            class RecordingUI(NullUI):
                def __init__(self) -> None:
                    self.errors: list[str] = []
                    self.infos: list[str] = []

                def error(self, text: str) -> None:
                    self.errors.append(text)

                def info(self, text: str) -> None:
                    self.infos.append(text)

                def success(self, text: str) -> None:
                    self.infos.append(text)

            ui = RecordingUI()
            router = CommandRouter(
                CommandContext(
                    harness=MagicMock(),
                    memory=memory,
                    ui=ui,
                    workspace=ws,
                    pending_images=state.pending_images,
                ),
                allow_bare_words=False,
            )

            # 1. /image attaches quoted path with spaces
            self.assertEqual(router.dispatch('/image "screen shot.png"'), SKIP)
            self.assertEqual(len(state.pending_images), 1)
            self.assertEqual(router.dispatch("/image"), SKIP)
            self.assertEqual(router.dispatch("/image clear"), SKIP)
            self.assertEqual(len(state.pending_images), 0)

            # 2. Negative: /image nonexistent or corrupt reports error without queuing
            self.assertEqual(router.dispatch("/image missing.png"), SKIP)
            self.assertEqual(len(state.pending_images), 0)
            self.assertTrue(ui.errors)
            ui.errors.clear()

            # 3. /paste attaches clipboard image via read_clipboard_image
            clip_part = build_image_part_from_base64(_SAMPLE_JPEG_B64, "image/jpeg")
            with patch(
                "core.interactive.read_clipboard_image",
                return_value=(clip_part, "clipboard (19 B)"),
            ):
                self.assertEqual(router.dispatch("/paste"), SKIP)
            self.assertEqual(len(state.pending_images), 1)

            # Submitting next prompt consumes pending_images + @app.py + @screen shot.png? (use non-spaced @shot2.png)
            shot2 = ws / "shot2.png"
            shot2.write_bytes(_SAMPLE_PNG_BYTES)
            action = router.dispatch("Check @app.py and @shot2.png please")
            self.assertEqual(action, TURN)
            self.assertEqual(len(state.pending_images), 0)
            user_msg = memory.messages[-1]
            self.assertEqual(user_msg.role, "user")
            self.assertIsInstance(user_msg.content, list)
            assert isinstance(user_msg.content, list)
            self.assertIn("[Attached File: @app.py]", user_msg.content[0]["text"])
            self.assertEqual(
                user_msg.content[1:],
                [
                    clip_part,
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                    },
                ],
            )

            # 4. Negative: @corrupt.png reports error instead of reading binary as UTF-8 text
            ui.errors.clear()
            self.assertEqual(router.dispatch("Check @corrupt.png"), TURN)
            self.assertTrue(any("@corrupt.png" in err for err in ui.errors))
            self.assertIsInstance(memory.messages[-1].content, str)

            # 5. Dragged/pasted absolute path in prompt attaches automatically
            self.assertEqual(router.dispatch(f"What is in '{outside_png}'?"), TURN)
            self.assertEqual(
                memory.messages[-1].content,
                [
                    {"type": "text", "text": f"What is in '{outside_png}'?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{_SAMPLE_JPEG_B64}"},
                    },
                ],
            )

            # 6. /new clears queued images
            self.assertEqual(router.dispatch("/image shot2.png"), SKIP)
            self.assertEqual(len(state.pending_images), 1)
            self.assertEqual(router.dispatch("/new"), SKIP)
            self.assertEqual(len(state.pending_images), 0)

    def test_extract_inline_image_paths_handles_escaped_spaces_and_linear_worst_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            spaced = Path(tmp) / "screen shot.png"
            spaced.write_bytes(_SAMPLE_PNG_BYTES)
            escaped = str(spaced).replace(" ", "\\ ")
            extracted = extract_inline_image_paths(f"Inspect {escaped} now")
            self.assertEqual(
                extracted,
                [
                    (
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                        },
                        "screen shot.png",
                    )
                ],
            )
            # Pathological ReDoS pattern completes immediately with no match
            self.assertEqual(extract_inline_image_paths(" /" + "\\!" * 5000), [])

    def test_curses_tui_ctrl_v_pastes_clipboard_image_and_falls_back_to_text(self):
        state = TUIState()
        tui = CursesTUI(state)
        clip_part = build_image_part_from_base64(_SAMPLE_PNG_B64, "image/png")

        with patch(
            "core.tui.runner.read_clipboard_image", return_value=(clip_part, "clipboard (25 B)")
        ):
            self.assertTrue(tui.handle_key("\x16", lambda _t: None))

        self.assertEqual(state.pending_images, [(clip_part, "clipboard (25 B)")])
        self.assertIn("📎 1 image", tui._status_parts())

        # When no image is on clipboard, Ctrl+V falls back to inserting clipboard text
        with (
            patch("core.tui.runner.read_clipboard_image", return_value=None),
            patch("core.tui.runner.read_clipboard_text", return_value="hello"),
        ):
            self.assertTrue(tui.handle_key(22, lambda _t: None))
        self.assertEqual(state.input_buffer, "hello")

    def test_read_clipboard_image_handles_copied_image_file_path_text_and_rejects_oversized(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "clip.png"
            png_path.write_bytes(_SAMPLE_PNG_BYTES)

            with (
                patch("core.types.sys.platform", "linux"),
                patch("core.types._read_linux_clipboard_image", return_value=None),
                patch("core.types.read_clipboard_text", return_value=f"'{png_path}'"),
            ):
                res = read_clipboard_image()
            self.assertIsNotNone(res)
            assert res is not None
            part, label = res
            self.assertEqual(
                part,
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_SAMPLE_PNG_B64}"},
                },
            )
            self.assertIn("clip.png", label)

            with (
                patch("core.types.sys.platform", "linux"),
                patch("core.types._read_linux_clipboard_image", return_value=None),
                patch("core.types.read_clipboard_text", return_value=f"'{png_path}'"),
            ):
                with self.assertRaises(ValueError):
                    read_clipboard_image(max_bytes=8)


if __name__ == "__main__":
    unittest.main()
