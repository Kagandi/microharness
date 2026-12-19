import copy
import json
import unittest
from typing import Any

from core.model import HttpChatModel
from core.providers import build_model_from_spec, resolve_connection
from core.types import Message, ToolCall

_PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _client(strategy, ttl, **kwargs):
    return HttpChatModel(
        base_url="http://localhost:1234/v1",
        model="test",
        cache_strategy=strategy,
        cache_ttl=ttl,
        **kwargs,
    )


def _count_key(obj: Any, target_key: str) -> int:
    if isinstance(obj, dict):
        count = 1 if target_key in obj else 0
        return count + sum(_count_key(v, target_key) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_key(item, target_key) for item in obj)
    return 0


class TestOpenAIBreakpointCache(unittest.TestCase):
    def test_breakpoint_present_exact_payload(self):
        m = _client("openai_breakpoint", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix the bug"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "System guidelines",
                                "prompt_cache_breakpoint": {"mode": "explicit"},
                            }
                        ],
                    },
                    {"role": "user", "content": "Fix the bug"},
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "auto",
            },
        )
        # Normalized "1h" enables the identical breakpoint (no TTL field on this endpoint).
        m_hour = _client("openai_breakpoint", "1h")
        payload_hour = m_hour._build_payload(messages, tools)
        self.assertEqual(payload_hour["messages"], payload["messages"])
        # Emits no cache headers.
        self.assertEqual(m._build_headers(), {"Content-Type": "application/json"})

    def test_breakpoint_absent_ttl_off(self):
        m = _client("openai_breakpoint", "off")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Hello"),
        ]
        payload = m._build_payload(messages, [])
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {"role": "system", "content": "System guidelines"},
                    {"role": "user", "content": "Hello"},
                ],
            },
        )
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(payload))

    def test_breakpoint_absent_no_system_message(self):
        m = _client("openai_breakpoint", "5m")
        messages = [Message(role="user", content="Hello")]
        payload = m._build_payload(messages, [])
        self.assertEqual(
            payload,
            {"model": "test", "messages": [{"role": "user", "content": "Hello"}]},
        )
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(payload))

    def test_breakpoint_absent_non_string_content(self):
        m = _client("openai_breakpoint", "5m")
        listed = [{"type": "text", "text": "hi"}]
        messages = [Message.from_dict({"role": "system", "content": listed})]
        payload = m._build_payload(messages, [])
        self.assertEqual(
            payload,
            {"model": "test", "messages": [{"role": "system", "content": listed}]},
        )
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(payload))

    def test_breakpoint_tools_payload_untouched(self):
        m = _client("openai_breakpoint", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Hello"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(payload["tools"], tools)
        dumped = json.dumps(payload["tools"])
        self.assertNotIn("prompt_cache_breakpoint", dumped)
        self.assertNotIn("cache_control", dumped)

    def test_breakpoint_does_not_mutate_input_message(self):
        m = _client("openai_breakpoint", "5m")
        system = Message(role="system", content="System guidelines")
        messages = [system, Message(role="user", content="Hello")]
        m._build_payload(messages, [])
        self.assertEqual(system.content, "System guidelines")
        self.assertIsInstance(system.content, str)

    def test_regression_anthropic_block_payload_unchanged(self):
        m = _client("anthropic_block", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix the bug"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "System guidelines",
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Fix the bug",
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                    },
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "bash"},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "tool_choice": "auto",
            },
        )
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(payload))

    def test_openai_breakpoint_default_keeps_multi_turn_system_only_for_bedrock_safety(self):
        m = _client("openai_breakpoint", "5m")
        self.assertEqual(m.cache_rolling_breakpoints, 0)
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
            ),
            Message(role="tool", content="file a", tool_call_id="c1"),
            Message(role="assistant", content="Checked."),
            Message(role="user", content="Turn 2"),
        ]
        tools = [{"type": "function", "function": {"name": "read_file"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(_count_key(payload, "prompt_cache_breakpoint"), 1)
        self.assertEqual(
            payload["messages"][0]["content"],
            [
                {
                    "type": "text",
                    "text": "System guidelines",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        )
        self.assertEqual(payload["messages"][1]["content"], "Turn 1")
        self.assertEqual(payload["messages"][3]["content"], "file a")
        self.assertEqual(payload["messages"][5]["content"], "Turn 2")
        self.assertEqual(payload["tools"], tools)

    def test_openai_breakpoint_opt_in_rolling_via_config_and_profile(self):
        conn = resolve_connection(
            "bedrock/us.openai.gpt-5.6-sol",
            config={"region": "us-east-1", "cache_rolling_breakpoints": 2},
        )
        self.assertEqual(conn.cache_strategy, "openai_breakpoint")
        self.assertEqual(conn.cache_rolling_breakpoints, 2)

        model = build_model_from_spec(
            "bedrock/us.openai.gpt-5.6-sol",
            config={
                "region": "us-east-1",
                "api_key": "bk-key",
                "cache_rolling_breakpoints": 2,
            },
            registry={
                "bedrock": {
                    "endpoint": "https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
                    "default_model": "us.openai.gpt-5.6-sol",
                    "cache_strategy": "openai_breakpoint",
                    "cache_rolling_breakpoints": 0,
                    "supports_vision": True,
                    "auth": {"scheme": "bearer"},
                }
            },
            cache_ttl="5m",
        )
        assert isinstance(model, HttpChatModel)
        self.assertEqual(model.cache_rolling_breakpoints, 2)
        self.assertEqual(model.cache_max_breakpoints, 4)

        user_parts = [
            {"type": "text", "text": "Inspect screenshot"},
            {"type": "image_url", "image_url": {"url": _PNG_DATA_URI}},
        ]
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"cmd": "ls"})],
            ),
            Message(role="tool", content="a.py\nb.py", tool_call_id="c1"),
            Message(role="assistant", content="Listed files."),
            Message(role="user", content=user_parts),
        ]
        before = copy.deepcopy(messages)
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = model._build_payload(messages, tools)

        # Static system (1) + last 2 rolling turn ends (tool idx 3, user idx 5) = 3 <= 4.
        self.assertEqual(_count_key(payload, "prompt_cache_breakpoint"), 3)
        self.assertEqual(_count_key(payload, "cache_control"), 0)
        self.assertEqual(payload["messages"][1]["content"], "Turn 1")
        self.assertEqual(
            payload["messages"][3]["content"],
            [
                {
                    "type": "text",
                    "text": "a.py\nb.py",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        )
        self.assertEqual(
            payload["messages"][5]["content"],
            [
                {
                    "type": "text",
                    "text": "Inspect screenshot",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
                {"type": "image_url", "image_url": {"url": _PNG_DATA_URI}},
            ],
        )
        # Tools remain untouched and input messages are never mutated.
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(messages, before)

        # cache_ttl="off" disables all breakpoints even when rolling is enabled.
        model.set_cache_ttl("off")
        payload_off = model._build_payload(messages, tools)
        self.assertEqual(_count_key(payload_off, "prompt_cache_breakpoint"), 0)

        # Rolling cap still respects cache_max_breakpoints=4 even with huge rolling setting.
        capped = _client(
            "openai_breakpoint",
            "1h",
            cache_rolling_breakpoints=6,
            cache_max_breakpoints=4,
        )
        many_turns = [Message(role="system", content="Sys")]
        for i in range(6):
            many_turns.append(Message(role="user", content=f"U{i}"))
            many_turns.append(Message(role="assistant", content=f"A{i}"))
        many_turns.append(Message(role="user", content="U6"))
        capped_payload = capped._build_payload(many_turns, tools)
        self.assertEqual(_count_key(capped_payload, "prompt_cache_breakpoint"), 4)
        self.assertEqual(capped_payload["tools"], tools)

    def test_regression_implicit_payload_unchanged(self):
        m = _client("implicit", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix the bug"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {"role": "system", "content": "System guidelines"},
                    {"role": "user", "content": "Fix the bug"},
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "auto",
            },
        )
        dumped = json.dumps(payload)
        self.assertNotIn("prompt_cache_breakpoint", dumped)
        self.assertNotIn("cache_control", dumped)

    def test_regression_unknown_strategy_payload_unchanged(self):
        m = _client("does_not_exist", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix the bug"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {"role": "system", "content": "System guidelines"},
                    {"role": "user", "content": "Fix the bug"},
                ],
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "auto",
            },
        )
        self.assertNotIn("prompt_cache_breakpoint", json.dumps(payload))


class TestGatewayAutoCache(unittest.TestCase):
    def test_gateway_auto_injects_provider_options_exact_payload(self):
        m = _client("gateway_auto", "5m")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix the bug"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        payload = m._build_payload(messages, tools)
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {"role": "system", "content": "System guidelines"},
                    {"role": "user", "content": "Fix the bug"},
                ],
                "providerOptions": {"gateway": {"caching": "auto"}},
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_choice": "auto",
            },
        )
        # Normalized 1h also enables gateway auto caching without emitting Anthropic/OpenRouter headers.
        m_hour = _client("gateway_auto", "1h")
        self.assertEqual(
            m_hour._build_payload(messages, tools),
            payload,
        )
        self.assertEqual(m_hour._build_headers(), {"Content-Type": "application/json"})

    def test_gateway_auto_absent_when_ttl_off(self):
        m = _client("gateway_auto", "off")
        messages = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Hello"),
        ]
        payload = m._build_payload(messages, [])
        self.assertEqual(
            payload,
            {
                "model": "test",
                "messages": [
                    {"role": "system", "content": "System guidelines"},
                    {"role": "user", "content": "Hello"},
                ],
            },
        )
        self.assertNotIn("providerOptions", payload)

    def test_gateway_auto_applied_from_vercel_endpoint_without_explicit_flags(self):
        m = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="openai/gpt-4o",
            api_key="vck-test",
            cache_ttl="5m",
        )
        self.assertEqual(m.provider, "vercel")
        self.assertEqual(m.cache_strategy, "gateway_auto")
        self.assertEqual(m.reasoning_format, "gateway")
        self.assertEqual(m.session_affinity_header, "x-session-id")
        payload = m._build_payload([Message(role="user", content="hi")], [])
        self.assertEqual(payload["providerOptions"], {"gateway": {"caching": "auto"}})
        hdrs1 = m._build_headers()
        hdrs2 = m._build_headers()
        self.assertIn("x-session-id", hdrs1)
        self.assertTrue(hdrs1["x-session-id"].startswith("mh-"))
        self.assertEqual(hdrs1["x-session-id"], hdrs2["x-session-id"])
        expected_hdrs = {
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/microharness",
            "X-Title": "microharness",
            "Authorization": "Bearer vck-test",
            "x-session-id": hdrs1["x-session-id"],
        }
        self.assertEqual(hdrs1, expected_hdrs)

        # Distinct model instances generate distinct session affinity IDs.
        m_other = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="openai/gpt-4o",
            api_key="vck-test",
            cache_ttl="5m",
        )
        self.assertNotEqual(
            m_other._build_headers()["x-session-id"],
            hdrs1["x-session-id"],
        )

        # Explicit header override (even differently cased) is respected without duplicate header.
        m_override = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="openai/gpt-4o",
            api_key="vck-test",
            cache_ttl="5m",
            headers={"X-Session-Id": "custom-sess"},
        )
        override_hdrs = m_override._build_headers()
        self.assertNotIn("x-session-id", override_hdrs)
        self.assertEqual(override_hdrs["X-Session-Id"], "custom-sess")

        # cache_ttl="off" omits session affinity header too.
        m_off = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="openai/gpt-4o",
            api_key="vck-test",
            cache_ttl="off",
        )
        self.assertNotIn("x-session-id", m_off._build_headers())

    def test_provider_options_deep_merge_with_gateway_auto_and_off(self):
        m = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="zai/glm-5.3-flash",
            api_key="vck-test",
            cache_ttl="5m",
            provider_options={"gateway": {"only": ["pareto"]}},
        )
        payload = m._build_payload([Message(role="user", content="hi")], [])
        self.assertEqual(
            payload["providerOptions"],
            {"gateway": {"caching": "auto", "only": ["pareto"]}},
        )

        m_override = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="zai/glm-5.3-flash",
            api_key="vck-test",
            cache_ttl="off",
            provider_options={"gateway": {"only": ["pareto"]}},
        )
        payload_off = m_override._build_payload([Message(role="user", content="hi")], [])
        self.assertEqual(
            payload_off["providerOptions"],
            {"gateway": {"only": ["pareto"]}},
        )

    def test_custom_provider_options_key_for_openrouter_and_reserved_key_rejected(self):
        m = HttpChatModel(
            base_url="https://openrouter.ai/api/v1",
            model="anthropic/claude-sonnet-5.5",
            api_key="or-test",
            cache_ttl="5m",
            provider_options={"only": ["anthropic"], "allow_fallbacks": False},
        )
        payload = m._build_payload([Message(role="user", content="hi")], [])
        self.assertEqual(m.provider_options_key, "provider")
        self.assertEqual(payload["provider"], {"only": ["anthropic"], "allow_fallbacks": False})
        self.assertNotIn("providerOptions", payload)

        with self.assertRaises(ValueError):
            HttpChatModel(
                base_url="https://openrouter.ai/api/v1",
                model="anthropic/claude-sonnet-5.5",
                provider_options_key="messages",
            )


class TestRollingAnthropicBlockCache(unittest.TestCase):
    def test_rolling_breakpoints_advance_across_multi_turn_tool_trajectory(self):
        m = _client("anthropic_block", "5m")
        tools = [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "edit_file"}},
        ]
        ephemeral = {"type": "ephemeral"}

        # Step 1: [system, user1] -> static system + tools[-1] + rolling user1 = 3.
        step1 = [
            Message(role="system", content="System guidelines"),
            Message(role="user", content="Fix bug in foo.py"),
        ]
        p1 = m._build_payload(step1, tools)
        self.assertEqual(_count_key(p1, "cache_control"), 3)
        self.assertEqual(
            p1["messages"][0]["content"],
            [{"type": "text", "text": "System guidelines", "cache_control": ephemeral}],
        )
        self.assertEqual(
            p1["messages"][1]["content"],
            [{"type": "text", "text": "Fix bug in foo.py", "cache_control": ephemeral}],
        )
        self.assertNotIn("cache_control", p1["tools"][0])
        self.assertEqual(p1["tools"][1]["cache_control"], ephemeral)

        # Step 2: [system, user1, assistant1, tool1] -> system + tools[-1] + user1 + tool1 = 4.
        step2 = [
            *step1,
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "foo.py"})],
            ),
            Message(role="tool", content="def foo(): return 1", tool_call_id="c1"),
        ]
        p2 = m._build_payload(step2, tools)
        self.assertEqual(_count_key(p2, "cache_control"), 4)
        self.assertEqual(
            p2["messages"][1]["content"],
            [{"type": "text", "text": "Fix bug in foo.py", "cache_control": ephemeral}],
        )
        self.assertEqual(p2["messages"][2]["content"], "")
        self.assertEqual(
            p2["messages"][3]["content"],
            [{"type": "text", "text": "def foo(): return 1", "cache_control": ephemeral}],
        )

        # Step 3 (parallel tool batch): user1 rolls off; tool1 (hit) and tool2b (write) marked.
        step3 = [
            *step2,
            Message(
                role="assistant",
                content="Checking callers",
                tool_calls=[
                    ToolCall(id="c2a", name="read_file", arguments={"path": "a.py"}),
                    ToolCall(id="c2b", name="read_file", arguments={"path": "b.py"}),
                ],
            ),
            Message(role="tool", content="a contents", tool_call_id="c2a"),
            Message(role="tool", content="b contents", tool_call_id="c2b"),
        ]
        p3 = m._build_payload(step3, tools)
        self.assertEqual(_count_key(p3, "cache_control"), 4)
        self.assertEqual(p3["messages"][1]["content"], "Fix bug in foo.py")
        self.assertEqual(
            p3["messages"][3]["content"],
            [{"type": "text", "text": "def foo(): return 1", "cache_control": ephemeral}],
        )
        self.assertEqual(p3["messages"][4]["content"], "Checking callers")
        self.assertEqual(p3["messages"][5]["content"], "a contents")
        self.assertEqual(
            p3["messages"][6]["content"],
            [{"type": "text", "text": "b contents", "cache_control": ephemeral}],
        )

        # Step 4: tool1 rolls off; tool2b (hit) and tool3 (write) marked.
        step4 = [
            *step3,
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c3", name="edit_file", arguments={"path": "foo.py"})],
            ),
            Message(role="tool", content="edited foo.py", tool_call_id="c3"),
        ]
        p4 = m._build_payload(step4, tools)
        self.assertEqual(_count_key(p4, "cache_control"), 4)
        self.assertEqual(p4["messages"][3]["content"], "def foo(): return 1")
        self.assertEqual(
            p4["messages"][6]["content"],
            [{"type": "text", "text": "b contents", "cache_control": ephemeral}],
        )
        self.assertEqual(
            p4["messages"][8]["content"],
            [{"type": "text", "text": "edited foo.py", "cache_control": ephemeral}],
        )

    def test_total_breakpoints_never_exceed_cap_with_and_without_tools(self):
        tools = [{"type": "function", "function": {"name": "bash"}}]
        long_msgs = [Message(role="system", content="Sys")]
        for i in range(8):
            long_msgs.append(Message(role="user", content=f"User {i}"))
            long_msgs.append(Message(role="assistant", content=f"Asst {i}"))
        long_msgs.append(Message(role="user", content="User 8"))

        m = _client("anthropic_block", "5m")
        self.assertEqual(_count_key(m._build_payload(long_msgs, tools), "cache_control"), 4)
        self.assertEqual(_count_key(m._build_payload(long_msgs, []), "cache_control"), 3)

        # Even if rolling limit exceeds 4, total breakpoints stay strictly capped at 4.
        m_high_rolling = _client(
            "anthropic_block",
            "5m",
            cache_rolling_breakpoints=6,
            cache_max_breakpoints=4,
        )
        self.assertEqual(
            _count_key(m_high_rolling._build_payload(long_msgs, tools), "cache_control"), 4
        )
        self.assertEqual(
            _count_key(m_high_rolling._build_payload(long_msgs, []), "cache_control"), 4
        )
        self.assertEqual(
            _count_key(m_high_rolling._build_payload(long_msgs[1:], []), "cache_control"), 4
        )

        # Tight cap boundaries: max=1 keeps only system; max=0 disables all; rolling=0 static only.
        m_cap1 = _client("anthropic_block", "5m", cache_max_breakpoints=1)
        p_cap1 = m_cap1._build_payload(long_msgs, tools)
        self.assertEqual(_count_key(p_cap1, "cache_control"), 1)
        self.assertNotIn("cache_control", p_cap1["tools"][0])

        m_cap0 = _client("anthropic_block", "5m", cache_max_breakpoints=0)
        self.assertEqual(_count_key(m_cap0._build_payload(long_msgs, tools), "cache_control"), 0)

        m_roll0 = _client("anthropic_block", "5m", cache_rolling_breakpoints=0)
        p_roll0 = m_roll0._build_payload(long_msgs, tools)
        self.assertEqual(_count_key(p_roll0, "cache_control"), 2)
        self.assertEqual(p_roll0["messages"][-1]["content"], "User 8")

    def test_rolling_breakpoints_respect_5m_1h_and_off_dynamically(self):
        m = HttpChatModel(
            base_url="https://openrouter.ai/api/v1",
            model="anthropic/claude-5.5-sonnet",
            api_key="or-key",
            cache_ttl="5m",
        )
        tools = [{"type": "function", "function": {"name": "bash"}}]
        messages = [
            Message(role="system", content="Sys"),
            Message(role="user", content="Step 1"),
            Message(role="assistant", content="Reply 1"),
            Message(role="user", content="Step 2"),
        ]

        p5 = m._build_payload(messages, tools)
        self.assertEqual(_count_key(p5, "cache_control"), 4)
        self.assertEqual(p5["messages"][1]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(p5["messages"][3]["content"][0]["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("anthropic-beta", m._build_headers())

        m.set_cache_ttl("1h")
        p1h = m._build_payload(messages, tools)
        expected_1h = {"type": "ephemeral", "ttl": "1h"}
        self.assertEqual(_count_key(p1h, "cache_control"), 4)
        self.assertEqual(p1h["messages"][0]["content"][0]["cache_control"], expected_1h)
        self.assertEqual(p1h["messages"][1]["content"][0]["cache_control"], expected_1h)
        self.assertEqual(p1h["messages"][3]["content"][0]["cache_control"], expected_1h)
        self.assertEqual(p1h["tools"][0]["cache_control"], expected_1h)
        self.assertEqual(
            m._build_headers()["anthropic-beta"],
            "extended-cache-ttl-2025-04-11",
        )

        m.set_cache_ttl("off")
        poff = m._build_payload(messages, tools)
        self.assertEqual(_count_key(poff, "cache_control"), 0)
        self.assertEqual(poff["messages"][0]["content"], "Sys")
        self.assertEqual(poff["messages"][1]["content"], "Step 1")
        self.assertEqual(poff["messages"][3]["content"], "Step 2")
        self.assertNotIn("cache_control", poff["tools"][0])

    def test_multimodal_empty_messages_and_zero_input_mutation(self):
        m = _client("anthropic_block", "5m", supports_vision=True)
        img_part = {"type": "image_url", "image_url": {"url": _PNG_DATA_URI}}
        messages = [
            Message(role="system", content=[{"type": "text", "text": "Sys"}]),
            Message(
                role="user",
                content=[{"type": "text", "text": "Look at this"}, copy.deepcopy(img_part)],
            ),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="bash", arguments={"cmd": "a"}),
                    ToolCall(id="c2", name="bash", arguments={"cmd": "b"}),
                ],
            ),
            Message(role="tool", content="first output", tool_call_id="c1"),
            Message(role="tool", content="", tool_call_id="c2"),
            Message(role="assistant", content="Now screenshot"),
            Message(
                role="user",
                content=[copy.deepcopy(img_part), {"type": "text", "text": "Trailing text"}],
            ),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        msgs_before = copy.deepcopy(messages)
        tools_before = copy.deepcopy(tools)

        payload = m._build_payload(messages, tools)
        self.assertEqual(_count_key(payload, "cache_control"), 4)
        # Turn 2 run had [tool("first output"), tool("")] -> falls back to tool("first output") (idx 3)
        # and leaves empty tool (idx 4) untouched (no invalid empty text block).
        self.assertEqual(
            payload["messages"][3]["content"],
            [{"type": "text", "text": "first output", "cache_control": {"type": "ephemeral"}}],
        )
        self.assertEqual(payload["messages"][4]["content"], "")
        # Turn 3 multimodal [image_url, text] attaches cache_control to trailing text block, not image_url.
        self.assertEqual(
            payload["messages"][6]["content"],
            [
                img_part,
                {"type": "text", "text": "Trailing text", "cache_control": {"type": "ephemeral"}},
            ],
        )
        # Input messages and tools are never mutated in place.
        self.assertEqual(messages, msgs_before)
        self.assertEqual(tools, tools_before)

        # Image-only user message has no text part to attach cache_control -> skipped cleanly.
        img_only_msgs = [
            Message(role="system", content="Sys"),
            Message(role="user", content="Text turn"),
            Message(role="assistant", content="Ok"),
            Message(role="user", content=[copy.deepcopy(img_part)]),
        ]
        img_only_payload = m._build_payload(img_only_msgs, [])
        self.assertEqual(_count_key(img_only_payload, "cache_control"), 2)
        self.assertNotIn("cache_control", img_only_payload["messages"][3]["content"][0])

        # Tool returning an image produces synthetic user message whose text block is marked.
        tool_img_msgs = [
            Message(role="system", content="Sys"),
            Message(role="user", content="Take shot"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="snap", arguments={})],
            ),
            Message(
                role="tool",
                content=[{"type": "text", "text": "Shot"}, copy.deepcopy(img_part)],
                tool_call_id="c1",
            ),
        ]
        tool_img_payload = m._build_payload(tool_img_msgs, [])
        self.assertEqual(_count_key(tool_img_payload, "cache_control"), 3)
        self.assertEqual(
            tool_img_payload["messages"][4]["content"][0],
            {
                "type": "text",
                "text": "Image(s) returned by preceding tool call(s):",
                "cache_control": {"type": "ephemeral"},
            },
        )
        self.assertNotIn("cache_control", tool_img_payload["messages"][4]["content"][1])

    def test_empty_system_and_trailing_assistant_edge_cases(self):
        m = _client("anthropic_block", "5m")
        # Empty system does not emit invalid empty cache_control block or burn a slot.
        p_empty_sys = m._build_payload(
            [Message(role="system", content=""), Message(role="user", content="Hi")],
            [],
        )
        self.assertEqual(p_empty_sys["messages"][0]["content"], "")
        self.assertEqual(_count_key(p_empty_sys, "cache_control"), 1)

        # Conversation ending on non-empty assistant includes that tail; empty assistant skipped.
        p_tail_asst = m._build_payload(
            [
                Message(role="system", content="Sys"),
                Message(role="user", content="Hi"),
                Message(role="assistant", content="Hello there"),
            ],
            [],
        )
        self.assertEqual(_count_key(p_tail_asst, "cache_control"), 3)
        self.assertEqual(
            p_tail_asst["messages"][2]["content"],
            [{"type": "text", "text": "Hello there", "cache_control": {"type": "ephemeral"}}],
        )

        p_empty_asst = m._build_payload(
            [
                Message(role="system", content="Sys"),
                Message(role="user", content="Hi"),
                Message(role="assistant", content=""),
            ],
            [],
        )
        self.assertEqual(_count_key(p_empty_asst, "cache_control"), 2)
        self.assertEqual(p_empty_asst["messages"][2]["content"], "")

    def test_non_anthropic_strategies_unchanged_on_multi_turn(self):
        messages = [
            Message(role="system", content="Sys"),
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"cmd": "ls"})],
            ),
            Message(role="tool", content="out", tool_call_id="c1"),
            Message(role="assistant", content="Done"),
            Message(role="user", content="Turn 2"),
        ]
        tools = [{"type": "function", "function": {"name": "bash"}}]
        for strategy in ("implicit", "gateway_auto", "none", "unknown_strategy"):
            payload = _client(strategy, "5m")._build_payload(messages, tools)
            self.assertEqual(_count_key(payload, "cache_control"), 0, strategy)
            self.assertEqual(_count_key(payload, "prompt_cache_breakpoint"), 0, strategy)

    def test_invalid_breakpoint_config_rejected(self):
        for bad in (-1, True, False, 1.5, "2"):
            with self.assertRaises(ValueError):
                _client("anthropic_block", "5m", cache_max_breakpoints=bad)
            with self.assertRaises(ValueError):
                _client("anthropic_block", "5m", cache_rolling_breakpoints=bad)
            with self.assertRaises(ValueError):
                resolve_connection("openrouter/test", config={"cache_max_breakpoints": bad})
            with self.assertRaises(ValueError):
                resolve_connection("openrouter/test", config={"cache_rolling_breakpoints": bad})


if __name__ == "__main__":
    unittest.main()
