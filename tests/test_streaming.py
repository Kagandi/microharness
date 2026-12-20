from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import tempfile
import threading
import unittest
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from core.harness import Harness
from core.interactive import (
    SKIP,
    CommandContext,
    CommandRouter,
    TurnState,
    render_context_breakdown,
)
from core.loop import AgentLoop
from core.memory import Memory
from core.model import (
    HttpChatModel,
    MockModel,
    NonRetryableModelError,
    RateLimitError,
    RetryPolicy,
    iter_sse_data,
)
from core.protocols import ModelCancelledError, StreamingModel
from core.providers import build_model_from_spec, resolve_connection
from core.session import CliStreamRenderer, run_steps
from core.tools import ToolRegistry
from core.tracer import Tracer
from core.tui import TUIState
from core.tui_session import TuiTurnRunner
from core.types import (
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_USAGE,
    Message,
    StreamEvent,
    Task,
    ToolCall,
)
from tests.test_interactive import RecordingUI
from tests.test_tui_session import FakeTui


class _FakeSSEResponse:
    """Minimal stdlib-compatible response double for urllib.request.urlopen."""

    def __init__(
        self,
        lines: list[bytes],
        *,
        content_type: str = "text/event-stream",
        raw_body: bytes | None = None,
    ):
        self._lines = list(lines)
        self.headers = {"Content-Type": content_type} if content_type else {}
        self._raw_body = raw_body
        self.closed = False

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        if self._raw_body is not None:
            return self._raw_body
        return b"".join(self._lines)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _FakeSSEResponse:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


def _sse_lines(*payloads: dict[str, Any] | str) -> list[bytes]:
    lines: list[bytes] = []
    for item in payloads:
        if isinstance(item, str):
            lines.append(f"data: {item}\n".encode("utf-8"))
        else:
            lines.append(f"data: {json.dumps(item)}\n".encode("utf-8"))
        lines.append(b"\n")
    return lines


def _make_model(**kwargs: Any) -> HttpChatModel:
    defaults: dict[str, Any] = {
        "base_url": "https://api.example.com/v1",
        "model": "test-model",
        "api_key": "test-key",
        "retry": RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0),
    }
    defaults.update(kwargs)
    return HttpChatModel(**defaults)


class TestSSEFraming(unittest.TestCase):
    def test_parses_crlf_multiline_comments_and_done(self):
        """Invariant: iter_sse_data handles CRLF, comments, multi-line data, and stops at [DONE]."""
        probed: list[int] = []
        raw = [
            b": OPENROUTER PROCESSING\r\n",
            b"event: message\r\n",
            b"id: 1\r\n",
            b"retry: 1000\r\n",
            b'data: {"a":\r\n',
            b"data:  1}\r\n",
            b"\r\n",
            b'data:{"b": 2}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
            b'data: {"ignored_after_done": true}\n',
            b"\n",
        ]
        events = list(iter_sse_data(raw, on_line=lambda: probed.append(1)))
        self.assertEqual(events, ['{"a":\n 1}', '{"b": 2}'])
        self.assertEqual(len(probed), len(raw) - 2)

    def test_flushes_trailing_event_without_blank_line_at_eof(self):
        """Invariant: a final SSE event before EOF is yielded even without a trailing blank line."""
        raw = [b'data: {"hello": "eof"}\n']
        self.assertEqual(list(iter_sse_data(raw)), ['{"hello": "eof"}'])

    def test_only_done_yields_empty(self):
        """Negative case: [DONE] as the sole payload emits zero JSON frames."""
        self.assertEqual(list(iter_sse_data([b"data: [DONE]\n", b"\n"])), [])


class TestHttpChatModelStreaming(unittest.TestCase):
    def test_streams_text_chunks_and_records_final_usage_once(self):
        """Invariant: chunked text and usage reassemble cleanly and update usage totals once."""
        m = _make_model()
        resp = _FakeSSEResponse(
            _sse_lines(
                {"choices": [{"delta": {"role": "assistant", "content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": None},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "prompt_tokens_details": {"cached_tokens": 90},
                    },
                },
                "[DONE]",
            )
        )
        seen_requests: list[Any] = []

        def fake_urlopen(req, timeout=None):
            seen_requests.append(req)
            return resp

        events: list[StreamEvent] = []
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            content, calls = m.generate_stream(
                [Message(role="user", content="hi")],
                [],
                on_event=events.append,
            )

        self.assertEqual(content, "Hello world")
        self.assertEqual(calls, [])
        self.assertEqual(
            events,
            [
                StreamEvent(kind=STREAM_TEXT, text="Hel"),
                StreamEvent(kind=STREAM_TEXT, text="lo "),
                StreamEvent(kind=STREAM_TEXT, text="world"),
                StreamEvent(
                    kind=STREAM_USAGE,
                    usage={
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "prompt_tokens_details": {"cached_tokens": 90},
                    },
                ),
            ],
        )
        stats = m.get_cache_stats()
        self.assertEqual(stats["total_prompt_tokens"], 120)
        self.assertEqual(stats["total_completion_tokens"], 30)
        self.assertEqual(stats["total_cached_tokens"], 90)
        self.assertEqual(stats["cache_hit_rate_pct"], 75.0)
        self.assertEqual(
            m.get_last_step_usage(),
            {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "cached_tokens": 90,
                "cache_hit_rate_pct": 75.0,
            },
        )

        sent_body = json.loads(seen_requests[0].data.decode("utf-8"))
        self.assertEqual(sent_body["stream"], True)
        self.assertEqual(sent_body["stream_options"], {"include_usage": True})
        self.assertEqual(seen_requests[0].headers["Accept"], "text/event-stream")

    def test_reassembles_interleaved_tool_calls_extra_content_and_malformed_json(self):
        """Invariant: fragmented and interleaved tool calls assemble in index order with metadata."""
        m = _make_model()
        resp = _FakeSSEResponse(
            _sse_lines(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_a",
                                        "type": "function",
                                        "function": {"name": "read_", "arguments": '{"pa'},
                                        "extra_content": {"google": {"thought_signature": "sigA"}},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "id": "call_b",
                                        "type": "function",
                                        "function": {"name": "pwd", "arguments": ""},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"name": "file", "arguments": 'th": "x.py"}'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 2,
                                        "id": "call_c",
                                        "type": "function",
                                        "function": {"name": "broken", "arguments": '{"bad'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                "[DONE]",
            )
        )
        events: list[StreamEvent] = []
        with patch("urllib.request.urlopen", return_value=resp):
            content, calls = m.generate_stream(
                [Message(role="user", content="run")],
                [],
                on_event=events.append,
            )

        self.assertEqual(content, "")
        self.assertEqual(
            calls,
            [
                ToolCall(
                    id="call_a",
                    name="read_file",
                    arguments={"path": "x.py"},
                    extra_content={"google": {"thought_signature": "sigA"}},
                ),
                ToolCall(id="call_b", name="pwd", arguments={}, extra_content=None),
                ToolCall(
                    id="call_c",
                    name="broken",
                    arguments={"_raw_arguments": '{"bad'},
                    extra_content=None,
                ),
            ],
        )
        self.assertEqual(events[0].kind, STREAM_TOOL_CALL)
        self.assertEqual(events[0].tool_index, 0)
        self.assertEqual(events[0].tool_name, "read_")
        self.assertEqual(events[2].tool_name, "read_file")

    def test_repeated_full_function_name_in_tool_call_chunks_is_not_duplicated(self):
        """Invariant: gateways echoing full function.name across delta chunks never duplicate names."""
        m = _make_model()
        resp = _FakeSSEResponse(
            _sse_lines(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_rep",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": '{"pa'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_rep",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": 'th": "a.py"}',
                                        },
                                    },
                                    {
                                        "index": 1,
                                        "id": "call_pwd",
                                        "type": "function",
                                        "function": {"name": "pwd", "arguments": ""},
                                    },
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 1,
                                        "function": {"name": "pwd", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                "[DONE]",
            )
        )
        with patch("urllib.request.urlopen", return_value=resp):
            content, calls = m.generate_stream([Message(role="user", content="run")], [])

        self.assertEqual(content, "")
        self.assertEqual(
            calls,
            [
                ToolCall(id="call_rep", name="read_file", arguments={"path": "a.py"}),
                ToolCall(id="call_pwd", name="pwd", arguments={}),
            ],
        )

    def test_streams_reasoning_and_replays_metadata_across_agent_loop_turns(self):
        """Invariant: streamed reasoning_content/reasoning/reasoning_details replay into next turn."""

        class EchoTool:
            name = "echo"
            description = "Echo text"
            parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

            def execute(self, text: str = "") -> tuple[int, str]:
                return 0, text

        m = _make_model(
            base_url="https://openrouter.ai/api/v1",
            reasoning_format="openrouter",
        )
        seen_payloads: list[dict[str, Any]] = []
        responses = [
            _FakeSSEResponse(
                _sse_lines(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "reasoning_content": "step ",
                                    "reasoning": "sum ",
                                    "reasoning_details": [
                                        {"type": "reasoning.text", "text": "sum ", "index": 0}
                                    ],
                                }
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "reasoning_content": "one",
                                    "reasoning": "trace",
                                    "reasoning_details": [
                                        {
                                            "type": "reasoning.text",
                                            "text": "trace",
                                            "signature": "sig1",
                                            "index": 0,
                                        },
                                        {
                                            "type": "reasoning.encrypted",
                                            "data": "cipher",
                                            "index": 1,
                                        },
                                    ],
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "echo",
                                                "arguments": '{"text": "ok"}',
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    "[DONE]",
                )
            ),
            _FakeSSEResponse(
                _sse_lines(
                    {"choices": [{"delta": {"content": "Final answer."}}]},
                    "[DONE]",
                )
            ),
        ]

        def fake_urlopen(req, timeout=None):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return responses[len(seen_payloads) - 1]

        events: list[StreamEvent] = []
        memory = Memory(system_prompt="sys", user_prompt="go")
        registry = ToolRegistry(env=MagicMock())
        registry.register(EchoTool())
        loop = AgentLoop(model=m, memory=memory, tools=registry, on_stream=events.append)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            done1, trace1 = loop.step(1)
            done2, trace2 = loop.step(2)

        self.assertFalse(done1)
        self.assertTrue(done2)
        self.assertEqual(trace1.model_response["reasoning_content"], "step one")
        self.assertEqual(trace1.model_response["reasoning"], "sum trace")
        self.assertEqual(
            trace1.model_response["reasoning_details"],
            [
                {
                    "type": "reasoning.text",
                    "text": "sum trace",
                    "signature": "sig1",
                    "index": 0,
                },
                {"type": "reasoning.encrypted", "data": "cipher", "index": 1},
            ],
        )
        # Exactly one STREAM_REASONING event per reasoning chunk (not duplicated for multiple keys).
        reasoning_events = [e for e in events if e.kind == STREAM_REASONING]
        self.assertEqual(
            reasoning_events,
            [
                StreamEvent(kind=STREAM_REASONING, text="step "),
                StreamEvent(kind=STREAM_REASONING, text="one"),
            ],
        )
        replayed = seen_payloads[1]["messages"][2]
        self.assertEqual(replayed["role"], "assistant")
        self.assertEqual(replayed["reasoning_content"], "step one")
        self.assertEqual(replayed["reasoning"], "sum trace")
        self.assertEqual(replayed["reasoning_details"], trace1.model_response["reasoning_details"])
        self.assertEqual(trace2.model_response["content"], "Final answer.")
        self.assertEqual(m.get_last_assistant_fields(), {})

    def test_real_loopback_http_sse_server(self):
        """Invariant: pure-stdlib urllib response iteration streams real HTTP/1.1 SSE end-to-end."""
        received_bodies: list[dict[str, Any]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received_bodies.append(json.loads(self.rfile.read(length).decode("utf-8")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    b": keepalive\n\n",
                    b'data: {"choices": [{"delta": {"content": "Live "}}]}\n\n',
                    b'data: {"choices": [{"delta": {"content": "SSE"}}]}\n\n',
                    b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for chunk in chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            m = HttpChatModel(base_url=f"http://127.0.0.1:{port}/v1", model="local-test")
            events: list[StreamEvent] = []
            content, calls = m.generate_stream(
                [Message(role="user", content="ping")], [], on_event=events.append
            )
            self.assertEqual(content, "Live SSE")
            self.assertEqual(calls, [])
            self.assertEqual([e.text for e in events if e.kind == STREAM_TEXT], ["Live ", "SSE"])
            self.assertEqual(m.get_last_step_usage()["prompt_tokens"], 10)
            self.assertEqual(received_bodies[0]["stream"], True)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_stream_options_rejection_retries_without_usage_and_latches(self):
        """Invariant: rejecting stream_options retries SSE without include_usage and remembers."""
        m = _make_model()
        seen_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            if "stream_options" in payload:
                raise urllib.error.HTTPError(
                    url=m.endpoint,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error": {"message": "Unknown field: stream_options"}}'),
                )
            return _FakeSSEResponse(
                _sse_lines({"choices": [{"delta": {"content": "ok"}}]}, "[DONE]")
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            c1, _ = m.generate_stream([Message(role="user", content="1")], [])
            c2, _ = m.generate_stream([Message(role="user", content="2")], [])

        self.assertEqual(c1, "ok")
        self.assertEqual(c2, "ok")
        self.assertEqual(len(seen_payloads), 3)
        self.assertIn("stream_options", seen_payloads[0])
        self.assertNotIn("stream_options", seen_payloads[1])
        self.assertNotIn("stream_options", seen_payloads[2])
        self.assertTrue(m._stream_usage_rejected)
        self.assertFalse(m._streaming_rejected)

    def test_explicit_stream_rejection_falls_back_to_blocking_and_latches(self):
        """Invariant: endpoints rejecting stream=true fall back to blocking JSON and latch."""
        m = _make_model()
        seen_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            seen_payloads.append(payload)
            if payload.get("stream"):
                raise urllib.error.HTTPError(
                    url=m.endpoint,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error": {"message": "Streaming is not supported"}}'),
                )
            return _FakeSSEResponse(
                [],
                content_type="application/json",
                raw_body=json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Blocking ok",
                                    "reasoning_content": "thought",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "type": "function",
                                            "function": {"name": "pwd", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5},
                    }
                ).encode("utf-8"),
            )

        events: list[StreamEvent] = []
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            c1, calls1 = m.generate_stream(
                [Message(role="user", content="1")], [], on_event=events.append
            )
            c2, calls2 = m.generate_stream([Message(role="user", content="2")], [])

        self.assertEqual(c1, "Blocking ok")
        self.assertEqual(calls1, [ToolCall(id="tc1", name="pwd", arguments={})])
        self.assertEqual(c2, "Blocking ok")
        self.assertEqual(len(calls2), 1)
        # First call tried stream=True once (skipped stream_options retry), then blocking;
        # second call went straight to blocking.
        self.assertEqual(
            [bool(p.get("stream")) for p in seen_payloads],
            [True, False, False],
        )
        self.assertTrue(m._streaming_rejected)
        self.assertEqual(
            events,
            [
                StreamEvent(kind=STREAM_REASONING, text="thought"),
                StreamEvent(kind=STREAM_TEXT, text="Blocking ok"),
                StreamEvent(
                    kind=STREAM_TOOL_CALL,
                    tool_index=0,
                    tool_call_id="tc1",
                    tool_name="pwd",
                    arguments_delta="{}",
                ),
                StreamEvent(kind=STREAM_USAGE, usage={"prompt_tokens": 20, "completion_tokens": 5}),
            ],
        )

    def test_opaque_http_400_and_501_fallback_to_blocking(self):
        """Invariant: opaque HTTP 400 (after stream_options retry) and HTTP 501 fall back to blocking."""
        # 1. Opaque HTTP 400 tries stream_options=True, then without stream_options, then blocking
        m_400 = _make_model()
        seen_400: list[dict[str, Any]] = []

        def fake_urlopen_400(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            seen_400.append(payload)
            if payload.get("stream"):
                raise urllib.error.HTTPError(
                    url=m_400.endpoint,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error": {"message": "Unsupported request"}}'),
                )
            return _FakeSSEResponse(
                [],
                content_type="application/json",
                raw_body=json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "ok-400"}}]}
                ).encode("utf-8"),
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_400):
            text_400, _ = m_400.generate_stream([Message(role="user", content="hi")], [])

        self.assertEqual(text_400, "ok-400")
        self.assertEqual(len(seen_400), 3)
        self.assertIn("stream_options", seen_400[0])
        self.assertNotIn("stream_options", seen_400[1])
        self.assertNotIn("stream", seen_400[2])
        self.assertTrue(m_400._streaming_rejected)

        # 2. HTTP 501 explicitly rejects streaming and skips the stream_options retry
        m_501 = _make_model()
        seen_501: list[dict[str, Any]] = []

        def fake_urlopen_501(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            seen_501.append(payload)
            if payload.get("stream"):
                raise urllib.error.HTTPError(
                    url=m_501.endpoint,
                    code=501,
                    msg="Not Implemented",
                    hdrs=None,
                    fp=io.BytesIO(b"not implemented"),
                )
            return _FakeSSEResponse(
                [],
                content_type="application/json",
                raw_body=json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "ok-501"}}]}
                ).encode("utf-8"),
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen_501):
            text_501, _ = m_501.generate_stream([Message(role="user", content="hi")], [])

        self.assertEqual(text_501, "ok-501")
        self.assertEqual([bool(p.get("stream")) for p in seen_501], [True, False])
        self.assertTrue(m_501._streaming_rejected)

    def test_unrelated_http_400_raises_without_latching_fallback(self):
        """Negative case: genuine 400 client errors fail fast in one request without latching."""
        for err_msg in ("Invalid model: test-model", "context_length_exceeded"):
            m = _make_model()

            def fake_urlopen(_req, timeout=None, *, _msg: str = err_msg, _url: str = m.endpoint):
                raise urllib.error.HTTPError(
                    url=_url,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,
                    fp=io.BytesIO(json.dumps({"error": {"message": _msg}}).encode("utf-8")),
                )

            with patch("urllib.request.urlopen", side_effect=fake_urlopen) as mock_open:
                with self.assertRaises(NonRetryableModelError) as ctx:
                    m.generate_stream([Message(role="user", content="hi")], [])

            self.assertEqual(mock_open.call_count, 1)
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertFalse(m._streaming_rejected)
            self.assertFalse(m._stream_usage_rejected)

    def test_http_401_and_404_fail_fast_without_fallback(self):
        """Negative case: auth/not-found errors fail immediately without blocking fallback."""
        for status in (401, 403, 404):
            m = _make_model()
            err = urllib.error.HTTPError(
                url=m.endpoint,
                code=status,
                msg="Client Error",
                hdrs=None,
                fp=io.BytesIO(b'{"error": "nope"}'),
            )
            with patch("urllib.request.urlopen", side_effect=err) as mock_open:
                with self.assertRaises(NonRetryableModelError) as ctx:
                    m.generate_stream([Message(role="user", content="hi")], [])
            self.assertEqual(ctx.exception.status_code, status)
            self.assertEqual(mock_open.call_count, 1)

    def test_http_200_json_and_headerless_json_handled_in_one_request(self):
        """Invariant: endpoints returning JSON on HTTP 200 to stream=true parse in one round-trip."""
        payload = json.dumps(
            {
                "choices": [{"message": {"role": "assistant", "content": "Inline JSON"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        ).encode("utf-8")
        for content_type, lines in (
            ("application/json", [payload]),
            ("", [payload]),
        ):
            m = _make_model()
            resp = _FakeSSEResponse(lines, content_type=content_type, raw_body=payload)
            events: list[StreamEvent] = []
            with patch("urllib.request.urlopen", return_value=resp) as mock_open:
                text, calls = m.generate_stream(
                    [Message(role="user", content="hi")], [], on_event=events.append
                )
            self.assertEqual(mock_open.call_count, 1)
            self.assertEqual(text, "Inline JSON")
            self.assertEqual(calls, [])
            self.assertEqual(events[0], StreamEvent(kind=STREAM_TEXT, text="Inline JSON"))

    def test_supports_streaming_false_via_kwarg_and_provider_profile(self):
        """Invariant: supports_streaming=False bypasses SSE and emits synthetic events."""
        registry = {
            "nonstream": {
                "endpoint": "https://nonstream.example/v1",
                "default_model": "m1",
                "supports_streaming": False,
                "supports_stream_usage": False,
            }
        }
        conn = resolve_connection({"provider": "nonstream"}, registry=registry)
        self.assertFalse(conn.supports_streaming)
        self.assertFalse(conn.supports_stream_usage)

        built = build_model_from_spec(
            {"provider": "nonstream", "api_key": "k"},
            registry=registry,
        )
        assert isinstance(built, HttpChatModel)
        self.assertFalse(built.supports_streaming)
        self.assertFalse(built.supports_stream_usage)

        seen_payloads: list[dict[str, Any]] = []

        def fake_urlopen(req, timeout=None):
            seen_payloads.append(json.loads(req.data.decode("utf-8")))
            return _FakeSSEResponse(
                [],
                content_type="application/json",
                raw_body=json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "no stream"}}]}
                ).encode("utf-8"),
            )

        events: list[StreamEvent] = []
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            text, _ = built.generate_stream(
                [Message(role="user", content="hi")], [], on_event=events.append
            )
        self.assertEqual(text, "no stream")
        self.assertNotIn("stream", seen_payloads[0])
        self.assertEqual(events, [StreamEvent(kind=STREAM_TEXT, text="no stream")])

    def test_in_stream_error_and_malformed_json_raise(self):
        """Negative case: in-stream error payloads and invalid SSE JSON raise typed errors."""
        cases: list[tuple[list[bytes], type[Exception]]] = [
            (_sse_lines({"error": {"code": 429, "message": "throttled"}}), RateLimitError),
            (_sse_lines({"error": {"code": 400, "message": "bad"}}), NonRetryableModelError),
            (_sse_lines({"error": {"code": 500, "message": "server down"}}), RuntimeError),
            ([b"data: {not-json\n", b"\n"], RuntimeError),
        ]
        for lines, expected_exc in cases:
            m = _make_model()
            resp = _FakeSSEResponse(lines)
            with patch("urllib.request.urlopen", return_value=resp):
                with self.assertRaises(expected_exc):
                    m.generate_stream([Message(role="user", content="hi")], [])

    def test_mid_stream_cancellation_closes_response_and_leaves_memory_clean(self):
        """Invariant: cooperative Esc cancellation mid-stream closes socket without corrupting memory."""
        m = _make_model()
        resp = _FakeSSEResponse(
            [
                b'data: {"choices": [{"delta": {"content": "part1"}}]}\n',
                b"\n",
                b": keepalive\n",
                b'data: {"choices": [{"delta": {"content": "part2"}}]}\n',
                b"\n",
            ]
        )
        events: list[StreamEvent] = []
        cancel_after = {"n": 0}

        def probe() -> bool:
            # 1: pre-attempt, 2: initial health check, 3: first line, 4: blank delimiter, 5: keepalive
            cancel_after["n"] += 1
            return cancel_after["n"] >= 5

        m.set_cancel_probe(probe)
        memory = Memory(system_prompt="sys", user_prompt="go")
        loop = AgentLoop(
            model=m,
            memory=memory,
            tools=ToolRegistry(env=MagicMock()),
            on_stream=events.append,
        )

        with patch("urllib.request.urlopen", return_value=resp) as mock_open:
            with self.assertRaises(ModelCancelledError):
                loop.step(1)

        self.assertEqual(mock_open.call_count, 1)
        self.assertTrue(resp.closed)
        self.assertEqual(events, [StreamEvent(kind=STREAM_TEXT, text="part1")])
        self.assertEqual([msg.role for msg in memory.get_messages()], ["system", "user"])

    def test_mid_stream_deadline_raises_timeout(self):
        """Negative case: a deadline that expires mid-stream closes response and raises TimeoutError."""
        clock = {"now": 1000.0}
        m = _make_model(deadline=1005.0)
        lines = _sse_lines(
            {"choices": [{"delta": {"content": "chunk1"}}]},
            {"choices": [{"delta": {"content": "chunk2"}}]},
            "[DONE]",
        )

        class ExpiringResp(_FakeSSEResponse):
            def __iter__(self):
                yield self._lines[0]
                yield self._lines[1]
                # Advance past deadline before the second event is read
                clock["now"] = 1006.0
                yield self._lines[2]
                yield self._lines[3]

        resp = ExpiringResp(lines)
        events: list[StreamEvent] = []
        with (
            patch("time.time", side_effect=lambda: clock["now"]),
            patch("urllib.request.urlopen", return_value=resp),
        ):
            with self.assertRaises(TimeoutError):
                m.generate_stream([Message(role="user", content="hi")], [], on_event=events.append)
        self.assertTrue(resp.closed)
        self.assertEqual(events, [StreamEvent(kind=STREAM_TEXT, text="chunk1")])

    def test_mid_stream_disconnect_does_not_retry_after_partial_events(self):
        """Negative case: disconnect after emitting chunks does not retry and duplicate tokens."""

        class DisconnectingResp(_FakeSSEResponse):
            def __iter__(self):
                yield b'data: {"choices": [{"delta": {"content": "partial"}}]}\n'
                yield b"\n"
                raise http.client.IncompleteRead(b"cut off")

        m = _make_model()
        resp = DisconnectingResp([])
        events: list[StreamEvent] = []
        with patch("urllib.request.urlopen", return_value=resp) as mock_open:
            with self.assertRaises(ConnectionError):
                m.generate_stream([Message(role="user", content="hi")], [], on_event=events.append)
        self.assertEqual(mock_open.call_count, 1)
        self.assertEqual(events, [StreamEvent(kind=STREAM_TEXT, text="partial")])

    def test_pre_event_disconnect_retries_and_succeeds(self):
        """Invariant: stream errors before any event is emitted retry cleanly under RetryPolicy."""

        class EarlyFailResp(_FakeSSEResponse):
            def __iter__(self):
                raise http.client.IncompleteRead(b"eof")
                yield b""  # pragma: no cover

        m = _make_model()
        ok_resp = _FakeSSEResponse(
            _sse_lines({"choices": [{"delta": {"content": "recovered"}}]}, "[DONE]")
        )
        with patch("urllib.request.urlopen", side_effect=[EarlyFailResp([]), ok_resp]) as mock_open:
            text, _ = m.generate_stream([Message(role="user", content="hi")], [])
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(text, "recovered")


class TestStreamingFrontendsAndLoop(unittest.TestCase):
    def test_agent_loop_selects_streaming_vs_non_streaming_by_protocol(self):
        """Invariant: AgentLoop uses generate_stream only for StreamingModel with on_stream."""
        mock_model = MockModel([("plain ok", [])])
        mem1 = Memory(system_prompt="sys", user_prompt="hi")
        loop1 = AgentLoop(
            model=mock_model,
            memory=mem1,
            tools=ToolRegistry(env=MagicMock()),
            on_stream=lambda _e: None,
        )
        self.assertNotIsInstance(mock_model, StreamingModel)
        done, trace = loop1.step(1)
        self.assertTrue(done)
        self.assertEqual(trace.model_response["content"], "plain ok")

        class RecordingStreamingModel:
            def __init__(self) -> None:
                self.generate_calls = 0
                self.stream_calls = 0

            def generate(self, messages, tools):
                self.generate_calls += 1
                return "blocking", []

            def generate_stream(self, messages, tools, on_event=None):
                self.stream_calls += 1
                if on_event is not None:
                    on_event(StreamEvent(kind=STREAM_TEXT, text="streamed"))
                return "streamed", []

        sm = RecordingStreamingModel()
        self.assertIsInstance(sm, StreamingModel)
        mem2 = Memory(system_prompt="sys", user_prompt="hi")
        events: list[StreamEvent] = []
        loop2 = AgentLoop(model=sm, memory=mem2, tools=ToolRegistry(env=MagicMock()))
        # Without callback: uses generate()
        loop2.step(1)
        self.assertEqual(sm.generate_calls, 1)
        self.assertEqual(sm.stream_calls, 0)
        # With per-step callback: uses generate_stream()
        loop2.step(2, on_stream=events.append)
        self.assertEqual(sm.generate_calls, 1)
        self.assertEqual(sm.stream_calls, 1)
        self.assertEqual(
            events,
            [StreamEvent(kind=STREAM_TEXT, text="streamed"), StreamEvent(kind=STREAM_DONE)],
        )

    def test_tui_state_ephemeral_stream_preview_and_cleanup(self):
        """Invariant: live stream lines appear in wrapped view and clear cleanly on end_stream."""
        state = TUIState()
        state.add_user("hello")
        committed_before = list(state.lines)

        state.begin_stream()
        state.append_stream_reasoning("checking files")
        state.append_stream_text("Line 1\nLine 2")
        state.update_stream_tool(0, "bash", 12)

        wrapped = state.get_wrapped_lines(width=80)
        texts = [t for t, _tag in wrapped]
        self.assertIn("Thinking: checking files", texts)
        self.assertIn("Line 1", texts)
        self.assertIn("Line 2", texts)
        self.assertIn("Preparing bash… (12 chars)", texts)
        # Committed transcript lines were not mutated during streaming.
        self.assertEqual(state.lines, committed_before)

        state.end_stream()
        wrapped_after = [t for t, _tag in state.get_wrapped_lines(width=80)]
        self.assertEqual(wrapped_after, ["> hello"])

    def test_tui_turn_runner_streams_live_and_clears_without_duplication(self):
        """Invariant: TuiTurnRunner streams deltas into TUIState and replaces them with final step."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            m = _make_model()
            resp = _FakeSSEResponse(
                _sse_lines(
                    {"choices": [{"delta": {"reasoning_content": "plan"}}]},
                    {"choices": [{"delta": {"content": "Hello "}}]},
                    {"choices": [{"delta": {"content": "TUI"}}]},
                    "[DONE]",
                )
            )
            memory = Memory(system_prompt="sys", user_prompt="go")
            registry = ToolRegistry(env=MagicMock())
            loop = AgentLoop(model=m, memory=memory, tools=registry)
            tracer = Tracer(task=Task(id="t1", instruction="go"), output_dir=tmp, verbose=False)
            state = TUIState()
            tui = FakeTui()

            observed_during_stream: list[list[str]] = []
            orig_append_text = state.append_stream_text

            def spy_append_text(delta: str) -> None:
                orig_append_text(delta)
                observed_during_stream.append([t for t, _ in state.get_wrapped_lines(80)])

            state.append_stream_text = spy_append_text  # type: ignore[method-assign]

            runner = TuiTurnRunner(
                model=m,
                loop=loop,
                memory=memory,
                tracer=tracer,
                state=state,
                tui=tui,
                cache_stats=lambda: {"cache_ttl": "5m"},
                stream=True,
            )

            with patch("urllib.request.urlopen", return_value=resp):
                runner.run_turn()

            self.assertEqual(len(observed_during_stream), 2)
            self.assertIn("Thinking: plan", observed_during_stream[0])
            self.assertIn("Hello ", observed_during_stream[0])
            self.assertIn("Hello TUI", observed_during_stream[1])
            self.assertFalse(state._stream_active)
            final_agent_lines = [ln.text for ln in state.lines if ln.tag == "agent"]
            self.assertEqual(final_agent_lines, ["Hello TUI"])
            self.assertIsNone(loop.on_stream)
            self.assertGreaterEqual(tui.draws, 2)

    def test_tui_turn_runner_respects_stream_false_and_cleans_up_on_cancel(self):
        """Invariant: stream=False skips streaming, and mid-stream cancel cleans ephemeral state."""
        m = _make_model()
        memory = Memory(system_prompt="sys", user_prompt="go")
        loop = AgentLoop(model=m, memory=memory, tools=ToolRegistry(env=MagicMock()))
        tracer = MagicMock()
        state = TUIState()
        tui = FakeTui()

        # 1. stream=False uses generate() (non-streaming)
        runner_off = TuiTurnRunner(
            model=m,
            loop=loop,
            memory=memory,
            tracer=tracer,
            state=state,
            tui=tui,
            cache_stats=lambda: {},
            stream=False,
        )
        json_resp = _FakeSSEResponse(
            [],
            content_type="application/json",
            raw_body=json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "plain"}}]}
            ).encode("utf-8"),
        )
        with patch("urllib.request.urlopen", return_value=json_resp) as mock_open:
            runner_off.run_turn()
        sent = json.loads(mock_open.call_args[0][0].data.decode("utf-8"))
        self.assertNotIn("stream", sent)

        # 2. Mid-stream cancel clears _stream_active and restores loop.on_stream
        state2 = TUIState()
        runner_on = TuiTurnRunner(
            model=m,
            loop=loop,
            memory=Memory(system_prompt="sys", user_prompt="go"),
            tracer=tracer,
            state=state2,
            tui=tui,
            cache_stats=lambda: {},
            stream=True,
        )

        def cancelling_step(step_index: int) -> tuple[bool, Any]:
            state2.append_stream_text("partial")
            raise ModelCancelledError("cancelled")

        loop.step = cancelling_step  # type: ignore[method-assign]
        runner_on.run_turn()
        self.assertFalse(state2._stream_active)
        self.assertIsNone(loop.on_stream)
        self.assertTrue(any("cancelled by user (Esc)" in ln.text for ln in state2.lines))

    def test_cli_stream_renderer_and_tracer_no_duplicate_prose(self):
        """Invariant: CliStreamRenderer streams stdout live without Tracer printing prose twice."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            m = _make_model()
            resp = _FakeSSEResponse(
                _sse_lines(
                    {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
                    {"choices": [{"delta": {"content": "Hello CLI!"}}]},
                    "[DONE]",
                )
            )
            memory = Memory(system_prompt="sys", user_prompt="say hi")
            loop = AgentLoop(model=m, memory=memory, tools=ToolRegistry(env=MagicMock()))
            tracer = Tracer(task=Task(id="cli_stream", instruction="say hi"), output_dir=tmp)
            buf = io.StringIO()
            renderer = CliStreamRenderer(out=buf)

            with (
                patch("urllib.request.urlopen", return_value=resp),
                contextlib.redirect_stdout(buf),
            ):
                outcome = run_steps(
                    m,
                    loop,
                    tracer,
                    start_step=1,
                    max_steps=3,
                    on_stream=renderer,
                )

            self.assertTrue(outcome.finished)
            output = buf.getvalue()
            self.assertIn("💭 hmm", output)
            self.assertEqual(output.count("Hello CLI!"), 1)
            self.assertEqual(tracer.steps[0].model_response["content"], "Hello CLI!")
            jsonl = (tmp / "trajectory.jsonl").read_text(encoding="utf-8")
            self.assertIn("Hello CLI!", jsonl)
            self.assertIsNone(loop.on_stream)

    def test_cli_stream_renderer_tool_call_and_reasoning_only_finish(self):
        """Invariant: CliStreamRenderer announces each tool once and finish_step reflects text."""
        buf = io.StringIO()
        renderer = CliStreamRenderer(out=buf)
        renderer.handle_event(StreamEvent(kind=STREAM_REASONING, text="thinking"))
        renderer.handle_event(
            StreamEvent(kind=STREAM_TOOL_CALL, tool_index=0, tool_call_id="c1", tool_name=None)
        )
        renderer.handle_event(
            StreamEvent(
                kind=STREAM_TOOL_CALL,
                tool_index=0,
                tool_call_id="c1",
                tool_name="bash",
                arguments_delta='{"command":"ls"}',
            )
        )
        renderer.handle_event(
            StreamEvent(
                kind=STREAM_TOOL_CALL,
                tool_index=0,
                tool_call_id="c1",
                tool_name="bash",
                arguments_delta="}",
            )
        )
        emitted_text = renderer.finish_step()
        self.assertFalse(emitted_text)
        self.assertEqual(buf.getvalue(), "💭 thinking\n⏳ Calling bash...\n")

    def test_tui_clears_stream_preview_on_done_before_tool_execution(self):
        """Invariant: STREAM_DONE clears ephemeral stream state before slow tools execute."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            state = TUIState()
            observed_during_tool: list[tuple[bool, list[str]]] = []

            class InspectingTool:
                name = "inspect_stream"
                description = "Checks TUI stream state during execution"
                parameters = {"type": "object", "properties": {}}

                def execute(self) -> tuple[int, str]:
                    observed_during_tool.append(
                        (state._stream_active, [t for t, _ in state.get_wrapped_lines(80)])
                    )
                    return 0, "ok"

            m = _make_model()
            responses = [
                _FakeSSEResponse(
                    _sse_lines(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "inspect_stream",
                                                    "arguments": "{}",
                                                },
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        "[DONE]",
                    )
                ),
                _FakeSSEResponse(
                    _sse_lines(
                        {"choices": [{"delta": {"content": "Finished"}}]},
                        "[DONE]",
                    )
                ),
            ]
            call_count = {"n": 0}

            def fake_urlopen(_req, timeout=None):
                idx = call_count["n"]
                call_count["n"] += 1
                return responses[idx]

            memory = Memory(system_prompt="sys", user_prompt="go")
            registry = ToolRegistry(env=MagicMock())
            registry.register(InspectingTool())
            loop = AgentLoop(model=m, memory=memory, tools=registry)
            tracer = Tracer(task=Task(id="t_done", instruction="go"), output_dir=tmp, verbose=False)
            tui = FakeTui()
            runner = TuiTurnRunner(
                model=m,
                loop=loop,
                memory=memory,
                tracer=tracer,
                state=state,
                tui=tui,
                cache_stats=lambda: {"cache_ttl": "5m"},
                stream=True,
            )

            with patch("urllib.request.urlopen", side_effect=fake_urlopen):
                runner.run_turn()

            self.assertEqual(len(observed_during_tool), 1)
            stream_active_in_tool, wrapped_in_tool = observed_during_tool[0]
            self.assertFalse(stream_active_in_tool)
            self.assertFalse(any("Preparing inspect_stream" in line for line in wrapped_in_tool))

    def test_cli_stream_renderer_waits_for_full_split_tool_name_until_done(self):
        """Invariant: split tool-name fragments print once as the full name when STREAM_DONE fires."""
        buf = io.StringIO()
        renderer = CliStreamRenderer(out=buf)
        renderer.handle_event(
            StreamEvent(
                kind=STREAM_TOOL_CALL,
                tool_index=0,
                tool_call_id="c1",
                tool_name="read_",
                arguments_delta='{"pa',
            )
        )
        # Not flushed mid-stream while the tool name may still be arriving in chunks
        self.assertEqual(buf.getvalue(), "")

        renderer.handle_event(
            StreamEvent(
                kind=STREAM_TOOL_CALL,
                tool_index=0,
                tool_call_id="c1",
                tool_name="read_file",
                arguments_delta='th": "a.py"}',
            )
        )
        self.assertEqual(buf.getvalue(), "")

        renderer.handle_event(StreamEvent(kind=STREAM_DONE))
        self.assertEqual(buf.getvalue(), "⏳ Calling read_file...\n")
        self.assertNotIn("read_...", buf.getvalue())
        self.assertFalse(renderer.finish_step())
        self.assertEqual(buf.getvalue(), "⏳ Calling read_file...\n")

    def test_harness_stream_toggle_status_and_cli_flags(self):
        """Invariant: Harness.stream, /status reporting, and --stream / --no-stream stay aligned."""
        from main import _build_arg_parser

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            m = _make_model()
            harness = Harness(
                model=m,
                workspace_dir=tmp,
                global_dir=tmp / "g",
                runs_dir=tmp / "r",
                sandbox=False,
                verbose=False,
            )
            self.assertTrue(harness.get_stream())
            self.assertFalse(harness.set_stream(False))
            self.assertFalse(harness.get_stream())

            ui = RecordingUI()
            router = CommandRouter(
                CommandContext(
                    harness=harness,
                    memory=Memory(system_prompt="s", user_prompt=""),
                    ui=ui,
                    workspace=tmp,
                    turns=TurnState(),
                )
            )
            self.assertEqual(router.dispatch("/status"), SKIP)
            self.assertIn("⚡ Streaming: OFF", ui.statuses)

            harness.set_stream(True)
            ui2 = RecordingUI()
            router2 = CommandRouter(
                CommandContext(
                    harness=harness,
                    memory=Memory(system_prompt="s", user_prompt=""),
                    ui=ui2,
                    workspace=tmp,
                    turns=TurnState(),
                )
            )
            router2.dispatch("/status")
            self.assertIn("⚡ Streaming: ON", ui2.statuses)

            # Plain MockModel reports unsupported
            harness_mock = Harness(
                model=MockModel([]),
                workspace_dir=tmp,
                global_dir=tmp / "g2",
                runs_dir=tmp / "r2",
                sandbox=False,
                verbose=False,
            )
            ui3 = RecordingUI()
            CommandRouter(
                CommandContext(
                    harness=harness_mock,
                    memory=Memory(system_prompt="s", user_prompt=""),
                    ui=ui3,
                    workspace=tmp,
                    turns=TurnState(),
                )
            ).dispatch("/status")
            self.assertIn("⚡ Streaming: OFF (unsupported by active model)", ui3.statuses)

        breakdown = "\n".join(
            render_context_breakdown(
                {
                    "estimated_tokens": 10,
                    "max_estimated_tokens": 100,
                    "usage_pct": 10.0,
                    "total_messages": 1,
                    "by_role": {"system": 1, "user": 0, "assistant": 0, "tool": 0},
                },
                None,
                {},
                streaming=True,
            )
        )
        self.assertIn("Streaming: ON", breakdown)

        parser = _build_arg_parser([])
        self.assertIsNone(parser.parse_args([]).stream)
        self.assertEqual(parser.parse_args(["--stream"]).stream, True)
        self.assertEqual(parser.parse_args(["--no-stream"]).stream, False)

    def test_harness_run_verbose_streams_and_quiet_skips_stream_renderer(self):
        """Invariant: Harness.run streams via CliStreamRenderer only when verbose and stream=True."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            m_verbose = _make_model()
            resp_v = _FakeSSEResponse(
                _sse_lines(
                    {"choices": [{"delta": {"content": "Streamed batch"}}]},
                    "[DONE]",
                )
            )
            harness_v = Harness(
                model=m_verbose,
                workspace_dir=tmp,
                global_dir=tmp / "gv",
                runs_dir=tmp / "rv",
                sandbox=False,
                auto_discover_tools=False,
                enable_plugins=False,
                verbose=True,
                stream=True,
            )
            buf_v = io.StringIO()
            with (
                patch("urllib.request.urlopen", return_value=resp_v) as mock_open_v,
                contextlib.redirect_stdout(buf_v),
            ):
                res_v = harness_v.run(Task(id="tv", instruction="hi"))
            self.assertEqual(res_v.finish_reason, "completed")
            sent_v = json.loads(mock_open_v.call_args[0][0].data.decode("utf-8"))
            self.assertEqual(sent_v["stream"], True)
            self.assertEqual(buf_v.getvalue().count("Streamed batch"), 1)

            # With verbose=False, Harness.run uses blocking generate() and emits nothing to stdout
            m_quiet = _make_model()
            resp_q = _FakeSSEResponse(
                [],
                content_type="application/json",
                raw_body=json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "Quiet batch"}}]}
                ).encode("utf-8"),
            )
            harness_q = Harness(
                model=m_quiet,
                workspace_dir=tmp,
                global_dir=tmp / "gq",
                runs_dir=tmp / "rq",
                sandbox=False,
                auto_discover_tools=False,
                enable_plugins=False,
                verbose=False,
                stream=True,
            )
            buf_q = io.StringIO()
            with (
                patch("urllib.request.urlopen", return_value=resp_q) as mock_open_q,
                contextlib.redirect_stdout(buf_q),
            ):
                res_q = harness_q.run(Task(id="tq", instruction="hi"))
            self.assertEqual(res_q.finish_reason, "completed")
            sent_q = json.loads(mock_open_q.call_args[0][0].data.decode("utf-8"))
            self.assertEqual(sent_q.get("stream"), None)
            self.assertEqual(buf_q.getvalue(), "")

    def test_stream_runaway_guard_and_max_completion_tokens(self):
        """Invariant: SSE runaway/repetition guard aborts loops early without breaking long normal/tool streams."""
        # 1. max_completion_tokens payload wiring and validation
        with self.assertRaises(ValueError):
            _make_model(max_completion_tokens=0)
        with self.assertRaises(ValueError):
            _make_model(max_completion_tokens=True)  # type: ignore[arg-type]

        capped = _make_model(max_completion_tokens=4096)
        payload_capped = capped._build_payload([Message(role="user", content="hi")], [])
        self.assertEqual(payload_capped["max_tokens"], 4096)
        uncapped = _make_model()
        self.assertNotIn(
            "max_tokens", uncapped._build_payload([Message(role="user", content="hi")], [])
        )

        # 2. Repetitive no-tool prose aborts early before reading trailing sentinel chunk
        rep_model = _make_model(
            stream_repetition_min_chars=512,
            stream_repetition_window_chars=512,
            stream_no_tool_max_chars=50000,
        )
        rep_chunk = "Call write_file. Write file. Tool next. Add tests. Writing now. " * 4
        lines_rep = _sse_lines(
            *[{"choices": [{"delta": {"content": rep_chunk}}]} for _ in range(12)],
            {"choices": [{"delta": {"content": "SHOULD_NOT_REACH"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(lines_rep)):
            out_rep, tc_rep = rep_model.generate_stream(
                [Message(role="user", content="fix")],
                [{"type": "function", "function": {"name": "bash"}}],
            )
        self.assertEqual(tc_rep, [])
        self.assertEqual(rep_model.get_last_runaway_abort(), "repetitive text generation")
        self.assertNotIn("SHOULD_NOT_REACH", out_rep)

        # 3. Unbroken low-whitespace repetition aborts cleanly
        unbroken_chunk = "abcdef1234567890" * 16
        lines_unbroken = _sse_lines(
            *[{"choices": [{"delta": {"content": unbroken_chunk}}]} for _ in range(6)],
            {"choices": [{"delta": {"content": "TRAILING_MARKER"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(lines_unbroken)):
            out_unbroken, _ = rep_model.generate_stream([Message(role="user", content="fix")], [])
        self.assertEqual(rep_model.get_last_runaway_abort(), "repetitive text generation")
        self.assertNotIn("TRAILING_MARKER", out_unbroken)

        # 4. Un-tooled char cap triggers only when tools were provided
        cap_model = _make_model(
            stream_no_tool_max_chars=300,
            stream_repetition_min_chars=0,
        )
        diverse_lines = _sse_lines(
            {"choices": [{"delta": {"content": "Alpha beta gamma delta epsilon zeta. " * 6}}]},
            {"choices": [{"delta": {"content": "Theta iota kappa lambda mu nu xi. " * 6}}]},
            {"choices": [{"delta": {"content": "UNREACHED_TAIL"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(diverse_lines)):
            out_cap, _ = cap_model.generate_stream(
                [Message(role="user", content="fix")],
                [{"type": "function", "function": {"name": "bash"}}],
            )
        self.assertEqual(cap_model.get_last_runaway_abort(), "no-tool text exceeded 300 chars")
        self.assertNotIn("UNREACHED_TAIL", out_cap)

        # Negative A: without tools, long diverse prose is allowed
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(diverse_lines)):
            out_no_tools, _ = cap_model.generate_stream([Message(role="user", content="essay")], [])
        self.assertIsNone(cap_model.get_last_runaway_abort())
        self.assertIn("UNREACHED_TAIL", out_no_tools)

        # Negative B: once tool_calls begin, long repetitive arguments are never aborted
        tool_lines = _sse_lines(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "c1", "function": {"name": "write_file"}}
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": json.dumps(
                                            {"path": "a.txt", "content": rep_chunk * 4}
                                        )
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(tool_lines)):
            _, tc_ok = cap_model.generate_stream(
                [Message(role="user", content="write")],
                [{"type": "function", "function": {"name": "write_file"}}],
            )
        self.assertIsNone(cap_model.get_last_runaway_abort())
        self.assertEqual(len(tc_ok), 1)
        self.assertEqual(tc_ok[0].name, "write_file")

        # 5. Interleaved tool-channel/separator repetition (e.g. [bg_start] ==== ... Next message tool. ====)
        #    and long repeated separator lines with unique leading numbers both abort cleanly.
        default_rep_model = _make_model()
        bar = "=" * 41
        channel_leak_chunk = (
            f"[bg_start] {bar}\nNext message tool. {bar}\nGO. {bar}\nEmit. {bar}\nNOW. {bar}\n"
        )
        lines_leak = _sse_lines(
            *[{"choices": [{"delta": {"content": channel_leak_chunk}}]} for _ in range(12)],
            {"choices": [{"delta": {"content": "TRAILING_LEAK"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(lines_leak)):
            out_leak, _ = default_rep_model.generate_stream(
                [Message(role="user", content="run")],
                [{"type": "function", "function": {"name": "bg_start"}}],
            )
        self.assertEqual(default_rep_model.get_last_runaway_abort(), "repetitive text generation")
        self.assertNotIn("TRAILING_LEAK", out_leak)

        # 6. Long word lists where each line has a unique index but a >=48-char repeated body
        #    must still trigger character n-gram detection (never skipped when words >= 32).
        sep120 = "=" * 120
        lines_sep = _sse_lines(
            *[{"choices": [{"delta": {"content": f"line_{i} {sep120}\n"}}]} for i in range(40)],
            {"choices": [{"delta": {"content": "TRAILING_SEP"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(lines_sep)):
            out_sep, _ = default_rep_model.generate_stream(
                [Message(role="user", content="run")],
                [{"type": "function", "function": {"name": "bash"}}],
            )
        self.assertEqual(default_rep_model.get_last_runaway_abort(), "repetitive text generation")
        self.assertNotIn("TRAILING_SEP", out_sep)

        # Negative C: realistic multi-section markdown/code prose >2048 chars must NOT abort
        normal_prose_lines = _sse_lines(
            *[
                {
                    "choices": [
                        {
                            "delta": {
                                "content": (
                                    f"## Section {i}: Module {i} analysis\n"
                                    f"The handler `process_item_{i}` validates payload field `attr_{i}` "
                                    f"and forwards normalized records to queue `q_{i}` with timeout {i + 5}s.\n\n"
                                )
                            }
                        }
                    ]
                }
                for i in range(25)
            ],
            {"choices": [{"delta": {"content": "FINAL_VALID_END"}}]},
            "[DONE]",
        )
        with patch("urllib.request.urlopen", return_value=_FakeSSEResponse(normal_prose_lines)):
            out_normal, _ = default_rep_model.generate_stream(
                [Message(role="user", content="summarize")],
                [{"type": "function", "function": {"name": "read_file"}}],
            )
        self.assertIsNone(default_rep_model.get_last_runaway_abort())
        self.assertIn("FINAL_VALID_END", out_normal)


class TestCancellableHttpTransport(unittest.TestCase):
    """End-to-end real socket / HTTP server tests for true mid-request Esc cancellation."""

    def _start_stalling_tcp_server(
        self,
        *,
        read_request: bool = True,
    ) -> tuple[
        int, threading.Event, threading.Event, threading.Event, list[int], Callable[[], None]
    ]:
        """Starts a raw loopback TCP server that accepts a connection and stalls before replying."""
        import socket

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        srv.settimeout(5.0)
        port = srv.getsockname()[1]

        accepted = threading.Event()
        client_closed = threading.Event()
        stop_server = threading.Event()
        accepted_count = [0]

        def _serve() -> None:
            while not stop_server.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                accepted_count[0] += 1
                try:
                    conn.settimeout(2.0)
                    if read_request:
                        buf = b""
                        while b"\r\n\r\n" not in buf:
                            chunk = conn.recv(4096)
                            if not chunk:
                                break
                            buf += chunk
                    accepted.set()
                    # Stall without sending status line/headers until client closes or stop_server triggers.
                    conn.settimeout(0.05)
                    while not stop_server.is_set():
                        try:
                            data = conn.recv(1024)
                            if data == b"":
                                client_closed.set()
                                break
                        except TimeoutError:
                            continue
                        except OSError:
                            client_closed.set()
                            break
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()

        def _cleanup() -> None:
            stop_server.set()
            try:
                srv.close()
            except OSError:
                pass
            thread.join(timeout=2.0)

        return port, accepted, client_closed, stop_server, accepted_count, _cleanup

    def test_mid_request_ttfb_stall_aborts_promptly_for_streaming_and_blocking(self):
        """Invariant: cancel_probe aborts a request stalled before HTTP headers/TTFB in <0.5s."""
        import time

        for mode in ("stream", "blocking"):
            with self.subTest(mode=mode):
                port, accepted, client_closed, _stop, accepted_count, cleanup = (
                    self._start_stalling_tcp_server(read_request=True)
                )
                try:
                    cancel_event = threading.Event()
                    m = HttpChatModel(
                        base_url=f"http://127.0.0.1:{port}/v1",
                        model="slow-reasoning",
                        timeout=30.0,
                        retry=RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0),
                    )
                    m.set_cancel_probe(cancel_event.is_set)

                    cancel_triggered_at = [0.0]

                    def _trigger_after_request_arrives() -> None:
                        if accepted.wait(timeout=3.0):
                            cancel_triggered_at[0] = time.monotonic()
                            cancel_event.set()

                    trigger = threading.Thread(target=_trigger_after_request_arrives, daemon=True)
                    trigger.start()

                    memory = Memory(system_prompt="sys", user_prompt="go")
                    loop = AgentLoop(model=m, memory=memory, tools=ToolRegistry(env=MagicMock()))
                    with self.assertRaises(ModelCancelledError):
                        if mode == "stream":
                            loop.step(1, on_stream=lambda _ev: None)
                        else:
                            loop.step(1)

                    elapsed = time.monotonic() - cancel_triggered_at[0]
                    trigger.join(timeout=2.0)
                    self.assertGreater(cancel_triggered_at[0], 0.0)
                    self.assertLess(elapsed, 0.5)
                    self.assertEqual(accepted_count[0], 1)
                    self.assertTrue(client_closed.wait(timeout=1.0))
                    # Memory must remain untouched (no assistant message committed on mid-request cancel).
                    self.assertEqual(
                        [msg.role for msg in memory.get_messages()], ["system", "user"]
                    )
                finally:
                    cleanup()

    def test_mid_sse_stream_inter_chunk_stall_aborts_promptly(self):
        """Invariant: cancel_probe aborts an SSE stream stalled between chunks in <0.5s."""
        import time

        release = threading.Event()
        cancel_event = threading.Event()
        cancel_set_at = [0.0]

        class StallingSSEHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n')
                self.wfile.flush()
                # Stall indefinitely waiting before second chunk.
                release.wait(timeout=10.0)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StallingSSEHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            m = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="stalling-sse",
                timeout=30.0,
            )
            m.set_cancel_probe(cancel_event.is_set)
            events: list[StreamEvent] = []

            def _on_event(ev: StreamEvent) -> None:
                events.append(ev)
                if ev.kind == STREAM_TEXT and not cancel_event.is_set():
                    cancel_set_at[0] = time.monotonic()
                    cancel_event.set()

            with self.assertRaises(ModelCancelledError):
                m.generate_stream(
                    [Message(role="user", content="hi")],
                    [],
                    on_event=_on_event,
                )

            elapsed = time.monotonic() - cancel_set_at[0]
            self.assertGreater(cancel_set_at[0], 0.0)
            self.assertLess(elapsed, 0.5)
            self.assertEqual(events, [StreamEvent(kind=STREAM_TEXT, text="Hel")])
        finally:
            release.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_default_ssl_context_enforces_tls_1_2_minimum(self):
        """Invariant: default TLS client context disallows TLSv1 / TLSv1.1 (minimum TLSv1.2)."""
        import ssl

        from core.http_transport import _default_ssl_context

        ctx = _default_ssl_context()
        self.assertGreaterEqual(ctx.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_tls_handshake_stall_aborts_promptly_on_cancel_probe(self):
        """Invariant: cancel_probe aborts a stalled TLS handshake in <0.5s."""
        import time
        import urllib.request

        from core.http_transport import open_cancellable_request

        port, accepted, client_closed, _stop, accepted_count, cleanup = (
            self._start_stalling_tcp_server(read_request=False)
        )
        try:
            cancel_event = threading.Event()
            cancel_set_at = [0.0]

            def _trigger() -> None:
                if accepted.wait(timeout=3.0):
                    cancel_set_at[0] = time.monotonic()
                    cancel_event.set()

            trigger = threading.Thread(target=_trigger, daemon=True)
            trigger.start()

            req = urllib.request.Request(
                f"https://127.0.0.1:{port}/v1/chat/completions",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(ModelCancelledError):
                open_cancellable_request(req, timeout=30.0, cancel_probe=cancel_event.is_set)

            elapsed = time.monotonic() - cancel_set_at[0]
            trigger.join(timeout=2.0)
            self.assertGreater(cancel_set_at[0], 0.0)
            self.assertLess(elapsed, 0.5)
            self.assertEqual(accepted_count[0], 1)
            self.assertTrue(client_closed.wait(timeout=1.0))
        finally:
            cleanup()

    def test_cancellable_transport_200_chunked_sse_4xx_5xx_retry_timeout_and_redirects(self):
        """Invariant: cancellable transport preserves 200 JSON, chunked SSE, 4xx, 5xx retry, timeout, and redirects."""
        import time

        state = {"transient_hits": 0, "redirect_hits": 0, "seen_auth_after_cross_origin": None}
        release_timeout = threading.Event()

        class MultiHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length > 0 else b""

            def do_POST(self) -> None:
                body = self._read_body()
                if self.path == "/json/chat/completions":
                    payload = json.dumps(
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {
                                        "role": "assistant",
                                        "content": "json-ok:" + ("x" * 24576),
                                    },
                                }
                            ],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 4},
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    # Flush in multiple writes to exercise multi-packet reads across Connection: close.
                    for i in range(0, len(payload), 4096):
                        self.wfile.write(payload[i : i + 4096])
                        self.wfile.flush()
                    return

                if self.path == "/chunked/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for chunk in (
                        b'data: {"choices": [{"delta": {"content": "Chunked "}}]}\n\n',
                        b'data: {"choices": [{"delta": {"content": "SSE!"}}]}\n\n',
                        b'data: {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}\n\n',
                        b"data: [DONE]\n\n",
                    ):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                if self.path == "/err401/chat/completions":
                    err = b'{"error": {"message": "unauthorized"}}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                if self.path == "/retry503/chat/completions":
                    state["transient_hits"] += 1
                    if state["transient_hits"] == 1:
                        err = b"upstream busy"
                        self.send_response(503)
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    ok = json.dumps(
                        {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(ok)))
                    self.end_headers()
                    self.wfile.write(ok)
                    return

                if self.path == "/timeout/chat/completions":
                    release_timeout.wait(timeout=5.0)
                    return

                if self.path == "/redir307/chat/completions":
                    state["redirect_hits"] += 1
                    self.send_response(307)
                    self.send_header("Location", "/redir-target/chat/completions")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if self.path == "/redir-target/chat/completions":
                    parsed = json.loads(body.decode("utf-8"))
                    ok = json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"redirected:{parsed['model']}",
                                    }
                                }
                            ]
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(ok)))
                    self.end_headers()
                    self.wfile.write(ok)
                    return

                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                if self.path == "/cross-target":
                    state["seen_auth_after_cross_origin"] = self.headers.get("Authorization")
                    ok = b"ok"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(ok)))
                    self.end_headers()
                    self.wfile.write(ok)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MultiHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Normal 200 JSON over cancellable transport
            m_json = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/json",
                model="m-json",
                retry=RetryPolicy(max_attempts=2, base_delay=0.0, max_delay=0.0),
            )
            m_json.set_cancel_probe(lambda: False)
            content, calls = m_json.generate([Message(role="user", content="hi")], [])
            self.assertEqual(content, "json-ok:" + ("x" * 24576))
            self.assertEqual(calls, [])
            self.assertEqual(m_json.get_last_step_usage()["prompt_tokens"], 11)

            # 2. Chunked Transfer-Encoding SSE streaming over cancellable transport
            m_sse = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/chunked",
                model="m-sse",
            )
            m_sse.set_cancel_probe(lambda: False)
            sse_events: list[StreamEvent] = []
            sse_text, sse_calls = m_sse.generate_stream(
                [Message(role="user", content="hi")],
                [],
                on_event=sse_events.append,
            )
            self.assertEqual(sse_text, "Chunked SSE!")
            self.assertEqual(sse_calls, [])
            self.assertEqual(
                [e.text for e in sse_events if e.kind == STREAM_TEXT],
                ["Chunked ", "SSE!"],
            )
            self.assertEqual(m_sse.get_last_step_usage()["prompt_tokens"], 9)

            # 3. 401 NonRetryableModelError fails immediately
            m_401 = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/err401",
                model="m-401",
                retry=RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0),
            )
            m_401.set_cancel_probe(lambda: False)
            with self.assertRaises(NonRetryableModelError) as ctx_401:
                m_401.generate([Message(role="user", content="hi")], [])
            self.assertEqual(ctx_401.exception.status_code, 401)
            self.assertIn("unauthorized", str(ctx_401.exception))

            # 4. 503 transient failure retries and recovers cleanly
            m_503 = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/retry503",
                model="m-503",
                retry=RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0),
            )
            m_503.set_cancel_probe(lambda: False)
            rec_text, _ = m_503.generate([Message(role="user", content="hi")], [])
            self.assertEqual(rec_text, "recovered")
            self.assertEqual(state["transient_hits"], 2)

            # 5. Socket timeout raises TimeoutError promptly when stalled
            m_to = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/timeout",
                model="m-to",
                timeout=0.15,
                retry=RetryPolicy(max_attempts=1, base_delay=0.0, max_delay=0.0),
            )
            m_to.set_cancel_probe(lambda: False)
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                m_to.generate([Message(role="user", content="hi")], [])
            self.assertLess(time.monotonic() - t0, 1.5)

            # 6. 307 redirect preserves POST method and JSON body
            m_redir = HttpChatModel(
                base_url=f"http://127.0.0.1:{port}/redir307",
                model="m-redir",
            )
            m_redir.set_cancel_probe(lambda: False)
            redir_text, _ = m_redir.generate([Message(role="user", content="hi")], [])
            self.assertEqual(redir_text, "redirected:m-redir")
            self.assertEqual(state["redirect_hits"], 1)

            # 7. Cross-origin 301 redirect strips Authorization header
            import urllib.request

            from core.http_transport import open_cancellable_request

            class Origin1Handler(http.server.BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length:
                        self.rfile.read(length)
                    self.send_response(301)
                    self.send_header("Location", f"http://127.0.0.1:{port}/cross-target")
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def log_message(self, format: str, *args: object) -> None:
                    return None

            srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Origin1Handler)
            port2 = srv2.server_address[1]
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port2}/start",
                    data=b"{}",
                    headers={"Authorization": "Bearer secret-token"},
                    method="POST",
                )
                with open_cancellable_request(req, timeout=5.0, cancel_probe=lambda: False) as r:
                    self.assertEqual(r.read(), b"ok")
                self.assertIsNone(state["seen_auth_after_cross_origin"])
            finally:
                srv2.shutdown()
                srv2.server_close()
                t2.join(timeout=2.0)
        finally:
            release_timeout.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cancellable_transport_http_proxy_no_proxy_and_connect_cancel(self):
        """Invariant: HTTP_PROXY / NO_PROXY routing works and stalled HTTPS CONNECT tunnels cancel in <0.5s."""
        import os
        import time
        import urllib.request

        from core.http_transport import open_cancellable_request

        seen_proxy_reqs: list[tuple[str, str | None]] = []

        class ProxyHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                seen_proxy_reqs.append((self.path, self.headers.get("Proxy-Authorization")))
                body = b'{"proxied": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        proxy_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
        proxy_port = proxy_srv.server_address[1]
        proxy_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
        proxy_thread.start()
        try:
            env_patch = {
                "HTTP_PROXY": f"http://alice:s3cr3t@127.0.0.1:{proxy_port}",
                "http_proxy": f"http://alice:s3cr3t@127.0.0.1:{proxy_port}",
                "NO_PROXY": "",
                "no_proxy": "",
            }
            with patch.dict(os.environ, env_patch, clear=False):
                req = urllib.request.Request(
                    "http://upstream.example.invalid:8080/v1/chat/completions",
                    data=b"{}",
                    method="POST",
                )
                with open_cancellable_request(req, timeout=5.0, cancel_probe=lambda: False) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"proxied": True})

            self.assertEqual(len(seen_proxy_reqs), 1)
            self.assertEqual(
                seen_proxy_reqs[0][0], "http://upstream.example.invalid:8080/v1/chat/completions"
            )
            self.assertTrue((seen_proxy_reqs[0][1] or "").startswith("Basic "))

            # NO_PROXY bypasses the proxy and talks directly to the loopback target.
            with patch.dict(
                os.environ,
                {
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "http_proxy": "http://127.0.0.1:1",
                    "NO_PROXY": "127.0.0.1",
                    "no_proxy": "127.0.0.1",
                },
                clear=False,
            ):
                req_direct = urllib.request.Request(
                    f"http://127.0.0.1:{proxy_port}/direct",
                    data=b"{}",
                    method="POST",
                )
                with open_cancellable_request(
                    req_direct, timeout=5.0, cancel_probe=lambda: False
                ) as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"proxied": True})
            self.assertEqual(seen_proxy_reqs[-1][0], "/direct")
        finally:
            proxy_srv.shutdown()
            proxy_srv.server_close()
            proxy_thread.join(timeout=2.0)

        # Stalled HTTPS proxy CONNECT tunnel aborts promptly on cancel_probe.
        stall_port, accepted, client_closed, _stop, _count, cleanup = (
            self._start_stalling_tcp_server(read_request=True)
        )
        try:
            cancel_event = threading.Event()
            cancel_set_at = [0.0]

            def _trigger() -> None:
                if accepted.wait(timeout=3.0):
                    cancel_set_at[0] = time.monotonic()
                    cancel_event.set()

            trigger = threading.Thread(target=_trigger, daemon=True)
            trigger.start()
            with patch.dict(
                os.environ,
                {
                    "HTTPS_PROXY": f"http://127.0.0.1:{stall_port}",
                    "https_proxy": f"http://127.0.0.1:{stall_port}",
                    "NO_PROXY": "",
                    "no_proxy": "",
                },
                clear=False,
            ):
                req_https = urllib.request.Request(
                    "https://upstream.example.invalid/v1/chat/completions",
                    data=b"{}",
                    method="POST",
                )
                with self.assertRaises(ModelCancelledError):
                    open_cancellable_request(
                        req_https, timeout=30.0, cancel_probe=cancel_event.is_set
                    )

            elapsed = time.monotonic() - cancel_set_at[0]
            trigger.join(timeout=2.0)
            self.assertGreater(cancel_set_at[0], 0.0)
            self.assertLess(elapsed, 0.5)
            self.assertTrue(client_closed.wait(timeout=1.0))
        finally:
            cleanup()


if __name__ == "__main__":
    unittest.main()
