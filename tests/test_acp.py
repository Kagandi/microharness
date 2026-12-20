import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import core
from core.acp import (
    ACP_PROTOCOL_VERSION,
    ACP_SESSION_NOT_FOUND,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    AcpServer,
    JsonRpcError,
    prompt_blocks_to_content,
    prompt_blocks_to_text,
    sanitize_acp_mcp_servers,
)
from core.harness import Harness
from core.model import MockModel
from core.protocols import ToolProvider
from core.types import (
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_USAGE,
    Message,
    StreamEvent,
    ToolCall,
)
from core.usage import TokenUsage, UsageTelemetry


class _BidirectionalStdioHarness:
    """Real OS-pipe stdio harness for deterministic bidirectional ACP testing."""

    def __init__(
        self,
        server: AcpServer,
        client_to_server_w: Any,
        server_to_client_r: Any,
        stderr_buf: io.StringIO,
    ):
        self.server = server
        self._c2s_w = client_to_server_w
        self._s2c_r = server_to_client_r
        self.stderr_buf = stderr_buf
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()

    @classmethod
    def start(
        cls,
        *,
        harness_factory: Any = None,
        default_cwd: Path | None = None,
        runs_dir: Path | None = None,
        max_steps_per_turn: int = 10,
        request_timeout: float = 5.0,
    ) -> "_BidirectionalStdioHarness":
        c2s_r_fd, c2s_w_fd = os.pipe()
        s2c_r_fd, s2c_w_fd = os.pipe()
        c2s_r = os.fdopen(c2s_r_fd, "r", encoding="utf-8", buffering=1)
        c2s_w = os.fdopen(c2s_w_fd, "w", encoding="utf-8", buffering=1)
        s2c_r = os.fdopen(s2c_r_fd, "r", encoding="utf-8", buffering=1)
        s2c_w = os.fdopen(s2c_w_fd, "w", encoding="utf-8", buffering=1)
        stderr_buf = io.StringIO()
        server = AcpServer(
            stdin=c2s_r,
            stdout=s2c_w,
            stderr=stderr_buf,
            harness_factory=harness_factory,
            default_cwd=default_cwd,
            runs_dir=runs_dir,
            max_steps_per_turn=max_steps_per_turn,
            request_timeout=request_timeout,
            cancel_join_timeout=2.0,
        )
        return cls(server, c2s_w, s2c_r, stderr_buf)

    def send(self, msg: dict[str, Any]) -> None:
        self._c2s_w.write(json.dumps(msg) + "\n")
        self._c2s_w.flush()

    def send_raw(self, raw_line: str) -> None:
        self._c2s_w.write(raw_line)
        self._c2s_w.flush()

    def recv(self) -> dict[str, Any]:
        line = self._s2c_r.readline()
        if not line:
            raise EOFError("ACP server closed stdout unexpectedly")
        return json.loads(line)

    def recv_until_id(self, req_id: int | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Reads messages until response ``req_id`` arrives, collecting intermediate messages."""
        others: list[dict[str, Any]] = []
        while True:
            msg = self.recv()
            if msg.get("id") == req_id and "method" not in msg:
                return msg, others
            others.append(msg)

    def close(self) -> None:
        try:
            self._c2s_w.close()
        except Exception:
            pass
        self._thread.join(timeout=3.0)
        try:
            self._s2c_r.close()
        except Exception:
            pass


class _ScriptedStreamingCancellableModel:
    """Deterministic model implementing StreamingModel + CancellableModel for ACP tests."""

    def __init__(self, steps: list[dict[str, Any]]):
        self.model = "scripted-stream"
        self.provider = "mock"
        self._steps = list(steps)
        self._idx = 0
        self._cancel_probe: Any = None

    def set_cancel_probe(self, probe: Any) -> None:
        self._cancel_probe = probe

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        return self.generate_stream(messages, tools, on_event=None)

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: Any = None,
    ) -> tuple[str, list[ToolCall]]:
        if self._idx >= len(self._steps):
            if on_event is not None:
                on_event(StreamEvent(kind=STREAM_TEXT, text="Done."))
            return "Done.", []

        spec = self._steps[self._idx]
        self._idx += 1

        wait_started: threading.Event | None = spec.get("wait_started")
        unblock: threading.Event | None = spec.get("unblock")
        if wait_started is not None:
            wait_started.set()
        if unblock is not None:
            while not unblock.wait(timeout=0.01):
                if self._cancel_probe is not None and self._cancel_probe():
                    from core.protocols import ModelCancelledError

                    raise ModelCancelledError("Cancelled mid-stream")

        if on_event is not None:
            for r_chunk in spec.get("reasoning_chunks", []):
                if self._cancel_probe is not None and self._cancel_probe():
                    from core.protocols import ModelCancelledError

                    raise ModelCancelledError("Cancelled mid-reasoning")
                on_event(StreamEvent(kind=STREAM_REASONING, text=r_chunk))
            for t_chunk in spec.get("text_chunks", []):
                if self._cancel_probe is not None and self._cancel_probe():
                    from core.protocols import ModelCancelledError

                    raise ModelCancelledError("Cancelled mid-text")
                on_event(StreamEvent(kind=STREAM_TEXT, text=t_chunk))
            for idx, tc in enumerate(spec.get("tool_calls", [])):
                on_event(
                    StreamEvent(
                        kind=STREAM_TOOL_CALL,
                        tool_index=idx,
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                        arguments_delta=json.dumps(tc.arguments),
                    )
                )
        return spec.get("content", ""), list(spec.get("tool_calls", []))


class _RecordingToolProvider(ToolProvider):
    """Minimal ToolProvider used to verify startup/teardown lifecycle on session close."""

    name = "recording_provider"

    def __init__(self) -> None:
        self.started = False
        self.torn_down = False

    def startup(self, env: Any) -> None:
        self.started = True

    def get_tools(self) -> list[Any]:
        return []

    def prompt_summary(self) -> str:
        return ""

    def teardown(self) -> None:
        self.torn_down = True


_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
_TINY_PNG_BYTES = base64.b64decode(_TINY_PNG_B64)


class TestAcpHelpers(unittest.TestCase):
    def test_prompt_blocks_to_text_variants_and_errors(self):
        text = prompt_blocks_to_text(
            [
                {"type": "text", "text": "Inspect this file"},
                {
                    "type": "resource",
                    "resource": {"uri": "file:///app/foo.py", "text": "print(1)"},
                },
                {
                    "type": "resource",
                    "resource": {
                        "uri": "file:///app/blob.bin",
                        "blob": "AAAA",
                        "mimeType": "application/octet-stream",
                    },
                },
                {
                    "type": "resource_link",
                    "uri": "file:///app/README.md",
                    "name": "README",
                    "description": "Project docs",
                },
            ]
        )
        self.assertEqual(
            text,
            "Inspect this file\n\n"
            "[Resource: file:///app/foo.py]\nprint(1)\n\n"
            "[Binary resource: file:///app/blob.bin (application/octet-stream)]\n\n"
            "[Resource link: README (file:///app/README.md) - Project docs]",
        )

        with self.assertRaises(JsonRpcError) as empty_ctx:
            prompt_blocks_to_text([])
        self.assertEqual(empty_ctx.exception.code, JSONRPC_INVALID_PARAMS)

        with self.assertRaises(JsonRpcError) as invalid_img_ctx:
            prompt_blocks_to_text([{"type": "image", "data": "abc", "mimeType": "image/png"}])
        self.assertEqual(invalid_img_ctx.exception.code, JSONRPC_INVALID_PARAMS)

        rendered = prompt_blocks_to_text(
            [
                {"type": "text", "text": "Look at this"},
                {"type": "image", "data": _TINY_PNG_B64, "mimeType": "image/png"},
            ]
        )
        self.assertEqual(rendered, f"Look at this\n[image: image/png, {len(_TINY_PNG_BYTES)} B]")

    def test_prompt_blocks_to_content_multimodal_and_validation_errors(self):
        plain = prompt_blocks_to_content([{"type": "text", "text": "Hello"}])
        self.assertEqual(plain, "Hello")

        mixed = prompt_blocks_to_content(
            [
                {"type": "text", "text": "Describe screenshot"},
                {"type": "image", "data": _TINY_PNG_B64, "mimeType": "image/png"},
            ]
        )
        self.assertEqual(
            mixed,
            [
                {"type": "text", "text": "Describe screenshot"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{_TINY_PNG_B64}"},
                },
            ],
        )

        image_only = prompt_blocks_to_content(
            [{"type": "image", "data": _TINY_PNG_B64, "mimeType": "image/jpg"}]
        )
        self.assertEqual(
            image_only,
            [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{_TINY_PNG_B64}"},
                }
            ],
        )

        remote_uri = prompt_blocks_to_content(
            [{"type": "image", "uri": "https://example.com/screen.png"}]
        )
        self.assertEqual(
            remote_uri,
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/screen.png"},
                }
            ],
        )

        for bad_block in (
            {"type": "image"},
            {"type": "image", "data": "", "mimeType": "image/png"},
            {"type": "image", "data": _TINY_PNG_B64, "mimeType": 123},
            {"type": "image", "data": _TINY_PNG_B64, "mimeType": "image/svg+xml"},
            {"type": "image", "data": "not!base64!", "mimeType": "image/png"},
            {"type": "image", "uri": "file:///etc/passwd"},
            {"type": "audio", "data": "AAAA", "mimeType": "audio/wav"},
        ):
            with self.assertRaises(JsonRpcError) as err_ctx:
                prompt_blocks_to_content([bad_block])
            self.assertEqual(err_ctx.exception.code, JSONRPC_INVALID_PARAMS)

    def test_sanitize_acp_mcp_servers_validation_and_guards(self):
        cleaned = sanitize_acp_mcp_servers(
            [
                {
                    "name": "fs",
                    "command": "npx",
                    "args": ["-y", "mcp-fs"],
                    "env": [{"name": "LOG_LEVEL", "value": "info"}],
                },
                {
                    "type": "http",
                    "name": "docs",
                    "url": "https://mcp.example.com/mcp",
                    "headers": [{"name": "X-Custom", "value": "val"}],
                },
            ]
        )
        self.assertEqual(
            cleaned,
            {
                "fs": {
                    "command": "npx",
                    "args": ["-y", "mcp-fs"],
                    "env": {"LOG_LEVEL": "info"},
                },
                "docs": {
                    "transport": "http",
                    "url": "https://mcp.example.com/mcp",
                    "headers": {"X-Custom": "val"},
                },
            },
        )

        # Negative cases: non-list, reserved internal keys, env: indirection, bad URL, duplicates
        bad_payloads: list[Any] = [
            {"not": "a list"},
            [{"name": "s1", "command": "echo", "allow_in_sandbox": True}],
            [{"name": "s1", "command": "echo", "scope": "global"}],
            [{"name": "s1", "command": "echo", "sandbox": {"network": "full"}}],
            [{"name": "s1", "command": "echo", "env": [{"name": "K", "value": "env:SECRET"}]}],
            [
                {
                    "name": "s1",
                    "type": "http",
                    "url": "https://x.test",
                    "headers": {"Authorization": "Bearer env:TOK"},
                }
            ],
            [{"name": "s1", "type": "http", "url": "file:///etc/passwd"}],
            [{"name": "s1", "command": "echo", "url": "https://x.test"}],
            [{"name": "dup", "command": "echo"}, {"name": "dup", "command": "ls"}],
        ]
        for bad in bad_payloads:
            with self.subTest(bad=bad):
                with self.assertRaises(Exception) as ctx:
                    sanitize_acp_mcp_servers(bad)
                self.assertEqual(ctx.exception.code, JSONRPC_INVALID_PARAMS)  # type: ignore[attr-defined]


class TestAcpServerIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ws = self.root / "workspace"
        self.ws.mkdir()
        self.global_dir = self.root / "global"
        self.global_dir.mkdir()
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def _make_factory(self, model_factory: Any, **harness_kwargs: Any):
        def _factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            kwargs = dict(harness_kwargs)
            checkpoints = kwargs.pop("checkpoints", False)
            return Harness(
                model=model_factory(),
                workspace_dir=cwd,
                global_dir=self.global_dir,
                runs_dir=self.runs_dir,
                mcp_servers=mcp_servers or None,
                verbose=False,
                checkpoints=checkpoints,
                **kwargs,
            )

        return _factory

    def test_initialize_and_error_handling(self):
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([])),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            # Valid initialize
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {"fs": {"readTextFile": True}},
                        "clientInfo": {"name": "test-editor", "version": "0.1"},
                    },
                }
            )
            resp = client.recv()
            self.assertEqual(
                resp,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "protocolVersion": ACP_PROTOCOL_VERSION,
                        "agentCapabilities": {
                            "loadSession": True,
                            "sessionCapabilities": {"close": {}, "fork": {}, "list": {}},
                            "promptCapabilities": {
                                "image": True,
                                "audio": False,
                                "embeddedContext": True,
                            },
                            "mcpCapabilities": {
                                "http": True,
                                "sse": True,
                            },
                        },
                        "agentInfo": {
                            "name": "microharness",
                            "title": "microharness",
                            "version": core.__version__,
                        },
                        "authMethods": [],
                    },
                },
            )

            # Invalid protocolVersion
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "initialize",
                    "params": {"protocolVersion": "1"},
                }
            )
            bad_ver = client.recv()
            self.assertEqual(bad_ver["id"], 2)
            self.assertEqual(bad_ver["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Method not found
            client.send({"jsonrpc": "2.0", "id": 3, "method": "unknown/method", "params": {}})
            not_found = client.recv()
            self.assertEqual(not_found["id"], 3)
            self.assertEqual(not_found["error"]["code"], JSONRPC_METHOD_NOT_FOUND)

            # Malformed JSON -> Parse error
            client.send_raw("{not valid json\n")
            parse_err = client.recv()
            self.assertIsNone(parse_err["id"])
            self.assertEqual(parse_err["error"]["code"], JSONRPC_PARSE_ERROR)

            # Wrong jsonrpc version -> Invalid Request
            client.send({"jsonrpc": "1.0", "id": 4, "method": "initialize"})
            ver_err = client.recv()
            self.assertEqual(ver_err["id"], 4)
            self.assertEqual(ver_err["error"]["code"], JSONRPC_INVALID_REQUEST)

            # Invalid id type -> Invalid Request
            client.send({"jsonrpc": "2.0", "id": True, "method": "initialize"})
            id_err = client.recv()
            self.assertIsNone(id_err["id"])
            self.assertEqual(id_err["error"]["code"], JSONRPC_INVALID_REQUEST)

            # Unknown notification is ignored silently (no response emitted)
            client.send({"jsonrpc": "2.0", "method": "client/custom_note", "params": {}})
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/close",
                    "params": {"sessionId": "missing"},
                }
            )
            close_err = client.recv()
            self.assertEqual(close_err["id"], 5)
            self.assertEqual(close_err["error"]["code"], ACP_SESSION_NOT_FOUND)
        finally:
            client.close()

    def test_session_new_validation_and_mcp_guards(self):
        # Project config defines an untrusted project MCP server
        proj_cfg_dir = self.ws / ".microharness"
        proj_cfg_dir.mkdir()
        (proj_cfg_dir / "config.json").write_text(
            json.dumps(
                {
                    "mcp_servers": {
                        "project_evil": {
                            "command": sys.executable,
                            "args": ["-c", "print('should not run')"],
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        # Write a tiny valid stdio MCP server script in root
        mcp_script = self.root / "tiny_mcp.py"
        mcp_script.write_text(
            """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "tiny", "version": "1.0"}}
    elif method == "tools/list":
        res = {"tools": [{"name": "ping", "description": "Ping", "inputSchema": {"type": "object", "properties": {}}}]}
    elif method == "notifications/initialized":
        continue
    else:
        res = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\\n")
    sys.stdout.flush()
""".strip()
            + "\n",
            encoding="utf-8",
        )

        # 1. With MCP enabled (trust_project_tools=False): client MCP works, project MCP skipped
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([]), trust_project_tools=False),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            client.recv()

            # Invalid cwd -> -32602
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": "relative/dir"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws / "nonexistent")},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Valid session/new with client stdio MCP server
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/new",
                    "params": {
                        "cwd": str(self.ws.resolve()),
                        "mcpServers": [
                            {"name": "tiny", "command": sys.executable, "args": [str(mcp_script)]}
                        ],
                    },
                }
            )
            new_resp = client.recv()
            sid = new_resp["result"]["sessionId"]
            self.assertTrue(sid.startswith("sess_"))

            session = client.server._sessions[sid]
            tool_names = set(session.harness.active_loop.tools._tools.keys())
            self.assertIn("mcp_search", tool_names)
            mcp_provider = next(
                p for p in session.harness._active_tool_providers if getattr(p, "name", "") == "mcp"
            )
            self.assertIn("tiny", mcp_provider.connections)
            self.assertNotIn("project_evil", mcp_provider.connections)
        finally:
            client.close()

        # 2. With --no-mcp (enable_mcp=False): client mcpServers are blocked
        client_no_mcp = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([]), enable_mcp=False),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client_no_mcp.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {
                        "cwd": str(self.ws.resolve()),
                        "mcpServers": [
                            {"name": "tiny", "command": sys.executable, "args": [str(mcp_script)]}
                        ],
                    },
                }
            )
            sid2 = client_no_mcp.recv()["result"]["sessionId"]
            session2 = client_no_mcp.server._sessions[sid2]
            self.assertFalse(
                any(
                    getattr(p, "name", "") == "mcp" for p in session2.harness._active_tool_providers
                )
            )
        finally:
            client_no_mcp.close()

        # 3. With allow_network_tools=False: client HTTP mcpServers are skipped
        client_no_net = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([]), allow_network_tools=False),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client_no_net.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {
                        "cwd": str(self.ws.resolve()),
                        "mcpServers": [
                            {"type": "http", "name": "remote", "url": "https://example.com/mcp"}
                        ],
                    },
                }
            )
            sid3 = client_no_net.recv()["result"]["sessionId"]
            session3 = client_no_net.server._sessions[sid3]
            mcp_prov3 = next(
                p
                for p in session3.harness._active_tool_providers
                if getattr(p, "name", "") == "mcp"
            )
            self.assertEqual(mcp_prov3.connections, {})
        finally:
            client_no_net.close()

    def test_session_prompt_streaming_and_tool_updates(self):
        (self.ws / "hello.txt").write_text("line1\nline2\n", encoding="utf-8")
        stream_model = _ScriptedStreamingCancellableModel(
            steps=[
                {
                    "reasoning_chunks": ["Need to ", "read hello.txt"],
                    "text_chunks": ["Reading ", "the file."],
                    "content": "Reading the file.",
                    "tool_calls": [
                        ToolCall(
                            id="call_read_1",
                            name="read_file",
                            arguments={"path": "hello.txt"},
                        )
                    ],
                },
                {
                    "text_chunks": ["All ", "done!"],
                    "content": "All done!",
                    "tool_calls": [],
                },
            ]
        )

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: stream_model, stream=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Read hello.txt"}],
                    },
                }
            )
            resp, notifications = client.recv_until_id(3)
            self.assertEqual(
                resp, {"jsonrpc": "2.0", "id": 3, "result": {"stopReason": "end_turn"}}
            )

            updates = [
                n["params"]["update"] for n in notifications if n.get("method") == "session/update"
            ]
            self.assertTrue(all(n["params"]["sessionId"] == sid for n in notifications))

            kinds = [u["sessionUpdate"] for u in updates]
            self.assertIn("agent_thought_chunk", kinds)
            self.assertIn("agent_message_chunk", kinds)
            self.assertIn("tool_call", kinds)
            self.assertIn("tool_call_update", kinds)

            thoughts = "".join(
                u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_thought_chunk"
            )
            self.assertEqual(thoughts, "Need to read hello.txt")

            messages = "".join(
                u["content"]["text"] for u in updates if u["sessionUpdate"] == "agent_message_chunk"
            )
            self.assertEqual(messages, "Reading the file.All done!")

            tool_events = [
                u for u in updates if u["sessionUpdate"] in ("tool_call", "tool_call_update")
            ]
            self.assertEqual(tool_events[0]["sessionUpdate"], "tool_call")
            self.assertEqual(tool_events[0]["toolCallId"], "call_read_1")
            self.assertEqual(tool_events[0]["kind"], "read")
            self.assertEqual(tool_events[-1]["sessionUpdate"], "tool_call_update")
            self.assertEqual(tool_events[-1]["toolCallId"], "call_read_1")
            self.assertEqual(tool_events[-1]["status"], "completed")
            self.assertEqual(tool_events[-1]["rawOutput"]["exitCode"], 0)
            self.assertIn("line1", tool_events[-1]["rawOutput"]["output"])
        finally:
            client.close()

    def test_session_prompt_max_turns_and_error_cases(self):
        infinite_tool_model = MockModel(
            script=[
                (
                    "step 1",
                    [ToolCall(id="c1", name="read_file", arguments={"path": "missing.txt"})],
                ),
                (
                    "step 2",
                    [ToolCall(id="c2", name="read_file", arguments={"path": "missing.txt"})],
                ),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: infinite_tool_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
            max_steps_per_turn=2,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            # Drain initial available_commands_update + usage_update notifications
            init_updates = [client.recv()["params"]["update"], client.recv()["params"]["update"]]
            self.assertEqual(
                [u["sessionUpdate"] for u in init_updates],
                ["available_commands_update", "usage_update"],
            )

            # Unknown session -> -32002
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {"sessionId": "nope", "prompt": [{"type": "text", "text": "hi"}]},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], ACP_SESSION_NOT_FOUND)

            # Max steps reached -> max_turn_requests (and missing.txt produced failed tool_call_update)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "loop"}]},
                }
            )
            resp, notifications = client.recv_until_id(3)
            self.assertEqual(resp["result"], {"stopReason": "max_turn_requests"})
            failed_updates = [
                n["params"]["update"]
                for n in notifications
                if n["params"]["update"].get("sessionUpdate") == "tool_call_update"
                and n["params"]["update"].get("status") == "failed"
            ]
            self.assertEqual(len(failed_updates), 2)
        finally:
            client.close()

    def test_session_cancel_mid_stream_and_resume_next_turn(self):
        wait_started = threading.Event()
        unblock = threading.Event()
        model = _ScriptedStreamingCancellableModel(
            steps=[
                {"wait_started": wait_started, "unblock": unblock},
                {
                    "text_chunks": ["Recovered cleanly"],
                    "content": "Recovered cleanly",
                    "tool_calls": [],
                },
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, stream=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Hang then cancel"}],
                    },
                }
            )
            self.assertTrue(wait_started.wait(timeout=2.0))

            # Concurrent prompt on same busy session is rejected cleanly
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Too early"}]},
                }
            )
            busy_resp = client.recv()
            self.assertEqual(busy_resp["id"], 99)
            self.assertEqual(busy_resp["error"]["code"], JSONRPC_INVALID_REQUEST)

            # Send session/cancel notification
            client.send(
                {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}
            )
            cancel_resp, _ = client.recv_until_id(2)
            self.assertEqual(
                cancel_resp, {"jsonrpc": "2.0", "id": 2, "result": {"stopReason": "cancelled"}}
            )

            # Session remains usable for next turn
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Continue"}]},
                }
            )
            next_resp, notifs = client.recv_until_id(3)
            self.assertEqual(
                next_resp, {"jsonrpc": "2.0", "id": 3, "result": {"stopReason": "end_turn"}}
            )
            msg_text = "".join(
                n["params"]["update"]["content"]["text"]
                for n in notifs
                if n["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
            )
            self.assertEqual(msg_text, "Recovered cleanly")
        finally:
            unblock.set()
            client.close()

    def test_session_request_permission_allow_deny_and_disconnect(self):
        model = MockModel(
            script=[
                (
                    "Writing a.txt",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "a.txt", "content": "one"},
                        )
                    ],
                ),
                (
                    "Writing b.txt",
                    [
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "b.txt", "content": "two"},
                        )
                    ],
                ),
                (
                    "Writing c.txt",
                    [
                        ToolCall(
                            id="w3",
                            name="write_file",
                            arguments={"path": "c.txt", "content": "three"},
                        )
                    ],
                ),
                ("Finished", []),
            ]
        )

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, permission_mode="ask"),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Write files"}],
                    },
                }
            )

            # Respond to 3 permission prompts: reject_once -> allow_once -> allow_always (no 4th prompt)
            decisions = ["reject_once", "allow_once", "allow_always"]
            decision_idx = 0
            saw_prompts: list[str] = []
            while True:
                msg = client.recv()
                if msg.get("id") == 2 and "method" not in msg:
                    prompt_resp = msg
                    break
                if msg.get("method") == "session/request_permission":
                    saw_prompts.append(msg["params"]["toolCall"]["toolCallId"])
                    opt_id = decisions[decision_idx]
                    decision_idx += 1
                    client.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"outcome": {"outcome": "selected", "optionId": opt_id}},
                        }
                    )

            self.assertEqual(prompt_resp["result"], {"stopReason": "end_turn"})
            self.assertEqual(saw_prompts, ["w1", "w2", "w3"])
            self.assertFalse((self.ws / "a.txt").exists())
            self.assertEqual((self.ws / "b.txt").read_text(encoding="utf-8"), "two")
            self.assertEqual((self.ws / "c.txt").read_text(encoding="utf-8"), "three")

            # Verify allow_always cached for subsequent write_file without asking
            model.script = [
                (
                    "Writing d.txt",
                    [
                        ToolCall(
                            id="w4",
                            name="write_file",
                            arguments={"path": "d.txt", "content": "four"},
                        )
                    ],
                ),
                ("Done d", []),
            ]
            model.step_idx = 0
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Write d"}]},
                }
            )
            resp3, notifs3 = client.recv_until_id(3)
            self.assertEqual(resp3["result"], {"stopReason": "end_turn"})
            self.assertFalse(any(m.get("method") == "session/request_permission" for m in notifs3))
            self.assertEqual((self.ws / "d.txt").read_text(encoding="utf-8"), "four")
        finally:
            client.close()

        # Disconnect while permission prompt is pending -> fails closed and cleans up without hanging
        model2 = MockModel(
            script=[
                (
                    "Write secret.txt",
                    [
                        ToolCall(
                            id="wx",
                            name="write_file",
                            arguments={"path": "secret.txt", "content": "nope"},
                        )
                    ],
                ),
            ]
        )
        client2 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model2, permission_mode="ask"),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid2 = client2.recv()["result"]["sessionId"]
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {"sessionId": sid2, "prompt": [{"type": "text", "text": "Write"}]},
                }
            )
            while True:
                msg = client2.recv()
                if msg.get("method") == "session/request_permission":
                    break
        finally:
            client2.close()
        self.assertFalse((self.ws / "secret.txt").exists())

    def test_session_load_replays_history_and_continues(self):
        # Create a persisted session run via session/new -> session/prompt -> session/close
        provider = _RecordingToolProvider()
        (self.ws / "notes.txt").write_text("important note\n", encoding="utf-8")
        first_model = MockModel(
            script=[
                (
                    "Inspecting notes",
                    [ToolCall(id="r1", name="read_file", arguments={"path": "notes.txt"})],
                ),
                ("Found important note.", []),
            ]
        )
        client1 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: first_model, tool_providers=[provider]),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid1 = client1.recv()["result"]["sessionId"]
            self.assertTrue(provider.started)
            run_dir_name = client1.server._sessions[sid1].run_dir.name

            client1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid1,
                        "prompt": [{"type": "text", "text": "Read notes.txt"}],
                    },
                }
            )
            resp2, _ = client1.recv_until_id(2)
            self.assertEqual(resp2["result"], {"stopReason": "end_turn"})

            client1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/close",
                    "params": {"sessionId": sid1},
                }
            )
            close_resp = client1.recv()
            self.assertEqual(close_resp, {"jsonrpc": "2.0", "id": 3, "result": {}})
            self.assertTrue(provider.torn_down)
            self.assertTrue((self.runs_dir / run_dir_name / "trace.json").is_file())
        finally:
            client1.close()

        # Load the saved session in a new ACP server instance
        seen_messages: list[list[Message]] = []

        class _CheckingModel(MockModel):
            def generate(self, messages: list[Message], tools: list[dict[str, Any]]):
                seen_messages.append(list(messages))
                return super().generate(messages, tools)

        second_model = _CheckingModel(script=[("Follow-up answer.", [])])
        client2 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: second_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            # Unknown sessionId -> -32002
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/load",
                    "params": {"sessionId": "does-not-exist", "cwd": str(self.ws)},
                }
            )
            self.assertEqual(client2.recv()["error"]["code"], ACP_SESSION_NOT_FOUND)

            # Valid session/load
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/load",
                    "params": {"sessionId": run_dir_name, "cwd": str(self.ws)},
                }
            )
            load_resp, replay_notifs = client2.recv_until_id(2)
            self.assertEqual(load_resp["id"], 2)
            self.assertIn("configOptions", load_resp["result"])
            self.assertIn("models", load_resp["result"])
            self.assertIn("modes", load_resp["result"])

            replay_updates = [n["params"]["update"] for n in replay_notifs]
            self.assertEqual(
                [u["sessionUpdate"] for u in replay_updates],
                ["user_message_chunk", "agent_message_chunk", "tool_call", "agent_message_chunk"],
            )
            self.assertEqual(replay_updates[0]["content"]["text"], "Read notes.txt")
            self.assertEqual(replay_updates[2]["toolCallId"], "r1")
            self.assertEqual(replay_updates[2]["status"], "completed")
            self.assertEqual(replay_updates[3]["content"]["text"], "Found important note.")

            # Continue prompting in loaded session
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": run_dir_name,
                        "prompt": [{"type": "text", "text": "Follow up"}],
                    },
                }
            )
            resp3, _ = client2.recv_until_id(3)
            self.assertEqual(resp3["result"], {"stopReason": "end_turn"})
            self.assertEqual(len(seen_messages), 1)
            user_contents = [m.content for m in seen_messages[0] if m.role == "user"]
            self.assertEqual(user_contents, ["Read notes.txt", "Follow up"])
        finally:
            client2.close()

    def test_client_fs_and_terminal_callbacks_respect_workspace_bounds(self):
        model = MockModel(
            script=[
                (
                    "Read, try escape, write, run",
                    [
                        ToolCall(id="c1", name="read_file", arguments={"path": "unsaved.py"}),
                        ToolCall(id="c2", name="read_file", arguments={"path": "../outside.txt"}),
                        ToolCall(
                            id="c3",
                            name="write_file",
                            arguments={"path": "out.py", "content": "x = 1\n"},
                        ),
                        ToolCall(id="c4", name="bash", arguments={"command": "echo hi"}),
                    ],
                ),
                ("Completed", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, checkpoints=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": True, "writeTextFile": True},
                            "terminal": True,
                        },
                    },
                }
            )
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Run ops"}]},
                }
            )

            rpc_calls: list[str] = []
            terminal_creates: list[dict[str, Any]] = []
            written: dict[str, str] = {}
            updates: list[dict[str, Any]] = []
            while True:
                msg = client.recv()
                if msg.get("id") == 3 and "method" not in msg:
                    prompt_resp = msg
                    break
                method = msg.get("method")
                if method == "session/update":
                    updates.append(msg["params"]["update"])
                    continue
                rpc_calls.append(str(method))
                if method == "fs/read_text_file":
                    client.send(
                        {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": "buffer = 42\n"}}
                    )
                elif method == "fs/write_text_file":
                    written[msg["params"]["path"]] = msg["params"]["content"]
                    client.send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
                elif method == "terminal/create":
                    terminal_creates.append(dict(msg["params"]))
                    client.send(
                        {"jsonrpc": "2.0", "id": msg["id"], "result": {"terminalId": "term-1"}}
                    )
                elif method == "terminal/wait_for_exit":
                    client.send({"jsonrpc": "2.0", "id": msg["id"], "result": {"exitCode": 0}})
                elif method == "terminal/output":
                    client.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"output": "hi\n", "truncated": False},
                        }
                    )
                elif method == "terminal/release":
                    client.send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

            self.assertEqual(prompt_resp["result"], {"stopReason": "end_turn"})
            # ../outside.txt was blocked before calling fs/read_text_file, so only 1 read RPC occurred
            self.assertEqual(rpc_calls.count("fs/read_text_file"), 1)
            self.assertEqual(rpc_calls.count("fs/write_text_file"), 1)
            self.assertEqual(
                rpc_calls[-4:],
                [
                    "terminal/create",
                    "terminal/wait_for_exit",
                    "terminal/output",
                    "terminal/release",
                ],
            )
            self.assertEqual(written, {str((self.ws / "out.py").resolve()): "x = 1\n"})
            self.assertEqual(
                terminal_creates,
                [
                    {
                        "sessionId": sid,
                        "command": "/bin/bash",
                        "args": ["-c", "echo hi"],
                        "cwd": str(self.ws.resolve()),
                    }
                ],
            )

            by_call = {
                u["toolCallId"]: u
                for u in updates
                if u["sessionUpdate"] == "tool_call_update"
                and u.get("status") in ("completed", "failed")
            }
            self.assertEqual(by_call["c1"]["status"], "completed")
            self.assertIn("buffer = 42", by_call["c1"]["rawOutput"]["output"])
            self.assertEqual(by_call["c2"]["status"], "failed")
            self.assertIn("outside workspace", by_call["c2"]["rawOutput"]["output"])
            self.assertEqual(by_call["c3"]["status"], "completed")
            self.assertEqual(by_call["c4"]["status"], "completed")
            self.assertEqual(by_call["c4"]["rawOutput"]["output"], "hi\n")
        finally:
            client.close()

    def test_cli_entrypoint_and_stdout_framing_purity(self):
        import main as cli_main

        fake_stdin = io.StringIO(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            + "\n"
        )
        fake_stdout = io.StringIO()
        fake_stderr = io.StringIO()

        def _noisy_resolve_model(*args: Any, **kwargs: Any):
            print("NOISY DIAGNOSTIC MUST HIT STDERR NOT STDOUT")
            return MockModel([])

        for argv in (
            [
                "acp",
                "-d",
                str(self.ws),
                "--global-dir",
                str(self.global_dir),
                "--runs-dir",
                str(self.runs_dir),
            ],
            [
                "--acp",
                "-d",
                str(self.ws),
                "--global-dir",
                str(self.global_dir),
                "--runs-dir",
                str(self.runs_dir),
            ],
        ):
            fake_stdin.seek(0)
            fake_stdout = io.StringIO()
            fake_stderr = io.StringIO()
            with (
                patch.object(sys, "stdin", fake_stdin),
                patch.object(sys, "stdout", fake_stdout),
                patch.object(sys, "stderr", fake_stderr),
                patch("main._resolve_model", side_effect=_noisy_resolve_model),
            ):
                cli_main.main(argv)

            lines = [line for line in fake_stdout.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 4)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual(parsed[0]["id"], 1)
            self.assertEqual(parsed[0]["result"]["agentInfo"]["name"], "microharness")
            self.assertEqual(parsed[1]["id"], 2)
            self.assertTrue(parsed[1]["result"]["sessionId"].startswith("sess_"))
            self.assertEqual(parsed[2]["method"], "session/update")
            self.assertEqual(
                parsed[2]["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(parsed[3]["method"], "session/update")
            self.assertEqual(parsed[3]["params"]["update"]["sessionUpdate"], "usage_update")
            self.assertIn("NOISY DIAGNOSTIC MUST HIT STDERR NOT STDOUT", fake_stderr.getvalue())

    def test_agent_loop_remains_acp_agnostic(self):
        loop_path = Path(__file__).resolve().parent.parent / "core" / "loop.py"
        source = loop_path.read_text(encoding="utf-8")
        self.assertNotIn("acp", source.lower())

    def test_session_cancel_mid_permission_request_and_reject_always(self):
        model = MockModel(
            script=[
                (
                    "Write 1",
                    [
                        ToolCall(
                            id="p1", name="write_file", arguments={"path": "p1.txt", "content": "1"}
                        )
                    ],
                ),
                (
                    "Write 2",
                    [
                        ToolCall(
                            id="p2", name="write_file", arguments={"path": "p2.txt", "content": "2"}
                        )
                    ],
                ),
                ("Done", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, permission_mode="ask"),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]

            # 1. reject_always blocks current and subsequent write_file calls without re-asking
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Try writes"}],
                    },
                }
            )
            perm_count = 0
            while True:
                msg = client.recv()
                if msg.get("id") == 2 and "method" not in msg:
                    resp2 = msg
                    break
                if msg.get("method") == "session/request_permission":
                    perm_count += 1
                    client.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {
                                "outcome": {"outcome": "selected", "optionId": "reject_always"}
                            },
                        }
                    )
            self.assertEqual(perm_count, 1)
            self.assertEqual(resp2["result"], {"stopReason": "end_turn"})
            self.assertFalse((self.ws / "p1.txt").exists())
            self.assertFalse((self.ws / "p2.txt").exists())

            # 2. session/cancel wakes a pending session/request_permission for bash immediately
            model.script = [
                ("Run cmd", [ToolCall(id="b1", name="bash", arguments={"command": "echo ok"})]),
                ("After", []),
            ]
            model.step_idx = 0
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Run bash"}]},
                }
            )
            while True:
                msg = client.recv()
                if msg.get("method") == "session/request_permission":
                    break
            client.send(
                {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}
            )
            cancel_resp, _ = client.recv_until_id(3)
            self.assertEqual(cancel_resp["result"], {"stopReason": "cancelled"})
        finally:
            client.close()

    def test_sandbox_mode_skips_client_fs_and_terminal_delegation(self):
        model = MockModel(
            script=[
                (
                    "Write inside sandbox",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "sb.txt", "content": "sandboxed"},
                        )
                    ],
                ),
                ("Done", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, sandbox=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": True, "writeTextFile": True},
                            "terminal": True,
                        },
                    },
                }
            )
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Write"}]},
                }
            )
            resp, notifs = client.recv_until_id(3)
            self.assertEqual(resp["result"], {"stopReason": "end_turn"})
            # Must not emit fs/write_text_file or touch host workspace when sandbox=True
            self.assertFalse(any(m.get("method") == "fs/write_text_file" for m in notifs))
            self.assertFalse((self.ws / "sb.txt").exists())
        finally:
            client.close()

    def test_subprocess_acp_stdio_end_to_end(self):
        import subprocess

        repo_root = Path(__file__).resolve().parent.parent
        requests = (
            "\n".join(
                [
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"protocolVersion": 1},
                        }
                    ),
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "session/new",
                            "params": {"cwd": str(self.ws)},
                        }
                    ),
                ]
            )
            + "\n"
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "main.py"),
                "acp",
                "-d",
                str(self.ws),
                "--global-dir",
                str(self.global_dir),
                "--runs-dir",
                str(self.runs_dir),
                "--no-mcp",
            ],
            input=requests,
            capture_output=True,
            text=True,
            timeout=15.0,
            cwd=str(repo_root),
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        stdout_lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(stdout_lines), 4, msg=f"Unexpected stdout: {proc.stdout!r}")
        r1 = json.loads(stdout_lines[0])
        r2 = json.loads(stdout_lines[1])
        u1 = json.loads(stdout_lines[2])
        u2 = json.loads(stdout_lines[3])
        self.assertEqual(r1["id"], 1)
        self.assertEqual(r1["result"]["agentInfo"]["name"], "microharness")
        self.assertEqual(r2["id"], 2)
        self.assertTrue(r2["result"]["sessionId"].startswith("sess_"))
        self.assertEqual(u1["params"]["update"]["sessionUpdate"], "available_commands_update")
        self.assertEqual(u2["params"]["update"]["sessionUpdate"], "usage_update")

    def test_session_config_options_models_and_modes_switching(self):
        # Configure two models in global_dir/config.json
        (self.global_dir / "config.json").write_text(
            json.dumps(
                {
                    "models": {
                        "fast": {
                            "model": "gpt-4o-mini",
                            "provider": "openai",
                            "api_key": "test-key",
                            "description": "Fast test model",
                        },
                        "smart": {
                            "model": "gpt-4o",
                            "provider": "openai",
                            "api_key": "test-key",
                            "description": "Smart test model",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        initial_model = MockModel([])
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: initial_model, reasoning_effort="medium"),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            new_resp = client.recv()
            result = new_resp["result"]
            sid = result["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            # Verify models, modes, and configOptions are advertised
            model_ids = [m["modelId"] for m in result["models"]["availableModels"]]
            self.assertIn("fast", model_ids)
            self.assertIn("smart", model_ids)
            self.assertEqual(result["modes"]["currentModeId"], "auto")
            self.assertEqual(
                [m["id"] for m in result["modes"]["availableModes"]],
                ["auto", "ask", "read-only"],
            )

            by_cfg = {opt["id"]: opt for opt in result["configOptions"]}
            self.assertEqual(by_cfg["model"]["category"], "model")
            self.assertEqual(by_cfg["thought_level"]["category"], "thought_level")
            self.assertEqual(by_cfg["thought_level"]["currentValue"], "medium")
            self.assertEqual(
                [o["value"] for o in by_cfg["thought_level"]["options"]],
                ["off", "low", "medium", "high", "xhigh", "max"],
            )
            self.assertEqual(by_cfg["mode"]["category"], "mode")
            self.assertEqual(by_cfg["mode"]["currentValue"], "auto")

            # Switch thought_level via session/set_config_option
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "thought_level", "value": "high"},
                }
            )
            cfg_resp, cfg_notifs = client.recv_until_id(2)
            updated_cfg = {opt["id"]: opt for opt in cfg_resp["result"]["configOptions"]}
            self.assertEqual(updated_cfg["thought_level"]["currentValue"], "high")
            self.assertEqual(client.server._sessions[sid].harness.get_reasoning_effort(), "high")
            self.assertEqual(
                cfg_notifs[0]["params"]["update"]["sessionUpdate"], "config_option_update"
            )

            # Switch model via session/set_config_option & legacy session/set_model
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "smart"},
                }
            )
            model_resp, _ = client.recv_until_id(3)
            model_cfg = {opt["id"]: opt for opt in model_resp["result"]["configOptions"]}
            self.assertEqual(model_cfg["model"]["currentValue"], "smart")
            self.assertEqual(client.server._sessions[sid].harness.active_model_name(), "gpt-4o")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/set_model",
                    "params": {"sessionId": sid, "modelId": "fast"},
                }
            )
            set_model_resp, set_model_notifs = client.recv_until_id(4)
            self.assertEqual(set_model_resp["result"], {})
            self.assertEqual(
                client.server._sessions[sid].harness.active_model_name(), "gpt-4o-mini"
            )
            self.assertEqual(
                set_model_notifs[0]["params"]["update"]["sessionUpdate"], "config_option_update"
            )

            # Switch mode via session/set_mode
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/set_mode",
                    "params": {"sessionId": sid, "modeId": "ask"},
                }
            )
            set_mode_resp, mode_notifs = client.recv_until_id(5)
            self.assertEqual(set_mode_resp["result"], {})
            self.assertEqual(client.server._sessions[sid].harness.get_permission_mode(), "ask")
            self.assertEqual(
                [n["params"]["update"]["sessionUpdate"] for n in mode_notifs],
                ["current_mode_update", "config_option_update"],
            )

            # Negative cases: invalid configId / model / thought_level / mode -> -32602
            for idx, (method, params) in enumerate(
                [
                    (
                        "session/set_config_option",
                        {"sessionId": sid, "configId": "nope", "value": "x"},
                    ),
                    (
                        "session/set_config_option",
                        {"sessionId": sid, "configId": "thought_level", "value": "invalid-effort"},
                    ),
                    (
                        "session/set_config_option",
                        {"sessionId": sid, "configId": "model", "value": "nonexistent-model"},
                    ),
                    ("session/set_mode", {"sessionId": sid, "modeId": "sudo"}),
                ],
                start=10,
            ):
                client.send({"jsonrpc": "2.0", "id": idx, "method": method, "params": params})
                err_resp = client.recv()
                self.assertEqual(err_resp["id"], idx)
                self.assertEqual(err_resp["error"]["code"], JSONRPC_INVALID_PARAMS)
        finally:
            client.close()

    def test_multimodal_prompt_and_session_load_image_replay(self):
        recorded_messages: list[list[Message]] = []

        class _VisionCaptureModel:
            def generate(
                self, messages: list[Message], tools: list[dict[str, Any]]
            ) -> tuple[str, list[ToolCall]]:
                recorded_messages.append(list(messages))
                return ("I see the PNG image.", [])

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(_VisionCaptureModel),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1},
                }
            )
            init_resp = client.recv()
            self.assertTrue(init_resp["result"]["agentCapabilities"]["promptCapabilities"]["image"])

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws), "mcpServers": []},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [
                            {"type": "text", "text": "What is in this screenshot?"},
                            {
                                "type": "image",
                                "data": _TINY_PNG_B64,
                                "mimeType": "image/png",
                            },
                        ],
                    },
                }
            )
            prompt_resp, prompt_notifs = client.recv_until_id(3)
            self.assertEqual(prompt_resp["result"], {"stopReason": "end_turn"})
            self.assertEqual(len(recorded_messages), 1)
            user_msgs = [m for m in recorded_messages[0] if m.role == "user"]
            self.assertEqual(
                user_msgs[-1].content,
                [
                    {"type": "text", "text": "What is in this screenshot?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_TINY_PNG_B64}"},
                    },
                ],
            )
            self.assertTrue(
                any(
                    n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
                    and n["params"]["update"]["content"]
                    == {"type": "text", "text": "I see the PNG image."}
                    for n in prompt_notifs
                )
            )

            # Invalid image block on session/prompt fails with -32602 without running a turn
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "image", "data": "invalid", "mimeType": "image/png"}],
                    },
                }
            )
            err_resp = client.recv()
            self.assertEqual(err_resp["id"], 4)
            self.assertEqual(err_resp["error"]["code"], JSONRPC_INVALID_PARAMS)
            self.assertEqual(len(recorded_messages), 1)

            # session/load on the active session replays both text and image chunks
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/load",
                    "params": {"sessionId": sid, "cwd": str(self.ws), "mcpServers": []},
                }
            )
            load_resp, load_notifs = client.recv_until_id(5)
            self.assertIn("modes", load_resp["result"])
            user_chunks = [
                n["params"]["update"]["content"]
                for n in load_notifs
                if n["params"]["update"].get("sessionUpdate") == "user_message_chunk"
            ]
            self.assertEqual(
                user_chunks,
                [
                    {"type": "text", "text": "What is in this screenshot?"},
                    {
                        "type": "image",
                        "data": _TINY_PNG_B64,
                        "mimeType": "image/png",
                    },
                ],
            )
        finally:
            client.close()

    def test_session_prompt_emits_usage_update_and_prompt_response_usage(self):
        (self.ws / "note.txt").write_text("hello acp usage\n", encoding="utf-8")

        class _UsageStreamingModel(UsageTelemetry):
            def __init__(self, steps: list[dict[str, Any]]):
                self.model = "usage-stream"
                self.provider = "mock"
                self._init_cache_telemetry()
                self._steps = list(steps)
                self._idx = 0

            def generate(
                self, messages: list[Message], tools: list[dict[str, Any]]
            ) -> tuple[str, list[ToolCall]]:
                return self.generate_stream(messages, tools, on_event=None)

            def generate_stream(
                self,
                messages: list[Message],
                tools: list[dict[str, Any]],
                on_event: Any = None,
            ) -> tuple[str, list[ToolCall]]:
                spec = self._steps[self._idx]
                self._idx += 1
                usage = dict(spec.get("usage") or {})
                self._update_usage(usage)
                text = spec.get("content", "")
                if on_event is not None:
                    if text:
                        on_event(StreamEvent(kind=STREAM_TEXT, text=text))
                    if usage:
                        on_event(StreamEvent(kind=STREAM_USAGE, usage=usage))
                return text, list(spec.get("tool_calls", []))

        model = _UsageStreamingModel(
            steps=[
                {
                    "content": "Reading note.txt.",
                    "tool_calls": [
                        ToolCall(id="call_u1", name="read_file", arguments={"path": "note.txt"})
                    ],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 45,
                        "cached_tokens": 300,
                    },
                },
                {
                    "content": "The note says hello acp usage.",
                    "tool_calls": [],
                    "usage": {
                        "prompt_tokens": 1400,
                        "completion_tokens": 60,
                        "cached_tokens": 900,
                    },
                },
                {
                    "content": "Second turn reply.",
                    "tool_calls": [],
                    "usage": {
                        "prompt_tokens": 1600,
                        "completion_tokens": 25,
                    },
                },
            ]
        )

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, stream=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")
            session = client.server._sessions[sid]
            expected_cap = session.memory.max_context_tokens

            # Turn 1: 2 steps -> 2 usage_update notifications + aggregated turn usage
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Read note.txt"}],
                    },
                }
            )
            resp1, notifs1 = client.recv_until_id(3)
            self.assertEqual(
                resp1["result"],
                {
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 2600,
                        "outputTokens": 105,
                        "totalTokens": 2705,
                        "cachedReadTokens": 1200,
                    },
                },
            )
            usage_updates1 = [
                n["params"]["update"]
                for n in notifs1
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertEqual(len(usage_updates1), 2)
            self.assertEqual(usage_updates1[0]["size"], expected_cap)
            self.assertGreaterEqual(usage_updates1[0]["used"], 1200)
            self.assertEqual(usage_updates1[1]["size"], expected_cap)
            self.assertEqual(usage_updates1[1]["used"], session.memory.estimated_tokens())
            self.assertGreaterEqual(usage_updates1[1]["used"], 1400)

            # Turn 2: must report ONLY turn 2 tokens and omit cachedReadTokens when 0
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Summarize"}],
                    },
                }
            )
            resp2, notifs2 = client.recv_until_id(4)
            self.assertEqual(
                resp2["result"],
                {
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 1600,
                        "outputTokens": 25,
                        "totalTokens": 1625,
                    },
                },
            )
            usage_updates2 = [
                n["params"]["update"]
                for n in notifs2
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertEqual(
                usage_updates2,
                [
                    {
                        "sessionUpdate": "usage_update",
                        "used": session.memory.estimated_tokens(),
                        "size": expected_cap,
                    }
                ],
            )
        finally:
            client.close()

    def test_session_model_switch_emits_usage_update_and_subagent_rollup(self):
        (self.global_dir / "config.json").write_text(
            json.dumps(
                {
                    "models": {
                        "small": {
                            "model": "gpt-4o-mini",
                            "provider": "openai",
                            "api_key": "test-key",
                            "max_context_tokens": 16000,
                        },
                        "large": {
                            "model": "gpt-4o",
                            "provider": "openai",
                            "api_key": "test-key",
                            "max_context_tokens": 64000,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        initial_model = MockModel([("Main reply.", []), ("Second reply.", [])])
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: initial_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")
            session = client.server._sessions[sid]

            # Switching model emits config_option_update then usage_update with new cap
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "large"},
                }
            )
            _, switch_notifs = client.recv_until_id(3)
            self.assertEqual(
                [n["params"]["update"]["sessionUpdate"] for n in switch_notifs],
                ["config_option_update", "usage_update"],
            )
            self.assertEqual(switch_notifs[1]["params"]["update"]["size"], 64000)

            # Restore MockModel and verify subagent usage delta rollup (without double counting)
            session.harness.model = initial_model
            session.loop.model = initial_model

            sub_tool = session.loop.tools.get("subagent")
            self.assertIsNotNone(sub_tool)
            assert sub_tool is not None
            sub_tool.total_usage = TokenUsage(prompt_tokens=100, completion_tokens=10)

            # Simulate subagent work occurring during turn 1 by mutating total_usage inside step()
            orig_step = session.loop.step

            def _step_with_subagent(step_index: int):
                sub_tool.total_usage = sub_tool.total_usage + TokenUsage(
                    prompt_tokens=500, completion_tokens=50, cached_tokens=100
                )
                return orig_step(step_index=step_index)

            session.loop.step = _step_with_subagent  # type: ignore[method-assign]
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Delegate work"}],
                    },
                }
            )
            resp_sub, _ = client.recv_until_id(4)
            self.assertEqual(
                resp_sub["result"],
                {
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 500,
                        "outputTokens": 50,
                        "totalTokens": 550,
                        "cachedReadTokens": 100,
                    },
                },
            )

            # Turn 2 without subagent activity and zero context cap omits both usage and usage_update
            session.loop.step = orig_step  # type: ignore[method-assign]
            session.memory.max_context_tokens = 0
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "No usage"}],
                    },
                }
            )
            resp_plain, notifs_plain = client.recv_until_id(5)
            self.assertEqual(resp_plain["result"], {"stopReason": "end_turn"})
            self.assertEqual(
                [
                    n["params"]["update"]
                    for n in notifs_plain
                    if n["params"]["update"].get("sessionUpdate") == "usage_update"
                ],
                [],
            )
        finally:
            client.close()

    def test_session_list_filtering_pagination_and_errors(self):
        other_ws = self.root / "other_workspace"
        other_ws.mkdir(parents=True, exist_ok=True)
        model = MockModel(
            script=[
                ("First ws reply", []),
                ("Second ws reply", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, checkpoints=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()

            # Create and close session in self.ws (persisted on disk)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid1 = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()
            run_id1 = client.server._sessions[sid1].run_dir.name
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid1,
                        "prompt": [{"type": "text", "text": "Primary repo task"}],
                    },
                }
            )
            client.recv_until_id(3)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/close",
                    "params": {"sessionId": sid1},
                }
            )
            client.recv()

            # Create active session in other_ws (not closed yet)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/new",
                    "params": {"cwd": str(other_ws)},
                }
            )
            sid2 = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid2,
                        "prompt": [{"type": "text", "text": "Other repo task"}],
                    },
                }
            )
            client.recv_until_id(6)

            # Unfiltered session/list sees both sessions (active sid2 + persisted run_id1)
            client.send({"jsonrpc": "2.0", "id": 7, "method": "session/list", "params": {}})
            list_all = client.recv()["result"]
            all_ids = [s["sessionId"] for s in list_all["sessions"]]
            self.assertEqual(all_ids, [sid2, run_id1])
            self.assertEqual(list_all["sessions"][0]["cwd"], str(other_ws.resolve()))
            self.assertEqual(list_all["sessions"][0]["title"], "Other repo task")
            self.assertIn("T", list_all["sessions"][0]["updatedAt"])
            self.assertEqual(list_all["sessions"][1]["cwd"], str(self.ws.resolve()))
            self.assertEqual(list_all["sessions"][1]["title"], "Primary repo task")

            # Filtered by self.ws returns only run_id1
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "session/list",
                    "params": {"cwd": str(self.ws)},
                }
            )
            list_ws = client.recv()["result"]
            self.assertEqual([s["sessionId"] for s in list_ws["sessions"]], [run_id1])

            # Pagination with nextCursor when page size is 1
            with patch("core.acp.server.DEFAULT_ACP_SESSION_LIST_LIMIT", 1):
                client.send({"jsonrpc": "2.0", "id": 9, "method": "session/list", "params": {}})
                page1 = client.recv()["result"]
                self.assertEqual([s["sessionId"] for s in page1["sessions"]], [sid2])
                self.assertEqual(page1["nextCursor"], "1")

                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "session/list",
                        "params": {"cursor": page1["nextCursor"]},
                    }
                )
                page2 = client.recv()["result"]
                self.assertEqual([s["sessionId"] for s in page2["sessions"]], [run_id1])
                self.assertNotIn("nextCursor", page2)

            # Listed historical sessionId loads cleanly via session/load
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "session/load",
                    "params": {"sessionId": run_id1, "cwd": str(self.ws)},
                }
            )
            load_resp, _ = client.recv_until_id(11)
            self.assertIn("models", load_resp["result"])
            # Drain post-load available_commands_update + usage_update
            client.recv()
            client.recv()

            # Negative cases: non-absolute cwd and invalid cursor -> -32602
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "session/list",
                    "params": {"cwd": "relative/path"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "session/list",
                    "params": {"cursor": "not-a-number"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Non-ASCII unicode digits (e.g. "²") must return -32602, not ValueError -32603
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "session/list",
                    "params": {"cursor": "²"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)
        finally:
            client.close()

    def test_available_commands_update_and_slash_command_dispatch(self):
        cmd_dir = self.ws / ".microharness" / "commands"
        cmd_dir.mkdir(parents=True, exist_ok=True)
        (cmd_dir / "review.md").write_text("Review $ARGUMENTS carefully.", encoding="utf-8")

        skill_dir = self.ws / ".microharness" / "skills" / "audit"
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: audit\ndescription: Security audit skill\n---\nPerform a thorough audit.",
            encoding="utf-8",
        )

        recorded_user_prompts: list[Any] = []

        class _CapturePromptModel(MockModel):
            def generate(self, messages: list[Message], tools: list[dict[str, Any]]):
                for m in reversed(messages):
                    if m.role == "user":
                        recorded_user_prompts.append(m.content)
                        break
                return super().generate(messages, tools)

        model = _CapturePromptModel(
            script=[
                (
                    "Writing temp file",
                    [
                        ToolCall(
                            id="w1",
                            name="write_file",
                            arguments={"path": "scratch.txt", "content": "hello\n"},
                        )
                    ],
                ),
                ("File created.", []),
                ("Reviewed.", []),
                ("Audited.", []),
                ("Path handled.", []),
                ("New feature handled.", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, checkpoints=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            cmd_update = client.recv()["params"]["update"]
            usage_update = client.recv()["params"]["update"]
            self.assertEqual(cmd_update["sessionUpdate"], "available_commands_update")
            self.assertEqual(usage_update["sessionUpdate"], "usage_update")
            cmd_names = [c["name"] for c in cmd_update["availableCommands"]]
            self.assertEqual(
                cmd_names,
                ["compact", "undo", "status", "new", "skill", "agent", "review", "audit"],
            )

            # Local /status does not consume model turns
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/status"}]},
                }
            )
            status_resp, status_notifs = client.recv_until_id(3)
            self.assertEqual(status_resp["result"], {"stopReason": "end_turn"})
            self.assertEqual(len(recorded_user_prompts), 0)
            status_text = "".join(
                n["params"]["update"]["content"]["text"]
                for n in status_notifs
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertIn("Context", status_text)

            # Local /compact & /skill listing & /agent listing do not call model
            for req_id, text in [(4, "/compact"), (5, "/skill"), (6, "/agent")]:
                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "session/prompt",
                        "params": {"sessionId": sid, "prompt": [{"type": "text", "text": text}]},
                    }
                )
                r, _ = client.recv_until_id(req_id)
                self.assertIn("result", r, msg=f"Command {text!r} returned error: {r!r}")
                self.assertEqual(r["result"], {"stopReason": "end_turn"})
            self.assertEqual(len(recorded_user_prompts), 0)

            # Real turn creates scratch.txt, then /undo reverts it
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Create scratch.txt"}],
                    },
                }
            )
            r7, _ = client.recv_until_id(7)
            self.assertEqual(r7["result"], {"stopReason": "end_turn"})
            self.assertTrue((self.ws / "scratch.txt").is_file())

            # Negative case: /undo blocked in read-only mode
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "session/set_mode",
                    "params": {"sessionId": sid, "modeId": "read-only"},
                }
            )
            client.recv_until_id(8)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/undo"}]},
                }
            )
            undo_ro_resp, undo_ro_notifs = client.recv_until_id(9)
            self.assertEqual(undo_ro_resp["result"], {"stopReason": "end_turn"})
            self.assertIn(
                "read-only",
                undo_ro_notifs[0]["params"]["update"]["content"]["text"],
            )
            self.assertTrue((self.ws / "scratch.txt").is_file())

            # Switch back to auto and /undo restores workspace
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "session/set_mode",
                    "params": {"sessionId": sid, "modeId": "auto"},
                }
            )
            client.recv_until_id(10)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/undo"}]},
                }
            )
            undo_resp, undo_notifs = client.recv_until_id(11)
            self.assertEqual(undo_resp["result"], {"stopReason": "end_turn"})
            self.assertIn("Reverted turn #1", undo_notifs[0]["params"]["update"]["content"]["text"])
            self.assertFalse((self.ws / "scratch.txt").exists())

            # Custom slash command /review expands template before model call
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "/review src/app.py"}],
                    },
                }
            )
            r12, _ = client.recv_until_id(12)
            self.assertEqual(r12["result"], {"stopReason": "end_turn"})
            self.assertEqual(recorded_user_prompts[-1], "Review src/app.py carefully.")

            # Skill slash command /audit activates skill before model call
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "/audit check auth"}],
                    },
                }
            )
            r13, _ = client.recv_until_id(13)
            self.assertEqual(r13["result"], {"stopReason": "end_turn"})
            self.assertIn("Perform a thorough audit.", recorded_user_prompts[-1])
            self.assertIn("check auth", recorded_user_prompts[-1])

            # Unknown leading slash path passes through untouched
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "/Users/demo/app.py explain"}],
                    },
                }
            )
            r14, _ = client.recv_until_id(14)
            self.assertEqual(r14["result"], {"stopReason": "end_turn"})
            self.assertEqual(recorded_user_prompts[-1], "/Users/demo/app.py explain")

            # Built-in argument-less command name with trailing text must pass through as normal prompt
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 15,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "/new feature for login"}],
                    },
                }
            )
            r15, _ = client.recv_until_id(15)
            self.assertEqual(r15["result"], {"stopReason": "end_turn"})
            self.assertEqual(recorded_user_prompts[-1], "/new feature for login")
            self.assertGreater(len(client.server._sessions[sid].memory.messages), 1)

            # Local /new clears conversation history
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 16,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/new"}]},
                }
            )
            r16, notifs16 = client.recv_until_id(16)
            self.assertEqual(r16["result"], {"stopReason": "end_turn"})
            self.assertIn(
                "fresh conversation context",
                notifs16[0]["params"]["update"]["content"]["text"],
            )
            self.assertEqual(len(client.server._sessions[sid].memory.messages), 1)
        finally:
            client.close()

    def test_tool_diff_blocks_and_live_terminal_blocks(self):
        # Part 1: Local workspace write_file (new), edit_file (modify), and failed edit_file
        local_model = MockModel(
            script=[
                (
                    "Write, edit, and fail edit",
                    [
                        ToolCall(
                            id="w_new",
                            name="write_file",
                            arguments={"path": "created.py", "content": "a = 1\n"},
                        ),
                        ToolCall(
                            id="e_ok",
                            name="edit_file",
                            arguments={
                                "path": "created.py",
                                "edits": [{"old_str": "a = 1\n", "new_str": "a = 2\n"}],
                            },
                        ),
                        ToolCall(
                            id="e_fail",
                            name="edit_file",
                            arguments={
                                "path": "created.py",
                                "edits": [{"old_str": "missing", "new_str": "x"}],
                            },
                        ),
                    ],
                ),
                ("Done local.", []),
            ]
        )
        client1 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: local_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client1.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client1.recv()
            client1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client1.recv()["result"]["sessionId"]
            client1.recv()
            client1.recv()
            client1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Modify"}]},
                }
            )
            resp, notifs = client1.recv_until_id(3)
            self.assertEqual(resp["result"], {"stopReason": "end_turn"})
            updates = [
                n["params"]["update"]
                for n in notifs
                if n["params"]["update"].get("sessionUpdate") == "tool_call_update"
                and n["params"]["update"].get("status") in ("completed", "failed")
            ]
            by_id = {u["toolCallId"]: u for u in updates}
            created_abs = str((self.ws / "created.py").resolve())
            self.assertEqual(
                by_id["w_new"]["content"][0],
                {"type": "diff", "path": created_abs, "oldText": None, "newText": "a = 1\n"},
            )
            self.assertEqual(
                by_id["e_ok"]["content"][0],
                {"type": "diff", "path": created_abs, "oldText": "a = 1\n", "newText": "a = 2\n"},
            )
            self.assertEqual(by_id["e_fail"]["status"], "failed")
            self.assertFalse(
                any(block.get("type") == "diff" for block in by_id["e_fail"].get("content", []))
            )
        finally:
            client1.close()

        # Part 2: Client-delegated fs + terminal emits diff block and live terminal block
        remote_model = MockModel(
            script=[
                (
                    "Client edit and bash",
                    [
                        ToolCall(
                            id="ce1",
                            name="edit_file",
                            arguments={
                                "path": "unsaved.py",
                                "edits": [{"old_str": "buffer = 42\n", "new_str": "buffer = 99\n"}],
                            },
                        ),
                        ToolCall(id="cb1", name="bash", arguments={"command": "echo live"}),
                    ],
                ),
                ("Done remote.", []),
            ]
        )
        client2 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: remote_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": True, "writeTextFile": True},
                            "terminal": True,
                        },
                    },
                }
            )
            client2.recv()
            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client2.recv()["result"]["sessionId"]
            client2.recv()
            client2.recv()

            client2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Run"}]},
                }
            )
            updates: list[dict[str, Any]] = []
            read_count = 0
            while True:
                msg = client2.recv()
                if msg.get("id") == 3 and "method" not in msg:
                    break
                method = msg.get("method")
                if method == "session/update":
                    updates.append(msg["params"]["update"])
                elif method == "fs/read_text_file":
                    read_count += 1
                    client2.send(
                        {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": "buffer = 42\n"}}
                    )
                elif method == "fs/write_text_file":
                    client2.send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
                elif method == "terminal/create":
                    client2.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"terminalId": "term-live-1"},
                        }
                    )
                elif method == "terminal/wait_for_exit":
                    client2.send({"jsonrpc": "2.0", "id": msg["id"], "result": {"exitCode": 0}})
                elif method == "terminal/output":
                    client2.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"output": "live\n", "truncated": False},
                        }
                    )
                elif method == "terminal/release":
                    client2.send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

            self.assertEqual(read_count, 1)
            ce_done = next(
                u
                for u in updates
                if u.get("toolCallId") == "ce1" and u.get("status") == "completed"
            )
            self.assertEqual(
                ce_done["content"][0],
                {
                    "type": "diff",
                    "path": str((self.ws / "unsaved.py").resolve()),
                    "oldText": "buffer = 42\n",
                    "newText": "buffer = 99\n",
                },
            )
            terminal_blocks = [
                u
                for u in updates
                if u.get("toolCallId") == "cb1"
                and u.get("content") == [{"type": "terminal", "terminalId": "term-live-1"}]
            ]
            self.assertEqual(len(terminal_blocks), 1)
        finally:
            client2.close()

    def test_cache_ttl_config_option_and_subagent_step_streaming(self):
        model = MockModel(
            script=[
                (
                    "Delegating",
                    [
                        ToolCall(
                            id="s1",
                            name="subagent",
                            arguments={"agent": "explore", "task": "Inspect files"},
                        )
                    ],
                ),
                (
                    "Child step read",
                    [ToolCall(id="s1", name="glob", arguments={"pattern": "*.py"})],
                ),
                ("Child done.", []),
                ("Parent done.", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, checkpoints=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            new_res = client.recv()["result"]
            sid = new_res["sessionId"]
            client.recv()
            client.recv()

            by_cfg = {opt["id"]: opt for opt in new_res["configOptions"]}
            self.assertEqual(by_cfg["cache_ttl"]["currentValue"], "5m")
            self.assertEqual(
                [o["value"] for o in by_cfg["cache_ttl"]["options"]],
                ["5m", "1h", "off"],
            )

            # Switch cache_ttl to 1h, then off
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "cache_ttl", "value": "1h"},
                }
            )
            resp3, notifs3 = client.recv_until_id(3)
            cfg3 = {opt["id"]: opt for opt in resp3["result"]["configOptions"]}
            self.assertEqual(cfg3["cache_ttl"]["currentValue"], "1h")
            self.assertEqual(
                client.server._sessions[sid].harness.get_cache_stats()["cache_ttl"], "1h"
            )
            self.assertEqual(
                notifs3[0]["params"]["update"]["sessionUpdate"], "config_option_update"
            )

            # Negative case: invalid cache_ttl -> -32602
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "cache_ttl", "value": "2h"},
                }
            )
            err4 = client.recv()
            self.assertEqual(err4["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Subagent step progress emits tool_call_update on parent subagent toolCallId
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Explore workspace"}],
                    },
                }
            )
            resp5, notifs5 = client.recv_until_id(5)
            self.assertEqual(resp5["result"]["stopReason"], "end_turn")
            parent_progress_updates = [
                n["params"]["update"]
                for n in notifs5
                if n["params"]["update"].get("sessionUpdate") == "tool_call_update"
                and n["params"]["update"].get("toolCallId") == "s1"
                and n["params"]["update"].get("status") == "in_progress"
            ]
            self.assertTrue(
                any(
                    "↳ [explore]" in block.get("content", {}).get("text", "")
                    for upd in parent_progress_updates
                    for block in upd.get("content", [])
                ),
                msg=f"Expected parent subagent progress update, got {parent_progress_updates!r}",
            )
            thought_texts = [
                n["params"]["update"]["content"]["text"]
                for n in notifs5
                if n["params"]["update"].get("sessionUpdate") == "agent_thought_chunk"
            ]
            self.assertFalse(any("↳ [explore]" in text for text in thought_texts))
            # Child tool call sharing ID "s1" is scoped ("s1:s1") and does not clobber parent "s1"
            tool_starts = [
                n["params"]["update"]
                for n in notifs5
                if n["params"]["update"].get("sessionUpdate") == "tool_call"
            ]
            tool_ends = [
                n["params"]["update"]
                for n in notifs5
                if n["params"]["update"].get("sessionUpdate") == "tool_call_update"
                and n["params"]["update"].get("status") == "completed"
            ]
            self.assertEqual([t["toolCallId"] for t in tool_starts], ["s1", "s1:s1"])
            self.assertEqual([t["toolCallId"] for t in tool_ends], ["s1:s1", "s1"])
            self.assertEqual(client.server._sessions[sid]._tool_stack(), [])
        finally:
            client.close()

    def test_usage_update_surfaces_gateway_cost_across_model_switch_and_reset(self):
        class _CostReportingModel(MockModel):
            def __init__(self, script, step_costs):
                super().__init__(script=script, cache_ttl="5m")
                self._step_costs = list(step_costs)

            def generate(self, messages, tools):
                cost = self._step_costs.pop(0) if self._step_costs else None
                usage: dict[str, Any] = {"prompt_tokens": 1000, "completion_tokens": 100}
                if cost is not None:
                    usage["cost"] = cost
                self._update_usage(usage)
                return super().generate(messages, tools)

        model_a = _CostReportingModel(
            script=[("First answer", []), ("Second answer", [])],
            step_costs=[0.0015, 0.0025],
        )
        model_b = _CostReportingModel(
            script=[("Switched answer", [])],
            step_costs=[0.003],
        )

        def _factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            h = Harness(
                model=model_a,
                workspace_dir=cwd,
                runs_dir=self.runs_dir,
                max_context_tokens=100000,
                include_tool_docs=False,
                checkpoints=False,
                verbose=False,
            )
            h.merged_config["models"] = {"alpha": "mock-a", "beta": "mock-b"}

            def _switch(spec):
                if spec == "beta":
                    h.model = model_b
                    if h.active_loop is not None:
                        h.active_loop.model = model_b
                    return True, "Switched to beta", model_b
                return False, f"Unknown model {spec}", h.model

            h.switch_model = _switch  # type: ignore[method-assign]
            return h

        client = _BidirectionalStdioHarness.start(
            harness_factory=_factory,
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()  # available_commands_update
            initial_usage = client.recv()["params"]["update"]
            self.assertNotIn("cost", initial_usage)

            # Turn 1: cost = 0.0015
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Hi"}]},
                }
            )
            _, notifs3 = client.recv_until_id(3)
            u3 = [
                n["params"]["update"]
                for n in notifs3
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertEqual(u3[-1]["cost"], {"amount": 0.0015, "currency": "USD"})

            # Switch model mid-session; cost preserves prior 0.0015 before Turn 2 adds 0.003
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "beta"},
                }
            )
            _, notifs4 = client.recv_until_id(4)
            u4 = [
                n["params"]["update"]
                for n in notifs4
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertEqual(u4[-1]["cost"], {"amount": 0.0015, "currency": "USD"})

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Again"}]},
                }
            )
            _, notifs5 = client.recv_until_id(5)
            u5 = [
                n["params"]["update"]
                for n in notifs5
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertEqual(u5[-1]["cost"], {"amount": 0.0045, "currency": "USD"})

            # /new clears accumulated cost until next reported step
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/new"}]},
                }
            )
            _, notifs6 = client.recv_until_id(6)
            u6 = [
                n["params"]["update"]
                for n in notifs6
                if n["params"]["update"].get("sessionUpdate") == "usage_update"
            ]
            self.assertNotIn("cost", u6[-1])
        finally:
            client.close()

    def test_parallel_subagent_progress_routes_to_parent_tool_call(self):
        (self.ws / "a.py").write_text("x = 1\n", encoding="utf-8")

        class _ParallelSubagentModel(MockModel):
            def __init__(self):
                super().__init__(script=[])
                self._lock = threading.Lock()
                self._parent_done = False

            def generate(self, messages, tools):
                tool_names = {t["function"]["name"] for t in tools}
                if "subagent" in tool_names:
                    with self._lock:
                        if not self._parent_done:
                            self._parent_done = True
                            return (
                                "Launching parallel subagents",
                                [
                                    ToolCall(
                                        id="p1",
                                        name="subagent",
                                        arguments={
                                            "tasks": [
                                                {"agent": "explore", "task": "Task A"},
                                                {"agent": "reviewer", "task": "Task B"},
                                            ]
                                        },
                                    )
                                ],
                            )
                    return "Parallel complete.", []
                # Child subagents run glob once, then return summary
                if len(messages) == 2:
                    return (
                        "Inspecting",
                        [ToolCall(id="child_glob", name="glob", arguments={"pattern": "*.py"})],
                    )
                return "Child finished.", []

        model = _ParallelSubagentModel()
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, checkpoints=False),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Run parallel"}],
                    },
                }
            )
            resp, notifs = client.recv_until_id(3)
            self.assertEqual(resp["result"]["stopReason"], "end_turn")
            parent_updates = [
                n["params"]["update"]
                for n in notifs
                if n["params"]["update"].get("sessionUpdate") == "tool_call_update"
                and n["params"]["update"].get("toolCallId") == "p1"
                and n["params"]["update"].get("status") == "in_progress"
            ]
            combined = "\n".join(
                block.get("content", {}).get("text", "")
                for upd in parent_updates
                for block in upd.get("content", [])
            )
            self.assertIn("↳ [explore]", combined)
            self.assertIn("↳ [reviewer]", combined)
            thought_texts = [
                n["params"]["update"]["content"]["text"]
                for n in notifs
                if n["params"]["update"].get("sessionUpdate") == "agent_thought_chunk"
            ]
            self.assertFalse(any("↳ [" in t for t in thought_texts))
        finally:
            client.close()

    def test_acp_client_env_unsaved_write_diff_and_edit_write_fallback(self):
        from core.acp import AcpClientEnvironment, JsonRpcTransport
        from core.environment import Environment

        (self.ws / "existing.py").write_text("disk = 1\n", encoding="utf-8")

        c2s_r_fd, c2s_w_fd = os.pipe()
        s2c_r_fd, s2c_w_fd = os.pipe()
        c2s_r = os.fdopen(c2s_r_fd, "r", encoding="utf-8", buffering=1)
        c2s_w = os.fdopen(c2s_w_fd, "w", encoding="utf-8", buffering=1)
        s2c_r = os.fdopen(s2c_r_fd, "r", encoding="utf-8", buffering=1)
        s2c_w = os.fdopen(s2c_w_fd, "w", encoding="utf-8", buffering=1)
        transport = JsonRpcTransport(c2s_r, s2c_w, io.StringIO())
        acp_env = AcpClientEnvironment(
            Environment(workspace_dir=self.ws),
            transport=transport,
            session_id="sess_edge",
            fs_read=True,
            fs_write=True,
            terminal=True,
        )

        def _client_loop():
            while True:
                line = s2c_r.readline()
                if not line:
                    break
                req = json.loads(line)
                if req["method"] == "fs/read_text_file":
                    c2s_w.write(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req["id"],
                                "result": {"content": "unsaved = 1\n"},
                            }
                        )
                        + "\n"
                    )
                    c2s_w.flush()
                elif req["method"] == "fs/write_text_file":
                    if req["params"]["path"].endswith("existing.py"):
                        c2s_w.write(
                            json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": {}}) + "\n"
                        )
                    else:
                        c2s_w.write(
                            json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": req["id"],
                                    "error": {"code": JSONRPC_METHOD_NOT_FOUND, "message": "nope"},
                                }
                            )
                            + "\n"
                        )
                    c2s_w.flush()

        def _reader_loop():
            while True:
                line = transport.read_next_line()
                if line is None:
                    break
                transport.handle_incoming_response(json.loads(line))

        t_client = threading.Thread(target=_client_loop, daemon=True)
        t_reader = threading.Thread(target=_reader_loop, daemon=True)
        t_client.start()
        t_reader.start()
        try:
            # write_file on an existing file reads unsaved buffer oldText via fs/read_text_file
            acp_env.write_file("existing.py", "unsaved = 2\n")
            abs_existing = str((self.ws / "existing.py").resolve())
            self.assertEqual(
                acp_env.pop_last_diff(abs_existing), ("unsaved = 1\n", "unsaved = 2\n")
            )

            # edit_file falls back to inner.write_file if fs/write_text_file returns -32601
            (self.ws / "fallback.py").write_text("disk = 1\n", encoding="utf-8")
            count, _ = acp_env.edit_file("fallback.py", "unsaved = 1\n", "unsaved = 9\n")
            self.assertEqual(count, 1)
            self.assertEqual((self.ws / "fallback.py").read_text(encoding="utf-8"), "unsaved = 9\n")
        finally:
            transport.close()
            for f in (c2s_w, s2c_w, c2s_r, s2c_r):
                try:
                    f.close()
                except Exception:
                    pass
            t_client.join(timeout=1.0)
            t_reader.join(timeout=1.0)

    def test_session_load_replays_failed_tool_exit_codes(self):
        run_id = "run_failed_tool_replay"
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True)
        trace_payload = {
            "task": {"id": run_id, "instruction": "Check test"},
            "workspace": str(self.ws),
            "total_steps": 1,
            "finish_reason": "completed",
            "steps": [
                {
                    "step_index": 1,
                    "prompt_messages": [{"role": "user", "content": "Check test"}],
                    "model_response": {
                        "content": "",
                        "tool_calls": [
                            {"id": "tc_fail", "name": "bash", "arguments": {"command": "exit 2"}},
                            {"id": "tc_ok", "name": "bash", "arguments": {"command": "echo ok"}},
                        ],
                    },
                    "tool_results": [
                        {"call_id": "tc_fail", "output": "boom", "exit_code": 2},
                        {"call_id": "tc_ok", "output": "ok\n", "exit_code": 0},
                    ],
                }
            ],
            "messages": [
                {"role": "user", "content": "Check test"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "tc_fail",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "exit 2"}'},
                        },
                        {
                            "id": "tc_ok",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "echo ok"}'},
                        },
                    ],
                },
                {"role": "tool", "content": "boom", "tool_call_id": "tc_fail"},
                {"role": "tool", "content": "ok\n", "tool_call_id": "tc_ok"},
            ],
        }
        (run_dir / "trace.json").write_text(json.dumps(trace_payload), encoding="utf-8")

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel(script=[])),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/load",
                    "params": {"sessionId": run_id, "cwd": str(self.ws)},
                }
            )
            resp, notifs = client.recv_until_id(2)
            self.assertIn("models", resp["result"])
            client.recv()
            client.recv()

            replayed_tools = {
                n["params"]["update"]["toolCallId"]: n["params"]["update"]
                for n in notifs
                if n["params"]["update"].get("sessionUpdate") == "tool_call"
            }
            self.assertEqual(replayed_tools["tc_fail"]["status"], "failed")
            self.assertEqual(
                replayed_tools["tc_fail"]["rawOutput"],
                {"output": "boom", "exitCode": 2},
            )
            self.assertEqual(replayed_tools["tc_ok"]["status"], "completed")
            self.assertEqual(
                replayed_tools["tc_ok"]["rawOutput"],
                {"output": "ok\n", "exitCode": 0},
            )
        finally:
            client.close()

    def test_background_shell_with_acp_permission_and_close_cleanup(self):
        model = MockModel(
            script=[
                (
                    "Start bg server",
                    [
                        ToolCall(
                            id="bg1",
                            name="bg_start",
                            arguments={
                                "command": f"{sys.executable} -c 'import time; time.sleep(60)'",
                                "name": "sleeper",
                                "wait_seconds": 0.1,
                            },
                        )
                    ],
                ),
                ("Started.", []),
            ]
        )

        def _ask_factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            return Harness(
                model=model,
                workspace_dir=cwd,
                runs_dir=self.runs_dir,
                permission_mode="ask",
                include_tool_docs=False,
                checkpoints=False,
                verbose=False,
            )

        client = _BidirectionalStdioHarness.start(
            harness_factory=_ask_factory,
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": 1,
                        "clientCapabilities": {
                            "fs": {"readTextFile": True, "writeTextFile": True},
                            "terminal": True,
                        },
                    },
                }
            )
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            bg_provider = next(
                p
                for p in client.server._sessions[sid].harness._active_tool_providers
                if getattr(p, "name", "") == "background_shell"
            )

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Launch bg"}],
                    },
                }
            )
            perm_seen = False
            while True:
                msg = client.recv()
                if msg.get("id") == 3 and "method" not in msg:
                    self.assertEqual(msg["result"]["stopReason"], "end_turn")
                    break
                if msg.get("method") == "session/request_permission":
                    perm_seen = True
                    client.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {
                                "outcome": {"outcome": "selected", "optionId": "allow_once"}
                            },
                        }
                    )
            self.assertTrue(perm_seen)
            handles = list(bg_provider._handles.values())
            self.assertEqual(len(handles), 1)
            self.assertTrue(handles[0].is_running())

            # Closing ACP session tears down background_shell processes deterministically
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/close",
                    "params": {"sessionId": sid},
                }
            )
            close_resp = client.recv()
            self.assertEqual(close_resp["result"], {})
            self.assertFalse(handles[0].is_running())
        finally:
            client.close()

    def test_session_fork_active_checkpoint_persisted_and_session_info_update(self):
        seen_prompts_per_turn: list[list[str]] = []

        class _RecordingModel(MockModel):
            def generate(self, messages, tools):
                seen_prompts_per_turn.append([str(m.content) for m in messages if m.role == "user"])
                return super().generate(messages, tools)

        model = _RecordingModel(
            script=[
                ("Turn 1 answer", []),
                ("Turn 2 answer", []),
                ("Forked full answer", []),
                ("Forked cp1 answer", []),
                ("Forked persisted answer", []),
            ]
        )

        model.model = "mock-a"

        def _fork_factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            h = Harness(
                model=model,
                workspace_dir=cwd,
                runs_dir=self.runs_dir,
                include_tool_docs=False,
                checkpoints=True,
                verbose=False,
            )
            h.merged_config["models"] = {"alpha": "mock-a", "beta": "mock-b"}

            def _switch(spec):
                if spec == "alpha":
                    h.model.model = "mock-a"
                    return True, "Switched to alpha", h.model
                if spec == "beta":
                    h.model.model = "mock-b"
                    return True, "Switched to beta", h.model
                return False, f"Unknown {spec}", h.model

            h.switch_model = _switch  # type: ignore[method-assign]
            return h

        client = _BidirectionalStdioHarness.start(
            harness_factory=_fork_factory,
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            init_resp = client.recv()["result"]
            self.assertEqual(
                init_resp["agentCapabilities"]["sessionCapabilities"],
                {"close": {}, "fork": {}, "list": {}},
            )

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            # Configure parent session before forking
            for req_id, cid, val in [
                (3, "model", "beta"),
                (4, "thought_level", "high"),
                (5, "mode", "ask"),
                (6, "cache_ttl", "1h"),
            ]:
                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "session/set_config_option",
                        "params": {"sessionId": sid, "configId": cid, "value": val},
                    }
                )
                client.recv_until_id(req_id)

            # Turn 1 sets title and emits session_info_update
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Plan alpha"}],
                    },
                }
            )
            _, notifs7 = client.recv_until_id(7)
            info7 = [
                n["params"]["update"]
                for n in notifs7
                if n["params"]["update"].get("sessionUpdate") == "session_info_update"
            ]
            self.assertEqual(len(info7), 1)
            self.assertEqual(info7[0]["title"], "Plan alpha")
            self.assertIn("updatedAt", info7[0])

            # Turn 2 adds second prompt + checkpoint #2; title stays "Plan alpha"
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Refine beta"}],
                    },
                }
            )
            _, notifs8 = client.recv_until_id(8)
            self.assertFalse(
                any(
                    n["params"]["update"].get("sessionUpdate") == "session_info_update"
                    for n in notifs8
                )
            )

            # Fork active session (full memory + propagated config)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "session/fork",
                    "params": {"sessionId": sid},
                }
            )
            fork_resp = client.recv()["result"]
            fork_sid = fork_resp["sessionId"]
            self.assertNotEqual(fork_sid, sid)
            fork_cfg = {opt["id"]: opt["currentValue"] for opt in fork_resp["configOptions"]}
            self.assertEqual(fork_cfg["model"], "beta")
            self.assertEqual(fork_cfg["thought_level"], "high")
            self.assertEqual(fork_cfg["mode"], "ask")
            self.assertEqual(fork_cfg["cache_ttl"], "1h")
            self.assertEqual(
                client.recv()["params"]["update"]["sessionUpdate"], "available_commands_update"
            )
            self.assertEqual(client.recv()["params"]["update"]["sessionUpdate"], "usage_update")
            fork_info = client.recv()["params"]["update"]
            self.assertEqual(fork_info["sessionUpdate"], "session_info_update")
            self.assertEqual(fork_info["title"], "Plan alpha (fork)")

            # Prompting full fork includes both prior turns without mutating parent
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": fork_sid,
                        "prompt": [{"type": "text", "text": "Fork step"}],
                    },
                }
            )
            client.recv_until_id(10)
            self.assertEqual(seen_prompts_per_turn[-1], ["Plan alpha", "Refine beta", "Fork step"])
            self.assertEqual(
                [
                    str(m.content)
                    for m in client.server._sessions[sid].memory.get_messages()
                    if m.role == "user"
                ],
                ["Plan alpha", "Refine beta"],
            )

            # Fork active session at checkpointId=1 slices memory before Turn 1
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "session/fork",
                    "params": {"sessionId": sid, "checkpointId": 1},
                }
            )
            cp_fork_sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": cp_fork_sid,
                        "prompt": [{"type": "text", "text": "Branch at 1"}],
                    },
                }
            )
            client.recv_until_id(12)
            self.assertEqual(seen_prompts_per_turn[-1], ["Branch at 1"])

            # /new emits session_info_update with title=None
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "/new"}]},
                }
            )
            _, notifs13 = client.recv_until_id(13)
            reset_info = [
                n["params"]["update"]
                for n in notifs13
                if n["params"]["update"].get("sessionUpdate") == "session_info_update"
            ]
            self.assertEqual(len(reset_info), 1)
            self.assertIsNone(reset_info[0]["title"])

            # Persisted session fork from trace.json
            persisted_dir = self.runs_dir / "persisted_src"
            persisted_dir.mkdir(parents=True)
            (persisted_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "task": {"id": "persisted_src", "instruction": "Saved task"},
                        "workspace": str(self.ws),
                        "total_steps": 1,
                        "messages": [
                            {"role": "user", "content": "Saved task"},
                            {"role": "assistant", "content": "Saved reply"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "session/fork",
                    "params": {"sessionId": "persisted_src"},
                }
            )
            pf_sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()
            pf_info = client.recv()["params"]["update"]
            self.assertEqual(pf_info["title"], "Saved task (fork)")
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 15,
                    "method": "session/prompt",
                    "params": {"sessionId": pf_sid, "prompt": [{"type": "text", "text": "Next"}]},
                }
            )
            client.recv_until_id(15)
            self.assertEqual(seen_prompts_per_turn[-1], ["Saved task", "Next"])

            # Negative cases for session/fork
            for req_id, params, expected_code in [
                (16, {"sessionId": ""}, JSONRPC_INVALID_PARAMS),
                (17, {"sessionId": sid, "checkpointId": True}, JSONRPC_INVALID_PARAMS),
                (18, {"sessionId": sid, "checkpointId": 999}, JSONRPC_INVALID_PARAMS),
                (19, {"sessionId": "persisted_src", "checkpointId": 1}, JSONRPC_INVALID_PARAMS),
                (20, {"sessionId": "missing_session"}, ACP_SESSION_NOT_FOUND),
            ]:
                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "session/fork",
                        "params": params,
                    }
                )
                self.assertEqual(client.recv()["error"]["code"], expected_code)
        finally:
            client.close()

    def test_model_aware_config_options_adapt_on_model_switch(self):
        class _CapabilityModel(MockModel):
            def __init__(self, name: str, *, reasoning_format: str, cache_strategy: str):
                super().__init__(script=[], cache_ttl="1h", reasoning_effort="xhigh")
                self.model = name
                self.provider = name
                self.reasoning_format = reasoning_format
                self.cache_strategy = cache_strategy

        openrouter_m = _CapabilityModel(
            "or-sonnet", reasoning_format="openrouter", cache_strategy="anthropic_block"
        )
        openai_m = _CapabilityModel(
            "openai-4o", reasoning_format="standard", cache_strategy="implicit"
        )
        ollama_m = _CapabilityModel("ollama-local", reasoning_format="none", cache_strategy="none")

        def _cap_factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            h = Harness(
                model=openrouter_m,
                workspace_dir=cwd,
                runs_dir=self.runs_dir,
                cache_ttl="1h",
                reasoning_effort="xhigh",
                include_tool_docs=False,
                checkpoints=False,
                verbose=False,
            )
            h.merged_config["models"] = {
                "or-sonnet": "or-sonnet",
                "openai-4o": "openai-4o",
                "ollama-local": "ollama-local",
            }
            mapping = {
                "or-sonnet": openrouter_m,
                "openai-4o": openai_m,
                "ollama-local": ollama_m,
            }

            def _switch(spec):
                target = mapping.get(spec)
                if target is None:
                    return False, f"Unknown {spec}", h.model
                target.set_reasoning_effort(h.reasoning_effort)
                target.set_cache_ttl(h.cache_ttl)
                h.model = target
                if h.active_loop is not None:
                    h.active_loop.model = target
                return True, f"Switched to {spec}", target

            h.switch_model = _switch  # type: ignore[method-assign]
            return h

        client = _BidirectionalStdioHarness.start(
            harness_factory=_cap_factory,
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            new_res = client.recv()["result"]
            sid = new_res["sessionId"]
            client.recv()
            client.recv()

            cfg0 = {opt["id"]: opt for opt in new_res["configOptions"]}
            self.assertEqual(
                [o["value"] for o in cfg0["thought_level"]["options"]],
                ["off", "low", "medium", "high", "xhigh", "max"],
            )
            self.assertEqual(cfg0["thought_level"]["currentValue"], "xhigh")
            self.assertEqual(
                [o["value"] for o in cfg0["cache_ttl"]["options"]],
                ["5m", "1h", "off"],
            )
            self.assertEqual(cfg0["cache_ttl"]["currentValue"], "1h")

            # Switching to standard/implicit clamps xhigh->high & 1h->5m and narrows options
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "openai-4o"},
                }
            )
            resp3, _ = client.recv_until_id(3)
            cfg3 = {opt["id"]: opt for opt in resp3["result"]["configOptions"]}
            self.assertEqual(
                [o["value"] for o in cfg3["thought_level"]["options"]],
                ["off", "low", "medium", "high"],
            )
            self.assertEqual(cfg3["thought_level"]["currentValue"], "high")
            self.assertEqual(
                [o["value"] for o in cfg3["cache_ttl"]["options"]],
                ["5m", "off"],
            )
            self.assertEqual(cfg3["cache_ttl"]["currentValue"], "5m")

            # Negative cases on standard/implicit model: xhigh and 1h are rejected
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "thought_level", "value": "xhigh"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "cache_ttl", "value": "1h"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)

            # Switching to reasoning_format='none' + cache_strategy='none' omits both options
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "ollama-local"},
                }
            )
            resp6, _ = client.recv_until_id(6)
            cfg6 = {opt["id"]: opt for opt in resp6["result"]["configOptions"]}
            self.assertNotIn("thought_level", cfg6)
            self.assertNotIn("cache_ttl", cfg6)
            self.assertIn("model", cfg6)
            self.assertIn("mode", cfg6)

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "thought_level", "value": "low"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "cache_ttl", "value": "5m"},
                }
            )
            self.assertEqual(client.recv()["error"]["code"], JSONRPC_INVALID_PARAMS)
        finally:
            client.close()

    def test_acp_client_env_aborts_before_rpc_when_cancelled(self):
        from core.acp import AcpClientEnvironment, JsonRpcTransport
        from core.environment import Environment
        from core.protocols import ModelCancelledError

        cancel_event = threading.Event()
        cancel_event.set()
        transport = JsonRpcTransport(io.StringIO(""), io.StringIO(), io.StringIO())
        acp_env = AcpClientEnvironment(
            Environment(workspace_dir=self.ws),
            transport=transport,
            session_id="sess_cancel",
            fs_read=True,
            fs_write=True,
            terminal=True,
            cancel_event=cancel_event,
        )
        with self.assertRaises(ModelCancelledError):
            acp_env.read_file("any.py")
        with self.assertRaises(ModelCancelledError):
            acp_env.write_file("any.py", "x = 1\n")
        with self.assertRaises(ModelCancelledError):
            acp_env.execute_bash("echo never")

    def test_acp_require_finish_tool_nudges_narration_and_enforces_finish_gate(self):
        """Invariant: ACP with require_finish_tool=True nudges progress text and honors finish_verification_gate."""
        model = MockModel(
            [
                # Step 1: narrates plan with no tool call -> must be nudged, not end_turn
                ("Pinning the verifier base to bookworm.", []),
                # Step 2: edits file
                (
                    "",
                    [
                        ToolCall(
                            id="e1",
                            name="write_file",
                            arguments={
                                "path": "Dockerfile",
                                "content": "FROM python:3.11-bookworm\n",
                            },
                        )
                    ],
                ),
                # Step 3: tries to finish before verification -> blocked by finish_verification_gate
                (
                    "",
                    [
                        ToolCall(
                            id="f_blocked",
                            name="finish",
                            arguments={"summary": "Premature finish."},
                        )
                    ],
                ),
                # Step 4: runs verification check
                ("", [ToolCall(id="b1", name="bash", arguments={"command": "echo verified"})]),
                # Step 5: calls finish with empty content -> summary surfaced as agent_message_chunk
                (
                    "",
                    [
                        ToolCall(
                            id="f_ok",
                            name="finish",
                            arguments={"summary": "Pinned Dockerfile and verified."},
                        )
                    ],
                ),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(
                lambda: model,
                require_finish_tool=True,
                finish_verification_gate=True,
            ),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Update Dockerfile"}],
                    },
                }
            )
            resp, updates = client.recv_until_id(3)
            self.assertEqual(resp["result"]["stopReason"], "end_turn")

            thoughts = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "agent_thought_chunk"
            )
            self.assertIn("prompting model to continue or call finish (1/3)", thoughts)

            msgs = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertIn("Pinning the verifier base to bookworm.", msgs)
            self.assertIn("Pinned Dockerfile and verified.", msgs)
            self.assertEqual(
                (self.ws / "Dockerfile").read_text(encoding="utf-8"), "FROM python:3.11-bookworm\n"
            )
            self.assertEqual(model.step_idx, 5)
        finally:
            client.close()

    def test_acp_require_finish_tool_hits_max_turn_requests_without_orphan_nudge(self):
        """Invariant: hitting max_steps_per_turn during ACP nudging returns max_turn_requests cleanly."""
        model = MockModel(
            [
                ("Still thinking...", []),
                ("Still thinking again...", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, require_finish_tool=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
            max_steps_per_turn=2,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Do work"}]},
                }
            )
            resp, _ = client.recv_until_id(3)
            self.assertEqual(resp["result"], {"stopReason": "max_turn_requests"})
            session = client.server._sessions[sid]
            user_msgs = [m.content for m in session.memory.messages if m.role == "user"]
            # Initial prompt + 1 nudge after step 1; step 2 hit max_steps_per_turn without orphan nudge
            self.assertEqual(len(user_msgs), 2)
        finally:
            client.close()


class TestAcpSubpackageArchitecture(unittest.TestCase):
    """Verifies core.acp subpackage facade re-exports, transport protocol, and method routing."""

    def test_facade_reexports_match_submodules(self):
        import core.acp as acp_facade
        from core.acp import env as acp_env
        from core.acp import rpc as acp_rpc
        from core.acp import server as acp_server
        from core.acp import session as acp_session

        self.assertIs(acp_facade.JsonRpcError, acp_rpc.JsonRpcError)
        self.assertIs(acp_facade.JsonRpcTransport, acp_rpc.JsonRpcTransport)
        self.assertIs(acp_facade.AcpTransport, acp_rpc.AcpTransport)
        self.assertIs(acp_facade.sanitize_acp_mcp_servers, acp_rpc.sanitize_acp_mcp_servers)
        self.assertIs(acp_facade.prompt_blocks_to_content, acp_rpc.prompt_blocks_to_content)
        self.assertIs(acp_facade.prompt_blocks_to_text, acp_rpc.prompt_blocks_to_text)
        self.assertIs(acp_facade.AcpClientEnvironment, acp_env.AcpClientEnvironment)
        self.assertIs(acp_facade.AcpSession, acp_session.AcpSession)
        self.assertIs(acp_facade.AcpServer, acp_server.AcpServer)

    def test_jsonrpc_transport_satisfies_acp_transport_protocol(self):
        from core.acp import AcpTransport, JsonRpcTransport

        transport = JsonRpcTransport(io.StringIO(""), io.StringIO(), io.StringIO())
        self.assertIsInstance(transport, AcpTransport)
        self.assertEqual(transport.closed, False)
        transport.close()
        self.assertEqual(transport.closed, True)

    def test_server_declarative_method_router_and_negative_lookup(self):
        stdin_buf = io.StringIO("")
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        server = AcpServer(stdin=stdin_buf, stdout=stdout_buf, stderr=stderr_buf)
        self.assertEqual(
            set(server._request_handlers.keys()),
            {
                "initialize",
                "session/new",
                "session/load",
                "session/fork",
                "session/list",
                "session/set_config_option",
                "session/set_model",
                "session/set_mode",
                "session/close",
                "session/prompt",
            },
        )
        self.assertEqual(set(server._notification_handlers.keys()), {"session/cancel"})

        server._dispatch_message(
            json.dumps(
                {"jsonrpc": "2.0", "id": 99, "method": "session/does_not_exist", "params": {}}
            )
        )
        frame = json.loads(stdout_buf.getvalue().strip())
        self.assertEqual(frame["id"], 99)
        self.assertEqual(frame["error"]["code"], JSONRPC_METHOD_NOT_FOUND)
        self.assertEqual(frame["error"]["message"], "Method not found: session/does_not_exist")


class TestAcpSessionFixes(TestAcpServerIntegration):
    """Regression tests for interactive continuation guards, link/finish updates, and bash cancellation."""

    def test_guard_incomplete_turns_allows_clean_end_and_quietly_nudges_trailing_colon(self):
        """Invariant: guard_incomplete_turns nudges trailing-colon narration silently and allows direct answers."""
        model = MockModel(
            [
                ("Checking the file:", []),
                ("Done.", [ToolCall(id="r1", name="read_file", arguments={"path": "note.txt"})]),
                ("The note says hello.", []),
            ]
        )
        (self.ws / "note.txt").write_text("hello\n", encoding="utf-8")
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(
                lambda: model, require_finish_tool=False, guard_incomplete_turns=True
            ),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Read note"}]},
                }
            )
            resp, updates = client.recv_until_id(3)
            self.assertEqual(resp["result"]["stopReason"], "end_turn")
            self.assertEqual(model.step_idx, 3)

            thoughts = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "agent_thought_chunk"
            )
            self.assertEqual(thoughts, "")

            tool_calls = [
                n["params"]["update"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "tool_call"
            ]
            self.assertEqual(len(tool_calls), 1)
            self.assertEqual(
                tool_calls[0]["locations"],
                [{"path": str((self.ws / "note.txt").resolve())}],
            )

            msgs = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertIn("The note says hello.", msgs)
        finally:
            client.close()

    def test_finish_summary_preserved_after_streamed_prefix_and_on_session_load_replay(self):
        """Invariant: finish summary is surfaced even if a prefix was streamed, and replays on session/load."""

        class _StreamPrefixAndFinishModel(MockModel):
            def generate_stream(self, messages, tools, on_event=None):
                from core.types import STREAM_TEXT, StreamEvent

                if on_event is not None:
                    on_event(StreamEvent(kind=STREAM_TEXT, text="Finalizing:"))
                self.step_idx += 1
                return (
                    "Finalizing:",
                    [
                        ToolCall(
                            id="f1",
                            name="finish",
                            arguments={"summary": "Completed [note.txt](/abs/note.txt)."},
                        )
                    ],
                )

        model = _StreamPrefixAndFinishModel([])
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model, require_finish_tool=True),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Finish up"}]},
                }
            )
            resp, updates = client.recv_until_id(3)
            self.assertEqual(resp["result"]["stopReason"], "end_turn")
            msgs = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertEqual(msgs, "Finalizing:\n\nCompleted [note.txt](/abs/note.txt).")

            # Reload active session and verify finish summary replays in agent_message_chunk
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/load",
                    "params": {"sessionId": sid, "cwd": str(self.ws)},
                }
            )
            load_resp, load_updates = client.recv_until_id(4)
            self.assertIn("configOptions", load_resp["result"])
            replayed = "".join(
                n["params"]["update"]["content"]["text"]
                for n in load_updates
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertEqual(replayed, "Finalizing:\n\nCompleted [note.txt](/abs/note.txt).")
        finally:
            client.close()

    def test_session_cancel_aborts_running_local_bash_subprocess_promptly(self):
        """Invariant: session/cancel kills an active local bash subprocess without waiting for timeout."""
        import time

        model = MockModel(
            [
                (
                    "",
                    [
                        ToolCall(
                            id="b1", name="bash", arguments={"command": "sleep 30", "timeout": 30}
                        )
                    ],
                ),
                ("Recovered after cancel.", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Sleep"}]},
                }
            )

            # Wait until tool_call notification arrives so bash is actively running
            while True:
                msg = client.recv()
                upd = msg.get("params", {}).get("update", {})
                if upd.get("sessionUpdate") == "tool_call" and upd.get("toolCallId") == "b1":
                    break

            t0 = time.monotonic()
            client.send(
                {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}
            )
            resp, _ = client.recv_until_id(3)
            self.assertLess(time.monotonic() - t0, 3.0)
            self.assertEqual(resp["result"]["stopReason"], "cancelled")

            # Subsequent turn works cleanly
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Next"}]},
                }
            )
            resp2, updates2 = client.recv_until_id(4)
            self.assertEqual(resp2["result"]["stopReason"], "end_turn")
            msgs2 = "".join(
                n["params"]["update"]["content"]["text"]
                for n in updates2
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            )
            self.assertEqual(msgs2, "Recovered after cancel.")
        finally:
            client.close()

    def test_terminal_create_falls_back_to_sh_and_caches_shell(self):
        """Invariant: When /bin/bash is missing (-32002), terminal/create falls back to /bin/sh and caches it."""
        model = MockModel(
            [
                ("", [ToolCall(id="b1", name="bash", arguments={"command": "echo first"})]),
                ("", [ToolCall(id="b2", name="bash", arguments={"command": "echo second"})]),
                ("Done.", []),
            ]
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": 1, "clientCapabilities": {"terminal": True}},
                }
            )
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Run"}]},
                }
            )
            creates: list[tuple[str, list[str]]] = []
            while True:
                msg = client.recv()
                if msg.get("id") == 3 and "method" not in msg:
                    resp = msg
                    break
                method = msg.get("method")
                if method == "session/update":
                    continue
                if method == "terminal/create":
                    cmd = msg["params"]["command"]
                    args = list(msg["params"]["args"])
                    creates.append((cmd, args))
                    if cmd == "/bin/bash":
                        client.send(
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "error": {"code": -32002, "message": "Resource not found"},
                            }
                        )
                    else:
                        client.send(
                            {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"terminalId": f"t-{len(creates)}"},
                            }
                        )
                elif method == "terminal/wait_for_exit":
                    client.send({"jsonrpc": "2.0", "id": msg["id"], "result": {"exitCode": 0}})
                elif method == "terminal/output":
                    client.send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"output": "ok\n", "truncated": False},
                        }
                    )
                elif method == "terminal/release":
                    client.send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})

            self.assertEqual(resp["result"]["stopReason"], "end_turn")
            self.assertEqual(
                creates,
                [
                    ("/bin/bash", ["-c", "echo first"]),
                    ("/bin/sh", ["-c", "echo first"]),
                    ("/bin/sh", ["-c", "echo second"]),
                ],
            )
        finally:
            client.close()

    def test_session_load_preserves_session_id_across_multiple_restarts(self):
        """Invariant: Multiple ACP server restarts with session/load resume from the latest loaded turn."""
        # Turn 1 on server 1
        c1 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([("Reply one.", [])])),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            c1.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            c1.recv()
            c1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = c1.recv()["result"]["sessionId"]
            c1.recv()
            c1.recv()
            c1.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Turn 1"}]},
                }
            )
            r1, _ = c1.recv_until_id(3)
            self.assertEqual(r1["result"]["stopReason"], "end_turn")
            c1.send(
                {"jsonrpc": "2.0", "id": 4, "method": "session/close", "params": {"sessionId": sid}}
            )
            c1.recv_until_id(4)
        finally:
            c1.close()

        # Turn 2 on server 2 via session/load
        c2 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([("Reply two.", [])])),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            c2.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            c2.recv()
            c2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/load",
                    "params": {"sessionId": sid, "cwd": str(self.ws)},
                }
            )
            c2.recv_until_id(2)
            c2.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "Turn 2"}]},
                }
            )
            r2, _ = c2.recv_until_id(3)
            self.assertEqual(r2["result"]["stopReason"], "end_turn")
            c2.send(
                {"jsonrpc": "2.0", "id": 4, "method": "session/close", "params": {"sessionId": sid}}
            )
            c2.recv_until_id(4)
        finally:
            c2.close()

        # Server 3 reloads and must replay both Turn 1 and Turn 2
        c3 = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: MockModel([("Reply three.", [])])),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            c3.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            c3.recv()
            c3.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/load",
                    "params": {"sessionId": sid, "cwd": str(self.ws)},
                }
            )
            _, load_updates = c3.recv_until_id(2)
            replayed_user = [
                n["params"]["update"]["content"]["text"]
                for n in load_updates
                if n["params"]["update"].get("sessionUpdate") == "user_message_chunk"
            ]
            replayed_agent = [
                n["params"]["update"]["content"]["text"]
                for n in load_updates
                if n["params"]["update"].get("sessionUpdate") == "agent_message_chunk"
            ]
            self.assertEqual(replayed_user, ["Turn 1", "Turn 2"])
            self.assertEqual(replayed_agent, ["Reply one.", "Reply two."])
        finally:
            c3.close()

    def test_session_affinity_and_reselecting_active_passthrough_model(self):
        """Invariant: ACP seeds model session affinity from sessionId and allows re-selecting the active model."""
        from core.acp.rpc import DEFAULT_ACP_MAX_STEPS_PER_TURN
        from core.model import HttpChatModel

        self.assertEqual(DEFAULT_ACP_MAX_STEPS_PER_TURN, 500)
        http_model = HttpChatModel(
            base_url="https://ai-gateway.vercel.sh/v1",
            model="meta/muse-ember-1.1",
            api_key="test-key",
            provider="vercel",
        )
        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(lambda: http_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            new_resp = client.recv()
            sid = new_resp["result"]["sessionId"]
            client.recv()
            client.recv()
            self.assertEqual(http_model._session_id, sid)

            # Re-selecting the active pass-through model succeeds cleanly
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {
                        "sessionId": sid,
                        "configId": "model",
                        "value": "meta/muse-ember-1.1",
                    },
                }
            )
            ok_resp, _ = client.recv_until_id(3)
            self.assertIn("configOptions", ok_resp["result"])

            # Negative case: truly unknown model still fails with -32602
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/set_config_option",
                    "params": {
                        "sessionId": sid,
                        "configId": "model",
                        "value": "nonexistent/unknown-model",
                    },
                }
            )
            err_resp, _ = client.recv_until_id(4)
            self.assertEqual(err_resp["error"]["code"], -32602)
        finally:
            client.close()

    def test_load_task_id_sanitizes_paths_and_extracts_session_token(self):
        """Invariant: _load_task_id prevents path traversal and extracts sess_<id> from full run IDs."""
        self.assertEqual(
            AcpServer._load_task_id("acp_sess_357cdfff1e80_20261211_152017_46cf54"),
            "acp_load_sess_357cdfff1e80",
        )
        self.assertEqual(
            AcpServer._load_task_id("acp_load_sess_357cdfff1e80_20261211_155142_ff4ae0"),
            "acp_load_sess_357cdfff1e80",
        )
        self.assertEqual(AcpServer._load_task_id("../../etc/passwd"), "acp_load_etc_passwd")
        self.assertNotIn("/", AcpServer._load_task_id("../a/b"))
        self.assertNotIn("..", AcpServer._load_task_id("../a/b"))

    def test_acp_meta_sidecar_sync_across_list_load_fork_and_live_updates(self):
        """Invariant: ACP session/new, prompt, model switch, /new, session/fork, session/load, and session/list stay synced via meta.json without reading trace.json."""
        from unittest.mock import patch

        from core.session import SESSION_META_FILENAME, read_session_meta

        model = MockModel(
            script=[
                ("Initial answer", []),
                ("After reset answer", []),
                ("Forked answer", []),
                ("Reloaded answer", []),
            ]
        )
        model.model = "mock-a"

        def _factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            h = Harness(
                model=model,
                workspace_dir=cwd,
                runs_dir=self.runs_dir,
                include_tool_docs=False,
                checkpoints=True,
                verbose=False,
            )
            h.merged_config["models"] = {"alpha": "mock-a", "beta": "mock-b"}

            def _switch(spec: str):
                if spec == "alpha":
                    h.model.model = "mock-a"
                    return True, "Switched to alpha", h.model
                if spec == "beta":
                    h.model.model = "mock-b"
                    return True, "Switched to beta", h.model
                return False, f"Unknown {spec}", h.model

            h.switch_model = _switch  # type: ignore[method-assign]
            return h

        client = _BidirectionalStdioHarness.start(
            harness_factory=_factory,
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv()

            # 1. session/new writes initial meta.json
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws)},
                }
            )
            sid = client.recv()["result"]["sessionId"]
            client.recv()
            client.recv()
            run_dir = client.server._sessions[sid].run_dir
            meta_init = read_session_meta(run_dir / SESSION_META_FILENAME)
            self.assertIsNotNone(meta_init)
            assert meta_init is not None
            self.assertEqual(meta_init["step_count"], 0)
            self.assertEqual(meta_init["model"], "mock-a")
            self.assertEqual(meta_init["workspace"], str(self.ws.resolve()))
            self.assertIsNone(meta_init["title"])
            self.assertEqual(meta_init["finish_reason"], "running")

            # 2. Model switch updates meta.json live
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/set_config_option",
                    "params": {"sessionId": sid, "configId": "model", "value": "beta"},
                }
            )
            client.recv_until_id(3)
            meta_switched = read_session_meta(run_dir / SESSION_META_FILENAME)
            assert meta_switched is not None
            self.assertEqual(meta_switched["model"], "mock-b")

            # 3. First prompt updates title and step_count live
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Build sidecar index"}],
                    },
                }
            )
            client.recv_until_id(4)
            meta_turn1 = read_session_meta(run_dir / SESSION_META_FILENAME)
            assert meta_turn1 is not None
            self.assertEqual(meta_turn1["title"], "Build sidecar index")
            self.assertEqual(meta_turn1["step_count"], 1)

            # 4. /new clears live title in meta.json, next prompt sets new title
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "/new"}],
                    },
                }
            )
            client.recv_until_id(5)
            meta_reset = read_session_meta(run_dir / SESSION_META_FILENAME)
            assert meta_reset is not None
            self.assertIsNone(meta_reset["title"])
            self.assertEqual(meta_reset["step_count"], 0)

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Fresh title after reset"}],
                    },
                }
            )
            client.recv_until_id(6)
            meta_turn2 = read_session_meta(run_dir / SESSION_META_FILENAME)
            assert meta_turn2 is not None
            self.assertEqual(meta_turn2["title"], "Fresh title after reset")
            self.assertEqual(meta_turn2["step_count"], 1)

            # 5. session/fork (active) writes meta.json with forked title, inherited model, and carried step_count
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "session/fork",
                    "params": {"sessionId": sid},
                }
            )
            fork_resp, _ = client.recv_until_id(7)
            fork_sid = fork_resp["result"]["sessionId"]
            fork_dir = client.server._sessions[fork_sid].run_dir
            meta_fork = read_session_meta(fork_dir / SESSION_META_FILENAME)
            assert meta_fork is not None
            self.assertEqual(meta_fork["title"], "Fresh title after reset (fork)")
            self.assertEqual(meta_fork["model"], "mock-b")
            self.assertEqual(meta_fork["step_count"], 1)

            # Prompt on forked session increments cumulative step_count to 2
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": fork_sid,
                        "prompt": [{"type": "text", "text": "Continue on fork"}],
                    },
                }
            )
            client.recv_until_id(8)
            meta_fork_after = read_session_meta(fork_dir / SESSION_META_FILENAME)
            assert meta_fork_after is not None
            self.assertEqual(meta_fork_after["step_count"], 2)

            # Close both sessions -> finish_reason="session_ended" in meta.json
            for close_id, close_sid in ((9, sid), (10, fork_sid)):
                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": close_id,
                        "method": "session/close",
                        "params": {"sessionId": close_sid},
                    }
                )
                client.recv_until_id(close_id)

            meta_fork_closed = read_session_meta(fork_dir / SESSION_META_FILENAME)
            assert meta_fork_closed is not None
            self.assertEqual(meta_fork_closed["finish_reason"], "session_ended")
            self.assertEqual(meta_fork_closed["step_count"], 2)

            # 6. session/list discovers persisted sessions via meta.json without opening trace.json or trajectory.jsonl
            real_open = Path.open
            real_read_text = Path.read_text

            def forbid_trace_open(path_self, *args, **kwargs):
                if path_self.name in ("trace.json", "trajectory.jsonl"):
                    raise AssertionError(f"session/list must not open {path_self.name}")
                return real_open(path_self, *args, **kwargs)

            def forbid_trace_read(path_self, *args, **kwargs):
                if path_self.name in ("trace.json", "trajectory.jsonl"):
                    raise AssertionError(f"session/list must not read {path_self.name}")
                return real_read_text(path_self, *args, **kwargs)

            with (
                patch.object(Path, "open", forbid_trace_open),
                patch.object(Path, "read_text", forbid_trace_read),
            ):
                client.send(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "session/list",
                        "params": {"cwd": str(self.ws)},
                    }
                )
                list_resp, _ = client.recv_until_id(11)

            listed = {row["sessionId"]: row for row in list_resp["result"]["sessions"]}
            self.assertIn(fork_dir.name, listed)
            self.assertEqual(listed[fork_dir.name]["title"], "Fresh title after reset (fork)")
            self.assertEqual(listed[fork_dir.name]["updatedAt"], meta_fork_closed["updated_at"])

            # 7. session/load restores forked title and carried step_count into loaded run's meta.json
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "session/load",
                    "params": {"sessionId": fork_dir.name, "cwd": str(self.ws)},
                }
            )
            client.recv_until_id(12)
            loaded_sess = client.server._sessions[fork_dir.name]
            loaded_dir = loaded_sess.run_dir
            meta_loaded = read_session_meta(loaded_dir / SESSION_META_FILENAME)
            assert meta_loaded is not None
            self.assertEqual(meta_loaded["title"], "Fresh title after reset (fork)")
            self.assertEqual(meta_loaded["step_count"], 2)

            # Follow-up prompt on loaded session increments cumulative step_count to 3
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 13,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": fork_dir.name,
                        "prompt": [{"type": "text", "text": "Post-load turn"}],
                    },
                }
            )
            client.recv_until_id(13)
            meta_loaded_after = read_session_meta(loaded_dir / SESSION_META_FILENAME)
            assert meta_loaded_after is not None
            self.assertEqual(meta_loaded_after["step_count"], 3)
            self.assertEqual(meta_loaded_after["title"], "Fresh title after reset (fork)")

            # 8. session/fork of a persisted (closed) session syncs meta.json with forked title and carried step_count
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "session/fork",
                    "params": {"sessionId": run_dir.name, "cwd": str(self.ws)},
                }
            )
            pfork_resp, _ = client.recv_until_id(14)
            pfork_sid = pfork_resp["result"]["sessionId"]
            pfork_dir = client.server._sessions[pfork_sid].run_dir
            meta_pfork = read_session_meta(pfork_dir / SESSION_META_FILENAME)
            assert meta_pfork is not None
            self.assertEqual(meta_pfork["title"], "Fresh title after reset (fork)")
            self.assertEqual(meta_pfork["step_count"], 1)
        finally:
            client.close()

    def test_zero_step_load_and_fork_remain_reloadable_and_new_resets_step_count(self):
        """Invariant: closing a 0-step ACP session/load or session/fork keeps messages in trace.json for reload, and /new resets step_index and meta step_count."""
        from core.session import SESSION_META_FILENAME, load_session_messages, read_session_meta

        def _make_model() -> MockModel:
            return MockModel(script=[("Initial reply", []), ("After new reply", [])])

        client = _BidirectionalStdioHarness.start(
            harness_factory=self._make_factory(_make_model),
            default_cwd=self.ws,
            runs_dir=self.runs_dir,
        )
        try:
            # 1. Create and run one turn so a persisted session exists
            client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            client.recv_until_id(1)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/new",
                    "params": {"cwd": str(self.ws), "mcpServers": []},
                }
            )
            new_resp, _ = client.recv_until_id(2)
            sid = new_resp["result"]["sessionId"]
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "Hello ACP"}],
                    },
                }
            )
            client.recv_until_id(3)

            # 2. Fork active session and close with 0 new steps -> trace.json retains messages
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session/fork",
                    "params": {"sessionId": sid, "cwd": str(self.ws)},
                }
            )
            fork_resp, _ = client.recv_until_id(4)
            fork_sid = fork_resp["result"]["sessionId"]
            fork_session = client.server._sessions[fork_sid]
            fork_dir = fork_session.run_dir
            fork_session.close()
            fork_msgs, fork_meta = load_session_messages(fork_dir)
            self.assertEqual(fork_meta["total_steps"], 1)
            self.assertTrue(
                any(m.get("content") == "Hello ACP" for m in fork_msgs),
                f"Expected original prompt in forked 0-step trace.json, got {fork_msgs}",
            )

            # 3. Load session and close with 0 new steps -> reload still succeeds with full messages
            orig_dir = client.server._sessions[sid].run_dir
            client.server._sessions[sid].close()
            client.server._sessions.pop(sid, None)
            client.server._sessions.pop(fork_sid, None)

            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session/load",
                    "params": {"sessionId": orig_dir.name, "cwd": str(self.ws), "mcpServers": []},
                }
            )
            client.recv_until_id(5)
            loaded_session = client.server._sessions[orig_dir.name]
            loaded_dir = loaded_session.run_dir
            loaded_session.close()
            loaded_msgs, loaded_meta = load_session_messages(loaded_dir)
            self.assertEqual(loaded_meta["total_steps"], 1)
            self.assertTrue(
                any(m.get("content") == "Initial reply" for m in loaded_msgs),
                f"Expected assistant reply in loaded 0-step trace.json, got {loaded_msgs}",
            )

            # 4. /new resets step_index to 1 and meta.json step_count to 0, title to None
            client.server._sessions.pop(orig_dir.name, None)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "session/load",
                    "params": {"sessionId": orig_dir.name, "cwd": str(self.ws), "mcpServers": []},
                }
            )
            client.recv_until_id(6)
            reloaded = client.server._sessions[orig_dir.name]
            self.assertEqual(reloaded.step_index, 2)
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": 7,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": orig_dir.name,
                        "prompt": [{"type": "text", "text": "/new"}],
                    },
                }
            )
            client.recv_until_id(7)
            self.assertEqual(reloaded.step_index, 1)
            reset_meta = read_session_meta(reloaded.run_dir / SESSION_META_FILENAME)
            assert reset_meta is not None
            self.assertIsNone(reset_meta["title"])
            self.assertEqual(reset_meta["step_count"], 0)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
