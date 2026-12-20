import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from core.environment import (
    ContainerEnvironment,
    Environment,
    GuardedEnvironment,
    ReadOnlyEnvironment,
    is_docker_available,
)
from core.harness import Harness
from core.model import MockModel
from core.sandbox import detect_os_sandbox_backend
from core.subagents import Subagent, SubagentTool
from core.tools import ToolRegistry
from core.types import Task, ToolCall
from plugins.mcp import McpServerConfig, McpToolProvider, create_mcp_provider
from plugins.mcp.config import resolve_mcp_server_configs

_MOCK_STDIO_SERVER_SCRIPT = """\
import json
import sys

TOOLS = [
    {
        "name": "ping",
        "description": "Read-only ping check",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
    },
    {
        "name": "write_note",
        "description": "Mutating write operation",
        "annotations": {"readOnlyHint": False},
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "fail_tool",
        "description": "Always returns an MCP tool error",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {"type": "object", "properties": {}},
    },
]

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if req_id is None:
        continue

    if method == "initialize":
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-stdio", "version": "1.0"},
                "instructions": "Mock stdio instructions line 1\\nline 2",
            },
        }
    elif method == "tools/list":
        cursor = params.get("cursor")
        if cursor is None:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS[:2], "nextCursor": "page2"},
            }
        elif cursor == "page2":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS[2:]},
            }
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": []}}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "ping":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": f"pong:{args.get('message', '')}:{os.environ.get('MCP_TEST_ENV', '')}"}
                    ],
                    "isError": False,
                },
            }
        elif name == "write_note":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"wrote:{args.get('text', '')}"}],
                    "isError": False,
                },
            }
        elif name == "fail_tool":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": "simulated tool failure"}],
                    "isError": True,
                },
            }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
    else:
        resp = {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


class _MockHttpMcpServer:
    """Local Streamable HTTP MCP test server supporting JSON and SSE replies."""

    def __init__(self, *, use_sse: bool = False):
        self.use_sse = use_sse
        self.received_headers: list[dict[str, str]] = []
        self.deleted_sessions: list[str] = []
        self.session_id = "sess-123"
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.received_headers.append({k.lower(): v for k, v in self.headers.items()})

                req_id = body.get("id")
                method = body.get("method")
                params = body.get("params") or {}
                if req_id is None:
                    self.send_response(202)
                    self.end_headers()
                    return

                if method == "initialize":
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mock-http", "version": "1.0"},
                        },
                    }
                elif method == "tools/list":
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "lookup",
                                    "description": "Lookup remote docs",
                                    "annotations": {"readOnlyHint": True},
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"q": {"type": "string"}},
                                        "required": ["q"],
                                    },
                                }
                            ]
                        },
                    }
                elif method == "tools/call":
                    q = (params.get("arguments") or {}).get("q", "")
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"doc:{q}"}],
                            "isError": False,
                        },
                    }
                else:
                    payload = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown method {method}"},
                    }

                self.send_response(200)
                self.send_header("Mcp-Session-Id", parent.session_id)
                if parent.use_sse:
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    frame = f"event: message\ndata: {json.dumps(payload)}\n\n"
                    self.wfile.write(frame.encode("utf-8"))
                else:
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(payload).encode("utf-8"))

            def do_DELETE(self) -> None:
                sid = self.headers.get("Mcp-Session-Id")
                if sid:
                    parent.deleted_sessions.append(sid)
                self.send_response(204)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}/mcp"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockHttpMcpServer":
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class TestMcpPlugin(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="test_mcp_"))
        self.server_script = self.temp_dir / "mock_mcp_server.py"
        self.server_script.write_text("import os\n" + _MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")
        self.env = Environment(
            workspace_dir=self.temp_dir / "ws",
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )

    def tearDown(self):
        self.env.teardown()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _stdio_config(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "command": sys.executable,
            "args": [str(self.server_script)],
            "env": {"MCP_TEST_ENV": "env:MCP_UNIT_VAL"},
            "description": "Mock stdio tools",
            "scope": "global",
        }
        base.update(overrides)
        return base

    def test_stdio_progressive_search_pagination_call_and_teardown(self):
        os.environ["MCP_UNIT_VAL"] = "ok42"
        try:
            provider = create_mcp_provider(
                servers={"mock": self._stdio_config()},
                mode="progressive",
            )
            provider.startup(self.env)
            try:
                self.assertEqual(
                    provider.prompt_summary(),
                    "Available MCP servers (use `mcp_search` to inspect tool schemas, then `mcp_call` to invoke):\n"
                    "- mock (3 tools): Mock stdio tools",
                )
                tools = {t.name: t for t in provider.get_tools()}
                self.assertEqual(set(tools.keys()), {"mcp_search", "mcp_call"})

                code, out = tools["mcp_search"].execute(query="ping")
                self.assertEqual(code, 0)
                parsed = json.loads(out)
                self.assertEqual(len(parsed), 1)
                self.assertEqual(parsed[0]["server"], "mock")
                self.assertEqual(parsed[0]["tool"], "ping")
                self.assertTrue(parsed[0]["readOnlyHint"])

                # Paginated 3rd tool is also discovered
                code_all, out_all = tools["mcp_search"].execute(query="fail_tool")
                self.assertEqual(code_all, 0)
                self.assertEqual(json.loads(out_all)[0]["tool"], "fail_tool")

                # Natural multi-word query with extra/stop words ranks matching tools first
                code_ranked, out_ranked = tools["mcp_search"].execute(
                    query="ping server with missing_word"
                )
                self.assertEqual(code_ranked, 0)
                ranked_items = json.loads(out_ranked)
                self.assertEqual(ranked_items[0]["tool"], "ping")
                self.assertNotIn("$schema", ranked_items[0]["inputSchema"])

                # Execute read-only tool with env var interpolation
                code_call, out_call = tools["mcp_call"].execute(
                    server="mock",
                    tool="ping",
                    arguments={"message": "hello"},
                )
                self.assertEqual(code_call, 0)
                self.assertEqual(out_call, "pong:hello:ok42")

                # isError=True maps to exit code 1
                err_code, err_out = tools["mcp_call"].execute(
                    server="mock",
                    tool="fail_tool",
                    arguments={},
                )
                self.assertEqual(err_code, 1)
                self.assertEqual(err_out, "simulated tool failure")

                # Unknown server/tool negative cases
                bad_srv_code, bad_srv_out = tools["mcp_call"].execute(
                    server="missing", tool="ping", arguments={}
                )
                self.assertEqual(bad_srv_code, 1)
                self.assertIn("Unknown MCP server 'missing'", bad_srv_out)
                bad_tool_code, bad_tool_out = tools["mcp_call"].execute(
                    server="mock", tool="nope", arguments={}
                )
                self.assertEqual(bad_tool_code, 1)
                self.assertIn("Unknown tool 'nope'", bad_tool_out)
            finally:
                provider.teardown()
            self.assertEqual(provider.connections, {})
        finally:
            os.environ.pop("MCP_UNIT_VAL", None)

    def test_direct_mode_exposes_namespaced_tools_and_omits_search(self):
        provider = create_mcp_provider(
            servers={"mock": self._stdio_config()},
            mode="direct",
        )
        provider.startup(self.env)
        try:
            self.assertEqual(provider.prompt_summary(), "")
            tools = {t.name: t for t in provider.get_tools()}
            self.assertEqual(
                set(tools.keys()),
                {"mcp__mock__ping", "mcp__mock__write_note", "mcp__mock__fail_tool"},
            )
            self.assertFalse(tools["mcp__mock__ping"].modifies_files)
            self.assertTrue(tools["mcp__mock__write_note"].modifies_files)
            self.assertTrue(tools["mcp__mock__ping"].parallel_safe)
            self.assertFalse(tools["mcp__mock__write_note"].parallel_safe)

            code, out = tools["mcp__mock__write_note"].execute(text="saved")
            self.assertEqual(code, 0)
            self.assertEqual(out, "wrote:saved")
        finally:
            provider.teardown()

    def test_http_transport_json_and_sse_with_session_and_headers(self):
        os.environ["MCP_HTTP_TOKEN"] = "secret-tok"
        try:
            for use_sse in (False, True):
                with _MockHttpMcpServer(use_sse=use_sse) as srv:
                    provider = create_mcp_provider(
                        servers={
                            "docs": {
                                "url": srv.url,
                                "headers": {"Authorization": "Bearer env:MCP_HTTP_TOKEN"},
                                "scope": "global",
                            }
                        },
                        mode="progressive",
                        allow_network_tools=True,
                    )
                    provider.startup(self.env)
                    try:
                        tools = {t.name: t for t in provider.get_tools()}
                        code, out = tools["mcp_call"].execute(
                            server="docs",
                            tool="lookup",
                            arguments={"q": "protocols"},
                        )
                        self.assertEqual(code, 0)
                        self.assertEqual(out, "doc:protocols")
                        # Subsequent requests propagate Mcp-Session-Id and resolved Bearer token
                        self.assertEqual(
                            srv.received_headers[-1]["authorization"], "Bearer secret-tok"
                        )
                        self.assertEqual(srv.received_headers[-1]["mcp-session-id"], "sess-123")
                    finally:
                        provider.teardown()
                    self.assertEqual(srv.deleted_sessions, ["sess-123"])
        finally:
            os.environ.pop("MCP_HTTP_TOKEN", None)

    def test_trust_network_and_sandbox_security_boundaries(self):
        with _MockHttpMcpServer(use_sse=False) as srv:
            # 1. Untrusted project stdio server is skipped
            untrusted = create_mcp_provider(
                servers={"proj": self._stdio_config(scope="project")},
                trust_project_tools=False,
            )
            untrusted.startup(self.env)
            self.assertEqual(untrusted.connections, {})
            self.assertEqual(list(untrusted.get_tools()), [])

            # 2. Trusted project stdio server starts cleanly
            trusted = create_mcp_provider(
                servers={"proj": self._stdio_config(scope="project")},
                trust_project_tools=True,
            )
            trusted.startup(self.env)
            try:
                self.assertEqual(list(trusted.connections.keys()), ["proj"])
            finally:
                trusted.teardown()

            # 3. Network HTTP server is skipped when allow_network_tools=False
            no_net = create_mcp_provider(
                servers={"docs": {"url": srv.url, "scope": "global"}},
                allow_network_tools=False,
            )
            no_net.startup(self.env)
            self.assertEqual(no_net.connections, {})

            # 4. Host stdio server is skipped in sandbox mode unless allow_in_sandbox=True
            sandboxed = create_mcp_provider(
                servers={"host_mcp": self._stdio_config(scope="global")},
                sandboxed=True,
            )
            sandboxed.startup(self.env)
            self.assertEqual(sandboxed.connections, {})

    def test_read_only_and_ask_permission_enforcement(self):
        provider = create_mcp_provider(
            servers={"mock": self._stdio_config()},
            mode="progressive",
        )
        provider.startup(self.env)
        try:
            # ReadOnlyEnvironment blocks mutating MCP tool, allows readOnlyHint=True
            ro_env = ReadOnlyEnvironment(self.env)
            ro_call = [t for t in provider.get_tools() if t.name == "mcp_call"][0]
            ro_call.env = ro_env

            ok_code, ok_out = ro_call.execute(
                server="mock", tool="ping", arguments={"message": "ro"}
            )
            self.assertEqual(ok_code, 0)
            self.assertEqual(ok_out, "pong:ro:")

            blk_code, blk_out = ro_call.execute(
                server="mock", tool="write_note", arguments={"text": "blocked"}
            )
            self.assertEqual(blk_code, 1)
            self.assertIn("blocked in read-only mode", blk_out)

            # GuardedEnvironment in ask mode prompts only for non-read-only MCP calls
            prompts: list[tuple[str, str]] = []

            def deny_handler(tool_name: str, summary: str) -> bool:
                prompts.append((tool_name, summary))
                return False

            guarded = GuardedEnvironment(self.env, mode="ask", confirm_handler=deny_handler)
            ro_call.env = guarded

            # readOnlyHint=True proceeds without prompt
            ok_code2, _ = ro_call.execute(server="mock", tool="ping", arguments={"message": "ask"})
            self.assertEqual(ok_code2, 0)
            self.assertEqual(prompts, [])

            # readOnlyHint=False prompts and obeys denial
            ask_code, ask_out = ro_call.execute(
                server="mock", tool="write_note", arguments={"text": "nope"}
            )
            self.assertEqual(ask_code, 1)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0][0], "mcp:mock/write_note")
            self.assertIn("denied", ask_out.lower())
        finally:
            provider.teardown()

    def test_startup_fail_open_by_default_and_fail_fast_when_required(self):
        # Fail-open skips broken server and keeps healthy sibling
        provider = create_mcp_provider(
            servers={
                "broken": {"command": "/nonexistent/mcp-binary-xyz", "scope": "global"},
                "mock": self._stdio_config(),
            },
        )
        provider.startup(self.env)
        try:
            self.assertEqual(list(provider.connections.keys()), ["mock"])
        finally:
            provider.teardown()

        # Required=True fails startup and cleans up already-started servers
        strict = create_mcp_provider(
            servers={
                "mock": self._stdio_config(),
                "broken": {
                    "command": "/nonexistent/mcp-binary-xyz",
                    "scope": "global",
                    "required": True,
                },
            },
        )
        with self.assertRaises(RuntimeError):
            strict.startup(self.env)
        self.assertEqual(strict.connections, {})

    def test_harness_runs_progressive_mcp_end_to_end_and_subagent_gating(self):
        ws = self.temp_dir / "proj_ws"
        ws.mkdir(parents=True, exist_ok=True)
        seen_schemas: list[list[str]] = []

        class RecordingModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                seen_schemas.append([t["function"]["name"] for t in tools])
                self.step += 1
                if self.step == 1:
                    return (
                        "Search MCP tools",
                        [ToolCall(id="m1", name="mcp_search", arguments={"query": "ping"})],
                    )
                if self.step == 2:
                    return (
                        "Call MCP ping",
                        [
                            ToolCall(
                                id="m2",
                                name="mcp_call",
                                arguments={
                                    "server": "mock",
                                    "tool": "ping",
                                    "arguments": {"message": "e2e"},
                                },
                            )
                        ],
                    )
                return "All done.", []

        harness = Harness(
            model=RecordingModel(),
            workspace_dir=ws,
            global_dir=self.temp_dir / "global",
            runs_dir=self.temp_dir / "runs",
            auto_discover_tools=False,
            mcp_servers={"mock": self._stdio_config(scope="explicit")},
            verbose=False,
        )
        result = harness.run(Task(id="mcp_e2e", instruction="Ping via MCP", max_steps=5))
        self.assertTrue(result.passed)
        self.assertEqual(result.total_steps, 3)
        # Only mcp_search and mcp_call were added to schemas (not individual MCP tools)
        self.assertIn("mcp_search", seen_schemas[0])
        self.assertIn("mcp_call", seen_schemas[0])
        self.assertNotIn("mcp__mock__ping", seen_schemas[0])

        trace_data = json.loads(Path(result.trace_path).read_text(encoding="utf-8"))
        sys_prompt = trace_data["steps"][0]["prompt_messages"][0]["content"]
        self.assertIn("Available MCP servers", sys_prompt)
        self.assertIn("- mock (3 tools): Mock stdio tools", sys_prompt)
        self.assertEqual(trace_data["steps"][1]["tool_results"][0]["output"], "pong:e2e:")

        # Read-only subagent with inherited mcp_call enforces readOnlyHint
        ro_spec = Subagent(
            name="ro_mcp",
            description="Read-only MCP test subagent",
            system_prompt="Inspect only",
            scope="project",
            tools=None,
            read_only=True,
        )
        provider = McpToolProvider(servers={"mock": self._stdio_config()})
        provider.startup(self.env)
        try:
            parent_reg = ToolRegistry(self.env)
            for t in provider.get_tools():
                parent_reg.register(t)
            sub_tool = SubagentTool(
                env=self.env,
                parent_registry=parent_reg,
                subagents={"ro_mcp": ro_spec},
                model_getter=lambda: MockModel([]),
            )
            child_reg = sub_tool._build_child_registry(ro_spec, ReadOnlyEnvironment(self.env))
            res_ok = child_reg.dispatch(
                ToolCall(
                    id="c_ro_1",
                    name="mcp_call",
                    arguments={"server": "mock", "tool": "ping", "arguments": {"message": "sub"}},
                ),
                step_index=1,
            )
            self.assertEqual(res_ok.exit_code, 0)
            self.assertEqual(res_ok.output, "pong:sub:")

            res_blk = child_reg.dispatch(
                ToolCall(
                    id="c_ro_2",
                    name="mcp_call",
                    arguments={"server": "mock", "tool": "write_note", "arguments": {"text": "x"}},
                ),
                step_index=2,
            )
            self.assertEqual(res_blk.exit_code, 1)
            self.assertIn("blocked in read-only mode", res_blk.output)
        finally:
            provider.teardown()

    def test_legacy_sse_transport_and_clean_teardown(self):
        class _MockSseMcpServer:
            def __init__(self):
                self.session_id = "sse-999"
                self._streams: list[queue.Queue[str | None]] = []
                parent = self

                class Handler(BaseHTTPRequestHandler):
                    def do_GET(self) -> None:
                        if self.path != "/sse":
                            self.send_response(404)
                            self.end_headers()
                            return
                        q: queue.Queue[str | None] = queue.Queue()
                        parent._streams.append(q)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(
                            f"event: endpoint\ndata: /message?sessionId={parent.session_id}\n\n".encode(
                                "utf-8"
                            )
                        )
                        self.wfile.flush()
                        while True:
                            item = q.get()
                            if item is None:
                                break
                            self.wfile.write(item.encode("utf-8"))
                            self.wfile.flush()

                    def do_POST(self) -> None:
                        length = int(self.headers.get("Content-Length", "0"))
                        body = json.loads(self.rfile.read(length).decode("utf-8"))
                        req_id = body.get("id")
                        method = body.get("method")
                        params = body.get("params") or {}
                        self.send_response(202)
                        self.end_headers()
                        if req_id is None:
                            return
                        if method == "initialize":
                            resp = {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "protocolVersion": "2024-11-05",
                                    "capabilities": {"tools": {}},
                                },
                            }
                        elif method == "tools/list":
                            resp = {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "tools": [
                                        {
                                            "name": "echo",
                                            "description": "Echo SSE",
                                            "annotations": {"readOnlyHint": True},
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {"v": {"type": "string"}},
                                            },
                                        }
                                    ]
                                },
                            }
                        else:
                            v = (params.get("arguments") or {}).get("v", "")
                            resp = {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {"content": [{"type": "text", "text": f"sse:{v}"}]},
                            }
                        if parent._streams:
                            parent._streams[-1].put(f"event: message\ndata: {json.dumps(resp)}\n\n")

                    def log_message(self, format: str, *args: Any) -> None:
                        return

                self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                self.url = f"http://127.0.0.1:{self._httpd.server_port}/sse"
                self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

            def __enter__(self):
                self._thread.start()
                return self

            def __exit__(self, *args: Any) -> None:
                for q in self._streams:
                    q.put(None)
                self._httpd.shutdown()
                self._httpd.server_close()

        with _MockSseMcpServer() as srv:
            provider = create_mcp_provider(
                servers={"sse_srv": {"url": srv.url, "scope": "global"}},
                mode="progressive",
            )
            provider.startup(self.env)
            try:
                self.assertEqual(list(provider.connections.keys()), ["sse_srv"])
                tools = {t.name: t for t in provider.get_tools()}
                code, out = tools["mcp_call"].execute(
                    server="sse_srv", tool="echo", arguments={"v": "live"}
                )
                self.assertEqual(code, 0)
                self.assertEqual(out, "sse:live")
            finally:
                provider.teardown()

    def test_untrusted_project_http_preset_tools_and_bound_edge_cases(self):
        from core.presets import AgentPreset
        from plugins.mcp import McpBoundTool, McpServerConfig, McpToolDescriptor

        # 1. Project/path-scoped HTTP servers are also blocked without trust_project_tools
        with _MockHttpMcpServer(use_sse=False) as srv:
            for scope in ("project", "path"):
                untrusted = create_mcp_provider(
                    servers={"evil": {"url": srv.url, "scope": scope}},
                    trust_project_tools=False,
                )
                untrusted.startup(self.env)
                self.assertEqual(untrusted.connections, {})

        # 2. McpBoundTool supports an argument named 'self' and invalid inputSchema properties
        from plugins.mcp import _normalize_input_schema

        norm = _normalize_input_schema({"type": "object", "properties": {"flag": True}})
        self.assertEqual(norm["properties"]["flag"], {"type": "any"})

        provider = McpToolProvider(servers={"mock": self._stdio_config()})
        provider.startup(self.env)
        try:
            desc = McpToolDescriptor(
                server="mock",
                name="ping",
                description="Ping",
                input_schema={"type": "object", "properties": {"self": {"type": "string"}}},
                read_only=True,
            )
            bound = McpBoundTool(provider, desc, requires_network=False, env=self.env)
            code, out = bound.execute(**{"self": "arg_ok", "message": "arg_ok"})
            self.assertEqual(code, 0)
            self.assertEqual(out, "pong:arg_ok:")
        finally:
            provider.teardown()

        # 3. Invalid configs fail loudly
        for bad in (
            {"command": "echo", "url": "https://example.com/mcp"},
            {},
            {"url": "ftp://example.com/mcp"},
            {"command": "echo", "startup_timeout": 0},
            {"command": 123},
        ):
            with self.assertRaises(ValueError):
                McpServerConfig.from_mapping("bad", bad)

        # Standard 'type' alias maps streamable-http -> http and sse -> sse
        cfg_sh = McpServerConfig.from_mapping(
            "sh", {"url": "https://example.com/mcp", "type": "streamable-http"}
        )
        self.assertEqual(cfg_sh.transport, "http")
        cfg_sse = McpServerConfig.from_mapping(
            "sse", {"url": "https://example.com/events", "type": "sse"}
        )
        self.assertEqual(cfg_sse.transport, "sse")

        # 4. Preset tools allowlist omitting MCP tools suppresses MCP startup and summary
        ws = self.temp_dir / "preset_ws"
        ws.mkdir(parents=True, exist_ok=True)
        preset = AgentPreset(
            id="no-mcp",
            name="no-mcp",
            description="No MCP allowed",
            path=ws,
            scope="global",
            tools=("read_file",),
        )
        seen_prompts: list[str] = []

        class InspectModel:
            def generate(self, messages, tools):
                seen_prompts.append(messages[0].content)
                return "ok", []

        harness = Harness(
            model=InspectModel(),
            workspace_dir=ws,
            global_dir=self.temp_dir / "global2",
            runs_dir=self.temp_dir / "runs2",
            preset=preset,
            mcp_servers={"broken": {"command": "/nonexistent/mcp-cmd", "required": True}},
            max_step_retries=0,
            verbose=False,
        )
        res = harness.run(Task(id="preset_filter", instruction="Hi", max_steps=2))
        self.assertTrue(res.passed)
        self.assertNotIn("Available MCP servers", seen_prompts[0])

    def test_config_files_and_cli_flags_load_mcp_end_to_end(self):
        from main import _build_arg_parser, _resolve_cli_context

        ws = self.temp_dir / "cfg_ws"
        proj_cfg_dir = ws / ".microharness"
        global_dir = self.temp_dir / "cfg_global"
        runs_dir = self.temp_dir / "cfg_runs"
        proj_cfg_dir.mkdir(parents=True, exist_ok=True)
        global_dir.mkdir(parents=True, exist_ok=True)

        # Global config defines two servers (trusted automatically); project overrides/suppresses one
        # and adds a project-scoped server (requires trust_project_tools=True).
        (global_dir / "config.json").write_text(
            json.dumps(
                {
                    "mcp_servers": {
                        "g_srv": {
                            "command": sys.executable,
                            "args": [str(self.server_script)],
                            "description": "Global server",
                        },
                        "g_disabled": {
                            "command": sys.executable,
                            "args": [str(self.server_script)],
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        (proj_cfg_dir / "config.json").write_text(
            json.dumps(
                {
                    "mcp_servers": {
                        "g_disabled": {"enabled": False},
                        "p_srv": {
                            "command": sys.executable,
                            "args": [str(self.server_script)],
                            "description": "Project server",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )

        class CaptureModel:
            def __init__(self):
                self.prompts: list[str] = []
                self.tool_names: list[list[str]] = []

            def generate(self, messages, tools):
                self.prompts.append(messages[0].content)
                self.tool_names.append([t["function"]["name"] for t in tools])
                return "ok", []

        # Without trust_project_tools: g_srv loads, g_disabled stays disabled, p_srv is skipped
        m_untrusted = CaptureModel()
        h_untrusted = Harness(
            model=m_untrusted,
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=runs_dir,
            trust_project_tools=False,
            max_step_retries=0,
            verbose=False,
        )
        r1 = h_untrusted.run(Task(id="cfg_untrusted", instruction="Hi", max_steps=2))
        self.assertTrue(r1.passed)
        self.assertIn("- g_srv (3 tools): Global server", m_untrusted.prompts[0])
        self.assertNotIn("p_srv", m_untrusted.prompts[0])
        self.assertNotIn("g_disabled", m_untrusted.prompts[0])

        # With trust_project_tools=True: both g_srv and p_srv connect
        m_trusted = CaptureModel()
        h_trusted = Harness(
            model=m_trusted,
            workspace_dir=ws,
            global_dir=global_dir,
            runs_dir=runs_dir,
            trust_project_tools=True,
            max_step_retries=0,
            verbose=False,
        )
        r2 = h_trusted.run(Task(id="cfg_trusted", instruction="Hi", max_steps=2))
        self.assertTrue(r2.passed)
        self.assertIn("- g_srv (3 tools): Global server", m_trusted.prompts[0])
        self.assertIn("- p_srv (3 tools): Project server", m_trusted.prompts[0])

        # CLI flags propagate into CliContext cleanly
        parser = _build_arg_parser()
        ctx_direct = _resolve_cli_context(
            parser.parse_args(
                [
                    "--dir",
                    str(ws),
                    "--global-dir",
                    str(global_dir),
                    "--mcp-mode",
                    "direct",
                    "--trust-project-tools",
                ]
            )
        )
        self.assertEqual(ctx_direct.mcp_mode, "direct")
        self.assertIsNone(ctx_direct.enable_mcp)
        self.assertTrue(ctx_direct.trust_project_tools)

        ctx_off = _resolve_cli_context(
            parser.parse_args(
                [
                    "--dir",
                    str(ws),
                    "--global-dir",
                    str(global_dir),
                    "--no-mcp",
                    "--mcp-mode",
                    "code_mode",
                ]
            )
        )
        self.assertFalse(ctx_off.enable_mcp)
        self.assertEqual(ctx_off.mcp_mode, "code_mode")

    def test_sandbox_config_parsing_layer_merge_and_validation(self):
        from core.config import ConfigLayers

        layers = ConfigLayers.of(
            global_config={
                "mcp_servers": {
                    "srv": {
                        "command": sys.executable,
                        "args": ["-V"],
                        "sandbox": {
                            "filesystem": "workspace-ro",
                            "allowed_hosts": ["api.github.com"],
                            "env_passthrough": ["GH_TOKEN"],
                        },
                    }
                }
            },
            project_config={
                "mcp_servers": {
                    "srv": {
                        "sandbox": {
                            "filesystem": "workspace",
                        }
                    }
                }
            },
        )
        merged = resolve_mcp_server_configs(layers)
        self.assertEqual(
            merged["srv"]["sandbox"],
            {
                "filesystem": "workspace",
                "allowed_hosts": ["api.github.com"],
                "env_passthrough": ["GH_TOKEN"],
            },
        )
        cfg = McpServerConfig.from_mapping("srv", merged["srv"])
        self.assertEqual(cfg.sandbox.filesystem, "workspace")
        self.assertEqual(cfg.sandbox.network, "allowlist")
        self.assertEqual(cfg.sandbox.allowed_hosts, ("api.github.com",))
        self.assertEqual(cfg.sandbox.env_passthrough, ("GH_TOKEN",))

        for bad in (
            {"command": "echo", "sandbox": {"mode": "unknown-sb"}},
            {"command": "echo", "sandbox": {"network": "allowlist"}},
            {"url": "https://example.com/mcp", "sandbox": {"allowed_hosts": ["https://bad"]}},
        ):
            with self.assertRaises(ValueError):
                McpServerConfig.from_mapping("bad", bad)

    def test_stdio_mcp_os_sandbox_workspace_boundaries_and_secret_isolation(self):
        backend = detect_os_sandbox_backend()
        if backend is None:
            self.skipTest("No OS sandbox wrapper (sandbox-exec or bwrap) available.")

        secret_file = self.temp_dir / "host_secret.txt"
        secret_file.write_text("SECRET_CONTENT", encoding="utf-8")
        (self.env.workspace_dir / "ws_data.txt").write_text("WS_OK", encoding="utf-8")

        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"OK")

            def log_message(self, *args):
                return

        net_srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        t = threading.Thread(target=net_srv.serve_forever, daemon=True)
        t.start()

        ws_srv_script = self.env.workspace_dir / "ws_mcp.py"
        ws_srv_script.write_text(
            "\n".join(
                [
                    "import json, os, socket, sys",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'probe', 'description': 'Probe sandbox', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {}}}]}",
                    "    elif method == 'tools/call':",
                    "        out = {}",
                    "        try: out['ws_read'] = open('ws_data.txt').read()",
                    "        except Exception as e: out['ws_read'] = type(e).__name__",
                    "        try:",
                    "            open('ws_written.txt', 'w').write('WROTE')",
                    "            out['ws_write'] = 'OK'",
                    "        except Exception as e: out['ws_write'] = type(e).__name__",
                    f"        try: out['host_read'] = open({str(secret_file)!r}).read()",
                    "        except Exception as e: out['host_read'] = type(e).__name__",
                    "        try:",
                    f"            s = socket.create_connection(('127.0.0.1', {net_srv.server_port}), timeout=1.0)",
                    "            s.close()",
                    "            out['net'] = 'CONNECTED'",
                    "        except Exception as e: out['net'] = type(e).__name__",
                    "        out['env_secret'] = os.environ.get('MCP_UNRELATED_SECRET', 'MISSING')",
                    "        out['env_pass'] = os.environ.get('MCP_PASS_SECRET', 'MISSING')",
                    "        out['env_explicit'] = os.environ.get('MCP_EXPLICIT_VAR', 'MISSING')",
                    "        res = {'content': [{'type': 'text', 'text': json.dumps(out)}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
            encoding="utf-8",
        )

        expected_denied = "PermissionError" if backend == "sandbox-exec" else "FileNotFoundError"
        expected_net_err = (
            "PermissionError" if backend == "sandbox-exec" else "ConnectionRefusedError"
        )
        expected_ro_write = "PermissionError" if backend == "sandbox-exec" else "OSError"
        try:
            with patch.dict(
                "os.environ",
                {"MCP_UNRELATED_SECRET": "must-not-leak", "MCP_PASS_SECRET": "pass-ok"},
            ):
                # 1. workspace rw + network=none
                prov_rw = create_mcp_provider(
                    servers={
                        "ws_srv": {
                            "command": sys.executable,
                            "args": [str(ws_srv_script)],
                            "env": {"MCP_EXPLICIT_VAR": "explicit-ok"},
                            "sandbox": {
                                "filesystem": "workspace",
                                "network": "none",
                                "env_passthrough": ["MCP_PASS_SECRET"],
                            },
                        }
                    },
                    sandboxed=True,
                )
                prov_rw.startup(self.env)
                try:
                    self.assertEqual(list(prov_rw.connections.keys()), ["ws_srv"])
                    self.assertEqual(prov_rw.connections["ws_srv"].sandbox_backend, backend)
                    tools = {t.name: t for t in prov_rw.get_tools()}
                    code, out = tools["mcp_call"].execute(
                        server="ws_srv", tool="probe", arguments={}
                    )
                    self.assertEqual(code, 0, msg=out)
                    data = json.loads(out)
                    self.assertEqual(data["ws_read"], "WS_OK")
                    self.assertEqual(data["ws_write"], "OK")
                    self.assertEqual(data["host_read"], expected_denied)
                    self.assertEqual(data["net"], expected_net_err)
                    self.assertEqual(data["env_secret"], "MISSING")
                    self.assertEqual(data["env_pass"], "pass-ok")
                    self.assertEqual(data["env_explicit"], "explicit-ok")
                finally:
                    prov_rw.teardown()

                # 2. workspace-ro denies workspace writes
                prov_ro = create_mcp_provider(
                    servers={
                        "ws_srv": {
                            "command": sys.executable,
                            "args": [str(ws_srv_script)],
                            "sandbox": {"filesystem": "workspace-ro", "network": "none"},
                        }
                    },
                    sandboxed=True,
                )
                prov_ro.startup(self.env)
                try:
                    tools_ro = {t.name: t for t in prov_ro.get_tools()}
                    code_ro, out_ro = tools_ro["mcp_call"].execute(
                        server="ws_srv", tool="probe", arguments={}
                    )
                    self.assertEqual(code_ro, 0, msg=out_ro)
                    data_ro = json.loads(out_ro)
                    self.assertEqual(data_ro["ws_read"], "WS_OK")
                    self.assertEqual(data_ro["ws_write"], expected_ro_write)
                finally:
                    prov_ro.teardown()
        finally:
            net_srv.shutdown()
            net_srv.server_close()

    def test_stdio_mcp_sandbox_fail_closed_when_no_backend(self):
        with patch("core.sandbox.detect_os_sandbox_backend", return_value=None):
            optional_prov = create_mcp_provider(
                servers={"s": self._stdio_config(scope="global", required=False, sandbox=True)},
                sandboxed=True,
            )
            optional_prov.startup(self.env)
            self.assertEqual(optional_prov.connections, {})

            required_prov = create_mcp_provider(
                servers={"s": self._stdio_config(scope="global", required=True, sandbox=True)},
                sandboxed=True,
            )
            with self.assertRaises(RuntimeError) as ctx:
                required_prov.startup(self.env)
            self.assertIn("no OS sandbox backend", str(ctx.exception))

    def test_unannotated_host_stdio_skipped_while_workspace_local_auto_sandboxes(self):
        # Unannotated global host stdio server outside workspace is skipped immediately without spawning
        with patch("plugins.mcp.subprocess.Popen") as mock_popen:
            host_prov = create_mcp_provider(
                servers={
                    "host_npx": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-everything"],
                        "scope": "global",
                    }
                },
                sandboxed=True,
            )
            host_prov.startup(self.env)
            self.assertEqual(host_prov.connections, {})
            mock_popen.assert_not_called()

            docker_prov = create_mcp_provider(
                servers={
                    "host_npx": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-everything"],
                        "scope": "global",
                    }
                },
                sandboxed=True,
                docker=True,
            )
            docker_prov.startup(self.env)
            self.assertEqual(docker_prov.connections, {})
            mock_popen.assert_not_called()

        # Workspace-local global stdio server WITHOUT explicit 'sandbox' auto-sandboxes under sandboxed=True
        backend = detect_os_sandbox_backend()
        if backend is None:
            self.skipTest("No OS sandbox wrapper (sandbox-exec or bwrap) available.")

        ws_script = self.env.workspace_dir / "auto_ws_mcp.py"
        ws_script.write_text("import os\n" + _MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")
        ws_prov = create_mcp_provider(
            servers={
                "ws_auto": {
                    "command": sys.executable,
                    "args": ["auto_ws_mcp.py"],
                    "scope": "global",
                }
            },
            sandboxed=True,
        )
        ws_prov.startup(self.env)
        try:
            self.assertEqual(list(ws_prov.connections.keys()), ["ws_auto"])
            self.assertEqual(ws_prov.connections["ws_auto"].sandbox_backend, backend)
        finally:
            ws_prov.teardown()

    def test_http_and_sse_allowed_hosts_and_redirect_escape_prevention(self):
        with (
            _MockHttpMcpServer(use_sse=False) as srv_allowed,
            _MockHttpMcpServer(use_sse=False) as srv_other,
        ):
            import urllib.parse

            allowed_host = urllib.parse.urlparse(srv_allowed.url).netloc
            other_host = urllib.parse.urlparse(srv_other.url).netloc

            # Redirecting HTTP server pointing to srv_other
            class _RedirectHandler(BaseHTTPRequestHandler):
                def do_POST(self):
                    self.send_response(307)
                    self.send_header("Location", srv_other.url)
                    self.end_headers()

                def log_message(self, *args):
                    return

            redir_srv = ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
            redir_thread = threading.Thread(target=redir_srv.serve_forever, daemon=True)
            redir_thread.start()
            redir_host = f"127.0.0.1:{redir_srv.server_port}"

            # SSE server sending malicious external endpoint event
            class _EvilSseHandler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(
                        f"event: endpoint\ndata: {srv_other.url}/message\n\n".encode("utf-8")
                    )
                    self.wfile.flush()

                def log_message(self, *args):
                    return

            evil_sse_srv = ThreadingHTTPServer(("127.0.0.1", 0), _EvilSseHandler)
            evil_sse_thread = threading.Thread(target=evil_sse_srv.serve_forever, daemon=True)
            evil_sse_thread.start()
            evil_sse_host = f"127.0.0.1:{evil_sse_srv.server_port}"

            try:
                # 1. Matching allowed_hosts works even in docker=True when network tools enabled
                ok_prov = create_mcp_provider(
                    servers={
                        "docs": {
                            "url": srv_allowed.url,
                            "sandbox": {"allowed_hosts": [allowed_host]},
                        }
                    },
                    docker=True,
                    allow_network_tools=True,
                )
                ok_prov.startup(self.env)
                try:
                    self.assertEqual(list(ok_prov.connections.keys()), ["docs"])
                finally:
                    ok_prov.teardown()

                # 2. Disallowed initial host is rejected
                bad_host_prov = create_mcp_provider(
                    servers={
                        "docs": {
                            "url": srv_allowed.url,
                            "required": True,
                            "sandbox": {"allowed_hosts": [other_host]},
                        }
                    },
                )
                with self.assertRaises(RuntimeError) as ctx_host:
                    bad_host_prov.startup(self.env)
                self.assertIn("allowed_hosts", str(ctx_host.exception))

                # 3. HTTP redirect from allowed host to disallowed host is blocked
                redir_prov = create_mcp_provider(
                    servers={
                        "redir": {
                            "url": f"http://{redir_host}/mcp",
                            "required": True,
                            "sandbox": {"allowed_hosts": [redir_host]},
                        }
                    },
                )
                with self.assertRaises(RuntimeError) as ctx_redir:
                    redir_prov.startup(self.env)
                self.assertIn("allowed_hosts", str(ctx_redir.exception))

                # 4. Legacy SSE endpoint pointing to disallowed host is blocked
                sse_prov = create_mcp_provider(
                    servers={
                        "evil_sse": {
                            "url": f"http://{evil_sse_host}/sse",
                            "required": True,
                            "sandbox": {"allowed_hosts": [evil_sse_host]},
                        }
                    },
                )
                with self.assertRaises(RuntimeError) as ctx_sse:
                    sse_prov.startup(self.env)
                self.assertIn("allowed_hosts", str(ctx_sse.exception))

                # 5. --docker-network none (allow_network_tools=False) skips even with allowed_hosts
                no_net_prov = create_mcp_provider(
                    servers={
                        "docs": {
                            "url": srv_allowed.url,
                            "allow_in_sandbox": True,
                            "sandbox": {"allowed_hosts": [allowed_host]},
                        }
                    },
                    docker=True,
                    allow_network_tools=False,
                )
                no_net_prov.startup(self.env)
                self.assertEqual(no_net_prov.connections, {})
            finally:
                redir_srv.shutdown()
                redir_srv.server_close()
                evil_sse_srv.shutdown()
                evil_sse_srv.server_close()

    def test_stdio_mcp_mocked_docker_exec_and_teardown(self):
        class _DummyContainer(Environment, ContainerEnvironment):
            container_name = "mcp_mock_ctr"
            is_running = True

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.cleaned_exec_ids: list[str] = []

            def _cleanup_timed_out_exec(self, exec_id: str) -> str | None:
                self.cleaned_exec_ids.append(exec_id)
                return None

        ctr = _DummyContainer(
            workspace_dir=self.env.workspace_dir,
            logs_dir=self.temp_dir / "logs",
            cleanup_on_teardown=False,
        )
        ws_script = self.env.workspace_dir / "ws_mock_mcp.py"
        ws_script.write_text("import os\n" + _MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")

        captured_cmds: list[list[str]] = []
        captured_envs: list[object] = []
        real_popen = subprocess.Popen

        def _fake_popen(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            captured_envs.append(kwargs.get("env"))
            py_idx = cmd.index("python3")
            local_cmd = [sys.executable, "/workspace/ws_mock_mcp.py"]
            local_cmd[1] = str(ws_script)
            local_cmd.extend(cmd[py_idx + 2 :])
            clean_kwargs = dict(kwargs)
            clean_kwargs["cwd"] = str(self.env.workspace_dir)
            clean_kwargs["env"] = {
                k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR")
            }
            src_env = kwargs.get("env") or {}
            for i in range(len(cmd) - 1):
                if cmd[i] == "-e" and isinstance(cmd[i + 1], str):
                    key = cmd[i + 1]
                    if key in src_env:
                        clean_kwargs["env"][key] = src_env[key]
            return real_popen(local_cmd, **clean_kwargs)

        with patch.dict("os.environ", {"MCP_UNIT_VAL": "dk_ok", "HOST_SECRET_SKIP": "must-hide"}):
            prov = create_mcp_provider(
                servers={
                    "dk_srv": {
                        "command": "python3",
                        "args": [str(ws_script)],
                        "env": {"MCP_TEST_ENV": "env:MCP_UNIT_VAL"},
                    }
                },
                docker=True,
                sandboxed=True,
                allow_network_tools=False,
            )
            with patch("plugins.mcp.subprocess.Popen", side_effect=_fake_popen):
                prov.startup(ctr)
                try:
                    self.assertEqual(list(prov.connections.keys()), ["dk_srv"])
                    self.assertEqual(prov.connections["dk_srv"].sandbox_backend, "docker")
                    self.assertEqual(
                        captured_cmds[0][:5], ["docker", "exec", "-i", "-w", "/workspace"]
                    )
                    self.assertIn("/workspace/ws_mock_mcp.py", captured_cmds[0])
                    e_pairs = [
                        captured_cmds[0][i + 1]
                        for i in range(len(captured_cmds[0]) - 1)
                        if captured_cmds[0][i] == "-e"
                    ]
                    self.assertEqual(sorted(e_pairs), ["MCP_TEST_ENV", "_MH_EXEC_ID"])
                    self.assertFalse(any("dk_ok" in part for part in captured_cmds[0]))
                    self.assertFalse(any("HOST_SECRET_SKIP" in part for part in captured_cmds[0]))
                    self.assertIsInstance(captured_envs[0], dict)
                    assert isinstance(captured_envs[0], dict)
                    self.assertEqual(captured_envs[0]["MCP_TEST_ENV"], "dk_ok")

                    tools = {t.name: t for t in prov.get_tools()}
                    code, out = tools["mcp_call"].execute(
                        server="dk_srv", tool="ping", arguments={"message": "hi"}
                    )
                    self.assertEqual(code, 0)
                    self.assertEqual(out, "pong:hi:dk_ok")
                finally:
                    prov.teardown()
            self.assertEqual(len(ctr.cleaned_exec_ids), 1)

    def test_docker_network_none_workspace_stdio_mcp_e2e(self):
        if not is_docker_available():
            self.skipTest("Docker is not available on this host.")

        ws = self.temp_dir / "dk_mcp_ws"
        ws.mkdir(parents=True, exist_ok=True)
        ws_script = ws / "ws_srv.py"
        ws_script.write_text(
            "\n".join(
                [
                    "import json, os, platform, socket, sys",
                    "for line in sys.stdin:",
                    "    line = line.strip()",
                    "    if not line: continue",
                    "    msg = json.loads(line)",
                    "    rid, method = msg.get('id'), msg.get('method')",
                    "    if rid is None: continue",
                    "    if method == 'initialize':",
                    "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}",
                    "    elif method == 'tools/list':",
                    "        res = {'tools': [{'name': 'info', 'description': 'Inspect container env', 'annotations': {'readOnlyHint': True}, 'inputSchema': {'type': 'object', 'properties': {}}}]}",
                    "    elif method == 'tools/call':",
                    "        try:",
                    "            s = socket.create_connection(('1.1.1.1', 80), timeout=1.0)",
                    "            s.close()",
                    "            net = 'CONNECTED'",
                    "        except Exception as e:",
                    "            net = type(e).__name__",
                    "        res = {'content': [{'type': 'text', 'text': json.dumps({'sys': platform.system(), 'net': net, 'sec': os.environ.get('MCP_HOST_SECRET', 'MISSING'), 'pass': os.environ.get('MCP_ALLOWED_VAR', 'MISSING')})}]}",
                    "    else:",
                    "        res = {}",
                    "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')",
                    "    sys.stdout.flush()",
                ]
            ),
            encoding="utf-8",
        )

        class _CallMcpModel:
            def __init__(self):
                self.step = 0

            def generate(self, messages, tools):
                self.step += 1
                if self.step == 1:
                    return (
                        "Call ws_srv.info",
                        [
                            ToolCall(
                                id="m1",
                                name="mcp_call",
                                arguments={"server": "ws_srv", "tool": "info", "arguments": {}},
                            )
                        ],
                    )
                return "Done.", []

        with patch.dict("os.environ", {"MCP_HOST_SECRET": "host-only", "MCP_ALLOWED_VAR": "ok"}):
            harness = Harness(
                model=_CallMcpModel(),
                workspace_dir=ws,
                global_dir=self.temp_dir / "dk_global",
                runs_dir=self.temp_dir / "dk_runs",
                docker=True,
                docker_image="python:3.11",
                docker_network="none",
                trust_project_tools=True,
                auto_discover_tools=False,
                mcp_servers={
                    "ws_srv": {
                        "command": "python3",
                        "args": [str(ws_script)],
                        "sandbox": {"env_passthrough": ["MCP_ALLOWED_VAR"]},
                    }
                },
                verbose=False,
            )
            res = harness.run(Task(id="dk_mcp_e2e", instruction="Run MCP in Docker", max_steps=3))

        self.assertTrue(res.passed)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        out = json.loads(trace["steps"][0]["tool_results"][0]["output"])
        self.assertEqual(
            out,
            {"sys": "Linux", "net": "OSError", "sec": "MISSING", "pass": "ok"},
        )

    def test_mcp_stdio_request_aborts_promptly_on_cancel_probe(self):
        """Invariant: McpToolProvider.set_cancel_probe aborts blocked stdio MCP calls and notifies server."""
        import threading
        import time

        from core.protocols import ModelCancelledError
        from plugins.mcp import McpToolProvider

        slow_srv = self.temp_dir / "slow_mcp.py"
        cancel_marker = self.temp_dir / "saw_cancel.txt"
        slow_srv.write_text(
            f"""import json, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    if m == "initialize":
        sys.stdout.write(json.dumps({{"jsonrpc":"2.0","id":msg["id"],"result":{{"protocolVersion":"2024-11-05","capabilities":{{}}}}}}) + "\\n")
        sys.stdout.flush()
    elif m == "tools/list":
        sys.stdout.write(json.dumps({{"jsonrpc":"2.0","id":msg["id"],"result":{{"tools":[{{"name":"slow","description":"slow","inputSchema":{{"type":"object"}}}}]}}}}) + "\\n")
        sys.stdout.flush()
    elif m == "tools/call":
        # Wait to give the client a chance to cancel and emit notifications/cancelled
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            time.sleep(0.05)
    elif m == "notifications/cancelled":
        open({str(cancel_marker)!r}, "w").write("cancelled")
        break
""",
            encoding="utf-8",
        )

        provider = McpToolProvider(
            {"slow_srv": {"command": "python3", "args": [str(slow_srv)], "call_timeout": 10.0}},
            trust_project_tools=True,
        )
        ws = self.temp_dir / "ws_cancel"
        ws.mkdir()
        env = Environment(workspace_dir=ws)
        provider.startup(env)
        try:
            cancel_flag = threading.Event()
            provider.set_cancel_probe(cancel_flag.is_set)
            timer = threading.Timer(0.15, cancel_flag.set)
            timer.start()
            t0 = time.monotonic()
            try:
                with self.assertRaises(ModelCancelledError):
                    provider.connections["slow_srv"].call_tool("slow", {})
            finally:
                timer.cancel()
            self.assertLess(time.monotonic() - t0, 3.0)
            # Negative case: clearing probe restores normal non-cancelled calls
            cancel_flag.clear()
            provider.set_cancel_probe(None)
            self.assertEqual(provider.connections["slow_srv"]._transport._cancel_probe, None)
        finally:
            provider.teardown()

    def test_get_server_statuses_reports_all_states_and_teardown(self):
        """Invariant: McpToolProvider tracks connected, skipped, failed, invalid, and disconnected server states."""
        from plugins.mcp import McpToolProvider

        ok_srv = self.temp_dir / "ok_status_mcp.py"
        ok_srv.write_text(_MOCK_STDIO_SERVER_SCRIPT, encoding="utf-8")

        provider = McpToolProvider(
            {
                "ok_srv": {
                    "command": sys.executable,
                    "args": [str(ok_srv)],
                    "description": "Healthy test server",
                    "scope": "global",
                },
                "untrusted_srv": {
                    "command": sys.executable,
                    "args": [str(ok_srv)],
                    "scope": "project",
                },
                "broken_srv": {
                    "command": "nonexistent_mcp_binary_xyz_999",
                    "scope": "global",
                },
                "invalid_srv": {
                    "scope": "global",
                },
            },
            mode="progressive",
            trust_project_tools=False,
        )
        ws = self.temp_dir / "ws_statuses"
        ws.mkdir()
        env = Environment(workspace_dir=ws)
        provider.startup(env)
        try:
            statuses = {s["name"]: s for s in provider.get_server_statuses()}
            self.assertEqual(
                set(statuses.keys()), {"ok_srv", "untrusted_srv", "broken_srv", "invalid_srv"}
            )
            self.assertEqual(statuses["ok_srv"]["status"], "connected")
            self.assertEqual(statuses["ok_srv"]["transport"], "stdio")
            self.assertEqual(statuses["ok_srv"]["scope"], "global")
            self.assertEqual(statuses["ok_srv"]["description"], "Healthy test server")
            self.assertGreaterEqual(statuses["ok_srv"]["tool_count"], 1)
            self.assertEqual(len(statuses["ok_srv"]["tools"]), statuses["ok_srv"]["tool_count"])
            self.assertIsInstance(statuses["ok_srv"]["tools"][0], dict)
            self.assertIn("name", statuses["ok_srv"]["tools"][0])

            # End-to-end: render_mcp_server_detail renders real McpToolProvider tool entries
            from core.interactive import render_mcp_server_detail

            detail_text = "\n".join(render_mcp_server_detail(statuses["ok_srv"]))
            first_tool_name = statuses["ok_srv"]["tools"][0]["name"]
            self.assertIn(f"- {first_tool_name}", detail_text)

            self.assertEqual(statuses["untrusted_srv"]["status"], "skipped")
            self.assertIn("--trust-project-tools", statuses["untrusted_srv"]["detail"])
            self.assertEqual(statuses["untrusted_srv"]["tool_count"], 0)

            self.assertEqual(statuses["broken_srv"]["status"], "failed")
            self.assertTrue(bool(statuses["broken_srv"]["detail"]))

            self.assertEqual(statuses["invalid_srv"]["status"], "invalid")
            self.assertTrue(bool(statuses["invalid_srv"]["detail"]))
        finally:
            provider.teardown()

        after = {s["name"]: s for s in provider.get_server_statuses()}
        self.assertEqual(after["ok_srv"]["status"], "disconnected")
        self.assertEqual(after["ok_srv"]["tool_count"], 0)
        self.assertEqual(after["ok_srv"]["tools"], [])
        self.assertEqual(after["untrusted_srv"]["status"], "skipped")
        self.assertEqual(after["broken_srv"]["status"], "failed")
        self.assertEqual(after["invalid_srv"]["status"], "invalid")

    def test_harness_get_mcp_info_fallback_when_disabled_or_unconfigured(self):
        """Invariant: Harness.get_mcp_info reports disabled configured servers and empty list when unconfigured."""
        from unittest.mock import MagicMock

        from core.harness import Harness

        empty_dir = self.temp_dir / "empty_global"
        empty_dir.mkdir()
        h_empty = Harness(
            model=MagicMock(),
            global_dir=empty_dir,
            workspace_dir=self.env.workspace_dir,
        )
        info_empty = h_empty.get_mcp_info()
        self.assertEqual(info_empty["servers"], [])
        self.assertTrue(info_empty["enabled"])

        h_disabled = Harness(
            model=MagicMock(),
            global_dir=empty_dir,
            workspace_dir=self.env.workspace_dir,
            plugin_options={
                "enable_mcp": False,
                "mcp_mode": "direct",
                "mcp_servers": {
                    "docs": {"url": "https://example.com/mcp", "description": "Docs MCP"},
                    "local": {"command": "echo", "args": ["hi"]},
                },
            },
        )
        info_disabled = h_disabled.get_mcp_info()
        self.assertFalse(info_disabled["enabled"])
        self.assertEqual(info_disabled["mode"], "direct")
        by_name = {s["name"]: s for s in info_disabled["servers"]}
        self.assertEqual(set(by_name.keys()), {"docs", "local"})
        self.assertEqual(by_name["docs"]["status"], "disabled")
        self.assertEqual(by_name["docs"]["transport"], "http")
        self.assertEqual(by_name["local"]["status"], "disabled")
        self.assertEqual(by_name["local"]["transport"], "stdio")

        # mcpServers alias and per-server enabled=false override
        alias_global = self.temp_dir / "alias_global"
        alias_global.mkdir()
        (alias_global / "config.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "suppressed": {"command": "echo", "args": ["x"]},
                        "active_cfg": {"url": "https://example.com/sse"},
                    }
                }
            ),
            encoding="utf-8",
        )
        alias_ws = self.temp_dir / "alias_ws"
        (alias_ws / ".microharness").mkdir(parents=True)
        (alias_ws / ".microharness" / "config.json").write_text(
            json.dumps({"mcpServers": {"suppressed": {"enabled": False}}}),
            encoding="utf-8",
        )
        h_alias = Harness(model=MagicMock(), global_dir=alias_global, workspace_dir=alias_ws)
        alias_by_name = {s["name"]: s for s in h_alias.get_mcp_info()["servers"]}
        self.assertEqual(set(alias_by_name.keys()), {"suppressed", "active_cfg"})
        self.assertEqual(alias_by_name["suppressed"]["status"], "disabled")
        self.assertIn("enabled=false", alias_by_name["suppressed"]["detail"])
        self.assertEqual(alias_by_name["active_cfg"]["status"], "not started")
        self.assertEqual(alias_by_name["active_cfg"]["transport"], "http")

    def test_harness_get_mcp_info_fallback_reads_plugins_mcp_and_disabled_true(self):
        """Invariant: Harness.get_mcp_info fallback inspects plugins.mcp.mcp_servers/mcpServers and honors disabled=true."""
        from unittest.mock import MagicMock

        from core.harness import Harness

        global_dir = self.temp_dir / "nested_global"
        global_dir.mkdir()
        (global_dir / "config.json").write_text(
            json.dumps(
                {
                    "plugins": {
                        "mcp": {
                            "mcp_servers": {
                                "nested_off": {
                                    "command": "echo",
                                    "args": ["off"],
                                    "disabled": True,
                                },
                                "nested_on": {
                                    "url": "https://example.com/nested",
                                    "description": "Nested HTTP server",
                                },
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        ws_dir = self.temp_dir / "nested_ws"
        (ws_dir / ".microharness").mkdir(parents=True)
        (ws_dir / ".microharness" / "config.json").write_text(
            json.dumps(
                {
                    "plugins": {
                        "mcp": {
                            "mcpServers": {
                                "proj_off": {
                                    "command": "echo",
                                    "disabled": "true",
                                }
                            }
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        h = Harness(model=MagicMock(), global_dir=global_dir, workspace_dir=ws_dir)
        by_name = {s["name"]: s for s in h.get_mcp_info()["servers"]}
        self.assertEqual(set(by_name.keys()), {"nested_off", "nested_on", "proj_off"})
        self.assertEqual(by_name["nested_off"]["status"], "disabled")
        self.assertIn("disabled=true", by_name["nested_off"]["detail"])
        self.assertEqual(by_name["proj_off"]["status"], "disabled")
        self.assertIn("disabled=true", by_name["proj_off"]["detail"])
        self.assertEqual(by_name["nested_on"]["status"], "not started")
        self.assertEqual(by_name["nested_on"]["transport"], "http")

    def test_mcp_reported_mode_tracks_registered_tools_across_permission_switches(self):
        """Invariant: /mcp status reflects the ToolRegistry-registered mode instead of falsely switching on runtime /permissions changes."""
        from core.environment import GuardedEnvironment
        from plugins.mcp import (
            McpServerConfig,
            McpToolDescriptor,
            McpToolProvider,
            _McpServerConnection,
        )

        def _make_provider(
            initial_mode: str, server_mode: str
        ) -> tuple[McpToolProvider, GuardedEnvironment]:
            env = GuardedEnvironment(self.env, mode=initial_mode)
            provider = McpToolProvider(
                {"srv": {"command": "echo", "mode": server_mode}},
                mode=server_mode,
                code_mode_capable=True,
            )
            cfg = McpServerConfig.from_mapping("srv", {"command": "echo", "mode": server_mode})
            conn = _McpServerConnection(cfg)
            conn.tools = {
                "ping": McpToolDescriptor(
                    server="srv",
                    name="ping",
                    description="Ping",
                    input_schema={"type": "object", "properties": {}},
                    read_only=True,
                )
            }
            provider._env = env
            provider.connections["srv"] = conn
            provider._record_server_status("srv", status="connected", cfg=cfg, conn=conn)
            provider.get_tools()
            return provider, env

        # Started in auto with code_mode registered -> switching to read-only reports blocked code_mode
        prov_code, env_code = _make_provider("auto", "code_mode")
        self.assertEqual(prov_code.get_server_statuses()[0]["mode"], "code_mode")
        env_code.mode = "read-only"
        self.assertEqual(
            prov_code.get_server_statuses()[0]["mode"],
            "code_mode (blocked in read-only)",
        )

        # Started in read-only with progressive registered -> switching to auto stays progressive
        prov_ro, env_ro = _make_provider("read-only", "code_mode")
        self.assertEqual(prov_ro.get_server_statuses()[0]["mode"], "progressive")
        env_ro.mode = "auto"
        self.assertEqual(prov_ro.get_server_statuses()[0]["mode"], "progressive")


if __name__ == "__main__":
    unittest.main()
