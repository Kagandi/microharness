import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from core.environment import Environment, GuardedEnvironment, ReadOnlyEnvironment
from core.harness import Harness
from core.model import MockModel
from core.subagents import Subagent, SubagentTool
from core.tools import ToolRegistry
from core.types import Task, ToolCall
from plugins.mcp import McpToolProvider, create_mcp_provider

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

        import queue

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


if __name__ == "__main__":
    unittest.main()
