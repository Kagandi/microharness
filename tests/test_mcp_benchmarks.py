"""Tests for the deterministic local stdio MCP exposure-mode benchmark suite."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import benchmarks.cli as benchmarks_cli
import main as cli_main
from benchmarks.checkpoint_replay import _infer_suite_name
from benchmarks.experiments import _report_from_standalone_trace
from benchmarks.mcp_bench_server import (
    DEFAULT_SEED,
    FANOUT_SERVICE_COUNT,
    PAGINATED_PAGE_SIZE,
    PAGINATED_TOTAL_PAGES,
    McpBenchServer,
    build_tool_catalog,
    compute_ground_truth,
    generate_dataset,
)
from benchmarks.mcp_mode import (
    MCP_SERVER_NAME,
    McpAnswerEvaluator,
    build_mcp_server_config,
    get_mcp_mode_suite,
)
from core.cli.context import CliContext
from core.environment import Environment
from core.harness import Harness
from core.model import MockModel
from core.types import Task, ToolCall


def _rpc_call_stdio(
    proc: subprocess.Popen[str], req_id: int, method: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    return json.loads(line)


class TestMcpBenchServer(unittest.TestCase):
    def test_catalog_sizes_and_read_only_annotations(self) -> None:
        small = build_tool_catalog("small")
        large = build_tool_catalog("large")
        self.assertEqual(len(small), 4)
        self.assertEqual(len(large), 40)
        self.assertTrue(set(small).issubset(set(large)))
        for tool_def in large.values():
            schema = tool_def.to_mcp_schema()
            self.assertEqual(schema["annotations"], {"readOnlyHint": True})
            self.assertEqual(schema["inputSchema"]["type"], "object")
        with self.assertRaises(ValueError):
            build_tool_catalog("huge")

    def test_dataset_is_deterministic_for_seed(self) -> None:
        ds1 = generate_dataset(seed=DEFAULT_SEED)
        ds2 = generate_dataset(seed=DEFAULT_SEED)
        self.assertEqual(ds1, ds2)
        self.assertEqual(len(ds1["services"]), FANOUT_SERVICE_COUNT)
        self.assertEqual(len(ds1["audit_events"]), PAGINATED_TOTAL_PAGES * PAGINATED_PAGE_SIZE)

    def test_stdio_subprocess_solves_all_four_workloads_exact(self) -> None:
        truth = compute_ground_truth(seed=DEFAULT_SEED)
        server_path = Path(__file__).resolve().parent.parent / "benchmarks" / "mcp_bench_server.py"

        # Verify --catalog small exposes exactly 4 tools and matches Suite A ground truth.
        proc_small = subprocess.Popen(
            [sys.executable, str(server_path), "--catalog", "small", "--seed", str(DEFAULT_SEED)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            init_resp = _rpc_call_stdio(
                proc_small, 1, "initialize", {"clientInfo": {"name": "test"}}
            )
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "microharness-mcp-bench")
            assert proc_small.stdin is not None
            proc_small.stdin.write(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
            )
            proc_small.stdin.flush()

            tools_resp = _rpc_call_stdio(proc_small, 2, "tools/list")
            self.assertEqual(len(tools_resp["result"]["tools"]), 4)

            owner = json.loads(
                _rpc_call_stdio(
                    proc_small,
                    3,
                    "tools/call",
                    {"name": "lookup_service_owner", "arguments": {"service_id": "checkout-api"}},
                )["result"]["content"][0]["text"]
            )
            budget = json.loads(
                _rpc_call_stdio(
                    proc_small,
                    4,
                    "tools/call",
                    {"name": "get_error_budget", "arguments": {"service_id": "checkout-api"}},
                )["result"]["content"][0]["text"]
            )
            self.assertEqual(
                {
                    "owner_team": owner["owner_team"],
                    "oncall_handle": owner["oncall_handle"],
                    "remaining_budget_pct": budget["remaining_budget_pct"],
                    "freeze_active": budget["freeze_active"],
                },
                truth["mcp_small_catalog_1shot"],
            )
        finally:
            proc_small.terminate()
            proc_small.wait(timeout=5)

        # Verify --catalog large exposes 40 tools and satisfies Suites B, C, and D.
        srv = McpBenchServer(catalog="large", seed=DEFAULT_SEED)
        self.assertEqual(len(srv.tools), 40)

        def call_large(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            resp = srv.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            return json.loads(resp["result"]["content"][0]["text"])

        # Suite B
        flag = call_large("get_feature_flag", {"flag_key": "checkout_v2_routing"})
        overrides = call_large(
            "list_flag_overrides", {"flag_key": "checkout_v2_routing", "env": "prod"}
        )
        self.assertEqual(
            {
                "flag_key": flag["flag_key"],
                "prod_enabled": flag["prod_enabled"],
                "rollout_pct": flag["rollout_pct"],
                "override_tenants": sorted(overrides["override_tenants"]),
            },
            truth["mcp_large_catalog_1shot"],
        )

        # Suite C
        matched_ids: list[str] = []
        total_impact = 0
        for page in range(1, PAGINATED_TOTAL_PAGES + 1):
            page_data = call_large(
                "list_audit_events", {"page": page, "page_size": PAGINATED_PAGE_SIZE}
            )
            for ev in page_data["events"]:
                if (
                    ev["severity"] == "critical"
                    and ev["region"] == "eu-central-1"
                    and ev["status"] == "unresolved"
                    and "suppressed" not in ev["tags"]
                ):
                    matched_ids.append(ev["event_id"])
                    total_impact += int(ev["impact_score"])
        self.assertEqual(
            {
                "count": len(matched_ids),
                "event_ids": sorted(matched_ids),
                "total_impact_score": total_impact,
            },
            truth["mcp_paginated_search_filter"],
        )

        # Suite D
        prod_services = call_large("list_services", {"env": "prod"})["services"]
        self.assertEqual(len(prod_services), FANOUT_SERVICE_COUNT)
        at_risk: list[str] = []
        total_open_p1 = 0
        worst_id = ""
        worst_down = -1
        for item in prod_services:
            sid = item["service_id"]
            slo = call_large("get_service_slo", {"service_id": sid})
            inc = call_large("list_service_incidents", {"service_id": sid})
            open_p1 = int(inc["open_p1_count"])
            down = int(inc["downtime_minutes_30d"])
            total_open_p1 += open_p1
            if slo["slo_breached"] or open_p1 > 0:
                at_risk.append(sid)
            if down > worst_down or (down == worst_down and sid < worst_id):
                worst_down = down
                worst_id = sid
        self.assertEqual(
            {
                "checked_services": len(prod_services),
                "at_risk_services": sorted(at_risk),
                "total_open_p1": total_open_p1,
                "worst_service_id": worst_id,
                "worst_downtime_minutes": worst_down,
            },
            truth["mcp_cross_resource_fanout_join"],
        )

    def test_server_error_handling_for_unknown_method_and_tool(self) -> None:
        srv = McpBenchServer(catalog="small", seed=DEFAULT_SEED)
        self.assertIsNone(
            srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

        unknown_method = srv.handle_request(
            {"jsonrpc": "2.0", "id": 10, "method": "resources/list"}
        )
        assert unknown_method is not None
        self.assertEqual(unknown_method["error"]["code"], -32601)

        unknown_tool = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "nonexistent", "arguments": {}},
            }
        )
        assert unknown_tool is not None
        self.assertTrue(unknown_tool["result"]["isError"])


class TestMcpModeSuiteAndEvaluator(unittest.TestCase):
    def test_suite_filtering_and_catalog_assignment(self) -> None:
        full_suite = get_mcp_mode_suite()
        self.assertEqual(
            [t.id for t, _ in full_suite],
            [
                "mcp_small_catalog_1shot",
                "mcp_large_catalog_1shot",
                "mcp_paginated_search_filter",
                "mcp_cross_resource_fanout_join",
            ],
        )
        self.assertEqual(full_suite[0][1].catalog, "small")
        for _, evaluator in full_suite[1:]:
            self.assertEqual(evaluator.catalog, "large")

        filtered = get_mcp_mode_suite(task_filter="paginated,fanout")
        self.assertEqual(
            [t.id for t, _ in filtered],
            ["mcp_paginated_search_filter", "mcp_cross_resource_fanout_join"],
        )
        excluded = get_mcp_mode_suite(task_filter="!small")
        self.assertEqual(len(excluded), 3)
        self.assertNotIn("mcp_small_catalog_1shot", [t.id for t, _ in excluded])

    def test_evaluator_positive_and_negative_cases(self) -> None:
        truth = compute_ground_truth(seed=DEFAULT_SEED)["mcp_small_catalog_1shot"]
        evaluator = McpAnswerEvaluator(
            task_id="mcp_small_catalog_1shot",
            expected=truth,
            catalog="small",
        )
        with tempfile.TemporaryDirectory() as tmp:
            env = Environment(Path(tmp))
            # Missing answer.json
            res_missing = evaluator.evaluate(env, [])
            self.assertFalse(res_missing.passed)
            self.assertEqual(res_missing.score, 0.0)

            # Invalid JSON
            env.write_file("answer.json", "{not-json")
            res_bad_json = evaluator.evaluate(env, [])
            self.assertFalse(res_bad_json.passed)
            self.assertEqual(res_bad_json.score, 0.0)

            # Non-dict JSON
            env.write_file("answer.json", "[1, 2, 3]")
            res_list = evaluator.evaluate(env, [])
            self.assertFalse(res_list.passed)
            self.assertEqual(res_list.score, 0.0)

            # Partial match (strict bool check rejects int 0 instead of False)
            partial = dict(truth)
            partial["freeze_active"] = 0
            partial["remaining_budget_pct"] = 99.0
            env.write_file("answer.json", json.dumps(partial))
            res_partial = evaluator.evaluate(env, [])
            self.assertFalse(res_partial.passed)
            self.assertEqual(res_partial.score, 0.5)
            self.assertIn("freeze_active", res_partial.feedback)

            # Exact match
            env.write_file("answer.json", json.dumps(truth))
            res_ok = evaluator.evaluate(env, [])
            self.assertTrue(res_ok.passed)
            self.assertEqual(res_ok.score, 1.0)


class TestMcpHarnessAndCliIntegration(unittest.TestCase):
    def test_harness_runs_suite_a_across_direct_progressive_and_code_mode(self) -> None:
        truth = compute_ground_truth(seed=DEFAULT_SEED)["mcp_small_catalog_1shot"]
        server_cfg = build_mcp_server_config(catalog="small", seed=DEFAULT_SEED)
        evaluator = McpAnswerEvaluator(
            task_id="mcp_small_catalog_1shot",
            expected=truth,
            catalog="small",
        )

        # 1. direct mode: bound mcp__ops_platform__* tools called directly
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "global"
            runs = Path(tmp) / "runs"
            model_direct = MockModel(
                script=[
                    (
                        "",
                        [
                            ToolCall(
                                id="c1",
                                name=f"mcp__{MCP_SERVER_NAME}__lookup_service_owner",
                                arguments={"service_id": "checkout-api"},
                            ),
                            ToolCall(
                                id="c2",
                                name=f"mcp__{MCP_SERVER_NAME}__get_error_budget",
                                arguments={"service_id": "checkout-api"},
                            ),
                        ],
                    ),
                    (
                        "",
                        [
                            ToolCall(
                                id="c3",
                                name="write_file",
                                arguments={"path": "answer.json", "content": json.dumps(truth)},
                            )
                        ],
                    ),
                    ("", [ToolCall(id="c4", name="finish", arguments={"summary": "done"})]),
                ]
            )
            harness_direct = Harness(
                model=model_direct,
                global_dir=gdir,
                runs_dir=runs,
                sandbox=True,
                mcp_mode="direct",
                mcp_servers=server_cfg,
                evaluator=evaluator,
            )
            res_direct = harness_direct.run(
                Task(
                    id="mcp_small_catalog_1shot",
                    instruction="Lookup checkout-api",
                    max_steps=8,
                    require_finish_tool=True,
                    allow_network_tools=False,
                )
            )
            self.assertTrue(res_direct.passed, res_direct.eval_result)
            trace_direct = json.loads(Path(res_direct.trace_path).read_text(encoding="utf-8"))
            self.assertEqual(len(trace_direct["steps"][0]["tool_results"]), 2)
            for tr in trace_direct["steps"][0]["tool_results"]:
                self.assertEqual(tr["exit_code"], 0)

        # 2. progressive mode: mcp_search -> mcp_call -> write_file -> finish
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "global"
            runs = Path(tmp) / "runs"
            model_prog = MockModel(
                script=[
                    (
                        "",
                        [
                            ToolCall(
                                id="p1",
                                name="mcp_search",
                                arguments={"query": "error budget owner"},
                            )
                        ],
                    ),
                    (
                        "",
                        [
                            ToolCall(
                                id="p2",
                                name="mcp_call",
                                arguments={
                                    "server": MCP_SERVER_NAME,
                                    "tool": "lookup_service_owner",
                                    "arguments": {"service_id": "checkout-api"},
                                },
                            )
                        ],
                    ),
                    (
                        "",
                        [
                            ToolCall(
                                id="p3",
                                name="write_file",
                                arguments={"path": "answer.json", "content": json.dumps(truth)},
                            )
                        ],
                    ),
                    ("", [ToolCall(id="p4", name="finish", arguments={"summary": "done"})]),
                ]
            )
            harness_prog = Harness(
                model=model_prog,
                global_dir=gdir,
                runs_dir=runs,
                sandbox=True,
                mcp_mode="progressive",
                mcp_servers=server_cfg,
                evaluator=evaluator,
            )
            res_prog = harness_prog.run(
                Task(
                    id="mcp_small_catalog_1shot",
                    instruction="Lookup checkout-api",
                    max_steps=8,
                    require_finish_tool=True,
                    allow_network_tools=False,
                )
            )
            self.assertTrue(res_prog.passed, res_prog.eval_result)

        # 3. code_mode: uses python mcp.call_json(...) inside code_mode sandbox
        with tempfile.TemporaryDirectory() as tmp:
            gdir = Path(tmp) / "global"
            runs = Path(tmp) / "runs"
            py_code = (
                "import json\n"
                f"owner = mcp.call_json({MCP_SERVER_NAME!r}, 'lookup_service_owner', service_id='checkout-api')\n"
                f"budget = mcp.call_json({MCP_SERVER_NAME!r}, 'get_error_budget', service_id='checkout-api')\n"
                "ans = {\n"
                "  'owner_team': owner['owner_team'],\n"
                "  'oncall_handle': owner['oncall_handle'],\n"
                "  'remaining_budget_pct': budget['remaining_budget_pct'],\n"
                "  'freeze_active': budget['freeze_active'],\n"
                "}\n"
                "with open('answer.json', 'w') as f:\n"
                "    json.dump(ans, f)\n"
                "print('wrote', ans['owner_team'])\n"
            )
            model_cm = MockModel(
                script=[
                    ("", [ToolCall(id="cm1", name="code_mode", arguments={"code": py_code})]),
                    ("", [ToolCall(id="cm2", name="finish", arguments={"summary": "done"})]),
                ]
            )
            harness_cm = Harness(
                model=model_cm,
                global_dir=gdir,
                runs_dir=runs,
                sandbox=True,
                mcp_mode="code_mode",
                mcp_servers=server_cfg,
                evaluator=evaluator,
            )
            res_cm = harness_cm.run(
                Task(
                    id="mcp_small_catalog_1shot",
                    instruction="Lookup checkout-api",
                    max_steps=8,
                    require_finish_tool=True,
                    allow_network_tools=False,
                )
            )
            self.assertTrue(res_cm.passed, res_cm.eval_result)
            trace_cm = json.loads(Path(res_cm.trace_path).read_text(encoding="utf-8"))
            cm_result = trace_cm["steps"][0]["tool_results"][0]
            self.assertEqual(cm_result["exit_code"], 0)
            self.assertIn("wrote payments-core", cm_result["output"])

    def test_cli_dispatch_and_suite_inference(self) -> None:
        parser = cli_main._build_arg_parser()
        args = parser.parse_args(["--benchmark", "mcp-mode", "--mcp-mode", "code_mode"])
        self.assertEqual(args.benchmark, "mcp-mode")
        self.assertEqual(args.mcp_mode, "code_mode")

        with tempfile.TemporaryDirectory() as tmp:
            ctx = CliContext(
                model=MockModel(script=[]),
                global_dir=Path(tmp) / "global",
                runs_dir=Path(tmp) / "runs",
                config={
                    "mcp_servers": {"chrome-devtools": {"command": "npx", "args": ["chrome"]}},
                    "plugins": {"mcp": {"mcpServers": {"legacy-srv": {"command": "echo"}}}},
                },
                plugin_args={"mcp_mode": "code_mode", "enable_mcp": True},
                enable_code_mode=False,
                args=args,
            )
            with patch("benchmarks.runner.run_benchmark_suite") as run_mock:
                self.assertTrue(benchmarks_cli.dispatch_benchmark(ctx))
            self.assertEqual(run_mock.call_count, 1)
            kwargs = run_mock.call_args.kwargs
            self.assertEqual(kwargs["suite_name"], "MCP-Mode")
            self.assertEqual(kwargs["config"]["mcp_mode"], "code_mode")
            self.assertEqual(len(kwargs["tasks"]), 4)

            # Factory attaches evaluator-specific small (4 tools) vs large (40 tools) MCP server
            # and disables unrelated global/project MCP servers for hermetic tool counts.
            factory = kwargs["harness_factory"]
            h_small = factory(kwargs["tasks"][0][1])
            h_large = factory(kwargs["tasks"][1][1])
            self.assertEqual(
                h_small.plugin_options["mcp_servers"]["chrome-devtools"],
                {"enabled": False},
            )
            self.assertEqual(
                h_small.plugin_options["mcp_servers"]["legacy-srv"],
                {"enabled": False},
            )
            self.assertEqual(
                h_small.plugin_options["mcp_servers"][MCP_SERVER_NAME]["args"][1:3],
                ["--catalog", "small"],
            )
            self.assertEqual(
                h_large.plugin_options["mcp_servers"][MCP_SERVER_NAME]["args"][1:3],
                ["--catalog", "large"],
            )

        # Standalone & checkpoint suite-name inference recognize mcp_* IDs.
        self.assertEqual(
            _infer_suite_name([type("CP", (), {"task_id": "mcp_small_catalog_1shot"})()]),  # type: ignore[list-item]
            "MCP-Mode",
        )
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "mcp_small_catalog_1shot_run" / "trace.json"
            trace_file.parent.mkdir(parents=True)
            trace_file.write_text("{}", encoding="utf-8")
            report = _report_from_standalone_trace(
                trace_file,
                {
                    "task": {"id": "mcp_small_catalog_1shot", "max_steps": 15},
                    "eval_result": {"passed": True, "score": 1.0, "feedback": "ok"},
                    "telemetry": {"total_prompt_tokens": 100, "total_completion_tokens": 20},
                },
            )
            self.assertIsNotNone(report)
            assert report is not None
            self.assertEqual(report.suite_name, "MCP-Mode")
