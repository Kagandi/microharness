"""Deterministic MCP exposure-mode benchmark suite (``direct`` vs ``progressive`` vs ``code_mode``).

Provides four local ``stdio`` MCP benchmark workloads backed by
:mod:`benchmarks.mcp_bench_server`:

- Suite A (``mcp_small_catalog_1shot``): 4-tool catalog, 1-shot lookup
- Suite B (``mcp_large_catalog_1shot``): 40-tool catalog, 1-shot lookup
- Suite C (``mcp_paginated_search_filter``): 40-tool catalog, 20-page search & filter
- Suite D (``mcp_cross_resource_fanout_join``): 40-tool catalog, 20-service fan-out & join
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.mcp_bench_server import (
    DEFAULT_SEED,
    FANOUT_SERVICE_COUNT,
    PAGINATED_PAGE_SIZE,
    PAGINATED_TOTAL_PAGES,
    compute_ground_truth,
)
from benchmarks.runner import matches_task_filter, split_task_filters
from core.environment import Environment
from core.evaluator import Evaluator
from core.types import EvalResult, StepTrace, Task

_BENCHMARKS_DIR = Path(__file__).resolve().parent
_SERVER_SCRIPT = _BENCHMARKS_DIR / "mcp_bench_server.py"
MCP_SERVER_NAME = "ops_platform"


def build_mcp_server_config(
    *,
    catalog: str,
    seed: int = DEFAULT_SEED,
    server_name: str = MCP_SERVER_NAME,
) -> dict[str, dict[str, Any]]:
    """Builds the explicit ``mcp_servers`` mapping for one benchmark catalog size."""
    if catalog not in ("small", "large"):
        raise ValueError(f"Unsupported catalog '{catalog}'; expected 'small' or 'large'.")
    tool_count = 4 if catalog == "small" else 40
    return {
        server_name: {
            "command": sys.executable,
            "args": [str(_SERVER_SCRIPT), "--catalog", catalog, "--seed", str(seed)],
            "transport": "stdio",
            "description": f"Deterministic operations platform catalog ({tool_count} tools)",
            "allow_in_sandbox": True,
            "required": True,
            "sandbox": {
                "mode": "auto",
                "filesystem": "workspace-ro",
                "network": "none",
                "read_paths": [str(_BENCHMARKS_DIR)],
            },
        }
    }


def _values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        return abs(float(expected) - float(actual)) <= 1e-6
    return type(expected) is type(actual) and expected == actual


class McpAnswerEvaluator:
    """Evaluates ``answer.json`` written in the task workspace against deterministic truth."""

    def __init__(
        self,
        *,
        task_id: str,
        expected: dict[str, Any],
        catalog: str,
        seed: int = DEFAULT_SEED,
        answer_path: str = "answer.json",
    ):
        self.task_id = task_id
        self.expected = dict(expected)
        self.catalog = catalog
        self.seed = seed
        self.answer_path = answer_path
        self.mcp_servers = build_mcp_server_config(catalog=catalog, seed=seed)

    def evaluate(self, env: Environment, steps: list[StepTrace]) -> EvalResult:
        try:
            full_path = env.resolve_path(self.answer_path)
            if not full_path.exists():
                return EvalResult(
                    passed=False,
                    score=0.0,
                    feedback=f"Missing required output file '{self.answer_path}'.",
                )
            raw = full_path.read_text(encoding="utf-8")
        except Exception as exc:
            return EvalResult(
                passed=False,
                score=0.0,
                feedback=f"Failed to read '{self.answer_path}': {exc}",
            )
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            return EvalResult(
                passed=False,
                score=0.0,
                feedback=f"Failed to parse '{self.answer_path}' as valid JSON: {exc}",
            )

        if not isinstance(parsed, dict):
            return EvalResult(
                passed=False,
                score=0.0,
                feedback=f"Expected a JSON object in '{self.answer_path}', got {type(parsed).__name__}.",
            )

        matched = 0
        mismatches: list[str] = []
        for key, exp_val in self.expected.items():
            if key not in parsed:
                mismatches.append(f"missing key '{key}'")
                continue
            act_val = parsed[key]
            if _values_equal(exp_val, act_val):
                matched += 1
            else:
                mismatches.append(f"key '{key}': expected {exp_val!r}, got {act_val!r}")

        total_fields = len(self.expected)
        score = round(matched / total_fields, 4) if total_fields > 0 else 1.0
        passed = matched == total_fields
        if passed:
            return EvalResult(
                passed=True,
                score=1.0,
                feedback=f"All {total_fields} fields in '{self.answer_path}' matched exact ground truth.",
            )
        return EvalResult(
            passed=False,
            score=score,
            feedback=f"{matched}/{total_fields} fields matched in '{self.answer_path}': "
            + "; ".join(mismatches),
        )


@dataclass(frozen=True)
class McpBenchmarkTaskDef:
    """Descriptor for one MCP benchmark workload task."""

    id: str
    name: str
    catalog: str
    instruction: str
    max_steps: int
    timeout_seconds: float


_TASK_DEFS: tuple[McpBenchmarkTaskDef, ...] = (
    McpBenchmarkTaskDef(
        id="mcp_small_catalog_1shot",
        name="Suite A: Small-Catalog 1-Shot",
        catalog="small",
        max_steps=15,
        timeout_seconds=120.0,
        instruction=(
            f"Query the `{MCP_SERVER_NAME}` MCP server to inspect service `'checkout-api'`.\n"
            "Retrieve its owning team, primary on-call handle, 30-day remaining error budget "
            "percentage, and whether a release freeze is currently active.\n\n"
            "Write the result as a JSON object to `answer.json` in the workspace root with "
            "exact keys:\n"
            '  - `"owner_team"` (string)\n'
            '  - `"oncall_handle"` (string)\n'
            '  - `"remaining_budget_pct"` (number)\n'
            '  - `"freeze_active"` (boolean)\n\n'
            "Verify `answer.json` contains valid JSON before finishing."
        ),
    ),
    McpBenchmarkTaskDef(
        id="mcp_large_catalog_1shot",
        name="Suite B: Large-Catalog 1-Shot",
        catalog="large",
        max_steps=15,
        timeout_seconds=120.0,
        instruction=(
            f"Using the `{MCP_SERVER_NAME}` MCP server, inspect feature flag "
            "`'checkout_v2_routing'` in `'prod'`.\n"
            "Find its production enabled status, production rollout percentage, and explicit "
            "production tenant override IDs (not staging overrides).\n\n"
            "Write the result as a JSON object to `answer.json` in the workspace root with "
            "exact keys:\n"
            '  - `"flag_key"` (string)\n'
            '  - `"prod_enabled"` (boolean)\n'
            '  - `"rollout_pct"` (integer)\n'
            '  - `"override_tenants"` (list of strings sorted alphabetically)\n\n'
            "Verify `answer.json` contains valid JSON before finishing."
        ),
    ),
    McpBenchmarkTaskDef(
        id="mcp_paginated_search_filter",
        name="Suite C: Paginated Search & Filter",
        catalog="large",
        max_steps=60,
        timeout_seconds=300.0,
        instruction=(
            f"Using the `{MCP_SERVER_NAME}` MCP server, scan all paginated audit events "
            f"(pages 1 through {PAGINATED_TOTAL_PAGES}, page_size={PAGINATED_PAGE_SIZE}).\n"
            "Keep only events matching ALL four conditions:\n"
            '  1. `severity == "critical"`\n'
            '  2. `region == "eu-central-1"`\n'
            '  3. `status == "unresolved"`\n'
            '  4. `"suppressed"` is NOT in `tags`\n\n'
            "Write the aggregated summary as a JSON object to `answer.json` in the workspace "
            "root with exact keys:\n"
            '  - `"count"` (integer count of matching events)\n'
            '  - `"event_ids"` (list of matching `event_id` strings sorted alphabetically)\n'
            '  - `"total_impact_score"` (integer sum of `impact_score` across matching events)\n\n'
            "Verify `answer.json` contains valid JSON before finishing."
        ),
    ),
    McpBenchmarkTaskDef(
        id="mcp_cross_resource_fanout_join",
        name="Suite D: Cross-Resource Fan-Out & Join",
        catalog="large",
        max_steps=70,
        timeout_seconds=300.0,
        instruction=(
            f"Using the `{MCP_SERVER_NAME}` MCP server, list all registered services in "
            f"`env='prod'` (expecting {FANOUT_SERVICE_COUNT} services). For EVERY production "
            "service, inspect BOTH its SLO status and its incident summary.\n"
            "A service is `at_risk` if `slo_breached` is true OR `open_p1_count > 0`.\n\n"
            "Write the joined report as a JSON object to `answer.json` in the workspace root "
            "with exact keys:\n"
            '  - `"checked_services"` (integer total number of prod services checked)\n'
            '  - `"at_risk_services"` (list of at-risk `service_id` strings sorted alphabetically)\n'
            '  - `"total_open_p1"` (integer sum of `open_p1_count` across all prod services)\n'
            '  - `"worst_service_id"` (`service_id` with highest `downtime_minutes_30d`; '
            "break ties alphabetically)\n"
            '  - `"worst_downtime_minutes"` (integer `downtime_minutes_30d` of `worst_service_id`)\n\n'
            "Verify `answer.json` contains valid JSON before finishing."
        ),
    ),
)


def get_mcp_mode_suite(
    task_filter: str | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> list[tuple[Task, Evaluator]]:
    """Returns `(Task, Evaluator)` pairs for the deterministic MCP exposure-mode benchmark."""
    truth = compute_ground_truth(seed=seed)
    include, exclude = split_task_filters(task_filter)
    suite: list[tuple[Task, Evaluator]] = []
    for item in _TASK_DEFS:
        if not matches_task_filter([item.id, item.name], include, exclude):
            continue
        task = Task(
            id=item.id,
            instruction=item.instruction,
            initial_files={},
            max_steps=item.max_steps,
            timeout_seconds=item.timeout_seconds,
            allow_network_tools=False,
        )
        evaluator = McpAnswerEvaluator(
            task_id=item.id,
            expected=truth[item.id],
            catalog=item.catalog,
            seed=seed,
        )
        suite.append((task, evaluator))
    return suite
