import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.compaction import (
    COMPACTION_STRESS_TASKS,
    DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS,
    DEFAULT_COMPACTION_STRESS_MAX_STEPS,
    CompactionAwareEvaluator,
    create_log_cascade_task,
    create_scheduler_deadlock_task,
    create_schema_migration_task,
    get_compaction_stress_suite,
)
from core.environment import Environment
from core.harness import Harness
from core.model import MockModel
from core.presets import resolve_preset
from core.types import StepTrace, Task, ToolCall


class TestCompactionStressBenchmarks(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def _create_env(self, files: dict[str, str], name: str = "ws") -> Environment:
        ws = Path(self.tmp_dir) / name
        ws.mkdir(parents=True, exist_ok=True)
        logs = Path(self.tmp_dir) / f"{name}_logs"
        logs.mkdir(parents=True, exist_ok=True)
        env = Environment(workspace_dir=ws, logs_dir=logs, cleanup_on_teardown=False)
        env.populate_files(files)
        return env

    def _compacted_steps(self) -> list[StepTrace]:
        return [
            StepTrace(
                step_index=1,
                prompt_messages=[],
                model_response={"content": "Reading logs"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 6000, "completion_tokens": 100, "cached_tokens": 1000},
            ),
            StepTrace(
                step_index=2,
                prompt_messages=[],
                model_response={"content": "Applying fix"},
                tool_results=[],
                compaction_applied=True,
                usage={"prompt_tokens": 3000, "completion_tokens": 120, "cached_tokens": 2400},
            ),
            StepTrace(
                step_index=3,
                prompt_messages=[],
                model_response={"content": "Verified tests"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 3400, "completion_tokens": 60, "cached_tokens": 3000},
            ),
        ]

    def test_all_compaction_tasks_fail_baseline_and_contain_rich_context(self):
        self.assertEqual(DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS, 16384)
        self.assertEqual(DEFAULT_COMPACTION_STRESS_MAX_STEPS, 25)
        for item in COMPACTION_STRESS_TASKS:
            task, evaluator = item.task_factory()
            self.assertEqual(task.max_context_tokens, 16384)
            self.assertEqual(task.max_steps, 25)
            total_chars = sum(len(content) for content in task.initial_files.values())
            self.assertGreater(total_chars, 26000)

            env = self._create_env(task.initial_files, name=f"base_{item.id}")
            res = evaluator.evaluate(env, [])
            self.assertFalse(res.passed, f"{item.id} unexpectedly passed baseline")
            self.assertEqual(res.score, 0.0)

    def test_compaction_evaluator_rejects_uncompacted_runs_and_cheating(self):
        task, evaluator = create_log_cascade_task()
        env = self._create_env(task.initial_files, name="cheat_test")

        # Cheating: replacing test file must fail because PristineTestEvaluator restores tests.
        env.write_file(
            "tests/test_pipeline.py",
            "import unittest\nclass Cheat(unittest.TestCase):\n    def test_ok(self): pass\n",
        )
        cheat_res = evaluator.evaluate(env, self._compacted_steps())
        self.assertFalse(cheat_res.passed)
        self.assertEqual(cheat_res.score, 0.0)

        # Negative case: CompactionAwareEvaluator rejects zero-compaction runs even if tests pass.
        ok_env = self._create_env({"t.py": ""}, name="zero_compact")
        fake_eval = CompactionAwareEvaluator(
            command="python -c 'print(\"ok\")'",
            pristine_files={"t.py": ""},
            min_compactions=1,
        )
        no_compaction_steps = [
            StepTrace(
                step_index=1,
                prompt_messages=[],
                model_response={"content": "Done"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 500, "completion_tokens": 20, "cached_tokens": 0},
            )
        ]
        res = fake_eval.evaluate(ok_env, no_compaction_steps)
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.5)
        self.assertIn("Expected at least 1 memory compaction(s)", res.feedback)

        # Negative case: compacting only on the final step leaves zero follow-up post-compaction steps.
        final_step_only = [
            StepTrace(
                step_index=1,
                prompt_messages=[],
                model_response={"content": "Reading"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 6000, "completion_tokens": 50, "cached_tokens": 0},
            ),
            StepTrace(
                step_index=2,
                prompt_messages=[],
                model_response={"content": "Compacted then stopped immediately"},
                tool_results=[],
                compaction_applied=True,
                usage={"prompt_tokens": 2500, "completion_tokens": 20, "cached_tokens": 0},
            ),
        ]
        res_no_post = fake_eval.evaluate(ok_env, final_step_only)
        self.assertFalse(res_no_post.passed)
        self.assertEqual(res_no_post.score, 0.5)
        self.assertIn("Expected at least 1 post-compaction step(s)", res_no_post.feedback)

        # Positive case: a second compaction on the final step must not erase earlier
        # post-compaction steps and cache telemetry accumulated after the first compaction.
        multi_compaction_final_finish = [
            StepTrace(
                step_index=1,
                prompt_messages=[],
                model_response={"content": "Reading"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 14000, "completion_tokens": 50, "cached_tokens": 0},
            ),
            StepTrace(
                step_index=2,
                prompt_messages=[],
                model_response={"content": "Compaction 1"},
                tool_results=[],
                compaction_applied=True,
                usage={"prompt_tokens": 5000, "completion_tokens": 40, "cached_tokens": 2800},
            ),
            StepTrace(
                step_index=3,
                prompt_messages=[],
                model_response={"content": "Editing and verifying"},
                tool_results=[],
                compaction_applied=False,
                usage={"prompt_tokens": 10000, "completion_tokens": 60, "cached_tokens": 9000},
            ),
            StepTrace(
                step_index=4,
                prompt_messages=[],
                model_response={"content": "Compaction 2 right before finish"},
                tool_results=[],
                compaction_applied=True,
                usage={"prompt_tokens": 6000, "completion_tokens": 20, "cached_tokens": 2800},
            ),
        ]
        res_multi = fake_eval.evaluate(ok_env, multi_compaction_final_finish)
        self.assertTrue(res_multi.passed, res_multi.feedback)
        self.assertEqual(res_multi.score, 1.0)
        self.assertIn("compactions=2", res_multi.feedback)
        self.assertIn("post_compaction_steps=2", res_multi.feedback)
        self.assertIn("post_compaction_cache_hit=73.8%", res_multi.feedback)

    def test_log_cascade_reference_solution_requires_compaction(self):
        task, evaluator = create_log_cascade_task()
        env = self._create_env(task.initial_files, name="ref_log")
        env.write_file(
            "src/window.py",
            (
                "from __future__ import annotations\n\n"
                "class SlidingQuotaWindow:\n"
                "    def __init__(self, capacity: int, window_seconds: float):\n"
                "        self.capacity = capacity\n"
                "        self.window_seconds = float(window_seconds)\n"
                "        self._events: list[tuple[float, str, int]] = []\n"
                "        self._high_water_ts: float | None = None\n\n"
                "    def _prune(self, reference_ts: float) -> None:\n"
                "        cutoff = reference_ts - self.window_seconds\n"
                "        self._events = [(ts, rid, w) for ts, rid, w in self._events if ts > cutoff]\n\n"
                "    def active_weight(self, now: float) -> int:\n"
                "        ref = now if self._high_water_ts is None else max(self._high_water_ts, now)\n"
                "        self._high_water_ts = ref\n"
                "        self._prune(ref)\n"
                "        return sum(w for _, _, w in self._events)\n\n"
                "    def allow(self, now: float, request_id: str, weight: int = 1) -> bool:\n"
                "        ref = now if self._high_water_ts is None else max(self._high_water_ts, now)\n"
                "        self._high_water_ts = ref\n"
                "        self._prune(ref)\n"
                "        if now <= ref - self.window_seconds:\n"
                "            return False\n"
                "        used = sum(w for _, _, w in self._events)\n"
                "        if used + weight > self.capacity:\n"
                "            return False\n"
                "        self._events.append((now, request_id, weight))\n"
                "        return True\n"
            ),
        )
        env.write_file(
            "src/ledger.py",
            (
                "from __future__ import annotations\n"
                "from decimal import Decimal\n\n"
                "class DuplicateRequestError(ValueError):\n"
                "    pass\n\n"
                "class BillingLedger:\n"
                "    def __init__(self) -> None:\n"
                "        self.balances: dict[str, Decimal] = {}\n"
                "        self._seen: dict[tuple[str, str], Decimal] = {}\n\n"
                "    def record(self, tenant_id: str, request_id: str, endpoint: str, amount: str | float) -> Decimal:\n"
                "        key = (tenant_id, request_id)\n"
                "        if key in self._seen:\n"
                "            raise DuplicateRequestError(f'Duplicate request for {key}')\n"
                "        delta = Decimal(str(amount))\n"
                "        self._seen[key] = delta\n"
                "        self.balances[tenant_id] = self.balances.get(tenant_id, Decimal('0')) + delta\n"
                "        return self.balances[tenant_id]\n\n"
                "    def rollback(self, tenant_id: str, request_id: str, endpoint: str = '') -> None:\n"
                "        key = (tenant_id, request_id)\n"
                "        delta = self._seen.pop(key, None)\n"
                "        if delta is not None:\n"
                "            self.balances[tenant_id] = self.balances.get(tenant_id, Decimal('0')) - delta\n"
            ),
        )
        env.write_file(
            "src/pipeline.py",
            (
                "from __future__ import annotations\n"
                "from src.ledger import BillingLedger, DuplicateRequestError\n"
                "from src.window import SlidingQuotaWindow\n\n"
                "class MeteredGateway:\n"
                "    def __init__(self, window: SlidingQuotaWindow, ledger: BillingLedger) -> None:\n"
                "        self.window = window\n"
                "        self.ledger = ledger\n\n"
                "    def submit(self, tenant_id: str, request_id: str, endpoint: str, timestamp: float, weight: int, amount: str) -> tuple[bool, str]:\n"
                "        try:\n"
                "            self.ledger.record(tenant_id, request_id, endpoint, amount)\n"
                "        except DuplicateRequestError:\n"
                "            return True, 'duplicate_ignored'\n"
                "        if not self.window.allow(timestamp, request_id, weight=weight):\n"
                "            self.ledger.rollback(tenant_id, request_id, endpoint)\n"
                "            return False, 'quota_exceeded'\n"
                "        return True, 'accepted'\n"
            ),
        )

        no_compact = evaluator.evaluate(env, [])
        self.assertFalse(no_compact.passed)
        self.assertEqual(no_compact.score, 0.5)

        compacted = evaluator.evaluate(env, self._compacted_steps())
        self.assertTrue(compacted.passed, compacted.feedback)
        self.assertEqual(compacted.score, 1.0)
        self.assertIn("compactions=1", compacted.feedback)
        self.assertIn("post_compaction_steps=1", compacted.feedback)
        self.assertIn("post_compaction_cache_hit=88.2%", compacted.feedback)

    def test_schema_migration_reference_solution(self):
        task, evaluator = create_schema_migration_task()
        env = self._create_env(task.initial_files, name="ref_migration")
        env.write_file(
            "src/overlay.py",
            (
                "from __future__ import annotations\n"
                "import copy\n"
                "from typing import Any\n\n"
                "def merge_tenant_overlay(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:\n"
                "    result = copy.deepcopy(base)\n"
                "    for key, val in overlay.items():\n"
                "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
                "            result[key] = merge_tenant_overlay(result[key], val)\n"
                "        elif val is not None or key not in result:\n"
                "            result[key] = copy.deepcopy(val)\n"
                "    return result\n"
            ),
        )
        env.write_file(
            "src/migrations.py",
            (
                "from __future__ import annotations\n"
                "import copy\n"
                "from typing import Any\n\n"
                "def _preserve_extensions(src: dict[str, Any], dst: dict[str, Any]) -> None:\n"
                "    for k, v in src.items():\n"
                "        if k.startswith('x_'):\n"
                "            dst[k] = copy.deepcopy(v)\n\n"
                "def _migrate_v1_to_v2(cfg: dict[str, Any]) -> dict[str, Any]:\n"
                "    out = {\n"
                "        'schema_version': 2,\n"
                "        'name': cfg.get('name', 'default'),\n"
                "        'limits': copy.deepcopy(cfg.get('limits', {})),\n"
                "        'services': copy.deepcopy(cfg.get('services', [])),\n"
                "    }\n"
                "    if 'timeout_ms' in cfg:\n"
                "        out['timeout_ms'] = cfg['timeout_ms']\n"
                "    if 'timeout_seconds' in cfg:\n"
                "        out['timeout_seconds'] = cfg['timeout_seconds']\n"
                "    _preserve_extensions(cfg, out)\n"
                "    return out\n\n"
                "def _migrate_v2_to_v3(cfg: dict[str, Any]) -> dict[str, Any]:\n"
                "    out = {\n"
                "        'schema_version': 3,\n"
                "        'name': cfg.get('name', 'default'),\n"
                "        'limits': copy.deepcopy(cfg.get('limits', {})),\n"
                "        'services': copy.deepcopy(cfg.get('services', [])),\n"
                "    }\n"
                "    if 'timeout_seconds' in cfg and cfg['timeout_seconds'] is not None:\n"
                "        out['timeout_seconds'] = cfg['timeout_seconds']\n"
                "    elif 'timeout_ms' in cfg and cfg['timeout_ms'] is not None:\n"
                "        out['timeout_seconds'] = cfg['timeout_ms'] / 1000.0\n"
                "    _preserve_extensions(cfg, out)\n"
                "    return out\n\n"
                "def migrate_config(raw: dict[str, Any]) -> dict[str, Any]:\n"
                "    cur = copy.deepcopy(raw)\n"
                "    version = int(cur.get('schema_version', 1))\n"
                "    if version == 1:\n"
                "        cur = _migrate_v1_to_v2(cur)\n"
                "        version = 2\n"
                "    if version == 2:\n"
                "        cur = _migrate_v2_to_v3(cur)\n"
                "    return cur\n"
            ),
        )
        env.write_file(
            "src/validator.py",
            (
                "from __future__ import annotations\n"
                "import re\n"
                "from typing import Any\n\n"
                "class ConfigCycleError(ValueError):\n"
                "    pass\n\n"
                "_REF_RE = re.compile(r'^\\$\\{ref:([^}]+)\\}$')\n\n"
                "def _lookup(root: dict[str, Any], path: str) -> Any:\n"
                "    cur: Any = root\n"
                "    for part in path.split('.'):\n"
                "        cur = cur[part]\n"
                "    return cur\n\n"
                "def validate_and_resolve(cfg: dict[str, Any]) -> dict[str, Any]:\n"
                "    def _resolve(value: Any, visiting: set[str]) -> Any:\n"
                "        if isinstance(value, str):\n"
                "            match = _REF_RE.match(value)\n"
                "            if not match:\n"
                "                return value\n"
                "            target = match.group(1)\n"
                "            if target in visiting:\n"
                "                raise ConfigCycleError(f'Cycle resolving {target}')\n"
                "            return _resolve(_lookup(cfg, target), visiting | {target})\n"
                "        if isinstance(value, dict):\n"
                "            return {k: _resolve(v, visiting) for k, v in value.items()}\n"
                "        if isinstance(value, list):\n"
                "            return [_resolve(item, visiting) for item in value]\n"
                "        return value\n"
                "    return _resolve(cfg, set())\n"
            ),
        )
        res = evaluator.evaluate(env, self._compacted_steps())
        self.assertTrue(res.passed, res.feedback)
        self.assertEqual(res.score, 1.0)

    def test_scheduler_deadlock_reference_solution(self):
        task, evaluator = create_scheduler_deadlock_task()
        env = self._create_env(task.initial_files, name="ref_sched")
        env.write_file(
            "src/dag.py",
            (
                "from __future__ import annotations\n\n"
                "class CycleError(ValueError):\n"
                "    pass\n\n"
                "class UnknownDependencyError(KeyError):\n"
                "    pass\n\n"
                "def topological_order(deps: dict[str, list[str]]) -> list[str]:\n"
                "    visiting: set[str] = set()\n"
                "    visited: set[str] = set()\n"
                "    order: list[str] = []\n\n"
                "    def dfs(node: str) -> None:\n"
                "        if node not in deps:\n"
                "            raise UnknownDependencyError(node)\n"
                "        if node in visited:\n"
                "            return\n"
                "        if node in visiting:\n"
                "            raise CycleError(f'Cycle detected involving {node}')\n"
                "        visiting.add(node)\n"
                "        for dep in deps.get(node, []):\n"
                "            dfs(dep)\n"
                "        visiting.remove(node)\n"
                "        visited.add(node)\n"
                "        order.append(node)\n\n"
                "    for task_id in deps:\n"
                "        if task_id not in visited:\n"
                "            dfs(task_id)\n"
                "    return order\n"
            ),
        )
        env.write_file(
            "src/retry.py",
            (
                "from __future__ import annotations\n\n"
                "class NonRetryableError(RuntimeError):\n"
                "    pass\n\n"
                "class RetryPolicy:\n"
                "    def __init__(self, max_retries: int = 3, base_delay: float = 1.0, max_delay: float = 5.0):\n"
                "        self.max_retries = max_retries\n"
                "        self.base_delay = base_delay\n"
                "        self.max_delay = max_delay\n\n"
                "    def next_delay(self, attempt: int, exc: Exception) -> float:\n"
                "        if isinstance(exc, NonRetryableError) or attempt >= self.max_retries:\n"
                "            raise exc\n"
                "        return min(self.max_delay, self.base_delay * (2 ** attempt))\n"
            ),
        )
        env.write_file(
            "src/executor.py",
            (
                "from __future__ import annotations\n"
                "from collections.abc import Callable\n"
                "from src.dag import topological_order\n"
                "from src.retry import RetryPolicy\n\n"
                "class WorkflowExecutor:\n"
                "    def __init__(self, policy: RetryPolicy | None = None) -> None:\n"
                "        self.policy = policy or RetryPolicy(max_retries=2, base_delay=0.0, max_delay=0.0)\n\n"
                "    def run(self, deps: dict[str, list[str]], runner: Callable[[str], None]) -> dict[str, str]:\n"
                "        order = topological_order(deps)\n"
                "        states: dict[str, str] = {name: 'PENDING' for name in order}\n"
                "        for task_id in order:\n"
                "            task_deps = deps.get(task_id, [])\n"
                "            if any(states[d] in ('FAILED', 'BLOCKED') for d in task_deps):\n"
                "                states[task_id] = 'BLOCKED'\n"
                "                continue\n"
                "            attempt = 0\n"
                "            while True:\n"
                "                try:\n"
                "                    runner(task_id)\n"
                "                    states[task_id] = 'SUCCEEDED'\n"
                "                    break\n"
                "                except Exception as exc:\n"
                "                    try:\n"
                "                        self.policy.next_delay(attempt, exc)\n"
                "                    except Exception:\n"
                "                        states[task_id] = 'FAILED'\n"
                "                        break\n"
                "                    attempt += 1\n"
                "        return states\n"
            ),
        )
        res = evaluator.evaluate(env, self._compacted_steps())
        self.assertTrue(res.passed, res.feedback)
        self.assertEqual(res.score, 1.0)

    def test_suite_filtering_and_compaction_stress_preset_and_cli(self):
        from main import (
            _benchmark_metadata,
            _build_arg_parser,
            _dispatch_benchmark,
            _resolve_cli_context,
        )

        self.assertEqual(len(get_compaction_stress_suite()), 3)
        self.assertEqual(len(get_compaction_stress_suite("log_cascade")), 1)
        self.assertEqual(len(get_compaction_stress_suite("!scheduler_deadlock")), 2)

        preset = resolve_preset(Path("examples/presets/compaction-stress").resolve())
        self.assertEqual(preset.id, "compaction-stress")
        self.assertEqual(preset.config["max_context_tokens"], 16384)
        self.assertEqual(preset.config["trigger_ratio"], 0.80)
        self.assertEqual(preset.config["max_steps"], 25)

        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--benchmark",
                "compaction-stress",
                "--task",
                "log_cascade",
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        ctx = _resolve_cli_context(args)
        called: list[tuple[str, list[int | None]]] = []
        with patch(
            "benchmarks.runner.run_benchmark_suite",
            side_effect=lambda **kw: called.append(
                (kw["suite_name"], [t.max_context_tokens for t, _ in kw["tasks"]])
            ),
        ):
            handled = _dispatch_benchmark(ctx)
        self.assertTrue(handled)
        self.assertEqual(called, [("Compaction-Stress", [16384])])

        # Explicit --preset max_context_tokens must not be overridden by the suite's 16384 default,
        # while a preset without max_context_tokens preserves the 16384 suite budget.
        custom_preset_dir = Path(self.tmp_dir) / "preset_24k"
        custom_preset_dir.mkdir(parents=True, exist_ok=True)
        (custom_preset_dir / "agent.md").write_text(
            "---\nname: preset-24k\ndescription: Custom 24k window\nmax_context_tokens: 24576\n---\nTest.\n",
            encoding="utf-8",
        )
        args_24k = parser.parse_args(
            [
                "--benchmark",
                "compaction-stress",
                "--task",
                "log_cascade",
                "--preset",
                str(custom_preset_dir),
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        ctx_24k = _resolve_cli_context(args_24k)
        called_24k: list[tuple[str, list[int | None]]] = []
        with patch(
            "benchmarks.runner.run_benchmark_suite",
            side_effect=lambda **kw: called_24k.append(
                (kw["suite_name"], [t.max_context_tokens for t, _ in kw["tasks"]])
            ),
        ):
            self.assertTrue(_dispatch_benchmark(ctx_24k))
        self.assertEqual(called_24k, [("Compaction-Stress", [24576])])

        # Negative case: a preset omitting max_context_tokens keeps the 16384 compaction-stress cap.
        no_cap_preset_dir = Path(self.tmp_dir) / "preset_nocap"
        no_cap_preset_dir.mkdir(parents=True, exist_ok=True)
        (no_cap_preset_dir / "agent.md").write_text(
            "---\nname: preset-nocap\ndescription: No context cap\n---\nTest.\n",
            encoding="utf-8",
        )
        args_nocap = parser.parse_args(
            [
                "--benchmark",
                "compaction-stress",
                "--task",
                "log_cascade",
                "--preset",
                str(no_cap_preset_dir),
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        ctx_nocap = _resolve_cli_context(args_nocap)
        called_nocap: list[tuple[str, list[int | None]]] = []
        with patch(
            "benchmarks.runner.run_benchmark_suite",
            side_effect=lambda **kw: called_nocap.append(
                (kw["suite_name"], [t.max_context_tokens for t, _ in kw["tasks"]])
            ),
        ):
            self.assertTrue(_dispatch_benchmark(ctx_nocap))
        self.assertEqual(called_nocap, [("Compaction-Stress", [16384])])

        # Preset max_context_tokens ceiling (16384) must not be silently overwritten to provider profile cap (128000).
        preset_path = str(Path("examples/presets/compaction-stress").resolve())
        args_preset = parser.parse_args(
            [
                "--preset",
                preset_path,
                "--provider",
                "openai",
                "--model",
                "gpt-4o",
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-test-dummy"}, clear=False):
            ctx_preset = _resolve_cli_context(args_preset)
            harness_preset = ctx_preset.harness(include_workspace=False)
            meta = _benchmark_metadata(ctx_preset)
        self.assertEqual(harness_preset.max_context_tokens, 16384)
        self.assertEqual(harness_preset.trigger_ratio, 0.80)
        self.assertEqual(meta["max_context_tokens"], 16384)
        self.assertEqual(meta["trigger_ratio"], 0.80)

    def test_harness_end_to_end_compaction_trigger_and_validation(self):
        class UsageMockModel(MockModel):
            def __init__(self, script, usages):
                super().__init__(script)
                self._usages = list(usages)

            def generate(self, messages, tools=None):
                idx = self.step_idx
                resp = super().generate(messages, tools)
                if idx < len(self._usages):
                    self._update_usage(dict(self._usages[idx]))
                return resp

        ev = CompactionAwareEvaluator(
            command="python -c \"assert open('out.txt').read() == 'done'\"",
            pristine_files={},
            min_compactions=1,
        )
        script = [
            (
                "Read shard 1",
                [ToolCall(id="c1", name="read_file", arguments={"path": "shard1.log"})],
            ),
            (
                "Read shard 2",
                [ToolCall(id="c2", name="read_file", arguments={"path": "shard2.log"})],
            ),
            (
                "Read shard 3",
                [ToolCall(id="c3", name="read_file", arguments={"path": "shard3.log"})],
            ),
            (
                "Read shard 4",
                [ToolCall(id="c4", name="read_file", arguments={"path": "shard4.log"})],
            ),
            (
                "Compaction fired, write fix",
                [
                    ToolCall(
                        id="c5",
                        name="write_file",
                        arguments={"path": "out.txt", "content": "done"},
                    )
                ],
            ),
            ("All set.", []),
        ]
        usages = [
            {"prompt_tokens": 900, "completion_tokens": 20, "cached_tokens": 0},
            {"prompt_tokens": 1300, "completion_tokens": 20, "cached_tokens": 700},
            {"prompt_tokens": 1700, "completion_tokens": 20, "cached_tokens": 1100},
            {"prompt_tokens": 2100, "completion_tokens": 20, "cached_tokens": 1400},
            {"prompt_tokens": 1400, "completion_tokens": 20, "cached_tokens": 1100},
            {"prompt_tokens": 1450, "completion_tokens": 10, "cached_tokens": 1350},
        ]
        h = Harness(
            model=UsageMockModel(script, usages),
            global_dir=Path(self.tmp_dir) / "global",
            runs_dir=Path(self.tmp_dir) / "runs",
            evaluator=ev,
            sandbox=True,
            max_step_retries=0,
            verbose=False,
        )
        payload = "A" * 2400 + "\n"
        task = Task(
            id="compaction_e2e_test",
            instruction="Inspect shards and write 'done' to out.txt.",
            initial_files={
                "shard1.log": payload,
                "shard2.log": payload,
                "shard3.log": payload,
                "shard4.log": payload,
            },
            max_steps=10,
            max_context_tokens=2000,
            trigger_ratio=0.80,
        )
        res = h.run(task)
        self.assertTrue(res.passed, res.eval_result.feedback if res.eval_result else "")
        self.assertEqual(res.score, 1.0)
        trace = json.loads(Path(res.trace_path).read_text(encoding="utf-8"))
        self.assertGreaterEqual(trace["telemetry"]["compactions"], 1)

        # Verify Task.trigger_ratio overrides Memory and SubagentTool ratio cleanly.
        assert h.active_loop is not None
        self.assertEqual(h.active_loop.memory.trigger_ratio, 0.80)
        h_ratio = Harness(
            model=MockModel([("ok", [])]),
            global_dir=Path(self.tmp_dir) / "global",
            runs_dir=Path(self.tmp_dir) / "runs",
            sandbox=True,
            max_step_retries=0,
            verbose=False,
        )
        h_ratio.run(
            Task(id="ratio_override", instruction="x", max_context_tokens=4096, trigger_ratio=0.55)
        )
        assert h_ratio.active_loop is not None
        self.assertEqual(h_ratio.active_loop.memory.max_context_tokens, 4096)
        self.assertEqual(h_ratio.active_loop.memory.trigger_ratio, 0.55)
        subagent_tool = h_ratio.active_loop.tools.get("subagent")
        if subagent_tool is not None:
            self.assertEqual(subagent_tool.trigger_ratio, 0.55)

        # Negative validation checks on invalid Task context budget / trigger ratio
        for bad_ctx in (0, -1, True, 123.5, "8192"):
            with self.assertRaises(ValueError):
                h.run(Task(id="bad_ctx", instruction="x", max_context_tokens=bad_ctx))  # type: ignore[arg-type]
        for bad_ratio in (0.0, -0.5, 1.5, float("nan"), float("inf"), True, "0.8"):
            with self.assertRaises(ValueError):
                h.run(Task(id="bad_ratio", instruction="x", trigger_ratio=bad_ratio))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
