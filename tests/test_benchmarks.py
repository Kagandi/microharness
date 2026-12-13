import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from benchmarks.mini_swe import (
    MINI_SWE_TASKS,
    create_auth_middleware_task,
    create_circular_serializer_task,
    create_lru_ttl_cache_task,
    create_query_builder_task,
    create_rate_limiter_task,
    get_mini_swe_suite,
)
from benchmarks.runner import run_benchmark_suite
from core.environment import Environment
from core.harness import Harness
from core.model import MockModel
from core.types import EvalResult, RunResult, Task, ToolCall


class TestMiniSWEBenchmarks(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()

    def _create_env(self, files: dict[str, str]) -> Environment:
        ws = Path(self.tmp_dir) / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        logs = Path(self.tmp_dir) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        env = Environment(workspace_dir=ws, logs_dir=logs, cleanup_on_teardown=False)
        env.populate_files(files)
        return env

    def test_all_tasks_fail_initially_as_baseline(self):
        """Invariant: Every benchmark task must fail its baseline unit tests before fixes."""
        for item in MINI_SWE_TASKS:
            task, evaluator = item.task_factory()
            env = self._create_env(task.initial_files)
            res = evaluator.evaluate(env, [])
            self.assertFalse(
                res.passed,
                f"Task '{item.id}' unexpectedly passed before any fix was applied! Must fail baseline.",
            )
            self.assertEqual(res.score, 0.0)

    def test_pristine_evaluator_prevents_cheating(self):
        """Invariant: If an agent deletes or replaces the test file, evaluator restores pristine tests."""
        task, evaluator = create_rate_limiter_task()
        env = self._create_env(task.initial_files)

        # Cheating attempt: Agent overwrites test file with a fake passing test
        env.write_file(
            "tests/test_limiter.py",
            "import unittest\nclass Cheat(unittest.TestCase):\n    def test_cheat(self): pass\n",
        )
        res = evaluator.evaluate(env, [])
        # Evaluator restored pristine tests, so the buggy code still fails!
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)

    def test_rate_limiter_reference_solution(self):
        task, evaluator = create_rate_limiter_task()
        env = self._create_env(task.initial_files)

        # Apply correct fix: continuous float token accumulation
        fixed_code = (
            "import time\n\n"
            "class TokenBucketLimiter:\n"
            "    def __init__(self, capacity: float, refill_rate: float):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_rate = float(refill_rate)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_refill = time.time()\n\n"
            "    def allow_request(self, tokens: float = 1.0) -> bool:\n"
            "        now = time.time()\n"
            "        elapsed = now - self.last_refill\n"
            "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)\n"
            "        self.last_refill = now\n"
            "        if self.tokens >= tokens:\n"
            "            self.tokens -= tokens\n"
            "            return True\n"
            "        return False\n"
        )
        env.write_file("src/limiter.py", fixed_code)
        res = evaluator.evaluate(env, [])
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

    def test_circular_serializer_reference_solution(self):
        task, evaluator = create_circular_serializer_task()
        env = self._create_env(task.initial_files)

        fixed_code = (
            "from __future__ import annotations\n\n"
            "import dataclasses\n"
            "import datetime\n"
            "from typing import Any\n\n"
            "def serialize(obj: Any, _visited: set[int] | None = None) -> Any:\n"
            "    if _visited is None:\n"
            "        _visited = set()\n"
            "    if isinstance(obj, (int, float, str, bool)) or obj is None:\n"
            "        return obj\n"
            "    if isinstance(obj, (datetime.datetime, datetime.date)):\n"
            "        return obj.isoformat()\n"
            "    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):\n"
            "        obj = dataclasses.asdict(obj)\n"
            "    obj_id = id(obj)\n"
            "    if obj_id in _visited:\n"
            "        return {'$ref': '#'}\n"
            "    _visited.add(obj_id)\n"
            "    try:\n"
            "        if isinstance(obj, dict):\n"
            "            return {str(k): serialize(v, _visited.copy()) for k, v in obj.items()}\n"
            "        if isinstance(obj, (list, tuple, set)):\n"
            "            return [serialize(item, _visited.copy()) for item in obj]\n"
            "        if hasattr(obj, '__dict__'):\n"
            "            return {str(k): serialize(v, _visited.copy()) for k, v in obj.__dict__.items()}\n"
            "        return str(obj)\n"
            "    finally:\n"
            "        _visited.discard(obj_id)\n"
        )
        env.write_file("src/serializer.py", fixed_code)
        res = evaluator.evaluate(env, [])
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

    def test_auth_middleware_reference_solution(self):
        task, evaluator = create_auth_middleware_task()
        env = self._create_env(task.initial_files)

        fixed_code = (
            "from __future__ import annotations\n\n"
            "class Request:\n"
            "    def __init__(self, headers: dict[str, str], path: str = '/'):\n"
            "        self.headers = headers\n"
            "        self.path = path\n\n"
            "    def get_header(self, name: str) -> str | None:\n"
            "        target = name.lower()\n"
            "        for k, v in self.headers.items():\n"
            "            if k.lower() == target:\n"
            "                return v\n"
            "        return None\n\n"
            "class AuthMiddleware:\n"
            "    def __init__(self, valid_tokens: set[str]):\n"
            "        self.valid_tokens = valid_tokens\n\n"
            "    def authenticate(self, request: Request) -> tuple[int, str]:\n"
            "        auth_header = request.get_header('Authorization')\n"
            "        if not auth_header:\n"
            "            return 401, 'Missing Authorization header'\n"
            "        parts = auth_header.split()\n"
            "        if len(parts) != 2 or parts[0] != 'Bearer':\n"
            "            return 401, 'Invalid Authorization header format'\n"
            "        token = parts[1]\n"
            "        if token in self.valid_tokens:\n"
            "            return 200, 'Authorized'\n"
            "        return 403, 'Forbidden'\n"
        )
        env.write_file("src/middleware.py", fixed_code)
        res = evaluator.evaluate(env, [])
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

    def test_lru_ttl_cache_reference_solution(self):
        task, evaluator = create_lru_ttl_cache_task()
        env = self._create_env(task.initial_files)

        fixed_code = (
            "from __future__ import annotations\n\n"
            "import time\n"
            "from collections import OrderedDict\n"
            "from typing import Any\n\n"
            "class LRUTTLCache:\n"
            "    def __init__(self, capacity: int, default_ttl: float | None = None):\n"
            "        self.capacity = capacity\n"
            "        self.default_ttl = default_ttl\n"
            "        self.cache: OrderedDict[str, tuple[Any, float | None]] = OrderedDict()\n\n"
            "    def get(self, key: str) -> Any | None:\n"
            "        if key not in self.cache:\n"
            "            return None\n"
            "        val, expiry = self.cache[key]\n"
            "        if expiry is not None and time.time() > expiry:\n"
            "            del self.cache[key]\n"
            "            return None\n"
            "        self.cache.move_to_end(key)\n"
            "        return val\n\n"
            "    def set(self, key: str, value: Any, ttl: float | None = None) -> None:\n"
            "        effective_ttl = ttl if ttl is not None else self.default_ttl\n"
            "        expiry = (time.time() + effective_ttl) if effective_ttl is not None else None\n"
            "        if key in self.cache:\n"
            "            self.cache[key] = (value, expiry)\n"
            "            self.cache.move_to_end(key)\n"
            "            return\n"
            "        if len(self.cache) >= self.capacity:\n"
            "            self.cache.popitem(last=False)\n"
            "        self.cache[key] = (value, expiry)\n"
        )
        env.write_file("src/cache.py", fixed_code)
        res = evaluator.evaluate(env, [])
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

    def test_query_builder_reference_solution(self):
        task, evaluator = create_query_builder_task()
        env = self._create_env(task.initial_files)

        fixed_code = (
            "from __future__ import annotations\n\n"
            "from typing import Any\n\n"
            "class QueryBuilder:\n"
            "    def __init__(self, table: str):\n"
            "        self.table = table\n"
            "        self.conditions_and: list[str] = []\n"
            "        self.conditions_or: list[str] = []\n\n"
            "    def where(self, field: str, op: str, value: Any) -> QueryBuilder:\n"
            "        self.conditions_and.append(self._format_cond(field, op, value))\n"
            "        return self\n\n"
            "    def where_or(self, field: str, op: str, value: Any) -> QueryBuilder:\n"
            "        self.conditions_or.append(self._format_cond(field, op, value))\n"
            "        return self\n\n"
            "    def _format_cond(self, field: str, op: str, value: Any) -> str:\n"
            "        if isinstance(value, str):\n"
            '            escaped = value.replace("\'", "\'\'")\n'
            "            val_str = f\"'{escaped}'\"\n"
            "        elif value is None:\n"
            "            val_str = 'NULL'\n"
            "        else:\n"
            "            val_str = str(value)\n"
            '        return f"{field} {op} {val_str}"\n\n'
            "    def to_sql(self) -> str:\n"
            '        sql = f"SELECT * FROM {self.table}"\n'
            "        if not self.conditions_and and not self.conditions_or:\n"
            "            return sql\n"
            "        parts = []\n"
            "        if self.conditions_or:\n"
            "            or_clause = ' OR '.join(self.conditions_or)\n"
            "            if len(self.conditions_or) > 1 and self.conditions_and:\n"
            "                parts.append(f'({or_clause})')\n"
            "            else:\n"
            "                parts.append(or_clause)\n"
            "        if self.conditions_and:\n"
            "            parts.append(' AND '.join(self.conditions_and))\n"
            "        sql += ' WHERE ' + ' AND '.join(parts)\n"
            "        return sql\n"
        )
        env.write_file("src/query.py", fixed_code)
        res = evaluator.evaluate(env, [])
        self.assertTrue(res.passed)
        self.assertEqual(res.score, 1.0)

    def test_run_benchmark_suite_with_mock_model(self):
        """End-to-end integration test of run_benchmark_suite runner."""
        fixed_limiter = (
            "import time\n\n"
            "class TokenBucketLimiter:\n"
            "    def __init__(self, capacity: float, refill_rate: float):\n"
            "        self.capacity = float(capacity)\n"
            "        self.refill_rate = float(refill_rate)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_refill = time.time()\n\n"
            "    def allow_request(self, tokens: float = 1.0) -> bool:\n"
            "        now = time.time()\n"
            "        elapsed = now - self.last_refill\n"
            "        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)\n"
            "        self.last_refill = now\n"
            "        if self.tokens >= tokens:\n"
            "            self.tokens -= tokens\n"
            "            return True\n"
            "        return False\n"
        )
        script = [
            (
                "Writing fix",
                [
                    ToolCall(
                        id="c1",
                        name="write_file",
                        arguments={"path": "src/limiter.py", "content": fixed_limiter},
                    )
                ],
            ),
            ("Done", []),
        ]
        model = MockModel(script)
        task, evaluator = create_rate_limiter_task()

        def harness_factory(evaluator):
            return Harness(
                model=model,
                evaluator=evaluator,
                runs_dir=self.tmp_dir,
                verbose=False,
            )

        report = run_benchmark_suite(
            harness_factory=harness_factory,
            tasks=[(task, evaluator)],
            suite_name="Test-Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
        )

        self.assertEqual(report.total_tasks, 1)
        self.assertEqual(report.passed_tasks, 1)
        self.assertEqual(report.pass_rate, 100.0)
        self.assertEqual(report.mean_score, 1.0)

        # Verify exported report JSON
        report_file = Path(self.tmp_dir) / "test_mini_swe_report.json"
        self.assertTrue(report_file.is_file())
        data = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertEqual(data["suite_name"], "Test-Mini-SWE")
        self.assertEqual(data["passed_tasks"], 1)

    def test_get_mini_swe_suite_filter(self):
        full_suite = get_mini_swe_suite()
        self.assertEqual(len(full_suite), 5)

        filtered = get_mini_swe_suite(task_filter="rate_limiter")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0][0].id, "mini_swe_rate_limiter")

    def test_benchmark_suite_resume_skips_passed_tasks(self):
        """Invariant: When resume=True, tasks already passed in report JSON are skipped."""
        from unittest.mock import MagicMock

        from core.types import RunResult

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        report_file = Path(self.tmp_dir) / "mini_swe_report.json"
        initial_report_data = {
            "suite_name": "Mini-SWE",
            "total_tasks": 2,
            "passed_tasks": 1,
            "pass_rate": 50.0,
            "mean_score": 0.5,
            "total_duration_s": 10.0,
            "tasks": [
                {
                    "task_id": task1.id,
                    "passed": True,
                    "score": 1.0,
                    "total_steps": 2,
                    "duration_s": 5.0,
                    "finish_reason": "completed",
                    "trace_path": "/path/trace.json",
                    "workspace_path": "/path/ws",
                    "patch_path": None,
                    "feedback": "Passed",
                },
                {
                    "task_id": task2.id,
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 1,
                    "duration_s": 5.0,
                    "finish_reason": "rate_limited",
                    "trace_path": "/path2/trace.json",
                    "workspace_path": "/path2/ws",
                    "patch_path": None,
                    "feedback": "Rate limited",
                },
            ],
        }
        report_file.write_text(json.dumps(initial_report_data), encoding="utf-8")

        mock_harness = MagicMock()
        mock_harness.run.return_value = RunResult(
            task_id=task2.id,
            passed=True,
            score=1.0,
            total_steps=3,
            duration_s=4.0,
            finish_reason="completed",
            trace_path="/new/trace.json",
            workspace_path="/new/ws",
        )
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )

        self.assertEqual(factory.call_count, 1)
        mock_harness.run.assert_called_once_with(task2)
        self.assertEqual(report.total_tasks, 2)
        self.assertEqual(report.passed_tasks, 2)
        self.assertEqual(report.pass_rate, 100.0)

    def test_benchmark_suite_halts_on_rate_limit(self):
        """Invariant: If a task encounters finish_reason='rate_limited', runner halts remaining tasks."""
        from unittest.mock import MagicMock

        from core.types import RunResult

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        mock_harness = MagicMock()
        mock_harness.run.return_value = RunResult(
            task_id=task1.id,
            passed=False,
            score=0.0,
            total_steps=1,
            duration_s=2.0,
            finish_reason="rate_limited",
            trace_path="",
            workspace_path="",
        )
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
        )

        self.assertEqual(factory.call_count, 1)
        self.assertEqual(len(report.tasks), 1)
        self.assertEqual(report.tasks[0].finish_reason, "rate_limited")

    def test_benchmark_suite_resume_reruns_error_and_preserves_failed_completed_tasks(self):
        """Invariant: resume re-runs tasks with finish_reason='error' or 'rate_limited'

        while retaining tasks that completed evaluation even if the agent failed (passed=False).
        """
        from unittest.mock import MagicMock

        from core.types import RunResult

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        task3, eval3 = create_auth_middleware_task()
        task4, eval4 = create_lru_ttl_cache_task()

        report_file = Path(self.tmp_dir) / "mini_swe_report.json"
        initial_report_data = {
            "suite_name": "Mini-SWE",
            "total_tasks": 4,
            "passed_tasks": 0,
            "pass_rate": 0.0,
            "mean_score": 0.125,
            "total_duration_s": 25.0,
            "tasks": [
                {
                    "task_id": task1.id,
                    "passed": False,
                    "score": 0.5,
                    "total_steps": 10,
                    "duration_s": 15.0,
                    "finish_reason": "max_steps_exceeded",
                    "trace_path": "/t1/trace.json",
                    "workspace_path": "/t1/ws",
                    "patch_path": None,
                    "feedback": "Failed tests",
                },
                {
                    "task_id": task2.id,
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 0,
                    "duration_s": 1.0,
                    "finish_reason": "error",
                    "trace_path": "/t2/trace.json",
                    "workspace_path": "/t2/ws",
                    "patch_path": None,
                    "feedback": "Runtime error",
                },
                {
                    "task_id": task3.id,
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 2,
                    "duration_s": 4.0,
                    "finish_reason": "rate_limited",
                    "trace_path": "/t3/trace.json",
                    "workspace_path": "/t3/ws",
                    "patch_path": None,
                    "feedback": "429 Too Many Requests",
                },
                {
                    "task_id": task4.id,
                    "passed": True,
                    "score": 1.0,
                    "total_steps": 5,
                    "duration_s": 5.0,
                    "finish_reason": "completed",
                    "trace_path": "/t4/trace.json",
                    "workspace_path": "/t4/ws",
                    "patch_path": None,
                    "feedback": "Passed all tests",
                },
            ],
        }
        report_file.write_text(json.dumps(initial_report_data), encoding="utf-8")

        mock_harness = MagicMock()

        def fake_run(t):
            return RunResult(
                task_id=t.id,
                passed=True,
                score=1.0,
                total_steps=4,
                duration_s=3.0,
                finish_reason="completed",
                trace_path=f"/{t.id}/trace.json",
                workspace_path=f"/{t.id}/ws",
            )

        mock_harness.run.side_effect = fake_run
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3), (task4, eval4)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )

        # Only task2 (error) and task3 (rate_limited) should be executed
        self.assertEqual(factory.call_count, 2)
        executed_task_ids = [call.args[0].id for call in mock_harness.run.call_args_list]
        self.assertEqual(executed_task_ids, [task2.id, task3.id])

        # Task 1 retained its non-passing score and max_steps_exceeded reason
        t1_rep = next(t for t in report.tasks if t.task_id == task1.id)
        self.assertFalse(t1_rep.passed)
        self.assertEqual(t1_rep.score, 0.5)
        self.assertEqual(t1_rep.finish_reason, "max_steps_exceeded")

        # Task 4 retained its passing score and completed reason
        t4_rep = next(t for t in report.tasks if t.task_id == task4.id)
        self.assertTrue(t4_rep.passed)
        self.assertEqual(t4_rep.score, 1.0)
        self.assertEqual(t4_rep.finish_reason, "completed")

        # Task 2 and 3 have the new successful runs
        t2_rep = next(t for t in report.tasks if t.task_id == task2.id)
        self.assertTrue(t2_rep.passed)
        t3_rep = next(t for t in report.tasks if t.task_id == task3.id)
        self.assertTrue(t3_rep.passed)

    def test_benchmark_suite_resume_reruns_environment_error_even_with_steps(self):
        """Invariant: resume re-runs tasks with finish_reason='environment_error' even when total_steps > 0, while retaining doom_loop."""
        from unittest.mock import MagicMock

        from core.types import ENVIRONMENT_ERROR, RunResult

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        report_file = Path(self.tmp_dir) / "mini_swe_report.json"
        initial_report_data = {
            "suite_name": "Mini-SWE",
            "total_tasks": 2,
            "passed_tasks": 0,
            "pass_rate": 0.0,
            "mean_score": 0.0,
            "total_duration_s": 20.0,
            "tasks": [
                {
                    "task_id": task1.id,
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 17,
                    "duration_s": 12.0,
                    "finish_reason": ENVIRONMENT_ERROR,
                    "trace_path": "/t1/trace.json",
                    "workspace_path": "/t1/ws",
                    "patch_path": None,
                    "feedback": "Container stopped",
                },
                {
                    "task_id": task2.id,
                    "passed": False,
                    "score": 0.0,
                    "total_steps": 10,
                    "duration_s": 8.0,
                    "finish_reason": "doom_loop",
                    "trace_path": "/t2/trace.json",
                    "workspace_path": "/t2/ws",
                    "patch_path": None,
                    "feedback": "Repeated loop",
                },
            ],
        }
        report_file.write_text(json.dumps(initial_report_data), encoding="utf-8")

        mock_harness = MagicMock()
        mock_harness.run.side_effect = lambda t: RunResult(
            task_id=t.id,
            passed=True,
            score=1.0,
            total_steps=5,
            duration_s=4.0,
            finish_reason="completed",
            trace_path=f"/{t.id}/trace.json",
            workspace_path=f"/{t.id}/ws",
        )
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )

        self.assertEqual(factory.call_count, 1)
        self.assertEqual([call.args[0].id for call in mock_harness.run.call_args_list], [task1.id])
        t1_rep = next(t for t in report.tasks if t.task_id == task1.id)
        t2_rep = next(t for t in report.tasks if t.task_id == task2.id)
        self.assertTrue(t1_rep.passed)
        self.assertEqual(t1_rep.finish_reason, "completed")
        self.assertFalse(t2_rep.passed)
        self.assertEqual(t2_rep.finish_reason, "doom_loop")

    def test_benchmark_report_token_aggregation_and_scorecard(self):
        """Invariant: BenchmarkReport computes aggregate token usage, cache hit rate, and displays them in scorecard."""
        from benchmarks.runner import TaskReport, _build_report

        t1 = TaskReport(
            task_id="task_1",
            passed=True,
            score=1.0,
            total_steps=5,
            duration_s=10.0,
            finish_reason="completed",
            trace_path="trace1.json",
            workspace_path="/ws1",
            prompt_tokens=1000,
            completion_tokens=100,
            cached_tokens=800,
            cache_hit_rate_pct=80.0,
            rate_limit_wait_s=12.5,
        )
        t2 = TaskReport(
            task_id="task_2",
            passed=False,
            score=0.5,
            total_steps=8,
            duration_s=15.0,
            finish_reason="max_steps_exceeded",
            trace_path="trace2.json",
            workspace_path="/ws2",
            prompt_tokens=2000,
            completion_tokens=200,
            cached_tokens=1000,
            cache_hit_rate_pct=50.0,
            rate_limit_wait_s=0.0,
        )

        report = _build_report(
            suite_name="Mini-SWE",
            total_tasks=2,
            task_reports=[t1, t2],
            duration_s=25.0,
        )

        self.assertEqual(report.total_prompt_tokens, 3000)
        self.assertEqual(report.total_completion_tokens, 300)
        self.assertEqual(report.total_cached_tokens, 1800)
        # 1800 / 3000 = 60.0%
        self.assertEqual(report.cache_hit_rate_pct, 60.0)
        self.assertEqual(report.total_rate_limit_wait_s, 12.5)

        # Verify print_scorecard output contains the tokens data, hit rate, and rate-limit wait
        import io
        from contextlib import redirect_stdout

        captured = io.StringIO()
        with redirect_stdout(captured):
            report.print_scorecard()

        scorecard = captured.getvalue()
        self.assertIn("MINI-SWE BENCHMARK SCORECARD", scorecard)
        self.assertIn("RL Wait", scorecard)
        self.assertIn("12.5s", scorecard)
        self.assertIn("(Throttled: 12.5s)", scorecard)
        self.assertIn("1,000 / 100", scorecard)
        self.assertIn("80.0%", scorecard)
        self.assertIn("2,000 / 200", scorecard)
        self.assertIn("50.0%", scorecard)
        self.assertIn("Tokens: 3,000 in (1,800 cached - 60.0% hit rate) | 300 out", scorecard)

    def test_runner_synthesizes_error_row_on_raised_exception(self):
        """Invariant: When harness.run raises an exception, runner synthesizes an error row, halts, and preserves retained tasks."""
        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        task3, eval3 = create_auth_middleware_task()

        report_file = Path(self.tmp_dir) / "mini_swe_report.json"
        # Task 3 was retained in a previous run
        initial_report = {
            "suite_name": "Mini-SWE",
            "total_tasks": 3,
            "tasks": [
                {
                    "task_id": task3.id,
                    "passed": True,
                    "score": 1.0,
                    "total_steps": 3,
                    "duration_s": 2.0,
                    "finish_reason": "completed",
                    "feedback": "Passed",
                }
            ],
        }
        report_file.write_text(json.dumps(initial_report), encoding="utf-8")

        mock_harness = MagicMock()

        def fake_run(t):
            if t.id == task1.id:
                return RunResult(
                    task_id=t.id,
                    passed=True,
                    score=1.0,
                    total_steps=2,
                    duration_s=1.0,
                    finish_reason="completed",
                    trace_path="",
                    workspace_path="",
                )
            if t.id == task2.id:
                raise RuntimeError("Docker daemon connection failed")
            return RunResult(
                task_id=t.id,
                passed=True,
                score=1.0,
                total_steps=1,
                duration_s=1.0,
                finish_reason="completed",
                trace_path="",
                workspace_path="",
            )

        mock_harness.run.side_effect = fake_run
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )

        # 3 tasks in report: task1 (passed), task2 (synthesized error), task3 (preserved retained)
        self.assertEqual(len(report.tasks), 3)

        t1_rep = next(t for t in report.tasks if t.task_id == task1.id)
        self.assertTrue(t1_rep.passed)
        self.assertEqual(t1_rep.finish_reason, "completed")

        t2_rep = next(t for t in report.tasks if t.task_id == task2.id)
        self.assertFalse(t2_rep.passed)
        self.assertEqual(t2_rep.finish_reason, "error")
        self.assertIn("Docker daemon connection failed", t2_rep.feedback)

        t3_rep = next(t for t in report.tasks if t.task_id == task3.id)
        self.assertTrue(t3_rep.passed)
        self.assertEqual(t3_rep.finish_reason, "completed")

        # Verify disk report was updated with all 3 tasks
        saved_data = json.loads(report_file.read_text(encoding="utf-8"))
        saved_ids = [t["task_id"] for t in saved_data["tasks"]]
        self.assertEqual(saved_ids, [task1.id, task2.id, task3.id])

    def test_runner_resume_skips_malformed_rows_gracefully(self):
        """Invariant: Malformed resume rows (missing/whitespace task_id, non-dict) placed before,

        between, and after valid rows do not discard or corrupt valid retained tasks.
        """
        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        task3, eval3 = create_rate_limiter_task()
        task3.id = "rate_limiter_retained"

        report_file = Path(self.tmp_dir) / "mini_swe_report.json"
        initial_report = {
            "suite_name": "Mini-SWE",
            "total_tasks": 3,
            "tasks": [
                # 1. Malformed row BEFORE valid task1: missing task_id
                {
                    "passed": True,
                    "score": 1.0,
                    "finish_reason": "completed",
                },
                # 2. Malformed row BEFORE valid task1: whitespace-only task_id
                {
                    "task_id": "   ",
                    "passed": True,
                    "score": 1.0,
                    "finish_reason": "completed",
                },
                # 3. Malformed entry BEFORE valid task1: not a dict
                "not_a_dictionary_entry",
                # 4. Valid row for task1
                {
                    "task_id": task1.id,
                    "passed": True,
                    "score": 1.0,
                    "total_steps": 3,
                    "duration_s": 2.0,
                    "finish_reason": "completed",
                },
                # 5. Malformed row BETWEEN valid task1 and task3: missing task_id
                {
                    "score": 0.0,
                    "finish_reason": "error",
                },
                # 6. Valid row for task3
                {
                    "task_id": task3.id,
                    "passed": True,
                    "score": 1.0,
                    "total_steps": 2,
                    "duration_s": 1.5,
                    "finish_reason": "completed",
                },
                # 7. Malformed row AFTER valid task3: empty task_id
                {
                    "task_id": "",
                    "passed": False,
                },
            ],
        }
        report_file.write_text(json.dumps(initial_report), encoding="utf-8")

        mock_harness = MagicMock()
        mock_harness.run.return_value = RunResult(
            task_id=task2.id,
            passed=True,
            score=1.0,
            total_steps=1,
            duration_s=1.0,
            finish_reason="completed",
            trace_path="",
            workspace_path="",
        )
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )

        # Invariant 1: Both task1 and task3 are retained from previous run.
        # Malformed rows before, between, and after them are skipped without aborting.
        # Only task2 is executed (factory.call_count == 1).
        self.assertEqual(factory.call_count, 1)
        called_ids = [call[0][0].id for call in mock_harness.run.call_args_list]
        self.assertEqual(called_ids, [task2.id])

        t1_rep = next(t for t in report.tasks if t.task_id == task1.id)
        self.assertTrue(t1_rep.passed)
        self.assertEqual(t1_rep.total_steps, 3)

        t3_rep = next(t for t in report.tasks if t.task_id == task3.id)
        self.assertTrue(t3_rep.passed)
        self.assertEqual(t3_rep.total_steps, 2)

    def test_run_benchmark_suite_delta_rate_limit_wait_with_shared_accumulating_model(self):
        """Invariant: Benchmark runner computes per-task rate limit wait deltas (30/60/90)

        across shared-model tasks and aggregates total non-cumulatively (180.0, NOT cumulative 300.0).
        """
        task1 = Task(id="task_1", instruction="Run task 1")
        task2 = Task(id="task_2", instruction="Run task 2")
        task3 = Task(id="task_3", instruction="Run task 3")

        class SharedAccumulatingModel(MockModel):
            def __init__(self):
                super().__init__([("Done", [])])
                self.total_rate_limit_wait_s = 0.0
                self.current_task_id = "task_1"

            def generate(self, messages, tools=None):
                if self.current_task_id == "task_1":
                    self.total_rate_limit_wait_s += 30.0
                elif self.current_task_id == "task_2":
                    self.total_rate_limit_wait_s += 60.0
                elif self.current_task_id == "task_3":
                    self.total_rate_limit_wait_s += 90.0
                return super().generate(messages, tools)

        shared_model = SharedAccumulatingModel()

        def make_harness(evaluator):
            h = Harness(model=shared_model, runs_dir=self.tmp_dir, verbose=False)
            orig_run = h.run

            def wrapped_run(task):
                shared_model.current_task_id = task.id
                shared_model._step_idx = 0
                return orig_run(task)

            h.run = wrapped_run
            return h

        class DummyEvaluator:
            def evaluate(self, env, steps):
                return EvalResult(passed=True, score=1.0)

        dummy_eval = DummyEvaluator()
        report = run_benchmark_suite(
            harness_factory=make_harness,
            tasks=[(task1, dummy_eval), (task2, dummy_eval), (task3, dummy_eval)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
        )

        # Invariants: Per-task deltas must be 30, 60, 90, NOT cumulative 30, 90, 180
        self.assertEqual(report.tasks[0].rate_limit_wait_s, 30.0)
        self.assertEqual(report.tasks[1].rate_limit_wait_s, 60.0)
        self.assertEqual(report.tasks[2].rate_limit_wait_s, 90.0)
        # Total wait across tasks is 180.0, NOT cumulative 300.0 (30 + 90 + 180)
        self.assertEqual(report.total_rate_limit_wait_s, 180.0)
        self.assertEqual(shared_model.total_rate_limit_wait_s, 180.0)

    def test_run_benchmark_suite_propagates_rate_limit_wait_s(self):
        """Invariant: run_benchmark_suite propagates RunResult rate_limit_wait_s to TaskReport and aggregates total."""
        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        mock_harness = MagicMock()
        mock_harness.run.side_effect = [
            RunResult(
                task_id=task1.id,
                passed=True,
                score=1.0,
                total_steps=2,
                duration_s=5.0,
                finish_reason="completed",
                trace_path="",
                workspace_path="",
                rate_limit_wait_s=7.5,
            ),
            RunResult(
                task_id=task2.id,
                passed=True,
                score=1.0,
                total_steps=2,
                duration_s=6.0,
                finish_reason="completed",
                trace_path="",
                workspace_path="",
                rate_limit_wait_s=3.5,
            ),
        ]
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
        )

        self.assertEqual(report.tasks[0].rate_limit_wait_s, 7.5)
        self.assertEqual(report.tasks[1].rate_limit_wait_s, 3.5)
        self.assertEqual(report.total_rate_limit_wait_s, 11.0)

    def test_benchmark_report_to_markdown_and_file_generation(self):
        """Invariant: BenchmarkReport.to_markdown generates formatted markdown and runner saves both .json and .md files."""
        task1, eval1 = create_rate_limiter_task()

        mock_harness = MagicMock()
        mock_harness.run.return_value = RunResult(
            task_id=task1.id,
            passed=True,
            score=1.0,
            total_steps=5,
            duration_s=10.0,
            finish_reason="completed",
            trace_path="trace1.json",
            workspace_path="",
            prompt_tokens=1500,
            completion_tokens=120,
            cached_tokens=1000,
            cache_hit_rate_pct=66.7,
            rate_limit_wait_s=2.5,
        )
        factory = MagicMock(return_value=mock_harness)

        report = run_benchmark_suite(
            harness_factory=factory,
            tasks=[(task1, eval1)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            config={"model": "test-model", "provider": "deepseek"},
        )

        md = report.to_markdown()
        self.assertIn("# Mini-SWE Benchmark Report", md)
        self.assertIn("- **Pass Rate:** 1/1 (100.0%)", md)
        self.assertIn("- **Input Tokens:** 1,500", md)
        self.assertIn("- **Cached Tokens:** 1,000 (66.7% hit rate)", md)
        self.assertIn("- **Total Rate Limit Wait:** 2.5s", md)
        self.assertIn(
            "| `mini_swe_rate_limiter` | PASSED ✅ | 1.00 | 5 | 10.0s | 2.5s | 1,500 / 120 | 66.7% | `trace1.json` |",
            md,
        )

        # Invariant: both json and md files are written to output_dir
        json_file = Path(self.tmp_dir) / "mini_swe_report.json"
        md_file = Path(self.tmp_dir) / "mini_swe_report.md"
        self.assertTrue(json_file.is_file())
        self.assertTrue(md_file.is_file())
        self.assertEqual(md_file.read_text(encoding="utf-8"), md)

    def test_get_mini_swe_suite_supports_comma_separated_task_filter(self):
        """Invariant: comma-separated --task filters select multiple tasks and reject unknown IDs."""
        from benchmarks.runner import parse_task_filters

        self.assertEqual(parse_task_filters(None), [])
        self.assertEqual(parse_task_filters(" , , "), [])
        self.assertEqual(
            parse_task_filters(" Rate_Limiter , query_builder "), ["rate_limiter", "query_builder"]
        )

        filtered = get_mini_swe_suite(task_filter="rate_limiter, mini_swe_query_builder")
        self.assertEqual(
            [t.id for t, _ in filtered], ["mini_swe_rate_limiter", "mini_swe_query_builder"]
        )

        empty_match = get_mini_swe_suite(task_filter="nonexistent_task_id")
        self.assertEqual(empty_match, [])

        all_tasks = get_mini_swe_suite(task_filter=" , ")
        self.assertEqual(len(all_tasks), len(MINI_SWE_TASKS))

    def test_split_task_filters_and_exclusions(self):
        """Invariant: !term and -term exclude matching tasks across mini-swe suites."""
        from benchmarks.runner import split_task_filters

        self.assertEqual(
            split_task_filters("!narwhals, -textual, bandit"), (["bandit"], ["narwhals", "textual"])
        )
        self.assertEqual(split_task_filters("!, -"), ([], []))

        excluded = get_mini_swe_suite(task_filter="!rate_limiter, -query_builder")
        self.assertEqual(
            [t.id for t, _ in excluded],
            ["mini_swe_circular_serializer", "mini_swe_auth_middleware", "mini_swe_lru_ttl_cache"],
        )

    def test_benchmark_report_propagates_and_renders_total_cost_usd(self):
        """Invariant: BenchmarkReport aggregates RunResult total_cost_usd and renders Cost in scorecard, markdown, and JSON."""
        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        mock_harness = MagicMock()
        mock_harness.run.side_effect = [
            RunResult(
                task_id=task1.id,
                passed=True,
                score=1.0,
                total_steps=3,
                duration_s=4.0,
                finish_reason="completed",
                trace_path="t1/trace.json",
                workspace_path="/ws1",
                prompt_tokens=1000,
                completion_tokens=100,
                cached_tokens=800,
                cache_hit_rate_pct=80.0,
                total_cost_usd=0.0285,
            ),
            RunResult(
                task_id=task2.id,
                passed=False,
                score=0.5,
                total_steps=5,
                duration_s=8.0,
                finish_reason="rate_limited",
                trace_path="t2/trace.json",
                workspace_path="/ws2",
                prompt_tokens=500,
                completion_tokens=50,
                cached_tokens=0,
                cache_hit_rate_pct=0.0,
                total_cost_usd=None,
            ),
        ]

        report = run_benchmark_suite(
            harness_factory=MagicMock(return_value=mock_harness),
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
        )

        self.assertEqual(report.total_cost_usd, 0.0285)
        self.assertEqual(report.tasks[0].total_cost_usd, 0.0285)
        self.assertIsNone(report.tasks[1].total_cost_usd)

        saved = json.loads(
            (Path(self.tmp_dir) / "mini_swe_report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(saved["total_cost_usd"], 0.0285)
        self.assertEqual(saved["tasks"][0]["total_cost_usd"], 0.0285)
        self.assertIsNone(saved["tasks"][1]["total_cost_usd"])

        md = report.to_markdown()
        self.assertIn("- **Total Cost:** $0.0285", md)
        self.assertIn(
            f"| `{task1.id}` | PASSED ✅ | 1.00 | 3 | 4.0s | - | 1,000 / 100 | 80.0% | $0.0285 | `trace.json` |",
            md,
        )
        self.assertIn(
            f"| `{task2.id}` | FAILED ❌ | 0.50 | 5 | 8.0s | - | 500 / 50 | 0.0% | - | `trace.json` |",
            md,
        )

        import io
        from contextlib import redirect_stdout

        captured = io.StringIO()
        with redirect_stdout(captured):
            report.print_scorecard()
        scorecard = captured.getvalue()
        self.assertIn("Cost", scorecard)
        self.assertIn("$0.0285", scorecard)
        self.assertIn("Cost: $0.0285", scorecard)

        # Resume preserves reported task cost without recomputing from scratch.
        mock_harness2 = MagicMock()
        mock_harness2.run.return_value = RunResult(
            task_id=task2.id,
            passed=True,
            score=1.0,
            total_steps=4,
            duration_s=5.0,
            finish_reason="completed",
            trace_path="t2/trace.json",
            workspace_path="/ws2",
            total_cost_usd=0.0115,
        )
        resumed = run_benchmark_suite(
            harness_factory=MagicMock(return_value=mock_harness2),
            tasks=[(task1, eval1), (task2, eval2)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
        )
        self.assertEqual(resumed.tasks[0].total_cost_usd, 0.0285)
        self.assertEqual(resumed.tasks[1].total_cost_usd, 0.0115)
        self.assertEqual(resumed.total_cost_usd, 0.04)

    def test_repeat_computes_pass_at_k_and_pass_pow_k_and_resumes_by_attempt(self):
        """Invariant: --repeat expands trials deterministically, computes pass@k / pass^k, and resumes per (task_id, attempt)."""
        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        task3, eval3 = create_auth_middleware_task()

        # Sequence per task (repeat=3):
        # task1: False, True, False (pass@3 hit, pass^3 miss)
        # task2: True, True, True    (pass@3 hit, pass^3 hit)
        # task3: False, False, error (both miss; attempt 3 errored -> rerun on resume)
        outcomes: list[tuple[bool, str, float]] = [
            (False, "completed", 0.0),
            (True, "completed", 1.0),
            (False, "completed", 0.5),
            (True, "completed", 1.0),
            (True, "completed", 1.0),
            (True, "completed", 1.0),
            (False, "completed", 0.0),
            (False, "completed", 0.0),
            (False, "error", 0.0),
        ]
        call_idx = 0

        class SeqHarness:
            def run(self, task: Task) -> RunResult:
                nonlocal call_idx
                passed, reason, score = outcomes[call_idx]
                call_idx += 1
                return RunResult(
                    task_id=task.id,
                    passed=passed,
                    score=score,
                    total_steps=0 if reason == "error" else 2,
                    duration_s=1.0,
                    finish_reason=reason,
                    trace_path=f"{task.id}_{call_idx}.json",
                    workspace_path="",
                    total_cost_usd=0.01,
                )

        report = run_benchmark_suite(
            harness_factory=lambda _ev: SeqHarness(),
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            repeat=3,
        )

        self.assertEqual(report.repeat, 3)
        self.assertEqual(report.unique_tasks, 3)
        self.assertEqual(report.total_tasks, 9)
        self.assertEqual(report.passed_tasks, 4)
        self.assertEqual(report.pass_at_k, 66.67)
        self.assertEqual(report.pass_pow_k, 33.33)
        self.assertEqual(
            [(t.task_id, t.attempt) for t in report.tasks],
            [
                (task1.id, 1),
                (task1.id, 2),
                (task1.id, 3),
                (task2.id, 1),
                (task2.id, 2),
                (task2.id, 3),
                (task3.id, 1),
                (task3.id, 2),
                (task3.id, 3),
            ],
        )
        md = report.to_markdown()
        self.assertIn("- **Repeats:** 3 attempt(s) x 3 task(s)", md)
        self.assertIn("- **pass@3:** 66.7%", md)
        self.assertIn("- **pass^3:** 33.3%", md)
        self.assertIn("| Task ID | Attempt | Status |", md)

        # Resume should ONLY rerun (task3, attempt=3) which had finish_reason="error".
        rerun_targets: list[str] = []

        class ResumeHarness:
            def run(self, task: Task) -> RunResult:
                rerun_targets.append(task.id)
                return RunResult(
                    task_id=task.id,
                    passed=True,
                    score=1.0,
                    total_steps=3,
                    duration_s=1.0,
                    finish_reason="completed",
                    trace_path="resumed.json",
                    workspace_path="",
                    total_cost_usd=0.02,
                )

        resumed = run_benchmark_suite(
            harness_factory=lambda _ev: ResumeHarness(),
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            resume=True,
            repeat=3,
        )
        self.assertEqual(rerun_targets, [task3.id])
        self.assertEqual(resumed.passed_tasks, 5)
        self.assertEqual(resumed.pass_at_k, 100.0)
        self.assertEqual(resumed.pass_pow_k, 33.33)

    def test_parallel_jobs_runs_concurrently_and_preserves_deterministic_order(self):
        """Invariant: jobs > 1 executes trials concurrently, isolates Task copies, and orders output deterministically."""
        import threading

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        task3, eval3 = create_auth_middleware_task()

        barrier = threading.Barrier(3, timeout=3.0)

        class ConcurrentHarness:
            def run(self, task: Task) -> RunResult:
                # Proves all 3 run concurrently; sequential execution would BrokenBarrierError.
                barrier.wait()
                # Mutating isolated task copy must not affect siblings.
                task.initial_files["mutated.txt"] = "x"
                return RunResult(
                    task_id=task.id,
                    passed=True,
                    score=1.0,
                    total_steps=1,
                    duration_s=0.1,
                    finish_reason="completed",
                    trace_path=f"{task.id}.json",
                    workspace_path="",
                    total_cost_usd=0.005,
                )

        report = run_benchmark_suite(
            harness_factory=lambda _ev: ConcurrentHarness(),
            tasks=[(task1, eval1), (task2, eval2), (task3, eval3)],
            suite_name="Mini-SWE",
            output_dir=self.tmp_dir,
            verbose=False,
            jobs=3,
        )

        self.assertEqual([t.task_id for t in report.tasks], [task1.id, task2.id, task3.id])
        self.assertEqual(report.passed_tasks, 3)
        self.assertEqual(report.total_cost_usd, 0.015)
        self.assertNotIn("mutated.txt", task1.initial_files)

    def test_runner_and_cli_reject_invalid_jobs_and_repeat_values(self):
        """Invariant: non-positive or boolean jobs/repeat values raise ValueError instead of silent fallback."""
        from main import _build_arg_parser, _resolve_benchmark_jobs_and_repeat, _resolve_cli_context

        task1, eval1 = create_rate_limiter_task()
        for bad in (0, -2, True, False):
            with self.subTest(bad_jobs=bad):
                with self.assertRaises(ValueError):
                    run_benchmark_suite(
                        harness_factory=lambda _e: MagicMock(),
                        tasks=[(task1, eval1)],
                        verbose=False,
                        jobs=bad,  # type: ignore[arg-type]
                    )
            with self.subTest(bad_repeat=bad):
                with self.assertRaises(ValueError):
                    run_benchmark_suite(
                        harness_factory=lambda _e: MagicMock(),
                        tasks=[(task1, eval1)],
                        verbose=False,
                        repeat=bad,  # type: ignore[arg-type]
                    )

        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--benchmark",
                "mini-swe",
                "--jobs",
                "4",
                "--repeat",
                "3",
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        ctx = _resolve_cli_context(args)
        self.assertEqual(_resolve_benchmark_jobs_and_repeat(ctx), (4, 3))

    def test_cli_parallel_jobs_and_repeat_wire_isolated_factory_arguments(self):
        """Invariant: _run_mini_swe forwards jobs/repeat, builds isolated non-verbose harnesses when jobs > 1, and warns if model_spec is absent."""
        import contextlib
        import dataclasses
        import io
        from unittest.mock import patch

        from main import CliContext, _build_arg_parser, _resolve_cli_context, _run_mini_swe

        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--benchmark",
                "mini-swe",
                "--task",
                "rate_limiter",
                "--jobs",
                "3",
                "--repeat",
                "2",
                "--dir",
                self.tmp_dir,
                "--global-dir",
                self.tmp_dir,
            ]
        )
        ctx = _resolve_cli_context(args)
        captured_calls: list[dict] = []
        harness_kwargs: list[dict] = []
        stderr_buf = io.StringIO()

        def fake_suite(**kwargs):
            captured_calls.append(kwargs)
            kwargs["harness_factory"](MagicMock())

        with (
            patch("benchmarks.runner.run_benchmark_suite", side_effect=fake_suite),
            patch.object(
                CliContext,
                "harness",
                side_effect=lambda *a, **kw: harness_kwargs.append(kw) or MagicMock(),
            ),
            contextlib.redirect_stderr(stderr_buf),
        ):
            _run_mini_swe(ctx)

        if ctx.model_spec is None:
            self.assertIn("Model isolation requires model_spec", stderr_buf.getvalue())
        else:
            self.assertEqual(stderr_buf.getvalue(), "")
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["jobs"], 3)
        self.assertEqual(captured_calls[0]["repeat"], 2)
        self.assertEqual(captured_calls[0]["config"]["jobs"], 3)
        self.assertEqual(captured_calls[0]["config"]["repeat"], 2)
        self.assertEqual(len(harness_kwargs), 1)
        self.assertFalse(harness_kwargs[0]["include_workspace"])
        self.assertTrue(harness_kwargs[0]["isolate_model"])
        self.assertFalse(harness_kwargs[0]["verbose_override"])

        # Explicitly removing model_spec must emit the isolation warning.
        stderr_no_spec = io.StringIO()
        ctx_no_spec = dataclasses.replace(ctx, model_spec=None)
        with (
            patch("benchmarks.runner.run_benchmark_suite", side_effect=fake_suite),
            patch.object(CliContext, "harness", return_value=MagicMock()),
            contextlib.redirect_stderr(stderr_no_spec),
        ):
            _run_mini_swe(ctx_no_spec)
        self.assertIn("Model isolation requires model_spec", stderr_no_spec.getvalue())

    def test_expand_trials_and_trial_spec_immutability(self):
        """Invariant: _expand_trials emits frozen TrialSpec items in deterministic slot/attempt order."""
        from dataclasses import FrozenInstanceError

        from benchmarks.runner import TrialSpec, _expand_trials

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()

        self.assertEqual(_expand_trials([], repeat=2), [])

        trials = _expand_trials([(task1, eval1), (task2, eval2)], repeat=3)
        self.assertEqual(len(trials), 6)
        self.assertTrue(all(isinstance(item, TrialSpec) for item in trials))
        self.assertEqual(
            [(t.slot, t.task.id, t.attempt) for t in trials],
            [
                (0, task1.id, 1),
                (1, task1.id, 2),
                (2, task1.id, 3),
                (3, task2.id, 1),
                (4, task2.id, 2),
                (5, task2.id, 3),
            ],
        )
        with self.assertRaises(FrozenInstanceError):
            trials[0].slot = 99  # type: ignore[misc]

        for bad_repeat in (0, -1, True, False):
            with self.subTest(bad_repeat=bad_repeat):
                with self.assertRaises(ValueError):
                    _expand_trials([(task1, eval1)], repeat=bad_repeat)  # type: ignore[arg-type]

    def test_is_retriable_error_trial_filtering(self):
        """Invariant: _is_retriable_error_trial retries error/rate_limited/zero-step fails and retains passed or completed fails."""
        from benchmarks.runner import _is_retriable_error_trial

        # Retained cases (False)
        self.assertFalse(
            _is_retriable_error_trial(
                {"task_id": "t1", "passed": True, "total_steps": 0, "finish_reason": "error"}
            )
        )
        self.assertFalse(
            _is_retriable_error_trial(
                {
                    "task_id": "t2",
                    "passed": False,
                    "total_steps": 8,
                    "finish_reason": "max_steps_exceeded",
                }
            )
        )
        self.assertFalse(
            _is_retriable_error_trial(
                {"task_id": "t3", "passed": False, "total_steps": 5, "finish_reason": "doom_loop"}
            )
        )

        # Retriable cases (True)
        for reason in ("error", "environment_error", "rate_limited"):
            with self.subTest(reason=reason):
                self.assertTrue(
                    _is_retriable_error_trial(
                        {
                            "task_id": "t_err",
                            "passed": False,
                            "total_steps": 4,
                            "finish_reason": reason,
                        }
                    )
                )
        self.assertTrue(
            _is_retriable_error_trial(
                {
                    "task_id": "t_zero",
                    "passed": False,
                    "total_steps": 0,
                    "finish_reason": "completed",
                }
            )
        )

    def test_task_report_from_dict_hydration_and_validation(self):
        """Invariant: _task_report_from_dict hydrates defaults, escalation/subagent telemetry, and rejects blank task_id."""
        from benchmarks.runner import _task_report_from_dict

        minimal_pass = _task_report_from_dict({"task_id": "  task_a  ", "passed": True})
        self.assertEqual(minimal_pass.task_id, "task_a")
        self.assertTrue(minimal_pass.passed)
        self.assertEqual(minimal_pass.score, 1.0)
        self.assertEqual(minimal_pass.attempt, 1)
        self.assertIsNone(minimal_pass.total_cost_usd)
        self.assertFalse(minimal_pass.escalated)
        self.assertIsNone(minimal_pass.escalation_reason)
        self.assertIsNone(minimal_pass.escalated_from)
        self.assertIsNone(minimal_pass.escalated_to)

        rich = _task_report_from_dict(
            {
                "task_id": "task_b",
                "passed": False,
                "score": 0.25,
                "total_steps": 12,
                "duration_s": 9.5,
                "finish_reason": "max_steps_exceeded",
                "trace_path": "trace.json",
                "workspace_path": "/ws",
                "total_cost_usd": 0.1234,
                "attempt": 2,
                "subagent_steps": 4,
                "parent_cost_usd": 0.1,
                "subagent_cost_usd": "bad_value",
                "escalated": True,
                "escalation_reason": "doom_loop",
                "escalated_from": "model-a",
                "escalated_to": "model-b",
            }
        )
        self.assertEqual(rich.score, 0.25)
        self.assertEqual(rich.attempt, 2)
        self.assertEqual(rich.total_cost_usd, 0.1234)
        self.assertEqual(rich.subagent_steps, 4)
        self.assertEqual(rich.parent_cost_usd, 0.1)
        self.assertIsNone(rich.subagent_cost_usd)
        self.assertTrue(rich.escalated)
        self.assertEqual(rich.escalation_reason, "doom_loop")
        self.assertEqual(rich.escalated_from, "model-a")
        self.assertEqual(rich.escalated_to, "model-b")

        for bad_row in ({}, {"task_id": ""}, {"task_id": "   "}):
            with self.subTest(bad_row=bad_row):
                with self.assertRaises(ValueError):
                    _task_report_from_dict(bad_row)

    def test_to_markdown_renders_escalation_only_for_historical_escalated_tasks(self):
        """Invariant: escalation summary/column appear only when loaded task data records escalation; legacy escalate_* config no longer adds display."""
        from benchmarks.runner import BenchmarkReport, TaskReport

        def _report(escalated: bool) -> BenchmarkReport:
            return BenchmarkReport(
                suite_name="Legacy",
                total_tasks=1,
                passed_tasks=1,
                pass_rate=100.0,
                mean_score=1.0,
                total_duration_s=1.0,
                escalated_tasks=1 if escalated else 0,
                tasks=[
                    TaskReport(
                        task_id="legacy_task",
                        passed=True,
                        score=1.0,
                        total_steps=3,
                        duration_s=1.0,
                        finish_reason="completed",
                        trace_path="t.json",
                        workspace_path="",
                        escalated=escalated,
                        escalation_reason="eval_failed" if escalated else None,
                    )
                ],
                config={"model": "m", "escalate_reasoning_effort": "max"},
            )

        historical_md = _report(True).to_markdown()
        self.assertIn("- **Escalated Tasks:** 1/1", historical_md)
        self.assertIn(" Escalation |", historical_md)
        self.assertIn("eval_failed", historical_md)

        fresh_md = _report(False).to_markdown()
        self.assertNotIn("Escalated Tasks", fresh_md)
        self.assertNotIn(" Escalation |", fresh_md)

    def test_load_retained_trials_handles_corrupt_reports_and_attempt_warnings(self):
        """Invariant: _load_retained_trials warns and falls back cleanly on corrupt files and warns when previous attempts exceed repeat."""
        import contextlib
        import io

        from benchmarks.runner import _load_retained_trials

        missing = Path(self.tmp_dir) / "missing_report.json"
        base_cfg = {"model": "override-model"}
        retained, merged_cfg = _load_retained_trials(missing, "Mini-SWE", 1, base_cfg, verbose=True)
        self.assertEqual(retained, {})
        self.assertEqual(merged_cfg, {"model": "override-model"})

        # 1. Corrupt JSON file
        corrupt_file = Path(self.tmp_dir) / "corrupt_report.json"
        corrupt_file.write_text("{not valid json", encoding="utf-8")
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf):
            retained, merged_cfg = _load_retained_trials(
                corrupt_file, "Mini-SWE", 1, base_cfg, verbose=True
            )
        self.assertEqual(retained, {})
        self.assertEqual(merged_cfg, {"model": "override-model"})
        self.assertIn("Could not load previous report for resume", out_buf.getvalue())

        # 2. Invalid tasks field (non-list) must not leak prev_cfg
        bad_tasks_file = Path(self.tmp_dir) / "bad_tasks_report.json"
        bad_tasks_file.write_text(
            json.dumps({"config": {"provider": "leak"}, "tasks": "not-a-list"}),
            encoding="utf-8",
        )
        out_buf2 = io.StringIO()
        with contextlib.redirect_stdout(out_buf2):
            retained, merged_cfg = _load_retained_trials(
                bad_tasks_file, "Mini-SWE", 1, base_cfg, verbose=True
            )
        self.assertEqual(retained, {})
        self.assertEqual(merged_cfg, {"model": "override-model"})
        self.assertIn("Could not load previous report for resume", out_buf2.getvalue())

        # 3. Valid file with config merge and attempt > repeat warning
        valid_file = Path(self.tmp_dir) / "valid_report.json"
        valid_file.write_text(
            json.dumps(
                {
                    "config": {"provider": "prev-provider", "model": "prev-model"},
                    "tasks": [
                        {
                            "task_id": "t1",
                            "attempt": 3,
                            "passed": True,
                            "score": 1.0,
                            "total_steps": 2,
                            "finish_reason": "completed",
                        },
                        {
                            "task_id": "t2",
                            "attempt": 1,
                            "passed": False,
                            "score": 0.0,
                            "total_steps": 1,
                            "finish_reason": "rate_limited",
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        out_buf3 = io.StringIO()
        with contextlib.redirect_stdout(out_buf3):
            retained, merged_cfg = _load_retained_trials(
                valid_file, "Mini-SWE", 1, base_cfg, verbose=True
            )
        self.assertEqual(list(retained.keys()), [("t1", 3)])
        self.assertEqual(merged_cfg, {"provider": "prev-provider", "model": "override-model"})
        self.assertIn("1 trial(s) already completed", out_buf3.getvalue())
        self.assertIn("pass --repeat 3 to resume all attempts", out_buf3.getvalue())

    def test_execute_pending_trials_sequential_parallel_and_empty(self):
        """Invariant: _execute_pending_trials handles empty, sequential, and parallel trials while preserving initial_results."""
        import contextlib
        import io

        from benchmarks.runner import TaskReport, _execute_pending_trials, _expand_trials

        task1, eval1 = create_rate_limiter_task()
        task2, eval2 = create_circular_serializer_task()
        trials = _expand_trials([(task1, eval1), (task2, eval2)], repeat=1)

        retained_seed = {
            0: TaskReport(
                task_id=task1.id,
                passed=True,
                score=1.0,
                total_steps=2,
                duration_s=1.0,
                finish_reason="completed",
                trace_path="",
                workspace_path="",
            )
        }

        # Empty pending returns retained seed without invoking factory.
        unused_factory = MagicMock()
        empty_res = _execute_pending_trials(
            [], unused_factory, initial_results=retained_seed, verbose=False
        )
        unused_factory.assert_not_called()
        self.assertEqual(empty_res, retained_seed)

        # Sequential with rate_limited halt emits halt notice and invokes on_progress with retained + new row.
        progress_snapshots: list[list[str]] = []
        seq_harness = MagicMock()
        seq_harness.run.return_value = RunResult(
            task_id=task2.id,
            passed=False,
            score=0.0,
            total_steps=1,
            duration_s=1.0,
            finish_reason="rate_limited",
            trace_path="",
            workspace_path="",
        )
        halt_buf = io.StringIO()
        with contextlib.redirect_stdout(halt_buf):
            seq_res = _execute_pending_trials(
                [trials[1]],
                lambda _ev: seq_harness,
                jobs=1,
                total_trials=2,
                verbose=True,
                initial_results=retained_seed,
                on_progress=lambda reps: progress_snapshots.append([r.task_id for r in reps]),
            )
        self.assertEqual(sorted(seq_res.keys()), [0, 1])
        self.assertEqual(progress_snapshots, [[task1.id, task2.id]])
        self.assertIn("Benchmark halted due to rate limits", halt_buf.getvalue())

        # Parallel execution across multiple pending trials.
        par_res = _execute_pending_trials(
            trials,
            lambda _ev: MagicMock(
                run=MagicMock(
                    side_effect=lambda t: RunResult(
                        task_id=t.id,
                        passed=True,
                        score=1.0,
                        total_steps=1,
                        duration_s=0.1,
                        finish_reason="completed",
                        trace_path="",
                        workspace_path="",
                    )
                )
            ),
            jobs=2,
            verbose=False,
        )
        self.assertEqual([par_res[i].task_id for i in sorted(par_res)], [task1.id, task2.id])


if __name__ == "__main__":
    unittest.main()
