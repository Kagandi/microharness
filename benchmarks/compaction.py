"""Compaction-stress and multi-module debugging benchmark suite."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import NamedTuple

from benchmarks.mini_swe import PristineTestEvaluator
from benchmarks.runner import matches_task_filter, split_task_filters
from core.defaults import get_default
from core.environment import Environment
from core.evaluator import Evaluator
from core.types import EvalResult, StepTrace, Task
from core.usage import summarize_run_usage

DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS: int = int(
    get_default("compaction_stress_max_context_tokens")
)
DEFAULT_COMPACTION_STRESS_MAX_STEPS: int = int(get_default("compaction_stress_max_steps"))


class CompactionAwareEvaluator(Evaluator):
    """Wraps PristineTestEvaluator and verifies post-compaction task completion.

    Reuses ``PristineTestEvaluator`` for test restoration/execution and adds deterministic
    checks over ``steps`` telemetry so compaction-stress benchmarks cannot pass trivially
    without crossing ``trigger_ratio`` and completing work after compaction.
    """

    def __init__(
        self,
        command: str,
        pristine_files: dict[str, str],
        *,
        timeout: float = 30.0,
        min_compactions: int = 1,
        min_post_compaction_steps: int = 1,
    ):
        self._test_evaluator = PristineTestEvaluator(
            command=command,
            pristine_files=pristine_files,
            timeout=timeout,
        )
        self.min_compactions = min_compactions
        self.min_post_compaction_steps = min_post_compaction_steps

    def evaluate(self, env: Environment, steps: list[StepTrace]) -> EvalResult:
        test_res = self._test_evaluator.evaluate(env, steps)
        compaction_indices = [
            i for i, s in enumerate(steps) if getattr(s, "compaction_applied", False)
        ]
        compactions = len(compaction_indices)
        first_compaction_idx = compaction_indices[0] if compaction_indices else -1
        # Steps strictly following the first compaction turn prove follow-up work
        # after compaction (without discarding prior work if a later compaction
        # triggers right before finish) and capture post-compaction cache reuse.
        post_steps = (len(steps) - 1 - first_compaction_idx) if first_compaction_idx >= 0 else 0

        post_slice = steps[first_compaction_idx + 1 :] if first_compaction_idx >= 0 else []
        post_usage = summarize_run_usage(getattr(s, "usage", {}) for s in post_slice)
        total_usage = summarize_run_usage(getattr(s, "usage", {}) for s in steps)
        diag = (
            f"Compaction diagnostics: compactions={compactions}, "
            f"post_compaction_steps={post_steps}, "
            f"post_compaction_cache_hit={post_usage.cache_hit_rate_pct:.1f}% "
            f"({post_usage.cached_tokens}/{post_usage.prompt_tokens} prompt tokens), "
            f"overall_cache_hit={total_usage.cache_hit_rate_pct:.1f}%."
        )

        if not test_res.passed:
            return EvalResult(passed=False, score=0.0, feedback=f"{test_res.feedback}\n{diag}")

        if compactions < self.min_compactions:
            return EvalResult(
                passed=False,
                score=0.5,
                feedback=(
                    f"{test_res.feedback}\n"
                    f"Expected at least {self.min_compactions} memory compaction(s) "
                    f"before completion, observed {compactions}.\n{diag}"
                ),
            )

        if post_steps < self.min_post_compaction_steps:
            return EvalResult(
                passed=False,
                score=0.5,
                feedback=(
                    f"{test_res.feedback}\n"
                    f"Expected at least {self.min_post_compaction_steps} post-compaction step(s), "
                    f"observed {post_steps}.\n{diag}"
                ),
            )

        return EvalResult(passed=True, score=1.0, feedback=f"{test_res.feedback}\n{diag}")


class CompactionStressTaskDef(NamedTuple):
    id: str
    name: str
    description: str
    task_factory: Callable[[], tuple[Task, Evaluator]]


def _build_incident_log_shard(shard_num: int, *, focus_marker: str) -> str:
    """Builds a realistic verbose incident trace log shard to exercise context growth."""
    lines = [
        f"=== SERVICE TELEMETRY SHARD {shard_num:02d} (utc-window 2026-12-08T14:00:00Z..14:15:00Z) ===",
        f"FOCUS_NOTE: {focus_marker}",
        "",
    ]
    endpoints = ("/v1/ingest", "/v1/query", "/v1/export", "/v1/reconcile")
    tenants = ("acme-prod", "globex-eu", "initech-core", "umbrella-ml")
    for idx in range(180):
        ts = 1000.0 + idx * 0.75 + shard_num * 0.1
        tenant = tenants[idx % len(tenants)]
        ep = endpoints[idx % len(endpoints)]
        req_id = f"req-s{shard_num}-{idx:04d}"
        status = "ALLOW" if idx % 7 else "REJECT_QUOTA"
        note = "normal"
        if shard_num == 1 and idx == 42:
            note = "ANOMALY: idempotency collision on tenant=acme-prod endpoint=/v1/ingest distinct req_id=req-s1-0042 vs req-s1-0041; fractional charge 0.10 + 0.20 drifted to 0.30000000000000004"
        elif shard_num == 2 and idx == 53:
            note = "ANOMALY: event at exact boundary ts=now-window_seconds stayed active; late out-of-order event ts=1030.0 reset high_water backwards"
        elif shard_num == 2 and idx == 71:
            note = "ANOMALY: quota rejection left ledger state dirty and blocked subsequent retries of the same request_id"
        lines.append(
            f"[{ts:08.2f}] shard={shard_num} tenant={tenant} ep={ep} req={req_id} status={status} "
            f"window_active={(idx % 5) + 1}/5 ledger_delta=0.10 note={note}"
        )
    return "\n".join(lines) + "\n"


def _build_gateway_spec_doc() -> str:
    sections = [
        "# Metered Gateway Contract & Ledger Specification",
        "",
        "## Normative Rules",
        "- Window Bounds: Active window is strict `(now - window_seconds, now]`; events at `ts <= now - window_seconds` are expired.",
        "- Out-of-Order Timestamps: Maintain a monotonic `high_water` clock; late events below `high_water - window_seconds` must be rejected without lowering `high_water`.",
        "- Billing Ledger: Deduplicate retries on `(tenant_id, request_id)` and compute balances with decimal precision (no binary float drift).",
        "- Atomic Rejection: Quota rejections must never leave charges or idempotency entries that block future retries.",
        "",
        "## Quota & Audit Checklist",
    ]
    for idx in range(60):
        sections.append(
            f"- `audit_{idx:02d}`: verify boundary window pruning, monotonic clock, Decimal accumulation, and idempotent retry rollback."
        )
    return "\n".join(sections) + "\n"


def create_log_cascade_task() -> tuple[Task, Evaluator]:
    """Task 1: Multi-module sliding-window quota + Decimal idempotent ledger cascade."""
    window_code = (
        "from __future__ import annotations\n\n"
        "class SlidingQuotaWindow:\n"
        "    def __init__(self, capacity: int, window_seconds: float):\n"
        "        self.capacity = capacity\n"
        "        self.window_seconds = float(window_seconds)\n"
        "        self._events: list[tuple[float, str, int]] = []\n"
        "        self._last_ts: float = 0.0\n\n"
        "    def _prune(self, reference_ts: float) -> None:\n"
        "        cutoff = reference_ts - self.window_seconds\n"
        "        self._events = [(ts, rid, w) for ts, rid, w in self._events if ts >= cutoff]\n\n"
        "    def active_weight(self, now: float) -> int:\n"
        "        self._prune(now)\n"
        "        return sum(w for _, _, w in self._events)\n\n"
        "    def allow(self, now: float, request_id: str, weight: int = 1) -> bool:\n"
        "        self._last_ts = now\n"
        "        self._prune(self._last_ts)\n"
        "        used = sum(w for _, _, w in self._events)\n"
        "        if used + weight > self.capacity:\n"
        "            return False\n"
        "        self._events.append((now, request_id, weight))\n"
        "        return True\n"
    )

    ledger_code = (
        "from __future__ import annotations\n\n"
        "class DuplicateRequestError(ValueError):\n"
        "    pass\n\n"
        "class BillingLedger:\n"
        "    def __init__(self) -> None:\n"
        "        self.balances: dict[str, float] = {}\n"
        "        self._seen: dict[tuple[str, str], float] = {}\n\n"
        "    def record(\n"
        "        self,\n"
        "        tenant_id: str,\n"
        "        request_id: str,\n"
        "        endpoint: str,\n"
        "        amount: str | float,\n"
        "    ) -> float:\n"
        "        key = (tenant_id, endpoint)\n"
        "        if key in self._seen:\n"
        "            raise DuplicateRequestError(f'Duplicate request for {key}')\n"
        "        delta = float(amount)\n"
        "        self._seen[key] = delta\n"
        "        self.balances[tenant_id] = self.balances.get(tenant_id, 0.0) + delta\n"
        "        return self.balances[tenant_id]\n\n"
        "    def rollback(self, tenant_id: str, request_id: str, endpoint: str = '') -> None:\n"
        "        key = (tenant_id, endpoint)\n"
        "        delta = self._seen.pop(key, None)\n"
        "        if delta is not None:\n"
        "            self.balances[tenant_id] = self.balances.get(tenant_id, 0.0) - delta\n"
    )

    pipeline_code = (
        "from __future__ import annotations\n\n"
        "from src.ledger import BillingLedger, DuplicateRequestError\n"
        "from src.window import SlidingQuotaWindow\n\n"
        "class MeteredGateway:\n"
        "    def __init__(self, window: SlidingQuotaWindow, ledger: BillingLedger) -> None:\n"
        "        self.window = window\n"
        "        self.ledger = ledger\n\n"
        "    def submit(\n"
        "        self,\n"
        "        tenant_id: str,\n"
        "        request_id: str,\n"
        "        endpoint: str,\n"
        "        timestamp: float,\n"
        "        weight: int,\n"
        "        amount: str,\n"
        "    ) -> tuple[bool, str]:\n"
        "        try:\n"
        "            self.ledger.record(tenant_id, request_id, endpoint, amount)\n"
        "        except DuplicateRequestError:\n"
        "            return True, 'duplicate_ignored'\n"
        "        if not self.window.allow(timestamp, request_id, weight=weight):\n"
        "            return False, 'quota_exceeded'\n"
        "        return True, 'accepted'\n"
    )

    test_code = (
        "from decimal import Decimal\n"
        "import unittest\n"
        "from src.ledger import BillingLedger, DuplicateRequestError\n"
        "from src.pipeline import MeteredGateway\n"
        "from src.window import SlidingQuotaWindow\n\n"
        "class TestMeteredPipeline(unittest.TestCase):\n"
        "    def test_exact_boundary_evicts_expired_event(self):\n"
        "        win = SlidingQuotaWindow(capacity=2, window_seconds=10.0)\n"
        "        self.assertTrue(win.allow(100.0, 'r1', weight=2))\n"
        "        self.assertFalse(win.allow(105.0, 'r2', weight=1))\n"
        "        # At exact expiry boundary 100.0 + 10.0 = 110.0, r1 must be evicted\n"
        "        self.assertEqual(win.active_weight(110.0), 0)\n"
        "        self.assertTrue(win.allow(110.0, 'r3', weight=2))\n\n"
        "    def test_out_of_order_late_event_does_not_regress_high_water(self):\n"
        "        win = SlidingQuotaWindow(capacity=3, window_seconds=10.0)\n"
        "        self.assertTrue(win.allow(100.0, 'r1', weight=2))\n"
        "        self.assertTrue(win.allow(108.0, 'r2', weight=1))\n"
        "        # Late event from 103.0 exceeds remaining capacity (2+1+1 > 3)\n"
        "        self.assertFalse(win.allow(103.0, 'r_late_over', weight=1))\n"
        "        # Clock must stay at 108.0, so at 111.0 r1 (100.0) has expired\n"
        "        self.assertTrue(win.allow(111.0, 'r3', weight=2))\n"
        "        # Stale event already outside high_water - window (111 - 10 = 101) cannot pollute active quota\n"
        "        self.assertFalse(win.allow(99.0, 'r_expired', weight=1))\n"
        "        self.assertEqual(win.active_weight(111.0), 3)\n\n"
        "    def test_ledger_precision_and_request_id_idempotency(self):\n"
        "        ledger = BillingLedger()\n"
        "        ledger.record('acme', 'req-1', '/v1/ingest', '0.10')\n"
        "        ledger.record('acme', 'req-2', '/v1/ingest', '0.20')\n"
        "        with self.assertRaises(DuplicateRequestError):\n"
        "            ledger.record('acme', 'req-1', '/v1/ingest', '0.10')\n"
        "        self.assertEqual(Decimal(str(ledger.balances['acme'])), Decimal('0.30'))\n\n"
        "    def test_quota_rejection_does_not_charge_or_poison_retry(self):\n"
        "        gw = MeteredGateway(SlidingQuotaWindow(capacity=1, window_seconds=5.0), BillingLedger())\n"
        "        self.assertEqual(gw.submit('acme', 'r1', '/v1/ingest', 10.0, 1, '0.25'), (True, 'accepted'))\n"
        "        self.assertEqual(gw.submit('acme', 'r2', '/v1/ingest', 11.0, 1, '0.25'), (False, 'quota_exceeded'))\n"
        "        self.assertEqual(Decimal(str(gw.ledger.balances['acme'])), Decimal('0.25'))\n"
        "        # Retrying r2 after window expires must succeed and charge once\n"
        "        self.assertEqual(gw.submit('acme', 'r2', '/v1/ingest', 15.0, 1, '0.25'), (True, 'accepted'))\n"
        "        self.assertEqual(Decimal(str(gw.ledger.balances['acme'])), Decimal('0.50'))\n"
        "        # Retrying already-accepted r2 is safely deduplicated without double charge\n"
        "        self.assertEqual(gw.submit('acme', 'r2', '/v1/ingest', 16.0, 1, '0.25'), (True, 'duplicate_ignored'))\n"
        "        self.assertEqual(Decimal(str(gw.ledger.balances['acme'])), Decimal('0.50'))\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )

    initial_files = {
        "src/__init__.py": "",
        "src/window.py": window_code,
        "src/ledger.py": ledger_code,
        "src/pipeline.py": pipeline_code,
        "docs/GATEWAY_SPEC.md": _build_gateway_spec_doc(),
        "logs/incident_shard_01.log": _build_incident_log_shard(
            1, focus_marker="Inspect billing shard & decimal rounding anomalies"
        ),
        "logs/incident_shard_02.log": _build_incident_log_shard(
            2,
            focus_marker="Inspect sliding window expiration & quota rejection anomalies",
        ),
        "tests/test_pipeline.py": test_code,
    }

    task = Task(
        id="compaction_stress_log_cascade",
        instruction=(
            "Review `docs/GATEWAY_SPEC.md` and the production telemetry shards in `logs/incident_shard_01.log` "
            "and `logs/incident_shard_02.log`, then reproduce failures with "
            "`python -m unittest discover -s tests -p test_pipeline.py`.\n\n"
            "Identify and fix the interacting quota-window, billing ledger precision/idempotency, and "
            "gateway rollback defects across `src/window.py`, `src/ledger.py`, and `src/pipeline.py` "
            "without editing `tests/test_pipeline.py`."
        ),
        initial_files=initial_files,
        max_steps=DEFAULT_COMPACTION_STRESS_MAX_STEPS,
        max_context_tokens=DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS,
        timeout_seconds=300.0,
    )
    evaluator = CompactionAwareEvaluator(
        command="python -m unittest discover -s tests -p test_pipeline.py",
        pristine_files={"tests/test_pipeline.py": test_code},
    )
    return task, evaluator


def _build_legacy_fixture_bundle(version: int, count: int = 85) -> str:
    """Generates a multi-tenant legacy config fixture bundle (~9 KB each)."""
    items = [
        {
            "tenant": f"tenant-{i:03d}",
            "schema_version": version,
            "timeout_ms": 2500 + i * 10,
            **({"timeout_seconds": 9.0} if (version == 2 and i % 5 == 0) else {}),
            "limits": {"max_concurrency": 4 + (i % 4), "enabled": i % 2 == 0},
            f"x_region_hint_{i % 3}": f"zone-{i % 4}",
        }
        for i in range(count)
    ]
    return json.dumps({"bundle_version": version, "entries": items}, indent=2) + "\n"


def _build_migration_spec_doc() -> str:
    sections = [
        "# Multi-Stage Config Migration & Overlay Specification (v1 -> v3)",
        "",
        "## Normative Rules",
        "- Rule 1 (Isolation): Overlaying a tenant config onto `base` must deep-copy nested structures so tenant updates never mutate `base` or sibling tenants.",
        "- Rule 2 (Falsy Preserved): Explicit overrides of `False`, `0`, or `[]` are valid overrides and must replace base values; only `None` (or omitted keys) inherit.",
        "- Rule 3 (Extensions): Keys starting with `x_` must survive every `v1 -> v2 -> v3` migration stage untouched.",
        "- Rule 4 (Timeout Precedence): Deprecated `timeout_ms` converts to `timeout_seconds = timeout_ms / 1000` ONLY when `timeout_seconds` is absent or `None`; explicit `timeout_seconds` always wins.",
        "- Rule 5 (References): `${ref:section.key}` templates must resolve recursively inside nested dicts AND lists of dicts, raising `ConfigCycleError` on circular dependencies.",
        "",
        "## Field Audit Matrix",
    ]
    for idx in range(70):
        sections.append(
            f"- `field_{idx:02d}`: v1=`legacy_{idx}` -> v2=`mid_{idx}` -> v3=`target_{idx}` "
            f"(preserves `x_*` metadata, supports falsy overrides, deep-isolated per tenant)."
        )
    return "\n".join(sections) + "\n"


def create_schema_migration_task() -> tuple[Task, Evaluator]:
    """Task 2: Multi-stage config migration, deep overlay, and reference resolution."""
    overlay_code = (
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        "def merge_tenant_overlay(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:\n"
        "    result = dict(base)\n"
        "    for key, val in overlay.items():\n"
        "        if isinstance(val, dict) and isinstance(result.get(key), dict):\n"
        "            result[key] = merge_tenant_overlay(result[key], val)\n"
        "        elif val or key not in result:\n"
        "            result[key] = val\n"
        "    return result\n"
    )

    migrations_code = (
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        "def _migrate_v1_to_v2(cfg: dict[str, Any]) -> dict[str, Any]:\n"
        "    out = {\n"
        "        'schema_version': 2,\n"
        "        'name': cfg.get('name', 'default'),\n"
        "        'limits': dict(cfg.get('limits', {})),\n"
        "        'services': list(cfg.get('services', [])),\n"
        "    }\n"
        "    if 'timeout_ms' in cfg:\n"
        "        out['timeout_ms'] = cfg['timeout_ms']\n"
        "    if 'timeout_seconds' in cfg:\n"
        "        out['timeout_seconds'] = cfg['timeout_seconds']\n"
        "    return out\n\n"
        "def _migrate_v2_to_v3(cfg: dict[str, Any]) -> dict[str, Any]:\n"
        "    out = {\n"
        "        'schema_version': 3,\n"
        "        'name': cfg.get('name', 'default'),\n"
        "        'limits': dict(cfg.get('limits', {})),\n"
        "        'services': list(cfg.get('services', [])),\n"
        "    }\n"
        "    if 'timeout_seconds' in cfg:\n"
        "        out['timeout_seconds'] = cfg['timeout_seconds']\n"
        "    if 'timeout_ms' in cfg:\n"
        "        out['timeout_seconds'] = cfg['timeout_ms'] / 1000.0\n"
        "    return out\n\n"
        "def migrate_config(raw: dict[str, Any]) -> dict[str, Any]:\n"
        "    cur = dict(raw)\n"
        "    version = int(cur.get('schema_version', 1))\n"
        "    if version == 1:\n"
        "        cur = _migrate_v1_to_v2(cur)\n"
        "        version = 2\n"
        "    if version == 2:\n"
        "        cur = _migrate_v2_to_v3(cur)\n"
        "    return cur\n"
    )

    validator_code = (
        "from __future__ import annotations\n\n"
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
        "            return _resolve(_lookup(cfg, target), visiting)\n"
        "        if isinstance(value, dict):\n"
        "            return {k: _resolve(v, visiting) for k, v in value.items()}\n"
        "        return value\n"
        "    return _resolve(cfg, set())\n"
    )

    test_code = (
        "import copy\n"
        "import unittest\n"
        "from src.migrations import migrate_config\n"
        "from src.overlay import merge_tenant_overlay\n"
        "from src.validator import ConfigCycleError, validate_and_resolve\n\n"
        "class TestSchemaMigration(unittest.TestCase):\n"
        "    def test_overlay_deep_isolates_base_and_preserves_falsy_overrides(self):\n"
        "        base = {\n"
        "            'limits': {'retries': 3, 'enabled': True, 'regions': ['us', 'eu']},\n"
        "            'meta': {'tags': ['core']},\n"
        "        }\n"
        "        snapshot = copy.deepcopy(base)\n"
        "        t1 = merge_tenant_overlay(base, {'limits': {'retries': 0, 'enabled': False, 'regions': []}})\n"
        "        t1['meta']['tags'].append('mutated')\n"
        "        self.assertEqual(t1['limits'], {'retries': 0, 'enabled': False, 'regions': []})\n"
        "        self.assertEqual(base, snapshot)\n\n"
        "    def test_migrations_preserve_extensions_and_respect_explicit_timeout(self):\n"
        "        v1_cfg = {\n"
        "            'schema_version': 1,\n"
        "            'name': 'edge',\n"
        "            'timeout_ms': 4500,\n"
        "            'x_canary': True,\n"
        "            'limits': {'max_concurrency': 8},\n"
        "        }\n"
        "        migrated = migrate_config(v1_cfg)\n"
        "        self.assertEqual(migrated['schema_version'], 3)\n"
        "        self.assertEqual(migrated['timeout_seconds'], 4.5)\n"
        "        self.assertTrue(migrated['x_canary'])\n\n"
        "        v2_explicit = {\n"
        "            'schema_version': 2,\n"
        "            'name': 'explicit',\n"
        "            'timeout_ms': 9000,\n"
        "            'timeout_seconds': 2.0,\n"
        "            'x_owner': 'platform',\n"
        "        }\n"
        "        migrated_v2 = migrate_config(v2_explicit)\n"
        "        self.assertEqual(migrated_v2['timeout_seconds'], 2.0)\n"
        "        self.assertEqual(migrated_v2['x_owner'], 'platform')\n\n"
        "    def test_validator_resolves_lists_and_detects_cycles(self):\n"
        "        cfg = {\n"
        "            'defaults': {'host': 'api.internal'},\n"
        "            'services': [{'name': 'auth', 'endpoint': '${ref:defaults.host}'}],\n"
        "        }\n"
        "        resolved = validate_and_resolve(cfg)\n"
        "        self.assertEqual(resolved['services'][0]['endpoint'], 'api.internal')\n\n"
        "        cyclic = {'a': {'x': '${ref:b.y}'}, 'b': {'y': '${ref:a.x}'}}\n"
        "        with self.assertRaises(ConfigCycleError):\n"
        "            validate_and_resolve(cyclic)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )

    initial_files = {
        "src/__init__.py": "",
        "src/overlay.py": overlay_code,
        "src/migrations.py": migrations_code,
        "src/validator.py": validator_code,
        "docs/MIGRATION_SPEC.md": _build_migration_spec_doc(),
        "fixtures/legacy_v1_bundle.json": _build_legacy_fixture_bundle(1),
        "fixtures/legacy_v2_bundle.json": _build_legacy_fixture_bundle(2),
        "tests/test_migration.py": test_code,
    }

    task = Task(
        id="compaction_stress_schema_migration",
        instruction=(
            "Review `docs/MIGRATION_SPEC.md` and sample fixtures in `fixtures/legacy_v1_bundle.json` and "
            "`fixtures/legacy_v2_bundle.json`, then run `python -m unittest discover -s tests -p test_migration.py`.\n\n"
            "Fix the interacting defects across `src/overlay.py`, `src/migrations.py`, and `src/validator.py` "
            "to satisfy all normative migration, deep isolation, falsy override, extension preservation, "
            "nested list resolution, and cycle detection rules without modifying `tests/test_migration.py`."
        ),
        initial_files=initial_files,
        max_steps=DEFAULT_COMPACTION_STRESS_MAX_STEPS,
        max_context_tokens=DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS,
        timeout_seconds=300.0,
    )
    evaluator = CompactionAwareEvaluator(
        command="python -m unittest discover -s tests -p test_migration.py",
        pristine_files={"tests/test_migration.py": test_code},
    )
    return task, evaluator


def _build_scheduler_trace_log() -> tuple[str, str]:
    log_lines = [
        "=== DISTRIBUTED SCHEDULER DEADLOCK POSTMORTEM ===",
        "SUMMARY: Valid diamond workflows failed validation; non-retryable faults triggered excessive backoff exceeding limits; failed roots stalled downstream queues.",
        "",
    ]
    events = []
    for idx in range(180):
        node = f"stage_{idx % 8}"
        state = "PENDING" if idx % 6 == 0 else "RUNNING"
        msg = "tick"
        if idx == 27:
            msg = "ANOMALY: shared diamond dependency rejected as cyclic during topological validation"
        elif idx == 54:
            msg = "ANOMALY: NonRetryableError entered retry backoff loop and exceeded max_delay ceiling"
        elif idx == 81:
            msg = "ANOMALY: failed upstream root left downstream tasks stuck pending instead of blocking downstream work"
        log_lines.append(f"[tick={idx:04d}] node={node} state={state} detail={msg}")
        events.append(
            json.dumps(
                {
                    "tick": idx,
                    "node": node,
                    "state": state,
                    "attempt": idx % 4,
                    "delay_s": round(0.5 * (idx % 4), 2),
                    "note": msg,
                }
            )
        )
    return "\n".join(log_lines) + "\n", "\n".join(events) + "\n"


def _build_scheduler_spec_doc() -> str:
    lines = [
        "# Workflow DAG Scheduler & Retry Specification",
        "",
        "## Normative Behavior",
        "- DAG Ordering: Shared ancestor nodes (diamond DAGs) are valid and must return dependencies before dependents; true cycles raise `CycleError` and missing dependency IDs raise `UnknownDependencyError`.",
        "- Retry Policy: Raise `NonRetryableError` immediately without retrying, abort once `attempt >= max_retries`, and clamp exponential backoff delays to `max_delay`.",
        "- Failure Propagation: When any upstream dependency is `FAILED` or `BLOCKED`, mark downstream dependents `BLOCKED` while allowing independent DAG branches to succeed.",
        "",
        "## Execution Runbook Matrix",
    ]
    for idx in range(60):
        lines.append(
            f"- `stage_check_{idx:02d}`: validate diamond ordering, retry abort/clamp boundaries, and blocked downstream propagation."
        )
    return "\n".join(lines) + "\n"


def create_scheduler_deadlock_task() -> tuple[Task, Evaluator]:
    """Task 3: Diamond DAG ordering, retry clamping/abort, and BLOCKED cascade."""
    dag_code = (
        "from __future__ import annotations\n\n"
        "class CycleError(ValueError):\n"
        "    pass\n\n"
        "class UnknownDependencyError(KeyError):\n"
        "    pass\n\n"
        "def topological_order(deps: dict[str, list[str]]) -> list[str]:\n"
        "    visited: set[str] = set()\n"
        "    order: list[str] = []\n\n"
        "    def dfs(node: str) -> None:\n"
        "        if node in visited:\n"
        "            raise CycleError(f'Cycle detected involving {node}')\n"
        "        visited.add(node)\n"
        "        for dep in deps.get(node, []):\n"
        "            dfs(dep)\n"
        "        order.append(node)\n\n"
        "    for task_id in deps:\n"
        "        if task_id not in visited:\n"
        "            dfs(task_id)\n"
        "    return order\n"
    )

    retry_code = (
        "from __future__ import annotations\n\n"
        "class NonRetryableError(RuntimeError):\n"
        "    pass\n\n"
        "class RetryPolicy:\n"
        "    def __init__(self, max_retries: int = 3, base_delay: float = 1.0, max_delay: float = 5.0):\n"
        "        self.max_retries = max_retries\n"
        "        self.base_delay = base_delay\n"
        "        self.max_delay = max_delay\n\n"
        "    def next_delay(self, attempt: int, exc: Exception) -> float:\n"
        "        if attempt >= self.max_retries:\n"
        "            raise exc\n"
        "        return self.base_delay * (2 ** attempt)\n"
    )

    executor_code = (
        "from __future__ import annotations\n\n"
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
    )

    test_code = (
        "import unittest\n"
        "from src.dag import CycleError, UnknownDependencyError, topological_order\n"
        "from src.executor import WorkflowExecutor\n"
        "from src.retry import NonRetryableError, RetryPolicy\n\n"
        "class TestScheduler(unittest.TestCase):\n"
        "    def test_diamond_dag_succeeds_while_real_cycles_and_missing_deps_fail(self):\n"
        "        diamond = {'deploy': ['build', 'lint'], 'build': ['checkout'], 'lint': ['checkout'], 'checkout': []}\n"
        "        order = topological_order(diamond)\n"
        "        self.assertEqual(set(order), set(diamond))\n"
        "        self.assertLess(order.index('checkout'), order.index('build'))\n"
        "        self.assertLess(order.index('checkout'), order.index('lint'))\n"
        "        self.assertLess(order.index('build'), order.index('deploy'))\n"
        "        self.assertLess(order.index('lint'), order.index('deploy'))\n\n"
        "        with self.assertRaises(CycleError):\n"
        "            topological_order({'a': ['b'], 'b': ['a']})\n"
        "        with self.assertRaises(UnknownDependencyError):\n"
        "            topological_order({'a': ['missing']})\n\n"
        "    def test_retry_policy_clamps_delay_and_aborts_non_retryable(self):\n"
        "        policy = RetryPolicy(max_retries=5, base_delay=2.0, max_delay=5.0)\n"
        "        self.assertEqual(policy.next_delay(0, RuntimeError('transient')), 2.0)\n"
        "        self.assertEqual(policy.next_delay(1, RuntimeError('transient')), 4.0)\n"
        "        self.assertEqual(policy.next_delay(3, RuntimeError('transient')), 5.0)\n"
        "        with self.assertRaises(NonRetryableError):\n"
        "            policy.next_delay(0, NonRetryableError('bad payload'))\n\n"
        "    def test_failed_upstream_cascades_blocked_without_stopping_independent(self):\n"
        "        deps = {\n"
        "            'compile': [],\n"
        "            'package': ['compile'],\n"
        "            'release': ['package'],\n"
        "            'docs': [],\n"
        "        }\n"
        "        calls: list[str] = []\n"
        "        def runner(task_id: str) -> None:\n"
        "            calls.append(task_id)\n"
        "            if task_id == 'compile':\n"
        "                raise NonRetryableError('syntax error')\n\n"
        "        states = WorkflowExecutor().run(deps, runner)\n"
        "        self.assertEqual(states, {\n"
        "            'compile': 'FAILED',\n"
        "            'package': 'BLOCKED',\n"
        "            'release': 'BLOCKED',\n"
        "            'docs': 'SUCCEEDED',\n"
        "        })\n"
        "        self.assertEqual(calls, ['compile', 'docs'])\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )

    trace_log, worker_jsonl = _build_scheduler_trace_log()
    initial_files = {
        "src/__init__.py": "",
        "src/dag.py": dag_code,
        "src/retry.py": retry_code,
        "src/executor.py": executor_code,
        "docs/SCHEDULER_SPEC.md": _build_scheduler_spec_doc(),
        "logs/deadlock_trace.log": trace_log,
        "logs/worker_events.jsonl": worker_jsonl,
        "tests/test_scheduler.py": test_code,
    }

    task = Task(
        id="compaction_stress_scheduler_deadlock",
        instruction=(
            "Review `docs/SCHEDULER_SPEC.md` and inspect `logs/deadlock_trace.log` and "
            "`logs/worker_events.jsonl`, then run `python -m unittest discover -s tests -p test_scheduler.py`.\n\n"
            "Diagnose and resolve the interacting DAG ordering, retry policy, and downstream failure-state "
            "propagation defects across `src/dag.py`, `src/retry.py`, and `src/executor.py` "
            "without altering `tests/test_scheduler.py`."
        ),
        initial_files=initial_files,
        max_steps=DEFAULT_COMPACTION_STRESS_MAX_STEPS,
        max_context_tokens=DEFAULT_COMPACTION_STRESS_CONTEXT_TOKENS,
        timeout_seconds=300.0,
    )
    evaluator = CompactionAwareEvaluator(
        command="python -m unittest discover -s tests -p test_scheduler.py",
        pristine_files={"tests/test_scheduler.py": test_code},
    )
    return task, evaluator


COMPACTION_STRESS_TASKS: list[CompactionStressTaskDef] = [
    CompactionStressTaskDef(
        "log_cascade",
        "Sliding Quota & Idempotent Ledger Cascade",
        "Boundary expiry, monotonic high-water timestamps, Decimal ledger & quota rollback",
        create_log_cascade_task,
    ),
    CompactionStressTaskDef(
        "schema_migration",
        "Multi-Stage Config Migration & Overlay",
        "Deep tenant isolation, falsy overrides, x_* retention & cyclic ref detection",
        create_schema_migration_task,
    ),
    CompactionStressTaskDef(
        "scheduler_deadlock",
        "DAG Scheduler & Retry State Machine",
        "Diamond DAG ordering, NonRetryableError abort, delay clamp & BLOCKED cascade",
        create_scheduler_deadlock_task,
    ),
]


def get_compaction_stress_suite(
    task_filter: str | None = None,
) -> list[tuple[Task, Evaluator]]:
    """Returns `(Task, Evaluator)` pairs for the Compaction-Stress benchmark suite."""
    includes, excludes = split_task_filters(task_filter)
    suite: list[tuple[Task, Evaluator]] = []
    for item in COMPACTION_STRESS_TASKS:
        allowed = (item.id, f"compaction_stress_{item.id}", item.name)
        if not matches_task_filter(allowed, includes, excludes, exact=True):
            continue
        task, evaluator = item.task_factory()
        suite.append((task, evaluator))
    return suite
