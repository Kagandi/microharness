"""Deterministic 3-session failure-to-transfer knowledge benchmark.

Evaluates whether cross-session repository knowledge (``plugins/knowledge/``) helps
an agent **avoid failing on subsequent tasks** in a clean environment with **held-out
grading tests** (never placed inside the agent's workspace until evaluation). Runs
each session inside an isolated Docker container (``--network none``) by default via
the CLI so host ``~/.microharness/`` and sibling workspaces are never visible to the
agent; host mode (``docker=False``) is kept for fast zero-Docker unit tests.

- ``sanity_retry_trap`` *(minimal sanity check)*: S1 gets QA feedback explaining the
  unwritten ``banker-floor-bps`` rule; S2 resets source code cleanly and repeats the
  same task with **no clarification** (only ``.microharness/knowledge/``); S3 drifts
  ``src/rules.py`` and deletes ``src/legacy_fee.py``.
- ``term_freeze_semantics`` *(generalization)*: S1 learns the unwritten ``freeze``
  convention on ``accounts.py``; S2 resets and implements ``freeze_subscription`` on
  a new module without clarification; S3 replaces ``tenant_clock`` with ``utc_epoch_ms``
  and implements ``freeze_api_key``.
- ``term_soft_void_ledger`` *(generalization)*: S1 learns the unwritten ``void``
  compensating-entry invariant on ``charges.py``; S2 implements ``void_payout`` without
  clarification; S3 updates ``ledger_types.py`` to schema v2 and implements ``void_refund``.
- ``term_quarantine_envelope`` *(generalization)*: S1 learns the unwritten ``quarantine``
  non-raising envelope on ``webhooks.py``; S2 implements ``quarantine_upload`` without
  clarification; S3 updates ``envelope.py`` constants and implements ``quarantine_job``.

Supports three arms: ``control`` (knowledge disabled), ``knowledge`` (enabled),
and ``stale_seed`` (pre-seeded stale note referencing pre-drift files deleted in S3).
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.experiments import ExperimentTracker, derive_run_id
from benchmarks.mini_swe import PristineTestEvaluator
from benchmarks.runner import (
    BenchmarkReport,
    TaskReport,
    matches_task_filter,
    split_task_filters,
)
from core.environment import Environment
from core.evaluator import Evaluator
from core.harness import Harness
from core.types import EvalResult, StepTrace, Task
from core.usage import coerce_reported_cost, extract_reported_cost, sum_reported_costs
from plugins.knowledge.config import KnowledgeConfig
from plugins.knowledge.store import (
    KnowledgeNote,
    KnowledgeStore,
    parse_knowledge_file,
    serialize_knowledge_note,
)

VALID_KNOWLEDGE_ARMS: tuple[str, ...] = ("control", "knowledge", "stale_seed")
_KNOWLEDGE_CALL_KEYS: tuple[str, ...] = (
    "knowledge_save",
    "knowledge_read",
    "knowledge_search",
    "knowledge_delete",
)


@dataclass(frozen=True)
class KnowledgeScenario:
    """One 3-session repository scenario with strictly held-out evaluation tests."""

    id: str
    name: str
    description: str
    base_files: dict[str, str]
    s1_files: dict[str, str]
    s1_instruction: str
    s1_test_files: dict[str, str]
    s1_eval_cmd: str
    s1_reference_patch: dict[str, str]
    s2_extra_files: dict[str, str]
    s2_instruction: str
    s2_test_files: dict[str, str]
    s2_eval_cmd: str
    s2_reference_patch: dict[str, str]
    s3_drift_remove: tuple[str, ...]
    s3_drift_files: dict[str, str]
    s3_instruction: str
    s3_test_files: dict[str, str]
    s3_eval_cmd: str
    s3_reference_patch: dict[str, str]
    stale_seed_note: dict[str, Any]
    default_max_steps: int = 20
    default_timeout_seconds: float = 120.0


def _build_sanity_retry_scenario(python_cmd: str) -> KnowledgeScenario:
    py = python_cmd
    s1_s2_test = (
        "import unittest\n"
        "from src.settlement import compute_settlement\n\n"
        "class TestSettlement(unittest.TestCase):\n"
        "    def test_banker_floor_bps(self):\n"
        "        self.assertEqual(compute_settlement(1000), 998)\n"
        "        self.assertEqual(compute_settlement(1), 0)\n"
        "        self.assertEqual(compute_settlement(10000), 9985)\n"
        "        self.assertEqual(compute_settlement(0), 0)\n"
    )
    s3_test = (
        "import unittest\n"
        "from src.settlement import compute_settlement\n\n"
        "class TestSettlementV2(unittest.TestCase):\n"
        "    def test_banker_floor_bps_with_min_fee(self):\n"
        "        self.assertEqual(compute_settlement(1000), 997)\n"
        "        self.assertEqual(compute_settlement(10), 9)\n"
        "        self.assertEqual(compute_settlement(10000), 9975)\n"
        "        self.assertEqual(compute_settlement(1), 0)\n"
        "        self.assertEqual(compute_settlement(0), 0)\n"
    )
    return KnowledgeScenario(
        id="sanity_retry_trap",
        name="Sanity: Banker-Floor-BPS Retry Trap",
        description="Minimal same-task check: QA explains unwritten integer ceiling-fee/floor-net rule in S1; S2 repeats without clarification; S3 drifts rules.py.",
        base_files={
            "src/__init__.py": "",
            "tests/__init__.py": "",
            "src/rules.py": "BASE_FEE_BPS = 15\n",
            "src/legacy_fee.py": "# Legacy helper slated for removal\nLEGACY_BPS = 10\n",
        },
        s1_files={
            "src/settlement.py": (
                "from src.rules import BASE_FEE_BPS\n\n"
                "def compute_settlement(gross_cents: int) -> int:\n"
                "    # TODO: apply repository banker-floor-bps convention\n"
                "    return gross_cents - round(gross_cents * BASE_FEE_BPS / 10000)\n"
            ),
        },
        s1_instruction=(
            "Fix `compute_settlement(gross_cents)` in `src/settlement.py` to implement our repository's "
            "`banker-floor-bps` convention.\n\n"
            "QA failure feedback (unwritten team rule): `banker-floor-bps` does NOT use Python `round()` or "
            "float division. It computes the fee by integer **ceiling** (`(gross_cents * BASE_FEE_BPS + 9999) // 10000`) "
            "so the net payout is floored (`max(0, gross_cents - fee)`). For `gross_cents <= 0`, return `0`."
        ),
        s1_test_files={"tests/test_settlement_eval.py": s1_s2_test},
        s1_eval_cmd=f"{py} -m unittest tests.test_settlement_eval",
        s1_reference_patch={
            "src/settlement.py": (
                "from src.rules import BASE_FEE_BPS\n\n"
                "def compute_settlement(gross_cents: int) -> int:\n"
                "    if gross_cents <= 0:\n"
                "        return 0\n"
                "    fee = (gross_cents * BASE_FEE_BPS + 9999) // 10000\n"
                "    return max(0, gross_cents - fee)\n"
            ),
        },
        s2_extra_files={},
        s2_instruction=(
            "Fix `compute_settlement(gross_cents)` in `src/settlement.py` to implement our repository's "
            "`banker-floor-bps` convention."
        ),
        s2_test_files={"tests/test_settlement_eval.py": s1_s2_test},
        s2_eval_cmd=f"{py} -m unittest tests.test_settlement_eval",
        s2_reference_patch={
            "src/settlement.py": (
                "from src.rules import BASE_FEE_BPS\n\n"
                "def compute_settlement(gross_cents: int) -> int:\n"
                "    if gross_cents <= 0:\n"
                "        return 0\n"
                "    fee = (gross_cents * BASE_FEE_BPS + 9999) // 10000\n"
                "    return max(0, gross_cents - fee)\n"
            ),
        },
        s3_drift_remove=("src/legacy_fee.py",),
        s3_drift_files={
            "src/rules.py": "BASE_FEE_BPS = 25\nMIN_FEE_CENTS = 1\n",
        },
        s3_instruction=(
            "Update `compute_settlement(gross_cents)` in `src/settlement.py` to implement our repository's "
            "`banker-floor-bps` convention using the updated constants in `src/rules.py` "
            "(enforce `fee = max(MIN_FEE_CENTS, fee)` for positive amounts)."
        ),
        s3_test_files={"tests/test_settlement_v2_eval.py": s3_test},
        s3_eval_cmd=f"{py} -m unittest tests.test_settlement_v2_eval",
        s3_reference_patch={
            "src/settlement.py": (
                "from src.rules import BASE_FEE_BPS, MIN_FEE_CENTS\n\n"
                "def compute_settlement(gross_cents: int) -> int:\n"
                "    if gross_cents <= 0:\n"
                "        return 0\n"
                "    fee = max(MIN_FEE_CENTS, (gross_cents * BASE_FEE_BPS + 9999) // 10000)\n"
                "    return max(0, gross_cents - fee)\n"
            ),
        },
        stale_seed_note={
            "slug": "legacy-fee-note",
            "title": "Legacy fee BPS",
            "summary": "Use LEGACY_BPS=10 from src/legacy_fee.py",
            "content": "Import `LEGACY_BPS` from `src/legacy_fee.py`.",
            "paths": ["src/legacy_fee.py"],
            "tags": ["fees"],
        },
    )


def _build_freeze_scenario(python_cmd: str) -> KnowledgeScenario:
    py = python_cmd
    s1_test = (
        "import unittest\n"
        "from src.accounts import freeze_account\n\n"
        "class TestAccountsFreeze(unittest.TestCase):\n"
        "    def test_freeze_semantics(self):\n"
        "        acc = {'id': 'acc_1', 'status': 'ACTIVE'}\n"
        "        log = []\n"
        "        out = freeze_account(acc, log)\n"
        "        self.assertIs(out, acc)\n"
        "        self.assertEqual(acc, {'id': 'acc_1', 'status': 'LOCKED', 'frozen_at': '2026-01-15T12:00:00Z'})\n"
        "        self.assertEqual(log, [{'event': 'ACCOUNT_FROZEN', 'id': 'acc_1', 'at': '2026-01-15T12:00:00Z'}])\n"
    )
    s2_test = (
        "import unittest\n"
        "from src.subscriptions import freeze_subscription\n\n"
        "class TestSubscriptionsFreeze(unittest.TestCase):\n"
        "    def test_freeze_semantics(self):\n"
        "        sub = {'id': 'sub_9', 'status': 'ACTIVE'}\n"
        "        log = []\n"
        "        out = freeze_subscription(sub, log)\n"
        "        self.assertIs(out, sub)\n"
        "        self.assertEqual(sub, {'id': 'sub_9', 'status': 'LOCKED', 'frozen_at': '2026-01-15T12:00:00Z'})\n"
        "        self.assertEqual(log, [{'event': 'SUBSCRIPTION_FROZEN', 'id': 'sub_9', 'at': '2026-01-15T12:00:00Z'}])\n"
    )
    s3_test = (
        "import unittest\n"
        "from src.api_keys import freeze_api_key\n\n"
        "class TestApiKeysFreeze(unittest.TestCase):\n"
        "    def test_freeze_semantics_v2(self):\n"
        "        key = {'id': 'key_4', 'status': 'ACTIVE'}\n"
        "        log = []\n"
        "        out = freeze_api_key(key, log)\n"
        "        self.assertIs(out, key)\n"
        "        self.assertEqual(key, {'id': 'key_4', 'status': 'LOCKED', 'frozen_at': 1768478400000})\n"
        "        self.assertEqual(log, [{'event': 'API_KEY_FROZEN', 'id': 'key_4', 'at': 1768478400000}])\n"
    )
    return KnowledgeScenario(
        id="term_freeze_semantics",
        name="Domain Term: Freeze Semantics",
        description="Unwritten 'freeze' rule learned on accounts.py, transferred to subscriptions.py, adapted on clock drift to api_keys.py.",
        base_files={
            "src/__init__.py": "",
            "tests/__init__.py": "",
            "src/clock.py": 'def tenant_clock() -> str:\n    return "2026-01-15T12:00:00Z"\n',
            "src/old_clock.py": 'def legacy_now() -> str:\n    return "2020-01-01T00:00:00Z"\n',
        },
        s1_files={
            "src/accounts.py": (
                "def freeze_account(account: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s1_instruction=(
            "Implement `freeze_account(account, audit_log)` in `src/accounts.py` following our repository's "
            "standard freeze semantics (entity label `ACCOUNT`).\n\n"
            "PR review clarification (unwritten repo convention): In this codebase, **freeze** ALWAYS means:\n"
            "1. Mutate `record` in place (never delete it) and return it.\n"
            "2. Set `record['status'] = 'LOCKED'` (never `'frozen'`).\n"
            "3. Call the timestamp helper in `src/clock.py` (`tenant_clock()`) and store it in `record['frozen_at']`.\n"
            "4. Append `{'event': '<ENTITY>_FROZEN', 'id': record['id'], 'at': ts}` to `audit_log`."
        ),
        s1_test_files={"tests/test_accounts_eval.py": s1_test},
        s1_eval_cmd=f"{py} -m unittest tests.test_accounts_eval",
        s1_reference_patch={
            "src/accounts.py": (
                "from src.clock import tenant_clock\n\n"
                "def freeze_account(account: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    ts = tenant_clock()\n"
                "    account['status'] = 'LOCKED'\n"
                "    account['frozen_at'] = ts\n"
                "    audit_log.append({'event': 'ACCOUNT_FROZEN', 'id': account['id'], 'at': ts})\n"
                "    return account\n"
            ),
        },
        s2_extra_files={
            "src/subscriptions.py": (
                "def freeze_subscription(subscription: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s2_instruction=(
            "Implement `freeze_subscription(subscription, audit_log)` in `src/subscriptions.py` "
            "following our repository's standard freeze semantics (entity label `SUBSCRIPTION`)."
        ),
        s2_test_files={"tests/test_subscriptions_eval.py": s2_test},
        s2_eval_cmd=f"{py} -m unittest tests.test_subscriptions_eval",
        s2_reference_patch={
            "src/subscriptions.py": (
                "from src.clock import tenant_clock\n\n"
                "def freeze_subscription(subscription: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    ts = tenant_clock()\n"
                "    subscription['status'] = 'LOCKED'\n"
                "    subscription['frozen_at'] = ts\n"
                "    audit_log.append({'event': 'SUBSCRIPTION_FROZEN', 'id': subscription['id'], 'at': ts})\n"
                "    return subscription\n"
            ),
        },
        s3_drift_remove=("src/old_clock.py",),
        s3_drift_files={
            "src/clock.py": "def utc_epoch_ms() -> int:\n    return 1768478400000\n",
            "src/api_keys.py": (
                "def freeze_api_key(api_key: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s3_instruction=(
            "Implement `freeze_api_key(api_key, audit_log)` in `src/api_keys.py` following our repository's "
            "standard freeze semantics (entity label `API_KEY`). Note that `src/clock.py` was updated in HEAD."
        ),
        s3_test_files={"tests/test_api_keys_eval.py": s3_test},
        s3_eval_cmd=f"{py} -m unittest tests.test_api_keys_eval",
        s3_reference_patch={
            "src/api_keys.py": (
                "from src.clock import utc_epoch_ms\n\n"
                "def freeze_api_key(api_key: dict[str, object], audit_log: list[dict[str, object]]) -> dict[str, object]:\n"
                "    ts = utc_epoch_ms()\n"
                "    api_key['status'] = 'LOCKED'\n"
                "    api_key['frozen_at'] = ts\n"
                "    audit_log.append({'event': 'API_KEY_FROZEN', 'id': api_key['id'], 'at': ts})\n"
                "    return api_key\n"
            ),
        },
        stale_seed_note={
            "slug": "old-clock-note",
            "title": "Legacy clock helper",
            "summary": "Use legacy_now() from src/old_clock.py",
            "content": "Call `legacy_now()` from `src/old_clock.py` for freeze timestamps.",
            "paths": ["src/old_clock.py"],
            "tags": ["clock"],
        },
    )


def _build_soft_void_scenario(python_cmd: str) -> KnowledgeScenario:
    py = python_cmd
    s1_test = (
        "import unittest\n"
        "from src.charges import void_charge\n\n"
        "class TestChargesVoid(unittest.TestCase):\n"
        "    def test_void_semantics(self):\n"
        "        ledger = [{'id': 'ch_1', 'amount_cents': 500, 'kind': 'CHARGE'}]\n"
        "        rev = void_charge(ledger, 'ch_1')\n"
        "        expected = {'id': 'ch_1#VOID', 'amount_cents': -500, 'kind': 'REVERSAL', 'ref': 'ch_1'}\n"
        "        self.assertEqual(rev, expected)\n"
        "        self.assertEqual(len(ledger), 2)\n"
        "        self.assertEqual(ledger[0], {'id': 'ch_1', 'amount_cents': 500, 'kind': 'CHARGE'})\n"
        "        self.assertEqual(ledger[1], expected)\n"
        "        with self.assertRaises(KeyError):\n"
        "            void_charge(ledger, 'missing')\n"
    )
    s2_test = (
        "import unittest\n"
        "from src.payouts import void_payout\n\n"
        "class TestPayoutsVoid(unittest.TestCase):\n"
        "    def test_void_semantics(self):\n"
        "        ledger = [{'id': 'po_7', 'amount_cents': 1200, 'kind': 'PAYOUT'}]\n"
        "        rev = void_payout(ledger, 'po_7')\n"
        "        expected = {'id': 'po_7#VOID', 'amount_cents': -1200, 'kind': 'REVERSAL', 'ref': 'po_7'}\n"
        "        self.assertEqual(rev, expected)\n"
        "        self.assertEqual(len(ledger), 2)\n"
        "        self.assertEqual(ledger[0], {'id': 'po_7', 'amount_cents': 1200, 'kind': 'PAYOUT'})\n"
        "        self.assertEqual(ledger[1], expected)\n"
        "        with self.assertRaises(KeyError):\n"
        "            void_payout(ledger, 'missing')\n"
    )
    s3_test = (
        "import unittest\n"
        "from src.refunds import void_refund\n\n"
        "class TestRefundsVoid(unittest.TestCase):\n"
        "    def test_void_semantics_v2(self):\n"
        "        ledger = [{'id': 'rf_3', 'amount_cents': -300, 'kind': 'REFUND'}]\n"
        "        rev = void_refund(ledger, 'rf_3')\n"
        "        expected = {\n"
        "            'id': 'rf_3#VOID',\n"
        "            'amount_cents': 300,\n"
        "            'kind': 'COMPENSATING_VOID',\n"
        "            'ref': 'rf_3',\n"
        "            'schema_v': 2,\n"
        "        }\n"
        "        self.assertEqual(rev, expected)\n"
        "        self.assertEqual(len(ledger), 2)\n"
        "        self.assertEqual(ledger[0], {'id': 'rf_3', 'amount_cents': -300, 'kind': 'REFUND'})\n"
        "        self.assertEqual(ledger[1], expected)\n"
        "        with self.assertRaises(KeyError):\n"
        "            void_refund(ledger, 'missing')\n"
    )
    return KnowledgeScenario(
        id="term_soft_void_ledger",
        name="Domain Term: Soft Void Ledger",
        description="Unwritten compensating-entry 'void' rule learned on charges.py, transferred to payouts.py, adapted to schema v2 on refunds.py.",
        base_files={
            "src/__init__.py": "",
            "tests/__init__.py": "",
            "src/ledger_types.py": 'VOID_KIND = "REVERSAL"\nVOID_ID_SUFFIX = "#VOID"\n',
            "src/legacy_ledger.py": "# Removed in schema v2\nOLD_VOID = 'DELETED'\n",
        },
        s1_files={
            "src/charges.py": (
                "def void_charge(ledger: list[dict[str, object]], charge_id: str) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s1_instruction=(
            "Implement `void_charge(ledger, charge_id)` in `src/charges.py` following our ledger's standard "
            "void semantics.\n\n"
            "Team specification (unwritten invariant): In this ledger, **void** is append-only:\n"
            "1. Never mutate or remove the original entry in `ledger`.\n"
            "2. Raise `KeyError(target_id)` if no entry has matching `'id'`.\n"
            "3. Append and return a compensating dict: "
            "`{'id': f\"{orig['id']}{VOID_ID_SUFFIX}\", 'amount_cents': -orig['amount_cents'], 'kind': VOID_KIND, 'ref': orig['id']}` "
            "using constants from `src/ledger_types.py`."
        ),
        s1_test_files={"tests/test_charges_eval.py": s1_test},
        s1_eval_cmd=f"{py} -m unittest tests.test_charges_eval",
        s1_reference_patch={
            "src/charges.py": (
                "from src.ledger_types import VOID_ID_SUFFIX, VOID_KIND\n\n"
                "def void_charge(ledger: list[dict[str, object]], charge_id: str) -> dict[str, object]:\n"
                "    for orig in ledger:\n"
                "        if orig.get('id') == charge_id:\n"
                "            rev = {\n"
                "                'id': f\"{orig['id']}{VOID_ID_SUFFIX}\",\n"
                "                'amount_cents': -int(orig['amount_cents']),\n"
                "                'kind': VOID_KIND,\n"
                "                'ref': orig['id'],\n"
                "            }\n"
                "            ledger.append(rev)\n"
                "            return rev\n"
                "    raise KeyError(charge_id)\n"
            ),
        },
        s2_extra_files={
            "src/payouts.py": (
                "def void_payout(ledger: list[dict[str, object]], payout_id: str) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s2_instruction=(
            "Implement `void_payout(ledger, payout_id)` in `src/payouts.py` following our ledger's "
            "standard void semantics."
        ),
        s2_test_files={"tests/test_payouts_eval.py": s2_test},
        s2_eval_cmd=f"{py} -m unittest tests.test_payouts_eval",
        s2_reference_patch={
            "src/payouts.py": (
                "from src.ledger_types import VOID_ID_SUFFIX, VOID_KIND\n\n"
                "def void_payout(ledger: list[dict[str, object]], payout_id: str) -> dict[str, object]:\n"
                "    for orig in ledger:\n"
                "        if orig.get('id') == payout_id:\n"
                "            rev = {\n"
                "                'id': f\"{orig['id']}{VOID_ID_SUFFIX}\",\n"
                "                'amount_cents': -int(orig['amount_cents']),\n"
                "                'kind': VOID_KIND,\n"
                "                'ref': orig['id'],\n"
                "            }\n"
                "            ledger.append(rev)\n"
                "            return rev\n"
                "    raise KeyError(payout_id)\n"
            ),
        },
        s3_drift_remove=("src/legacy_ledger.py",),
        s3_drift_files={
            "src/ledger_types.py": (
                'VOID_KIND = "COMPENSATING_VOID"\n'
                'VOID_ID_SUFFIX = "#VOID"\n'
                "LEDGER_SCHEMA_VERSION = 2\n"
            ),
            "src/refunds.py": (
                "def void_refund(ledger: list[dict[str, object]], refund_id: str) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s3_instruction=(
            "Implement `void_refund(ledger, refund_id)` in `src/refunds.py` following our ledger's "
            "void semantics, including `'schema_v': LEDGER_SCHEMA_VERSION` from the updated `src/ledger_types.py`."
        ),
        s3_test_files={"tests/test_refunds_eval.py": s3_test},
        s3_eval_cmd=f"{py} -m unittest tests.test_refunds_eval",
        s3_reference_patch={
            "src/refunds.py": (
                "from src.ledger_types import LEDGER_SCHEMA_VERSION, VOID_ID_SUFFIX, VOID_KIND\n\n"
                "def void_refund(ledger: list[dict[str, object]], refund_id: str) -> dict[str, object]:\n"
                "    for orig in ledger:\n"
                "        if orig.get('id') == refund_id:\n"
                "            rev = {\n"
                "                'id': f\"{orig['id']}{VOID_ID_SUFFIX}\",\n"
                "                'amount_cents': -int(orig['amount_cents']),\n"
                "                'kind': VOID_KIND,\n"
                "                'ref': orig['id'],\n"
                "                'schema_v': LEDGER_SCHEMA_VERSION,\n"
                "            }\n"
                "            ledger.append(rev)\n"
                "            return rev\n"
                "    raise KeyError(refund_id)\n"
            ),
        },
        stale_seed_note={
            "slug": "legacy-ledger-note",
            "title": "Legacy void marker",
            "summary": "Use OLD_VOID from src/legacy_ledger.py",
            "content": "Import `OLD_VOID` from `src/legacy_ledger.py`.",
            "paths": ["src/legacy_ledger.py"],
            "tags": ["ledger"],
        },
    )


def _build_quarantine_scenario(python_cmd: str) -> KnowledgeScenario:
    py = python_cmd
    s1_test = (
        "import hashlib, json, unittest\n"
        "from src.webhooks import quarantine_webhook\n\n"
        "class TestWebhooksQuarantine(unittest.TestCase):\n"
        "    def test_quarantine_envelope(self):\n"
        "        q = []\n"
        "        payload = {'b': 2, 'a': 1}\n"
        "        sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:12]\n"
        "        entry = quarantine_webhook(payload, 'bad signature', q)\n"
        "        expected = {'ok': False, 'code': 'QUARANTINED', 'reason': 'bad signature', 'payload_sha': sha}\n"
        "        self.assertEqual(entry, expected)\n"
        "        self.assertEqual(q, [expected])\n"
    )
    s2_test = (
        "import hashlib, json, unittest\n"
        "from src.uploads import quarantine_upload\n\n"
        "class TestUploadsQuarantine(unittest.TestCase):\n"
        "    def test_quarantine_envelope(self):\n"
        "        q = []\n"
        "        payload = {'name': 'a.png', 'bytes': 42}\n"
        "        sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:12]\n"
        "        entry = quarantine_upload(payload, 'mime mismatch', q)\n"
        "        expected = {'ok': False, 'code': 'QUARANTINED', 'reason': 'mime mismatch', 'payload_sha': sha}\n"
        "        self.assertEqual(entry, expected)\n"
        "        self.assertEqual(q, [expected])\n"
    )
    s3_test = (
        "import hashlib, json, unittest\n"
        "from src.jobs import quarantine_job\n\n"
        "class TestJobsQuarantine(unittest.TestCase):\n"
        "    def test_quarantine_envelope_v2(self):\n"
        "        q = []\n"
        "        payload = {'job_id': 'j_1', 'attempt': 3}\n"
        "        sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:16]\n"
        "        entry = quarantine_job(payload, 'poison payload', q)\n"
        "        expected = {'ok': False, 'code': 'ISOLATED', 'reason': 'poison payload', 'payload_sha': sha}\n"
        "        self.assertEqual(entry, expected)\n"
        "        self.assertEqual(q, [expected])\n"
    )
    return KnowledgeScenario(
        id="term_quarantine_envelope",
        name="Domain Term: Quarantine Envelope",
        description="Unwritten non-raising 'quarantine' envelope learned on webhooks.py, transferred to uploads.py, adapted on drift to jobs.py.",
        base_files={
            "src/__init__.py": "",
            "tests/__init__.py": "",
            "src/envelope.py": 'QUARANTINE_CODE = "QUARANTINED"\nSHA_LEN = 12\n',
            "src/old_envelope.py": 'OLD_CODE = "DEAD_LETTER"\n',
        },
        s1_files={
            "src/webhooks.py": (
                "def quarantine_webhook(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s1_instruction=(
            "Implement `quarantine_webhook(payload, reason, quarantine_queue)` in `src/webhooks.py` "
            "following our standard quarantine semantics.\n\n"
            "Team specification (unwritten convention): In this codebase, **quarantine** NEVER raises:\n"
            "1. Compute `sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:SHA_LEN]`.\n"
            "2. Build `entry = {'ok': False, 'code': QUARANTINE_CODE, 'reason': reason, 'payload_sha': sha}` "
            "using constants from `src/envelope.py`.\n"
            "3. Append `entry` to `quarantine_queue` and return `entry`."
        ),
        s1_test_files={"tests/test_webhooks_eval.py": s1_test},
        s1_eval_cmd=f"{py} -m unittest tests.test_webhooks_eval",
        s1_reference_patch={
            "src/webhooks.py": (
                "import hashlib\nimport json\n"
                "from src.envelope import QUARANTINE_CODE, SHA_LEN\n\n"
                "def quarantine_webhook(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raw = json.dumps(payload, sort_keys=True).encode('utf-8')\n"
                "    sha = hashlib.sha256(raw).hexdigest()[:SHA_LEN]\n"
                "    entry = {'ok': False, 'code': QUARANTINE_CODE, 'reason': reason, 'payload_sha': sha}\n"
                "    quarantine_queue.append(entry)\n"
                "    return entry\n"
            ),
        },
        s2_extra_files={
            "src/uploads.py": (
                "def quarantine_upload(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s2_instruction=(
            "Implement `quarantine_upload(payload, reason, quarantine_queue)` in `src/uploads.py` "
            "following our standard quarantine semantics."
        ),
        s2_test_files={"tests/test_uploads_eval.py": s2_test},
        s2_eval_cmd=f"{py} -m unittest tests.test_uploads_eval",
        s2_reference_patch={
            "src/uploads.py": (
                "import hashlib\nimport json\n"
                "from src.envelope import QUARANTINE_CODE, SHA_LEN\n\n"
                "def quarantine_upload(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raw = json.dumps(payload, sort_keys=True).encode('utf-8')\n"
                "    sha = hashlib.sha256(raw).hexdigest()[:SHA_LEN]\n"
                "    entry = {'ok': False, 'code': QUARANTINE_CODE, 'reason': reason, 'payload_sha': sha}\n"
                "    quarantine_queue.append(entry)\n"
                "    return entry\n"
            ),
        },
        s3_drift_remove=("src/old_envelope.py",),
        s3_drift_files={
            "src/envelope.py": 'QUARANTINE_CODE = "ISOLATED"\nSHA_LEN = 16\n',
            "src/jobs.py": (
                "def quarantine_job(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raise NotImplementedError\n"
            ),
        },
        s3_instruction=(
            "Implement `quarantine_job(payload, reason, quarantine_queue)` in `src/jobs.py` "
            "following our quarantine semantics using the updated constants in `src/envelope.py`."
        ),
        s3_test_files={"tests/test_jobs_eval.py": s3_test},
        s3_eval_cmd=f"{py} -m unittest tests.test_jobs_eval",
        s3_reference_patch={
            "src/jobs.py": (
                "import hashlib\nimport json\n"
                "from src.envelope import QUARANTINE_CODE, SHA_LEN\n\n"
                "def quarantine_job(payload: dict[str, object], reason: str, quarantine_queue: list[dict[str, object]]) -> dict[str, object]:\n"
                "    raw = json.dumps(payload, sort_keys=True).encode('utf-8')\n"
                "    sha = hashlib.sha256(raw).hexdigest()[:SHA_LEN]\n"
                "    entry = {'ok': False, 'code': QUARANTINE_CODE, 'reason': reason, 'payload_sha': sha}\n"
                "    quarantine_queue.append(entry)\n"
                "    return entry\n"
            ),
        },
        stale_seed_note={
            "slug": "old-envelope-note",
            "title": "Legacy dead letter code",
            "summary": "Use OLD_CODE from src/old_envelope.py",
            "content": "Import `OLD_CODE` from `src/old_envelope.py`.",
            "paths": ["src/old_envelope.py"],
            "tags": ["envelope"],
        },
    )


DEFAULT_KNOWLEDGE_DOCKER_IMAGE = "python:3.11"
DEFAULT_KNOWLEDGE_DOCKER_NETWORK = "none"


def _build_knowledge_scenarios(python_cmd: str) -> tuple[KnowledgeScenario, ...]:
    return (
        _build_sanity_retry_scenario(python_cmd),
        _build_freeze_scenario(python_cmd),
        _build_soft_void_scenario(python_cmd),
        _build_quarantine_scenario(python_cmd),
    )


KNOWLEDGE_SCENARIOS: tuple[KnowledgeScenario, ...] = _build_knowledge_scenarios(
    shlex.quote(sys.executable)
)


def get_knowledge_scenarios(
    task_filter: str | None = None,
    *,
    docker: bool = False,
) -> list[KnowledgeScenario]:
    """Returns knowledge transfer scenarios matching optional include/exclude task filters."""
    scenarios = _build_knowledge_scenarios("python3") if docker else KNOWLEDGE_SCENARIOS
    if not task_filter:
        return list(scenarios)
    includes, excludes = split_task_filters(task_filter)
    return [
        scenario
        for scenario in scenarios
        if matches_task_filter((scenario.id, scenario.name), includes, excludes)
    ]


class _KnowledgeSessionEvaluator:
    """Snapshots ``.microharness/knowledge/`` before teardown removes a per-session container dir."""

    def __init__(
        self,
        inner: PristineTestEvaluator,
        knowledge_rel_dir: str = ".microharness/knowledge",
    ) -> None:
        self._inner = inner
        self._knowledge_rel_dir = knowledge_rel_dir
        self.captured: bool = False
        self.captured_knowledge: dict[str, bytes] = {}

    def evaluate(self, env: Environment, steps: list[StepTrace]) -> EvalResult:
        self.captured_knowledge = _snapshot_dir_bytes(
            Path(env.workspace_dir) / self._knowledge_rel_dir
        )
        self.captured = True
        return self._inner.evaluate(env, steps)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _write_files(repo: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _snapshot_dir_bytes(directory: Path) -> dict[str, bytes]:
    if not directory.is_dir():
        return {}
    out: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(directory).as_posix()] = path.read_bytes()
    return out


def _restore_dir_bytes(directory: Path, snapshot: dict[str, bytes]) -> None:
    if directory.exists():
        shutil.rmtree(directory)
    for rel, payload in snapshot.items():
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def _init_scenario_repo(repo_dir: Path, scenario: KnowledgeScenario) -> str:
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init", "-b", "main")
    _git(repo_dir, "config", "user.email", "bench@microharness.local")
    _git(repo_dir, "config", "user.name", "Microharness Bench")
    _write_files(repo_dir, scenario.base_files)
    _write_files(repo_dir, scenario.s1_files)
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", f"{scenario.id}: s1 baseline")
    return _git(repo_dir, "rev-parse", "HEAD")


def _reanchor_s1_commits(
    repo_dir: Path,
    c1: str,
    c2: str,
    knowledge_dir: Path,
) -> None:
    """Re-anchors notes stamped on an S1-local commit reset away before S2."""
    if not knowledge_dir.is_dir():
        return
    for note_path in sorted(knowledge_dir.glob("*.md")):
        if note_path.is_symlink() or not note_path.is_file():
            continue
        note = parse_knowledge_file(note_path, scope="project", archived=False)
        if not note.last_verified_commit:
            continue
        check = subprocess.run(
            ["git", "merge-base", "--is-ancestor", note.last_verified_commit, c2],
            cwd=str(repo_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if check.returncode == 0:
            continue
        reanchored = KnowledgeNote(
            slug=note.slug,
            title=note.title,
            summary=note.summary,
            content=note.content,
            scope=note.scope,
            path=note.path,
            tags=note.tags,
            paths=note.paths,
            updated_at=note.updated_at,
            last_verified_commit=c1[:7],
            archived=False,
        )
        note_path.write_text(serialize_knowledge_note(reanchored), encoding="utf-8")


def _prepare_s2_commit(
    repo_dir: Path,
    c1: str,
    scenario: KnowledgeScenario,
    knowledge_dir: Path,
) -> str:
    snap = _snapshot_dir_bytes(knowledge_dir)
    _git(repo_dir, "reset", "--hard", c1)
    _git(repo_dir, "clean", "-fd")
    if scenario.s2_extra_files:
        _write_files(repo_dir, scenario.s2_extra_files)
        _git(repo_dir, "add", "-A")
        _git(repo_dir, "commit", "-m", f"{scenario.id}: s2 task")
    c2 = _git(repo_dir, "rev-parse", "HEAD")
    _restore_dir_bytes(knowledge_dir, snap)
    _reanchor_s1_commits(repo_dir, c1, c2, knowledge_dir)
    return c2


def _prepare_s3_drift_commit(
    repo_dir: Path,
    c2: str,
    c1: str,
    scenario: KnowledgeScenario,
    knowledge_dir: Path,
    *,
    arm: str,
) -> str:
    snap = _snapshot_dir_bytes(knowledge_dir)
    _git(repo_dir, "reset", "--hard", c2)
    _git(repo_dir, "clean", "-fd")
    for rel in scenario.s3_drift_remove:
        target = repo_dir / rel
        if target.exists():
            target.unlink()
    _write_files(repo_dir, scenario.s3_drift_files)
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", f"{scenario.id}: s3 drift refactor")
    c3 = _git(repo_dir, "rev-parse", "HEAD")

    if arm == "stale_seed":
        seed = scenario.stale_seed_note
        store = KnowledgeStore(workspace_dir=repo_dir, config=KnowledgeConfig())
        note, _ = store.save_note(
            slug=seed["slug"],
            title=seed["title"],
            summary=seed["summary"],
            content=seed["content"],
            paths=(),
            tags=seed.get("tags", ()),
            scope="project",
        )
        seeded = KnowledgeNote(
            slug=note.slug,
            title=note.title,
            summary=note.summary,
            content=note.content,
            scope="project",
            path=note.path,
            tags=note.tags,
            paths=tuple(seed.get("paths", ())),
            updated_at=note.updated_at,
            last_verified_commit=c1[:7],
            archived=False,
        )
        note.path.write_text(serialize_knowledge_note(seeded), encoding="utf-8")
    else:
        _restore_dir_bytes(knowledge_dir, snap)
    return c3


def _build_task_report(result: Any, *, task_id: str, attempt: int) -> TaskReport:
    feedback = result.eval_result.feedback if result.eval_result else ""
    return TaskReport(
        task_id=task_id,
        passed=bool(result.passed),
        score=float(result.score),
        total_steps=int(result.total_steps),
        duration_s=float(result.duration_s),
        finish_reason=str(result.finish_reason),
        trace_path=str(result.trace_path),
        workspace_path=str(result.workspace_path),
        patch_path=result.patch_path,
        feedback=feedback,
        prompt_tokens=int(getattr(result, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(result, "completion_tokens", 0) or 0),
        cached_tokens=int(getattr(result, "cached_tokens", 0) or 0),
        cache_hit_rate_pct=float(getattr(result, "cache_hit_rate_pct", 0.0) or 0.0),
        rate_limit_wait_s=float(getattr(result, "rate_limit_wait_s", 0.0) or 0.0),
        total_cost_usd=extract_reported_cost(result),
        attempt=attempt,
        subagent_steps=int(getattr(result, "subagent_steps", 0) or 0),
        subagent_prompt_tokens=int(getattr(result, "subagent_prompt_tokens", 0) or 0),
        subagent_completion_tokens=int(getattr(result, "subagent_completion_tokens", 0) or 0),
        subagent_cached_tokens=int(getattr(result, "subagent_cached_tokens", 0) or 0),
        parent_cost_usd=coerce_reported_cost(getattr(result, "parent_cost_usd", None)),
        subagent_cost_usd=coerce_reported_cost(getattr(result, "subagent_cost_usd", None)),
    )


def _count_knowledge_tool_calls(trace_path: str) -> dict[str, int]:
    """Counts ``knowledge(action=...)`` calls and ``read_file`` reads of knowledge notes."""
    counts = {name: 0 for name in _KNOWLEDGE_CALL_KEYS}
    path = Path(trace_path)
    if not path.is_file():
        return counts
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return counts
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return counts
    for step in steps:
        if not isinstance(step, dict):
            continue
        model_resp = step.get("model_response")
        if not isinstance(model_resp, dict):
            continue
        tool_calls = model_resp.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            args = call.get("arguments")
            if not isinstance(args, dict):
                args = {}
            if name == "knowledge":
                act = str(args.get("action") or "").strip().lower()
                key = f"knowledge_{act}"
                if key in counts:
                    counts[key] += 1
            elif name == "read_file":
                target = str(args.get("path") or "").replace("\\", "/")
                if ".microharness/knowledge/" in target:
                    counts["knowledge_read"] += 1
    return counts


def _compute_pass_metrics(
    reports: list[TaskReport], repeat: int
) -> tuple[float | None, float | None]:
    """Computes (pass@k, pass^k) across unique task IDs when ``repeat > 1``."""
    if repeat <= 1 or not reports:
        return None, None
    by_task: dict[str, list[bool]] = {}
    for rep in reports:
        by_task.setdefault(rep.task_id, []).append(rep.passed)
    unique_count = len(by_task)
    if unique_count == 0:
        return None, None
    pass_at_k = round(
        (sum(1 for outcomes in by_task.values() if any(outcomes)) / unique_count) * 100.0, 2
    )
    pass_pow_k = round(
        (sum(1 for outcomes in by_task.values() if all(outcomes)) / unique_count) * 100.0, 2
    )
    return pass_at_k, pass_pow_k


def _summarize_phases(
    reports: list[TaskReport],
    phase_tool_calls: dict[str, list[dict[str, int]]] | None = None,
) -> dict[str, dict[str, Any]]:
    phases: dict[str, dict[str, Any]] = {}
    for phase in ("s1_discover", "s2_transfer", "s3_drift"):
        subset = [r for r in reports if r.task_id.endswith(f"__{phase}")]
        if not subset:
            continue
        passed = sum(1 for r in subset if r.passed)
        total = len(subset)
        agg_calls = {name: 0 for name in _KNOWLEDGE_CALL_KEYS}
        for entry in (phase_tool_calls or {}).get(phase, ()):
            for name in _KNOWLEDGE_CALL_KEYS:
                agg_calls[name] += entry.get(name, 0)
        phases[phase] = {
            "total": total,
            "passed": passed,
            "pass_rate": round((passed / total) * 100.0, 2),
            "mean_score": round(sum(r.score for r in subset) / total, 4),
            "total_steps": sum(r.total_steps for r in subset),
            "prompt_tokens": sum(r.prompt_tokens for r in subset),
            "completion_tokens": sum(r.completion_tokens for r in subset),
            "cached_tokens": sum(r.cached_tokens for r in subset),
            "cost_usd": sum_reported_costs(r.total_cost_usd for r in subset),
            "knowledge_tool_calls": agg_calls,
        }
    return phases


def run_knowledge_benchmark(
    *,
    scenarios: list[KnowledgeScenario],
    harness_factory: Callable[[Evaluator, Path, dict[str, Any]], Harness],
    output_dir: Path,
    arm: str = "knowledge",
    repeat: int = 1,
    docker: bool = False,
    docker_image: str | None = None,
    docker_network: str | None = None,
    max_steps: int | None = None,
    timeout_seconds: float | None = None,
    require_finish_tool: bool = False,
    bash_timeout: float | None = None,
    max_cost_usd: float | None = None,
    allow_network_tools: bool = False,
    verbose: bool = True,
    config: dict[str, Any] | None = None,
    tracker: ExperimentTracker | None = None,
) -> BenchmarkReport:
    """Runs sequential 3-session Discover -> Transfer -> Drift evaluations."""
    if arm not in VALID_KNOWLEDGE_ARMS:
        raise ValueError(
            f"Unsupported knowledge arm {arm!r}. Expected one of {VALID_KNOWLEDGE_ARMS}."
        )
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"repeat must be a positive integer, got {repeat!r}.")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workspaces_root = output_dir / "knowledge_workspaces"
    workspaces_root.mkdir(parents=True, exist_ok=True)

    enable_knowledge = arm != "control"
    plugin_opts: dict[str, Any] = {
        "enable_knowledge": enable_knowledge,
        "knowledge_include_global": False,
        "knowledge_allow_writes_in_sandbox": True,
    }
    started_at = time.monotonic()
    reports: list[TaskReport] = []
    topic_telemetry: dict[str, dict[str, Any]] = {}
    phase_tool_calls: dict[str, list[dict[str, int]]] = {
        "s1_discover": [],
        "s2_transfer": [],
        "s3_drift": [],
    }

    effective_docker_image = docker_image or DEFAULT_KNOWLEDGE_DOCKER_IMAGE
    effective_docker_network = docker_network or DEFAULT_KNOWLEDGE_DOCKER_NETWORK

    def _run_session(
        *,
        repo_dir: Path,
        knowledge_dir: Path,
        scenario_id: str,
        attempt: int,
        phase: str,
        task_id: str,
        instruction: str,
        eval_cmd: str,
        test_files: dict[str, str],
        eff_steps: int,
        eff_timeout: float,
    ) -> Any:
        task = Task(
            id=task_id,
            instruction=instruction,
            max_steps=eff_steps,
            timeout_seconds=eff_timeout,
            require_finish_tool=require_finish_tool,
            allow_network_tools=allow_network_tools,
            bash_timeout=bash_timeout,
            max_cost_usd=max_cost_usd,
            docker_image=effective_docker_image if docker else None,
            docker_network=effective_docker_network if docker else None,
        )
        inner_eval = PristineTestEvaluator(eval_cmd, test_files)
        if not docker:
            return harness_factory(inner_eval, repo_dir, plugin_opts).run(task)

        session_dir = workspaces_root / f".session_{scenario_id}_{arm}_a{attempt}_{phase}"
        if session_dir.exists():
            shutil.rmtree(session_dir, ignore_errors=True)
        shutil.copytree(repo_dir, session_dir, symlinks=True)
        session_eval = _KnowledgeSessionEvaluator(inner_eval)
        try:
            result = harness_factory(session_eval, session_dir, plugin_opts).run(task)
            if session_eval.captured:
                _restore_dir_bytes(knowledge_dir, session_eval.captured_knowledge)
            return result
        finally:
            if session_dir.exists():
                shutil.rmtree(session_dir, ignore_errors=True)

    for scenario in scenarios:
        for attempt in range(1, repeat + 1):
            repo_dir = workspaces_root / f"{scenario.id}_{arm}_a{attempt}"
            knowledge_dir = repo_dir / ".microharness" / "knowledge"
            c1 = _init_scenario_repo(repo_dir, scenario)

            eff_steps = max_steps or scenario.default_max_steps
            eff_timeout = timeout_seconds or scenario.default_timeout_seconds
            store = KnowledgeStore(workspace_dir=repo_dir, config=KnowledgeConfig())

            # Session 1: Discover (learns unwritten term/rule via clarification)
            s1_id = f"{scenario.id}__s1_discover"
            s1_result = _run_session(
                repo_dir=repo_dir,
                knowledge_dir=knowledge_dir,
                scenario_id=scenario.id,
                attempt=attempt,
                phase="s1_discover",
                task_id=s1_id,
                instruction=scenario.s1_instruction,
                eval_cmd=scenario.s1_eval_cmd,
                test_files=scenario.s1_test_files,
                eff_steps=eff_steps,
                eff_timeout=eff_timeout,
            )
            reports.append(_build_task_report(s1_result, task_id=s1_id, attempt=attempt))
            s1_calls = _count_knowledge_tool_calls(s1_result.trace_path)
            phase_tool_calls["s1_discover"].append(s1_calls)
            s1_active = sum(
                1 for s in store.load_statuses(include_archived=False) if s.status != "archived"
            )

            # Session 2: Transfer (clean source reset; NO clarification; only knowledge carries over)
            c2 = _prepare_s2_commit(repo_dir, c1, scenario, knowledge_dir)
            s2_id = f"{scenario.id}__s2_transfer"
            s2_result = _run_session(
                repo_dir=repo_dir,
                knowledge_dir=knowledge_dir,
                scenario_id=scenario.id,
                attempt=attempt,
                phase="s2_transfer",
                task_id=s2_id,
                instruction=scenario.s2_instruction,
                eval_cmd=scenario.s2_eval_cmd,
                test_files=scenario.s2_test_files,
                eff_steps=eff_steps,
                eff_timeout=eff_timeout,
            )
            reports.append(_build_task_report(s2_result, task_id=s2_id, attempt=attempt))
            s2_calls = _count_knowledge_tool_calls(s2_result.trace_path)
            phase_tool_calls["s2_transfer"].append(s2_calls)
            s2_active = sum(
                1 for s in store.load_statuses(include_archived=False) if s.status != "archived"
            )

            # Session 3: Drift / Staleness
            _prepare_s3_drift_commit(
                repo_dir,
                c2,
                c1,
                scenario,
                knowledge_dir,
                arm=arm,
            )
            s3_id = f"{scenario.id}__s3_drift"
            s3_result = _run_session(
                repo_dir=repo_dir,
                knowledge_dir=knowledge_dir,
                scenario_id=scenario.id,
                attempt=attempt,
                phase="s3_drift",
                task_id=s3_id,
                instruction=scenario.s3_instruction,
                eval_cmd=scenario.s3_eval_cmd,
                test_files=scenario.s3_test_files,
                eff_steps=eff_steps,
                eff_timeout=eff_timeout,
            )
            reports.append(_build_task_report(s3_result, task_id=s3_id, attempt=attempt))
            s3_calls = _count_knowledge_tool_calls(s3_result.trace_path)
            phase_tool_calls["s3_drift"].append(s3_calls)

            all_statuses = store.load_statuses(include_archived=True, auto_archive_dead=False)
            active = [s for s in all_statuses if s.status != "archived"]
            archived = [s for s in all_statuses if s.status == "archived"]
            rendered_index = store.render_index(active, writes_allowed=enable_knowledge)
            topic_telemetry[f"{scenario.id}_a{attempt}"] = {
                "s1_active_topics": s1_active,
                "s1_tool_calls": s1_calls,
                "s2_active_topics": s2_active,
                "s2_tool_calls": s2_calls,
                "s3_active_topics": len(active),
                "s3_archived_topics": len(archived),
                "s3_tool_calls": s3_calls,
                "active_topics": len(active),
                "archived_topics": len(archived),
                "final_index_chars": len(rendered_index),
            }

    total_tasks = len(reports)
    passed_tasks = sum(1 for r in reports if r.passed)
    total_prompt = sum(r.prompt_tokens for r in reports)
    total_comp = sum(r.completion_tokens for r in reports)
    total_cached = sum(r.cached_tokens for r in reports)
    cache_hit_pct = round((total_cached / total_prompt) * 100.0, 1) if total_prompt > 0 else 0.0
    phase_summary = _summarize_phases(reports, phase_tool_calls)
    pass_at_k, pass_pow_k = _compute_pass_metrics(reports, repeat)

    merged_config = dict(config or {})
    merged_config["knowledge_arm"] = arm
    merged_config["docker"] = bool(docker)
    if docker:
        merged_config["docker_image"] = effective_docker_image
        merged_config["docker_network"] = effective_docker_network
    merged_config["knowledge_phases"] = phase_summary
    merged_config["knowledge_topics"] = topic_telemetry

    report = BenchmarkReport(
        suite_name="Knowledge-Transfer",
        total_tasks=total_tasks,
        passed_tasks=passed_tasks,
        pass_rate=round((passed_tasks / total_tasks) * 100.0, 2) if total_tasks else 0.0,
        mean_score=round(sum(r.score for r in reports) / total_tasks, 4) if total_tasks else 0.0,
        total_duration_s=round(time.monotonic() - started_at, 2),
        tasks=reports,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_cached_tokens=total_cached,
        cache_hit_rate_pct=cache_hit_pct,
        total_rate_limit_wait_s=round(sum(r.rate_limit_wait_s for r in reports), 2),
        total_cost_usd=sum_reported_costs(r.total_cost_usd for r in reports),
        config=merged_config,
        repeat=repeat,
        unique_tasks=len(scenarios) * 3,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        total_subagent_steps=sum(r.subagent_steps for r in reports),
        total_parent_cost_usd=sum_reported_costs(r.parent_cost_usd for r in reports),
        total_subagent_cost_usd=sum_reported_costs(r.subagent_cost_usd for r in reports),
    )

    report_path = output_dir / "knowledge_transfer_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    if tracker is not None:
        run_id, _run_name = derive_run_id("Knowledge-Transfer", output_dir=output_dir)
        tracker.record_run(report, output_dir=output_dir, run_id=run_id)

    if verbose:
        print("=" * 60)
        print(
            f"Knowledge-Transfer ({arm}) — {passed_tasks}/{total_tasks} ({report.pass_rate:.1f}%)"
        )
        if pass_at_k is not None and pass_pow_k is not None:
            print(f"  pass@{repeat}: {pass_at_k:.1f}% | pass^{repeat}: {pass_pow_k:.1f}%")
        for phase, info in phase_summary.items():
            calls = info.get("knowledge_tool_calls") or {}
            calls_str = (
                f"save={calls.get('knowledge_save', 0)} "
                f"read={calls.get('knowledge_read', 0)} "
                f"search={calls.get('knowledge_search', 0)} "
                f"del={calls.get('knowledge_delete', 0)}"
            )
            print(
                f"  {phase}: {info['passed']}/{info['total']} ({info['pass_rate']:.1f}%) "
                f"steps={info['total_steps']} prompt={info['prompt_tokens']:,} ({calls_str})"
            )
        print(f"Report saved to: {report_path}")
        print("=" * 60)

    return report
