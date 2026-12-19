"""Zero-dependency central CSV experiment tracking and historical backfill."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import re
import subprocess
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from core.defaults import load_defaults
from core.presets import AgentPreset, discover_preset_subagents, resolve_preset
from core.subagents import BUILTIN_SUBAGENTS, Subagent, discover_subagents
from core.usage import (
    TokenUsage,
    coerce_reported_cost,
    extract_reported_cost,
    normalize_usage,
    sum_reported_costs,
)

if TYPE_CHECKING:
    from benchmarks.runner import BenchmarkReport, TaskReport

_DEFAULTS = load_defaults()

_NON_BENCHMARK_DIR_PREFIXES: tuple[str, ...] = (
    "interactive_session_",
    "tui_session_",
    "acp_sess_",
    "acp_load_",
    "acp_fork_",
    "user_task_",
    "fix_calculator_bug_",
    "write_greeting_",
)
_NON_BENCHMARK_TASK_IDS: frozenset[str] = frozenset(
    {
        "interactive_session",
        "tui_session",
        "user_task",
        "fix_calculator_bug",
        "write_greeting",
    }
)


def _is_non_benchmark_name(name: str) -> bool:
    """Returns True for interactive/ACP/demo run directories and task IDs."""
    normalized = name.strip()
    if not normalized:
        return False
    return normalized in _NON_BENCHMARK_TASK_IDS or normalized.startswith(
        _NON_BENCHMARK_DIR_PREFIXES
    )


DEFAULT_RUNS_CSV: str = str(_DEFAULTS["experiments_runs_csv"])
DEFAULT_TASKS_CSV: str = str(_DEFAULTS["experiments_tasks_csv"])
DEFAULT_LIST_LIMIT: int = int(_DEFAULTS["experiments_list_limit"])

RUN_COLUMNS: tuple[str, ...] = (
    "run_id",
    "run_name",
    "timestamp_utc",
    "suite_name",
    "harness_version",
    "git_commit",
    "git_dirty",
    "provider",
    "model",
    "reasoning_effort",
    "max_steps",
    "max_context_tokens",
    "trigger_ratio",
    "bash_timeout",
    "max_cost_usd",
    "docker",
    "task_filter",
    "preset",
    "subagents",
    "total_tasks",
    "passed_tasks",
    "pass_rate",
    "mean_score",
    "repeat",
    "pass_at_k",
    "pass_pow_k",
    "total_steps",
    "duration_s",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "cache_hit_rate_pct",
    "rate_limit_wait_s",
    "total_cost_usd",
    "escalated_tasks",
    "checkpoint_source",
    "checkpoint_step",
    "replay_agent",
    "report_path",
)

TASK_COLUMNS: tuple[str, ...] = (
    "run_id",
    "run_name",
    "timestamp_utc",
    "suite_name",
    "harness_version",
    "git_commit",
    "provider",
    "model",
    "reasoning_effort",
    "task_id",
    "attempt",
    "passed",
    "score",
    "total_steps",
    "subagent_steps",
    "duration_s",
    "finish_reason",
    "escalated",
    "escalation_reason",
    "escalated_from",
    "escalated_to",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "cache_hit_rate_pct",
    "subagent_prompt_tokens",
    "subagent_cached_tokens",
    "subagent_completion_tokens",
    "rate_limit_wait_s",
    "parent_cost_usd",
    "subagent_cost_usd",
    "total_cost_usd",
    "checkpoint_source",
    "checkpoint_step",
    "replay_agent",
    "checkpoint_source_passed",
    "checkpoint_workspace_source",
    "trace_path",
    "patch_path",
)


@runtime_checkable
class ExperimentTracker(Protocol):
    """Protocol for persisting aggregated benchmark runs and task-level outcomes."""

    def record_run(
        self,
        report: BenchmarkReport,
        *,
        output_dir: Path | None = None,
        run_id: str | None = None,
    ) -> Any: ...


def _utc_now_iso() -> str:
    """Returns the current UTC timestamp formatted in ISO-8601 with trailing 'Z'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _get_package_version() -> str:
    """Returns the installed microharness package version."""
    from core import __version__

    return __version__


def collect_agent_metadata(repo_dir: Path | str | None = None) -> dict[str, Any]:
    """Collects package version and git commit/dirty state when inside a git repo."""
    cwd = Path(repo_dir).resolve() if repo_dir else Path.cwd().resolve()
    git_commit = ""
    git_dirty: bool | None = None

    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if rev.returncode == 0:
            git_commit = rev.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if status.returncode == 0:
                git_dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "harness_version": _get_package_version(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def collect_subagents_summary(
    global_dir: Path | str | None = None,
    target_dir: Path | str | None = None,
    *,
    preset: AgentPreset | str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Builds a compact sorted config snapshot of discovered and built-in subagents."""
    if preset is None:
        subagents = discover_subagents(target_dir, global_dir=global_dir)
    else:
        resolved = resolve_preset(preset, workspace=target_dir, global_dir=global_dir)
        subagents: dict[str, Subagent] = (
            dict(BUILTIN_SUBAGENTS) if resolved.include_builtin_subagents else {}
        )
        if resolved.inherit_global and global_dir is not None:
            subagents.update(discover_subagents(None, global_dir, include_builtins=False))
        subagents.update(discover_preset_subagents(resolved))
        if resolved.inherit_project and target_dir is not None:
            subagents.update(discover_subagents(target_dir, None, include_builtins=False))

    summary: dict[str, dict[str, Any]] = {}
    for name in sorted(subagents):
        spec = subagents[name]
        entry: dict[str, Any] = {"scope": spec.scope, "read_only": spec.read_only}
        if spec.model is not None:
            entry["model"] = spec.model
        if spec.effort is not None:
            entry["effort"] = spec.effort
        if spec.max_steps is not None:
            entry["max_steps"] = spec.max_steps
        if spec.tools is not None:
            entry["tools"] = list(spec.tools)
        summary[name] = entry
    return summary


def derive_run_id(
    suite_name: str,
    *,
    output_dir: Path | str | None = None,
    explicit_run_id: str | None = None,
    timestamp_utc: str | None = None,
) -> tuple[str, str]:
    """Derives a deterministic ``(run_id, run_name)`` pair for CSV upsert."""
    slug = suite_name.lower().replace("-", "_").replace(" ", "_")
    if output_dir is not None:
        resolved = Path(output_dir).resolve()
        report_key = str(resolved / f"{slug}_report.json")
        digest = hashlib.sha256(report_key.encode("utf-8")).hexdigest()[:8]
        run_name = resolved.name or slug
        run_id = explicit_run_id or f"{run_name}@{digest}"
        return run_id, run_name

    ts = (timestamp_utc or _utc_now_iso()).replace(":", "").replace("-", "")
    if explicit_run_id:
        return explicit_run_id, explicit_run_id
    run_id = f"{slug}_{ts}"
    return run_id, run_id


def _format_scalar(value: Any) -> str:
    """Formats scalar/JSON values consistently for CSV serialization."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return str(value)


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Reads an existing CSV into ``(header, rows)``."""
    if not csv_path.is_file():
        return [], []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return header, rows


_CSV_LOCK = threading.RLock()


def _upsert_csv_rows(
    csv_path: Path,
    fieldnames: tuple[str, ...],
    new_rows: list[dict[str, str]],
    key_fields: tuple[str, ...],
    *,
    default_keys: Mapping[str, str] | None = None,
) -> None:
    """Thread-safely and atomically upserts ``new_rows`` into ``csv_path`` keyed by ``key_fields``."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    defaults = default_keys or {}
    with _CSV_LOCK:
        existing_header, existing_rows = _read_csv_rows(csv_path)

        merged_fields: list[str] = list(fieldnames)
        for col in existing_header:
            if col not in merged_fields:
                merged_fields.append(col)

        def _row_key(row: Mapping[str, str]) -> tuple[str, ...]:
            return tuple(row.get(k) or defaults.get(k, "") for k in key_fields)

        index_by_key: dict[tuple[str, ...], int] = {}
        output_rows: list[dict[str, str]] = []
        for row in existing_rows:
            normalized_existing = {col: row.get(col, "") for col in merged_fields}
            for k, v in defaults.items():
                if k in normalized_existing and not normalized_existing[k]:
                    normalized_existing[k] = v
            key = _row_key(normalized_existing)
            if all(key) and key not in index_by_key:
                index_by_key[key] = len(output_rows)
            output_rows.append(normalized_existing)

        for row in new_rows:
            normalized = {col: row.get(col, "") for col in merged_fields}
            for k, v in defaults.items():
                if k in normalized and not normalized[k]:
                    normalized[k] = v
            key = _row_key(normalized)
            if key in index_by_key:
                pos = index_by_key[key]
                # Preserve non-empty original timestamp_utc if caller passed the same timestamp fallback.
                if not normalized.get("timestamp_utc") and output_rows[pos].get("timestamp_utc"):
                    normalized["timestamp_utc"] = output_rows[pos]["timestamp_utc"]
                output_rows[pos] = normalized
            else:
                if all(key):
                    index_by_key[key] = len(output_rows)
                output_rows.append(normalized)

        tmp_path = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=merged_fields)
            writer.writeheader()
            writer.writerows(output_rows)
        os.replace(tmp_path, csv_path)


class CsvExperimentTracker:
    """Persists benchmark run summaries and per-task outcomes to central CSV files."""

    def __init__(
        self,
        base_dir: Path | str,
        *,
        runs_filename: str = DEFAULT_RUNS_CSV,
        tasks_filename: str = DEFAULT_TASKS_CSV,
        auto_collect_agent_metadata: bool = True,
    ):
        self.base_dir = Path(base_dir).resolve()
        self.runs_csv_path = self.base_dir / runs_filename
        self.tasks_csv_path = self.base_dir / tasks_filename
        self.auto_collect_agent_metadata = auto_collect_agent_metadata

    def _existing_timestamp(self, run_id: str) -> str:
        _, rows = _read_csv_rows(self.runs_csv_path)
        for row in rows:
            if row.get("run_id") == run_id and row.get("timestamp_utc"):
                return row["timestamp_utc"]
        return ""

    def record_run(
        self,
        report: BenchmarkReport,
        *,
        output_dir: Path | None = None,
        run_id: str | None = None,
    ) -> tuple[Path, Path]:
        """Upserts one summary row and per-task rows for ``report``."""
        cfg = dict(report.config or {})
        meta: dict[str, Any] = {}
        if self.auto_collect_agent_metadata and any(
            k not in cfg for k in ("harness_version", "git_commit", "git_dirty")
        ):
            meta = collect_agent_metadata()

        slug = report.suite_name.lower().replace("-", "_").replace(" ", "_")
        report_path = ""
        if output_dir is not None:
            candidate = Path(output_dir).resolve() / f"{slug}_report.json"
            if candidate.is_file():
                report_path = str(candidate)

        resolved_run_id, run_name = derive_run_id(
            report.suite_name,
            output_dir=output_dir,
            explicit_run_id=run_id,
            timestamp_utc=_format_scalar(cfg.get("timestamp_utc")) or None,
        )

        timestamp_utc = (
            _format_scalar(cfg.get("timestamp_utc"))
            or self._existing_timestamp(resolved_run_id)
            or _utc_now_iso()
        )
        harness_version = _format_scalar(
            cfg.get("harness_version") if "harness_version" in cfg else meta.get("harness_version")
        )
        git_commit = _format_scalar(
            cfg.get("git_commit") if "git_commit" in cfg else meta.get("git_commit")
        )
        git_dirty = _format_scalar(
            cfg.get("git_dirty") if "git_dirty" in cfg else meta.get("git_dirty")
        )
        provider = _format_scalar(cfg.get("provider"))
        model = _format_scalar(cfg.get("model"))
        reasoning_effort = _format_scalar(cfg.get("reasoning_effort"))

        total_steps = sum(t.total_steps for t in report.tasks)

        run_row = {
            "run_id": resolved_run_id,
            "run_name": run_name,
            "timestamp_utc": timestamp_utc,
            "suite_name": report.suite_name,
            "harness_version": harness_version,
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "provider": provider,
            "model": model,
            "reasoning_effort": reasoning_effort,
            "max_steps": _format_scalar(cfg.get("max_steps")),
            "max_context_tokens": _format_scalar(cfg.get("max_context_tokens")),
            "trigger_ratio": _format_scalar(cfg.get("trigger_ratio")),
            "bash_timeout": _format_scalar(cfg.get("bash_timeout")),
            "max_cost_usd": _format_scalar(cfg.get("max_cost_usd")),
            "docker": _format_scalar(cfg.get("docker")),
            "task_filter": _format_scalar(cfg.get("task_filter")),
            "preset": _format_scalar(cfg.get("preset")),
            "subagents": _format_scalar(cfg.get("subagents")),
            "total_tasks": str(report.total_tasks),
            "passed_tasks": str(report.passed_tasks),
            "pass_rate": f"{report.pass_rate:.2f}",
            "mean_score": f"{report.mean_score:.4f}",
            "repeat": str(report.repeat),
            "pass_at_k": f"{report.pass_at_k:.2f}" if report.pass_at_k is not None else "",
            "pass_pow_k": f"{report.pass_pow_k:.2f}" if report.pass_pow_k is not None else "",
            "total_steps": str(total_steps),
            "duration_s": f"{report.total_duration_s:.2f}",
            "prompt_tokens": str(report.total_prompt_tokens),
            "cached_tokens": str(report.total_cached_tokens),
            "completion_tokens": str(report.total_completion_tokens),
            "cache_hit_rate_pct": f"{report.cache_hit_rate_pct:.1f}",
            "rate_limit_wait_s": f"{report.total_rate_limit_wait_s:.2f}",
            "total_cost_usd": (
                f"{report.total_cost_usd:.6f}" if report.total_cost_usd is not None else ""
            ),
            "escalated_tasks": str(
                int(
                    getattr(report, "escalated_tasks", 0)
                    or sum(1 for t in report.tasks if getattr(t, "escalated", False))
                )
            ),
            "checkpoint_source": _format_scalar(cfg.get("checkpoint_source")),
            "checkpoint_step": _format_scalar(cfg.get("checkpoint_step")),
            "replay_agent": _format_scalar(cfg.get("replay_agent")),
            "report_path": report_path,
        }

        task_rows: list[dict[str, str]] = []
        for t in report.tasks:
            task_rows.append(
                {
                    "run_id": resolved_run_id,
                    "run_name": run_name,
                    "timestamp_utc": timestamp_utc,
                    "suite_name": report.suite_name,
                    "harness_version": harness_version,
                    "git_commit": git_commit,
                    "provider": provider,
                    "model": model,
                    "reasoning_effort": reasoning_effort,
                    "task_id": t.task_id,
                    "attempt": str(t.attempt),
                    "passed": _format_scalar(t.passed),
                    "score": f"{t.score:.4f}",
                    "total_steps": str(t.total_steps),
                    "subagent_steps": str(int(getattr(t, "subagent_steps", 0) or 0)),
                    "duration_s": f"{t.duration_s:.2f}",
                    "finish_reason": t.finish_reason,
                    "escalated": _format_scalar(bool(getattr(t, "escalated", False))),
                    "escalation_reason": _format_scalar(getattr(t, "escalation_reason", None)),
                    "escalated_from": _format_scalar(getattr(t, "escalated_from", None)),
                    "escalated_to": _format_scalar(getattr(t, "escalated_to", None)),
                    "prompt_tokens": str(t.prompt_tokens),
                    "cached_tokens": str(t.cached_tokens),
                    "completion_tokens": str(t.completion_tokens),
                    "cache_hit_rate_pct": f"{t.cache_hit_rate_pct:.1f}",
                    "subagent_prompt_tokens": str(
                        int(getattr(t, "subagent_prompt_tokens", 0) or 0)
                    ),
                    "subagent_cached_tokens": str(
                        int(getattr(t, "subagent_cached_tokens", 0) or 0)
                    ),
                    "subagent_completion_tokens": str(
                        int(getattr(t, "subagent_completion_tokens", 0) or 0)
                    ),
                    "rate_limit_wait_s": f"{t.rate_limit_wait_s:.2f}",
                    "parent_cost_usd": (
                        f"{t.parent_cost_usd:.6f}"
                        if getattr(t, "parent_cost_usd", None) is not None
                        else ""
                    ),
                    "subagent_cost_usd": (
                        f"{t.subagent_cost_usd:.6f}"
                        if getattr(t, "subagent_cost_usd", None) is not None
                        else ""
                    ),
                    "total_cost_usd": (
                        f"{t.total_cost_usd:.6f}" if t.total_cost_usd is not None else ""
                    ),
                    "checkpoint_source": _format_scalar(
                        getattr(t, "checkpoint_source", None) or cfg.get("checkpoint_source")
                    ),
                    "checkpoint_step": _format_scalar(
                        getattr(t, "checkpoint_step", None) or cfg.get("checkpoint_step")
                    ),
                    "replay_agent": _format_scalar(
                        getattr(t, "replay_agent", None) or cfg.get("replay_agent")
                    ),
                    "checkpoint_source_passed": _format_scalar(
                        getattr(t, "checkpoint_source_passed", None)
                    ),
                    "checkpoint_workspace_source": _format_scalar(
                        getattr(t, "checkpoint_workspace_source", None)
                    ),
                    "trace_path": t.trace_path,
                    "patch_path": t.patch_path or "",
                }
            )

        with _CSV_LOCK:
            _upsert_csv_rows(self.runs_csv_path, RUN_COLUMNS, [run_row], ("run_id",))
            if task_rows:
                _upsert_csv_rows(
                    self.tasks_csv_path,
                    TASK_COLUMNS,
                    task_rows,
                    ("run_id", "task_id", "attempt"),
                    default_keys={"attempt": "1"},
                )
        return self.runs_csv_path, self.tasks_csv_path


def _extract_timestamp_from_report(report_file: Path, data: dict[str, Any]) -> str:
    """Resolves a best-effort historical UTC timestamp from config, traces, or file mtime."""
    cfg = data.get("config") or {}
    if isinstance(cfg, dict) and cfg.get("timestamp_utc"):
        return str(cfg["timestamp_utc"])

    timestamps: list[str] = []
    for t in data.get("tasks") or []:
        if not isinstance(t, dict):
            continue
        tp_raw = t.get("trace_path")
        if not tp_raw:
            continue
        tp = Path(str(tp_raw))
        if not tp.is_file():
            continue
        try:
            tr = json.loads(tp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        started = tr.get("started_at")
        if isinstance(started, str) and started.strip():
            timestamps.append(started.strip())
    if timestamps:
        return min(timestamps)

    mtime = datetime.fromtimestamp(report_file.stat().st_mtime, tz=timezone.utc)
    return mtime.isoformat(timespec="seconds").replace("+00:00", "Z")


def _discover_report_files(runs_dir: Path) -> list[Path]:
    """Finds benchmark ``*_report.json`` files at depth 0 or 1 under ``runs_dir``."""
    if not runs_dir.is_dir():
        return []
    candidates: list[Path] = list(runs_dir.glob("*_report.json"))
    for child in runs_dir.iterdir():
        if child.is_dir():
            candidates.extend(child.glob("*_report.json"))
    valid = [p for p in candidates if p.is_file()]
    valid.sort(key=lambda p: p.stat().st_mtime)
    return valid


def _load_trace_telemetry(trace_path_raw: Any) -> dict[str, Any] | None:
    """Reads optional ``telemetry`` object from a saved ``trace.json`` file."""
    if not trace_path_raw:
        return None
    tp = Path(str(trace_path_raw))
    if not tp.is_file():
        return None
    try:
        tr = json.loads(tp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(tr, dict):
        return None
    telemetry = tr.get("telemetry")
    return telemetry if isinstance(telemetry, dict) else None


def _extract_trace_attribution(
    telemetry: Mapping[str, Any] | None,
    *,
    fallback_cost: float | None = None,
) -> dict[str, Any]:
    """Extracts parent/subagent step, token, and cost attribution from trace telemetry."""
    sub_meta = telemetry.get("subagents") if isinstance(telemetry, Mapping) else None
    if isinstance(sub_meta, Mapping):
        sub_steps = int(sub_meta.get("steps", 0) or 0)
        sub_usage = normalize_usage(dict(sub_meta))
        sub_cost = extract_reported_cost(sub_meta)
    else:
        sub_steps = 0
        sub_usage = TokenUsage()
        sub_cost = None

    parent_meta = telemetry.get("parent") if isinstance(telemetry, Mapping) else None
    if isinstance(parent_meta, Mapping):
        parent_cost = extract_reported_cost(parent_meta)
    elif fallback_cost is not None:
        parent_cost = (
            round(max(0.0, fallback_cost - sub_cost), 10) if sub_cost is not None else fallback_cost
        )
    else:
        parent_cost = None

    return {
        "subagent_steps": sub_steps,
        "subagent_prompt_tokens": sub_usage.prompt_tokens,
        "subagent_completion_tokens": sub_usage.completion_tokens,
        "subagent_cached_tokens": sub_usage.cached_tokens,
        "parent_cost_usd": parent_cost,
        "subagent_cost_usd": sub_cost,
    }


def _report_from_dict(data: dict[str, Any]) -> BenchmarkReport:
    """Constructs a ``BenchmarkReport`` from a parsed ``*_report.json`` payload."""
    from benchmarks.runner import BenchmarkReport, TaskReport

    task_reports: list[TaskReport] = []
    for t in data.get("tasks") or []:
        if not isinstance(t, dict) or not str(t.get("task_id", "")).strip():
            continue
        telemetry = None
        task_cost = extract_reported_cost(t)
        has_explicit_attr = any(
            k in t
            for k in (
                "subagent_steps",
                "subagent_prompt_tokens",
                "parent_cost_usd",
                "subagent_cost_usd",
            )
        )
        if task_cost is None or not has_explicit_attr:
            telemetry = _load_trace_telemetry(t.get("trace_path"))
        if task_cost is None and telemetry is not None:
            task_cost = extract_reported_cost(telemetry)
        trace_attr = (
            _extract_trace_attribution(telemetry, fallback_cost=task_cost)
            if telemetry is not None or not has_explicit_attr
            else {}
        )
        sub_cost = (
            coerce_reported_cost(t.get("subagent_cost_usd"))
            if "subagent_cost_usd" in t
            else trace_attr.get("subagent_cost_usd")
        )
        parent_cost = (
            coerce_reported_cost(t.get("parent_cost_usd"))
            if "parent_cost_usd" in t
            else trace_attr.get("parent_cost_usd")
        )
        if parent_cost is None and task_cost is not None and "parent_cost_usd" not in t:
            parent_cost = (
                round(max(0.0, task_cost - sub_cost), 10) if sub_cost is not None else task_cost
            )
        task_reports.append(
            TaskReport(
                task_id=str(t["task_id"]),
                passed=bool(t.get("passed", False)),
                score=float(t.get("score", 0.0)),
                total_steps=int(t.get("total_steps", 0)),
                duration_s=float(t.get("duration_s", 0.0)),
                finish_reason=str(t.get("finish_reason", "")),
                trace_path=str(t.get("trace_path", "")),
                workspace_path=str(t.get("workspace_path", "")),
                patch_path=t.get("patch_path"),
                feedback=str(t.get("feedback", "")),
                prompt_tokens=int(t.get("prompt_tokens", 0)),
                completion_tokens=int(t.get("completion_tokens", 0)),
                cached_tokens=int(t.get("cached_tokens", 0)),
                cache_hit_rate_pct=float(t.get("cache_hit_rate_pct", 0.0)),
                rate_limit_wait_s=float(t.get("rate_limit_wait_s", 0.0)),
                total_cost_usd=task_cost,
                attempt=int(t.get("attempt", 1) or 1),
                subagent_steps=int(
                    t.get("subagent_steps", trace_attr.get("subagent_steps", 0)) or 0
                ),
                subagent_prompt_tokens=int(
                    t.get("subagent_prompt_tokens", trace_attr.get("subagent_prompt_tokens", 0))
                    or 0
                ),
                subagent_completion_tokens=int(
                    t.get(
                        "subagent_completion_tokens",
                        trace_attr.get("subagent_completion_tokens", 0),
                    )
                    or 0
                ),
                subagent_cached_tokens=int(
                    t.get("subagent_cached_tokens", trace_attr.get("subagent_cached_tokens", 0))
                    or 0
                ),
                parent_cost_usd=parent_cost,
                subagent_cost_usd=sub_cost,
                escalated=bool(
                    t.get("escalated", telemetry.get("escalated", False) if telemetry else False)
                ),
                escalation_reason=t.get(
                    "escalation_reason",
                    telemetry.get("escalation_reason") if telemetry else None,
                ),
                escalated_from=t.get(
                    "escalated_from",
                    telemetry.get("escalated_from") if telemetry else None,
                ),
                escalated_to=t.get(
                    "escalated_to",
                    telemetry.get("escalated_to") if telemetry else None,
                ),
                checkpoint_source=t.get("checkpoint_source"),
                checkpoint_step=t.get("checkpoint_step"),
                replay_agent=t.get("replay_agent"),
                checkpoint_source_passed=(
                    bool(t["checkpoint_source_passed"])
                    if t.get("checkpoint_source_passed") is not None
                    else None
                ),
                checkpoint_workspace_source=t.get("checkpoint_workspace_source"),
            )
        )

    total_cost_usd = extract_reported_cost(data)
    if total_cost_usd is None:
        total_cost_usd = sum_reported_costs(t.total_cost_usd for t in task_reports)
    total_sub_steps = sum(t.subagent_steps for t in task_reports)
    total_parent_cost = extract_reported_cost({"total_cost_usd": data.get("total_parent_cost_usd")})
    if total_parent_cost is None:
        total_parent_cost = sum_reported_costs(t.parent_cost_usd for t in task_reports)
    total_sub_cost = extract_reported_cost({"total_cost_usd": data.get("total_subagent_cost_usd")})
    if total_sub_cost is None:
        total_sub_cost = sum_reported_costs(t.subagent_cost_usd for t in task_reports)

    repeat_raw = data.get("repeat", 1)
    repeat_val = int(repeat_raw) if repeat_raw else 1
    unique_raw = data.get("unique_tasks")
    unique_val = int(unique_raw) if unique_raw is not None else None
    pass_at_k_raw = data.get("pass_at_k")
    pass_pow_k_raw = data.get("pass_pow_k")

    return BenchmarkReport(
        suite_name=str(data.get("suite_name", "Unknown")),
        total_tasks=int(data.get("total_tasks", len(task_reports))),
        passed_tasks=int(data.get("passed_tasks", 0)),
        pass_rate=float(data.get("pass_rate", 0.0)),
        mean_score=float(data.get("mean_score", 0.0)),
        total_duration_s=float(data.get("total_duration_s", 0.0)),
        tasks=task_reports,
        total_prompt_tokens=int(data.get("total_prompt_tokens", 0)),
        total_completion_tokens=int(data.get("total_completion_tokens", 0)),
        total_cached_tokens=int(data.get("total_cached_tokens", 0)),
        cache_hit_rate_pct=float(data.get("cache_hit_rate_pct", 0.0)),
        total_rate_limit_wait_s=float(data.get("total_rate_limit_wait_s", 0.0)),
        total_cost_usd=total_cost_usd,
        config=dict(data.get("config") or {}),
        repeat=repeat_val,
        unique_tasks=unique_val,
        pass_at_k=float(pass_at_k_raw) if pass_at_k_raw is not None else None,
        pass_pow_k=float(pass_pow_k_raw) if pass_pow_k_raw is not None else None,
        total_subagent_steps=total_sub_steps,
        total_parent_cost_usd=total_parent_cost,
        total_subagent_cost_usd=total_sub_cost,
        escalated_tasks=int(
            data.get("escalated_tasks", sum(1 for tr in task_reports if tr.escalated)) or 0
        ),
    )


_DIR_TIMESTAMP_RE = re.compile(r"_(\d{8})_(\d{6})(?:_|$)")


def _infer_timestamp_from_trace(trace_file: Path, tr: dict[str, Any]) -> str:
    """Extracts ISO-8601 UTC timestamp from trace, folder timestamp, or file mtime."""
    started = tr.get("started_at")
    if isinstance(started, str) and started.strip():
        return started.strip()

    match = _DIR_TIMESTAMP_RE.search(trace_file.parent.name)
    if match:
        ymd, hms = match.groups()
        try:
            dt = datetime.strptime(f"{ymd}{hms}", "%Y%m%d%H%M%S").astimezone()
            return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        except ValueError:
            pass

    mtime = datetime.fromtimestamp(trace_file.stat().st_mtime, tz=timezone.utc)
    return mtime.isoformat(timespec="seconds").replace("+00:00", "Z")


def _infer_duration_from_trace(tr: dict[str, Any]) -> float:
    """Computes run duration from timestamps or summed step durations."""
    started = tr.get("started_at")
    finished = tr.get("finished_at")
    if isinstance(started, str) and isinstance(finished, str):
        try:
            t0 = datetime.fromisoformat(started.replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(finished.replace("Z", "+00:00"))
            delta = (t1 - t0).total_seconds()
            if delta >= 0:
                return delta
        except ValueError:
            pass
    return sum(
        float(s.get("duration_s", 0.0) or 0.0)
        for s in (tr.get("steps") or [])
        if isinstance(s, dict)
    )


def _report_from_standalone_trace(trace_file: Path, tr: dict[str, Any]) -> BenchmarkReport | None:
    """Builds a single-task ``BenchmarkReport`` from an older standalone ``trace.json``."""
    from benchmarks.runner import BenchmarkReport, TaskReport

    task_obj = tr.get("task")
    if not isinstance(task_obj, dict):
        return None
    task_id = str(task_obj.get("id") or "").strip()
    if not task_id:
        return None

    if _is_non_benchmark_name(trace_file.parent.name) or _is_non_benchmark_name(task_id):
        return None

    eval_obj = tr.get("eval_result") if isinstance(tr.get("eval_result"), dict) else {}
    assert isinstance(eval_obj, dict)
    passed = bool(eval_obj.get("passed", False))
    score = float(eval_obj.get("score", 1.0 if passed else 0.0) or 0.0)
    feedback = str(eval_obj.get("feedback") or "")

    if task_id.startswith("mini_swe_"):
        suite_name = "Mini-SWE"
    elif task_id.startswith("compaction_stress_"):
        suite_name = "Compaction-Stress"
    elif task_id.startswith("mcp_"):
        suite_name = "MCP-Mode"
    elif "Harbor/DeepSWE" in feedback or "-" in task_id:
        suite_name = "DeepSWE-mini"
    else:
        suite_name = "Standalone"

    telemetry = tr.get("telemetry") if isinstance(tr.get("telemetry"), dict) else {}
    assert isinstance(telemetry, dict)
    prompt_tokens = int(telemetry.get("total_prompt_tokens", 0) or 0)
    completion_tokens = int(telemetry.get("total_completion_tokens", 0) or 0)
    cached_tokens = int(telemetry.get("total_cached_tokens", 0) or 0)
    hit_rate = (
        float(telemetry["cache_hit_rate_pct"])
        if telemetry.get("cache_hit_rate_pct") is not None
        else (round(cached_tokens / prompt_tokens * 100.0, 1) if prompt_tokens > 0 else 0.0)
    )
    rl_wait = float(telemetry.get("total_rate_limit_wait_s", 0.0) or 0.0)
    cost_usd = extract_reported_cost(telemetry)
    trace_attr = _extract_trace_attribution(telemetry, fallback_cost=cost_usd)

    duration_s = _infer_duration_from_trace(tr)
    steps = tr.get("total_steps")
    total_steps = int(steps) if steps is not None else len(tr.get("steps") or [])
    patch_file = trace_file.parent / "patch.diff"
    ws_dir = trace_file.parent / "workspace"

    cfg: dict[str, Any] = {
        "timestamp_utc": _infer_timestamp_from_trace(trace_file, tr),
        "harness_version": "",
        "git_commit": "",
    }
    if telemetry.get("cache_ttl"):
        cfg["cache_ttl"] = telemetry["cache_ttl"]
    if task_obj.get("max_steps") is not None:
        cfg["max_steps"] = task_obj["max_steps"]
    if task_obj.get("docker_image"):
        cfg["docker"] = True
    cp_meta = tr.get("checkpoint") if isinstance(tr.get("checkpoint"), dict) else {}
    assert isinstance(cp_meta, dict)
    cp_source = cp_meta.get("source_run_dir")
    cp_step = (
        str(cp_meta["from_step"])
        if cp_meta.get("from_step") is not None
        else ("end" if cp_source else None)
    )
    cp_agent = cp_meta.get("agent")
    if cp_source:
        cfg["checkpoint_source"] = cp_source
    if cp_step:
        cfg["checkpoint_step"] = cp_step
    if cp_agent:
        cfg["replay_agent"] = cp_agent

    task_rep = TaskReport(
        task_id=task_id,
        passed=passed,
        score=score,
        total_steps=total_steps,
        duration_s=duration_s,
        finish_reason=str(tr.get("finish_reason") or ""),
        trace_path=str(trace_file),
        workspace_path=str(ws_dir) if ws_dir.exists() else "",
        patch_path=str(patch_file) if patch_file.is_file() else None,
        feedback=feedback,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        cache_hit_rate_pct=hit_rate,
        rate_limit_wait_s=rl_wait,
        total_cost_usd=cost_usd,
        subagent_steps=int(trace_attr["subagent_steps"]),
        subagent_prompt_tokens=int(trace_attr["subagent_prompt_tokens"]),
        subagent_completion_tokens=int(trace_attr["subagent_completion_tokens"]),
        subagent_cached_tokens=int(trace_attr["subagent_cached_tokens"]),
        parent_cost_usd=trace_attr["parent_cost_usd"],
        subagent_cost_usd=trace_attr["subagent_cost_usd"],
        escalated=bool(telemetry.get("escalated", False)),
        escalation_reason=telemetry.get("escalation_reason"),
        escalated_from=telemetry.get("escalated_from"),
        escalated_to=telemetry.get("escalated_to"),
        checkpoint_source=str(cp_source) if cp_source else None,
        checkpoint_step=cp_step,
        replay_agent=str(cp_agent) if cp_agent else None,
        checkpoint_source_passed=(
            bool(cp_meta["source_passed"]) if cp_meta.get("source_passed") is not None else None
        ),
        checkpoint_workspace_source=(
            str(cp_meta["workspace_source"]) if cp_meta.get("workspace_source") else None
        ),
    )
    return BenchmarkReport(
        suite_name=suite_name,
        total_tasks=1,
        passed_tasks=1 if passed else 0,
        pass_rate=100.0 if passed else 0.0,
        mean_score=score,
        total_duration_s=duration_s,
        tasks=[task_rep],
        total_prompt_tokens=prompt_tokens,
        total_completion_tokens=completion_tokens,
        total_cached_tokens=cached_tokens,
        cache_hit_rate_pct=hit_rate,
        total_rate_limit_wait_s=rl_wait,
        total_cost_usd=cost_usd,
        config=cfg,
        total_subagent_steps=task_rep.subagent_steps,
        total_parent_cost_usd=task_rep.parent_cost_usd,
        total_subagent_cost_usd=task_rep.subagent_cost_usd,
        escalated_tasks=1 if task_rep.escalated else 0,
    )


def _discover_standalone_traces(runs_dir: Path, reported_dirs: set[Path]) -> list[Path]:
    """Finds standalone benchmark ``trace.json`` directories lacking ``*_report.json``."""
    if not runs_dir.is_dir():
        return []
    traces: list[Path] = []
    for child in runs_dir.iterdir():
        if not child.is_dir():
            continue
        if child.resolve() in reported_dirs:
            continue
        if _is_non_benchmark_name(child.name):
            continue
        trace_file = child / "trace.json"
        if trace_file.is_file():
            traces.append(trace_file)
    traces.sort(key=lambda p: p.stat().st_mtime)
    return traces


def backfill_runs(
    runs_dir: Path | str,
    tracker: CsvExperimentTracker,
    *,
    include_standalone_traces: bool = True,
) -> int:
    """Imports historical ``*_report.json`` runs and standalone traces under ``runs_dir``.

    Preserves missing historical version/commit fields as blank rather than stamping
    them with the current runtime version.
    """
    resolved_runs = Path(runs_dir).resolve()
    report_files = _discover_report_files(resolved_runs)
    reported_dirs: set[Path] = set()
    prev_auto = tracker.auto_collect_agent_metadata
    tracker.auto_collect_agent_metadata = False
    imported = 0
    try:
        for report_file in report_files:
            try:
                data = json.loads(report_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or "suite_name" not in data:
                continue
            reported_dirs.add(report_file.parent.resolve())
            for task_entry in data.get("tasks") or []:
                if isinstance(task_entry, dict) and task_entry.get("trace_path"):
                    reported_dirs.add(Path(str(task_entry["trace_path"])).parent.resolve())
            report = _report_from_dict(data)
            if "timestamp_utc" not in report.config:
                report.config["timestamp_utc"] = _extract_timestamp_from_report(report_file, data)
            tracker.record_run(report, output_dir=report_file.parent)
            imported += 1

        if include_standalone_traces:
            for trace_file in _discover_standalone_traces(resolved_runs, reported_dirs):
                try:
                    tr = json.loads(trace_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(tr, dict):
                    continue
                report = _report_from_standalone_trace(trace_file, tr)
                if report is None:
                    continue
                tracker.record_run(report, output_dir=trace_file.parent)
                imported += 1
    finally:
        tracker.auto_collect_agent_metadata = prev_auto
    return imported


def load_experiment_runs(
    csv_path: Path | str,
    *,
    limit: int | None = None,
    include_interactive: bool = False,
) -> list[dict[str, str]]:
    """Loads rows from ``experiments.csv`` sorted newest-first by ``timestamp_utc``."""
    _, rows = _read_csv_rows(Path(csv_path))
    if not include_interactive:
        rows = [
            r
            for r in rows
            if not (
                _is_non_benchmark_name(r.get("run_name", ""))
                or _is_non_benchmark_name(r.get("run_id", ""))
            )
        ]
    rows.sort(key=lambda r: r.get("timestamp_utc", ""), reverse=True)
    if limit is not None and limit >= 0:
        return rows[:limit]
    return rows


BENCHMARK_RESULTS_START = "<!-- BENCHMARK_RESULTS:START -->"
BENCHMARK_RESULTS_END = "<!-- BENCHMARK_RESULTS:END -->"


def load_experiment_tasks(
    csv_path: Path | str,
    *,
    run_ids: Sequence[str] | None = None,
) -> list[dict[str, str]]:
    """Loads per-task rows from ``experiments_tasks.csv``, optionally filtered by ``run_ids``."""
    _, rows = _read_csv_rows(Path(csv_path))
    if run_ids is None:
        return rows
    allowed = set(run_ids)
    return [row for row in rows if row.get("run_id") in allowed]


def select_experiment_runs(
    runs_csv_path: Path | str,
    *,
    suite: str | None = None,
    run_names: Sequence[str] | None = None,
    min_tasks: int = 1,
    limit: int | None = None,
    include_interactive: bool = False,
) -> list[dict[str, str]]:
    """Filters experiment runs for docs export while preserving requested run order."""
    rows = load_experiment_runs(runs_csv_path, include_interactive=include_interactive)
    if suite:
        suite_norm = suite.strip().lower()
        rows = [r for r in rows if r.get("suite_name", "").strip().lower() == suite_norm]
    if min_tasks > 1:
        rows = [r for r in rows if int(r.get("total_tasks") or 0) >= min_tasks]

    if run_names:
        selected: list[dict[str, str]] = []
        for target in run_names:
            match = next(
                (r for r in rows if r.get("run_name") == target or r.get("run_id") == target),
                None,
            )
            if match is None:
                raise ValueError(f"Experiment run not found: {target!r}")
            selected.append(match)
        rows = selected

    if limit is not None and limit >= 0:
        return rows[:limit]
    return rows


def _format_duration_compact(raw_duration: str) -> str:
    if not raw_duration:
        return "—"
    seconds = float(raw_duration)
    if seconds >= 3600:
        return f"{seconds / 3600:.2f}h ({seconds:.0f}s)"
    return f"{seconds:.1f}s"


def _format_tokens_compact(raw_tokens: str | int | None) -> str:
    if raw_tokens in (None, ""):
        return "—"
    count = int(raw_tokens)
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _format_escalation_cell(run: Mapping[str, str]) -> str:
    esc_model = (run.get("escalate_model") or "").strip()
    esc_effort = (run.get("escalate_reasoning_effort") or "").strip()
    esc_tasks = int(run.get("escalated_tasks") or 0)
    total_tasks = int(run.get("total_tasks") or 0)
    if not esc_model and not esc_effort and esc_tasks <= 0:
        return "—"
    if esc_model and esc_effort:
        target = f"`{esc_model}` (`{esc_effort}`)"
    elif esc_model:
        target = f"`{esc_model}`"
    elif esc_effort:
        target = f"`same` (`{esc_effort}`)"
    else:
        target = "escalated"
    clean_tag = " [clean]" if run.get("escalate_clean_workspace") == "true" else ""
    count_str = f" {esc_tasks}/{total_tasks}" if total_tasks > 0 else f" {esc_tasks}"
    return f"{target}{count_str}{clean_tag}"


def _format_task_cell(task_row: Mapping[str, str] | None, *, detailed: bool = False) -> str:
    if task_row is None:
        return "—"
    status = "PASS" if task_row.get("passed") == "true" else "FAIL"
    raw_score = task_row.get("score", "")
    base = f"{status} ({float(raw_score):.2f})" if raw_score else status
    if detailed and task_row.get("escalated") == "true":
        reason = (task_row.get("escalation_reason") or "").strip()
        return f"{base} (esc: {reason})" if reason else f"{base} (esc)"
    return base


def _format_task_cell_group(
    task_rows: Sequence[Mapping[str, str]] | None, *, detailed: bool = False
) -> str:
    if not task_rows:
        return "—"
    if len(task_rows) == 1:
        return _format_task_cell(task_rows[0], detailed=detailed)
    passed_count = sum(1 for row in task_rows if row.get("passed") == "true")
    base = f"{passed_count}/{len(task_rows)} PASS"
    if detailed:
        esc_count = sum(1 for row in task_rows if row.get("escalated") == "true")
        if esc_count > 0:
            return f"{base} ({esc_count} esc)"
    return base


def _format_checkpoint_cell(run: Mapping[str, str]) -> str:
    source = (run.get("checkpoint_source") or "").strip()
    step = (run.get("checkpoint_step") or "").strip()
    agent = (run.get("replay_agent") or "").strip()
    if not source and not agent:
        return "—"
    parts: list[str] = []
    if agent:
        parts.append(f"`{agent}`")
    if step:
        parts.append(f"@{step}")
    if source:
        parts.append(f"from `{Path(source).name or source}`")
    return " ".join(parts)


def format_experiments_markdown(
    runs: Sequence[Mapping[str, str]],
    task_rows: Sequence[Mapping[str, str]] = (),
    *,
    include_tasks: bool = True,
    detailed: bool = False,
) -> str:
    """Renders sanitized Markdown summary and optional per-task matrix for selected runs."""
    if not runs:
        return "_No matching experiment runs found._"

    show_escalation = any(
        bool(
            (r.get("escalate_model") or "").strip()
            or (r.get("escalate_reasoning_effort") or "").strip()
            or int(r.get("escalated_tasks") or 0) > 0
        )
        for r in runs
    )
    esc_hdr = " Escalation |" if show_escalation else ""
    esc_align = " :--- |" if show_escalation else ""
    show_checkpoint = any(
        bool((r.get("checkpoint_source") or "").strip() or (r.get("replay_agent") or "").strip())
        for r in runs
    )
    cp_hdr = " Checkpoint |" if show_checkpoint else ""
    cp_align = " :--- |" if show_checkpoint else ""
    show_repeat = any((r.get("pass_at_k") or r.get("pass_pow_k")) for r in runs)
    repeat_hdr = " pass@k / pass^k |" if show_repeat else ""
    repeat_align = " :--- |" if show_repeat else ""
    steps_task_hdr = " Steps/Task |" if detailed else ""
    steps_task_align = " :--- |" if detailed else ""
    tokens_hdr = " Prompt / Output |" if detailed else ""
    tokens_align = " :--- |" if detailed else ""
    show_cost = any(extract_reported_cost(r) is not None for r in runs)
    cost_hdr = (" Cost | Cost / Pass |" if detailed else " Cost |") if show_cost else ""
    cost_align = (" :--- | :--- |" if detailed else " :--- |") if show_cost else ""
    lines = [
        f"| Run | Version | Model | Preset |{esc_hdr}{cp_hdr} Pass Rate |{repeat_hdr} Mean Score | Steps |{steps_task_hdr} Duration |{tokens_hdr} Cache Hit |{cost_hdr}",
        f"| :--- | :--- | :--- | :--- |{esc_align}{cp_align} :--- |{repeat_align} :--- | :--- |{steps_task_align} :--- |{tokens_align} :--- |{cost_align}",
    ]
    for r in runs:
        run_label = f"`{r.get('run_name') or r.get('run_id', '')}`"
        ver = f"`{r['harness_version']}`" if r.get("harness_version") else "pre-`0.1.22`"
        model = f"`{r['model']}`" if r.get("model") else "—"
        if r.get("reasoning_effort"):
            model = f"{model} (`{r['reasoning_effort']}`)"
        preset = f"`{r['preset']}`" if r.get("preset") else "—"
        esc_cell = f" {_format_escalation_cell(r)} |" if show_escalation else ""
        cp_cell = f" {_format_checkpoint_cell(r)} |" if show_checkpoint else ""
        passed = r.get("passed_tasks", "0")
        total = r.get("total_tasks", "0")
        pass_pct = r.get("pass_rate", "0.00")
        pass_cell = f"**{passed}/{total} ({pass_pct}%)**"
        if show_repeat:
            pk = r.get("pass_at_k") or ""
            ppk = r.get("pass_pow_k") or ""
            rep_cell = f" `{pk}%` / `{ppk}%` |" if (pk or ppk) else " — |"
        else:
            rep_cell = ""
        score = f"`{r['mean_score']}`" if r.get("mean_score") else "—"
        steps = f"`{r['total_steps']}`" if r.get("total_steps") else "—"
        total_int = int(total or 0)
        steps_int = int(r.get("total_steps") or 0)
        steps_task_cell = (
            f" {f'`{steps_int / total_int:.1f}`' if (total_int > 0 and r.get('total_steps')) else '—'} |"
            if detailed
            else ""
        )
        duration = _format_duration_compact(r.get("duration_s", ""))
        if detailed:
            p_tok = _format_tokens_compact(r.get("prompt_tokens"))
            c_tok = _format_tokens_compact(r.get("completion_tokens"))
            tokens_cell = f" `{p_tok}` / `{c_tok}` |" if (p_tok != "—" or c_tok != "—") else " — |"
        else:
            tokens_cell = ""
        cache = f"`{r['cache_hit_rate_pct']}%`" if r.get("cache_hit_rate_pct") else "—"
        cost_val = extract_reported_cost(r)
        if show_cost:
            cost_str = f"`${cost_val:.4f}`" if cost_val is not None else "—"
            if detailed:
                passed_int = int(passed or 0)
                cost_per_pass = (
                    f"`${cost_val / passed_int:.4f}`"
                    if (cost_val is not None and passed_int > 0)
                    else "—"
                )
                cost_cell = f" {cost_str} | {cost_per_pass} |"
            else:
                cost_cell = f" {cost_str} |"
        else:
            cost_cell = ""
        lines.append(
            f"| {run_label} | {ver} | {model} | {preset} |{esc_cell}{cp_cell} {pass_cell} |{rep_cell} {score} | {steps} |{steps_task_cell} {duration} |{tokens_cell} {cache} |{cost_cell}"
        )

    run_ids = [r.get("run_id", "") for r in runs]
    relevant_tasks = [t for t in task_rows if t.get("run_id") in set(run_ids)]
    if include_tasks and relevant_tasks:
        by_task: dict[str, dict[str, list[Mapping[str, str]]]] = {}
        for t in relevant_tasks:
            by_task.setdefault(t.get("task_id", ""), {}).setdefault(t.get("run_id", ""), []).append(
                t
            )

        lines.extend(["", "### Per-Task Breakdown", ""])
        header_cols = ["Task"] + [f"`{r.get('run_name') or r.get('run_id', '')}`" for r in runs]
        lines.append("| " + " | ".join(header_cols) + " |")
        lines.append("| " + " | ".join(":---" for _ in header_cols) + " |")
        for task_id in sorted(by_task):
            per_run = by_task[task_id]
            cells = [f"`{task_id}`"] + [
                _format_task_cell_group(per_run.get(rid), detailed=detailed) for rid in run_ids
            ]
            lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def update_markdown_results_block(
    markdown_path: Path | str,
    rendered_block: str,
    *,
    start_marker: str = BENCHMARK_RESULTS_START,
    end_marker: str = BENCHMARK_RESULTS_END,
) -> None:
    """Replaces the content between ``start_marker`` and ``end_marker`` in ``markdown_path``."""
    target = Path(markdown_path)
    content = target.read_text(encoding="utf-8")
    start_idx = content.find(start_marker)
    end_idx = content.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise ValueError(f"Expected markers {start_marker!r} and {end_marker!r} in {target}.")
    prefix = content[: start_idx + len(start_marker)]
    suffix = content[end_idx:]
    updated = f"{prefix}\n{rendered_block.rstrip()}\n{suffix}"
    target.write_text(updated, encoding="utf-8")


def _parse_cohort_spec(target: str) -> tuple[str, list[str]] | None:
    """Parses ``label=run1,run2`` or ``run1+run2`` cohort selectors into ``(label, parts)``."""
    if "=" in target:
        label, raw_members = target.split("=", 1)
        clean_label = label.strip()
        parts = [p.strip() for p in raw_members.split(",") if p.strip()]
        if not clean_label or not parts:
            raise ValueError(f"Invalid cohort selector {target!r}: expected LABEL=RUN1,RUN2.")
        return clean_label, parts
    if "+" in target:
        parts = [p.strip() for p in target.split("+") if p.strip()]
        if len(parts) < 2:
            raise ValueError(f"Invalid cohort selector {target!r}: expected RUN1+RUN2.")
        return "+".join(parts), parts
    return None


def merge_experiment_cohort(
    component_runs: Sequence[Mapping[str, str]],
    component_tasks: Sequence[Mapping[str, str]],
    *,
    label: str,
) -> tuple[dict[str, str], list[dict[str, str]]]:
    """Combines batched subset runs into a single deduplicated cohort run and task list."""
    if not component_runs:
        raise ValueError(f"Cohort {label!r} requires at least one component run.")

    run_order = {r.get("run_id", ""): idx for idx, r in enumerate(component_runs)}
    latest_run = max(
        component_runs,
        key=lambda r: (r.get("timestamp_utc", ""), run_order.get(r.get("run_id", ""), 0)),
    )
    cohort_id = f"cohort:{label}"
    run_id_set = set(run_order)
    scoped_tasks = [t for t in component_tasks if t.get("run_id") in run_id_set]

    dedup_tasks: dict[tuple[str, str], dict[str, str]] = {}
    for t in scoped_tasks:
        tid = t.get("task_id", "")
        if not tid:
            continue
        attempt_key = (t.get("attempt") or "1").strip() or "1"
        dedup_key = (tid, attempt_key)
        prev = dedup_tasks.get(dedup_key)
        if prev is None or (
            (t.get("timestamp_utc", ""), run_order.get(t.get("run_id", ""), -1))
            >= (prev.get("timestamp_utc", ""), run_order.get(prev.get("run_id", ""), -1))
        ):
            copy_row = dict(t)
            copy_row["run_id"] = cohort_id
            copy_row["run_name"] = label
            dedup_tasks[dedup_key] = copy_row

    merged_tasks = list(dedup_tasks.values())
    if merged_tasks:
        total_tasks = len(merged_tasks)
        passed_tasks = sum(1 for t in merged_tasks if t.get("passed") == "true")
        escalated_tasks = sum(1 for t in merged_tasks if t.get("escalated") == "true")
        scores = [float(t["score"]) for t in merged_tasks if t.get("score")]
        mean_score = sum(scores) / len(scores) if scores else 0.0
        total_steps = sum(int(t.get("total_steps") or 0) for t in merged_tasks)
        duration_s = sum(float(t.get("duration_s") or 0.0) for t in merged_tasks)
        prompt_tokens = sum(int(t.get("prompt_tokens") or 0) for t in merged_tasks)
        cached_tokens = sum(int(t.get("cached_tokens") or 0) for t in merged_tasks)
        completion_tokens = sum(int(t.get("completion_tokens") or 0) for t in merged_tasks)
        rate_limit_wait_s = sum(float(t.get("rate_limit_wait_s") or 0.0) for t in merged_tasks)
        costs = [extract_reported_cost(t) for t in merged_tasks]
    else:
        total_tasks = sum(int(r.get("total_tasks") or 0) for r in component_runs)
        passed_tasks = sum(int(r.get("passed_tasks") or 0) for r in component_runs)
        escalated_tasks = sum(int(r.get("escalated_tasks") or 0) for r in component_runs)
        weighted = sum(
            float(r.get("mean_score") or 0.0) * int(r.get("total_tasks") or 0)
            for r in component_runs
        )
        mean_score = weighted / total_tasks if total_tasks > 0 else 0.0
        total_steps = sum(int(r.get("total_steps") or 0) for r in component_runs)
        duration_s = sum(float(r.get("duration_s") or 0.0) for r in component_runs)
        prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in component_runs)
        cached_tokens = sum(int(r.get("cached_tokens") or 0) for r in component_runs)
        completion_tokens = sum(int(r.get("completion_tokens") or 0) for r in component_runs)
        rate_limit_wait_s = sum(float(r.get("rate_limit_wait_s") or 0.0) for r in component_runs)
        costs = [extract_reported_cost(r) for r in component_runs]

    pass_rate = (passed_tasks / total_tasks * 100.0) if total_tasks > 0 else 0.0
    cache_pct = (cached_tokens / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0
    total_cost = sum_reported_costs(costs)

    merged_run = dict(latest_run)
    repeat_updates: dict[str, str] = {}
    if merged_tasks:
        by_task_attempts: dict[str, list[Mapping[str, str]]] = {}
        max_attempt = 1
        for t in merged_tasks:
            tid = t.get("task_id", "")
            if tid:
                by_task_attempts.setdefault(tid, []).append(t)
            att_num = int((t.get("attempt") or "1").strip() or 1)
            if att_num > max_attempt:
                max_attempt = att_num
        if max_attempt > 1 and by_task_attempts:
            any_pass = sum(
                1
                for grp in by_task_attempts.values()
                if any(r.get("passed") == "true" for r in grp)
            )
            all_pass = sum(
                1
                for grp in by_task_attempts.values()
                if len(grp) >= max_attempt and all(r.get("passed") == "true" for r in grp)
            )
            repeat_updates = {
                "repeat": str(max_attempt),
                "pass_at_k": f"{any_pass / len(by_task_attempts) * 100.0:.2f}",
                "pass_pow_k": f"{all_pass / len(by_task_attempts) * 100.0:.2f}",
            }
    merged_run.update(
        {
            "run_id": cohort_id,
            "run_name": label,
            "total_tasks": str(total_tasks),
            "passed_tasks": str(passed_tasks),
            "pass_rate": f"{pass_rate:.2f}",
            "mean_score": f"{mean_score:.4f}",
            **repeat_updates,
            "total_steps": str(total_steps),
            "duration_s": f"{duration_s:.2f}",
            "prompt_tokens": str(prompt_tokens),
            "cached_tokens": str(cached_tokens),
            "completion_tokens": str(completion_tokens),
            "cache_hit_rate_pct": f"{cache_pct:.1f}",
            "rate_limit_wait_s": f"{rate_limit_wait_s:.2f}",
            "total_cost_usd": f"{total_cost:.6f}" if total_cost is not None else "",
            "escalated_tasks": str(escalated_tasks),
        }
    )
    return merged_run, merged_tasks


def resolve_export_data(
    runs_csv_path: Path | str,
    tasks_csv_path: Path | str,
    *,
    suite: str | None = None,
    run_names: Sequence[str] | None = None,
    min_tasks: int = 1,
    limit: int | None = None,
    include_tasks: bool = True,
    include_interactive: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Selects benchmark runs (supporting ``LABEL=RUN1,RUN2`` / ``RUN1+RUN2`` cohorts) and task rows."""
    if not run_names:
        runs = select_experiment_runs(
            runs_csv_path,
            suite=suite,
            min_tasks=min_tasks,
            limit=limit,
            include_interactive=include_interactive,
        )
        tasks = (
            load_experiment_tasks(tasks_csv_path, run_ids=[r["run_id"] for r in runs])
            if include_tasks and runs
            else []
        )
        return runs, tasks

    all_rows = load_experiment_runs(runs_csv_path, include_interactive=include_interactive)
    if suite:
        suite_norm = suite.strip().lower()
        all_rows = [r for r in all_rows if r.get("suite_name", "").strip().lower() == suite_norm]

    resolved_runs: list[dict[str, str]] = []
    cohort_tasks: list[dict[str, str]] = []
    plain_run_ids: list[str] = []
    all_tasks: list[dict[str, str]] | None = None

    def _find_run(name: str) -> dict[str, str]:
        match = next(
            (r for r in all_rows if r.get("run_name") == name or r.get("run_id") == name),
            None,
        )
        if match is None:
            raise ValueError(f"Experiment run not found: {name!r}")
        return match

    for target in run_names:
        exact = next(
            (r for r in all_rows if r.get("run_name") == target or r.get("run_id") == target),
            None,
        )
        if exact is not None:
            if int(exact.get("total_tasks") or 0) >= min_tasks:
                resolved_runs.append(exact)
                plain_run_ids.append(exact["run_id"])
            continue
        cohort_spec = _parse_cohort_spec(target)
        if cohort_spec is None:
            raise ValueError(f"Experiment run not found: {target!r}")
        label, member_names = cohort_spec
        member_runs = [_find_run(m) for m in member_names]
        if all_tasks is None:
            all_tasks = load_experiment_tasks(tasks_csv_path)
        merged_run, merged_tasks = merge_experiment_cohort(member_runs, all_tasks, label=label)
        if int(merged_run.get("total_tasks") or 0) >= min_tasks:
            resolved_runs.append(merged_run)
            cohort_tasks.extend(merged_tasks)

    if limit is not None and limit >= 0:
        resolved_runs = resolved_runs[:limit]
    allowed_ids = {r["run_id"] for r in resolved_runs}
    if not include_tasks:
        return resolved_runs, []
    plain_tasks = (
        load_experiment_tasks(
            tasks_csv_path,
            run_ids=[rid for rid in plain_run_ids if rid in allowed_ids],
        )
        if plain_run_ids
        else []
    )
    filtered_cohort_tasks = [t for t in cohort_tasks if t.get("run_id") in allowed_ids]
    return resolved_runs, [*plain_tasks, *filtered_cohort_tasks]


_SVG_SERIES_PALETTE: tuple[str, ...] = (
    "#f59e0b",
    "#3b82f6",
    "#10b981",
    "#a855f7",
    "#ec4899",
    "#06b6d4",
)


def _svg_nice_bounds(
    values: Sequence[float],
    *,
    floor: float | None = None,
    ceil: float | None = None,
    min_span: float = 1.0,
) -> tuple[float, float, list[float]]:
    """Computes clean Y-axis ``(ymin, ymax, ticks)`` for a sequence of numeric values."""
    lo = min(values)
    hi = max(values)
    span = max(hi - lo, min_span)
    raw_step = span / 3.0
    mag = 10.0 ** math.floor(math.log10(raw_step))
    step = next((c * mag for c in (1.0, 2.0, 2.5, 5.0, 10.0) if c * mag >= raw_step), 10.0 * mag)
    if step < 5.0 and hi > 20.0:
        step = max(5.0, math.ceil(step / 5.0) * 5.0)
    ymin = math.floor((lo - span * 0.12) / step) * step
    ymax = math.ceil((hi + span * 0.12) / step) * step
    if floor is not None:
        ymin = max(floor, ymin)
    if ceil is not None:
        ymax = min(ceil, ymax)
    if ymax <= ymin:
        ymax = ymin + step
    ticks: list[float] = []
    cur = ymin
    while cur <= ymax + step * 1e-6:
        ticks.append(round(cur, 4))
        cur += step
    while len(ticks) > 5:
        ticks = ticks[::2] if ticks[-1] == ticks[::2][-1] else [*ticks[::2], ticks[-1]]
    return ymin, ymax, ticks


_VER_IN_NAME_RE = re.compile(r"(?:^|[-_])(v\d+\.\d+\.\d+)(?:$|[-_])")


def _extract_version_tag(run: Mapping[str, str]) -> str:
    raw = (run.get("harness_version") or "").strip()
    if raw:
        return raw if raw.startswith("v") else f"v{raw}"
    name_match = _VER_IN_NAME_RE.search(run.get("run_name") or "")
    if name_match:
        return name_match.group(1)
    return "pre-.22"


def _short_x_label(run: Mapping[str, str], *, compact: bool = False) -> str:
    ver = _extract_version_tag(run)
    preset = (run.get("preset") or "").strip()
    if compact:
        ver_c = ver.lstrip("v")
        if ver_c.startswith("0."):
            ver_c = "." + ver_c[2:]
        if ver == "pre-.22":
            ver_c = "pre"
        if preset in {"solo", "hy4-solo"}:
            return f"{ver_c}s"
        if preset == "skilled-solo":
            return f"{ver_c}sk"
        if preset.endswith("-skilled"):
            return f"{ver_c}k"
        return ver_c
    if preset in {"solo", "hy4-solo"}:
        tag = "solo"
    elif preset == "skilled-solo":
        tag = "sk-solo"
    elif preset.endswith("-skilled"):
        tag = "skilled"
    elif preset:
        tag = preset[:8]
    else:
        tag = "bare"
    return f"{ver} ({tag})" if ver != "pre-.22" else ver


def _expand_svg_run_samples(
    run: Mapping[str, str],
    run_tasks: Sequence[Mapping[str, str]],
) -> list[dict[str, float | int]]:
    """Splits a multi-repeat run into per-sweep metric samples when task attempt rows exist."""
    repeat_val = max(1, int(run.get("repeat") or 1))
    if repeat_val > 1 and run_tasks:
        by_attempt: dict[int, list[Mapping[str, str]]] = {}
        for t in run_tasks:
            att = max(1, int((t.get("attempt") or "1").strip() or 1))
            by_attempt.setdefault(att, []).append(t)
        if len(by_attempt) > 1:
            samples: list[dict[str, float | int]] = []
            for att in sorted(by_attempt):
                grp = by_attempt[att]
                n_t = max(1, len(grp))
                passed = sum(1 for r in grp if r.get("passed") == "true")
                pct = passed / n_t * 100.0
                steps_avg = sum(int(r.get("total_steps") or 0) for r in grp) / n_t
                out_k = sum(int(r.get("completion_tokens") or 0) for r in grp) / n_t / 1000.0
                prompt_sum = sum(int(r.get("prompt_tokens") or 0) for r in grp)
                cached_sum = sum(int(r.get("cached_tokens") or 0) for r in grp)
                in_m = prompt_sum / n_t / 1_000_000.0
                cache = (
                    (cached_sum / prompt_sum * 100.0)
                    if prompt_sum > 0
                    else float(run.get("cache_hit_rate_pct") or 0.0)
                )
                samples.append(
                    {
                        "passed": passed,
                        "total": n_t,
                        "pct": pct,
                        "steps": steps_avg,
                        "out_k": out_k,
                        "in_m": in_m,
                        "cache": cache,
                    }
                )
            return samples

    n_tasks = max(1, int(run.get("total_tasks") or 1))
    passed = int(run.get("passed_tasks") or 0)
    pct = float(run.get("pass_rate") or (passed / n_tasks * 100.0))
    return [
        {
            "passed": passed,
            "total": n_tasks,
            "pct": pct,
            "steps": float(run.get("total_steps") or 0) / n_tasks,
            "out_k": float(run.get("completion_tokens") or 0) / n_tasks / 1000.0,
            "in_m": float(run.get("prompt_tokens") or 0) / n_tasks / 1_000_000.0,
            "cache": float(run.get("cache_hit_rate_pct") or 0.0),
        }
    ]


def _render_svg_line_panel(
    *,
    x0: float,
    y0: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    points: Sequence[tuple[int, str, float, str, str]],
    x_labels: Sequence[str],
    y_format: str,
    floor: float | None = None,
    ceil: float | None = None,
    min_span: float = 1.0,
    show_model_sub: bool = False,
    multi_label_mode: str = "mean_count",
    value_format: str | None = None,
) -> list[str]:
    """Renders a single card panel with gridlines, progression lines, and box+dot distributions for multi-run slots."""
    vals = [p[2] for p in points]
    ymin, ymax, ticks = _svg_nice_bounds(vals, floor=floor, ceil=ceil, min_span=min_span)
    pad_l, pad_r, pad_t, pad_b = 54.0, 24.0, 46.0, 34.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    px0 = x0 + pad_l
    py0 = y0 + pad_t
    n_slots = max(1, len(x_labels))

    def _x_at(slot_idx: int) -> float:
        if n_slots == 1:
            return px0 + pw / 2.0
        return (
            px0 + (pw * slot_idx / (n_slots - 1))
            if n_slots <= 4
            else px0 + 24.0 + (pw - 48.0) * slot_idx / (n_slots - 1)
        )

    def _y_at(val: float) -> float:
        ratio = (val - ymin) / (ymax - ymin) if ymax > ymin else 0.5
        return py0 + ph * (1.0 - ratio)

    lines: list[str] = [
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{width:.1f}" height="{height:.1f}" rx="10" fill="#141821" stroke="#262b36" stroke-width="1"/>',
        f'<text x="{x0 + 16:.1f}" y="{y0 + 24:.1f}" font-size="13" font-weight="600" fill="#e6edf3" font-family="ui-sans-serif,system-ui,-apple-system,sans-serif">{html.escape(title)}</text>',
        f'<text x="{x0 + width - 16:.1f}" y="{y0 + 24:.1f}" font-size="11" fill="#8b949e" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(subtitle)}</text>',
    ]
    for tick in ticks:
        ty = _y_at(tick)
        t_lbl = y_format.format(tick)
        lines.append(
            f'<line x1="{px0:.1f}" y1="{ty:.1f}" x2="{px0 + pw:.1f}" y2="{ty:.1f}" stroke="#262b36" stroke-width="1" opacity="0.8"/>'
        )
        lines.append(
            f'<text x="{px0 - 8:.1f}" y="{ty + 3.5:.1f}" font-size="10" fill="#8b949e" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(t_lbl)}</text>'
        )
    lines.append(
        f'<line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py0 + ph:.1f}" stroke="#484f58" stroke-width="1"/>'
    )
    lines.append(
        f'<line x1="{px0:.1f}" y1="{py0 + ph:.1f}" x2="{px0 + pw:.1f}" y2="{py0 + ph:.1f}" stroke="#484f58" stroke-width="1"/>'
    )

    by_model_slots: dict[str, dict[int, list[tuple[float, str, str]]]] = {}
    by_slot_model: dict[tuple[int, str], list[tuple[float, str, str]]] = {}
    for slot_idx, model_key, val, label_txt, color in points:
        by_model_slots.setdefault(model_key, {}).setdefault(slot_idx, []).append(
            (val, label_txt, color)
        )
        by_slot_model.setdefault((slot_idx, model_key), []).append((val, label_txt, color))

    slot_means_for_model: dict[str, dict[int, float]] = {
        m: {
            s_idx: sum(item[0] for item in entries) / len(entries)
            for s_idx, entries in slot_map.items()
        }
        for m, slot_map in by_model_slots.items()
    }
    ordered_slots_for_model: dict[str, list[int]] = {
        m: sorted(slot_map) for m, slot_map in by_model_slots.items()
    }

    for model_key, slot_map in by_model_slots.items():
        ordered_slots = ordered_slots_for_model[model_key]
        if len(ordered_slots) >= 2:
            color = slot_map[ordered_slots[0]][0][2]
            poly = " ".join(
                f"{_x_at(s_idx):.1f},{_y_at(slot_means_for_model[model_key][s_idx]):.1f}"
                for s_idx in ordered_slots
            )
            lines.append(
                f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
            )

    last_slot_for_model = {m: max(slot_map) for m, slot_map in by_model_slots.items()}

    for (slot_idx, model_key), grp in sorted(by_slot_model.items()):
        cx = _x_at(slot_idx)
        is_latest_slot = last_slot_for_model.get(model_key) == slot_idx
        color = grp[0][2]

        if len(grp) == 1:
            val, label_txt, _ = grp[0]
            cy = _y_at(val)
            fill_col = color if is_latest_slot else "#141821"
            stroke_col = "#141821" if is_latest_slot else color
            r = 5.0 if is_latest_slot else 4.5
            lines.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill_col}" stroke="{stroke_col}" stroke-width="2"/>'
            )
            m_slots = ordered_slots_for_model[model_key]
            pos_in_m = m_slots.index(slot_idx)
            prev_v = (
                slot_means_for_model[model_key][m_slots[pos_in_m - 1]] if pos_in_m > 0 else None
            )
            next_v = (
                slot_means_for_model[model_key][m_slots[pos_in_m + 1]]
                if pos_in_m + 1 < len(m_slots)
                else None
            )
            is_dip = (prev_v is not None and val < prev_v) or (next_v is not None and val < next_v)
            above = (not is_dip) and cy >= py0 + 10.0
            if prev_v is not None and next_v is not None and val >= prev_v and val >= next_v:
                above = True
            if cy > py0 + ph * 0.85:
                above = True
            ly = cy - 10.0 if above else cy + 16.0
            lines.append(
                f'<text x="{cx:.1f}" y="{ly:.1f}" font-size="10" fill="#e6edf3" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(label_txt)}</text>'
            )
            if show_model_sub:
                sy = cy + 14.0 if above else ly + 11.0
                short_m = model_key.split("/")[-1][:18]
                lines.append(
                    f'<text x="{cx:.1f}" y="{sy:.1f}" font-size="8.5" fill="#8b949e" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif">{html.escape(short_m)}</text>'
                )
        else:
            vals_grp = [item[0] for item in grp]
            v_min, v_max = min(vals_grp), max(vals_grp)
            v_mean = sum(vals_grp) / len(vals_grp)
            cy_hi = _y_at(v_max)
            cy_lo = _y_at(v_min)
            cy_mean = _y_at(v_mean)

            box_w = 24.0
            bx = cx - box_w / 2.0
            box_h = max(6.0, cy_lo - cy_hi)
            box_y = cy_hi if (cy_lo - cy_hi) >= 6.0 else cy_mean - 3.0
            lines.append(
                f'<rect x="{bx:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="3" fill="{color}" fill-opacity="0.16" stroke="{color}" stroke-width="1.4"/>'
            )
            lines.append(
                f'<line x1="{bx:.1f}" y1="{cy_mean:.1f}" x2="{bx + box_w:.1f}" y2="{cy_mean:.1f}" stroke="{color}" stroke-width="2.2"/>'
            )

            # Plot one dot per run inside the box, horizontally jittered around cx so every run is countable.
            k = len(grp)
            spread = min(14.0, max(6.0, (k - 1) * 4.5))
            sorted_vals = sorted(vals_grp)
            for idx_pt, pt_val in enumerate(sorted_vals):
                px = cx if k == 1 else cx - spread / 2.0 + spread * idx_pt / (k - 1)
                py = _y_at(pt_val)
                lines.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.0" fill="#141821" stroke="{color}" stroke-width="1.7"/>'
                )

            if is_latest_slot:
                lines.append(
                    f'<circle cx="{cx:.1f}" cy="{cy_mean:.1f}" r="4.2" fill="{color}" stroke="#141821" stroke-width="1.5"/>'
                )

            if multi_label_mode == "mean_count":
                top_lbl = f"{v_mean:.1f}% (n={k})"
                bot_lbl = f"[{v_min:.0f}–{v_max:.0f}%]" if v_max > v_min else ""
            else:
                v_fmt = value_format or y_format
                top_lbl = v_fmt.format(v_mean)
                bot_lbl = (
                    f"[{v_fmt.format(v_min)}–{v_fmt.format(v_max)}]"
                    if round(v_max, 1) > round(v_min, 1)
                    else ""
                )

            ly_top = min(box_y, cy_hi) - 7.0
            lines.append(
                f'<text x="{cx:.1f}" y="{ly_top:.1f}" font-size="10" fill="#e6edf3" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(top_lbl)}</text>'
            )
            sub_y = max(box_y + box_h, cy_lo) + 12.0
            if bot_lbl:
                lines.append(
                    f'<text x="{cx:.1f}" y="{sub_y:.1f}" font-size="9" fill="#c9d1d9" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(bot_lbl)}</text>'
                )
                sub_y += 11.0
            if show_model_sub:
                short_m = model_key.split("/")[-1][:18]
                lines.append(
                    f'<text x="{cx:.1f}" y="{sub_y:.1f}" font-size="8.5" fill="#8b949e" text-anchor="middle" font-family="ui-sans-serif,system-ui,sans-serif">{html.escape(short_m)}</text>'
                )

    for slot_idx, lbl in enumerate(x_labels):
        cx = _x_at(slot_idx)
        lines.append(
            f'<text x="{cx:.1f}" y="{py0 + ph + 16:.1f}" font-size="9.5" fill="#8b949e" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(lbl)}</text>'
        )

    return lines


def format_experiments_svg(
    runs: Sequence[Mapping[str, str]],
    task_rows: Sequence[Mapping[str, str]] = (),
    *,
    title: str | None = None,
) -> str:
    """Renders a self-contained dark-card SVG showing pass rate, steps, tokens, and cache hit across runs."""
    if not runs:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 80" width="640" height="80">'
            '<rect width="640" height="80" rx="10" fill="#141821" stroke="#262b36"/>'
            '<text x="320" y="45" font-size="13" fill="#8b949e" text-anchor="middle" '
            'font-family="ui-sans-serif,system-ui,sans-serif">No matching experiment runs found.</text>'
            "</svg>"
        )

    ordered_models: list[str] = []
    for r in runs:
        m = (r.get("model") or "unknown").strip()
        if m not in ordered_models:
            ordered_models.append(m)
    model_colors = {
        m: _SVG_SERIES_PALETTE[idx % len(_SVG_SERIES_PALETTE)]
        for idx, m in enumerate(ordered_models)
    }

    tasks_by_run_id: dict[str, list[Mapping[str, str]]] = {}
    for t in task_rows:
        rid = t.get("run_id", "")
        if rid:
            tasks_by_run_id.setdefault(rid, []).append(t)

    slot_index_by_key: dict[tuple[str, str], int] = {}
    x_labels_wide: list[str] = []
    x_labels_compact: list[str] = []
    pass_pts: list[tuple[int, str, float, str, str]] = []
    step_pts: list[tuple[int, str, float, str, str]] = []
    out_pts: list[tuple[int, str, float, str, str]] = []
    cache_pts: list[tuple[int, str, float, str, str]] = []
    in_bars: list[tuple[int, str, float, str]] = []

    for r in runs:
        m = (r.get("model") or "unknown").strip()
        col = model_colors[m]
        wide_lbl = _short_x_label(r, compact=False)
        compact_lbl = _short_x_label(r, compact=True)
        slot_key = (m, wide_lbl)
        if slot_key not in slot_index_by_key:
            slot_index_by_key[slot_key] = len(x_labels_wide)
            x_labels_wide.append(wide_lbl)
            x_labels_compact.append(compact_lbl)
        slot_idx = slot_index_by_key[slot_key]

        run_tasks = tasks_by_run_id.get(r.get("run_id", ""), [])
        samples = _expand_svg_run_samples(r, run_tasks)
        for sample in samples:
            pct = float(sample["pct"])
            passed = int(sample["passed"])
            n_t = int(sample["total"])
            steps_avg = float(sample["steps"])
            out_k = float(sample["out_k"])
            in_m = float(sample["in_m"])
            cache = float(sample["cache"])
            pass_pts.append((slot_idx, m, pct, f"{pct:.1f}% ({passed}/{n_t})", col))
            step_pts.append((slot_idx, m, steps_avg, f"{steps_avg:.0f}", col))
            out_pts.append((slot_idx, m, out_k, f"{out_k:.0f}k", col))
            cache_pts.append((slot_idx, m, cache, f"{cache:.1f}%", col))
            in_bars.append((slot_idx, m, in_m, col))

    suite_label = (runs[0].get("suite_name") or "Benchmark").strip()
    chart_title = title or f"{suite_label} Progression by Harness Version & Model"

    svg_w = 920.0
    pad = 16.0
    col_w = (svg_w - pad * 3) / 2.0
    p1_h = 260.0
    p2_h = 205.0
    p3_h = 195.0
    legend_h = 34.0
    total_h = pad + p1_h + legend_h + 12.0 + p2_h + 12.0 + p3_h + pad

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(svg_w)} {int(total_h)}" width="{int(svg_w)}" height="{int(total_h)}">',
        f'<rect width="{int(svg_w)}" height="{int(total_h)}" rx="12" fill="#0d1017"/>',
    ]

    parts.extend(
        _render_svg_line_panel(
            x0=pad,
            y0=pad,
            width=svg_w - pad * 2,
            height=p1_h,
            title=chart_title,
            subtitle="within-model progression (box = multi-run range)",
            points=pass_pts,
            x_labels=x_labels_wide,
            y_format="{:.0f}%",
            floor=0.0,
            ceil=100.0,
            min_span=20.0,
            show_model_sub=True,
            multi_label_mode="mean_count",
        )
    )

    ly = pad + p1_h + 22.0
    lx = pad + 8.0
    for m in ordered_models:
        col = model_colors[m]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly - 4:.1f}" r="4.5" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 10:.1f}" y="{ly:.1f}" font-size="11" fill="#c9d1d9" font-family="ui-sans-serif,system-ui,sans-serif">{html.escape(m)}</text>'
        )
        lx += max(125.0, len(m) * 6.8 + 28.0)

    row2_y = pad + p1_h + legend_h + 12.0
    parts.extend(
        _render_svg_line_panel(
            x0=pad,
            y0=row2_y,
            width=col_w,
            height=p2_h,
            title="Avg Steps / Task",
            subtitle="lower = faster",
            points=step_pts,
            x_labels=x_labels_compact,
            y_format="{:.0f}",
            floor=0.0,
            min_span=20.0,
            multi_label_mode="metric",
        )
    )
    parts.extend(
        _render_svg_line_panel(
            x0=pad * 2 + col_w,
            y0=row2_y,
            width=col_w,
            height=p2_h,
            title="Output Tokens / Task",
            subtitle="completion tokens (k)",
            points=out_pts,
            x_labels=x_labels_compact,
            y_format="{:.0f}k",
            floor=0.0,
            min_span=20.0,
            multi_label_mode="metric",
        )
    )

    row3_y = row2_y + p2_h + 12.0
    # Left bottom panel: Prompt Tokens / Task (M) bar chart
    in_vals = [b[2] for b in in_bars]
    _, in_max, in_ticks = _svg_nice_bounds([0.0, *in_vals], floor=0.0, min_span=2.0)
    in_min = 0.0
    parts.append(
        f'<rect x="{pad:.1f}" y="{row3_y:.1f}" width="{col_w:.1f}" height="{p3_h:.1f}" rx="10" fill="#141821" stroke="#262b36" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pad + 16:.1f}" y="{row3_y + 24:.1f}" font-size="13" font-weight="600" fill="#e6edf3" font-family="ui-sans-serif,system-ui,sans-serif">Prompt Tokens / Task</text>'
    )
    parts.append(
        f'<text x="{pad + col_w - 16:.1f}" y="{row3_y + 24:.1f}" font-size="11" fill="#8b949e" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">avg input (M)</text>'
    )
    bp_l, bp_r, bp_t, bp_b = 54.0, 20.0, 46.0, 34.0
    bpx0, bpy0 = pad + bp_l, row3_y + bp_t
    bpw, bph = col_w - bp_l - bp_r, p3_h - bp_t - bp_b
    for tick in in_ticks:
        ty = bpy0 + bph * (1.0 - (tick - in_min) / (in_max - in_min))
        parts.append(
            f'<line x1="{bpx0:.1f}" y1="{ty:.1f}" x2="{bpx0 + bpw:.1f}" y2="{ty:.1f}" stroke="#262b36" stroke-width="1" opacity="0.8"/>'
        )
        parts.append(
            f'<text x="{bpx0 - 8:.1f}" y="{ty + 3.5:.1f}" font-size="10" fill="#8b949e" text-anchor="end" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{tick:.0f}M</text>'
        )
    bars_by_slot: dict[int, list[tuple[str, float, str]]] = {}
    for slot_idx, m, val_m, col in in_bars:
        bars_by_slot.setdefault(slot_idx, []).append((m, val_m, col))
    n_bar_slots = max(1, len(x_labels_compact))
    slot_w = bpw / n_bar_slots
    bar_w = min(30.0, max(10.0, slot_w * 0.58))
    for slot_idx in range(n_bar_slots):
        grp = bars_by_slot.get(slot_idx, [])
        if not grp:
            continue
        k = len(grp)
        slot_cx = bpx0 + slot_w * slot_idx + slot_w / 2.0
        col = grp[-1][2]
        vals_m = [item[1] for item in grp]
        mean_m = sum(vals_m) / k
        bx = slot_cx - bar_w / 2.0
        bh = max(2.0, bph * ((mean_m - in_min) / (in_max - in_min)))
        by = bpy0 + bph - bh
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}" opacity="0.82"/>'
        )
        top_y = by
        if k > 1:
            v_lo, v_hi = min(vals_m), max(vals_m)
            y_hi = bpy0 + bph * (1.0 - (v_hi - in_min) / (in_max - in_min))
            y_lo = bpy0 + bph * (1.0 - (v_lo - in_min) / (in_max - in_min))
            top_y = min(top_y, y_hi)
            parts.append(
                f'<line x1="{slot_cx:.1f}" y1="{y_hi:.1f}" x2="{slot_cx:.1f}" y2="{y_lo:.1f}" stroke="#e6edf3" stroke-width="1.4" opacity="0.85"/>'
            )
            parts.append(
                f'<line x1="{slot_cx - 4:.1f}" y1="{y_hi:.1f}" x2="{slot_cx + 4:.1f}" y2="{y_hi:.1f}" stroke="#e6edf3" stroke-width="1.4" opacity="0.85"/>'
            )
            parts.append(
                f'<line x1="{slot_cx - 4:.1f}" y1="{y_lo:.1f}" x2="{slot_cx + 4:.1f}" y2="{y_lo:.1f}" stroke="#e6edf3" stroke-width="1.4" opacity="0.85"/>'
            )
        parts.append(
            f'<text x="{slot_cx:.1f}" y="{top_y - 5:.1f}" font-size="9.5" fill="#e6edf3" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{mean_m:.1f}</text>'
        )
        parts.append(
            f'<text x="{slot_cx:.1f}" y="{bpy0 + bph + 16:.1f}" font-size="9" fill="#8b949e" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(x_labels_compact[slot_idx])}</text>'
        )

    parts.extend(
        _render_svg_line_panel(
            x0=pad * 2 + col_w,
            y0=row3_y,
            width=col_w,
            height=p3_h,
            title="Cache Hit Rate",
            subtitle="provider-dependent (%)",
            points=cache_pts,
            x_labels=x_labels_compact,
            y_format="{:.0f}%",
            floor=0.0,
            ceil=100.0,
            min_span=15.0,
            multi_label_mode="metric",
            value_format="{:.1f}%",
        )
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
