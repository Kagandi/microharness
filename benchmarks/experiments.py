"""Zero-dependency central CSV experiment tracking and historical backfill."""

from __future__ import annotations

import csv
import hashlib
import json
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


def _format_task_cell(task_row: Mapping[str, str] | None) -> str:
    if task_row is None:
        return "—"
    status = "PASS" if task_row.get("passed") == "true" else "FAIL"
    raw_score = task_row.get("score", "")
    if raw_score:
        return f"{status} ({float(raw_score):.2f})"
    return status


def _format_task_cell_group(task_rows: Sequence[Mapping[str, str]] | None) -> str:
    if not task_rows:
        return "—"
    if len(task_rows) == 1:
        return _format_task_cell(task_rows[0])
    passed_count = sum(1 for row in task_rows if row.get("passed") == "true")
    return f"{passed_count}/{len(task_rows)} PASS"


def format_experiments_markdown(
    runs: Sequence[Mapping[str, str]],
    task_rows: Sequence[Mapping[str, str]] = (),
    *,
    include_tasks: bool = True,
) -> str:
    """Renders sanitized Markdown summary and optional per-task matrix for selected runs."""
    if not runs:
        return "_No matching experiment runs found._"

    show_repeat = any((r.get("pass_at_k") or r.get("pass_pow_k")) for r in runs)
    repeat_hdr = " pass@k / pass^k |" if show_repeat else ""
    repeat_align = " :--- |" if show_repeat else ""
    show_cost = any(extract_reported_cost(r) is not None for r in runs)
    cost_hdr = " Cost |" if show_cost else ""
    cost_align = " :--- |" if show_cost else ""
    lines = [
        f"| Run | Version | Model | Preset | Pass Rate |{repeat_hdr} Mean Score | Steps | Duration | Cache Hit |{cost_hdr}",
        f"| :--- | :--- | :--- | :--- | :--- |{repeat_align} :--- | :--- | :--- | :--- |{cost_align}",
    ]
    for r in runs:
        run_label = f"`{r.get('run_name') or r.get('run_id', '')}`"
        ver = f"`{r['harness_version']}`" if r.get("harness_version") else "pre-`0.1.22`"
        model = f"`{r['model']}`" if r.get("model") else "—"
        if r.get("reasoning_effort"):
            model = f"{model} (`{r['reasoning_effort']}`)"
        preset = f"`{r['preset']}`" if r.get("preset") else "—"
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
        duration = _format_duration_compact(r.get("duration_s", ""))
        cache = f"`{r['cache_hit_rate_pct']}%`" if r.get("cache_hit_rate_pct") else "—"
        cost_val = extract_reported_cost(r)
        cost_cell = (
            f" {f'`${cost_val:.4f}`' if cost_val is not None else '—'} |" if show_cost else ""
        )
        lines.append(
            f"| {run_label} | {ver} | {model} | {preset} | {pass_cell} |{rep_cell} {score} | {steps} | {duration} | {cache} |{cost_cell}"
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
                _format_task_cell_group(per_run.get(rid)) for rid in run_ids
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
