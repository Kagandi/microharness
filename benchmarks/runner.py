from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from benchmarks.experiments import ExperimentTracker, derive_run_id
from core.defaults import load_defaults
from core.evaluator import Evaluator
from core.harness import Harness
from core.types import EvalResult, RunResult, Task
from core.usage import coerce_reported_cost, extract_reported_cost, sum_reported_costs

_DEFAULTS = load_defaults()
DEFAULT_BENCHMARK_JOBS: int = int(_DEFAULTS["benchmark_jobs"])
DEFAULT_BENCHMARK_REPEAT: int = int(_DEFAULTS["benchmark_repeat"])


class _BenchmarkHalted(Exception):
    """Internal control-flow signal raised before a queued worker starts after a halt."""


def _validate_positive_int(value: int, name: str) -> int:
    """Validates a positive integer runtime parameter, rejecting booleans and non-positives."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value!r}.")
    return value


def parse_task_filters(task_filter: str | None) -> list[str]:
    """Splits a comma-separated task filter string into normalized lowercase terms."""
    if not task_filter:
        return []
    return [part.strip().lower() for part in task_filter.split(",") if part.strip()]


def split_task_filters(task_filter: str | None) -> tuple[list[str], list[str]]:
    """Splits a task filter string into ``(include_terms, exclude_terms)``.

    Terms prefixed with ``!`` or ``-`` exclude matching tasks.
    """
    includes: list[str] = []
    excludes: list[str] = []
    for term in parse_task_filters(task_filter):
        if term.startswith(("!", "-")):
            clean = term[1:].strip()
            if clean:
                excludes.append(clean)
        else:
            includes.append(term)
    return includes, excludes


def matches_task_filter(
    candidates: list[str] | tuple[str, ...] | set[str],
    includes: list[str],
    excludes: list[str],
    *,
    exact: bool = False,
) -> bool:
    """Checks whether normalized task candidate identifiers match include/exclude filters."""
    normalized = [c.lower() for c in candidates]

    def _matches(term: str) -> bool:
        if exact:
            return any(term == cand for cand in normalized)
        return any(term in cand for cand in normalized)

    if includes and not any(_matches(term) for term in includes):
        return False
    if excludes and any(_matches(term) for term in excludes):
        return False
    return True


@dataclass
class TaskReport:
    task_id: str
    passed: bool
    score: float
    total_steps: int
    duration_s: float
    finish_reason: str
    trace_path: str
    workspace_path: str
    patch_path: str | None = None
    feedback: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    rate_limit_wait_s: float = 0.0
    total_cost_usd: float | None = None
    attempt: int = 1
    subagent_steps: int = 0
    subagent_prompt_tokens: int = 0
    subagent_completion_tokens: int = 0
    subagent_cached_tokens: int = 0
    parent_cost_usd: float | None = None
    subagent_cost_usd: float | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    escalated_from: str | None = None
    escalated_to: str | None = None
    checkpoint_source: str | None = None
    checkpoint_step: str | None = None
    replay_agent: str | None = None
    checkpoint_source_passed: bool | None = None
    checkpoint_workspace_source: str | None = None


@dataclass
class BenchmarkReport:
    suite_name: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    mean_score: float
    total_duration_s: float
    tasks: list[TaskReport]
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    total_rate_limit_wait_s: float = 0.0
    total_cost_usd: float | None = None
    config: dict[str, Any] = field(default_factory=dict)
    repeat: int = 1
    unique_tasks: int | None = None
    pass_at_k: float | None = None
    pass_pow_k: float | None = None
    total_subagent_steps: int = 0
    total_parent_cost_usd: float | None = None
    total_subagent_cost_usd: float | None = None
    escalated_tasks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _has_multiple_attempts(self) -> bool:
        return self.repeat > 1 or any(t.attempt != 1 for t in self.tasks)

    def to_markdown(self) -> str:
        """Formats the benchmark results into a clean markdown document."""
        multi_attempt = self._has_multiple_attempts()
        lines = [
            f"# {self.suite_name} Benchmark Report\n",
            "## Summary\n",
            f"- **Pass Rate:** {self.passed_tasks}/{self.total_tasks} ({self.pass_rate:.1f}%)",
            f"- **Mean Score:** {self.mean_score:.2f}",
            f"- **Total Duration:** {self.total_duration_s:.1f}s ({self.total_duration_s / 60:.1f} min)",
        ]
        if multi_attempt:
            unique_count = self.unique_tasks or len({t.task_id for t in self.tasks})
            lines.append(f"- **Repeats:** {self.repeat} attempt(s) x {unique_count} task(s)")
            if self.pass_at_k is not None:
                lines.append(f"- **pass@{self.repeat}:** {self.pass_at_k:.1f}%")
            if self.pass_pow_k is not None:
                lines.append(f"- **pass^{self.repeat}:** {self.pass_pow_k:.1f}%")
        if self.total_rate_limit_wait_s > 0:
            lines.append(f"- **Total Rate Limit Wait:** {self.total_rate_limit_wait_s:.1f}s")
        if self.total_prompt_tokens > 0 or self.total_completion_tokens > 0:
            lines.extend(
                [
                    f"- **Input Tokens:** {self.total_prompt_tokens:,}",
                    f"- **Cached Tokens:** {self.total_cached_tokens:,} ({self.cache_hit_rate_pct:.1f}% hit rate)",
                    f"- **Output Tokens:** {self.total_completion_tokens:,}",
                ]
            )
        if self.total_cost_usd is not None:
            lines.append(f"- **Total Cost:** ${self.total_cost_usd:.4f}")
        if self.total_subagent_steps > 0:
            sub_cost_str = (
                f", ${self.total_subagent_cost_usd:.4f}"
                if self.total_subagent_cost_usd is not None
                else ""
            )
            lines.append(f"- **Subagent Steps:** {self.total_subagent_steps}{sub_cost_str}")
        if self.escalated_tasks > 0:
            lines.append(f"- **Escalated Tasks:** {self.escalated_tasks}/{len(self.tasks)}")
        if self.config:
            lines.append("\n## Configuration\n")
            for k, v in sorted(self.config.items()):
                lines.append(f"- **{k}:** `{v}`")

        show_cost = any(t.total_cost_usd is not None for t in self.tasks)
        show_esc = any(t.escalated for t in self.tasks)
        attempt_hdr = " Attempt |" if multi_attempt else ""
        attempt_align = " :---: |" if multi_attempt else ""
        cost_hdr = " Cost |" if show_cost else ""
        cost_align = " :---: |" if show_cost else ""
        esc_hdr = " Escalation |" if show_esc else ""
        esc_align = " :---: |" if show_esc else ""
        lines.extend(
            [
                "\n## Task Scorecard\n",
                f"| Task ID |{attempt_hdr} Status | Score | Steps | Duration | RL Wait | Tokens (In / Out) | Cache Hit |{cost_hdr}{esc_hdr} Trace |",
                f"| :--- |{attempt_align} :---: | :---: | :---: | :---: | :---: | :---: | :---: |{cost_align}{esc_align} :---: |",
            ]
        )
        for t in self.tasks:
            status_str = "PASSED ✅" if t.passed else "FAILED ❌"
            trace_short = Path(t.trace_path).name if t.trace_path else "-"
            tokens_str = f"{t.prompt_tokens:,} / {t.completion_tokens:,}"
            hit_str = f"{t.cache_hit_rate_pct:.1f}%" if t.prompt_tokens > 0 else "-"
            rl_str = f"{t.rate_limit_wait_s:.1f}s" if t.rate_limit_wait_s > 0 else "-"
            attempt_cell = f" {t.attempt} |" if multi_attempt else ""
            cost_cell = (
                f" {f'${t.total_cost_usd:.4f}' if t.total_cost_usd is not None else '-'} |"
                if show_cost
                else ""
            )
            esc_cell = (
                f" {(t.escalation_reason or 'yes') if t.escalated else '-'} |" if show_esc else ""
            )
            lines.append(
                f"| `{t.task_id}` |{attempt_cell} {status_str} | {t.score:.2f} | {t.total_steps} | {t.duration_s:.1f}s | {rl_str} | {tokens_str} | {hit_str} |{cost_cell}{esc_cell} `{trace_short}` |"
            )
        lines.append("")
        return "\n".join(lines)

    def print_scorecard(self) -> None:
        multi_attempt = self._has_multiple_attempts()
        show_cost = (
            any(t.total_cost_usd is not None for t in self.tasks) or self.total_cost_usd is not None
        )
        show_esc = any(t.escalated for t in self.tasks)
        width = (128 if show_cost else 118) + (6 if multi_attempt else 0) + (20 if show_esc else 0)
        print("\n" + "=" * width)
        print(f"📊 {self.suite_name.upper()} BENCHMARK SCORECARD".center(width))
        print("=" * width)
        if self.config:
            cfg_parts = []
            if self.config.get("model"):
                cfg_parts.append(f"Model: {self.config['model']}")
            if self.config.get("provider"):
                cfg_parts.append(f"Provider: {self.config['provider']}")
            if self.config.get("reasoning_effort"):
                cfg_parts.append(f"Reasoning: {str(self.config['reasoning_effort']).upper()}")
            if self.config.get("max_steps"):
                cfg_parts.append(f"Max Steps: {self.config['max_steps']}")
            if self.config.get("jobs") and int(self.config["jobs"]) > 1:
                cfg_parts.append(f"Jobs: {self.config['jobs']}")
            if self.repeat > 1:
                cfg_parts.append(f"Repeat: {self.repeat}")
            if cfg_parts:
                print(("Config: " + " | ".join(cfg_parts)).center(width))
                print("-" * width)
        attempt_hdr = f"{'Att':<5} " if multi_attempt else ""
        cost_hdr = f"{'Cost':<10} " if show_cost else ""
        esc_hdr = f"{'Esc':<20} " if show_esc else ""
        header = (
            f"{'Task ID':<28} {attempt_hdr}{'Status':<10} {'Score':<6} {'Steps':<6} {'Duration':<9} "
            f"{'RL Wait':<9} {'Tokens (In / Out)':<20} {'Cache Hit':<10} {cost_hdr}{esc_hdr}{'Trace'}"
        )
        print(header)
        print("-" * width)
        for t in self.tasks:
            status_str = "PASSED ✅" if t.passed else "FAILED ❌"
            trace_short = Path(t.trace_path).name if t.trace_path else "-"
            tokens_str = f"{t.prompt_tokens:,} / {t.completion_tokens:,}"
            hit_str = f"{t.cache_hit_rate_pct:.1f}%" if t.prompt_tokens > 0 else "-"
            rl_wait_str = f"{t.rate_limit_wait_s:.1f}s" if t.rate_limit_wait_s > 0 else "-"
            attempt_col = f"{t.attempt:<5} " if multi_attempt else ""
            cost_col = (
                f"{f'${t.total_cost_usd:.4f}' if t.total_cost_usd is not None else '-':<10} "
                if show_cost
                else ""
            )
            esc_val = (t.escalation_reason or "yes") if t.escalated else "-"
            esc_col = f"{esc_val[:19]:<20} " if show_esc else ""
            line = (
                f"{t.task_id:<28} {attempt_col}{status_str:<10} {t.score:<6.2f} {t.total_steps:<6} {t.duration_s:<8.1f}s "
                f"{rl_wait_str:<9} {tokens_str:<20} {hit_str:<10} {cost_col}{esc_col}{trace_short}"
            )
            print(line)
        print("-" * width)
        summary = (
            f"Result: {self.passed_tasks}/{self.total_tasks} passed ({self.pass_rate:.1f}%) "
            f"| Mean Score: {self.mean_score:.2f} | Total Time: {self.total_duration_s:.1f}s"
        )
        if self.escalated_tasks > 0:
            summary += f" | Escalated: {self.escalated_tasks}"
        if multi_attempt and self.pass_at_k is not None and self.pass_pow_k is not None:
            summary += (
                f" | pass@{self.repeat}: {self.pass_at_k:.1f}% "
                f"| pass^{self.repeat}: {self.pass_pow_k:.1f}%"
            )
        if self.total_rate_limit_wait_s > 0:
            summary += f" (Throttled: {self.total_rate_limit_wait_s:.1f}s)"
        if self.total_cost_usd is not None and (
            self.total_prompt_tokens == 0 and self.total_completion_tokens == 0
        ):
            summary += f" | Cost: ${self.total_cost_usd:.4f}"
        print(summary.center(width))
        if self.total_prompt_tokens > 0 or self.total_completion_tokens > 0:
            token_summary = (
                f"Tokens: {self.total_prompt_tokens:,} in ({self.total_cached_tokens:,} cached - "
                f"{self.cache_hit_rate_pct:.1f}% hit rate) | {self.total_completion_tokens:,} out"
            )
            if self.total_cost_usd is not None:
                token_summary += f" | Cost: ${self.total_cost_usd:.4f}"
            print(token_summary.center(width))
        print("=" * width + "\n")


def compute_repeat_metrics(
    task_reports: Sequence[TaskReport],
    *,
    unique_tasks: int | None = None,
    repeat: int = 1,
) -> tuple[float | None, float | None]:
    """Computes empirical ``pass@k`` (any attempt passed) and ``pass^k`` (all attempts passed)."""
    if repeat <= 1:
        return None, None
    by_task: dict[str, list[TaskReport]] = {}
    for report in task_reports:
        by_task.setdefault(report.task_id, []).append(report)
    denom = unique_tasks if (unique_tasks is not None and unique_tasks > 0) else len(by_task)
    if denom <= 0:
        return 0.0, 0.0
    any_passed = sum(1 for grp in by_task.values() if any(t.passed for t in grp))
    all_passed = sum(
        1 for grp in by_task.values() if len(grp) >= repeat and all(t.passed for t in grp)
    )
    return round(any_passed / denom * 100.0, 2), round(all_passed / denom * 100.0, 2)


def _build_report(
    suite_name: str,
    total_tasks: int,
    task_reports: list[TaskReport],
    duration_s: float,
    config: dict[str, Any] | None = None,
    *,
    repeat: int = 1,
    unique_tasks: int | None = None,
) -> BenchmarkReport:
    """Builds a BenchmarkReport with consistent denominators and zero-division guards."""
    passed = sum(1 for t in task_reports if t.passed)
    denominator = total_tasks if total_tasks > 0 else len(task_reports)
    pass_rate = (passed / denominator * 100.0) if denominator > 0 else 0.0
    mean_score = (sum(t.score for t in task_reports) / denominator) if denominator > 0 else 0.0

    total_prompt = sum(t.prompt_tokens for t in task_reports)
    total_comp = sum(t.completion_tokens for t in task_reports)
    total_cached = sum(t.cached_tokens for t in task_reports)
    overall_hit_rate = round(total_cached / total_prompt * 100.0, 1) if total_prompt > 0 else 0.0
    total_rl_wait = round(sum(t.rate_limit_wait_s for t in task_reports), 2)
    total_cost_usd = sum_reported_costs(t.total_cost_usd for t in task_reports)
    total_sub_steps = sum(int(getattr(t, "subagent_steps", 0) or 0) for t in task_reports)
    total_parent_cost = sum_reported_costs(t.parent_cost_usd for t in task_reports)
    total_sub_cost = sum_reported_costs(t.subagent_cost_usd for t in task_reports)
    escalated_tasks = sum(1 for t in task_reports if getattr(t, "escalated", False))

    effective_unique = (
        unique_tasks
        if unique_tasks is not None
        else (len({t.task_id for t in task_reports}) if task_reports else denominator)
    )
    pass_at_k, pass_pow_k = compute_repeat_metrics(
        task_reports, unique_tasks=effective_unique, repeat=repeat
    )

    return BenchmarkReport(
        suite_name=suite_name,
        total_tasks=total_tasks,
        passed_tasks=passed,
        pass_rate=pass_rate,
        mean_score=mean_score,
        total_duration_s=duration_s,
        tasks=list(task_reports),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_cached_tokens=total_cached,
        cache_hit_rate_pct=overall_hit_rate,
        total_rate_limit_wait_s=total_rl_wait,
        total_cost_usd=total_cost_usd,
        config=dict(config or {}),
        repeat=repeat,
        unique_tasks=effective_unique,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
        total_subagent_steps=total_sub_steps,
        total_parent_cost_usd=total_parent_cost,
        total_subagent_cost_usd=total_sub_cost,
        escalated_tasks=escalated_tasks,
    )


def _atomic_write_text(target: Path, content: str) -> None:
    """Atomically writes text to ``target`` via a PID/thread-scoped temp file."""
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, target)


def _report_file_path(output_dir: Path | str, suite_name: str) -> Path:
    slug = suite_name.lower().replace("-", "_")
    return Path(output_dir) / f"{slug}_report.json"


def _save_report_json(report: BenchmarkReport, output_dir: Path | str, suite_name: str) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    report_file = _report_file_path(out_path, suite_name)
    _atomic_write_text(report_file, json.dumps(report.to_dict(), indent=2))
    md_file = report_file.with_suffix(".md")
    _atomic_write_text(md_file, report.to_markdown())
    return report_file


def _persist_benchmark_progress(
    *,
    suite_name: str,
    total_tasks: int,
    task_reports: list[TaskReport],
    duration_s: float,
    config: dict[str, Any],
    output_dir: Path | None,
    tracker: ExperimentTracker | None,
    run_id: str,
    repeat: int = 1,
    unique_tasks: int | None = None,
) -> tuple[BenchmarkReport, Path | None]:
    """Builds a report snapshot and persists JSON/MD/experiment-tracker outputs."""
    report = _build_report(
        suite_name=suite_name,
        total_tasks=total_tasks,
        task_reports=task_reports,
        duration_s=duration_s,
        config=config,
        repeat=repeat,
        unique_tasks=unique_tasks,
    )
    report_file = _save_report_json(report, output_dir, suite_name) if output_dir else None
    if tracker is not None:
        tracker.record_run(report, output_dir=output_dir, run_id=run_id)
    return report, report_file


def _task_report_from_run_result(
    task_id: str,
    run_result: RunResult,
    *,
    attempt: int = 1,
) -> TaskReport:
    return TaskReport(
        task_id=task_id,
        passed=run_result.passed,
        score=run_result.score,
        total_steps=run_result.total_steps,
        duration_s=run_result.duration_s,
        finish_reason=run_result.finish_reason,
        trace_path=run_result.trace_path,
        workspace_path=run_result.workspace_path,
        patch_path=run_result.patch_path,
        feedback=run_result.eval_result.feedback if run_result.eval_result else "",
        prompt_tokens=run_result.prompt_tokens,
        completion_tokens=run_result.completion_tokens,
        cached_tokens=run_result.cached_tokens,
        cache_hit_rate_pct=run_result.cache_hit_rate_pct,
        rate_limit_wait_s=run_result.rate_limit_wait_s,
        total_cost_usd=coerce_reported_cost(getattr(run_result, "total_cost_usd", None)),
        attempt=attempt,
        subagent_steps=int(getattr(run_result, "subagent_steps", 0) or 0),
        subagent_prompt_tokens=int(getattr(run_result, "subagent_prompt_tokens", 0) or 0),
        subagent_completion_tokens=int(getattr(run_result, "subagent_completion_tokens", 0) or 0),
        subagent_cached_tokens=int(getattr(run_result, "subagent_cached_tokens", 0) or 0),
        parent_cost_usd=coerce_reported_cost(getattr(run_result, "parent_cost_usd", None)),
        subagent_cost_usd=coerce_reported_cost(getattr(run_result, "subagent_cost_usd", None)),
    )


def _execute_trial(
    harness_factory: Callable[[Evaluator], Harness],
    task: Task,
    evaluator: Evaluator,
    trial_executor: Callable[[Callable[[Evaluator], Harness], Task, Evaluator], RunResult]
    | None = None,
) -> tuple[RunResult, str | None]:
    """Runs a single benchmark trial with an isolated Task copy, capturing interrupts and errors."""
    isolated_task = replace(task, initial_files=dict(task.initial_files))
    try:
        if trial_executor is not None:
            return trial_executor(harness_factory, isolated_task, evaluator), None
        harness = harness_factory(evaluator)
        return harness.run(isolated_task), None
    except KeyboardInterrupt:
        return (
            RunResult(
                task_id=task.id,
                passed=False,
                score=0.0,
                total_steps=0,
                duration_s=0.0,
                finish_reason="interrupted",
                trace_path="",
                workspace_path="",
                eval_result=EvalResult(
                    passed=False, score=0.0, feedback="Interrupted by user (Ctrl+C)."
                ),
            ),
            "user interruption",
        )
    except Exception as exc:
        return (
            RunResult(
                task_id=task.id,
                passed=False,
                score=0.0,
                total_steps=0,
                duration_s=0.0,
                finish_reason="error",
                trace_path="",
                workspace_path="",
                eval_result=EvalResult(passed=False, score=0.0, feedback=f"Execution error: {exc}"),
            ),
            f"error: {exc}",
        )


_RETRIABLE_FINISH_REASONS: frozenset[str] = frozenset(
    {"error", "environment_error", "rate_limited"}
)


@dataclass(frozen=True)
class TrialSpec:
    """Indexed trial unit scheduled for benchmark execution."""

    slot: int
    task: Task
    evaluator: Evaluator
    attempt: int = 1


def _expand_trials(
    tasks: Sequence[tuple[Task, Evaluator]],
    repeat: int = 1,
) -> list[TrialSpec]:
    """Expands `(Task, Evaluator)` pairs across `repeat` attempts in deterministic order."""
    repeat = _validate_positive_int(repeat, "repeat")
    trials: list[TrialSpec] = []
    for task, evaluator in tasks:
        for attempt in range(1, repeat + 1):
            trials.append(
                TrialSpec(
                    slot=len(trials),
                    task=task,
                    evaluator=evaluator,
                    attempt=attempt,
                )
            )
    return trials


def _is_retriable_error_trial(raw: Mapping[str, Any]) -> bool:
    """Returns True when a persisted trial failed due to an error/rate-limit and should be retried.

    Retains trials that passed or completed normal evaluation without an infrastructure error,
    while flagging API/environment/rate-limit errors and zero-step non-passing aborts for rerun.
    """
    if bool(raw.get("passed", False)):
        return False
    finish_reason = str(raw.get("finish_reason", "completed"))
    total_steps = int(raw.get("total_steps", 0) or 0)
    return finish_reason in _RETRIABLE_FINISH_REASONS or total_steps == 0


def _task_report_from_dict(raw: Mapping[str, Any]) -> TaskReport:
    """Deserializes a persisted task report mapping into a `TaskReport`."""
    task_id = str(raw.get("task_id", "")).strip()
    if not task_id:
        raise ValueError("Task report entry is missing a non-empty 'task_id'.")
    is_passed = bool(raw.get("passed", False))
    raw_score = raw.get("score")
    score = float(raw_score) if raw_score is not None else (1.0 if is_passed else 0.0)
    return TaskReport(
        task_id=task_id,
        passed=is_passed,
        score=score,
        total_steps=int(raw.get("total_steps", 0) or 0),
        duration_s=float(raw.get("duration_s", 0.0)),
        finish_reason=str(raw.get("finish_reason", "completed")),
        trace_path=str(raw.get("trace_path", "")),
        workspace_path=str(raw.get("workspace_path", "")),
        patch_path=raw.get("patch_path"),
        feedback=str(raw.get("feedback", "")),
        prompt_tokens=int(raw.get("prompt_tokens", 0) or 0),
        completion_tokens=int(raw.get("completion_tokens", 0) or 0),
        cached_tokens=int(raw.get("cached_tokens", 0) or 0),
        cache_hit_rate_pct=float(raw.get("cache_hit_rate_pct", 0.0)),
        rate_limit_wait_s=float(raw.get("rate_limit_wait_s", 0.0)),
        total_cost_usd=extract_reported_cost(raw),
        attempt=int(raw.get("attempt", 1) or 1),
        subagent_steps=int(raw.get("subagent_steps", 0) or 0),
        subagent_prompt_tokens=int(raw.get("subagent_prompt_tokens", 0) or 0),
        subagent_completion_tokens=int(raw.get("subagent_completion_tokens", 0) or 0),
        subagent_cached_tokens=int(raw.get("subagent_cached_tokens", 0) or 0),
        parent_cost_usd=coerce_reported_cost(raw.get("parent_cost_usd")),
        subagent_cost_usd=coerce_reported_cost(raw.get("subagent_cost_usd")),
        escalated=bool(raw.get("escalated", False)),
        escalation_reason=raw.get("escalation_reason"),
        escalated_from=raw.get("escalated_from"),
        escalated_to=raw.get("escalated_to"),
        checkpoint_source=raw.get("checkpoint_source"),
        checkpoint_step=raw.get("checkpoint_step"),
        replay_agent=raw.get("replay_agent"),
        checkpoint_source_passed=(
            bool(raw["checkpoint_source_passed"])
            if raw.get("checkpoint_source_passed") is not None
            else None
        ),
        checkpoint_workspace_source=raw.get("checkpoint_workspace_source"),
    )


def _load_retained_trials(
    report_file: Path,
    suite_name: str,
    repeat: int,
    effective_config: dict[str, Any],
    *,
    verbose: bool,
) -> tuple[dict[tuple[str, int], TaskReport], dict[str, Any]]:
    """Loads retained non-error trials and merged config from a prior benchmark report."""
    merged_config = dict(effective_config)
    if not report_file.is_file():
        return {}, merged_config

    retained: dict[tuple[str, int], TaskReport] = {}
    try:
        prev_data = json.loads(report_file.read_text(encoding="utf-8"))
        if not isinstance(prev_data, Mapping):
            raise ValueError("Previous report JSON root must be an object.")

        prev_cfg = prev_data.get("config", {})
        if isinstance(prev_cfg, Mapping):
            merged_config = {**prev_cfg, **merged_config}

        raw_tasks = prev_data.get("tasks", [])
        if raw_tasks is None:
            raw_tasks = []
        if not isinstance(raw_tasks, list):
            raise ValueError("Previous report 'tasks' field must be a list.")

        for raw_task in raw_tasks:
            if not isinstance(raw_task, Mapping):
                continue
            if not str(raw_task.get("task_id", "")).strip():
                continue
            if _is_retriable_error_trial(raw_task):
                continue
            report_item = _task_report_from_dict(raw_task)
            retained[(report_item.task_id, report_item.attempt)] = report_item
    except Exception as exc:
        if verbose:
            print(f"⚠️ Could not load previous report for resume ({exc}). Running all tasks.")
        return {}, dict(effective_config)

    if verbose and retained:
        print(
            f"🔄 Resuming {suite_name}: {len(retained)} trial(s) already completed in previous run (retaining results)."
        )
        max_retained_attempt = max((att for _, att in retained), default=1)
        if max_retained_attempt > repeat:
            print(
                f"⚠️ Warning: Previous report includes attempt(s) up to {max_retained_attempt}, "
                f"but repeat={repeat}; pass --repeat {max_retained_attempt} to resume all attempts."
            )
    return retained, merged_config


def _format_attempt_suffix(attempt: int, repeat: int) -> str:
    return f" [attempt {attempt}/{repeat}]" if repeat > 1 else ""


def _partition_trials(
    trial_specs: Sequence[TrialSpec],
    retained_map: Mapping[tuple[str, int], TaskReport],
    *,
    repeat: int,
    total_trials: int,
    verbose: bool,
) -> tuple[dict[int, TaskReport], list[TrialSpec]]:
    """Splits scheduled trials into retained slot results and pending trials to execute."""
    retained_results: dict[int, TaskReport] = {}
    pending_specs: list[TrialSpec] = []
    for spec in trial_specs:
        retained = retained_map.get((spec.task.id, spec.attempt))
        if retained is not None:
            if verbose:
                status_str = (
                    "PASSED" if retained.passed else f"COMPLETED ({retained.finish_reason})"
                )
                att_str = _format_attempt_suffix(spec.attempt, repeat)
                print(
                    f"\n[{spec.slot + 1}/{total_trials}] ⏭️ Task '{spec.task.id}'{att_str} already {status_str} "
                    f"in previous run (score={retained.score:.2f}). Skipping."
                )
            retained_results[spec.slot] = retained
        else:
            pending_specs.append(spec)
    return retained_results, pending_specs


def _record_trial_result(
    spec: TrialSpec,
    run_result: RunResult,
    halt_reason: str | None,
    *,
    results: dict[int, TaskReport],
    state_lock: threading.Lock,
    on_progress: Callable[[list[TaskReport]], None] | None,
    task_report_enricher: Callable[[TrialSpec, TaskReport], TaskReport] | None = None,
) -> tuple[TaskReport, str | None]:
    report_item = _task_report_from_run_result(spec.task.id, run_result, attempt=spec.attempt)
    if task_report_enricher is not None:
        report_item = task_report_enricher(spec, report_item)
    with state_lock:
        results[spec.slot] = report_item
        if on_progress is not None:
            on_progress([results[idx] for idx in sorted(results)])
    effective_halt = "rate_limited" if run_result.finish_reason == "rate_limited" else halt_reason
    return report_item, effective_halt


def _print_parallel_trial_result(
    spec: TrialSpec,
    report_item: TaskReport,
    *,
    total_trials: int,
    repeat: int,
    io_lock: threading.Lock,
) -> None:
    att_str = _format_attempt_suffix(spec.attempt, repeat)
    badge = "✅ PASS" if report_item.passed else "❌ FAIL"
    cost_s = (
        f" | ${report_item.total_cost_usd:.4f}" if report_item.total_cost_usd is not None else ""
    )
    with io_lock:
        print(
            f"[{spec.slot + 1}/{total_trials}] {badge} {spec.task.id}{att_str} "
            f"(score={report_item.score:.2f}, steps={report_item.total_steps}, "
            f"{report_item.duration_s:.1f}s{cost_s})"
        )


def _print_halt_notice(halt_info: tuple[str, str | None], saved_count: int) -> None:
    halted_task_id, raw_reason = halt_info
    if raw_reason == "rate_limited":
        reason_msg = "rate limits"
        tip_msg = "once your rate limits reset"
    elif raw_reason == "user interruption":
        reason_msg = "user interruption"
        tip_msg = "to continue"
    else:
        reason_msg = raw_reason or "error"
        tip_msg = "to retry or continue"
    print(
        f"\n🛑 Benchmark halted due to {reason_msg} on task '{halted_task_id}'.\n"
        f"Saved {saved_count} trial result(s) to report.\n"
        f"Tip: Run with --resume {tip_msg}."
    )


def _run_sequential_trials(
    pending: Sequence[TrialSpec],
    harness_factory: Callable[[Evaluator], Harness],
    *,
    total_trials: int,
    repeat: int,
    verbose: bool,
    results: dict[int, TaskReport],
    state_lock: threading.Lock,
    on_progress: Callable[[list[TaskReport]], None] | None,
    trial_executor: Callable[[Callable[[Evaluator], Harness], Task, Evaluator], RunResult]
    | None = None,
    task_report_enricher: Callable[[TrialSpec, TaskReport], TaskReport] | None = None,
) -> tuple[str, str | None] | None:
    for spec in pending:
        if verbose:
            att_str = _format_attempt_suffix(spec.attempt, repeat)
            print(f"\n[{spec.slot + 1}/{total_trials}] Running Task: {spec.task.id}{att_str}")

        run_result, halt_reason = _execute_trial(
            harness_factory, spec.task, spec.evaluator, trial_executor=trial_executor
        )
        _, effective_halt = _record_trial_result(
            spec,
            run_result,
            halt_reason,
            results=results,
            state_lock=state_lock,
            on_progress=on_progress,
            task_report_enricher=task_report_enricher,
        )
        if effective_halt is not None:
            return (spec.task.id, effective_halt)
    return None


def _run_parallel_trials(
    pending: Sequence[TrialSpec],
    harness_factory: Callable[[Evaluator], Harness],
    *,
    jobs: int,
    total_trials: int,
    repeat: int,
    verbose: bool,
    results: dict[int, TaskReport],
    state_lock: threading.Lock,
    on_progress: Callable[[list[TaskReport]], None] | None,
    trial_executor: Callable[[Callable[[Evaluator], Harness], Task, Evaluator], RunResult]
    | None = None,
    task_report_enricher: Callable[[TrialSpec, TaskReport], TaskReport] | None = None,
) -> tuple[str, str | None] | None:
    io_lock = threading.Lock()
    stop_event = threading.Event()
    worker_count = min(jobs, len(pending))
    halt_info: tuple[str, str | None] | None = None

    def _worker(spec: TrialSpec) -> tuple[RunResult, str | None]:
        if stop_event.is_set():
            raise _BenchmarkHalted()
        if verbose:
            att_str = _format_attempt_suffix(spec.attempt, repeat)
            with io_lock:
                print(f"[{spec.slot + 1}/{total_trials}] ▶️ Started: {spec.task.id}{att_str}")
        return _execute_trial(
            harness_factory, spec.task, spec.evaluator, trial_executor=trial_executor
        )

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_to_spec: dict[Future[tuple[RunResult, str | None]], TrialSpec] = {}
        spec_iter = iter(pending)

        def _submit_next() -> bool:
            if stop_event.is_set():
                return False
            next_spec = next(spec_iter, None)
            if next_spec is None:
                return False
            future_to_spec[pool.submit(_worker, next_spec)] = next_spec
            return True

        for _ in range(worker_count):
            if not _submit_next():
                break

        try:
            while future_to_spec:
                done, _ = wait(list(future_to_spec), return_when=FIRST_COMPLETED)
                for fut in done:
                    spec = future_to_spec.pop(fut)
                    try:
                        run_result, halt_reason = fut.result()
                    except _BenchmarkHalted:
                        continue

                    report_item, effective_halt = _record_trial_result(
                        spec,
                        run_result,
                        halt_reason,
                        results=results,
                        state_lock=state_lock,
                        on_progress=on_progress,
                        task_report_enricher=task_report_enricher,
                    )
                    if verbose:
                        _print_parallel_trial_result(
                            spec,
                            report_item,
                            total_trials=total_trials,
                            repeat=repeat,
                            io_lock=io_lock,
                        )
                    if effective_halt is not None:
                        stop_event.set()
                        if halt_info is None:
                            halt_info = (spec.task.id, effective_halt)

                if not stop_event.is_set():
                    while len(future_to_spec) < worker_count and _submit_next():
                        pass
        except KeyboardInterrupt:
            stop_event.set()
            halt_info = (halt_info[0] if halt_info else "interrupted", "user interruption")

    return halt_info


def _execute_pending_trials(
    pending: Sequence[TrialSpec],
    harness_factory: Callable[[Evaluator], Harness],
    *,
    jobs: int = 1,
    total_trials: int | None = None,
    repeat: int = 1,
    verbose: bool = True,
    initial_results: Mapping[int, TaskReport] | None = None,
    on_progress: Callable[[list[TaskReport]], None] | None = None,
    trial_executor: Callable[[Callable[[Evaluator], Harness], Task, Evaluator], RunResult]
    | None = None,
    task_report_enricher: Callable[[TrialSpec, TaskReport], TaskReport] | None = None,
) -> dict[int, TaskReport]:
    """Executes pending trials sequentially or via a thread pool, returning slot-indexed results."""
    jobs = _validate_positive_int(jobs, "jobs")
    repeat = _validate_positive_int(repeat, "repeat")
    results: dict[int, TaskReport] = dict(initial_results or {})
    if not pending:
        return results

    effective_total = total_trials if total_trials is not None else len(results) + len(pending)
    state_lock = threading.Lock()
    if jobs == 1 or len(pending) <= 1:
        halt_info = _run_sequential_trials(
            pending,
            harness_factory,
            total_trials=effective_total,
            repeat=repeat,
            verbose=verbose,
            results=results,
            state_lock=state_lock,
            on_progress=on_progress,
            trial_executor=trial_executor,
            task_report_enricher=task_report_enricher,
        )
    else:
        halt_info = _run_parallel_trials(
            pending,
            harness_factory,
            jobs=jobs,
            total_trials=effective_total,
            repeat=repeat,
            verbose=verbose,
            results=results,
            state_lock=state_lock,
            on_progress=on_progress,
            trial_executor=trial_executor,
            task_report_enricher=task_report_enricher,
        )

    if halt_info is not None and verbose:
        _print_halt_notice(halt_info, len(results))
    return results


def _normalize_effective_config(
    config: dict[str, Any] | None,
    *,
    jobs: int,
    repeat: int,
) -> dict[str, Any]:
    effective_config: dict[str, Any] = dict(config or {})
    if jobs > 1 and "jobs" not in effective_config:
        effective_config["jobs"] = jobs
    if repeat > 1 and "repeat" not in effective_config:
        effective_config["repeat"] = repeat
    return effective_config


def _print_launch_banner(
    suite_name: str,
    unique_count: int,
    total_trials: int,
    *,
    jobs: int,
    repeat: int,
) -> None:
    mode_parts = []
    if repeat > 1:
        mode_parts.append(f"repeat={repeat}")
    if jobs > 1:
        mode_parts.append(f"jobs={jobs}")
    suffix = f" ({', '.join(mode_parts)})" if mode_parts else ""
    print(
        f"\n🏁 Launching {suite_name} Benchmark ({unique_count} tasks, {total_trials} trials{suffix})..."
    )


def _print_final_summary(
    report: BenchmarkReport,
    report_file: Path | None,
    tracker: ExperimentTracker | None,
) -> None:
    report.print_scorecard()
    if report_file is not None:
        print(f"📄 Benchmark report saved to: {report_file} (and {report_file.with_suffix('.md')})")
    if tracker is not None:
        runs_csv = getattr(tracker, "runs_csv_path", None)
        if runs_csv is not None:
            print(f"📈 Experiment log updated: {runs_csv}")


def run_benchmark_suite(
    harness_factory: Callable[[Evaluator], Harness],
    tasks: Sequence[tuple[Task, Evaluator]],
    suite_name: str = "Mini-SWE",
    output_dir: Path | str | None = None,
    verbose: bool = True,
    resume: bool = False,
    config: dict[str, Any] | None = None,
    tracker: ExperimentTracker | None = None,
    jobs: int = DEFAULT_BENCHMARK_JOBS,
    repeat: int = DEFAULT_BENCHMARK_REPEAT,
    trial_executor: Callable[[Callable[[Evaluator], Harness], Task, Evaluator], RunResult]
    | None = None,
    task_report_enricher: Callable[[TrialSpec, TaskReport], TaskReport] | None = None,
) -> BenchmarkReport:
    """Executes `(Task, Evaluator)` pairs across optional concurrency (`jobs`) and repeats (`repeat`)."""
    jobs = _validate_positive_int(jobs, "jobs")
    repeat = _validate_positive_int(repeat, "repeat")
    start_time = time.time()
    effective_config = _normalize_effective_config(config, jobs=jobs, repeat=repeat)

    out_dir_path = Path(output_dir) if output_dir else None
    run_id, _ = derive_run_id(
        suite_name,
        output_dir=out_dir_path,
        timestamp_utc=str(effective_config["timestamp_utc"])
        if effective_config.get("timestamp_utc")
        else None,
    )

    trial_specs = _expand_trials(tasks, repeat=repeat)
    total_trials = len(trial_specs)
    unique_count = len(tasks)

    retained_map: dict[tuple[str, int], TaskReport] = {}
    if resume and out_dir_path is not None:
        report_file = _report_file_path(out_dir_path, suite_name)
        retained_map, effective_config = _load_retained_trials(
            report_file, suite_name, repeat, effective_config, verbose=verbose
        )

    if verbose:
        _print_launch_banner(suite_name, unique_count, total_trials, jobs=jobs, repeat=repeat)

    retained_results, pending_specs = _partition_trials(
        trial_specs, retained_map, repeat=repeat, total_trials=total_trials, verbose=verbose
    )

    def _persist_snapshot(ordered: list[TaskReport]) -> None:
        _persist_benchmark_progress(
            suite_name=suite_name,
            total_tasks=total_trials,
            task_reports=ordered,
            duration_s=time.time() - start_time,
            config=effective_config,
            output_dir=out_dir_path,
            tracker=tracker,
            run_id=run_id,
            repeat=repeat,
            unique_tasks=unique_count,
        )

    results_by_slot = _execute_pending_trials(
        pending_specs,
        harness_factory,
        jobs=jobs,
        total_trials=total_trials,
        repeat=repeat,
        verbose=verbose,
        initial_results=retained_results,
        on_progress=_persist_snapshot
        if (out_dir_path is not None or tracker is not None)
        else None,
        trial_executor=trial_executor,
        task_report_enricher=task_report_enricher,
    )

    task_reports = [results_by_slot[idx] for idx in sorted(results_by_slot)]
    report, report_file = _persist_benchmark_progress(
        suite_name=suite_name,
        total_tasks=total_trials,
        task_reports=task_reports,
        duration_s=time.time() - start_time,
        config=effective_config,
        output_dir=out_dir_path,
        tracker=tracker,
        run_id=run_id,
        repeat=repeat,
        unique_tasks=unique_count,
    )
    if verbose:
        _print_final_summary(report, report_file, tracker)
    return report
