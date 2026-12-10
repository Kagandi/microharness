from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Sequence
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
            if self.config.get("escalate_model") or self.config.get("escalate_reasoning_effort"):
                esc_target = self.config.get("escalate_model") or self.config.get("model") or "same"
                esc_eff = self.config.get("escalate_reasoning_effort")
                esc_suffix = f" ({str(esc_eff).upper()})" if esc_eff else ""
                cfg_parts.append(f"Escalate: {esc_target}{esc_suffix}")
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


def _save_report_json(report: BenchmarkReport, output_dir: Path | str, suite_name: str) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slug = suite_name.lower().replace("-", "_")
    report_file = out_path / f"{slug}_report.json"
    _atomic_write_text(report_file, json.dumps(report.to_dict(), indent=2))
    md_file = out_path / f"{slug}_report.md"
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
        escalated=bool(getattr(run_result, "escalated", False)),
        escalation_reason=getattr(run_result, "escalation_reason", None),
        escalated_from=getattr(run_result, "escalated_from", None),
        escalated_to=getattr(run_result, "escalated_to", None),
    )


def _execute_trial(
    harness_factory: Callable[[Evaluator], Harness],
    task: Task,
    evaluator: Evaluator,
) -> tuple[RunResult, str | None]:
    """Runs a single benchmark trial with an isolated Task copy, capturing interrupts and errors."""
    isolated_task = replace(task, initial_files=dict(task.initial_files))
    try:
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
) -> BenchmarkReport:
    """Executes `(Task, Evaluator)` pairs across optional concurrency (`jobs`) and repeats (`repeat`)."""
    jobs = _validate_positive_int(jobs, "jobs")
    repeat = _validate_positive_int(repeat, "repeat")

    start_time = time.time()
    effective_config: dict[str, Any] = dict(config or {})
    if jobs > 1 and "jobs" not in effective_config:
        effective_config["jobs"] = jobs
    if repeat > 1 and "repeat" not in effective_config:
        effective_config["repeat"] = repeat

    out_dir_path = Path(output_dir) if output_dir else None
    run_id, _ = derive_run_id(
        suite_name,
        output_dir=out_dir_path,
        timestamp_utc=str(effective_config["timestamp_utc"])
        if effective_config.get("timestamp_utc")
        else None,
    )

    trial_specs: list[tuple[int, Task, Evaluator, int]] = []
    for task, evaluator in tasks:
        for attempt in range(1, repeat + 1):
            trial_specs.append((len(trial_specs), task, evaluator, attempt))
    total_trials = len(trial_specs)
    unique_count = len(tasks)

    retained_tasks_map: dict[tuple[str, int], TaskReport] = {}
    if resume and output_dir:
        report_file = Path(output_dir) / f"{suite_name.lower().replace('-', '_')}_report.json"
        if report_file.is_file():
            try:
                prev_data = json.loads(report_file.read_text(encoding="utf-8"))
                prev_cfg = prev_data.get("config", {})
                if isinstance(prev_cfg, dict):
                    effective_config = {**prev_cfg, **effective_config}

                for t_dict in prev_data.get("tasks", []):
                    if not isinstance(t_dict, dict):
                        continue
                    task_id = str(t_dict.get("task_id", "")).strip()
                    if not task_id:
                        continue

                    attempt = int(t_dict.get("attempt", 1) or 1)
                    finish_reason = str(t_dict.get("finish_reason", "completed"))
                    is_passed = bool(t_dict.get("passed", False))
                    total_steps = int(t_dict.get("total_steps", 0))

                    # Rerun tasks that failed due to infrastructure/API errors or rate limits,
                    # or aborted before executing any steps.
                    # Retain tasks that passed, OR completed normal evaluation without an error
                    # (do not re-run legitimate attempts just because the agent did not pass).
                    is_error = finish_reason in (
                        "error",
                        "environment_error",
                        "rate_limited",
                    ) or (not is_passed and total_steps == 0)
                    if is_passed or not is_error:
                        retained_tasks_map[(task_id, attempt)] = TaskReport(
                            task_id=task_id,
                            passed=is_passed,
                            score=float(t_dict.get("score", 1.0 if is_passed else 0.0)),
                            total_steps=total_steps,
                            duration_s=float(t_dict.get("duration_s", 0.0)),
                            finish_reason=finish_reason,
                            trace_path=str(t_dict.get("trace_path", "")),
                            workspace_path=str(t_dict.get("workspace_path", "")),
                            patch_path=t_dict.get("patch_path"),
                            feedback=str(t_dict.get("feedback", "")),
                            prompt_tokens=int(t_dict.get("prompt_tokens", 0)),
                            completion_tokens=int(t_dict.get("completion_tokens", 0)),
                            cached_tokens=int(t_dict.get("cached_tokens", 0)),
                            cache_hit_rate_pct=float(t_dict.get("cache_hit_rate_pct", 0.0)),
                            rate_limit_wait_s=float(t_dict.get("rate_limit_wait_s", 0.0)),
                            total_cost_usd=extract_reported_cost(t_dict),
                            attempt=attempt,
                            subagent_steps=int(t_dict.get("subagent_steps", 0) or 0),
                            subagent_prompt_tokens=int(
                                t_dict.get("subagent_prompt_tokens", 0) or 0
                            ),
                            subagent_completion_tokens=int(
                                t_dict.get("subagent_completion_tokens", 0) or 0
                            ),
                            subagent_cached_tokens=int(
                                t_dict.get("subagent_cached_tokens", 0) or 0
                            ),
                            parent_cost_usd=coerce_reported_cost(t_dict.get("parent_cost_usd")),
                            subagent_cost_usd=coerce_reported_cost(t_dict.get("subagent_cost_usd")),
                            escalated=bool(t_dict.get("escalated", False)),
                            escalation_reason=t_dict.get("escalation_reason"),
                            escalated_from=t_dict.get("escalated_from"),
                            escalated_to=t_dict.get("escalated_to"),
                        )
                if verbose and retained_tasks_map:
                    print(
                        f"🔄 Resuming {suite_name}: {len(retained_tasks_map)} trial(s) already completed in previous run (retaining results)."
                    )
                    max_retained_attempt = max((att for _, att in retained_tasks_map), default=1)
                    if max_retained_attempt > repeat:
                        print(
                            f"⚠️ Warning: Previous report includes attempt(s) up to {max_retained_attempt}, "
                            f"but repeat={repeat}; pass --repeat {max_retained_attempt} to resume all attempts."
                        )
            except Exception as exc:
                if verbose:
                    print(
                        f"⚠️ Could not load previous report for resume ({exc}). Running all tasks."
                    )

    if verbose:
        mode_parts = []
        if repeat > 1:
            mode_parts.append(f"repeat={repeat}")
        if jobs > 1:
            mode_parts.append(f"jobs={jobs}")
        suffix = f" ({', '.join(mode_parts)})" if mode_parts else ""
        print(
            f"\n🏁 Launching {suite_name} Benchmark ({unique_count} tasks, {total_trials} trials{suffix})..."
        )

    results_by_slot: dict[int, TaskReport] = {}
    pending_specs: list[tuple[int, Task, Evaluator, int]] = []
    for slot, task, evaluator, attempt in trial_specs:
        retained = retained_tasks_map.get((task.id, attempt))
        if retained is not None:
            if verbose:
                status_str = (
                    "PASSED" if retained.passed else f"COMPLETED ({retained.finish_reason})"
                )
                att_str = f" [attempt {attempt}/{repeat}]" if repeat > 1 else ""
                print(
                    f"\n[{slot + 1}/{total_trials}] ⏭️ Task '{task.id}'{att_str} already {status_str} "
                    f"in previous run (score={retained.score:.2f}). Skipping."
                )
            results_by_slot[slot] = retained
        else:
            pending_specs.append((slot, task, evaluator, attempt))

    def _ordered_reports() -> list[TaskReport]:
        return [results_by_slot[idx] for idx in sorted(results_by_slot)]

    halt_info: tuple[str, str | None] | None = None

    if jobs == 1 or len(pending_specs) <= 1:
        for slot, task, evaluator, attempt in pending_specs:
            att_str = f" [attempt {attempt}/{repeat}]" if repeat > 1 else ""
            if verbose:
                print(f"\n[{slot + 1}/{total_trials}] Running Task: {task.id}{att_str}")

            run_result, halt_reason = _execute_trial(harness_factory, task, evaluator)
            results_by_slot[slot] = _task_report_from_run_result(
                task.id, run_result, attempt=attempt
            )

            if out_dir_path is not None or tracker is not None:
                _persist_benchmark_progress(
                    suite_name=suite_name,
                    total_tasks=total_trials,
                    task_reports=_ordered_reports(),
                    duration_s=time.time() - start_time,
                    config=effective_config,
                    output_dir=out_dir_path,
                    tracker=tracker,
                    run_id=run_id,
                    repeat=repeat,
                    unique_tasks=unique_count,
                )

            if run_result.finish_reason == "rate_limited" or halt_reason is not None:
                halt_info = (
                    task.id,
                    "rate_limited" if run_result.finish_reason == "rate_limited" else halt_reason,
                )
                break
    else:
        state_lock = threading.Lock()
        io_lock = threading.Lock()
        stop_event = threading.Event()
        worker_count = min(jobs, len(pending_specs))

        def _worker(
            spec: tuple[int, Task, Evaluator, int],
        ) -> tuple[int, Task, int, RunResult, str | None]:
            slot, task, evaluator, attempt = spec
            if stop_event.is_set():
                raise _BenchmarkHalted()
            if verbose:
                att_str = f" [attempt {attempt}/{repeat}]" if repeat > 1 else ""
                with io_lock:
                    print(f"[{slot + 1}/{total_trials}] ▶️ Started: {task.id}{att_str}")
            run_result, halt_reason = _execute_trial(harness_factory, task, evaluator)
            return slot, task, attempt, run_result, halt_reason

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_to_spec: dict[Future[Any], tuple[int, Task, Evaluator, int]] = {}
            spec_iter = iter(pending_specs)

            def _submit_next() -> bool:
                if stop_event.is_set():
                    return False
                try:
                    next_spec = next(spec_iter)
                except StopIteration:
                    return False
                fut = pool.submit(_worker, next_spec)
                future_to_spec[fut] = next_spec
                return True

            for _ in range(worker_count):
                if not _submit_next():
                    break

            try:
                while future_to_spec:
                    done, _ = wait(list(future_to_spec), return_when=FIRST_COMPLETED)
                    for fut in done:
                        slot, task, _, attempt = future_to_spec.pop(fut)
                        try:
                            _, _, _, run_result, halt_reason = fut.result()
                        except _BenchmarkHalted:
                            continue

                        report_item = _task_report_from_run_result(
                            task.id, run_result, attempt=attempt
                        )
                        with state_lock:
                            results_by_slot[slot] = report_item
                            ordered = _ordered_reports()
                            if out_dir_path is not None or tracker is not None:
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

                        if verbose:
                            att_str = f" [attempt {attempt}/{repeat}]" if repeat > 1 else ""
                            badge = "✅ PASS" if report_item.passed else "❌ FAIL"
                            cost_s = (
                                f" | ${report_item.total_cost_usd:.4f}"
                                if report_item.total_cost_usd is not None
                                else ""
                            )
                            with io_lock:
                                print(
                                    f"[{slot + 1}/{total_trials}] {badge} {task.id}{att_str} "
                                    f"(score={report_item.score:.2f}, steps={report_item.total_steps}, "
                                    f"{report_item.duration_s:.1f}s{cost_s})"
                                )

                        if run_result.finish_reason == "rate_limited" or halt_reason is not None:
                            stop_event.set()
                            if halt_info is None:
                                halt_info = (
                                    task.id,
                                    "rate_limited"
                                    if run_result.finish_reason == "rate_limited"
                                    else halt_reason,
                                )

                    if not stop_event.is_set():
                        while len(future_to_spec) < worker_count:
                            if not _submit_next():
                                break
            except KeyboardInterrupt:
                stop_event.set()
                halt_info = (halt_info[0] if halt_info else "interrupted", "user interruption")

    if halt_info is not None:
        halted_task_id, raw_reason = halt_info
        if verbose:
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
                f"Saved {len(results_by_slot)} trial result(s) to report.\n"
                f"Tip: Run with --resume {tip_msg}."
            )

    task_reports = _ordered_reports()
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
        report.print_scorecard()

    if verbose and report_file is not None:
        print(f"📄 Benchmark report saved to: {report_file} (and {report_file.with_suffix('.md')})")
    if verbose and tracker is not None:
        runs_csv = getattr(tracker, "runs_csv_path", None)
        if runs_csv is not None:
            print(f"📈 Experiment log updated: {runs_csv}")

    return report
