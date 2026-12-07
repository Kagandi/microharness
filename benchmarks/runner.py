from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.experiments import ExperimentTracker, derive_run_id
from core.evaluator import Evaluator
from core.harness import Harness
from core.types import EvalResult, RunResult, Task
from core.usage import coerce_reported_cost, extract_reported_cost, sum_reported_costs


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        """Formats the benchmark results into a clean markdown document."""
        lines = [
            f"# {self.suite_name} Benchmark Report\n",
            "## Summary\n",
            f"- **Pass Rate:** {self.passed_tasks}/{self.total_tasks} ({self.pass_rate:.1f}%)",
            f"- **Mean Score:** {self.mean_score:.2f}",
            f"- **Total Duration:** {self.total_duration_s:.1f}s ({self.total_duration_s / 60:.1f} min)",
        ]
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
        if self.config:
            lines.append("\n## Configuration\n")
            for k, v in sorted(self.config.items()):
                lines.append(f"- **{k}:** `{v}`")

        show_cost = any(t.total_cost_usd is not None for t in self.tasks)
        cost_hdr = " Cost |" if show_cost else ""
        cost_align = " :---: |" if show_cost else ""
        lines.extend(
            [
                "\n## Task Scorecard\n",
                f"| Task ID | Status | Score | Steps | Duration | RL Wait | Tokens (In / Out) | Cache Hit |{cost_hdr} Trace |",
                f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |{cost_align} :---: |",
            ]
        )
        for t in self.tasks:
            status_str = "PASSED ✅" if t.passed else "FAILED ❌"
            trace_short = Path(t.trace_path).name if t.trace_path else "-"
            tokens_str = f"{t.prompt_tokens:,} / {t.completion_tokens:,}"
            hit_str = f"{t.cache_hit_rate_pct:.1f}%" if t.prompt_tokens > 0 else "-"
            rl_str = f"{t.rate_limit_wait_s:.1f}s" if t.rate_limit_wait_s > 0 else "-"
            cost_cell = (
                f" {f'${t.total_cost_usd:.4f}' if t.total_cost_usd is not None else '-'} |"
                if show_cost
                else ""
            )
            lines.append(
                f"| `{t.task_id}` | {status_str} | {t.score:.2f} | {t.total_steps} | {t.duration_s:.1f}s | {rl_str} | {tokens_str} | {hit_str} |{cost_cell} `{trace_short}` |"
            )
        lines.append("")
        return "\n".join(lines)

    def print_scorecard(self) -> None:
        show_cost = (
            any(t.total_cost_usd is not None for t in self.tasks) or self.total_cost_usd is not None
        )
        width = 128 if show_cost else 118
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
            if cfg_parts:
                print(("Config: " + " | ".join(cfg_parts)).center(width))
                print("-" * width)
        cost_hdr = f"{'Cost':<10} " if show_cost else ""
        header = (
            f"{'Task ID':<28} {'Status':<10} {'Score':<6} {'Steps':<6} {'Duration':<9} "
            f"{'RL Wait':<9} {'Tokens (In / Out)':<20} {'Cache Hit':<10} {cost_hdr}{'Trace'}"
        )
        print(header)
        print("-" * width)
        for t in self.tasks:
            status_str = "PASSED ✅" if t.passed else "FAILED ❌"
            trace_short = Path(t.trace_path).name if t.trace_path else "-"
            tokens_str = f"{t.prompt_tokens:,} / {t.completion_tokens:,}"
            hit_str = f"{t.cache_hit_rate_pct:.1f}%" if t.prompt_tokens > 0 else "-"
            rl_wait_str = f"{t.rate_limit_wait_s:.1f}s" if t.rate_limit_wait_s > 0 else "-"
            cost_col = (
                f"{f'${t.total_cost_usd:.4f}' if t.total_cost_usd is not None else '-':<10} "
                if show_cost
                else ""
            )
            line = (
                f"{t.task_id:<28} {status_str:<10} {t.score:<6.2f} {t.total_steps:<6} {t.duration_s:<8.1f}s "
                f"{rl_wait_str:<9} {tokens_str:<20} {hit_str:<10} {cost_col}{trace_short}"
            )
            print(line)
        print("-" * width)
        summary = (
            f"Result: {self.passed_tasks}/{self.total_tasks} passed ({self.pass_rate:.1f}%) "
            f"| Mean Score: {self.mean_score:.2f} | Total Time: {self.total_duration_s:.1f}s"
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


def _build_report(
    suite_name: str,
    total_tasks: int,
    task_reports: list[TaskReport],
    duration_s: float,
    config: dict[str, Any] | None = None,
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
    )


def _save_report_json(report: BenchmarkReport, output_dir: Path | str, suite_name: str) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    slug = suite_name.lower().replace("-", "_")
    report_file = out_path / f"{slug}_report.json"
    report_file.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_file = out_path / f"{slug}_report.md"
    md_file.write_text(report.to_markdown(), encoding="utf-8")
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
) -> tuple[BenchmarkReport, Path | None]:
    """Builds a report snapshot and persists JSON/MD/experiment-tracker outputs."""
    report = _build_report(
        suite_name=suite_name,
        total_tasks=total_tasks,
        task_reports=task_reports,
        duration_s=duration_s,
        config=config,
    )
    report_file = _save_report_json(report, output_dir, suite_name) if output_dir else None
    if tracker is not None:
        tracker.record_run(report, output_dir=output_dir, run_id=run_id)
    return report, report_file


def run_benchmark_suite(
    harness_factory: Callable[[Evaluator], Harness],
    tasks: Sequence[tuple[Task, Evaluator]],
    suite_name: str = "Mini-SWE",
    output_dir: Path | str | None = None,
    verbose: bool = True,
    resume: bool = False,
    config: dict[str, Any] | None = None,
    tracker: ExperimentTracker | None = None,
) -> BenchmarkReport:
    """Executes a list of (Task, Evaluator) instances sequentially and aggregates results."""
    start_time = time.time()
    task_reports: list[TaskReport] = []
    effective_config: dict[str, Any] = dict(config or {})
    out_dir_path = Path(output_dir) if output_dir else None
    run_id, _ = derive_run_id(
        suite_name,
        output_dir=out_dir_path,
        timestamp_utc=str(effective_config["timestamp_utc"])
        if effective_config.get("timestamp_utc")
        else None,
    )

    retained_tasks_map: dict[str, TaskReport] = {}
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

                    finish_reason = str(t_dict.get("finish_reason", "completed"))
                    is_passed = bool(t_dict.get("passed", False))
                    total_steps = int(t_dict.get("total_steps", 0))

                    # Rerun tasks that failed due to infrastructure/API errors or rate limits,
                    # or aborted before executing any steps.
                    # Retain tasks that passed, OR completed normal evaluation without an error
                    # (do not re-run legitimate attempts just because the agent did not pass).
                    is_error = finish_reason in ("error", "rate_limited") or (
                        not is_passed and total_steps == 0
                    )
                    if is_passed or not is_error:
                        retained_tasks_map[task_id] = TaskReport(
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
                        )
                if verbose and retained_tasks_map:
                    print(
                        f"🔄 Resuming {suite_name}: {len(retained_tasks_map)} task(s) already completed in previous run (retaining results)."
                    )
            except Exception as exc:
                if verbose:
                    print(
                        f"⚠️ Could not load previous report for resume ({exc}). Running all tasks."
                    )

    if verbose:
        print(f"\n🏁 Launching {suite_name} Benchmark ({len(tasks)} tasks)...")

    for idx, (task, evaluator) in enumerate(tasks, start=1):
        if task.id in retained_tasks_map:
            retained = retained_tasks_map[task.id]
            if verbose:
                status_str = (
                    "PASSED" if retained.passed else f"COMPLETED ({retained.finish_reason})"
                )
                print(
                    f"\n[{idx}/{len(tasks)}] ⏭️ Task '{task.id}' already {status_str} in previous run (score={retained.score:.2f}). Skipping."
                )
            task_reports.append(retained)
            continue

        if verbose:
            print(f"\n[{idx}/{len(tasks)}] Running Task: {task.id}")

        halt_reason: str | None = None
        try:
            harness = harness_factory(evaluator)
            run_result: RunResult = harness.run(task)
        except KeyboardInterrupt:
            run_result = RunResult(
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
            )
            halt_reason = "user interruption"
        except Exception as exc:
            run_result = RunResult(
                task_id=task.id,
                passed=False,
                score=0.0,
                total_steps=0,
                duration_s=0.0,
                finish_reason="error",
                trace_path="",
                workspace_path="",
                eval_result=EvalResult(passed=False, score=0.0, feedback=f"Execution error: {exc}"),
            )
            halt_reason = f"error: {exc}"

        task_reports.append(
            TaskReport(
                task_id=task.id,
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
            )
        )

        # Incrementally persist benchmark report after each task
        if out_dir_path is not None or tracker is not None:
            _persist_benchmark_progress(
                suite_name=suite_name,
                total_tasks=len(tasks),
                task_reports=task_reports,
                duration_s=time.time() - start_time,
                config=effective_config,
                output_dir=out_dir_path,
                tracker=tracker,
                run_id=run_id,
            )

        if run_result.finish_reason == "rate_limited" or halt_reason is not None:
            # Preserve any remaining retained tasks from previous run so they are not lost
            seen_ids = {t.task_id for t in task_reports}
            for rem_task, _ in tasks[idx:]:
                if rem_task.id in retained_tasks_map and rem_task.id not in seen_ids:
                    task_reports.append(retained_tasks_map[rem_task.id])
            if out_dir_path is not None or tracker is not None:
                _persist_benchmark_progress(
                    suite_name=suite_name,
                    total_tasks=len(tasks),
                    task_reports=task_reports,
                    duration_s=time.time() - start_time,
                    config=effective_config,
                    output_dir=out_dir_path,
                    tracker=tracker,
                    run_id=run_id,
                )

            if verbose:
                if run_result.finish_reason == "rate_limited":
                    reason_msg = "rate limits"
                    tip_msg = "once your rate limits reset"
                elif halt_reason == "user interruption":
                    reason_msg = "user interruption"
                    tip_msg = "to continue"
                else:
                    reason_msg = halt_reason or "error"
                    tip_msg = "to retry or continue"
                print(
                    f"\n🛑 Benchmark halted due to {reason_msg} on task '{task.id}'.\n"
                    f"Saved {len(task_reports)} task result(s) to report.\n"
                    f"Tip: Run with --resume {tip_msg}."
                )
            break

    report, report_file = _persist_benchmark_progress(
        suite_name=suite_name,
        total_tasks=len(tasks),
        task_reports=task_reports,
        duration_s=time.time() - start_time,
        config=effective_config,
        output_dir=out_dir_path,
        tracker=tracker,
        run_id=run_id,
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
