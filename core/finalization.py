"""Run finalization helpers: evaluation, patch/trace persistence, telemetry rollup, and text truncation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.types import EvalResult, RunResult, StepTrace, Task
from core.usage import RunAttribution, TokenUsage, summarize_run_cost

if TYPE_CHECKING:
    from core.environment import Environment
    from core.evaluator import Evaluator
    from core.tracer import Tracer


def truncate_text(
    text: str,
    max_chars: int,
    *,
    preserve_tail: bool = False,
) -> str:
    """Truncates ``text`` deterministically so ``len(result) <= max_chars`` (for ``max_chars >= 0``)."""
    cleaned = text.strip()
    if max_chars <= 0 or not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    if preserve_tail:
        marker = "\n... [truncated] ...\n"
        if max_chars <= len(marker) + 16:
            return cleaned[-max_chars:]
        budget = max_chars - len(marker)
        head_chars = budget // 3
        tail_chars = budget - head_chars
        return f"{cleaned[:head_chars]}{marker}{cleaned[-tail_chars:]}"

    marker = "\n... [truncated]"
    if max_chars <= len(marker):
        return cleaned[:max_chars]
    keep = max_chars - len(marker)
    return f"{cleaned[:keep]}{marker}"


_FAILURE_HEADER_PREFIXES: tuple[str, ...] = (
    "[verifier] ✗",
    "FAILED ",
    "ERROR ",
    "--- FAIL:",
    "FAIL\t",
    "FAIL:",
    "ERROR:",
    "✗ ",
)


def truncate_preserving_matching_lines(
    text: str,
    max_chars: int,
    *,
    prefixes: Sequence[str],
    heading: str,
) -> str:
    """Truncates ``text`` to ``<= max_chars`` while keeping unique matching header lines up top."""
    cleaned = text.strip()
    if max_chars <= 0 or not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    matching = [
        line.strip()
        for line in cleaned.splitlines()
        if any(line.strip().startswith(prefix) for prefix in prefixes)
    ]
    if not matching or max_chars < 64:
        return truncate_text(cleaned, max_chars, preserve_tail=True)

    deduped = list(dict.fromkeys(matching))
    header_budget = max_chars // 2
    more_reserve = 32
    kept_headers: list[str] = [heading]
    used = len(heading)
    omitted = 0
    for idx, item in enumerate(deduped):
        item_budget = max(16, header_budget - len(heading) - more_reserve - 1)
        clipped_item = truncate_text(item, item_budget, preserve_tail=False)
        reserve = more_reserve if idx < len(deduped) - 1 else 0
        candidate_len = used + 1 + len(clipped_item)
        if candidate_len + reserve > header_budget and idx > 0:
            omitted = len(deduped) - idx
            break
        kept_headers.append(clipped_item)
        used = candidate_len

    if omitted:
        kept_headers.append(f"... (+{omitted} more)")

    header_block = "\n".join(kept_headers)
    if len(header_block) >= max_chars:
        return truncate_text(cleaned, max_chars, preserve_tail=True)

    tail_budget = max_chars - len(header_block) - 2
    if tail_budget < 24:
        return header_block[:max_chars]
    tail_block = truncate_text(cleaned, tail_budget, preserve_tail=True)
    return f"{header_block}\n\n{tail_block}" if tail_block else header_block


@dataclass(frozen=True)
class RunMetrics:
    """Captured run outcome, telemetry, and workspace artifacts."""

    finish_reason: str
    steps: Sequence[StepTrace]
    duration_s: float
    eval_result: EvalResult | None
    patch_diff: str | None
    attribution: RunAttribution
    subagent_steps: int
    rate_limit_wait_s: float
    cache_stats: dict[str, Any]
    start_cost: float | None


def evaluate_run(
    evaluator: Evaluator | None,
    env: Environment,
    steps: Sequence[StepTrace],
    *,
    verbose: bool = True,
) -> EvalResult | None:
    """Grades a finished run when an evaluator is configured."""
    if evaluator is None:
        return None
    if verbose:
        print(f"\n{'=' * 20} Running Evaluation {'=' * 20}")
    result = evaluator.evaluate(env, list(steps))
    if verbose:
        emoji = "✅" if result.passed else "❌"
        print(f"{emoji} Evaluation Passed: {result.passed} (Score: {result.score})")
        print(f"Feedback: {result.feedback.strip()}")
    return result


def write_run_patch(
    patch_diff: str | None,
    run_dir: Path,
    *,
    verbose: bool = True,
) -> str | None:
    """Persists the workspace diff next to the trace, returning its path."""
    if not patch_diff:
        return None
    patch_file = run_dir / "patch.diff"
    patch_file.write_text(patch_diff, encoding="utf-8")
    if verbose:
        print(f"📦 Git patch saved to: {patch_file}")
    return str(patch_file)


def write_run_verifier_log(
    eval_result: EvalResult | None,
    run_dir: Path,
    *,
    verbose: bool = True,
) -> str | None:
    """Persists raw evaluator output under ``<run_dir>/logs/verifier.log`` when provided."""
    if eval_result is None or not eval_result.raw_output:
        return None
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    verifier_log = logs_dir / "verifier.log"
    verifier_log.write_text(eval_result.raw_output, encoding="utf-8")
    if verbose:
        print(f"📝 Verifier log saved to: {verifier_log}")
    return str(verifier_log)


def snapshot_subagent_usage(
    subagent_tool: Any,
) -> tuple[int, TokenUsage | None, float | None]:
    """Reads cumulative step, token, and cost telemetry from an active SubagentTool."""
    if subagent_tool is None or not hasattr(subagent_tool, "total_usage"):
        return 0, None, None
    steps = int(getattr(subagent_tool, "total_steps", 0) or 0)
    usage = getattr(subagent_tool, "total_usage", None)
    cost = (
        float(getattr(subagent_tool, "total_cost_usd", 0.0) or 0.0)
        if getattr(subagent_tool, "has_reported_cost", False)
        else None
    )
    return steps, usage, cost


def make_run_cost_getter(
    steps_getter: Callable[[], Sequence[StepTrace]],
    cache_stats_getter: Callable[[], dict[str, Any]],
    subagent_tool: Any,
    step_offset: int,
    start_cost: float | None,
) -> Callable[[], float | None]:
    """Builds a live run-scoped USD spend callback combining parent and subagent costs."""

    def _cost() -> float | None:
        _, _, sub_cost = snapshot_subagent_usage(subagent_tool)
        return summarize_run_cost(
            (step.usage for step in steps_getter()[step_offset:]),
            cache_stats_getter(),
            start_cost_usd=start_cost,
            subagent_cost_usd=sub_cost,
        )

    return _cost


def bind_subagent_budget(
    subagent_tool: Any,
    run_cost_fn: Callable[[], float | None],
    budget_usd: float | None,
) -> None:
    """Binds a remaining USD cost callback onto ``subagent_tool`` (or clears it)."""
    if subagent_tool is None or not hasattr(subagent_tool, "remaining_cost_getter"):
        return
    if budget_usd is None:
        subagent_tool.remaining_cost_getter = None
        return

    def _remaining_subagent_cost() -> float | None:
        spent = run_cost_fn()
        if spent is None:
            return budget_usd
        return max(0.0, budget_usd - spent)

    subagent_tool.remaining_cost_getter = _remaining_subagent_cost


def build_run_telemetry(
    *,
    cache_stats: Mapping[str, Any],
    attribution: RunAttribution,
    total_steps: int,
    subagent_steps: int,
    compactions: int,
    start_cost: float | None,
) -> dict[str, Any]:
    """Builds the ``trace.json`` telemetry payload preserving parent/subagent breakdowns."""
    telemetry: dict[str, Any] = dict(cache_stats)
    telemetry["total_prompt_tokens"] = attribution.total_usage.prompt_tokens
    telemetry["total_completion_tokens"] = attribution.total_usage.completion_tokens
    telemetry["total_cached_tokens"] = attribution.total_usage.cached_tokens
    telemetry["cache_hit_rate_pct"] = attribution.total_usage.cache_hit_rate_pct
    telemetry["compactions"] = compactions
    if attribution.total_cost_usd is not None:
        telemetry["total_cost_usd"] = attribution.total_cost_usd
    elif start_cost is not None:
        telemetry.pop("total_cost_usd", None)

    parent_meta: dict[str, Any] = {
        "steps": total_steps,
        **attribution.parent_usage.as_dict(),
    }
    if attribution.parent_cost_usd is not None:
        parent_meta["total_cost_usd"] = attribution.parent_cost_usd
    subagent_meta: dict[str, Any] = {
        "steps": subagent_steps,
        **attribution.subagent_usage.as_dict(),
    }
    if attribution.subagent_cost_usd is not None:
        subagent_meta["total_cost_usd"] = attribution.subagent_cost_usd
    telemetry["parent"] = parent_meta
    telemetry["subagents"] = subagent_meta

    return telemetry


def finalize_run_result(
    *,
    task: Task,
    env: Environment,
    tracer: Tracer,
    run_dir: Path,
    duration_s: float,
    finish_reason: str,
    eval_result: EvalResult | None,
    patch_diff: str | None,
    attribution: RunAttribution,
    cache_stats: Mapping[str, Any],
    start_cost: float | None,
    subagent_steps: int,
    rate_limit_wait_s: float,
    effective_max_cost: float | None = None,
    verbose: bool = True,
    snapshot_workspace: bool = False,
    total_steps_override: int | None = None,
) -> RunResult:
    """Writes patch/trace artifacts and constructs the final ``RunResult``."""
    total_steps = len(tracer.steps)
    reported_steps = total_steps if total_steps_override is None else total_steps_override
    patch_path = write_run_patch(patch_diff, run_dir, verbose=verbose)
    write_run_verifier_log(eval_result, run_dir, verbose=verbose)
    if snapshot_workspace:
        # Durable checkpoint of the workspace exactly as the run left it
        # (including gitignored files patch.diff cannot represent), so a
        # later standalone review can resume from this finished state.
        try:
            from core.review_runner import write_workspace_snapshot

            write_workspace_snapshot(env.workspace_dir, run_dir)
        except Exception as exc:  # snapshot is best-effort; never fail the run
            tracer.log(f"\n⚠️ Workspace snapshot failed ({exc}); patch.diff remains the checkpoint.")

    if effective_max_cost is not None and attribution.total_cost_usd is None:
        tracer.log(
            f"\n⚠️ max_cost_usd=${effective_max_cost:.4f} was configured, "
            "but no provider cost telemetry was reported; spend limit was not triggered."
        )

    trace_telemetry = build_run_telemetry(
        cache_stats=cache_stats,
        attribution=attribution,
        total_steps=total_steps,
        subagent_steps=subagent_steps,
        compactions=sum(1 for step in tracer.steps if step.compaction_applied),
        start_cost=start_cost,
    )
    json_trace_path, _ = tracer.finalize(
        finish_reason=finish_reason,
        eval_result=eval_result,
        patch_diff=patch_diff,
        telemetry=trace_telemetry,
    )

    passed = eval_result.passed if eval_result else (finish_reason == "completed")
    score = eval_result.score if eval_result else (1.0 if passed else 0.0)

    return RunResult(
        task_id=task.id,
        passed=passed,
        score=score,
        total_steps=reported_steps,
        duration_s=duration_s,
        finish_reason=finish_reason,
        trace_path=str(json_trace_path),
        workspace_path=str(env.workspace_dir),
        eval_result=eval_result,
        patch_path=patch_path,
        prompt_tokens=attribution.total_usage.prompt_tokens,
        completion_tokens=attribution.total_usage.completion_tokens,
        cached_tokens=attribution.total_usage.cached_tokens,
        cache_hit_rate_pct=attribution.total_usage.cache_hit_rate_pct,
        rate_limit_wait_s=rate_limit_wait_s,
        total_cost_usd=attribution.total_cost_usd,
        subagent_steps=subagent_steps,
        subagent_prompt_tokens=attribution.subagent_usage.prompt_tokens,
        subagent_completion_tokens=attribution.subagent_usage.completion_tokens,
        subagent_cached_tokens=attribution.subagent_usage.cached_tokens,
        parent_cost_usd=attribution.parent_cost_usd,
        subagent_cost_usd=attribution.subagent_cost_usd,
    )
