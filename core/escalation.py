"""Task-boundary escalation helpers: trigger matching, compact handoffs, and telemetry rollup."""

from __future__ import annotations

import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.defaults import load_defaults
from core.types import EvalResult, RunResult, StepTrace, Task, render_content_text
from core.usage import RunAttribution, TokenUsage, sum_reported_costs, summarize_run_cost

if TYPE_CHECKING:
    from core.checkpoints import CheckpointManager
    from core.environment import Environment
    from core.evaluator import Evaluator
    from core.memory import Memory
    from core.tracer import Tracer

_DEFAULTS = load_defaults()
DEFAULT_MAX_HANDOFF_DIFF_CHARS: int = int(_DEFAULTS["escalate_max_handoff_diff_chars"])
DEFAULT_MAX_HANDOFF_OUTPUT_CHARS: int = int(_DEFAULTS["escalate_max_handoff_output_chars"])

FINISH_VERIFICATION_HOOK_KEY = "finish_verification_gate"

HARD_STOP_FINISH_REASONS: frozenset[str] = frozenset(
    {
        "cost_limit",
        "environment_error",
        "interrupted",
        "rate_limited",
        "error",
        "timeout",
    }
)


def select_escalation_reason(
    *,
    passed: bool,
    finish_reason: str,
    escalate_on: Sequence[str],
    has_target: bool,
    eval_result: EvalResult | None = None,
    hook_state: Mapping[str, Any] | None = None,
) -> str | None:
    """Returns the matching canonical escalation trigger for a failed Attempt 1, or ``None``."""
    if passed or not has_target or not escalate_on:
        return None

    allowed = set(escalate_on)
    gate_state = (
        hook_state.get(FINISH_VERIFICATION_HOOK_KEY) if isinstance(hook_state, Mapping) else None
    )
    gate_blocked = (
        isinstance(gate_state, Mapping) and int(gate_state.get("blocks_sent", 0) or 0) > 0
    )

    norm_reason = "interrupted" if finish_reason == "user_cancelled" else finish_reason
    candidates: list[str] = []
    if norm_reason == "completed":
        if gate_blocked:
            candidates.append("finish_gate_blocked")
        if eval_result is not None and not eval_result.passed:
            candidates.append("eval_failed")
    else:
        candidates.append(norm_reason)
        if gate_blocked and norm_reason not in HARD_STOP_FINISH_REASONS:
            candidates.append("finish_gate_blocked")

    for candidate in candidates:
        if candidate in allowed:
            return candidate
    return None


def truncate_handoff_text(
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
        return truncate_handoff_text(cleaned, max_chars, preserve_tail=True)

    deduped = list(dict.fromkeys(matching))
    header_budget = max_chars // 2
    more_reserve = 32
    kept_headers: list[str] = [heading]
    used = len(heading)
    omitted = 0
    for idx, item in enumerate(deduped):
        item_budget = max(16, header_budget - len(heading) - more_reserve - 1)
        clipped_item = truncate_handoff_text(item, item_budget, preserve_tail=False)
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
        return truncate_handoff_text(cleaned, max_chars, preserve_tail=True)

    tail_budget = max_chars - len(header_block) - 2
    if tail_budget < 24:
        return header_block[:max_chars]
    tail_block = truncate_handoff_text(cleaned, tail_budget, preserve_tail=True)
    return f"{header_block}\n\n{tail_block}" if tail_block else header_block


def _summarize_unified_diff(patch_diff: str) -> list[str]:
    """Extracts per-file ``path (+adds / -dels)`` entries from a unified git diff."""
    files: list[tuple[str, int, int]] = []
    cur_path: str | None = None
    adds = 0
    dels = 0
    in_hunk = False

    def _flush() -> None:
        if cur_path is not None:
            files.append((cur_path, adds, dels))

    for line in patch_diff.splitlines():
        if line.startswith("diff --git "):
            _flush()
            parts = line.split()
            b_part = parts[3] if len(parts) >= 4 else ""
            a_part = parts[2] if len(parts) >= 3 else ""
            if b_part.startswith("b/") and b_part != "b/dev/null":
                cur_path = b_part[2:]
            elif a_part.startswith("a/") and a_part != "a/dev/null":
                cur_path = a_part[2:]
            else:
                cur_path = parts[-1] if parts else "unknown"
            adds = 0
            dels = 0
            in_hunk = False
        elif cur_path is not None:
            if line.startswith("@@"):
                in_hunk = True
            elif in_hunk and line.startswith("+") and not line.startswith("+++ "):
                adds += 1
            elif in_hunk and line.startswith("-") and not line.startswith("--- "):
                dels += 1
    _flush()
    return [f"- `{path}` (+{added} / -{removed})" for path, added, removed in files]


def _format_handoff_diff(patch_diff: str, max_diff_chars: int) -> tuple[list[str], str]:
    """Formats a bounded unified diff plus a changed-files summary when truncated."""
    cleaned = patch_diff.strip()
    if max_diff_chars <= 0 or not cleaned:
        return [], ""
    if len(cleaned) <= max_diff_chars:
        return [], cleaned

    file_entries = _summarize_unified_diff(cleaned)
    summary_lines: list[str] = []
    diff_budget = max_diff_chars
    if file_entries and max_diff_chars >= 200:
        header = f"Changed files in Attempt 1 diff ({len(file_entries)}):"
        summary_budget = max_diff_chars // 3
        kept: list[str] = [header]
        used = len(header)
        omitted = 0
        for idx, entry in enumerate(file_entries):
            reserve = 26 if idx < len(file_entries) - 1 else 0
            if used + 1 + len(entry) + reserve > summary_budget and idx > 0:
                omitted = len(file_entries) - idx
                break
            kept.append(entry)
            used += 1 + len(entry)
        if omitted:
            kept.append(f"- ... (+{omitted} more files)")
        candidate = "\n".join(kept)
        if len(candidate) + 32 <= max_diff_chars:
            summary_lines = kept
            diff_budget = max_diff_chars - len(candidate) - 1

    return summary_lines, truncate_handoff_text(cleaned, diff_budget, preserve_tail=False)


def extract_attempt_failure_output(
    *,
    finish_reason: str,
    steps: Sequence[StepTrace] = (),
    eval_result: EvalResult | None = None,
    stop_detail: str | None = None,
    max_output_chars: int = DEFAULT_MAX_HANDOFF_OUTPUT_CHARS,
) -> str:
    """Extracts a compact, deterministic error/verification summary from Attempt 1."""
    if max_output_chars <= 0:
        return ""

    parts: list[str] = []
    if isinstance(stop_detail, str) and stop_detail.strip():
        parts.append(f"Stop detail: {stop_detail.strip()}")

    eval_feedback = ""
    if eval_result is not None and not eval_result.passed and eval_result.feedback.strip():
        eval_feedback = eval_result.feedback.strip()
        parts.append(f"Verification / evaluation output:\n{eval_feedback}")

    if not eval_feedback:
        last_tool_err = _find_last_failing_tool_output(steps)
        if last_tool_err and last_tool_err not in (stop_detail or ""):
            parts.append(last_tool_err)

    if not parts and steps:
        last_text = render_content_text(steps[-1].model_response.get("content")).strip()
        if last_text:
            parts.append(f"Final assistant output ({finish_reason}):\n{last_text}")

    if not parts:
        return ""
    return truncate_preserving_matching_lines(
        "\n\n".join(parts),
        max_output_chars,
        prefixes=_FAILURE_HEADER_PREFIXES,
        heading="Failure summary:",
    )


def _find_last_failing_tool_output(steps: Sequence[StepTrace]) -> str:
    """Finds the most recent non-zero exit tool result output across Attempt 1 steps."""
    for step in reversed(steps):
        for res in reversed(step.tool_results or ()):
            if not isinstance(res, Mapping):
                continue
            raw_code = res.get("exit_code", 0)
            try:
                code = int(raw_code)
            except (TypeError, ValueError):
                code = 0
            output = str(res.get("output") or "").strip()
            if code != 0 and output:
                return f"Last failing tool output (exit={code}):\n{output}"
    return ""


def build_escalation_handoff_prompt(
    *,
    original_instruction: str,
    finish_reason: str,
    step_count: int,
    eval_result: EvalResult | None = None,
    steps: Sequence[StepTrace] = (),
    patch_diff: str | None = None,
    clean_workspace: bool = False,
    stop_detail: str | None = None,
    max_output_chars: int = DEFAULT_MAX_HANDOFF_OUTPUT_CHARS,
    max_diff_chars: int = DEFAULT_MAX_HANDOFF_DIFF_CHARS,
) -> str:
    """Builds the compact Attempt 2 handoff prompt from instruction, failure summary, and git diff."""
    ws_note = (
        "Workspace was reset to the clean pre-task state; Attempt 1 changes are shown in the diff below for reference."
        if clean_workspace
        else "Partial workspace edits from Attempt 1 remain in place."
    )
    summary_lines = [
        "## Attempt 1 Outcome",
        f"- Finish reason: `{finish_reason}`",
        f"- Steps executed: {step_count}",
        f"- Workspace state: {ws_note}",
    ]
    failure_summary = extract_attempt_failure_output(
        finish_reason=finish_reason,
        steps=steps,
        eval_result=eval_result,
        stop_detail=stop_detail,
        max_output_chars=max_output_chars,
    )
    if failure_summary:
        summary_lines.append("")
        summary_lines.append(failure_summary)

    diff_lines = ["## Attempt 1 Workspace Git Diff"]
    if max_diff_chars <= 0:
        diff_lines.append("(Omitted: max handoff diff chars is 0.)")
    elif isinstance(patch_diff, str) and patch_diff.strip():
        diff_summary, truncated_diff = _format_handoff_diff(patch_diff, max_diff_chars)
        if diff_summary:
            diff_lines.extend(diff_summary)
        diff_lines.extend(["```diff", truncated_diff, "```"])
    else:
        diff_lines.append("No uncommitted workspace git diff from Attempt 1.")

    if clean_workspace:
        attempt2_instructions = (
            "## Instructions for Attempt 2\n"
            "Attempt 1 did not succeed and the workspace was reset to its clean pre-task state. "
            "Review the failure summary and Attempt 1 diff above to avoid repeating the same mistakes, "
            "implement a complete fix, verify with unfiltered tests, and finish cleanly."
        )
    else:
        attempt2_instructions = (
            "## Instructions for Attempt 2\n"
            "Attempt 1 left a partial implementation in the workspace but did not pass verification. "
            "Do NOT repeat greenfield discovery, initial specification planning, or rewrite working code from scratch "
            "unless the existing design itself is broken.\n"
            "1. Start directly from the existing workspace changes and every failure listed above.\n"
            "2. Inspect the modified files on disk and reproduce the failing checks locally.\n"
            "3. Fix all failing cases and regressions, run full unfiltered verification, and complete the task cleanly."
        )

    sections = [
        f"## Original Task\n{original_instruction.strip()}",
        "\n".join(summary_lines),
        "\n".join(diff_lines),
        attempt2_instructions,
    ]
    return "\n\n".join(sections)


def format_escalation_target_label(
    model: Any,
    effort: str | None,
    *,
    fallback_spec: str | Mapping[str, Any] | None = None,
) -> str:
    """Formats a concise, deterministic ``model (effort)`` label for escalation metadata."""
    raw_name = str(getattr(model, "model", "") or "").strip()
    raw_provider = str(getattr(model, "provider", "") or "").strip()
    if not raw_name and fallback_spec is not None:
        if isinstance(fallback_spec, Mapping):
            raw_name = str(fallback_spec.get("model") or "").strip()
            raw_provider = raw_provider or str(fallback_spec.get("provider") or "").strip()
        else:
            raw_name = str(fallback_spec).strip()
    if not raw_name:
        raw_name = "unknown"

    if raw_provider and raw_provider.lower() != "mock" and "/" not in raw_name:
        base = f"{raw_provider}/{raw_name}"
    else:
        base = raw_name

    if effort:
        return f"{base} ({effort})"
    return base


@dataclass(frozen=True)
class AttemptSummary:
    """Normalized per-attempt metrics recorded for single-attempt or escalated runs."""

    attempt: int
    model: str
    reasoning_effort: str | None
    finish_reason: str
    passed: bool
    steps: int
    duration_s: float
    attribution: RunAttribution
    subagent_steps: int = 0
    rate_limit_wait_s: float = 0.0

    def to_trace_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "attempt": self.attempt,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "finish_reason": self.finish_reason,
            "passed": self.passed,
            "steps": self.steps,
            "duration_s": round(self.duration_s, 3),
            **self.attribution.total_usage.as_dict(),
        }
        if self.attribution.total_cost_usd is not None:
            data["total_cost_usd"] = self.attribution.total_cost_usd
        if self.subagent_steps > 0:
            data["subagent_steps"] = self.subagent_steps
        return data


def combine_attempt_attributions(
    first: RunAttribution,
    second: RunAttribution,
) -> RunAttribution:
    """Aggregates token usage and USD cost breakdowns cleanly across Attempt 1 + Attempt 2."""
    parent_usage: TokenUsage = first.parent_usage + second.parent_usage
    sub_usage: TokenUsage = first.subagent_usage + second.subagent_usage
    return RunAttribution(
        total_usage=parent_usage + sub_usage,
        parent_usage=parent_usage,
        subagent_usage=sub_usage,
        total_cost_usd=sum_reported_costs([first.total_cost_usd, second.total_cost_usd]),
        parent_cost_usd=sum_reported_costs([first.parent_cost_usd, second.parent_cost_usd]),
        subagent_cost_usd=sum_reported_costs([first.subagent_cost_usd, second.subagent_cost_usd]),
    )


@dataclass(frozen=True)
class AttemptMetrics:
    """Captured per-attempt execution outcome, telemetry, and workspace artifacts."""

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


def make_attempt_cost_getter(
    steps_getter: Callable[[], Sequence[StepTrace]],
    cache_stats_getter: Callable[[], dict[str, Any]],
    subagent_tool: Any,
    step_offset: int,
    attempt_start_cost: float | None,
) -> Callable[[], float | None]:
    """Builds a live attempt-scoped USD spend callback combining parent and subagent costs."""

    def _cost() -> float | None:
        _, _, sub_cost = snapshot_subagent_usage(subagent_tool)
        return summarize_run_cost(
            (step.usage for step in steps_getter()[step_offset:]),
            cache_stats_getter(),
            start_cost_usd=attempt_start_cost,
            subagent_cost_usd=sub_cost,
        )

    return _cost


def bind_subagent_budget(
    subagent_tool: Any,
    attempt_cost_fn: Callable[[], float | None],
    budget_usd: float | None,
) -> None:
    """Binds a remaining USD cost callback onto ``subagent_tool`` (or clears it)."""
    if subagent_tool is None or not hasattr(subagent_tool, "remaining_cost_getter"):
        return
    if budget_usd is None:
        subagent_tool.remaining_cost_getter = None
        return

    def _remaining_subagent_cost() -> float | None:
        spent = attempt_cost_fn()
        if spent is None:
            return budget_usd
        return max(0.0, budget_usd - spent)

    subagent_tool.remaining_cost_getter = _remaining_subagent_cost


def reset_subagent_for_escalation(subagent_tool: Any, memory: Memory) -> None:
    """Resets subagent counters and rebinds memory callbacks for Attempt 2."""
    if subagent_tool is None or not hasattr(subagent_tool, "total_usage"):
        return
    subagent_tool.total_usage = TokenUsage()
    subagent_tool.total_steps = 0
    subagent_tool.total_cost_usd = 0.0
    subagent_tool.has_reported_cost = False
    subagent_tool.max_context_tokens_getter = lambda: memory.max_context_tokens
    subagent_tool.trigger_ratio = memory.trigger_ratio
    subagent_tool.on_file_modified = memory.record_modified_file


def check_escalation_guards(
    reason: str | None,
    *,
    attempt1_cost_usd: float | None,
    max_cost_usd: float | None,
    deadline: float | None,
    now: float,
    log_fn: Callable[[str], None],
) -> tuple[str | None, float | None]:
    """Enforces cost-limit and deadline guards before launching an escalated Attempt 2."""
    remaining_cost_budget: float | None = max_cost_usd
    if reason is not None and max_cost_usd is not None:
        if attempt1_cost_usd is not None and attempt1_cost_usd >= max_cost_usd:
            log_fn(
                f"\n⚠️ Escalation skipped ({reason}): "
                f"max_cost_usd=${max_cost_usd:.4f} already reached "
                f"(${attempt1_cost_usd:.4f} spent in Attempt 1)."
            )
            return None, remaining_cost_budget
        if attempt1_cost_usd is not None:
            remaining_cost_budget = round(max(0.0, max_cost_usd - attempt1_cost_usd), 10)

    if reason is not None and deadline is not None and now >= deadline:
        log_fn(f"\n⚠️ Escalation skipped ({reason}): task timeout already reached.")
        return None, remaining_cost_budget

    return reason, remaining_cost_budget


def reset_workspace_for_escalation(
    env: Environment,
    task: Task,
    *,
    use_sandbox: bool,
    initial_git_head: str | None,
    checkpoint_mgr: CheckpointManager | None,
) -> None:
    """Restores the workspace to its pre-Attempt-1 state when ``escalate_clean_workspace`` is on."""
    if use_sandbox and initial_git_head:
        code, obj_type = env.execute_bash(f"git cat-file -t {shlex.quote(initial_git_head)}")
        if code == 0 and obj_type.strip() == "commit":
            env.execute_bash(
                f"git reset --hard {shlex.quote(initial_git_head)} && git clean -fd -e .logs"
            )
            if task.initial_files:
                env.populate_files(task.initial_files)
            return

    if checkpoint_mgr is not None and checkpoint_mgr.has_checkpoints:
        checkpoint_mgr.undo()
    if task.initial_files:
        env.populate_files(task.initial_files)


def merge_escalated_attempts(
    *,
    first: AttemptMetrics,
    second: AttemptMetrics,
    escalated_from: str,
    escalated_to: str,
    base_effort: str | None,
    esc_effort: str | None,
) -> tuple[RunAttribution, int, float, list[dict[str, Any]]]:
    """Combines Attempt 1 and Attempt 2 attributions and builds per-attempt trace metadata."""
    first_passed = (
        first.eval_result.passed if first.eval_result else (first.finish_reason == "completed")
    )
    second_passed = (
        second.eval_result.passed if second.eval_result else (second.finish_reason == "completed")
    )
    combined_attr = combine_attempt_attributions(first.attribution, second.attribution)
    total_sub_steps = first.subagent_steps + second.subagent_steps
    total_rl_wait = first.rate_limit_wait_s + second.rate_limit_wait_s
    attempts_meta = [
        AttemptSummary(
            attempt=1,
            model=escalated_from,
            reasoning_effort=base_effort,
            finish_reason=first.finish_reason,
            passed=first_passed,
            steps=len(first.steps),
            duration_s=first.duration_s,
            attribution=first.attribution,
            subagent_steps=first.subagent_steps,
            rate_limit_wait_s=first.rate_limit_wait_s,
        ).to_trace_dict(),
        AttemptSummary(
            attempt=2,
            model=escalated_to,
            reasoning_effort=esc_effort,
            finish_reason=second.finish_reason,
            passed=second_passed,
            steps=len(second.steps),
            duration_s=second.duration_s,
            attribution=second.attribution,
            subagent_steps=second.subagent_steps,
            rate_limit_wait_s=second.rate_limit_wait_s,
        ).to_trace_dict(),
    ]
    return combined_attr, total_sub_steps, total_rl_wait, attempts_meta


def build_run_telemetry(
    *,
    cache_stats: Mapping[str, Any],
    attribution: RunAttribution,
    total_steps: int,
    subagent_steps: int,
    compactions: int,
    start_cost: float | None,
    escalated: bool = False,
    escalation_reason: str | None = None,
    escalated_from: str | None = None,
    escalated_to: str | None = None,
    attempts_meta: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Builds the ``trace.json`` telemetry payload preserving parent/subagent/escalation breakdowns."""
    telemetry: dict[str, Any] = dict(cache_stats)
    telemetry["total_prompt_tokens"] = attribution.total_usage.prompt_tokens
    telemetry["total_completion_tokens"] = attribution.total_usage.completion_tokens
    telemetry["total_cached_tokens"] = attribution.total_usage.cached_tokens
    telemetry["cache_hit_rate_pct"] = attribution.total_usage.cache_hit_rate_pct
    telemetry["compactions"] = compactions
    if attribution.total_cost_usd is not None:
        telemetry["total_cost_usd"] = attribution.total_cost_usd
    elif start_cost is not None or escalated:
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

    if escalated:
        telemetry["escalated"] = True
        telemetry["escalation_reason"] = escalation_reason
        telemetry["escalated_from"] = escalated_from
        telemetry["escalated_to"] = escalated_to
        if attempts_meta is not None:
            telemetry["attempts"] = [dict(item) for item in attempts_meta]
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
    escalated: bool = False,
    escalation_reason: str | None = None,
    escalated_from: str | None = None,
    escalated_to: str | None = None,
    attempts_meta: Sequence[Mapping[str, Any]] | None = None,
    verbose: bool = True,
) -> RunResult:
    """Writes patch/trace artifacts and constructs the final ``RunResult``."""
    total_steps = len(tracer.steps)
    patch_path = write_run_patch(patch_diff, run_dir, verbose=verbose)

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
        escalated=escalated,
        escalation_reason=escalation_reason,
        escalated_from=escalated_from,
        escalated_to=escalated_to,
        attempts_meta=attempts_meta,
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
        total_steps=total_steps,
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
        escalated=escalated,
        escalation_reason=escalation_reason if escalated else None,
        escalated_from=escalated_from,
        escalated_to=escalated_to,
    )
