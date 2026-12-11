"""Task-boundary escalation helpers: trigger matching, compact handoffs, and telemetry rollup."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from core.defaults import load_defaults
from core.types import EvalResult, StepTrace, render_content_text
from core.usage import RunAttribution, TokenUsage, sum_reported_costs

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
    return truncate_handoff_text("\n\n".join(parts), max_output_chars, preserve_tail=True)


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
        truncated_diff = truncate_handoff_text(
            patch_diff,
            max_diff_chars,
            preserve_tail=False,
        )
        diff_lines.extend(["```diff", truncated_diff, "```"])
    else:
        diff_lines.append("No uncommitted workspace git diff from Attempt 1.")

    sections = [
        f"## Original Task\n{original_instruction.strip()}",
        "\n".join(summary_lines),
        "\n".join(diff_lines),
        (
            "## Instructions for Attempt 2\n"
            "Attempt 1 did not succeed. Review the failure summary and diff above, "
            "verify the current workspace state, and complete the original task cleanly."
        ),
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
