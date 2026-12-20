from __future__ import annotations

import json
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

from core.session import (
    SESSION_META_FILENAME,
    SESSION_META_SCHEMA_VERSION,
    _first_user_text,
    normalize_session_title,
    reconstruct_messages_from_steps,
    write_session_meta,
)
from core.types import (
    EvalResult,
    StepTrace,
    Task,
    redact_data_uris,
    render_content_text,
    sanitize_message_for_trace,
    utc_timestamp,
)
from core.usage import TokenUsage, extract_reported_cost, normalize_usage, summarize_run_usage

__all__ = [
    "ActionFormatter",
    "Tracer",
    "reconstruct_messages_from_steps",
    "register_action_formatter",
    "unregister_action_formatter",
]


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _dim(text: str) -> str:
    return f"\033[2m{text}\033[0m" if _supports_color() else text


def _bold(text: str) -> str:
    return f"\033[1m{text}\033[0m" if _supports_color() else text


def _red(text: str) -> str:
    return f"\033[31m{text}\033[0m" if _supports_color() else text


def _format_bash_action(args: Any) -> str:
    if isinstance(args, dict):
        cmd = str(args.get("command", "")).strip()
    else:
        cmd = str(args).strip()
    return f"$ {cmd}"


def _format_read_file_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Read {args}"
    path = args.get("path", "")
    start = args.get("start_line")
    end = args.get("end_line")
    lines_info = f" (lines {start}-{end})" if start and end else ""
    return f"● Read {path}{lines_info}"


def _format_write_file_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Write {args}"
    path = args.get("path", "")
    content = args.get("content", "")
    lines = len(content.splitlines()) if isinstance(content, str) else 0
    return f"● Write {path} ({lines} lines)"


def _format_edit_file_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Edit {args}"
    path = args.get("path", "")
    edits = args.get("edits")
    if isinstance(edits, list) and edits:
        return f"● Edit {path} ({len(edits)} edits)"
    return f"● Edit {path}"


def _format_grep_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Grep {args}"
    pattern = str(args.get("pattern", "")).strip()
    path = str(args.get("path") or ".").strip() or "."
    if len(pattern) > 50:
        pattern = f"{pattern[:50]}..."
    return f"● Grep {pattern!r} in {path}"


def _format_glob_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Glob {args}"
    pattern = str(args.get("pattern", "")).strip()
    path = str(args.get("path") or ".").strip() or "."
    return f"● Glob {pattern!r} in {path}"


def _format_git_read_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Git {args}"
    action = str(args.get("action", "")).strip()
    extra = args.get("args")
    extra_str = " ".join(str(x) for x in extra) if isinstance(extra, list) and extra else ""
    cmd = f"{action} {extra_str}".strip()
    if len(cmd) > 60:
        cmd = f"{cmd[:60]}..."
    return f"● Git {cmd}"


def _format_finish_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Finish ({args})"
    summary = str(args.get("summary", "")).strip()
    if summary:
        first_line = summary.splitlines()[0]
        if len(first_line) > 80:
            first_line = f"{first_line[:80]}..."
        return f"● Finish: {first_line}"
    return "● Finish"


def _format_subagent_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Subagent ({args})"
    tasks = args.get("tasks")
    if isinstance(tasks, list) and tasks:
        names = [
            str(item.get("agent") or "worker").strip() or "worker"
            if isinstance(item, dict)
            else "worker"
            for item in tasks
        ]
        return f"● Subagent parallel ({len(names)} tasks: {', '.join(names)})"
    agent = str(args.get("agent") or "worker").strip() or "worker"
    task = str(args.get("task") or "").strip()
    if task:
        first_line = task.splitlines()[0]
        if len(first_line) > 60:
            first_line = f"{first_line[:60]}..."
        return f"● Subagent [{agent}]: {first_line}"
    return f"● Subagent [{agent}]"


def _format_code_mode_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● CodeMode ({args})"
    code = str(args.get("code") or "")
    lines = len(code.splitlines()) if code else 0
    return f"● CodeMode ({lines} lines)"


def _format_tool_search_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Tool search ({args})"
    query = str(args.get("query", "")).strip()
    if len(query) > 50:
        query = f"{query[:50]}..."
    return f"● Tool search {query!r}"


def _format_tool_call_action(args: Any) -> str:
    if not isinstance(args, dict):
        return f"● Tool call ({args})"
    name = str(args.get("name", "")).strip() or "unknown"
    nested = args.get("arguments")
    if isinstance(nested, dict) and nested:
        keys = ", ".join(str(k) for k in list(nested.keys())[:4])
        if len(nested) > 4:
            keys += ", ..."
        return f"● Tool call {name}({keys})"
    return f"● Tool call {name}()"


ActionFormatter = Callable[[Any], str]
# The global registry of tool summaries, mutable via register/unregister.
_ACTION_FORMATTERS: dict[str, ActionFormatter] = {
    "bash": _format_bash_action,
    "read_file": _format_read_file_action,
    "grep": _format_grep_action,
    "glob": _format_glob_action,
    "git_read": _format_git_read_action,
    "write_file": _format_write_file_action,
    "edit_file": _format_edit_file_action,
    "finish": _format_finish_action,
    "subagent": _format_subagent_action,
    "code_mode": _format_code_mode_action,
    "tool_search": _format_tool_search_action,
    "tool_call": _format_tool_call_action,
}


def register_action_formatter(tool_name: str, formatter: ActionFormatter) -> None:
    """Registers a global custom action summary formatter for a tool."""
    _ACTION_FORMATTERS[tool_name] = formatter


def unregister_action_formatter(tool_name: str) -> None:
    """Unregisters a global action summary formatter for a tool."""
    _ACTION_FORMATTERS.pop(tool_name, None)


def _format_action_summary(
    name: str,
    args: Any,
    color: bool = True,
    formatters: dict[str, ActionFormatter] | None = None,
) -> str:
    """Formats a tool call concisely using registered formatters or a generic fallback."""
    active_formatters = formatters if formatters is not None else _ACTION_FORMATTERS
    formatter = active_formatters.get(name) or _ACTION_FORMATTERS.get(name)
    text: str | None = None
    if formatter:
        try:
            text = formatter(args)
        except Exception as exc:
            warnings.warn(
                f"Action formatter for tool '{name}' raised exception: {exc}. Falling back to default format.",
                stacklevel=2,
            )
            text = None

    if text is None:
        if isinstance(args, dict):
            args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
            text = f"● {name}({args_str})"
        else:
            text = f"● {name}({args})"

    return _bold(text) if color else text


PREVIEW_MAX_CHARS = 90
ERROR_MAX_CHARS = 70
MAX_PREVIEW_LINES = 15


def _preview(text: str, limit: int = PREVIEW_MAX_CHARS) -> str:
    """Truncates text to a single line of at most ``limit`` characters."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    return f"{line[:limit]}..." if len(line) > limit else line


def _error_excerpt(result: dict[str, Any] | None, limit: int = ERROR_MAX_CHARS) -> str:
    """First line of a failed tool's output, bounded for display."""
    lines = str((result or {}).get("output", "")).strip().splitlines()
    return _preview(lines[0] if lines else "Failed", limit)


def _format_call(
    call: dict[str, Any] | None,
    formatters: dict[str, ActionFormatter] | None = None,
    color: bool = True,
) -> str:
    """Formats a tool call, tolerating a missing call (an unpaired result)."""
    call = call or {}
    return _format_action_summary(
        call.get("name", ""), call.get("arguments", {}), color=color, formatters=formatters
    )


def _token_suffix(usage: dict[str, Any], bracketed: bool = False) -> str:
    """Trailing token counts for a step header, empty when nothing was reported.

    The console divider parenthesizes the cache figures while the Markdown report
    brackets them, so ``bracketed`` selects the delimiter.
    """
    if not usage:
        return ""
    normalized = normalize_usage(usage)
    prompt = normalized.prompt_tokens
    completion = normalized.completion_tokens
    if prompt <= 0 and completion <= 0:
        return ""
    cached = normalized.cached_tokens
    if cached <= 0:
        return f" · {prompt:,} in, {completion:,} out"

    explicit_rate = usage.get("cache_hit_rate_pct")
    rate = float(explicit_rate) if explicit_rate is not None else normalized.cache_hit_rate_pct
    open_delim, close_delim = ("[", "]") if bracketed else ("(", ")")
    return (
        f" · {prompt:,} in {open_delim}{cached:,} cached - {rate:.1f}%{close_delim}, "
        f"{completion:,} out"
    )


def _pair_calls_with_results(
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
) -> list[tuple[dict[str, Any] | None, dict[str, Any] | None]]:
    """Pairs tool calls with corresponding results, first by call_id, then by index."""
    results_by_id: dict[str, dict[str, Any]] = {
        tr["call_id"]: tr for tr in tool_results if tr.get("call_id")
    }
    remaining_results = list(tool_results)
    paired_results: list[dict[str, Any] | None] = [None] * len(tool_calls)

    # 1. Match by call_id
    for i, tc in enumerate(tool_calls):
        call_id = tc.get("id")
        if call_id and call_id in results_by_id:
            tr = results_by_id.pop(call_id)
            remaining_results.remove(tr)
            paired_results[i] = tr

    # 2. Match remaining unmatched calls with remaining results in order
    for i in range(len(tool_calls)):
        if paired_results[i] is None and remaining_results:
            paired_results[i] = remaining_results.pop(0)

    pairs: list[tuple[dict[str, Any] | None, dict[str, Any] | None]] = [
        (tc, paired_results[i]) for i, tc in enumerate(tool_calls)
    ]

    # 3. Any leftover results without a corresponding tool call
    for tr in remaining_results:
        pairs.append((None, tr))

    return pairs


def _resolve_step_timestamp(step: Any) -> str:
    """Returns a non-empty step timestamp, falling back to current UTC time."""
    ts = getattr(step, "timestamp", None)
    if isinstance(ts, str) and ts.strip():
        return ts
    return utc_timestamp()


def _sanitize_tool_result_for_trace(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    copied = dict(result)
    if isinstance(copied.get("output"), str):
        copied["output"] = redact_data_uris(copied["output"])
    return copied


def _step_record(step: StepTrace) -> dict[str, Any]:
    """Serializes a StepTrace into the canonical dict shared by JSONL and JSON exports."""
    sanitized_prompts = [
        sanitize_message_for_trace(m) if isinstance(m, dict) else m for m in step.prompt_messages
    ]
    sanitized_response = (
        sanitize_message_for_trace(step.model_response)
        if isinstance(step.model_response, dict)
        else step.model_response
    )
    sanitized_results = [_sanitize_tool_result_for_trace(r) for r in step.tool_results]
    record: dict[str, Any] = {
        "step_index": step.step_index,
        "timestamp": _resolve_step_timestamp(step),
        "duration_s": step.duration_s,
        "compaction_applied": step.compaction_applied,
        "usage": step.usage,
        "prompt_messages": sanitized_prompts,
        "model_response": sanitized_response,
        "tool_results": sanitized_results,
    }
    if step.stop_reason:
        record["stop_reason"] = step.stop_reason
    if step.stop_detail:
        record["stop_detail"] = step.stop_detail
    return record


_UNSET: Any = object()


class Tracer:
    """Collects telemetry during the agent run and exports structured traces."""

    def __init__(
        self,
        task: Task,
        output_dir: Path,
        workspace: Path | str | None = None,
        verbose: bool = True,
        compact: bool = False,
        formatters: dict[str, ActionFormatter] | None = None,
        model: str | None = None,
        title: str | None = None,
    ):
        self.task = task
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.workspace = str(Path(workspace).resolve()) if workspace else None
        self.jsonl_path = self.output_dir / "trajectory.jsonl"
        self.meta_path = self.output_dir / SESSION_META_FILENAME
        self.verbose = verbose
        self.compact = compact
        self.formatters: dict[str, ActionFormatter] = {
            **_ACTION_FORMATTERS,
            **(formatters or {}),
        }
        self.model: str | None = model.strip() if isinstance(model, str) and model.strip() else None
        self.title: str | None = normalize_session_title(
            title if title is not None else task.instruction
        )
        self.started_at: str = utc_timestamp()
        self.updated_at: str = self.started_at
        self.finished_at: str | None = None
        self.steps: list[StepTrace] = []
        self.base_step_count: int = 0
        self.restored_messages: list[dict[str, Any]] = []
        self.eval_result: EvalResult | None = None
        self.finish_reason: str = "running"
        self.patch_diff: str | None = None
        self.telemetry: dict[str, Any] = {}
        self.checkpoint_metadata: dict[str, Any] | None = None
        self._suppress_next_text: bool = False
        self._write_meta(updated_at=self.started_at)

    @property
    def step_count(self) -> int:
        """Cumulative step count including any steps carried over from a resumed session."""
        return self.base_step_count + len(self.steps)

    def _build_meta_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SESSION_META_SCHEMA_VERSION,
            "task_id": self.task.id,
            "workspace": self.workspace,
            "model": self.model,
            "title": self.title,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "step_count": self.step_count,
            "finish_reason": self.finish_reason,
        }
        if self.eval_result is not None:
            payload["passed"] = bool(self.eval_result.passed)
        return payload

    def _write_meta(self, *, updated_at: str | None = None) -> None:
        """Atomically persists the lightweight ``meta.json`` sidecar."""
        self.updated_at = updated_at if updated_at is not None else utc_timestamp()
        try:
            write_session_meta(self.output_dir, self._build_meta_payload())
        except Exception:
            pass

    def update_meta(
        self,
        *,
        title: str | None | Any = _UNSET,
        model: str | None | Any = _UNSET,
        step_count_offset: int | None = None,
        finish_reason: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        """Updates live session metadata and atomically rewrites ``meta.json``."""
        if title is not _UNSET:
            self.title = normalize_session_title(title) if isinstance(title, str) else None
        if model is not _UNSET:
            self.model = model.strip() if isinstance(model, str) and model.strip() else None
        if step_count_offset is not None:
            self.base_step_count = max(0, int(step_count_offset))
        if finish_reason is not None:
            self.finish_reason = finish_reason
        self._write_meta(updated_at=updated_at)

    def _clear_jsonl(self) -> None:
        """Removes ``trajectory.jsonl`` so abandoned steps cannot resurface on fallback."""
        try:
            self.jsonl_path.unlink(missing_ok=True)
        except OSError:
            pass

    def set_restored_messages(self, messages: Sequence[Any] | None) -> None:
        """Records seed messages (``Message`` or ``dict``) from a resumed/loaded/forked session."""
        normalized: list[dict[str, Any]] = []
        for msg in messages or ():
            if hasattr(msg, "to_dict"):
                raw = msg.to_dict()
            elif isinstance(msg, dict):
                raw = dict(msg)
            else:
                continue
            normalized.append(sanitize_message_for_trace(raw))
        self.restored_messages = normalized

    def reset_for_resumed_session(
        self,
        messages: Sequence[Any] | None,
        *,
        title: str | None | Any = _UNSET,
        model: str | None | Any = _UNSET,
        step_count_offset: int = 0,
    ) -> None:
        """Replaces live trace state with a resumed session and clears stale ``trajectory.jsonl``."""
        self.steps.clear()
        self._clear_jsonl()
        self.set_restored_messages(messages)
        self.update_meta(title=title, model=model, step_count_offset=step_count_offset)

    def reset_session(
        self,
        *,
        title: str | None = None,
        model: str | None | Any = _UNSET,
    ) -> None:
        """Resets trace state for ``/new`` so stale steps, counts, and JSONL cannot persist."""
        self.steps.clear()
        self._clear_jsonl()
        self.restored_messages = []
        self.update_meta(title=title, model=model, step_count_offset=0)

    def log(self, text: str) -> None:
        if self.verbose:
            print(text)

    def _append_jsonl(self, step: StepTrace) -> None:
        try:
            record = _step_record(step)
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
                f.flush()
        except Exception:
            try:
                # Fallback: preserve step_index so crash recovery never has index holes
                fallback = {
                    "step_index": step.step_index,
                    "timestamp": _resolve_step_timestamp(step),
                    "duration_s": getattr(step, "duration_s", 0.0),
                    "compaction_applied": getattr(step, "compaction_applied", False),
                    "usage": {},
                    "prompt_messages": [],
                    "model_response": {
                        "content": str(step.model_response.get("content", ""))
                        if isinstance(getattr(step, "model_response", None), dict)
                        else ""
                    },
                    "tool_results": [],
                    "serialization_error": True,
                }
                with self.jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(fallback, default=str) + "\n")
                    f.flush()
            except Exception:
                pass

    def record_step(self, step: StepTrace) -> None:
        """Persists a completed step, then renders it when verbose output is on."""
        suppress_text = self._suppress_next_text
        self._suppress_next_text = False
        ts = _resolve_step_timestamp(step)
        if hasattr(step, "timestamp") and not (
            isinstance(step.timestamp, str) and step.timestamp.strip()
        ):
            step.timestamp = ts
        self.steps.append(step)
        self._append_jsonl(step)
        if not self.title:
            inferred = _first_user_text(getattr(step, "prompt_messages", None))
            if inferred:
                self.title = normalize_session_title(inferred)
        self._write_meta()

        if not self.verbose:
            return
        if self.compact:
            self._render_compact_step(step, suppress_text=suppress_text)
        else:
            self._render_verbose_step(step, suppress_text=suppress_text)

    def _render_compact_step(self, step: StepTrace, *, suppress_text: bool = False) -> None:
        """One clean line per action, so an interactive session stays readable."""
        text = render_content_text(step.model_response.get("content"))
        tool_calls = step.model_response.get("tool_calls") or []

        if not tool_calls:
            if text.strip() and not suppress_text:
                print(f"\n{text.strip()}\n")
            return

        if text.strip() and not suppress_text:
            print(_dim(f"● Thinking: {_preview(text)}"))
        for call, result in _pair_calls_with_results(tool_calls, step.tool_results):
            summary = _format_call(call, self.formatters)
            exit_code = (result or {}).get("exit_code", 0)
            if exit_code == 0:
                print(f"{summary} " + _dim(f"({step.duration_s:.1f}s)"))
            else:
                print(
                    f"{summary} "
                    + _red(f"❌ (exit {exit_code}: {_preview(_error_excerpt(result))})")
                )
        if step.compaction_applied:
            print(_dim("🧹 [Context compacted to conserve budget]"))

    def _render_verbose_step(self, step: StepTrace, *, suppress_text: bool = False) -> None:
        """Full step detail: divider, token counts, model text, and raw tool output."""
        text = render_content_text(step.model_response.get("content"))
        tool_calls = step.model_response.get("tool_calls") or []

        divider = _dim(
            f"─── Step {step.step_index} · {step.duration_s:.2f}s{_token_suffix(step.usage)} "
            f"· {_resolve_step_timestamp(step)} " + "─" * 25
        )
        print(f"\n{divider}")

        if text and not suppress_text:
            print(f"{text.strip()}\n")
        if step.compaction_applied:
            print(_dim("🧹 [Memory Compaction]: Pruned older observations to preserve context.\n"))

        for call, result in _pair_calls_with_results(tool_calls, step.tool_results):
            if call:
                print(_format_call(call, self.formatters))
            if result:
                self._print_tool_output(result)

    def _print_tool_output(self, tr: dict[str, Any]) -> None:
        exit_code = tr.get("exit_code", 0)
        if exit_code != 0:
            print(_red(f"  ❌ (exit {exit_code})"))

        output = tr.get("output", "").strip()
        if not output:
            return

        lines = output.splitlines()
        for line in lines[:MAX_PREVIEW_LINES]:
            print(f"  {line}")
        if len(lines) > MAX_PREVIEW_LINES:
            print(_dim(f"  ... ({len(lines) - MAX_PREVIEW_LINES} more lines)"))

    def _compute_telemetry(self) -> dict[str, Any]:
        """Derives run totals from step usage, reusing the shared token normalizer."""
        usage = summarize_run_usage((s.usage for s in self.steps))
        return {
            "total_prompt_tokens": usage.prompt_tokens,
            "total_completion_tokens": usage.completion_tokens,
            "total_cached_tokens": usage.cached_tokens,
            "cache_hit_rate_pct": usage.cache_hit_rate_pct,
            "compactions": sum(1 for s in self.steps if s.compaction_applied),
        }

    def finalize(
        self,
        finish_reason: str,
        eval_result: EvalResult | None = None,
        patch_diff: str | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        self.finish_reason = finish_reason
        self.finished_at = utc_timestamp()
        self.eval_result = eval_result
        self.patch_diff = patch_diff
        self.telemetry = telemetry if isinstance(telemetry, dict) else self._compute_telemetry()
        if not self.model and isinstance(self.telemetry, dict):
            telemetry_model = self.telemetry.get("model")
            if isinstance(telemetry_model, str) and telemetry_model.strip():
                self.model = telemetry_model.strip()

        json_path = self.output_dir / "trace.json"
        md_path = self.output_dir / "trace.md"

        self._export_json(json_path)
        self._export_markdown(md_path)
        self._write_meta(updated_at=self.finished_at)

        return json_path, md_path

    def _reconstruct_final_messages(self) -> list[dict[str, Any]]:
        if not self.steps:
            return [dict(m) for m in self.restored_messages]
        reconstructed = reconstruct_messages_from_steps(
            [
                {
                    "step_index": s.step_index,
                    "prompt_messages": s.prompt_messages,
                    "model_response": s.model_response,
                    "tool_results": s.tool_results,
                }
                for s in self.steps
            ]
        )
        return [sanitize_message_for_trace(m) for m in reconstructed]

    def _export_json(self, path: Path) -> None:
        data: dict[str, Any] = {
            "task": {
                "id": self.task.id,
                "instruction": self.task.instruction,
                "max_steps": self.task.max_steps,
            },
            "workspace": self.workspace,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "finish_reason": self.finish_reason,
            "total_steps": self.step_count,
            "telemetry": self.telemetry,
            "patch_diff": self.patch_diff,
            "eval_result": {
                "passed": self.eval_result.passed if self.eval_result else None,
                "score": self.eval_result.score if self.eval_result else None,
                "feedback": self.eval_result.feedback if self.eval_result else None,
            },
            "messages": self._reconstruct_final_messages(),
            "steps": [_step_record(s) for s in self.steps],
        }
        if self.checkpoint_metadata:
            data["checkpoint"] = dict(self.checkpoint_metadata)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def _export_markdown(self, path: Path) -> None:
        """Writes the human-readable trace report."""
        sections = [
            self._markdown_header(),
            self._markdown_task(),
            self._markdown_steps(),
            self._markdown_patch(),
        ]
        path.write_text("\n".join(section for section in sections if section), encoding="utf-8")

    def _markdown_header(self) -> str:
        """Run summary: status, timestamps, step count, tokens, and evaluation verdict."""
        lines = [
            f"# Run Trace: Task {self.task.id}",
            f"- **Status**: `{self.finish_reason}`",
            f"- **Started**: `{self.started_at}`",
        ]
        if self.finished_at:
            lines.append(f"- **Finished**: `{self.finished_at}`")
        lines.append(f"- **Total Steps**: {self.step_count}")
        telemetry_usage = normalize_usage(self.telemetry) if self.telemetry else TokenUsage()
        prompt = telemetry_usage.prompt_tokens
        completion = telemetry_usage.completion_tokens
        cached = telemetry_usage.cached_tokens
        if self.telemetry and (prompt or completion):
            explicit_rate = self.telemetry.get("cache_hit_rate_pct")
            rate = (
                float(explicit_rate)
                if explicit_rate is not None
                else telemetry_usage.cache_hit_rate_pct
            )
            cached_tag = f" ({cached:,} cached - {rate:.1f}% hit rate)" if cached else ""
            lines.append(f"- **Tokens**: {prompt:,} in{cached_tag}, {completion:,} out")
        cost = extract_reported_cost(self.telemetry)
        if cost is not None:
            lines.append(f"- **Cost**: ${cost:.4f}")
        sub_meta = self.telemetry.get("subagents") if isinstance(self.telemetry, dict) else None
        if isinstance(sub_meta, dict) and int(sub_meta.get("steps", 0) or 0) > 0:
            sub_steps = int(sub_meta["steps"])
            sub_usage = normalize_usage(sub_meta)
            sub_cost = extract_reported_cost(sub_meta)
            sub_cost_tag = f", ${sub_cost:.4f}" if sub_cost is not None else ""
            lines.append(
                f"- **Subagents**: {sub_steps} steps "
                f"({sub_usage.prompt_tokens:,} in / {sub_usage.completion_tokens:,} out{sub_cost_tag})"
            )
        # Legacy: renders telemetry from historical runs recorded before task-boundary escalation was removed.
        if isinstance(self.telemetry, dict) and self.telemetry.get("escalated"):
            esc_reason = self.telemetry.get("escalation_reason") or "unknown"
            esc_from = self.telemetry.get("escalated_from") or "base"
            esc_to = self.telemetry.get("escalated_to") or "escalated"
            lines.append(
                f"- **Escalated**: `True` (reason: `{esc_reason}`, `{esc_from}` -> `{esc_to}`)"
            )
            attempts = self.telemetry.get("attempts")
            if isinstance(attempts, list):
                for att in attempts:
                    if not isinstance(att, dict):
                        continue
                    att_num = att.get("attempt", "?")
                    att_reason = att.get("finish_reason", "")
                    att_steps = att.get("steps", 0)
                    att_prompt = int(att.get("prompt_tokens", 0) or 0)
                    att_comp = int(att.get("completion_tokens", 0) or 0)
                    att_cost = extract_reported_cost(att)
                    att_cost_tag = f", ${att_cost:.4f}" if att_cost is not None else ""
                    lines.append(
                        f"  - **Attempt {att_num}**: `{att_reason}` ({att_steps} steps, "
                        f"{att_prompt:,} in / {att_comp:,} out{att_cost_tag})"
                    )

        if self.eval_result:
            verdict = "PASSED" if self.eval_result.passed else "FAILED"
            lines.append(f"- **Evaluation**: `{verdict}` (Score: {self.eval_result.score})")
            lines.append(f"- **Feedback**: {self.eval_result.feedback}")
        return "\n".join(lines)

    def _markdown_task(self) -> str:
        """The instruction the run was given."""
        return f"## Task Instruction\n```\n{self.task.instruction}\n```\n"

    def _markdown_steps(self) -> str:
        """One section per step: header, compaction note, actions, and outputs."""
        sections = ["## Execution Steps"]
        sections += [self._markdown_step(step) for step in self.steps]
        return "\n".join(section for section in sections if section)

    def _markdown_step(self, step: StepTrace) -> str:
        header = (
            f"### Step {step.step_index} "
            f"({step.duration_s:.2f}s{_token_suffix(step.usage, bracketed=True)})"
            f" · `{_resolve_step_timestamp(step)}`"
        )
        parts = [header]
        if step.compaction_applied:
            parts.append("> ℹ️ *Context Compaction was applied during this step.*")
        if content := render_content_text(step.model_response.get("content")):
            parts.append(content.strip())

        tool_calls = step.model_response.get("tool_calls") or []
        for call, result in _pair_calls_with_results(tool_calls, step.tool_results):
            if call:
                parts.append(self._markdown_action(call))
            if result:
                parts.append(self._markdown_output(result))
        return "\n\n".join(parts)

    def _markdown_action(self, call: dict[str, Any]) -> str:
        """Renders a tool call, giving bash its own fenced block and others a summary line."""
        name = call.get("name", "")
        args = call.get("arguments", {})
        if name == "bash":
            command = args.get("command", "").strip() if isinstance(args, dict) else str(args)
            return f"**Command** (`bash`):\n```bash\n{command}\n```"
        if name in _ACTION_FORMATTERS:
            return f"**Action** (`{name}`): `{_format_action_summary(name, args, color=False)}`"
        return f"**Action**: `{name}`\n```json\n{json.dumps(args, indent=2, default=str)}\n```"

    def _markdown_output(self, result: dict[str, Any]) -> str:
        truncated = " (Truncated)" if result.get("was_truncated") else ""
        exit_code = result.get("exit_code", 0)
        output = str(result.get("output", "") or "").strip()
        return f"**Output** (exit={exit_code}){truncated}:\n```\n{output}\n```"

    def _markdown_patch(self) -> str:
        """The unified diff of everything the run changed, when there is one."""
        if not self.patch_diff:
            return ""
        return f"## Git Patch Diff\n```diff\n{self.patch_diff}\n```\n"
