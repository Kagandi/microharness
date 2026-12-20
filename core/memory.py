from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Sequence
from typing import Any

from core.defaults import load_defaults
from core.protocols import Compactor
from core.types import (
    ASSISTANT_EXTRA_KEYS,
    DEFAULT_IMAGE_TOKEN_ESTIMATE,
    ContentPart,
    Message,
    MessageContent,
    ToolCall,
    ToolResult,
    build_multimodal_content,
    is_image_part,
    normalize_content_parts,
    render_content_text,
)

_DEFAULTS = load_defaults()
DEFAULT_MAX_CONTEXT_TOKENS: int = int(_DEFAULTS["max_context_tokens"])
DEFAULT_TRIGGER_RATIO: float = float(_DEFAULTS["trigger_ratio"])
DEFAULT_COMPACTION_TARGET_RATIO: float = float(_DEFAULTS["compaction_target_ratio"])
DEFAULT_KEEP_RECENT_TURNS: int = int(_DEFAULTS["keep_recent_turns"])
DEFAULT_COMPACTION_SOFT_PRUNE_MIN_CHARS: int = int(_DEFAULTS["compaction_soft_prune_min_chars"])
DEFAULT_COMPACTION_TOMBSTONE_PREVIEW_CHARS: int = int(
    _DEFAULTS["compaction_tombstone_preview_chars"]
)
DEFAULT_COMPACTION_SUMMARY_MIN_CHARS: int = int(_DEFAULTS["compaction_summary_min_chars"])
DEFAULT_COMPACTION_SUMMARY_MAX_CHARS: int = int(_DEFAULTS["compaction_summary_max_chars"])
DEFAULT_COMPACTION_SUMMARY_MAX_FOLLOWUPS: int = int(_DEFAULTS["compaction_summary_max_followups"])
DEFAULT_COMPACTION_SUMMARY_MAX_ACTIONS: int = int(_DEFAULTS["compaction_summary_max_actions"])
DEFAULT_COMPACTION_SUMMARY_MAX_FINDINGS: int = int(_DEFAULTS["compaction_summary_max_findings"])
DEFAULT_COMPACTION_SUMMARY_MAX_ERRORS: int = int(_DEFAULTS["compaction_summary_max_errors"])
DEFAULT_COMPACTION_SUMMARY_ITEM_MAX_CHARS: int = int(_DEFAULTS["compaction_summary_item_max_chars"])

COMPACTION_SUMMARY_HEADER = "[Context Compaction Summary]"
COMPACTION_BRIDGE_CONTENT = "[Earlier context compacted — see summary below.]"
COMPACTION_CONTINUE_CONTENT = "[Continue from the compacted summary above.]"
TOOL_TOMBSTONE_PREFIX = "[Tool output pruned"
TOOL_IMAGE_MESSAGE_PREFIX = "Image(s) returned by tool call"
_REASONING_TAG_RE = re.compile(r"<(think|thinking)>.*?</\1>\s*", flags=re.DOTALL)
_ERROR_LINE_RE = re.compile(
    r"(error|exception|traceback|failed|assertionerror|permissionerror|filenotfounderror|exit code\s+[1-9])",
    re.IGNORECASE,
)


def _serialize_extra_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except Exception:
        return str(value)


def _estimate_content_chars(content: MessageContent | None) -> int:
    """Estimates character weight for plain text or multimodal content blocks."""
    if not content:
        return 0
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, str):
                total += len(part)
            elif isinstance(part, dict):
                if is_image_part(part):
                    total += DEFAULT_IMAGE_TOKEN_ESTIMATE * 4
                elif part.get("type", "text") == "text":
                    total += len(str(part.get("text") or ""))
                else:
                    total += len(_serialize_extra_value(part))
            else:
                total += len(str(part))
        return total
    return len(str(content))


def _estimate_message_chars(msg: Message) -> int:
    """Estimates character weight of a message including multimodal parts, tool_calls, and extra_fields."""
    total = _estimate_content_chars(msg.content)
    if msg.tool_calls:
        for tc in msg.tool_calls:
            total += len(tc.id or "") + len(tc.name or "")
            if isinstance(tc.arguments, dict):
                total += len(json.dumps(tc.arguments, default=str))
            elif tc.arguments is not None:
                total += len(str(tc.arguments))
            if tc.extra_content:
                total += len(_serialize_extra_value(tc.extra_content))
    if msg.extra_fields:
        for key, value in msg.extra_fields.items():
            if value is not None:
                total += len(str(key)) + len(_serialize_extra_value(value))
    return total


def _strip_thinking_tags(text: str) -> str:
    if not text or ("<think>" not in text and "<thinking>" not in text):
        return text.strip() if text else ""
    return _REASONING_TAG_RE.sub("", text).strip()


def _truncate_text(text: str, limit: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 3)].rstrip() + "..."


def _is_compaction_summary(msg: Message) -> bool:
    return isinstance(msg.content, str) and msg.content.startswith(COMPACTION_SUMMARY_HEADER)


def _is_compaction_bridge(msg: Message) -> bool:
    return (
        msg.role == "assistant" and not msg.tool_calls and msg.content == COMPACTION_BRIDGE_CONTENT
    ) or (msg.role == "user" and msg.content == COMPACTION_CONTINUE_CONTENT)


def _is_tool_tombstone(msg: Message) -> bool:
    return (
        msg.role == "tool"
        and isinstance(msg.content, str)
        and msg.content.startswith(TOOL_TOMBSTONE_PREFIX)
    )


def _build_tool_tombstone(
    content: MessageContent | None,
    raw_log_path: str | None,
    *,
    preview_chars: int = DEFAULT_COMPACTION_TOMBSTONE_PREVIEW_CHARS,
) -> str:
    """Builds a compact Tier-1 tombstone for a large tool output, preserving log paths and errors."""
    rendered = render_content_text(content, include_images=True)
    orig_chars = _estimate_content_chars(content)
    lines = [line.strip() for line in rendered.splitlines() if line.strip()]
    error_line: str | None = None
    for line in lines:
        if _ERROR_LINE_RE.search(line):
            error_line = _truncate_text(line, preview_chars)
            break

    if raw_log_path:
        if error_line:
            return (
                f"{TOOL_TOMBSTONE_PREFIX} ({orig_chars} chars). "
                f"Full log: {raw_log_path}. Error: {error_line}. "
                "Use read_file to inspect if needed.]"
            )
        return (
            f"{TOOL_TOMBSTONE_PREFIX} ({orig_chars} chars). "
            f"Full log: {raw_log_path}. Use read_file to inspect if needed.]"
        )

    if not lines:
        return f"{TOOL_TOMBSTONE_PREFIX} ({orig_chars} chars, empty output).]"

    first_preview = _truncate_text(lines[0], preview_chars)
    if error_line and error_line != first_preview:
        return (
            f"{TOOL_TOMBSTONE_PREFIX} ({orig_chars} chars, {len(lines)} lines): "
            f"{first_preview}; Error: {error_line}]"
        )
    return f"{TOOL_TOMBSTONE_PREFIX} ({orig_chars} chars, {len(lines)} lines): {first_preview}]"


def _place_compaction_summary(
    prefix: Sequence[Message],
    summary_msg: Message,
    recent_slice: Sequence[Message],
) -> list[Message]:
    """Places a compaction summary between prefix and recent turns without adjacent user/assistant roles."""
    prev_role = prefix[-1].role if prefix else None
    next_role = recent_slice[0].role if recent_slice else None

    if summary_msg.role == "user":
        if prev_role == "user" and next_role == "user":
            return [
                Message(
                    role="assistant",
                    content=summary_msg.content,
                    extra_fields=dict(summary_msg.extra_fields)
                    if summary_msg.extra_fields
                    else None,
                )
            ]
        if prev_role == "user":
            return [Message(role="assistant", content=COMPACTION_BRIDGE_CONTENT), summary_msg]
        if next_role == "user":
            return [summary_msg, Message(role="assistant", content=COMPACTION_BRIDGE_CONTENT)]
        return [summary_msg]

    placed: list[Message] = []
    if prev_role == "assistant":
        placed.append(Message(role="user", content=COMPACTION_CONTINUE_CONTENT))
    placed.append(summary_msg)
    if next_role == "assistant":
        placed.append(Message(role="user", content=COMPACTION_CONTINUE_CONTENT))
    return placed


def _format_tool_call_brief(tc: ToolCall) -> str:
    args = tc.arguments if isinstance(tc.arguments, dict) else {}
    if tc.name in ("read_file", "write_file", "edit_file") and "path" in args:
        arg_str = str(args["path"])
    elif tc.name == "bash" and "command" in args:
        arg_str = _truncate_text(str(args["command"]), 72)
    elif args:
        arg_str = _truncate_text(
            ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:3]),
            72,
        )
    else:
        arg_str = ""
    return f"{tc.name}({arg_str})" if arg_str else f"{tc.name}()"


def _summarize_tool_output(
    content: MessageContent | None,
    raw_log_path: str | None,
    *,
    error_preview_chars: int = DEFAULT_COMPACTION_TOMBSTONE_PREVIEW_CHARS,
) -> tuple[str, str | None]:
    """Produces a concise digest of a tool output and extracts any prominent error line."""
    rendered = render_content_text(content)
    lines = [line.strip() for line in rendered.splitlines() if line.strip()]
    error_line: str | None = None
    for line in lines:
        if _ERROR_LINE_RE.search(line):
            error_line = _truncate_text(line, error_preview_chars)
            break

    if raw_log_path:
        outcome = f"see log `{raw_log_path}` ({len(rendered)} chars)"
        if error_line:
            outcome = f"{outcome}; {error_line}"
        return outcome, error_line

    if not lines:
        return "(empty output)", None
    if len(lines) == 1:
        return _truncate_text(lines[0], 110), error_line
    first = _truncate_text(lines[0], 90)
    return f"{len(lines)} lines: {first}", error_line


def _parse_prior_summary(content: str) -> dict[str, list[str]]:
    """Extracts bullet lists from a prior compaction summary message."""
    sections: dict[str, list[str]] = {
        "followups": [],
        "actions": [],
        "findings": [],
        "errors": [],
    }
    current: str | None = None
    header_map = {
        "User follow-ups:": "followups",
        "Completed actions:": "actions",
        "Key findings:": "findings",
        "Errors / warnings:": "errors",
    }
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line in header_map:
            current = header_map[line]
            continue
        if line.startswith("- ") and current is not None:
            sections[current].append(line[2:].strip())
        elif line and not line.startswith("[") and not line.startswith("Modified files:"):
            current = None
    return sections


class HeuristicCompactor:
    """Built-in deterministic zero-dependency compactor implementing ``Compactor``."""

    def __init__(
        self,
        *,
        min_summary_chars: int = DEFAULT_COMPACTION_SUMMARY_MIN_CHARS,
        max_summary_chars: int = DEFAULT_COMPACTION_SUMMARY_MAX_CHARS,
        max_followups: int = DEFAULT_COMPACTION_SUMMARY_MAX_FOLLOWUPS,
        max_actions: int = DEFAULT_COMPACTION_SUMMARY_MAX_ACTIONS,
        max_findings: int = DEFAULT_COMPACTION_SUMMARY_MAX_FINDINGS,
        max_errors: int = DEFAULT_COMPACTION_SUMMARY_MAX_ERRORS,
        item_max_chars: int = DEFAULT_COMPACTION_SUMMARY_ITEM_MAX_CHARS,
    ) -> None:
        self.min_summary_chars = max(1, int(min_summary_chars))
        self.max_summary_chars = max(self.min_summary_chars, int(max_summary_chars))
        self.max_followups = max(0, int(max_followups))
        self.max_actions = max(0, int(max_actions))
        self.max_findings = max(0, int(max_findings))
        self.max_errors = max(0, int(max_errors))
        self.item_max_chars = max(16, int(item_max_chars))

    def compact(
        self,
        messages: Sequence[Message],
        *,
        modified_files: Sequence[str] = (),
        max_context_tokens: int = 0,
    ) -> Message:
        """Collapses older middle turns into one structured, bounded summary message."""
        followups: list[str] = []
        actions: list[str] = []
        findings: list[str] = []
        errors: list[str] = []

        tool_results_by_id: dict[str, Message] = {
            m.tool_call_id: m for m in messages if m.role == "tool" and m.tool_call_id
        }
        matched_tool_ids: set[str] = set()

        for msg in messages:
            if _is_compaction_bridge(msg):
                continue
            if _is_compaction_summary(msg):
                assert isinstance(msg.content, str)
                prior = _parse_prior_summary(msg.content)
                followups.extend(prior["followups"])
                actions.extend(prior["actions"])
                findings.extend(prior["findings"])
                errors.extend(prior["errors"])
            elif msg.role == "user":
                text = _truncate_text(render_content_text(msg.content), self.item_max_chars)
                if text:
                    followups.append(text)
            elif msg.role == "assistant":
                cleaned = _strip_thinking_tags(render_content_text(msg.content))
                if cleaned and cleaned != "[Reasoning stream collapsed to conserve context window]":
                    findings.append(_truncate_text(cleaned, self.item_max_chars))
                for tc in msg.tool_calls or []:
                    brief = _format_tool_call_brief(tc)
                    tmsg = tool_results_by_id.get(tc.id)
                    if tmsg is not None:
                        matched_tool_ids.add(tc.id)
                        outcome, err = _summarize_tool_output(tmsg.content, tmsg.raw_log_path)
                        actions.append(f"{brief} -> {outcome}")
                        if err:
                            errors.append(f"{brief}: {err}")
                    else:
                        actions.append(brief)
            elif msg.role == "tool":
                if msg.tool_call_id and msg.tool_call_id in matched_tool_ids:
                    continue
                outcome, err = _summarize_tool_output(msg.content, msg.raw_log_path)
                actions.append(f"tool -> {outcome}")
                if err:
                    errors.append(err)

        followups = followups[-self.max_followups :] if self.max_followups else []
        actions = actions[-self.max_actions :] if self.max_actions else []
        findings = findings[-self.max_findings :] if self.max_findings else []
        errors = errors[-self.max_errors :] if self.max_errors else []

        budget_chars = (
            max(self.min_summary_chars, min(self.max_summary_chars, max_context_tokens * 2))
            if max_context_tokens > 0
            else self.max_summary_chars
        )
        sorted_files = sorted(set(modified_files))

        def _render() -> str:
            parts = [COMPACTION_SUMMARY_HEADER]
            if sorted_files:
                parts.append(f"Modified files: {', '.join(sorted_files)}")
            if followups:
                parts.append("User follow-ups:\n" + "\n".join(f"- {item}" for item in followups))
            if actions:
                parts.append("Completed actions:\n" + "\n".join(f"- {item}" for item in actions))
            if findings:
                parts.append("Key findings:\n" + "\n".join(f"- {item}" for item in findings))
            if errors:
                parts.append("Errors / warnings:\n" + "\n".join(f"- {item}" for item in errors))
            return "\n".join(parts)

        rendered = _render()
        while len(rendered) > budget_chars and (actions or findings or followups or errors):
            if len(actions) > 2:
                actions.pop(0)
            elif len(findings) > 1:
                findings.pop(0)
            elif len(followups) > 1:
                followups.pop(0)
            elif len(errors) > 1:
                errors.pop(0)
            elif actions:
                actions.pop(0)
            elif findings:
                findings.pop(0)
            else:
                break
            rendered = _render()

        if len(rendered) > budget_chars:
            if budget_chars <= 3:
                rendered = rendered[: max(0, budget_chars)]
            else:
                rendered = rendered[: budget_chars - 3].rstrip() + "..."

        return Message(role="user", content=rendered)


def _is_tool_image_followup(msg: Message) -> bool:
    """Returns True when ``msg`` is a synthetic user message carrying tool-returned images."""
    if msg.role != "user" or not isinstance(msg.content, list):
        return False
    if not any(isinstance(part, dict) and is_image_part(part) for part in msg.content):
        return False
    text = render_content_text(msg.content)
    return text.startswith(f"{TOOL_IMAGE_MESSAGE_PREFIX}(s):") or text.startswith(
        f"{TOOL_IMAGE_MESSAGE_PREFIX}:"
    )


def _is_attached_tool_image_followup(messages: Sequence[Message], idx: int) -> bool:
    """Returns True when ``messages[idx]`` is a tool-image follow-up attached to tool results."""
    if idx <= 0 or not _is_tool_image_followup(messages[idx]):
        return False
    prev = idx - 1
    while prev >= 0 and _is_tool_image_followup(messages[prev]):
        prev -= 1
    return prev >= 0 and messages[prev].role == "tool"


def _validate_ratio(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
        or float(value) > 1.0
    ):
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return float(value)


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


class Memory:
    """Manages conversation history and implements KV-cache-friendly two-tier compaction."""

    def __init__(
        self,
        system_prompt: str,
        user_prompt: MessageContent,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        trigger_ratio: float = DEFAULT_TRIGGER_RATIO,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
        *,
        compaction_target_ratio: float = DEFAULT_COMPACTION_TARGET_RATIO,
        soft_prune_min_chars: int = DEFAULT_COMPACTION_SOFT_PRUNE_MIN_CHARS,
        compactor: Compactor | None = None,
    ):
        if compactor is not None and not isinstance(compactor, Compactor):
            raise TypeError(
                "compactor must implement the Compactor protocol (compact()), "
                f"got {type(compactor).__name__}."
            )
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.trigger_ratio = trigger_ratio
        self.compaction_target_ratio = _validate_ratio(
            compaction_target_ratio, "compaction_target_ratio"
        )
        self.keep_recent_turns = keep_recent_turns
        self.soft_prune_min_chars = _validate_non_negative_int(
            soft_prune_min_chars, "soft_prune_min_chars"
        )
        self.compactor: Compactor = compactor if compactor is not None else HeuristicCompactor()
        self.messages: list[Message] = []
        self.modified_files: set[str] = set()
        self._calibrated_prompt_tokens: int | None = None
        self._calibrated_raw_tokens: int | None = None
        self._last_summary_msg: Message | None = None
        self._last_compaction_tier: int | None = None
        self._tier1_compactions: int = 0
        self._tier2_compactions: int = 0
        self._init(system_prompt, user_prompt)

    def _init(self, system_prompt: str, user_prompt: MessageContent) -> None:
        if system_prompt:
            self.messages.append(Message(role="system", content=system_prompt))
        if user_prompt:
            self.add_user(user_prompt)

    def restore_messages(
        self, messages: list[Message], refresh_system_prompt: str | None = None
    ) -> None:
        """Restores memory messages from a previous session, optionally updating system prompt."""
        if not messages:
            return
        restored = list(messages)
        if refresh_system_prompt is not None:
            self.system_prompt = refresh_system_prompt
            if restored and restored[0].role == "system":
                restored[0] = Message(role="system", content=refresh_system_prompt)
            else:
                restored.insert(0, Message(role="system", content=refresh_system_prompt))
        self.messages = restored
        self._calibrated_prompt_tokens = None
        self._calibrated_raw_tokens = None
        self._last_summary_msg = None

    def add_user(self, content: MessageContent) -> None:
        if isinstance(content, list):
            normalized = normalize_content_parts(content)
            self.messages.append(Message(role="user", content=normalized if normalized else ""))
        else:
            self.messages.append(Message(role="user", content=content or ""))

    def add_tool_images(
        self,
        images: Sequence[ContentPart],
        *,
        sources: Sequence[str] = (),
    ) -> None:
        """Appends tool-returned image blocks as a follow-up user message for OpenAI compatibility."""
        if not images:
            return
        label = (
            f"Image(s) returned by tool call(s): {', '.join(sources)}"
            if sources
            else "Image(s) returned by tool call:"
        )
        self.add_user(build_multimodal_content(label, images))

    def add_assistant(
        self,
        content: str,
        tool_calls: list[ToolCall] | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        self.messages.append(
            Message(
                role="assistant",
                content=content or "",
                tool_calls=tool_calls if tool_calls else None,
                extra_fields=dict(extra_fields) if extra_fields else None,
            )
        )

    def add_tool_result(self, result: ToolResult) -> None:
        self.messages.append(
            Message(
                role="tool",
                content=result.output,
                tool_call_id=result.call_id,
                raw_log_path=result.raw_log_path,
            )
        )

    def record_modified_file(self, path: str) -> None:
        """Records a file path modified during this session without mutating history."""
        self.modified_files.add(path)

    def raw_estimated_tokens(self) -> int:
        """Estimates tokens purely from in-memory message characters (~4 chars per token)."""
        return sum(_estimate_message_chars(m) for m in self.messages) // 4

    def calibrate_tokens(
        self, actual_prompt_tokens: int, baseline_raw_tokens: int | None = None
    ) -> None:
        """Calibrates token estimates against actual prompt_tokens reported by a provider."""
        if actual_prompt_tokens <= 0:
            return
        baseline = (
            baseline_raw_tokens if baseline_raw_tokens is not None else self.raw_estimated_tokens()
        )
        self._calibrated_prompt_tokens = int(actual_prompt_tokens)
        self._calibrated_raw_tokens = max(0, int(baseline))

    def estimated_tokens(self) -> int:
        """Returns calibrated token estimate when provider telemetry is available, else raw estimate."""
        raw_now = self.raw_estimated_tokens()
        if self._calibrated_prompt_tokens is None or self._calibrated_raw_tokens is None:
            return raw_now
        if self._calibrated_raw_tokens <= 0:
            return max(raw_now, self._calibrated_prompt_tokens)
        delta = raw_now - self._calibrated_raw_tokens
        if delta >= 0:
            return self._calibrated_prompt_tokens + delta
        return max(
            0,
            round(self._calibrated_prompt_tokens * (raw_now / self._calibrated_raw_tokens)),
        )

    def _effective_target_tokens(self) -> int:
        threshold_tokens = int(self.max_context_tokens * self.trigger_ratio)
        target_tokens = int(self.max_context_tokens * self.compaction_target_ratio)
        return min(target_tokens, threshold_tokens)

    def stats(self) -> dict[str, Any]:
        """Returns diagnostic metrics on memory and context budget."""
        tokens = self.estimated_tokens()
        pct = round((tokens / self.max_context_tokens) * 100, 1) if self.max_context_tokens else 0.0
        trigger_threshold = int(self.max_context_tokens * self.trigger_ratio)
        target_tokens = self._effective_target_tokens()
        return {
            "total_messages": len(self.messages),
            "estimated_tokens": tokens,
            "calibrated_prompt_tokens": self._calibrated_prompt_tokens,
            "max_context_tokens": self.max_context_tokens,
            "max_estimated_tokens": self.max_context_tokens,
            "trigger_ratio": self.trigger_ratio,
            "trigger_threshold_tokens": trigger_threshold,
            "compaction_target_ratio": self.compaction_target_ratio,
            "compaction_target_tokens": target_tokens,
            "tier1_compactions": self._tier1_compactions,
            "tier2_compactions": self._tier2_compactions,
            "last_compaction_tier": self._last_compaction_tier,
            "usage_pct": pct,
            "modified_files": sorted(self.modified_files),
            "by_role": {
                "system": sum(1 for m in self.messages if m.role == "system"),
                "user": sum(1 for m in self.messages if m.role == "user"),
                "assistant": sum(1 for m in self.messages if m.role == "assistant"),
                "tool": sum(1 for m in self.messages if m.role == "tool"),
            },
        }

    def _immutable_prefix_length(self) -> int:
        """Returns the length of the immutable leading [system?, initial_user?] prefix."""
        if not self.messages:
            return 0
        if self.messages[0].role == "system":
            if len(self.messages) > 1 and self.messages[1].role == "user":
                return 2
            return 1
        if self.messages[0].role == "user":
            return 1
        return 0

    def _prune_message_reasoning(self, msg: Message) -> bool:
        """Strips thinking tags and provider reasoning extra_fields from an assistant message."""
        if msg.role != "assistant":
            return False
        changed = False
        if isinstance(msg.content, str):
            if "<think>" in msg.content or "<thinking>" in msg.content:
                cleaned = _strip_thinking_tags(msg.content)
                if cleaned != msg.content.strip():
                    if cleaned:
                        msg.content = cleaned
                    elif msg.tool_calls:
                        msg.content = ""
                    else:
                        msg.content = "[Reasoning stream collapsed to conserve context window]"
                    changed = True
        elif isinstance(msg.content, list):
            new_parts: list[ContentPart] = []
            for part in msg.content:
                if (
                    isinstance(part, dict)
                    and part.get("type", "text") == "text"
                    and isinstance(part.get("text"), str)
                    and ("<think>" in part["text"] or "<thinking>" in part["text"])
                ):
                    cleaned = _strip_thinking_tags(part["text"])
                    if cleaned != part["text"].strip():
                        changed = True
                        if cleaned:
                            new_parts.append({**part, "text": cleaned})
                        continue
                new_parts.append(part)
            if changed:
                msg.content = (
                    new_parts
                    if new_parts
                    else (
                        ""
                        if msg.tool_calls
                        else "[Reasoning stream collapsed to conserve context window]"
                    )
                )
        if msg.extra_fields:
            for key in ASSISTANT_EXTRA_KEYS:
                if key in msg.extra_fields:
                    msg.extra_fields.pop(key)
                    changed = True
            if not msg.extra_fields:
                msg.extra_fields = None
        return changed

    def _prune_stale_reasoning(self, messages: list[Message]) -> bool:
        """Prunes reasoning payloads from older retained assistant turns."""
        last_assistant_idx: int | None = None
        last_user_idx: int | None = None
        for idx, msg in enumerate(messages):
            if msg.role == "assistant":
                last_assistant_idx = idx
            elif msg.role == "user" and not _is_attached_tool_image_followup(messages, idx):
                last_user_idx = idx

        if last_assistant_idx is None:
            return False

        changed = False
        for idx, msg in enumerate(messages):
            if msg.role != "assistant":
                continue
            is_stale = idx < last_assistant_idx or (
                last_user_idx is not None and idx < last_user_idx
            )
            if is_stale and self._prune_message_reasoning(msg):
                changed = True
        return changed

    def _is_existing_compaction_marker(self, msg: Message) -> bool:
        return (
            _is_compaction_summary(msg)
            or _is_compaction_bridge(msg)
            or (self._last_summary_msg is not None and msg is self._last_summary_msg)
        )

    def _soft_prune_tool_outputs(self, messages: Sequence[Message]) -> bool:
        """Tier 1 soft-pruning: replaces large older tool outputs with compact tombstones."""
        changed = False
        for msg in messages:
            if msg.role != "tool" or _is_tool_tombstone(msg):
                continue
            orig_chars = _estimate_content_chars(msg.content)
            if orig_chars < self.soft_prune_min_chars:
                continue
            tombstone = _build_tool_tombstone(msg.content, msg.raw_log_path)
            if len(tombstone) < orig_chars:
                msg.content = tombstone
                changed = True
        return changed

    def _build_compaction_summary(self, compacted_slice: Sequence[Message]) -> Message:
        """Delegates Tier 2 middle-turn collapse to the configured ``Compactor``."""
        filtered_slice = [m for m in compacted_slice if not _is_compaction_bridge(m)]
        summary = self.compactor.compact(
            filtered_slice,
            modified_files=sorted(self.modified_files),
            max_context_tokens=self.max_context_tokens,
        )
        if not isinstance(summary, Message):
            raise TypeError(
                f"Compactor.compact() must return a Message, got {type(summary).__name__}."
            )
        if summary.role not in ("user", "assistant"):
            raise ValueError(
                "Compactor.compact() must return a 'user' or 'assistant' Message, "
                f"got role={summary.role!r}."
            )
        return summary

    def compact_if_needed(self, force: bool = False) -> bool:
        """Compacts older turns progressively at a clean boundary if context exceeds budget or force=True.

        Two-tier progressive strategy:
        - **Tier 1 (soft prune)**: Prunes stale reasoning blocks/fields and replaces large tool
          outputs outside the recent working window with compact tombstones preserving
          ``raw_log_path`` pointers, keeping assistant reasoning/plans and recent turns intact.
          If token usage drops to or below ``compaction_target_ratio``, compaction stops here.
        - **Tier 2 (middle collapse)**: When Tier 1 does not bring token usage below the target
          ratio (or when ``force=True`` with middle compaction work), collapses middle turns via
          the configured ``Compactor`` and inserts the summary with adjacent-role hygiene so
          strict chat APIs never receive consecutive ``user`` or ``assistant`` messages.

        Preserves:
        1. Immutable leading prefix (system prompt and initial user task prompt).
        2. The most recent ``keep_recent_turns`` messages without splitting tool-call pairs.

        Returns:
            True if Tier 1 soft-pruning or Tier 2 middle-collapse modified memory, False otherwise.
        """
        threshold_tokens = int(self.max_context_tokens * self.trigger_ratio)
        if not force and self.estimated_tokens() <= threshold_tokens:
            return False

        prefix_len = self._immutable_prefix_length()
        keep = max(0, self.keep_recent_turns)
        split_idx = len(self.messages) - keep
        while (
            split_idx > prefix_len
            and split_idx < len(self.messages)
            and self.messages[split_idx].role == "tool"
        ):
            split_idx -= 1

        if split_idx <= prefix_len:
            pruned = self._prune_stale_reasoning(self.messages[prefix_len:])
            if pruned:
                self._tier1_compactions += 1
                self._last_compaction_tier = 1
            return pruned

        prefix = list(self.messages[:prefix_len])
        middle_slice = self.messages[prefix_len:split_idx]
        recent_slice = list(self.messages[split_idx:])

        has_compaction_work = any(not self._is_existing_compaction_marker(m) for m in middle_slice)

        if not force:
            orig_tool_contents = [(msg, msg.content) for msg in middle_slice if msg.role == "tool"]
            orig_assistant_states = [
                (
                    msg,
                    copy.deepcopy(msg.content),
                    copy.deepcopy(msg.extra_fields) if msg.extra_fields is not None else None,
                )
                for msg in self.messages[prefix_len:]
                if msg.role == "assistant"
            ]
            reasoning_pruned = self._prune_stale_reasoning(self.messages[prefix_len:])
            tools_pruned = self._soft_prune_tool_outputs(middle_slice)
            tier1_changed = reasoning_pruned or tools_pruned

            if self.estimated_tokens() <= self._effective_target_tokens():
                if tier1_changed:
                    self._tier1_compactions += 1
                    self._last_compaction_tier = 1
                return tier1_changed

            if not has_compaction_work:
                if tier1_changed:
                    self._tier1_compactions += 1
                    self._last_compaction_tier = 1
                return tier1_changed

            # Restore pre-Tier-1 tool outputs and pruned assistant state so Tier 2 summarizes
            # full turns and leaves memory unchanged if the compactor fails.
            for msg, orig_content in orig_tool_contents:
                msg.content = orig_content
            for msg, orig_content, orig_extra_fields in orig_assistant_states:
                msg.content = orig_content
                msg.extra_fields = orig_extra_fields
        elif not has_compaction_work:
            pruned = self._prune_stale_reasoning(recent_slice)
            if pruned:
                self._tier1_compactions += 1
                self._last_compaction_tier = 1
            return pruned

        summary_msg = self._build_compaction_summary(middle_slice)
        self._prune_stale_reasoning(recent_slice)
        placed = _place_compaction_summary(prefix, summary_msg, recent_slice)
        inserted_summary = next(
            (m for m in placed if not _is_compaction_bridge(m)),
            summary_msg,
        )
        self._last_summary_msg = inserted_summary
        self._tier2_compactions += 1
        self._last_compaction_tier = 2
        self.messages = [*prefix, *placed, *recent_slice]
        return True

    def reset(self, new_instruction: str = "") -> None:
        """Resets the conversation history while preserving the system instructions."""
        self.messages.clear()
        self.modified_files.clear()
        self._calibrated_prompt_tokens = None
        self._calibrated_raw_tokens = None
        self._last_summary_msg = None
        self._last_compaction_tier = None
        self._tier1_compactions = 0
        self._tier2_compactions = 0
        self._init(self.system_prompt, new_instruction)

    def drop_incomplete_tool_turn(self) -> int:
        """Removes a trailing assistant turn whose tool results were never recorded.

        Only scans backward through trailing ``tool`` messages (and any attached
        tool-image follow-up ``user`` messages) to reach the immediately preceding
        ``assistant(tool_calls=...)`` turn. Never scans past an intervening normal
        ``user`` prompt or non-tool ``assistant`` turn, so later completed turns
        are never wiped. Returns the number of messages removed.
        """
        idx = len(self.messages) - 1
        while idx >= 0:
            msg = self.messages[idx]
            if msg.role == "tool":
                idx -= 1
                continue
            if _is_attached_tool_image_followup(self.messages, idx):
                idx -= 1
                continue
            if msg.role == "assistant" and msg.tool_calls:
                answered = {m.tool_call_id for m in self.messages[idx + 1 :] if m.role == "tool"}
                expected = {tc.id for tc in msg.tool_calls}
                if expected <= answered:
                    return 0
                removed = len(self.messages) - idx
                del self.messages[idx:]
                return removed
            return 0
        return 0

    def get_messages(self) -> list[Message]:
        return list(self.messages)


def format_compact_num(n: int | float | None) -> str:
    """Formats an integer or float count concisely using 'k' and 'M' suffixes.

    Examples:
        0 -> '0'
        500 -> '500'
        1000 -> '1k'
        1420 -> '1.4k'
        8000 -> '8k'
        128000 -> '128k'
        1000000 -> '1M'
        1500000 -> '1.5M'
    """
    if n is None:
        return "0"
    try:
        val = float(n)
    except (TypeError, ValueError):
        return str(n)
    if abs(val) >= 999_950:
        scaled = round(val / 1_000_000, 1)
        return f"{scaled:g}M"
    if abs(val) >= 999.5:
        scaled = round(val / 1_000, 1)
        return f"{scaled:g}k"
    return str(int(val)) if isinstance(n, int) or val.is_integer() else f"{val:.1f}"
