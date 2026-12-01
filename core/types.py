from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_timestamp() -> str:
    """Returns the current UTC time as an ISO-8601 string with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


ASSISTANT_EXTRA_KEYS: tuple[str, ...] = ("reasoning_content", "reasoning", "reasoning_details")

STREAM_TEXT = "text"
STREAM_REASONING = "reasoning"
STREAM_TOOL_CALL = "tool_call"
STREAM_USAGE = "usage"
STREAM_DONE = "done"

DOOM_LOOP = "doom_loop"
HOOK_BLOCKED = "hook_blocked"

PERMISSION_MODES: frozenset[str] = frozenset({"auto", "ask", "read-only"})
_PERMISSION_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "ask": "ask",
    "read-only": "read-only",
    "readonly": "read-only",
    "read_only": "read-only",
    "ro": "read-only",
}


def normalize_permission_mode(mode: str | None) -> str:
    """Normalizes a permission mode to ``'auto'``, ``'ask'``, or ``'read-only'``."""
    if mode is None:
        return "auto"
    val = str(mode).strip().lower()
    if not val:
        return "auto"
    canonical = _PERMISSION_MODE_ALIASES.get(val)
    if canonical is not None:
        return canonical
    raise ValueError(
        f"Unsupported permission_mode: '{mode}'. Valid options: 'auto', 'ask', 'read-only'."
    )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True)
class StreamEvent:
    """One incremental event emitted while streaming a model generation step."""

    kind: str  # "text" | "reasoning" | "tool_call" | "usage" | "done"
    text: str = ""
    tool_index: int | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    arguments_delta: str = ""
    usage: dict[str, Any] | None = None


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None
    raw_log_path: str | None = None
    extra_fields: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role, "content": self.content or ""}
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            calls_list: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                call_data: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            json.dumps(tc.arguments)
                            if isinstance(tc.arguments, dict)
                            else str(tc.arguments or "{}")
                        ),
                    },
                }
                if tc.extra_content:
                    call_data["extra_content"] = tc.extra_content
                calls_list.append(call_data)
            data["tool_calls"] = calls_list
        if self.extra_fields:
            for key, value in self.extra_fields.items():
                if key not in data and value is not None:
                    data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        role = data.get("role", "user")
        content = data.get("content", "")
        tool_call_id = data.get("tool_call_id")
        raw_log_path = data.get("raw_log_path")
        tool_calls: list[ToolCall] | None = None
        raw_calls = data.get("tool_calls")
        if raw_calls and isinstance(raw_calls, list):
            tool_calls = []
            for tc in raw_calls:
                if isinstance(tc, dict):
                    cid = tc.get("id", "")
                    fn = tc.get("function") or {}
                    name = fn.get("name") or tc.get("name", "")
                    raw_args = fn.get("arguments") or tc.get("arguments") or {}
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                        except Exception:
                            args = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    tool_calls.append(
                        ToolCall(
                            id=cid,
                            name=name,
                            arguments=args,
                            extra_content=tc.get("extra_content"),
                        )
                    )
        raw_extra = data.get("extra_fields")
        extra_fields: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        for key in ASSISTANT_EXTRA_KEYS:
            if key in data and data[key] is not None:
                extra_fields[key] = data[key]
        return cls(
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            tool_calls=tool_calls,
            raw_log_path=raw_log_path,
            extra_fields=extra_fields or None,
        )


@dataclass
class ToolResult:
    call_id: str
    output: str
    exit_code: int = 0
    was_truncated: bool = False
    raw_log_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "output": self.output,
            "exit_code": self.exit_code,
            "was_truncated": self.was_truncated,
            "raw_log_path": self.raw_log_path,
        }


@dataclass
class Task:
    id: str
    instruction: str
    system_prompt: str | None = None
    initial_files: dict[str, str] = field(default_factory=dict)
    max_steps: int = 15
    timeout_seconds: float = 60.0
    docker_image: str | None = None
    init_workdir: str | None = None
    require_finish_tool: bool = False
    docker_network: str | None = None
    allow_network_tools: bool = True
    bash_timeout: float | None = None


@dataclass
class StepTrace:
    step_index: int
    prompt_messages: list[dict[str, Any]]
    model_response: dict[str, Any]
    tool_results: list[dict[str, Any]]
    compaction_applied: bool = False
    duration_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    stop_detail: str | None = None
    timestamp: str = field(default_factory=utc_timestamp)


@dataclass
class EvalResult:
    passed: bool
    score: float
    feedback: str


@dataclass
class RunResult:
    task_id: str
    passed: bool
    score: float
    total_steps: int
    duration_s: float
    finish_reason: str  # "completed" | "max_steps_exceeded" | "timeout" | "error" | "interrupted" | "rate_limited" | "doom_loop" | "hook_blocked"
    trace_path: str
    workspace_path: str
    eval_result: EvalResult | None = None
    patch_path: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cache_hit_rate_pct: float = 0.0
    rate_limit_wait_s: float = 0.0
