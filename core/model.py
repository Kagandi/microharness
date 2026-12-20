from __future__ import annotations

import copy
import http.client
import itertools
import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from core import config
from core.auth import get_signer
from core.defaults import load_defaults
from core.http_transport import DEFAULT_CANCEL_POLL_INTERVAL_S, open_http_request
from core.protocols import (
    AssistantMetadataModel,
    CacheAwareModel,
    CancellableModel,
    ContextWindowAwareModel,
    DeadlineAwareModel,
    EndpointAwareModel,
    Model,
    ModelCancelledError,
    NamedModel,
    ProviderAwareModel,
    RateLimitAwareModel,
    ReasoningAwareModel,
    ResettableModel,
    StreamCallback,
    StreamingModel,
    UsageReportingModel,
)
from core.providers import (
    build_model_from_spec,
    deep_merge_dicts,
    find_provider_by_endpoint,
    get_available_models_from_config,
    load_builtin_providers,
    load_provider_registry,
    resolve_provider,
    seed_user_providers,
)
from core.types import (
    ASSISTANT_EXTRA_KEYS,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_USAGE,
    ContentPart,
    Message,
    StreamEvent,
    ToolCall,
    extract_text,
    has_image_parts,
    is_image_part,
    normalize_content_parts,
    render_content_text,
)
from core.usage import UsageTelemetry


class RateLimitError(RuntimeError):
    """Raised when a provider returns HTTP 429, or 402 when the account is out of credit."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class NonRetryableModelError(RuntimeError):
    """Raised when the model API returns a permanent HTTP 4xx client error."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# 402 means "pay before we serve you", so it never warrants a retry. 429 is a
# throttle: worth waiting out, using the delay the server asked for when it sent one.
RATE_LIMIT_STATUS = 429
PAYMENT_REQUIRED_STATUS = 402
TRANSIENT_STATUS: frozenset[int] = frozenset({500, 502, 503, 504})


_DEFAULTS = load_defaults()


@dataclass(frozen=True)
class RetryPolicy:
    """How many attempts to make and how long to wait between them."""

    max_attempts: int = int(_DEFAULTS["http_retry_max_attempts"])
    base_delay: float = float(_DEFAULTS["http_retry_base_delay"])
    max_delay: float = float(_DEFAULTS["http_retry_max_delay"])

    def backoff(self, attempt: int) -> float:
        """Exponential backoff for ``attempt`` (0-based), capped at ``max_delay``."""
        return min(self.base_delay * (2**attempt), self.max_delay)

    def can_retry(self, attempt: int) -> bool:
        return attempt < self.max_attempts - 1


def extract_retry_delay(headers: Any) -> float | None:
    """Reads how long a provider asked us to wait, from its standard headers.

    Honours ``Retry-After`` (seconds) and ``X-RateLimit-Reset`` (an epoch stamp,
    in seconds or milliseconds). Returns ``None`` when the provider sent neither,
    in which case the caller falls back to its own backoff. Error bodies are not
    parsed: a provider that only reports its delay there still recovers, just with
    backoff rather than the exact figure.
    """
    if not headers:
        return None
    try:
        retry_after = float(headers.get("Retry-After"))
        if retry_after >= 0:
            return retry_after
    except (TypeError, ValueError):
        pass

    reset = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
    try:
        stamp = float(reset)
    except (TypeError, ValueError):
        return None
    if stamp > 1e11:  # milliseconds, not seconds
        stamp /= 1000.0
    return max(0.0, stamp - time.time())


__all__ = [
    "AssistantMetadataModel",
    "CacheAwareModel",
    "CancellableModel",
    "ContextWindowAwareModel",
    "DeadlineAwareModel",
    "EndpointAwareModel",
    "HttpChatModel",
    "MockModel",
    "Model",
    "ModelCancelledError",
    "NamedModel",
    "NonRetryableModelError",
    "ProviderAwareModel",
    "RateLimitAwareModel",
    "RateLimitError",
    "ReasoningAwareModel",
    "ResettableModel",
    "RetryPolicy",
    "StreamCallback",
    "StreamEvent",
    "StreamingModel",
    "UsageReportingModel",
    "build_model_from_spec",
    "extract_retry_delay",
    "find_provider_by_endpoint",
    "get_available_models_from_config",
    "iter_sse_data",
    "load_builtin_providers",
    "load_provider_registry",
    "normalize_cache_ttl",
    "normalize_reasoning_effort",
    "resolve_provider",
    "seed_user_providers",
    "strip_json_comments",
]


# Cache TTL and reasoning effort normalization live in core/config.py so the
# harness cascade and the model clients share one validation path. Re-exported
# here because they are part of the model-facing surface.
normalize_cache_ttl = config.normalize_cache_ttl
normalize_reasoning_effort = config.normalize_reasoning_effort
strip_json_comments = config.strip_json_comments


_MODEL_METADATA_TIMEOUT_S: float = float(_DEFAULTS["model_metadata_timeout"])
DEFAULT_MODEL_TIMEOUT_S: float = float(_DEFAULTS["model_timeout"])
DEFAULT_CACHE_MAX_BREAKPOINTS: int = int(_DEFAULTS["cache_max_breakpoints"])
DEFAULT_CACHE_ROLLING_BREAKPOINTS: int = int(_DEFAULTS["cache_rolling_breakpoints"])
DEFAULT_OPENAI_BREAKPOINT_ROLLING_BREAKPOINTS: int = int(
    _DEFAULTS["openai_breakpoint_rolling_breakpoints"]
)
DEFAULT_STREAM_NO_TOOL_MAX_CHARS: int = int(_DEFAULTS["stream_no_tool_max_chars"])
DEFAULT_STREAM_REPETITION_MIN_CHARS: int = int(_DEFAULTS["stream_repetition_min_chars"])
DEFAULT_STREAM_REPETITION_WINDOW_CHARS: int = int(_DEFAULTS["stream_repetition_window_chars"])
DEFAULT_STREAM_REPETITION_NGRAM_WORDS: int = int(_DEFAULTS["stream_repetition_ngram_words"])
DEFAULT_STREAM_REPETITION_NGRAM_CHARS: int = int(_DEFAULTS["stream_repetition_ngram_chars"])
DEFAULT_STREAM_REPETITION_MAX_UNIQUE_RATIO: float = float(
    _DEFAULTS["stream_repetition_max_unique_ratio"]
)
_REPETITION_CHECK_INTERVAL_CHARS: int = int(_DEFAULTS["stream_repetition_check_interval_chars"])
_CONTEXT_WINDOW_KEYS: tuple[str, ...] = (
    "max_model_len",
    "context_length",
    "context_window",
    "max_context_length",
    "max_context_tokens",
    "max_input_tokens",
    "input_token_limit",
)


def _strict_positive_int(value: Any) -> int | None:
    """Returns ``value`` only when it is a genuine positive int (never bool/float/str)."""
    return value if type(value) is int and value > 0 else None


def _strict_non_negative_int(value: Any) -> int | None:
    """Returns ``value`` only when it is a genuine non-negative int (never bool/float/str)."""
    return value if type(value) is int and value >= 0 else None


def _anthropic_cache_control(cache_ttl: str) -> dict[str, Any]:
    """Builds an Anthropic ephemeral ``cache_control`` block for ``cache_ttl``."""
    ctrl: dict[str, Any] = {"type": "ephemeral"}
    if cache_ttl == "1h":
        ctrl["ttl"] = "1h"
    return ctrl


def _is_openai_message_cacheable(msg_dict: dict[str, Any]) -> bool:
    """True when ``msg_dict`` contains a non-empty text block eligible for a cache marker."""
    content = msg_dict.get("content")
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and part.get("type", "text") == "text"
            and isinstance(part.get("text"), str)
            and bool(part["text"])
            for part in content
        )
    return False


def _apply_openai_message_cache_marker(
    msg_dict: dict[str, Any],
    marker_key: str,
    marker_value: dict[str, Any],
    *,
    allow_list_content: bool = True,
) -> bool:
    """Attaches a prompt-cache marker to the last non-empty text block of ``msg_dict``.

    Returns True when a marker was placed, False if no eligible text block exists.
    Always copies list content so caller-owned structures are never mutated.
    """
    curr_content = msg_dict.get("content")
    if isinstance(curr_content, str):
        if not curr_content:
            return False
        msg_dict["content"] = [
            {
                "type": "text",
                "text": curr_content,
                marker_key: dict(marker_value),
            }
        ]
        return True
    if allow_list_content and isinstance(curr_content, list) and curr_content:
        target_idx: int | None = None
        for idx in range(len(curr_content) - 1, -1, -1):
            part = curr_content[idx]
            if (
                isinstance(part, dict)
                and part.get("type", "text") == "text"
                and isinstance(part.get("text"), str)
                and part["text"]
            ):
                target_idx = idx
                break
        if target_idx is None:
            return False
        cached_parts = copy.deepcopy(curr_content)
        cached_parts[target_idx][marker_key] = dict(marker_value)
        msg_dict["content"] = cached_parts
        return True
    return False


def _select_rolling_message_indices(
    formatted_messages: list[dict[str, Any]],
    budget: int,
    *,
    is_cacheable: Callable[[dict[str, Any]], bool],
) -> list[int]:
    """Selects up to ``budget`` rolling conversation breakpoint indices.

    Each contiguous non-assistant input run (``user``/``tool`` messages,
    excluding ``system``) contributes its last cacheable message as a turn
    boundary. If the conversation ends on a cacheable ``assistant`` message,
    that tail is also included. Returns at most the last ``budget`` indices
    in ascending order.
    """
    if budget <= 0 or not formatted_messages:
        return []

    candidates: list[int] = []
    run_last_cacheable: int | None = None
    in_input_run = False

    for idx, msg in enumerate(formatted_messages):
        role = msg.get("role")
        if role == "system":
            continue
        if role == "assistant":
            if in_input_run and run_last_cacheable is not None:
                candidates.append(run_last_cacheable)
            run_last_cacheable = None
            in_input_run = False
        else:
            in_input_run = True
            if is_cacheable(msg):
                run_last_cacheable = idx

    if in_input_run and run_last_cacheable is not None:
        candidates.append(run_last_cacheable)
    elif formatted_messages[-1].get("role") == "assistant" and is_cacheable(formatted_messages[-1]):
        candidates.append(len(formatted_messages) - 1)

    return candidates[-budget:]


def _extract_context_window(entry: Any) -> int | None:
    """Extracts a context window size from an OpenAI/OpenRouter/oMLX model metadata item."""
    if not isinstance(entry, dict):
        return None
    for key in _CONTEXT_WINDOW_KEYS:
        hit = _strict_positive_int(entry.get(key))
        if hit is not None:
            return hit
    top_provider = entry.get("top_provider")
    if isinstance(top_provider, dict):
        for key in ("context_length", "max_model_len", "context_window"):
            hit = _strict_positive_int(top_provider.get(key))
            if hit is not None:
                return hit
    return None


def _tail_from_parts(parts: list[str], limit: int) -> str:
    """Collects at most the trailing ``limit`` characters from ``parts`` without joining all history."""
    if not parts or limit <= 0:
        return ""
    collected: list[str] = []
    remaining = limit
    for chunk in reversed(parts):
        if len(chunk) >= remaining:
            collected.append(chunk[-remaining:])
            break
        collected.append(chunk)
        remaining -= len(chunk)
    collected.reverse()
    return "".join(collected)


def _is_repetitive_tail(
    tail: str,
    *,
    ngram_words: int = DEFAULT_STREAM_REPETITION_NGRAM_WORDS,
    ngram_chars: int = DEFAULT_STREAM_REPETITION_NGRAM_CHARS,
    max_unique_ratio: float = DEFAULT_STREAM_REPETITION_MAX_UNIQUE_RATIO,
) -> bool:
    """Returns True when a streamed tail collapses into repetitive word or character loops."""
    words = tail.split()
    if len(words) >= ngram_words * 8:
        shingles = [tuple(words[i : i + ngram_words]) for i in range(len(words) - ngram_words + 1)]
        if (len(set(shingles)) / len(shingles)) <= max_unique_ratio:
            return True
    compact = "".join(words)
    if len(compact) >= ngram_chars * 4:
        stride = max(1, ngram_chars // 6)
        grams = [
            compact[i : i + ngram_chars] for i in range(0, len(compact) - ngram_chars + 1, stride)
        ]
        if grams and (len(set(grams)) / len(grams)) <= max_unique_ratio:
            return True
    return False


def iter_sse_data(
    lines: Iterable[bytes | str],
    *,
    on_line: Callable[[], None] | None = None,
) -> Iterator[str]:
    """Yields JSON/text payloads from an OpenAI-compatible Server-Sent Events stream.

    Invokes ``on_line`` on every incoming line (including keepalive comments and
    blank delimiters) so cooperative cancellation and deadlines can abort a
    stalled or slow stream promptly. Stops immediately when ``[DONE]`` arrives.
    """
    data_lines: list[str] = []
    for raw_item in lines:
        if on_line is not None:
            on_line()
        raw_str = (
            raw_item.decode("utf-8", errors="replace")
            if isinstance(raw_item, (bytes, bytearray))
            else str(raw_item)
        )
        line = raw_str.rstrip("\r\n")
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                if payload.strip() == "[DONE]":
                    return
                yield payload
            continue
        if line.startswith(":"):
            continue
        field_name, sep, value = line.partition(":")
        if not sep:
            field_name, value = line, ""
        elif value.startswith(" "):
            value = value[1:]
        if field_name == "data":
            data_lines.append(value)

    if data_lines:
        payload = "\n".join(data_lines)
        if payload.strip() != "[DONE]":
            yield payload


def _merge_reasoning_details(acc: list[Any], incoming: list[Any]) -> str:
    """Merges incremental ``reasoning_details`` entries in-place and returns new text."""
    extracted: list[str] = []
    for item in incoming:
        if not isinstance(item, dict):
            acc.append(item)
            continue

        for text_key in ("text", "summary"):
            text_val = item.get(text_key)
            if isinstance(text_val, str) and text_val:
                extracted.append(text_val)

        item_type = item.get("type")
        existing: dict[str, Any] | None = None
        if "index" in item and item["index"] is not None:
            target_idx = item["index"]
            for candidate in acc:
                if not isinstance(candidate, dict):
                    continue
                if candidate.get("index") == target_idx and (
                    item_type is None
                    or candidate.get("type") is None
                    or candidate.get("type") == item_type
                ):
                    existing = candidate
                    break
        elif "id" in item and item["id"] is not None:
            target_id = item["id"]
            for candidate in acc:
                if not isinstance(candidate, dict):
                    continue
                if candidate.get("id") == target_id and (
                    item_type is None
                    or candidate.get("type") is None
                    or candidate.get("type") == item_type
                ):
                    existing = candidate
                    break
        elif (
            acc
            and isinstance(acc[-1], dict)
            and acc[-1].get("type") == item_type
            and item_type in ("reasoning.text", "reasoning.summary")
            and "index" not in acc[-1]
            and "id" not in acc[-1]
        ):
            existing = acc[-1]

        if existing is None:
            acc.append(copy.deepcopy(item))
            continue

        for key, val in item.items():
            if key in ("text", "summary"):
                if isinstance(val, str):
                    prev = existing.get(key)
                    if prev is None or isinstance(prev, str):
                        existing[key] = (prev or "") + val
            elif key == "data":
                if isinstance(val, str) and val:
                    prev = existing.get("data")
                    if not prev:
                        existing["data"] = val
                    elif isinstance(prev, str) and prev != val and "index" in item:
                        existing["data"] = prev + val
            elif val is not None:
                existing[key] = copy.deepcopy(val)

    return "".join(extracted)


def _extract_reasoning_display(extra_fields: dict[str, Any]) -> str:
    """Extracts human-readable reasoning text from opaque assistant replay fields."""
    rc = extra_fields.get("reasoning_content")
    if isinstance(rc, str) and rc:
        return rc
    r = extra_fields.get("reasoning")
    if isinstance(r, str) and r:
        return r
    rd = extra_fields.get("reasoning_details")
    if isinstance(rd, list):
        parts: list[str] = []
        for item in rd:
            if not isinstance(item, dict):
                continue
            for key in ("text", "summary"):
                val = item.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
        return "".join(parts)
    return ""


_STREAM_REJECTION_HINTS: tuple[str, ...] = (
    "stream",
    "stream_options",
    "include_usage",
    "unknown",
    "unrecognized",
    "unsupported",
    "extra",
    "additional",
)


def _is_stream_rejection_candidate(status_code: int | None, body: str) -> bool:
    """True when an HTTP error plausibly rejects streaming or ``stream_options``."""
    if status_code == 501:
        return True
    if status_code not in (400, 422):
        return False
    lowered = (body or "").lower()
    return any(hint in lowered for hint in _STREAM_REJECTION_HINTS)


def _is_explicit_stream_rejection(status_code: int | None, body: str) -> bool:
    """True when an HTTP rejection explicitly rejects ``stream: true`` rather than ``stream_options``."""
    if status_code == 501:
        return True
    lowered = (body or "").lower()
    if "stream_options" in lowered or "include_usage" in lowered:
        return False
    return "stream" in lowered


class _StreamRejectedError(RuntimeError):
    """Internal sentinel raised when an endpoint rejects a streaming request."""

    def __init__(
        self,
        status_code: int,
        body: str,
        original: Exception,
        *,
        emitted_any: bool = False,
    ):
        super().__init__(str(original))
        self.status_code = status_code
        self.body = body
        self.original = original
        self.emitted_any = emitted_any


@dataclass
class _StreamAccumulator:
    """Mutable per-attempt SSE accumulation state across chunks."""

    content_parts: list[str] = field(default_factory=list)
    reasoning_content_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    reasoning_opaque: Any = None
    reasoning_details: list[Any] = field(default_factory=list)
    tool_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    tool_id_to_index: dict[str, int] = field(default_factory=dict)
    last_usage: dict[str, Any] | None = None
    emitted_any: bool = False
    has_tools: bool = False
    content_chars: int = 0
    reasoning_chars: int = 0
    last_rep_check_chars: int = 0
    runaway_abort_reason: str | None = None
    finish_reason: str | None = None

    @property
    def has_content_or_tools(self) -> bool:
        return bool(self.content_parts or self.tool_calls)


class HttpChatModel(UsageTelemetry):
    """A generic HTTP model client for any OpenAI-compatible completions endpoint.

    Accepts either:
    - A base URL (e.g. 'https://openrouter.ai/api/v1' or 'http://localhost:11434/v1')
    - A full endpoint URL (e.g. 'https://openrouter.ai/api/v1/chat/completions')

    Works identically with OpenRouter, Ollama, vLLM, LM Studio, etc.
    Supports on-the-fly prompt caching TTL control ('5m' standard ephemeral or '1h' extended beta).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = DEFAULT_MODEL_TIMEOUT_S,
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_format: str | None = None,
        cache_strategy: str | None = None,
        cache_max_breakpoints: int | None = None,
        cache_rolling_breakpoints: int | None = None,
        session_affinity_header: str | None = None,
        session_id: str | None = None,
        provider_options: dict[str, Any] | None = None,
        provider_options_key: str | None = None,
        deadline: float | None = None,
        provider: str | None = None,
        retry: RetryPolicy | None = None,
        auth_scheme: str = "bearer",
        auth_options: dict[str, Any] | None = None,
        auth_secrets: dict[str, Any] | None = None,
        supports_streaming: bool | None = None,
        supports_stream_usage: bool | None = None,
        supports_vision: bool | None = None,
        max_completion_tokens: int | None = None,
        stream_no_tool_max_chars: int = DEFAULT_STREAM_NO_TOOL_MAX_CHARS,
        stream_repetition_min_chars: int = DEFAULT_STREAM_REPETITION_MIN_CHARS,
        stream_repetition_window_chars: int = DEFAULT_STREAM_REPETITION_WINDOW_CHARS,
        stream_repetition_ngram_words: int = DEFAULT_STREAM_REPETITION_NGRAM_WORDS,
        stream_repetition_ngram_chars: int = DEFAULT_STREAM_REPETITION_NGRAM_CHARS,
        stream_repetition_max_unique_ratio: float = DEFAULT_STREAM_REPETITION_MAX_UNIQUE_RATIO,
    ):
        clean_url = base_url.rstrip("/")
        # Automatically handle both base URL and full /chat/completions URL
        if not clean_url.endswith("/chat/completions"):
            self.endpoint = f"{clean_url}/chat/completions"
        else:
            self.endpoint = clean_url

        # Declarative defaults from registry if capability flags are not explicitly passed
        prov_name, profile = find_provider_by_endpoint(load_builtin_providers(), clean_url)
        default_headers = dict(profile.get("headers") or {})
        default_reasoning_format = profile.get("reasoning_format", "standard")
        default_cache_strategy = profile.get("cache_strategy", "implicit")
        default_affinity_header = profile.get("session_affinity_header")
        default_provider_options = (
            profile.get("provider_options")
            if isinstance(profile.get("provider_options"), dict)
            else None
        )
        default_provider_options_key = profile.get("provider_options_key")

        self.provider = provider or prov_name
        self.model = model
        self.api_key = api_key
        self.auth_scheme = (auth_scheme or "bearer").lower()
        self.auth_options = dict(auth_options or {})
        self.auth_secrets = dict(auth_secrets or {})
        # Merge declarative profile headers with explicitly passed headers (explicit wins)
        self.extra_headers = {**default_headers, **(headers or {})}
        self.timeout = timeout
        self.deadline = deadline
        self.retry = retry or RetryPolicy()
        self.total_rate_limit_wait_s: float = 0.0
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self.reasoning_format = (reasoning_format or default_reasoning_format).lower()
        self.cache_strategy = (cache_strategy or default_cache_strategy).lower()
        strategy_matches_profile = (
            cache_strategy is None or self.cache_strategy == str(default_cache_strategy).lower()
        )
        raw_max_bp = (
            cache_max_breakpoints
            if cache_max_breakpoints is not None
            else (profile.get("cache_max_breakpoints") if strategy_matches_profile else None)
        )
        if raw_max_bp is None:
            self.cache_max_breakpoints: int = DEFAULT_CACHE_MAX_BREAKPOINTS
        else:
            parsed_max_bp = _strict_non_negative_int(raw_max_bp)
            if parsed_max_bp is None:
                raise ValueError(
                    f"Unsupported cache_max_breakpoints: {raw_max_bp!r}. Must be an integer >= 0."
                )
            self.cache_max_breakpoints = parsed_max_bp

        raw_rolling_bp = (
            cache_rolling_breakpoints
            if cache_rolling_breakpoints is not None
            else (profile.get("cache_rolling_breakpoints") if strategy_matches_profile else None)
        )
        if raw_rolling_bp is None:
            if self.cache_strategy == "anthropic_block":
                self.cache_rolling_breakpoints: int = DEFAULT_CACHE_ROLLING_BREAKPOINTS
            elif self.cache_strategy == "openai_breakpoint":
                self.cache_rolling_breakpoints = DEFAULT_OPENAI_BREAKPOINT_ROLLING_BREAKPOINTS
            else:
                self.cache_rolling_breakpoints = 0
        else:
            parsed_rolling_bp = _strict_non_negative_int(raw_rolling_bp)
            if parsed_rolling_bp is None:
                raise ValueError(
                    f"Unsupported cache_rolling_breakpoints: {raw_rolling_bp!r}. "
                    "Must be an integer >= 0."
                )
            self.cache_rolling_breakpoints = parsed_rolling_bp
        raw_affinity = (
            session_affinity_header
            if session_affinity_header is not None
            else default_affinity_header
        )
        self.session_affinity_header: str | None = (
            str(raw_affinity).strip() or None if isinstance(raw_affinity, str) else None
        )
        self._session_id: str = (
            session_id.strip()
            if isinstance(session_id, str) and session_id.strip()
            else f"mh-{uuid.uuid4().hex[:16]}"
        )
        self.provider_options: dict[str, Any] = deep_merge_dicts(
            default_provider_options, provider_options
        )
        raw_po_key = (
            provider_options_key
            if provider_options_key is not None
            else default_provider_options_key
        )
        self.provider_options_key: str = (
            str(raw_po_key).strip() or "providerOptions"
            if isinstance(raw_po_key, str)
            else "providerOptions"
        )
        if self.provider_options_key in {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "stream",
            "stream_options",
        }:
            raise ValueError(
                f"provider_options_key cannot override reserved payload key {self.provider_options_key!r}."
            )
        raw_streaming = (
            supports_streaming
            if supports_streaming is not None
            else profile.get("supports_streaming")
        )
        self.supports_streaming: bool = (
            config._coerce_bool(raw_streaming)
            if raw_streaming is not None
            else config._coerce_bool(_DEFAULTS["stream"])
        )
        raw_stream_usage = (
            supports_stream_usage
            if supports_stream_usage is not None
            else profile.get("supports_stream_usage")
        )
        self.supports_stream_usage: bool = (
            config._coerce_bool(raw_stream_usage)
            if raw_stream_usage is not None
            else config._coerce_bool(_DEFAULTS["stream_include_usage"])
        )
        raw_vision = (
            supports_vision if supports_vision is not None else profile.get("supports_vision")
        )
        self.supports_vision: bool = (
            config._coerce_bool(raw_vision)
            if raw_vision is not None
            else config._coerce_bool(_DEFAULTS["supports_vision"])
        )
        self._init_cache_telemetry(cache_ttl)
        self.max_completion_tokens: int | None = _strict_positive_int(max_completion_tokens)
        if max_completion_tokens is not None and self.max_completion_tokens is None:
            raise ValueError(
                f"Unsupported max_completion_tokens: {max_completion_tokens!r}. Must be > 0."
            )
        self.stream_no_tool_max_chars = max(0, int(stream_no_tool_max_chars))
        self.stream_repetition_min_chars = max(0, int(stream_repetition_min_chars))
        self.stream_repetition_window_chars = max(256, int(stream_repetition_window_chars))
        self.stream_repetition_ngram_words = max(2, int(stream_repetition_ngram_words))
        self.stream_repetition_ngram_chars = max(8, int(stream_repetition_ngram_chars))
        self.stream_repetition_max_unique_ratio = float(stream_repetition_max_unique_ratio)
        self._cancel_probe: Callable[[], bool] | None = None
        self._status_reporter: Callable[[str], None] | None = None
        self._last_assistant_fields: dict[str, Any] = {}
        self._last_runaway_abort: str | None = None
        self._last_finish_reason: str | None = None
        self._context_window_probed: bool = False
        self._cached_context_window: int | None = None
        self._streaming_rejected: bool = False
        self._stream_usage_rejected: bool = False

    def set_status_reporter(self, reporter: Callable[[str], None] | None) -> None:
        """Installs an optional callback for retry/rate-limit notices instead of raw stdout."""
        self._status_reporter = reporter

    def set_session_id(self, session_id: str) -> None:
        """Overrides the session affinity identifier sent via ``session_affinity_header``."""
        if isinstance(session_id, str) and session_id.strip():
            self._session_id = session_id.strip()

    def _models_endpoint(self) -> str | None:
        """Returns the sibling `/models` URL when `endpoint` ends with `/chat/completions`."""
        suffix = "/chat/completions"
        if not self.endpoint.endswith(suffix):
            return None
        return f"{self.endpoint[: -len(suffix)]}/models"

    def get_context_window(self, timeout: float = _MODEL_METADATA_TIMEOUT_S) -> int | None:
        """Queries `GET /models` once to auto-detect the model's context length.

        Returns ``None`` silently if the endpoint is non-bearer, unreachable,
        does not advertise the active model, or omits context-length fields.
        """
        if self._context_window_probed:
            return self._cached_context_window
        self._context_window_probed = True

        if self.auth_scheme != "bearer":
            return None
        models_url = self._models_endpoint()
        if not models_url:
            return None

        headers = {**self.extra_headers, "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None

        if not isinstance(payload, dict):
            return None
        items = payload.get("data")
        if not isinstance(items, list):
            items = payload.get("models")
        if not isinstance(items, list):
            return None

        for entry in items:
            if not isinstance(entry, dict):
                continue
            if entry.get("id") == self.model or entry.get("name") == self.model:
                detected = _extract_context_window(entry)
                self._cached_context_window = detected
                return detected
        return None

    def set_deadline(self, deadline: float | None) -> None:
        """Sets the task deadline timestamp to strictly bound in-flight HTTP requests."""
        self.deadline = deadline

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        """Installs a non-blocking predicate polled across in-flight HTTP I/O, SSE reads, and retries."""
        self._cancel_probe = probe

    def _cancelled(self) -> bool:
        probe = self._cancel_probe
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:
            # A misbehaving probe must never break the request path.
            return False

    def _wait_or_cancel(self, seconds: float) -> None:
        """Sleeps, aborting early if a cancel probe fires.

        With no probe installed (batch and benchmark runs) this is a plain
        ``time.sleep`` so the retry path keeps its original cost and timing.
        Only interactive sessions slice the wait, which is what makes a cancel
        during a backoff responsive.
        """
        if self._cancel_probe is None:
            if seconds > 0:
                time.sleep(seconds)
            return
        if seconds <= 0:
            if self._cancelled():
                raise ModelCancelledError("Cancelled by user while waiting to retry.")
            return
        deadline_at = time.monotonic() + seconds
        while True:
            if self._cancelled():
                raise ModelCancelledError("Cancelled by user while waiting to retry.")
            remaining = deadline_at - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(DEFAULT_CANCEL_POLL_INTERVAL_S, remaining))

    def _open_request(self, request: urllib.request.Request, *, timeout: float) -> Any:
        """Opens an HTTP request using the cancellable stdlib transport when a probe is active."""
        probe = self._cancelled if self._cancel_probe is not None else None
        return open_http_request(
            request,
            timeout=timeout,
            cancel_probe=probe,
            deadline=self.deadline,
        )

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        """Dynamically switches reasoning effort level ('low', 'medium', 'high', numeric budget, or 'off'/None)."""
        self.reasoning_effort = normalize_reasoning_effort(effort)
        return self.reasoning_effort

    def get_reasoning_effort(self) -> str | None:
        """Returns the current reasoning effort level or None."""
        return self.reasoning_effort

    def set_max_completion_tokens(self, limit: int | None) -> int | None:
        """Configures an optional completion-token ceiling for subsequent requests."""
        if limit is None:
            self.max_completion_tokens = None
            return None
        parsed = _strict_positive_int(limit)
        if parsed is None:
            raise ValueError(f"Unsupported max_completion_tokens: {limit!r}. Must be > 0.")
        self.max_completion_tokens = parsed
        return parsed

    def get_last_runaway_abort(self) -> str | None:
        """Returns the runaway-generation abort reason from the last step, or None."""
        return self._last_runaway_abort

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.auth_scheme == "bearer" and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.cache_ttl:
            if self.session_affinity_header:
                existing_lower = {k.lower() for k in headers}
                if self.session_affinity_header.lower() not in existing_lower:
                    headers[self.session_affinity_header] = self._session_id
            if self.cache_strategy == "anthropic_block":
                if self.cache_ttl == "1h":
                    headers.setdefault("anthropic-beta", "extended-cache-ttl-2025-04-11")
            if self.reasoning_format == "openrouter":
                if self.cache_ttl == "1h":
                    headers.setdefault("X-OpenRouter-Cache-TTL", "3600")
                elif self.cache_ttl == "5m":
                    headers.setdefault("X-OpenRouter-Cache-TTL", "300")
        return headers

    def _build_payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        stream: bool = False,
        include_usage: bool = False,
    ) -> dict[str, Any]:
        formatted_messages: list[dict[str, Any]] = []
        system_cached = False
        used_breakpoints = 0
        supports_cache_ctrl = self.cache_strategy == "anthropic_block"
        supports_openai_bp = self.cache_strategy == "openai_breakpoint"
        pending_tool_images: list[ContentPart] = []

        def _flush_pending_tool_images() -> None:
            if not pending_tool_images:
                return
            formatted_messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Image(s) returned by preceding tool call(s):"},
                        *pending_tool_images,
                    ],
                }
            )
            pending_tool_images.clear()

        for msg in messages:
            if msg.role != "tool" and pending_tool_images:
                _flush_pending_tool_images()

            msg_dict = msg.to_dict()
            raw_content = msg_dict.get("content")
            if isinstance(raw_content, list):
                normalized_parts = normalize_content_parts(raw_content, validate_images=False)
                if isinstance(normalized_parts, list):
                    if has_image_parts(normalized_parts):
                        if not self.supports_vision:
                            msg_dict["content"] = render_content_text(
                                normalized_parts, include_images=True
                            )
                        elif msg.role == "tool":
                            for part in normalized_parts:
                                if is_image_part(part):
                                    pending_tool_images.append(copy.deepcopy(part))
                            msg_dict["content"] = render_content_text(
                                normalized_parts, include_images=True
                            )
                        else:
                            msg_dict["content"] = normalized_parts
                    else:
                        msg_dict["content"] = normalized_parts

            if (
                self.cache_ttl
                and msg.role == "system"
                and not system_cached
                and used_breakpoints < self.cache_max_breakpoints
            ):
                if supports_cache_ctrl:
                    if _apply_openai_message_cache_marker(
                        msg_dict,
                        "cache_control",
                        _anthropic_cache_control(self.cache_ttl),
                        allow_list_content=True,
                    ):
                        system_cached = True
                        used_breakpoints += 1
                elif supports_openai_bp and isinstance(msg.content, str):
                    if _apply_openai_message_cache_marker(
                        msg_dict,
                        "prompt_cache_breakpoint",
                        {"mode": "explicit"},
                        allow_list_content=False,
                    ):
                        system_cached = True
                        used_breakpoints += 1
            formatted_messages.append(msg_dict)

        _flush_pending_tool_images()

        tools_payload: list[dict[str, Any]] | None = None
        if tools:
            if (
                self.cache_ttl
                and supports_cache_ctrl
                and used_breakpoints < self.cache_max_breakpoints
            ):
                tools_payload = [dict(t) for t in tools]
                tools_payload[-1] = {
                    **tools_payload[-1],
                    "cache_control": _anthropic_cache_control(self.cache_ttl),
                }
                used_breakpoints += 1
            else:
                tools_payload = tools

        if (
            self.cache_ttl
            and (supports_cache_ctrl or supports_openai_bp)
            and self.cache_rolling_breakpoints > 0
            and used_breakpoints < self.cache_max_breakpoints
        ):
            rolling_budget = min(
                self.cache_rolling_breakpoints,
                self.cache_max_breakpoints - used_breakpoints,
            )
            marker_key = "cache_control" if supports_cache_ctrl else "prompt_cache_breakpoint"
            marker_value = (
                _anthropic_cache_control(self.cache_ttl)
                if supports_cache_ctrl
                else {"mode": "explicit"}
            )
            for idx in _select_rolling_message_indices(
                formatted_messages,
                rolling_budget,
                is_cacheable=_is_openai_message_cacheable,
            ):
                if _apply_openai_message_cache_marker(
                    formatted_messages[idx],
                    marker_key,
                    marker_value,
                    allow_list_content=True,
                ):
                    used_breakpoints += 1

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": formatted_messages,
        }
        base_provider_options = (
            {"gateway": {"caching": "auto"}}
            if (self.cache_ttl and self.cache_strategy == "gateway_auto")
            else {}
        )
        merged_provider_options = deep_merge_dicts(base_provider_options, self.provider_options)
        if merged_provider_options:
            payload[self.provider_options_key] = merged_provider_options
        if self.reasoning_format == "explicit_none":
            # Shims that reject tools alongside an unset effort want reasoning
            # stated off explicitly. An explicit user effort still wins.
            payload["reasoning_effort"] = (
                self.reasoning_effort.lower() if self.reasoning_effort else "none"
            )
        elif self.reasoning_effort and self.reasoning_format != "none":
            effort = self.reasoning_effort.lower()
            if self.reasoning_format in ("openrouter", "gateway"):
                if effort in ("low", "medium", "high", "xhigh", "max"):
                    payload["reasoning_effort"] = effort
                    payload["reasoning"] = {"effort": effort}
                elif effort.isdigit():
                    payload["reasoning"] = {"max_tokens": int(effort)}
            else:
                standard_effort = "high" if effort in ("xhigh", "max") else effort
                if standard_effort in ("low", "medium", "high"):
                    payload["reasoning_effort"] = standard_effort

        if tools_payload is not None:
            payload["tools"] = tools_payload
            payload["tool_choice"] = "auto"

        if self.max_completion_tokens is not None:
            payload["max_tokens"] = self.max_completion_tokens

        if stream:
            payload["stream"] = True
            if include_usage:
                payload["stream_options"] = {"include_usage": True}

        return payload

    def _secrets_for_attempt(self) -> dict[str, Any]:
        """Merges stored auth secrets with the legacy api_key, without provider branches."""
        secrets = dict(self.auth_secrets)
        if "api_key" not in secrets and self.api_key:
            secrets["api_key"] = self.api_key
        return secrets

    def _build_signed_request(
        self,
        body_bytes: bytes,
        headers: dict[str, str] | None = None,
    ) -> urllib.request.Request:
        """Builds and signs a POST request so timestamped auth stays fresh across retries."""
        base_headers = self._build_headers()
        if headers:
            base_headers.update(headers)
        secrets = self._secrets_for_attempt()
        # Fail closed: every non-local request is signed, so a bearer
        # client without a key raises instead of sending an unsigned
        # request. Local endpoints (the Connection.is_local substrings)
        # keep their legacy keyless behavior.
        endpoint_lower = (self.endpoint or "").lower()
        is_local = (
            "localhost" in endpoint_lower
            or "127.0.0.1" in endpoint_lower
            or "::1" in endpoint_lower
        )
        if is_local:
            signed_headers = base_headers
        else:
            signed_headers = get_signer(self.auth_scheme).sign(
                method="POST",
                url=self.endpoint,
                headers=base_headers,
                body=body_bytes,
                options=self.auth_options,
                secrets=secrets,
            )
        return urllib.request.Request(
            self.endpoint,
            data=body_bytes,
            headers=signed_headers,
            method="POST",
        )

    def _send_request(self, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        """Posts the payload, retrying transient failures under :attr:`retry`.

        Each failure class gets its own handler; a handler either schedules the
        next attempt (and returns) or raises a terminal error. Headers are
        rebuilt and re-signed on every attempt so timestamped schemes stay
        fresh across retries.
        """
        body_bytes = json.dumps(payload).encode("utf-8")
        for attempt in range(self.retry.max_attempts):
            # Honour a pending cancel before spending another request on it.
            self._raise_if_cancelled("before retry attempt")
            request = self._build_signed_request(body_bytes, headers)
            try:
                with self._open_request(request, timeout=self._request_timeout(attempt)) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                self._handle_http_error(exc, attempt)
            except TimeoutError:
                self._handle_timeout(attempt)
            except urllib.error.URLError as exc:
                self._handle_url_error(exc, attempt)
        raise RuntimeError(f"Model request to {self.endpoint} exhausted all attempts.")

    def _request_timeout(self, attempt: int) -> float:
        """Bounds the socket timeout by whatever is left of the task deadline."""
        if self.deadline is None:
            return self.timeout
        remaining = self.deadline - time.time()
        if remaining <= 0:
            raise TimeoutError(f"Task timeout reached before model request attempt {attempt + 1}")
        return min(self.timeout, max(remaining, 0.1))

    def _handle_http_error(self, exc: urllib.error.HTTPError, attempt: int) -> None:
        """Routes an HTTP error: throttling first, then transient server errors."""
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code in (RATE_LIMIT_STATUS, PAYMENT_REQUIRED_STATUS):
            self._wait_out_rate_limit(exc, body, attempt)
            return
        if exc.code in TRANSIENT_STATUS and self.retry.can_retry(attempt):
            self._sleep_before_retry(self.retry.backoff(attempt), f" HTTP {exc.code}")
            return
        msg = f"Model API returned HTTP {exc.code} from {self.endpoint}:\n{body}"
        if 400 <= exc.code < 500:
            raise NonRetryableModelError(msg, status_code=exc.code) from exc
        raise RuntimeError(msg) from exc

    def _wait_out_rate_limit(self, exc: urllib.error.HTTPError, body: str, attempt: int) -> None:
        """Waits out a 429, or fails immediately on 402 (no credit, no point retrying)."""
        delay = extract_retry_delay(exc.headers)
        if exc.code == PAYMENT_REQUIRED_STATUS:
            raise RateLimitError(
                f"Model API rejected the request for payment (HTTP 402) from {self.endpoint}:\n{body}",
                retry_after=delay,
            ) from exc

        if delay is None:
            delay = self.retry.backoff(attempt)
        # Time spent honouring a server-requested pause is not charged to the task budget.
        self.total_rate_limit_wait_s += delay
        if self.deadline is not None:
            self.deadline += delay

        if not self.retry.can_retry(attempt):
            raise RateLimitError(
                f"Model API rate limit (HTTP 429) exceeded after "
                f"{self.retry.max_attempts} retries from {self.endpoint}:\n{body}",
                retry_after=delay,
            ) from exc
        notice = (
            f"⚠️ [Rate Limit 429]: Waiting {delay:.1f}s before retry "
            f"({attempt + 1}/{self.retry.max_attempts})..."
        )
        if self._status_reporter is not None:
            self._status_reporter(notice)
        else:
            print(f"\n{notice}")
        self._wait_or_cancel(delay)

    def _handle_timeout(self, attempt: int) -> None:
        """Retries a timed-out request unless the task deadline has already passed."""
        if self.deadline is not None and time.time() >= self.deadline:
            raise TimeoutError("Task timeout reached during model request")
        if not self.retry.can_retry(attempt):
            raise TimeoutError("Model request timed out")
        self._sleep_before_retry(self.retry.backoff(attempt), " timed-out request")

    def _handle_url_error(self, exc: urllib.error.URLError, attempt: int) -> None:
        """Retries connection failures, surfacing a friendlier error once attempts run out."""
        reason = exc.reason
        timed_out = isinstance(reason, TimeoutError) or str(reason).lower().startswith("timed out")
        if timed_out and self.deadline is not None and time.time() >= self.deadline:
            raise TimeoutError("Task timeout reached during model request") from exc
        if self.retry.can_retry(attempt):
            self._sleep_before_retry(self.retry.backoff(attempt), f" connection error: {reason}")
            return
        raise ConnectionError(
            f"Could not connect to model endpoint at {self.endpoint}.\n"
            f"Is the server running and reachable? (Detail: {reason})"
        ) from exc

    def _sleep_before_retry(self, seconds: float, label: str) -> None:
        """Waits before the next attempt, refusing to wait past the task deadline."""
        if self.deadline is not None and (time.time() + seconds) >= self.deadline:
            raise TimeoutError(f"Task timeout reached while waiting to retry{label}")
        self._wait_or_cancel(seconds)

    def _raise_if_cancelled(self, context: str) -> None:
        if self._cancelled():
            raise ModelCancelledError(f"Cancelled by user {context}.")

    def _parse_tool_calls(self, raw_tool_calls: list[dict[str, Any]] | None) -> list[ToolCall]:
        if not raw_tool_calls:
            return []
        tool_calls: list[ToolCall] = []
        for raw_tc in raw_tool_calls:
            func_data = raw_tc["function"]
            args_raw = func_data.get("arguments", "{}")
            if isinstance(args_raw, str):
                try:
                    parsed_args = json.loads(args_raw)
                except json.JSONDecodeError:
                    parsed_args = {"_raw_arguments": args_raw}
            else:
                parsed_args = args_raw or {}

            extra_content = raw_tc.get("extra_content")
            tool_calls.append(
                ToolCall(
                    id=raw_tc["id"],
                    name=func_data["name"],
                    arguments=parsed_args,
                    extra_content=extra_content if isinstance(extra_content, dict) else None,
                )
            )
        return tool_calls

    def get_last_assistant_fields(self) -> dict[str, Any]:
        """Returns opaque assistant fields captured from the last response."""
        return dict(self._last_assistant_fields)

    def get_last_finish_reason(self) -> str | None:
        """Returns the provider finish_reason captured from the last response, if any."""
        return self._last_finish_reason

    def _finalize_completion_response(self, res_body: dict[str, Any]) -> tuple[str, list[ToolCall]]:
        """Extracts usage, opaque replay metadata, text, and tool calls from a JSON response."""
        self._update_usage(res_body.get("usage", {}))

        choice_obj = res_body["choices"][0]
        raw_fr = choice_obj.get("finish_reason") if isinstance(choice_obj, dict) else None
        self._last_finish_reason = raw_fr if isinstance(raw_fr, str) and raw_fr else None
        choice = choice_obj["message"]
        raw_content = choice.get("content")
        content = (
            extract_text(raw_content) if isinstance(raw_content, list) else (raw_content or "")
        )
        for key in ASSISTANT_EXTRA_KEYS:
            if choice.get(key) is not None:
                self._last_assistant_fields[key] = choice[key]
        tool_calls = self._parse_tool_calls(choice.get("tool_calls"))
        return content, tool_calls

    def _emit_synthetic_events(
        self,
        content: str,
        tool_calls: list[ToolCall],
        on_event: StreamCallback | None,
    ) -> None:
        """Emits equivalent StreamEvents for a non-streaming completion response."""
        if on_event is None:
            return
        reasoning_text = _extract_reasoning_display(self._last_assistant_fields)
        if reasoning_text:
            on_event(StreamEvent(kind=STREAM_REASONING, text=reasoning_text))
        if content:
            on_event(StreamEvent(kind=STREAM_TEXT, text=content))
        for idx, tc in enumerate(tool_calls):
            args_str = (
                json.dumps(tc.arguments)
                if isinstance(tc.arguments, dict)
                else str(tc.arguments or "{}")
            )
            on_event(
                StreamEvent(
                    kind=STREAM_TOOL_CALL,
                    tool_index=idx,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    arguments_delta=args_str,
                )
            )
        if self.last_usage:
            on_event(StreamEvent(kind=STREAM_USAGE, usage=dict(self.last_usage)))

    def _generate_blocking_with_events(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None,
    ) -> tuple[str, list[ToolCall]]:
        content, tool_calls = self.generate(messages, tools)
        self._emit_synthetic_events(content, tool_calls, on_event)
        return content, tool_calls

    def _check_stream_health(self) -> None:
        self._raise_if_cancelled("during stream")
        if self.deadline is not None and time.time() >= self.deadline:
            raise TimeoutError("Task timeout reached during model stream")

    @staticmethod
    def _raise_stream_chunk_error(endpoint: str, error: Any) -> None:
        if isinstance(error, dict):
            raw_code = error.get("code") if error.get("code") is not None else error.get("status")
            try:
                code = int(raw_code) if raw_code is not None else None
            except (TypeError, ValueError):
                code = None
            err_msg = error.get("message") or json.dumps(error)
        else:
            code = None
            err_msg = str(error)
        if code in (RATE_LIMIT_STATUS, PAYMENT_REQUIRED_STATUS):
            raise RateLimitError(f"Stream error from {endpoint} (HTTP {code}): {err_msg}")
        if code is not None and 400 <= code < 500:
            raise NonRetryableModelError(
                f"Stream error from {endpoint} (HTTP {code}): {err_msg}",
                status_code=code,
            )
        raise RuntimeError(f"Stream error from {endpoint}: {err_msg}")

    def _process_sse_chunk(
        self,
        chunk: dict[str, Any],
        acc: _StreamAccumulator,
        on_event: StreamCallback | None,
    ) -> None:
        def emit(event: StreamEvent) -> None:
            acc.emitted_any = True
            if on_event is not None:
                on_event(event)

        if chunk.get("error"):
            self._raise_stream_chunk_error(self.endpoint, chunk["error"])

        raw_usage = chunk.get("usage")
        if isinstance(raw_usage, dict) and raw_usage:
            acc.last_usage = dict(raw_usage)
            emit(StreamEvent(kind=STREAM_USAGE, usage=dict(raw_usage)))

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return

        choice0 = choices[0]
        raw_fr = choice0.get("finish_reason")
        if isinstance(raw_fr, str) and raw_fr:
            acc.finish_reason = raw_fr
        delta = choice0.get("delta")
        if not isinstance(delta, dict):
            msg_fallback = choice0.get("message")
            if isinstance(msg_fallback, dict) and not acc.has_content_or_tools:
                delta = msg_fallback
            else:
                return

        raw_content = delta.get("content")
        if isinstance(raw_content, str) and raw_content:
            acc.content_parts.append(raw_content)
            acc.content_chars += len(raw_content)
            emit(StreamEvent(kind=STREAM_TEXT, text=raw_content))
        elif isinstance(raw_content, list):
            parts = [
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict)
                and part.get("type", "text") == "text"
                and isinstance(part.get("text"), str)
                and part.get("text")
            ]
            if parts:
                chunk_text = "".join(parts)
                acc.content_parts.append(chunk_text)
                acc.content_chars += len(chunk_text)
                emit(StreamEvent(kind=STREAM_TEXT, text=chunk_text))

        rc_delta = ""
        raw_rc = delta.get("reasoning_content")
        if isinstance(raw_rc, str) and raw_rc:
            acc.reasoning_content_parts.append(raw_rc)
            acc.reasoning_chars += len(raw_rc)
            rc_delta = raw_rc

        r_delta = ""
        raw_r = delta.get("reasoning")
        if isinstance(raw_r, str) and raw_r:
            acc.reasoning_parts.append(raw_r)
            acc.reasoning_chars += len(raw_r)
            r_delta = raw_r
        elif raw_r is not None and not isinstance(raw_r, str):
            acc.reasoning_opaque = copy.deepcopy(raw_r)

        rd_delta = ""
        raw_rd = delta.get("reasoning_details")
        if isinstance(raw_rd, list) and raw_rd:
            rd_delta = _merge_reasoning_details(acc.reasoning_details, raw_rd)

        display_delta = rc_delta or r_delta or rd_delta
        if display_delta:
            emit(StreamEvent(kind=STREAM_REASONING, text=display_delta))

        raw_tool_calls = delta.get("tool_calls")
        if isinstance(raw_tool_calls, list):
            for tc_delta in raw_tool_calls:
                if not isinstance(tc_delta, dict):
                    continue
                raw_idx = tc_delta.get("index")
                tc_id = tc_delta.get("id") if isinstance(tc_delta.get("id"), str) else ""
                fn = tc_delta.get("function")
                fn_dict = fn if isinstance(fn, dict) else {}
                fn_name = fn_dict.get("name") if isinstance(fn_dict.get("name"), str) else ""
                raw_args = fn_dict.get("arguments")
                if isinstance(raw_args, str):
                    args_delta = raw_args
                elif isinstance(raw_args, dict):
                    args_delta = json.dumps(raw_args)
                else:
                    args_delta = ""

                if type(raw_idx) is int and raw_idx >= 0:
                    idx = raw_idx
                elif tc_id and tc_id in acc.tool_id_to_index:
                    idx = acc.tool_id_to_index[tc_id]
                elif tc_id or fn_name or not acc.tool_calls:
                    idx = (max(acc.tool_calls) + 1) if acc.tool_calls else 0
                else:
                    idx = max(acc.tool_calls)

                entry = acc.tool_calls.setdefault(
                    idx,
                    {"id": "", "name": "", "arguments_parts": [], "extra_content": None},
                )
                if tc_id and not entry["id"]:
                    entry["id"] = tc_id
                    acc.tool_id_to_index[tc_id] = idx
                elif tc_id:
                    acc.tool_id_to_index.setdefault(tc_id, idx)
                if fn_name:
                    if not entry["name"]:
                        entry["name"] = fn_name
                    elif fn_name == entry["name"]:
                        # Ignore gateways/shims that repeat the full function name on every chunk.
                        pass
                    elif tc_id and tc_id == entry["id"] and fn_name.startswith(entry["name"]):
                        # Handle cumulative prefix echoes carrying the same call id.
                        entry["name"] = fn_name
                    else:
                        entry["name"] += fn_name
                if args_delta:
                    entry["arguments_parts"].append(args_delta)
                extra_content = tc_delta.get("extra_content")
                if isinstance(extra_content, dict):
                    prev_extra = entry["extra_content"]
                    entry["extra_content"] = (
                        {**prev_extra, **copy.deepcopy(extra_content)}
                        if isinstance(prev_extra, dict)
                        else copy.deepcopy(extra_content)
                    )
                if tc_id or fn_name or args_delta:
                    emit(
                        StreamEvent(
                            kind=STREAM_TOOL_CALL,
                            tool_index=idx,
                            tool_call_id=entry["id"] or None,
                            tool_name=entry["name"] or None,
                            arguments_delta=args_delta,
                        )
                    )

    def _check_stream_runaway(self, acc: _StreamAccumulator) -> str | None:
        """Detects intra-step no-tool repetition loops or runaway prose during SSE streaming."""
        if acc.tool_calls:
            return None
        if (
            acc.has_tools
            and self.stream_no_tool_max_chars > 0
            and acc.content_chars >= self.stream_no_tool_max_chars
        ):
            return f"no-tool text exceeded {self.stream_no_tool_max_chars} chars"
        total_chars = acc.content_chars + acc.reasoning_chars
        if (
            self.stream_repetition_min_chars <= 0
            or total_chars - acc.last_rep_check_chars < _REPETITION_CHECK_INTERVAL_CHARS
        ):
            return None
        acc.last_rep_check_chars = total_chars
        checks: list[tuple[str, int, list[str]]] = [
            ("text", acc.content_chars, acc.content_parts),
            ("reasoning", acc.reasoning_chars, acc.reasoning_content_parts or acc.reasoning_parts),
        ]
        for label, count, parts in checks:
            if count < self.stream_repetition_min_chars:
                continue
            tail = _tail_from_parts(parts, self.stream_repetition_window_chars)
            if _is_repetitive_tail(
                tail,
                ngram_words=self.stream_repetition_ngram_words,
                ngram_chars=self.stream_repetition_ngram_chars,
                max_unique_ratio=self.stream_repetition_max_unique_ratio,
            ):
                return f"repetitive {label} generation"
        return None

    def _consume_sse_response(
        self,
        resp: Any,
        on_event: StreamCallback | None,
        acc: _StreamAccumulator,
    ) -> tuple[str, list[ToolCall]]:
        self._check_stream_health()
        raw_headers = getattr(resp, "headers", None)
        content_type = ""
        if raw_headers is not None and hasattr(raw_headers, "get"):
            raw_ct = raw_headers.get("Content-Type") or raw_headers.get("content-type")
            if isinstance(raw_ct, str):
                content_type = raw_ct.lower()

        if "application/json" in content_type and "text/event-stream" not in content_type:
            raw_bytes = resp.read()
            body_text = (
                raw_bytes.decode("utf-8", errors="replace")
                if isinstance(raw_bytes, (bytes, bytearray))
                else str(raw_bytes)
            )
            res_body = json.loads(body_text)
            if isinstance(res_body, dict) and res_body.get("error"):
                self._raise_stream_chunk_error(self.endpoint, res_body["error"])
            content, tool_calls = self._finalize_completion_response(res_body)
            self._emit_synthetic_events(content, tool_calls, on_event)
            return content, tool_calls

        line_iter = iter(resp)
        first_non_empty: str | None = None
        for raw_item in line_iter:
            self._check_stream_health()
            decoded = (
                raw_item.decode("utf-8", errors="replace")
                if isinstance(raw_item, (bytes, bytearray))
                else str(raw_item)
            )
            if decoded.strip():
                first_non_empty = decoded
                break

        if first_non_empty is None:
            self._update_usage({})
            return "", []

        if first_non_empty.lstrip().startswith("{"):
            tail = [
                item.decode("utf-8", errors="replace")
                if isinstance(item, (bytes, bytearray))
                else str(item)
                for item in line_iter
            ]
            res_body = json.loads(first_non_empty + "".join(tail))
            if isinstance(res_body, dict) and res_body.get("error"):
                self._raise_stream_chunk_error(self.endpoint, res_body["error"])
            content, tool_calls = self._finalize_completion_response(res_body)
            self._emit_synthetic_events(content, tool_calls, on_event)
            return content, tool_calls

        def _check_rest() -> Iterator[bytes | str]:
            for item in line_iter:
                self._check_stream_health()
                yield item

        combined_lines = itertools.chain([first_non_empty], _check_rest())
        for data_payload in iter_sse_data(combined_lines):
            try:
                chunk = json.loads(data_payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Malformed SSE JSON chunk from {self.endpoint}: {data_payload!r}"
                ) from exc
            if isinstance(chunk, dict):
                self._process_sse_chunk(chunk, acc, on_event)
                abort_reason = self._check_stream_runaway(acc)
                if abort_reason is not None:
                    acc.runaway_abort_reason = abort_reason
                    break

        self._last_runaway_abort = acc.runaway_abort_reason
        self._last_finish_reason = acc.finish_reason

        assistant_fields: dict[str, Any] = {}
        if acc.reasoning_content_parts:
            assistant_fields["reasoning_content"] = "".join(acc.reasoning_content_parts)
        if acc.reasoning_parts:
            assistant_fields["reasoning"] = "".join(acc.reasoning_parts)
        elif acc.reasoning_opaque is not None:
            assistant_fields["reasoning"] = acc.reasoning_opaque
        if acc.reasoning_details:
            assistant_fields["reasoning_details"] = acc.reasoning_details
        self._last_assistant_fields = assistant_fields

        self._update_usage(acc.last_usage or {})

        raw_list: list[dict[str, Any]] = []
        for idx in sorted(acc.tool_calls):
            entry = acc.tool_calls[idx]
            args_str = "".join(entry["arguments_parts"]) or "{}"
            tc_dict: dict[str, Any] = {
                "id": entry["id"] or f"call_{idx}",
                "type": "function",
                "function": {
                    "name": entry["name"],
                    "arguments": args_str,
                },
            }
            if entry["extra_content"] is not None:
                tc_dict["extra_content"] = entry["extra_content"]
            raw_list.append(tc_dict)
        return "".join(acc.content_parts), self._parse_tool_calls(raw_list)

    def _execute_stream_attempt(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        include_usage: bool,
        on_event: StreamCallback | None,
    ) -> tuple[str, list[ToolCall]]:
        payload = self._build_payload(messages, tools, stream=True, include_usage=include_usage)
        body_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Accept": "text/event-stream"}

        for attempt in range(self.retry.max_attempts):
            self._raise_if_cancelled("before retry attempt")
            request = self._build_signed_request(body_bytes, headers)
            acc = _StreamAccumulator(has_tools=bool(tools))
            try:
                with self._open_request(request, timeout=self._request_timeout(attempt)) as resp:
                    return self._consume_sse_response(resp, on_event, acc)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in (RATE_LIMIT_STATUS, PAYMENT_REQUIRED_STATUS):
                    self._wait_out_rate_limit(exc, body, attempt)
                    continue
                if exc.code in TRANSIENT_STATUS and self.retry.can_retry(attempt):
                    self._sleep_before_retry(self.retry.backoff(attempt), f" HTTP {exc.code}")
                    continue
                msg = f"Model API returned HTTP {exc.code} from {self.endpoint}:\n{body}"
                if _is_stream_rejection_candidate(exc.code, body):
                    err_exc: Exception = (
                        NonRetryableModelError(msg, status_code=exc.code)
                        if exc.code in (400, 422)
                        else RuntimeError(msg)
                    )
                    raise _StreamRejectedError(exc.code, body, err_exc, emitted_any=False) from exc
                if 400 <= exc.code < 500:
                    raise NonRetryableModelError(msg, status_code=exc.code) from exc
                raise RuntimeError(msg) from exc
            except TimeoutError:
                if acc.emitted_any:
                    raise
                self._handle_timeout(attempt)
            except urllib.error.URLError as exc:
                if acc.emitted_any:
                    raise ConnectionError(
                        f"Stream connection lost to {self.endpoint}: {exc.reason}"
                    ) from exc
                self._handle_url_error(exc, attempt)
            except (http.client.HTTPException, OSError) as exc:
                if not acc.emitted_any and self.retry.can_retry(attempt):
                    self._sleep_before_retry(self.retry.backoff(attempt), f" stream error: {exc}")
                    continue
                raise ConnectionError(f"Stream interrupted from {self.endpoint}: {exc}") from exc
        raise RuntimeError(f"Model request to {self.endpoint} exhausted all attempts.")

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None = None,
    ) -> tuple[str, list[ToolCall]]:
        """Generates a completion via SSE streaming, falling back cleanly when unsupported."""
        self._last_assistant_fields = {}
        self._last_runaway_abort = None
        self._last_finish_reason = None
        if not self.supports_streaming or self._streaming_rejected:
            return self._generate_blocking_with_events(messages, tools, on_event)

        want_usage = self.supports_stream_usage and not self._stream_usage_rejected
        try:
            return self._execute_stream_attempt(
                messages, tools, include_usage=want_usage, on_event=on_event
            )
        except _StreamRejectedError as exc:
            if exc.emitted_any:
                raise exc.original from exc
            if want_usage and not _is_explicit_stream_rejection(exc.status_code, exc.body):
                try:
                    result = self._execute_stream_attempt(
                        messages, tools, include_usage=False, on_event=on_event
                    )
                    self._stream_usage_rejected = True
                    return result
                except _StreamRejectedError as retry_exc:
                    if retry_exc.emitted_any:
                        raise retry_exc.original from retry_exc
            result = self._generate_blocking_with_events(messages, tools, on_event)
            self._streaming_rejected = True
            return result

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        self._last_assistant_fields = {}
        self._last_runaway_abort = None
        self._last_finish_reason = None
        headers = self._build_headers()
        payload = self._build_payload(messages, tools)
        res_body = self._send_request(payload, headers)
        return self._finalize_completion_response(res_body)


class MockModel(UsageTelemetry):
    """Deterministic model for offline testing and educational walkthroughs."""

    def __init__(
        self,
        script: list[tuple[str, list[ToolCall]]],
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = "mock"
        self.provider = "mock"
        self.script = list(script)
        self.step_idx = 0
        self.reasoning_effort = normalize_reasoning_effort(reasoning_effort)
        self._init_cache_telemetry(cache_ttl)

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        """Dynamically switches reasoning effort level on MockModel."""
        self.reasoning_effort = normalize_reasoning_effort(effort)
        return self.reasoning_effort

    def get_reasoning_effort(self) -> str | None:
        """Returns current reasoning effort level on MockModel."""
        return self.reasoning_effort

    def reset(self) -> None:
        """Resets the script execution index for subsequent task runs."""
        self.step_idx = 0

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        if self.step_idx < len(self.script):
            result = self.script[self.step_idx]
            self.step_idx += 1
            return result
        return "I have completed the task and verified all results.", []
