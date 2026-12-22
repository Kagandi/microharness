"""Capability protocols that model implementations may opt into.

The harness never requires a concrete model class: it checks ``isinstance``
against these runtime-checkable protocols and falls back to a capability-free
path when an implementation does not advertise one. Adding a new capability
therefore means adding one small protocol here, never editing the harness.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from core.types import Message, StreamEvent, ToolCall

StreamCallback = Callable[[StreamEvent], None]


@runtime_checkable
class Model(Protocol):
    """The one method any pluggable LLM caller must provide."""

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]: ...


@runtime_checkable
class StreamingModel(Model, Protocol):
    """Supports incremental token, reasoning, and tool-call streaming."""

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None = None,
    ) -> tuple[str, list[ToolCall]]: ...


@runtime_checkable
class ResettableModel(Model, Protocol):
    """Supports resetting per-task state between benchmark tasks or test runs."""

    def reset(self) -> None: ...


@runtime_checkable
class CacheAwareModel(Model, Protocol):
    """Supports dynamic prompt cache TTL control and token telemetry."""

    def set_cache_ttl(self, ttl: str | None) -> str | None: ...

    def get_cache_stats(self) -> dict[str, Any]: ...


@runtime_checkable
class ReasoningAwareModel(Model, Protocol):
    """Supports dynamic reasoning / thinking effort control."""

    def set_reasoning_effort(self, effort: str | None) -> str | None: ...

    def get_reasoning_effort(self) -> str | None: ...


@runtime_checkable
class DeadlineAwareModel(Model, Protocol):
    """Accepts a task deadline to bound in-flight HTTP requests."""

    def set_deadline(self, deadline: float | None) -> None: ...


class ModelCancelledError(RuntimeError):
    """Raised when a cancel probe reports that the user aborted the operation.

    Raised across in-flight HTTP requests (DNS/connect/TLS/TTFB/body/SSE reads),
    retry/backoff waits, tool/subprocess execution, and step boundaries.
    """


@runtime_checkable
class CancellableModel(Model, Protocol):
    """Can abort an in-flight request, retry wait, or active SSE stream on cancel.

    The probe is polled across non-blocking socket waits (``cancel_poll_interval``),
    retry/backoff waits, and SSE stream lines, so it must be cheap and must not
    block. ``None`` disables probing entirely, which is the default outside
    interactive sessions.
    """

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None: ...


@runtime_checkable
class RateLimitAwareModel(Model, Protocol):
    """Tracks cumulative rate-limit throttling duration."""

    total_rate_limit_wait_s: float


@runtime_checkable
class UsageReportingModel(Model, Protocol):
    """Reports normalized token counts and cache hit rates per generation step."""

    def get_last_step_usage(self) -> dict[str, Any]: ...


@runtime_checkable
class AssistantMetadataModel(Model, Protocol):
    """Exposes opaque assistant response fields (e.g. reasoning_content) for replay."""

    def get_last_assistant_fields(self) -> dict[str, Any]: ...


@runtime_checkable
class NamedModel(Model, Protocol):
    """Exposes its model name identifier."""

    model: str


@runtime_checkable
class EndpointAwareModel(Model, Protocol):
    """Exposes its HTTP endpoint URL."""

    endpoint: str


@runtime_checkable
class ProviderAwareModel(Model, Protocol):
    """Exposes its underlying provider name."""

    provider: str


@runtime_checkable
class ContextWindowAwareModel(Model, Protocol):
    """Supports querying the model's live context window size."""

    def get_context_window(self) -> int | None: ...


@runtime_checkable
class Compactor(Protocol):
    """Pluggable strategy that collapses older conversation turns into a summary message."""

    def compact(
        self,
        messages: Sequence[Message],
        *,
        modified_files: Sequence[str] = (),
        max_context_tokens: int = 0,
    ) -> Message: ...


@runtime_checkable
class ToolProvider(Protocol):
    """Lifecycle-aware provider of tools and optional prompt summary."""

    name: str

    def startup(self, env: Any) -> None: ...

    def get_tools(self) -> Sequence[Any]: ...

    def prompt_summary(self) -> str: ...

    def teardown(self) -> None: ...


@runtime_checkable
class CodeModeHelperProvider(Protocol):
    """Optional capability for a ToolProvider to inject helpers into ``code_mode``."""

    def get_code_mode_helpers(self) -> Sequence[Any]: ...


@runtime_checkable
class SubagentWorkspaceHandle(Protocol):
    """Handle for an isolated child subagent workspace with guaranteed teardown."""

    env: Any

    def finish(
        self,
        *,
        succeeded: bool,
        exit_code: int,
        run_dir: Any = None,
    ) -> tuple[int, str]: ...

    def cleanup(self) -> None: ...


@runtime_checkable
class SubagentWorkspaceProvider(Protocol):
    """Optional capability for a ``ToolProvider`` to isolate subagents in separate workspaces."""

    def can_isolate_subagent(self, env: Any, spec: Any) -> bool: ...

    def create_isolated_subagent_workspace(
        self,
        parent_env: Any,
        *,
        agent: str,
        task: str,
        run_dir: Any = None,
    ) -> SubagentWorkspaceHandle: ...


@runtime_checkable
class ModelProvider(Protocol):
    """Pluggable backend factory capable of constructing custom ``Model`` instances."""

    name: str

    def supports(self, connection: Any) -> bool: ...

    def create_model(
        self,
        connection: Any,
        *,
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
        global_dir: Any = None,
        config: Mapping[str, Any] | None = None,
    ) -> Model: ...


@runtime_checkable
class ModelCatalogProvider(Protocol):
    """Optional capability for a ``ModelProvider`` to list discoverable models dynamically."""

    name: str

    def list_models(
        self,
        *,
        config: Mapping[str, Any] | None = None,
        registry: Mapping[str, Mapping[str, Any]] | None = None,
        global_dir: Any = None,
    ) -> Sequence[str | Mapping[str, Any]]: ...


@runtime_checkable
class AuthFlowProvider(Protocol):
    """Optional login flow handler contributed by a model or auth plugin."""

    provider: str

    def login(
        self,
        *,
        global_dir: Any,
        config: Mapping[str, Any] | None = None,
        profile: Mapping[str, Any] | None = None,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> Mapping[str, Any]: ...
