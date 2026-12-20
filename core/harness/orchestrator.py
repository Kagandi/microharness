"""Core :class:`Harness` orchestrator wiring config, environment, and collaborators."""

from __future__ import annotations

import math
import sys
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import timezone
from pathlib import Path
from typing import Any, Callable

from core.auth import load_auth_plugins
from core.checkpoint_replay import DEFAULT_REPLAY_AGENT, RunCheckpoint
from core.checkpoints import CheckpointManager, UndoResult
from core.commands import Command, resolve_slash_input
from core.config import (
    PROJECT_TRUST_NOTICE,
    ConfigLayers,
    HarnessConfig,
    ResolvedConfig,
    _parse_optional_positive_number,
    get_default_global_dir,
    normalize_permission_mode,
    resolve_project_tool_trust,
)
from core.environment import Environment, GuardedEnvironment
from core.evaluator import Evaluator
from core.finalization import (
    RunMetrics,
    bind_subagent_budget,
    evaluate_run,
    finalize_run_result,
    make_run_cost_getter,
    snapshot_subagent_usage,
)
from core.harness.checkpoint import run_from_checkpoint as _run_from_checkpoint_fn
from core.harness.interactive import (
    build_tui_state as _build_tui_state_fn,
)
from core.harness.interactive import (
    dispatch_interactive_input as _dispatch_interactive_input_fn,
)
from core.harness.interactive import (
    make_router as _make_router_fn,
)
from core.harness.interactive import (
    run_tui_session as _run_tui_session_fn,
)
from core.harness.models import ModelSessionManager
from core.harness.tools import ToolBootstrapper
from core.hooks import HookProtocol, HookRegistry, build_hook_registry, parse_hook_specs
from core.interactive import CommandRouter, SessionUI, TurnState
from core.loop import AgentLoop
from core.memory import Memory
from core.model import (
    CacheAwareModel,
    ContextWindowAwareModel,
    DeadlineAwareModel,
    Model,
    ReasoningAwareModel,
)
from core.plugins import load_model_plugins
from core.presets import AgentPreset, resolve_preset
from core.prompts import (
    assemble_harness_system_prompt,
    collect_provider_prompt_summaries,
    load_preset_agents_instructions,
    resolve_base_system_prompt,
)
from core.protocols import (
    AuthFlowProvider,
    CancellableModel,
    Compactor,
    ModelProvider,
    StreamCallback,
    StreamingModel,
    ToolProvider,
)
from core.providers import resolve_model_context_tokens
from core.session import (
    CliStreamRenderer,
    find_recent_sessions,
    load_session,
    rate_limit_wait,
    run_steps,
)
from core.skills import Skill, render_skills_index
from core.subagents import Subagent, SubagentTool
from core.tools import Tool, ToolRegistry
from core.tracer import ActionFormatter, Tracer
from core.types import (
    ContentPart,
    Message,
    MessageContent,
    RunResult,
    Task,
    build_multimodal_content,
)
from core.usage import extract_reported_cost, summarize_run_attribution


class Harness:
    """The orchestrator / chassis that hosts, constrains, traces, and evaluates the agent loop."""

    def __init__(
        self,
        model: Model,
        workspace_dir: Path | str | None = None,
        global_dir: Path | str | None = None,
        sandbox: bool | None = None,
        docker: bool | None = None,
        docker_image: str | None = None,
        tools: list[Tool] | None = None,
        custom_tools: list[Tool] | None = None,
        extra_tools: list[Tool] | None = None,
        auto_discover_tools: bool | None = None,
        disable_default_tools: bool | None = None,
        trust_project_tools: bool | None = None,
        evaluator: Evaluator | None = None,
        runs_dir: Path | str | None = None,
        max_tool_tokens: int | None = None,
        max_context_tokens: int | None = None,
        trigger_ratio: float | None = None,
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
        max_step_retries: int | None = None,
        step_retry_delay: float | None = None,
        action_formatters: dict[str, ActionFormatter] | None = None,
        verbose: bool = True,
        require_finish_tool: bool = False,
        guard_incomplete_turns: bool = False,
        docker_network: str | None = None,
        allow_network_tools: bool | None = None,
        bash_timeout: float | None = None,
        subagent_max_steps: int | None = None,
        max_cost_usd: float | None = None,
        max_completion_tokens: int | None = None,
        hooks: HookRegistry
        | Mapping[str, Any]
        | Iterable[HookProtocol | Mapping[str, Any]]
        | None = None,
        disabled_hooks: Sequence[str] | None = None,
        include_default_hooks: bool | None = None,
        finish_verification_gate: bool | None = None,
        finish_gate_require_unfiltered: bool | None = None,
        finish_review_gate: bool | None = None,
        finish_review_gate_model: str | None = None,
        finish_review_gate_effort: str | None = None,
        finish_review_gate_max_cost_usd: float | None = None,
        include_tool_docs: bool | None = None,
        include_inspection_tools: bool | None = None,
        tool_search_keep_schemas_static: bool | None = None,
        permission_mode: str | None = None,
        checkpoints: bool | None = None,
        checkpoint_workspace_snapshot: bool | None = None,
        tool_providers: Sequence[ToolProvider] | None = None,
        model_providers: Sequence[ModelProvider] | None = None,
        auth_flows: Sequence[AuthFlowProvider] | None = None,
        plugin_provider_profiles: Mapping[str, Mapping[str, Any]] | None = None,
        enable_plugins: bool | None = None,
        enable_entrypoint_plugins: bool | None = None,
        enable_code_mode: bool | None = None,
        plugins: Mapping[str, Mapping[str, Any]] | None = None,
        disabled_plugins: Sequence[str] | None = None,
        plugin_options: Mapping[str, Any] | None = None,
        enable_mcp: bool | None = None,
        mcp_mode: str | None = None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
        confirm_handler: Callable[[str, str], bool] | None = None,
        docker_memory: str | None = None,
        docker_cpus: float | None = None,
        docker_pids_limit: int | None = None,
        preset: AgentPreset | str | Path | None = None,
        stream: bool | None = None,
        compactor: Compactor | None = None,
    ):
        self.model = model
        self._models = ModelSessionManager(self)
        self._tool_bootstrapper = ToolBootstrapper(self)

        config_hook_arg, extra_hook_items = self._parse_hooks_arg(hooks)
        merged_plugin_options = self._merge_plugin_options(
            plugin_options,
            enable_mcp=enable_mcp,
            mcp_mode=mcp_mode,
            mcp_servers=mcp_servers,
        )
        config_spec = HarnessConfig(
            sandbox=sandbox,
            docker=docker,
            docker_image=docker_image,
            docker_network=docker_network,
            auto_discover_tools=auto_discover_tools,
            allow_network_tools=allow_network_tools,
            disable_default_tools=disable_default_tools,
            runs_dir=runs_dir,
            max_tool_tokens=max_tool_tokens,
            max_context_tokens=max_context_tokens,
            trigger_ratio=trigger_ratio,
            cache_ttl=cache_ttl,
            reasoning_effort=reasoning_effort,
            max_step_retries=max_step_retries,
            step_retry_delay=step_retry_delay,
            bash_timeout=bash_timeout,
            subagent_max_steps=subagent_max_steps,
            max_cost_usd=max_cost_usd,
            max_completion_tokens=max_completion_tokens,
            hooks=config_hook_arg,
            disabled_hooks=disabled_hooks,
            include_default_hooks=include_default_hooks,
            finish_verification_gate=finish_verification_gate,
            finish_gate_require_unfiltered=finish_gate_require_unfiltered,
            finish_review_gate=finish_review_gate,
            finish_review_gate_model=finish_review_gate_model,
            finish_review_gate_effort=finish_review_gate_effort,
            finish_review_gate_max_cost_usd=finish_review_gate_max_cost_usd,
            include_tool_docs=include_tool_docs,
            include_inspection_tools=include_inspection_tools,
            tool_search_keep_schemas_static=tool_search_keep_schemas_static,
            permission_mode=permission_mode,
            checkpoints=checkpoints,
            checkpoint_workspace_snapshot=checkpoint_workspace_snapshot,
            enable_plugins=enable_plugins,
            enable_entrypoint_plugins=enable_entrypoint_plugins,
            enable_code_mode=enable_code_mode,
            plugins=plugins,
            disabled_plugins=disabled_plugins,
            plugin_options=merged_plugin_options,
            docker_memory=docker_memory,
            docker_cpus=docker_cpus,
            docker_pids_limit=docker_pids_limit,
            stream=stream,
        )
        cfg = self._init_config_and_plugins(
            workspace_dir=workspace_dir,
            global_dir=global_dir,
            preset=preset,
            trust_project_tools=trust_project_tools,
            explicit_max_context=max_context_tokens,
            config_spec=config_spec,
        )
        self._init_tools_and_hooks(
            cfg=cfg,
            hooks=hooks,
            extra_hook_items=extra_hook_items,
            tools=tools,
            custom_tools=custom_tools,
            extra_tools=extra_tools,
            tool_providers=tool_providers,
            confirm_handler=confirm_handler,
        )
        self._init_model_and_memory(
            evaluator=evaluator,
            action_formatters=action_formatters,
            verbose=verbose,
            require_finish_tool=require_finish_tool,
            guard_incomplete_turns=guard_incomplete_turns,
            model_providers=model_providers,
            auth_flows=auth_flows,
            plugin_provider_profiles=plugin_provider_profiles,
            compactor=compactor,
        )

    # ------------------------------------------------------------------
    # Stage 1-3 initialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_hooks_arg(
        hooks: HookRegistry | Mapping[str, Any] | Iterable[HookProtocol | Mapping[str, Any]] | None,
    ) -> tuple[Mapping[str, Any] | None, list[HookProtocol | Mapping[str, Any]]]:
        """Normalizes mapping or iterable hook arguments for config resolution and registration."""
        config_hook_arg: Mapping[str, Any] | None = None
        extra_hook_items: list[HookProtocol | Mapping[str, Any]] = []
        if isinstance(hooks, Mapping):
            config_hook_arg = {str(k): v for k, v in hooks.items()}
        elif isinstance(hooks, Iterable) and not isinstance(hooks, (str, bytes, HookRegistry)):
            for item in hooks:
                if isinstance(item, Mapping):
                    extra_hook_items.extend(parse_hook_specs([item], scope="explicit"))
                else:
                    extra_hook_items.append(item)
        return config_hook_arg, extra_hook_items

    @staticmethod
    def _merge_plugin_options(
        plugin_options: Mapping[str, Any] | None,
        *,
        enable_mcp: bool | None,
        mcp_mode: str | None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None,
    ) -> dict[str, Any]:
        merged = dict(plugin_options) if plugin_options else {}
        if enable_mcp is not None:
            merged["enable_mcp"] = enable_mcp
        if mcp_mode is not None:
            merged["mcp_mode"] = mcp_mode
        if mcp_servers is not None:
            merged["mcp_servers"] = mcp_servers
        return merged

    def _init_config_and_plugins(
        self,
        *,
        workspace_dir: Path | str | None,
        global_dir: Path | str | None,
        preset: AgentPreset | str | Path | None,
        trust_project_tools: bool | None,
        explicit_max_context: int | None,
        config_spec: HarnessConfig,
    ) -> ResolvedConfig:
        """Stage 1: resolve preset, cascading config layers, trust boundary, and plugin options."""
        self.explicit_workspace_dir = Path(workspace_dir).resolve() if workspace_dir else None
        self.global_dir = (
            Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
        )
        self.preset = (
            resolve_preset(
                preset,
                workspace=self.explicit_workspace_dir,
                global_dir=self.global_dir,
            )
            if preset is not None
            else None
        )
        self.layers = ConfigLayers.load(
            self.global_dir,
            self.explicit_workspace_dir,
            preset_config=self.preset.config if self.preset else None,
            preset_scope=self.preset.scope if self.preset else "global",
            inherit_global=self.preset.inherit_global if self.preset else True,
            inherit_project=self.preset.inherit_project if self.preset else True,
        )
        self.global_config = self.layers.global_config
        self.project_config = self.layers.project_config
        self.merged_config = self.layers.merged

        cfg = config_spec.resolve(self.layers)
        self._apply_resolved_config(cfg, explicit_max_context=explicit_max_context)
        self.trust_project_tools, project_claim_ignored = resolve_project_tool_trust(
            trust_project_tools, self.layers
        )
        if project_claim_ignored:
            print(f"⚠️ Notice: {PROJECT_TRUST_NOTICE}", file=sys.stderr)
        return cfg

    def _apply_resolved_config(
        self,
        cfg: ResolvedConfig,
        *,
        explicit_max_context: int | None,
    ) -> None:
        """Applies resolved ``ResolvedConfig`` attributes onto the harness instance."""
        self.sandbox = cfg.sandbox
        self.docker = cfg.docker
        self.docker_image = cfg.docker_image
        self.docker_network = cfg.docker_network
        self.auto_discover_tools = cfg.auto_discover_tools
        self.allow_network_tools = cfg.allow_network_tools
        self.disable_default_tools = cfg.disable_default_tools
        self.runs_dir = (
            cfg.runs_dir.resolve() if cfg.runs_dir else (self.global_dir / "runs").resolve()
        )
        self.max_tool_tokens = cfg.max_tool_tokens
        self.max_context_tokens = cfg.max_context_tokens
        if (
            explicit_max_context is None
            and resolve_model_context_tokens(None, self.layers.merged, {}) is None
            and isinstance(self.model, ContextWindowAwareModel)
        ):
            detected = self.model.get_context_window()
            if type(detected) is int and detected > 0:
                self.max_context_tokens = detected
        self.trigger_ratio = cfg.trigger_ratio
        self.cache_ttl = cfg.cache_ttl
        self.reasoning_effort = cfg.reasoning_effort
        self.max_step_retries = cfg.max_step_retries
        self.step_retry_delay = cfg.step_retry_delay
        self.bash_timeout = cfg.bash_timeout
        self.subagent_max_steps = cfg.subagent_max_steps
        self.max_cost_usd: float | None = cfg.max_cost_usd
        self.max_completion_tokens: int | None = cfg.max_completion_tokens
        self.include_tool_docs = cfg.include_tool_docs
        self.include_inspection_tools = cfg.include_inspection_tools
        self.tool_search_keep_schemas_static = cfg.tool_search_keep_schemas_static
        self.permission_mode = cfg.permission_mode
        self.checkpoints_enabled = cfg.checkpoints
        self.checkpoint_workspace_snapshot: bool = cfg.checkpoint_workspace_snapshot
        self.enable_plugins = cfg.enable_plugins
        self.enable_entrypoint_plugins = cfg.enable_entrypoint_plugins
        self.enable_code_mode = cfg.enable_code_mode
        self.plugin_configs = cfg.plugins
        self.disabled_plugins = cfg.disabled_plugins
        self.plugin_options = cfg.plugin_options
        self.docker_memory = cfg.docker_memory
        self.docker_cpus = cfg.docker_cpus
        self.docker_pids_limit = cfg.docker_pids_limit
        self.stream: bool = cfg.stream
        self.finish_verification_gate: bool = cfg.finish_verification_gate
        self.finish_gate_require_unfiltered: bool = cfg.finish_gate_require_unfiltered
        self.finish_review_gate: bool = cfg.finish_review_gate
        self.finish_review_gate_model: str | None = cfg.finish_review_gate_model
        self.finish_review_gate_effort: str | None = cfg.finish_review_gate_effort
        self.finish_review_gate_max_cost_usd: float | None = cfg.finish_review_gate_max_cost_usd

    def _init_tools_and_hooks(
        self,
        *,
        cfg: ResolvedConfig,
        hooks: HookRegistry | Mapping[str, Any] | Iterable[HookProtocol | Mapping[str, Any]] | None,
        extra_hook_items: list[HookProtocol | Mapping[str, Any]],
        tools: list[Tool] | None,
        custom_tools: list[Tool] | None,
        extra_tools: list[Tool] | None,
        tool_providers: Sequence[ToolProvider] | None,
        confirm_handler: Callable[[str, str], bool] | None,
    ) -> None:
        """Stage 2: wire hook registry (including plugin hooks), tool overrides, and providers."""
        if isinstance(hooks, HookRegistry):
            self.hooks = hooks
            for name in cfg.disabled_hooks:
                self.hooks.disable(name)
        else:
            plugin_hook_specs = [
                spec
                for p_disc in self._tool_bootstrapper.discover_enabled_plugins(
                    self.explicit_workspace_dir
                ).values()
                for spec in p_disc.manifest.hooks
            ]
            self.hooks = build_hook_registry(
                include_defaults=cfg.include_default_hooks,
                hook_specs=tuple(plugin_hook_specs) + cfg.hooks,
                extra_hooks=extra_hook_items,
                disabled_hooks=cfg.disabled_hooks,
                trust_project_hooks=self.trust_project_tools,
                finish_verification_gate=cfg.finish_verification_gate,
                finish_gate_require_unfiltered=cfg.finish_gate_require_unfiltered,
                finish_review_gate=cfg.finish_review_gate,
                finish_review_gate_model=cfg.finish_review_gate_model,
                finish_review_gate_effort=cfg.finish_review_gate_effort,
                finish_review_gate_max_cost_usd=cfg.finish_review_gate_max_cost_usd,
            )

        self.custom_tools = tools if tools is not None else custom_tools
        self.extra_tools = list(extra_tools or [])
        self.explicit_tool_providers = list(tool_providers or [])
        self.confirm_handler = confirm_handler

    def _init_model_and_memory(
        self,
        *,
        evaluator: Evaluator | None,
        action_formatters: dict[str, ActionFormatter] | None,
        verbose: bool,
        require_finish_tool: bool,
        guard_incomplete_turns: bool = False,
        model_providers: Sequence[ModelProvider] | None,
        auth_flows: Sequence[AuthFlowProvider] | None,
        plugin_provider_profiles: Mapping[str, Mapping[str, Any]] | None,
        compactor: Compactor | None = None,
    ) -> None:
        """Stage 3: apply model capabilities, load auth/provider plugins, and init runtime state."""
        if compactor is not None and not isinstance(compactor, Compactor):
            raise TypeError(
                "compactor must implement the Compactor protocol (compact()), "
                f"got {type(compactor).__name__}."
            )
        self.compactor: Compactor | None = compactor
        if isinstance(self.model, CacheAwareModel):
            self.model.set_cache_ttl(self.cache_ttl)
        if isinstance(self.model, ReasoningAwareModel):
            self.model.set_reasoning_effort(self.reasoning_effort)
        if self.max_completion_tokens is not None:
            set_limit = getattr(self.model, "set_max_completion_tokens", None)
            if callable(set_limit):
                set_limit(self.max_completion_tokens)

        self.evaluator = evaluator
        self.action_formatters = action_formatters
        self.verbose = verbose
        self.require_finish_tool = bool(require_finish_tool)
        self.guard_incomplete_turns = bool(guard_incomplete_turns)

        self.model_providers: list[ModelProvider] = list(model_providers or [])
        self.auth_flows: list[AuthFlowProvider] = list(auth_flows or [])
        self.plugin_provider_profiles: dict[str, dict[str, Any]] = (
            {str(k).strip().lower(): dict(v) for k, v in plugin_provider_profiles.items()}
            if plugin_provider_profiles is not None
            else {}
        )
        if self.enable_plugins and plugin_provider_profiles is None:
            load_auth_plugins(self.global_dir / "auth")
            config_ws = (
                self._config_workspace(self.explicit_workspace_dir)
                if self.explicit_workspace_dir
                else None
            )
            model_contrib = load_model_plugins(
                self.layers,
                workspace_dir=config_ws,
                global_dir=self.global_dir,
                preset=self.preset,
                trust_project_tools=self.trust_project_tools,
                enable_plugins=self.enable_plugins,
                enable_entrypoint_plugins=self.enable_entrypoint_plugins,
                plugin_options=self.plugin_options,
                explicit_plugins=self.plugin_configs,
                disabled_plugins=self.disabled_plugins,
            )
            self._models.merge_model_plugin_contrib(model_contrib)

        self.provider_registry = self._models.reload_provider_registry()
        self.active_loop: AgentLoop | None = None
        self.active_env: Environment | None = None
        self._active_tool_providers: list[ToolProvider] = []
        self._provider_deferrals: dict[int, tuple[bool, frozenset[str]]] = {}
        self._pending_code_mode_helpers: list[Any] = []
        self._initial_git_head: str | None = None
        self.checkpoint_manager: CheckpointManager | None = None

    # ------------------------------------------------------------------
    # Runtime toggles & session helpers
    # ------------------------------------------------------------------

    def _rate_limit_wait(self) -> float:
        """Cumulative seconds this model has spent honouring provider rate limits."""
        return rate_limit_wait(self.model)

    @property
    def workspace_dir(self) -> Path:
        return (
            self.explicit_workspace_dir if self.explicit_workspace_dir is not None else Path.cwd()
        )

    def get_permission_mode(self) -> str:
        """Returns the active host permission mode ('auto', 'ask', or 'read-only')."""
        return getattr(self, "permission_mode", "auto")

    def set_permission_mode(self, mode: str) -> str:
        """Dynamically switches permission mode ('auto', 'ask', or 'read-only')."""
        normalized = normalize_permission_mode(mode)
        self.permission_mode = normalized
        if isinstance(self.active_env, GuardedEnvironment):
            self.active_env.mode = normalized
        return normalized

    def get_stream(self) -> bool:
        """Returns whether live SSE streaming is enabled for this harness."""
        return bool(getattr(self, "stream", True))

    def set_stream(self, enabled: bool) -> bool:
        """Enables or disables live SSE streaming for subsequent steps."""
        self.stream = bool(enabled)
        return self.stream

    def undo(self) -> UndoResult:
        """Reverts workspace changes (and turn memory) to the latest pre-turn checkpoint."""
        if self.checkpoint_manager is None:
            return UndoResult(ok=False, message="No workspace checkpoints available.")
        memory = self.active_loop.memory if self.active_loop is not None else None
        return self.checkpoint_manager.undo(memory=memory)

    def set_cancel_probe(
        self,
        probe: Callable[[], bool] | None,
        *,
        env: Environment | None = None,
        loop: AgentLoop | None = None,
    ) -> None:
        """Installs or clears cooperative cancellation across model, loop, env, and providers."""
        if isinstance(self.model, CancellableModel):
            self.model.set_cancel_probe(probe)
        if loop is not None:
            loop.cancel_probe = probe
        if env is not None:
            setter = getattr(env, "set_cancel_probe", None)
            if callable(setter):
                setter(probe)
        for provider in self._active_tool_providers:
            setter = getattr(provider, "set_cancel_probe", None)
            if callable(setter):
                setter(probe)

    def find_recent_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        """Finds recent runs in runs_dir with workspace affinity."""
        return find_recent_sessions(self.runs_dir, self.explicit_workspace_dir, limit=limit)

    def load_session(
        self, session_id_or_path: str | Path | None = None
    ) -> tuple[list[Message], dict[str, Any]]:
        """Loads previous session messages and metadata by id, index, path, or recency."""
        selector = None if session_id_or_path is True else session_id_or_path
        return load_session(self.runs_dir, self.explicit_workspace_dir, selector)

    # ------------------------------------------------------------------
    # Model, context-cap & auth session delegation (core/harness/models.py)
    # ------------------------------------------------------------------

    def set_cache_ttl(self, ttl: str | None) -> str | None:
        """Dynamically switches prompt caching duration on the fly ('5m', '1h', or 'off'/None)."""
        return self._models.set_cache_ttl(ttl)

    def get_cache_stats(self) -> dict[str, Any]:
        """Returns prompt cache TTL and token performance metrics."""
        return self._models.get_cache_stats()

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        """Dynamically switches reasoning effort level ('low', 'medium', 'high', numeric budget, or 'off'/None)."""
        return self._models.set_reasoning_effort(effort)

    def get_reasoning_effort(self) -> str | None:
        """Returns the current reasoning effort level or None."""
        return self._models.get_reasoning_effort()

    def get_available_models(self) -> list[dict[str, Any]]:
        """Returns configured, discovered, and plugin-catalog models for dynamic /model switching."""
        return self._models.get_available_models()

    def active_model_name(self) -> str:
        """Display name for the model in use, empty when it does not report one."""
        return self._models.active_model_name()

    def resolve_model_spec(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a user-supplied model name to a canonical spec."""
        return self._models.resolve_model_spec(spec)

    def apply_model_context_tokens(
        self,
        spec: str | dict[str, Any] | None,
        cfg: dict[str, Any] | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
    ) -> int | None:
        """Applies the per-model context cap for ``spec`` in place, honoring preset caps."""
        return self._models.apply_model_context_tokens(spec, cfg=cfg, registry=registry)

    def resolve_subagent_context_tokens(
        self, spec: str | dict[str, Any], model: Model
    ) -> int | None:
        """Resolves a subagent model's context cap without mutating the parent harness."""
        return self._models.resolve_subagent_context_tokens(spec, model)

    def switch_model(self, spec: str | dict[str, Any]) -> tuple[bool, str, Model]:
        """Switches active model dynamically using config and provider registry."""
        return self._models.switch_model(spec)

    def build_subagent_model(
        self, spec: str | dict[str, Any], effort: str | None = None
    ) -> tuple[bool, str, Model]:
        """Resolves and constructs a Model for a subagent without mutating the parent model."""
        return self._models.build_subagent_model(spec, effort=effort)

    def get_auth_statuses(self) -> list[dict[str, Any]]:
        """Returns per-provider credential statuses without exposing full secrets."""
        return self._models.get_auth_statuses()

    def get_auth_flow(self, provider: str) -> AuthFlowProvider | None:
        """Returns a plugin :class:`AuthFlowProvider` registered for ``provider``, if any."""
        return self._models.get_auth_flow(provider)

    def login_provider_flow(
        self,
        provider: str,
        *,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> tuple[bool, str]:
        """Runs a registered :class:`AuthFlowProvider` for ``provider`` and stores credentials."""
        return self._models.login_provider_flow(provider, prompt_fn=prompt_fn, secret_fn=secret_fn)

    def resolve_auth_provider(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a provider name, alias, or 1-based index into a canonical provider."""
        return self._models.resolve_auth_provider(spec)

    def login_provider(self, provider: str, api_key: str) -> tuple[bool, str]:
        """Saves an API key for ``provider`` to ``<global_dir>/auth.json``."""
        return self._models.login_provider(provider, api_key)

    def logout_provider(self, provider: str) -> tuple[bool, str]:
        """Removes stored credentials for ``provider`` from ``<global_dir>/auth.json``."""
        return self._models.logout_provider(provider)

    # ------------------------------------------------------------------
    # Plugin discovery & tool registry delegation (core/harness/tools.py)
    # ------------------------------------------------------------------

    def _discover_skills(
        self,
        workspace: Path | None,
        *,
        path_base: Path | None = None,
    ) -> dict[str, Skill]:
        return self._tool_bootstrapper.discover_skills(workspace, path_base=path_base)

    def _discover_subagents(self, config_ws: Path | None) -> dict[str, Subagent]:
        return self._tool_bootstrapper.discover_subagents(config_ws)

    def _discover_commands(self, config_ws: Path | None) -> dict[str, Command]:
        return self._tool_bootstrapper.discover_commands(config_ws)

    def _build_tool_providers(
        self,
        *,
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool = False,
        registry_getter: Callable[[], ToolRegistry | None] | None = None,
    ) -> list[ToolProvider]:
        return self._tool_bootstrapper.build_tool_providers(
            allow_network_tools=allow_network_tools,
            sandboxed=sandboxed,
            docker=docker,
            registry_getter=registry_getter,
        )

    def _teardown_tool_providers(self) -> None:
        self._tool_bootstrapper.teardown_tool_providers()

    def get_mcp_info(self) -> dict[str, Any]:
        """Returns configured/active MCP mode and per-server connection statuses."""
        return self._tool_bootstrapper.get_mcp_info()

    def get_mcp_statuses(self) -> list[dict[str, Any]]:
        """Returns per-server MCP status dictionaries for ``/mcp`` and TUI autocomplete."""
        return list(self.get_mcp_info().get("servers") or [])

    def _init_tools(
        self,
        env: Environment,
        *,
        require_finish_tool: bool = False,
        allow_network_tools: bool | None = None,
        bash_timeout: float | None = None,
        sandboxed: bool | None = None,
        agents_instructions: str | None = None,
        skills_index: str | None = None,
        tool_providers: Sequence[ToolProvider] = (),
    ) -> ToolRegistry:
        return self._tool_bootstrapper.init_tools(
            env,
            require_finish_tool=require_finish_tool,
            allow_network_tools=allow_network_tools,
            bash_timeout=bash_timeout,
            sandboxed=sandboxed,
            agents_instructions=agents_instructions,
            skills_index=skills_index,
            tool_providers=tool_providers,
        )

    # ------------------------------------------------------------------
    # Environment, prompt assembly & batch run orchestration
    # ------------------------------------------------------------------

    def _create_environment(
        self,
        workspace: Path,
        logs_dir: Path,
        active_docker: bool,
        active_image: str,
        init_workdir: str | None,
        initial_files: dict[str, str],
        docker_network: str | None = None,
        extra_allowed_reads: Sequence[Path] = (),
    ) -> Environment:
        import core.harness as harness_pkg

        allowed_reads: list[Path] = [logs_dir]
        if self.global_dir and (self.preset is None or self.preset.inherit_global):
            for sub in ["skills", ".skills", "commands", ".commands", "agents", ".agents"]:
                sub_path = self.global_dir / sub
                allowed_reads.append(sub_path)
            allowed_reads.append(self.global_dir / "AGENTS.md")
        if self.preset is not None:
            for sub in ["skills", "subagents", "agents", "commands"]:
                allowed_reads.append(self.preset.path / sub)
            for manifest_name in ("agent.md", "AGENT.md"):
                allowed_reads.append(self.preset.path / manifest_name)
        allowed_reads.extend(extra_allowed_reads)
        if active_docker:
            active_network = docker_network if docker_network is not None else self.docker_network
            env: Environment = harness_pkg.DockerEnvironment(
                image=active_image,
                workspace_dir=workspace,
                logs_dir=logs_dir,
                allowed_read_dirs=allowed_reads,
                cleanup_on_teardown=True,
                init_workdir=init_workdir,
                network=active_network,
                memory_limit=self.docker_memory,
                cpu_limit=self.docker_cpus,
                pids_limit=self.docker_pids_limit,
            )
        else:
            env = Environment(
                workspace_dir=workspace,
                logs_dir=logs_dir,
                allowed_read_dirs=allowed_reads,
                cleanup_on_teardown=False,
            )
        if initial_files:
            env.populate_files(initial_files)
        return GuardedEnvironment(
            env,
            mode=self.permission_mode,
            confirm_handler=self.confirm_handler,
        )

    def _config_workspace(self, runtime_workspace: Path) -> Path:
        """Returns the project directory used for config, steering, and capability discovery."""
        return self.explicit_workspace_dir or runtime_workspace

    def _default_system_prompt(self) -> str:
        """Returns the base system prompt from the active preset or the built-in default."""
        return resolve_base_system_prompt(self.preset)

    def _load_agents_instructions(self, workspace: Path) -> str:
        return load_preset_agents_instructions(workspace, self.global_dir, preset=self.preset)

    def _build_system_prompt(
        self,
        workspace: Path,
        base_prompt: str,
        tool_registry: ToolRegistry,
        use_sandbox: bool,
        *,
        require_finish_tool: bool = False,
        agents_instructions: str | None = None,
        skills_index: str | None = None,
        provider_summaries: Sequence[str] = (),
    ) -> str:
        """Assembles the system prompt from tools, steering, skills, and subagents."""
        config_ws = self._config_workspace(workspace)
        return assemble_harness_system_prompt(
            workspace=workspace,
            config_ws=config_ws,
            base_prompt=base_prompt,
            tool_registry=tool_registry,
            sandboxed=use_sandbox,
            global_dir=self.global_dir,
            preset=self.preset,
            include_tool_docs=self.include_tool_docs,
            require_finish_tool=require_finish_tool,
            agents_instructions=agents_instructions,
            skills_index=skills_index,
            provider_summaries=provider_summaries,
            discover_skills_fn=self._discover_skills,
            discover_subagents_fn=self._discover_subagents,
        )

    def _resolve_run_memory_bounds(
        self,
        *,
        max_context_tokens: int | None,
        trigger_ratio: float | None,
    ) -> tuple[int, float]:
        """Validates per-run context window and compaction trigger overrides."""
        effective_max_context = self.max_context_tokens
        if max_context_tokens is not None:
            if type(max_context_tokens) is not int or max_context_tokens <= 0:
                raise ValueError(
                    f"max_context_tokens must be a positive integer, got {max_context_tokens!r}"
                )
            effective_max_context = (
                min(effective_max_context, max_context_tokens)
                if effective_max_context > 0
                else max_context_tokens
            )
        effective_trigger_ratio = self.trigger_ratio
        if trigger_ratio is not None:
            if (
                isinstance(trigger_ratio, bool)
                or not isinstance(trigger_ratio, (int, float))
                or not math.isfinite(float(trigger_ratio))
                or float(trigger_ratio) <= 0.0
                or float(trigger_ratio) > 1.0
            ):
                raise ValueError(f"trigger_ratio must be in (0, 1], got {trigger_ratio!r}")
            effective_trigger_ratio = float(trigger_ratio)
        return effective_max_context, effective_trigger_ratio

    def _setup_run(
        self,
        task_id: str,
        system_prompt: str,
        initial_instruction: str,
        initial_files: dict[str, str],
        force_sandbox: bool = False,
        docker_image: str | None = None,
        init_workdir: str | None = None,
        require_finish_tool: bool = False,
        docker_network: str | None = None,
        allow_network_tools: bool | None = None,
        bash_timeout: float | None = None,
        initial_images: Sequence[ContentPart] | None = None,
        max_context_tokens: int | None = None,
        trigger_ratio: float | None = None,
        prepare_base_workspace: Callable[[Path], None] | None = None,
        restore_checkpoint_state: Callable[[Environment], None] | None = None,
    ) -> tuple[Environment, ToolRegistry, Memory, Tracer, AgentLoop, Path]:
        import core.harness as harness_pkg

        timestamp = harness_pkg.datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{task_id}_{timestamp}_{uuid.uuid4().hex[:6]}"
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = run_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        use_sandbox = self.sandbox or force_sandbox or (self.explicit_workspace_dir is None)
        workspace = (run_dir / "workspace") if use_sandbox else self.explicit_workspace_dir
        workspace.mkdir(parents=True, exist_ok=True)
        if prepare_base_workspace is not None:
            prepare_base_workspace(workspace)
        config_ws = self._config_workspace(workspace)
        # Container tasks with init_workdir (e.g. Harbor/DeepSWE /app) and synthetic
        # initial_files sandboxes (e.g. Mini-SWE / demos) have their own files inside
        # `workspace`, so avoid leaking host-repo skills from explicit_workspace_dir.
        skills_ws = workspace if (init_workdir or initial_files) else config_ws
        preloaded_skills = (
            self._discover_skills(skills_ws, path_base=workspace)
            if skills_ws != workspace
            else None
        )
        skill_read_paths = (
            [
                Path(skill.path)
                for skill in preloaded_skills.values()
                if skill.scope in ("project", "preset")
            ]
            if preloaded_skills is not None
            else []
        )

        effective_network = docker_network if docker_network is not None else self.docker_network
        base_allow_network = (
            self.allow_network_tools
            if allow_network_tools is None
            else (self.allow_network_tools and allow_network_tools)
        )
        effective_allow_network = base_allow_network and (effective_network != "none")
        active_docker = self.docker or bool(docker_image)

        env = self._create_environment(
            workspace=workspace,
            logs_dir=logs_dir,
            active_docker=active_docker,
            active_image=docker_image or self.docker_image,
            init_workdir=init_workdir,
            initial_files=initial_files,
            docker_network=effective_network,
            extra_allowed_reads=skill_read_paths,
        )
        self.active_env = env
        self._teardown_tool_providers()
        registry_holder: list[ToolRegistry] = []

        def _registry_getter() -> ToolRegistry | None:
            return registry_holder[0] if registry_holder else None

        active_providers = self._build_tool_providers(
            allow_network_tools=effective_allow_network,
            sandboxed=use_sandbox or active_docker,
            docker=active_docker,
            registry_getter=_registry_getter,
        )
        started_providers: list[ToolProvider] = []
        try:
            for provider in active_providers:
                provider.startup(env)
                started_providers.append(provider)
            self._tool_bootstrapper.maybe_start_post_startup_code_mode(
                env=env,
                started_providers=started_providers,
                allow_network_tools=effective_allow_network,
                sandboxed=use_sandbox or active_docker,
                docker=active_docker,
                registry_getter=_registry_getter,
            )
            self._active_tool_providers = started_providers
            self._initial_git_head = env.get_git_head()
            if restore_checkpoint_state is not None:
                base_env = env._inner if isinstance(env, GuardedEnvironment) else env
                restore_checkpoint_state(base_env)
                if self._initial_git_head is None:
                    self._initial_git_head = base_env.get_git_head()
            agents_instructions = self._load_agents_instructions(config_ws)
            skills = (
                preloaded_skills
                if preloaded_skills is not None
                else self._discover_skills(skills_ws, path_base=workspace)
            )
            skills_index = render_skills_index(skills)
            if (not use_sandbox) and self.checkpoints_enabled:
                self.checkpoint_manager = CheckpointManager(
                    workspace_dir=workspace,
                    storage_dir=run_dir / "checkpoints",
                )
            else:
                self.checkpoint_manager = None
            tool_registry = self._init_tools(
                env,
                require_finish_tool=require_finish_tool,
                allow_network_tools=effective_allow_network,
                bash_timeout=bash_timeout,
                sandboxed=use_sandbox,
                agents_instructions=agents_instructions,
                skills_index=skills_index,
                tool_providers=started_providers,
            )
            registry_holder.append(tool_registry)
            provider_summaries = collect_provider_prompt_summaries(started_providers, tool_registry)
            active_system_prompt = self._build_system_prompt(
                workspace,
                system_prompt,
                tool_registry,
                use_sandbox,
                require_finish_tool=require_finish_tool,
                agents_instructions=agents_instructions,
                skills_index=skills_index,
                provider_summaries=provider_summaries,
            )
        except Exception:
            self._active_tool_providers = started_providers
            self._teardown_tool_providers()
            env.teardown()
            raise

        # A batch instruction may itself be a custom command, e.g. "/review src/auth.py".
        effective_instruction = initial_instruction
        if initial_instruction.startswith("/"):
            outcome = resolve_slash_input(
                initial_instruction,
                self._discover_commands(config_ws),
                allow_skills=False,
            )
            if outcome.prompt is not None:
                effective_instruction = outcome.prompt
                if self.verbose:
                    print(f"⚡ {outcome.message}")

        initial_user_prompt: MessageContent = (
            build_multimodal_content(effective_instruction, initial_images)
            if initial_images
            else effective_instruction
        )
        effective_max_context, effective_trigger_ratio = self._resolve_run_memory_bounds(
            max_context_tokens=max_context_tokens,
            trigger_ratio=trigger_ratio,
        )

        memory = Memory(
            system_prompt=active_system_prompt,
            user_prompt=initial_user_prompt,
            max_context_tokens=effective_max_context,
            trigger_ratio=effective_trigger_ratio,
            compactor=self.compactor,
        )
        task = Task(
            id=task_id,
            instruction=effective_instruction,
            initial_files=initial_files,
            require_finish_tool=require_finish_tool,
            docker_network=effective_network,
            allow_network_tools=effective_allow_network,
            bash_timeout=bash_timeout,
        )
        tracer = Tracer(
            task=task,
            output_dir=run_dir,
            workspace=workspace,
            verbose=self.verbose,
            formatters=self.action_formatters,
            model=self.active_model_name() or None,
        )
        loop = AgentLoop(model=self.model, memory=memory, tools=tool_registry)
        self.active_loop = loop

        subagent_tool = tool_registry.get("subagent")
        if isinstance(subagent_tool, SubagentTool):
            subagent_tool.run_dir_getter = lambda: run_dir
            subagent_tool.max_context_tokens_getter = lambda: memory.max_context_tokens
            subagent_tool.trigger_ratio = memory.trigger_ratio
            subagent_tool.on_file_modified = memory.record_modified_file

        return env, tool_registry, memory, tracer, loop, run_dir

    def _execute_steps(
        self,
        loop: AgentLoop,
        tracer: Tracer,
        start_step: int,
        max_steps: int,
        deadline: float | None = None,
        on_finish: Callable[[str], None] | None = None,
        require_finish_tool: bool = False,
        on_stream: StreamCallback | None = None,
        max_cost_usd: float | None = None,
        cost_getter: Callable[[], float | None] | None = None,
    ) -> tuple[bool, str, int]:
        """Drives the agent loop for up to max_steps with retries."""
        effective_stream = on_stream
        if (
            effective_stream is None
            and self.stream
            and self.verbose
            and isinstance(self.model, StreamingModel)
        ):
            effective_stream = CliStreamRenderer()
        outcome = run_steps(
            self.model,
            loop,
            tracer,
            start_step,
            max_steps,
            deadline=deadline,
            max_retries=self.max_step_retries,
            retry_delay=self.step_retry_delay,
            on_finish=on_finish,
            require_finish_tool=require_finish_tool,
            on_stream=effective_stream,
            max_cost_usd=max_cost_usd,
            cost_getter=cost_getter,
        )
        return outcome.finished, outcome.reason, outcome.next_step

    def _resolve_task_run_params(self, task: Task) -> dict[str, Any]:
        """Validates task overrides and computes effective execution parameters for ``run()``."""
        effective_bash_timeout = (
            task.bash_timeout if task.bash_timeout is not None else self.bash_timeout
        )
        if effective_bash_timeout <= 0:
            raise ValueError(
                f"Unsupported bash_timeout: {effective_bash_timeout}. Must be greater than 0."
            )
        effective_network = (
            task.docker_network if task.docker_network is not None else self.docker_network
        )
        effective_max_cost = (
            _parse_optional_positive_number(
                task.max_cost_usd,
                "max_cost_usd",
                as_float=True,
                default=self.max_cost_usd,
            )
            if task.max_cost_usd is not None
            else self.max_cost_usd
        )
        force_sandbox = bool(task.initial_files) or bool(task.init_workdir)
        return {
            "system_prompt": task.system_prompt or self._default_system_prompt(),
            "require_finish": bool(self.require_finish_tool or task.require_finish_tool),
            "active_docker": self.docker or bool(task.docker_image),
            "active_image": task.docker_image or self.docker_image,
            "effective_network": effective_network,
            "effective_allow_network": (
                self.allow_network_tools
                and task.allow_network_tools
                and (effective_network != "none")
            ),
            "effective_bash_timeout": effective_bash_timeout,
            "effective_max_cost": effective_max_cost,
            "force_sandbox": force_sandbox,
            "use_sandbox": self.sandbox or force_sandbox or (self.explicit_workspace_dir is None),
        }

    def _log_task_banner(
        self,
        task: Task,
        env: Environment,
        *,
        active_docker: bool,
        active_image: str,
        effective_network: str | None,
        effective_allow_network: bool,
    ) -> None:
        if not self.verbose:
            return
        print(f"\n🚀 Starting Harness for Task: {task.id}")
        print(f"📁 Workspace: {env.workspace_dir}")
        if active_docker:
            net_label = f", network: {effective_network}" if effective_network else ""
            print(f"🐳 Docker Sandbox: ACTIVE ({active_image}{net_label})")
        if not effective_allow_network:
            print("🔒 Network tools: DISABLED")
        print(f"📝 Instruction: {task.instruction.strip()}\n")
        if task.images:
            print(f"🖼️  Attached {len(task.images)} image(s)\n")

    def _collect_run_metrics(
        self,
        *,
        env: Environment,
        tracer: Tracer,
        subagent_tool: Any,
        start_cost: float | None,
        start_rl_wait: float,
        duration_s: float,
        finish_reason: str,
    ) -> RunMetrics:
        """Evaluates workspace output and captures usage/cost metrics for the finished run."""
        steps = list(tracer.steps)
        patch_diff = env.get_git_patch(base_ref=self._initial_git_head)
        eval_result = evaluate_run(self.evaluator, env, steps, verbose=self.verbose)
        c_stats = self.get_cache_stats()
        if not isinstance(c_stats, dict):
            c_stats = {"cache_ttl": self.cache_ttl}
        sub_steps, sub_usage, sub_cost = snapshot_subagent_usage(subagent_tool)
        attribution = summarize_run_attribution(
            (step.usage for step in steps),
            c_stats,
            start_cost_usd=start_cost,
            subagent_usage=sub_usage,
            subagent_cost_usd=sub_cost,
        )
        rl_wait = max(0.0, self._rate_limit_wait() - start_rl_wait)
        return RunMetrics(
            finish_reason=finish_reason,
            steps=steps,
            duration_s=duration_s,
            eval_result=eval_result,
            patch_diff=patch_diff,
            attribution=attribution,
            subagent_steps=sub_steps,
            rate_limit_wait_s=rl_wait,
            cache_stats=c_stats,
            start_cost=start_cost,
        )

    def _cleanup_task_run(self, *, subagent_tool: Any, env: Environment) -> None:
        """Clears per-run budget/deadline bindings and tears down checkpoints, providers, and env."""
        if isinstance(subagent_tool, SubagentTool):
            subagent_tool.remaining_cost_getter = None
        if isinstance(self.model, DeadlineAwareModel):
            self.model.set_deadline(None)
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.cleanup()
        self._teardown_tool_providers()
        env.teardown()

    def run(self, task: Task) -> RunResult:
        """One-shot batch execution mode (e.g. for benchmarks or tests)."""
        run_start = time.time()
        start_rl_wait = self._rate_limit_wait()
        start_cost = extract_reported_cost(self.get_cache_stats())
        params = self._resolve_task_run_params(task)

        env, tool_registry, _, tracer, loop, run_dir = self._setup_run(
            task_id=task.id,
            system_prompt=params["system_prompt"],
            initial_instruction=task.instruction,
            initial_files=task.initial_files,
            force_sandbox=params["force_sandbox"],
            docker_image=task.docker_image,
            init_workdir=task.init_workdir,
            require_finish_tool=params["require_finish"],
            docker_network=params["effective_network"],
            allow_network_tools=params["effective_allow_network"],
            bash_timeout=params["effective_bash_timeout"],
            initial_images=task.images,
            max_context_tokens=task.max_context_tokens,
            trigger_ratio=task.trigger_ratio,
        )

        subagent_tool = tool_registry.get("subagent")
        effective_max_cost: float | None = params["effective_max_cost"]
        cost_getter = make_run_cost_getter(
            lambda: tracer.steps,
            self.get_cache_stats,
            subagent_tool,
            0,
            start_cost,
        )
        bind_subagent_budget(subagent_tool, cost_getter, effective_max_cost)

        try:
            self._log_task_banner(
                task,
                env,
                active_docker=params["active_docker"],
                active_image=params["active_image"],
                effective_network=params["effective_network"],
                effective_allow_network=params["effective_allow_network"],
            )
            task_deadline = (run_start + task.timeout_seconds) if task.timeout_seconds else None
            if isinstance(self.model, DeadlineAwareModel):
                self.model.set_deadline(task_deadline)

            if self.checkpoint_manager is not None:
                self.checkpoint_manager.create(label=task.id)

            _, finish_reason, _ = self._execute_steps(
                loop=loop,
                tracer=tracer,
                start_step=1,
                max_steps=task.max_steps,
                deadline=task_deadline,
                require_finish_tool=params["require_finish"],
                max_cost_usd=effective_max_cost,
                cost_getter=cost_getter if effective_max_cost is not None else None,
            )
            metrics = self._collect_run_metrics(
                env=env,
                tracer=tracer,
                subagent_tool=subagent_tool,
                start_cost=start_cost,
                start_rl_wait=start_rl_wait,
                duration_s=time.time() - run_start,
                finish_reason=finish_reason,
            )
            return finalize_run_result(
                task=task,
                env=env,
                tracer=tracer,
                run_dir=run_dir,
                duration_s=time.time() - run_start,
                finish_reason=metrics.finish_reason,
                eval_result=metrics.eval_result,
                patch_diff=metrics.patch_diff,
                attribution=metrics.attribution,
                cache_stats=metrics.cache_stats,
                start_cost=metrics.start_cost,
                subagent_steps=metrics.subagent_steps,
                rate_limit_wait_s=metrics.rate_limit_wait_s,
                effective_max_cost=effective_max_cost,
                verbose=self.verbose,
                snapshot_workspace=self.checkpoint_workspace_snapshot,
            )
        finally:
            self._cleanup_task_run(subagent_tool=subagent_tool, env=env)

    # ------------------------------------------------------------------
    # Checkpoint replay delegation (core/harness/checkpoint.py)
    # ------------------------------------------------------------------

    def run_from_checkpoint(
        self,
        checkpoint: RunCheckpoint,
        *,
        task: Task | None = None,
        agent: str = DEFAULT_REPLAY_AGENT,
        followup_instruction: str | None = None,
        base_workspace: Path | str | None = None,
        ignore_paths: Sequence[Path] = (),
        leak_guard: bool | None = None,
        extra_leak_markers: Sequence[str] = (),
        override_subagent_model: bool = False,
        subagent_effort_override: str | None = None,
    ) -> RunResult:
        """Executes a parent continuation or subagent branch on top of ``checkpoint``."""
        return _run_from_checkpoint_fn(
            self,
            checkpoint,
            task=task,
            agent=agent,
            followup_instruction=followup_instruction,
            base_workspace=base_workspace,
            ignore_paths=ignore_paths,
            leak_guard=leak_guard,
            extra_leak_markers=extra_leak_markers,
            override_subagent_model=override_subagent_model,
            subagent_effort_override=subagent_effort_override,
        )

    # ------------------------------------------------------------------
    # Interactive & TUI delegation (core/harness/interactive.py)
    # ------------------------------------------------------------------

    def _make_router(
        self,
        memory: Memory,
        custom_commands: dict[str, Command],
        skills: dict[str, Skill],
        ui: SessionUI,
        workspace_dir: Path | None,
        tracer: Tracer | None,
        turns: TurnState,
        *,
        allow_bare_words: bool = True,
        subagents: dict[str, Subagent] | None = None,
        checkpoints: CheckpointManager | None = None,
        pending_images: list[tuple[ContentPart, str]] | None = None,
    ) -> CommandRouter:
        """Builds a command router bound to this harness and the caller's session state."""
        return _make_router_fn(
            self,
            memory,
            custom_commands,
            skills,
            ui,
            workspace_dir,
            tracer,
            turns,
            allow_bare_words=allow_bare_words,
            subagents=subagents,
            checkpoints=checkpoints,
            pending_images=pending_images,
        )

    def _dispatch_interactive_input(
        self,
        user_input: str,
        memory: Memory,
        custom_commands: dict[str, Command],
        skills: dict[str, Skill] | None = None,
        workspace_dir: Path | None = None,
        tracer: Tracer | None = None,
        step_holder: list[int] | None = None,
        subagents: dict[str, Subagent] | None = None,
    ) -> str:
        """Processes an interactive user input line."""
        return _dispatch_interactive_input_fn(
            self,
            user_input,
            memory,
            custom_commands,
            skills=skills,
            workspace_dir=workspace_dir,
            tracer=tracer,
            step_holder=step_holder,
            subagents=subagents,
        )

    def run_interactive(
        self,
        initial_instruction: str | None = None,
        task_id: str = "interactive_session",
        resume: bool | str | Path | None = None,
        initial_images: Sequence[ContentPart] | None = None,
    ) -> None:
        """Interactive multi-turn session (launches full-screen TUI)."""
        self.run_tui(
            initial_instruction=initial_instruction,
            task_id=task_id,
            resume=resume,
            initial_images=initial_images,
        )

    def run_tui(
        self,
        initial_instruction: str | None = None,
        task_id: str = "interactive_session",
        resume: bool | str | Path | None = None,
        initial_images: Sequence[ContentPart] | None = None,
    ) -> None:
        """Full-screen interactive TUI with bottom-anchored chat and scrollable activity."""
        _run_tui_session_fn(
            self,
            initial_instruction=initial_instruction,
            task_id=task_id,
            resume=resume,
            initial_images=initial_images,
        )

    def _build_tui_state(
        self,
        state: Any,
        env: Environment,
        commands: dict[str, Command],
        skills: dict[str, Skill],
        *,
        subagents: dict[str, Subagent] | None = None,
    ) -> Any:
        """Seeds the TUI state with session metadata and autocomplete catalogues."""
        return _build_tui_state_fn(
            self,
            state,
            env,
            commands,
            skills,
            subagents=subagents,
        )
