from __future__ import annotations

import math
import re
import sys
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.auth import load_auth_plugins
from core.auth_store import canonicalize_provider
from core.checkpoint_replay import (
    DEFAULT_CONTINUATION_PROMPT,
    DEFAULT_REPLAY_AGENT,
    RunCheckpoint,
    copy_workspace,
    make_leak_guard_handler,
    materialize_checkpoint_workspace,
)
from core.checkpoints import CheckpointManager, UndoResult
from core.commands import (
    Command,
    discover_commands,
    resolve_slash_input,
)
from core.config import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    PROJECT_TRUST_NOTICE,
    ConfigLayers,
    HarnessConfig,
    ResolvedConfig,
    _parse_optional_positive_number,
    get_default_global_dir,
    load_global_config,
    load_project_config,
    normalize_cache_ttl,
    normalize_permission_mode,
    normalize_reasoning_effort,
    resolve_project_tool_trust,
)
from core.discovery import discover_workspace_files
from core.environment import (
    DockerEnvironment,
    Environment,
    GuardedEnvironment,
    is_read_only_environment,
)
from core.evaluator import Evaluator
from core.finalization import (
    RunMetrics,
    bind_subagent_budget,
    evaluate_run,
    finalize_run_result,
    make_run_cost_getter,
    snapshot_subagent_usage,
)
from core.hooks import (
    DEFAULT_FINISH_REVIEW_GATE_AGENT,
    HookProtocol,
    HookRegistry,
    build_hook_registry,
    parse_hook_specs,
)
from core.interactive import (
    TURN,
    CommandContext,
    CommandRouter,
    NullUI,
    SessionUI,
    TuiUI,
    TurnState,
)
from core.loop import AgentLoop
from core.memory import Memory
from core.model import (
    CacheAwareModel,
    ContextWindowAwareModel,
    DeadlineAwareModel,
    Model,
    ProviderAwareModel,
    ReasoningAwareModel,
)
from core.plugins import (
    DiscoveredPlugin,
    PluginContext,
    PluginContribution,
    collect_code_mode_helpers,
    discover_plugins,
    load_model_plugins,
    load_plugin_contribution,
    load_plugin_declarative_components,
    load_plugin_state,
    register_plugin_auth_signers,
    resolve_plugin_deferral,
    resolve_plugin_enabled,
    should_activate_plugin,
)
from core.presets import (
    AgentPreset,
    discover_preset_tools,
    discover_presets,
    resolve_preset,
    resolve_preset_context_cap,
)
from core.prompts import (
    assemble_harness_system_prompt,
    collect_provider_prompt_summaries,
    discover_context_commands,
    discover_context_skills,
    discover_context_subagents,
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
from core.providers import (
    PROVIDER_ALIASES,
    ModelRequest,
    build_model_from_spec,
    get_available_models_from_config,
    inspect_provider_auth_statuses,
    login_provider_credential,
    login_provider_with_flow,
    logout_provider_credential,
    resolve_api_key,
    resolve_auth_flow,
    resolve_auth_provider,
    resolve_connection,
    resolve_model_context_tokens,
    resolve_model_spec,
    resolve_provider,
)
from core.session import (
    CliStreamRenderer,
    extract_session_title,
    find_recent_sessions,
    load_session,
    rate_limit_wait,
    run_steps,
)
from core.skills import (
    Skill,
    discover_skills,
    render_skills_index,
)
from core.subagents import (
    Subagent,
    SubagentTool,
    discover_subagents,
    render_subagents_index,
)
from core.tools import (
    BashTool,
    EditFileTool,
    FinishTool,
    GitReadTool,
    GlobTool,
    GrepTool,
    ReadFileTool,
    Tool,
    ToolCallTool,
    ToolRegistry,
    ToolSearchTool,
    WriteFileTool,
    discover_tool_plugins,
    is_network_tool,
)
from core.tracer import ActionFormatter, Tracer, _format_action_summary
from core.tui_session import TuiTurnRunner, replay_messages
from core.types import (
    ContentPart,
    Message,
    MessageContent,
    RunResult,
    StepTrace,
    Task,
    build_multimodal_content,
)
from core.usage import (
    extract_reported_cost,
    summarize_run_attribution,
)

__all__ = [
    "AgentPreset",
    "Command",
    "Harness",
    "Skill",
    "Subagent",
    "SubagentTool",
    "discover_commands",
    "discover_presets",
    "discover_skills",
    "discover_subagents",
    "get_default_global_dir",
    "load_global_config",
    "load_project_config",
    "render_skills_index",
    "render_subagents_index",
    "resolve_preset",
    "resolve_slash_input",
]


EMPTY_SPEC_ERROR = "Model specification cannot be empty."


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
        config_hook_arg, extra_hook_items = self._parse_hooks_arg(hooks)
        cfg = self._init_config_and_plugins(
            workspace_dir=workspace_dir,
            global_dir=global_dir,
            preset=preset,
            sandbox=sandbox,
            docker=docker,
            docker_image=docker_image,
            docker_network=docker_network,
            auto_discover_tools=auto_discover_tools,
            allow_network_tools=allow_network_tools,
            disable_default_tools=disable_default_tools,
            trust_project_tools=trust_project_tools,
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
            config_hook_arg=config_hook_arg,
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
            plugin_options=plugin_options,
            enable_mcp=enable_mcp,
            mcp_mode=mcp_mode,
            mcp_servers=mcp_servers,
            docker_memory=docker_memory,
            docker_cpus=docker_cpus,
            docker_pids_limit=docker_pids_limit,
            stream=stream,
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
        sandbox: bool | None,
        docker: bool | None,
        docker_image: str | None,
        docker_network: str | None,
        auto_discover_tools: bool | None,
        allow_network_tools: bool | None,
        disable_default_tools: bool | None,
        trust_project_tools: bool | None,
        runs_dir: Path | str | None,
        max_tool_tokens: int | None,
        max_context_tokens: int | None,
        trigger_ratio: float | None,
        cache_ttl: str | None,
        reasoning_effort: str | None,
        max_step_retries: int | None,
        step_retry_delay: float | None,
        bash_timeout: float | None,
        subagent_max_steps: int | None,
        max_cost_usd: float | None,
        max_completion_tokens: int | None,
        config_hook_arg: Mapping[str, Any] | None,
        disabled_hooks: Sequence[str] | None,
        include_default_hooks: bool | None,
        finish_verification_gate: bool | None,
        finish_gate_require_unfiltered: bool | None,
        finish_review_gate: bool | None,
        finish_review_gate_model: str | None,
        finish_review_gate_effort: str | None,
        finish_review_gate_max_cost_usd: float | None,
        include_tool_docs: bool | None,
        include_inspection_tools: bool | None,
        tool_search_keep_schemas_static: bool | None,
        permission_mode: str | None,
        checkpoints: bool | None,
        checkpoint_workspace_snapshot: bool | None,
        enable_plugins: bool | None,
        enable_entrypoint_plugins: bool | None,
        enable_code_mode: bool | None,
        plugins: Mapping[str, Mapping[str, Any]] | None,
        disabled_plugins: Sequence[str] | None,
        plugin_options: Mapping[str, Any] | None,
        enable_mcp: bool | None,
        mcp_mode: str | None,
        mcp_servers: Mapping[str, Mapping[str, Any]] | None,
        docker_memory: str | None,
        docker_cpus: float | None,
        docker_pids_limit: int | None,
        stream: bool | None,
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

        merged_plugin_options = self._merge_plugin_options(
            plugin_options,
            enable_mcp=enable_mcp,
            mcp_mode=mcp_mode,
            mcp_servers=mcp_servers,
        )
        cfg = HarnessConfig(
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
        ).resolve(self.layers)

        self._apply_resolved_config(
            cfg,
            explicit_max_context=max_context_tokens,
        )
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
                for p_disc in self._discover_enabled_plugins(self.explicit_workspace_dir).values()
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
            self._merge_model_plugin_contrib(model_contrib)

        self.provider_registry = self._reload_provider_registry()
        self.active_loop: AgentLoop | None = None
        self.active_env: Environment | None = None
        self._active_tool_providers: list[ToolProvider] = []
        self._provider_deferrals: dict[int, tuple[bool, frozenset[str]]] = {}
        self._pending_code_mode_helpers: list[Any] = []
        self._initial_git_head: str | None = None
        self.checkpoint_manager: CheckpointManager | None = None

    def _reload_provider_registry(self) -> dict[str, dict[str, Any]]:
        from core.model import load_provider_registry

        return load_provider_registry(
            global_dir=self.global_dir,
            project_dir=self.explicit_workspace_dir,
            inline_providers=self.merged_config.get("providers"),
            plugin_providers=self.plugin_provider_profiles,
        )

    def _rate_limit_wait(self) -> float:
        """Cumulative seconds this model has spent honouring provider rate limits."""
        return rate_limit_wait(self.model)

    @property
    def workspace_dir(self) -> Path:
        return (
            self.explicit_workspace_dir if self.explicit_workspace_dir is not None else Path.cwd()
        )

    def set_cache_ttl(self, ttl: str | None) -> str | None:
        """Dynamically switches prompt caching duration on the fly ('5m', '1h', or 'off'/None)."""
        self.cache_ttl = normalize_cache_ttl(ttl)
        if isinstance(self.model, CacheAwareModel):
            return self.model.set_cache_ttl(self.cache_ttl)
        return self.cache_ttl

    def get_cache_stats(self) -> dict[str, Any]:
        """Returns prompt cache TTL and token performance metrics."""
        if isinstance(self.model, CacheAwareModel):
            stats = self.model.get_cache_stats()
            if isinstance(stats, dict):
                return stats
        return {"cache_ttl": self.cache_ttl}

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        """Dynamically switches reasoning effort level ('low', 'medium', 'high', numeric budget, or 'off'/None)."""
        self.reasoning_effort = normalize_reasoning_effort(effort)
        if isinstance(self.model, ReasoningAwareModel):
            return self.model.set_reasoning_effort(self.reasoning_effort)
        return self.reasoning_effort

    def get_reasoning_effort(self) -> str | None:
        """Returns the current reasoning effort level or None."""
        if isinstance(self.model, ReasoningAwareModel):
            effort = self.model.get_reasoning_effort()
            if isinstance(effort, str) or effort is None:
                return effort
        return getattr(self, "reasoning_effort", None)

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

    def get_available_models(self) -> list[dict[str, Any]]:
        """Returns configured, discovered, and plugin-catalog models for dynamic /model switching."""
        return get_available_models_from_config(
            self.merged_config,
            self.provider_registry,
            model_providers=self.model_providers,
            global_dir=self.global_dir,
        )

    def active_model_name(self) -> str:
        """Display name for the model in use, empty when it does not report one."""
        return getattr(self.model, "model", "") or ""

    def resolve_model_spec(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a user-supplied model name to a canonical spec.

        Accepts a configured alias from ``models``, the underlying model id of
        one, or a provider name (``openai`` / ``openai/gpt-4o``) present in the
        provider registry. Returns ``(ok, canonical_spec, error)``.
        """
        return resolve_model_spec(spec, self.get_available_models(), self.provider_registry)

    def _canonical_model_spec(
        self, spec: str | dict[str, Any]
    ) -> tuple[bool, str | dict[str, Any] | None, str]:
        """Turns a /model argument (name or 1-based index) into a buildable spec."""
        if not spec:
            return False, None, EMPTY_SPEC_ERROR
        if not isinstance(spec, (str, dict)):
            return (
                False,
                None,
                f"Expected model spec as str or dict, got {type(spec).__name__}",
            )

        if isinstance(spec, dict):
            return True, spec, ""

        clean = spec.strip()
        if not clean:
            return False, None, EMPTY_SPEC_ERROR

        available = self.get_available_models()
        if clean.isdigit():
            index = int(clean) - 1
            if 0 <= index < len(available):
                return True, available[index]["name"], ""
            return (
                False,
                None,
                f"Invalid model selection: index {spec} out of range (1-{len(available)})",
            )

        ok, canonical, error = self.resolve_model_spec(clean)
        if ok:
            return (True, canonical, "")
        if self.model_providers:
            try:
                conn = resolve_connection(
                    clean,
                    config=self.merged_config,
                    registry=self.provider_registry,
                    global_dir=self.global_dir,
                )
                if any(
                    isinstance(mp, ModelProvider) and mp.supports(conn)
                    for mp in self.model_providers
                ):
                    return (True, clean, "")
            except Exception:
                pass
        return (False, None, error)

    def _resolve_model_context_cap(
        self,
        spec: str | dict[str, Any] | None,
        model: Model,
        cfg: dict[str, Any] | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
    ) -> int | None:
        """Resolves a model's context cap via static config, then live ``/models`` probe."""
        value = resolve_model_context_tokens(
            spec,
            self.merged_config if cfg is None else cfg,
            self.provider_registry if registry is None else registry,
        )
        if value is None and isinstance(model, ContextWindowAwareModel):
            value = model.get_context_window()
        return value if type(value) is int and value > 0 else None

    def apply_model_context_tokens(
        self,
        spec: str | dict[str, Any] | None,
        cfg: dict[str, Any] | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
    ) -> int | None:
        """Applies the per-model context cap for ``spec`` in place, honoring preset caps."""
        value = self._resolve_model_context_cap(spec, self.model, cfg=cfg, registry=registry)
        if value is None:
            return None
        preset_cap = resolve_preset_context_cap(self.preset)
        if preset_cap is not None:
            value = min(value, preset_cap)
        self.max_context_tokens = value
        loop = self.active_loop
        memory = getattr(loop, "memory", None) if loop is not None else None
        if memory is not None:
            memory.max_context_tokens = value
        return value

    def resolve_subagent_context_tokens(
        self, spec: str | dict[str, Any], model: Model
    ) -> int | None:
        """Resolves a subagent model's context cap without mutating the parent harness."""
        target_spec: str | dict[str, Any] = spec
        if isinstance(spec, str):
            ok, canonical, _ = self._canonical_model_spec(spec)
            if ok and canonical is not None:
                target_spec = canonical
        return self._resolve_model_context_cap(target_spec, model)

    def switch_model(self, spec: str | dict[str, Any]) -> tuple[bool, str, Model]:
        """Switches active model dynamically using config and provider registry."""
        ok, target_spec, error = self._canonical_model_spec(spec)
        if not ok or target_spec is None:
            return False, error, self.model

        try:
            new_model = build_model_from_spec(
                spec=target_spec,
                config=self.merged_config,
                registry=self.provider_registry,
                cache_ttl=self.cache_ttl,
                reasoning_effort=self.reasoning_effort,
                global_dir=self.global_dir,
                model_providers=self.model_providers,
            )
        except Exception as exc:
            return False, f"Failed to switch model to '{spec}': {exc}", self.model

        self.model = new_model
        if self.max_completion_tokens is not None:
            set_limit = getattr(new_model, "set_max_completion_tokens", None)
            if callable(set_limit):
                set_limit(self.max_completion_tokens)
        if self.active_loop is not None:
            self.active_loop.model = new_model
        applied = self.apply_model_context_tokens(target_spec)
        if applied is None:
            cfg = self.merged_config if isinstance(self.merged_config, dict) else {}
            fallback = DEFAULT_MAX_CONTEXT_TOKENS
            for key in ("max_context_tokens", "max_tokens", "context_tokens"):
                value = cfg.get(key)
                if type(value) is int and value > 0:
                    fallback = value
                    break
            self.max_context_tokens = fallback
            loop = self.active_loop
            memory = getattr(loop, "memory", None) if loop is not None else None
            if memory is not None:
                memory.max_context_tokens = fallback

        provider = getattr(new_model, "provider", "") or ""
        suffix = f" [{provider}]" if provider else ""
        name = self.active_model_name() or str(target_spec)
        return True, f"Switched model to {name}{suffix}", new_model

    def build_subagent_model(
        self, spec: str | dict[str, Any], effort: str | None = None
    ) -> tuple[bool, str, Model]:
        """Resolves and constructs a Model for a subagent without mutating the parent model."""
        ok, target_spec, error = self._canonical_model_spec(spec)
        if not ok or target_spec is None:
            return False, error, self.model

        effective_effort = effort if effort is not None else self.reasoning_effort
        try:
            new_model = build_model_from_spec(
                spec=target_spec,
                config=self.merged_config,
                registry=self.provider_registry,
                cache_ttl=self.cache_ttl,
                reasoning_effort=effective_effort,
                global_dir=self.global_dir,
                model_providers=self.model_providers,
            )
        except Exception as exc:
            return False, f"Failed to build subagent model '{spec}': {exc}", self.model
        return True, "", new_model

    def _merge_model_plugin_contrib(self, contrib: PluginContribution) -> None:
        """Merges plugin-contributed model providers, profiles, signers, and auth flows."""
        if contrib.auth_signers:
            register_plugin_auth_signers(contrib.auth_signers)
        for prov_key, profile in contrib.provider_profiles.items():
            norm_key = str(prov_key).strip().lower()
            if norm_key:
                self.plugin_provider_profiles[norm_key] = {
                    **self.plugin_provider_profiles.get(norm_key, {}),
                    **dict(profile),
                }
        seen_models = {getattr(p, "name", "") or f"id:{id(p)}" for p in self.model_providers}
        for mp in contrib.model_providers:
            mkey = getattr(mp, "name", "") or f"id:{id(mp)}"
            if mkey in seen_models:
                continue
            seen_models.add(mkey)
            self.model_providers.append(mp)
        seen_flows = {
            canonicalize_provider(getattr(f, "provider", None), aliases=PROVIDER_ALIASES)
            or f"id:{id(f)}"
            for f in self.auth_flows
        }
        for af in contrib.auth_flows:
            fkey = (
                canonicalize_provider(getattr(af, "provider", None), aliases=PROVIDER_ALIASES)
                or f"id:{id(af)}"
            )
            if fkey in seen_flows:
                continue
            seen_flows.add(fkey)
            self.auth_flows.append(af)

    def get_auth_statuses(self) -> list[dict[str, Any]]:
        """Returns per-provider credential statuses without exposing full secrets."""
        return inspect_provider_auth_statuses(
            self.provider_registry,
            self.merged_config,
            self.global_dir,
            auth_flows=self.auth_flows,
        )

    def get_auth_flow(self, provider: str) -> AuthFlowProvider | None:
        """Returns a plugin :class:`AuthFlowProvider` registered for ``provider``, if any."""
        return resolve_auth_flow(provider, self.auth_flows)

    def login_provider_flow(
        self,
        provider: str,
        *,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> tuple[bool, str]:
        """Runs a registered :class:`AuthFlowProvider` for ``provider`` and stores credentials."""
        flow = self.get_auth_flow(provider)
        if flow is None:
            return False, f"No interactive auth plugin registered for '{provider}'."
        ok, canonical, message = login_provider_with_flow(
            provider,
            flow,
            registry=self.provider_registry,
            config=self.merged_config,
            global_dir=self.global_dir,
            prompt_fn=prompt_fn,
            secret_fn=secret_fn,
        )
        if ok:
            self._refresh_active_model_api_key(canonical)
        return ok, message

    def resolve_auth_provider(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a provider name, alias, or 1-based index into a canonical provider."""
        return resolve_auth_provider(
            spec,
            self.provider_registry,
            self.merged_config,
            self.global_dir,
            auth_flows=self.auth_flows,
        )

    def _refresh_active_model_api_key(self, canonical: str) -> None:
        """Syncs the active model's in-memory credentials after login/logout."""
        active_provider, _ = resolve_provider(
            self.provider_registry, getattr(self.model, "provider", None)
        )
        if active_provider != canonical:
            return
        active_scheme = getattr(self.model, "auth_scheme", "bearer") or "bearer"
        active_name = self.active_model_name()
        if active_name and (active_scheme != "bearer" or self.model_providers):
            try:
                spec_str = active_name if "/" in active_name else f"{canonical}/{active_name}"
                rebuilt = build_model_from_spec(
                    spec=spec_str,
                    config=self.merged_config,
                    registry=self.provider_registry,
                    cache_ttl=self.cache_ttl,
                    reasoning_effort=self.reasoning_effort,
                    global_dir=self.global_dir,
                    model_providers=self.model_providers,
                )
                self.model = rebuilt
                if self.active_loop is not None:
                    self.active_loop.model = rebuilt
                return
            except Exception:
                pass
        if active_scheme != "bearer":
            return
        profile = self.provider_registry.get(canonical, {})
        effective = resolve_api_key(
            ModelRequest(),
            profile,
            self.merged_config,
            provider=canonical,
            global_dir=self.global_dir,
        )
        if hasattr(self.model, "api_key"):
            setattr(self.model, "api_key", effective)
        auth_secrets = getattr(self.model, "auth_secrets", None)
        if isinstance(auth_secrets, dict):
            if effective is None:
                auth_secrets.pop("api_key", None)
            else:
                auth_secrets["api_key"] = effective

    def login_provider(self, provider: str, api_key: str) -> tuple[bool, str]:
        """Saves an API key for ``provider`` to ``<global_dir>/auth.json``."""
        ok, canonical, message = login_provider_credential(
            provider,
            api_key,
            registry=self.provider_registry,
            config=self.merged_config,
            global_dir=self.global_dir,
        )
        if not ok:
            return False, message

        self._refresh_active_model_api_key(canonical)
        return True, message

    def logout_provider(self, provider: str) -> tuple[bool, str]:
        """Removes stored credentials for ``provider`` from ``<global_dir>/auth.json``."""
        ok, removed, canonical, message = logout_provider_credential(
            provider,
            registry=self.provider_registry,
            config=self.merged_config,
            global_dir=self.global_dir,
        )
        if ok and removed and canonical:
            self._refresh_active_model_api_key(canonical)
        return (ok and removed), message

    def find_recent_sessions(self, limit: int = 10) -> list[dict[str, Any]]:
        """Finds recent runs in runs_dir with workspace affinity."""
        return find_recent_sessions(self.runs_dir, self.explicit_workspace_dir, limit=limit)

    def load_session(
        self, session_id_or_path: str | Path | None = None
    ) -> tuple[list[Message], dict[str, Any]]:
        """Loads previous session messages and metadata by id, index, path, or recency."""
        selector = None if session_id_or_path is True else session_id_or_path
        return load_session(self.runs_dir, self.explicit_workspace_dir, selector)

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
            env: Environment = DockerEnvironment(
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

    def _discover_enabled_plugins(self, workspace: Path | None) -> dict[str, DiscoveredPlugin]:
        if not self.enable_plugins:
            return {}
        inherit_global = self.preset.inherit_global if self.preset is not None else True
        inherit_project = self.preset.inherit_project if self.preset is not None else True
        global_state = load_plugin_state(self.global_dir) if inherit_global else {"plugins": {}}
        project_state = (
            load_plugin_state(workspace / ".microharness")
            if (inherit_project and workspace is not None)
            else {"plugins": {}}
        )
        discovered = discover_plugins(
            workspace=workspace,
            global_dir=self.global_dir,
            preset=self.preset,
            enable_entrypoint_plugins=self.enable_entrypoint_plugins,
            inherit_global=inherit_global,
            inherit_project=inherit_project,
        )
        return {
            pid: item
            for pid, item in discovered.items()
            if resolve_plugin_enabled(
                item.manifest,
                self.layers,
                global_state=global_state,
                project_state=project_state,
                explicit_disabled=self.disabled_plugins,
                explicit_plugins=self.plugin_configs,
            )
        }

    def _plugin_context(
        self,
        plugin_disc: DiscoveredPlugin,
        *,
        workspace: Path | None,
        allow_network_tools: bool = True,
        sandboxed: bool = False,
        docker: bool = False,
        registry_getter: Callable[[], ToolRegistry | None] | None = None,
        plugin_mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> PluginContext:
        merged_explicit = dict(self.plugin_options)
        if plugin_disc.id in self.plugin_configs:
            merged_explicit.update(self.plugin_configs[plugin_disc.id])
        return PluginContext(
            plugin=plugin_disc.manifest,
            layers=self.layers,
            explicit_config=merged_explicit,
            trust_project_tools=self.trust_project_tools,
            allow_network_tools=allow_network_tools,
            sandboxed=sandboxed,
            docker=docker,
            preset=self.preset,
            global_dir=self.global_dir,
            workspace_dir=workspace,
            registry_getter=registry_getter,
            plugin_mcp_servers=dict(plugin_mcp_servers or {}),
        )

    def _discover_plugin_declarative(
        self,
        workspace: Path | None,
        *,
        path_base: Path | None = None,
        env: Environment | None = None,
        deferred_tool_names: set[str] | None = None,
    ) -> PluginContribution:
        """Loads directory-based plugin components (skills, subagents, commands, tools)."""
        skills: dict[str, Skill] = {}
        subagents: dict[str, Subagent] = {}
        commands: dict[str, Command] = {}
        tools: list[Tool] = []
        target_ws = path_base or workspace
        for item in self._discover_enabled_plugins(workspace).values():
            manifest = item.manifest
            if not should_activate_plugin(manifest, self.layers, self.plugin_options):
                continue
            if not (
                manifest.skills_dir
                or manifest.subagents_dir
                or manifest.commands_dir
                or (env is not None and manifest.tools_dir)
            ):
                continue
            part = load_plugin_declarative_components(
                manifest,
                workspace_dir=target_ws,
                trust_project_tools=self.trust_project_tools,
                enable_entrypoint_plugins=self.enable_entrypoint_plugins,
                env=env,
                warn_untrusted=True,
            )
            skills.update(part.skills)
            subagents.update(part.subagents)
            commands.update(part.commands)
            if part.tools:
                defer_all, defer_names = resolve_plugin_deferral(
                    manifest,
                    self.layers,
                    explicit_plugins=self.plugin_configs,
                )
                for tool in part.tools:
                    if deferred_tool_names is not None and (defer_all or tool.name in defer_names):
                        deferred_tool_names.add(tool.name)
                tools.extend(part.tools)
        return PluginContribution(
            skills=skills,
            subagents=subagents,
            commands=commands,
            tools=tools,
        )

    def _discover_skills(
        self,
        workspace: Path | None,
        *,
        path_base: Path | None = None,
    ) -> dict[str, Skill]:
        plugin_skills = self._discover_plugin_declarative(workspace, path_base=path_base).skills
        return discover_context_skills(
            workspace,
            self.global_dir,
            preset=self.preset,
            plugin_skills=plugin_skills,
            path_base=path_base,
        )

    def _discover_subagents(self, config_ws: Path | None) -> dict[str, Subagent]:
        plugin_subagents = self._discover_plugin_declarative(config_ws).subagents
        return discover_context_subagents(
            config_ws,
            self.global_dir,
            preset=self.preset,
            plugin_subagents=plugin_subagents,
        )

    def _discover_commands(self, config_ws: Path | None) -> dict[str, Command]:
        plugin_commands = self._discover_plugin_declarative(config_ws).commands
        return discover_context_commands(
            config_ws,
            self.global_dir,
            preset=self.preset,
            plugin_commands=plugin_commands,
        )

    def _discover_tool_plugins(
        self,
        config_ws: Path | None,
        env: Environment,
        *,
        deferred_tool_names: set[str] | None = None,
    ) -> list[Tool]:
        by_name: dict[str, Tool] = {}

        def _add_tools(tools: Iterable[Tool]) -> None:
            for tool in tools:
                by_name[tool.name] = tool

        _add_tools(
            self._discover_plugin_declarative(
                config_ws,
                env=env,
                deferred_tool_names=deferred_tool_names,
            ).tools
        )
        if self.preset is None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=config_ws,
                    global_dir=self.global_dir,
                    env=env,
                    trust_project_tools=self.trust_project_tools,
                )
            )
            return list(by_name.values())
        if self.preset.inherit_global and self.global_dir is not None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=None,
                    global_dir=self.global_dir,
                    env=env,
                    trust_project_tools=self.trust_project_tools,
                )
            )
        _add_tools(
            discover_preset_tools(
                self.preset,
                env=env,
                trust_project_tools=self.trust_project_tools,
            )
        )
        if self.preset.inherit_project and config_ws is not None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=config_ws,
                    global_dir=None,
                    env=env,
                    trust_project_tools=self.trust_project_tools,
                )
            )
        return list(by_name.values())

    def _register_plugin_contribution(
        self,
        item: DiscoveredPlugin,
        contrib: PluginContribution,
        *,
        providers: list[ToolProvider],
        existing_names: set[str],
        plugin_mcp_servers: dict[str, dict[str, Any]],
        extra_helpers: list[Any],
    ) -> bool:
        """Merges a plugin contribution into active providers/registries; returns code_mode request."""
        extra_helpers.extend(contrib.code_mode_helpers)
        for srv_name, srv_spec in contrib.mcp_servers.items():
            plugin_mcp_servers[srv_name] = dict(srv_spec)

        if (
            contrib.model_providers
            or contrib.provider_profiles
            or contrib.auth_signers
            or contrib.auth_flows
        ):
            self._merge_model_plugin_contrib(contrib)
            if contrib.provider_profiles:
                self.provider_registry = self._reload_provider_registry()

        defer_spec = resolve_plugin_deferral(
            item.manifest,
            self.layers,
            explicit_plugins=self.plugin_configs,
        )
        for prov in contrib.tool_providers:
            pname = getattr(prov, "name", "")
            if pname and pname in existing_names:
                continue
            if pname:
                existing_names.add(pname)
            self._provider_deferrals[id(prov)] = defer_spec
            providers.append(prov)
        return contrib.request_code_mode

    def _collect_plugin_tool_providers(
        self,
        *,
        config_ws: Path | None,
        providers: list[ToolProvider],
        existing_names: set[str],
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool,
        registry_getter: Callable[[], ToolRegistry | None] | None,
    ) -> tuple[bool, list[Any]]:
        """Runs two-pass plugin provider loading (unconditional first, config-key lazy second)."""
        enabled_plugins = self._discover_enabled_plugins(config_ws)
        plugin_mcp_servers: dict[str, dict[str, Any]] = {}
        extra_helpers: list[Any] = []
        wants_code_mode = bool(self.enable_code_mode)
        deferred_plugins: list[DiscoveredPlugin] = []

        # Pass 1: unconditional plugins (may contribute mcp_servers or providers)
        for item in enabled_plugins.values():
            manifest = item.manifest
            if manifest.activate_on_config_keys:
                deferred_plugins.append(item)
                continue
            if not (
                manifest.provider
                or manifest.entrypoint_object
                or manifest.runtime
                or manifest.mcp_servers
                or manifest.providers
            ):
                continue
            ctx = self._plugin_context(
                item,
                workspace=config_ws,
                allow_network_tools=allow_network_tools,
                sandboxed=sandboxed,
                docker=docker,
                registry_getter=registry_getter,
            )
            if self._register_plugin_contribution(
                item,
                load_plugin_contribution(manifest, ctx),
                providers=providers,
                existing_names=existing_names,
                plugin_mcp_servers=plugin_mcp_servers,
                extra_helpers=extra_helpers,
            ):
                wants_code_mode = True

        # Pass 2: lazily activated plugins (e.g. plugins/mcp)
        extra_keys = ("mcp_servers",) if plugin_mcp_servers else ()
        for item in deferred_plugins:
            if not should_activate_plugin(
                item.manifest,
                self.layers,
                self.plugin_options,
                extra_keys_present=extra_keys,
            ):
                continue
            ctx = self._plugin_context(
                item,
                workspace=config_ws,
                allow_network_tools=allow_network_tools,
                sandboxed=sandboxed,
                docker=docker,
                registry_getter=registry_getter,
                plugin_mcp_servers=plugin_mcp_servers,
            )
            if self._register_plugin_contribution(
                item,
                load_plugin_contribution(item.manifest, ctx),
                providers=providers,
                existing_names=existing_names,
                plugin_mcp_servers=plugin_mcp_servers,
                extra_helpers=extra_helpers,
            ):
                wants_code_mode = True

        return wants_code_mode, extra_helpers

    def _resolve_code_mode_settings(self) -> tuple[Any, Any]:
        """Resolves trusted ``code_mode_bridge`` and ``code_mode_sandbox`` settings."""
        trusted_layers: list[Mapping[str, Any]] = [self.layers.global_config]
        if self.layers.preset_scope == "global" or self.trust_project_tools:
            trusted_layers.append(self.layers.preset_config)
        if self.trust_project_tools:
            trusted_layers.append(self.layers.project_config)

        raw_bridge: Any = None
        raw_sandbox: Any = None
        for layer in trusted_layers:
            if not isinstance(layer, Mapping):
                continue
            if layer.get("code_mode_bridge") is not None:
                raw_bridge = layer["code_mode_bridge"]
            layer_sb = layer.get("code_mode_sandbox")
            if layer_sb is None:
                continue
            if isinstance(raw_sandbox, dict) and isinstance(layer_sb, Mapping):
                raw_sandbox = {**raw_sandbox, **layer_sb}
            elif isinstance(layer_sb, Mapping):
                raw_sandbox = dict(layer_sb)
            else:
                raw_sandbox = layer_sb
        return raw_bridge, raw_sandbox

    def _build_code_mode_provider(
        self,
        *,
        providers: list[ToolProvider],
        extra_helpers: list[Any],
        sandboxed: bool,
        docker: bool,
        allow_network_tools: bool,
        registry_getter: Callable[[], ToolRegistry | None],
    ) -> ToolProvider:
        """Constructs ``CodeModeToolProvider`` wired with merged plugin helpers and sandbox policy."""
        from core.code_mode import CodeModeHelper, CodeModeToolProvider

        def _merged_helpers() -> list[CodeModeHelper]:
            by_name: dict[str, CodeModeHelper] = {}
            for helper in extra_helpers:
                if isinstance(helper, CodeModeHelper):
                    by_name[helper.name] = helper
            for helper in collect_code_mode_helpers(providers):
                by_name[helper.name] = helper
            return list(by_name.values())

        raw_bridge, raw_sandbox = self._resolve_code_mode_settings()
        cm_kwargs: dict[str, Any] = {
            "helpers": _merged_helpers,
            "sandboxed": sandboxed,
            "docker": docker,
            "allow_network_tools": allow_network_tools,
        }
        if raw_bridge is not None:
            cm_kwargs["bridge"] = str(raw_bridge)
        if raw_sandbox is not None:
            cm_kwargs["sandbox_policy"] = raw_sandbox
        return CodeModeToolProvider(registry_getter, **cm_kwargs)

    def _build_tool_providers(
        self,
        *,
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool = False,
        registry_getter: Callable[[], ToolRegistry | None] | None = None,
    ) -> list[ToolProvider]:
        providers: list[ToolProvider] = list(self.explicit_tool_providers)
        existing_names = {getattr(p, "name", "") for p in providers if getattr(p, "name", "")}

        preset_allows_code_mode = (
            self.preset is None or self.preset.tools is None or "code_mode" in self.preset.tools
        )
        can_enable_code_mode = preset_allows_code_mode and registry_getter is not None

        config_ws = (
            self._config_workspace(self.explicit_workspace_dir)
            if self.explicit_workspace_dir
            else None
        )
        self._pending_code_mode_helpers = []
        wants_code_mode, extra_helpers = self._collect_plugin_tool_providers(
            config_ws=config_ws,
            providers=providers,
            existing_names=existing_names,
            allow_network_tools=allow_network_tools,
            sandboxed=sandboxed,
            docker=docker,
            registry_getter=registry_getter,
        )

        if wants_code_mode and can_enable_code_mode and "code_mode" not in existing_names:
            assert registry_getter is not None
            providers.append(
                self._build_code_mode_provider(
                    providers=providers,
                    extra_helpers=extra_helpers,
                    sandboxed=sandboxed,
                    docker=docker,
                    allow_network_tools=allow_network_tools,
                    registry_getter=registry_getter,
                )
            )
        else:
            self._pending_code_mode_helpers = list(extra_helpers)
        return providers

    def _maybe_start_post_startup_code_mode(
        self,
        *,
        env: Environment,
        started_providers: list[ToolProvider],
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool,
        registry_getter: Callable[[], ToolRegistry | None] | None,
    ) -> None:
        """Starts ``CodeModeToolProvider`` after provider startup when dynamic modes (e.g. MCP ``auto``) require it."""
        if registry_getter is None or is_read_only_environment(env):
            return
        preset_allows_code_mode = (
            self.preset is None or self.preset.tools is None or "code_mode" in self.preset.tools
        )
        if not preset_allows_code_mode:
            return
        if any(getattr(p, "name", "") == "code_mode" for p in started_providers):
            return
        wants_dynamic = any(
            callable(fn := getattr(p, "wants_code_mode", None)) and bool(fn())
            for p in started_providers
        )
        if not wants_dynamic:
            return
        cm_provider = self._build_code_mode_provider(
            providers=started_providers,
            extra_helpers=self._pending_code_mode_helpers,
            sandboxed=sandboxed,
            docker=docker,
            allow_network_tools=allow_network_tools,
            registry_getter=registry_getter,
        )
        cm_provider.startup(env)
        started_providers.append(cm_provider)

    def _teardown_tool_providers(self) -> None:
        providers = list(self._active_tool_providers)
        self._active_tool_providers = []
        for provider in reversed(providers):
            try:
                provider.teardown()
            except Exception:
                pass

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

    def _make_subagent_tool_factory(
        self,
        env: Environment,
        registry: ToolRegistry,
        *,
        sandboxed: bool,
        agents_instructions: str,
        skills_index: str,
    ) -> Callable[[dict[str, Subagent]], SubagentTool]:
        def _make_subagent_tool(subagents: dict[str, Subagent]) -> SubagentTool:
            return SubagentTool(
                env=env,
                parent_registry=registry,
                subagents=subagents,
                model_getter=lambda: self.model,
                model_builder=self.build_subagent_model,
                effort_getter=self.get_reasoning_effort,
                run_dir_getter=lambda: env.logs_dir.parent,
                max_context_tokens_getter=lambda: self.max_context_tokens,
                context_tokens_resolver=self.resolve_subagent_context_tokens,
                trigger_ratio=self.trigger_ratio,
                max_retries=self.max_step_retries,
                retry_delay=self.step_retry_delay,
                sandboxed=sandboxed,
                agents_instructions=agents_instructions,
                skills_index=skills_index,
                default_max_steps=self.subagent_max_steps,
                include_tool_docs=self.include_tool_docs,
                agent_model_overrides={
                    DEFAULT_FINISH_REVIEW_GATE_AGENT: (
                        self.finish_review_gate_model,
                        self.finish_review_gate_effort,
                    )
                }
                if (self.finish_review_gate_model or self.finish_review_gate_effort)
                else None,
                agent_cost_caps=(
                    {DEFAULT_FINISH_REVIEW_GATE_AGENT: self.finish_review_gate_max_cost_usd}
                    if self.finish_review_gate_max_cost_usd is not None
                    else None
                ),
            )

        return _make_subagent_tool

    def _register_base_or_custom_tools(
        self,
        registry: ToolRegistry,
        env: Environment,
        config_ws: Path,
        *,
        effective_bash_timeout: float,
        effective_allow_network: bool,
        make_subagent_tool: Callable[[dict[str, Subagent]], SubagentTool],
    ) -> None:
        """Registers either default built-in tools or explicit ``custom_tools`` + ``extra_tools``."""
        if not self.disable_default_tools and not self.custom_tools:
            registry.register(BashTool(env, timeout=effective_bash_timeout))
            registry.register(ReadFileTool(env))
            preset_tools = (
                set(self.preset.tools)
                if self.preset is not None and self.preset.tools is not None
                else set()
            )
            if self.include_inspection_tools or "grep" in preset_tools:
                registry.register(GrepTool(env))
            if self.include_inspection_tools or "glob" in preset_tools:
                registry.register(GlobTool(env))
            if self.include_inspection_tools or "git_read" in preset_tools:
                registry.register(GitReadTool(env))
            registry.register(WriteFileTool(env))
            registry.register(EditFileTool(env))
            registry.register(make_subagent_tool(self._discover_subagents(config_ws)))
        elif self.custom_tools:
            for tool in self.custom_tools:
                if effective_allow_network or not is_network_tool(tool):
                    registry.register(tool)

        for tool in self.extra_tools:
            if effective_allow_network or not is_network_tool(tool):
                registry.register(tool)

    def _register_discovered_tool_plugins(
        self,
        registry: ToolRegistry,
        env: Environment,
        config_ws: Path,
        *,
        effective_allow_network: bool,
    ) -> None:
        """Auto-discovers tool plugins across global, preset, and project scopes."""
        if not self.auto_discover_tools:
            return
        deferred_names: set[str] = set()
        discovered = self._discover_tool_plugins(config_ws, env, deferred_tool_names=deferred_names)
        for tool in discovered:
            if not effective_allow_network and is_network_tool(tool):
                continue
            if tool.name in registry:
                print(
                    f"⚠️ Warning: Discovered tool plugin '{tool.name}' overrides existing tool '{tool.name}'.",
                    file=sys.stderr,
                )
            is_deferred = True if tool.name in deferred_names else None
            registry.register(tool, deferred=is_deferred)

    def _register_provider_tools(
        self,
        registry: ToolRegistry,
        tool_providers: Sequence[ToolProvider],
        *,
        effective_allow_network: bool,
    ) -> None:
        """Registers tools exposed by active lifecycle-managed ``ToolProvider`` instances."""
        for provider in tool_providers:
            defer_all, defer_names = self._provider_deferrals.get(
                id(provider), (False, frozenset())
            )
            for tool in provider.get_tools():
                if not effective_allow_network and is_network_tool(tool):
                    continue
                is_deferred = True if (defer_all or tool.name in defer_names) else None
                registry.register(tool, deferred=is_deferred)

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
        registry = ToolRegistry(
            env=env,
            max_tool_tokens=self.max_tool_tokens,
            hooks=self.hooks,
        )
        effective_bash_timeout = bash_timeout if bash_timeout is not None else self.bash_timeout
        if effective_bash_timeout <= 0:
            raise ValueError(
                f"Unsupported bash_timeout: {effective_bash_timeout}. Must be greater than 0."
            )
        effective_allow_network = (
            self.allow_network_tools if allow_network_tools is None else allow_network_tools
        )
        config_ws = self._config_workspace(env.workspace_dir)
        effective_sandboxed = (
            sandboxed
            if sandboxed is not None
            else (self.sandbox or (self.explicit_workspace_dir is None))
        )
        effective_agents = (
            agents_instructions
            if agents_instructions is not None
            else self._load_agents_instructions(config_ws)
        )
        effective_skills = (
            skills_index
            if skills_index is not None
            else render_skills_index(self._discover_skills(config_ws, path_base=env.workspace_dir))
        )
        make_subagent_tool = self._make_subagent_tool_factory(
            env,
            registry,
            sandboxed=effective_sandboxed,
            agents_instructions=effective_agents,
            skills_index=effective_skills,
        )

        self._register_base_or_custom_tools(
            registry,
            env,
            config_ws,
            effective_bash_timeout=effective_bash_timeout,
            effective_allow_network=effective_allow_network,
            make_subagent_tool=make_subagent_tool,
        )
        self._register_discovered_tool_plugins(
            registry,
            env,
            config_ws,
            effective_allow_network=effective_allow_network,
        )
        if (
            self.preset is not None
            and "subagent" not in registry
            and (self.preset.tools is None or "subagent" in self.preset.tools)
        ):
            if preset_subagents := self._discover_subagents(config_ws):
                registry.register(make_subagent_tool(preset_subagents))

        self._register_provider_tools(
            registry,
            tool_providers,
            effective_allow_network=effective_allow_network,
        )

        if self.preset is not None and self.preset.tools is not None:
            registry.filter_names(self.preset.tools)

        if (
            registry.discoverable_deferred_tools()
            and "tool_search" not in registry
            and (
                self.preset is None
                or self.preset.tools is None
                or "tool_search" in self.preset.tools
            )
        ):
            registry.register(
                ToolSearchTool(
                    registry,
                    keep_schemas_static=self.tool_search_keep_schemas_static,
                )
            )
        if (
            registry.discoverable_deferred_tools()
            and "tool_call" not in registry
            and (
                self.preset is None or self.preset.tools is None or "tool_call" in self.preset.tools
            )
        ):
            registry.register(ToolCallTool(registry))

        if require_finish_tool and "finish" not in registry:
            registry.register(FinishTool())

        return registry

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
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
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

        env = self._create_environment(
            workspace=workspace,
            logs_dir=logs_dir,
            active_docker=self.docker or bool(docker_image),
            active_image=docker_image or self.docker_image,
            init_workdir=init_workdir,
            initial_files=initial_files,
            docker_network=effective_network,
            extra_allowed_reads=skill_read_paths,
        )
        self.active_env = env
        self._teardown_tool_providers()
        active_docker = self.docker or bool(docker_image)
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
            self._maybe_start_post_startup_code_mode(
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

    @staticmethod
    def _parse_subagent_finish_reason(exit_code: int, output: str) -> str:
        if exit_code == 0:
            return "completed"
        match = re.match(r"^\[Subagent:[^\]]+\]\s*\(([^\s)]+)\s+in\b", (output or "").strip())
        if match:
            reason = match.group(1).strip()
            if reason:
                return reason
        return "error"

    def _resolve_checkpoint_task(self, checkpoint: RunCheckpoint, task: Task | None) -> Task:
        if task is None:
            return Task(
                id=checkpoint.task_id,
                instruction=checkpoint.instruction,
                require_finish_tool=self.require_finish_tool,
            )
        resolved = replace(task, initial_files=dict(task.initial_files))
        if not (resolved.instruction or "").strip():
            resolved.instruction = checkpoint.instruction
        return resolved

    @staticmethod
    def _restore_parent_checkpoint_memory(
        memory: Memory,
        checkpoint: RunCheckpoint,
        followup_instruction: str | None,
    ) -> int:
        if checkpoint.messages:
            restored = [Message.from_dict(dict(m)) for m in checkpoint.messages]
            memory.restore_messages(restored, refresh_system_prompt=memory.system_prompt)
        clean_followup = (followup_instruction or "").strip()
        if clean_followup:
            memory.add_user(clean_followup)
        elif memory.messages and memory.messages[-1].role == "assistant":
            memory.add_user(DEFAULT_CONTINUATION_PROMPT)
        if checkpoint.from_step is not None:
            return checkpoint.from_step + 1
        return max(1, checkpoint.total_steps + 1)

    def _resolve_checkpoint_subagent_tool(
        self,
        *,
        env: Environment,
        tool_registry: ToolRegistry,
        use_sandbox: bool,
        clear_frontmatter_model: bool = False,
    ) -> SubagentTool:
        existing = tool_registry.get("subagent")
        if isinstance(existing, SubagentTool):
            if clear_frontmatter_model:
                existing.subagents = {
                    k: replace(v, model=None) for k, v in existing.subagents.items()
                }
            return existing
        config_ws = self._config_workspace(env.workspace_dir)
        agents_instructions = self._load_agents_instructions(config_ws)
        skills_index = render_skills_index(
            self._discover_skills(config_ws, path_base=env.workspace_dir)
        )
        factory = self._make_subagent_tool_factory(
            env,
            tool_registry,
            sandboxed=use_sandbox,
            agents_instructions=agents_instructions,
            skills_index=skills_index,
        )
        subagents = self._discover_subagents(config_ws)
        if clear_frontmatter_model:
            subagents = {k: replace(v, model=None) for k, v in subagents.items()}
        return factory(subagents)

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
        run_start = time.time()
        start_rl_wait = self._rate_limit_wait()
        start_cost = extract_reported_cost(self.get_cache_stats())

        effective_task = self._resolve_checkpoint_task(checkpoint, task)
        params = self._resolve_task_run_params(effective_task)
        agent_name = (agent or DEFAULT_REPLAY_AGENT).strip() or DEFAULT_REPLAY_AGENT
        is_parent = agent_name.lower() == "parent"
        effective_leak_guard = (
            bool(leak_guard)
            if leak_guard is not None
            else (agent_name.lower() in ("review-fix", "reviewer"))
        )

        needs_base = checkpoint.needs_base_workspace(
            docker_mode=params["active_docker"]
        ) and not bool(effective_task.initial_files)
        resolved_base_ws: Path | None = None
        if needs_base:
            candidate = (
                Path(base_workspace).resolve()
                if base_workspace is not None
                else self.explicit_workspace_dir
            )
            if candidate is None or not candidate.is_dir():
                raise ValueError(
                    f"Checkpoint '{checkpoint.task_id}' ({checkpoint.workspace_reconstruction_mode}) "
                    "requires a valid base workspace directory (--dir)."
                )
            resolved_base_ws = candidate

        ws_source_holder: list[str] = []

        def _prepare_base(ws_copy: Path) -> None:
            if resolved_base_ws is not None:
                copy_workspace(
                    resolved_base_ws,
                    ws_copy,
                    ignore_paths=[
                        self.runs_dir,
                        checkpoint.run_dir,
                        *(Path(p) for p in ignore_paths),
                    ],
                )

        def _restore_checkpoint(base_env: Environment) -> None:
            ws_src = materialize_checkpoint_workspace(
                checkpoint,
                base_env,
                init_workdir=effective_task.init_workdir,
            )
            ws_source_holder.append(ws_src)

        env, tool_registry, memory, tracer, loop, run_dir = self._setup_run(
            task_id=effective_task.id,
            system_prompt=params["system_prompt"],
            initial_instruction=effective_task.instruction,
            initial_files=effective_task.initial_files,
            force_sandbox=True,
            docker_image=effective_task.docker_image,
            init_workdir=effective_task.init_workdir,
            require_finish_tool=params["require_finish"] if is_parent else False,
            docker_network=params["effective_network"],
            allow_network_tools=params["effective_allow_network"],
            bash_timeout=params["effective_bash_timeout"],
            initial_images=effective_task.images,
            max_context_tokens=effective_task.max_context_tokens,
            trigger_ratio=effective_task.trigger_ratio,
            prepare_base_workspace=_prepare_base if resolved_base_ws is not None else None,
            restore_checkpoint_state=_restore_checkpoint,
        )

        subagent_tool = tool_registry.get("subagent")
        if not is_parent:
            subagent_tool = self._resolve_checkpoint_subagent_tool(
                env=env,
                tool_registry=tool_registry,
                use_sandbox=True,
                clear_frontmatter_model=override_subagent_model,
            )
        if isinstance(subagent_tool, SubagentTool):
            subagent_tool.run_dir_getter = lambda: run_dir
            subagent_tool.max_context_tokens_getter = lambda: memory.max_context_tokens
            subagent_tool.trigger_ratio = memory.trigger_ratio
            subagent_tool.on_file_modified = memory.record_modified_file

        effective_max_cost: float | None = params["effective_max_cost"]
        cost_getter = make_run_cost_getter(
            lambda: tracer.steps,
            self.get_cache_stats,
            subagent_tool,
            0,
            start_cost,
        )
        bind_subagent_budget(subagent_tool, cost_getter, effective_max_cost)

        ws_source = (
            ws_source_holder[0] if ws_source_holder else checkpoint.workspace_reconstruction_mode
        )
        tracer.checkpoint_metadata = {
            "source_run_dir": str(checkpoint.run_dir),
            "task_id": checkpoint.task_id,
            "from_step": checkpoint.from_step,
            "agent": agent_name,
            "workspace_mode": checkpoint.workspace_reconstruction_mode,
            "workspace_source": ws_source,
            "source_passed": checkpoint.source_passed,
            "source_score": checkpoint.source_score,
            "source_finish_reason": checkpoint.source_finish_reason,
            "followup_instruction": (
                followup_instruction.strip()
                if followup_instruction and followup_instruction.strip()
                else None
            ),
        }

        prev_guard: tuple[str, Any] | None = None
        try:
            if not is_parent:
                assert isinstance(subagent_tool, SubagentTool)
                spec, agent_err = subagent_tool._resolve_agent(agent_name)  # noqa: SLF001
                if spec is None:
                    raise ValueError(agent_err)

            self._log_task_banner(
                effective_task,
                env,
                active_docker=params["active_docker"],
                active_image=params["active_image"],
                effective_network=params["effective_network"],
                effective_allow_network=params["effective_allow_network"],
            )
            if self.verbose and checkpoint.mid_run_analysis is not None:
                for warning in checkpoint.mid_run_analysis.warnings:
                    print(f"⚠️ {warning}")

            task_deadline = (
                (run_start + effective_task.timeout_seconds)
                if effective_task.timeout_seconds
                else None
            )
            if isinstance(self.model, DeadlineAwareModel):
                self.model.set_deadline(task_deadline)

            if effective_leak_guard and isinstance(env, GuardedEnvironment):
                prev_guard = (env.mode, env.confirm_handler)
                env.mode = "ask"
                env.confirm_handler = make_leak_guard_handler(
                    env.workspace_dir, extra_markers=extra_leak_markers
                )

            total_steps_override: int | None = None
            if is_parent:
                start_step = self._restore_parent_checkpoint_memory(
                    memory, checkpoint, followup_instruction
                )
                _, finish_reason, _ = self._execute_steps(
                    loop=loop,
                    tracer=tracer,
                    start_step=start_step,
                    max_steps=effective_task.max_steps,
                    deadline=task_deadline,
                    require_finish_tool=params["require_finish"],
                    max_cost_usd=effective_max_cost,
                    cost_getter=cost_getter if effective_max_cost is not None else None,
                )
            else:
                assert isinstance(subagent_tool, SubagentTool)
                base_inst = effective_task.instruction.strip()
                clean_followup = (followup_instruction or "").strip()
                if clean_followup and base_inst:
                    subagent_task = f"{base_inst}\n\nFollow-up instruction:\n{clean_followup}"
                else:
                    subagent_task = clean_followup or base_inst
                exit_code, subagent_output = subagent_tool.execute(
                    agent=agent_name,
                    task=subagent_task,
                    effort=subagent_effort_override,
                    max_steps=effective_task.max_steps,
                )
                (run_dir / "output.txt").write_text(subagent_output, encoding="utf-8")
                finish_reason = self._parse_subagent_finish_reason(exit_code, subagent_output)

            if prev_guard is not None and isinstance(env, GuardedEnvironment):
                env.mode, env.confirm_handler = prev_guard
                prev_guard = None

            metrics = self._collect_run_metrics(
                env=env,
                tracer=tracer,
                subagent_tool=subagent_tool,
                start_cost=start_cost,
                start_rl_wait=start_rl_wait,
                duration_s=time.time() - run_start,
                finish_reason=finish_reason,
            )
            if not is_parent and metrics.subagent_steps > 0:
                total_steps_override = metrics.subagent_steps

            return finalize_run_result(
                task=effective_task,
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
                total_steps_override=total_steps_override,
            )
        finally:
            if prev_guard is not None and isinstance(env, GuardedEnvironment):
                env.mode, env.confirm_handler = prev_guard
            self._cleanup_task_run(subagent_tool=subagent_tool, env=env)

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
        resolved_ws = workspace_dir or self.workspace_dir
        resolved_subagents = (
            subagents
            if subagents is not None
            else self._discover_subagents(self._config_workspace(resolved_ws))
        )
        resolved_checkpoints = checkpoints if checkpoints is not None else self.checkpoint_manager
        return CommandRouter(
            CommandContext(
                harness=self,
                memory=memory,
                ui=ui,
                workspace=resolved_ws,
                commands=custom_commands,
                skills=skills,
                subagents=resolved_subagents,
                tracer=tracer,
                turns=turns,
                checkpoints=resolved_checkpoints,
                pending_images=pending_images if pending_images is not None else [],
            ),
            allow_bare_words=allow_bare_words,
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
        """Processes an interactive user input line.

        Returns:
            "exit" to terminate session,
            "turn" if an agent turn should be executed,
            "skip" if command was handled internally without calling the model.
        """
        turns = TurnState(step_index=step_holder[0] if step_holder else 1)
        router = self._make_router(
            memory,
            custom_commands,
            skills or {},
            NullUI(),
            workspace_dir,
            tracer,
            turns,
            subagents=subagents,
        )
        action = router.dispatch(user_input)
        if step_holder is not None:
            step_holder[0] = turns.step_index
        return action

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
        from core.tui import CursesTUI, TUIState

        env, tool_registry, memory, tracer, loop, run_dir = self._setup_run(
            task_id=task_id,
            system_prompt=self._default_system_prompt(),
            initial_instruction="",
            initial_files={},
            require_finish_tool=self.require_finish_tool,
        )
        previous_confirm_handler = (
            env.confirm_handler if isinstance(env, GuardedEnvironment) else None
        )
        try:
            tracer.verbose = False
            tracer.compact = True

            config_ws = self._config_workspace(env.workspace_dir)
            commands = self._discover_commands(config_ws)
            skills = self._discover_skills(config_ws, path_base=env.workspace_dir)
            subagent_tool = tool_registry.get("subagent")
            subagents = (
                dict(subagent_tool.subagents)
                if isinstance(subagent_tool, SubagentTool)
                else self._discover_subagents(config_ws)
            )
            tui_title = f"microharness · {self.preset.name}" if self.preset else "microharness"
            state = self._build_tui_state(
                TUIState(title=tui_title), env, commands, skills, subagents=subagents
            )
            turns = TurnState(
                step_index=self._replay_resumed_session(state, memory, resume, tracer=tracer)
            )

            tui = CursesTUI(state)
            ui = TuiUI(
                state,
                redraw=lambda: tui.request_redraw() if tui.stdscr else None,
                secret_prompter=tui.request_secret,
                confirm_prompter=tui.request_confirm,
            )
            if isinstance(env, GuardedEnvironment) and env.confirm_handler is None:
                env.confirm_handler = ui.confirm_action
            router = self._make_router(
                memory,
                commands,
                skills,
                ui,
                env.workspace_dir,
                tracer,
                turns,
                allow_bare_words=False,
                subagents=subagents,
                checkpoints=self.checkpoint_manager,
                pending_images=state.pending_images,
            )
            runner = TuiTurnRunner(
                model=self.model,
                loop=loop,
                memory=memory,
                tracer=tracer,
                state=state,
                tui=tui,
                cache_stats=self.get_cache_stats,
                step_index=turns.step_index,
                stream=self.stream,
                require_finish_tool=self.require_finish_tool,
                guard_incomplete_turns=self.guard_incomplete_turns,
                cancel_probe_setter=lambda p: self.set_cancel_probe(p, env=env, loop=loop),
            )
            router.ctx.runner = runner

            subagent_tool = tool_registry.get("subagent")
            if isinstance(subagent_tool, SubagentTool):

                def _on_subagent_step(agent_name: str, step_trace: StepTrace) -> None:
                    tool_calls = step_trace.model_response.get("tool_calls") or []
                    if not tool_calls:
                        return
                    for call in tool_calls:
                        summary = _format_action_summary(
                            call.get("name", ""), call.get("arguments", {}), color=False
                        )
                        state.add_action(f"  ↳ [{agent_name}] {summary}")
                    runner.refresh()

                subagent_tool.on_step = _on_subagent_step

            for idx, img in enumerate(initial_images or (), start=1):
                state.add_pending_image(img, f"cli-image-{idx}")

            def on_user_submit(user_text: str) -> None:
                """Handles one submitted line, running a turn when a prompt was queued."""
                if not user_text.strip():
                    return
                runner.step_index = turns.step_index
                pre_memory_len = len(memory.messages)
                pre_modified = frozenset(memory.modified_files)
                if router.dispatch(user_text) == TURN:
                    if self.checkpoint_manager is not None:
                        self.checkpoint_manager.create(
                            label=user_text.strip()[:60],
                            memory_len=pre_memory_len,
                            modified_files=pre_modified,
                        )
                        if self.checkpoint_manager.last_warning:
                            state.add_system(f"⚠️ {self.checkpoint_manager.last_warning}")
                    runner.run_turn()
                    turns.step_index = runner.step_index

            state.update_status(memory.stats(), self.get_cache_stats())
            tui.run(on_user_submit=on_user_submit, initial_instruction=initial_instruction)
        finally:
            if isinstance(env, GuardedEnvironment):
                env.confirm_handler = previous_confirm_handler
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.cleanup()
            patch_diff = env.get_git_patch(base_ref=self._initial_git_head)
            self._teardown_tool_providers()
            env.teardown()
            _, md_path = tracer.finalize(
                finish_reason="session_ended",
                patch_diff=patch_diff,
                telemetry=self.get_cache_stats(),
            )
            print(f"\nComplete session trace saved to:\n   {md_path}\n")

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
        state.provider_name = (
            (self.model.provider if isinstance(self.model, ProviderAwareModel) else "")
            or getattr(self.model, "provider", "")
            or ""
        )
        state.model_name = self.active_model_name()
        state.cache_ttl = self.cache_ttl.upper() if self.cache_ttl else ""
        reasoning = self.get_reasoning_effort()
        state.reasoning = reasoning.upper() if reasoning else ""
        state.permission_mode = self.permission_mode
        from core.tui import compact_path, get_git_branch

        state.cwd = compact_path(str(env.workspace_dir))
        state.git_branch = get_git_branch(env.workspace_dir)
        state.set_custom_commands(commands)
        state.set_skills(skills)
        state.set_subagents(
            subagents
            if subagents is not None
            else self._discover_subagents(self._config_workspace(env.workspace_dir))
        )
        state.set_workspace_files(discover_workspace_files(env.workspace_dir, include_images=True))
        state.set_available_models(self.get_available_models())
        state.set_available_sessions(self.find_recent_sessions(limit=15))
        state.set_available_providers(self.get_auth_statuses())
        return state

    def _replay_resumed_session(
        self,
        state: Any,
        memory: Memory,
        resume: Any,
        tracer: Tracer | None = None,
    ) -> int:
        """Restores a previous session and replays its transcript into the TUI."""
        if not resume:
            return 1
        messages, meta = self.load_session(None if resume is True else resume)
        if not messages:
            state.add_system(
                f"⚠️ Could not resume session ({meta.get('error', 'not found')}). Starting fresh."
            )
            return 1

        memory.restore_messages(messages, refresh_system_prompt=memory.system_prompt)
        resumed_steps = int(meta.get("total_steps") or 0)
        step_index = resumed_steps + 1
        if tracer is not None:
            tracer.update_meta(
                title=extract_session_title(messages, meta),
                step_count_offset=resumed_steps,
                model=self.active_model_name() or None,
            )
        replay_messages(state, messages)
        state.add_system(
            f"🔄 Resumed session '{meta.get('run_id')}' "
            f"({len(messages)} messages loaded, continuing at step {step_index})."
        )
        return step_index
