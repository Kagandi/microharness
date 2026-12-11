from __future__ import annotations

import math
import shlex
import sys
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.auth import load_auth_plugins
from core.auth_store import canonicalize_provider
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
from core.environment import DockerEnvironment, Environment, GuardedEnvironment
from core.escalation import (
    AttemptSummary,
    build_escalation_handoff_prompt,
    combine_attempt_attributions,
    format_escalation_target_label,
    select_escalation_reason,
)
from core.evaluator import Evaluator
from core.hooks import HookProtocol, HookRegistry, build_hook_registry, parse_hook_specs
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
    discover_preset_commands,
    discover_preset_skills,
    discover_preset_subagents,
    discover_preset_tools,
    discover_presets,
    resolve_preset,
    resolve_preset_context_cap,
)
from core.prompts import DEFAULT_SYSTEM_PROMPT, build_system_prompt, load_agents_instructions
from core.protocols import (
    AuthFlowProvider,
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
    BUILTIN_SUBAGENTS,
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
    EvalResult,
    Message,
    MessageContent,
    RunResult,
    StepTrace,
    Task,
    build_multimodal_content,
)
from core.usage import (
    TokenUsage,
    extract_reported_cost,
    summarize_run_attribution,
    summarize_run_cost,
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
        include_tool_docs: bool | None = None,
        include_inspection_tools: bool | None = None,
        permission_mode: str | None = None,
        checkpoints: bool | None = None,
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
        escalate_model: Model | str | Mapping[str, Any] | None = None,
        escalate_reasoning_effort: str | None = None,
        escalate_on: Sequence[str] | str | None = None,
        escalate_clean_workspace: bool | None = None,
        escalate_max_handoff_diff_chars: int | None = None,
        escalate_max_handoff_output_chars: int | None = None,
    ):
        self.model = model
        self.explicit_workspace_dir = Path(workspace_dir).resolve() if workspace_dir else None
        self.global_dir = (
            Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
        )
        self.preset: AgentPreset | None = (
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

        config_hook_arg: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
        extra_hook_items: list[HookProtocol | Mapping[str, Any]] = []
        if isinstance(hooks, Mapping):
            config_hook_arg = {str(k): v for k, v in hooks.items()}
        elif isinstance(hooks, Iterable) and not isinstance(hooks, (str, bytes, HookRegistry)):
            for item in hooks:
                if isinstance(item, Mapping):
                    extra_hook_items.extend(parse_hook_specs([item], scope="explicit"))
                else:
                    extra_hook_items.append(item)

        merged_plugin_options: dict[str, Any] = dict(plugin_options) if plugin_options else {}
        if enable_mcp is not None:
            merged_plugin_options["enable_mcp"] = enable_mcp
        if mcp_mode is not None:
            merged_plugin_options["mcp_mode"] = mcp_mode
        if mcp_servers is not None:
            merged_plugin_options["mcp_servers"] = mcp_servers

        is_explicit_escalate_model_obj = escalate_model is not None and not isinstance(
            escalate_model, (str, Mapping)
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
            include_tool_docs=include_tool_docs,
            include_inspection_tools=include_inspection_tools,
            permission_mode=permission_mode,
            checkpoints=checkpoints,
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
            escalate_model=None if is_explicit_escalate_model_obj else escalate_model,
            escalate_reasoning_effort=escalate_reasoning_effort,
            escalate_on=escalate_on,
            escalate_clean_workspace=escalate_clean_workspace,
            escalate_max_handoff_diff_chars=escalate_max_handoff_diff_chars,
            escalate_max_handoff_output_chars=escalate_max_handoff_output_chars,
        ).resolve(self.layers)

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
            max_context_tokens is None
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
        self.permission_mode = cfg.permission_mode
        self.checkpoints_enabled = cfg.checkpoints
        self.enable_plugins = cfg.enable_plugins
        self.enable_entrypoint_plugins = cfg.enable_entrypoint_plugins
        self.enable_code_mode = cfg.enable_code_mode
        self.plugin_configs = cfg.plugins
        self.disabled_plugins = cfg.disabled_plugins
        self.plugin_options = cfg.plugin_options
        self.explicit_tool_providers = list(tool_providers or [])
        self.confirm_handler = confirm_handler
        self.docker_memory = cfg.docker_memory
        self.docker_cpus = cfg.docker_cpus
        self.docker_pids_limit = cfg.docker_pids_limit
        self.stream: bool = cfg.stream
        self.finish_verification_gate: bool = cfg.finish_verification_gate
        self.finish_gate_require_unfiltered: bool = cfg.finish_gate_require_unfiltered
        self._explicit_escalate_model: Model | None = (
            escalate_model if is_explicit_escalate_model_obj else None
        )
        self.escalate_model: Model | str | dict[str, Any] | None = (
            escalate_model if is_explicit_escalate_model_obj else cfg.escalate_model
        )
        self.escalate_reasoning_effort: str | None = cfg.escalate_reasoning_effort
        self.escalate_on: tuple[str, ...] = cfg.escalate_on
        self.escalate_clean_workspace: bool = cfg.escalate_clean_workspace
        self.escalate_max_handoff_diff_chars: int = cfg.escalate_max_handoff_diff_chars
        self.escalate_max_handoff_output_chars: int = cfg.escalate_max_handoff_output_chars

        self.trust_project_tools, project_claim_ignored = resolve_project_tool_trust(
            trust_project_tools, self.layers
        )
        if project_claim_ignored:
            print(f"⚠️ Notice: {PROJECT_TRUST_NOTICE}", file=sys.stderr)

        plugin_hook_specs: list[Mapping[str, Any]] = []
        if not isinstance(hooks, HookRegistry):
            for p_disc in self._discover_enabled_plugins(self.explicit_workspace_dir).values():
                for spec in p_disc.manifest.hooks:
                    plugin_hook_specs.append(spec)

        if isinstance(hooks, HookRegistry):
            self.hooks = hooks
            for name in cfg.disabled_hooks:
                self.hooks.disable(name)
        else:
            self.hooks = build_hook_registry(
                include_defaults=cfg.include_default_hooks,
                hook_specs=tuple(plugin_hook_specs) + cfg.hooks,
                extra_hooks=extra_hook_items,
                disabled_hooks=cfg.disabled_hooks,
                trust_project_hooks=self.trust_project_tools,
                finish_verification_gate=cfg.finish_verification_gate,
                finish_gate_require_unfiltered=cfg.finish_gate_require_unfiltered,
            )

        if isinstance(self.model, CacheAwareModel):
            self.model.set_cache_ttl(self.cache_ttl)
        if isinstance(self.model, ReasoningAwareModel):
            self.model.set_reasoning_effort(self.reasoning_effort)
        if self.max_completion_tokens is not None:
            set_limit = getattr(self.model, "set_max_completion_tokens", None)
            if callable(set_limit):
                set_limit(self.max_completion_tokens)

        self.custom_tools = tools if tools is not None else custom_tools
        self.extra_tools = list(extra_tools or [])
        self.evaluator = evaluator
        self.action_formatters = action_formatters
        self.verbose = verbose
        self.require_finish_tool = bool(require_finish_tool)

        from core.model import load_provider_registry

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

        self.provider_registry = load_provider_registry(
            global_dir=self.global_dir,
            project_dir=self.explicit_workspace_dir,
            inline_providers=self.merged_config.get("providers"),
            plugin_providers=self.plugin_provider_profiles,
        )
        self.active_loop: AgentLoop | None = None
        self.active_env: Environment | None = None
        self._active_tool_providers: list[ToolProvider] = []
        self._provider_deferrals: dict[int, tuple[bool, frozenset[str]]] = {}
        self._initial_git_head: str | None = None
        self.checkpoint_manager: CheckpointManager | None = None

    def _evaluate(self, env: Environment, tracer: Tracer) -> EvalResult | None:
        """Grades a finished run when an evaluator is configured."""
        if not self.evaluator:
            return None
        if self.verbose:
            print(f"\n{'=' * 20} Running Evaluation {'=' * 20}")
        result = self.evaluator.evaluate(env, tracer.steps)
        if self.verbose:
            emoji = "✅" if result.passed else "❌"
            print(f"{emoji} Evaluation Passed: {result.passed} (Score: {result.score})")
            print(f"Feedback: {result.feedback.strip()}")
        return result

    def _write_patch(self, patch_diff: str | None, run_dir: Path) -> str | None:
        """Persists the workspace diff next to the trace, returning its path."""
        if not patch_diff:
            return None
        patch_file = run_dir / "patch.diff"
        patch_file.write_text(patch_diff, encoding="utf-8")
        if self.verbose:
            print(f"📦 Git patch saved to: {patch_file}")
        return str(patch_file)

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
        if self.preset is not None and self.preset.system_prompt:
            return self.preset.system_prompt
        return DEFAULT_SYSTEM_PROMPT

    def _load_agents_instructions(self, workspace: Path) -> str:
        if self.preset is None:
            return load_agents_instructions(workspace, self.global_dir)
        g_dir = self.global_dir if self.preset.inherit_global else None
        return load_agents_instructions(
            workspace,
            g_dir,
            include_workspace=self.preset.include_workspace_agents_md,
        )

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
        merged: dict[str, Skill] = dict(
            self._discover_plugin_declarative(workspace, path_base=path_base).skills
        )
        if self.preset is None:
            merged.update(discover_skills(workspace, self.global_dir, path_base=path_base))
            return merged
        if self.preset.inherit_global and self.global_dir is not None:
            merged.update(discover_skills(None, self.global_dir, path_base=path_base))
        merged.update(discover_preset_skills(self.preset, path_base=path_base))
        if self.preset.inherit_project and workspace is not None:
            merged.update(discover_skills(workspace, None, path_base=path_base))
        return merged

    def _discover_subagents(self, config_ws: Path | None) -> dict[str, Subagent]:
        plugin_subagents = self._discover_plugin_declarative(config_ws).subagents
        if self.preset is None:
            merged = discover_subagents(config_ws, self.global_dir)
            # Layer plugin subagents above builtins but below global/project user subagents.
            out = dict(BUILTIN_SUBAGENTS)
            out.update(plugin_subagents)
            out.update(
                {
                    k: v
                    for k, v in merged.items()
                    if k not in BUILTIN_SUBAGENTS or v != BUILTIN_SUBAGENTS[k]
                }
            )
            return out
        merged = dict(BUILTIN_SUBAGENTS) if self.preset.include_builtin_subagents else {}
        merged.update(plugin_subagents)
        if self.preset.inherit_global and self.global_dir is not None:
            merged.update(discover_subagents(None, self.global_dir, include_builtins=False))
        merged.update(discover_preset_subagents(self.preset))
        if self.preset.inherit_project and config_ws is not None:
            merged.update(discover_subagents(config_ws, None, include_builtins=False))
        return merged

    def _discover_commands(self, config_ws: Path | None) -> dict[str, Command]:
        merged: dict[str, Command] = dict(self._discover_plugin_declarative(config_ws).commands)
        if self.preset is None:
            merged.update(discover_commands(config_ws, self.global_dir))
            return merged
        if self.preset.inherit_global and self.global_dir is not None:
            merged.update(discover_commands(None, self.global_dir))
        merged.update(discover_preset_commands(self.preset))
        if self.preset.inherit_project and config_ws is not None:
            merged.update(discover_commands(config_ws, None))
        return merged

    def _discover_tool_plugins(
        self,
        config_ws: Path | None,
        env: Environment,
        *,
        deferred_tool_names: set[str] | None = None,
    ) -> list[Tool]:
        by_name: dict[str, Tool] = {}
        for tool in self._discover_plugin_declarative(
            config_ws,
            env=env,
            deferred_tool_names=deferred_tool_names,
        ).tools:
            by_name[tool.name] = tool
        if self.preset is None:
            for tool in discover_tool_plugins(
                workspace_dir=config_ws,
                global_dir=self.global_dir,
                env=env,
                trust_project_tools=self.trust_project_tools,
            ):
                by_name[tool.name] = tool
            return list(by_name.values())
        if self.preset.inherit_global and self.global_dir is not None:
            for tool in discover_tool_plugins(
                workspace_dir=None,
                global_dir=self.global_dir,
                env=env,
                trust_project_tools=self.trust_project_tools,
            ):
                by_name[tool.name] = tool
        for tool in discover_preset_tools(
            self.preset,
            env=env,
            trust_project_tools=self.trust_project_tools,
        ):
            by_name[tool.name] = tool
        if self.preset.inherit_project and config_ws is not None:
            for tool in discover_tool_plugins(
                workspace_dir=config_ws,
                global_dir=None,
                env=env,
                trust_project_tools=self.trust_project_tools,
            ):
                by_name[tool.name] = tool
        return list(by_name.values())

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

        preset_allows_code_mode = True
        if self.preset is not None and self.preset.tools is not None:
            preset_allows_code_mode = "code_mode" in self.preset.tools
        can_enable_code_mode = preset_allows_code_mode and registry_getter is not None

        config_ws = (
            self._config_workspace(self.explicit_workspace_dir)
            if self.explicit_workspace_dir
            else None
        )
        enabled_plugins = self._discover_enabled_plugins(config_ws)

        plugin_mcp_servers: dict[str, dict[str, Any]] = {}
        extra_helpers: list[Any] = []
        wants_code_mode = bool(self.enable_code_mode)
        deferred_plugins: list[DiscoveredPlugin] = []

        def _register_contrib(item: DiscoveredPlugin, contrib: PluginContribution) -> None:
            nonlocal wants_code_mode
            if contrib.request_code_mode:
                wants_code_mode = True
            for helper in contrib.code_mode_helpers:
                extra_helpers.append(helper)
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
                    from core.model import load_provider_registry

                    self.provider_registry = load_provider_registry(
                        global_dir=self.global_dir,
                        project_dir=self.explicit_workspace_dir,
                        inline_providers=self.merged_config.get("providers"),
                        plugin_providers=self.plugin_provider_profiles,
                    )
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

        # Pass 1: unconditional plugins (may contribute mcp_servers or providers)
        for item in enabled_plugins.values():
            if item.manifest.activate_on_config_keys:
                deferred_plugins.append(item)
                continue
            if not (
                item.manifest.provider
                or item.manifest.entrypoint_object
                or item.manifest.runtime
                or item.manifest.mcp_servers
                or item.manifest.providers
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
            _register_contrib(item, load_plugin_contribution(item.manifest, ctx))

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
            _register_contrib(item, load_plugin_contribution(item.manifest, ctx))

        if wants_code_mode and can_enable_code_mode and "code_mode" not in existing_names:
            from core.code_mode import CodeModeHelper, CodeModeToolProvider

            def _merged_helpers() -> list[CodeModeHelper]:
                by_name: dict[str, CodeModeHelper] = {}
                for h in extra_helpers:
                    if isinstance(h, CodeModeHelper):
                        by_name[h.name] = h
                for h in collect_code_mode_helpers(providers):
                    by_name[h.name] = h
                return list(by_name.values())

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
                if "code_mode_sandbox" in layer and layer["code_mode_sandbox"] is not None:
                    layer_sb = layer["code_mode_sandbox"]
                    if isinstance(raw_sandbox, dict) and isinstance(layer_sb, Mapping):
                        raw_sandbox = {**raw_sandbox, **layer_sb}
                    elif isinstance(layer_sb, Mapping):
                        raw_sandbox = dict(layer_sb)
                    else:
                        raw_sandbox = layer_sb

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

            providers.append(CodeModeToolProvider(registry_getter, **cm_kwargs))
        return providers

    def _teardown_tool_providers(self) -> None:
        providers = list(self._active_tool_providers)
        self._active_tool_providers = []
        for provider in reversed(providers):
            try:
                provider.teardown()
            except Exception:
                pass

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
                sandboxed=effective_sandboxed,
                agents_instructions=effective_agents,
                skills_index=effective_skills,
                default_max_steps=self.subagent_max_steps,
                include_tool_docs=self.include_tool_docs,
            )

        # 1. Base tools (unless disabled or explicit custom_tools override)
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
            registry.register(_make_subagent_tool(self._discover_subagents(config_ws)))
        elif self.custom_tools:
            for t in self.custom_tools:
                if not effective_allow_network and is_network_tool(t):
                    continue
                registry.register(t)

        # 2. Additive extra_tools explicitly provided
        for t in self.extra_tools:
            if not effective_allow_network and is_network_tool(t):
                continue
            registry.register(t)

        # 3. Dynamic plugins auto-discovered from global, preset, and project directories
        if self.auto_discover_tools:
            deferred_plugin_tool_names: set[str] = set()
            discovered = self._discover_tool_plugins(
                config_ws, env, deferred_tool_names=deferred_plugin_tool_names
            )
            for t in discovered:
                if not effective_allow_network and is_network_tool(t):
                    continue
                if t.name in registry:
                    print(
                        f"⚠️ Warning: Discovered tool plugin '{t.name}' overrides existing tool '{t.name}'.",
                        file=sys.stderr,
                    )
                is_deferred = True if t.name in deferred_plugin_tool_names else None
                registry.register(t, deferred=is_deferred)

        # If defaults were disabled for a preset that defines its own subagents,
        # expose SubagentTool unless disallowed by preset.tools.
        if (
            self.preset is not None
            and "subagent" not in registry
            and (self.preset.tools is None or "subagent" in self.preset.tools)
        ):
            preset_subagents = self._discover_subagents(config_ws)
            if preset_subagents:
                registry.register(_make_subagent_tool(preset_subagents))

        # 4. Lifecycle-managed ToolProviders (e.g., bundled plugins/mcp or custom providers)
        for provider in tool_providers:
            defer_all, defer_names = self._provider_deferrals.get(
                id(provider), (False, frozenset())
            )
            for t in provider.get_tools():
                if not effective_allow_network and is_network_tool(t):
                    continue
                is_deferred = True if (defer_all or t.name in defer_names) else None
                registry.register(t, deferred=is_deferred)

        # 5. Preset tool allow-list (keep 'finish' intact when required)
        if self.preset is not None and self.preset.tools is not None:
            registry.filter_names(self.preset.tools)

        # 6. Generic tool_search helper when discoverable deferred tools are registered
        if (
            registry.discoverable_deferred_tools()
            and "tool_search" not in registry
            and (
                self.preset is None
                or self.preset.tools is None
                or "tool_search" in self.preset.tools
            )
        ):
            registry.register(ToolSearchTool(registry))

        # 7. Explicit completion tool for autonomous runs unless already supplied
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
        subagent_tool = tool_registry.get("subagent")
        if isinstance(subagent_tool, SubagentTool):
            subagents_index = render_subagents_index(subagent_tool.subagents)
        elif "subagent" in tool_registry:
            subagents_index = render_subagents_index(self._discover_subagents(config_ws))
        else:
            subagents_index = ""
        effective_agents = (
            agents_instructions
            if agents_instructions is not None
            else self._load_agents_instructions(config_ws)
        )
        effective_skills = (
            skills_index
            if skills_index is not None
            else render_skills_index(self._discover_skills(config_ws))
        )
        return build_system_prompt(
            base_prompt,
            tool_docs=tool_registry.to_system_prompt_snippet() if self.include_tool_docs else "",
            workspace=workspace,
            sandboxed=use_sandbox,
            agents_instructions=effective_agents,
            skills_index=effective_skills,
            subagents_index=subagents_index,
            provider_summaries=provider_summaries,
            require_finish_tool=require_finish_tool,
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
        active_providers = self._build_tool_providers(
            allow_network_tools=effective_allow_network,
            sandboxed=use_sandbox or active_docker,
            docker=active_docker,
            registry_getter=lambda: registry_holder[0] if registry_holder else None,
        )
        started_providers: list[ToolProvider] = []
        try:
            for provider in active_providers:
                provider.startup(env)
                started_providers.append(provider)
            self._active_tool_providers = started_providers
            self._initial_git_head = env.get_git_head()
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
            provider_summaries = [
                summary.strip()
                for provider in started_providers
                if any(getattr(t, "name", "") in tool_registry for t in provider.get_tools())
                and (summary := provider.prompt_summary())
                and summary.strip()
            ]
            deferred_count = len(tool_registry.discoverable_deferred_tools())
            if deferred_count > 0 and "tool_search" in tool_registry:
                provider_summaries.append(
                    f"Deferred tools available ({deferred_count} tools hidden from upfront schemas): "
                    "use `tool_search` to inspect schemas and activate matching tools."
                )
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

    def _has_escalation_target(self) -> bool:
        """Returns True when a task-boundary escalation model or reasoning effort is configured."""
        return (
            self._explicit_escalate_model is not None
            or self.escalate_model is not None
            or self.escalate_reasoning_effort is not None
        )

    def _resolve_escalation_runtime(
        self,
        *,
        base_model: Model,
        base_effort: str | None,
        base_max_context: int,
        task_max_context: int | None,
    ) -> tuple[bool, str, Model, str | None, int]:
        """Resolves the model, reasoning effort, and context cap for escalated Attempt 2."""
        target_effort = (
            self.escalate_reasoning_effort
            if self.escalate_reasoning_effort is not None
            else base_effort
        )
        preset_cap = resolve_preset_context_cap(self.preset)

        def _cap_context(raw_cap: int | None, fallback: int) -> int:
            resolved = raw_cap if type(raw_cap) is int and raw_cap > 0 else fallback
            if preset_cap is not None:
                resolved = min(resolved, preset_cap)
            if type(task_max_context) is int and task_max_context > 0:
                resolved = min(resolved, task_max_context)
            return resolved

        if self._explicit_escalate_model is not None:
            new_model = self._explicit_escalate_model
            if self.escalate_reasoning_effort is not None and isinstance(
                new_model, ReasoningAwareModel
            ):
                new_model.set_reasoning_effort(target_effort)
            if self.max_completion_tokens is not None:
                set_limit = getattr(new_model, "set_max_completion_tokens", None)
                if callable(set_limit):
                    set_limit(self.max_completion_tokens)
            detected = (
                new_model.get_context_window()
                if isinstance(new_model, ContextWindowAwareModel)
                else None
            )
            return True, "", new_model, target_effort, _cap_context(detected, base_max_context)

        if isinstance(self.escalate_model, (str, Mapping)):
            raw_spec: str | dict[str, Any] = (
                self.escalate_model
                if isinstance(self.escalate_model, str)
                else dict(self.escalate_model)
            )
            ok, target_spec, error = self._canonical_model_spec(raw_spec)
            if not ok or target_spec is None:
                return False, error, base_model, base_effort, base_max_context
            try:
                new_model = build_model_from_spec(
                    spec=target_spec,
                    config=self.merged_config,
                    registry=self.provider_registry,
                    cache_ttl=self.cache_ttl,
                    reasoning_effort=target_effort,
                    global_dir=self.global_dir,
                    model_providers=self.model_providers,
                )
            except Exception as exc:
                return (
                    False,
                    f"Failed to build escalation model '{self.escalate_model}': {exc}",
                    base_model,
                    base_effort,
                    base_max_context,
                )
            if self.max_completion_tokens is not None:
                set_limit = getattr(new_model, "set_max_completion_tokens", None)
                if callable(set_limit):
                    set_limit(self.max_completion_tokens)
            cap = self._resolve_model_context_cap(target_spec, new_model)
            return True, "", new_model, target_effort, _cap_context(cap, base_max_context)

        if isinstance(base_model, ReasoningAwareModel):
            base_model.set_reasoning_effort(target_effort)
        return True, "", base_model, target_effort, base_max_context

    def _reset_workspace_for_escalation(
        self,
        env: Environment,
        task: Task,
        *,
        use_sandbox: bool,
        checkpoint_mgr: CheckpointManager | None,
    ) -> None:
        """Restores the workspace to its pre-Attempt-1 state when ``escalate_clean_workspace`` is on."""
        if use_sandbox and self._initial_git_head:
            code, obj_type = env.execute_bash(
                f"git cat-file -t {shlex.quote(self._initial_git_head)}"
            )
            if code == 0 and obj_type.strip() == "commit":
                env.execute_bash(
                    f"git reset --hard {shlex.quote(self._initial_git_head)} && git clean -fd -e .logs"
                )
                if task.initial_files:
                    env.populate_files(task.initial_files)
                return

        if checkpoint_mgr is not None and checkpoint_mgr.has_checkpoints:
            checkpoint_mgr.undo()
        if task.initial_files:
            env.populate_files(task.initial_files)

    def run(self, task: Task) -> RunResult:
        """One-shot batch execution mode (e.g. for benchmarks or tests)."""
        run_start = time.time()
        base_model = self.model
        base_effort = self.reasoning_effort
        base_max_context = self.max_context_tokens
        start_rl_wait = self._rate_limit_wait()
        start_cost = extract_reported_cost(self.get_cache_stats())
        system_prompt = task.system_prompt or self._default_system_prompt()
        require_finish = bool(self.require_finish_tool or task.require_finish_tool)

        active_docker = self.docker or bool(task.docker_image)
        active_image = task.docker_image or self.docker_image
        effective_network = (
            task.docker_network if task.docker_network is not None else self.docker_network
        )
        effective_allow_network = (
            self.allow_network_tools and task.allow_network_tools and (effective_network != "none")
        )
        effective_bash_timeout = (
            task.bash_timeout if task.bash_timeout is not None else self.bash_timeout
        )
        if effective_bash_timeout <= 0:
            raise ValueError(
                f"Unsupported bash_timeout: {effective_bash_timeout}. Must be greater than 0."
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
        use_sandbox = self.sandbox or force_sandbox or (self.explicit_workspace_dir is None)

        env, tool_registry, _, tracer, loop, run_dir = self._setup_run(
            task_id=task.id,
            system_prompt=system_prompt,
            initial_instruction=task.instruction,
            initial_files=task.initial_files,
            force_sandbox=force_sandbox,
            docker_image=task.docker_image,
            init_workdir=task.init_workdir,
            require_finish_tool=require_finish,
            docker_network=effective_network,
            allow_network_tools=effective_allow_network,
            bash_timeout=effective_bash_timeout,
            initial_images=task.images,
            max_context_tokens=task.max_context_tokens,
            trigger_ratio=task.trigger_ratio,
        )

        subagent_tool = tool_registry.get("subagent")
        escalation_checkpoint: CheckpointManager | None = None
        if (
            self.escalate_clean_workspace
            and self._has_escalation_target()
            and self.checkpoint_manager is None
        ):
            escalation_checkpoint = CheckpointManager(
                workspace_dir=env.workspace_dir,
                storage_dir=run_dir / "escalation_checkpoint",
            )

        def _subagent_snapshot() -> tuple[int, TokenUsage | None, float | None]:
            if not isinstance(subagent_tool, SubagentTool):
                return 0, None, None
            steps = int(getattr(subagent_tool, "total_steps", 0) or 0)
            usage = subagent_tool.total_usage
            cost = (
                float(getattr(subagent_tool, "total_cost_usd", 0.0) or 0.0)
                if getattr(subagent_tool, "has_reported_cost", False)
                else None
            )
            return steps, usage, cost

        def _make_attempt_cost_getter(
            step_offset: int,
            attempt_start_cost: float | None,
        ) -> Callable[[], float | None]:
            def _cost() -> float | None:
                _, _, sub_cost = _subagent_snapshot()
                return summarize_run_cost(
                    (step.usage for step in tracer.steps[step_offset:]),
                    self.get_cache_stats(),
                    start_cost_usd=attempt_start_cost,
                    subagent_cost_usd=sub_cost,
                )

            return _cost

        def _bind_subagent_budget(
            attempt_cost_fn: Callable[[], float | None],
            budget_usd: float | None,
        ) -> None:
            if not isinstance(subagent_tool, SubagentTool):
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

        attempt1_cost_getter = _make_attempt_cost_getter(0, start_cost)
        _bind_subagent_budget(attempt1_cost_getter, effective_max_cost)

        try:
            if self.verbose:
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

            task_deadline = (run_start + task.timeout_seconds) if task.timeout_seconds else None
            if isinstance(self.model, DeadlineAwareModel):
                self.model.set_deadline(task_deadline)

            if self.checkpoint_manager is not None:
                self.checkpoint_manager.create(label=task.id)
            elif escalation_checkpoint is not None:
                escalation_checkpoint.create(label=f"{task.id}:attempt1")

            _, finish_reason1, _ = self._execute_steps(
                loop=loop,
                tracer=tracer,
                start_step=1,
                max_steps=task.max_steps,
                deadline=task_deadline,
                require_finish_tool=require_finish,
                max_cost_usd=effective_max_cost,
                cost_getter=attempt1_cost_getter if effective_max_cost is not None else None,
            )

            attempt1_duration = time.time() - run_start
            attempt1_steps = list(tracer.steps)
            attempt1_stop_detail = attempt1_steps[-1].stop_detail if attempt1_steps else None
            patch_diff = env.get_git_patch(base_ref=self._initial_git_head)
            eval_result = self._evaluate(env, tracer)

            c_stats1 = self.get_cache_stats()
            if not isinstance(c_stats1, dict):
                c_stats1 = {"cache_ttl": self.cache_ttl}
            sub_steps1, sub_usage1, sub_cost1 = _subagent_snapshot()
            attr1 = summarize_run_attribution(
                (step.usage for step in attempt1_steps),
                c_stats1,
                start_cost_usd=start_cost,
                subagent_usage=sub_usage1,
                subagent_cost_usd=sub_cost1,
            )
            attempt1_rl_wait = max(0.0, self._rate_limit_wait() - start_rl_wait)
            attempt1_passed = eval_result.passed if eval_result else (finish_reason1 == "completed")

            escalation_reason = select_escalation_reason(
                passed=attempt1_passed,
                finish_reason=finish_reason1,
                escalate_on=self.escalate_on,
                has_target=self._has_escalation_target(),
                eval_result=eval_result,
                hook_state=loop._hook_state,
            )

            remaining_cost_budget: float | None = effective_max_cost
            if escalation_reason is not None and effective_max_cost is not None:
                if attr1.total_cost_usd is not None and attr1.total_cost_usd >= effective_max_cost:
                    tracer.log(
                        f"\n⚠️ Escalation skipped ({escalation_reason}): "
                        f"max_cost_usd=${effective_max_cost:.4f} already reached "
                        f"(${attr1.total_cost_usd:.4f} spent in Attempt 1)."
                    )
                    escalation_reason = None
                elif attr1.total_cost_usd is not None:
                    remaining_cost_budget = round(
                        max(0.0, effective_max_cost - attr1.total_cost_usd), 10
                    )

            if (
                escalation_reason is not None
                and task_deadline is not None
                and time.time() >= task_deadline
            ):
                tracer.log(
                    f"\n⚠️ Escalation skipped ({escalation_reason}): task timeout already reached."
                )
                escalation_reason = None

            escalated = False
            escalated_from: str | None = None
            escalated_to: str | None = None
            attempts_meta: list[dict[str, Any]] | None = None
            finish_reason = finish_reason1
            c_stats_final = c_stats1
            final_start_cost = start_cost
            attr = attr1
            sub_steps = sub_steps1
            task_rl_wait = attempt1_rl_wait

            if escalation_reason is not None:
                ok_esc, err_esc, esc_model, esc_effort, esc_max_context = (
                    self._resolve_escalation_runtime(
                        base_model=base_model,
                        base_effort=base_effort,
                        base_max_context=loop.memory.max_context_tokens,
                        task_max_context=task.max_context_tokens,
                    )
                )
                if not ok_esc:
                    tracer.log(f"\n⚠️ Escalation skipped ({escalation_reason}): {err_esc}")
                    escalation_reason = None
                else:
                    escalated = True
                    escalated_from = format_escalation_target_label(base_model, base_effort)
                    escalated_to = format_escalation_target_label(
                        esc_model,
                        esc_effort,
                        fallback_spec=(
                            self.escalate_model
                            if isinstance(self.escalate_model, (str, Mapping))
                            else None
                        ),
                    )
                    tracer.log(
                        f"\n🔼 Escalating task '{task.id}' (reason: {escalation_reason}): "
                        f"{escalated_from} -> {escalated_to}"
                    )

                    if self.escalate_clean_workspace:
                        self._reset_workspace_for_escalation(
                            env,
                            task,
                            use_sandbox=use_sandbox,
                            checkpoint_mgr=(
                                self.checkpoint_manager
                                if self.checkpoint_manager is not None
                                else escalation_checkpoint
                            ),
                        )
                        tracer.log("🧹 Reset workspace to clean pre-task state for Attempt 2.")

                    handoff_prompt = build_escalation_handoff_prompt(
                        original_instruction=tracer.task.instruction,
                        finish_reason=finish_reason1,
                        step_count=len(attempt1_steps),
                        eval_result=eval_result,
                        steps=attempt1_steps,
                        patch_diff=patch_diff,
                        clean_workspace=self.escalate_clean_workspace,
                        stop_detail=attempt1_stop_detail,
                        max_output_chars=self.escalate_max_handoff_output_chars,
                        max_diff_chars=self.escalate_max_handoff_diff_chars,
                    )
                    handoff_content: MessageContent = (
                        build_multimodal_content(handoff_prompt, task.images)
                        if task.images
                        else handoff_prompt
                    )
                    memory2 = Memory(
                        system_prompt=loop.memory.system_prompt,
                        user_prompt=handoff_content,
                        max_context_tokens=esc_max_context,
                        trigger_ratio=loop.memory.trigger_ratio,
                    )

                    self.model = esc_model
                    self.reasoning_effort = esc_effort
                    self.max_context_tokens = esc_max_context
                    if isinstance(esc_model, DeadlineAwareModel):
                        esc_model.set_deadline(task_deadline)

                    if isinstance(subagent_tool, SubagentTool):
                        subagent_tool.total_usage = TokenUsage()
                        subagent_tool.total_steps = 0
                        subagent_tool.total_cost_usd = 0.0
                        subagent_tool.has_reported_cost = False
                        subagent_tool.max_context_tokens_getter = lambda: memory2.max_context_tokens
                        subagent_tool.trigger_ratio = memory2.trigger_ratio
                        subagent_tool.on_file_modified = memory2.record_modified_file

                    attempt2_step_offset = len(attempt1_steps)
                    attempt2_start_cost = extract_reported_cost(self.get_cache_stats())
                    attempt2_start_rl = self._rate_limit_wait()
                    attempt2_start_time = time.time()
                    attempt2_cost_getter = _make_attempt_cost_getter(
                        attempt2_step_offset, attempt2_start_cost
                    )
                    _bind_subagent_budget(attempt2_cost_getter, remaining_cost_budget)

                    loop2 = AgentLoop(model=esc_model, memory=memory2, tools=tool_registry)
                    self.active_loop = loop2

                    _, finish_reason, _ = self._execute_steps(
                        loop=loop2,
                        tracer=tracer,
                        start_step=attempt2_step_offset + 1,
                        max_steps=task.max_steps,
                        deadline=task_deadline,
                        require_finish_tool=require_finish,
                        max_cost_usd=remaining_cost_budget,
                        cost_getter=(
                            attempt2_cost_getter if remaining_cost_budget is not None else None
                        ),
                    )
                    attempt2_duration = time.time() - attempt2_start_time
                    attempt2_steps = tracer.steps[attempt2_step_offset:]

                    patch_diff = env.get_git_patch(base_ref=self._initial_git_head)
                    eval_result = self._evaluate(env, tracer)

                    c_stats2 = self.get_cache_stats()
                    if not isinstance(c_stats2, dict):
                        c_stats2 = {"cache_ttl": self.cache_ttl}
                    sub_steps2, sub_usage2, sub_cost2 = _subagent_snapshot()
                    attr2 = summarize_run_attribution(
                        (step.usage for step in attempt2_steps),
                        c_stats2,
                        start_cost_usd=attempt2_start_cost,
                        subagent_usage=sub_usage2,
                        subagent_cost_usd=sub_cost2,
                    )
                    attempt2_rl_wait = max(0.0, self._rate_limit_wait() - attempt2_start_rl)
                    attempt2_passed = (
                        eval_result.passed if eval_result else (finish_reason == "completed")
                    )

                    attr = combine_attempt_attributions(attr1, attr2)
                    sub_steps = sub_steps1 + sub_steps2
                    task_rl_wait = attempt1_rl_wait + attempt2_rl_wait
                    c_stats_final = c_stats2
                    final_start_cost = attempt2_start_cost
                    attempts_meta = [
                        AttemptSummary(
                            attempt=1,
                            model=escalated_from,
                            reasoning_effort=base_effort,
                            finish_reason=finish_reason1,
                            passed=attempt1_passed,
                            steps=len(attempt1_steps),
                            duration_s=attempt1_duration,
                            attribution=attr1,
                            subagent_steps=sub_steps1,
                            rate_limit_wait_s=attempt1_rl_wait,
                        ).to_trace_dict(),
                        AttemptSummary(
                            attempt=2,
                            model=escalated_to,
                            reasoning_effort=esc_effort,
                            finish_reason=finish_reason,
                            passed=attempt2_passed,
                            steps=len(attempt2_steps),
                            duration_s=attempt2_duration,
                            attribution=attr2,
                            subagent_steps=sub_steps2,
                            rate_limit_wait_s=attempt2_rl_wait,
                        ).to_trace_dict(),
                    ]

            total_duration = time.time() - run_start
            total_steps = len(tracer.steps)
            patch_path = self._write_patch(patch_diff, run_dir)

            if effective_max_cost is not None and attr.total_cost_usd is None:
                tracer.log(
                    f"\n⚠️ max_cost_usd=${effective_max_cost:.4f} was configured, "
                    "but no provider cost telemetry was reported; spend limit was not triggered."
                )

            trace_telemetry = dict(c_stats_final)
            trace_telemetry["total_prompt_tokens"] = attr.total_usage.prompt_tokens
            trace_telemetry["total_completion_tokens"] = attr.total_usage.completion_tokens
            trace_telemetry["total_cached_tokens"] = attr.total_usage.cached_tokens
            trace_telemetry["cache_hit_rate_pct"] = attr.total_usage.cache_hit_rate_pct
            trace_telemetry["compactions"] = sum(1 for s in tracer.steps if s.compaction_applied)
            if attr.total_cost_usd is not None:
                trace_telemetry["total_cost_usd"] = attr.total_cost_usd
            elif final_start_cost is not None or escalated:
                trace_telemetry.pop("total_cost_usd", None)

            parent_meta: dict[str, Any] = {
                "steps": total_steps,
                **attr.parent_usage.as_dict(),
            }
            if attr.parent_cost_usd is not None:
                parent_meta["total_cost_usd"] = attr.parent_cost_usd
            subagent_meta: dict[str, Any] = {
                "steps": sub_steps,
                **attr.subagent_usage.as_dict(),
            }
            if attr.subagent_cost_usd is not None:
                subagent_meta["total_cost_usd"] = attr.subagent_cost_usd
            trace_telemetry["parent"] = parent_meta
            trace_telemetry["subagents"] = subagent_meta
            if escalated:
                trace_telemetry["escalated"] = True
                trace_telemetry["escalation_reason"] = escalation_reason
                trace_telemetry["escalated_from"] = escalated_from
                trace_telemetry["escalated_to"] = escalated_to
                if attempts_meta is not None:
                    trace_telemetry["attempts"] = attempts_meta

            json_trace_path, md_trace_path = tracer.finalize(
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
                duration_s=total_duration,
                finish_reason=finish_reason,
                trace_path=str(json_trace_path),
                workspace_path=str(env.workspace_dir),
                eval_result=eval_result,
                patch_path=patch_path,
                prompt_tokens=attr.total_usage.prompt_tokens,
                completion_tokens=attr.total_usage.completion_tokens,
                cached_tokens=attr.total_usage.cached_tokens,
                cache_hit_rate_pct=attr.total_usage.cache_hit_rate_pct,
                rate_limit_wait_s=task_rl_wait,
                total_cost_usd=attr.total_cost_usd,
                subagent_steps=sub_steps,
                subagent_prompt_tokens=attr.subagent_usage.prompt_tokens,
                subagent_completion_tokens=attr.subagent_usage.completion_tokens,
                subagent_cached_tokens=attr.subagent_usage.cached_tokens,
                parent_cost_usd=attr.parent_cost_usd,
                subagent_cost_usd=attr.subagent_cost_usd,
                escalated=escalated,
                escalation_reason=escalation_reason if escalated else None,
                escalated_from=escalated_from,
                escalated_to=escalated_to,
            )
        finally:
            if isinstance(subagent_tool, SubagentTool):
                subagent_tool.remaining_cost_getter = None
            if isinstance(self.model, DeadlineAwareModel):
                self.model.set_deadline(None)
            self.model = base_model
            self.reasoning_effort = base_effort
            self.max_context_tokens = base_max_context
            if isinstance(base_model, ReasoningAwareModel):
                base_model.set_reasoning_effort(base_effort)
            if isinstance(base_model, DeadlineAwareModel):
                base_model.set_deadline(None)
            if self.checkpoint_manager is not None:
                self.checkpoint_manager.cleanup()
            if escalation_checkpoint is not None:
                escalation_checkpoint.cleanup()
            self._teardown_tool_providers()
            env.teardown()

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
            turns = TurnState(step_index=self._replay_resumed_session(state, memory, resume))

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

    def _replay_resumed_session(self, state: Any, memory: Memory, resume: Any) -> int:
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
        step_index = meta.get("total_steps", 0) + 1
        replay_messages(state, messages)
        state.add_system(
            f"🔄 Resumed session '{meta.get('run_id')}' "
            f"({len(messages)} messages loaded, continuing at step {step_index})."
        )
        return step_index
