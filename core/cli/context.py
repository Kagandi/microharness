"""Shared CLI context, plugin loading, and run summary helpers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.auth import load_auth_plugins
from core.config import ConfigLayers
from core.defaults import get_default
from core.evaluator import Evaluator
from core.harness import Harness
from core.model import MockModel, Model, ResettableModel
from core.plugins import PluginContribution, load_model_plugins
from core.presets import AgentPreset
from core.protocols import AuthFlowProvider, ModelProvider
from core.providers import build_model_from_spec, load_provider_registry
from core.types import RunResult
from core.usage import coerce_reported_cost


def normalize_optional_str(value: Any) -> str | None:
    """Strips optional string inputs and turns empty/whitespace strings into None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def load_cli_model_plugins(
    layers: ConfigLayers,
    *,
    global_dir: Path,
    target_dir: Path | None = None,
    preset: AgentPreset | None = None,
    trust_project_tools: bool = False,
    plugin_options: dict[str, Any] | None = None,
) -> PluginContribution:
    """Loads Tier 2 auth signers and model/auth plugins allowed by active config layers."""
    load_auth_plugins(global_dir / "auth")
    merged = layers.merged
    raw_enable = merged.get("enable_plugins")
    enable_plugins = bool(get_default("enable_plugins") if raw_enable is None else raw_enable)
    raw_ep = merged.get("enable_entrypoint_plugins")
    enable_ep = bool(get_default("enable_entrypoint_plugins") if raw_ep is None else raw_ep)
    raw_disabled = merged.get("disabled_plugins")
    disabled = list(raw_disabled) if isinstance(raw_disabled, list) else []
    raw_plugins = merged.get("plugins")
    explicit_plugins = dict(raw_plugins) if isinstance(raw_plugins, dict) else None
    return load_model_plugins(
        layers,
        workspace_dir=target_dir,
        global_dir=global_dir,
        preset=preset,
        trust_project_tools=trust_project_tools,
        enable_plugins=enable_plugins,
        enable_entrypoint_plugins=enable_ep,
        plugin_options=plugin_options,
        explicit_plugins=explicit_plugins,
        disabled_plugins=disabled,
    )


def print_run_summary(result: RunResult) -> None:
    """Prints the post-run outcome, token/cost telemetry, and artifact paths."""
    print("=" * 60)
    if result.eval_result:
        print(f"Outcome: {'PASSED ✅' if result.passed else 'FAILED ❌'} (Score: {result.score})")
    else:
        print(f"Outcome: {'PASSED ✅' if result.passed else 'FINISHED 🏁'}")
    print(f"Total Steps: {result.total_steps}")
    if result.prompt_tokens or result.completion_tokens:
        cached_info = (
            f" ({result.cached_tokens:,} cached - {result.cache_hit_rate_pct:.1f}% hit rate)"
            if result.cached_tokens
            else ""
        )
        print(f"Tokens: {result.prompt_tokens:,} in{cached_info}, {result.completion_tokens:,} out")
    cost_usd = coerce_reported_cost(getattr(result, "total_cost_usd", None))
    if cost_usd is not None:
        print(f"Cost: ${cost_usd:.4f}")
    sub_steps = getattr(result, "subagent_steps", 0)
    if isinstance(sub_steps, int) and not isinstance(sub_steps, bool) and sub_steps > 0:
        sub_cost = coerce_reported_cost(getattr(result, "subagent_cost_usd", None))
        sub_prompt = int(getattr(result, "subagent_prompt_tokens", 0) or 0)
        sub_comp = int(getattr(result, "subagent_completion_tokens", 0) or 0)
        sub_cost_str = f", ${sub_cost:.4f}" if sub_cost is not None else ""
        print(f"Subagents: {sub_steps} steps ({sub_prompt:,} in, {sub_comp:,} out{sub_cost_str})")
    if getattr(result, "escalated", False):
        print(
            f"Escalated: {result.escalation_reason} ({result.escalated_from} -> {result.escalated_to})"
        )
    print(f"Workspace: {result.workspace_path}")
    print(f"Trace: {Path(result.trace_path).parent / 'trace.md'}")
    if result.patch_path:
        print(f"Patch: {result.patch_path}")
    print("=" * 60)


@dataclass(frozen=True)
class CliContext:
    """Everything the CLI resolved once and hands to each run mode."""

    model: Model
    global_dir: Path
    runs_dir: Path
    target_dir: Path | None = None
    cache_ttl: str = "5m"
    reasoning_effort: str | None = None
    use_docker: bool = False
    docker_image: str = "python:3.11"
    docker_network: str | None = None
    allow_network_tools: bool | None = None
    include_tool_docs: bool | None = None
    include_inspection_tools: bool | None = None
    bash_timeout: float | None = None
    trust_project_tools: bool = False
    enable_code_mode: bool | None = None
    plugin_args: dict[str, Any] = field(default_factory=dict)
    verbose: bool = True
    args: argparse.Namespace | None = None
    config: dict[str, Any] = field(default_factory=dict)
    model_spec: dict[str, Any] | None = None
    permission_mode: str | None = None
    docker_memory: str | None = None
    docker_cpus: float | None = None
    docker_pids_limit: int | None = None
    preset: AgentPreset | None = None
    stream: bool | None = None
    finish_verification_gate: bool | None = None
    finish_gate_require_unfiltered: bool | None = None
    max_cost_usd: float | None = None
    max_completion_tokens: int | None = None
    escalate_model: str | dict[str, Any] | None = None
    escalate_reasoning_effort: str | None = None
    escalate_on: tuple[str, ...] | None = None
    escalate_clean_workspace: bool | None = None
    escalate_max_handoff_diff_chars: int | None = None
    escalate_max_handoff_output_chars: int | None = None
    model_providers: tuple[ModelProvider, ...] = ()
    auth_flows: tuple[AuthFlowProvider, ...] = ()
    plugin_provider_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def enable_mcp(self) -> bool | None:
        return self.plugin_args.get("enable_mcp")

    @property
    def mcp_mode(self) -> str | None:
        return self.plugin_args.get("mcp_mode")

    def _isolated_model(self) -> Model:
        """Builds a fresh isolated model instance for concurrent benchmark workers when possible."""
        if self.model_spec is None:
            return self.model
        registry = load_provider_registry(
            global_dir=self.global_dir,
            project_dir=self.target_dir,
            inline_providers=self.config.get("providers"),
            plugin_providers=self.plugin_provider_profiles,
        )
        try:
            return build_model_from_spec(
                self.model_spec,
                config=self.config,
                registry=registry,
                cache_ttl=self.cache_ttl,
                reasoning_effort=self.reasoning_effort,
                global_dir=self.global_dir,
                model_providers=self.model_providers,
            )
        except Exception:
            return self.model

    def harness(
        self,
        evaluator: Evaluator | None = None,
        sandbox: bool = True,
        *,
        include_workspace: bool = True,
        isolate_model: bool = False,
        verbose_override: bool | None = None,
    ) -> Harness:
        """Builds a harness for this context, resetting or isolating the model between tasks."""
        if isolate_model:
            active_model = self._isolated_model()
        else:
            active_model = self.model
            if isinstance(active_model, ResettableModel):
                active_model.reset()
        harness = Harness(
            model=active_model,
            workspace_dir=self.target_dir if include_workspace else None,
            global_dir=self.global_dir,
            runs_dir=self.runs_dir,
            sandbox=sandbox,
            docker=self.use_docker,
            docker_image=self.docker_image,
            docker_network=self.docker_network,
            allow_network_tools=self.allow_network_tools,
            include_tool_docs=self.include_tool_docs,
            include_inspection_tools=self.include_inspection_tools,
            bash_timeout=self.bash_timeout,
            evaluator=evaluator,
            cache_ttl=self.cache_ttl,
            reasoning_effort=self.reasoning_effort,
            trust_project_tools=self.trust_project_tools,
            enable_code_mode=self.enable_code_mode,
            plugin_options=self.plugin_args,
            model_providers=self.model_providers,
            auth_flows=self.auth_flows,
            plugin_provider_profiles=self.plugin_provider_profiles,
            verbose=self.verbose if verbose_override is None else verbose_override,
            permission_mode=self.permission_mode,
            docker_memory=self.docker_memory,
            docker_cpus=self.docker_cpus,
            docker_pids_limit=self.docker_pids_limit,
            preset=self.preset,
            stream=self.stream,
            finish_verification_gate=self.finish_verification_gate,
            finish_gate_require_unfiltered=self.finish_gate_require_unfiltered,
            max_cost_usd=self.max_cost_usd,
            max_completion_tokens=self.max_completion_tokens,
            escalate_model=(
                self.escalate_model
                if self.escalate_model is not None
                else ("" if self.config.get("escalate_model") is not None else None)
            ),
            escalate_reasoning_effort=(
                self.escalate_reasoning_effort
                if self.escalate_reasoning_effort is not None
                else ("off" if self.config.get("escalate_reasoning_effort") is not None else None)
            ),
            escalate_on=self.escalate_on,
            escalate_clean_workspace=self.escalate_clean_workspace,
            escalate_max_handoff_diff_chars=self.escalate_max_handoff_diff_chars,
            escalate_max_handoff_output_chars=self.escalate_max_handoff_output_chars,
        )
        if self.model_spec is not None:
            harness.apply_model_context_tokens(self.model_spec)
        return harness


def task_requires_finish_tool(context: CliContext) -> bool:
    """Requires explicit finish-tool termination in autonomous runs for real models."""
    return not isinstance(context.model, MockModel)


def interactive_guards_incomplete_turns(context: CliContext) -> bool:
    """Enables narrow incomplete-turn recovery in interactive ACP/TUI runs for real models."""
    return not isinstance(context.model, MockModel)
