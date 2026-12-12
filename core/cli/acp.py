"""CLI entrypoint for the Agent Client Protocol (ACP) JSON-RPC 2.0 stdio server."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from core.cli.context import (
    CliContext,
    interactive_guards_incomplete_turns,
    load_cli_model_plugins,
)
from core.config import ConfigLayers
from core.harness import Harness
from core.model import HttpChatModel, Model, ResettableModel
from core.providers import build_model_from_spec, load_provider_registry


def serve_acp(
    args: argparse.Namespace,
    *,
    context_resolver: Callable[[argparse.Namespace], CliContext],
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Starts the ACP stdio JSON-RPC 2.0 server, routing all diagnostics to stderr."""
    from core.acp import DEFAULT_ACP_MAX_STEPS_PER_TURN, AcpServer

    rpc_in = stdin if stdin is not None else sys.stdin
    rpc_out = stdout if stdout is not None else sys.stdout
    err_out = stderr if stderr is not None else sys.stderr

    prev_stdout = sys.stdout
    sys.stdout = err_out
    try:
        context = context_resolver(args)
        sandbox = bool(args.sandbox or context.config.get("sandbox", False))
        configured_max_steps = getattr(args, "max_steps", None) or context.config.get("max_steps")
        max_steps_per_turn = (
            int(configured_max_steps) if configured_max_steps else DEFAULT_ACP_MAX_STEPS_PER_TURN
        )

        def _harness_factory(cwd: Path, mcp_servers: dict[str, dict[str, Any]]) -> Harness:
            session_model: Model = context.model
            if (
                isinstance(context.model, HttpChatModel) or bool(context.model_providers)
            ) and context.model_spec is not None:
                layers = ConfigLayers.load(
                    context.global_dir,
                    cwd,
                    preset_config=context.preset.config if context.preset else None,
                    preset_scope=context.preset.scope if context.preset else "global",
                    inherit_global=context.preset.inherit_global if context.preset else True,
                    inherit_project=context.preset.inherit_project if context.preset else True,
                )
                cfg = layers.merged
                if cwd != context.target_dir:
                    sess_contrib = load_cli_model_plugins(
                        layers,
                        global_dir=context.global_dir,
                        target_dir=cwd,
                        preset=context.preset,
                        trust_project_tools=context.trust_project_tools,
                        plugin_options=context.plugin_args,
                    )
                    sess_profiles = {k: dict(v) for k, v in sess_contrib.provider_profiles.items()}
                    sess_model_providers = tuple(sess_contrib.model_providers)
                    sess_auth_flows = tuple(sess_contrib.auth_flows)
                else:
                    sess_profiles = context.plugin_provider_profiles
                    sess_model_providers = context.model_providers
                    sess_auth_flows = context.auth_flows
                registry = load_provider_registry(
                    global_dir=context.global_dir,
                    project_dir=cwd,
                    inline_providers=cfg.get("providers"),
                    plugin_providers=sess_profiles,
                )
                try:
                    session_model = build_model_from_spec(
                        context.model_spec,
                        config=cfg,
                        registry=registry,
                        cache_ttl=context.cache_ttl,
                        reasoning_effort=context.reasoning_effort,
                        global_dir=context.global_dir,
                        model_providers=sess_model_providers,
                    )
                except Exception:
                    session_model = context.model
            elif isinstance(context.model, ResettableModel):
                context.model.reset()
                sess_profiles = context.plugin_provider_profiles
                sess_model_providers = context.model_providers
                sess_auth_flows = context.auth_flows
            else:
                sess_profiles = context.plugin_provider_profiles
                sess_model_providers = context.model_providers
                sess_auth_flows = context.auth_flows

            harness = Harness(
                model=session_model,
                workspace_dir=cwd,
                global_dir=context.global_dir,
                runs_dir=context.runs_dir,
                sandbox=sandbox,
                docker=context.use_docker,
                docker_image=context.docker_image,
                docker_network=context.docker_network,
                allow_network_tools=context.allow_network_tools,
                include_tool_docs=context.include_tool_docs,
                include_inspection_tools=context.include_inspection_tools,
                bash_timeout=context.bash_timeout,
                cache_ttl=context.cache_ttl,
                reasoning_effort=context.reasoning_effort,
                trust_project_tools=context.trust_project_tools,
                enable_code_mode=context.enable_code_mode,
                plugin_options=context.plugin_args,
                model_providers=sess_model_providers,
                auth_flows=sess_auth_flows,
                plugin_provider_profiles=sess_profiles,
                mcp_servers=mcp_servers or None,
                permission_mode=context.permission_mode,
                docker_memory=context.docker_memory,
                docker_cpus=context.docker_cpus,
                docker_pids_limit=context.docker_pids_limit,
                preset=context.preset,
                stream=context.stream,
                require_finish_tool=False,
                guard_incomplete_turns=interactive_guards_incomplete_turns(context),
                finish_verification_gate=context.finish_verification_gate,
                finish_gate_require_unfiltered=context.finish_gate_require_unfiltered,
                max_cost_usd=context.max_cost_usd,
                escalate_model=context.escalate_model,
                escalate_reasoning_effort=context.escalate_reasoning_effort,
                escalate_on=context.escalate_on,
                escalate_clean_workspace=context.escalate_clean_workspace,
                escalate_max_handoff_diff_chars=context.escalate_max_handoff_diff_chars,
                escalate_max_handoff_output_chars=context.escalate_max_handoff_output_chars,
                verbose=False,
            )
            if context.model_spec is not None:
                harness.apply_model_context_tokens(
                    context.model_spec,
                    cfg=harness.merged_config,
                    registry=harness.provider_registry,
                )
            return harness

        server = AcpServer(
            stdin=rpc_in,
            stdout=rpc_out,
            stderr=err_out,
            harness_factory=_harness_factory,
            default_cwd=context.target_dir,
            runs_dir=context.runs_dir,
            max_steps_per_turn=max_steps_per_turn,
        )
        server.serve_forever()
    finally:
        sys.stdout = prev_stdout


def run_acp_cli(
    argv: Sequence[str],
    *,
    parser_factory: Callable[[list[str] | None], argparse.ArgumentParser] | None = None,
    context_resolver: Callable[[argparse.Namespace], CliContext] | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parses ACP arguments and runs the stdio JSON-RPC 2.0 server, returning exit code."""
    effective_argv = list(argv)
    if parser_factory is None or context_resolver is None:
        import main as cli_main

        if parser_factory is None:
            parser_factory = cli_main._build_arg_parser
        if context_resolver is None:
            context_resolver = cli_main._resolve_cli_context

    if any(flag in effective_argv for flag in ("-h", "--help")):
        parser = parser_factory(effective_argv)
        parser.parse_args(effective_argv)
        return 0

    rpc_in = stdin if stdin is not None else sys.stdin
    rpc_out = stdout if stdout is not None else sys.stdout
    err_out = stderr if stderr is not None else sys.stderr

    prev_stdout = sys.stdout
    sys.stdout = err_out
    try:
        parser = parser_factory(effective_argv)
        args = parser.parse_args(effective_argv)
        serve_acp(
            args,
            context_resolver=context_resolver,
            stdin=rpc_in,
            stdout=rpc_out,
            stderr=err_out,
        )
    finally:
        sys.stdout = prev_stdout
    return 0
