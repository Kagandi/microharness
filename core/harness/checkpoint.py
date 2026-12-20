"""Checkpoint replay execution helpers wired onto :class:`Harness`."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.checkpoint_replay import (
    DEFAULT_REPLAY_AGENT,
    RunCheckpoint,
    build_checkpoint_tracer_metadata,
    build_subagent_replay_task,
    copy_workspace,
    make_leak_guard_handler,
    materialize_checkpoint_workspace,
    parse_subagent_finish_reason,
    resolve_checkpoint_task,
    restore_parent_checkpoint_memory,
)
from core.environment import Environment, GuardedEnvironment
from core.finalization import (
    bind_subagent_budget,
    finalize_run_result,
    make_run_cost_getter,
)
from core.model import DeadlineAwareModel
from core.skills import render_skills_index
from core.subagents import SubagentTool
from core.tools import ToolRegistry
from core.types import RunResult, Task
from core.usage import extract_reported_cost

if TYPE_CHECKING:
    from core.harness.orchestrator import Harness


def resolve_checkpoint_subagent_tool(
    harness: Harness,
    *,
    env: Environment,
    tool_registry: ToolRegistry,
    use_sandbox: bool,
    clear_frontmatter_model: bool = False,
) -> SubagentTool:
    """Returns a :class:`SubagentTool` ready for checkpoint subagent branching."""
    existing = tool_registry.get("subagent")
    if isinstance(existing, SubagentTool):
        if clear_frontmatter_model:
            existing.subagents = {k: replace(v, model=None) for k, v in existing.subagents.items()}
        return existing
    config_ws = harness._config_workspace(env.workspace_dir)
    agents_instructions = harness._load_agents_instructions(config_ws)
    skills_index = render_skills_index(
        harness._discover_skills(config_ws, path_base=env.workspace_dir)
    )
    factory = harness._tool_bootstrapper.make_subagent_tool_factory(
        env,
        tool_registry,
        sandboxed=use_sandbox,
        agents_instructions=agents_instructions,
        skills_index=skills_index,
    )
    subagents = harness._discover_subagents(config_ws)
    if clear_frontmatter_model:
        subagents = {k: replace(v, model=None) for k, v in subagents.items()}
    return factory(subagents)


def _resolve_base_workspace(
    harness: Harness,
    checkpoint: RunCheckpoint,
    effective_task: Task,
    *,
    active_docker: bool,
    base_workspace: Path | str | None,
) -> Path | None:
    """Validates and resolves the base workspace directory required by ``checkpoint``."""
    needs_base = checkpoint.needs_base_workspace(docker_mode=active_docker) and not bool(
        effective_task.initial_files
    )
    if not needs_base:
        return None
    candidate = (
        Path(base_workspace).resolve()
        if base_workspace is not None
        else harness.explicit_workspace_dir
    )
    if candidate is None or not candidate.is_dir():
        raise ValueError(
            f"Checkpoint '{checkpoint.task_id}' ({checkpoint.workspace_reconstruction_mode}) "
            "requires a valid base workspace directory (--dir)."
        )
    return candidate


def run_from_checkpoint(
    harness: Harness,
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
    start_rl_wait = harness._rate_limit_wait()
    start_cost = extract_reported_cost(harness.get_cache_stats())

    effective_task = resolve_checkpoint_task(
        checkpoint, task, default_require_finish_tool=harness.require_finish_tool
    )
    params = harness._resolve_task_run_params(effective_task)
    agent_name = (agent or DEFAULT_REPLAY_AGENT).strip() or DEFAULT_REPLAY_AGENT
    is_parent = agent_name.lower() == "parent"
    effective_leak_guard = (
        bool(leak_guard)
        if leak_guard is not None
        else (agent_name.lower() in ("review-fix", "reviewer"))
    )

    resolved_base_ws = _resolve_base_workspace(
        harness,
        checkpoint,
        effective_task,
        active_docker=params["active_docker"],
        base_workspace=base_workspace,
    )

    ws_source_holder: list[str] = []

    def _prepare_base(ws_copy: Path) -> None:
        if resolved_base_ws is not None:
            copy_workspace(
                resolved_base_ws,
                ws_copy,
                ignore_paths=[
                    harness.runs_dir,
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

    env, tool_registry, memory, tracer, loop, run_dir = harness._setup_run(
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
        subagent_tool = resolve_checkpoint_subagent_tool(
            harness,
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
        harness.get_cache_stats,
        subagent_tool,
        0,
        start_cost,
    )
    bind_subagent_budget(subagent_tool, cost_getter, effective_max_cost)

    ws_source = (
        ws_source_holder[0] if ws_source_holder else checkpoint.workspace_reconstruction_mode
    )
    tracer.checkpoint_metadata = build_checkpoint_tracer_metadata(
        checkpoint,
        agent_name=agent_name,
        workspace_source=ws_source,
        followup_instruction=followup_instruction,
    )

    prev_guard: tuple[str, Any] | None = None
    try:
        if not is_parent:
            assert isinstance(subagent_tool, SubagentTool)
            spec, agent_err = subagent_tool._resolve_agent(agent_name)  # noqa: SLF001
            if spec is None:
                raise ValueError(agent_err)

        harness._log_task_banner(
            effective_task,
            env,
            active_docker=params["active_docker"],
            active_image=params["active_image"],
            effective_network=params["effective_network"],
            effective_allow_network=params["effective_allow_network"],
        )
        if harness.verbose and checkpoint.mid_run_analysis is not None:
            for warning in checkpoint.mid_run_analysis.warnings:
                print(f"⚠️ {warning}")

        task_deadline = (
            (run_start + effective_task.timeout_seconds) if effective_task.timeout_seconds else None
        )
        if isinstance(harness.model, DeadlineAwareModel):
            harness.model.set_deadline(task_deadline)

        if effective_leak_guard and isinstance(env, GuardedEnvironment):
            prev_guard = (env.mode, env.confirm_handler)
            env.mode = "ask"
            env.confirm_handler = make_leak_guard_handler(
                env.workspace_dir, extra_markers=extra_leak_markers
            )

        total_steps_override: int | None = None
        if is_parent:
            start_step = restore_parent_checkpoint_memory(memory, checkpoint, followup_instruction)
            _, finish_reason, _ = harness._execute_steps(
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
            subagent_task = build_subagent_replay_task(
                effective_task.instruction, followup_instruction
            )
            exit_code, subagent_output = subagent_tool.execute(
                agent=agent_name,
                task=subagent_task,
                effort=subagent_effort_override,
                max_steps=effective_task.max_steps,
            )
            (run_dir / "output.txt").write_text(subagent_output, encoding="utf-8")
            finish_reason = parse_subagent_finish_reason(exit_code, subagent_output)

        if prev_guard is not None and isinstance(env, GuardedEnvironment):
            env.mode, env.confirm_handler = prev_guard
            prev_guard = None

        metrics = harness._collect_run_metrics(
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
            verbose=harness.verbose,
            snapshot_workspace=harness.checkpoint_workspace_snapshot,
            total_steps_override=total_steps_override,
        )
    finally:
        if prev_guard is not None and isinstance(env, GuardedEnvironment):
            env.mode, env.confirm_handler = prev_guard
        harness._cleanup_task_run(subagent_tool=subagent_tool, env=env)
