"""Interactive command-router and full-screen TUI session helpers for :class:`Harness`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.checkpoints import CheckpointManager
from core.commands import Command
from core.discovery import discover_workspace_files
from core.environment import Environment, GuardedEnvironment
from core.interactive import (
    TURN,
    CommandContext,
    CommandRouter,
    NullUI,
    SessionUI,
    TuiUI,
    TurnState,
)
from core.memory import Memory
from core.model import ProviderAwareModel
from core.session import extract_session_title
from core.skills import Skill
from core.subagents import Subagent, SubagentTool
from core.tracer import Tracer, _format_action_summary
from core.tui_session import TuiTurnRunner, replay_messages
from core.types import ContentPart, StepTrace

if TYPE_CHECKING:
    from core.harness.orchestrator import Harness


def make_router(
    harness: Harness,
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
    """Builds a command router bound to ``harness`` and the caller's session state."""
    resolved_ws = workspace_dir or harness.workspace_dir
    resolved_subagents = (
        subagents
        if subagents is not None
        else harness._discover_subagents(harness._config_workspace(resolved_ws))
    )
    resolved_checkpoints = checkpoints if checkpoints is not None else harness.checkpoint_manager
    return CommandRouter(
        CommandContext(
            harness=harness,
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


def dispatch_interactive_input(
    harness: Harness,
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
        ``"exit"`` to terminate session,
        ``"turn"`` if an agent turn should be executed,
        ``"skip"`` if command was handled internally without calling the model.
    """
    turns = TurnState(step_index=step_holder[0] if step_holder else 1)
    router = harness._make_router(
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


def build_tui_state(
    harness: Harness,
    state: Any,
    env: Environment,
    commands: dict[str, Command],
    skills: dict[str, Skill],
    *,
    subagents: dict[str, Subagent] | None = None,
) -> Any:
    """Seeds the TUI state with session metadata and autocomplete catalogues."""
    from core.tui import compact_path, get_git_branch

    state.provider_name = (
        (harness.model.provider if isinstance(harness.model, ProviderAwareModel) else "")
        or getattr(harness.model, "provider", "")
        or ""
    )
    state.model_name = harness.active_model_name()
    state.cache_ttl = harness.cache_ttl.upper() if harness.cache_ttl else ""
    reasoning = harness.get_reasoning_effort()
    state.reasoning = reasoning.upper() if reasoning else ""
    state.permission_mode = harness.permission_mode
    state.cwd = compact_path(str(env.workspace_dir))
    state.git_branch = get_git_branch(env.workspace_dir)
    state.set_custom_commands(commands)
    state.set_skills(skills)
    state.set_subagents(
        subagents
        if subagents is not None
        else harness._discover_subagents(harness._config_workspace(env.workspace_dir))
    )
    state.set_workspace_files(discover_workspace_files(env.workspace_dir, include_images=True))
    state.set_available_models(harness.get_available_models())
    state.set_available_sessions(harness.find_recent_sessions(limit=15))
    state.set_available_providers(harness.get_auth_statuses())
    state.set_available_mcp_servers(harness.get_mcp_statuses())
    return state


def replay_resumed_session(
    harness: Harness,
    state: Any,
    memory: Memory,
    resume: Any,
    tracer: Tracer | None = None,
) -> int:
    """Restores a previous session and replays its transcript into the TUI."""
    if not resume:
        return 1
    messages, meta = harness.load_session(None if resume is True else resume)
    if not messages:
        state.add_system(
            f"⚠️ Could not resume session ({meta.get('error', 'not found')}). Starting fresh."
        )
        return 1

    memory.restore_messages(messages, refresh_system_prompt=memory.system_prompt)
    resumed_steps = int(meta.get("total_steps") or 0)
    step_index = resumed_steps + 1
    if tracer is not None:
        title = extract_session_title(messages, meta)
        model_name = harness.active_model_name() or None
        if hasattr(tracer, "reset_for_resumed_session"):
            tracer.reset_for_resumed_session(
                messages,
                title=title,
                step_count_offset=resumed_steps,
                model=model_name,
            )
        else:
            tracer.update_meta(
                title=title,
                step_count_offset=resumed_steps,
                model=model_name,
            )
    replay_messages(state, messages)
    state.add_system(
        f"🔄 Resumed session '{meta.get('run_id')}' "
        f"({len(messages)} messages loaded, continuing at step {step_index})."
    )
    return step_index


def run_tui_session(
    harness: Harness,
    *,
    initial_instruction: str | None = None,
    task_id: str = "interactive_session",
    resume: bool | str | Path | None = None,
    initial_images: Sequence[ContentPart] | None = None,
) -> None:
    """Full-screen interactive TUI with bottom-anchored chat and scrollable activity."""
    from core.tui import CursesTUI, TUIState

    env, tool_registry, memory, tracer, loop, _run_dir = harness._setup_run(
        task_id=task_id,
        system_prompt=harness._default_system_prompt(),
        initial_instruction="",
        initial_files={},
        require_finish_tool=harness.require_finish_tool,
    )
    previous_confirm_handler = env.confirm_handler if isinstance(env, GuardedEnvironment) else None
    try:
        tracer.verbose = False
        tracer.compact = True

        config_ws = harness._config_workspace(env.workspace_dir)
        commands = harness._discover_commands(config_ws)
        skills = harness._discover_skills(config_ws, path_base=env.workspace_dir)
        subagent_tool = tool_registry.get("subagent")
        subagents = (
            dict(subagent_tool.subagents)
            if isinstance(subagent_tool, SubagentTool)
            else harness._discover_subagents(config_ws)
        )
        tui_title = f"microharness · {harness.preset.name}" if harness.preset else "microharness"
        state = harness._build_tui_state(
            TUIState(title=tui_title), env, commands, skills, subagents=subagents
        )
        turns = TurnState(
            step_index=replay_resumed_session(harness, state, memory, resume, tracer=tracer)
        )

        tui = CursesTUI(state)
        ui = TuiUI(
            state,
            redraw=lambda: tui.request_redraw() if tui.stdscr else None,
            secret_prompter=tui.request_secret,
            confirm_prompter=tui.request_confirm,
            clipboard_writer=tui.copy_text,
            mouse_toggler=tui.toggle_mouse,
        )
        if isinstance(env, GuardedEnvironment) and env.confirm_handler is None:
            env.confirm_handler = ui.confirm_action
        router = harness._make_router(
            memory,
            commands,
            skills,
            ui,
            env.workspace_dir,
            tracer,
            turns,
            allow_bare_words=False,
            subagents=subagents,
            checkpoints=harness.checkpoint_manager,
            pending_images=state.pending_images,
        )
        runner = TuiTurnRunner(
            model=harness.model,
            loop=loop,
            memory=memory,
            tracer=tracer,
            state=state,
            tui=tui,
            cache_stats=harness.get_cache_stats,
            step_index=turns.step_index,
            stream=harness.stream,
            require_finish_tool=harness.require_finish_tool,
            guard_incomplete_turns=harness.guard_incomplete_turns,
            cancel_probe_setter=lambda p: harness.set_cancel_probe(p, env=env, loop=loop),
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
                if harness.checkpoint_manager is not None:
                    harness.checkpoint_manager.create(
                        label=user_text.strip()[:60],
                        memory_len=pre_memory_len,
                        modified_files=pre_modified,
                    )
                    if harness.checkpoint_manager.last_warning:
                        state.add_system(f"⚠️ {harness.checkpoint_manager.last_warning}")
                runner.run_turn()
                turns.step_index = runner.step_index

        state.update_status(memory.stats(), harness.get_cache_stats())
        tui.run(on_user_submit=on_user_submit, initial_instruction=initial_instruction)
    finally:
        if isinstance(env, GuardedEnvironment):
            env.confirm_handler = previous_confirm_handler
        if harness.checkpoint_manager is not None:
            harness.checkpoint_manager.cleanup()
        patch_diff = env.get_git_patch(base_ref=harness._initial_git_head)
        harness._teardown_tool_providers()
        env.teardown()
        _, md_path = tracer.finalize(
            finish_reason="session_ended",
            patch_diff=patch_diff,
            telemetry=harness.get_cache_stats(),
        )
        print(f"\nComplete session trace saved to:\n   {md_path}\n")
