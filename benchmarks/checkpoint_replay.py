"""Suite-level checkpoint loading, evaluator resolution, and experiment-tracked replay."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.experiments import ExperimentTracker
from benchmarks.harbor import DEEPSWE_MINI_TASKS, load_harbor_task
from benchmarks.runner import (
    DEFAULT_BENCHMARK_JOBS,
    BenchmarkReport,
    TaskReport,
    TrialSpec,
    matches_task_filter,
    run_benchmark_suite,
    split_task_filters,
)
from core.checkpoint_replay import (
    DEFAULT_MID_RUN_WORKSPACE,
    DEFAULT_REPLAY_AGENT,
    RunCheckpoint,
    load_run_checkpoint,
)
from core.evaluator import CommandTestEvaluator, Evaluator
from core.harness import Harness
from core.types import EvalResult, RunResult, Task

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_IGNORED_SUITE_SUBDIRS: frozenset[str] = frozenset({"reviews", "branches", "logs", ".logs"})
BENCHMARK_LEAK_MARKERS: tuple[str, ...] = (
    "test.patch",
    "grader",
    "deep-swe",
    "verifier",
    "reward.json",
    "f2p_node",
)


@dataclass(frozen=True)
class SuiteCheckpoint:
    """Loaded checkpoint target representing either a single run or a benchmark suite."""

    source_dir: Path
    is_suite: bool
    suite_name: str | None
    report_path: Path | None
    config: dict[str, Any]
    checkpoints: tuple[RunCheckpoint, ...]


def _discover_latest_report(suite_dir: Path) -> Path | None:
    candidates = sorted(
        (p for p in suite_dir.glob("*_report.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _resolve_task_run_dir(suite_dir: Path, raw_trace_path: Any) -> Path | None:
    if not raw_trace_path:
        return None
    candidate = Path(str(raw_trace_path)).parent
    if candidate.is_dir():
        return candidate
    relocated = suite_dir / candidate.name
    if relocated.is_dir():
        return relocated
    return None


def _infer_suite_name(checkpoints: Sequence[RunCheckpoint]) -> str:
    if not checkpoints:
        return "Checkpoint-Replay"
    tids = [cp.task_id for cp in checkpoints]
    if all(tid.startswith("mini_swe_") for tid in tids):
        return "Mini-SWE"
    if all(tid.startswith("compaction_stress_") for tid in tids):
        return "Compaction-Stress"
    if all(tid.startswith("mcp_") for tid in tids):
        return "MCP-Mode"
    if any(tid in DEEPSWE_MINI_TASKS for tid in tids):
        return "DeepSWE-mini"
    return "Checkpoint-Replay"


def load_suite_checkpoints(
    source_path: Path | str,
    *,
    task_filter: str | None = None,
    only_failed: bool = False,
    from_step: int | None = None,
    mid_run_workspace: str = DEFAULT_MID_RUN_WORKSPACE,
) -> SuiteCheckpoint:
    """Loads checkpoints from either a single run directory or a suite run directory."""
    root = Path(source_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Checkpoint path is not a directory: {root}")

    includes, excludes = split_task_filters(task_filter)

    # Single run directory
    if (root / "trace.json").is_file() or (root / "trajectory.jsonl").is_file():
        cp = load_run_checkpoint(
            root,
            from_step=from_step,
            mid_run_workspace=mid_run_workspace,
        )
        matched = matches_task_filter((cp.task_id,), includes, excludes)
        if not matched or (only_failed and cp.source_passed is True):
            return SuiteCheckpoint(
                source_dir=root,
                is_suite=False,
                suite_name=_infer_suite_name([cp]),
                report_path=None,
                config={},
                checkpoints=(),
            )
        return SuiteCheckpoint(
            source_dir=root,
            is_suite=False,
            suite_name=_infer_suite_name([cp]),
            report_path=None,
            config={},
            checkpoints=(cp,),
        )

    # Suite directory with *_report.json
    report_path = _discover_latest_report(root)
    if report_path is not None:
        try:
            report_data = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unreadable suite report {report_path}: {exc}") from exc
        if not isinstance(report_data, dict):
            raise ValueError(f"Invalid suite report {report_path}: expected JSON object.")
        suite_name = str(report_data.get("suite_name") or "").strip() or None
        cfg = dict(report_data.get("config") or {})
        raw_tasks = report_data.get("tasks") or []
        if not isinstance(raw_tasks, list):
            raise ValueError(f"Invalid suite report {report_path}: 'tasks' must be a list.")

        loaded: list[RunCheckpoint] = []
        for entry in raw_tasks:
            if not isinstance(entry, Mapping):
                continue
            tid = str(entry.get("task_id") or "").strip()
            if not tid:
                continue
            if not matches_task_filter((tid,), includes, excludes):
                continue
            if only_failed and bool(entry.get("passed", False)):
                continue
            run_dir = _resolve_task_run_dir(root, entry.get("trace_path"))
            if run_dir is None:
                raise ValueError(
                    f"Run directory for task '{tid}' not found "
                    f"(trace_path={entry.get('trace_path')!r})."
                )
            source_meta = {
                "task_id": tid,
                "source_passed": bool(entry["passed"]) if "passed" in entry else None,
                "source_score": entry.get("score"),
                "source_finish_reason": entry.get("finish_reason"),
                "source_attempt": int(entry.get("attempt", 1) or 1),
                "source_suite": suite_name,
                "source_model": cfg.get("model"),
                "source_provider": cfg.get("provider"),
                "source_preset": cfg.get("preset"),
            }
            loaded.append(
                load_run_checkpoint(
                    run_dir,
                    from_step=from_step,
                    mid_run_workspace=mid_run_workspace,
                    source_metadata=source_meta,
                )
            )
        return SuiteCheckpoint(
            source_dir=root,
            is_suite=True,
            suite_name=suite_name or _infer_suite_name(loaded),
            report_path=report_path,
            config=cfg,
            checkpoints=tuple(loaded),
        )

    # Directory of child run folders without *_report.json
    child_dirs = sorted(
        (
            d
            for d in root.iterdir()
            if d.is_dir()
            and d.name not in _IGNORED_SUITE_SUBDIRS
            and ((d / "trace.json").is_file() or (d / "trajectory.jsonl").is_file())
        ),
        key=lambda p: p.name,
    )
    if not child_dirs:
        raise ValueError(f"No checkpoint run or suite report found in: {root}")

    loaded = []
    for child in child_dirs:
        cp = load_run_checkpoint(
            child,
            from_step=from_step,
            mid_run_workspace=mid_run_workspace,
        )
        if not matches_task_filter((cp.task_id,), includes, excludes):
            continue
        if only_failed and cp.source_passed is True:
            continue
        loaded.append(cp)

    return SuiteCheckpoint(
        source_dir=root,
        is_suite=True,
        suite_name=_infer_suite_name(loaded),
        report_path=None,
        config={},
        checkpoints=tuple(loaded),
    )


def _in_repo_task_lookup() -> dict[str, tuple[Task, Evaluator]]:
    from benchmarks.cli import create_calculator_demo, create_greeting_demo
    from benchmarks.compaction import get_compaction_stress_suite
    from benchmarks.mini_swe import get_mini_swe_suite

    lookup: dict[str, tuple[Task, Evaluator]] = {}
    for task, evaluator in [
        *get_mini_swe_suite(),
        *get_compaction_stress_suite(),
        create_calculator_demo(),
        create_greeting_demo(),
    ]:
        lookup[task.id] = (task, evaluator)
    return lookup


def _default_harbor_suite_dir(target_dir: Path | None) -> Path | None:
    candidates: list[Path] = []
    if target_dir is not None:
        candidates.append(target_dir / "datasets" / "deep-swe" / "tasks")
    candidates.append(Path("datasets/deep-swe/tasks").resolve())
    candidates.append(Path(__file__).resolve().parent.parent / "datasets" / "deep-swe" / "tasks")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def resolve_checkpoint_task_context(
    checkpoint: RunCheckpoint,
    *,
    harbor_task: Path | str | None = None,
    harbor_suite: Path | str | None = None,
    target_dir: Path | None = None,
    eval_cmd: str | None = None,
    allow_eval: bool = True,
    max_steps: int | None = None,
    timeout_seconds: float | None = None,
    docker_image: str | None = None,
    docker_network: str | None = None,
    require_finish_tool: bool = False,
    bash_timeout: float | None = None,
    max_cost_usd: float | None = None,
    preset_cap: int | None = None,
    in_repo_lookup: Mapping[str, tuple[Task, Evaluator]] | None = None,
) -> tuple[Task, Evaluator | None]:
    """Resolves the ``(Task, Evaluator)`` pair used to run and grade ``checkpoint``."""
    task: Task | None = None
    evaluator: Evaluator | None = None

    if harbor_task is not None:
        h_task, h_eval = load_harbor_task(Path(harbor_task))
        if checkpoint.task_id != h_task.id:
            raise ValueError(
                f"Harbor task id mismatch: checkpoint is '{checkpoint.task_id}', "
                f"Harbor task is '{h_task.id}'."
            )
        task = h_task
        evaluator = h_eval
    else:
        suite_dir: Path | None = None
        if harbor_suite is not None:
            suite_dir = Path(harbor_suite).resolve()
            if not suite_dir.is_dir():
                raise ValueError(f"Harbor suite directory not found: {suite_dir}")
        elif checkpoint.task_id in DEEPSWE_MINI_TASKS or checkpoint.source_suite == "DeepSWE-mini":
            suite_dir = _default_harbor_suite_dir(target_dir)

        if suite_dir is not None:
            cand_task_dir = suite_dir / checkpoint.task_id
            if (cand_task_dir / "task.toml").is_file():
                task, evaluator = load_harbor_task(cand_task_dir)

    if task is None:
        lookup = in_repo_lookup if in_repo_lookup is not None else _in_repo_task_lookup()
        if checkpoint.task_id in lookup:
            base_task, base_eval = lookup[checkpoint.task_id]
            task = replace(base_task, initial_files=dict(base_task.initial_files))
            evaluator = base_eval

    if task is None:
        task = Task(
            id=checkpoint.task_id,
            instruction=checkpoint.instruction,
        )

    if eval_cmd is not None and eval_cmd.strip():
        evaluator = CommandTestEvaluator(command=eval_cmd.strip())

    if not allow_eval:
        evaluator = None

    if max_steps is not None:
        task.max_steps = max_steps
    if timeout_seconds is not None:
        task.timeout_seconds = timeout_seconds
    elif task.init_workdir and max_steps is not None and max_steps > 30:
        task.timeout_seconds = max_steps * 30.0
    if require_finish_tool:
        task.require_finish_tool = True
    if docker_image is not None:
        task.docker_image = docker_image
    if docker_network is not None:
        task.docker_network = docker_network
    elif task.docker_image and not task.docker_network:
        task.docker_network = "none"
    if task.docker_image or task.initial_files:
        task.allow_network_tools = False
    if bash_timeout is not None:
        task.bash_timeout = bash_timeout
    if max_cost_usd is not None:
        task.max_cost_usd = max_cost_usd
    if preset_cap is not None and task.max_context_tokens is not None:
        task.max_context_tokens = preset_cap

    return task, evaluator


class _CheckpointEvaluatorProxy:
    """Binds a slot-specific ``RunCheckpoint`` to an optional ``Evaluator``."""

    def __init__(self, inner: Evaluator | None, checkpoint: RunCheckpoint) -> None:
        self.inner = inner
        self.checkpoint = checkpoint

    def evaluate(self, env: Any, steps: list[Any]) -> EvalResult:
        if self.inner is None:
            raise AssertionError("Cannot call evaluate() when no evaluator is configured.")
        return self.inner.evaluate(env, steps)


def _slugify_variant(name: str, index: int) -> str:
    slug = _SLUG_RE.sub("-", name.strip()).strip("-.")
    return f"{index:02d}-{slug or 'variant'}"


def _read_trace_checkpoint_meta(trace_path: str) -> dict[str, Any]:
    if not trace_path:
        return {}
    tp = Path(trace_path)
    if not tp.is_file():
        return {}
    try:
        data = json.loads(tp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    cp = data.get("checkpoint") if isinstance(data, dict) else None
    return dict(cp) if isinstance(cp, dict) else {}


def run_checkpoint_suite(
    *,
    suite: SuiteCheckpoint,
    harness_factory: Callable[[Evaluator | None], Harness],
    out_dir: Path | str,
    agent: str = DEFAULT_REPLAY_AGENT,
    followup_instruction: str | None = None,
    base_workspace: Path | str | None = None,
    harbor_task: Path | str | None = None,
    harbor_suite: Path | str | None = None,
    target_dir: Path | None = None,
    eval_cmd: str | None = None,
    allow_eval: bool = True,
    max_steps: int | None = None,
    timeout_seconds: float | None = None,
    docker_image: str | None = None,
    docker_network: str | None = None,
    require_finish_tool: bool = False,
    bash_timeout: float | None = None,
    max_cost_usd: float | None = None,
    preset_cap: int | None = None,
    config: dict[str, Any] | None = None,
    tracker: ExperimentTracker | None = None,
    jobs: int = DEFAULT_BENCHMARK_JOBS,
    resume: bool = False,
    verbose: bool = True,
    leak_guard: bool | None = None,
    override_subagent_model: bool = False,
    subagent_effort_override: str | None = None,
    ignore_paths: Sequence[Path] = (),
) -> BenchmarkReport:
    """Runs all checkpoints in ``suite`` via ``run_benchmark_suite`` with lineage tracking."""
    if not suite.checkpoints:
        raise ValueError("No matching checkpoints to replay.")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    in_repo_lookup = _in_repo_task_lookup()

    checkpoints_by_slot: list[RunCheckpoint] = []
    tasks_with_eval: list[tuple[Task, Evaluator]] = []
    any_real_evaluator = False

    for cp in suite.checkpoints:
        task, evaluator = resolve_checkpoint_task_context(
            cp,
            harbor_task=harbor_task,
            harbor_suite=harbor_suite,
            target_dir=target_dir,
            eval_cmd=eval_cmd,
            allow_eval=allow_eval,
            max_steps=max_steps,
            timeout_seconds=timeout_seconds,
            docker_image=docker_image,
            docker_network=docker_network,
            require_finish_tool=require_finish_tool,
            bash_timeout=bash_timeout,
            max_cost_usd=max_cost_usd,
            preset_cap=preset_cap,
            in_repo_lookup=in_repo_lookup,
        )
        if evaluator is not None:
            any_real_evaluator = True
        checkpoints_by_slot.append(cp)
        tasks_with_eval.append((task, _CheckpointEvaluatorProxy(evaluator, cp)))

    def _trial_executor(
        factory: Callable[[Any], Harness],
        isolated_task: Task,
        trial_eval: Evaluator,
    ) -> RunResult:
        if isinstance(trial_eval, _CheckpointEvaluatorProxy):
            real_eval = trial_eval.inner
            cp = trial_eval.checkpoint
        else:
            real_eval = trial_eval
            cp = checkpoints_by_slot[0]
        harness = factory(real_eval)
        return harness.run_from_checkpoint(
            cp,
            task=isolated_task,
            agent=agent,
            followup_instruction=followup_instruction,
            base_workspace=base_workspace,
            ignore_paths=[out_path, *ignore_paths],
            leak_guard=leak_guard,
            extra_leak_markers=BENCHMARK_LEAK_MARKERS,
            override_subagent_model=override_subagent_model,
            subagent_effort_override=subagent_effort_override,
        )

    def _enrich_task_report(spec: TrialSpec, report_item: TaskReport) -> TaskReport:
        cp = checkpoints_by_slot[spec.slot] if spec.slot < len(checkpoints_by_slot) else None
        if cp is None:
            return report_item
        cp_meta = _read_trace_checkpoint_meta(report_item.trace_path)
        step_label = str(cp.from_step) if cp.from_step is not None else "end"
        return replace(
            report_item,
            attempt=cp.source_attempt if spec.attempt == 1 else spec.attempt,
            checkpoint_source=str(cp.run_dir),
            checkpoint_step=step_label,
            replay_agent=agent,
            checkpoint_source_passed=cp.source_passed,
            checkpoint_workspace_source=str(
                cp_meta.get("workspace_source") or cp.workspace_reconstruction_mode
            ),
        )

    first_cp = checkpoints_by_slot[0]
    step_label = str(first_cp.from_step) if first_cp.from_step is not None else "end"
    effective_cfg = dict(config or {})
    effective_cfg.setdefault("checkpoint_source", str(suite.source_dir))
    effective_cfg.setdefault("checkpoint_step", step_label)
    effective_cfg.setdefault("replay_agent", agent)
    if any(t.docker_image for t, _ in tasks_with_eval):
        effective_cfg["docker"] = True

    effective_suite_name = suite.suite_name or "Checkpoint-Replay"
    effective_tracker = tracker if (suite.is_suite or any_real_evaluator) else None

    return run_benchmark_suite(
        harness_factory=harness_factory,  # type: ignore[arg-type]
        tasks=tasks_with_eval,
        suite_name=effective_suite_name,
        output_dir=out_path,
        verbose=verbose,
        resume=resume,
        config=effective_cfg,
        tracker=effective_tracker,
        jobs=jobs,
        repeat=1,
        trial_executor=_trial_executor,
        task_report_enricher=_enrich_task_report,
    )
