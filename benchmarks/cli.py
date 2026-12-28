"""Benchmark dispatch, demo task builders, and `microharness experiments` CLI."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.cli.context import (
    CliContext,
    normalize_optional_str,
    print_run_summary,
    task_requires_finish_tool,
)
from core.defaults import get_default
from core.evaluator import CommandTestEvaluator, Evaluator, FileContentEvaluator
from core.harness import Harness, get_default_global_dir
from core.model import ContextWindowAwareModel, Model
from core.presets import resolve_preset_context_cap
from core.providers import load_provider_registry, resolve_model_context_tokens
from core.types import Task
from core.usage import extract_reported_cost


def create_calculator_demo() -> tuple[Task, Evaluator]:
    """Demo SWE task: Failing test suite with a bug in calculator.py."""
    task = Task(
        id="fix_calculator_bug",
        instruction=(
            "The calculator suite is failing. Run the unit tests using `python -m unittest test_calculator.py`.\n"
            "Investigate the failure, fix `calculator.py` so all tests pass (including raising ValueError on zero division),\n"
            "and verify that the tests succeed."
        ),
        initial_files={
            "calculator.py": (
                "def add(a: float, b: float) -> float:\n    return a + b\n\n"
                "def divide(a: float, b: float) -> float:\n    # BUG: Multiplying instead of dividing\n    return a * b\n"
            ),
            "test_calculator.py": (
                "import unittest\nfrom calculator import add, divide\n\n"
                "class TestCalculator(unittest.TestCase):\n"
                "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
                "    def test_divide(self):\n        self.assertEqual(divide(10, 2), 5)\n"
                "        with self.assertRaises(ValueError):\n            divide(5, 0)\n\n"
                "if __name__ == '__main__':\n    unittest.main()\n"
            ),
        },
        max_steps=10,
        timeout_seconds=60.0,
    )
    evaluator = CommandTestEvaluator(
        command="python -m unittest test_calculator.py",
        expected_exit_code=0,
    )
    return task, evaluator


def create_greeting_demo() -> tuple[Task, Evaluator]:
    """Lightweight 2-step demo task."""
    task = Task(
        id="write_greeting",
        instruction="Create a file named greeting.txt with the content Hello from Harness using the write_file tool.",
        max_steps=4,
        timeout_seconds=30.0,
    )
    evaluator = FileContentEvaluator(
        file_path="greeting.txt",
        must_contain=["Hello from Harness"],
    )
    return task, evaluator


def create_benchmark_harness_factory(
    model: Model,
    global_dir: Path,
    runs_dir: Path,
    use_docker: bool = False,
    docker_image: str | None = None,
    cache_ttl: str | None = None,
    reasoning_effort: str | None = None,
    trust_project_tools: bool = False,
    verbose: bool = True,
    docker_network: str | None = None,
    allow_network_tools: bool = False,
    bash_timeout: float | None = None,
    include_tool_docs: bool | None = None,
    include_inspection_tools: bool | None = None,
) -> Callable[[Evaluator], Harness]:
    """Creates a harness factory for benchmark suites that resets ResettableModel between tasks."""
    context = CliContext(
        model=model,
        global_dir=global_dir,
        runs_dir=runs_dir,
        cache_ttl=cache_ttl or "5m",
        reasoning_effort=reasoning_effort,
        use_docker=use_docker,
        docker_image=docker_image or "python:3.11",
        docker_network=docker_network,
        allow_network_tools=allow_network_tools,
        include_tool_docs=include_tool_docs,
        include_inspection_tools=include_inspection_tools,
        bash_timeout=bash_timeout,
        trust_project_tools=trust_project_tools,
        verbose=verbose,
    )
    return lambda evaluator: context.harness(evaluator)


def _benchmark_metadata(
    context: CliContext,
    *,
    docker: bool | None = None,
) -> dict[str, Any]:
    """The model/version/limits summary recorded alongside a benchmark's scorecard."""
    from benchmarks.experiments import collect_agent_metadata, collect_subagents_summary

    model = context.model
    registry = load_provider_registry(
        global_dir=context.global_dir,
        project_dir=context.target_dir,
        inline_providers=context.config.get("providers"),
        plugin_providers=context.plugin_provider_profiles,
    )
    max_context_tokens = resolve_model_context_tokens(context.model_spec, context.config, registry)
    if max_context_tokens is None and isinstance(model, ContextWindowAwareModel):
        detected = model.get_context_window()
        max_context_tokens = detected if type(detected) is int and detected > 0 else None
    if max_context_tokens is None:
        max_context_tokens = int(get_default("max_context_tokens"))
    preset_cap = resolve_preset_context_cap(context.preset)
    if preset_cap is not None:
        max_context_tokens = min(max_context_tokens, preset_cap)
    raw_trigger_ratio = context.config.get("trigger_ratio")
    trigger_ratio = (
        float(raw_trigger_ratio)
        if raw_trigger_ratio is not None
        else float(get_default("trigger_ratio"))
    )
    bash_timeout = (
        context.bash_timeout
        if context.bash_timeout is not None
        else float(get_default("bash_timeout"))
    )
    agent_meta = collect_agent_metadata(context.target_dir or Path.cwd())
    task_filter = normalize_optional_str(getattr(context.args, "task", None))
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "harness_version": agent_meta["harness_version"],
        "git_commit": agent_meta["git_commit"],
        "git_dirty": agent_meta["git_dirty"],
        "provider": (
            getattr(context.args, "provider", None)
            or getattr(model, "provider", None)
            or context.config.get("provider")
        ),
        "model": getattr(model, "model", None) or context.config.get("model"),
        "endpoint": getattr(model, "endpoint", None) or context.config.get("endpoint"),
        "cache_ttl": context.cache_ttl,
        "reasoning_effort": context.reasoning_effort,
        "max_steps": getattr(context.args, "max_steps", None)
        or int(context.config.get("max_steps", 30)),
        "max_context_tokens": max_context_tokens,
        "trigger_ratio": trigger_ratio,
        "bash_timeout": bash_timeout,
        "max_cost_usd": context.max_cost_usd,
        "docker": context.use_docker if docker is None else docker,
        "task_filter": task_filter,
        "preset": context.preset.id if context.preset else None,
        "mcp_mode": context.mcp_mode,
        "code_mode": context.enable_code_mode,
        "subagents": collect_subagents_summary(
            global_dir=context.global_dir,
            target_dir=context.target_dir,
            preset=context.preset,
        ),
    }
    return meta


def _resolve_deepswe_dataset(target_dir: Path) -> Path | None:
    """Locates the DeepSWE task directory, preferring one inside the target project."""
    candidate = target_dir / "datasets" / "deep-swe" / "tasks"
    if not candidate.is_dir():
        candidate = Path("datasets/deep-swe/tasks").resolve()
    return candidate if candidate.is_dir() else None


def _resolve_terminal_bench_dataset(target_dir: Path) -> Path | None:
    """Locates the Terminal-Bench 2.0 task directory, preferring one inside the target project."""
    candidates = (
        target_dir / "datasets" / "terminal-bench-2",
        target_dir / "datasets" / "terminal-bench-2" / "tasks",
        target_dir / "datasets" / "terminal-bench-mini",
        Path("datasets/terminal-bench-2").resolve(),
        Path("datasets/terminal-bench-2/tasks").resolve(),
        Path("datasets/terminal-bench-mini").resolve(),
    )
    return next((p for p in candidates if p.is_dir()), None)


def _resolve_positive_benchmark_int(raw: Any, default_key: str, label: str) -> int:
    value = get_default(default_key) if raw is None else raw
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"--{label} must be a positive integer (>= 1), got {value!r}.")
    return int(value)


def _resolve_benchmark_jobs_and_repeat(context: CliContext) -> tuple[int, int]:
    args = context.args
    raw_jobs = getattr(args, "jobs", None) if args is not None else None
    if raw_jobs is None:
        raw_jobs = context.config.get("benchmark_jobs")
    raw_repeat = getattr(args, "repeat", None) if args is not None else None
    if raw_repeat is None:
        raw_repeat = context.config.get("benchmark_repeat")
    return (
        _resolve_positive_benchmark_int(raw_jobs, "benchmark_jobs", "jobs"),
        _resolve_positive_benchmark_int(raw_repeat, "benchmark_repeat", "repeat"),
    )


def _isolate_benchmark_mcp_servers(
    config: dict[str, Any],
    benchmark_servers: dict[str, Any],
) -> dict[str, Any]:
    """Disables unrelated global/project MCP servers so benchmark catalogs stay hermetic."""
    extra_names: set[str] = set()
    sources: list[Any] = [config]
    plugins_block = config.get("plugins")
    if isinstance(plugins_block, dict) and isinstance(plugins_block.get("mcp"), dict):
        sources.append(plugins_block["mcp"])
    for src in sources:
        for key in ("mcp_servers", "mcpServers"):
            raw = src.get(key)
            if isinstance(raw, dict):
                extra_names.update(
                    str(name).strip() for name in raw if isinstance(name, str) and name.strip()
                )
    isolated = {name: {"enabled": False} for name in extra_names if name not in benchmark_servers}
    isolated.update(benchmark_servers)
    return isolated


def _make_benchmark_harness_factory(
    context: CliContext,
    *,
    jobs: int,
) -> Callable[[Evaluator], Harness]:
    def _factory(evaluator: Evaluator) -> Harness:
        effective_ctx = context
        extra_mcp_servers = getattr(evaluator, "mcp_servers", None)
        if isinstance(extra_mcp_servers, dict) and extra_mcp_servers:
            isolated_servers = _isolate_benchmark_mcp_servers(context.config, extra_mcp_servers)
            effective_ctx = replace(
                context,
                plugin_args={
                    **context.plugin_args,
                    "enable_mcp": True,
                    "mcp_servers": isolated_servers,
                },
                trust_project_tools=True,
            )
        if jobs > 1:
            return effective_ctx.harness(
                evaluator,
                include_workspace=False,
                isolate_model=True,
                verbose_override=False,
            )
        return effective_ctx.harness(evaluator, include_workspace=False)

    if jobs > 1 and context.model_spec is None:
        print(
            "⚠️ Warning: Model isolation requires model_spec; sharing context.model across concurrent workers.",
            file=sys.stderr,
        )
    return _factory


def _run_python_benchmark_suite(
    context: CliContext,
    *,
    suite_getter: Callable[[str | None], list[tuple[Any, Any]]],
    suite_name: str,
) -> None:
    """Runs an in-repo Python benchmark suite (Mini-SWE, Compaction-Stress)."""
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.runner import run_benchmark_suite

    assert context.args is not None
    args = context.args
    jobs, repeat = _resolve_benchmark_jobs_and_repeat(context)
    suite = suite_getter(args.task)
    if not suite:
        print(f"❌ No benchmark tasks found matching filter: '{args.task}'")
        return

    require_finish = task_requires_finish_tool(context)
    explicit_docker_net = normalize_optional_str(getattr(args, "docker_network", None))
    requested_net = explicit_docker_net or context.docker_network
    docker_active_any = context.use_docker or any(bool(task.docker_image) for task, _ in suite)
    if requested_net and not docker_active_any:
        print(
            "⚠️ Warning: --docker-network was specified without --docker; bash commands will run on "
            "the host without container network isolation (network tools remain disabled).",
            file=sys.stderr,
        )

    preset_cap = resolve_preset_context_cap(context.preset)
    for task, _ in suite:
        if args.max_steps:
            task.max_steps = args.max_steps
        if preset_cap is not None and task.max_context_tokens is not None:
            task.max_context_tokens = preset_cap
        if args.timeout:
            task.timeout_seconds = args.timeout
        if require_finish:
            task.require_finish_tool = True
        task.allow_network_tools = False
        if explicit_docker_net:
            task.docker_network = explicit_docker_net
        elif context.use_docker or task.docker_image:
            task.docker_network = task.docker_network or context.docker_network or "none"
        if context.bash_timeout is not None:
            task.bash_timeout = context.bash_timeout
        if context.max_cost_usd is not None:
            task.max_cost_usd = context.max_cost_usd

    meta = _benchmark_metadata(context, docker=docker_active_any)
    if jobs > 1:
        meta["jobs"] = jobs
    if repeat > 1:
        meta["repeat"] = repeat

    run_benchmark_suite(
        harness_factory=_make_benchmark_harness_factory(context, jobs=jobs),
        tasks=suite,
        suite_name=suite_name,
        output_dir=context.runs_dir,
        verbose=True,
        resume=bool(args.resume),
        config=meta,
        tracker=CsvExperimentTracker(context.global_dir),
        jobs=jobs,
        repeat=repeat,
    )


def _run_mini_swe(context: CliContext) -> None:
    """Runs the bundled Mini-SWE suite."""
    from benchmarks.mini_swe import get_mini_swe_suite

    _run_python_benchmark_suite(
        context,
        suite_getter=lambda task_filter: get_mini_swe_suite(task_filter=task_filter),
        suite_name="Mini-SWE",
    )


def _run_compaction_stress(context: CliContext) -> None:
    """Runs the bundled Compaction-Stress debugging suite."""
    from benchmarks.compaction import get_compaction_stress_suite

    _run_python_benchmark_suite(
        context,
        suite_getter=lambda task_filter: get_compaction_stress_suite(task_filter=task_filter),
        suite_name="Compaction-Stress",
    )


def _run_mcp_mode(context: CliContext) -> None:
    """Runs the deterministic local stdio MCP exposure-mode benchmark suite."""
    from benchmarks.mcp_mode import get_mcp_mode_suite

    _run_python_benchmark_suite(
        context,
        suite_getter=lambda task_filter: get_mcp_mode_suite(task_filter=task_filter),
        suite_name="MCP-Mode",
    )


def _run_knowledge_bench(context: CliContext) -> None:
    """Runs the 3-session repository knowledge transfer and drift benchmark suite."""
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.knowledge_bench import (
        DEFAULT_KNOWLEDGE_DOCKER_IMAGE,
        DEFAULT_KNOWLEDGE_DOCKER_NETWORK,
        get_knowledge_scenarios,
        run_knowledge_benchmark,
    )
    from core.environment import is_docker_available
    from core.model import MockModel
    from plugins.knowledge.config import KNOWLEDGE_TOOL_NAMES

    assert context.args is not None
    args = context.args
    _, repeat = _resolve_benchmark_jobs_and_repeat(context)
    use_docker = bool(context.use_docker) or not isinstance(context.model, MockModel)
    if use_docker and not is_docker_available():
        print(
            "❌ `--benchmark knowledge` requires Docker for per-session workspace isolation "
            "(prevents host `~/.microharness/` and sibling-run leakage). "
            "Start Docker and retry."
        )
        return

    docker_image = context.docker_image or DEFAULT_KNOWLEDGE_DOCKER_IMAGE
    docker_network = (
        normalize_optional_str(getattr(args, "docker_network", None))
        or context.docker_network
        or DEFAULT_KNOWLEDGE_DOCKER_NETWORK
    )

    scenarios = get_knowledge_scenarios(args.task, docker=use_docker)
    if not scenarios:
        print(f"❌ No knowledge scenarios found matching filter: '{args.task}'")
        return

    arm = "control" if context.plugin_args.get("enable_knowledge") is False else "knowledge"
    if (
        arm != "control"
        and context.preset is not None
        and context.preset.tools is not None
        and not any(name in context.preset.tools for name in KNOWLEDGE_TOOL_NAMES)
    ):
        print(
            f"❌ Preset '{context.preset.id}' has a tools allowlist that excludes knowledge tools "
            f"({', '.join(KNOWLEDGE_TOOL_NAMES)}). Add them to the preset or run with --no-knowledge."
        )
        return

    require_finish = task_requires_finish_tool(context)

    def _factory(
        evaluator: Evaluator, workspace_dir: Path, plugin_options: dict[str, Any]
    ) -> Harness:
        effective_ctx = replace(
            context,
            target_dir=workspace_dir,
            use_docker=use_docker,
            docker_image=docker_image,
            docker_network=docker_network,
            allow_network_tools=False,
            plugin_args={**context.plugin_args, **plugin_options},
        )
        return effective_ctx.harness(evaluator, sandbox=False)

    meta = _benchmark_metadata(context, docker=use_docker)
    meta["knowledge_arm"] = arm
    if use_docker:
        meta["docker_image"] = docker_image
        meta["docker_network"] = docker_network
    if repeat > 1:
        meta["repeat"] = repeat

    run_knowledge_benchmark(
        scenarios=scenarios,
        harness_factory=_factory,
        output_dir=context.runs_dir,
        arm=arm,
        repeat=repeat,
        docker=use_docker,
        docker_image=docker_image,
        docker_network=docker_network,
        max_steps=args.max_steps,
        timeout_seconds=args.timeout,
        require_finish_tool=require_finish,
        bash_timeout=context.bash_timeout,
        max_cost_usd=context.max_cost_usd,
        allow_network_tools=False,
        verbose=True,
        config=meta,
        tracker=CsvExperimentTracker(context.global_dir),
    )


def _run_deepswe_mini(
    context: CliContext,
    *,
    dataset_resolver: Callable[[Path], Path | None] | None = None,
) -> None:
    """Runs the DeepSWE-mini suite from the on-disk dataset."""
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.harbor import get_deepswe_mini_suite
    from benchmarks.runner import run_benchmark_suite

    assert context.args is not None
    args = context.args
    jobs, repeat = _resolve_benchmark_jobs_and_repeat(context)
    resolve_dataset = dataset_resolver or _resolve_deepswe_dataset
    dataset_dir = resolve_dataset(context.target_dir or Path.cwd())
    if dataset_dir is None:
        print("❌ DeepSWE dataset not found at datasets/deep-swe/tasks")
        print(
            "Tip: Run `git clone --depth 1 https://github.com/datacurve-ai/deep-swe "
            "datasets/deep-swe` to download tasks."
        )
        return

    max_steps = args.max_steps or int(context.config.get("max_steps", 30))
    timeout_seconds = args.timeout or (max_steps * 30.0 if max_steps > 30 else 900.0)
    suite = get_deepswe_mini_suite(
        dataset_dir=dataset_dir,
        task_filter=args.task,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )
    if not suite:
        print(f"❌ No DeepSWE tasks found matching filter: '{args.task}'")
        return

    require_finish = task_requires_finish_tool(context)
    explicit_docker_net = normalize_optional_str(getattr(args, "docker_network", None))
    for task, _ in suite:
        if require_finish:
            task.require_finish_tool = True
        task.allow_network_tools = False
        if explicit_docker_net:
            task.docker_network = explicit_docker_net
        elif not task.docker_network:
            task.docker_network = context.docker_network or "none"
        if context.bash_timeout is not None:
            task.bash_timeout = context.bash_timeout
        if context.max_cost_usd is not None:
            task.max_cost_usd = context.max_cost_usd

    meta = _benchmark_metadata(context, docker=True)
    if jobs > 1:
        meta["jobs"] = jobs
    if repeat > 1:
        meta["repeat"] = repeat

    run_benchmark_suite(
        harness_factory=_make_benchmark_harness_factory(context, jobs=jobs),
        tasks=suite,
        suite_name="DeepSWE-mini",
        output_dir=context.runs_dir,
        verbose=True,
        resume=bool(args.resume),
        config=meta,
        tracker=CsvExperimentTracker(context.global_dir),
        jobs=jobs,
        repeat=repeat,
    )


def _run_terminal_bench_mini(
    context: CliContext,
    *,
    dataset_resolver: Callable[[Path], Path | None] | None = None,
) -> None:
    """Runs the 14-task LocalLLaMA/terminal-bench-mini suite from Harbor Terminal-Bench 2.0 tasks."""
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.harbor import get_terminal_bench_mini_suite
    from benchmarks.runner import run_benchmark_suite

    assert context.args is not None
    args = context.args
    jobs, repeat = _resolve_benchmark_jobs_and_repeat(context)
    resolve_dataset = dataset_resolver or _resolve_terminal_bench_dataset
    dataset_dir = resolve_dataset(context.target_dir or Path.cwd())
    if dataset_dir is None:
        print("❌ Terminal-Bench dataset not found at datasets/terminal-bench-2")
        print(
            "Tip: Run `git clone --depth 1 https://github.com/laude-institute/terminal-bench-2 "
            "datasets/terminal-bench-2` to download tasks."
        )
        return

    max_steps = args.max_steps or int(context.config.get("max_steps", 50))
    timeout_seconds = args.timeout or (max_steps * 30.0 if max_steps > 30 else 900.0)
    suite = get_terminal_bench_mini_suite(
        dataset_dir=dataset_dir,
        task_filter=args.task,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
    )
    if not suite:
        print(f"❌ No Terminal-Bench tasks found matching filter: '{args.task}'")
        return

    require_finish = task_requires_finish_tool(context)
    explicit_docker_net = normalize_optional_str(getattr(args, "docker_network", None))
    for task, _ in suite:
        if require_finish:
            task.require_finish_tool = True
        if explicit_docker_net:
            task.docker_network = explicit_docker_net
        elif context.docker_network:
            task.docker_network = context.docker_network
        if context.bash_timeout is not None:
            task.bash_timeout = context.bash_timeout
        if context.max_cost_usd is not None:
            task.max_cost_usd = context.max_cost_usd

    meta = _benchmark_metadata(context, docker=True)
    if jobs > 1:
        meta["jobs"] = jobs
    if repeat > 1:
        meta["repeat"] = repeat

    run_benchmark_suite(
        harness_factory=_make_benchmark_harness_factory(context, jobs=jobs),
        tasks=suite,
        suite_name="Terminal-Bench-mini",
        output_dir=context.runs_dir,
        verbose=True,
        resume=bool(args.resume),
        config=meta,
        tracker=CsvExperimentTracker(context.global_dir),
        jobs=jobs,
        repeat=repeat,
    )


def _run_demo(context: CliContext, name: str) -> None:
    """Runs one of the built-in single-task demos."""
    task, evaluator = create_calculator_demo() if name == "calculator" else create_greeting_demo()
    if task_requires_finish_tool(context):
        task.require_finish_tool = True
    print_run_summary(context.harness(evaluator, include_workspace=False).run(task))


BENCHMARK_RUNNERS: dict[str, Callable[[CliContext], None]] = {
    "mini-swe": _run_mini_swe,
    "compaction-stress": _run_compaction_stress,
    "mcp-mode": _run_mcp_mode,
    "knowledge": _run_knowledge_bench,
    "all": _run_mini_swe,
    "deepswe-mini": _run_deepswe_mini,
    "terminal-bench-mini": _run_terminal_bench_mini,
    "calculator": lambda ctx: _run_demo(ctx, "calculator"),
    "greeting": lambda ctx: _run_demo(ctx, "greeting"),
}


def dispatch_benchmark(
    context: CliContext,
    *,
    runners: dict[str, Callable[[CliContext], None]] | None = None,
) -> bool:
    """Runs the requested benchmark suite or demo. Returns False when none was requested."""
    assert context.args is not None
    choice = context.args.benchmark or context.args.demo
    table = runners if runners is not None else BENCHMARK_RUNNERS
    runner = table.get(choice) if choice else None
    if runner is None:
        return False
    runner(context)
    return True


def _build_experiments_arg_parser() -> argparse.ArgumentParser:
    from benchmarks.experiments import DEFAULT_LIST_LIMIT

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--global-dir",
        default=argparse.SUPPRESS,
        help="Global directory storing experiments.csv (default: ~/.microharness)",
    )
    common.add_argument(
        "--runs-dir",
        default=argparse.SUPPRESS,
        help="Runs root directory to scan (default: <global-dir>/runs)",
    )

    parser = argparse.ArgumentParser(
        prog="microharness experiments",
        description="Inspect and backfill central experiment CSV logs.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="experiments_command", metavar="command")

    subparsers.add_parser(
        "backfill",
        parents=[common],
        help="Import existing *_report.json benchmark runs into experiments.csv and experiments_tasks.csv",
    )
    list_parser = subparsers.add_parser(
        "list",
        parents=[common],
        help="Display tracked benchmark runs from experiments.csv",
    )
    list_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIST_LIMIT,
        help=f"Maximum number of runs to display (default: {DEFAULT_LIST_LIMIT})",
    )
    export_parser = subparsers.add_parser(
        "export",
        parents=[common],
        help="Render sanitized Markdown benchmark tables (and optionally update docs/benchmarks.md)",
    )
    export_parser.add_argument(
        "--suite",
        default=None,
        help="Filter runs by suite name (e.g. 'DeepSWE-mini', 'Mini-SWE')",
    )
    export_parser.add_argument(
        "--run",
        dest="runs",
        action="append",
        default=None,
        help="Run name, run_id, or merged cohort (LABEL=R1,R2 or R1+R2) to include in order (repeatable)",
    )
    export_parser.add_argument(
        "--min-tasks",
        type=int,
        default=1,
        help="Minimum task count for included runs (default: 1)",
    )
    export_parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIST_LIMIT,
        help=f"Maximum number of runs to export (default: {DEFAULT_LIST_LIMIT})",
    )
    export_parser.add_argument(
        "--no-tasks",
        action="store_true",
        help="Omit the per-task breakdown matrix",
    )
    export_parser.add_argument(
        "--write",
        default=None,
        help="Update the BENCHMARK_RESULTS block inside a Markdown file (e.g. docs/benchmarks.md)",
    )
    export_parser.add_argument(
        "--write-svg",
        default=None,
        help="Write a progression SVG chart to a file (e.g. docs/assets/deepswe_progression.svg)",
    )
    export_parser.add_argument(
        "--svg-title",
        default=None,
        help="Optional custom title for the --write-svg chart",
    )
    export_parser.add_argument(
        "--detailed",
        action="store_true",
        help="Include Steps/Task, Prompt/Output token counts, Cost/Pass in Markdown output",
    )
    return parser


def _print_experiments_table(rows: list[dict[str, str]], csv_path: Path) -> None:
    if not rows:
        print(f"No experiments recorded yet in {csv_path}.")
        return
    show_preset = any(bool(r.get("preset")) for r in rows)
    show_cost = any(extract_reported_cost(r) is not None for r in rows)
    print(f"\nExperiments ({csv_path}):\n")
    preset_hdr = f"{'Preset':<18} " if show_preset else ""
    cost_hdr = f"{'Cost':<9} " if show_cost else ""
    header = (
        f"{'Date (UTC)':<20} {'Run Name':<28} {'Suite':<13} {preset_hdr}{'Ver':<7} "
        f"{'Model':<26} {'Pass':<7} {'Score':<6} {'Steps':<6} {cost_hdr}{'Time'}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        ts = r.get("timestamp_utc", "")[:19]
        name = r.get("run_name", "")[:27]
        suite = r.get("suite_name", "")[:12]
        preset_col = f"{(r.get('preset') or '-')[:17]:<18} " if show_preset else ""
        ver = (r.get("harness_version") or "-")[:6]
        model = (r.get("model") or "-")[:25]
        passed = f"{r.get('passed_tasks', '0')}/{r.get('total_tasks', '0')}"
        score = r.get("mean_score", "")[:6]
        steps = r.get("total_steps", "")[:5]
        cost_val = extract_reported_cost(r)
        cost_col = f"{f'${cost_val:.4f}' if cost_val is not None else '-':<9} " if show_cost else ""
        dur = f"{float(r['duration_s']):.1f}s" if r.get("duration_s") else "-"
        print(
            f"{ts:<20} {name:<28} {suite:<13} {preset_col}{ver:<7} "
            f"{model:<26} {passed:<7} {score:<6} {steps:<6} {cost_col}{dur}"
        )
    print()


def run_experiments_cli(argv: Sequence[str]) -> int:
    """Executes the ``microharness experiments`` subcommand CLI and returns an exit code."""
    from benchmarks.experiments import (
        CsvExperimentTracker,
        backfill_runs,
        format_experiments_markdown,
        format_experiments_svg,
        load_experiment_runs,
        resolve_export_data,
        update_markdown_results_block,
    )

    parser = _build_experiments_arg_parser()
    args = parser.parse_args(list(argv))
    if not getattr(args, "experiments_command", None):
        parser.print_help()
        return 1

    global_dir = (
        Path(args.global_dir).resolve()
        if getattr(args, "global_dir", None)
        else get_default_global_dir()
    )
    runs_dir = (
        Path(args.runs_dir).resolve()
        if getattr(args, "runs_dir", None)
        else (global_dir / "runs").resolve()
    )
    tracker = CsvExperimentTracker(global_dir)

    if args.experiments_command == "backfill":
        count = backfill_runs(runs_dir, tracker)
        print(f"Imported {count} benchmark run(s) from {runs_dir} into {tracker.runs_csv_path}")
        return 0
    if args.experiments_command == "list":
        rows = load_experiment_runs(tracker.runs_csv_path, limit=args.limit)
        _print_experiments_table(rows, tracker.runs_csv_path)
        return 0
    if args.experiments_command == "export":
        need_tasks = (not args.no_tasks) or bool(args.write_svg)
        try:
            runs, task_rows = resolve_export_data(
                tracker.runs_csv_path,
                tracker.tasks_csv_path,
                suite=args.suite,
                run_names=args.runs,
                min_tasks=args.min_tasks,
                limit=args.limit,
                include_tasks=need_tasks,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        rendered = format_experiments_markdown(
            runs,
            task_rows,
            include_tasks=not args.no_tasks,
            detailed=bool(getattr(args, "detailed", False)),
        )
        if args.write:
            try:
                update_markdown_results_block(args.write, rendered)
            except (OSError, ValueError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(f"Updated {args.write} with {len(runs)} benchmark run(s).")
        if args.write_svg:
            try:
                svg_content = format_experiments_svg(
                    runs,
                    task_rows,
                    title=args.svg_title,
                )
                svg_target = Path(args.write_svg)
                svg_target.parent.mkdir(parents=True, exist_ok=True)
                svg_target.write_text(svg_content, encoding="utf-8")
            except OSError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            print(f"Updated {args.write_svg} SVG chart with {len(runs)} benchmark run(s).")
        if not args.write and not args.write_svg:
            print(rendered)
        return 0

    parser.print_help()
    return 1


def run_from_checkpoint_cli(
    args: argparse.Namespace,
    context: CliContext,
    parser: argparse.ArgumentParser,
    *,
    variant_context_builder: Callable[[argparse.Namespace, CliContext, str], CliContext],
) -> None:
    """Executes generalized checkpoint replay & branching for ``--from-run``."""
    from benchmarks.checkpoint_replay import (
        _in_repo_task_lookup,
        _slugify_variant,
        load_suite_checkpoints,
        run_checkpoint_suite,
    )
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.harbor import DEEPSWE_MINI_TASKS
    from core.checkpoint_replay import DEFAULT_MID_RUN_WORKSPACE, DEFAULT_REPLAY_AGENT

    if getattr(args, "review_from_run", None):
        parser.error("--from-run cannot be combined with --review-from-run.")

    try:
        suite = load_suite_checkpoints(
            args.from_run,
            task_filter=getattr(args, "task", None),
            only_failed=bool(getattr(args, "only_failed", False)),
            from_step=getattr(args, "from_step", None),
            mid_run_workspace=(
                getattr(args, "mid_run_workspace", None) or DEFAULT_MID_RUN_WORKSPACE
            ),
        )
        jobs, _ = _resolve_benchmark_jobs_and_repeat(context)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)

    if not suite.checkpoints:
        print("ℹ️ No matching checkpoints found for replay.")
        return

    agent = (
        getattr(args, "subagent", None) or DEFAULT_REPLAY_AGENT
    ).strip() or DEFAULT_REPLAY_AGENT
    raw_variants = [
        str(m).strip() for m in (getattr(args, "variant_model", None) or []) if str(m).strip()
    ]
    variant_specs: list[str | None] = list(raw_variants) if raw_variants else [None]

    if getattr(args, "replay_out", None):
        out_root = Path(args.replay_out).resolve()
    elif getattr(args, "runs_dir", None):
        out_root = Path(args.runs_dir).resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_root = suite.source_dir / "branches" / stamp

    in_repo_ids = set(_in_repo_task_lookup())
    is_builtin_or_harbor = bool(
        getattr(args, "harbor_task", None)
        or getattr(args, "harbor_suite", None)
        or all(
            cp.task_id in in_repo_ids or cp.task_id in DEEPSWE_MINI_TASKS
            for cp in suite.checkpoints
        )
    )
    include_workspace = not is_builtin_or_harbor

    allow_eval = getattr(args, "checkpoint_eval", None)
    effective_allow_eval = True if allow_eval is None else bool(allow_eval)
    explicit_cli_model = getattr(args, "model", None)
    explicit_cli_provider = getattr(args, "provider", None)
    explicit_cli_effort = getattr(args, "reasoning", None)
    explicit_docker_net = normalize_optional_str(getattr(args, "docker_network", None))
    preset_cap = resolve_preset_context_cap(context.preset)
    tracker = CsvExperimentTracker(context.global_dir)

    reports = []
    for index, variant_spec in enumerate(variant_specs, start=1):
        variant_ctx = (
            variant_context_builder(args, context, variant_spec)
            if variant_spec is not None
            else context
        )
        model_label = str(
            getattr(variant_ctx.model, "model", None)
            or variant_spec
            or variant_ctx.config.get("model")
            or f"variant_{index}"
        )
        variant_out = (
            out_root
            if len(variant_specs) == 1
            else (out_root / _slugify_variant(model_label, index))
        )
        scoped_ctx = replace(variant_ctx, runs_dir=variant_out)

        def _make_harness_factory(ctx: CliContext):
            def _factory(evaluator: Any) -> Harness:
                return ctx.harness(
                    evaluator,
                    include_workspace=include_workspace,
                    isolate_model=(jobs > 1),
                    verbose_override=False if jobs > 1 else None,
                )

            return _factory

        meta = _benchmark_metadata(scoped_ctx)
        meta["checkpoint_source"] = str(suite.source_dir)
        meta["checkpoint_step"] = str(args.from_step) if args.from_step is not None else "end"
        meta["replay_agent"] = agent
        if jobs > 1:
            meta["jobs"] = jobs

        raw_cfg_steps = scoped_ctx.config.get("max_steps")
        effective_max_steps = getattr(args, "max_steps", None) or (
            int(raw_cfg_steps) if raw_cfg_steps else None
        )
        override_subagent_model = bool(
            variant_spec is not None or explicit_cli_model or explicit_cli_provider
        )
        try:
            report = run_checkpoint_suite(
                suite=suite,
                harness_factory=_make_harness_factory(scoped_ctx),
                out_dir=variant_out,
                agent=agent,
                followup_instruction=getattr(args, "instruction", None),
                base_workspace=context.target_dir,
                harbor_task=getattr(args, "harbor_task", None),
                harbor_suite=getattr(args, "harbor_suite", None),
                target_dir=context.target_dir,
                eval_cmd=getattr(args, "eval_cmd", None),
                allow_eval=effective_allow_eval,
                max_steps=effective_max_steps,
                timeout_seconds=getattr(args, "timeout", None),
                docker_image=getattr(args, "docker_image", None),
                docker_network=explicit_docker_net,
                require_finish_tool=task_requires_finish_tool(scoped_ctx),
                bash_timeout=scoped_ctx.bash_timeout,
                max_cost_usd=scoped_ctx.max_cost_usd,
                preset_cap=preset_cap,
                config=meta,
                tracker=tracker,
                jobs=jobs,
                resume=bool(getattr(args, "resume", False)),
                verbose=True,
                override_subagent_model=override_subagent_model,
                subagent_effort_override=explicit_cli_effort,
            )
            reports.append((model_label, variant_out, report))
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"❌ {exc}", file=sys.stderr)
            sys.exit(1)

    if len(reports) > 1:
        summary = {
            "checkpoint_source": str(suite.source_dir),
            "from_step": args.from_step,
            "agent": agent,
            "preset": context.preset.id if context.preset else None,
            "variants": [
                {
                    "model": label,
                    "out_dir": str(v_out),
                    "total_tasks": rep.total_tasks,
                    "passed_tasks": rep.passed_tasks,
                    "pass_rate": rep.pass_rate,
                    "mean_score": rep.mean_score,
                    "total_cost_usd": rep.total_cost_usd,
                    "duration_s": rep.total_duration_s,
                }
                for label, v_out, rep in reports
            ],
        }
        out_root.mkdir(parents=True, exist_ok=True)
        summary_path = out_root / "variants_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"📊 Variant sweep summary saved to: {summary_path}")
