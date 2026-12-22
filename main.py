"""microharness: Clean, zero-dependency AI agent microframework and coding harness.

Demonstrates:
1. Boundary between Harness (chassis) and AgentLoop (engine).
2. Project directory operation (edits real projects) vs. isolated sandboxing.
3. Real bash and file tool execution.
4. Large log truncation + spill to disk (.logs/).
5. Context memory compaction across turns.
6. Structured tracing (trace.json and trace.md).
7. Automated post-run evaluation.
8. Interactive multi-turn chat sessions + batch benchmark mode.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

from benchmarks.cli import (
    BENCHMARK_RUNNERS as _BENCHMARKS_RUNNERS,
)
from benchmarks.cli import (
    _benchmark_metadata as _benchmark_metadata,
)
from benchmarks.cli import (
    _build_experiments_arg_parser as _build_experiments_arg_parser,
)
from benchmarks.cli import (
    _make_benchmark_harness_factory as _make_benchmark_harness_factory,
)
from benchmarks.cli import (
    _print_experiments_table as _print_experiments_table,
)
from benchmarks.cli import (
    _resolve_benchmark_jobs_and_repeat as _resolve_benchmark_jobs_and_repeat,
)
from benchmarks.cli import (
    _resolve_deepswe_dataset as _resolve_deepswe_dataset,
)
from benchmarks.cli import (
    _run_compaction_stress as _run_compaction_stress,
)
from benchmarks.cli import (
    _run_deepswe_mini as _benchmarks_run_deepswe_mini,
)
from benchmarks.cli import (
    _run_demo as _run_demo,
)
from benchmarks.cli import (
    _run_mini_swe as _run_mini_swe,
)
from benchmarks.cli import (
    _run_python_benchmark_suite as _run_python_benchmark_suite,
)
from benchmarks.cli import (
    create_benchmark_harness_factory as create_benchmark_harness_factory,
)
from benchmarks.cli import (
    create_calculator_demo as create_calculator_demo,
)
from benchmarks.cli import (
    create_greeting_demo as create_greeting_demo,
)
from benchmarks.cli import (
    dispatch_benchmark,
    run_experiments_cli,
    run_from_checkpoint_cli,
)
from core.auth_store import get_auth_record
from core.cli import (
    CliContext as CliContext,
)
from core.cli import (
    interactive_guards_incomplete_turns as _interactive_guards_incomplete_turns,
)
from core.cli import (
    load_cli_model_plugins as _load_cli_model_plugins,
)
from core.cli import (
    normalize_optional_str as _normalize_optional_str,
)
from core.cli import (
    print_run_summary as _print_run_summary,
)
from core.cli import (
    run_acp_cli,
    run_auth_cli,
    run_plugin_cli,
    serve_acp,
)
from core.cli import (
    task_requires_finish_tool as _task_requires_finish_tool,
)
from core.cli.auth import (
    _auth_list as _auth_list,
)
from core.cli.auth import (
    _auth_login as _auth_login,
)
from core.cli.auth import (
    _auth_logout as _auth_logout,
)
from core.cli.auth import (
    _build_auth_arg_parser as _build_auth_arg_parser,
)
from core.cli.plugin import _build_plugin_arg_parser as _build_plugin_arg_parser
from core.config import (
    ConfigLayers,
    _parse_optional_positive_number,
    resolve_project_tool_trust,
)
from core.defaults import get_default
from core.harness import Harness, get_default_global_dir
from core.model import MockModel, Model, seed_user_providers
from core.plugins import (
    PluginContribution,
    discover_plugins,
    load_plugin_state,
    register_plugin_cli_options,
)
from core.presets import (
    AgentPreset,
    discover_presets,
    format_preset_listing,
    resolve_preset,
)
from core.protocols import ModelProvider
from core.providers import (
    PROVIDER_ALIASES,
    Connection,
    build_model_from_spec,
    get_available_models_from_config,
    load_provider_registry,
    parse_model_spec,
    resolve_connection,
)
from core.types import ContentPart, Task, ToolCall, load_image_file

_run_auth_cli = run_auth_cli
_run_plugin_cli = run_plugin_cli
_run_experiments_cli = run_experiments_cli


def load_dotenv(path: str = ".env") -> None:
    """Minimal zero-dependency .env file loader."""
    env_file = Path(path)
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = val


def build_mock_agent_script() -> MockModel:
    """Deterministic scripted model for offline testing without API credentials."""
    fixed_code = (
        "def add(a: float, b: float) -> float:\n    return a + b\n\n"
        "def divide(a: float, b: float) -> float:\n"
        "    if b == 0:\n        raise ValueError('Cannot divide by zero')\n    return a / b\n"
    )
    script = [
        (
            "I will first run the tests to inspect what fails.",
            [
                ToolCall(
                    id="c1",
                    name="bash",
                    arguments={"command": "python -m unittest test_calculator.py"},
                )
            ],
        ),
        (
            "Let me print a verbose diagnostic report to see system details.",
            [
                ToolCall(
                    id="c2",
                    name="bash",
                    arguments={
                        "command": "python -c \"for i in range(120): print(f'DEBUG Log {i}')\""
                    },
                )
            ],
        ),
        (
            "Now let's inspect the calculator implementation.",
            [ToolCall(id="c3", name="read_file", arguments={"path": "calculator.py"})],
        ),
        (
            "Fixing calculator.py now.",
            [
                ToolCall(
                    id="c4",
                    name="write_file",
                    arguments={"path": "calculator.py", "content": fixed_code},
                )
            ],
        ),
        (
            "Re-running unit tests.",
            [
                ToolCall(
                    id="c5",
                    name="bash",
                    arguments={"command": "python -m unittest test_calculator.py"},
                )
            ],
        ),
        ("The tests now pass completely.", []),
    ]
    return MockModel(script=script)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Where the agent works and how the session is driven."""
    parser.add_argument(
        "instruction",
        nargs="?",
        default=None,
        help="Instruction for the agent (e.g. 'Fix the bug in auth.py', 'Add tests')",
    )
    parser.add_argument(
        "--image",
        dest="images",
        action="append",
        default=None,
        help="Attach an image file (png, jpeg, gif, webp) to the initial prompt (repeatable)",
    )
    parser.add_argument(
        "-d",
        "--dir",
        default=".",
        help="Target project directory where the agent operates (default: current directory '.')",
    )
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Run in an isolated disposable scratch directory instead of your real project directory",
    )
    parser.add_argument(
        "--global-dir",
        default=None,
        help="Global configuration and skills directory (default: ~/.microharness)",
    )
    parser.add_argument(
        "--preset",
        "--agent",
        dest="preset",
        default=None,
        help="Load a named agent preset (from presets/) or path to an agent config folder",
    )
    parser.add_argument(
        "--list-presets",
        "--list-agents",
        dest="list_presets",
        action="store_true",
        help="List discovered agent presets and exit",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Directory to store runs, logs, and traces (default: ~/.microharness/runs)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run single one-shot task and exit immediately without entering interactive chat",
    )
    parser.add_argument(
        "--acp",
        action="store_true",
        help="Run Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=False,
        help="Resume previous session or benchmark execution (optional: run_id to resume specific session)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum steps/actions the agent can take for a task (e.g. 50, 100, 500)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Timeout in seconds for task execution (e.g. 3600, 7200)",
    )
    parser.add_argument(
        "--bash-timeout",
        type=float,
        default=None,
        help=(
            "Per-command timeout in seconds for the bash tool "
            f"(default: {get_default('bash_timeout')} or from config)"
        ),
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Maximum cumulative USD spend allowed per task including subagents (e.g. 0.50)",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=None,
        help="Maximum completion/output tokens per model request (e.g. 32768, 65536)",
    )


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Which model answers, and how it is tuned."""
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider preset (e.g. 'google-ai-studio', 'openrouter', 'vercel', 'vercel-token-pass', 'openai', 'anthropic', 'deepseek', 'ollama', 'groq', or custom from providers.json)",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="HTTP chat completions endpoint (env: MODEL_ENDPOINT or ~/.microharness/config.json)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model identifier (env: MODEL_NAME or ~/.microharness/config.json)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List configured and plugin-discovered models and exit",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (env: MODEL_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, AI_GATEWAY_API_KEY, or ~/.microharness/config.json)",
    )
    parser.add_argument(
        "--cache-ttl",
        choices=["5m", "1h", "off"],
        default=None,
        help="Prompt cache duration: 5m (default ephemeral), 1h (extended beta), or off (env: CACHE_TTL or config.json)",
    )
    parser.add_argument(
        "--reasoning",
        default=None,
        help="Reasoning/thinking effort level: 'low', 'medium', 'high', 'xhigh', 'max', numeric token budget, or 'off' (env: REASONING_EFFORT or config.json)",
    )
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable live SSE token streaming (--stream / --no-stream; default from config)",
    )
    parser.add_argument(
        "--finish-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require passing verification check after file edits before `finish` (--finish-gate / --no-finish-gate; default from config)",
    )
    parser.add_argument(
        "--finish-gate-require-unfiltered",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require an unfiltered verification run (rejecting subset filters like pytest -k or go test -run) to clear `finish_verification_gate` (--finish-gate-require-unfiltered / --no-finish-gate-require-unfiltered; default from config)",
    )
    parser.add_argument(
        "--finish-review-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require one blind `review-fix` subagent pass after file edits before `finish` (--finish-review-gate / --no-finish-review-gate; default from config)",
    )
    parser.add_argument(
        "--finish-review-gate-model",
        default=None,
        help="Model alias or provider/model spec the finish review gate asks the agent to use for `review-fix` (asymmetric cross-model review; default from config, null inherits the parent model)",
    )
    parser.add_argument(
        "--finish-review-gate-max-cost-usd",
        type=float,
        default=None,
        help="Maximum USD spend for one `review-fix` pass enforced via the finish review gate (tightens, never loosens, --max-cost; default from config)",
    )
    parser.add_argument(
        "--finish-review-gate-effort",
        default=None,
        help="Reasoning effort the finish review gate asks the agent to use for `review-fix` ('low', 'medium', 'high', 'xhigh', 'max', numeric budget, or 'off'; default from config)",
    )
    parser.add_argument(
        "--review-from-run",
        default=None,
        metavar="RUN_DIR",
        help="Checkpoint mode: run standalone `review-fix` variants from a finished run directory (its trace.json instruction + patch.diff) against fresh copies of --dir, without re-running the parent implementation",
    )
    parser.add_argument(
        "--harbor-task",
        default=None,
        metavar="TASK_DIR",
        help="With --review-from-run: run reviewers inside the Harbor task's Docker image (task.toml docker_image/init_workdir/network) for full isolation and the task's exact toolchain",
    )
    parser.add_argument(
        "--reviewer-model",
        action="append",
        default=None,
        metavar="MODEL",
        help="Reviewer model alias/spec for one `review-fix` variant under --review-from-run (repeatable, one launch per model, in order)",
    )
    parser.add_argument(
        "--reviewer-effort",
        default=None,
        help="Reasoning effort for every --review-from-run reviewer variant ('low', 'medium', 'high', 'xhigh', 'max', numeric budget, or 'off')",
    )
    parser.add_argument(
        "--reviewer-max-cost-usd",
        type=float,
        default=None,
        help="Maximum USD spend per --review-from-run reviewer variant (per-agent cap; optional)",
    )
    parser.add_argument(
        "--reviewer-max-steps",
        type=int,
        default=None,
        help="Maximum steps per --review-from-run reviewer variant (default: subagent_max_steps from config)",
    )
    parser.add_argument(
        "--checkpoint-workspace-snapshot",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Snapshot the exact finished workspace into <run_dir>/workspace_snapshot at run end, so a later --review-from-run resumes that state verbatim (including gitignored files); default from config (off)",
    )
    parser.add_argument(
        "--reviewer-out",
        default=None,
        metavar="DIR",
        help="Output directory for --review-from-run variant workspaces/reports (default: <RUN_DIR>/reviews)",
    )
    parser.add_argument(
        "--from-run",
        default=None,
        metavar="RUN_OR_SUITE_DIR",
        help=(
            "Generalized checkpoint replay: resume or branch from a single run directory "
            "(trace.json/trajectory.jsonl) or an entire suite run directory, allowing model, "
            "provider, reasoning, preset, subagent, or parent-loop swaps with automatic evaluation"
        ),
    )
    parser.add_argument(
        "--from-step",
        type=int,
        default=None,
        metavar="N",
        help="With --from-run: branch mid-run from 1-indexed step N of trajectory.jsonl (default: run end)",
    )
    parser.add_argument(
        "--mid-run-workspace",
        choices=["auto", "replay-edits", "end", "base"],
        default=None,
        help=(
            "With --from-run --from-step N: how mid-run workspace state is reconstructed "
            "('auto' requires exact reconstruction; 'replay-edits', 'end', or 'base' force best-effort)"
        ),
    )
    parser.add_argument(
        "--subagent",
        default=None,
        metavar="NAME",
        help=(
            "With --from-run: execution target on the checkpoint — 'parent' (default: direct "
            "parent AgentLoop continuation from reconstructed Memory), or any built-in/preset/custom "
            "subagent such as 'review-fix', 'worker', 'reviewer', or 'explore'"
        ),
    )
    parser.add_argument(
        "--variant-model",
        action="append",
        default=None,
        metavar="MODEL",
        help=(
            "With --from-run: repeatable model alias or provider/model spec to sweep across "
            "the checkpoint(s) (defaults to --model / active configured model)"
        ),
    )
    parser.add_argument(
        "--only-failed",
        action="store_true",
        default=False,
        help="With --from-run on a suite run directory: only branch from failed tasks",
    )
    parser.add_argument(
        "--harbor-suite",
        default=None,
        metavar="TASKS_DIR",
        help=(
            "With --from-run: Harbor/DeepSWE tasks directory for Docker environment and "
            "HarborEvaluator grading (auto-detects datasets/deep-swe/tasks when available)"
        ),
    )
    parser.add_argument(
        "--eval-cmd",
        default=None,
        metavar="CMD",
        help="With --from-run: shell test command to grade branched runs when no suite/Harbor evaluator applies",
    )
    parser.add_argument(
        "--eval",
        dest="checkpoint_eval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="With --from-run: enable or disable automatic post-branch evaluation (--eval / --no-eval; default: auto when evaluator exists)",
    )
    parser.add_argument(
        "--replay-out",
        default=None,
        metavar="DIR",
        help="Output directory for --from-run branch workspaces, reports, and summaries (default: explicit --runs-dir or <RUN_DIR>/branches/<timestamp>)",
    )


def _add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Benchmark suites and built-in demos."""
    parser.add_argument(
        "--benchmark",
        choices=[
            "mini-swe",
            "compaction-stress",
            "mcp-mode",
            "calculator",
            "all",
            "deepswe-mini",
            "terminal-bench-mini",
        ],
        default=None,
        help="Run a benchmark suite (e.g. 'mini-swe', 'compaction-stress', 'mcp-mode', 'deepswe-mini', 'terminal-bench-mini')",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Filter benchmark tasks by ID or comma-separated IDs (e.g. 'textual,termenv')",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            "Number of benchmark trials to run concurrently "
            f"(default: {get_default('benchmark_jobs')} or from config)"
        ),
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=None,
        help=(
            "Number of repeated attempts per benchmark task for pass@k / pass^k "
            f"(default: {get_default('benchmark_repeat')} or from config)"
        ),
    )
    parser.add_argument(
        "--demo",
        choices=["calculator", "greeting"],
        default=None,
        help="Run a built-in educational benchmark demo (runs sandboxed with evaluation)",
    )


def _add_sandbox_arguments(parser: argparse.ArgumentParser) -> None:
    """Docker isolation and the project-tool trust boundary."""
    parser.add_argument(
        "--docker",
        action="store_true",
        default=None,
        help="Execute actions inside an isolated Docker container sandbox (e.g. via OrbStack)",
    )
    parser.add_argument(
        "--docker-image",
        default=None,
        help="Docker image for container sandboxing (default: python:3.11 or from config)",
    )
    parser.add_argument(
        "--docker-network",
        default=None,
        help="Docker network mode for container execution (e.g. 'none' to block outbound network)",
    )
    parser.add_argument(
        "--no-network-tools",
        action="store_true",
        default=None,
        help="Disable outbound network tool plugins (such as web_fetch)",
    )
    parser.add_argument(
        "--no-tool-docs",
        action="store_true",
        default=None,
        help="Omit redundant prose tool descriptions from the system prompt when native tool schemas are used",
    )
    parser.add_argument(
        "--inspection-tools",
        action="store_true",
        default=None,
        help="Also expose read-only grep, glob, and git_read tools to the main agent",
    )
    parser.add_argument(
        "--trust-project-tools",
        action="store_true",
        default=None,
        help="Allow executing custom tool plugins defined in the project workspace (default: false)",
    )
    parser.add_argument(
        "--code-mode",
        action="store_true",
        default=None,
        help="Enable standalone Python Code Mode tool batching",
    )
    parser.add_argument(
        "--permission-mode",
        choices=["auto", "ask", "read-only"],
        default=None,
        help="Host execution permission mode: 'auto' (default), 'ask', or 'read-only'",
    )
    parser.add_argument(
        "--docker-memory",
        default=None,
        help="Optional Docker container memory limit (e.g. '2g', '512m')",
    )
    parser.add_argument(
        "--docker-cpus",
        type=float,
        default=None,
        help="Optional Docker container CPU limit (e.g. 2.0)",
    )
    parser.add_argument(
        "--docker-pids-limit",
        type=int,
        default=None,
        help="Optional Docker container PIDs limit (e.g. 256)",
    )


def _preparse_cli_paths(argv: list[str] | None) -> tuple[Path, Path, bool]:
    """Pre-parses ``-d/--dir``, ``--global-dir``, and ``--trust-project-tools`` for plugin CLI registration."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("-d", "--dir", default=".")
    pre.add_argument("--global-dir", default=None)
    pre.add_argument("--trust-project-tools", action="store_true", default=None)
    if argv is None:
        return Path(".").resolve(), get_default_global_dir(), False
    known, _ = pre.parse_known_args(argv)
    target_dir = Path(known.dir).resolve()
    global_dir = Path(known.global_dir).resolve() if known.global_dir else get_default_global_dir()
    layers = ConfigLayers.load(global_dir, target_dir)
    trust_project_tools, _ = resolve_project_tool_trust(known.trust_project_tools, layers)
    return target_dir, global_dir, trust_project_tools


def _build_arg_parser(argv: list[str] | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="microharness: Interactive AI coding agent microframework for existing projects or benchmarks.",
        usage="%(prog)s [instruction] [-d DIR] [--sandbox] [--batch] [--demo {calculator,greeting}] [options]",
        epilog=(
            "Commands: %(prog)s acp | %(prog)s plugin {install,list,enable,disable,update,remove} | "
            "%(prog)s auth {login,list,logout} | %(prog)s experiments {backfill,list,export}"
        ),
    )
    _add_run_arguments(parser)
    _add_model_arguments(parser)
    _add_benchmark_arguments(parser)
    _add_sandbox_arguments(parser)

    target_dir, global_dir, trust_project_tools = _preparse_cli_paths(argv)
    layers = ConfigLayers.load(global_dir, target_dir)
    enable_ep = bool(layers.merged.get("enable_entrypoint_plugins", False))
    plugins = discover_plugins(
        workspace=target_dir,
        global_dir=global_dir,
        enable_entrypoint_plugins=enable_ep,
    )
    plugin_group = parser.add_argument_group("Plugin Options")
    registered = register_plugin_cli_options(
        parser,
        {"sandbox": parser, "plugin": plugin_group},
        plugins,
        layers=layers,
        global_state=load_plugin_state(global_dir),
        project_state=load_plugin_state(target_dir / ".microharness"),
        trust_project_tools=trust_project_tools,
        enable_entrypoint_plugins=enable_ep,
    )
    parser.set_defaults(_plugin_cli_options=tuple(registered))
    return parser


def _matches_known_model(
    lowered: str,
    head: str,
    known: list[dict[str, Any]],
    providers: set[str],
) -> bool:
    names = {m["name"].lower() for m in known}
    ids = {m.get("model", "").lower() for m in known if m.get("model")}
    return (
        lowered in names
        or lowered in ids
        or lowered in providers
        or head in providers
        or PROVIDER_ALIASES.get(lowered) in providers
        or PROVIDER_ALIASES.get(head) in providers
    )


def _warn_unrecognized_model_flag(
    requested_model: str | None,
    config: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    *,
    model_providers: Sequence[Any] | None = None,
    global_dir: Path | None = None,
) -> None:
    """Warns when ``--model`` matches no configured alias, model id, or known provider."""
    if not requested_model:
        return
    try:
        providers = {name.lower() for name in registry}
        lowered = requested_model.strip().lower()
        head = lowered.split("/", 1)[0]
        known = get_available_models_from_config(config, registry)
        if _matches_known_model(lowered, head, known, providers):
            return
        if model_providers:
            known = get_available_models_from_config(
                config,
                registry,
                model_providers=model_providers,
                global_dir=global_dir,
            )
            if _matches_known_model(lowered, head, known, providers):
                return
        available = ", ".join(m["name"] for m in known) or "none configured"
        print(
            f"⚠️  Warning: --model '{requested_model}' does not match any configured "
            f"model or known provider. Available: {available}",
            file=sys.stderr,
        )
    except Exception:
        pass


def _startup_model_spec(
    args: argparse.Namespace,
    config: dict[str, Any],
    registry: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assembles the startup model spec from flags/env (config defaults stay fallbacks)."""
    spec: dict[str, Any] = {
        "model": args.model or os.getenv("MODEL_NAME"),
        "provider": args.provider,
        "endpoint": args.endpoint or os.getenv("MODEL_ENDPOINT"),
        "api_key": args.api_key or os.getenv("MODEL_API_KEY"),
        "headers": None,
    }
    if (
        args.model
        and spec["provider"] is None
        and spec["endpoint"] is None
        and registry is not None
    ):
        cfg_models = config.get("models")
        if not (isinstance(cfg_models, dict) and args.model in cfg_models):
            parsed = parse_model_spec(args.model, config, registry)
            if parsed.provider:
                spec["model"] = parsed.model
                spec["provider"] = parsed.provider
    return spec


def _resolve_model(
    args: argparse.Namespace,
    config: dict[str, Any],
    cache_ttl: str,
    reasoning_effort: str | None = None,
    global_dir: Path | None = None,
    target_dir: Path | None = None,
    registry: dict[str, dict[str, Any]] | None = None,
    model_providers: tuple[ModelProvider, ...] | list[ModelProvider] | None = None,
) -> Model:
    """Builds the startup model from CLI flags, environment, and the provider registry."""
    if registry is None:
        registry = load_provider_registry(
            global_dir=global_dir,
            project_dir=target_dir,
            inline_providers=config.get("providers"),
        )
    spec: dict[str, Any] = _startup_model_spec(args, config, registry)
    connection = resolve_connection(spec, config, registry, global_dir=global_dir)
    plugin_matched = any(
        isinstance(p, ModelProvider) and p.supports(connection) for p in (model_providers or ())
    )

    if connection.is_offline and not plugin_matched:
        print("🎓 Running with deterministic MockModel (offline, no endpoint configured).")
        print(
            "Tip: Add MODEL_ENDPOINT to .env, pass --endpoint, or "
            "configure ~/.microharness/config.json.\n"
        )
        return build_mock_agent_script()

    cache_label = cache_ttl.upper() if cache_ttl and cache_ttl.lower() != "off" else "OFF"
    reasoning_label = f", reasoning: {reasoning_effort.upper()}" if reasoning_effort else ""
    provider_label = f" [{connection.provider}]" if connection.provider else ""
    endpoint_label = connection.endpoint or "plugin"
    print(
        f"🔌 Connected to{provider_label}: {endpoint_label} "
        f"(model: {connection.model}, cache: {cache_label}{reasoning_label})"
    )

    _warn_unrecognized_model_flag(
        args.model,
        config,
        registry,
        model_providers=model_providers,
        global_dir=global_dir,
    )
    return build_model_from_spec(
        spec,
        config=config,
        registry=registry,
        cache_ttl=cache_ttl,
        reasoning_effort=reasoning_effort,
        global_dir=global_dir,
        model_providers=model_providers,
    )


def _resolve_cli_model_environment(
    args: argparse.Namespace,
    *,
    announce_preset: bool = True,
) -> tuple[
    Path,
    Path,
    AgentPreset | None,
    ConfigLayers,
    bool,
    dict[str, Any],
    PluginContribution,
    dict[str, dict[str, Any]],
]:
    """Resolves workspace, global_dir, preset, layered config, plugins, and provider registry."""
    target_dir = Path(args.dir).resolve()
    global_dir = Path(args.global_dir).resolve() if args.global_dir else get_default_global_dir()
    seed_user_providers(global_dir)

    raw_preset = getattr(args, "preset", None)
    preset: AgentPreset | None = None
    if raw_preset:
        try:
            preset = resolve_preset(raw_preset, workspace=target_dir, global_dir=global_dir)
        except (FileNotFoundError, ValueError) as exc:
            print(f"❌ {exc}", file=sys.stderr)
            sys.exit(1)
        if announce_preset:
            print(f"🤖 Agent Preset: {preset.name} ({preset.id}) [{preset.scope}]")

    layers = ConfigLayers.load(
        global_dir,
        target_dir,
        preset_config=preset.config if preset else None,
        preset_scope=preset.scope if preset else "global",
        inherit_global=preset.inherit_global if preset else True,
        inherit_project=preset.inherit_project if preset else True,
    )
    trust_project_tools, _ = resolve_project_tool_trust(
        getattr(args, "trust_project_tools", None), layers
    )
    plugin_args: dict[str, Any] = {}
    for opt in getattr(args, "_plugin_cli_options", ()):
        val = getattr(args, opt.dest, None)
        if isinstance(val, str):
            val = _normalize_optional_str(val)
        if val is not None:
            plugin_args[opt.config_key or opt.dest] = val

    model_contrib = _load_cli_model_plugins(
        layers,
        global_dir=global_dir,
        target_dir=target_dir,
        preset=preset,
        trust_project_tools=trust_project_tools,
        plugin_options=plugin_args,
    )
    plugin_provider_profiles = {k: dict(v) for k, v in model_contrib.provider_profiles.items()}
    registry = load_provider_registry(
        global_dir=global_dir,
        project_dir=target_dir,
        inline_providers=layers.merged.get("providers"),
        plugin_providers=plugin_provider_profiles,
    )
    return (
        target_dir,
        global_dir,
        preset,
        layers,
        trust_project_tools,
        plugin_args,
        model_contrib,
        registry,
    )


def _list_models_cli(args: argparse.Namespace) -> None:
    """Prints configured and plugin-discovered models for ``--list-models``."""
    from core.interactive import render_model_lines

    (
        _target_dir,
        global_dir,
        _preset,
        layers,
        _trust_project_tools,
        _plugin_args,
        model_contrib,
        registry,
    ) = _resolve_cli_model_environment(args, announce_preset=False)
    config = layers.merged
    model_providers = tuple(model_contrib.model_providers)
    models = get_available_models_from_config(
        config,
        registry,
        model_providers=model_providers,
        global_dir=global_dir,
    )
    active_spec = str(
        getattr(args, "model", None) or os.getenv("MODEL_NAME") or config.get("model") or ""
    )
    print("Available Models:")
    for line in render_model_lines(models, active_spec):
        print(line)


def _resolve_cli_context(args: argparse.Namespace) -> CliContext:
    """Resolves directories, configuration layers, and the model, in precedence order."""
    (
        target_dir,
        global_dir,
        preset,
        layers,
        trust_project_tools,
        plugin_args,
        model_contrib,
        registry,
    ) = _resolve_cli_model_environment(args, announce_preset=True)
    config = layers.merged

    configured_runs_dir = args.runs_dir or config.get("runs_dir")
    runs_dir = (
        Path(configured_runs_dir).resolve()
        if configured_runs_dir
        else (global_dir / "runs").resolve()
    )

    cache_ttl = _resolve_cache_ttl(args, config)
    reasoning_effort = _resolve_reasoning_effort(args, config)

    docker_network = _normalize_optional_str(
        getattr(args, "docker_network", None)
    ) or _normalize_optional_str(config.get("docker_network"))
    allow_network_tools: bool | None = False if getattr(args, "no_network_tools", None) else None
    enable_code_mode: bool | None = True if getattr(args, "code_mode", None) else None

    plugin_provider_profiles = {k: dict(v) for k, v in model_contrib.provider_profiles.items()}
    model_providers = tuple(model_contrib.model_providers)
    auth_flows = tuple(model_contrib.auth_flows)
    include_tool_docs: bool | None = False if getattr(args, "no_tool_docs", None) else None
    include_inspection_tools: bool | None = (
        True if getattr(args, "inspection_tools", None) else None
    )
    raw_bash_timeout = getattr(args, "bash_timeout", None)
    bash_timeout = (
        float(raw_bash_timeout)
        if raw_bash_timeout is not None
        else (float(config["bash_timeout"]) if config.get("bash_timeout") is not None else None)
    )
    permission_mode = _normalize_optional_str(
        getattr(args, "permission_mode", None)
    ) or _normalize_optional_str(config.get("permission_mode"))
    docker_memory = _normalize_optional_str(
        getattr(args, "docker_memory", None)
    ) or _normalize_optional_str(config.get("docker_memory"))
    raw_cpus = getattr(args, "docker_cpus", None)
    docker_cpus = float(raw_cpus) if raw_cpus is not None else None
    raw_pids = getattr(args, "docker_pids_limit", None)
    docker_pids_limit = int(raw_pids) if raw_pids is not None else None
    raw_max_cost = getattr(args, "max_cost", None)
    max_cost_usd = _parse_optional_positive_number(
        raw_max_cost if raw_max_cost is not None else config.get("max_cost_usd"),
        "max_cost_usd",
        as_float=True,
        default=get_default("max_cost_usd"),
        treat_empty_as_default=True,
    )
    raw_max_comp = getattr(args, "max_completion_tokens", None)
    max_completion_tokens = _parse_optional_positive_number(
        raw_max_comp if raw_max_comp is not None else config.get("max_completion_tokens"),
        "max_completion_tokens",
        default=get_default("max_completion_tokens"),
        treat_empty_as_default=True,
    )
    return CliContext(
        args=args,
        config=config,
        target_dir=target_dir,
        global_dir=global_dir,
        runs_dir=runs_dir,
        model=_resolve_model(
            args,
            config,
            cache_ttl,
            reasoning_effort,
            global_dir=global_dir,
            target_dir=target_dir,
            registry=registry,
            model_providers=model_providers,
        ),
        cache_ttl=cache_ttl,
        reasoning_effort=reasoning_effort,
        use_docker=args.docker if args.docker is not None else bool(config.get("docker", False)),
        docker_image=args.docker_image or config.get("docker_image", "python:3.11"),
        docker_network=docker_network,
        allow_network_tools=allow_network_tools,
        include_tool_docs=include_tool_docs,
        checkpoint_workspace_snapshot=getattr(args, "checkpoint_workspace_snapshot", None),
        include_inspection_tools=include_inspection_tools,
        bash_timeout=bash_timeout,
        trust_project_tools=trust_project_tools,
        enable_code_mode=enable_code_mode,
        plugin_args=plugin_args,
        model_spec=_startup_model_spec(args, config, registry),
        permission_mode=permission_mode,
        docker_memory=docker_memory,
        docker_cpus=docker_cpus,
        docker_pids_limit=docker_pids_limit,
        preset=preset,
        stream=getattr(args, "stream", None),
        finish_verification_gate=getattr(args, "finish_gate", None),
        finish_gate_require_unfiltered=getattr(args, "finish_gate_require_unfiltered", None),
        finish_review_gate=getattr(args, "finish_review_gate", None),
        finish_review_gate_model=getattr(args, "finish_review_gate_model", None),
        finish_review_gate_effort=getattr(args, "finish_review_gate_effort", None),
        finish_review_gate_max_cost_usd=getattr(args, "finish_review_gate_max_cost_usd", None),
        max_cost_usd=max_cost_usd,
        max_completion_tokens=max_completion_tokens,
        model_providers=model_providers,
        auth_flows=auth_flows,
        plugin_provider_profiles=plugin_provider_profiles,
    )


def _resolve_cache_ttl(args: argparse.Namespace, config: dict[str, Any]) -> str:
    """Prompt cache duration: flag, then environment, then config."""
    return args.cache_ttl or os.getenv("CACHE_TTL") or config.get("cache_ttl", "5m")


def _resolve_reasoning_effort(args: argparse.Namespace, config: dict[str, Any]) -> str | None:
    """Reasoning effort: flag, then either environment variable, then either config key."""
    return (
        args.reasoning
        or os.getenv("REASONING_EFFORT")
        or os.getenv("MODEL_REASONING_EFFORT")
        or config.get("reasoning_effort")
        or config.get("reasoning")
    )


def _load_cli_images(raw_paths: list[str] | None) -> list[ContentPart]:
    """Reads and validates ``--image`` CLI file paths, exiting cleanly on invalid input."""
    if not raw_paths:
        return []
    loaded: list[ContentPart] = []
    for raw_path in raw_paths:
        try:
            loaded.append(load_image_file(raw_path))
        except Exception as exc:
            print(f"❌ Failed to load --image '{raw_path}': {exc}", file=sys.stderr)
            sys.exit(1)
    return loaded


def _run_single_task(context: CliContext, parser: argparse.ArgumentParser) -> None:
    """One-shot batch mode: run the instruction and print the summary."""
    args = context.args
    assert args is not None
    if not args.instruction:
        parser.error("--batch requires an instruction argument.")
    images = _load_cli_images(getattr(args, "images", None))
    configured_max_steps = context.config.get("max_steps")
    task = Task(
        id="user_task",
        instruction=args.instruction.strip(),
        images=images,
        max_steps=args.max_steps or (int(configured_max_steps) if configured_max_steps else 15),
        timeout_seconds=args.timeout or 60.0,
        require_finish_tool=_task_requires_finish_tool(context),
        max_cost_usd=context.max_cost_usd,
    )
    harness = context.harness(sandbox=bool(args.sandbox or context.config.get("sandbox", False)))
    _print_run_summary(harness.run(task))


def _run_review_variants_cli(args: Any, context: CliContext) -> None:
    """Checkpoint mode: launch standalone `review-fix` variants from a finished run.

    The finished run's ``trace.json`` (original instruction) + ``patch.diff``
    (the parent's result) are the checkpoint; each ``--reviewer-model``
    variant runs in a fresh copy of ``--dir`` with that patch applied, so
    the parent implementation is never re-run and variants never see each
    other's edits.
    """
    from core.config import normalize_reasoning_effort
    from core.review_runner import (
        load_run_checkpoint,
        make_env_tool_factory,
        run_review_fix_variants,
    )

    run_dir = Path(args.review_from_run).resolve()
    harbor_image: str | None = None
    harbor_workdir: str | None = None
    harbor_network: str | None = None
    if getattr(args, "harbor_task", None):
        from benchmarks.harbor import load_harbor_task

        try:
            harbor_task, _evaluator = load_harbor_task(Path(args.harbor_task))
        except (FileNotFoundError, ValueError) as exc:
            print(f"❌ {exc}", file=sys.stderr)
            sys.exit(1)
        harbor_image = harbor_task.docker_image
        harbor_workdir = harbor_task.init_workdir
        harbor_network = harbor_task.docker_network
    try:
        checkpoint = load_run_checkpoint(run_dir)
        if harbor_image is not None and checkpoint.task_id != harbor_task.id:  # type: ignore[possibly-undefined]
            print(
                f"❌ Harbor task id mismatch: checkpoint is '{checkpoint.task_id}', "
                f"Harbor task is '{harbor_task.id}'.",
                file=sys.stderr,
            )
            sys.exit(1)
        effort = normalize_reasoning_effort(args.reviewer_effort)
        if (
            args.reviewer_effort is not None
            and effort is None
            and str(args.reviewer_effort).strip().lower() not in ("off", "none", "")
        ):
            effort = str(args.reviewer_effort).strip().lower()
    except ValueError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.reviewer_out).resolve() if args.reviewer_out else run_dir / "reviews"
    ignore_paths = [out_dir, run_dir, Path(context.runs_dir).resolve()]

    def _harness_factory(workspace_copy: Path, logs_dir: Path) -> Any:
        return Harness(
            model=context.model,
            workspace_dir=workspace_copy,
            global_dir=context.global_dir,
            runs_dir=logs_dir.parent / "runs",
            sandbox=False,
            verbose=False,
            finish_review_gate_max_cost_usd=args.reviewer_max_cost_usd,
        )

    try:
        results = run_review_fix_variants(
            base_workspace=context.target_dir or Path.cwd(),
            checkpoint=checkpoint,
            models=list(args.reviewer_model or []),
            effort=effort,
            max_cost_usd=args.reviewer_max_cost_usd,
            max_steps=args.reviewer_max_steps,
            out_dir=out_dir,
            tool_factory=make_env_tool_factory(
                harness_factory=_harness_factory,
                checkpoint=checkpoint,
                docker_image=harbor_image,
                init_workdir=harbor_workdir,
                docker_network=harbor_network,
            ),
            ignore_paths=ignore_paths,
            docker_image=harbor_image,
            init_workdir=harbor_workdir,
            docker_network=harbor_network,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"❌ {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Checkpoint task: {checkpoint.task_id} (from {run_dir})")
    failed = False
    for result in results:
        failed = failed or result.exit_code != 0
        cost = f"${result.cost_usd:.4f}" if result.cost_usd is not None else "cost unknown"
        patch_note = (
            f"patch={result.review_dir / 'patch.diff'}" if result.patch_diff else "patch=none"
        )
        print(
            f"- {result.model}: VERDICT: {result.verdict} (exit {result.exit_code}, {cost}, {patch_note})"
        )
    print(f"Summary: {out_dir / 'summary.json'}")
    if failed:
        sys.exit(1)


def _context_for_variant_model(
    args: argparse.Namespace,
    base_context: CliContext,
    variant_model: str,
) -> CliContext:
    variant_args = argparse.Namespace(**vars(args))
    variant_args.model = variant_model
    registry = load_provider_registry(
        global_dir=base_context.global_dir,
        project_dir=base_context.target_dir,
        inline_providers=base_context.config.get("providers"),
        plugin_providers=base_context.plugin_provider_profiles,
    )
    model_obj = _resolve_model(
        variant_args,
        base_context.config,
        base_context.cache_ttl,
        base_context.reasoning_effort,
        global_dir=base_context.global_dir,
        target_dir=base_context.target_dir,
        registry=registry,
        model_providers=base_context.model_providers,
    )
    model_spec = _startup_model_spec(variant_args, base_context.config, registry)
    return replace(base_context, args=variant_args, model=model_obj, model_spec=model_spec)


def _run_from_checkpoint_cli(
    args: argparse.Namespace,
    context: CliContext,
    parser: argparse.ArgumentParser,
) -> None:
    """Generalized checkpoint replay & branching from a single run or suite directory."""
    run_from_checkpoint_cli(
        args,
        context,
        parser,
        variant_context_builder=_context_for_variant_model,
    )


def _run_deepswe_mini(context: CliContext) -> None:
    """Runs the DeepSWE-mini suite, preserving ``main._resolve_deepswe_dataset`` patchability."""
    _benchmarks_run_deepswe_mini(context, dataset_resolver=_resolve_deepswe_dataset)


BENCHMARK_RUNNERS: dict[str, Callable[[CliContext], None]] = {
    **_BENCHMARKS_RUNNERS,
    "deepswe-mini": _run_deepswe_mini,
}


def _dispatch_benchmark(context: CliContext) -> bool:
    """Runs the requested benchmark suite or demo. Returns False when none was requested."""
    return dispatch_benchmark(context, runners=BENCHMARK_RUNNERS)


def _run_acp_cli(
    args: argparse.Namespace,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Starts the ACP stdio JSON-RPC 2.0 server, routing all diagnostics to stderr."""
    serve_acp(
        args,
        context_resolver=_resolve_cli_context,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
    )


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    subcommand_handlers: dict[str, Callable[[Sequence[str]], int]] = {
        "plugin": _run_plugin_cli,
        "auth": _run_auth_cli,
        "experiments": _run_experiments_cli,
    }
    if raw_argv and raw_argv[0] in subcommand_handlers:
        exit_code = subcommand_handlers[raw_argv[0]](raw_argv[1:])
        if exit_code != 0:
            sys.exit(exit_code)
        return

    acp_subcommand = bool(raw_argv and raw_argv[0] == "acp")
    effective_argv = raw_argv[1:] if acp_subcommand else raw_argv
    is_help = any(flag in effective_argv for flag in ("-h", "--help"))
    is_acp = acp_subcommand or ("--acp" in effective_argv)

    if is_acp and not is_help:
        exit_code = run_acp_cli(
            effective_argv,
            parser_factory=_build_arg_parser,
            context_resolver=_resolve_cli_context,
        )
        if exit_code != 0:
            sys.exit(exit_code)
        return

    parser = _build_arg_parser(effective_argv)
    args = parser.parse_args(effective_argv)
    if getattr(args, "list_presets", False):
        target_dir = Path(args.dir).resolve()
        global_dir = (
            Path(args.global_dir).resolve() if args.global_dir else get_default_global_dir()
        )
        presets = discover_presets(workspace=target_dir, global_dir=global_dir)
        print(format_preset_listing(presets))
        return
    if getattr(args, "list_models", False):
        _list_models_cli(args)
        return
    context = _resolve_cli_context(args)

    if getattr(args, "from_run", None):
        _run_from_checkpoint_cli(args, context, parser)
        return

    if _dispatch_benchmark(context):
        return

    if getattr(args, "review_from_run", None):
        _run_review_variants_cli(args, context)
        return

    if args.batch:
        _run_single_task(context, parser)
        return

    if not sys.stdin.isatty():
        print(
            "❌ Interactive TUI requires a terminal. Use --batch for scripted/headless execution.",
            file=sys.stderr,
        )
        sys.exit(1)

    from core.model import HttpChatModel

    conn = (
        Connection(
            endpoint=context.model.endpoint,
            provider=getattr(context.model, "provider", None),
            api_key=context.model.api_key,
            model=getattr(context.model, "model", "unknown"),
            auth_scheme=getattr(context.model, "auth_scheme", "bearer") or "bearer",
            auth_options=dict(getattr(context.model, "auth_options", None) or {}),
            auth_error=getattr(context.model, "auth_error", None),
            auth_record=get_auth_record(
                context.global_dir,
                getattr(context.model, "provider", None),
                aliases=PROVIDER_ALIASES,
            ),
        )
        if isinstance(context.model, HttpChatModel)
        else Connection(model="offline")
    )

    if isinstance(context.model, MockModel) or conn.missing_credentials:
        reason = (
            f"No API key configured for model '{conn.model}'."
            if conn.missing_credentials
            else "No API key or model endpoint configured."
        )
        print(
            f"❌ {reason}\n\n"
            "To configure a provider, choose one of:\n"
            "  1. Run `microharness auth login [provider]` (or `/login` inside a session)\n"
            "  2. Add credentials to .env (e.g. GEMINI_API_KEY=..., OPENROUTER_API_KEY=..., AI_GATEWAY_API_KEY=...)\n"
            "  3. Pass CLI flags: --provider <name> --api-key <key>\n"
            "  4. Use a local provider: --provider lmstudio (or ollama, vllm, llamacpp)\n"
            "  5. Configure ~/.microharness/config.json with default_model and providers.\n\n"
            "Tip: Run with --demo calculator to test offline without API credentials.\n",
            file=sys.stderr,
        )
        sys.exit(1)

    sandbox = args.sandbox or bool(context.config.get("sandbox", False))
    harness = Harness(
        model=context.model,
        workspace_dir=context.target_dir,
        global_dir=context.global_dir,
        runs_dir=context.runs_dir,
        sandbox=sandbox,
        docker=context.use_docker,
        docker_image=context.docker_image,
        docker_network=context.docker_network,
        allow_network_tools=context.allow_network_tools,
        bash_timeout=context.bash_timeout,
        cache_ttl=context.cache_ttl,
        reasoning_effort=context.reasoning_effort,
        trust_project_tools=context.trust_project_tools,
        enable_code_mode=context.enable_code_mode,
        plugin_options=context.plugin_args,
        model_providers=context.model_providers,
        auth_flows=context.auth_flows,
        plugin_provider_profiles=context.plugin_provider_profiles,
        permission_mode=context.permission_mode,
        docker_memory=context.docker_memory,
        docker_cpus=context.docker_cpus,
        docker_pids_limit=context.docker_pids_limit,
        preset=context.preset,
        stream=context.stream,
        require_finish_tool=False,
        guard_incomplete_turns=_interactive_guards_incomplete_turns(context),
        finish_verification_gate=context.finish_verification_gate,
        finish_gate_require_unfiltered=context.finish_gate_require_unfiltered,
        finish_review_gate=context.finish_review_gate,
        finish_review_gate_model=context.finish_review_gate_model,
        finish_review_gate_effort=context.finish_review_gate_effort,
        finish_review_gate_max_cost_usd=context.finish_review_gate_max_cost_usd,
        max_cost_usd=context.max_cost_usd,
        verbose=True,
    )
    if context.model_spec is not None:
        harness.apply_model_context_tokens(context.model_spec)

    initial_images = _load_cli_images(getattr(args, "images", None))
    harness.run_tui(
        initial_instruction=args.instruction,
        resume=args.resume,
        initial_images=initial_images or None,
    )


if __name__ == "__main__":
    main()
