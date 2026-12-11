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
import getpass
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from core.auth import load_auth_plugins
from core.auth_store import get_auth_record, get_auth_store_path
from core.config import (
    ConfigLayers,
    _parse_optional_positive_number,
    normalize_escalate_model,
    normalize_escalate_on,
    normalize_reasoning_effort,
    resolve_project_tool_trust,
)
from core.defaults import get_default
from core.evaluator import CommandTestEvaluator, Evaluator, FileContentEvaluator
from core.harness import Harness, get_default_global_dir
from core.model import (
    ContextWindowAwareModel,
    MockModel,
    Model,
    ResettableModel,
    seed_user_providers,
)
from core.plugins import (
    PluginContribution,
    discover_plugins,
    format_plugin_listing,
    install_plugin,
    list_plugin_statuses,
    load_model_plugins,
    load_plugin_state,
    register_plugin_cli_options,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)
from core.presets import (
    AgentPreset,
    discover_presets,
    format_preset_listing,
    resolve_preset,
    resolve_preset_context_cap,
)
from core.protocols import AuthFlowProvider, ModelProvider
from core.providers import (
    PROVIDER_ALIASES,
    Connection,
    build_model_from_spec,
    format_provider_auth_line,
    get_available_models_from_config,
    inspect_provider_auth_statuses,
    load_provider_registry,
    login_provider_credential,
    login_provider_with_flow,
    logout_provider_credential,
    parse_model_spec,
    resolve_auth_flow,
    resolve_auth_provider,
    resolve_connection,
    resolve_model_context_tokens,
)
from core.types import ContentPart, RunResult, Task, ToolCall, load_image_file
from core.usage import coerce_reported_cost, extract_reported_cost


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
        help="Provider preset (e.g. 'google-ai-studio', 'openrouter', 'vercel', 'openai', 'anthropic', 'deepseek', 'ollama', 'groq', or custom from providers.json)",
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
        "--escalate-model",
        default=None,
        help="Model identifier or alias for task-boundary Attempt 2 escalation on failure",
    )
    parser.add_argument(
        "--escalate-reasoning-effort",
        default=None,
        help="Reasoning effort level for escalated Attempt 2 ('low', 'medium', 'high', 'xhigh', 'max', numeric budget, or 'off')",
    )
    parser.add_argument(
        "--escalate-on",
        action="append",
        default=None,
        help="Failure trigger(s) for task-boundary escalation (repeatable or comma-separated; e.g. 'doom_loop,max_steps,runaway_generation,finish_gate_blocked,eval_failed')",
    )
    parser.add_argument(
        "--escalate-clean-workspace",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reset workspace to pre-task state before Attempt 2 (--escalate-clean-workspace / --no-escalate-clean-workspace; default: false)",
    )


def _add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Benchmark suites and built-in demos."""
    parser.add_argument(
        "--benchmark",
        choices=["mini-swe", "compaction-stress", "calculator", "all", "deepswe-mini"],
        default=None,
        help="Run a benchmark suite (e.g. 'mini-swe', 'compaction-stress', 'deepswe-mini')",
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
    """Warns when ``--model`` matches no configured alias, model id, or known provider.

    A mismatch is almost always a typo, but the flag stays a usable escape hatch
    for endpoints the registry does not know yet, so this warns instead of
    refusing and surfaces the problem here rather than as an opaque HTTP error.
    """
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


def _load_cli_model_plugins(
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
    """Builds the startup model from CLI flags, environment, and the provider registry.

    Flag precedence (flag > environment > config file) is applied when the spec is
    assembled here; the registry itself only ever fills in what is still missing.
    """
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


def _print_run_summary(result: RunResult) -> None:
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
    max_cost_usd: float | None = None
    max_completion_tokens: int | None = None
    escalate_model: str | dict[str, Any] | None = None
    escalate_reasoning_effort: str | None = None
    escalate_on: tuple[str, ...] | None = None
    escalate_clean_workspace: bool | None = None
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
        )
        if self.model_spec is not None:
            harness.apply_model_context_tokens(self.model_spec)
        return harness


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


def _task_requires_finish_tool(context: CliContext) -> bool:
    """Requires explicit finish-tool termination in autonomous runs for real models."""
    return not isinstance(context.model, MockModel)


def _benchmark_metadata(
    context: CliContext,
    *,
    docker: bool | None = None,
) -> dict[str, Any]:
    """The model/version/limits summary recorded alongside a benchmark's scorecard."""
    from datetime import datetime, timezone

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
    task_filter = _normalize_optional_str(getattr(context.args, "task", None))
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
        "subagents": collect_subagents_summary(
            global_dir=context.global_dir,
            target_dir=context.target_dir,
            preset=context.preset,
        ),
    }
    if context.escalate_model is not None or context.escalate_reasoning_effort is not None:
        meta["escalate_model"] = context.escalate_model
        meta["escalate_reasoning_effort"] = context.escalate_reasoning_effort
        if context.escalate_on is not None:
            meta["escalate_on"] = list(context.escalate_on)
        if context.escalate_clean_workspace is not None:
            meta["escalate_clean_workspace"] = context.escalate_clean_workspace
    return meta


def _resolve_deepswe_dataset(target_dir: Path) -> Path | None:
    """Locates the DeepSWE task directory, preferring one inside the target project."""
    candidate = target_dir / "datasets" / "deep-swe" / "tasks"
    if not candidate.is_dir():
        candidate = Path("datasets/deep-swe/tasks").resolve()
    return candidate if candidate.is_dir() else None


def _normalize_optional_str(value: Any) -> str | None:
    """Strips optional string inputs and turns empty/whitespace strings into None."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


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


def _make_benchmark_harness_factory(
    context: CliContext,
    *,
    jobs: int,
) -> Callable[[Evaluator], Harness]:
    if jobs > 1:
        if context.model_spec is None:
            print(
                "⚠️ Warning: Model isolation requires model_spec; sharing context.model across concurrent workers.",
                file=sys.stderr,
            )
        return lambda evaluator: context.harness(
            evaluator,
            include_workspace=False,
            isolate_model=True,
            verbose_override=False,
        )
    return lambda evaluator: context.harness(evaluator, include_workspace=False)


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

    require_finish = _task_requires_finish_tool(context)
    explicit_docker_net = _normalize_optional_str(getattr(args, "docker_network", None))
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


def _run_deepswe_mini(context: CliContext) -> None:
    """Runs the DeepSWE-mini suite from the on-disk dataset."""
    from benchmarks.experiments import CsvExperimentTracker
    from benchmarks.harbor import get_deepswe_mini_suite
    from benchmarks.runner import run_benchmark_suite

    assert context.args is not None
    args = context.args
    jobs, repeat = _resolve_benchmark_jobs_and_repeat(context)
    dataset_dir = _resolve_deepswe_dataset(context.target_dir or Path.cwd())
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

    require_finish = _task_requires_finish_tool(context)
    explicit_docker_net = _normalize_optional_str(getattr(args, "docker_network", None))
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


def _run_demo(context: CliContext, name: str) -> None:
    """Runs one of the built-in single-task demos."""
    task, evaluator = create_calculator_demo() if name == "calculator" else create_greeting_demo()
    if _task_requires_finish_tool(context):
        task.require_finish_tool = True
    _print_run_summary(context.harness(evaluator, include_workspace=False).run(task))


BENCHMARK_RUNNERS: dict[str, Callable[[CliContext], None]] = {
    "mini-swe": _run_mini_swe,
    "compaction-stress": _run_compaction_stress,
    "all": _run_mini_swe,
    "deepswe-mini": _run_deepswe_mini,
    "calculator": lambda ctx: _run_demo(ctx, "calculator"),
    "greeting": lambda ctx: _run_demo(ctx, "greeting"),
}


def _dispatch_benchmark(context: CliContext) -> bool:
    """Runs the requested benchmark suite or demo. Returns False when none was requested."""
    assert context.args is not None
    choice = context.args.benchmark or context.args.demo
    runner = BENCHMARK_RUNNERS.get(choice) if choice else None
    if runner is None:
        return False
    runner(context)
    return True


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
    """Resolves directories, configuration layers, and the model, in precedence order.

    Explicit flags beat environment variables, which beat the project config file,
    which beats the user's global config file. The harness re-applies the same
    cascade to its own settings, so this only has to resolve what the CLI needs.
    """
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
    raw_esc_model = getattr(args, "escalate_model", None)
    escalate_model = normalize_escalate_model(
        raw_esc_model if raw_esc_model is not None else config.get("escalate_model")
    )
    raw_esc_effort = getattr(args, "escalate_reasoning_effort", None)
    escalate_reasoning_effort = normalize_reasoning_effort(
        raw_esc_effort if raw_esc_effort is not None else config.get("escalate_reasoning_effort")
    )
    raw_esc_on = getattr(args, "escalate_on", None)
    if raw_esc_on is not None:
        flat_esc_on: list[str] = []
        for entry in raw_esc_on:
            for part in str(entry).split(","):
                cleaned = part.strip()
                if cleaned:
                    flat_esc_on.append(cleaned)
        escalate_on: tuple[str, ...] | None = normalize_escalate_on(flat_esc_on)
    elif "escalate_on" in config and config["escalate_on"] is not None:
        escalate_on = normalize_escalate_on(config["escalate_on"])
    else:
        escalate_on = None
    raw_esc_clean = getattr(args, "escalate_clean_workspace", None)
    escalate_clean_workspace: bool | None = (
        bool(raw_esc_clean)
        if raw_esc_clean is not None
        else (
            bool(config["escalate_clean_workspace"])
            if config.get("escalate_clean_workspace") is not None
            else None
        )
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
        max_cost_usd=max_cost_usd,
        max_completion_tokens=max_completion_tokens,
        escalate_model=escalate_model,
        escalate_reasoning_effort=escalate_reasoning_effort,
        escalate_on=escalate_on,
        escalate_clean_workspace=escalate_clean_workspace,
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


def _build_auth_arg_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--global-dir",
        default=argparse.SUPPRESS,
        help="Global configuration and credentials directory (default: ~/.microharness)",
    )
    common.add_argument(
        "-d",
        "--dir",
        default=argparse.SUPPRESS,
        help="Target project directory for project providers.json (default: '.')",
    )

    parser = argparse.ArgumentParser(
        prog="microharness auth",
        description="Manage global per-provider API credentials in ~/.microharness/auth.json.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="auth_command", metavar="command")

    login_parser = subparsers.add_parser(
        "login",
        parents=[common],
        help="Store or update an API key for a provider in auth.json",
    )
    login_parser.add_argument(
        "provider",
        nargs="?",
        default=None,
        help="Provider name or alias (e.g. openrouter, vercel, google-ai-studio, openai, anthropic)",
    )

    subparsers.add_parser(
        "list",
        parents=[common],
        help="List providers and credential status/source without revealing secrets",
    )

    logout_parser = subparsers.add_parser(
        "logout",
        parents=[common],
        help="Remove stored credentials for a provider from auth.json",
    )
    logout_parser.add_argument(
        "provider",
        help="Provider name or alias to remove from auth.json",
    )
    return parser


def _auth_login(
    provider_arg: str | None,
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    auth_flows: tuple[AuthFlowProvider, ...] | list[AuthFlowProvider] | None = None,
) -> int:
    statuses = inspect_provider_auth_statuses(registry, config, global_dir, auth_flows=auth_flows)
    if not provider_arg:
        print("Available providers:")
        for index, entry in enumerate(statuses, start=1):
            print(format_provider_auth_line(entry, index=index))
        try:
            chosen = input("Select provider (name or number): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted.", file=sys.stderr)
            return 1
        if not chosen:
            print("❌ Aborted: no provider selected.", file=sys.stderr)
            return 1
        provider_arg = chosen

    ok, canonical, error = resolve_auth_provider(
        provider_arg,
        registry,
        config,
        global_dir,
        statuses=statuses,
        auth_flows=auth_flows,
    )
    if not ok:
        print(f"❌ {error}", file=sys.stderr)
        return 1

    flow = resolve_auth_flow(canonical, auth_flows)
    if flow is not None:
        saved, _, message = login_provider_with_flow(
            canonical,
            flow,
            registry=registry,
            config=config,
            global_dir=global_dir,
            prompt_fn=input,
            secret_fn=getpass.getpass,
        )
        if not saved:
            print(f"❌ {message}", file=sys.stderr)
            return 1
        print(f"✅ {message}")
        return 0

    try:
        api_key = getpass.getpass(f"API key for {canonical}: ")
    except (EOFError, KeyboardInterrupt):
        print("\nAborted.", file=sys.stderr)
        return 1

    saved, _, message = login_provider_credential(
        canonical,
        api_key,
        registry=registry,
        config=config,
        global_dir=global_dir,
    )
    if not saved:
        print(f"❌ {message}", file=sys.stderr)
        return 1
    print(f"✅ {message}")
    return 0


def _auth_list(
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any],
    *,
    auth_flows: tuple[AuthFlowProvider, ...] | list[AuthFlowProvider] | None = None,
) -> int:
    auth_path = get_auth_store_path(global_dir)
    exists_label = "exists" if auth_path and auth_path.is_file() else "not created yet"
    print(f"Credential store: {auth_path} ({exists_label})")
    for entry in inspect_provider_auth_statuses(
        registry, config, global_dir, auth_flows=auth_flows
    ):
        print(format_provider_auth_line(entry))
    return 0


def _auth_logout(
    provider_arg: str,
    global_dir: Path,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> int:
    ok, removed, _, message = logout_provider_credential(
        provider_arg,
        registry=registry,
        config=config,
        global_dir=global_dir,
    )
    if not ok:
        print(f"❌ {message}", file=sys.stderr)
        return 1
    prefix = "✅" if removed else "ℹ️ "
    print(f"{prefix} {message}")
    return 0


def _run_auth_cli(argv: list[str]) -> int:
    parser = _build_auth_arg_parser()
    args = parser.parse_args(argv)
    if not args.auth_command:
        parser.print_help()
        return 0

    raw_global = getattr(args, "global_dir", None)
    raw_dir = getattr(args, "dir", ".")
    global_dir = Path(raw_global).resolve() if raw_global else get_default_global_dir()
    target_dir = Path(raw_dir).resolve()

    layers = ConfigLayers.load(global_dir, target_dir)
    config = layers.merged
    trust_project_tools, _ = resolve_project_tool_trust(
        getattr(args, "trust_project_tools", None), layers
    )
    model_contrib = _load_cli_model_plugins(
        layers,
        global_dir=global_dir,
        target_dir=target_dir,
        trust_project_tools=trust_project_tools,
    )
    registry = load_provider_registry(
        global_dir=global_dir,
        project_dir=target_dir,
        inline_providers=config.get("providers"),
        plugin_providers=model_contrib.provider_profiles,
    )
    auth_flows = tuple(model_contrib.auth_flows)

    if args.auth_command == "login":
        return _auth_login(args.provider, global_dir, registry, config, auth_flows=auth_flows)
    if args.auth_command == "list":
        return _auth_list(global_dir, registry, config, auth_flows=auth_flows)
    if args.auth_command == "logout":
        return _auth_logout(args.provider, global_dir, registry, config)
    parser.print_help()
    return 1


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


def _run_experiments_cli(argv: list[str]) -> int:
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
    args = parser.parse_args(argv)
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
        try:
            runs, task_rows = resolve_export_data(
                tracker.runs_csv_path,
                tracker.tasks_csv_path,
                suite=args.suite,
                run_names=args.runs,
                min_tasks=args.min_tasks,
                limit=args.limit,
                include_tasks=not args.no_tasks,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        rendered = format_experiments_markdown(
            runs,
            task_rows,
            include_tasks=not args.no_tasks,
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
                svg_content = format_experiments_svg(runs, title=args.svg_title)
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


def _build_plugin_arg_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--global-dir",
        default=argparse.SUPPRESS,
        help="Global configuration and plugins directory (default: ~/.microharness)",
    )
    common.add_argument(
        "-d",
        "--dir",
        default=argparse.SUPPRESS,
        help="Target project directory (default: '.')",
    )

    parser = argparse.ArgumentParser(
        prog="microharness plugin",
        description="Install, list, enable, disable, update, or remove plugins.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="plugin_command", metavar="command")

    list_parser = subparsers.add_parser(
        "list",
        aliases=["ls"],
        parents=[common],
        help="List discovered plugins and their status",
    )
    list_parser.add_argument(
        "--trust-project-tools",
        action="store_true",
        default=None,
        help="Treat project plugins as trusted when reporting status",
    )
    list_parser.add_argument(
        "--json",
        action="store_true",
        help="Output plugin status list as JSON",
    )

    install_parser = subparsers.add_parser(
        "install",
        parents=[common],
        help="Install a plugin from a git URL or local directory",
    )
    install_parser.add_argument("source", help="Git URL or local plugin directory path")
    install_parser.add_argument("--name", default=None, help="Override installed plugin ID")
    install_parser.add_argument("--ref", default=None, help="Git branch or tag to install")
    install_parser.add_argument(
        "--project",
        action="store_true",
        help="Install into <workspace>/.microharness/plugins instead of ~/.microharness/plugins",
    )
    install_parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing plugin with the same name",
    )

    enable_parser = subparsers.add_parser(
        "enable",
        parents=[common],
        help="Enable a discovered plugin",
    )
    enable_parser.add_argument("name", help="Plugin ID to enable")
    enable_parser.add_argument(
        "--project",
        action="store_true",
        help="Persist state in <workspace>/.microharness/plugins.json",
    )

    disable_parser = subparsers.add_parser(
        "disable",
        parents=[common],
        help="Disable a discovered plugin",
    )
    disable_parser.add_argument("name", help="Plugin ID to disable")
    disable_parser.add_argument(
        "--project",
        action="store_true",
        help="Persist state in <workspace>/.microharness/plugins.json",
    )

    update_parser = subparsers.add_parser(
        "update",
        parents=[common],
        help="Update installed plugin(s) from their recorded source",
    )
    update_parser.add_argument("name", nargs="?", default=None, help="Plugin ID to update")
    update_parser.add_argument("--all", action="store_true", help="Update all installed plugins")
    update_parser.add_argument(
        "--project",
        action="store_true",
        help="Update project-scoped plugins instead of global plugins",
    )

    remove_parser = subparsers.add_parser(
        "remove",
        aliases=["uninstall"],
        parents=[common],
        help="Remove an installed plugin",
    )
    remove_parser.add_argument("name", help="Plugin ID to remove")
    remove_parser.add_argument(
        "--project",
        action="store_true",
        help="Remove from <workspace>/.microharness/plugins instead of global plugins",
    )
    return parser


def _run_plugin_cli(argv: list[str]) -> int:
    import json

    parser = _build_plugin_arg_parser()
    args = parser.parse_args(argv)
    cmd = getattr(args, "plugin_command", None)
    if not cmd:
        parser.print_help()
        return 1

    global_dir = (
        Path(args.global_dir).resolve()
        if getattr(args, "global_dir", None)
        else get_default_global_dir()
    )
    workspace = Path(getattr(args, "dir", ".")).resolve()
    layers = ConfigLayers.load(global_dir, workspace)
    trust_project, _ = resolve_project_tool_trust(
        getattr(args, "trust_project_tools", None), layers
    )
    enable_ep = bool(layers.merged.get("enable_entrypoint_plugins", False))

    if cmd in ("list", "ls"):
        statuses = list_plugin_statuses(
            workspace=workspace,
            global_dir=global_dir,
            layers=layers,
            trust_project_tools=trust_project,
            enable_entrypoint_plugins=enable_ep,
        )
        if getattr(args, "json", False):
            payload = [
                {
                    "id": s.id,
                    "name": s.name,
                    "version": s.version,
                    "description": s.description,
                    "scope": s.scope,
                    "path": str(s.path),
                    "enabled": s.enabled,
                    "trusted": s.trusted,
                    "source": s.source,
                }
                for s in statuses
            ]
            print(json.dumps(payload, indent=2))
        else:
            print(format_plugin_listing(statuses))
        return 0

    try:
        if cmd == "install":
            res = install_plugin(
                args.source,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
                name=args.name,
                ref=args.ref,
                force=args.force,
            )
            print(f"✅ Installed plugin '{res.id}' [{res.scope}] at {res.path}")
            return 0

        if cmd in ("enable", "disable"):
            enabled = cmd == "enable"
            st = set_plugin_enabled(
                args.name,
                enabled,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
                enable_entrypoint_plugins=enable_ep,
            )
            verb = "Enabled" if enabled else "Disabled"
            print(f"✅ {verb} plugin '{st.id}' ({'project' if args.project else 'global'}).")
            return 0

        if cmd == "update":
            results = update_plugins(
                args.name,
                all_plugins=args.all,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
            )
            for res in results:
                print(f"✅ Updated plugin '{res.id}' [{res.scope}] at {res.path}")
            return 0

        if cmd in ("remove", "uninstall"):
            removed = remove_plugin(
                args.name,
                global_dir=global_dir,
                workspace=workspace,
                project=args.project,
            )
            print(f"✅ Removed plugin '{args.name}' from {removed}")
            return 0
    except Exception as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


def _run_acp_cli(
    args: argparse.Namespace,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> None:
    """Starts the ACP stdio JSON-RPC 2.0 server, routing all diagnostics to stderr."""
    from core.acp import DEFAULT_ACP_MAX_STEPS_PER_TURN, AcpServer
    from core.model import HttpChatModel

    rpc_in = stdin if stdin is not None else sys.stdin
    rpc_out = stdout if stdout is not None else sys.stdout
    err_out = stderr if stderr is not None else sys.stderr

    prev_stdout = sys.stdout
    sys.stdout = err_out
    try:
        context = _resolve_cli_context(args)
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
                    sess_contrib = _load_cli_model_plugins(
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
                require_finish_tool=_task_requires_finish_tool(context),
                finish_verification_gate=context.finish_verification_gate,
                max_cost_usd=context.max_cost_usd,
                escalate_model=context.escalate_model,
                escalate_reasoning_effort=context.escalate_reasoning_effort,
                escalate_on=context.escalate_on,
                escalate_clean_workspace=context.escalate_clean_workspace,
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


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "plugin":
        exit_code = _run_plugin_cli(raw_argv[1:])
        if exit_code != 0:
            sys.exit(exit_code)
        return
    if raw_argv and raw_argv[0] == "auth":
        exit_code = _run_auth_cli(raw_argv[1:])
        if exit_code != 0:
            sys.exit(exit_code)
        return
    if raw_argv and raw_argv[0] == "experiments":
        exit_code = _run_experiments_cli(raw_argv[1:])
        if exit_code != 0:
            sys.exit(exit_code)
        return

    acp_subcommand = bool(raw_argv and raw_argv[0] == "acp")
    effective_argv = raw_argv[1:] if acp_subcommand else raw_argv
    is_help = any(flag in effective_argv for flag in ("-h", "--help"))
    is_acp = acp_subcommand or ("--acp" in effective_argv)

    if is_acp and not is_help:
        prev_stdout = sys.stdout
        sys.stdout = sys.stderr
        try:
            parser = _build_arg_parser(effective_argv)
            args = parser.parse_args(effective_argv)
            _run_acp_cli(args, stdout=prev_stdout)
        finally:
            sys.stdout = prev_stdout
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

    if _dispatch_benchmark(context):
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

    from core.model import HttpChatModel, MockModel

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
        require_finish_tool=_task_requires_finish_tool(context),
        finish_verification_gate=context.finish_verification_gate,
        max_cost_usd=context.max_cost_usd,
        escalate_model=context.escalate_model,
        escalate_reasoning_effort=context.escalate_reasoning_effort,
        escalate_on=context.escalate_on,
        escalate_clean_workspace=context.escalate_clean_workspace,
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
