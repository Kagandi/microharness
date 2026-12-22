from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import tomllib

from benchmarks.runner import matches_task_filter, split_task_filters
from core.defaults import get_default
from core.environment import ContainerEnvironment, Environment
from core.finalization import truncate_preserving_matching_lines
from core.types import EvalResult, StepTrace, Task

DEFAULT_HARBOR_OUTPUT_PREVIEW_CHARS: int = int(get_default("harbor_output_preview_chars"))

_HARBOR_GRADE_MARKER = "===== grade ====="
_HARBOR_FAILURE_LINE_PREFIXES: tuple[str, ...] = ("[verifier] ✗",)


def format_harbor_output_preview(
    test_output: str,
    max_chars: int = DEFAULT_HARBOR_OUTPUT_PREVIEW_CHARS,
) -> str:
    """Formats Harbor verifier output while preserving grade details and failing test headers."""
    cleaned = test_output.strip()
    if not cleaned:
        return "(no output)"
    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    grade_idx = cleaned.rfind(_HARBOR_GRADE_MARKER)
    focus = cleaned[grade_idx:].strip() if grade_idx != -1 else cleaned
    return truncate_preserving_matching_lines(
        focus,
        max_chars,
        prefixes=_HARBOR_FAILURE_LINE_PREFIXES,
        heading="Failing checks:",
    )


DEEPSWE_MINI_TASKS: list[str] = [
    "aiomonitor-task-snapshots-diff",
    "bandit-structured-nosec-directives",
    "dasel-html-document-format",
    "dynamodb-toolbox-lazy-recursive-schemas",
    "expr-try-catch-errors",
    "ipython-session-bundle-replay",
    "koota-composite-trait-aspects",
    "narwhals-rolling-window-suite",
    "ofetch-per-origin-circuit-breaker",
    "prometheus-transactional-reload-status",
    "prometheus-typed-label-sorting",
    "scc-bounded-memory-spilling",
    "termenv-preserve-ansi-resets",
    "textual-kitty-key-phases",
    "valibot-recursive-schema-composition",
    "yaegi-go-embed-directives",
]

ARM64_UNSUPPORTED_DEEPSWE_TASKS: frozenset[str] = frozenset({"narwhals-rolling-window-suite"})

TERMINAL_BENCH_MINI_TASKS: list[str] = [
    "bn-fit-modify",
    "build-pmars",
    "crack-7z-hash",
    "custom-memory-heap-crash",
    "db-wal-recovery",
    "filter-js-from-html",
    "install-windows-3.11",
    "kv-store-grpc",
    "mcmc-sampling-stan",
    "mteb-retrieve",
    "qemu-alpine-ssh",
    "regex-log",
    "rstan-to-pystan",
    "vulnerable-secret",
]

_REWARD_TXT_SENTINEL = "__MH_REWARD_TXT__"


def _container_uses_only_internal_networks(container: str) -> bool:
    """True when a container is attached exclusively to Docker ``--internal`` network(s)."""
    proc = subprocess.run(
        [
            "docker",
            "container",
            "inspect",
            "-f",
            "{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}",
            container,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    nets = [n for n in proc.stdout.split() if n]
    if not nets or "bridge" in nets or "none" in nets or "host" in nets:
        return False
    for net in nets:
        np = subprocess.run(
            ["docker", "network", "inspect", "-f", "{{.Internal}}", net],
            capture_output=True,
            text=True,
            check=False,
        )
        if np.returncode != 0 or np.stdout.strip().lower() != "true":
            return False
    return True


class HarborEvaluator:
    """Evaluates Harbor, DeepSWE, and Terminal-Bench tasks inside an isolated Docker sandbox."""

    def __init__(
        self,
        task_dir: Path | str,
        base_commit: str,
        collect_cmd: str | None = None,
        timeout: float = 600.0,
        collect_patch: bool = True,
    ):
        self.task_dir = Path(task_dir).resolve()
        self.base_commit = base_commit
        self.collect_cmd = collect_cmd
        self.timeout = timeout
        self.collect_patch = collect_patch

    def evaluate(self, env: Environment, steps: list[StepTrace]) -> EvalResult:
        if not isinstance(env, ContainerEnvironment) or not env.is_running:
            return EvalResult(
                passed=False,
                score=0.0,
                feedback="Harbor evaluation requires an active DockerEnvironment (ContainerEnvironment).",
            )

        container = env.container_name
        tests_dir = self.task_dir / "tests"

        # 1. Dynamically inject pristine tests into container at /tests/
        if tests_dir.is_dir():
            subprocess.run(
                ["docker", "cp", f"{tests_dir}/.", f"{container}:/tests/"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        # 2. Clear stale verifier artifacts; when collect_patch=True, also snapshot
        # workspace and stage a git diff patch against base_commit before resetting /app.
        if self.collect_patch:
            collect_core = self.collect_cmd or (
                f"git diff --binary {self.base_commit} HEAD > /logs/artifacts/model.patch"
            )
            prep_script = (
                "rm -rf /logs/artifacts/* /logs/verifier/* /tmp/_mh_ws_backup && "
                "mkdir -p /logs/artifacts /logs/verifier && "
                "if [ -d /workspace ]; then "
                "mkdir -p /tmp/_mh_ws_backup && cp -a /workspace/. /tmp/_mh_ws_backup/; "
                "fi && "
                "cd /app && "
                "git config --global --add safe.directory /app >/dev/null 2>&1 || true && "
                "git add -A >/dev/null 2>&1 || true && "
                "git -c user.name='Verifier' -c user.email='verifier@eval' commit -m 'eval_staging' >/dev/null 2>&1 || true && "
                f"{collect_core} && "
                f"git checkout -f {self.base_commit} >/dev/null 2>&1 || true && "
                "git clean -fd >/dev/null 2>&1 || true"
            )
        else:
            prep_script = "rm -rf /logs/verifier/* && mkdir -p /logs/verifier"
        env.execute_bash(prep_script, timeout=60.0)

        # 3. Execute verifier script /tests/test.sh inside container.
        # When a live-state task (collect_patch=False) ran offline on an --internal
        # Docker network, temporarily attach `bridge` so verifier deps can install.
        attached_bridge = False
        if not self.collect_patch and _container_uses_only_internal_networks(container):
            conn = subprocess.run(
                ["docker", "network", "connect", "bridge", container],
                capture_output=True,
                text=True,
                check=False,
            )
            attached_bridge = conn.returncode == 0
        try:
            exit_code, test_output = env.execute_bash("bash /tests/test.sh", timeout=self.timeout)
        finally:
            if attached_bridge:
                subprocess.run(
                    ["docker", "network", "disconnect", "bridge", container],
                    capture_output=True,
                    text=True,
                    check=False,
                )

        # 4. Read reward artifact (reward.json, or fallback reward.txt) and restore /workspace if backed up
        reward_script = (
            "if [ -f /logs/verifier/reward.json ]; then "
            "cat /logs/verifier/reward.json 2>/dev/null || true; "
            "elif [ -f /logs/verifier/reward.txt ]; then "
            f"printf '{_REWARD_TXT_SENTINEL}\\n'; "
            "cat /logs/verifier/reward.txt 2>/dev/null || true; "
            "fi; "
            "if [ -d /tmp/_mh_ws_backup ]; then "
            "{ find /workspace -mindepth 1 -maxdepth 1 -exec rm -rf {} + && "
            "cp -a /tmp/_mh_ws_backup/. /workspace/ && "
            "rm -rf /tmp/_mh_ws_backup; } >/dev/null 2>&1 || true; "
            "fi"
        )
        _, reward_raw = env.execute_bash(reward_script, timeout=60.0)

        reward_data: dict[str, Any] = {}
        reward_txt_val: float | None = None
        stripped_reward = reward_raw.strip()
        if stripped_reward.startswith(_REWARD_TXT_SENTINEL):
            txt_payload = stripped_reward[len(_REWARD_TXT_SENTINEL) :].strip()
            try:
                reward_txt_val = float(txt_payload)
            except ValueError:
                reward_txt_val = None
        elif stripped_reward:
            try:
                parsed = json.loads(stripped_reward)
                if isinstance(parsed, dict):
                    reward_data = parsed
            except Exception:
                pass

        output_preview = format_harbor_output_preview(test_output)
        if reward_data or reward_txt_val is None:
            reward = reward_data.get("reward", 0)
            passed = reward == 1
            partial = reward_data.get("partial")
            score = float(partial) if partial is not None else float(reward)
            f2p = reward_data.get("f2p_passed", 0)
            f2p_tot = reward_data.get("f2p_total", 0)
            p2p = reward_data.get("p2p_passed", 0)
            p2p_tot = reward_data.get("p2p_total", 0)
            partial_val = float(partial) if partial is not None else float(reward)
            suite_label = "Harbor/DeepSWE" if self.collect_patch else "Harbor"
            feedback = (
                f"{suite_label} Verification {'PASSED ✅' if passed else 'FAILED ❌'} (exit {exit_code})\n"
                f"Score: {score:.2f} | Partial: {partial_val:.2f} | F2P: {f2p}/{f2p_tot} | P2P: {p2p}/{p2p_tot}\n"
                f"Verifier Output:\n{output_preview}"
            )
            reward_summary = stripped_reward or "(missing)"
        else:
            score = float(reward_txt_val)
            passed = score >= 1.0
            feedback = (
                f"Harbor Verification {'PASSED ✅' if passed else 'FAILED ❌'} (exit {exit_code})\n"
                f"Reward: {score:.2f}\n"
                f"Verifier Output:\n{output_preview}"
            )
            reward_summary = f"reward.txt={score}"

        raw_output = (
            f"exit_code={exit_code}\n"
            f"reward={reward_summary}\n"
            f"--- verifier output ---\n{test_output}"
        )
        return EvalResult(passed=passed, score=score, feedback=feedback, raw_output=raw_output)


def load_harbor_task(
    task_dir: Path | str,
    max_steps: int = 30,
    timeout_seconds: float = 900.0,
    *,
    collect_patch: bool | None = None,
) -> tuple[Task, HarborEvaluator]:
    """Loads a Harbor/DeepSWE/Terminal-Bench task definition from its directory."""
    path = Path(task_dir).resolve()
    toml_file = path / "task.toml"
    instruction_file = path / "instruction.md"

    if not toml_file.is_file():
        raise FileNotFoundError(f"Missing task.toml in {path}")
    if not instruction_file.is_file():
        raise FileNotFoundError(f"Missing instruction.md in {path}")

    with open(toml_file, "rb") as f:
        cfg = tomllib.load(f)

    meta = cfg.get("metadata", {})
    env_cfg = cfg.get("environment", {})
    verifier_cfg = cfg.get("verifier", {})
    task_id = meta.get("task_id") or path.name
    has_base_commit = bool(meta.get("base_commit_hash"))
    base_commit = meta.get("base_commit_hash", "HEAD~1")
    docker_image = env_cfg.get("docker_image")
    if not docker_image:
        raise ValueError(f"Task '{task_id}' has no docker_image in task.toml [environment].")

    instruction = instruction_file.read_text(encoding="utf-8", errors="replace").strip()

    collect_cmd = None
    collect_list = verifier_cfg.get("collect", [])
    if isinstance(collect_list, list) and len(collect_list) > 0:
        collect_cmd = collect_list[0].get("command")

    effective_collect_patch = (
        bool(collect_cmd or has_base_commit) if collect_patch is None else collect_patch
    )

    raw_verifier_timeout = verifier_cfg.get("timeout_sec")
    verifier_timeout = (
        float(raw_verifier_timeout)
        if isinstance(raw_verifier_timeout, (int, float))
        and not isinstance(raw_verifier_timeout, bool)
        and raw_verifier_timeout > 0
        else 600.0
    )

    agent_cfg = cfg.get("agent", {})
    raw_network_mode = str(agent_cfg.get("network_mode", "")).strip().lower()
    if raw_network_mode in ("no-network", "none"):
        docker_network: str | None = "none"
        allow_network_tools = False
    elif raw_network_mode:
        docker_network = raw_network_mode
        allow_network_tools = True
    elif env_cfg.get("allow_internet") is False:
        docker_network = "none"
        allow_network_tools = False
    else:
        docker_network = None
        allow_network_tools = True

    task = Task(
        id=task_id,
        instruction=instruction,
        max_steps=max_steps,
        timeout_seconds=timeout_seconds,
        docker_image=docker_image,
        init_workdir="/app",
        docker_network=docker_network,
        allow_network_tools=allow_network_tools,
    )
    evaluator = HarborEvaluator(
        task_dir=path,
        base_commit=base_commit,
        collect_cmd=collect_cmd,
        timeout=verifier_timeout,
        collect_patch=effective_collect_patch,
    )
    return task, evaluator


def get_deepswe_mini_suite(
    dataset_dir: Path | str | None = None,
    task_filter: str | None = None,
    max_steps: int = 30,
    timeout_seconds: float = 900.0,
) -> list[tuple[Task, HarborEvaluator]]:
    """Returns list of (Task, HarborEvaluator) for the 16 DeepSWE-mini tasks."""
    base_path = (
        Path(dataset_dir).resolve() if dataset_dir else Path("datasets/deep-swe/tasks").resolve()
    )
    if not base_path.is_dir():
        # Fallback to current project root/datasets/deep-swe/tasks
        candidate = Path(__file__).resolve().parent.parent / "datasets" / "deep-swe" / "tasks"
        if candidate.is_dir():
            base_path = candidate

    if not base_path.is_dir():
        return []

    includes, excludes = split_task_filters(task_filter)
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    suite: list[tuple[Task, HarborEvaluator]] = []
    for tid in DEEPSWE_MINI_TASKS:
        if not matches_task_filter((tid,), includes, excludes):
            continue

        task_path = base_path / tid
        if not task_path.is_dir():
            continue

        if is_arm64 and not includes and tid in ARM64_UNSUPPORTED_DEEPSWE_TASKS:
            print(
                f"⚠️ Skipping '{tid}' on {platform.machine()} host "
                "(upstream polars AVX2 segfaults under x86_64 emulation; pass --task narwhals to force)."
            )
            continue

        try:
            task, evaluator = load_harbor_task(
                task_path,
                max_steps=max_steps,
                timeout_seconds=timeout_seconds,
            )
            suite.append((task, evaluator))
        except Exception as exc:
            print(f"⚠️ Warning: Failed to load DeepSWE task '{tid}': {exc}")

    return suite


def get_terminal_bench_mini_suite(
    dataset_dir: Path | str | None = None,
    task_filter: str | None = None,
    max_steps: int = 50,
    timeout_seconds: float = 900.0,
) -> list[tuple[Task, HarborEvaluator]]:
    """Returns list of (Task, HarborEvaluator) for the 14 LocalLLaMA/terminal-bench-mini tasks."""
    if dataset_dir:
        base_path = Path(dataset_dir).resolve()
    else:
        repo_root = Path(__file__).resolve().parent.parent
        candidates = (
            Path("datasets/terminal-bench-2").resolve(),
            Path("datasets/terminal-bench-mini").resolve(),
            repo_root / "datasets" / "terminal-bench-2",
            repo_root / "datasets" / "terminal-bench-mini",
        )
        base_path = next((p for p in candidates if p.is_dir()), candidates[0])

    if not base_path.is_dir():
        return []

    includes, excludes = split_task_filters(task_filter)
    suite: list[tuple[Task, HarborEvaluator]] = []
    for tid in TERMINAL_BENCH_MINI_TASKS:
        if not matches_task_filter((tid,), includes, excludes):
            continue

        task_path = base_path / tid
        if not task_path.is_dir():
            continue

        try:
            task, evaluator = load_harbor_task(
                task_path,
                max_steps=max_steps,
                timeout_seconds=timeout_seconds,
                collect_patch=False,
            )
            suite.append((task, evaluator))
        except Exception as exc:
            print(f"⚠️ Warning: Failed to load Terminal-Bench task '{tid}': {exc}")

    return suite
