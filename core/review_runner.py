"""Re-run ``review-fix`` variants from a finished run's checkpoint.

A finished run persists everything needed to resume review without
re-running the parent implementation: ``trace.json`` carries the original
task instruction and ``patch.diff`` carries the workspace diff the parent
produced (the checkpoint of its result). This module loads that
checkpoint, restores it into a fresh copy of the base workspace per
reviewer model, and launches one blind ``review-fix`` subagent per model
in isolation — sequentially, because ``review-fix`` is write-capable and
the ``subagent`` tool refuses concurrent write-capable batches on a
shared workspace. The original workspace is never modified.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from core.environment import DockerEnvironment, Environment, GuardedEnvironment

_COPY_IGNORE_NAMES = frozenset(
    {".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".logs", "site"}
)
WORKSPACE_SNAPSHOT_DIRNAME = "workspace_snapshot"
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_VERDICT_RE = re.compile(r"VERDICT:\s*(CLEAN|FIXED|UNRESOLVED)")


@dataclass(frozen=True)
class RunCheckpoint:
    """Original task + resulting patch persisted by a finished run."""

    task_id: str
    instruction: str
    patch_diff: str | None
    run_dir: Path
    workspace_snapshot: Path | None = None


@dataclass(frozen=True)
class ReviewVariantResult:
    """Outcome of one ``review-fix`` launch against the checkpoint."""

    model: str
    effort: str | None
    max_cost_usd: float | None
    exit_code: int
    verdict: str
    cost_usd: float | None
    output: str
    patch_diff: str
    review_dir: Path


def load_run_checkpoint(run_dir: Path | str) -> RunCheckpoint:
    """Loads the task instruction and patch persisted in a finished run directory.

    Raises ``ValueError`` when the trace is missing/unreadable or carries
    no task instruction — a checkpoint without the original task cannot
    seed a blind review.
    """
    root = Path(run_dir)
    trace_path = root / "trace.json"
    if not trace_path.is_file():
        raise ValueError(f"No trace.json in run directory: {root}")
    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable trace.json in {root}: {exc}") from exc
    task = data.get("task") if isinstance(data, dict) else None
    instruction = str(task.get("instruction") or "").strip() if isinstance(task, dict) else ""
    if not instruction:
        raise ValueError(
            f"Trace in {root} carries no task instruction; cannot seed a blind review."
        )
    patch_file = root / "patch.diff"
    patch_diff: str | None = None
    if patch_file.is_file():
        patch_diff = patch_file.read_text(encoding="utf-8", errors="replace") or None
    if patch_diff is None and isinstance(data, dict):
        inline = data.get("patch_diff")
        patch_diff = str(inline) if isinstance(inline, str) and inline.strip() else None
    task_id = str(task.get("id") or root.name) if isinstance(task, dict) else root.name
    snapshot_dir = root / WORKSPACE_SNAPSHOT_DIRNAME
    return RunCheckpoint(
        task_id=task_id,
        instruction=instruction,
        patch_diff=patch_diff,
        run_dir=root,
        workspace_snapshot=snapshot_dir if snapshot_dir.is_dir() else None,
    )


def _copy_ignore(extra_dirs: list[Path]) -> Callable[[str, list[str]], set[str]]:
    ignored_roots = [p.resolve() for p in extra_dirs]

    def _ignore(dirpath: str, names: list[str]) -> set[str]:
        ignored = {name for name in names if name in _COPY_IGNORE_NAMES}
        for name in names:
            candidate = (Path(dirpath) / name).resolve()
            if any(candidate == root for root in ignored_roots):
                ignored.add(name)
        return ignored

    return _ignore


def copy_workspace(src: Path, dst: Path, *, ignore_paths: Sequence[Path] = ()) -> None:
    """Copies the base workspace (including ``.git``) for one isolated review."""
    shutil.copytree(src, dst, ignore=_copy_ignore(list(ignore_paths)))


def write_workspace_snapshot(
    workspace: Path | str, run_dir: Path | str, *, ignore_paths: Sequence[Path] = ()
) -> Path:
    """Copies the workspace exactly as it is now into ``<run_dir>/workspace_snapshot``.

    This is the durable checkpoint of a finished run's workspace state —
    including gitignored/generated files a ``patch.diff`` reconstruction
    would miss. The run directory itself is always excluded (it may live
    inside the workspace).
    """
    src = Path(workspace).resolve()
    root = Path(run_dir)
    dest = root / WORKSPACE_SNAPSHOT_DIRNAME
    if dest.exists():
        shutil.rmtree(dest)
    copy_workspace(src, dest, ignore_paths=[root.resolve(), *[Path(p) for p in ignore_paths]])
    return dest


def apply_checkpoint_patch(workspace: Path, patch_diff: str | None) -> None:
    """Applies the checkpoint patch to a workspace copy, failing loudly on mismatch."""
    if not patch_diff or not patch_diff.strip():
        return
    if (workspace / ".git").exists():
        res = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=str(workspace),
            input=patch_diff.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Failed to apply checkpoint patch in {workspace} (git apply): {err or 'unknown error'}"
            )
        return
    patch_cmd = shutil.which("patch")
    if patch_cmd is None:
        raise RuntimeError(
            "Checkpoint patch cannot be applied: workspace is not a git repository "
            "and no `patch` command is available."
        )
    res = subprocess.run(
        [patch_cmd, "-p1", "--batch", "--forward"],
        cwd=str(workspace),
        input=patch_diff.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to apply checkpoint patch in {workspace} (patch -p1): {err}")


def _git_head_ref(workspace: Path) -> str | None:
    if not (workspace / ".git").exists():
        return None
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(workspace),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if res.returncode != 0:
        return None
    ref = res.stdout.decode("utf-8", errors="replace").strip()
    return ref or None


def collect_result_patch(workspace: Path, *, base_ref: str | None = None) -> str:
    """Returns the full diff (tracked + newly added files) a review pass produced.

    Diffed against ``base_ref`` (the checkpoint copy's HEAD before the
    reviewer ran) so reviewers that commit their work still yield a patch;
    falls back to ``HEAD`` when no base ref is known.
    """
    if not (workspace / ".git").exists():
        return ""
    add_res = subprocess.run(
        ["git", "add", "-A"],
        cwd=str(workspace),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if add_res.returncode != 0:
        return ""
    diff_res = subprocess.run(
        ["git", "diff", base_ref or "HEAD"],
        cwd=str(workspace),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if diff_res.returncode != 0:
        return ""
    return diff_res.stdout.decode("utf-8", errors="replace")


def _slugify_model(model: str, index: int) -> str:
    slug = _SLUG_RE.sub("-", model.strip()).strip("-.")
    return f"{index:02d}-{slug or 'model'}"


def _parse_verdict(output: str) -> str:
    match = _VERDICT_RE.search(output or "")
    return match.group(1) if match else "UNKNOWN"


# A tool factory builds the `review-fix`-capable subagent tool bound to one
# workspace copy (the real one wires a Harness; tests inject a fake).
ReviewToolFactory = Callable[[Path, Path], Any]


def run_review_fix_variants(
    *,
    base_workspace: Path | str | None = None,
    checkpoint: RunCheckpoint,
    models: list[str],
    effort: str | None = None,
    max_cost_usd: float | None = None,
    max_steps: int | None = None,
    out_dir: Path | str,
    tool_factory: ReviewToolFactory,
    ignore_paths: Sequence[Path] = (),
    docker_image: str | None = None,
    init_workdir: str | None = None,
    docker_network: str | None = None,
) -> list[ReviewVariantResult]:
    """Launches one isolated ``review-fix`` per model from the checkpoint.

    Each variant gets a fresh copy of the checkpoint workspace state:
    the exact snapshot captured when the parent finished when one exists
    (``<run_dir>/workspace_snapshot``), otherwise ``base_workspace`` with
    the checkpoint patch applied. Reviewers never see each other's edits
    and neither source workspace is modified. ``max_cost_usd`` is handed to
    the tool factory's harness configuration (per-agent cap) by the
    caller-side factory; here it is validated fail-fast before any copy
    or model call is made.
    """
    cleaned_models = [str(m).strip() for m in models if str(m).strip()]
    if not cleaned_models:
        raise ValueError("At least one reviewer model is required (--reviewer-model).")
    if max_cost_usd is not None and (
        isinstance(max_cost_usd, bool)
        or not isinstance(max_cost_usd, (int, float))
        or not max_cost_usd > 0
    ):
        raise ValueError(f"Invalid reviewer max_cost_usd: {max_cost_usd!r}. Must be > 0.")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
    ):
        raise ValueError(f"Invalid reviewer max_steps: {max_steps!r}. Must be a positive integer.")

    snapshot_src = checkpoint.workspace_snapshot
    docker_mode = docker_image is not None
    if docker_mode:
        # Harbor/container mode: the tool factory starts the task image,
        # syncs its baked workdir (e.g. /app) into the copy, and applies
        # the checkpoint snapshot/patch inside the container. The runner
        # only prepares the empty host mount here.
        workspace_source = "docker_snapshot" if snapshot_src is not None else "docker_patch"
    elif snapshot_src is not None:
        # Exact finished workspace state, captured at run completion.
        src = Path(snapshot_src).resolve()
        workspace_source = "workspace_snapshot"
    else:
        if base_workspace is None:
            raise ValueError(
                "No workspace snapshot in the checkpoint run directory; "
                "pass the pre-parent base workspace to reconstruct state from patch.diff."
            )
        src = Path(base_workspace).resolve()
        workspace_source = "patch"
    if not docker_mode and not src.is_dir():
        raise ValueError(f"Base workspace is not a directory: {src}")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[ReviewVariantResult] = []
    for index, model in enumerate(cleaned_models, start=1):
        slug = _slugify_model(model, index)
        review_dir = out_root / slug
        review_dir.mkdir(parents=True, exist_ok=True)
        workspace_copy = review_dir / "workspace"
        logs_dir = review_dir / "logs"
        tool: Any = None
        try:
            if docker_mode:
                workspace_copy.mkdir(parents=True, exist_ok=True)
            else:
                copy_workspace(src, workspace_copy, ignore_paths=list(ignore_paths))
                if workspace_source == "patch":
                    apply_checkpoint_patch(workspace_copy, checkpoint.patch_diff)
            base_ref = _git_head_ref(workspace_copy)

            tool = tool_factory(workspace_copy, logs_dir)
            exit_code, output = tool.execute(
                agent="review-fix",
                task=checkpoint.instruction,
                model=model,
                effort=effort,
                max_steps=max_steps,
            )
            base_ref = base_ref or getattr(tool, "_checkpoint_base_ref", None)
            patch_diff = collect_result_patch(workspace_copy, base_ref=base_ref)
        finally:
            if docker_mode and tool is not None:
                teardown = getattr(getattr(tool, "env", None), "teardown", None)
                if callable(teardown):
                    teardown()
        if patch_diff:
            (review_dir / "patch.diff").write_text(patch_diff, encoding="utf-8")
        (review_dir / "output.txt").write_text(output, encoding="utf-8")
        raw_cost = getattr(tool, "total_cost_usd", None)
        cost_usd = float(raw_cost) if isinstance(raw_cost, (int, float)) else None
        results.append(
            ReviewVariantResult(
                model=model,
                effort=effort,
                max_cost_usd=float(max_cost_usd) if max_cost_usd is not None else None,
                exit_code=int(exit_code),
                verdict=_parse_verdict(output),
                cost_usd=cost_usd,
                output=output,
                patch_diff=patch_diff,
                review_dir=review_dir,
            )
        )

    summary = {
        "task_id": checkpoint.task_id,
        "checkpoint_run_dir": str(checkpoint.run_dir),
        "workspace_source": workspace_source,
        "workspace_snapshot": str(snapshot_src) if snapshot_src is not None else None,
        "docker_image": docker_image,
        "init_workdir": init_workdir,
        "variants": [
            {
                "model": r.model,
                "effort": r.effort,
                "max_cost_usd": r.max_cost_usd,
                "exit_code": r.exit_code,
                "verdict": r.verdict,
                "cost_usd": r.cost_usd,
                "patch_path": str(r.review_dir / "patch.diff") if r.patch_diff else None,
                "output_path": str(r.review_dir / "output.txt"),
            }
            for r in results
        ],
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results


# Markers that must never appear in a reviewer's bash commands: reaching
# them means leaving the workspace for run histories, traces, or verifier
# artifacts (the leak a checkpoint review must never make). Absolute paths
# are likewise denied unless inside the workspace copy or a toolchain /
# device allowlist prefix.
_LEAK_MARKERS = (
    "trace.json",
    "trajectory",
    "test.patch",
    "grader",
    "deep-swe",
    "verifier",
    "reward.json",
    "f2p_node",
    ".microharness/runs",
    "microharness/runs",
)
_ALLOWED_ABSOLUTE_PREFIXES = (
    "/dev/",
    "/usr/bin/",
    "/usr/local/bin/",
    "/usr/local/go/",
    "/opt/homebrew/",
    "/bin/",
    "/sbin/",
    "/usr/sbin/",
)
_PARENT_REF_RE = re.compile(r"(?<![\w.])\.\.(?![\w.])")
_ABS_PATH_RE = re.compile(r"(?<![\w.])\/[^\s\"'<>|;&()]+")


def bash_references_outside_workspace(command: str, workspace: Path) -> bool:
    """True when a bash command reaches outside ``workspace`` or names leak markers."""
    lowered = command.lower()
    if any(marker in lowered for marker in _LEAK_MARKERS):
        return True
    if _PARENT_REF_RE.search(command) or "~" in command or "$HOME" in command:
        return True
    root = Path(workspace).resolve()
    for token in _ABS_PATH_RE.findall(command):
        if set(token) <= {".", "/"}:
            continue  # fragment of a relative path such as ./...
        candidate = Path(token).resolve() if not token.startswith("$") else None
        if candidate is None:
            continue
        if candidate == root or root in candidate.parents:
            continue
        if token.startswith(_ALLOWED_ABSOLUTE_PREFIXES):
            continue
        return True
    return False


def _leak_guard_handler(workspace: Path) -> Callable[[str, str], bool]:
    def _handler(action: str, detail: str) -> bool:
        if action != "bash":
            return True
        return not bash_references_outside_workspace(detail, workspace)

    return _handler


def make_env_tool_factory(
    *,
    harness_factory: Callable[[Path, Path], Any],
    checkpoint: RunCheckpoint | None = None,
    docker_image: str | None = None,
    init_workdir: str | None = None,
    docker_network: str | None = None,
) -> ReviewToolFactory:
    """Builds a tool factory that binds a fresh Harness-built subagent tool per copy.

    With ``docker_image`` (Harbor mode), each copy runs in a fresh task
    container: the image's baked workdir (``init_workdir``, e.g. ``/app``)
    is synced into the copy by ``DockerEnvironment``, then the checkpoint
    snapshot (copied over the host mount) or ``patch.diff`` (applied via
    container bash) restores the parent's finished state inside the
    container — the reviewer never touches host bash or the host
    filesystem outside the mounted copy.
    """

    def _factory(workspace_copy: Path, logs_dir: Path) -> Any:
        harness = harness_factory(workspace_copy, logs_dir)
        base_env: Environment
        if docker_image is not None:
            docker_env = DockerEnvironment(
                image=docker_image,
                workspace_dir=workspace_copy,
                logs_dir=logs_dir,
                cleanup_on_teardown=False,
                init_workdir=init_workdir,
                network=docker_network,
            )
            try:
                if checkpoint is not None and checkpoint.workspace_snapshot is not None:
                    shutil.rmtree(workspace_copy / ".git", ignore_errors=True)
                    shutil.copytree(
                        checkpoint.workspace_snapshot,
                        workspace_copy,
                        dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(".git"),
                    )
                    if checkpoint.workspace_snapshot.joinpath(".git").exists():
                        shutil.copytree(
                            checkpoint.workspace_snapshot / ".git",
                            workspace_copy / ".git",
                            dirs_exist_ok=True,
                        )
                elif checkpoint is not None and checkpoint.patch_diff:
                    patch_name = ".checkpoint.patch"
                    (workspace_copy / patch_name).write_text(
                        checkpoint.patch_diff, encoding="utf-8"
                    )
                    code, out = docker_env.execute_bash(
                        f"git apply --whitespace=nowarn {patch_name} && rm -f {patch_name}",
                        timeout=120.0,
                    )
                    if code != 0:
                        raise RuntimeError(
                            f"Failed to apply checkpoint patch inside Harbor container: {out}"
                        )
            except Exception:
                docker_env.teardown()
                raise
            base_env = docker_env
        else:
            base_env = Environment(workspace_dir=workspace_copy, logs_dir=logs_dir)
        # Checkpoint reviewers are blind by design: guard bash so a model
        # cannot leave the workspace copy to mine run histories, traces,
        # or verifier artifacts on the host filesystem.
        env: Environment = GuardedEnvironment(
            base_env,
            mode="ask",
            confirm_handler=_leak_guard_handler(workspace_copy),
        )
        registry = harness._init_tools(env)  # noqa: SLF001 - internal wiring shared with tests
        tool = registry.get("subagent")
        if tool is None:
            raise RuntimeError("Subagent tool is not registered on the review harness.")
        if docker_image is not None:
            # Base commit before the reviewer runs, so result patches are
            # collected correctly even when the reviewer commits its work.
            tool._checkpoint_base_ref = _git_head_ref(workspace_copy)  # type: ignore[attr-defined]
        return tool

    return _factory
