"""Generalized checkpoint loading, mid-run state reconstruction, and workspace replay.

Supports loading checkpoints from either completed or in-progress/crashed runs
(``trace.json`` and/or ``trajectory.jsonl``, ``patch.diff``, ``workspace/``,
``workspace_snapshot/``) at run end or at an arbitrary step ``--from-step N``,
and materializing isolated workspace copies on host or inside Docker containers.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.defaults import get_default
from core.environment import (
    ContainerEnvironment,
    Environment,
    validate_read_only_bash,
)
from core.session import _read_jsonl_steps, reconstruct_messages_from_steps
from core.types import Message, Task, render_content_text

if TYPE_CHECKING:
    from core.memory import Memory

WORKSPACE_SNAPSHOT_DIRNAME = "workspace_snapshot"
STEP_SNAPSHOTS_DIRNAME = "step_snapshots"

MID_RUN_WORKSPACE_MODES: tuple[str, ...] = ("auto", "replay-edits", "end", "base")
DEFAULT_MID_RUN_WORKSPACE: str = str(get_default("checkpoint_replay_mid_run_workspace"))
DEFAULT_REPLAY_AGENT: str = str(get_default("checkpoint_replay_agent"))
DEFAULT_CONTINUATION_PROMPT: str = str(get_default("checkpoint_replay_continuation_prompt"))
BASH_APPLY_TIMEOUT_S: float = float(get_default("checkpoint_replay_bash_apply_timeout"))

_COPY_IGNORE_NAMES: frozenset[str] = frozenset(
    {".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".logs", "site"}
)
_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "grep", "glob", "git_read", "tool_search", "finish"}
)
_READ_ONLY_SUBAGENTS: frozenset[str] = frozenset({"explore", "reviewer"})

# Generic leak guard markers for core checkpoint replay: block escaping to
# harness run histories or trace artifacts; benchmark-specific verifier markers
# (e.g. Harbor/DeepSWE) are passed via ``extra_markers`` by callers.
_LEAK_MARKERS: tuple[str, ...] = (
    "trace.json",
    "trajectory",
    ".microharness/runs",
    "microharness/runs",
)
_ALLOWED_ABSOLUTE_PREFIXES: tuple[str, ...] = (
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


@dataclass(frozen=True)
class MidRunAnalysis:
    """Mutation analysis for reconstructing workspace state at ``--from-step N``."""

    from_step: int
    total_steps: int
    prefix_file_edits: int
    prefix_ambiguous_steps: tuple[int, ...]
    suffix_mutating_steps: tuple[int, ...]
    workspace_mode: str
    exact: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunCheckpoint:
    """Task specification, conversation state, and workspace checkpoint of a run."""

    task_id: str
    instruction: str
    patch_diff: str | None
    run_dir: Path
    workspace_snapshot: Path | None = None
    workspace_dir: Path | None = None
    from_step: int | None = None
    total_steps: int = 0
    messages: tuple[dict[str, Any], ...] = ()
    replay_steps: tuple[dict[str, Any], ...] = ()
    step_snapshot_dir: Path | None = None
    workspace_reconstruction_mode: str = "end_patch"
    mid_run_analysis: MidRunAnalysis | None = None
    source_passed: bool | None = None
    source_score: float | None = None
    source_finish_reason: str | None = None
    source_attempt: int = 1
    source_suite: str | None = None
    source_model: str | None = None
    source_provider: str | None = None
    source_preset: str | None = None
    base_git_head: str | None = None

    @property
    def snapshot_or_workspace(self) -> Path | None:
        """Returns the preferred full workspace snapshot directory on disk, if any."""
        if self.step_snapshot_dir is not None:
            return self.step_snapshot_dir
        if self.workspace_snapshot is not None:
            return self.workspace_snapshot
        if self.workspace_dir is not None:
            return self.workspace_dir
        return None

    def needs_base_workspace(self, *, docker_mode: bool = False) -> bool:
        """True when restoring this checkpoint requires a pre-run base workspace on host."""
        if docker_mode:
            return False
        return self.workspace_reconstruction_mode in {
            "end_patch",
            "mid_run_clean_base",
            "mid_run_replay_edits",
            "mid_run_best_effort_replay",
            "mid_run_best_effort_base",
        }


@dataclass(frozen=True)
class ReplayVariantResult:
    """Outcome of executing one checkpoint branch variant."""

    task_id: str
    model: str
    provider: str | None
    effort: str | None
    preset: str | None
    agent: str
    from_step: int | None
    exit_code: int
    passed: bool
    score: float
    finish_reason: str
    total_steps: int
    subagent_steps: int
    cost_usd: float | None
    output: str
    patch_diff: str
    run_dir: Path
    workspace_source: str
    eval_feedback: str = ""


def _read_trace_json(trace_path: Path) -> dict[str, Any] | None:
    if not trace_path.is_file():
        return None
    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unreadable trace.json in {trace_path.parent}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid trace.json in {trace_path.parent}: expected JSON object.")
    return data


def _extract_instruction_from_steps(steps: Sequence[dict[str, Any]]) -> str:
    for step in steps:
        prompts = step.get("prompt_messages")
        if not isinstance(prompts, list):
            continue
        for msg in prompts:
            if isinstance(msg, dict) and msg.get("role") == "user" and msg.get("content"):
                text = render_content_text(msg["content"]).strip()
                if text:
                    return text
    return ""


def _dir_has_entries(path: Path) -> bool:
    if not path.is_dir():
        return False
    try:
        return next(path.iterdir(), None) is not None
    except OSError:
        return False


def _step_number(step: Mapping[str, Any], fallback: int) -> int:
    raw = step.get("step_index")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    return fallback


def _parse_tool_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _step_call_exit_codes(step: Mapping[str, Any]) -> dict[str, int]:
    codes: dict[str, int] = {}
    for res in step.get("tool_results") or ():
        if not isinstance(res, Mapping):
            continue
        cid = res.get("call_id")
        code = res.get("exit_code")
        if isinstance(cid, str) and cid and isinstance(code, int) and not isinstance(code, bool):
            codes[cid] = code
    return codes


def _inspect_step_mutations(step: Mapping[str, Any]) -> tuple[int, bool, bool]:
    """Classifies mutations in one step as ``(file_edit_count, has_any_mutation, is_ambiguous)``.

    ``file_edit_count`` counts successful ``write_file`` / ``edit_file`` calls
    that can be deterministically replayed. ``is_ambiguous`` is True when the
    step ran non-read-only bash, a write-capable subagent, ``code_mode``, or an
    unknown tool whose filesystem side effects cannot be replayed purely from
    recorded tool arguments.
    """
    resp = step.get("model_response")
    if not isinstance(resp, Mapping):
        return 0, False, False
    tool_calls = resp.get("tool_calls") or ()
    if not isinstance(tool_calls, Sequence):
        return 0, False, False

    exit_codes = _step_call_exit_codes(step)
    file_edits = 0
    mutated = False
    ambiguous = False

    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
        name = str(tc.get("name") or (fn.get("name") if isinstance(fn, Mapping) else "") or "")
        args = _parse_tool_args(
            tc.get("arguments")
            if tc.get("arguments") is not None
            else (fn.get("arguments") if isinstance(fn, Mapping) else None)
        )
        cid = str(tc.get("id") or "")
        exit_code = exit_codes.get(cid, 0)

        if name in _READ_ONLY_TOOLS:
            continue
        if name in ("write_file", "edit_file"):
            if exit_code == 0:
                file_edits += 1
                mutated = True
            continue
        if name == "bash":
            cmd = str(args.get("command") or "")
            allowed, _ = validate_read_only_bash(cmd)
            if not allowed:
                mutated = True
                ambiguous = True
            continue
        if name == "subagent":
            tasks = args.get("tasks")
            if isinstance(tasks, list) and tasks:
                sub_names = [
                    str(item.get("agent") or "worker").strip().lower()
                    for item in tasks
                    if isinstance(item, Mapping)
                ]
            else:
                sub_names = [str(args.get("agent") or "worker").strip().lower()]
            if any(sn not in _READ_ONLY_SUBAGENTS for sn in sub_names):
                mutated = True
                ambiguous = True
            continue

        # code_mode or custom/plugin tools: cannot prove read-only statically
        if exit_code == 0 or name == "code_mode":
            mutated = True
            ambiguous = True

    return file_edits, mutated, ambiguous


def normalize_mid_run_workspace_mode(mode: str | None) -> str:
    """Normalizes and validates ``--mid-run-workspace`` selection."""
    cleaned = (mode or DEFAULT_MID_RUN_WORKSPACE).strip().lower()
    if cleaned not in MID_RUN_WORKSPACE_MODES:
        valid = ", ".join(MID_RUN_WORKSPACE_MODES)
        raise ValueError(f"Unsupported mid-run workspace mode '{mode}'. Valid options: {valid}.")
    return cleaned


def analyze_mid_run_workspace(
    prefix_steps: Sequence[dict[str, Any]],
    suffix_steps: Sequence[dict[str, Any]],
    *,
    from_step: int,
    total_steps: int,
    has_step_snapshot: bool,
    has_end_state: bool,
    mid_run_workspace: str = DEFAULT_MID_RUN_WORKSPACE,
) -> MidRunAnalysis:
    """Determines whether mid-run workspace state at ``from_step`` can be reconstructed cleanly."""
    mode_pref = normalize_mid_run_workspace_mode(mid_run_workspace)

    prefix_file_edits = 0
    prefix_any_mutation = False
    prefix_ambiguous: list[int] = []
    for idx, step in enumerate(prefix_steps, start=1):
        s_num = _step_number(step, idx)
        edits, mutated, ambiguous = _inspect_step_mutations(step)
        prefix_file_edits += edits
        if mutated:
            prefix_any_mutation = True
        if ambiguous:
            prefix_ambiguous.append(s_num)

    suffix_mutating: list[int] = []
    for idx, step in enumerate(suffix_steps, start=from_step + 1):
        s_num = _step_number(step, idx)
        _, mutated, _ = _inspect_step_mutations(step)
        if mutated:
            suffix_mutating.append(s_num)

    if has_step_snapshot:
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=prefix_file_edits,
            prefix_ambiguous_steps=tuple(prefix_ambiguous),
            suffix_mutating_steps=tuple(suffix_mutating),
            workspace_mode="mid_run_step_snapshot",
            exact=True,
        )

    if not prefix_any_mutation:
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=0,
            prefix_ambiguous_steps=(),
            suffix_mutating_steps=tuple(suffix_mutating),
            workspace_mode="mid_run_clean_base",
            exact=True,
        )

    if not suffix_mutating and has_end_state:
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=prefix_file_edits,
            prefix_ambiguous_steps=tuple(prefix_ambiguous),
            suffix_mutating_steps=(),
            workspace_mode="mid_run_end_unchanged",
            exact=True,
        )

    if not prefix_ambiguous:
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=prefix_file_edits,
            prefix_ambiguous_steps=(),
            suffix_mutating_steps=tuple(suffix_mutating),
            workspace_mode="mid_run_replay_edits",
            exact=True,
        )

    amb_str = ", ".join(str(s) for s in prefix_ambiguous)
    suf_str = ", ".join(str(s) for s in suffix_mutating)
    if mode_pref == "auto":
        raise ValueError(
            f"Cannot reconstruct workspace unambiguously at step {from_step}: "
            f"steps [{amb_str}] executed non-read-only bash/subagent actions and "
            f"subsequent steps [{suf_str}] also mutated the workspace (and no per-step "
            "workspace snapshot exists). Pass --mid-run-workspace replay-edits, end, or base "
            "to choose how to materialize the workspace."
        )

    if mode_pref == "replay-edits":
        warn = (
            f"Best-effort mid-run workspace at step {from_step}: replayed {prefix_file_edits} "
            f"write_file/edit_file call(s), skipping bash/subagent mutations in step(s) [{amb_str}]."
        )
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=prefix_file_edits,
            prefix_ambiguous_steps=tuple(prefix_ambiguous),
            suffix_mutating_steps=tuple(suffix_mutating),
            workspace_mode="mid_run_best_effort_replay",
            exact=False,
            warnings=(warn,),
        )

    if mode_pref == "end":
        if not has_end_state:
            raise ValueError(
                f"--mid-run-workspace end requested for step {from_step}, "
                "but the checkpoint has no end-of-run snapshot, workspace, or patch.diff."
            )
        warn = (
            f"Best-effort mid-run workspace at step {from_step}: using end-of-run workspace "
            f"(includes mutations from later step(s) [{suf_str}])."
        )
        return MidRunAnalysis(
            from_step=from_step,
            total_steps=total_steps,
            prefix_file_edits=prefix_file_edits,
            prefix_ambiguous_steps=tuple(prefix_ambiguous),
            suffix_mutating_steps=tuple(suffix_mutating),
            workspace_mode="mid_run_best_effort_end",
            exact=False,
            warnings=(warn,),
        )

    warn = (
        f"Best-effort mid-run workspace at step {from_step}: starting from clean base "
        f"(omits mutations from step(s) 1..{from_step})."
    )
    return MidRunAnalysis(
        from_step=from_step,
        total_steps=total_steps,
        prefix_file_edits=prefix_file_edits,
        prefix_ambiguous_steps=tuple(prefix_ambiguous),
        suffix_mutating_steps=tuple(suffix_mutating),
        workspace_mode="mid_run_best_effort_base",
        exact=False,
        warnings=(warn,),
    )


def load_run_checkpoint(
    run_dir: Path | str,
    *,
    from_step: int | None = None,
    mid_run_workspace: str = DEFAULT_MID_RUN_WORKSPACE,
    source_metadata: Mapping[str, Any] | None = None,
) -> RunCheckpoint:
    """Loads a checkpoint from a completed or in-progress run directory.

    Supports ``trace.json`` + ``patch.diff`` / ``workspace_snapshot`` / ``workspace``
    as well as ``trajectory.jsonl``-only crashed runs and mid-run ``from_step`` slicing.
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise ValueError(f"Checkpoint run directory not found: {root}")

    if from_step is not None and (
        isinstance(from_step, bool) or not isinstance(from_step, int) or from_step <= 0
    ):
        raise ValueError(f"Invalid --from-step {from_step!r}: must be a positive integer.")

    trace_path = root / "trace.json"
    jsonl_path = root / "trajectory.jsonl"
    data = _read_trace_json(trace_path)

    if data is None and not jsonl_path.is_file():
        raise ValueError(f"No trace.json or trajectory.jsonl in run directory: {root}")

    steps: list[dict[str, Any]] = []
    if data is not None and isinstance(data.get("steps"), list) and data["steps"]:
        steps = [s for s in data["steps"] if isinstance(s, dict)]
    elif jsonl_path.is_file():
        steps = _read_jsonl_steps(jsonl_path)

    task = data.get("task") if isinstance(data, dict) else None
    instruction = str(task.get("instruction") or "").strip() if isinstance(task, dict) else ""
    if not instruction and steps:
        instruction = _extract_instruction_from_steps(steps)
    if not instruction:
        raise ValueError(
            f"Trace in {root} carries no task instruction; cannot seed checkpoint replay."
        )

    meta = dict(source_metadata or {})
    task_id = str(
        meta.get("task_id") or (task.get("id") if isinstance(task, dict) else None) or root.name
    )

    patch_file = root / "patch.diff"
    patch_diff: str | None = None
    if patch_file.is_file():
        patch_diff = patch_file.read_text(encoding="utf-8", errors="replace") or None
    if patch_diff is None and isinstance(data, dict):
        inline = data.get("patch_diff")
        patch_diff = str(inline) if isinstance(inline, str) and inline.strip() else None

    snapshot_dir = root / WORKSPACE_SNAPSHOT_DIRNAME
    resolved_snapshot = snapshot_dir if snapshot_dir.is_dir() else None

    ws_dir = root / "workspace"
    resolved_workspace = ws_dir if _dir_has_entries(ws_dir) else None

    total_steps = (
        int(data.get("total_steps") or 0)
        if isinstance(data, dict) and data.get("total_steps") is not None
        else len(steps)
    )
    if total_steps <= 0 and steps:
        total_steps = len(steps)

    eval_obj = data.get("eval_result") if isinstance(data, dict) else None
    source_passed: bool | None = meta.get("source_passed")
    if source_passed is None and isinstance(eval_obj, dict) and eval_obj.get("passed") is not None:
        source_passed = bool(eval_obj.get("passed"))

    source_score: float | None = meta.get("source_score")
    if source_score is None and isinstance(eval_obj, dict) and eval_obj.get("score") is not None:
        try:
            source_score = float(eval_obj["score"])
        except (TypeError, ValueError):
            source_score = None

    source_finish_reason = meta.get("source_finish_reason") or (
        str(data.get("finish_reason"))
        if isinstance(data, dict) and data.get("finish_reason")
        else None
    )

    if from_step is not None:
        if not steps:
            raise ValueError(
                f"Cannot branch from step {from_step} in {root}: no step records found in "
                "trace.json or trajectory.jsonl."
            )
        numbered = [(_step_number(s, idx), s) for idx, s in enumerate(steps, start=1)]
        max_step = max(num for num, _ in numbered)
        prefix_steps = [s for num, s in numbered if num <= from_step]
        suffix_steps = [s for num, s in numbered if num > from_step]
        if not prefix_steps or from_step > max_step:
            raise ValueError(
                f"--from-step {from_step} out of range for {root} (available steps: 1..{max_step})."
            )
        messages = tuple(reconstruct_messages_from_steps(prefix_steps))
        step_snap = root / STEP_SNAPSHOTS_DIRNAME / f"step_{from_step}"
        resolved_step_snap = step_snap if step_snap.is_dir() else None
        analysis = analyze_mid_run_workspace(
            prefix_steps,
            suffix_steps,
            from_step=from_step,
            total_steps=max(total_steps, max_step),
            has_step_snapshot=resolved_step_snap is not None,
            has_end_state=bool(
                resolved_snapshot is not None
                or resolved_workspace is not None
                or (patch_diff and patch_diff.strip())
            ),
            mid_run_workspace=mid_run_workspace,
        )
        ws_mode = analysis.workspace_mode
        replay_steps = tuple(prefix_steps)
    else:
        resolved_step_snap = None
        analysis = None
        replay_steps = ()
        if isinstance(data, dict) and isinstance(data.get("messages"), list) and data["messages"]:
            messages = tuple(m for m in data["messages"] if isinstance(m, dict))
        elif steps:
            messages = tuple(reconstruct_messages_from_steps(steps))
        else:
            messages = ()
        if resolved_snapshot is not None:
            ws_mode = "end_snapshot"
        elif resolved_workspace is not None:
            ws_mode = "end_workspace"
        else:
            ws_mode = "end_patch"

    return RunCheckpoint(
        task_id=task_id,
        instruction=instruction,
        patch_diff=patch_diff,
        run_dir=root,
        workspace_snapshot=resolved_snapshot,
        workspace_dir=resolved_workspace,
        from_step=from_step,
        total_steps=total_steps,
        messages=messages,
        replay_steps=replay_steps,
        step_snapshot_dir=resolved_step_snap,
        workspace_reconstruction_mode=ws_mode,
        mid_run_analysis=analysis,
        source_passed=source_passed,
        source_score=source_score,
        source_finish_reason=source_finish_reason,
        source_attempt=int(meta.get("source_attempt", 1) or 1),
        source_suite=meta.get("source_suite"),
        source_model=meta.get("source_model"),
        source_provider=meta.get("source_provider"),
        source_preset=meta.get("source_preset"),
        base_git_head=(
            str(data.get("base_git_head")).strip()
            if isinstance(data, dict) and data.get("base_git_head")
            else None
        ),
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
    """Copies a workspace directory (including ``.git``) into ``dst``."""
    shutil.copytree(src, dst, ignore=_copy_ignore(list(ignore_paths)), dirs_exist_ok=dst.exists())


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


def overlay_workspace_snapshot(snapshot_dir: Path, workspace_copy: Path) -> None:
    """Overlays a checkpoint snapshot onto ``workspace_copy``, replacing ``.git`` cleanly."""
    if not snapshot_dir.is_dir():
        raise ValueError(f"Checkpoint snapshot directory not found: {snapshot_dir}")
    shutil.rmtree(workspace_copy / ".git", ignore_errors=True)
    shutil.copytree(
        snapshot_dir,
        workspace_copy,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    if (snapshot_dir / ".git").exists():
        shutil.copytree(
            snapshot_dir / ".git",
            workspace_copy / ".git",
            dirs_exist_ok=True,
        )


def apply_checkpoint_patch(workspace: Path, patch_diff: str | None) -> None:
    """Applies the checkpoint patch to a host workspace copy, failing loudly on mismatch."""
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


def apply_checkpoint_patch_in_container(
    container_env: Environment,
    workspace_copy: Path,
    patch_diff: str | None,
    *,
    timeout: float = BASH_APPLY_TIMEOUT_S,
) -> None:
    """Applies ``patch_diff`` inside a running container against the mounted workspace."""
    if not patch_diff or not patch_diff.strip():
        return
    patch_name = ".checkpoint.patch"
    patch_file = workspace_copy / patch_name
    patch_file.write_text(patch_diff, encoding="utf-8")
    try:
        code, out = container_env.execute_bash(
            f"if [ -d .git ]; then git apply --whitespace=nowarn {patch_name}; "
            f"else patch -p1 --batch --forward < {patch_name}; fi",
            timeout=timeout,
        )
        if code != 0:
            raise RuntimeError(
                f"Failed to apply checkpoint patch inside container: {out.strip() or 'unknown error'}"
            )
    finally:
        patch_file.unlink(missing_ok=True)


def _normalize_replay_path(raw_path: str, *, init_workdir: str | None = None) -> str:
    prefixes = ["/workspace"]
    if isinstance(init_workdir, str) and init_workdir.strip():
        norm = init_workdir.rstrip("/")
        if norm and norm not in prefixes:
            prefixes.append(norm)
    elif "/app/" in f"{raw_path}/" or raw_path == "/app":
        prefixes.append("/app")
    for prefix in prefixes:
        if raw_path == prefix:
            return "."
        if raw_path.startswith(f"{prefix}/"):
            return raw_path[len(prefix) :].lstrip("/") or "."
    return raw_path


def apply_step_edits(
    env: Environment,
    steps: Sequence[dict[str, Any]],
    *,
    init_workdir: str | None = None,
) -> int:
    """Deterministically replays successful ``write_file`` and ``edit_file`` calls from ``steps``.

    Returns the number of file-editing tool calls applied.
    """
    applied = 0
    for idx, step in enumerate(steps, start=1):
        s_num = _step_number(step, idx)
        resp = step.get("model_response")
        if not isinstance(resp, Mapping):
            continue
        tool_calls = resp.get("tool_calls") or ()
        if not isinstance(tool_calls, Sequence):
            continue
        exit_codes = _step_call_exit_codes(step)

        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
            name = str(tc.get("name") or (fn.get("name") if isinstance(fn, Mapping) else "") or "")
            if name not in ("write_file", "edit_file"):
                continue
            cid = str(tc.get("id") or "")
            if exit_codes.get(cid, 0) != 0:
                continue
            args = _parse_tool_args(
                tc.get("arguments")
                if tc.get("arguments") is not None
                else (fn.get("arguments") if isinstance(fn, Mapping) else None)
            )
            raw_path = str(args.get("path") or "").strip()
            if not raw_path:
                continue
            rel_path = _normalize_replay_path(raw_path, init_workdir=init_workdir)
            try:
                if name == "write_file":
                    env.write_file(rel_path, str(args.get("content") or ""))
                    applied += 1
                else:
                    edits_raw = args.get("edits")
                    if isinstance(edits_raw, list) and edits_raw:
                        parsed = [
                            (str(item["old_str"]), str(item.get("new_str", "")))
                            for item in edits_raw
                            if isinstance(item, Mapping) and isinstance(item.get("old_str"), str)
                        ]
                        if not parsed:
                            raise ValueError("empty or malformed edits list")
                        env.edit_file(rel_path, edits=parsed)
                    else:
                        env.edit_file(
                            rel_path,
                            old_str=str(args.get("old_str") or ""),
                            new_str=str(args.get("new_str") or ""),
                        )
                    applied += 1
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to replay {name} on '{rel_path}' from step {s_num}: {exc}"
                ) from exc
    return applied


def materialize_checkpoint_workspace(
    checkpoint: RunCheckpoint,
    env: Environment,
    *,
    init_workdir: str | None = None,
) -> str:
    """Restores ``checkpoint`` workspace state into an initialized ``env``.

    In Docker mode, ``env`` must already be started (so image files are synced
    into ``env.workspace_dir``). In host mode, any required ``base_workspace``
    or ``initial_files`` must already be present in ``env.workspace_dir``.
    Returns a canonical ``workspace_source`` tag describing how state was built.
    """
    mode = checkpoint.workspace_reconstruction_mode
    ws_copy = env.workspace_dir
    is_container = isinstance(env, ContainerEnvironment)

    if mode in {
        "mid_run_step_snapshot",
        "end_snapshot",
        "end_workspace",
    }:
        snap = checkpoint.snapshot_or_workspace
        if snap is None:
            raise ValueError(
                f"Checkpoint {checkpoint.run_dir} selected '{mode}', but no snapshot directory exists."
            )
        overlay_workspace_snapshot(snap, ws_copy)
        return "docker_snapshot" if is_container else mode

    if mode in {"mid_run_end_unchanged", "mid_run_best_effort_end"}:
        snap = checkpoint.snapshot_or_workspace
        if snap is not None:
            overlay_workspace_snapshot(snap, ws_copy)
            return f"{'docker_' if is_container else ''}{mode}"
        if is_container:
            apply_checkpoint_patch_in_container(env, ws_copy, checkpoint.patch_diff)
            return f"docker_{mode}_patch"
        apply_checkpoint_patch(ws_copy, checkpoint.patch_diff)
        return f"{mode}_patch"

    if mode in {"mid_run_clean_base", "mid_run_best_effort_base"}:
        return f"{'docker_' if is_container else ''}{mode}"

    if mode in {"mid_run_replay_edits", "mid_run_best_effort_replay"}:
        apply_step_edits(env, checkpoint.replay_steps, init_workdir=init_workdir)
        return f"{'docker_' if is_container else ''}{mode}"

    # Default end-of-run patch reconstruction
    if is_container:
        apply_checkpoint_patch_in_container(env, ws_copy, checkpoint.patch_diff)
        return "docker_patch"
    apply_checkpoint_patch(ws_copy, checkpoint.patch_diff)
    return "patch"


def git_head_ref(workspace: Path) -> str | None:
    """Returns ``HEAD`` commit SHA for a host git directory, or ``None``."""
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
    """Returns the full diff (tracked + newly added files) produced in ``workspace``."""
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


def bash_references_outside_workspace(
    command: str,
    workspace: Path,
    *,
    extra_markers: Sequence[str] = (),
) -> bool:
    """True when a bash command reaches outside ``workspace`` or names leak markers."""
    lowered = command.lower()
    markers = (*_LEAK_MARKERS, *(m.lower() for m in extra_markers if m))
    if any(marker in lowered for marker in markers):
        return True
    if _PARENT_REF_RE.search(command) or "~" in command or "$HOME" in command:
        return True
    root = Path(workspace).resolve()
    for token in _ABS_PATH_RE.findall(command):
        if set(token) <= {".", "/"}:
            continue
        candidate = Path(token).resolve() if not token.startswith("$") else None
        if candidate is None:
            continue
        if candidate == root or root in candidate.parents:
            continue
        if token.startswith(_ALLOWED_ABSOLUTE_PREFIXES):
            continue
        return True
    return False


def make_leak_guard_handler(
    workspace: Path,
    *,
    extra_markers: Sequence[str] = (),
) -> Callable[[str, str], bool]:
    """Builds a ``GuardedEnvironment`` confirm handler blocking outside-workspace bash leaks."""

    def _handler(action: str, detail: str) -> bool:
        if action != "bash":
            return True
        return not bash_references_outside_workspace(detail, workspace, extra_markers=extra_markers)

    return _handler


def parse_subagent_finish_reason(exit_code: int, output: str) -> str:
    """Extracts a normalized finish reason from a subagent replay invocation."""
    if exit_code == 0:
        return "completed"
    match = re.match(r"^\[Subagent:[^\]]+\]\s*\(([^\s)]+)\s+in\b", (output or "").strip())
    if match:
        reason = match.group(1).strip()
        if reason:
            return reason
    return "error"


def resolve_checkpoint_task(
    checkpoint: RunCheckpoint,
    task: Task | None,
    *,
    default_require_finish_tool: bool = False,
) -> Task:
    """Resolves the effective :class:`Task` to execute on top of ``checkpoint``."""
    if task is None:
        return Task(
            id=checkpoint.task_id,
            instruction=checkpoint.instruction,
            require_finish_tool=default_require_finish_tool,
        )
    resolved = replace(task, initial_files=dict(task.initial_files))
    if not (resolved.instruction or "").strip():
        resolved.instruction = checkpoint.instruction
    return resolved


def restore_parent_checkpoint_memory(
    memory: Memory,
    checkpoint: RunCheckpoint,
    followup_instruction: str | None,
) -> int:
    """Restores parent conversation messages from ``checkpoint`` and returns the next step index."""
    if checkpoint.messages:
        restored = [Message.from_dict(dict(m)) for m in checkpoint.messages]
        memory.restore_messages(restored, refresh_system_prompt=memory.system_prompt)
    clean_followup = (followup_instruction or "").strip()
    if clean_followup:
        memory.add_user(clean_followup)
    elif memory.messages and memory.messages[-1].role == "assistant":
        memory.add_user(DEFAULT_CONTINUATION_PROMPT)
    if checkpoint.from_step is not None:
        return checkpoint.from_step + 1
    return max(1, checkpoint.total_steps + 1)


def build_subagent_replay_task(
    base_instruction: str,
    followup_instruction: str | None,
) -> str:
    """Combines a checkpoint's base task instruction with an optional follow-up instruction."""
    base_inst = (base_instruction or "").strip()
    clean_followup = (followup_instruction or "").strip()
    if clean_followup and base_inst:
        return f"{base_inst}\n\nFollow-up instruction:\n{clean_followup}"
    return clean_followup or base_inst


def build_checkpoint_tracer_metadata(
    checkpoint: RunCheckpoint,
    *,
    agent_name: str,
    workspace_source: str,
    followup_instruction: str | None,
) -> dict[str, Any]:
    """Builds the structured ``tracer.checkpoint_metadata`` lineage payload."""
    clean_followup = (followup_instruction or "").strip()
    return {
        "source_run_dir": str(checkpoint.run_dir),
        "task_id": checkpoint.task_id,
        "from_step": checkpoint.from_step,
        "agent": agent_name,
        "workspace_mode": checkpoint.workspace_reconstruction_mode,
        "workspace_source": workspace_source,
        "source_passed": checkpoint.source_passed,
        "source_score": checkpoint.source_score,
        "source_finish_reason": checkpoint.source_finish_reason,
        "followup_instruction": clean_followup if clean_followup else None,
    }
