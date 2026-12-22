"""Generic lifecycle hook registry and built-in default hooks.

Lifecycle events: ``pre_turn``, ``post_turn``, ``pre_step``, ``post_step``,
``pre_tool``, ``post_tool``.

Built-in default hooks (``python_syntax_diagnostics`` — also addressable via
the ``syntax_diagnostics`` alias — ``doom_loop_detection``, and
``review_loop_guard``) are registered automatically and can be removed or
overridden by name via :meth:`HookRegistry.unregister` /
:meth:`HookRegistry.disable`, ``disabled_hooks``, or ``hooks`` configuration.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from core.defaults import load_defaults
from core.editing import BUILTIN_SYNTAX_VALIDATORS, check_python_syntax
from core.types import DOOM_LOOP, ToolCall, ToolResult, render_content_text

_DEFAULTS = load_defaults()

if TYPE_CHECKING:
    from core.environment import Environment
    from core.memory import Memory

PRE_TURN = "pre_turn"
POST_TURN = "post_turn"
PRE_STEP = "pre_step"
POST_STEP = "post_step"
PRE_TOOL = "pre_tool"
POST_TOOL = "post_tool"

HOOK_EVENTS: frozenset[str] = frozenset(
    {PRE_TURN, POST_TURN, PRE_STEP, POST_STEP, PRE_TOOL, POST_TOOL}
)

PYTHON_SYNTAX_HOOK_NAME = "python_syntax_diagnostics"
SYNTAX_DIAGNOSTICS_HOOK_NAME = "syntax_diagnostics"
_HOOK_NAME_ALIASES: dict[str, str] = {
    SYNTAX_DIAGNOSTICS_HOOK_NAME: PYTHON_SYNTAX_HOOK_NAME,
}
_MISSING_BINARY_SENTINEL = "__MH_SYNTAX_MISSING_BINARY__"
DOOM_LOOP_HOOK_NAME = "doom_loop_detection"
FINISH_VERIFICATION_HOOK_NAME = "finish_verification_gate"
FINISH_REVIEW_HOOK_NAME = "finish_review_gate"
REVIEW_LOOP_GUARD_HOOK_NAME = "review_loop_guard"
DEFAULT_DOOM_LOOP_THRESHOLD: int = int(_DEFAULTS["doom_loop_threshold"])
DEFAULT_DOOM_LOOP_THRASH_THRESHOLD: int = int(_DEFAULTS["doom_loop_thrash_threshold"])
DEFAULT_DOOM_LOOP_REPEAT_THRESHOLD: int = int(_DEFAULTS["doom_loop_repeat_threshold"])
DEFAULT_DOOM_LOOP_MAX_NUDGES: int = int(_DEFAULTS["doom_loop_max_nudges"])
DEFAULT_REVIEW_LOOP_MAX_PER_TURN: int = int(_DEFAULTS["review_loop_max_per_turn"])
DEFAULT_REVIEW_LOOP_AGENTS: tuple[str, ...] = tuple(
    str(a).strip().lower() for a in _DEFAULTS["review_loop_agents"] if str(a).strip()
)
DEFAULT_FINISH_GATE_MAX_BLOCKS: int = int(_DEFAULTS["finish_gate_max_blocks"])
DEFAULT_FINISH_REVIEW_GATE_AGENT: str = str(_DEFAULTS["finish_review_gate_agent"])
DEFAULT_FINISH_REVIEW_GATE_MAX_BLOCKS: int = int(_DEFAULTS["finish_review_gate_max_blocks"])
DEFAULT_FINISH_REVIEW_GATE_MAX_TASK_CHARS: int = int(_DEFAULTS["finish_review_gate_max_task_chars"])
DEFAULT_FINISH_REVIEW_GATE_MODEL: str | None = _DEFAULTS.get("finish_review_gate_model")  # type: ignore[assignment]
DEFAULT_FINISH_REVIEW_GATE_EFFORT: str | None = _DEFAULTS.get("finish_review_gate_effort")  # type: ignore[assignment]
DEFAULT_FINISH_REVIEW_GATE_MAX_COST_USD: float | None = _DEFAULTS.get(  # type: ignore[assignment]
    "finish_review_gate_max_cost_usd"
)
DEFAULT_FINISH_GATE_VERIFY_TOOLS: tuple[str, ...] = tuple(_DEFAULTS["finish_gate_verify_tools"])
DEFAULT_FINISH_GATE_REQUIRE_UNFILTERED: bool = bool(_DEFAULTS["finish_gate_require_unfiltered"])
DEFAULT_FINISH_GATE_FILTER_RULES: tuple[dict[str, Any], ...] = tuple(
    _DEFAULTS["finish_gate_filter_rules"]
)
DEFAULT_HOOK_COMMAND_TIMEOUT: float = float(_DEFAULTS["hook_command_timeout"])
DEFAULT_MAX_HOOK_OUTPUT_CHARS: int = int(_DEFAULTS["max_hook_output_chars"])
DEFAULT_SYNTAX_DIAGNOSTICS_BUILTIN_VALIDATORS: dict[str, str] = {
    str(ext).strip().lower(): str(validator).strip().lower()
    for ext, validator in _DEFAULTS["syntax_diagnostics_builtin_validators"].items()
    if str(ext).strip() and str(validator).strip()
}
DEFAULT_SYNTAX_DIAGNOSTICS_EXTERNAL_CHECKERS: dict[str, dict[str, Any]] = {
    str(ext).strip().lower(): dict(cfg)
    for ext, cfg in _DEFAULTS["syntax_diagnostics_external_checkers"].items()
    if str(ext).strip() and isinstance(cfg, Mapping)
}
DEFAULT_SYNTAX_DIAGNOSTICS_ENABLE_EXTERNAL: bool = bool(
    _DEFAULTS["syntax_diagnostics_enable_external"]
)


def _canonical_hook_name(name: str) -> str:
    return _HOOK_NAME_ALIASES.get(name, name)


def _truncate_hook_output(text: str, max_chars: int) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[:max_chars].rstrip()}\n... (hook output truncated)"


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DIAG_LINE_RE = re.compile(
    r"(error|exception|traceback|failed|assertionerror|assert|panic|ts\d{4}|syntaxerror|typeerror|nameerror|valueerror|importerror|modulenotfounderror)",
    re.IGNORECASE,
)
_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")
_ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s)\b")
_LINE_COL_RE = re.compile(r":\d+(?::\d+)?\b")
_LINE_WORD_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SHELL_REDIRECTION_OP_RE = re.compile(r"^(?:[0-9]+|&)?(?:>>?|<<?<?|<>|>\||[<>]&)$")
_SHELL_REDIRECTION_ATTACHED_RE = re.compile(r"^(?:[0-9]+|&)?(?:>>?|<<?<?|<>|>\||[<>]&).+$")
_PYTHON_BIN_RE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?|pypy3?)$", re.IGNORECASE)
_SHELL_SETUP_CMDS: frozenset[str] = frozenset({"cd", "export", "unset", "set", "pushd", "popd"})
_SIMPLE_WRAPPERS: frozenset[str] = frozenset({"command", "exec", "nohup", "nice", "time"})
_RUNNER_RUN_WRAPPERS: frozenset[str] = frozenset({"uv", "poetry", "pdm", "pipenv", "hatch"})
_RUNNER_RUN_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "-p",
        "--python",
        "--with",
        "--with-editable",
        "--group",
        "--only-group",
        "--extra",
        "--directory",
        "--project",
        "--package",
        "--env-file",
        "-e",
        "--env",
    }
)
_NPX_WRAPPERS: frozenset[str] = frozenset({"npx", "bunx", "pnpx"})
_NPX_VALUE_FLAGS: frozenset[str] = frozenset({"-p", "--package", "-c", "--call", "--shell"})
_ENV_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}
)
_TIMEOUT_VALUE_FLAGS: frozenset[str] = frozenset({"-s", "--signal", "-k", "--kill-after"})
_CONDA_VALUE_FLAGS: frozenset[str] = frozenset({"-n", "--name", "-p", "--prefix", "--cwd"})
_NON_VERIFY_COMMANDS: frozenset[str] = frozenset(
    {
        "ls",
        "ll",
        "pwd",
        "echo",
        "printf",
        "cat",
        "head",
        "tail",
        "tee",
        "find",
        "fd",
        "grep",
        "rg",
        "ag",
        "tree",
        "stat",
        "file",
        "which",
        "command",
        "type",
        "mkdir",
        "rm",
        "rmdir",
        "cp",
        "mv",
        "touch",
        "chmod",
        "ln",
        "true",
        "false",
        "wc",
        "sort",
        "uniq",
        "cut",
        "tr",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "env",
        "printenv",
    }
)
_NON_VERIFY_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "branch",
        "checkout",
        "switch",
        "add",
        "commit",
        "stash",
        "tag",
        "rev-parse",
        "remote",
        "fetch",
        "config",
        "check-ignore",
        "ls-files",
        "ls-tree",
    }
)
_GIT_VALUE_FLAGS: frozenset[str] = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
)


def _split_shell_segments_with_ops(cmd_text: str) -> list[tuple[str, str]]:
    """Splits a shell command into ``(preceding_op, segment)`` pairs on top-level separators."""
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escape = False
    pending_op = ""
    i = 0
    n = len(cmd_text)
    while i < n:
        ch = cmd_text[i]
        if escape:
            buf.append(ch)
            escape = False
            i += 1
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escape = True
            i += 1
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            i += 1
            continue
        if not in_single and not in_double:
            if cmd_text[i : i + 2] in ("&&", "||"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((pending_op, seg))
                buf.clear()
                pending_op = cmd_text[i : i + 2]
                i += 2
                continue
            if ch in (";", "|", "\n"):
                seg = "".join(buf).strip()
                if seg:
                    segments.append((pending_op, seg))
                buf.clear()
                pending_op = ch
                i += 1
                continue
        buf.append(ch)
        i += 1
    if buf:
        seg = "".join(buf).strip()
        if seg:
            segments.append((pending_op, seg))
    return segments


def _split_shell_segments(cmd_text: str) -> list[str]:
    """Splits a shell command on top-level separators (``&&``, ``||``, ``;``, ``|``, newline)."""
    return [seg for _, seg in _split_shell_segments_with_ops(cmd_text)]


def _strip_shell_redirections(tokens: Sequence[str]) -> list[str]:
    """Removes shell redirection operators (e.g. ``2>&1``, ``> out.log``, ``>/dev/null``) from tokens."""
    cleaned: list[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if _SHELL_REDIRECTION_OP_RE.match(tok):
            skip_next = True
            continue
        if _SHELL_REDIRECTION_ATTACHED_RE.match(tok):
            continue
        cleaned.append(tok)
    return cleaned


def _tokenize_shell_segment(seg: str) -> list[str]:
    """Tokenizes a shell segment, stripping shell redirections and leading ``KEY=VAL`` assignments."""
    try:
        tokens = shlex.split(seg)
    except ValueError:
        tokens = seg.split()
    tokens = _strip_shell_redirections(tokens)
    while tokens and _ENV_ASSIGN_RE.match(tokens[0]):
        tokens.pop(0)
    return tokens


def _git_subcommand(tokens: Sequence[str]) -> str | None:
    """Returns the git subcommand name from tokenized arguments, skipping global flags."""
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in _GIT_VALUE_FLAGS:
            idx += 2
            continue
        if tok.startswith(("-C", "-c", "--git-dir=", "--work-tree=", "--namespace=")):
            idx += 1
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return tok.lower()
    return None


def _is_non_verify_segment(tokens: Sequence[str]) -> bool:
    """True if tokenized segment is shell setup or pure VCS/inspection/cleanup."""
    if not tokens:
        return True
    base = os.path.basename(tokens[0]).lower()
    if base in _SHELL_SETUP_CMDS:
        return True
    if base == "git":
        return _git_subcommand(tokens) in _NON_VERIFY_GIT_SUBCOMMANDS
    return base in _NON_VERIFY_COMMANDS


def _is_non_verification_command(cmd_text: str) -> bool:
    """True when every shell segment is pure VCS/inspection/cleanup rather than verification."""
    segments = _split_shell_segments(cmd_text)
    if not segments:
        return True
    for seg in segments:
        tokens = _tokenize_shell_segment(seg)
        if not tokens:
            continue
        if not _is_non_verify_segment(tokens):
            return False
    return True


def _skip_wrapper_flags(tokens: Sequence[str], start: int, value_flags: frozenset[str]) -> int:
    """Advances past leading ``-`` flags (and ``--``) for command wrapper invocations."""
    idx = start
    while idx < len(tokens) and tokens[idx].startswith("-"):
        tok = tokens[idx]
        if tok == "--":
            return idx + 1
        if tok in value_flags and "=" not in tok:
            idx += 2
        else:
            idx += 1
    return idx


def _unwrap_command_tokens(tokens: Sequence[str]) -> list[str]:
    """Peels env prefixes, runner wrappers (``uv run``, ``npx``), and ``python -m``."""
    cur = list(tokens)
    while cur:
        while cur and _ENV_ASSIGN_RE.match(cur[0]):
            cur.pop(0)
        if not cur:
            return []
        base = os.path.basename(cur[0]).lower()
        if base in _SIMPLE_WRAPPERS:
            idx = 1
            while idx < len(cur) and cur[idx].startswith("-"):
                if base == "nice" and cur[idx] == "-n":
                    idx += 2
                else:
                    idx += 1
            cur = cur[idx:]
            continue
        if base == "env":
            idx = _skip_wrapper_flags(cur, 1, _ENV_VALUE_FLAGS)
            cur = cur[idx:]
            continue
        if base == "timeout":
            idx = _skip_wrapper_flags(cur, 1, _TIMEOUT_VALUE_FLAGS)
            if idx < len(cur) and not cur[idx].startswith("-"):
                idx += 1
            cur = cur[idx:]
            continue
        if base in _NPX_WRAPPERS:
            idx = _skip_wrapper_flags(cur, 1, _NPX_VALUE_FLAGS)
            cur = cur[idx:]
            continue
        if base in _RUNNER_RUN_WRAPPERS and len(cur) >= 3:
            idx = _skip_wrapper_flags(cur, 1, _RUNNER_RUN_VALUE_FLAGS)
            if idx < len(cur) and cur[idx] == "run":
                next_idx = _skip_wrapper_flags(cur, idx + 1, _RUNNER_RUN_VALUE_FLAGS)
                cur = cur[next_idx:]
                continue
        if base == "conda" and len(cur) >= 4 and cur[1] == "run":
            idx = _skip_wrapper_flags(cur, 2, _CONDA_VALUE_FLAGS)
            cur = cur[idx:]
            continue
        if _PYTHON_BIN_RE.match(base):
            idx = 1
            unwrapped_py = False
            while idx < len(cur):
                tok = cur[idx]
                if tok == "-m" and idx + 1 < len(cur):
                    cur = [cur[idx + 1], *cur[idx + 2 :]]
                    unwrapped_py = True
                    break
                if tok.startswith("-m") and len(tok) > 2:
                    cur = [tok[2:], *cur[idx + 1 :]]
                    unwrapped_py = True
                    break
                if tok in {"-W", "-X"}:
                    idx += 2
                    continue
                if tok.startswith("-"):
                    idx += 1
                    continue
                break
            if unwrapped_py:
                continue
        break
    return cur


def _locate_subcommand_index(
    tokens: Sequence[str], rule: Mapping[str, Any]
) -> tuple[str | None, int]:
    """Finds the first non-flag subcommand token for rules requiring a subcommand."""
    global_value_flags = {str(f) for f in rule.get("global_value_flags", ())}
    ignore_prefixes = tuple(str(p) for p in rule.get("ignore_leading_prefixes", ()))
    idx = 1
    while idx < len(tokens):
        tok = tokens[idx]
        if tok in global_value_flags and "=" not in tok:
            idx += 2
            continue
        if tok.startswith("-") or (ignore_prefixes and tok.startswith(ignore_prefixes)):
            idx += 1
            continue
        return tok.lower(), idx
    return None, len(tokens)


def _matches_filter_flag(
    tok: str,
    filter_flags: frozenset[str],
    glued_flags: frozenset[str],
) -> bool:
    if tok in filter_flags or any(tok.startswith(f"{flag}=") for flag in filter_flags):
        return True
    return any(tok.startswith(flag) and not tok.startswith("--") for flag in glued_flags)


def _has_filtered_positional(
    positionals: Sequence[tuple[str, bool]],
    pos_cfg: Mapping[str, Any],
) -> bool:
    include_after_dd = bool(pos_cfg.get("include_after_double_dash", False))
    candidates = [tok for tok, after_dd in positionals if include_after_dd or not after_dd]
    if not candidates:
        return False
    sub_ignore = {str(v) for v in pos_cfg.get("subcommand_ignore_positionals", ())}
    if sub_ignore and candidates[0] in sub_ignore:
        return False
    ignore_values = {str(v) for v in pos_cfg.get("ignore_values", ())}
    ignore_suffixes = tuple(str(s) for s in pos_cfg.get("ignore_suffixes", ()))
    ignore_substrings = tuple(str(s) for s in pos_cfg.get("ignore_substrings", ()))
    for tok in candidates:
        if tok in ignore_values:
            continue
        if ignore_suffixes and tok.endswith(ignore_suffixes):
            continue
        if ignore_substrings and any(sub in tok for sub in ignore_substrings):
            continue
        return True
    return False


def _segment_matches_filter_rule(tokens: Sequence[str], rule: Mapping[str, Any]) -> bool:
    """Evaluates a single declarative filter rule against unwrapped command tokens."""
    if not tokens:
        return False
    commands = {str(c).lower() for c in rule.get("command", ()) if str(c).strip()}
    if not commands or os.path.basename(tokens[0]).lower() not in commands:
        return False

    sub_filters = {str(s).lower() for s in rule.get("subcommand_filters", ()) if str(s).strip()}
    raw_sub = rule.get("subcommand")
    required_subs: set[str] = set()
    if isinstance(raw_sub, str) and raw_sub.strip():
        required_subs = {raw_sub.strip().lower()}
    elif isinstance(raw_sub, Sequence) and not isinstance(raw_sub, (str, bytes)):
        required_subs = {str(s).strip().lower() for s in raw_sub if str(s).strip()}

    arg_start = 1
    if sub_filters or required_subs:
        sub_name, sub_idx = _locate_subcommand_index(tokens, rule)
        if sub_name is None:
            return False
        if sub_name in sub_filters:
            return True
        if required_subs and sub_name not in required_subs:
            return False
        arg_start = sub_idx + 1

    filter_flags = frozenset(str(f) for f in rule.get("filter_flags", ()) if str(f).strip())
    glued_flags = frozenset(str(f) for f in rule.get("glued_short_flags", ()) if str(f).strip())
    value_flags = frozenset(str(f) for f in rule.get("value_flags", ()) if str(f).strip())
    arg_patterns = tuple(str(p) for p in rule.get("filter_arg_patterns", ()) if str(p))
    pos_cfg = rule.get("positional_filter")
    has_pos_filter = isinstance(pos_cfg, Mapping)

    after_double_dash = False
    positionals: list[tuple[str, bool]] = []
    idx = arg_start
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--" and not after_double_dash:
            after_double_dash = True
            idx += 1
            continue
        if _matches_filter_flag(tok, filter_flags, glued_flags):
            return True
        if tok.startswith("-"):
            if tok in value_flags and "=" not in tok:
                idx += 2
            else:
                idx += 1
            continue
        if arg_patterns and any(pat in tok for pat in arg_patterns):
            return True
        if has_pos_filter:
            positionals.append((tok, after_double_dash))
        idx += 1

    if has_pos_filter and positionals:
        return _has_filtered_positional(positionals, pos_cfg)
    return False


def _pipefail_toggle(tokens: Sequence[str]) -> bool | None:
    """Returns ``True``/``False`` when ``set`` toggles ``pipefail``, else ``None``."""
    for idx in range(1, len(tokens) - 1):
        tok = tokens[idx]
        if tok.startswith("-") and not tok.startswith("--") and tok.endswith("o"):
            if tokens[idx + 1] == "pipefail":
                return True
        elif tok.startswith("+") and tok.endswith("o"):
            if tokens[idx + 1] == "pipefail":
                return False
    return None


def _has_masked_verification_exit_code(cmd_text: str) -> bool:
    """True when a verification segment's exit status is masked by a pipe or trailing separator.

    Detects pipelines without ``set -o pipefail`` (e.g. ``pytest | tail -20``) and
    verification pipelines followed by ``;``, ``||``, or newline (which overwrite ``$?``).
    """
    segments = _split_shell_segments_with_ops(cmd_text)
    if not segments:
        return False
    pipefail_enabled = False
    for i, (op, seg) in enumerate(segments):
        if op == "|":
            continue
        tokens = _tokenize_shell_segment(seg)
        if not tokens:
            continue
        if os.path.basename(tokens[0]).lower() == "set":
            toggled = _pipefail_toggle(tokens)
            if toggled is not None:
                pipefail_enabled = toggled
            continue
        if _is_non_verify_segment(tokens):
            continue
        end = i
        has_pipe = False
        while end + 1 < len(segments) and segments[end + 1][0] == "|":
            has_pipe = True
            end += 1
        if has_pipe and not pipefail_enabled:
            return True
        if end + 1 < len(segments) and segments[end + 1][0] in (";", "||", "\n"):
            return True
    return False


def _is_filtered_verification_command(
    cmd_text: str,
    filter_rules: Sequence[Mapping[str, Any]] = DEFAULT_FINISH_GATE_FILTER_RULES,
) -> bool:
    """True when any verification segment runs a filtered/subset check matching ``filter_rules``."""
    for op, seg in _split_shell_segments_with_ops(cmd_text):
        if op == "|":
            continue
        tokens = _tokenize_shell_segment(seg)
        if not tokens or _is_non_verify_segment(tokens):
            continue
        unwrapped = _unwrap_command_tokens(tokens)
        if any(_segment_matches_filter_rule(unwrapped, rule) for rule in filter_rules):
            return True
    return False


@dataclass
class HookContext:
    """Event payload passed to matching hooks."""

    event: str
    env: Environment | None = None
    memory: Memory | None = None
    tool_name: str = ""
    tool_call: ToolCall | None = None
    tool_args: dict[str, Any] | None = None
    exit_code: int | None = None
    output: str = ""
    step_index: int | None = None
    modifies_files: bool = False
    path: str | None = None
    tool_calls: Sequence[ToolCall] = ()
    tool_results: Sequence[ToolResult] = ()
    modifies_files_fn: Callable[[str], bool] | None = None
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HookDecision:
    """Structured result returned by a hook to surface feedback or stop execution."""

    message: str = ""
    block: bool = False
    stop_reason: str | None = None


@dataclass(frozen=True)
class HookOutcome:
    """Aggregated outcome across all hooks that ran for one event."""

    blocked: bool = False
    stop_reason: str | None = None
    messages: tuple[str, ...] = ()

    @property
    def combined_message(self) -> str:
        return "\n\n".join(m for m in self.messages if m)


@runtime_checkable
class HookProtocol(Protocol):
    """Protocol for pluggable lifecycle hooks."""

    name: str
    event: str

    def matches(self, ctx: HookContext) -> bool: ...

    def run(self, ctx: HookContext) -> HookDecision | str | None: ...


def _matches_tool_pattern(matcher: str | None, tool_name: str) -> bool:
    if not matcher or matcher == "*":
        return True
    if not tool_name:
        return False
    try:
        return re.fullmatch(matcher, tool_name) is not None
    except re.error:
        return fnmatch.fnmatch(tool_name, matcher)


def _matches_path_glob(path_glob: str | None, path: str | None) -> bool:
    if not path_glob:
        return True
    if not path:
        return False
    return fnmatch.fnmatch(path, path_glob) or fnmatch.fnmatch(Path(path).name, path_glob)


def _run_command_hook(
    command: str, name: str, timeout: float, ctx: HookContext
) -> HookDecision | str | None:
    stripped = command.strip()
    if not stripped:
        return None
    replacements = {
        "{path}": shlex.quote(ctx.path or ""),
        "{tool}": shlex.quote(ctx.tool_name),
        "{event}": shlex.quote(ctx.event),
    }
    rendered = stripped
    for token, value in replacements.items():
        if token in rendered:
            rendered = rendered.replace(token, value)

    if ctx.env is not None:
        exit_code, output = ctx.env.execute_bash(rendered, timeout=timeout)
    else:
        try:
            proc = subprocess.run(
                rendered,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            exit_code, output = proc.returncode, proc.stdout
        except subprocess.TimeoutExpired:
            exit_code, output = 124, f"[Hook '{name}' timed out after {timeout}s]"

    if exit_code == 0:
        return None
    cleaned = (output or "").strip()
    if not cleaned:
        cleaned = f"Hook '{name}' command exited with code {exit_code}."
    else:
        cleaned = _truncate_hook_output(cleaned, DEFAULT_MAX_HOOK_OUTPUT_CHARS)
    return HookDecision(message=cleaned, block=True) if ctx.event.startswith("pre_") else cleaned


class Hook:
    """Lifecycle hook backed by a Python callable or shell command."""

    def __init__(
        self,
        name: str,
        event: str,
        *,
        fn: Callable[[HookContext], HookDecision | str | None] | None = None,
        command: str | None = None,
        matcher: str | None = None,
        path_glob: str | None = None,
        only_on_success: bool = False,
        timeout: float = DEFAULT_HOOK_COMMAND_TIMEOUT,
        events: Iterable[str] | None = None,
    ):
        if event not in HOOK_EVENTS:
            raise ValueError(f"Unsupported hook event: '{event}'.")
        extra_events = tuple(dict.fromkeys(events)) if events is not None else (event,)
        for ev in extra_events:
            if ev not in HOOK_EVENTS:
                raise ValueError(f"Unsupported hook event: '{ev}'.")
        if event not in extra_events:
            extra_events = (event, *extra_events)
        if fn is None and (not isinstance(command, str) or not command.strip()):
            raise ValueError(f"Hook '{name}' must define either 'fn' or a non-empty 'command'.")
        self.name = name
        self.event = event
        self.events = extra_events
        self.fn = fn
        self.command = command
        self.matcher = matcher
        self.path_glob = path_glob
        self.only_on_success = only_on_success
        self.timeout = float(timeout)

    def matches(self, ctx: HookContext) -> bool:
        if ctx.event != self.event and ctx.event not in self.events:
            return False
        if self.only_on_success and ctx.exit_code is not None and ctx.exit_code != 0:
            return False
        if not _matches_tool_pattern(self.matcher, ctx.tool_name):
            return False
        return _matches_path_glob(self.path_glob, ctx.path)

    def run(self, ctx: HookContext) -> HookDecision | str | None:
        if self.fn is not None:
            return self.fn(ctx)
        assert self.command is not None
        return _run_command_hook(self.command, self.name, self.timeout, ctx)


@dataclass(frozen=True)
class _ExternalDiagnosticChecker:
    binary: str
    command: str
    timeout: float | None = None
    max_output_chars: int | None = None


def _normalize_extension(ext: Any) -> str:
    if not isinstance(ext, str):
        raise ValueError(f"Unsupported syntax diagnostics extension: {ext!r}. Expected string.")
    cleaned = ext.strip().lower()
    if not cleaned:
        raise ValueError("Syntax diagnostics extension cannot be empty.")
    if not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    if cleaned == "." or "/" in cleaned or "\\" in cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Unsupported syntax diagnostics extension: {ext!r}.")
    return cleaned


def _extract_command_binary(command: str) -> str:
    tokens = _tokenize_shell_segment(command)
    return tokens[0] if tokens else ""


def _read_edited_source(ctx: HookContext) -> str | None:
    if not ctx.path:
        return None
    if (
        ctx.tool_name == "write_file"
        and isinstance(ctx.tool_args, dict)
        and "content" in ctx.tool_args
    ):
        return str(ctx.tool_args["content"])
    if ctx.env is not None:
        try:
            resolved = ctx.env.resolve_path(ctx.path)
            if isinstance(resolved, Path) and resolved.is_file():
                return resolved.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None
    return None


def _python_syntax_hook(ctx: HookContext) -> str | None:
    """Built-in post-edit syntax check for ``.py`` files using stdlib ``ast.parse``."""
    if not ctx.path:
        return None
    source = _read_edited_source(ctx)
    if source is None:
        return None
    err = check_python_syntax(source, path_label=ctx.path)
    return f"[Post-edit diagnostics]\n{err}" if err else None


def _is_plain_host_environment(env: Any) -> tuple[bool, Any]:
    """Returns ``(True, base_env)`` when ``env`` runs shell commands directly on the local host."""
    from core.environment import Environment, GuardedEnvironment, ReadOnlyEnvironment

    seen: set[int] = set()
    cur = env
    while isinstance(cur, (GuardedEnvironment, ReadOnlyEnvironment)) and id(cur) not in seen:
        seen.add(id(cur))
        cur = cur._inner
    return (type(cur) is Environment), cur


def _is_host_binary_available(binary: str, env: Any) -> bool:
    if "/" in binary or (os.sep != "/" and os.sep in binary):
        candidate = Path(binary)
        if not candidate.is_absolute() and env is not None:
            workspace_dir = getattr(env, "workspace_dir", None)
            if isinstance(workspace_dir, Path):
                candidate = (workspace_dir / candidate).resolve()
        return candidate.is_file() and os.access(candidate, os.X_OK)
    return shutil.which(binary) is not None


def _resolve_diagnostic_target_path(ctx: HookContext) -> str:
    assert ctx.path is not None
    if ctx.env is not None:
        try:
            resolved = ctx.env.resolve_path(ctx.path)
            workspace_dir = getattr(ctx.env, "workspace_dir", None)
            if isinstance(resolved, Path) and isinstance(workspace_dir, Path):
                return resolved.relative_to(workspace_dir).as_posix()
        except Exception:
            pass
    return ctx.path


def _run_external_diagnostic_checker(
    checker: _ExternalDiagnosticChecker,
    ctx: HookContext,
    *,
    default_timeout: float,
    default_max_output_chars: int,
) -> str | None:
    if not ctx.path:
        return None
    eff_timeout = checker.timeout if checker.timeout is not None else default_timeout
    eff_max_chars = (
        checker.max_output_chars
        if checker.max_output_chars is not None
        else default_max_output_chars
    )
    target_path = _resolve_diagnostic_target_path(ctx)
    replacements = {
        "{path}": shlex.quote(target_path),
        "{tool}": shlex.quote(ctx.tool_name),
        "{event}": shlex.quote(ctx.event),
    }
    rendered = checker.command
    for token, value in replacements.items():
        if token in rendered:
            rendered = rendered.replace(token, value)

    if ctx.env is None:
        if not _is_host_binary_available(checker.binary, None):
            return None
        try:
            proc = subprocess.run(
                rendered,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=eff_timeout,
                encoding="utf-8",
                errors="replace",
            )
            exit_code, output = proc.returncode, proc.stdout
        except subprocess.TimeoutExpired:
            exit_code, output = 124, f"[Post-edit diagnostic timed out after {eff_timeout}s]"
    else:
        if not getattr(ctx.env, "is_running", True):
            return None
        is_host, base_env = _is_plain_host_environment(ctx.env)
        if is_host:
            if not _is_host_binary_available(checker.binary, base_env):
                return None
            exit_code, output = ctx.env.execute_bash(rendered, timeout=eff_timeout)
        else:
            guarded = (
                f"if ! command -v {shlex.quote(checker.binary)} >/dev/null 2>&1; then "
                f"printf '{_MISSING_BINARY_SENTINEL}\\n'; exit 0; fi\n"
                f"{rendered}"
            )
            exit_code, output = ctx.env.execute_bash(guarded, timeout=eff_timeout)
            if exit_code == 0 and (output or "").strip() == _MISSING_BINARY_SENTINEL:
                return None

    if exit_code == 0:
        return None
    cleaned = (output or "").strip()
    if not cleaned:
        cleaned = f"Diagnostic command for '{ctx.path}' exited with code {exit_code}."
    else:
        cleaned = _truncate_hook_output(cleaned, eff_max_chars)
    return f"[Post-edit diagnostics]\n{cleaned}"


def _parse_external_checker_entry(ext: str, raw: Any) -> _ExternalDiagnosticChecker | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        cmd = raw.strip()
        if not cmd:
            raise ValueError(f"External diagnostic command for '{ext}' cannot be empty.")
        binary = _extract_command_binary(cmd)
        if not binary:
            raise ValueError(f"Could not determine binary for external diagnostic '{ext}': {raw!r}")
        return _ExternalDiagnosticChecker(binary=binary, command=cmd)
    if isinstance(raw, Mapping):
        if raw.get("enabled") is False:
            return None
        raw_cmd = raw.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            raise ValueError(
                f"External diagnostic entry for '{ext}' must define a non-empty 'command'."
            )
        cmd = raw_cmd.strip()
        raw_binary = raw.get("binary")
        if raw_binary is None:
            binary = _extract_command_binary(cmd)
        elif isinstance(raw_binary, str) and raw_binary.strip():
            binary = raw_binary.strip()
        else:
            raise ValueError(
                f"External diagnostic entry for '{ext}' has invalid 'binary': {raw_binary!r}."
            )
        if not binary:
            raise ValueError(f"Could not determine binary for external diagnostic '{ext}': {cmd!r}")

        checker_timeout: float | None = None
        if raw.get("timeout") is not None:
            raw_t = raw["timeout"]
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)) or raw_t <= 0:
                raise ValueError(
                    f"External diagnostic timeout for '{ext}' must be positive, got {raw_t!r}."
                )
            checker_timeout = float(raw_t)

        checker_max_chars: int | None = None
        if raw.get("max_output_chars") is not None:
            raw_m = raw["max_output_chars"]
            if isinstance(raw_m, bool) or not isinstance(raw_m, int) or raw_m <= 0:
                raise ValueError(
                    f"External diagnostic max_output_chars for '{ext}' must be a positive int, got {raw_m!r}."
                )
            checker_max_chars = raw_m

        return _ExternalDiagnosticChecker(
            binary=binary,
            command=cmd,
            timeout=checker_timeout,
            max_output_chars=checker_max_chars,
        )
    raise ValueError(
        f"Unsupported external diagnostic entry for '{ext}': expected string, object, or null."
    )


def make_syntax_diagnostics_hook(
    *,
    builtin_validators: Mapping[str, str | bool | None] | None = None,
    external_checkers: Mapping[str, Mapping[str, Any] | str | bool | None] | None = None,
    enable_external: bool = DEFAULT_SYNTAX_DIAGNOSTICS_ENABLE_EXTERNAL,
    timeout: float = DEFAULT_HOOK_COMMAND_TIMEOUT,
    max_output_chars: int = DEFAULT_MAX_HOOK_OUTPUT_CHARS,
    matcher: str = "write_file|edit_file",
    name: str = PYTHON_SYNTAX_HOOK_NAME,
) -> Hook:
    """Creates a post-edit hook running in-process stdlib validators and optional external fast checkers."""
    if not isinstance(enable_external, bool):
        raise ValueError(
            f"Unsupported syntax diagnostics enable_external: {enable_external!r}. Must be bool."
        )
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(
            f"Unsupported syntax diagnostics timeout: {timeout!r}. Must be a positive number."
        )
    if (
        isinstance(max_output_chars, bool)
        or not isinstance(max_output_chars, int)
        or max_output_chars <= 0
    ):
        raise ValueError(
            f"Unsupported syntax diagnostics max_output_chars: {max_output_chars!r}. Must be a positive int."
        )
    eff_timeout = float(timeout)

    active_builtins: dict[str, str] = {}
    for raw_ext, raw_val in DEFAULT_SYNTAX_DIAGNOSTICS_BUILTIN_VALIDATORS.items():
        ext = _normalize_extension(raw_ext)
        if raw_val not in BUILTIN_SYNTAX_VALIDATORS:
            raise ValueError(
                f"Unsupported built-in syntax validator '{raw_val}' for '{ext}'. "
                f"Valid validators: {', '.join(sorted(BUILTIN_SYNTAX_VALIDATORS))}."
            )
        active_builtins[ext] = raw_val

    if builtin_validators is not None:
        if not isinstance(builtin_validators, Mapping):
            raise ValueError("syntax diagnostics builtin_validators must be a mapping.")
        for raw_ext, raw_val in builtin_validators.items():
            ext = _normalize_extension(raw_ext)
            if raw_val is None or raw_val is False or raw_val == "":
                active_builtins.pop(ext, None)
                continue
            if not isinstance(raw_val, str):
                raise ValueError(f"Unsupported built-in syntax validator for '{ext}': {raw_val!r}.")
            validator = raw_val.strip().lower()
            if validator not in BUILTIN_SYNTAX_VALIDATORS:
                raise ValueError(
                    f"Unsupported built-in syntax validator '{raw_val}' for '{ext}'. "
                    f"Valid validators: {', '.join(sorted(BUILTIN_SYNTAX_VALIDATORS))}."
                )
            active_builtins[ext] = validator

    active_externals: dict[str, _ExternalDiagnosticChecker] = {}
    for raw_ext, raw_cfg in DEFAULT_SYNTAX_DIAGNOSTICS_EXTERNAL_CHECKERS.items():
        ext = _normalize_extension(raw_ext)
        parsed = _parse_external_checker_entry(ext, raw_cfg)
        if parsed is not None:
            active_externals[ext] = parsed

    if external_checkers is not None:
        if not isinstance(external_checkers, Mapping):
            raise ValueError("syntax diagnostics external_checkers must be a mapping.")
        for raw_ext, raw_cfg in external_checkers.items():
            ext = _normalize_extension(raw_ext)
            parsed = _parse_external_checker_entry(ext, raw_cfg)
            if parsed is None:
                active_externals.pop(ext, None)
            else:
                active_externals[ext] = parsed

    def _run(ctx: HookContext) -> str | None:
        if not ctx.path:
            return None
        ext = Path(ctx.path).suffix.lower()
        if not ext:
            return None

        validator_name = active_builtins.get(ext)
        if validator_name is not None:
            source = _read_edited_source(ctx)
            if source is not None:
                err = BUILTIN_SYNTAX_VALIDATORS[validator_name](source, ctx.path)
                if err:
                    return (
                        f"[Post-edit diagnostics]\n{_truncate_hook_output(err, max_output_chars)}"
                    )

        if enable_external:
            checker = active_externals.get(ext)
            if checker is not None:
                return _run_external_diagnostic_checker(
                    checker,
                    ctx,
                    default_timeout=eff_timeout,
                    default_max_output_chars=max_output_chars,
                )
        return None

    return Hook(
        name=name,
        event=POST_TOOL,
        fn=_run,
        matcher=matcher,
        only_on_success=True,
        timeout=eff_timeout,
    )


def _is_oscillating(history: Sequence[str], threshold: int) -> bool:
    window = max(3, threshold)
    if len(history) < window:
        return False
    tail = history[-window:]
    return tail[0] != tail[1] and all(tail[i] == tail[i % 2] for i in range(window))


def _normalize_error_signature(
    tool_name: str, exit_code: int, output: str
) -> tuple[str, int, str] | None:
    """Builds a canonical error fingerprint from diagnostic output, stripping line/time noise."""
    cleaned = _ANSI_ESCAPE_RE.sub("", output or "").strip()
    if not cleaned:
        return None
    non_empty = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not non_empty:
        return None
    diag_lines = [line for line in non_empty if _DIAG_LINE_RE.search(line)]
    selected = (diag_lines or non_empty)[-5:]
    normalized_lines: list[str] = []
    for line in selected:
        norm = _HEX_ADDR_RE.sub("<HEX>", line)
        norm = _ISO_TS_RE.sub("<TS>", norm)
        norm = _DURATION_RE.sub("<DUR>", norm)
        norm = _LINE_COL_RE.sub(":N", norm)
        norm = _LINE_WORD_RE.sub("line N", norm)
        norm = " ".join(norm.lower().split())
        if norm:
            normalized_lines.append(norm)
    if not normalized_lines:
        return None
    digest = hashlib.sha256("\n".join(normalized_lines).encode("utf-8")).hexdigest()[:16]
    return (tool_name, exit_code, digest)


def _canonical_call_args(arguments: Any) -> str:
    """Serializes tool call arguments deterministically for loop signature comparisons."""
    if isinstance(arguments, dict):
        return json.dumps(arguments, sort_keys=True, default=str)
    return str(arguments)


def make_doom_loop_hook(
    threshold: int = DEFAULT_DOOM_LOOP_THRESHOLD,
    max_nudges: int = DEFAULT_DOOM_LOOP_MAX_NUDGES,
    *,
    thrash_threshold: int = DEFAULT_DOOM_LOOP_THRASH_THRESHOLD,
    repeat_threshold: int = DEFAULT_DOOM_LOOP_REPEAT_THRESHOLD,
    name: str = DOOM_LOOP_HOOK_NAME,
) -> Hook:
    """Creates a stateful ``post_step`` hook detecting repeated failures, no-op loops, edit oscillation, and error thrashing."""
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 0:
        raise ValueError(f"Unsupported doom-loop threshold: {threshold!r}. Must be >= 0.")
    if isinstance(max_nudges, bool) or not isinstance(max_nudges, int) or max_nudges < 0:
        raise ValueError(f"Unsupported doom-loop max_nudges: {max_nudges!r}. Must be >= 0.")
    if (
        isinstance(thrash_threshold, bool)
        or not isinstance(thrash_threshold, int)
        or thrash_threshold < 0
    ):
        raise ValueError(
            f"Unsupported doom-loop thrash_threshold: {thrash_threshold!r}. Must be >= 0."
        )
    if (
        isinstance(repeat_threshold, bool)
        or not isinstance(repeat_threshold, int)
        or repeat_threshold < 0
    ):
        raise ValueError(
            f"Unsupported doom-loop repeat_threshold: {repeat_threshold!r}. Must be >= 0."
        )

    def _run(ctx: HookContext) -> HookDecision | None:
        if (
            threshold <= 0 and thrash_threshold <= 0 and repeat_threshold <= 0
        ) or not ctx.tool_calls:
            return None

        state = ctx.state.setdefault(
            name,
            {
                "last_failure_sig": None,
                "failure_streak": 0,
                "edit_history": {},
                "error_sig": None,
                "error_streak": 0,
                "last_success_sig": None,
                "success_streak": 0,
                "nudges_sent": 0,
            },
        )
        results_by_id = {r.call_id: r for r in ctx.tool_results if r.call_id}
        failing_sigs: list[tuple[str, str, int]] = []
        success_sigs: list[tuple[str, str, int, str]] = []
        step_error_sigs: list[tuple[str, int, str]] = []
        succeeded_non_modifiers: set[str] = set()
        any_file_modified = False
        edit_reason = ""

        for idx, call in enumerate(ctx.tool_calls):
            result = results_by_id.get(call.id) or (
                ctx.tool_results[idx] if idx < len(ctx.tool_results) else None
            )
            exit_code = result.exit_code if result is not None else 0
            is_modifier = (
                ctx.modifies_files_fn(call.name)
                if ctx.modifies_files_fn is not None
                else call.name in {"write_file", "edit_file"}
            )
            if (
                exit_code == 0
                and is_modifier
                and isinstance(call.arguments, dict)
                and call.arguments.get("path")
            ):
                any_file_modified = True
                raw_path = str(call.arguments["path"])
                norm_path = os.path.normpath(raw_path)
                digest: str | None = None
                if ctx.env is not None:
                    try:
                        resolved = ctx.env.resolve_path(raw_path)
                        norm_path = str(resolved)
                        if isinstance(resolved, Path) and resolved.is_file():
                            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
                    except Exception:
                        digest = None
                if digest is None and call.name == "write_file" and "content" in call.arguments:
                    digest = hashlib.sha256(
                        str(call.arguments["content"]).encode("utf-8", errors="replace")
                    ).hexdigest()
                if digest is not None:
                    hist: list[str] = state["edit_history"].setdefault(norm_path, [])
                    hist.append(digest)
                    if threshold > 0 and _is_oscillating(hist, threshold):
                        edit_reason = (
                            f"Edit oscillation detected on '{raw_path}' "
                            "(repeatedly reverting between prior file states)."
                        )
                    elif (
                        threshold >= 2
                        and len(hist) >= threshold
                        and len(set(hist[-threshold:])) == 1
                    ):
                        edit_reason = (
                            f"Repeated identical edit state on '{raw_path}' ({threshold} times)."
                        )
            elif exit_code == 0 and not is_modifier:
                succeeded_non_modifiers.add(call.name)
                if repeat_threshold > 0:
                    canon_args = _canonical_call_args(call.arguments)
                    out_text = (result.output if result is not None else "") or ""
                    out_digest = hashlib.sha256(
                        out_text.encode("utf-8", errors="replace")
                    ).hexdigest()[:16]
                    success_sigs.append((call.name, canon_args, exit_code, out_digest))
            elif exit_code != 0:
                canon_args = _canonical_call_args(call.arguments)
                failing_sigs.append((call.name, canon_args, exit_code))
                if thrash_threshold > 0 and not is_modifier:
                    err_sig = _normalize_error_signature(
                        call.name, exit_code, result.output if result is not None else ""
                    )
                    if err_sig is not None:
                        step_error_sigs.append(err_sig)

        if any_file_modified or not failing_sigs or threshold <= 0:
            state["last_failure_sig"] = None
            state["failure_streak"] = 0
        else:
            sig = tuple(failing_sigs)
            if sig == state["last_failure_sig"]:
                state["failure_streak"] += 1
            else:
                state["last_failure_sig"] = sig
                state["failure_streak"] = 1

        if step_error_sigs:
            combined_err_sig = tuple(step_error_sigs)
            if combined_err_sig == state["error_sig"]:
                state["error_streak"] += 1
            else:
                state["error_sig"] = combined_err_sig
                state["error_streak"] = 1
        elif state["error_sig"]:
            failing_tools = {s[0] for s in state["error_sig"]}
            if failing_tools & succeeded_non_modifiers:
                state["error_sig"] = None
                state["error_streak"] = 0

        if any_file_modified or failing_sigs or not success_sigs or repeat_threshold <= 0:
            state["last_success_sig"] = None
            state["success_streak"] = 0
        else:
            s_sig = tuple(success_sigs)
            if s_sig == state["last_success_sig"]:
                state["success_streak"] += 1
            else:
                state["last_success_sig"] = s_sig
                state["success_streak"] = 1

        reason = ""
        if threshold > 0 and state["failure_streak"] >= threshold:
            names = ", ".join(sorted({s[0] for s in state["last_failure_sig"] or ()}))
            reason = (
                f"Repeated identical failing tool call ({names}) "
                f"{state['failure_streak']} consecutive times."
            )
        elif edit_reason:
            reason = edit_reason
        elif step_error_sigs and thrash_threshold > 0 and state["error_streak"] >= thrash_threshold:
            names = ", ".join(sorted({s[0] for s in state["error_sig"] or ()}))
            reason = (
                f"Repeated identical error signature from ({names}) "
                f"{state['error_streak']} times despite edits."
            )
        elif repeat_threshold > 0 and state["success_streak"] >= repeat_threshold:
            names = ", ".join(sorted({s[0] for s in state["last_success_sig"] or ()}))
            reason = (
                f"Repeated identical no-op tool call ({names}) "
                f"{state['success_streak']} consecutive times with identical output."
            )

        if not reason:
            return None

        if state["nudges_sent"] < max_nudges:
            state["nudges_sent"] += 1
            if ctx.memory is not None:
                ctx.memory.add_user(
                    f"[Loop guard] {reason} Step back and reconsider your approach: "
                    "re-read the relevant file(s) or error output carefully, verify your "
                    "assumptions, and try a different fix instead of repeating the same "
                    "edits or failing calls."
                )
            return HookDecision(message=f"Loop guard: {reason}", block=False)

        return HookDecision(message=reason, block=True, stop_reason=DOOM_LOOP)

    return Hook(name=name, event=POST_STEP, fn=_run)


def make_finish_verification_hook(
    max_blocks: int = DEFAULT_FINISH_GATE_MAX_BLOCKS,
    *,
    verify_tools: Iterable[str] = DEFAULT_FINISH_GATE_VERIFY_TOOLS,
    verify_command_pattern: str | None = None,
    require_unfiltered: bool = DEFAULT_FINISH_GATE_REQUIRE_UNFILTERED,
    filter_rules: Sequence[Mapping[str, Any]] | None = None,
    name: str = FINISH_VERIFICATION_HOOK_NAME,
) -> Hook:
    """Creates a multi-event hook gating ``finish`` until edits are followed by passing verification."""
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) or max_blocks < 0:
        raise ValueError(f"Unsupported finish-gate max_blocks: {max_blocks!r}. Must be >= 0.")
    if not isinstance(require_unfiltered, bool):
        raise ValueError(
            f"Unsupported finish-gate require_unfiltered: {require_unfiltered!r}. Must be bool."
        )
    verify_list = [verify_tools] if isinstance(verify_tools, str) else list(verify_tools)
    verify_tool_set: frozenset[str] = frozenset(
        str(t).strip() for t in verify_list if str(t).strip()
    )
    compiled_pattern = re.compile(verify_command_pattern) if verify_command_pattern else None
    active_filter_rules: tuple[Mapping[str, Any], ...] = (
        tuple(filter_rules) if filter_rules is not None else DEFAULT_FINISH_GATE_FILTER_RULES
    )

    def _run(ctx: HookContext) -> HookDecision | None:
        state = ctx.state.setdefault(
            name,
            {
                "dirty_files": [],
                "last_verify_failed": False,
                "last_verify_command": "",
                "last_verify_exit_code": 0,
                "last_verify_filtered": False,
                "last_filtered_command": "",
                "last_verify_masked": False,
                "last_masked_command": "",
                "blocks_sent": 0,
            },
        )
        if ctx.event == POST_TOOL:
            if ctx.modifies_files and (ctx.exit_code is None or ctx.exit_code == 0):
                label = str(ctx.path or "<workspace>")
                if label not in state["dirty_files"]:
                    state["dirty_files"].append(label)
                state["last_verify_failed"] = False
                state["last_verify_filtered"] = False
                state["last_filtered_command"] = ""
                state["last_verify_masked"] = False
                state["last_masked_command"] = ""
            elif ctx.tool_name in verify_tool_set:
                cmd_text = ""
                if isinstance(ctx.tool_args, dict) and ctx.tool_args.get("command") is not None:
                    cmd_text = str(ctx.tool_args.get("command"))
                if compiled_pattern is not None:
                    if not compiled_pattern.search(cmd_text):
                        return None
                elif ctx.tool_name == "bash" and _is_non_verification_command(cmd_text):
                    return None
                state["last_verify_command"] = " ".join(cmd_text.split())[:120]
                code = 0 if ctx.exit_code is None else int(ctx.exit_code)
                state["last_verify_exit_code"] = code
                is_filtered = bool(
                    require_unfiltered
                    and cmd_text
                    and _is_filtered_verification_command(cmd_text, active_filter_rules)
                )
                is_masked = bool(
                    ctx.tool_name == "bash"
                    and cmd_text
                    and _has_masked_verification_exit_code(cmd_text)
                )
                if code == 0:
                    if is_filtered:
                        state["last_verify_failed"] = False
                        if state["dirty_files"]:
                            state["last_verify_filtered"] = True
                            state["last_filtered_command"] = state["last_verify_command"]
                            state["last_verify_masked"] = False
                            state["last_masked_command"] = ""
                        return None
                    if is_masked:
                        state["last_verify_failed"] = False
                        if state["dirty_files"]:
                            state["last_verify_masked"] = True
                            state["last_masked_command"] = state["last_verify_command"]
                        return None
                    state["dirty_files"] = []
                    state["last_verify_failed"] = False
                    state["last_verify_filtered"] = False
                    state["last_filtered_command"] = ""
                    state["last_verify_masked"] = False
                    state["last_masked_command"] = ""
                    state["blocks_sent"] = 0
                else:
                    state["last_verify_failed"] = True
                    state["last_verify_masked"] = False
                    state["last_masked_command"] = ""
                    if is_filtered and state["dirty_files"]:
                        state["last_verify_filtered"] = True
                        state["last_filtered_command"] = state["last_verify_command"]
                    else:
                        state["last_verify_filtered"] = False
                        state["last_filtered_command"] = ""
            return None

        if ctx.event != PRE_TOOL or ctx.tool_name != "finish":
            return None

        reasons: list[str] = []
        if state["last_verify_failed"]:
            cmd_note = (
                f" (`{state['last_verify_command']}`)" if state["last_verify_command"] else ""
            )
            reasons.append(
                f"the most recent verification check{cmd_note} exited with code {state['last_verify_exit_code']}"
            )
        elif state["last_verify_filtered"]:
            filtered_note = (
                f" (`{state['last_filtered_command']}`)" if state["last_filtered_command"] else ""
            )
            reasons.append(
                f"the post-edit verification command{filtered_note} only ran a filtered/subset check"
            )
        elif state["last_verify_masked"]:
            masked_note = (
                f" (`{state['last_masked_command']}`)" if state["last_masked_command"] else ""
            )
            reasons.append(
                f"the post-edit verification command{masked_note} may mask its exit code via a pipeline or separator"
            )
        if state["dirty_files"]:
            preview = ", ".join(state["dirty_files"][:5])
            extra = (
                f" (+{len(state['dirty_files']) - 5} more)" if len(state["dirty_files"]) > 5 else ""
            )
            if state["last_verify_filtered"]:
                reasons.append(
                    f"modified file(s) [{preview}{extra}] still require an unfiltered verification run"
                )
            elif state["last_verify_masked"]:
                reasons.append(
                    f"modified file(s) [{preview}{extra}] still require an unmasked verification exit code"
                )
            else:
                reasons.append(
                    f"modified file(s) [{preview}{extra}] have not been verified since edit"
                )

        if not reasons or state["blocks_sent"] >= max_blocks:
            return None

        state["blocks_sent"] += 1
        if state["last_verify_filtered"] and not state["last_verify_failed"]:
            guidance = (
                "Run an unfiltered test suite or package check (without test-selection filters) "
                "and confirm it exits 0 before calling `finish`."
            )
        elif state["last_verify_masked"] and not state["last_verify_failed"]:
            guidance = (
                "Re-run the verification command with `set -o pipefail` (or without piping/chaining "
                "`;`/`||`) and confirm it exits 0 before calling `finish`."
            )
        else:
            guidance = (
                "Run the relevant tests or checks and confirm they exit 0 before calling `finish`."
            )
        return HookDecision(
            block=True,
            message=f"[Verification gate] Cannot finish yet because {' and '.join(reasons)}. {guidance}",
        )

    return Hook(name=name, event=PRE_TOOL, events=(PRE_TOOL, POST_TOOL), fn=_run)


def _original_task_text(memory: Memory | None, max_chars: int) -> str:
    """Returns the genuine user instructions in ``memory``, bounded to ``max_chars``.

    Autonomous runs have a single user message (the task). Interactive sessions
    accumulate one user message per turn, interleaved with harness nudges and
    compaction summaries (also ``role="user"``); bracket-prefixed injections such
    as ``[Loop guard]``/``[Harness guard]``/``[Context Compaction Summary]`` are
    excluded. Multiple genuine turns are joined in order; when truncating a
    multi-turn concatenation the most recent turns are kept, while a single long
    task keeps its head (where the spec clauses live).
    """
    if memory is None or max_chars <= 0:
        return ""
    texts: list[str] = []
    for message in memory.messages:
        if message.role != "user":
            continue
        text = render_content_text(message.content).strip()
        if not text or text.startswith("["):
            continue
        texts.append(text)
    if not texts:
        return ""
    if len(texts) == 1:
        text = texts[0]
        if len(text) > max_chars:
            return f"{text[:max_chars].rstrip()}\n... [truncated]"
        return text
    joined = "\n\n".join(texts)
    if len(joined) <= max_chars:
        return joined
    marker = "... [truncated]\n"
    return marker + joined[-(max_chars - len(marker)) :].lstrip()


def _workspace_patch_digest(env: Environment | None) -> str | None:
    """Digests the uncommitted workspace diff; ``""`` when clean, ``None`` when undeterminable."""
    getter = getattr(env, "get_git_patch", None)
    if not callable(getter):
        return None
    try:
        patch = getter()
    except Exception:
        return None
    if not patch:
        return ""
    return hashlib.sha256(patch.encode("utf-8", errors="replace")).hexdigest()


def _invokes_review_agent(tool_args: Mapping[str, Any] | None, agent: str) -> bool:
    """True when a ``subagent`` call targets the review agent (single-task or ``tasks`` form)."""
    if not isinstance(tool_args, Mapping):
        return False
    raw = tool_args.get("agent")
    if isinstance(raw, str) and raw.strip().lower() == agent.lower():
        return True
    tasks = tool_args.get("tasks")
    if isinstance(tasks, Sequence) and not isinstance(tasks, (str, bytes)):
        return any(
            isinstance(entry, Mapping)
            and isinstance(entry.get("agent"), str)
            and str(entry["agent"]).strip().lower() == agent.lower()
            for entry in tasks
        )
    return False


def make_finish_review_hook(
    max_blocks: int = DEFAULT_FINISH_REVIEW_GATE_MAX_BLOCKS,
    *,
    agent: str = DEFAULT_FINISH_REVIEW_GATE_AGENT,
    max_task_chars: int = DEFAULT_FINISH_REVIEW_GATE_MAX_TASK_CHARS,
    model: str | None = DEFAULT_FINISH_REVIEW_GATE_MODEL,
    effort: str | None = DEFAULT_FINISH_REVIEW_GATE_EFFORT,
    max_cost_usd: float | None = DEFAULT_FINISH_REVIEW_GATE_MAX_COST_USD,
    name: str = FINISH_REVIEW_HOOK_NAME,
) -> Hook:
    """Creates a hook blocking ``finish`` until one blind review subagent pass covers the edits.

    The gate only evaluates when the agent itself calls ``finish`` (it never fires on
    ``max_steps``, ``doom_loop``, timeouts, or other harness-driven stops). It is a
    nudge: after ``max_blocks`` blocks the next ``finish`` is allowed so a run can never
    deadlock. The review subagent runs in a clean ``Memory``; the block message hands the
    parent the verbatim original task so the review stays independent of the author's framing.
    """
    if isinstance(max_blocks, bool) or not isinstance(max_blocks, int) or max_blocks < 0:
        raise ValueError(
            f"Unsupported finish-review-gate max_blocks: {max_blocks!r}. Must be >= 0."
        )
    if (
        isinstance(max_task_chars, bool)
        or not isinstance(max_task_chars, int)
        or max_task_chars < 0
    ):
        raise ValueError(
            f"Unsupported finish-review-gate max_task_chars: {max_task_chars!r}. Must be >= 0."
        )
    agent_name = str(agent).strip()
    if not agent_name:
        raise ValueError("finish-review-gate agent must be a non-empty subagent name.")
    model_name = str(model).strip() if model is not None else ""
    if model is not None and not model_name:
        raise ValueError("finish-review-gate model must be a non-empty string when provided.")
    effort_name = str(effort).strip() if effort is not None else ""
    if effort is not None and not effort_name:
        raise ValueError("finish-review-gate effort must be a non-empty string when provided.")
    if max_cost_usd is not None and (
        isinstance(max_cost_usd, bool)
        or not isinstance(max_cost_usd, (int, float))
        or not max_cost_usd > 0
    ):
        raise ValueError(
            f"Unsupported finish-review-gate max_cost_usd: {max_cost_usd!r}. Must be > 0."
        )

    lock = threading.Lock()

    def _run(ctx: HookContext) -> HookDecision | None:
        with lock:
            state = ctx.state.setdefault(
                name,
                {
                    "edited": False,
                    "dirty_since_review": False,
                    "reviews": 0,
                    "reviewed_digest": None,
                    "blocks_sent": 0,
                },
            )
            if ctx.event == POST_TOOL:
                code = 0 if ctx.exit_code is None else int(ctx.exit_code)
                if code != 0:
                    return None
                if ctx.tool_name == "subagent" and _invokes_review_agent(ctx.tool_args, agent_name):
                    state["reviews"] += 1
                    state["dirty_since_review"] = False
                    state["blocks_sent"] = 0
                    state["reviewed_digest"] = _workspace_patch_digest(ctx.env)
                elif ctx.modifies_files:
                    state["edited"] = True
                    state["dirty_since_review"] = True
                return None

            if ctx.event != PRE_TOOL or ctx.tool_name != "finish":
                return None

            digest = _workspace_patch_digest(ctx.env)
            if state["reviews"] == 0:
                needs_review = bool(state["edited"] or digest)
                reason = "no blind review has run on your changes yet"
            else:
                needs_review = bool(
                    state["dirty_since_review"]
                    or (digest is not None and digest != state["reviewed_digest"])
                )
                reason = "you changed files after the last blind review"
            if not needs_review or state["blocks_sent"] >= max_blocks:
                return None

            state["blocks_sent"] += 1
            task_text = _original_task_text(ctx.memory, max_task_chars)
            task_block = (
                f"\n\n<original_task>\n{task_text}\n</original_task>"
                if task_text
                else " (the original task statement you were given)"
            )
            overrides = ""
            if model_name:
                overrides += f', `model="{model_name}"`'
            if effort_name:
                overrides += f', `effort="{effort_name}"`'
            if max_cost_usd is not None:
                overrides += f" (this review pass is capped at ${float(max_cost_usd):.4f})"
            return HookDecision(
                block=True,
                message=(
                    f"[Review gate] Cannot finish yet: {reason}. Call the `subagent` tool with "
                    f'agent="{agent_name}"{overrides} and `task` set to the USER INSTRUCTIONS below, verbatim '
                    "(do not summarize your work or hint at what you tested): it reviews with a "
                    "clean context from the task and `git diff`, writes and runs adversarial "
                    "tests, and fixes missed edge cases in place. When it returns, address "
                    f"anything it marks UNRESOLVED, then call `finish` again.{task_block}"
                ),
            )

    return Hook(name=name, event=PRE_TOOL, events=(PRE_TOOL, POST_TOOL), fn=_run)


def _genuine_user_turn_signature(memory: Memory | None) -> tuple[int, str] | None:
    """Returns ``(genuine_turn_count, last_genuine_user_text)`` or ``None`` without memory."""
    if memory is None:
        return None
    count = 0
    last_text = ""
    for message in memory.messages:
        if message.role != "user":
            continue
        text = render_content_text(message.content).strip()
        if not text or text.startswith("["):
            continue
        count += 1
        last_text = text
    return (count, last_text)


def make_review_loop_guard_hook(
    max_per_turn: int = DEFAULT_REVIEW_LOOP_MAX_PER_TURN,
    *,
    agents: Sequence[str] = DEFAULT_REVIEW_LOOP_AGENTS,
    name: str = REVIEW_LOOP_GUARD_HOOK_NAME,
) -> Hook:
    """Caps review subagent passes per genuine user turn so reviews cannot spin indefinitely.

    The counter resets on every ``pre_turn`` and whenever a new genuine user message
    appears in ``Memory``, so long multi-turn interactive sessions can run fresh reviews
    on subsequent user requests without ever hitting a session-wide ceiling.
    """
    if isinstance(max_per_turn, bool) or not isinstance(max_per_turn, int) or max_per_turn < 0:
        raise ValueError(f"Unsupported review-loop max_per_turn: {max_per_turn!r}. Must be >= 0.")
    if isinstance(agents, (str, bytes)) or not isinstance(agents, Sequence):
        raise ValueError(f"Unsupported review-loop agents: {agents!r}. Expected sequence of names.")
    normalized_agents: list[str] = []
    for raw in agents:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                f"Unsupported review-loop agent entry: {raw!r}. Must be a non-empty string."
            )
        token = raw.strip().lower()
        if token not in normalized_agents:
            normalized_agents.append(token)
    if not normalized_agents:
        raise ValueError("review-loop agents must contain at least one subagent name.")
    target_agents = tuple(normalized_agents)

    lock = threading.Lock()

    def _run(ctx: HookContext) -> HookDecision | None:
        with lock:
            state = ctx.state.setdefault(
                name,
                {
                    "reviews_in_turn": 0,
                    "in_flight": 0,
                    "turn_sig": None,
                },
            )
            state.setdefault("in_flight", 0)
            if ctx.event == PRE_TURN:
                state["reviews_in_turn"] = 0
                state["in_flight"] = 0
                state["turn_sig"] = _genuine_user_turn_signature(ctx.memory)
                return None

            if ctx.tool_name != "subagent" or not any(
                _invokes_review_agent(ctx.tool_args, agent_name) for agent_name in target_agents
            ):
                return None

            sig = _genuine_user_turn_signature(ctx.memory)
            if sig is not None:
                if state["turn_sig"] is not None and sig != state["turn_sig"]:
                    state["reviews_in_turn"] = 0
                    state["in_flight"] = 0
                state["turn_sig"] = sig

            if ctx.event == POST_TOOL:
                if state["in_flight"] > 0:
                    state["in_flight"] -= 1
                code = 0 if ctx.exit_code is None else int(ctx.exit_code)
                if code == 0:
                    state["reviews_in_turn"] += 1
                return None

            if ctx.event == PRE_TOOL and max_per_turn > 0:
                if state["reviews_in_turn"] + state["in_flight"] >= max_per_turn:
                    in_flight_note = (
                        f" and {state['in_flight']} in flight" if state["in_flight"] > 0 else ""
                    )
                    return HookDecision(
                        block=True,
                        message=(
                            f"[Review loop guard] Already completed {state['reviews_in_turn']} review "
                            f"pass(es){in_flight_note} in the current user turn (limit: {max_per_turn}). "
                            "Do not re-invoke the review subagent again this turn; resolve any remaining "
                            "valid issues directly, verify with tests/checks, and finish or respond."
                        ),
                    )
                state["in_flight"] += 1
            return None

    return Hook(name=name, event=PRE_TOOL, events=(PRE_TURN, PRE_TOOL, POST_TOOL), fn=_run)


def build_default_hooks() -> list[Hook]:
    """Returns built-in default hooks registered on new harnesses and registries."""
    return [
        make_syntax_diagnostics_hook(),
        make_doom_loop_hook(),
        make_review_loop_guard_hook(),
    ]


class HookRegistry:
    """Ordered registry of lifecycle hooks with name-based removal and disabling."""

    def __init__(self, hooks: Iterable[HookProtocol] = ()):
        self._hooks: list[HookProtocol] = []
        self._disabled: set[str] = set()
        for hook in hooks:
            self.register(hook)

    @classmethod
    def empty(cls) -> HookRegistry:
        return cls()

    @classmethod
    def with_defaults(cls) -> HookRegistry:
        return cls(build_default_hooks())

    def register(self, hook: HookProtocol) -> None:
        if hook.event not in HOOK_EVENTS:
            raise ValueError(f"Unsupported hook event: '{hook.event}'.")
        if not hook.name:
            raise ValueError("Hook name cannot be empty.")
        canon = _canonical_hook_name(hook.name)
        self._disabled.discard(hook.name)
        self._disabled.discard(canon)
        self._hooks = [h for h in self._hooks if _canonical_hook_name(h.name) != canon]
        self._hooks.append(hook)

    def unregister(self, name: str) -> bool:
        canon = _canonical_hook_name(name)
        before = len(self._hooks)
        self._hooks = [h for h in self._hooks if _canonical_hook_name(h.name) != canon]
        return len(self._hooks) < before

    def disable(self, name: str) -> bool:
        self._disabled.add(_canonical_hook_name(name))
        return self.unregister(name)

    def get(self, name: str) -> HookProtocol | None:
        canon = _canonical_hook_name(name)
        return next((h for h in self._hooks if _canonical_hook_name(h.name) == canon), None)

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def list_hooks(self, event: str | None = None) -> list[HookProtocol]:
        if event is None:
            return list(self._hooks)
        return [h for h in self._hooks if h.event == event or event in getattr(h, "events", ())]

    def run(self, event: str, ctx: HookContext) -> HookOutcome:
        if not self._hooks:
            return HookOutcome()

        messages: list[str] = []
        for hook in list(self._hooks):
            if hook.event != event and event not in getattr(hook, "events", ()):
                continue
            try:
                if not hook.matches(ctx):
                    continue
                result = hook.run(ctx)
            except Exception as exc:
                msg = f"Hook '{hook.name}' error: {exc}"
                if msg not in messages:
                    messages.append(msg)
                continue

            if result is None:
                continue
            if isinstance(result, HookDecision):
                cleaned = result.message.strip()
                if cleaned and cleaned not in messages:
                    messages.append(cleaned)
                if result.block:
                    return HookOutcome(
                        blocked=True,
                        stop_reason=result.stop_reason,
                        messages=tuple(messages),
                    )
            else:
                cleaned = str(result).strip()
                if cleaned and cleaned not in messages:
                    messages.append(cleaned)

        return HookOutcome(blocked=False, messages=tuple(messages))


def parse_hook_specs(raw: Any, *, scope: str = "explicit") -> list[dict[str, Any]]:
    """Normalizes ``hooks`` config structures (event-mapped dict or list) into flat dicts."""
    if not raw:
        return []
    specs: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        for event, entries in raw.items():
            if event not in HOOK_EVENTS:
                raise ValueError(
                    f"Unsupported hook event '{event}' in {scope} hooks config. "
                    f"Valid events: {', '.join(sorted(HOOK_EVENTS))}"
                )
            for item in entries if isinstance(entries, list) else [entries]:
                if not isinstance(item, Mapping):
                    raise ValueError(f"Invalid hook entry under '{event}': expected object.")
                specs.append({"event": event, **item, "_scope": scope})
        return specs

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if not isinstance(item, Mapping) or item.get("event") not in HOOK_EVENTS:
                raise ValueError(f"Invalid or missing hook event in {scope} hooks list.")
            specs.append({**item, "_scope": scope})
        return specs

    raise ValueError("Invalid hooks config: expected an event mapping or list of hooks.")


def build_hook_registry(
    *,
    include_defaults: bool = True,
    hook_specs: Sequence[Mapping[str, Any]] = (),
    extra_hooks: Iterable[HookProtocol | Mapping[str, Any]] = (),
    disabled_hooks: Iterable[str] = (),
    trust_project_hooks: bool = False,
    finish_verification_gate: bool = False,
    finish_gate_require_unfiltered: bool = DEFAULT_FINISH_GATE_REQUIRE_UNFILTERED,
    finish_review_gate: bool = False,
    finish_review_gate_model: str | None = DEFAULT_FINISH_REVIEW_GATE_MODEL,
    finish_review_gate_effort: str | None = DEFAULT_FINISH_REVIEW_GATE_EFFORT,
    finish_review_gate_max_cost_usd: float | None = DEFAULT_FINISH_REVIEW_GATE_MAX_COST_USD,
) -> HookRegistry:
    """Builds a :class:`HookRegistry` from defaults, config specs, and explicit hooks."""
    registry = HookRegistry.with_defaults() if include_defaults else HookRegistry.empty()
    if finish_verification_gate:
        registry.register(
            make_finish_verification_hook(require_unfiltered=finish_gate_require_unfiltered)
        )
    if finish_review_gate:
        registry.register(
            make_finish_review_hook(
                model=finish_review_gate_model,
                effort=finish_review_gate_effort,
                max_cost_usd=finish_review_gate_max_cost_usd,
            )
        )
    disabled: set[str] = {str(n).strip() for n in disabled_hooks if str(n).strip()}
    warned_untrusted = False

    def _spec_defines_untrusted_command(spec: Mapping[str, Any]) -> bool:
        if "command" in spec:
            return True
        ext_checkers = spec.get("external_checkers")
        if isinstance(ext_checkers, Mapping):
            for cfg in ext_checkers.values():
                if cfg is None or cfg is False:
                    continue
                if isinstance(cfg, Mapping) and cfg.get("enabled") is False:
                    continue
                return True
        elif ext_checkers is not None:
            return True
        return False

    def _apply_spec(spec: Mapping[str, Any], idx: int) -> None:
        nonlocal warned_untrusted
        event = str(spec.get("event") or "")
        name = str(spec.get("name") or "").strip() or f"{event}_hook_{idx}"
        if spec.get("enabled") is False:
            disabled.add(name)
            return
        if (
            spec.get("_scope") in ("project", "path")
            and not trust_project_hooks
            and _spec_defines_untrusted_command(spec)
        ):
            if not warned_untrusted:
                if spec.get("_scope") == "project":
                    print(
                        "⚠️ Warning: Skipping untrusted project hook(s) in .microharness/config.json. "
                        "Pass --trust-project-tools to enable.",
                        file=sys.stderr,
                    )
                else:
                    print(
                        "⚠️ Warning: Skipping untrusted preset hook(s) in untrusted preset config.json. "
                        "Pass --trust-project-tools to enable.",
                        file=sys.stderr,
                    )
                warned_untrusted = True
            return

        if (
            _canonical_hook_name(name) == PYTHON_SYNTAX_HOOK_NAME
            and "command" not in spec
            and "fn" not in spec
        ):
            registry.register(
                make_syntax_diagnostics_hook(
                    builtin_validators=spec.get("builtin_validators"),
                    external_checkers=spec.get("external_checkers"),
                    enable_external=spec.get(
                        "enable_external", DEFAULT_SYNTAX_DIAGNOSTICS_ENABLE_EXTERNAL
                    ),
                    timeout=spec.get("timeout", DEFAULT_HOOK_COMMAND_TIMEOUT),
                    max_output_chars=spec.get("max_output_chars", DEFAULT_MAX_HOOK_OUTPUT_CHARS),
                    matcher=str(spec["matcher"]).strip()
                    if spec.get("matcher")
                    else "write_file|edit_file",
                )
            )
            return

        if name == DOOM_LOOP_HOOK_NAME and "command" not in spec and "fn" not in spec:
            threshold = spec.get("threshold", DEFAULT_DOOM_LOOP_THRESHOLD)
            thrash_threshold = spec.get("thrash_threshold", DEFAULT_DOOM_LOOP_THRASH_THRESHOLD)
            repeat_threshold = spec.get("repeat_threshold", DEFAULT_DOOM_LOOP_REPEAT_THRESHOLD)
            max_nudges = spec.get("max_nudges", DEFAULT_DOOM_LOOP_MAX_NUDGES)
            registry.register(
                make_doom_loop_hook(
                    threshold=threshold,
                    max_nudges=max_nudges,
                    thrash_threshold=thrash_threshold,
                    repeat_threshold=repeat_threshold,
                )
            )
            return

        if name == FINISH_VERIFICATION_HOOK_NAME and "command" not in spec and "fn" not in spec:
            max_blocks = spec.get("max_blocks", DEFAULT_FINISH_GATE_MAX_BLOCKS)
            verify_tools = spec.get("verify_tools", DEFAULT_FINISH_GATE_VERIFY_TOOLS)
            verify_pattern = spec.get("verify_command_pattern")
            req_unfiltered = spec.get(
                "require_unfiltered",
                spec.get("finish_gate_require_unfiltered", finish_gate_require_unfiltered),
            )
            spec_filter_rules = spec.get("filter_rules")
            registry.register(
                make_finish_verification_hook(
                    max_blocks=max_blocks,
                    verify_tools=verify_tools,
                    verify_command_pattern=str(verify_pattern) if verify_pattern else None,
                    require_unfiltered=req_unfiltered,
                    filter_rules=spec_filter_rules,
                )
            )
            return

        if name == FINISH_REVIEW_HOOK_NAME and "command" not in spec and "fn" not in spec:
            registry.register(
                make_finish_review_hook(
                    max_blocks=spec.get("max_blocks", DEFAULT_FINISH_REVIEW_GATE_MAX_BLOCKS),
                    agent=str(spec.get("agent", DEFAULT_FINISH_REVIEW_GATE_AGENT)),
                    max_task_chars=spec.get(
                        "max_task_chars", DEFAULT_FINISH_REVIEW_GATE_MAX_TASK_CHARS
                    ),
                    model=spec.get("model", DEFAULT_FINISH_REVIEW_GATE_MODEL),
                    effort=spec.get("effort", DEFAULT_FINISH_REVIEW_GATE_EFFORT),
                    max_cost_usd=spec.get("max_cost_usd", DEFAULT_FINISH_REVIEW_GATE_MAX_COST_USD),
                )
            )
            return

        if name == REVIEW_LOOP_GUARD_HOOK_NAME and "command" not in spec and "fn" not in spec:
            registry.register(
                make_review_loop_guard_hook(
                    max_per_turn=spec.get("max_per_turn", DEFAULT_REVIEW_LOOP_MAX_PER_TURN),
                    agents=spec.get("agents", DEFAULT_REVIEW_LOOP_AGENTS),
                )
            )
            return

        raw_timeout = spec.get("timeout", DEFAULT_HOOK_COMMAND_TIMEOUT)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or raw_timeout <= 0
        ):
            raise ValueError(
                f"Hook '{name}' timeout must be a positive number, got {raw_timeout!r}."
            )

        registry.register(
            Hook(
                name=name,
                event=event,
                fn=spec.get("fn"),
                command=spec.get("command"),
                matcher=str(spec["matcher"]).strip() if spec.get("matcher") else None,
                path_glob=str(spec["path_glob"]).strip() if spec.get("path_glob") else None,
                only_on_success=bool(spec.get("only_on_success", False)),
                timeout=float(raw_timeout),
            )
        )

    for idx, spec in enumerate(hook_specs, start=1):
        _apply_spec(spec, idx)

    for idx, item in enumerate(extra_hooks, start=len(hook_specs) + 1):
        if isinstance(item, Mapping):
            _apply_spec(item, idx)
        else:
            registry.register(item)

    for name in disabled:
        registry.disable(name)

    return registry
