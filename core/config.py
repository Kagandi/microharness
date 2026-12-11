"""Configuration cascade: JSONC reading, global/project config, and setting resolution.

Settings resolve through a single precedence chain (highest first):

1. Explicit values passed by the caller (CLI flags / ``Harness(...)`` kwargs)
2. Project ``.microharness/config.json``
3. Global ``~/.microharness/config.json``
4. Built-in defaults declared on :class:`HarnessConfig`
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from core.defaults import get_default, load_defaults
from core.hooks import parse_hook_specs
from core.tools import DEFAULT_MAX_TOOL_TOKENS
from core.types import PERMISSION_MODES as PERMISSION_MODES
from core.types import normalize_permission_mode as normalize_permission_mode

DEFAULT_MAX_CONTEXT_TOKENS: int = int(get_default("max_context_tokens"))
DEFAULT_TRIGGER_RATIO: float = float(get_default("trigger_ratio"))
DEFAULT_SUBAGENT_MAX_STEPS: int | None = get_default("subagent_max_steps")
DEFAULT_MAX_COST_USD: float | None = get_default("max_cost_usd")
DEFAULT_MAX_COMPLETION_TOKENS: int | None = get_default("max_completion_tokens")
DEFAULT_ESCALATE_MODEL: str | dict[str, Any] | None = get_default("escalate_model")
DEFAULT_ESCALATE_REASONING_EFFORT: str | None = get_default("escalate_reasoning_effort")
DEFAULT_ESCALATE_ON: tuple[str, ...] = tuple(get_default("escalate_on"))
DEFAULT_ESCALATE_CLEAN_WORKSPACE: bool = bool(get_default("escalate_clean_workspace"))
DEFAULT_ESCALATE_MAX_HANDOFF_DIFF_CHARS: int = int(get_default("escalate_max_handoff_diff_chars"))
DEFAULT_ESCALATE_MAX_HANDOFF_OUTPUT_CHARS: int = int(
    get_default("escalate_max_handoff_output_chars")
)

ESCALATION_TRIGGERS: frozenset[str] = frozenset(
    {
        "doom_loop",
        "max_steps_exceeded",
        "runaway_generation",
        "finish_gate_blocked",
        "eval_failed",
        "hook_blocked",
        "timeout",
        "cost_limit",
        "error",
        "environment_error",
        "interrupted",
        "rate_limited",
    }
)
_ESCALATION_TRIGGER_ALIASES: dict[str, str] = {
    "doom_loop": "doom_loop",
    "max_steps": "max_steps_exceeded",
    "max_steps_exceeded": "max_steps_exceeded",
    "runaway": "runaway_generation",
    "runaway_generation": "runaway_generation",
    "finish_gate": "finish_gate_blocked",
    "finish_gate_blocked": "finish_gate_blocked",
    "eval_fail": "eval_failed",
    "eval_failed": "eval_failed",
    "hook_blocked": "hook_blocked",
    "timeout": "timeout",
    "cost_limit": "cost_limit",
    "error": "error",
    "environment_error": "environment_error",
    "interrupted": "interrupted",
    "user_cancelled": "interrupted",
    "cancelled": "interrupted",
    "rate_limited": "rate_limited",
}

GLOBAL_CONFIG_FILENAME = "config.json"
PROJECT_CONFIG_RELPATH = ".microharness/config.json"

CACHE_TTL_CHOICES: dict[str, str] = {
    "5m": "5m",
    "5min": "5m",
    "5mins": "5m",
    "300": "5m",
    "300s": "5m",
    "1h": "1h",
    "1hour": "1h",
    "1hr": "1h",
    "60m": "1h",
    "3600": "1h",
    "3600s": "1h",
}

DISABLED_VALUES: frozenset[str] = frozenset(
    {"off", "none", "disable", "disabled", "false", "0", ""}
)

REASONING_CHOICES: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})

PROJECT_TRUST_NOTICE = (
    "Project config attempted to enable 'trust_project_tools'. "
    "Project tools can only be trusted via CLI flag (--trust-project-tools) "
    "or global config (~/.microharness/config.json)."
)


def get_default_global_dir() -> Path:
    """Returns the default global directory, evaluating ``Path.home()`` at call time.

    Falls back to legacy ``~/.mini-harness`` if it exists and ``~/.microharness`` does not.
    """
    primary = Path.home() / ".microharness"
    if not primary.exists():
        legacy = Path.home() / ".mini-harness"
        if legacy.exists():
            return legacy
    return primary


def strip_json_comments(text: str) -> str:
    """Strips ``#`` and ``//`` comments from JSON-like text while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False

    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            i += 1
            continue

        i += 1
        if c == '"':
            in_string = True
            escape = False
            out.append(c)
        elif c == "#" or (c == "/" and i < n and text[i] == "/"):
            while i < n and text[i] != "\n":
                i += 1
        else:
            out.append(c)

    return "".join(out)


def read_jsonc(file_path: Path | None) -> dict[str, Any]:
    """Reads a JSON-with-comments file, returning ``{}`` for missing, unreadable, or non-object files."""
    if not file_path or not file_path.is_file():
        return {}
    try:
        data = json.loads(strip_json_comments(file_path.read_text(encoding="utf-8")))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def load_global_config(global_dir: Path | None = None) -> dict[str, Any]:
    """Loads user baseline configuration from ``~/.microharness/config.json``."""
    return read_jsonc(global_dir / GLOBAL_CONFIG_FILENAME if global_dir else None)


def load_project_config(workspace: Path | None = None) -> dict[str, Any]:
    """Loads optional project-level configuration from ``.microharness/config.json``."""
    return read_jsonc(workspace / PROJECT_CONFIG_RELPATH if workspace else None)


@dataclass(frozen=True)
class ConfigLayers:
    """The configuration layers, kept separate so trust decisions can inspect each one."""

    global_config: dict[str, Any]
    project_config: dict[str, Any]
    merged: dict[str, Any]
    preset_config: dict[str, Any] = field(default_factory=dict)
    preset_scope: str = "global"
    inherit_global: bool = True

    @classmethod
    def of(
        cls,
        global_config: dict[str, Any],
        project_config: dict[str, Any],
        preset_config: dict[str, Any] | None = None,
        *,
        preset_scope: str = "global",
        inherit_global: bool = True,
    ) -> "ConfigLayers":
        """Builds the layers and their merge once.

        Precedence (lowest to highest): global -> preset -> project.
        """
        p_cfg = dict(preset_config) if preset_config else {}
        return cls(
            global_config=global_config,
            project_config=project_config,
            merged={**global_config, **p_cfg, **project_config},
            preset_config=p_cfg,
            preset_scope=preset_scope,
            inherit_global=inherit_global,
        )

    @classmethod
    def load(
        cls,
        global_dir: Path | None = None,
        workspace: Path | None = None,
        *,
        preset_config: dict[str, Any] | None = None,
        preset_scope: str = "global",
        inherit_global: bool = True,
        inherit_project: bool = True,
    ) -> "ConfigLayers":
        return cls.of(
            global_config=load_global_config(global_dir),
            project_config=load_project_config(workspace) if inherit_project else {},
            preset_config=preset_config,
            preset_scope=preset_scope,
            inherit_global=inherit_global,
        )


def resolve_project_tool_trust(
    explicit: bool | None,
    layers: ConfigLayers,
) -> tuple[bool, bool]:
    """Decides whether project-local tool plugins may be loaded.

    Trust is a security boundary, so it can only come from an explicit caller
    value or the user's own global config. A project config may *ask* for trust
    but can never grant it to itself.

    Returns:
        ``(trusted, project_claim_ignored)``
    """
    trusted = (
        bool(explicit)
        if explicit is not None
        else bool(layers.global_config.get("trust_project_tools", False))
    )
    claimed = bool(layers.project_config.get("trust_project_tools")) and not trusted
    return trusted, claimed


def _warn_legacy_char_keys(merged: Mapping[str, Any]) -> None:
    """Emits a one-line stderr warning for removed char-based keys."""
    phrases = []
    if "max_tool_chars" in merged:
        phrases.append("uses legacy max_tool_chars which is removed; set max_tool_tokens")
    if "max_context_chars" in merged:
        phrases.append("uses legacy max_context_chars which is removed; set max_context_tokens")
    if phrases:
        print(f"Warning: config {'; '.join(phrases)}.", file=sys.stderr)


class _Cascade:
    """Resolves individual settings through explicit > merged config > default."""

    def __init__(self, merged: Mapping[str, Any]):
        self._merged = merged

    def pick(
        self,
        key: str,
        explicit: Any,
        cast: Callable[[Any], Any],
        default: Any,
        *,
        require_truthy: bool = False,
    ) -> Any:
        """Returns the winning value for ``key``, cast to ``cast``.

        ``require_truthy`` treats an explicitly falsy value (``""``, ``0``) as
        "not specified", which is how an empty config entry falls back to the
        default instead of disabling the feature.
        """
        val = explicit if explicit is not None else self._merged.get(key)
        if require_truthy:
            val = val if val else default
        else:
            val = val if val is not None else default
        return cast(val) if val is not None else default


def _coerce_bool(val: Any) -> bool:
    """Coerces booleans and common string representations cleanly."""
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"0", "false", "no", "off", "disable", "disabled", ""}:
            return False
        if norm in {"1", "true", "yes", "on", "enable", "enabled"}:
            return True
    return bool(val)


def _parse_optional_positive_number(
    raw: Any,
    name: str,
    *,
    as_float: bool = False,
    default: Any = None,
    treat_empty_as_default: bool = False,
) -> Any:
    """Validates an optional positive int or finite float config value."""
    if raw is None or (treat_empty_as_default and raw == ""):
        return default
    kind_desc = "greater than 0" if as_float else "a positive integer"
    bad_type = isinstance(raw, bool) or (not as_float and isinstance(raw, float))
    if bad_type:
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be {kind_desc}.")
    try:
        value = float(raw) if as_float else int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be {kind_desc}.") from exc
    if (as_float and not math.isfinite(value)) or value <= 0:
        raise ValueError(f"Unsupported {name}: {value}. Must be {kind_desc}.")
    return value


def _coerce_string_list(raw: Any, name: str) -> list[str]:
    """Normalizes an optional string sequence config entry into a list of non-empty strings."""
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if not isinstance(raw, Iterable) or isinstance(raw, (bytes, Mapping)):
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be a list of strings.")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Unsupported {name} entry: {item!r}. Must be a string.")
        cleaned = item.strip()
        if cleaned:
            out.append(cleaned)
    return out


def _parse_non_negative_int(
    raw: Any,
    name: str,
    *,
    default: int,
    treat_empty_as_default: bool = False,
) -> int:
    """Validates a non-negative integer config value (rejecting booleans and floats)."""
    if raw is None or (treat_empty_as_default and raw == ""):
        return default
    if isinstance(raw, bool) or isinstance(raw, float):
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be a non-negative integer.")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be a non-negative integer.") from exc
    if value < 0:
        raise ValueError(f"Unsupported {name}: {value}. Must be a non-negative integer.")
    return value


def normalize_escalate_model(raw: Any) -> str | dict[str, Any] | None:
    """Normalizes an ``escalate_model`` config value to a model spec string, dict, or ``None``."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        cleaned_map = dict(raw)
        return cleaned_map or None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in DISABLED_VALUES:
            return None
        return cleaned
    raise ValueError(
        f"Unsupported escalate_model: {raw!r}. Must be a model string, spec object, or null."
    )


def normalize_escalate_on(
    raw: Any,
    *,
    default: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Normalizes ``escalate_on`` triggers to canonical failure/finish_reason names."""
    if raw is None:
        return tuple(default) if default is not None else DEFAULT_ESCALATE_ON
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            stripped = stripped[1:-1].strip()
        if not stripped or stripped.lower() in DISABLED_VALUES:
            return ()
        items = [part.strip() for part in stripped.split(",") if part.strip()]
    elif isinstance(raw, Iterable) and not isinstance(raw, (bytes, Mapping)):
        items = []
        for entry in raw:
            if not isinstance(entry, str):
                raise ValueError(
                    f"Unsupported escalate_on entry: {entry!r}. Must be a string trigger name."
                )
            cleaned = entry.strip()
            if cleaned:
                items.append(cleaned)
    else:
        raise ValueError(
            f"Unsupported escalate_on: {raw!r}. Must be a list of trigger names or comma-separated string."
        )

    if len(items) == 1 and items[0].lower() in DISABLED_VALUES:
        return ()

    normalized: list[str] = []
    for item in items:
        key = item.strip().lower().replace("-", "_").replace(" ", "_")
        if key in DISABLED_VALUES:
            continue
        canonical = _ESCALATION_TRIGGER_ALIASES.get(key)
        if canonical is None:
            valid = ", ".join(sorted(ESCALATION_TRIGGERS))
            raise ValueError(f"Unsupported escalate_on trigger: {item!r}. Valid options: {valid}.")
        if canonical not in normalized:
            normalized.append(canonical)
    return tuple(normalized)


@dataclass(frozen=True)
class HarnessConfig:
    """Settings a caller may supply explicitly. ``None`` means "not specified"."""

    sandbox: bool | None = None
    docker: bool | None = None
    docker_image: str | None = None
    docker_network: str | None = None
    auto_discover_tools: bool | None = None
    allow_network_tools: bool | None = None
    disable_default_tools: bool | None = None
    runs_dir: str | Path | None = None
    max_tool_tokens: int | None = None
    max_context_tokens: int | None = None
    trigger_ratio: float | None = None
    cache_ttl: str | None = None
    reasoning_effort: str | None = None
    max_step_retries: int | None = None
    step_retry_delay: float | None = None
    bash_timeout: float | None = None
    subagent_max_steps: int | None = None
    max_cost_usd: float | None = None
    max_completion_tokens: int | None = None
    hooks: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
    disabled_hooks: Sequence[str] | None = None
    include_default_hooks: bool | None = None
    finish_verification_gate: bool | None = None
    include_tool_docs: bool | None = None
    include_inspection_tools: bool | None = None
    permission_mode: str | None = None
    checkpoints: bool | None = None
    enable_plugins: bool | None = None
    enable_entrypoint_plugins: bool | None = None
    enable_code_mode: bool | None = None
    plugins: Mapping[str, Mapping[str, Any]] | None = None
    disabled_plugins: Sequence[str] | None = None
    plugin_options: Mapping[str, Any] | None = None
    docker_memory: str | None = None
    docker_cpus: float | None = None
    docker_pids_limit: int | None = None
    stream: bool | None = None
    escalate_model: str | Mapping[str, Any] | None = None
    escalate_reasoning_effort: str | None = None
    escalate_on: Sequence[str] | str | None = None
    escalate_clean_workspace: bool | None = None
    escalate_max_handoff_diff_chars: int | None = None
    escalate_max_handoff_output_chars: int | None = None

    def resolve(self, layers: ConfigLayers) -> "ResolvedConfig":
        """Applies the precedence cascade and normalizes validated settings."""
        defaults = load_defaults()
        c = _Cascade(layers.merged)
        _warn_legacy_char_keys(layers.merged)
        cache_ttl = c.pick("cache_ttl", self.cache_ttl, str, defaults["cache_ttl"])
        reasoning = c.pick("reasoning_effort", self.reasoning_effort, str, None)

        tool_tok = c.pick("max_tool_tokens", self.max_tool_tokens, int, None)
        if tool_tok is None:
            tool_tok = DEFAULT_MAX_TOOL_TOKENS

        context_tok = (
            c.pick("max_context_tokens", self.max_context_tokens, int, None)
            or c.pick("max_tokens", None, int, None)
            or c.pick("context_tokens", None, int, None)
        )
        if context_tok is None:
            context_tok = DEFAULT_MAX_CONTEXT_TOKENS

        raw_network = c.pick("docker_network", self.docker_network, str, None, require_truthy=True)
        docker_network = raw_network.strip() if isinstance(raw_network, str) else None
        if docker_network == "":
            docker_network = None

        bash_timeout = c.pick("bash_timeout", self.bash_timeout, float, defaults["bash_timeout"])
        if bash_timeout <= 0:
            raise ValueError(f"Unsupported bash_timeout: {bash_timeout}. Must be greater than 0.")

        subagent_max_steps = _parse_optional_positive_number(
            self.subagent_max_steps
            if self.subagent_max_steps is not None
            else layers.merged.get("subagent_max_steps"),
            "subagent_max_steps",
            default=DEFAULT_SUBAGENT_MAX_STEPS,
        )
        max_cost_usd: float | None = _parse_optional_positive_number(
            self.max_cost_usd
            if self.max_cost_usd is not None
            else layers.merged.get("max_cost_usd"),
            "max_cost_usd",
            as_float=True,
            default=DEFAULT_MAX_COST_USD,
            treat_empty_as_default=True,
        )
        max_completion_tokens: int | None = _parse_optional_positive_number(
            self.max_completion_tokens
            if self.max_completion_tokens is not None
            else layers.merged.get("max_completion_tokens"),
            "max_completion_tokens",
            default=DEFAULT_MAX_COMPLETION_TOKENS,
            treat_empty_as_default=True,
        )

        hook_specs = (
            (
                parse_hook_specs(layers.global_config.get("hooks"), scope="global")
                if layers.inherit_global
                else []
            )
            + parse_hook_specs(layers.preset_config.get("hooks"), scope=layers.preset_scope)
            + parse_hook_specs(layers.project_config.get("hooks"), scope="project")
            + parse_hook_specs(self.hooks, scope="explicit")
        )
        disabled_seen: list[str] = []
        for candidate in (
            (
                _coerce_string_list(layers.global_config.get("disabled_hooks"), "disabled_hooks")
                if layers.inherit_global
                else []
            )
            + _coerce_string_list(layers.preset_config.get("disabled_hooks"), "disabled_hooks")
            + _coerce_string_list(layers.project_config.get("disabled_hooks"), "disabled_hooks")
            + _coerce_string_list(self.disabled_hooks, "disabled_hooks")
        ):
            if candidate not in disabled_seen:
                disabled_seen.append(candidate)

        raw_permission = c.pick(
            "permission_mode",
            self.permission_mode,
            str,
            defaults["permission_mode"],
            require_truthy=True,
        )
        permission_mode = normalize_permission_mode(raw_permission)
        plugin_configs = resolve_plugin_configs(layers, explicit=self.plugins)
        disabled_plugins = resolve_disabled_plugins(layers, explicit=self.disabled_plugins)
        plugin_options = dict(self.plugin_options) if self.plugin_options else {}

        raw_memory = c.pick("docker_memory", self.docker_memory, str, None, require_truthy=True)
        docker_memory = raw_memory.strip() if isinstance(raw_memory, str) else None
        if docker_memory == "":
            docker_memory = None

        docker_cpus: float | None = _parse_optional_positive_number(
            self.docker_cpus if self.docker_cpus is not None else layers.merged.get("docker_cpus"),
            "docker_cpus",
            as_float=True,
            treat_empty_as_default=True,
        )
        docker_pids_limit: int | None = _parse_optional_positive_number(
            self.docker_pids_limit
            if self.docker_pids_limit is not None
            else layers.merged.get("docker_pids_limit"),
            "docker_pids_limit",
            treat_empty_as_default=True,
        )

        raw_escalate_model = (
            self.escalate_model
            if self.escalate_model is not None
            else layers.merged.get("escalate_model")
        )
        escalate_model = normalize_escalate_model(
            raw_escalate_model if raw_escalate_model is not None else DEFAULT_ESCALATE_MODEL
        )
        raw_escalate_effort = (
            self.escalate_reasoning_effort
            if self.escalate_reasoning_effort is not None
            else layers.merged.get("escalate_reasoning_effort")
        )
        escalate_reasoning_effort = normalize_reasoning_effort(
            raw_escalate_effort
            if raw_escalate_effort is not None
            else DEFAULT_ESCALATE_REASONING_EFFORT
        )
        raw_escalate_on = (
            self.escalate_on if self.escalate_on is not None else layers.merged.get("escalate_on")
        )
        escalate_on = normalize_escalate_on(
            raw_escalate_on,
            default=tuple(defaults["escalate_on"]),
        )
        escalate_clean_workspace = c.pick(
            "escalate_clean_workspace",
            self.escalate_clean_workspace,
            _coerce_bool,
            defaults["escalate_clean_workspace"],
        )
        escalate_max_handoff_diff_chars = _parse_non_negative_int(
            self.escalate_max_handoff_diff_chars
            if self.escalate_max_handoff_diff_chars is not None
            else layers.merged.get("escalate_max_handoff_diff_chars"),
            "escalate_max_handoff_diff_chars",
            default=int(defaults["escalate_max_handoff_diff_chars"]),
            treat_empty_as_default=True,
        )
        escalate_max_handoff_output_chars = _parse_non_negative_int(
            self.escalate_max_handoff_output_chars
            if self.escalate_max_handoff_output_chars is not None
            else layers.merged.get("escalate_max_handoff_output_chars"),
            "escalate_max_handoff_output_chars",
            default=int(defaults["escalate_max_handoff_output_chars"]),
            treat_empty_as_default=True,
        )

        return ResolvedConfig(
            sandbox=c.pick("sandbox", self.sandbox, _coerce_bool, False),
            docker=c.pick("docker", self.docker, _coerce_bool, False),
            docker_image=c.pick(
                "docker_image",
                self.docker_image,
                str,
                defaults["docker_image"],
                require_truthy=True,
            ),
            docker_network=docker_network,
            auto_discover_tools=c.pick(
                "auto_discover_tools", self.auto_discover_tools, _coerce_bool, True
            ),
            allow_network_tools=c.pick(
                "allow_network_tools", self.allow_network_tools, _coerce_bool, True
            ),
            disable_default_tools=c.pick(
                "disable_default_tools", self.disable_default_tools, _coerce_bool, False
            ),
            runs_dir=c.pick("runs_dir", self.runs_dir, Path, None, require_truthy=True),
            max_tool_tokens=tool_tok,
            max_context_tokens=context_tok,
            trigger_ratio=c.pick("trigger_ratio", self.trigger_ratio, float, DEFAULT_TRIGGER_RATIO),
            cache_ttl=normalize_cache_ttl(cache_ttl),
            reasoning_effort=normalize_reasoning_effort(reasoning),
            max_step_retries=c.pick(
                "max_step_retries", self.max_step_retries, int, defaults["max_step_retries"]
            ),
            step_retry_delay=c.pick(
                "step_retry_delay", self.step_retry_delay, float, defaults["step_retry_delay"]
            ),
            bash_timeout=bash_timeout,
            subagent_max_steps=subagent_max_steps,
            max_cost_usd=max_cost_usd,
            max_completion_tokens=max_completion_tokens,
            hooks=tuple(hook_specs),
            disabled_hooks=tuple(disabled_seen),
            include_default_hooks=c.pick(
                "include_default_hooks", self.include_default_hooks, _coerce_bool, True
            ),
            finish_verification_gate=c.pick(
                "finish_verification_gate",
                self.finish_verification_gate,
                _coerce_bool,
                defaults["finish_verification_gate"],
            ),
            include_tool_docs=c.pick(
                "include_tool_docs",
                self.include_tool_docs,
                _coerce_bool,
                defaults["include_tool_docs"],
            ),
            include_inspection_tools=c.pick(
                "include_inspection_tools",
                self.include_inspection_tools,
                _coerce_bool,
                defaults["include_inspection_tools"],
            ),
            permission_mode=permission_mode,
            checkpoints=c.pick("checkpoints", self.checkpoints, _coerce_bool, True),
            enable_plugins=c.pick(
                "enable_plugins",
                self.enable_plugins,
                _coerce_bool,
                defaults["enable_plugins"],
            ),
            enable_entrypoint_plugins=c.pick(
                "enable_entrypoint_plugins",
                self.enable_entrypoint_plugins,
                _coerce_bool,
                defaults["enable_entrypoint_plugins"],
            ),
            enable_code_mode=c.pick(
                "enable_code_mode",
                self.enable_code_mode,
                _coerce_bool,
                defaults["enable_code_mode"],
            ),
            plugins=plugin_configs,
            disabled_plugins=disabled_plugins,
            plugin_options=plugin_options,
            docker_memory=docker_memory,
            docker_cpus=docker_cpus,
            docker_pids_limit=docker_pids_limit,
            stream=c.pick(
                "stream",
                self.stream,
                _coerce_bool,
                defaults["stream"],
            ),
            escalate_model=escalate_model,
            escalate_reasoning_effort=escalate_reasoning_effort,
            escalate_on=escalate_on,
            escalate_clean_workspace=escalate_clean_workspace,
            escalate_max_handoff_diff_chars=escalate_max_handoff_diff_chars,
            escalate_max_handoff_output_chars=escalate_max_handoff_output_chars,
        )


@dataclass(frozen=True)
class ResolvedConfig:
    """Fully resolved, cast, and validated settings ready for the harness to use."""

    sandbox: bool
    docker: bool
    docker_image: str
    docker_network: str | None
    auto_discover_tools: bool
    allow_network_tools: bool
    disable_default_tools: bool
    runs_dir: Path | None
    max_tool_tokens: int
    max_context_tokens: int
    trigger_ratio: float
    cache_ttl: str | None
    reasoning_effort: str | None
    max_step_retries: int
    step_retry_delay: float
    bash_timeout: float
    subagent_max_steps: int | None
    max_cost_usd: float | None = None
    max_completion_tokens: int | None = None
    hooks: tuple[dict[str, Any], ...] = ()
    disabled_hooks: tuple[str, ...] = ()
    include_default_hooks: bool = True
    finish_verification_gate: bool = False
    include_tool_docs: bool = True
    include_inspection_tools: bool = False
    permission_mode: str = "auto"
    checkpoints: bool = True
    enable_plugins: bool = True
    enable_entrypoint_plugins: bool = False
    enable_code_mode: bool = False
    plugins: dict[str, dict[str, Any]] = field(default_factory=dict)
    disabled_plugins: tuple[str, ...] = ()
    plugin_options: dict[str, Any] = field(default_factory=dict)
    docker_memory: str | None = None
    docker_cpus: float | None = None
    docker_pids_limit: int | None = None
    stream: bool = True
    escalate_model: str | dict[str, Any] | None = None
    escalate_reasoning_effort: str | None = None
    escalate_on: tuple[str, ...] = DEFAULT_ESCALATE_ON
    escalate_clean_workspace: bool = DEFAULT_ESCALATE_CLEAN_WORKSPACE
    escalate_max_handoff_diff_chars: int = DEFAULT_ESCALATE_MAX_HANDOFF_DIFF_CHARS
    escalate_max_handoff_output_chars: int = DEFAULT_ESCALATE_MAX_HANDOFF_OUTPUT_CHARS


def resolve_plugin_configs(
    layers: ConfigLayers,
    *,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merges ``plugins`` config blocks across global -> preset -> project -> explicit layers."""
    merged: dict[str, dict[str, Any]] = {}
    layer_sources: list[tuple[Any, str]] = [
        (
            layers.global_config.get("plugins") if layers.inherit_global else None,
            "global",
        ),
        (layers.preset_config.get("plugins"), layers.preset_scope),
        (layers.project_config.get("plugins"), "project"),
        (explicit, "explicit"),
    ]
    for raw_map, scope in layer_sources:
        if raw_map is None:
            continue
        if not isinstance(raw_map, Mapping):
            raise ValueError(f"Unsupported plugins value in {scope} config: expected object.")
        for raw_name, raw_spec in raw_map.items():
            name = str(raw_name).strip().lower() if isinstance(raw_name, str) else ""
            if not name:
                raise ValueError(f"Unsupported plugins entry name {raw_name!r} in {scope} config.")
            if not isinstance(raw_spec, Mapping):
                raise ValueError(
                    f"Unsupported plugins['{name}'] in {scope} config: expected object."
                )
            entry = dict(merged.get(name, {}))
            entry.update(raw_spec)
            merged[name] = entry
    return merged


def resolve_disabled_plugins(
    layers: ConfigLayers,
    *,
    explicit: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Merges ``disabled_plugins`` lists across global -> preset -> project -> explicit layers."""
    seen: list[str] = []
    sources = (
        (
            _coerce_string_list(layers.global_config.get("disabled_plugins"), "disabled_plugins")
            if layers.inherit_global
            else []
        )
        + _coerce_string_list(layers.preset_config.get("disabled_plugins"), "disabled_plugins")
        + _coerce_string_list(layers.project_config.get("disabled_plugins"), "disabled_plugins")
        + _coerce_string_list(explicit, "disabled_plugins")
    )
    for item in sources:
        norm = item.strip().lower()
        if norm and norm not in seen:
            seen.append(norm)
    return tuple(seen)


def normalize_cache_ttl(ttl: str | None) -> str | None:
    """Normalizes a cache TTL setting to ``'5m'``, ``'1h'``, or ``None`` (disabled).

    Supported representations:
    - '5m', '5min', '5mins', '300', '300s' -> '5m' (standard ephemeral cache)
    - '1h', '1hour', '1hr', '60m', '3600', '3600s' -> '1h' (extended beta cache)
    - 'off', 'none', 'disable', 'disabled', 'false', '0', '', None -> None
    """
    if ttl is None:
        return None
    val = str(ttl).strip().lower()
    if val in DISABLED_VALUES:
        return None
    if val in CACHE_TTL_CHOICES:
        return CACHE_TTL_CHOICES[val]
    raise ValueError(
        f"Unsupported cache TTL: '{ttl}'. Valid options: '5m' (5 minutes), '1h' (1 hour), or 'off'."
    )


def normalize_reasoning_effort(effort: str | None) -> str | None:
    """Normalizes a reasoning effort level to ``'low'``/``'medium'``/``'high'``/``'xhigh'``/``'max'``, a token budget, or ``None``."""
    if effort is None:
        return None
    val = str(effort).strip().lower()
    if val in DISABLED_VALUES:
        return None
    if val in REASONING_CHOICES or val.isdigit():
        return val
    raise ValueError(
        f"Unsupported reasoning effort: '{effort}'. Valid options: 'low', 'medium', 'high', 'xhigh', 'max', numeric token budget, or 'off'."
    )
