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


def _coerce_int(raw: Any) -> int:
    """Coerces an integer or numeric string, rejecting booleans and floats."""
    if isinstance(raw, (bool, float)):
        raise ValueError(f"Expected integer, got {raw!r}.")
    return int(raw)


def _coerce_float(raw: Any) -> float:
    """Coerces a finite float or numeric string, rejecting booleans."""
    if isinstance(raw, bool):
        raise ValueError(f"Expected number, got {raw!r}.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Expected finite number, got {raw!r}.")
    return value


def _coerce_optional_stripped_str(raw: Any) -> str | None:
    """Strips a string setting and collapses whitespace-only values to ``None``."""
    cleaned = str(raw).strip()
    return cleaned or None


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


def _coerce_string_list(raw: Any, name: str, *, scope: str | None = None) -> list[str]:
    """Normalizes an optional string sequence config entry into a list of non-empty strings."""
    scope_ctx = f" in {scope} config" if scope else ""
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip()
        return [cleaned] if cleaned else []
    if not isinstance(raw, Iterable) or isinstance(raw, (bytes, Mapping)):
        raise ValueError(f"Unsupported {name}{scope_ctx}: {raw!r}. Must be a list of strings.")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Unsupported {name} entry{scope_ctx}: {item!r}. Must be a string.")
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


def _positive_int_parser(field_name: str) -> Callable[[Any], int]:
    """Returns a strict positive-integer parser bound to ``field_name``."""
    return lambda raw: int(_parse_optional_positive_number(raw, field_name))


def _positive_float_parser(field_name: str) -> Callable[[Any], float]:
    """Returns a strict positive-float parser bound to ``field_name``."""
    return lambda raw: float(_parse_optional_positive_number(raw, field_name, as_float=True))


def _non_negative_int_parser(field_name: str) -> Callable[[Any], int]:
    """Returns a strict non-negative integer parser bound to ``field_name``."""
    return lambda raw: _parse_non_negative_int(raw, field_name, default=0)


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
class _SettingSpec:
    """Declarative specification for a uniform cascaded configuration setting."""

    field_name: str
    coercer: Callable[[Any], Any]
    default: Any = None
    default_key: str | None = None
    require_truthy: bool = False
    treat_empty_as_default: bool = False
    aliases: tuple[str, ...] = ()
    normalizer: Callable[[Any], Any] | None = None


_SCALAR_SETTING_SPECS: tuple[_SettingSpec, ...] = (
    _SettingSpec("sandbox", _coerce_bool, default=False),
    _SettingSpec("docker", _coerce_bool, default=False),
    _SettingSpec("docker_image", str, default_key="docker_image", require_truthy=True),
    _SettingSpec("docker_network", _coerce_optional_stripped_str, require_truthy=True),
    _SettingSpec("auto_discover_tools", _coerce_bool, default=True),
    _SettingSpec("allow_network_tools", _coerce_bool, default=True),
    _SettingSpec("disable_default_tools", _coerce_bool, default=False),
    _SettingSpec("runs_dir", Path, require_truthy=True),
    _SettingSpec("max_tool_tokens", _coerce_int, default_key="max_tool_tokens"),
    _SettingSpec(
        "max_context_tokens",
        _coerce_int,
        default_key="max_context_tokens",
        require_truthy=True,
        aliases=("max_tokens", "context_tokens"),
    ),
    _SettingSpec("trigger_ratio", _coerce_float, default_key="trigger_ratio"),
    _SettingSpec("cache_ttl", str, default_key="cache_ttl", normalizer=normalize_cache_ttl),
    _SettingSpec("reasoning_effort", str, normalizer=normalize_reasoning_effort),
    _SettingSpec("max_step_retries", _coerce_int, default_key="max_step_retries"),
    _SettingSpec("step_retry_delay", _coerce_float, default_key="step_retry_delay"),
    _SettingSpec(
        "bash_timeout", _positive_float_parser("bash_timeout"), default_key="bash_timeout"
    ),
    _SettingSpec(
        "subagent_max_steps",
        _positive_int_parser("subagent_max_steps"),
        default_key="subagent_max_steps",
    ),
    _SettingSpec(
        "max_cost_usd",
        _positive_float_parser("max_cost_usd"),
        default_key="max_cost_usd",
        treat_empty_as_default=True,
    ),
    _SettingSpec(
        "max_completion_tokens",
        _positive_int_parser("max_completion_tokens"),
        default_key="max_completion_tokens",
        treat_empty_as_default=True,
    ),
    _SettingSpec("include_default_hooks", _coerce_bool, default=True),
    _SettingSpec("finish_verification_gate", _coerce_bool, default_key="finish_verification_gate"),
    _SettingSpec(
        "finish_gate_require_unfiltered",
        _coerce_bool,
        default_key="finish_gate_require_unfiltered",
    ),
    _SettingSpec("include_tool_docs", _coerce_bool, default_key="include_tool_docs"),
    _SettingSpec("include_inspection_tools", _coerce_bool, default_key="include_inspection_tools"),
    _SettingSpec("checkpoints", _coerce_bool, default=True),
    _SettingSpec("enable_plugins", _coerce_bool, default_key="enable_plugins"),
    _SettingSpec(
        "enable_entrypoint_plugins", _coerce_bool, default_key="enable_entrypoint_plugins"
    ),
    _SettingSpec("enable_code_mode", _coerce_bool, default_key="enable_code_mode"),
    _SettingSpec("docker_memory", _coerce_optional_stripped_str, require_truthy=True),
    _SettingSpec(
        "docker_cpus",
        _positive_float_parser("docker_cpus"),
        treat_empty_as_default=True,
    ),
    _SettingSpec(
        "docker_pids_limit",
        _positive_int_parser("docker_pids_limit"),
        treat_empty_as_default=True,
    ),
    _SettingSpec("stream", _coerce_bool, default_key="stream"),
    _SettingSpec("escalate_model", normalize_escalate_model, default_key="escalate_model"),
    _SettingSpec(
        "escalate_reasoning_effort",
        normalize_reasoning_effort,
        default_key="escalate_reasoning_effort",
    ),
    _SettingSpec("escalate_clean_workspace", _coerce_bool, default_key="escalate_clean_workspace"),
    _SettingSpec(
        "escalate_max_handoff_diff_chars",
        _non_negative_int_parser("escalate_max_handoff_diff_chars"),
        default_key="escalate_max_handoff_diff_chars",
        treat_empty_as_default=True,
    ),
    _SettingSpec(
        "escalate_max_handoff_output_chars",
        _non_negative_int_parser("escalate_max_handoff_output_chars"),
        default_key="escalate_max_handoff_output_chars",
        treat_empty_as_default=True,
    ),
)


def _lookup_layer_value(key: str, layers: ConfigLayers) -> tuple[bool, Any, str]:
    """Looks up ``key`` across config layers in precedence order (project > preset > global)."""
    if key in layers.project_config:
        return True, layers.project_config[key], "project"
    if key in layers.preset_config:
        return True, layers.preset_config[key], "preset"
    if key in layers.global_config:
        return True, layers.global_config[key], "global"
    if key in layers.merged:
        return True, layers.merged[key], "merged"
    return False, None, "default"


def _pick_setting_value(
    spec: _SettingSpec,
    explicit: Any,
    layers: ConfigLayers,
    default_val: Any,
) -> tuple[Any, str]:
    """Selects the winning raw value and scope across explicit > project > preset > global > default."""
    if explicit is not None:
        if spec.require_truthy and not explicit:
            return default_val, "default"
        return explicit, "explicit"

    for key in (spec.field_name, *spec.aliases):
        found, val, scope = _lookup_layer_value(key, layers)
        if not found:
            continue
        if val is None or (spec.require_truthy and not val):
            if spec.aliases:
                continue
            return default_val, "default"
        return val, scope

    return default_val, "default"


def _format_scoped_error(field_name: str, scope: str, exc: Exception) -> str:
    """Formats a ``ValueError`` message preserving the field name and winning scope."""
    msg = str(exc)
    if f"in {scope} config" in msg:
        return msg
    if field_name in msg or msg.startswith("Unsupported "):
        return f"{msg} (in {scope} config)"
    return f"Unsupported {field_name} in {scope} config: {msg}"


def _coerce_setting_value(
    spec: _SettingSpec,
    raw: Any,
    default_val: Any,
    scope: str,
) -> Any:
    """Coerces and optionally normalizes a picked setting value with scoped error diagnostics."""
    if raw == "" and spec.treat_empty_as_default:
        raw = default_val
        scope = "default"
    if raw is None:
        return None
    try:
        value = spec.coercer(raw)
        if spec.normalizer is not None:
            value = spec.normalizer(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(_format_scoped_error(spec.field_name, scope, exc)) from exc
    return value


def _resolve_scalar_settings(
    cfg: "HarnessConfig",
    layers: ConfigLayers,
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolves all declarative scalar settings in ``_SCALAR_SETTING_SPECS``."""
    resolved: dict[str, Any] = {}
    for spec in _SCALAR_SETTING_SPECS:
        default_val = defaults[spec.default_key] if spec.default_key is not None else spec.default
        explicit_val = getattr(cfg, spec.field_name)
        raw_val, scope = _pick_setting_value(spec, explicit_val, layers, default_val)
        resolved[spec.field_name] = _coerce_setting_value(spec, raw_val, default_val, scope)
    return resolved


def _iter_config_layers(
    layers: ConfigLayers,
    key: str,
    explicit: Any = None,
) -> Iterable[tuple[Any, str]]:
    """Yields ``(raw_value, scope_name)`` across global -> preset -> project -> explicit."""
    if layers.inherit_global:
        yield layers.global_config.get(key), "global"
    yield layers.preset_config.get(key), layers.preset_scope
    yield layers.project_config.get(key), "project"
    yield explicit, "explicit"


def _resolve_layered_string_list(
    layers: ConfigLayers,
    key: str,
    *,
    explicit: Sequence[str] | None = None,
    lowercase: bool = False,
) -> tuple[str, ...]:
    """Merges deduplicated string-list entries across global -> preset -> project -> explicit."""
    seen: list[str] = []
    for raw_list, scope in _iter_config_layers(layers, key, explicit):
        for item in _coerce_string_list(raw_list, key, scope=scope):
            norm = item.strip().lower() if lowercase else item
            if norm and norm not in seen:
                seen.append(norm)
    return tuple(seen)


def resolve_hooks(
    layers: ConfigLayers,
    *,
    explicit: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Merges and validates ``hooks`` specs across global -> preset -> project -> explicit layers."""
    merged: list[dict[str, Any]] = []
    for raw_hooks, scope in _iter_config_layers(layers, "hooks", explicit):
        merged.extend(parse_hook_specs(raw_hooks, scope=scope))
    return tuple(merged)


def resolve_disabled_hooks(
    layers: ConfigLayers,
    *,
    explicit: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Merges ``disabled_hooks`` lists across global -> preset -> project -> explicit layers."""
    return _resolve_layered_string_list(layers, "disabled_hooks", explicit=explicit)


def _resolve_permission_mode(
    layers: ConfigLayers,
    explicit: str | None,
    default: str,
) -> str:
    """Resolves and validates ``permission_mode`` across config layers."""
    spec = _SettingSpec("permission_mode", str, default=default, require_truthy=True)
    raw, scope = _pick_setting_value(spec, explicit, layers, default)
    try:
        return normalize_permission_mode(str(raw) if raw is not None else default)
    except (TypeError, ValueError) as exc:
        raise ValueError(_format_scoped_error("permission_mode", scope, exc)) from exc


def _resolve_escalate_on(
    layers: ConfigLayers,
    explicit: Sequence[str] | str | None,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolves and normalizes ``escalate_on`` triggers across config layers."""
    spec = _SettingSpec("escalate_on", lambda v: v, default=default)
    raw, scope = _pick_setting_value(spec, explicit, layers, default)
    try:
        return normalize_escalate_on(raw, default=default)
    except (TypeError, ValueError) as exc:
        raise ValueError(_format_scoped_error("escalate_on", scope, exc)) from exc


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
    finish_gate_require_unfiltered: bool | None = None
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
        _warn_legacy_char_keys(layers.merged)

        resolved: dict[str, Any] = _resolve_scalar_settings(self, layers, defaults)
        resolved["hooks"] = resolve_hooks(layers, explicit=self.hooks)
        resolved["disabled_hooks"] = resolve_disabled_hooks(layers, explicit=self.disabled_hooks)
        resolved["permission_mode"] = _resolve_permission_mode(
            layers, self.permission_mode, str(defaults["permission_mode"])
        )
        resolved["plugins"] = resolve_plugin_configs(layers, explicit=self.plugins)
        resolved["disabled_plugins"] = resolve_disabled_plugins(
            layers, explicit=self.disabled_plugins
        )
        resolved["plugin_options"] = dict(self.plugin_options) if self.plugin_options else {}
        resolved["escalate_on"] = _resolve_escalate_on(
            layers, self.escalate_on, tuple(defaults["escalate_on"])
        )
        return ResolvedConfig(**resolved)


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
    finish_gate_require_unfiltered: bool = False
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
    for raw_map, scope in _iter_config_layers(layers, "plugins", explicit):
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
    return _resolve_layered_string_list(
        layers, "disabled_plugins", explicit=explicit, lowercase=True
    )
