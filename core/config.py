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

MCP_MODES: frozenset[str] = frozenset({"progressive", "direct", "code_mode"})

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
        raise ValueError(f"Unsupported {name}: {raw!r}. Must be a list of hook names.")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Unsupported {name} entry: {item!r}. Must be a string.")
        cleaned = item.strip()
        if cleaned:
            out.append(cleaned)
    return out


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
    hooks: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None
    disabled_hooks: Sequence[str] | None = None
    include_default_hooks: bool | None = None
    include_tool_docs: bool | None = None
    include_inspection_tools: bool | None = None
    permission_mode: str | None = None
    checkpoints: bool | None = None
    enable_mcp: bool | None = None
    mcp_mode: str | None = None
    mcp_servers: Mapping[str, Mapping[str, Any]] | None = None
    docker_memory: str | None = None
    docker_cpus: float | None = None
    docker_pids_limit: int | None = None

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
        raw_mcp_mode = c.pick(
            "mcp_mode",
            self.mcp_mode,
            str,
            defaults["mcp_mode"],
            require_truthy=True,
        )
        mcp_mode = normalize_mcp_mode(raw_mcp_mode)
        mcp_servers = resolve_mcp_server_configs(layers, explicit=self.mcp_servers)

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
            hooks=tuple(hook_specs),
            disabled_hooks=tuple(disabled_seen),
            include_default_hooks=c.pick(
                "include_default_hooks", self.include_default_hooks, _coerce_bool, True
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
            enable_mcp=c.pick(
                "enable_mcp",
                self.enable_mcp,
                _coerce_bool,
                defaults["enable_mcp"],
            ),
            mcp_mode=mcp_mode,
            mcp_servers=mcp_servers,
            docker_memory=docker_memory,
            docker_cpus=docker_cpus,
            docker_pids_limit=docker_pids_limit,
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
    hooks: tuple[dict[str, Any], ...] = ()
    disabled_hooks: tuple[str, ...] = ()
    include_default_hooks: bool = True
    include_tool_docs: bool = True
    include_inspection_tools: bool = False
    permission_mode: str = "auto"
    checkpoints: bool = True
    enable_mcp: bool = True
    mcp_mode: str = "progressive"
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    docker_memory: str | None = None
    docker_cpus: float | None = None
    docker_pids_limit: int | None = None


def _extract_mcp_servers_layer(config: Mapping[str, Any], scope: str) -> Any:
    """Reads ``mcp_servers`` (and standard ``mcpServers`` alias) from one config layer."""
    has_snake = "mcp_servers" in config
    has_camel = "mcpServers" in config
    if not has_snake and not has_camel:
        return None
    snake_val = config.get("mcp_servers")
    camel_val = config.get("mcpServers")
    if has_camel and camel_val is not None and not isinstance(camel_val, Mapping):
        raise ValueError(f"Unsupported mcpServers value in {scope} config: expected object.")
    if has_snake and snake_val is not None and not isinstance(snake_val, Mapping):
        raise ValueError(f"Unsupported mcp_servers value in {scope} config: expected object.")
    if isinstance(camel_val, Mapping) and isinstance(snake_val, Mapping):
        return {**camel_val, **snake_val}
    return snake_val if snake_val is not None else camel_val


def resolve_mcp_server_configs(
    layers: ConfigLayers,
    *,
    explicit: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Merges ``mcp_servers`` / ``mcpServers`` across global -> preset -> project -> explicit layers.

    Each resulting server entry records its winning ``scope`` (``'global'``,
    ``'preset'``/``'path'``, ``'project'``, or ``'explicit'``) so trust gates
    can distinguish project-defined commands from user-owned config. Entries
    with ``enabled: false`` or ``disabled: true`` are removed after layer merging.
    """
    merged: dict[str, dict[str, Any]] = {}
    layer_sources: list[tuple[Any, str]] = [
        (
            _extract_mcp_servers_layer(layers.global_config, "global")
            if layers.inherit_global
            else None,
            "global",
        ),
        (
            _extract_mcp_servers_layer(layers.preset_config, layers.preset_scope),
            layers.preset_scope,
        ),
        (_extract_mcp_servers_layer(layers.project_config, "project"), "project"),
        (explicit, "explicit"),
    ]
    for raw_map, scope in layer_sources:
        if raw_map is None:
            continue
        if not isinstance(raw_map, Mapping):
            raise ValueError(f"Unsupported mcp_servers value in {scope} config: expected object.")
        for raw_name, raw_spec in raw_map.items():
            name = str(raw_name).strip() if isinstance(raw_name, str) else ""
            if not name:
                raise ValueError(
                    f"Unsupported mcp_servers entry name {raw_name!r} in {scope} config."
                )
            if not isinstance(raw_spec, Mapping):
                raise ValueError(
                    f"Unsupported mcp_servers['{name}'] in {scope} config: expected object."
                )
            entry = dict(merged.get(name, {}))
            if "url" in raw_spec:
                for key in ("command", "args", "cwd", "env"):
                    entry.pop(key, None)
            elif "command" in raw_spec:
                for key in ("url", "headers", "transport", "type"):
                    entry.pop(key, None)
            entry.update(raw_spec)
            entry["scope"] = scope
            merged[name] = entry

    return {
        name: entry
        for name, entry in merged.items()
        if _coerce_bool(entry.get("enabled", True))
        and not _coerce_bool(entry.get("disabled", False))
    }


def normalize_mcp_mode(mode: str | None) -> str:
    """Normalizes an MCP exposure mode to ``'progressive'``, ``'direct'``, or ``'code_mode'``."""
    if mode is None:
        return str(get_default("mcp_mode"))
    val = str(mode).strip().lower()
    if val in MCP_MODES:
        return val
    raise ValueError(
        f"Unsupported MCP mode: '{mode}'. Valid options: 'progressive', 'direct', or 'code_mode'."
    )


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
