"""User-facing plugin discovery, manifest loading, isolated runtimes, and lifecycle management.

Plugins extend ``microharness`` without adding runtime dependencies to core.
A plugin is a self-contained directory containing a ``plugin.json`` manifest and
optional components:

- ``provider``: Python module/factory implementing :class:`core.protocols.ToolProvider`
  (or returning a :class:`PluginContribution`)
- ``tools/``: standalone Python tool modules (``*.py``)
- ``skills/``: progressive-disclosure skills (``<name>/SKILL.md`` or ``*.md``)
- ``subagents/`` (or ``agents/``): custom subagent definitions
- ``commands/``: custom slash commands (``*.md``)
- ``hooks`` / ``mcp_servers`` / ``cli`` / ``frontmatter_keys`` declarations in ``plugin.json``
- ``dependencies`` / ``runtime``: isolated ``uv`` / ``npx`` / ``stdio`` JSON-RPC backends

Discovery precedence (lowest to highest):
1. Bundled first-party plugins (``plugins/<name>/``)
2. Installed Python entry points (``microharness.plugins``, opt-in via ``enable_entrypoint_plugins``)
3. Global plugins (``~/.microharness/plugins/<name>/``)
4. Active preset plugins (``<preset>/plugins/<name>/``)
5. Project plugins (``.microharness/plugins/<name>/``, gated by ``trust_project_tools``)
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core import __version__ as _CORE_VERSION
from core.auth import register_scheme
from core.code_mode import CodeModeHelper
from core.commands import Command, _load_command
from core.config import (
    ConfigLayers,
    _coerce_bool,
    _coerce_string_list,
    _parse_optional_positive_number,
    get_default_global_dir,
    read_jsonc,
    strip_json_comments,
)
from core.defaults import get_default
from core.environment import Environment, is_read_only_environment
from core.hooks import HookProtocol, parse_hook_specs
from core.protocols import (
    AuthFlowProvider,
    CodeModeHelperProvider,
    ModelProvider,
    ToolProvider,
)
from core.sandbox import (
    DEFAULT_SANDBOX_TEARDOWN_TIMEOUT,
    PreparedSandboxCommand,
    SandboxPolicy,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
)
from core.skills import Skill, _load_skill
from core.subagents import Subagent, _load_subagent
from core.tools import Tool, load_tool_plugin

if TYPE_CHECKING:
    from core.presets import AgentPreset
    from core.tools import ToolRegistry

PLUGIN_MANIFEST_FILENAME = "plugin.json"
PLUGIN_STATE_FILENAME = "plugins.json"
PLUGIN_ENTRYPOINT_GROUP = "microharness.plugins"

DEFAULT_PLUGIN_INSTALL_TIMEOUT: float = float(get_default("plugin_install_timeout"))
DEFAULT_PLUGIN_RUNTIME_TIMEOUT: float = float(get_default("plugin_runtime_timeout"))

_PLUGIN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_VALID_RUNTIME_TYPES: frozenset[str] = frozenset({"stdio", "python", "uv", "npx"})
_VALID_RUNTIME_PROTOCOLS: frozenset[str] = frozenset({"jsonrpc-stdio", "mcp-stdio"})
_VALID_CLI_GROUPS: frozenset[str] = frozenset({"run", "model", "sandbox", "plugin"})
_VALID_FRONTMATTER_TYPES: frozenset[str] = frozenset({"bool", "str", "int", "float"})
_CLI_TYPE_CASTERS: dict[str, Any] = {"str": str, "int": int, "float": float}


def get_bundled_plugins_dir() -> Path:
    """Returns the repository/package ``plugins/`` directory."""
    return Path(__file__).resolve().parent.parent / "plugins"


def validate_plugin_id(raw_id: str) -> str:
    """Validates and normalizes a plugin identifier to prevent path traversal."""
    if not isinstance(raw_id, str):
        raise ValueError(f"Invalid plugin id {raw_id!r}: expected non-empty string.")
    cleaned = raw_id.strip().lower()
    if not cleaned or cleaned in {".", ".."} or not _PLUGIN_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid plugin name '{raw_id}'. Use lowercase letters, digits, '.', '_', or '-'."
        )
    return cleaned


def _resolve_env_value(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("env:"):
        return os.environ.get(stripped[4:].strip(), "")
    if stripped.lower().startswith("bearer env:"):
        var_name = stripped[len("bearer env:") :].strip()
        token = os.environ.get(var_name, "")
        return f"Bearer {token}" if token else ""
    return value


def _resolve_env_dict(raw_map: Mapping[str, Any] | None) -> dict[str, str]:
    if not raw_map:
        return {}
    out: dict[str, str] = {}
    for k, v in raw_map.items():
        if v is None:
            continue
        out[str(k)] = _resolve_env_value(str(v))
    return out


@dataclass(frozen=True)
class PluginCliOption:
    """Declarative CLI flag contributed by a plugin."""

    flags: tuple[str, ...]
    dest: str
    action: str | None = None
    choices: tuple[str, ...] | None = None
    default: Any = None
    value_type: str | None = None
    help: str = ""
    group: str = "sandbox"
    config_key: str | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], *, plugin_id: str) -> PluginCliOption:
        raw_flags = raw.get("flags")
        if isinstance(raw_flags, str):
            flags = (raw_flags.strip(),) if raw_flags.strip() else ()
        elif isinstance(raw_flags, Sequence):
            flags = tuple(str(f).strip() for f in raw_flags if isinstance(f, str) and f.strip())
        else:
            flags = ()
        if not flags or not all(f.startswith("-") for f in flags):
            raise ValueError(
                f"Plugin '{plugin_id}' CLI option requires option flags starting with '-'."
            )

        raw_dest = raw.get("dest")
        dest = str(raw_dest).strip() if isinstance(raw_dest, str) and raw_dest.strip() else ""
        if not dest:
            dest = flags[0].lstrip("-").replace("-", "_")
        if not dest.isidentifier():
            raise ValueError(f"Plugin '{plugin_id}' CLI option has invalid dest {dest!r}.")

        raw_action = raw.get("action")
        action = (
            str(raw_action).strip() if isinstance(raw_action, str) and raw_action.strip() else None
        )
        raw_choices = raw.get("choices")
        choices: tuple[str, ...] | None = None
        if raw_choices is not None:
            if isinstance(raw_choices, str) or not isinstance(raw_choices, Sequence):
                raise ValueError(
                    f"Plugin '{plugin_id}' CLI option '{dest}' choices must be a list."
                )
            choices = tuple(str(c) for c in raw_choices)

        raw_type = raw.get("type")
        value_type = (
            str(raw_type).strip() if isinstance(raw_type, str) and raw_type.strip() else None
        )
        if value_type is not None and value_type not in _CLI_TYPE_CASTERS:
            raise ValueError(
                f"Plugin '{plugin_id}' CLI option '{dest}' has unsupported type {value_type!r}."
            )

        raw_group = str(raw.get("group") or "plugin").strip().lower()
        group = raw_group if raw_group in _VALID_CLI_GROUPS else "plugin"
        raw_cfg_key = raw.get("config_key")
        config_key = (
            str(raw_cfg_key).strip()
            if isinstance(raw_cfg_key, str) and raw_cfg_key.strip()
            else dest
        )

        return cls(
            flags=flags,
            dest=dest,
            action=action,
            choices=choices,
            default=raw.get("default"),
            value_type=value_type,
            help=str(raw.get("help") or ""),
            group=group,
            config_key=config_key,
        )


@dataclass(frozen=True)
class PluginRuntimeSpec:
    """Isolated subprocess/runtime specification for plugins with external dependencies."""

    type: str  # "stdio" | "python" | "uv" | "npx"
    command: str = ""
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    python: str | None = None
    dependencies: tuple[str, ...] = ()
    protocol: str = "jsonrpc-stdio"
    allow_in_sandbox: bool = False
    requires_network: bool = False
    startup_timeout: float = DEFAULT_PLUGIN_RUNTIME_TIMEOUT
    call_timeout: float = DEFAULT_PLUGIN_RUNTIME_TIMEOUT
    sandbox: SandboxPolicy = field(default_factory=SandboxPolicy)

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        plugin_id: str,
        top_dependencies: tuple[str, ...] = (),
    ) -> PluginRuntimeSpec:
        raw_type = str(raw.get("type") or "stdio").strip().lower()
        if raw_type not in _VALID_RUNTIME_TYPES:
            raise ValueError(
                f"Plugin '{plugin_id}' runtime type {raw_type!r} must be one of {sorted(_VALID_RUNTIME_TYPES)}."
            )

        raw_protocol = str(raw.get("protocol") or "jsonrpc-stdio").strip().lower()
        if raw_protocol not in _VALID_RUNTIME_PROTOCOLS:
            raise ValueError(
                f"Plugin '{plugin_id}' runtime protocol {raw_protocol!r} must be one of {sorted(_VALID_RUNTIME_PROTOCOLS)}."
            )

        raw_cmd = raw.get("command")
        command = str(raw_cmd).strip() if isinstance(raw_cmd, str) else ""
        if raw_type in ("stdio", "npx") and not command:
            raise ValueError(
                f"Plugin '{plugin_id}' runtime '{raw_type}' requires a non-empty 'command'."
            )

        raw_args = raw.get("args")
        if raw_args is None:
            args: tuple[str, ...] = ()
        elif isinstance(raw_args, str) or not isinstance(raw_args, Sequence):
            raise ValueError(f"Plugin '{plugin_id}' runtime 'args' must be a list of strings.")
        else:
            args = tuple(str(a) for a in raw_args)

        if raw_type in ("python", "uv") and not command and not args:
            raise ValueError(
                f"Plugin '{plugin_id}' runtime '{raw_type}' requires 'command' or 'args'."
            )

        raw_deps = raw.get("dependencies")
        runtime_deps = _coerce_string_list(raw_deps, f"plugins['{plugin_id}'].runtime.dependencies")
        merged_deps = list(top_dependencies)
        for dep in runtime_deps:
            if dep not in merged_deps:
                merged_deps.append(dep)

        raw_env = raw.get("env")
        if raw_env is not None and not isinstance(raw_env, Mapping):
            raise ValueError(f"Plugin '{plugin_id}' runtime 'env' must be an object.")
        env_map = {str(k): str(v) for k, v in (raw_env or {}).items() if v is not None}

        raw_cwd = raw.get("cwd")
        cwd = str(raw_cwd).strip() if isinstance(raw_cwd, str) and raw_cwd.strip() else None

        raw_py = raw.get("python")
        py_spec = str(raw_py).strip() if isinstance(raw_py, str) and raw_py.strip() else None

        startup_timeout = _parse_optional_positive_number(
            raw.get("startup_timeout"),
            f"plugins['{plugin_id}'].runtime.startup_timeout",
            as_float=True,
            default=DEFAULT_PLUGIN_RUNTIME_TIMEOUT,
        )
        call_timeout = _parse_optional_positive_number(
            raw.get("call_timeout"),
            f"plugins['{plugin_id}'].runtime.call_timeout",
            as_float=True,
            default=DEFAULT_PLUGIN_RUNTIME_TIMEOUT,
        )

        requires_network = _coerce_bool(raw.get("requires_network", False))
        sandbox = SandboxPolicy.from_raw(
            raw.get("sandbox"),
            field_prefix=f"plugins['{plugin_id}'].runtime.sandbox",
            default_network="inherit" if requires_network else "none",
        )

        return cls(
            type=raw_type,
            command=command,
            args=args,
            env=env_map,
            cwd=cwd,
            python=py_spec,
            dependencies=tuple(merged_deps),
            protocol=raw_protocol,
            allow_in_sandbox=_coerce_bool(raw.get("allow_in_sandbox", False)),
            requires_network=requires_network,
            startup_timeout=startup_timeout,
            call_timeout=call_timeout,
            sandbox=sandbox,
        )


@dataclass(frozen=True)
class PluginManifest:
    """Validated metadata and resource declarations parsed from ``plugin.json``."""

    id: str
    name: str
    version: str
    description: str
    path: Path
    scope: str  # "bundled" | "entrypoint" | "global" | "preset" | "project"
    author: str = ""
    homepage: str = ""
    enabled: bool = True
    provider: str | None = None
    defaults: dict[str, Any] = field(default_factory=dict)
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)
    provides: tuple[str, ...] = ()
    tools_dir: Path | None = None
    skills_dir: Path | None = None
    subagents_dir: Path | None = None
    commands_dir: Path | None = None
    hooks: tuple[dict[str, Any], ...] = ()
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    cli: tuple[PluginCliOption, ...] = ()
    dependencies: tuple[str, ...] = ()
    runtime: PluginRuntimeSpec | None = None
    frontmatter_keys: dict[str, str] = field(default_factory=dict)
    activate_on_config_keys: tuple[str, ...] = ()
    defer: bool = False
    defer_tools: tuple[str, ...] = ()
    entrypoint_object: Any = None

    @property
    def badge(self) -> str:
        return f"[{self.scope}] "

    @property
    def has_executable_surface(self) -> bool:
        """True if this plugin executes code, commands, subprocesses, or network MCP servers."""
        if self.provider is not None or self.entrypoint_object is not None:
            return True
        if self.runtime is not None or self.mcp_servers:
            return True
        if self.tools_dir is not None and any(
            p.is_file() and not p.name.startswith(("_", ".")) for p in self.tools_dir.glob("*.py")
        ):
            return True
        return any("command" in spec for spec in self.hooks)


@dataclass(frozen=True)
class DiscoveredPlugin:
    """A discovered plugin paired with its provenance scope and manifest."""

    id: str
    manifest: PluginManifest
    scope: str
    source_path: Path


@dataclass
class PluginContribution:
    """Capabilities contributed by a loaded plugin."""

    tool_providers: Sequence[ToolProvider] = ()
    model_providers: Sequence[ModelProvider] = ()
    provider_profiles: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    auth_signers: Mapping[str, Any] = field(default_factory=dict)
    auth_flows: Sequence[AuthFlowProvider] = ()
    hooks: Sequence[HookProtocol | Mapping[str, Any]] = ()
    skills: Mapping[str, Skill] = field(default_factory=dict)
    subagents: Mapping[str, Subagent] = field(default_factory=dict)
    commands: Mapping[str, Command] = field(default_factory=dict)
    tools: Sequence[Tool] = ()
    mcp_servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    code_mode_helpers: Sequence[CodeModeHelper] = ()
    request_code_mode: bool = False


@dataclass(frozen=True)
class PluginContext:
    """Runtime context passed to plugin provider factories."""

    plugin: PluginManifest
    layers: ConfigLayers
    explicit_config: Mapping[str, Any]
    trust_project_tools: bool
    allow_network_tools: bool
    sandboxed: bool
    docker: bool
    preset: AgentPreset | None
    global_dir: Path
    workspace_dir: Path | None
    registry_getter: Callable[[], ToolRegistry | None] | None = None
    plugin_mcp_servers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class PluginStatus:
    """Resolved status of one discovered plugin for CLI/TUI reporting."""

    id: str
    name: str
    version: str
    description: str
    scope: str
    path: Path
    enabled: bool
    trusted: bool
    source: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PluginInstallResult:
    """Outcome of installing or updating a plugin."""

    id: str
    path: Path
    scope: str
    source: dict[str, Any]
    updated: bool = False


def _resolve_component_dir(
    plugin_dir: Path,
    raw_value: Any,
    default_names: tuple[str, ...],
) -> Path | None:
    if raw_value is False:
        return None
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return None
        candidate = (plugin_dir / stripped).resolve()
        if not candidate.is_relative_to(plugin_dir):
            raise ValueError(f"Plugin component path '{stripped}' escapes plugin directory.")
        return candidate if candidate.is_dir() else None
    if raw_value is None or raw_value is True:
        for name in default_names:
            candidate = plugin_dir / name
            if candidate.is_dir():
                return candidate
    return None


def _parse_deferral_spec(raw: Mapping[str, Any], plugin_id: str) -> tuple[bool, list[str]]:
    """Extracts ``defer`` / ``deferred`` / ``defer_loading`` and ``defer_tools`` settings."""
    defer_all = False
    defer_tools: list[str] = []
    for key in ("defer", "deferred", "defer_loading"):
        if key not in raw or raw[key] is None:
            continue
        val = raw[key]
        if isinstance(val, (list, tuple, set)):
            defer_tools.extend(_coerce_string_list(val, f"plugins['{plugin_id}'].{key}"))
        else:
            defer_all = _coerce_bool(val)
    if "defer_tools" in raw and raw["defer_tools"] is not None:
        defer_tools.extend(
            _coerce_string_list(raw["defer_tools"], f"plugins['{plugin_id}'].defer_tools")
        )
    seen: list[str] = []
    for name in defer_tools:
        if name not in seen:
            seen.append(name)
    return defer_all, seen


def resolve_plugin_deferral(
    plugin: PluginManifest,
    layers: ConfigLayers,
    *,
    explicit_plugins: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[bool, frozenset[str]]:
    """Resolves whether a plugin's tools should be deferred across manifest and config layers."""
    defer_all = plugin.defer
    defer_tools: set[str] = set(plugin.defer_tools)
    pid = plugin.id

    def _apply(entry: Any) -> None:
        nonlocal defer_all
        if not isinstance(entry, Mapping):
            return
        for key in ("defer", "deferred", "defer_loading"):
            if key in entry and entry[key] is not None:
                val = entry[key]
                if isinstance(val, (list, tuple, set)):
                    defer_tools.update(_coerce_string_list(val, f"plugins['{pid}'].{key}"))
                else:
                    defer_all = _coerce_bool(val)
        if "defer_tools" in entry and entry["defer_tools"] is not None:
            defer_tools.update(
                _coerce_string_list(entry["defer_tools"], f"plugins['{pid}'].defer_tools")
            )

    if layers.inherit_global:
        _apply((layers.global_config.get("plugins") or {}).get(pid))
    _apply((layers.preset_config.get("plugins") or {}).get(pid))
    _apply((layers.project_config.get("plugins") or {}).get(pid))
    if explicit_plugins:
        _apply(explicit_plugins.get(pid))
    return defer_all, frozenset(defer_tools)


def _load_plugin_json_mapping(
    plugin_dir: Path,
    raw_value: Any,
    plugin_id: str,
    *,
    field_name: str,
    default_filename: str,
) -> dict[str, Any]:
    """Loads a plugin JSON/JSONC object from inline manifest data or a relative file path."""
    if raw_value is None:
        default_file = plugin_dir / default_filename
        if default_file.is_file():
            return read_jsonc(default_file)
        return {}
    if isinstance(raw_value, Mapping):
        return dict(raw_value)
    if isinstance(raw_value, str) and raw_value.strip():
        target = (plugin_dir / raw_value.strip()).resolve()
        if not target.is_relative_to(plugin_dir):
            raise ValueError(f"Plugin '{plugin_id}' {field_name} path escapes plugin directory.")
        if not target.is_file():
            raise FileNotFoundError(
                f"Plugin '{plugin_id}' {field_name} file not found: '{raw_value}'."
            )
        return read_jsonc(target)
    raise ValueError(
        f"Plugin '{plugin_id}' '{field_name}' must be an object or relative JSON path."
    )


def _load_plugin_defaults(plugin_dir: Path, raw_defaults: Any, plugin_id: str) -> dict[str, Any]:
    return _load_plugin_json_mapping(
        plugin_dir,
        raw_defaults,
        plugin_id,
        field_name="defaults",
        default_filename="defaults.json",
    )


def _load_plugin_providers(
    plugin_dir: Path, raw_providers: Any, plugin_id: str
) -> dict[str, dict[str, Any]]:
    raw_map = _load_plugin_json_mapping(
        plugin_dir,
        raw_providers,
        plugin_id,
        field_name="providers",
        default_filename="providers.json",
    )
    providers: dict[str, dict[str, Any]] = {}
    for key, profile in raw_map.items():
        clean_key = str(key).strip().lower()
        if not clean_key or not isinstance(profile, Mapping):
            raise ValueError(f"Plugin '{plugin_id}' invalid providers entry {key!r}.")
        providers[clean_key] = dict(profile)
    return providers


def load_plugin_manifest(
    plugin_dir: Path | str,
    *,
    scope: str = "global",
    plugin_id: str | None = None,
) -> PluginManifest:
    """Loads and validates a plugin bundle's ``plugin.json`` manifest."""
    resolved = Path(plugin_dir).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Plugin directory not found: '{plugin_dir}'")

    manifest_path = resolved / PLUGIN_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ValueError(f"Plugin directory '{resolved}' is missing '{PLUGIN_MANIFEST_FILENAME}'.")

    raw_text = manifest_path.read_text(encoding="utf-8")
    try:
        data = json.loads(strip_json_comments(raw_text))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in '{manifest_path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in '{manifest_path}'.")

    raw_id = plugin_id or data.get("id") or data.get("name") or resolved.name
    norm_id = validate_plugin_id(str(raw_id))
    display_name = str(data.get("name") or norm_id).strip() or norm_id
    version = str(data.get("version") or "0.0.0").strip() or "0.0.0"
    description = str(data.get("description") or display_name).strip() or display_name
    author = str(data.get("author") or "").strip()
    homepage = str(data.get("homepage") or "").strip()
    enabled = _coerce_bool(data.get("enabled", True))

    raw_provider = data.get("provider")
    provider = (
        str(raw_provider).strip()
        if isinstance(raw_provider, str) and raw_provider.strip()
        else None
    )

    defaults = _load_plugin_defaults(resolved, data.get("defaults"), norm_id)
    providers = _load_plugin_providers(resolved, data.get("providers"), norm_id)
    raw_provides = data.get("provides", data.get("capabilities"))
    provides = tuple(
        item.lower() for item in _coerce_string_list(raw_provides, f"plugins['{norm_id}'].provides")
    )

    tools_dir = _resolve_component_dir(resolved, data.get("tools"), ("tools",))
    skills_dir = _resolve_component_dir(resolved, data.get("skills"), ("skills",))
    subagents_dir = _resolve_component_dir(
        resolved,
        data.get("subagents", data.get("agents")),
        ("subagents", "agents"),
    )
    commands_dir = _resolve_component_dir(resolved, data.get("commands"), ("commands",))

    hook_specs = tuple(parse_hook_specs(data.get("hooks"), scope=scope))

    raw_mcp = data.get("mcp_servers")
    if raw_mcp is None:
        raw_mcp = data.get("mcpServers")
    mcp_servers: dict[str, dict[str, Any]] = {}
    if raw_mcp is not None:
        if not isinstance(raw_mcp, Mapping):
            raise ValueError(f"Plugin '{norm_id}' 'mcp_servers' must be an object.")
        for srv_name, srv_spec in raw_mcp.items():
            clean_srv = str(srv_name).strip()
            if not clean_srv or not isinstance(srv_spec, Mapping):
                raise ValueError(f"Plugin '{norm_id}' invalid mcp_servers entry {srv_name!r}.")
            entry = dict(srv_spec)
            entry["scope"] = scope
            mcp_servers[clean_srv] = entry

    raw_cli = data.get("cli") or []
    if not isinstance(raw_cli, Sequence) or isinstance(raw_cli, (str, bytes)):
        raise ValueError(f"Plugin '{norm_id}' 'cli' must be a list of option objects.")
    cli_options = tuple(
        PluginCliOption.from_mapping(item, plugin_id=norm_id)
        for item in raw_cli
        if isinstance(item, Mapping)
    )

    dependencies = tuple(
        _coerce_string_list(data.get("dependencies"), f"plugins['{norm_id}'].dependencies")
    )
    raw_runtime = data.get("runtime")
    runtime: PluginRuntimeSpec | None = None
    if raw_runtime is not None:
        if not isinstance(raw_runtime, Mapping):
            raise ValueError(f"Plugin '{norm_id}' 'runtime' must be an object.")
        runtime = PluginRuntimeSpec.from_mapping(
            raw_runtime, plugin_id=norm_id, top_dependencies=dependencies
        )

    raw_fm = data.get("frontmatter_keys")
    frontmatter_keys: dict[str, str] = {}
    if raw_fm is not None:
        if not isinstance(raw_fm, Mapping):
            raise ValueError(f"Plugin '{norm_id}' 'frontmatter_keys' must be an object.")
        for k, v in raw_fm.items():
            key_name = str(k).strip()
            key_type = str(v).strip().lower()
            if key_name and key_type in _VALID_FRONTMATTER_TYPES:
                frontmatter_keys[key_name] = key_type

    activate_keys = tuple(
        _coerce_string_list(
            data.get("activate_on_config_keys"),
            f"plugins['{norm_id}'].activate_on_config_keys",
        )
    )
    defer_all, defer_tools_list = _parse_deferral_spec(data, norm_id)

    return PluginManifest(
        id=norm_id,
        name=display_name,
        version=version,
        description=description,
        path=resolved,
        scope=scope,
        author=author,
        homepage=homepage,
        enabled=enabled,
        provider=provider,
        defaults=defaults,
        providers=providers,
        provides=provides,
        tools_dir=tools_dir,
        skills_dir=skills_dir,
        subagents_dir=subagents_dir,
        commands_dir=commands_dir,
        hooks=hook_specs,
        mcp_servers=mcp_servers,
        cli=cli_options,
        dependencies=dependencies,
        runtime=runtime,
        frontmatter_keys=frontmatter_keys,
        activate_on_config_keys=activate_keys,
        defer=defer_all,
        defer_tools=tuple(defer_tools_list),
    )


def load_plugin_state(base_dir: Path | None) -> dict[str, Any]:
    """Loads machine-managed plugin state (``plugins.json``) from ``base_dir``."""
    if base_dir is None:
        return {"plugins": {}}
    path = Path(base_dir) / PLUGIN_STATE_FILENAME
    data = read_jsonc(path)
    plugins = data.get("plugins")
    if not isinstance(plugins, dict):
        return {"plugins": {}}
    return {"plugins": dict(plugins)}


def save_plugin_state(base_dir: Path, state: Mapping[str, Any]) -> Path:
    """Atomically saves ``plugins.json`` inside ``base_dir``."""
    target_dir = Path(base_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / PLUGIN_STATE_FILENAME
    payload = {"plugins": dict(state.get("plugins") or {})}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _discover_plugins_in_dir(plugins_dir: Path, *, scope: str) -> list[DiscoveredPlugin]:
    if not plugins_dir.is_dir():
        return []
    found: list[DiscoveredPlugin] = []
    for entry in sorted(plugins_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")) or entry.name == "__pycache__":
            continue
        if not (entry / PLUGIN_MANIFEST_FILENAME).is_file():
            continue
        try:
            manifest = load_plugin_manifest(entry, scope=scope)
        except Exception as exc:
            print(f"⚠️ Warning: Skipping invalid plugin '{entry}': {exc}", file=sys.stderr)
            continue
        found.append(
            DiscoveredPlugin(
                id=manifest.id,
                manifest=manifest,
                scope=scope,
                source_path=entry,
            )
        )
    return found


def _discover_entrypoint_plugins() -> list[DiscoveredPlugin]:
    """Discovers third-party plugins registered under ``microharness.plugins`` entry points."""
    found: list[DiscoveredPlugin] = []
    try:
        eps = importlib.metadata.entry_points(group=PLUGIN_ENTRYPOINT_GROUP)
    except Exception:
        return found

    for ep in sorted(eps, key=lambda e: e.name):
        try:
            ep_id = validate_plugin_id(ep.name)
            loaded = ep.load()
            if isinstance(loaded, (str, Path)):
                manifest = load_plugin_manifest(Path(loaded), scope="entrypoint", plugin_id=ep_id)
                found.append(
                    DiscoveredPlugin(
                        id=manifest.id,
                        manifest=manifest,
                        scope="entrypoint",
                        source_path=manifest.path,
                    )
                )
            elif isinstance(loaded, PluginManifest):
                found.append(
                    DiscoveredPlugin(
                        id=loaded.id,
                        manifest=loaded,
                        scope="entrypoint",
                        source_path=loaded.path,
                    )
                )
            else:
                desc = str(getattr(loaded, "description", "") or f"Entrypoint plugin {ep.value}")
                manifest = PluginManifest(
                    id=ep_id,
                    name=ep.name,
                    version=str(getattr(loaded, "version", "0.0.0")),
                    description=desc,
                    path=Path.cwd(),
                    scope="entrypoint",
                    entrypoint_object=loaded,
                )
                found.append(
                    DiscoveredPlugin(
                        id=ep_id,
                        manifest=manifest,
                        scope="entrypoint",
                        source_path=Path(f"entrypoint:{ep.value}"),
                    )
                )
        except Exception as exc:
            print(
                f"⚠️ Warning: Skipping invalid entrypoint plugin '{ep.name}': {exc}",
                file=sys.stderr,
            )
    return found


def discover_plugins(
    workspace: Path | str | None = None,
    global_dir: Path | str | None = None,
    *,
    preset: AgentPreset | None = None,
    enable_entrypoint_plugins: bool = False,
    inherit_global: bool = True,
    inherit_project: bool = True,
) -> dict[str, DiscoveredPlugin]:
    """Discovers plugins across bundled, entry point, global, preset, and project scopes."""
    discovered: dict[str, DiscoveredPlugin] = {}

    # 1. Bundled first-party plugins (e.g. plugins/mcp/)
    for item in _discover_plugins_in_dir(get_bundled_plugins_dir(), scope="bundled"):
        discovered[item.id] = item

    # 2. Optional Python package entry points
    if enable_entrypoint_plugins:
        for item in _discover_entrypoint_plugins():
            discovered[item.id] = item

    # 3. Global user plugins (~/.microharness/plugins/)
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    if inherit_global:
        for item in _discover_plugins_in_dir(resolved_global / "plugins", scope="global"):
            discovered[item.id] = item

    # 4. Preset-bundled plugins (<preset>/plugins/)
    if preset is not None:
        for item in _discover_plugins_in_dir(preset.path / "plugins", scope=preset.scope):
            discovered[item.id] = item

    # 5. Project-local plugins (.microharness/plugins/)
    if inherit_project and workspace is not None:
        ws_plugins = Path(workspace).resolve() / ".microharness" / "plugins"
        for item in _discover_plugins_in_dir(ws_plugins, scope="project"):
            discovered[item.id] = item

    return discovered


def get_plugin_frontmatter_keys(
    workspace: Path | str | None = None,
    global_dir: Path | str | None = None,
) -> dict[str, str]:
    """Collects plugin-declared ``agent.md`` frontmatter key types without importing plugin code."""
    merged: dict[str, str] = {}
    for item in discover_plugins(workspace=workspace, global_dir=global_dir).values():
        merged.update(item.manifest.frontmatter_keys)
    return merged


def resolve_plugin_enabled(
    plugin: PluginManifest,
    layers: ConfigLayers,
    *,
    global_state: Mapping[str, Any] | None = None,
    project_state: Mapping[str, Any] | None = None,
    explicit_disabled: Sequence[str] = (),
    explicit_plugins: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Resolves whether a discovered plugin is enabled across state and config layers."""
    pid = plugin.id
    enabled = plugin.enabled

    g_state_entry = (global_state or {}).get("plugins", {}).get(pid)
    if isinstance(g_state_entry, Mapping) and "enabled" in g_state_entry:
        enabled = _coerce_bool(g_state_entry["enabled"])

    if layers.inherit_global:
        g_cfg_entry = (layers.global_config.get("plugins") or {}).get(pid)
        if isinstance(g_cfg_entry, Mapping) and "enabled" in g_cfg_entry:
            enabled = _coerce_bool(g_cfg_entry["enabled"])
        if pid in {
            s.lower()
            for s in _coerce_string_list(
                layers.global_config.get("disabled_plugins"), "disabled_plugins"
            )
        }:
            enabled = False

    p_cfg_entry = (layers.preset_config.get("plugins") or {}).get(pid)
    if isinstance(p_cfg_entry, Mapping) and "enabled" in p_cfg_entry:
        enabled = _coerce_bool(p_cfg_entry["enabled"])
    if pid in {
        s.lower()
        for s in _coerce_string_list(
            layers.preset_config.get("disabled_plugins"), "disabled_plugins"
        )
    }:
        enabled = False

    proj_state_entry = (project_state or {}).get("plugins", {}).get(pid)
    if isinstance(proj_state_entry, Mapping) and "enabled" in proj_state_entry:
        enabled = _coerce_bool(proj_state_entry["enabled"])

    proj_cfg_entry = (layers.project_config.get("plugins") or {}).get(pid)
    if isinstance(proj_cfg_entry, Mapping) and "enabled" in proj_cfg_entry:
        enabled = _coerce_bool(proj_cfg_entry["enabled"])
    if pid in {
        s.lower()
        for s in _coerce_string_list(
            layers.project_config.get("disabled_plugins"), "disabled_plugins"
        )
    }:
        enabled = False

    if explicit_plugins and isinstance(explicit_plugins.get(pid), Mapping):
        if "enabled" in explicit_plugins[pid]:
            enabled = _coerce_bool(explicit_plugins[pid]["enabled"])

    if pid in {str(s).strip().lower() for s in explicit_disabled if str(s).strip()}:
        enabled = False

    return enabled


def is_plugin_trusted(
    plugin: PluginManifest,
    *,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> bool:
    """Returns True if executable code/commands from ``plugin`` are permitted to run."""
    if plugin.scope in ("bundled", "global"):
        return True
    if plugin.scope == "entrypoint":
        return bool(enable_entrypoint_plugins)
    return bool(trust_project_tools)


def should_activate_plugin(
    plugin: PluginManifest,
    layers: ConfigLayers,
    explicit_options: Mapping[str, Any] | None = None,
    *,
    extra_keys_present: Sequence[str] = (),
) -> bool:
    """Returns True when a plugin should be imported/loaded (supports lazy ``activate_on_config_keys``)."""
    if not plugin.activate_on_config_keys:
        return True
    keys = set(plugin.activate_on_config_keys)
    for k in extra_keys_present:
        if k in keys:
            return True
    if explicit_options:
        for k, v in explicit_options.items():
            if k in keys and v is not None:
                return True
    if plugin.id in (layers.merged.get("plugins") or {}):
        return True
    for layer in (layers.global_config, layers.preset_config, layers.project_config):
        for k in keys:
            if k in layer and layer[k] is not None:
                return True
    return False


def _import_object_from_spec(plugin: PluginManifest, spec: str) -> Any:
    """Resolves ``file.py:attr``, ``file.py``, or ``module.path:attr`` inside ``plugin.path``."""
    target, sep, attr = spec.partition(":")
    target = target.strip()
    attr = attr.strip() if sep else ""

    if target.endswith(".py") or "/" in target or "\\" in target:
        file_path = (plugin.path / target).resolve()
        if not file_path.is_relative_to(plugin.path):
            raise ValueError(f"Plugin '{plugin.id}' provider path '{target}' escapes plugin dir.")
        if not file_path.is_file():
            raise FileNotFoundError(f"Plugin '{plugin.id}' provider file not found: '{file_path}'.")
        # Prefer regular package import when inside bundled/importable packages, else file loader
        bundled_root = get_bundled_plugins_dir().parent
        if file_path.is_relative_to(bundled_root):
            rel_parts = file_path.relative_to(bundled_root).with_suffix("").parts
            if rel_parts and rel_parts[-1] == "__init__":
                rel_parts = rel_parts[:-1]
            mod = importlib.import_module(".".join(rel_parts))
        else:
            mod_name = f"_mh_plugin_{plugin.id}_{abs(hash(str(file_path)))}"
            mod_spec = importlib.util.spec_from_file_location(mod_name, file_path)
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(f"Cannot load module from '{file_path}'.")
            mod = importlib.util.module_from_spec(mod_spec)
            sys.modules[mod_name] = mod
            try:
                mod_spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(mod_name, None)
                raise
    else:
        mod = importlib.import_module(target)

    if attr:
        return getattr(mod, attr)
    for candidate in ("create_plugin", "create_provider", "get_provider", "provider"):
        if hasattr(mod, candidate):
            return getattr(mod, candidate)
    raise ValueError(
        f"Plugin '{plugin.id}' module '{target}' does not expose create_plugin/create_provider."
    )


def _classify_provider_items(items: Sequence[Any]) -> PluginContribution:
    """Partitions direct provider instances into a :class:`PluginContribution`."""
    tool_providers: list[ToolProvider] = []
    model_providers: list[ModelProvider] = []
    auth_flows: list[AuthFlowProvider] = []
    for item in items:
        if isinstance(item, ToolProvider):
            tool_providers.append(item)
        if isinstance(item, ModelProvider):
            model_providers.append(item)
        if isinstance(item, AuthFlowProvider):
            auth_flows.append(item)
    return PluginContribution(
        tool_providers=tool_providers,
        model_providers=model_providers,
        auth_flows=auth_flows,
    )


def _invoke_provider_factory(target: Any, ctx: PluginContext) -> PluginContribution:
    """Normalizes a plugin factory/class/instance into a :class:`PluginContribution`."""
    if not inspect.isclass(target) and isinstance(
        target, (ToolProvider, ModelProvider, AuthFlowProvider)
    ):
        return _classify_provider_items([target])

    if callable(target):
        sig = inspect.signature(target)
        params = sig.parameters
        if "ctx" in params:
            res = target(ctx=ctx)
        elif "context" in params:
            res = target(context=ctx)
        elif any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            res = target(ctx=ctx)
        elif len(params) == 1:
            res = target(ctx)
        else:
            res = target()
    else:
        res = target

    if isinstance(res, PluginContribution):
        return res
    if isinstance(res, (ToolProvider, ModelProvider, AuthFlowProvider)):
        return _classify_provider_items([res])
    if isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
        return _classify_provider_items(res)
    if res is None:
        return PluginContribution()
    raise TypeError(
        f"Plugin '{ctx.plugin.id}' provider returned unsupported object of type {type(res).__name__}."
    )


# ---------------------------------------------------------------------------
# Isolated Plugin Environments & Stdio JSON-RPC ToolProvider
# ---------------------------------------------------------------------------


def build_runtime_command(
    plugin: PluginManifest,
    runtime: PluginRuntimeSpec,
) -> tuple[list[str], dict[str, str], Path | None]:
    """Resolves the subprocess command, environment, and cwd for an isolated plugin runtime."""
    env = os.environ.copy()
    env.update(_resolve_env_dict(runtime.env))

    cwd: Path | None = None
    if runtime.cwd:
        cand = Path(runtime.cwd)
        cwd = (plugin.path / cand).resolve() if not cand.is_absolute() else cand.resolve()
    else:
        cwd = plugin.path

    def _resolve_arg(arg: str) -> str:
        cand = plugin.path / arg
        if not Path(arg).is_absolute() and (arg.endswith(".py") or "/" in arg) and cand.is_file():
            return str(cand)
        return arg

    resolved_args = [_resolve_arg(a) for a in runtime.args]
    venv_python = plugin.path / ".venv" / "bin" / "python"

    if runtime.type == "uv":
        if venv_python.is_file() and not runtime.dependencies:
            cmd = [str(venv_python)]
        else:
            cmd = ["uv", "run", "--no-project"]
            if runtime.python:
                cmd.extend(["--python", runtime.python])
            for dep in runtime.dependencies:
                cmd.extend(["--with", dep])
            if runtime.command and runtime.command not in ("python", "python3"):
                cmd.append(_resolve_arg(runtime.command))
            else:
                cmd.append("python")
        cmd.extend(resolved_args)
    elif runtime.type == "python":
        py_bin = str(venv_python) if venv_python.is_file() else (runtime.command or sys.executable)
        cmd = [py_bin, *resolved_args]
    elif runtime.type == "npx":
        exe = runtime.command or "npx"
        cmd = [exe, *resolved_args]
    else:
        exe = _resolve_arg(runtime.command)
        cmd = [exe, *resolved_args]

    return cmd, env, cwd


def prepare_plugin_venv(
    plugin: PluginManifest,
    *,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> Path:
    """Creates a dedicated ``.venv`` inside ``plugin.path`` via ``uv`` and installs dependencies."""
    deps = plugin.runtime.dependencies if plugin.runtime is not None else plugin.dependencies
    venv_dir = plugin.path / ".venv"
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("`uv` is required to prepare an isolated plugin environment.")
    py_args = (
        ["--python", plugin.runtime.python] if (plugin.runtime and plugin.runtime.python) else []
    )
    subprocess.run(
        [uv_bin, "venv", str(venv_dir), *py_args],
        cwd=str(plugin.path),
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if deps:
        venv_py = venv_dir / "bin" / "python"
        subprocess.run(
            [uv_bin, "pip", "install", "--python", str(venv_py), *deps],
            cwd=str(plugin.path),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    return venv_dir


class StdioPluginTool:
    """Tool wrapper delegating execution to an isolated ``StdioPluginToolProvider``."""

    def __init__(
        self,
        provider: StdioPluginToolProvider,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        read_only: bool = False,
        requires_network: bool = False,
        env: Environment | None = None,
    ):
        self._provider = provider
        self.name = name
        self.description = description
        self.parameters = parameters
        self.modifies_files = not read_only
        self.parallel_safe = read_only
        self.requires_network = requires_network
        self.env = env

    def execute(self_, /, **kwargs: Any) -> tuple[int, str]:
        if is_read_only_environment(self_.env) and self_.modifies_files:
            return (
                1,
                f"Error: Plugin tool '{self_.name}' is not marked read-only and is blocked in read-only mode.",
            )
        return self_._provider.call_tool(self_.name, dict(kwargs))


class StdioPluginToolProvider:
    """Generic newline-delimited JSON-RPC 2.0 stdio ``ToolProvider`` for isolated plugins."""

    def __init__(
        self,
        plugin: PluginManifest,
        runtime: PluginRuntimeSpec,
        *,
        trust_project_tools: bool = False,
        allow_network_tools: bool = True,
        sandboxed: bool = False,
        docker: bool = False,
        enable_entrypoint_plugins: bool = False,
    ):
        self.name = plugin.id
        self.plugin = plugin
        self.runtime = runtime
        self.trust_project_tools = trust_project_tools
        self.allow_network_tools = allow_network_tools
        self.sandboxed = sandboxed
        self.docker = docker
        self.enable_entrypoint_plugins = enable_entrypoint_plugins
        self._proc: subprocess.Popen[str] | None = None
        self._prepared: PreparedSandboxCommand | None = None
        self._use_process_group = False
        self._reader_thread: threading.Thread | None = None
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._next_id = 0
        self._tool_specs: list[dict[str, Any]] = []
        self._env: Environment | None = None

    def startup(self, env: Any) -> None:
        self.teardown()
        self._env = env if isinstance(env, Environment) else None
        if not is_plugin_trusted(
            self.plugin,
            trust_project_tools=self.trust_project_tools,
            enable_entrypoint_plugins=self.enable_entrypoint_plugins,
        ):
            return
        if self.runtime.requires_network and not self.allow_network_tools:
            return
        if self.runtime.sandbox.network in ("full", "allowlist") and not self.allow_network_tools:
            return

        backend, reason = resolve_sandbox_backend(
            self.runtime.sandbox,
            env=env,
            sandboxed=self.sandboxed,
            docker=self.docker,
            allow_in_sandbox=self.runtime.allow_in_sandbox,
        )
        if backend is None:
            print(
                f"⚠️ Warning: Skipping plugin '{self.name}' stdio runtime: {reason}.",
                file=sys.stderr,
            )
            return

        cmd, _, cwd = build_runtime_command(self.plugin, self.runtime)
        explicit_env = _resolve_env_dict(self.runtime.env)
        prepared = prepare_sandboxed_command(
            cmd,
            backend=backend,
            policy=self.runtime.sandbox,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            explicit_env=explicit_env,
            extra_read_paths=(str(self.plugin.path),),
            allow_network_tools=self.allow_network_tools,
            inherit_host_env_when_unsandboxed=True,
        )
        self._prepared = prepared
        self._use_process_group = os.name == "posix" and prepared.backend != "docker"
        try:
            self._proc = subprocess.Popen(
                prepared.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=prepared.cwd,
                env=prepared.env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=self._use_process_group,
            )
        except Exception:
            self.teardown()
            raise
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"microharness-plugin-{self.name}",
            daemon=True,
        )
        self._reader_thread.start()

        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "microharness", "version": _CORE_VERSION},
                    "capabilities": {},
                },
                timeout=self.runtime.startup_timeout,
            )
            self._notify("notifications/initialized", {})
            res = self._request("tools/list", {}, timeout=self.runtime.startup_timeout)
            raw_tools = res.get("tools") or []
            if isinstance(raw_tools, list):
                self._tool_specs = [dict(item) for item in raw_tools if isinstance(item, Mapping)]
        except Exception:
            self.teardown()
            raise

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except Exception:
                    continue
                if not isinstance(msg, dict) or "id" not in msg:
                    continue
                req_id = msg["id"]
                with self._lock:
                    q = self._pending.get(req_id)
                if q is not None:
                    q.put(msg)
        finally:
            with self._lock:
                pending = list(self._pending.values())
            for q in pending:
                try:
                    q.put_nowait(
                        {"error": {"message": f"Plugin '{self.name}' stdio process closed stdout."}}
                    )
                except queue.Full:
                    pass

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"Plugin '{self.name}' stdio process is not running.")
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        with self._lock:
            proc.stdin.write(payload)
            proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"Plugin '{self.name}' stdio process is not running.")
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = q
            payload = (
                json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
                + "\n"
            )
            proc.stdin.write(payload)
            proc.stdin.flush()

        try:
            resp = q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Plugin '{self.name}' request '{method}' timed out after {timeout}s."
            ) from exc
        finally:
            with self._lock:
                self._pending.pop(req_id, None)

        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise RuntimeError(msg)
        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def get_tools(self) -> Sequence[Tool]:
        out: list[Tool] = []
        for spec in self._tool_specs:
            name = str(spec.get("name") or "").strip()
            if not name:
                continue
            desc = str(spec.get("description") or name)
            raw_params = spec.get("inputSchema") or spec.get("parameters")
            if isinstance(raw_params, Mapping):
                params = {str(k): v for k, v in raw_params.items() if k != "$schema"}
                raw_props = params.get("properties")
                params["properties"] = (
                    {
                        str(k): dict(v) if isinstance(v, Mapping) else {"type": "any"}
                        for k, v in raw_props.items()
                    }
                    if isinstance(raw_props, Mapping)
                    else {}
                )
            else:
                params = {"type": "object", "properties": {}}
            annotations = spec.get("annotations")
            read_only = bool(
                annotations.get("readOnlyHint", False)
                if isinstance(annotations, Mapping)
                else spec.get("read_only", False)
            )
            out.append(
                StdioPluginTool(
                    self,
                    name=name,
                    description=desc,
                    parameters=params,
                    read_only=read_only,
                    requires_network=self.runtime.requires_network,
                    env=self._env,
                )
            )
        return out

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> tuple[int, str]:
        try:
            res = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
                timeout=self.runtime.call_timeout,
            )
        except Exception as exc:
            return 1, f"Error executing plugin tool '{self.name}/{tool_name}': {exc}"
        is_error = bool(res.get("isError", False))
        content = res.get("content")
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, Mapping) and "text" in item
            ]
            text = "\n".join(parts)
        elif "output" in res:
            text = str(res["output"])
        else:
            text = json.dumps(res)
        return (1 if is_error else 0), text

    def prompt_summary(self) -> str:
        if not self._tool_specs:
            return ""
        names = ", ".join(str(s.get("name", "")) for s in self._tool_specs if s.get("name"))
        return f"Plugin '{self.name}' tools available: {names}" if names else ""

    def teardown(self) -> None:
        proc = self._proc
        self._proc = None
        prepared = self._prepared
        self._prepared = None
        self._tool_specs = []
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                if prepared is not None and prepared.backend == "docker":
                    prepared.cleanup_container_exec()
                try:
                    if self._use_process_group:
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=DEFAULT_SANDBOX_TEARDOWN_TIMEOUT)
                except Exception:
                    try:
                        if self._use_process_group:
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except Exception:
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:
                pass
        if prepared is not None:
            prepared.cleanup()


def _iter_plugin_entries(folder: Path | None, *, pattern: str | None = None) -> list[Path]:
    if folder is None or not folder.is_dir():
        return []
    entries = sorted(folder.glob(pattern)) if pattern else sorted(folder.iterdir())
    return [
        entry
        for entry in entries
        if not entry.name.startswith(("_", "."))
        and entry.name.lower() not in {"readme.md", "__pycache__"}
    ]


def load_plugin_declarative_components(
    plugin: PluginManifest,
    *,
    workspace_dir: Path | None = None,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = True,
    env: Environment | None = None,
    warn_untrusted: bool = True,
) -> PluginContribution:
    """Loads directory-based components (skills, subagents, commands, tools) for a plugin."""
    skills: dict[str, Skill] = {}
    for entry in _iter_plugin_entries(plugin.skills_dir):
        loaded = _load_skill(entry, plugin.scope, workspace_dir)
        if loaded is not None:
            sid, item = loaded
            skills[sid] = item

    subagents: dict[str, Subagent] = {}
    for entry in _iter_plugin_entries(plugin.subagents_dir):
        loaded = _load_subagent(entry, plugin.scope, None)
        if loaded is not None:
            sub_id, item = loaded
            subagents[sub_id] = item

    commands: dict[str, Command] = {}
    for entry in _iter_plugin_entries(plugin.commands_dir, pattern="*.md"):
        cmd_id, item = _load_command(entry, plugin.scope)
        commands[cmd_id] = item

    trusted = is_plugin_trusted(
        plugin,
        trust_project_tools=trust_project_tools,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    )
    tools: list[Tool] = []
    if env is not None and plugin.tools_dir is not None:
        if trusted:
            for entry in _iter_plugin_entries(plugin.tools_dir, pattern="*.py"):
                tools.extend(load_tool_plugin(entry, env=env))
        elif warn_untrusted and plugin.has_executable_surface:
            print(
                f"⚠️ Warning: Skipping untrusted {plugin.scope} plugin '{plugin.id}' tools "
                f"in '{plugin.tools_dir}'. Pass --trust-project-tools to enable.",
                file=sys.stderr,
            )

    return PluginContribution(
        skills=skills,
        subagents=subagents,
        commands=commands,
        tools=tools,
    )


def load_plugin_contribution(
    plugin: PluginManifest,
    ctx: PluginContext,
    *,
    env: Environment | None = None,
) -> PluginContribution:
    """Loads components and optional providers contributed by one enabled plugin."""
    trusted = is_plugin_trusted(
        plugin,
        trust_project_tools=ctx.trust_project_tools,
        enable_entrypoint_plugins=True,  # entrypoint discovery itself is gated by enable_entrypoint_plugins
    )
    provider_profiles = {k: dict(v) for k, v in plugin.providers.items()}
    base = load_plugin_declarative_components(
        plugin,
        workspace_dir=ctx.workspace_dir,
        trust_project_tools=ctx.trust_project_tools,
        enable_entrypoint_plugins=True,
        env=env,
        warn_untrusted=False,
    )
    if not trusted and (plugin.has_executable_surface or plugin.providers):
        print(
            f"⚠️ Warning: Skipping untrusted {plugin.scope} plugin '{plugin.id}' executable/provider components "
            f"in '{plugin.path}'. Pass --trust-project-tools to enable.",
            file=sys.stderr,
        )
        return base

    hooks: list[HookProtocol | Mapping[str, Any]] = list(plugin.hooks)
    mcp_servers: dict[str, dict[str, Any]] = {k: dict(v) for k, v in plugin.mcp_servers.items()}

    contrib = PluginContribution(
        provider_profiles=provider_profiles,
        hooks=hooks,
        skills=base.skills,
        subagents=base.subagents,
        commands=base.commands,
        tools=base.tools,
        mcp_servers=mcp_servers,
    )

    if plugin.entrypoint_object is not None:
        ep_contrib = _invoke_provider_factory(plugin.entrypoint_object, ctx)
        contrib = _merge_contributions(contrib, ep_contrib)
    elif plugin.provider is not None:
        factory = _import_object_from_spec(plugin, plugin.provider)
        prov_contrib = _invoke_provider_factory(factory, ctx)
        contrib = _merge_contributions(contrib, prov_contrib)

    if plugin.runtime is not None and not contrib.tool_providers:
        if plugin.runtime.protocol == "mcp-stdio":
            cmd, _, cwd = build_runtime_command(plugin, plugin.runtime)
            sandbox_dict = plugin.runtime.sandbox.to_dict()
            plugin_path_str = str(plugin.path)
            if plugin_path_str not in sandbox_dict["read_paths"]:
                sandbox_dict["read_paths"].append(plugin_path_str)
            mcp_servers[plugin.id] = {
                "command": cmd[0],
                "args": cmd[1:],
                "env": _resolve_env_dict(plugin.runtime.env),
                "cwd": str(cwd) if cwd else None,
                "scope": plugin.scope,
                "description": plugin.description,
                "allow_in_sandbox": plugin.runtime.allow_in_sandbox,
                "startup_timeout": plugin.runtime.startup_timeout,
                "call_timeout": plugin.runtime.call_timeout,
                "sandbox": sandbox_dict,
            }
            contrib.mcp_servers = mcp_servers
        else:
            contrib.tool_providers = [
                StdioPluginToolProvider(
                    plugin,
                    plugin.runtime,
                    trust_project_tools=ctx.trust_project_tools,
                    allow_network_tools=ctx.allow_network_tools,
                    sandboxed=ctx.sandboxed,
                    docker=ctx.docker,
                    enable_entrypoint_plugins=True,
                )
            ]

    return contrib


def _merge_contributions(base: PluginContribution, extra: PluginContribution) -> PluginContribution:
    helpers = list(base.code_mode_helpers) + list(extra.code_mode_helpers)
    for prov in extra.tool_providers:
        if isinstance(prov, CodeModeHelperProvider):
            for h in prov.get_code_mode_helpers():
                if isinstance(h, CodeModeHelper):
                    helpers.append(h)

    merged_profiles = {k: dict(v) for k, v in base.provider_profiles.items()}
    for k, v in extra.provider_profiles.items():
        merged_profiles[k] = {**merged_profiles.get(k, {}), **dict(v)}

    return PluginContribution(
        tool_providers=[*base.tool_providers, *extra.tool_providers],
        model_providers=[*base.model_providers, *extra.model_providers],
        provider_profiles=merged_profiles,
        auth_signers={**base.auth_signers, **extra.auth_signers},
        auth_flows=[*base.auth_flows, *extra.auth_flows],
        hooks=[*base.hooks, *extra.hooks],
        skills={**base.skills, **extra.skills},
        subagents={**base.subagents, **extra.subagents},
        commands={**base.commands, **extra.commands},
        tools=[*base.tools, *extra.tools],
        mcp_servers={**base.mcp_servers, **extra.mcp_servers},
        code_mode_helpers=helpers,
        request_code_mode=base.request_code_mode or extra.request_code_mode,
    )


def register_plugin_auth_signers(
    signers: Mapping[str, Any],
    *,
    plugin_id: str = "",
) -> dict[str, Any]:
    """Registers custom auth signers contributed by a plugin, skipping collisions safely."""
    from core.auth import get_signer

    registered: dict[str, Any] = {}
    label = f" from plugin '{plugin_id}'" if plugin_id else ""
    for scheme_name, signer in signers.items():
        clean_name = str(scheme_name or "").strip().lower()
        if not clean_name:
            continue
        try:
            existing = get_signer(clean_name)
        except KeyError:
            existing = None
        if existing is not None:
            if existing is not signer:
                print(
                    f"Warning: Skipping auth scheme '{clean_name}'{label}: scheme {clean_name!r} already registered",
                    file=sys.stderr,
                )
            continue
        try:
            register_scheme(clean_name, signer)
            registered[clean_name] = signer
        except Exception as exc:
            print(
                f"Warning: Skipping auth scheme '{clean_name}'{label}: {exc}",
                file=sys.stderr,
            )
    return registered


_MODEL_CAPABILITY_TAGS = frozenset({"model", "models", "model_provider", "auth"})


def load_model_plugins(
    layers: ConfigLayers,
    *,
    workspace_dir: Path | None = None,
    global_dir: Path | None = None,
    preset: AgentPreset | None = None,
    trust_project_tools: bool = False,
    enable_plugins: bool = True,
    enable_entrypoint_plugins: bool = False,
    plugin_options: Mapping[str, Any] | None = None,
    explicit_plugins: Mapping[str, Mapping[str, Any]] | None = None,
    disabled_plugins: Sequence[str] = (),
) -> PluginContribution:
    """Discovers and loads model/auth capabilities from enabled, trusted plugins.

    Only plugins declaring ``providers`` (e.g. ``providers.json``) or ``provides``
    containing model/auth capability tags are imported here, keeping startup fast
    when only tool plugins are installed.
    """
    if not enable_plugins:
        return PluginContribution()

    resolved_global = Path(global_dir) if global_dir is not None else get_default_global_dir()
    inherit_global = preset.inherit_global if preset is not None else True
    inherit_project = preset.inherit_project if preset is not None else True
    global_state = load_plugin_state(resolved_global) if inherit_global else {"plugins": {}}
    project_state = (
        load_plugin_state(workspace_dir / ".microharness")
        if (inherit_project and workspace_dir is not None)
        else {"plugins": {}}
    )
    discovered = discover_plugins(
        workspace=workspace_dir,
        global_dir=resolved_global,
        preset=preset,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
        inherit_global=inherit_global,
        inherit_project=inherit_project,
    )

    merged = PluginContribution()
    base_opts = dict(plugin_options or {})
    explicit_map = dict(explicit_plugins or {})

    for pid, item in discovered.items():
        manifest = item.manifest
        if not resolve_plugin_enabled(
            manifest,
            layers,
            global_state=global_state,
            project_state=project_state,
            explicit_disabled=disabled_plugins,
            explicit_plugins=explicit_map,
        ):
            continue
        has_model_tag = any(tag in _MODEL_CAPABILITY_TAGS for tag in manifest.provides)
        if not has_model_tag and not manifest.providers:
            continue
        if manifest.activate_on_config_keys and not should_activate_plugin(
            manifest,
            layers,
            base_opts,
        ):
            continue

        item_explicit = dict(base_opts)
        if pid in explicit_map and isinstance(explicit_map[pid], Mapping):
            item_explicit.update(explicit_map[pid])
        ctx = PluginContext(
            plugin=manifest,
            layers=layers,
            explicit_config=item_explicit,
            trust_project_tools=trust_project_tools,
            allow_network_tools=True,
            sandboxed=False,
            docker=False,
            preset=preset,
            global_dir=resolved_global,
            workspace_dir=workspace_dir,
        )
        contrib = load_plugin_contribution(manifest, ctx)
        if contrib.auth_signers:
            register_plugin_auth_signers(contrib.auth_signers, plugin_id=pid)
        merged = _merge_contributions(merged, contrib)

    # Higher-precedence plugins appear later in discovery order, so reverse
    # provider/flow priority so overrides match first while profiles stay
    # merged lowest -> highest.
    return PluginContribution(
        tool_providers=merged.tool_providers,
        model_providers=list(reversed(merged.model_providers)),
        provider_profiles=merged.provider_profiles,
        auth_signers=merged.auth_signers,
        auth_flows=list(reversed(merged.auth_flows)),
        hooks=merged.hooks,
        skills=merged.skills,
        subagents=merged.subagents,
        commands=merged.commands,
        tools=merged.tools,
        mcp_servers=merged.mcp_servers,
        code_mode_helpers=merged.code_mode_helpers,
        request_code_mode=merged.request_code_mode,
    )


def collect_code_mode_helpers(providers: Sequence[ToolProvider]) -> list[CodeModeHelper]:
    """Collects unique :class:`CodeModeHelper` objects from active ``CodeModeHelperProvider``s."""
    by_name: dict[str, CodeModeHelper] = {}
    for prov in providers:
        if isinstance(prov, CodeModeHelperProvider):
            for helper in prov.get_code_mode_helpers():
                if isinstance(helper, CodeModeHelper):
                    by_name[helper.name] = helper
    return list(by_name.values())


# ---------------------------------------------------------------------------
# CLI Contribution Registration
# ---------------------------------------------------------------------------


def collect_plugin_cli_options(
    plugins: Mapping[str, DiscoveredPlugin],
    *,
    layers: ConfigLayers | None = None,
    global_state: Mapping[str, Any] | None = None,
    project_state: Mapping[str, Any] | None = None,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> list[tuple[str, PluginCliOption]]:
    """Collects CLI options declared by enabled, trusted plugins."""
    options: list[tuple[str, PluginCliOption]] = []
    for pid, discovered in plugins.items():
        manifest = discovered.manifest
        if not manifest.cli:
            continue
        if layers is not None and not resolve_plugin_enabled(
            manifest,
            layers,
            global_state=global_state,
            project_state=project_state,
        ):
            continue
        if not is_plugin_trusted(
            manifest,
            trust_project_tools=trust_project_tools,
            enable_entrypoint_plugins=enable_entrypoint_plugins,
        ):
            continue
        for opt in manifest.cli:
            options.append((pid, opt))
    return options


def register_plugin_cli_options(
    parser: argparse.ArgumentParser,
    groups: Mapping[str, argparse.ArgumentParser | argparse._ArgumentGroup],
    plugins: Mapping[str, DiscoveredPlugin],
    *,
    layers: ConfigLayers | None = None,
    global_state: Mapping[str, Any] | None = None,
    project_state: Mapping[str, Any] | None = None,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> list[PluginCliOption]:
    """Registers plugin-contributed CLI flags onto ``parser`` without shadowing built-in flags."""
    existing_flags = set(parser._option_string_actions.keys())
    registered: list[PluginCliOption] = []
    for pid, opt in collect_plugin_cli_options(
        plugins,
        layers=layers,
        global_state=global_state,
        project_state=project_state,
        trust_project_tools=trust_project_tools,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    ):
        if any(flag in existing_flags for flag in opt.flags):
            print(
                f"⚠️ Warning: Plugin '{pid}' CLI flag {opt.flags} conflicts with an existing flag; skipping.",
                file=sys.stderr,
            )
            continue
        target_group = groups.get(opt.group) or parser
        kwargs: dict[str, Any] = {
            "dest": opt.dest,
            "default": opt.default,
            "help": opt.help,
        }
        if opt.action is not None:
            kwargs["action"] = opt.action
        else:
            if opt.choices is not None:
                kwargs["choices"] = list(opt.choices)
            if opt.value_type is not None:
                kwargs["type"] = _CLI_TYPE_CASTERS[opt.value_type]
        target_group.add_argument(*opt.flags, **kwargs)
        existing_flags.update(opt.flags)
        registered.append(opt)
    return registered


# ---------------------------------------------------------------------------
# CLI & Interactive Plugin Management (install / list / enable / disable / update / remove)
# ---------------------------------------------------------------------------


def _is_git_source(source: str) -> bool:
    lowered = source.strip().lower()
    base = lowered.split("#", 1)[0]
    return lowered.startswith(
        ("https://", "http://", "ssh://", "git://", "git+", "file://", "git@")
    ) or base.endswith(".git")


def _normalize_git_url(source: str) -> str:
    cleaned = source.strip()
    if cleaned.startswith("git+"):
        cleaned = cleaned[4:]
    return cleaned


def _validate_git_subpath(raw_subpath: str) -> str:
    cleaned = raw_subpath.strip().strip("/")
    if not cleaned:
        raise ValueError("Git plugin subdirectory cannot be empty.")
    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid plugin subdirectory path: '{raw_subpath}'")
    return "/".join(parts)


def _parse_git_plugin_source(
    source: str, ref: str | None = None
) -> tuple[str, str | None, str | None, str]:
    """Parses git URL, optional ref, optional subdirectory, and canonical recorded URL."""
    recorded_url = _normalize_git_url(source)
    repo_url = recorded_url
    subdir: str | None = None
    effective_ref = ref

    if "#" in repo_url:
        base, frag = repo_url.split("#", 1)
        frag_qs = urllib.parse.parse_qs(frag, keep_blank_values=True)
        if "subdirectory" in frag_qs:
            raw_sub = (frag_qs["subdirectory"] or [""])[0]
            subdir = _validate_git_subpath(raw_sub)
            repo_url = base

    parsed = urllib.parse.urlsplit(repo_url)
    if (
        subdir is None
        and parsed.scheme in ("http", "https")
        and parsed.netloc.lower() == "github.com"
    ):
        parts = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
        if len(parts) >= 5 and parts[2] == "tree":
            repo_url = f"https://github.com/{parts[0]}/{parts[1]}.git"
            effective_ref = effective_ref or parts[3]
            subdir = _validate_git_subpath("/".join(parts[4:]))

    return repo_url, effective_ref, subdir, recorded_url


def _git_head_sha(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def _target_scope_root(
    *,
    global_dir: Path,
    workspace: Path | None,
    project: bool,
) -> tuple[Path, str]:
    if project:
        if workspace is None:
            raise ValueError("Project scope requested, but no workspace directory was provided.")
        return Path(workspace).resolve() / ".microharness", "project"
    return Path(global_dir).resolve(), "global"


def _copy_plugin_dir(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        src,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv"),
    )


def install_plugin(
    source: str,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    name: str | None = None,
    ref: str | None = None,
    force: bool = False,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> PluginInstallResult:
    """Installs a plugin bundle from a local directory or git URL (including subdirectories)."""
    cleaned_source = source.strip()
    if not cleaned_source:
        raise ValueError("Plugin source cannot be empty.")

    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    plugins_root = base_dir / "plugins"
    plugins_root.mkdir(parents=True, exist_ok=True)

    staging_parent = Path(tempfile.mkdtemp(prefix="mh_plugin_install_"))
    try:
        staging_dir = staging_parent / "repo"
        if _is_git_source(cleaned_source):
            git_url, effective_ref, subdir, recorded_url = _parse_git_plugin_source(
                cleaned_source, ref
            )
            clone_target = staging_parent / "clone" if subdir else staging_dir
            cmd = ["git", "clone", "--depth", "1"]
            if effective_ref:
                cmd.extend(["--branch", effective_ref])
            cmd.extend([git_url, str(clone_target)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"Failed to clone plugin '{git_url}': {err}")
            commit_sha = _git_head_sha(clone_target)
            if subdir:
                sub_src = (clone_target / subdir).resolve()
                if not sub_src.is_relative_to(clone_target.resolve()) or not sub_src.is_dir():
                    raise FileNotFoundError(
                        f"Plugin subdirectory '{subdir}' not found in repository '{git_url}'."
                    )
                _copy_plugin_dir(sub_src, staging_dir)
            source_meta: dict[str, Any] = {
                "type": "git",
                "url": recorded_url,
                "ref": effective_ref or "",
                "commit": commit_sha,
            }
            if subdir:
                source_meta["subpath"] = subdir
        else:
            local_src = Path(cleaned_source).expanduser()
            if not local_src.is_absolute() and resolved_ws is not None:
                ws_cand = (resolved_ws / local_src).resolve()
                if ws_cand.exists():
                    local_src = ws_cand
            local_src = local_src.resolve()
            if not local_src.is_dir():
                raise FileNotFoundError(f"Plugin source directory not found: '{source}'")
            _copy_plugin_dir(local_src, staging_dir)
            source_meta = {
                "type": "local",
                "path": str(local_src),
            }

        manifest = load_plugin_manifest(staging_dir, scope=scope, plugin_id=name)
        dest_dir = plugins_root / manifest.id
        if dest_dir.exists() and not force:
            raise FileExistsError(
                f"Plugin '{manifest.id}' is already installed at '{dest_dir}'. "
                "Use --force to reinstall or `plugin update`."
            )

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(staging_dir), str(dest_dir))

        source_meta["installed_at"] = datetime.now(timezone.utc).isoformat()
        state = load_plugin_state(base_dir)
        entry = dict(state["plugins"].get(manifest.id) or {})
        entry["enabled"] = True
        entry["source"] = source_meta
        state["plugins"][manifest.id] = entry
        save_plugin_state(base_dir, state)

        return PluginInstallResult(
            id=manifest.id,
            path=dest_dir,
            scope=scope,
            source=source_meta,
            updated=False,
        )
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)


def list_plugin_statuses(
    workspace: Path | str | None = None,
    global_dir: Path | str | None = None,
    *,
    layers: ConfigLayers | None = None,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> list[PluginStatus]:
    """Returns resolved status entries for all discovered plugins."""
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    active_layers = layers or ConfigLayers.load(resolved_global, resolved_ws)
    global_state = load_plugin_state(resolved_global)
    project_state = load_plugin_state(resolved_ws / ".microharness" if resolved_ws else None)

    discovered = discover_plugins(
        workspace=resolved_ws,
        global_dir=resolved_global,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    )
    statuses: list[PluginStatus] = []
    for pid in sorted(discovered):
        manifest = discovered[pid].manifest
        enabled = resolve_plugin_enabled(
            manifest,
            active_layers,
            global_state=global_state,
            project_state=project_state,
        )
        trusted = is_plugin_trusted(
            manifest,
            trust_project_tools=trust_project_tools,
            enable_entrypoint_plugins=enable_entrypoint_plugins,
        )
        state_src: dict[str, Any] = {}
        state_entry = (
            project_state["plugins"].get(pid)
            if manifest.scope == "project"
            else global_state["plugins"].get(pid)
        )
        if isinstance(state_entry, Mapping) and isinstance(state_entry.get("source"), Mapping):
            state_src = dict(state_entry["source"])
        statuses.append(
            PluginStatus(
                id=manifest.id,
                name=manifest.name,
                version=manifest.version,
                description=manifest.description,
                scope=manifest.scope,
                path=manifest.path,
                enabled=enabled,
                trusted=trusted or not manifest.has_executable_surface,
                source=state_src,
            )
        )
    return statuses


def format_plugin_listing(statuses: Sequence[PluginStatus]) -> str:
    """Formats discovered plugins for ``microharness plugin list`` and ``/plugin``."""
    if not statuses:
        return (
            "No plugins found. Install one with `microharness plugin install <git-url|path>` "
            "or place a bundle under ~/.microharness/plugins/<name>/plugin.json."
        )
    lines = ["Plugins:"]
    for idx, st in enumerate(statuses, start=1):
        state_label = "enabled" if st.enabled else "disabled"
        if st.enabled and not st.trusted:
            state_label = "untrusted (pass --trust-project-tools)"
        lines.append(
            f"  {idx}. {st.id} ({st.version}) [{st.scope}] [{state_label}] - {st.description}"
        )
    return "\n".join(lines)


def set_plugin_enabled(
    name: str,
    enabled: bool,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> PluginStatus:
    """Enables or disables a discovered plugin in global or project ``plugins.json``."""
    pid = validate_plugin_id(name)
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    discovered = discover_plugins(
        workspace=resolved_ws,
        global_dir=resolved_global,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    )
    if pid not in discovered:
        available = ", ".join(sorted(discovered)) or "none"
        raise ValueError(f"Unknown plugin '{name}'. Available plugins: {available}.")

    base_dir, _ = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    state = load_plugin_state(base_dir)
    entry = dict(state["plugins"].get(pid) or {})
    entry["enabled"] = bool(enabled)
    state["plugins"][pid] = entry
    save_plugin_state(base_dir, state)

    manifest = discovered[pid].manifest
    return PluginStatus(
        id=manifest.id,
        name=manifest.name,
        version=manifest.version,
        description=manifest.description,
        scope=manifest.scope,
        path=manifest.path,
        enabled=bool(enabled),
        trusted=(
            is_plugin_trusted(
                manifest,
                trust_project_tools=trust_project_tools,
                enable_entrypoint_plugins=enable_entrypoint_plugins,
            )
            or not manifest.has_executable_surface
        ),
    )


def update_plugins(
    name: str | None = None,
    *,
    all_plugins: bool = False,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> list[PluginInstallResult]:
    """Updates one or all installed plugins from their recorded git or local source."""
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    state = load_plugin_state(base_dir)
    plugins_root = base_dir / "plugins"

    if all_plugins:
        targets = (
            sorted(
                p.name
                for p in plugins_root.iterdir()
                if p.is_dir() and (p / PLUGIN_MANIFEST_FILENAME).is_file()
            )
            if plugins_root.is_dir()
            else []
        )
    elif name:
        targets = [validate_plugin_id(name)]
    else:
        raise ValueError("Specify a plugin name or pass --all to update installed plugins.")

    if not targets:
        raise ValueError(f"No installed {scope} plugins found to update.")

    results: list[PluginInstallResult] = []
    for pid in targets:
        plugin_dir = plugins_root / pid
        if not plugin_dir.is_dir():
            raise FileNotFoundError(
                f"Installed {scope} plugin '{pid}' not found at '{plugin_dir}'."
            )

        entry = dict(state["plugins"].get(pid) or {})
        source_meta = (
            dict(entry.get("source") or {}) if isinstance(entry.get("source"), Mapping) else {}
        )
        src_type = str(source_meta.get("type") or "")

        if (plugin_dir / ".git").exists() or src_type == "git":
            if (plugin_dir / ".git").exists():
                proc = subprocess.run(
                    ["git", "-C", str(plugin_dir), "pull", "--ff-only"],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode != 0:
                    err = (
                        proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                    )
                    raise RuntimeError(f"Failed to update git plugin '{pid}': {err}")
                source_meta["commit"] = _git_head_sha(plugin_dir)
            elif source_meta.get("url"):
                res = install_plugin(
                    str(source_meta["url"]),
                    global_dir=resolved_global,
                    workspace=resolved_ws,
                    project=project,
                    name=pid,
                    ref=str(source_meta.get("ref") or "") or None,
                    force=True,
                    timeout=timeout,
                )
                results.append(
                    PluginInstallResult(
                        id=res.id,
                        path=res.path,
                        scope=res.scope,
                        source=res.source,
                        updated=True,
                    )
                )
                continue
            else:
                raise ValueError(f"Plugin '{pid}' has no git repository or recorded remote URL.")
        elif src_type == "local" and source_meta.get("path"):
            local_src = Path(str(source_meta["path"])).resolve()
            if not local_src.is_dir():
                raise FileNotFoundError(
                    f"Original local source for plugin '{pid}' no longer exists: '{local_src}'."
                )
            load_plugin_manifest(local_src, scope=scope, plugin_id=pid)
            _copy_plugin_dir(local_src, plugin_dir)
        else:
            if all_plugins:
                print(
                    f"⚠️ Warning: Skipping unmanaged plugin '{pid}' (no recorded install source).",
                    file=sys.stderr,
                )
                continue
            raise ValueError(
                f"Plugin '{pid}' has no recorded install source and cannot be updated automatically."
            )

        load_plugin_manifest(plugin_dir, scope=scope, plugin_id=pid)
        source_meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        entry["source"] = source_meta
        state["plugins"][pid] = entry
        save_plugin_state(base_dir, state)
        results.append(
            PluginInstallResult(
                id=pid,
                path=plugin_dir,
                scope=scope,
                source=source_meta,
                updated=True,
            )
        )
    return results


def remove_plugin(
    name: str,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
) -> Path:
    """Removes an installed plugin directory and cleans up its entry in ``plugins.json``."""
    pid = validate_plugin_id(name)
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    target = (base_dir / "plugins" / pid).resolve()
    plugins_root = (base_dir / "plugins").resolve()
    if not target.is_relative_to(plugins_root) or target == plugins_root:
        raise ValueError(f"Invalid plugin path for '{name}'.")

    if not target.exists():
        if not project and (get_bundled_plugins_dir() / pid).is_dir():
            raise ValueError(
                f"Plugin '{pid}' is a bundled first-party plugin and cannot be removed. "
                f"Disable it instead with `microharness plugin disable {pid}`."
            )
        raise FileNotFoundError(f"Installed {scope} plugin '{pid}' not found at '{target}'.")

    shutil.rmtree(target)
    state = load_plugin_state(base_dir)
    if pid in state["plugins"]:
        state["plugins"].pop(pid, None)
        save_plugin_state(base_dir, state)
    return target
