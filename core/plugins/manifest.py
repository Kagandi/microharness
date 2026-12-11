"""Plugin manifest schema, discovery, state persistence, and trust validation."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.code_mode import CodeModeHelper
from core.commands import Command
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
from core.hooks import HookProtocol, parse_hook_specs
from core.protocols import AuthFlowProvider, ModelProvider, ToolProvider
from core.sandbox import SandboxPolicy
from core.skills import Skill
from core.subagents import Subagent
from core.tools import Tool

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
    return Path(__file__).resolve().parent.parent.parent / "plugins"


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
