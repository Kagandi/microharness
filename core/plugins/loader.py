"""Plugin component/provider loading, auth-signer registration, and CLI option wiring."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.auth import register_scheme
from core.code_mode import CodeModeHelper
from core.commands import Command, _load_command
from core.config import ConfigLayers, get_default_global_dir
from core.environment import Environment
from core.hooks import HookProtocol
from core.plugins.manifest import (
    _CLI_TYPE_CASTERS,
    DiscoveredPlugin,
    PluginCliOption,
    PluginContext,
    PluginContribution,
    PluginManifest,
    _resolve_env_dict,
    discover_plugins,
    is_plugin_trusted,
    load_plugin_state,
    resolve_plugin_enabled,
    should_activate_plugin,
)
from core.plugins.runtime import (
    StdioPluginToolProvider,
    _import_object_from_spec,
    _invoke_provider_factory,
    build_runtime_command,
)
from core.protocols import CodeModeHelperProvider, ToolProvider
from core.skills import Skill, _load_skill
from core.subagents import Subagent, _load_subagent
from core.tools import Tool, load_tool_plugin

if TYPE_CHECKING:
    from core.presets import AgentPreset

_MODEL_CAPABILITY_TAGS = frozenset({"model", "models", "model_provider", "auth"})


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
