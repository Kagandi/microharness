"""Plugin discovery, tool provider lifecycle, code-mode wiring, and ToolRegistry assembly."""

from __future__ import annotations

import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from core.commands import Command
from core.environment import Environment, is_read_only_environment
from core.hooks import HookRegistry, build_hook_registry
from core.plugins import (
    DiscoveredPlugin,
    PluginContext,
    PluginContribution,
    collect_code_mode_helpers,
    discover_plugins,
    load_plugin_contribution,
    load_plugin_declarative_components,
    load_plugin_state,
    resolve_plugin_deferral,
    resolve_plugin_enabled,
    should_activate_plugin,
)
from core.presets import discover_preset_tools
from core.prompts import (
    discover_context_commands,
    discover_context_skills,
    discover_context_subagents,
)
from core.protocols import SubagentWorkspaceProvider, ToolProvider
from core.skills import Skill, render_skills_index
from core.subagents import Subagent, SubagentTool
from core.tools import (
    BashTool,
    EditFileTool,
    FinishTool,
    GitReadTool,
    GlobTool,
    GrepTool,
    ReadFileTool,
    Tool,
    ToolCallTool,
    ToolRegistry,
    ToolSearchTool,
    WriteFileTool,
    discover_tool_plugins,
    is_network_tool,
)

if TYPE_CHECKING:
    from core.harness.orchestrator import Harness


class ToolBootstrapper:
    """Discovers plugins/declarative capabilities, manages tool providers, and builds registries."""

    def __init__(self, harness: Harness) -> None:
        self._harness = harness

    def discover_enabled_plugins(self, workspace: Path | None) -> dict[str, DiscoveredPlugin]:
        h = self._harness
        if not h.enable_plugins:
            return {}
        inherit_global = h.preset.inherit_global if h.preset is not None else True
        inherit_project = h.preset.inherit_project if h.preset is not None else True
        global_state = load_plugin_state(h.global_dir) if inherit_global else {"plugins": {}}
        project_state = (
            load_plugin_state(workspace / ".microharness")
            if (inherit_project and workspace is not None)
            else {"plugins": {}}
        )
        discovered = discover_plugins(
            workspace=workspace,
            global_dir=h.global_dir,
            preset=h.preset,
            enable_entrypoint_plugins=h.enable_entrypoint_plugins,
            inherit_global=inherit_global,
            inherit_project=inherit_project,
        )
        return {
            pid: item
            for pid, item in discovered.items()
            if resolve_plugin_enabled(
                item.manifest,
                h.layers,
                global_state=global_state,
                project_state=project_state,
                explicit_disabled=h.disabled_plugins,
                explicit_plugins=h.plugin_configs,
            )
        }

    def plugin_context(
        self,
        plugin_disc: DiscoveredPlugin,
        *,
        workspace: Path | None,
        allow_network_tools: bool = True,
        sandboxed: bool = False,
        docker: bool = False,
        registry_getter: Callable[[], ToolRegistry | None] | None = None,
        plugin_mcp_servers: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> PluginContext:
        h = self._harness
        merged_explicit = dict(h.plugin_options)
        if plugin_disc.id in h.plugin_configs:
            merged_explicit.update(h.plugin_configs[plugin_disc.id])
        return PluginContext(
            plugin=plugin_disc.manifest,
            layers=h.layers,
            explicit_config=merged_explicit,
            trust_project_tools=h.trust_project_tools,
            allow_network_tools=allow_network_tools,
            sandboxed=sandboxed,
            docker=docker,
            preset=h.preset,
            global_dir=h.global_dir,
            workspace_dir=workspace,
            registry_getter=registry_getter,
            plugin_mcp_servers=dict(plugin_mcp_servers or {}),
        )

    def discover_plugin_declarative(
        self,
        workspace: Path | None,
        *,
        path_base: Path | None = None,
        env: Environment | None = None,
        deferred_tool_names: set[str] | None = None,
    ) -> PluginContribution:
        """Loads directory-based plugin components (skills, subagents, commands, tools)."""
        h = self._harness
        skills: dict[str, Skill] = {}
        subagents: dict[str, Subagent] = {}
        commands: dict[str, Command] = {}
        tools: list[Tool] = []
        target_ws = path_base or workspace
        for item in self.discover_enabled_plugins(workspace).values():
            manifest = item.manifest
            if not should_activate_plugin(manifest, h.layers, h.plugin_options):
                continue
            if not (
                manifest.skills_dir
                or manifest.subagents_dir
                or manifest.commands_dir
                or (env is not None and manifest.tools_dir)
            ):
                continue
            part = load_plugin_declarative_components(
                manifest,
                workspace_dir=target_ws,
                trust_project_tools=h.trust_project_tools,
                enable_entrypoint_plugins=h.enable_entrypoint_plugins,
                env=env,
                warn_untrusted=True,
            )
            skills.update(part.skills)
            subagents.update(part.subagents)
            commands.update(part.commands)
            if part.tools:
                defer_all, defer_names = resolve_plugin_deferral(
                    manifest,
                    h.layers,
                    explicit_plugins=h.plugin_configs,
                )
                for tool in part.tools:
                    if deferred_tool_names is not None and (defer_all or tool.name in defer_names):
                        deferred_tool_names.add(tool.name)
                tools.extend(part.tools)
        return PluginContribution(
            skills=skills,
            subagents=subagents,
            commands=commands,
            tools=tools,
        )

    def discover_skills(
        self,
        workspace: Path | None,
        *,
        path_base: Path | None = None,
    ) -> dict[str, Skill]:
        h = self._harness
        plugin_skills = self.discover_plugin_declarative(workspace, path_base=path_base).skills
        return discover_context_skills(
            workspace,
            h.global_dir,
            preset=h.preset,
            plugin_skills=plugin_skills,
            path_base=path_base,
        )

    def discover_subagents(self, config_ws: Path | None) -> dict[str, Subagent]:
        h = self._harness
        plugin_subagents = self.discover_plugin_declarative(config_ws).subagents
        return discover_context_subagents(
            config_ws,
            h.global_dir,
            preset=h.preset,
            plugin_subagents=plugin_subagents,
        )

    def discover_commands(self, config_ws: Path | None) -> dict[str, Command]:
        h = self._harness
        plugin_commands = self.discover_plugin_declarative(config_ws).commands
        return discover_context_commands(
            config_ws,
            h.global_dir,
            preset=h.preset,
            plugin_commands=plugin_commands,
        )

    def discover_tool_plugins(
        self,
        config_ws: Path | None,
        env: Environment,
        *,
        deferred_tool_names: set[str] | None = None,
    ) -> list[Tool]:
        h = self._harness
        by_name: dict[str, Tool] = {}

        def _add_tools(tools: Iterable[Tool]) -> None:
            for tool in tools:
                by_name[tool.name] = tool

        _add_tools(
            self.discover_plugin_declarative(
                config_ws,
                env=env,
                deferred_tool_names=deferred_tool_names,
            ).tools
        )
        if h.preset is None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=config_ws,
                    global_dir=h.global_dir,
                    env=env,
                    trust_project_tools=h.trust_project_tools,
                )
            )
            return list(by_name.values())
        if h.preset.inherit_global and h.global_dir is not None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=None,
                    global_dir=h.global_dir,
                    env=env,
                    trust_project_tools=h.trust_project_tools,
                )
            )
        _add_tools(
            discover_preset_tools(
                h.preset,
                env=env,
                trust_project_tools=h.trust_project_tools,
            )
        )
        if h.preset.inherit_project and config_ws is not None:
            _add_tools(
                discover_tool_plugins(
                    workspace_dir=config_ws,
                    global_dir=None,
                    env=env,
                    trust_project_tools=h.trust_project_tools,
                )
            )
        return list(by_name.values())

    def register_plugin_contribution(
        self,
        item: DiscoveredPlugin,
        contrib: PluginContribution,
        *,
        providers: list[ToolProvider],
        existing_names: set[str],
        plugin_mcp_servers: dict[str, dict[str, Any]],
        extra_helpers: list[Any],
    ) -> bool:
        """Merges a plugin contribution into active providers/registries; returns code_mode request."""
        h = self._harness
        extra_helpers.extend(contrib.code_mode_helpers)
        for srv_name, srv_spec in contrib.mcp_servers.items():
            plugin_mcp_servers[srv_name] = dict(srv_spec)

        if (
            contrib.model_providers
            or contrib.provider_profiles
            or contrib.auth_signers
            or contrib.auth_flows
        ):
            h._models.merge_model_plugin_contrib(contrib)
            if contrib.provider_profiles:
                h.provider_registry = h._models.reload_provider_registry()

        defer_spec = resolve_plugin_deferral(
            item.manifest,
            h.layers,
            explicit_plugins=h.plugin_configs,
        )
        for prov in contrib.tool_providers:
            pname = getattr(prov, "name", "")
            if pname and pname in existing_names:
                continue
            if pname:
                existing_names.add(pname)
            h._provider_deferrals[id(prov)] = defer_spec
            providers.append(prov)
        if contrib.hooks and hasattr(h, "hooks") and isinstance(h.hooks, HookRegistry):
            for hook in contrib.hooks:
                if isinstance(hook, Mapping):
                    spec = {**hook, "_scope": item.scope}
                    for built in build_hook_registry(
                        include_defaults=False,
                        hook_specs=[spec],
                        trust_project_hooks=h.trust_project_tools,
                    ).list_hooks():
                        if not h.hooks.is_disabled(built.name):
                            h.hooks.register(built)
                elif not h.hooks.is_disabled(hook.name):
                    h.hooks.register(hook)

        return contrib.request_code_mode

    def collect_plugin_tool_providers(
        self,
        *,
        config_ws: Path | None,
        providers: list[ToolProvider],
        existing_names: set[str],
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool,
        registry_getter: Callable[[], ToolRegistry | None] | None,
    ) -> tuple[bool, list[Any]]:
        """Runs two-pass plugin provider loading (unconditional first, config-key lazy second)."""
        h = self._harness
        enabled_plugins = self.discover_enabled_plugins(config_ws)
        plugin_mcp_servers: dict[str, dict[str, Any]] = {}
        extra_helpers: list[Any] = []
        wants_code_mode = bool(h.enable_code_mode)
        deferred_plugins: list[DiscoveredPlugin] = []

        # Pass 1: unconditional plugins (may contribute mcp_servers or providers)
        for item in enabled_plugins.values():
            manifest = item.manifest
            if manifest.activate_on_config_keys:
                deferred_plugins.append(item)
                continue
            if not (
                manifest.provider
                or manifest.entrypoint_object
                or manifest.runtime
                or manifest.mcp_servers
                or manifest.providers
            ):
                continue
            ctx = self.plugin_context(
                item,
                workspace=config_ws,
                allow_network_tools=allow_network_tools,
                sandboxed=sandboxed,
                docker=docker,
                registry_getter=registry_getter,
            )
            if self.register_plugin_contribution(
                item,
                load_plugin_contribution(manifest, ctx),
                providers=providers,
                existing_names=existing_names,
                plugin_mcp_servers=plugin_mcp_servers,
                extra_helpers=extra_helpers,
            ):
                wants_code_mode = True

        # Pass 2: lazily activated plugins (e.g. plugins/mcp)
        extra_keys = ("mcp_servers",) if plugin_mcp_servers else ()
        for item in deferred_plugins:
            if not should_activate_plugin(
                item.manifest,
                h.layers,
                h.plugin_options,
                extra_keys_present=extra_keys,
            ):
                continue
            ctx = self.plugin_context(
                item,
                workspace=config_ws,
                allow_network_tools=allow_network_tools,
                sandboxed=sandboxed,
                docker=docker,
                registry_getter=registry_getter,
                plugin_mcp_servers=plugin_mcp_servers,
            )
            if self.register_plugin_contribution(
                item,
                load_plugin_contribution(item.manifest, ctx),
                providers=providers,
                existing_names=existing_names,
                plugin_mcp_servers=plugin_mcp_servers,
                extra_helpers=extra_helpers,
            ):
                wants_code_mode = True

        return wants_code_mode, extra_helpers

    def resolve_code_mode_settings(self) -> tuple[Any, Any]:
        """Resolves trusted ``code_mode_bridge`` and ``code_mode_sandbox`` settings."""
        h = self._harness
        trusted_layers: list[Mapping[str, Any]] = [h.layers.global_config]
        if h.layers.preset_scope == "global" or h.trust_project_tools:
            trusted_layers.append(h.layers.preset_config)
        if h.trust_project_tools:
            trusted_layers.append(h.layers.project_config)

        raw_bridge: Any = None
        raw_sandbox: Any = None
        for layer in trusted_layers:
            if not isinstance(layer, Mapping):
                continue
            if layer.get("code_mode_bridge") is not None:
                raw_bridge = layer["code_mode_bridge"]
            layer_sb = layer.get("code_mode_sandbox")
            if layer_sb is None:
                continue
            if isinstance(raw_sandbox, dict) and isinstance(layer_sb, Mapping):
                raw_sandbox = {**raw_sandbox, **layer_sb}
            elif isinstance(layer_sb, Mapping):
                raw_sandbox = dict(layer_sb)
            else:
                raw_sandbox = layer_sb
        return raw_bridge, raw_sandbox

    def build_code_mode_provider(
        self,
        *,
        providers: list[ToolProvider],
        extra_helpers: list[Any],
        sandboxed: bool,
        docker: bool,
        allow_network_tools: bool,
        registry_getter: Callable[[], ToolRegistry | None],
    ) -> ToolProvider:
        """Constructs ``CodeModeToolProvider`` wired with merged plugin helpers and sandbox policy."""
        from core.code_mode import CodeModeHelper, CodeModeToolProvider

        def _merged_helpers() -> list[CodeModeHelper]:
            by_name: dict[str, CodeModeHelper] = {}
            for helper in extra_helpers:
                if isinstance(helper, CodeModeHelper):
                    by_name[helper.name] = helper
            for helper in collect_code_mode_helpers(providers):
                by_name[helper.name] = helper
            return list(by_name.values())

        raw_bridge, raw_sandbox = self.resolve_code_mode_settings()
        cm_kwargs: dict[str, Any] = {
            "helpers": _merged_helpers,
            "sandboxed": sandboxed,
            "docker": docker,
            "allow_network_tools": allow_network_tools,
        }
        if raw_bridge is not None:
            cm_kwargs["bridge"] = str(raw_bridge)
        if raw_sandbox is not None:
            cm_kwargs["sandbox_policy"] = raw_sandbox
        return CodeModeToolProvider(registry_getter, **cm_kwargs)

    def build_tool_providers(
        self,
        *,
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool = False,
        registry_getter: Callable[[], ToolRegistry | None] | None = None,
    ) -> list[ToolProvider]:
        h = self._harness
        providers: list[ToolProvider] = list(h.explicit_tool_providers)
        existing_names = {getattr(p, "name", "") for p in providers if getattr(p, "name", "")}

        preset_allows_code_mode = (
            h.preset is None or h.preset.tools is None or "code_mode" in h.preset.tools
        )
        can_enable_code_mode = preset_allows_code_mode and registry_getter is not None

        config_ws = (
            h._config_workspace(h.explicit_workspace_dir) if h.explicit_workspace_dir else None
        )
        h._pending_code_mode_helpers = []
        wants_code_mode, extra_helpers = self.collect_plugin_tool_providers(
            config_ws=config_ws,
            providers=providers,
            existing_names=existing_names,
            allow_network_tools=allow_network_tools,
            sandboxed=sandboxed,
            docker=docker,
            registry_getter=registry_getter,
        )

        if wants_code_mode and can_enable_code_mode and "code_mode" not in existing_names:
            assert registry_getter is not None
            providers.append(
                self.build_code_mode_provider(
                    providers=providers,
                    extra_helpers=extra_helpers,
                    sandboxed=sandboxed,
                    docker=docker,
                    allow_network_tools=allow_network_tools,
                    registry_getter=registry_getter,
                )
            )
        else:
            h._pending_code_mode_helpers = list(extra_helpers)
        return providers

    def maybe_start_post_startup_code_mode(
        self,
        *,
        env: Environment,
        started_providers: list[ToolProvider],
        allow_network_tools: bool,
        sandboxed: bool,
        docker: bool,
        registry_getter: Callable[[], ToolRegistry | None] | None,
    ) -> None:
        """Starts ``CodeModeToolProvider`` after provider startup when dynamic modes (e.g. MCP ``auto``) require it."""
        h = self._harness
        if registry_getter is None or is_read_only_environment(env):
            return
        preset_allows_code_mode = (
            h.preset is None or h.preset.tools is None or "code_mode" in h.preset.tools
        )
        if not preset_allows_code_mode:
            return
        if any(getattr(p, "name", "") == "code_mode" for p in started_providers):
            return
        wants_dynamic = any(
            callable(fn := getattr(p, "wants_code_mode", None)) and bool(fn())
            for p in started_providers
        )
        if not wants_dynamic:
            return
        cm_provider = self.build_code_mode_provider(
            providers=started_providers,
            extra_helpers=h._pending_code_mode_helpers,
            sandboxed=sandboxed,
            docker=docker,
            allow_network_tools=allow_network_tools,
            registry_getter=registry_getter,
        )
        cm_provider.startup(env)
        started_providers.append(cm_provider)

    def teardown_tool_providers(self) -> None:
        h = self._harness
        providers = list(h._active_tool_providers)
        h._active_tool_providers = []
        for provider in reversed(providers):
            try:
                provider.teardown()
            except Exception:
                pass

    def get_mcp_info(self) -> dict[str, Any]:
        """Returns active/configured MCP server statuses without hard-importing ``plugins/mcp``."""
        h = self._harness
        plugin_opts = getattr(h, "plugin_options", {}) or {}
        layers = getattr(h, "layers", None)
        merged = getattr(layers, "merged", {}) if layers is not None else {}
        plugins_block = merged.get("plugins") if isinstance(merged, Mapping) else None
        mcp_plugin_cfg = (
            plugins_block.get("mcp")
            if isinstance(plugins_block, Mapping) and isinstance(plugins_block.get("mcp"), Mapping)
            else {}
        )
        plugin_configs = getattr(h, "plugin_configs", {}) or {}
        explicit_mcp_cfg = (
            plugin_configs.get("mcp")
            if isinstance(plugin_configs, Mapping)
            and isinstance(plugin_configs.get("mcp"), Mapping)
            else {}
        )
        disabled_plugins = getattr(h, "disabled_plugins", ()) or ()
        plugins_enabled = getattr(h, "enable_plugins", True) is not False

        def _pick_opt(key: str, default: Any) -> Any:
            for source in (explicit_mcp_cfg, plugin_opts, mcp_plugin_cfg, merged):
                if isinstance(source, Mapping) and key in source and source[key] is not None:
                    return source[key]
            return default

        raw_enable = _pick_opt("enable_mcp", True)
        mcp_enabled = (
            plugins_enabled
            and "mcp" not in disabled_plugins
            and raw_enable is not False
            and str(raw_enable).strip().lower() not in ("false", "0", "no", "off")
        )
        mcp_mode = str(_pick_opt("mcp_mode", "progressive") or "progressive").strip().lower()

        servers: list[dict[str, Any]] = []
        seen: set[str] = set()
        for provider in getattr(h, "_active_tool_providers", ()):
            getter = getattr(provider, "get_server_statuses", None)
            if not callable(getter):
                continue
            raw_statuses = getter()
            if not isinstance(raw_statuses, Sequence):
                continue
            prov_mode = getattr(provider, "mode", None)
            if isinstance(prov_mode, str) and prov_mode.strip():
                mcp_mode = prov_mode.strip().lower()
            for item in raw_statuses:
                if isinstance(item, Mapping) and item.get("name"):
                    entry = dict(item)
                    name = str(entry["name"])
                    seen.add(name)
                    servers.append(entry)

        # Fallback: include configured servers from config layers / plugin_options
        # even when MCP is disabled or no provider has started yet.
        configured_by_name: dict[str, tuple[dict[str, Any], str]] = {}
        layer_sources: list[tuple[Any, str]] = []
        if layers is not None:
            if getattr(layers, "inherit_global", True):
                layer_sources.append((getattr(layers, "global_config", {}), "global"))
            layer_sources.append(
                (getattr(layers, "preset_config", {}), getattr(layers, "preset_scope", "preset"))
            )
            layer_sources.append((getattr(layers, "project_config", {}), "project"))
        layer_sources.append((plugin_opts, "global"))
        layer_sources.append((explicit_mcp_cfg, "global"))

        for source, scope in layer_sources:
            if not isinstance(source, Mapping):
                continue
            candidates: list[Mapping[str, Any]] = [source]
            plugins_sub = source.get("plugins")
            if isinstance(plugins_sub, Mapping) and isinstance(plugins_sub.get("mcp"), Mapping):
                candidates.append(plugins_sub["mcp"])
            for candidate in candidates:
                for cfg_key in ("mcpServers", "mcp_servers"):
                    raw_cfg_servers = candidate.get(cfg_key)
                    if not isinstance(raw_cfg_servers, Mapping):
                        continue
                    for name, spec in raw_cfg_servers.items():
                        if not isinstance(spec, Mapping):
                            continue
                        key = str(name)
                        merged_spec = (
                            dict(configured_by_name[key][0]) if key in configured_by_name else {}
                        )
                        merged_spec.update(spec)
                        entry_scope = str(spec.get("scope") or spec.get("_scope") or scope)
                        configured_by_name[key] = (merged_spec, entry_scope)

        fallback_status = "disabled" if not mcp_enabled else "not started"
        fallback_detail = "MCP disabled (--no-mcp or enable_mcp=false)" if not mcp_enabled else ""
        for name, (spec, entry_scope) in configured_by_name.items():
            if name in seen:
                continue
            server_enabled = spec.get("enabled", True)
            server_disabled_flag = spec.get("disabled", False)
            enabled_is_false = server_enabled is False or str(server_enabled).strip().lower() in (
                "false",
                "0",
                "no",
                "off",
            )
            disabled_is_true = server_disabled_flag is True or (
                isinstance(server_disabled_flag, str)
                and server_disabled_flag.strip().lower() in ("true", "1", "yes", "on")
            )
            server_disabled = enabled_is_false or disabled_is_true
            transport = "http" if spec.get("url") else "stdio"
            raw_transport = spec.get("transport") or spec.get("type")
            if isinstance(raw_transport, str) and raw_transport.strip():
                transport = raw_transport.strip().lower()
            configured_mode = str(spec.get("mode") or mcp_mode).strip().lower()
            entry_status = "disabled" if server_disabled else fallback_status
            if disabled_is_true:
                entry_detail = "Disabled by server config (disabled=true)"
            elif enabled_is_false:
                entry_detail = "Disabled by server config (enabled=false)"
            else:
                entry_detail = fallback_detail
            servers.append(
                {
                    "name": name,
                    "status": entry_status,
                    "transport": transport,
                    "scope": entry_scope,
                    "mode": configured_mode,
                    "configured_mode": configured_mode,
                    "tool_count": 0,
                    "tools": [],
                    "description": str(spec.get("description") or "").strip(),
                    "detail": entry_detail,
                }
            )

        return {
            "enabled": mcp_enabled,
            "mode": mcp_mode,
            "servers": servers,
        }

    def make_subagent_tool_factory(
        self,
        env: Environment,
        registry: ToolRegistry,
        *,
        sandboxed: bool,
        agents_instructions: str,
        skills_index: str,
        tool_providers: Sequence[ToolProvider] = (),
    ) -> Callable[[dict[str, Subagent]], SubagentTool]:
        h = self._harness
        workspace_isolator: SubagentWorkspaceProvider | None = next(
            (p for p in tool_providers if isinstance(p, SubagentWorkspaceProvider)),
            None,
        )

        def _make_subagent_tool(subagents: dict[str, Subagent]) -> SubagentTool:
            return SubagentTool(
                env=env,
                parent_registry=registry,
                subagents=subagents,
                model_getter=lambda: h.model,
                model_builder=h.build_subagent_model,
                effort_getter=h.get_reasoning_effort,
                run_dir_getter=lambda: env.logs_dir.parent,
                max_context_tokens_getter=lambda: h.max_context_tokens,
                context_tokens_resolver=h.resolve_subagent_context_tokens,
                trigger_ratio=h.trigger_ratio,
                max_retries=h.max_step_retries,
                retry_delay=h.step_retry_delay,
                sandboxed=sandboxed,
                agents_instructions=agents_instructions,
                skills_index=skills_index,
                default_max_steps=h.subagent_max_steps,
                include_tool_docs=h.include_tool_docs,
                workspace_isolator=workspace_isolator,
            )

        return _make_subagent_tool

    def register_base_or_custom_tools(
        self,
        registry: ToolRegistry,
        env: Environment,
        config_ws: Path,
        *,
        effective_bash_timeout: float,
        effective_allow_network: bool,
        make_subagent_tool: Callable[[dict[str, Subagent]], SubagentTool],
    ) -> None:
        """Registers either default built-in tools or explicit ``custom_tools`` + ``extra_tools``."""
        h = self._harness
        if not h.disable_default_tools and not h.custom_tools:
            registry.register(BashTool(env, timeout=effective_bash_timeout))
            registry.register(ReadFileTool(env))
            preset_tools = (
                set(h.preset.tools)
                if h.preset is not None and h.preset.tools is not None
                else set()
            )
            if h.include_inspection_tools or "grep" in preset_tools:
                registry.register(GrepTool(env))
            if h.include_inspection_tools or "glob" in preset_tools:
                registry.register(GlobTool(env))
            if h.include_inspection_tools or "git_read" in preset_tools:
                registry.register(GitReadTool(env))
            registry.register(WriteFileTool(env))
            registry.register(EditFileTool(env))
            registry.register(make_subagent_tool(self.discover_subagents(config_ws)))
        elif h.custom_tools:
            for tool in h.custom_tools:
                if effective_allow_network or not is_network_tool(tool):
                    registry.register(tool)

        for tool in h.extra_tools:
            if effective_allow_network or not is_network_tool(tool):
                registry.register(tool)

    def register_discovered_tool_plugins(
        self,
        registry: ToolRegistry,
        env: Environment,
        config_ws: Path,
        *,
        effective_allow_network: bool,
    ) -> None:
        """Auto-discovers tool plugins across global, preset, and project scopes."""
        h = self._harness
        if not h.auto_discover_tools:
            return
        deferred_names: set[str] = set()
        discovered = self.discover_tool_plugins(config_ws, env, deferred_tool_names=deferred_names)
        for tool in discovered:
            if not effective_allow_network and is_network_tool(tool):
                continue
            if tool.name in registry:
                print(
                    f"⚠️ Warning: Discovered tool plugin '{tool.name}' overrides existing tool '{tool.name}'.",
                    file=sys.stderr,
                )
            is_deferred = True if tool.name in deferred_names else None
            registry.register(tool, deferred=is_deferred)

    def register_provider_tools(
        self,
        registry: ToolRegistry,
        tool_providers: Sequence[ToolProvider],
        *,
        effective_allow_network: bool,
    ) -> None:
        """Registers tools exposed by active lifecycle-managed ``ToolProvider`` instances."""
        h = self._harness
        for provider in tool_providers:
            defer_all, defer_names = h._provider_deferrals.get(id(provider), (False, frozenset()))
            for tool in provider.get_tools():
                if not effective_allow_network and is_network_tool(tool):
                    continue
                is_deferred = True if (defer_all or tool.name in defer_names) else None
                registry.register(tool, deferred=is_deferred)

    def init_tools(
        self,
        env: Environment,
        *,
        require_finish_tool: bool = False,
        allow_network_tools: bool | None = None,
        bash_timeout: float | None = None,
        sandboxed: bool | None = None,
        agents_instructions: str | None = None,
        skills_index: str | None = None,
        tool_providers: Sequence[ToolProvider] = (),
    ) -> ToolRegistry:
        h = self._harness
        registry = ToolRegistry(
            env=env,
            max_tool_tokens=h.max_tool_tokens,
            hooks=h.hooks,
        )
        effective_bash_timeout = bash_timeout if bash_timeout is not None else h.bash_timeout
        if effective_bash_timeout <= 0:
            raise ValueError(
                f"Unsupported bash_timeout: {effective_bash_timeout}. Must be greater than 0."
            )
        effective_allow_network = (
            h.allow_network_tools if allow_network_tools is None else allow_network_tools
        )
        config_ws = h._config_workspace(env.workspace_dir)
        effective_sandboxed = (
            sandboxed
            if sandboxed is not None
            else (h.sandbox or (h.explicit_workspace_dir is None))
        )
        effective_agents = (
            agents_instructions
            if agents_instructions is not None
            else h._load_agents_instructions(config_ws)
        )
        effective_skills = (
            skills_index
            if skills_index is not None
            else render_skills_index(self.discover_skills(config_ws, path_base=env.workspace_dir))
        )
        make_subagent_tool = self.make_subagent_tool_factory(
            env,
            registry,
            sandboxed=effective_sandboxed,
            agents_instructions=effective_agents,
            skills_index=effective_skills,
            tool_providers=tool_providers,
        )

        self.register_base_or_custom_tools(
            registry,
            env,
            config_ws,
            effective_bash_timeout=effective_bash_timeout,
            effective_allow_network=effective_allow_network,
            make_subagent_tool=make_subagent_tool,
        )
        self.register_discovered_tool_plugins(
            registry,
            env,
            config_ws,
            effective_allow_network=effective_allow_network,
        )
        if (
            h.preset is not None
            and "subagent" not in registry
            and (h.preset.tools is None or "subagent" in h.preset.tools)
        ):
            if preset_subagents := self.discover_subagents(config_ws):
                registry.register(make_subagent_tool(preset_subagents))

        self.register_provider_tools(
            registry,
            tool_providers,
            effective_allow_network=effective_allow_network,
        )

        if h.preset is not None and h.preset.tools is not None:
            registry.filter_names(h.preset.tools)

        if (
            registry.discoverable_deferred_tools()
            and "tool_search" not in registry
            and (h.preset is None or h.preset.tools is None or "tool_search" in h.preset.tools)
        ):
            registry.register(
                ToolSearchTool(
                    registry,
                    keep_schemas_static=h.tool_search_keep_schemas_static,
                )
            )
        if (
            registry.discoverable_deferred_tools()
            and "tool_call" not in registry
            and (h.preset is None or h.preset.tools is None or "tool_call" in h.preset.tools)
        ):
            registry.register(ToolCallTool(registry))

        if require_finish_tool and "finish" not in registry:
            registry.register(FinishTool())

        return registry
