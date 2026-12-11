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

from core.plugins.loader import (
    collect_code_mode_helpers,
    collect_plugin_cli_options,
    load_model_plugins,
    load_plugin_contribution,
    load_plugin_declarative_components,
    register_plugin_auth_signers,
    register_plugin_cli_options,
)
from core.plugins.manager import (
    _parse_git_plugin_source,
    format_plugin_listing,
    install_plugin,
    list_plugin_statuses,
    remove_plugin,
    set_plugin_enabled,
    update_plugins,
)
from core.plugins.manifest import (
    DEFAULT_PLUGIN_INSTALL_TIMEOUT,
    DEFAULT_PLUGIN_RUNTIME_TIMEOUT,
    PLUGIN_ENTRYPOINT_GROUP,
    PLUGIN_MANIFEST_FILENAME,
    PLUGIN_STATE_FILENAME,
    DiscoveredPlugin,
    PluginCliOption,
    PluginContext,
    PluginContribution,
    PluginInstallResult,
    PluginManifest,
    PluginRuntimeSpec,
    PluginStatus,
    discover_plugins,
    get_bundled_plugins_dir,
    get_plugin_frontmatter_keys,
    is_plugin_trusted,
    load_plugin_manifest,
    load_plugin_state,
    resolve_plugin_deferral,
    resolve_plugin_enabled,
    save_plugin_state,
    should_activate_plugin,
    validate_plugin_id,
)
from core.plugins.runtime import (
    StdioPluginTool,
    StdioPluginToolProvider,
    build_runtime_command,
    prepare_plugin_venv,
)

__all__ = [
    "DEFAULT_PLUGIN_INSTALL_TIMEOUT",
    "DEFAULT_PLUGIN_RUNTIME_TIMEOUT",
    "DiscoveredPlugin",
    "PLUGIN_ENTRYPOINT_GROUP",
    "PLUGIN_MANIFEST_FILENAME",
    "PLUGIN_STATE_FILENAME",
    "PluginCliOption",
    "PluginContext",
    "PluginContribution",
    "PluginInstallResult",
    "PluginManifest",
    "PluginRuntimeSpec",
    "PluginStatus",
    "StdioPluginTool",
    "StdioPluginToolProvider",
    "_parse_git_plugin_source",
    "build_runtime_command",
    "collect_code_mode_helpers",
    "collect_plugin_cli_options",
    "discover_plugins",
    "format_plugin_listing",
    "get_bundled_plugins_dir",
    "get_plugin_frontmatter_keys",
    "install_plugin",
    "is_plugin_trusted",
    "list_plugin_statuses",
    "load_model_plugins",
    "load_plugin_contribution",
    "load_plugin_declarative_components",
    "load_plugin_manifest",
    "load_plugin_state",
    "prepare_plugin_venv",
    "register_plugin_auth_signers",
    "register_plugin_cli_options",
    "remove_plugin",
    "resolve_plugin_deferral",
    "resolve_plugin_enabled",
    "save_plugin_state",
    "set_plugin_enabled",
    "should_activate_plugin",
    "update_plugins",
    "validate_plugin_id",
]
