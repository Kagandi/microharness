# Plugin System

`microharness` supports self-contained plugin bundles (`plugin.json`) alongside single-file `~/.microharness/tools/*.py` plugins and Python `ToolProvider` / `CodeModeHelperProvider` implementations—while keeping core strictly zero-dependency (`dependencies = []` in `pyproject.toml`).

---

## Discovery Locations & Precedence

Plugins are discovered in the following order (lowest to highest priority; later entries with the same plugin ID shadow earlier ones):

1. **Bundled first-party plugins (`plugins/<name>/`)** — e.g., [`plugins/mcp/`](https://github.com/Kagandi/microharness/tree/main/plugins/mcp) (`scope = "bundled"`).
2. **Python packaging entry points (`microharness.plugins`)** — optional third-party packages discovered via `importlib.metadata.entry_points(group="microharness.plugins")` only when `enable_entrypoint_plugins: true` is set (`default: false` in `core/defaults.json`).
3. **Global user plugins (`~/.microharness/plugins/<name>/`)** — trusted automatically across all projects (`scope = "global"`).
4. **Preset-bundled plugins (`<preset>/plugins/<name>/`)** — inherits the active preset's scope (`global`, `project`, or `path`).
5. **Project-local plugins (`.microharness/plugins/<name>/`)** — executable code (`provider`, `tools/`, command `hooks`, `mcp_servers`, `runtime`) requires `--trust-project-tools` or `"trust_project_tools": true` in `~/.microharness/config.json`.

---

## CLI & Interactive Lifecycle

Manage installed plugins from the terminal or inside any interactive/TUI session:

```bash
# Install from a local directory or git repository
uv run microharness plugin install ./my-plugin
uv run microharness plugin install https://github.com/org/my-plugin.git --ref v1.0.0
uv run microharness plugin install ./repo-plugin --project   # install into .microharness/plugins/

# Inspect discovered plugins (bundled, global, project)
uv run microharness plugin list
uv run microharness plugin list --json

# Enable or disable a plugin (recorded in plugins.json without modifying config.json comments)
uv run microharness plugin disable mcp
uv run microharness plugin enable mcp

# Update installed plugins from their recorded git/local source
uv run microharness plugin update my-plugin
uv run microharness plugin update --all

# Remove an installed plugin
uv run microharness plugin remove my-plugin
```

Inside the interactive chat or TUI, `/plugin` (or `/plugins`) supports the same lifecycle subcommands:

- `/plugin` or `/plugin list`
- `/plugin install <git-url|local-path> [--name NAME] [--ref REF] [--project] [--force]`
- `/plugin enable <name> [--project]` / `/plugin disable <name> [--project]`
- `/plugin update <name|--all> [--project]`
- `/plugin remove <name> [--project]`

---

## Directory Layout & `plugin.json` Manifest

```text
~/.microharness/plugins/my-plugin/
├── plugin.json         # Required manifest (JSON or JSONC with // and # comments)
├── defaults.json       # Optional plugin-owned declarative defaults
├── provider.py         # Optional ToolProvider / PluginContribution factory
├── tools/              # Optional *.py tool modules
├── skills/             # Optional <name>/SKILL.md or *.md skills
├── subagents/          # Optional *.md or <name>/AGENT.md subagents (agents/ also accepted)
└── commands/           # Optional *.md custom slash commands
```

Example `plugin.json`:

```jsonc
{
  "name": "my-plugin",
  "version": "0.1.0",
  "description": "Custom bundle with provider, skills, hooks, and CLI flags",
  "defaults": "defaults.json",
  "provider": "provider.py:create_plugin",
  "activate_on_config_keys": ["my_plugin_enabled"],
  "frontmatter_keys": {
    "my_plugin_mode": "str"
  },
  "cli": [
    {
      "flags": ["--my-plugin-mode"],
      "dest": "my_plugin_mode",
      "choices": ["fast", "deep"],
      "default": null,
      "config_key": "my_plugin_mode",
      "group": "plugin",
      "help": "Select my-plugin mode"
    }
  ],
  "hooks": [
    {
      "event": "post_tool",
      "name": "my_plugin_audit",
      "command": "echo Tool finished",
      "matcher": "write_file"
    }
  ],
  "mcp_servers": {}
}
```

### Key Manifest Fields

| Field | Purpose |
| :--- | :--- |
| `name` / `id` | Lowercase plugin identifier (`[a-z0-9][a-z0-9._-]*`) |
| `defaults` | Inline object or relative path (e.g. `"defaults.json"`) for plugin-owned defaults |
| `provider` | Module/file factory (`"provider.py:create_plugin"` or `"pkg.mod:fn"`) receiving `PluginContext` and returning a `ToolProvider` or `PluginContribution` |
| `activate_on_config_keys` | Optional list of config keys; when set, the plugin's Python module stays unimported unless one of those keys is configured |
| `cli` | Declarative `argparse` options contributed by the plugin (colliding built-in flags are skipped with a warning) |
| `frontmatter_keys` | Optional `agent.md` frontmatter keys (`"bool"`, `"str"`, `"int"`, `"float"`) recognized by `core/presets.py` |
| `tools`, `skills`, `subagents`, `commands` | Optional relative directory overrides (`false` disables discovery for that folder) |
| `hooks`, `mcp_servers` | Optional declarative hooks and MCP server entries contributed by the plugin |
| `defer`, `defer_tools` | Opt into deferred tool loading (`"defer": true` or `"defer_tools": ["..."]`, also configurable under `plugins.<id>.defer` in `config.json`); pairs with `tool_search` and `code_mode` (`tools.search()`) |
| `dependencies`, `runtime` | Optional isolated subprocess runtime (`uv`, `python`, `npx`, `stdio`) |

---

## Isolated Plugin Dependencies (`uv` / `npx` / `stdio`)

Plugins that require third-party packages can declare `dependencies` and `runtime` in `plugin.json` without modifying `microharness`'s core `pyproject.toml`:

```jsonc
{
  "name": "isolated-service",
  "version": "0.1.0",
  "description": "Runs in an isolated uv environment over stdio JSON-RPC 2.0",
  "dependencies": ["httpx>=0.27"],
  "runtime": {
    "type": "uv",
    "python": ">=3.11",
    "args": ["server.py"],
    "protocol": "jsonrpc-stdio",
    "env": {
      "SERVICE_API_KEY": "env:SERVICE_API_KEY"
    },
    "allow_in_sandbox": false,
    "requires_network": true,
    "sandbox": {
      "mode": "auto",
      "filesystem": "workspace-ro",
      "network": "allowlist",
      "allowed_hosts": ["api.example.com"]
    }
  }
}
```

- **`protocol: "jsonrpc-stdio"`**: `core/plugins.py` launches the process via `StdioPluginToolProvider`, performs `initialize` and `tools/list` over newline-delimited JSON-RPC 2.0, exposes each returned tool (`annotations.readOnlyHint` enforced in `read-only` mode), and shuts down the subprocess on `teardown()`.
- **`protocol: "mcp-stdio"`**: Contributes the resolved command (with `plugin.path` granted read-only inside OS sandboxes and stripped host `os.environ`) as a stdio MCP server handled by `plugins/mcp/`.
- **`sandbox`**: Optional granular sandbox policy (`mode`, `filesystem`, `read_paths`, `write_paths`, `network`, `allowed_hosts`, `env_passthrough`, `inherit_host_env`) enforced via `core/sandbox.py` under `--sandbox` / `--docker`.
- **`type: "uv"`**: Uses `uv run --no-project --with <dep>...` (or a pre-created `<plugin>/.venv` via `prepare_plugin_venv`), keeping dependencies isolated per plugin.

---

## Contributing `CodeModeHelper`s (`code_mode`)

A `ToolProvider` can implement `CodeModeHelperProvider.get_code_mode_helpers()` (`core/protocols.py`) to expose Python helper clients inside `code_mode` scripts (as `plugins/mcp/` does for `mcp.search(...)` and `mcp.call(...)`):

```python
from core.code_mode import CodeModeHelper


class MyProvider:
    name = "my-plugin"
    ...

    def get_code_mode_helpers(self):
        return [
            CodeModeHelper(
                name="myclient",
                code="class _Client:\n    def ping(self): return tools.call('my_ping')\nmyclient = _Client()\n",
                description="`myclient.ping()`",
            )
        ]
```

Enable standalone `code_mode` via `--code-mode` or `Harness(..., enable_code_mode=True)`.
