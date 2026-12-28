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
# Install from a local directory, git repository, or subdirectory inside a git repo
uv run microharness plugin install ./my-plugin
uv run microharness plugin install https://github.com/org/my-plugin.git --ref v1.0.0
uv run microharness plugin install https://github.com/org/repo.git#subdirectory=plugins/sub-plugin
uv run microharness plugin install https://github.com/org/repo/tree/main/plugins/sub-plugin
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
├── providers.json      # Optional plugin-owned provider profiles
├── provider.py         # Optional ToolProvider / ModelProvider / AuthFlowProvider / PluginContribution factory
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
  "providers": "providers.json",
  "provides": ["model", "auth"],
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
| `providers` | Inline object or relative path (e.g. `"providers.json"`) contributing default provider profiles (`built-in -> plugin -> global -> project -> inline`) |
| `provides` | Optional capability tags (e.g. `["model", "auth"]`; `capabilities` alias accepted). Plugins declaring `providers` or `model`/`auth` tags load during startup model resolution & `microharness auth` commands without importing tool-only plugins |
| `provider` | Module/file factory (`"provider.py:create_plugin"` or `"pkg.mod:fn"`) receiving `PluginContext` and returning a `ToolProvider`, `ModelProvider`, `AuthFlowProvider`, sequence of providers, or `PluginContribution` |
| `activate_on_config_keys` | Optional list of config keys; when set, the plugin's Python module stays unimported unless one of those keys is configured |
| `cli` | Declarative `argparse` options contributed by the plugin (colliding built-in flags are skipped with a warning) |
| `frontmatter_keys` | Optional `agent.md` frontmatter keys (`"bool"`, `"str"`, `"int"`, `"float"`) recognized by `core/presets.py` |
| `tools`, `skills`, `subagents`, `commands` | Optional relative directory overrides (`false` disables discovery for that folder) |
| `hooks`, `mcp_servers` | Optional declarative hooks and MCP server entries contributed by the plugin |
| `defer`, `defer_tools` | Opt into deferred tool loading (`"defer": true` or `"defer_tools": ["..."]`, also configurable under `plugins.<id>.defer` in `config.json`); pairs with `tool_search` + `tool_call` (static-schema KV-cache-preserving dispatch by default) and `code_mode` (`tools.search()`) |
| `dependencies`, `runtime` | Optional isolated subprocess runtime (`uv`, `python`, `npx`, `stdio`) |

---

## Deferred Plugin Tools & KV-Cache-Stable Dispatch (`tool_search` + `tool_call`)

Plugins with large or specialized tool catalogs can declare `"defer": true` (or `"defer_tools": ["..."]`) in `plugin.json` or under `plugins.<id>` in `config.json` to keep those tool schemas out of upfront model prompts.

When discoverable deferred tools are present, `Harness` automatically registers two lightweight, static top-level tools:

- **`tool_search(query, limit?, activate?)`**: Ranks discoverable deferred tools by name/description token overlap and returns their JSON parameter schemas.
- **`tool_call(name, arguments?)`**: Dispatches a discovered deferred tool transparently through `ToolRegistry.dispatch()` without mutating `ToolRegistry.to_openai_schemas()`.

By default (`"tool_search_keep_schemas_static": true` in `core/defaults.json`), `tool_search` inspects and returns schemas without activating tools into top-level prompt schemas (`activate` defaults to `false`), so `[tools, system, messages]` stays byte-for-byte stable across steps and avoids mid-session prompt KV-cache invalidation. Models invoke matched deferred tools through `tool_call(name, arguments)`, which enforces identical `PRE_TOOL`/`POST_TOOL` hooks, `read-only` / `ask` `confirm_action` guards, `modifies_files` / `terminates_loop` / `parallel_safe` semantics, `format_tool_output` spillover truncation, and multimodal `ToolOutput` image propagation while blocking recursive, non-deferred, and non-discoverable calls.

Callers or presets that explicitly prefer promoting discovered tools into top-level schemas for direct calling can pass `activate=true` to `tool_search` or set `"tool_search_keep_schemas_static": false` (via `config.json`, `agent.md` frontmatter, or `Harness(..., tool_search_keep_schemas_static=False)`), trading mid-session KV-cache prefix invalidation for direct top-level tool calls.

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

- **`protocol: "jsonrpc-stdio"`**: `core/plugins/runtime.py` launches the process via `StdioPluginToolProvider`, performs `initialize` and `tools/list` over newline-delimited JSON-RPC 2.0, exposes each returned tool (`annotations.readOnlyHint` enforced in `read-only` mode), and shuts down the subprocess on `teardown()`.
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

---

## Contributing `ModelProvider`, `AuthFlowProvider` & Custom Auth Schemes

Plugins can contribute custom LLM backends (e.g. non-ChatCompletions protocols, local SDKs, or subscription endpoints) and structured login flows via `PluginContribution`:

```python
from core.plugins import PluginContribution
from core.providers import Connection


class MyModelProvider:
    name = "my-backend"

    def supports(self, connection: Connection) -> bool:
        return connection.provider == "myprovider"

    def create_model(
        self,
        connection: Connection,
        *,
        cache_ttl=None,
        reasoning_effort=None,
        global_dir=None,
        config=None,
    ):
        token = (connection.auth_record or {}).get("access_token") or connection.api_key
        return MyCustomModel(model=connection.model, token=token)

    def list_models(self, *, config=None, registry=None, global_dir=None):
        # Optional ModelCatalogProvider method: dynamically populates /model, TUI autocomplete, ACP, and --list-models
        return [{"model": "my-model-1", "description": "My Custom Model", "context_window": 128000}]


class MyOAuthFlow:
    provider = "myprovider"

    def login(self, *, global_dir, config=None, profile=None, prompt_fn=None, secret_fn=None):
        # Perform interactive PKCE / device-code / token exchange and return a typed auth.json record
        return {
            "type": "oauth",
            "access_token": "...",
            "refresh_token": "...",
            "message": "Authenticated with myprovider.",
        }


def create_plugin(ctx):
    return PluginContribution(
        model_providers=[MyModelProvider()],
        auth_flows=[MyOAuthFlow()],
        auth_signers={"my_scheme": my_signer},
    )
```

- Set `"provides": ["model", "auth"]` (and optional `"providers": "providers.json"`) in `plugin.json` so `main.py` and `microharness auth login/list` discover them at startup without importing tool-only plugins.
- Stored non-`api_key` records (e.g. `"type": "oauth"`) are written atomically with `0o600` permissions to `~/.microharness/auth.json` via `save_auth_record()` and exposed on `Connection.auth_record` without revealing tokens in `inspect_provider_auth_statuses()`.
- Custom `auth_signers` register through `core/auth.py` `register_scheme()` and cannot override built-in Tier 1 schemes (`none`, `bearer`, `header`, `sigv4`). Executable `model_providers`, `auth_flows`, and `auth_signers` in project-local plugins stay gated behind `--trust-project-tools`.

---

## Bundled & Example Plugins

### Example Plugin: `examples/plugins/codex/` — ChatGPT Codex OAuth & Responses *(Manual Install)*

[`examples/plugins/codex/`](https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex) is an **unbundled, opt-in** `ModelProvider`, `ModelCatalogProvider`, and `AuthFlowProvider` plugin targeting ChatGPT's Codex backend (`chatgpt.com/backend-api/codex/responses`). It uses pure stdlib OAuth PKCE (`S256` browser login + manual callback paste fallback), automatic token refresh, disk-cached `/codex/models` discovery (`cache/codex_models.json`, 1-hour TTL in `examples/plugins/codex/defaults.json`), and `UsageTelemetry` + `x-codex-turn-state` sticky prompt caching.

Because it is **not bundled** in `plugins/` or PyPI wheels, it stays completely absent until you install it explicitly:

```bash
# Install into ~/.microharness/plugins/codex/ from GitHub (or ./examples/plugins/codex from a local clone)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex

# Authenticate with ChatGPT Codex (browser PKCE or callback paste)
uv run microharness auth login codex

# Inspect discovered models and run
uv run microharness --list-models
uv run microharness --model codex/gpt-6-luna "Inspect this repository"
```

Manage it like any other installed plugin with `uv run microharness plugin update codex`, `disable codex`, `enable codex`, or `remove codex`.

### Example Plugin: `examples/plugins/claude/` — Claude Subscription OAuth & Messages *(Manual Install)*

[`examples/plugins/claude/`](https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude) is an **unbundled, opt-in** `ModelProvider`, `ModelCatalogProvider`, and `AuthFlowProvider` plugin targeting Anthropic's native Messages API (`api.anthropic.com/v1/messages`) with a Claude subscription. It uses pure stdlib OAuth PKCE (`S256`, `code=true` manual `CODE#STATE` paste), automatic token refresh, disk-cached `/v1/models` discovery (`cache/claude_models.json`, 1-hour TTL in `examples/plugins/claude/defaults.json`), streaming SSE with tool calls, vision, adaptive thinking and thinking-block replay, and `UsageTelemetry` prompt caching.

The plugin uses the public Claude Code OAuth client and sends the request shape the subscription backend expects: the Claude Code identity as its own first system block, `oauth-2025-04-20` betas, and `x-app: cli`. It is an unofficial integration and Anthropic can change or revoke the contract.

Because it is **not bundled** in `plugins/` or PyPI wheels, it stays completely absent until you install it explicitly:

```bash
# Install into ~/.microharness/plugins/claude/ from GitHub (or ./examples/plugins/claude from a local clone)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude

# Authenticate with your Claude subscription (browser approval, then paste CODE#STATE)
uv run microharness auth login claude

# Inspect discovered models and run
uv run microharness --list-models
uv run microharness --model claude/claude-sonnet-5-5 "Inspect this repository"
```

Manage it like any other installed plugin with `uv run microharness plugin update claude`, `disable claude`, `enable claude`, or `remove claude`.

---

## Bundled First-Party Plugins

`microharness` ships four zero-dependency bundled plugins under [`plugins/`](https://github.com/Kagandi/microharness/tree/main/plugins):

### `plugins/mcp/` — Model Context Protocol

Lazy-loaded MCP client (`stdio`, Streamable HTTP, and `/sse`) plus the `mcp` `CodeModeHelper`. Only activates when `mcp_servers` is configured. See [MCP & Python Code Mode](mcp.md).

### `plugins/background_shell/` — Background Shell Process Management

Lifecycle-managed background shell processes (`BackgroundShellToolProvider`) so agents can start local dev servers, watchers, or daemons, wait for readiness output, inspect tail logs, send `stdin`, and clean up process groups deterministically on exit.

#### Tools & `code_mode` Helper

| Tool | Read-Only? | Purpose | Key Parameters |
| :--- | :--- | :--- | :--- |
| `bg_start` | No (`modifies_files=True`) | Start a background process inside the workspace and return its handle | `command` *(required)*, `cwd`, `name`, `env`, `wait_seconds` |
| `bg_status` | Yes (`parallel_safe=True`) | Inspect status and tail combined stdout/stderr logs, or list all tracked handles | `handle` *(optional)*, `tail_lines`, `wait_seconds`, `wait_for` |
| `bg_write` | No (`modifies_files=True`) | Write bounded text to a running process's `stdin` | `handle` *(required)*, `input`, `eof` |
| `bg_kill` | No (`modifies_files=True`) | Terminate a process and its process group (`SIGTERM` → grace → `SIGKILL`) | `handle` *(required)*, `force`, `timeout` |

When `code_mode` is enabled, `bg` is also exposed as a Python helper (`bg.start(...)`, `bg.status(...)`, `bg.list()`, `bg.write(...)`, `bg.kill(...)`).

#### Configuration & CLI Flags

- **CLI flags:** `--background-shell` / `--no-background-shell`
- **`agent.md` frontmatter / config:** `"enable_background_shell": true` (default `true` in `plugins/background_shell/defaults.json`; also configurable under `plugins.background_shell` in `config.json`)
- **Disable globally:** `uv run microharness plugin disable background_shell` (or `--no-background-shell` per run)
- **Operational defaults (`plugins/background_shell/defaults.json`):**
  - Concurrency & startup: `bg_max_processes: 8`, `bg_max_retained_processes: 32`, `bg_startup_wait_seconds: 0.1`, `bg_default_wait_for_seconds: 5.0`, `bg_max_wait_seconds: 30.0`
  - Bounded logs & input: `bg_ring_buffer_lines: 500`, `bg_max_line_chars: 4096`, `bg_max_spill_bytes: 5242880` (`logs_dir/bg_<handle>.log` spillover), `bg_default_tail_lines: 100`, `bg_max_tail_lines: 500`, `bg_max_input_bytes: 65536`
  - Teardown: `bg_grace_timeout: 3.0`, `bg_max_grace_timeout: 30.0`, `bg_docker_cleanup_timeout: 5.0`
  - Sandbox policy (`background_shell_sandbox` / `plugins.background_shell.sandbox`): `bg_sandbox_mode: "auto"`, `bg_sandbox_filesystem: "workspace"`, `bg_sandbox_network: "full"`, `bg_sandbox_inherit_host_env: false` (`bg_host_safe_env_keys` strips host secrets by default; sandbox policy overrides in project/preset configs require `--trust-project-tools` or global preset scope)

#### Security & Cleanup Guarantees

- **`read-only` & `ask` modes:** `bg_start`, `bg_write`, and `bg_kill` are denied in `ReadOnlyEnvironment` and prompt via `GuardedEnvironment` in `ask` mode; `bg_status` stays read-only.
- **Workspace & Container Isolation:** `cwd` is trapped strictly inside the workspace (`/workspace` under `--docker`), OS sandboxes (`sandbox-exec` / `bwrap`) wrap background processes under `--sandbox`, and `--docker` launches/signals processes inside the active container (`DockerEnvironment`).
- **Zero Orphaned Processes:** Host processes run in isolated sessions/process groups (`SIGTERM` → `bg_grace_timeout` → `SIGKILL`), and `ToolProvider.teardown()` / `Environment.register_teardown_hook()` automatically clean up all live background processes on `Harness` exit, errors, timeouts, or cancellation.

### `plugins/worktree/` — Git Worktree Subagent Isolation *(Opt-in)*

Opt-in `ToolProvider` implementing `SubagentWorkspaceProvider` (`core/protocols.py`) so parallel and speculative (Best-of-N) write-capable subagents (`worker`, `review-fix`, etc.) run concurrently in isolated temporary git worktrees sharing `.git`—keeping `core/loop.py` and `core/subagents.py` free of git worktree and branch lifecycle logic.

#### How It Works

1. **Provisioning:** Creates a temporary branch (`<worktree_branch_prefix><agent>-<id>`) and checkout under `<global_dir>/worktrees/<repo>-<hash>/` (or explicit `worktree_base_dir`), outside the repository tree so `git status`, `glob`, and test runners never see nested checkouts. Metadata operations (`worktree add/remove/prune`, `branch -D`, `apply`) serialize on a per-repo lock while child agent loops, edits, and tests execute concurrently.
2. **Optional `.worktreeinclude` copy step:** Copies matching untracked/gitignored local config files (e.g. `.env`, `config/local.json`, glob patterns) from the repo root without overwriting tracked files. Rejects absolute paths, `..` traversal, `.git` targets, and escaping symlinks, and enforces `worktree_copy_max_files` / `worktree_copy_max_bytes`.
3. **Optional verification (`worktree_verify_command`):** Runs inside the isolated worktree using the child `Environment` (respecting `cancel_probe` and `worktree_verify_timeout`). Trust-gated: project config can only set `worktree_verify_command` when `--trust-project-tools` is enabled.
4. **Patch capture (`patch.diff`) & apply-on-success:** Captures committed, uncommitted, and non-ignored untracked changes relative to the base `HEAD` commit as raw bytes (preserving non-UTF-8/binary diffs while excluding `.worktreeinclude`-copied files and gitignored build artifacts such as `__pycache__/`, `dist/`, and `*.pyc`) into `<child_run_dir>/patch.diff`. By default (`worktree_apply_on_success: true`), clean passing patches apply atomically to the parent working tree under the per-repo lock (reporting conflicts without overwriting the parent tree); set `"worktree_apply_on_success": false` for competing Best-of-N runs so the parent picks among saved `patch.diff` artifacts.
5. **Guaranteed teardown:** Removes the temporary worktree, prunes stale metadata, and deletes the temporary branch idempotently in `finally`, on exceptions, timeouts, `Esc`/`Ctrl+C` (`ModelCancelledError`), and `Harness`/provider teardown.

#### Configuration & CLI Flags

- **CLI flags:** `--worktree-isolation` / `--no-worktree-isolation`
- **`agent.md` frontmatter / config:** `"enable_worktree_isolation": true` (alias `"worktree_isolation": true`; default `false` in `plugins/worktree/defaults.json`; also configurable under `plugins.worktree` in `config.json`)
- **Operational defaults (`plugins/worktree/defaults.json`):**
  - Location & naming: `worktree_base_dir: null` (`<global_dir>/worktrees/<repo>-<hash>`), `worktree_branch_prefix: "mh/wt-"`, `worktree_patch_filename: "patch.diff"`, `worktree_allow_agents: []` (empty = all write-capable subagents)
  - Local config copy: `worktree_include_file: ".worktreeinclude"`, `worktree_copy_max_files: 500`, `worktree_copy_max_bytes: 52428800`
  - Verification & apply: `worktree_apply_on_success: true`, `worktree_verify_command: null`, `worktree_verify_timeout: 120.0`, `worktree_include_untracked_in_patch: true`
  - Limits & timeouts: `worktree_max_active: 8`, `worktree_git_timeout: 30.0`, `worktree_cleanup_timeout: 15.0`, `worktree_max_patch_preview_chars: 1500`

#### Caveats & Boundaries

- **Local git host repos only:** Gracefully declines isolation (`can_isolate_subagent -> False`) for non-git directories, unborn repos (no `HEAD` commit), `ReadOnlyEnvironment` / `read-only` mode, and Docker `ContainerEnvironment`.
- **Interactive `ask` mode:** `AgentLoop` and `SubagentTool._run_parallel()` continue to serialize `subagent` calls when interactive confirmation is required.
- **OS resources are not isolated:** Git worktrees isolate the checkout and branch, not TCP ports, PID files, databases, or global lockfiles outside the worktree. Concurrent tests/servers should bind ephemeral ports (`0`) or pass per-worker env vars/temp paths.
- **Build caches & lockfiles:** Gitignored directories (`node_modules/`, `.venv/`, `target/`, `dist/`) are not copied unless listed in `.worktreeinclude` (bounded by copy limits) and artifacts produced inside a worktree are excluded from `patch.diff` and removed on teardown.

### `plugins/knowledge/` — Cross-Session Repository Knowledge *(Opt-in)*

Opt-in `ToolProvider` storing durable, verified repository facts (build/test commands, environment flags, hidden module invariants) under `.microharness/knowledge/<slug>.md` (and optional global `~/.microharness/knowledge/<slug>.md`, shadowed by project scope)—keeping `AGENTS.md` untouched and `core/` completely free of knowledge logic.

#### Retrieval & Tool

Uses **2-tier progressive retrieval** (no embeddings, zero runtime dependencies, offline/air-gap safe): a deterministic, sorted 1-line-per-topic index injected once at session startup (never mutated mid-session to preserve KV-cache prefixes) with readable file paths for `read_file` (matching `skills/` token discipline), plus one compact `knowledge` tool (`action`: `"save"`, `"delete"`, `"search"`).

| Action | Read-Only? | Purpose | Key Parameters |
| :--- | :--- | :--- | :--- |
| `search` | Yes | Lexical, anchored-path, and tag search (empty query lists topics) | `query`, `path`, `tag`, `include_archived`, `limit` |
| `save` | No | Upsert a focused topic with frontmatter, commit stamp, and admission guards | `topic`, `title`, `summary`, `content` *(required)*, `paths`, `tags`, `scope` |
| `delete` | No | Soft-archive to `_archive/<slug>.md` (default) or permanently delete | `topic`, `reason` *(required)*, `hard`, `scope` |

Reading individual topics uses the built-in `read_file` tool directly (no extra `knowledge_read` schema). When active, the plugin also contributes the `/knowledge` slash command (`plugins/knowledge/commands/knowledge.md`) for inspecting, saving, pruning, and restoring topics.

#### Admission Policy (What to Save vs. Skip)

Save **only** these 5 non-greppable, high-signal categories:

1. **User preferences** (style, tooling, explicit rules like "never mock X")
2. **Short verified recipes** for bigger multi-step problems already solved
3. **Resolved failures** (root cause → verified fix; never unverified/failing diffs)
4. **Infra / build / env / test quirks** (non-obvious flags, env vars, CI/Docker/conda gotchas)
5. **Confirmed business logic & unwritten domain terms** (owner/QA/test-confirmed conventions)

**Do not save:** code walkthroughs or summaries of files that are cheap to `grep`/`read_file`, unverified guesses or unresolved diffs, transcripts, secrets, or routine save churn when no stored fact actually changed.

#### Storage Format & 3-State Staleness/Archival Lifecycle

Each topic is stored as Markdown with deterministic YAML frontmatter (`title`, `summary`, `tags`, `paths`, `updated_at`, `last_verified_commit`, plus `archived_at` and `archive_reason` inside `_archive/`). Reads never mutate files on disk.

- **`active`:** Listed in the startup index.
- **`needs_recheck`:** Computed in memory when `git diff --name-only <commit>..HEAD -- <paths>` shows anchored files changed, when `last_verified_commit` is missing/unreachable in a valid git repository, when *some* (not all) anchored paths are missing, or when `updated_at` exceeds `knowledge_stale_after_days`. Appears as `(needs-recheck)` in the startup index.
- **`stale` → `archived`:** When *all* anchored paths of a project note are deleted, startup automatically moves the note into `.microharness/knowledge/_archive/<slug>.md` when `knowledge_auto_archive_dead_paths: true` and writes are allowed (otherwise flags `(stale)` without touching disk). Archived topics cost zero prompt tokens and remain discoverable via `knowledge(action="search", include_archived=true)`.

#### Configuration, CLI Flags & Boundaries

- **CLI flags:** `--knowledge` / `--no-knowledge`
- **`agent.md` frontmatter / config:** `"enable_knowledge": true` (alias `"knowledge": true`; default `false` in `plugins/knowledge/defaults.json`; lazy-activated via `activate_on_config_keys`; also configurable under `plugins.knowledge`)
- **Operational defaults (`plugins/knowledge/defaults.json`):** `knowledge_dir: ".microharness/knowledge"`, `knowledge_archive_subdir: "_archive"`, `knowledge_include_global: true`, `knowledge_allow_writes_in_sandbox: false`, `knowledge_max_topics: 12`, `knowledge_max_topic_chars: 3000`, `knowledge_max_summary_chars: 320`, `knowledge_max_index_topics: 15`, `knowledge_max_index_chars: 1500`, `knowledge_max_search_results: 8`, `knowledge_max_paths_per_topic: 16`, `knowledge_max_tags_per_topic: 10`, `knowledge_stale_after_days: 90`, `knowledge_auto_archive_dead_paths: true`, `knowledge_git_timeout: 5.0`
- **Security & isolation:** Blocks secret-token patterns on save; rejects traversal, `.git`, `AGENTS.md`, and escaping symlinks on both read and write; enforces `read-only` and `ask` confirmation guards; blocks writes in `--sandbox`/`--docker` unless `knowledge_allow_writes_in_sandbox: true` (and always blocks `scope="global"` writes in sandbox/docker/isolated runs); opts out by default under `AgentPreset(isolated=True)` and never accesses host `~/.microharness/knowledge/` when isolated.
