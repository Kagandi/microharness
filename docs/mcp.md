# Model Context Protocol (MCP) & Python Code Mode

`microharness` ships a zero-dependency, lazy-loaded MCP first-party plugin ([`plugins/mcp/`](https://github.com/Kagandi/microharness/tree/main/plugins/mcp)) built on Python's standard library (`subprocess`, `urllib.request`, `threading`) and paired with optional Python Code Mode ([`core/code_mode.py`](https://github.com/Kagandi/microharness/blob/main/core/code_mode.py)).

- `core/` remains strictly MCP-agnostic: `plugins/mcp/plugin.json` declares its defaults (`plugins/mcp/defaults.json`), CLI flags (`--no-mcp`, `--mcp-mode`), `agent.md` frontmatter keys, and `CodeModeHelperProvider` (`mcp`) via the generic [Plugin System](plugins.md).
- Only MCP **Tools** (`initialize`, `tools/list` with pagination, `tools/call`) are exposed in v1.

---

## Adding MCP Servers

Configure `"mcp_servers"` (or `"mcpServers"`, the standard Claude Desktop / Cursor / `.mcp.json` alias) in any of the layered JSON/JSONC config files, or pass `mcp_servers={...}` directly to `Harness(...)`:

| Location | Scope | Trust Behavior |
| :--- | :--- | :--- |
| `~/.microharness/config.json` | `global` | Trusted automatically across all projects |
| `~/.microharness/presets/<name>/config.json` | `preset` | Skipped unless `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`) |
| `.microharness/config.json` (in workspace) | `project` | Skipped unless `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`) |
| `Harness(mcp_servers={...})` | `explicit` | Trusted automatically |

Higher-precedence layers merge with lower layers by server name (e.g. a project `.microharness/config.json` can set `"enabled": false` to disable a global server for that repo).

### Transports

1. **Local `stdio` subprocess** (set `"command"`):

```jsonc
{
  "mcp_servers": {
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {
        "GITHUB_PERSONAL_ACCESS_TOKEN": "env:GITHUB_TOKEN"
      },
      "cwd": ".",
      "description": "GitHub issues, PRs, and repositories"
    }
  }
}
```

2. **Remote Streamable HTTP** (set `"url"`):

```jsonc
{
  "mcp_servers": {
    "remote-docs": {
      "url": "https://docs.example.com/mcp",
      "headers": {
        "Authorization": "Bearer env:DOCS_TOKEN"
      }
    }
  }
}
```

3. **Legacy HTTP+SSE** (`GET /sse` + `POST /message`):
   Detected automatically when `"url"` ends with `/sse`, or set `"transport": "sse"` explicitly:

```jsonc
{
  "mcp_servers": {
    "memory": {
      "url": "http://127.0.0.1:8000/sse"
    }
  }
}
```

### Secret References (`env:` / `Bearer env:`)

Both `"env"` (for `stdio`) and `"headers"` (for HTTP/SSE) support reading secrets from `os.environ` at runtime without storing raw tokens in `config.json`:

- `"env:VAR_NAME"` resolves to `os.environ.get("VAR_NAME", "")`
- `"Bearer env:VAR_NAME"` resolves to `"Bearer <token>"` (omitted from headers if the env var is unset or empty)

---

## Per-Server Options

| Key | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `command` | string | — | Executable for `stdio` transport (mutually exclusive with `url`) |
| `args` | list of strings | `[]` | Arguments passed to `command` |
| `env` | object | `{}` | Environment variables merged onto `os.environ` (`env:VAR` supported) |
| `cwd` | string | `null` | Working directory for `stdio` subprocess |
| `url` | string | — | Absolute `http://` or `https://` endpoint (mutually exclusive with `command`) |
| `transport` | string | auto | `"http"` (`"streamable-http"`) or `"sse"` (`"type"` alias accepted; auto-detects `"sse"` when URL path ends with `/sse`) |
| `headers` | object | `{}` | HTTP request headers (`env:VAR` and `Bearer env:VAR` supported) |
| `description` | string | `""` | Short summary shown in the system prompt index (falls back to server `instructions`) |
| `mode` | string | inherits `mcp_mode` | Per-server override: `"progressive"`, `"direct"`, or `"code_mode"` (`"direct": true` also accepted) |
| `enabled` | bool | `true` | Set `false` in a higher layer (e.g. `.microharness/config.json`) to suppress an inherited server |
| `required` | bool | `false` | If `true`, startup fails fast if the server errors; default `false` warns to `stderr` and continues |
| `allow_in_sandbox` | bool | `false` | Allow host `stdio` in `--sandbox` / `--docker`, or host HTTP in `--docker` |
| `startup_timeout` | float | `15.0` | Timeout in seconds for startup / `initialize` / `tools/list` (`mcp_startup_timeout` in `plugins/mcp/defaults.json`) |
| `call_timeout` | float | `30.0` | Timeout in seconds for `tools/call` (`mcp_call_timeout` in `plugins/mcp/defaults.json`) |

---

## Exposure Modes (`mcp_mode`) & Python Code Mode

| Mode | Tools Exposed | Advantages | Disadvantages / Trade-offs |
| :--- | :--- | :--- | :--- |
| `"progressive"` *(default)* | `mcp_search`, `mcp_call` | • 1-line-per-server prompt index (`~20` tokens/server)<br>• Works in `--docker`, `--permission-mode read-only`, and `worker` subagents<br>• Per-tool `readOnlyHint` enforcement in `ask` / `read-only` mode<br>• Reliable typed JSON args even on smaller models | • +1 discovery step (`mcp_search`) before calling an unfamiliar tool<br>• Multi-step loops require 1 LLM turn per tool call; large outputs enter `Memory` (up to `max_tool_tokens`) |
| `"direct"` | `mcp__<server>__<tool>` | • Zero `mcp_search` discovery overhead<br>• Native `modifies_files` / `parallel_safe` flags per tool in `ToolRegistry` | • Injects every tool's full JSON schema into every prompt turn (can add 5k–15k+ tokens for 30+ tool servers like `chrome-devtools-mcp`) |
| `"code_mode"` | `mcp_search`, `code_mode` (`mcp_call` deferred) | • Batch loops, pagination, and joins inside a single Python turn<br>• Filter/distill huge outputs (e.g. DOM/API responses) in Python before printing to `Memory`<br>• Also works standalone without `mcp_servers` for batching local tools (`read_file`, `grep`, etc.) | • Runs host Python (not a VM sandbox); disabled in `--docker`, `read-only`, and child subagents, and always prompts in `ask` mode<br>• Collapses individual tool traces behind `● CodeMode (N lines)`<br>• Weaker models can hit script/syntax errors on simple 1-call tasks |

*(Note: `"code_mode"` is an execution/orchestration mode rather than a VM security sandbox — see [Security and Environment Boundaries](#security-and-environment-boundaries).)*

Top-level config keys (also configurable via CLI flags or `agent.md` frontmatter):

- `"enable_mcp"`: `true` (default) or `false` (`--no-mcp`)
- `"mcp_mode"`: `"progressive"` (default), `"direct"`, or `"code_mode"` (`--mcp-mode <mode>`) — `"code_mode"` enables the `code_mode` Python batching tool (works both with MCP and standalone for local tools)

When `"mcp_mode": "code_mode"` is active, scripts execute via `python3` in the workspace with pre-injected helpers talking over a loopback HTTP bridge (`127.0.0.1` + per-run `Bearer` token) backed by `ToolRegistry.dispatch()`:

- `tools.list()`, `tools.call(name, **kwargs)`, `tools.try_call(name, **kwargs)`
- `mcp.search(query="", server=None, limit=None)`, `mcp.call(server, tool, **kwargs)`, `mcp.call_json(server, tool, **kwargs)`

---

## Design Rationale

1. **`core/` stays MCP-agnostic (`ToolProvider` + `plugins/mcp/` plugin bundle)**
   - `microharness` requires **zero third-party runtime dependencies** (`dependencies = []`) and clean pluggable boundaries (`Model`, `Tool`, `Evaluator`, `ToolProvider`, `CodeModeHelperProvider`).
   - Putting the MCP client in [`plugins/mcp/`](https://github.com/Kagandi/microharness/tree/main/plugins/mcp) with `activate_on_config_keys` in `plugin.json` keeps headless `AgentLoop` / benchmark runs free of MCP imports when unconfigured and lets users disable (`microharness plugin disable mcp`) or swap in custom `ToolProvider` implementations without modifying `core/`.
   - Pure-stdlib transports (`stdio`, Streamable HTTP, legacy `/sse`) avoid pulling heavy async/Pydantic/SDK dependency trees into `pyproject.toml`.

2. **Why `"progressive"` is the default (not `"direct"` or `"code_mode"`)**
   - **`progressive` vs `direct`**: Modern MCP servers often ship 20–50 tools (e.g. `chrome-devtools-mcp` ships 33 tools = ~19–29 KB of JSON schemas). Progressive disclosure replaces all of those up-front schemas with a 1-line index + ranked `mcp_search`, preserving prompt tokens across multi-turn sessions while keeping `"direct"` available per server for small 1–2 tool servers.
   - **`progressive` vs `code_mode`**: Host Python execution carries a wider security/permission surface (`modifies_files=True`, blocked in `read-only` and `--docker`) and adds subprocess/bridge complexity that isn't justified for simple 1–2 tool queries. Making `"progressive"` the default gives safe, granular `readOnlyHint` enforcement everywhere out of the box, while `"code_mode"` remains one flag away for heavy batching.

3. **Why `deferred` tool registration exists (`ToolRegistry`)**
   - Under `mcp_mode="code_mode"`, `mcp_call` is registered with `deferred=True`: hidden from `to_openai_schemas()` and `to_system_prompt_snippet()`, yet still dispatchable through `ToolRegistry.dispatch()` over `_ToolBridgeServer`.
   - Routing `code_mode` through `ToolRegistry.dispatch()` rather than calling Python objects directly guarantees `PRE_TOOL`/`POST_TOOL` hooks, `GuardedEnvironment` confirmations, and output spillover apply identically across direct, progressive, and scripted calls.

4. **Why `code_mode` uses a loopback host bridge instead of a Wasm/V8 isolate**
   - Capability-isolated runtimes (V8 isolates, Pyodide Wasm, Deno) require non-stdlib runtimes. Under the zero-dependency rule, `core/code_mode.py` runs `[sys.executable, "-c", ...]` with an allowlisted `os.environ` (stripping parent API keys/tokens) and a per-run `secrets.token_urlsafe(32)` bearer token on `127.0.0.1` — explicitly treating host `code_mode` under the same trust model as `bash` rather than pretending it is a VM sandbox.
   - True capability-sandboxed `code_mode` (or dependency-bearing plugins) belongs in external isolated plugins (tracked in [Issue #43](https://github.com/Kagandi/microharness/issues/43)).

5. **KV-cache vs. eager observation pruning**
   - Ranked `mcp_search` (stopword-filtered token scoring, `$schema` stripped, compact JSON) keeps schema lookup small (~3 KB instead of 29 KB fallback dumps).
   - Once a tool result enters `Memory`, `microharness` intentionally avoids mutating earlier turns before the 80% compaction threshold (`trigger_ratio = 0.80`) so provider KV prefix caching stays intact across turns (yielding 80%+ cached prompt tokens), collapsing stale reasoning and old tool outputs together cleanly at compaction time.

---

## CLI & Python Usage

```bash
# Default progressive disclosure using ~/.microharness/config.json
uv run microharness "List open issues using GitHub MCP"

# Trust repo-local .microharness/config.json MCP servers
uv run microharness --trust-project-tools "Query project MCP"

# Override exposure mode (direct or code_mode)
uv run microharness --mcp-mode direct "Run a direct MCP tool"
uv run microharness --mcp-mode code_mode "Batch and summarize MCP results"

# Disable all MCP connections for a run
uv run microharness --no-mcp "Work strictly offline"
```

```python
from microharness import Harness

harness = Harness(
    model=my_model,
    workspace_dir=".",
    mcp_mode="progressive",  # "progressive" | "direct" | "code_mode"
    mcp_servers={
        "memory": {"url": "http://127.0.0.1:8000/sse"},
    },
    # Or supply your own custom core.protocols.ToolProvider instances:
    # tool_providers=[my_custom_provider],
)
```

---

## Security and Environment Boundaries

- **Project/preset trust**: Non-global MCP entries (`project`, `preset`, `path`) are skipped with a warning unless `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`) is set.
- **Permission modes**:
  - `read-only` (and `read_only=True` subagents): blocks `code_mode` and any MCP tool where `annotations.readOnlyHint` is not `true` (`mcp_search` and `readOnlyHint: true` tools remain allowed).
  - `ask`: prompts for confirmation before running `code_mode` or any MCP tool without `readOnlyHint: true`.
- **Network / Sandbox / Docker**:
  - `--no-network-tools` (or `--docker-network none`) skips `http` / `sse` MCP servers.
  - `--sandbox` isolates the working directory only (`bash` and `code_mode` still run on the host; use `--docker` for OS/filesystem/network sandboxing). `code_mode` strips inherited host secrets from `os.environ` (`API_KEY`/`TOKEN` etc. stay invisible to scripts while bridged tools still run in parent), but is not a capability-isolated VM sandbox.
  - `--sandbox` skips host `stdio` servers unless `"allow_in_sandbox": true`.
  - `--docker` skips host `stdio` and host `http` / `sse` servers (unless `"allow_in_sandbox": true`), disables `code_mode`, and automatically downgrades `mcp_mode="code_mode"` to `"progressive"`.
- **Subagents**: `explore` and `reviewer` keep their minimal local tool allowlist; `worker` inherits active MCP tools (never `code_mode`, which is blocked in child subagents so child tool allowlists cannot be bypassed).
