# Configuration & Extensibility

`microharness` uses cascading configuration across two scopes:

1. **Global User Baseline**: `~/.microharness/` (or `--global-dir`)
2. **Project-Local Scope**: `.microharness/` in your repository root

Project-level definitions shadow global definitions with the same identifier, while security-sensitive features (project Python tool plugins, project MCP servers, and project command hooks) remain isolated behind an explicit trust boundary.

---

## 1. Configuration Files (`config.json`)

Both `~/.microharness/config.json` and `.microharness/config.json` support **JSONC** (`//` and `#` comments).

```jsonc
{
  "default_model": "smart",
  "max_context_tokens": 64000,
  "trigger_ratio": 0.80,
  "max_tool_tokens": 8000,
  "stream": true,
  "sandbox": false,
  "models": {
    "fast": {
      "model": "gemini-2.5-flash",
      "provider": "google-ai-studio",
      "description": "Fast flash model"
    },
    "smart": {
      "model": "anthropic/claude-5.5-sonnet",
      "provider": "openrouter",
      "max_context_tokens": 200000,
      "description": "Frontier reasoning model"
    },
    "local": {
      "model": "local-model",
      "provider": "lmstudio",
      "endpoint": "http://localhost:1234/v1",
      "description": "Local offline LLM"
    }
  }
}
```

### Per-Model Context Caps

A `models` entry can specify `max_context_tokens`, and a provider profile in `providers.json` can declare `context_tokens`. Effective context window resolution follows:

1. `models.<alias>.max_context_tokens`
2. Provider profile `context_tokens`
3. Live `/models` metadata probe (when supported by the provider)
4. Global `max_context_tokens` / `max_tokens` / `context_tokens` (default `262144` in `core/defaults.json`)

Switching models dynamically with `/model` applies the new model's context cap immediately.

### Streaming, Vision & Provider Capabilities

- `"stream"` (default `true` in `core/defaults.json`; toggle via `--stream` / `--no-stream` or `Harness(..., stream=...)`) controls live Server-Sent Events (SSE) token, reasoning, and tool-call streaming.
- Provider profiles in `core/providers.json` (or `~/.microharness/providers.json`) accept `"supports_streaming"` and `"supports_stream_usage"` (both `true` by default) to disable SSE streaming or `stream_options: {"include_usage": true}` for incompatible endpoints; `HttpChatModel` also auto-falls back and latches on rejection.
- `"supports_vision"` (default `false` in `core/defaults.json`; set per provider in `core/providers.json` and overridable per `models.<alias>` or top-level `config.json`) controls whether multimodal `image_url` blocks are sent directly to the model or degraded into concise text placeholders (`[image: image/png, N KB]`) to prevent HTTP 400 rejections on text-only models.
- `"session_affinity_header"` (declared on `"vercel"` as `"x-session-id"` in `core/providers.json`; overridable in `config.json` or set to `""` to disable) sends a stable per-client session identifier header whenever prompt caching is active (`cache_ttl` is `"5m"` or `"1h"`) so multi-provider gateways pin turns to the same upstream cluster for KV-cache hits.
- `"provider_options"` (on `models.<alias>`, `config.json`, or `providers.json`; deep-merged in precedence order `profile < config < alias`) forwards provider-specific routing/options using the profile's `"provider_options_key"` (`"providerOptions"` on `vercel` / default, `"provider"` on `openrouter`). For example, `{"gateway": {"only": ["pareto"]}}` on `vercel` or `{"only": ["anthropic"], "allow_fallbacks": false}` on `openrouter`.
- `"max_image_bytes"` (default `5242880`), `"image_token_estimate"` (default `1024`), and `"allowed_image_mime_types"` (`["image/png", "image/jpeg", "image/gif", "image/webp"]`) are declared in `core/defaults.json`.
- `"max_cost_usd"` (default `null` in `core/defaults.json`; override via `--max-cost USD`, preset frontmatter, `Harness(..., max_cost_usd=...)`, or `Task(..., max_cost_usd=...)`) enforces a positive cumulative USD spend ceiling across both parent steps and delegated subagent runs, stopping cleanly with `finish_reason="cost_limit"` while continuing gracefully with a warning if the provider omits cost telemetry.
- `"max_completion_tokens"` (default `null` in `core/defaults.json`; override via `--max-completion-tokens N`, preset frontmatter, or `Harness(..., max_completion_tokens=...)`) emits `"max_tokens": N` on HTTP chat completion requests to bound single-step generation length.
- Streaming runaway protection (`"stream_no_tool_max_chars": 16384`, `"stream_repetition_min_chars": 2048`, `"stream_repetition_window_chars": 2048`, `"stream_repetition_check_interval_chars": 512`, `"stream_repetition_max_unique_ratio": 0.5`, `"max_runaway_memory_chars": 1500`, `"max_runaway_aborts": 4` in `core/defaults.json`) aborts intra-step no-tool repetition loops early during SSE streaming, truncates runaway prose before committing to `Memory` to protect KV-cache prefixes, nudges the model to emit a tool call, and stops cleanly with `finish_reason="runaway_generation"` if repeated across steps.
- Doom-loop detection (`"doom_loop_threshold": 3`, `"doom_loop_thrash_threshold": 4`, `"doom_loop_repeat_threshold": 5`, `"doom_loop_max_nudges": 1` in `core/defaults.json`) halts repeated identical failing calls, edit oscillation, error thrashing across edits, and repeated identical succeeding no-op tool calls (matching `(name, args, exit_code, sha256(output))` such as `bash("true")` loops) with a single `[Loop guard]` nudge followed by `finish_reason="doom_loop"`.
- Session-load scalability & turn caps (`"acp_max_steps_per_turn": 500`, `"tui_max_steps_per_turn": 500`, `"session_trace_full_read_max_bytes": 16777216`, `"session_trace_header_max_bytes": 65536`, `"session_jsonl_tail_chunk_bytes": 262144` in `core/defaults.json`) give ACP and TUI turns a unified 500-step default budget and load oversized traces via header slicing + reverse tail-reading of `trajectory.jsonl` instead of parsing full multi-hundred-megabyte `trace.json` files into memory.
- Task-boundary compact-handoff escalation (`"escalate_model": null`, `"escalate_reasoning_effort": null`, `"escalate_on": ["doom_loop", "max_steps_exceeded", "runaway_generation", "finish_gate_blocked"]`, `"escalate_clean_workspace": false`, `"escalate_max_handoff_diff_chars": 12000`, `"escalate_max_handoff_output_chars": 4000`, and Harbor preview limit `"harbor_output_preview_chars": 4000` in `core/defaults.json`; override escalation via `--escalate-model`, `--escalate-reasoning-effort`, `--escalate-on`, `--escalate-clean-workspace` / `--no-escalate-clean-workspace`, `--escalate-max-handoff-diff-chars`, `--escalate-max-handoff-output-chars`, preset frontmatter, or `Harness(..., escalate_*=...)`) keeps mid-loop Attempt 1 runs cache-optimal and, on matching failures (within `max_cost_usd`), launches a single fresh-`Memory` Attempt 2 seeded with the original instruction, all detected failing check headers plus bounded traceback output, a changed-files summary when the git diff truncates, and repair-focused guidance when partial edits remain in place (`escalate_clean_workspace: false`). Opt-in `"eval_failed"` (for CI/local-test repair loops, not blind held-out benchmarks), non-matching triggers (`cost_limit`, `environment_error`, `interrupted`, `rate_limited`), and passing Attempt 1 runs never escalate by default.
- Unfiltered finish-gate verification (`"finish_verification_gate": false`, `"finish_gate_require_unfiltered": false`, and declarative `"finish_gate_filter_rules"` in `core/defaults.json`; override via `--finish-gate` / `--finish-gate-require-unfiltered`, preset frontmatter, `hooks` spec `require_unfiltered` / `filter_rules`, or `Harness(..., finish_gate_require_unfiltered=...)`) prevents filtered/subset test runs (such as `pytest -k`, `go test -run`, `unittest <single_test>`, `stestr run <regex>` / `stestr last`, `cargo test <filter>`, or `jest -t` / `vitest -t`) from clearing `dirty_files` when `finish_gate_require_unfiltered` is enabled.

### Configuration Precedence

From highest priority to lowest:

1. **CLI Flags / `Harness(...)` kwargs** (`--model`, `--endpoint`, `--api-key`, `--preset`, `--sandbox`, `-d`)
2. **Environment Variables / Local `.env`** (`MODEL_ENDPOINT`, `MODEL_NAME`, `MODEL_API_KEY`, provider env keys)
3. **Global Credential Store** (`~/.microharness/auth.json`)
4. **Project Config** (`.microharness/config.json`, skipped when an active preset sets `isolated: true` or `inherit_project: false`)
5. **Agent Preset** (`~/.microharness/presets/<name>/` or `.microharness/presets/<name>/`)
6. **Global Config** (`~/.microharness/config.json`)
7. **Declarative Built-in Defaults** (`core/defaults.json`, `core/providers.json`, `MockModel`)

!!! note "Provider-scoped `model` / `default_model` fallback"
    Top-level `"model"` / `"default_model"` in `config.json` is scoped to its configured `"provider"` (and any provider pinned on that alias in `"models"`). Passing `--provider <other>` (or an explicit spec `provider`) without `--model` / `MODEL_NAME` ignores a mismatched `config.json` default model—canonicalizing provider aliases such as `vercel-ai-gateway` -> `vercel`—and falls back to `MODEL_NAME` or the target provider profile's `default_model`.

!!! note "Trust boundary for `trust_project_tools`"
    Project `.microharness/config.json` **cannot** enable `"trust_project_tools": true` on its own. Project tools, project `mcp_servers`, and project command hooks are only trusted via `--trust-project-tools` or `"trust_project_tools": true` in `~/.microharness/config.json`.

---

## 2. Cascading Instructions (`AGENTS.md`)

Provide personal preferences globally and repository rules locally:

- **Global Baseline**: `~/.microharness/AGENTS.md`
- **Project Conventions**: `.microharness/AGENTS.md` or `./AGENTS.md` in the repository root

The harness loads both in cascading order (Global baseline first, Project local second) into the system prompt.

---

## 3. Progressive Skills (`.microharness/skills/`)

Define reusable agent workflows in `~/.microharness/skills/<name>/SKILL.md` (`[global]`) or `.microharness/skills/<name>/SKILL.md` (`[project]`):

- **Skill Shadowing**: Project skills with the same name cleanly override global skills.
- **Progressive Disclosure**: Only a one-line index with scope badges is injected into the system prompt, preserving context tokens.
- **On-Demand Reading**: The agent reads the full `SKILL.md` via `read_file` when relevant, or the user can activate a skill with `/skill <name>`. Global skills are readable without breaking write sandboxing to the project workspace.

---

## 4. Custom Slash Commands (`.microharness/commands/*.md`)

Define reusable user-facing prompt templates in `~/.microharness/commands/<name>.md` or `.microharness/commands/<name>.md`:

```markdown
# Review code changes
Review the git diff or specified files: $ARGUMENTS.
Check for:
1. Correctness and edge-case logic bugs
2. Unit test coverage
3. Adherence to conventions in AGENTS.md
```

- **Invocation**: Type `/review src/auth.py` in interactive chat or pass `microharness "/review src/auth.py"`.
- **Argument Substitution**: `$ARGUMENTS` or `{args}` expands to your trailing arguments.
- **Discovery**: `/help` lists discovered commands with their `[project]` or `[global]` badges. Project commands shadow global ones.

---

## 5. Custom Tool Plugins (`.microharness/tools/*.py`)

Extend the agent with Python tools without modifying `core/`:

- **Global Tools** (`~/.microharness/tools/*.py`): Trusted and loaded automatically across all projects.
- **Project Tools** (`.microharness/tools/*.py`): Require `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`).
- **Shadowing**: Project tools override global tools with the same `name`. Overriding a built-in tool emits a warning for visibility.

### Authoring Patterns

=== "Standalone Tool Class"

    ```python
    class CalculatorTool:
        name = "calculate"
        description = "Evaluates basic math expressions safely"
        parameters = {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The math expression (e.g. '24 * 7')",
                }
            },
            "required": ["expression"],
        }

        def execute(self, expression: str) -> tuple[int, str]:
            try:
                return 0, str(eval(expression, {"__builtins__": {}}, {}))
            except Exception as exc:
                return 1, f"Error: {exc}"
    ```

=== "Environment-Aware Factory (`get_tools`)"

    ```python
    class DatabaseTool:
        name = "query_db"
        description = "Queries a project SQLite database"
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }

        def __init__(self, env=None):
            self.workspace = env.workspace_dir if env else "."

        def execute(self, query: str) -> tuple[int, str]:
            return 0, f"Queried {self.workspace}: {query}"


    def get_tools(env=None):
        return [DatabaseTool(env)]
    ```

=== "Module-Level `tools` List"

    ```python
    tools = [ToolOne(), ToolTwo()]
    ```

---

## 6. Plugin Bundles (`~/.microharness/plugins/`)

For full multi-component extensions (`provider.py`, `tools/`, `skills/`, `subagents/`, `commands/`, `hooks`, `mcp_servers`, `cli`, and isolated `uv`/`stdio` runtimes), use the [Plugin System](plugins.md) (`microharness plugin install <git-url|path>`). Enable/disable state is stored in `plugins.json` (and configurable via `"plugins"` / `"disabled_plugins"` in `config.json`).

---

## 7. Pluggable Request Auth Schemes & Structured Credentials (`~/.microharness/auth/`)

Built-in request-signing schemes in `core/auth.py` are `none`, `bearer`, `header`, and `sigv4`. Additional single-file `RequestSigner` plugins can be placed in `~/.microharness/auth/<scheme>.py` (global directory only, never project-local, loaded automatically at CLI/`Harness` startup) or exported via `PluginContribution.auth_signers`, and referenced from `providers.json` under `"auth": {"scheme": "<scheme>"}`.

Provider registry precedence merges profiles in order: `core/providers.json` (built-in) $\to$ plugin `providers` / `PluginContribution.provider_profiles` $\to$ `~/.microharness/providers.json` $\to$ `.microharness/providers.json` $\to$ inline `config.json` `"providers"`.

`~/.microharness/auth.json` stores atomic `0o600` per-provider records keyed by `"type"` (`"api_key"` or structured records such as `"oauth"` saved via `save_auth_record()` or plugin `AuthFlowProvider` login flows), and `inspect_provider_auth_statuses()` masks secrets across all record types.
