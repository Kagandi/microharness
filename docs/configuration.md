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
- `"session_affinity_header"` (declared on `"vercel"` and `"vercel-token-pass"` as `"x-session-id"` in `core/providers.json`; overridable in `config.json` or set to `""` to disable) sends a stable per-client session identifier header whenever prompt caching is active (`cache_ttl` is `"5m"` or `"1h"`) so multi-provider gateways pin turns to the same upstream cluster for KV-cache hits.
- Explicit prompt-cache breakpoints (`"cache_max_breakpoints": 4`, `"cache_rolling_breakpoints": 2`, `"openai_breakpoint_rolling_breakpoints": 0` in `core/defaults.json`; per-provider overrides in `core/providers.json` or top-level `config.json`) control rolling conversation caching for `anthropic_block` (OpenRouter / Anthropic) and opt-in `openai_breakpoint` (Bedrock). For `anthropic_block`, `HttpChatModel` preserves the static breakpoints on `system` and `tools[-1]` and places up to `cache_rolling_breakpoints` (`2`) rolling `cache_control` markers on the most recent turn boundaries (`user`/`tool` input runs) while strictly respecting `cache_max_breakpoints` (`4`) and `cache_ttl` (`"5m"`, `"1h"`, `"off"`). For `openai_breakpoint`, `"bedrock"` defaults to `"cache_rolling_breakpoints": 0` (system-only) for shim safety and can be opted in to rolling `prompt_cache_breakpoint` markers declaratively via `providers.json` or `config.json`.
- `"provider_options"` (on `models.<alias>`, `config.json`, or `providers.json`; deep-merged in precedence order `profile < config < alias`) forwards provider-specific routing/options using the profile's `"provider_options_key"` (`"providerOptions"` on `vercel` / `vercel-token-pass` / default, `"provider"` on `openrouter`). For example, `{"gateway": {"only": ["pareto"]}}` on `vercel` (or the built-in `{"gateway": {"only": ["token-pass"]}}` on `vercel-token-pass`) or `{"only": ["anthropic"], "allow_fallbacks": false}` on `openrouter`.
- `"max_image_bytes"` (default `5242880`), `"image_token_estimate"` (default `1024`), and `"allowed_image_mime_types"` (`["image/png", "image/jpeg", "image/gif", "image/webp"]`) are declared in `core/defaults.json`.
- Two-tier memory compaction thresholds (`"trigger_ratio": 0.80`, `"compaction_target_ratio": 0.65`, `"keep_recent_turns": 4`, `"compaction_soft_prune_min_chars": 800`, `"compaction_tombstone_preview_chars": 120`, `"compaction_summary_min_chars": 400`, `"compaction_summary_max_chars": 3200`, `"compaction_summary_max_followups": 6`, `"compaction_summary_max_actions": 12`, `"compaction_summary_max_findings": 8`, `"compaction_summary_max_errors": 8`, `"compaction_summary_item_max_chars": 160` in `core/defaults.json`) control when Tier 1 soft-pruning runs, the target utilization ratio below which Tier 2 middle-collapse is skipped, and `HeuristicCompactor` summary bounds.
- `"max_cost_usd"` (default `null` in `core/defaults.json`; override via `--max-cost USD`, preset frontmatter, `Harness(..., max_cost_usd=...)`, or `Task(..., max_cost_usd=...)`) enforces a positive cumulative USD spend ceiling across both parent steps and delegated subagent runs, stopping cleanly with `finish_reason="cost_limit"` while continuing gracefully with a warning if the provider omits cost telemetry.
- `"max_completion_tokens"` (default `null` in `core/defaults.json`; override via `--max-completion-tokens N`, preset frontmatter, or `Harness(..., max_completion_tokens=...)`) emits `"max_tokens": N` on HTTP chat completion requests to bound single-step generation length.
- Parallel tool execution (`"max_parallel_tool_workers": 4` in `core/defaults.json`) bounds the `ThreadPoolExecutor` worker pool used by `AgentLoop.step()` for contiguous `parallel_safe` tool batches and contiguous disjoint-path `edit_file` / `write_file` batches (automatically serialized when paths overlap, fail resolution, or `permission_mode == "ask"` requires interactive confirmation).
- Deferred tool schema stability (`"tool_search_keep_schemas_static": true`, `"tool_search_max_results": 20` in `core/defaults.json`; override via `config.json`, `agent.md` frontmatter, or `Harness(..., tool_search_keep_schemas_static=...)`) keeps `ToolRegistry.to_openai_schemas()` static across steps by defaulting `tool_search` to inspect schemas without activation (`activate=false`) and routing invocations through the always-present `tool_call(name, arguments)` indirection tool to preserve prompt KV-cache prefixes. Set `"tool_search_keep_schemas_static": false` (or pass `activate=true` per `tool_search` call) to promote discovered tools directly into top-level schemas.
- Streaming runaway protection (`"stream_no_tool_max_chars": 16384`, `"stream_repetition_min_chars": 2048`, `"stream_repetition_window_chars": 2048`, `"stream_repetition_check_interval_chars": 512`, `"stream_repetition_max_unique_ratio": 0.5`, `"max_runaway_memory_chars": 1500`, `"max_runaway_aborts": 4` in `core/defaults.json`) aborts intra-step no-tool repetition loops early during SSE streaming, truncates runaway prose before committing to `Memory` to protect KV-cache prefixes, nudges the model to emit a tool call, and stops cleanly with `finish_reason="runaway_generation"` if repeated across steps.
- Doom-loop detection (`"doom_loop_threshold": 3`, `"doom_loop_thrash_threshold": 4`, `"doom_loop_repeat_threshold": 5`, `"doom_loop_max_nudges": 1` in `core/defaults.json`) halts repeated identical failing calls, edit oscillation, error thrashing across edits, and repeated identical succeeding no-op tool calls (matching `(name, args, exit_code, sha256(output))` such as `bash("true")` loops) with a single `[Loop guard]` nudge followed by `finish_reason="doom_loop"`.
- Multi-language post-edit syntax diagnostics (`"syntax_diagnostics_builtin_validators": {".py": "python", ".json": "json", ".toml": "toml"}`, `"syntax_diagnostics_external_checkers": {".go": {"binary": "gofmt", "command": "gofmt -e {path} >/dev/null"}}`, `"syntax_diagnostics_enable_external": true`, `"syntax_diagnostics_snippet_max_chars": 160`, bounded by `"hook_command_timeout": 10.0` and `"max_hook_output_chars": 2000` in `core/defaults.json`) validate `.py`, `.json`, and `.toml` edits in-process via Python's stdlib (`ast.parse`, `json.loads`, `tomllib.loads`) and optionally run fast external checkers when their binary is available in the active host or Docker `Environment` (gracefully no-oping when absent). Customize via a `hooks.post_tool` entry named `"python_syntax_diagnostics"` or `"syntax_diagnostics"` (`builtin_validators`, `external_checkers`, `enable_external`, `timeout`, `max_output_chars`) or disable via `disabled_hooks: ["python_syntax_diagnostics"]` (or `"syntax_diagnostics"`). Project-local custom `external_checkers` commands require `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`), matching the command-hook trust boundary.
- Per-turn review loop guard (`"review_loop_max_per_turn": 2`, `"review_loop_agents": ["reviewer", "review-fix"]` in `core/defaults.json`, hook `"review_loop_guard"`) caps successful review subagent passes per genuine user turn so a single task or turn cannot spin through 4–6× re-reviews. The counter resets automatically on `pre_turn` and whenever a new genuine user message enters `Memory` (ignoring bracket-prefixed harness nudges), so long interactive sessions can run fresh reviews across turns without hitting a session-wide limit; override `max_per_turn` / `agents` via a `hooks` spec or opt out via `disabled_hooks: ["review_loop_guard"]`.
- Session-load scalability, `meta.json` sidecar & turn caps (`"acp_max_steps_per_turn": 500`, `"tui_max_steps_per_turn": 500`, `"session_meta_filename": "meta.json"`, `"session_meta_schema_version": 1`, `"session_meta_max_bytes": 4096`, `"session_meta_title_max_chars": 120`, `"session_preview_max_chars": 60`, `"session_trace_full_read_max_bytes": 16777216`, `"session_trace_header_max_bytes": 65536`, `"session_jsonl_tail_chunk_bytes": 262144` in `core/defaults.json`) give ACP and TUI turns a unified 500-step default budget, persist a lightweight atomic `<run_dir>/meta.json` sidecar (<1 KB) for O(1) `/resume` and ACP `session/list` discovery without opening `trace.json` or `trajectory.jsonl`, and fall back to header slicing + reverse tail-reading of `trajectory.jsonl` for legacy/corrupt sidecars or oversized trace resumes.
- Search & discovery bounds (`"git_ignore_timeout": 10.0`, `"max_discovery_files": 2000`, `"max_glob_results": 200`, `"max_grep_matches": 200`, `"max_grep_context_lines": 5`, `"max_grep_file_bytes": 2097152`, `"grep_binary_sniff_bytes": 8192` in `core/defaults.json`) control `.gitignore`-aware directory pruning in `GlobTool`/`GrepTool` and `@`-file discovery (via batched `git check-ignore --stdin -z`, degrading cleanly to built-in skip lists for non-git directories and external `allowed_read_dirs` such as spill logs, with an optional `include_ignored=true` escape hatch) and bound `GrepTool` file reads by `stat()`-skipping files larger than `max_grep_file_bytes` and sniffing only the leading `grep_binary_sniff_bytes` for NUL bytes before reading the rest of a file.
- Harbor output preview limit (`"harbor_output_preview_chars": 4000` in `core/defaults.json`) bounds verifier/test output surfaced in Harbor results.
- Unfiltered finish-gate verification (`"finish_verification_gate": false`, `"finish_gate_require_unfiltered": false`, and declarative `"finish_gate_filter_rules"` in `core/defaults.json`; override via `--finish-gate` / `--finish-gate-require-unfiltered`, preset frontmatter, `hooks` spec `require_unfiltered` / `filter_rules`, or `Harness(..., finish_gate_require_unfiltered=...)`) prevents filtered/subset test runs (such as `pytest -k`, `go test -run`, `unittest <single_test>`, `stestr run <regex>` / `stestr last`, `cargo test <filter>`, or `jest -t` / `vitest -t`) from clearing `dirty_files` when `finish_gate_require_unfiltered` is enabled.
- Blind review finish gate (`"finish_review_gate": false`, `"finish_review_gate_agent": "review-fix"`, `"finish_review_gate_max_blocks": 1`, and `"finish_review_gate_max_task_chars": 8000`, `"finish_review_gate_model": null`, `"finish_review_gate_effort": null`, and `"finish_review_gate_max_cost_usd": null` in `core/defaults.json`; override via `--finish-review-gate` / `--no-finish-review-gate`, `--finish-review-gate-model`, `--finish-review-gate-effort`, `--finish-review-gate-max-cost-usd`, preset frontmatter (`finish_review_gate` / `finish_review_gate_model` / `finish_review_gate_effort` / `finish_review_gate_max_cost_usd`), a `hooks` spec (`agent` / `max_blocks` / `max_task_chars` / `model` / `effort` / `max_cost_usd`), `disabled_hooks: ["finish_review_gate"]`, or `Harness(..., finish_review_gate=...)`) blocks the `finish` tool call only — never `max_steps`, `doom_loop`, timeouts, or other harness-driven stops — until a successful `review-fix` subagent call covers the latest edits. The block message carries the genuine user instructions verbatim (bounded by `finish_review_gate_max_task_chars`; multi-turn interactive sessions contribute all genuine user turns, harness nudges excluded) so the parent can pass them to the clean-`Memory` reviewer without summarizing its own work; the configured model/effort are enforced by the `subagent` tool itself when the call omits them, so proactive/interactive review calls run cross-model even when no gate block message was ever shown; `"finish_review_gate_max_cost_usd"` additionally caps the spend of each `review-fix` pass (enforced by the `subagent` tool as a per-agent cap that binds even when no global `max_cost_usd` is set and tightens — never loosens — any remaining global budget, so a paid cross-model reviewer cannot run unbounded), subject to the same provider-cost-telemetry caveat as `max_cost_usd`; `"checkpoint_workspace_snapshot": false` in `core/defaults.json` (override via `--checkpoint-workspace-snapshot`, preset frontmatter, or `Harness(..., checkpoint_workspace_snapshot=...)`) additionally copies the exact finished workspace to `<run_dir>/workspace_snapshot/` at run end — including gitignored files `patch.diff` cannot represent — and a later `--review-from-run` or `--from-run` restores that snapshot verbatim instead of reconstructing state from the patch; after `finish_review_gate_max_blocks` nudges per edit cycle the next `finish` is allowed so a run can never deadlock. The parent must have the `subagent` tool available in its preset/config `tools` for the review to run.
- Generalized checkpoint replay defaults (`"checkpoint_replay_agent": "parent"`, `"checkpoint_replay_mid_run_workspace": "auto"`, `"checkpoint_replay_bash_apply_timeout": 120.0`, `"checkpoint_replay_continuation_prompt": "..."` in `core/defaults.json`) configure `--from-run` parent continuation vs `--subagent` delegation, mid-run `--from-step N` workspace reconstruction safety (`auto`, `replay-edits`, `end`, `base`), and container patch apply timeout.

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
