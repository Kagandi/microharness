# Architecture & Internals

This page covers the internal subsystems inside `core/` that form the harness chassis around `AgentLoop`.

---

## 1. The Agent Loop (`core/loop.py`)

`AgentLoop` implements a minimal (~40 LOC of core logic) **Thought → Action → Observation** cycle:

1. Build messages from `Memory` (applying proactive compaction when needed).
2. Call `Model.generate(messages, tool_schemas)`.
3. Partition returned `ToolCall` items into ordered execution batches and dispatch them through `ToolRegistry.dispatch(...)`, preserving exact tool-call/result ordering in `Memory` and `StepTrace`:
   - Contiguous runs of `parallel_safe=True` tools run concurrently in a bounded `ThreadPoolExecutor` (`max_parallel_tool_workers`, default `4` in `core/defaults.json`).
   - Contiguous runs of `edit_file` / `write_file` whose resolved workspace target paths are strictly disjoint (no duplicates or ancestor/descendant overlap) also execute concurrently unless the environment is in interactive `ask` confirmation mode (which serializes prompting tools to prevent confirmation races).
   - Non-parallel tools (`bash`, `finish`, etc.), overlapping write targets, and unresolvable paths act as strict sequential ordering barriers.
   - Cooperative cancellation (`cancel_probe`) is checked before launching each batch and before dispatching queued tasks inside worker threads so pending calls abort cleanly.
4. Append tool outputs to `Memory` and continue until the model returns a final response with no tool calls (or calls `finish` when `require_finish_tool=True`).

`AgentLoop` knows nothing about Docker, benchmarks, configuration cascades, or UI frontends.

---

## 2. Environments, Sandboxing & Permissions (`core/environment.py`)

`microharness` isolates execution through the `Environment` abstraction:

- **In-Place Workspace** (default): Operates directly on `workspace_dir` while preventing path traversal outside the repository (except authorized read-only global directories such as `~/.microharness/skills/`).
- **Disposable Sandbox (`--sandbox`)**: Copies the project into an isolated run directory under `~/.microharness/runs/<run_id>/` while still discovering project `.microharness/` settings cleanly.
- **Docker Container (`--docker`)**: Hybrid I/O mounts the workspace at `/workspace`—file reads/writes/edits occur directly on the host with zero latency while `bash` runs inside an isolated Linux container (`docker exec`) with optional `--docker-network`, `--docker-memory`, `--docker-cpus`, and `--docker-pids-limit` bounds, plus automatic container teardown.
- **Permission Guardrails (`GuardedEnvironment`)**:
  - `auto` (default): Executes workspace tools automatically.
  - `ask`: Prompts before mutating tools (`bash`, `write_file`, `edit_file`, `code_mode`, non-read-only MCP tools).
  - `read-only` (alias `ro`): Blocks all file-modifying tools, `bash`, and `code_mode`.

---

## 3. Built-in Tools, Editing & Log Spillover (`core/tools.py`, `core/editing.py`)

| Tool | `parallel_safe` | `modifies_files` | Purpose |
| :--- | :---: | :---: | :--- |
| `bash` | `false` | `true` | Execute shell commands with combined stdout/stderr and configurable timeout |
| `read_file` | `true` | `false` | Read file contents with optional line ranges |
| `write_file` | `false` | `true` | Create or overwrite files |
| `edit_file` | `false` | `true` | Atomic multi-hunk `edits: [{old_str, new_str}, ...]` replacement with all-or-nothing rollback |
| `grep` | `true` | `false` | Fast `.gitignore`-aware regex/text search with `max_grep_file_bytes` `stat()` cap, leading-chunk NUL binary detection, and `include_ignored` escape hatch (enabled by default in `explore`/`reviewer` or via `--inspection-tools`) |
| `glob` | `true` | `false` | `.gitignore`-aware pattern file matching with `{a,b}` brace expansion and `include_ignored` escape hatch |
| `git_read` | `true` | `false` | Read-only git inspection (`status`, `diff`, `log`, `show`) |
| `finish` | `false` | `false` | Explicit completion signal when `require_finish_tool=True` |

### Massive Output Truncation & Spillover

When a tool output exceeds `max_tool_tokens` (default `8000` in `core/defaults.json`):

1. `ToolRegistry` keeps the **head + tail** within budget (`1/3` head + `2/3` tail).
2. The complete raw output is spilled to `~/.microharness/runs/<run_id>/logs/` so the project workspace stays clean.
3. The model receives the exact spilled log path so it can inspect specific line ranges with `read_file` on demand.

### Tool Schema Minimalism (`edit_file`, `--no-tool-docs`, `--inspection-tools`)

Tool schemas directly shape model behavior and prompt cost:

- **Focused `edit_file(path, edits)` schema:** Retaining legacy optional `old_str`/`new_str` fields caused `hy4-flash` to emit `0/116` multi-hunk calls on `koota`; requiring `edits=[...]` flipped adoption to `50%` (`26/52` calls), cutting `edit_file` calls by `55.2%` and total steps by `35.9%`.
- **Lean main-agent loop:** Keeping `grep`, `glob`, and `git_read` opt-in on `bash`-capable main agents (`--inspection-tools`) while omitting redundant prose tool manuals (`--no-tool-docs`) reduced `Mini-SWE` prompt tokens by `59.6%` (`227,974 -> 92,155`).
- **KV-cache-stable deferred tool dispatch (`tool_search` + `tool_call`):** Whenever discoverable deferred plugin tools exist, `Harness` (and child subagent registries) register both `tool_search` and `tool_call` upfront. Under `"tool_search_keep_schemas_static": true` (default in `core/defaults.json`), `tool_search` returns matching schemas without mutating `ToolRegistry.to_openai_schemas()`, and `tool_call(name, arguments)` transparently forwards through `ToolRegistry.dispatch()`—preserving exact `[tools, system, messages]` KV-cache prefix stability across turns while retaining single-pass `PRE_TOOL`/`POST_TOOL` hooks, `confirm_action` (`ask`/`read-only`), `modifies_files` / `terminates_loop` / `parallel_safe` handling in `AgentLoop`, `format_tool_output` spillover, and image propagation. Opt-in dynamic schema activation remains available via `tool_search(..., activate=true)` or `"tool_search_keep_schemas_static": false`.

---

## 4. KV-Cache-Friendly Two-Tier Memory Compaction (`core/memory.py`, `core/protocols.py`)

`Memory` tracks estimated and provider-reported `prompt_tokens` against the active model's context window:

- **Immutable Prefix Until 80% (`trigger_ratio = 0.80`)**: Earlier turns are **never mutated** before the compaction threshold. Keeping the prefix byte-identical preserves provider KV prefix caching across turns (routinely yielding 80%+ cached prompt tokens).
- **Tier 1 Soft-Prune First**: When utilization crosses `trigger_ratio` (`0.80`), `Memory` first strips stale `<think>...</think>` / `<thinking>...</thinking>` blocks and reasoning `extra_fields` from older assistant turns and replaces large tool outputs (`>= compaction_soft_prune_min_chars`, default `800` in `core/defaults.json`) outside the recent working window (`keep_recent_turns = 4`) with compact tombstones preserving spilled `raw_log_path` pointers and prominent error lines. Assistant plans, file analyses, and tool-call structure stay intact; if usage drops to or below `compaction_target_ratio` (default `0.65`), compaction stops at Tier 1 without collapsing history.
- **Tier 2 Middle Collapse & Pluggable `Compactor`**: Only when Tier 1 does not reduce usage to `compaction_target_ratio` (or on forced `/compact`) does `Memory` collapse middle turns via its configured `Compactor` protocol implementation (defaulting to deterministic, zero-dependency `HeuristicCompactor`—`<1ms`, `$0`, preserving file paths, actions, log pointers, findings, and errors—or an optional caller-supplied / LLM-assisted compactor passed via `Memory(..., compactor=...)` or `Harness(..., compactor=...)`). When escalating from Tier 1 to Tier 2, original un-tombstoned tool outputs are passed to `Compactor.compact(...)` for full-fidelity summarization.
- **Role-Boundary Hygiene**: Inserting a Tier 2 compaction summary right after `[system, initial_user]` avoids consecutive `user` or consecutive `assistant` messages across strict OpenAI-compatible, Mistral, and Anthropic chat APIs (inserting a lightweight assistant bridge before a `user` summary when followed by assistant/empty turns, or emitting an `assistant` summary when sandwiched between `user` turns) without mutating the immutable initial prompt prefix or breaking post-compaction cache stability.
- **Multimodal Image Budget & Compaction Safety**: Multimodal `Message` parts (`image_url` data URIs / HTTP URLs) are estimated using `image_token_estimate` (`1024` tokens per image in `core/defaults.json`) rather than raw base64 string length, and both compaction tombstones/summaries and `Tracer` exports (`trace.json`, `trajectory.jsonl`, `trace.md`) redact base64 payloads down to concise `[image: <mime>, <size>]` metadata.

---

## 5. Prompt Caching Economics (`5m` vs `1h` vs `off`)

Prompt cache strategies are configured declaratively per provider in [`core/providers.json`](https://github.com/Kagandi/microharness/blob/main/core/providers.json) (`anthropic_block`, `gateway_auto`, `openai_breakpoint`, `implicit`, `none`):

- **`5m`** *(default)*: Standard ephemeral cache TTL—ideal for interactive sessions and fast agent loops.
- **`1h`**: Extended cache TTL—useful when human think-time or long benchmark pauses exceed 5 minutes.
- **`off`**: Disables explicit cache breakpoints.

Switch live during a session with `/cache [5m|1h|off]` or at startup via `--cache-ttl`.

- **Break-Even Math (`5m` vs. `1h`):** An extended `1h` cache write costs a `0.75x` upfront premium over `5m` (`2.00x - 1.25x` base input rate), while a cached keep-alive ping (`max_tokens=1`) costs `0.10x`. Dividing `0.75 / 0.10 = 7.5 pings` means periodic `5m` heartbeats stay cheaper than switching to `1h` for up to `7–8` intervals (~`34–35` minutes of continuous pauses).
- **Gateway Replicas & Subagent Wait Latency:** Even with a 100% byte-identical prompt prefix, multi-replica API gateways can drop cache hits across replicas compared to direct single-replica endpoints (`64.9%` vs. `86.0%–99.0%`). Likewise, synchronous subagent or command waits longer than 5 minutes will evict the parent's `5m` KV cache before the next parent step.

---

## 6. Lifecycle Hooks (`core/hooks.py`)

`HookRegistry` fires structured events across every turn and step:

`pre_turn` → `pre_step` → `pre_tool` → `post_tool` → `post_step` → `post_turn`

Three built-in hooks are registered automatically (disable via `disabled_hooks` or `include_default_hooks=False`):

1. **`python_syntax_diagnostics`** *(alias `syntax_diagnostics`)*: Runs zero-cost in-process stdlib syntax validators after `write_file` / `edit_file` edits—`.py` (`ast.parse`), `.json` (`json.loads`), and `.toml` (`tomllib.loads`), declared in `core/defaults.json` under `syntax_diagnostics_builtin_validators`—plus optional declarative fast external checkers (`syntax_diagnostics_external_checkers`, e.g., `gofmt -e {path} >/dev/null` for `.go`) when the checker binary is present in the active `Environment` (host or Docker container). Missing binaries no-op gracefully, outputs and runtimes are bounded by `max_hook_output_chars` and `hook_command_timeout`, and syntax errors feed immediately back to the agent under `[Post-edit diagnostics]`.
2. **`doom_loop_detection`**: Detects repeated identical failing tool-call cycles (`doom_loop_threshold = 3`), SHA-256 edit oscillation, and normalized error-signature thrashing across intervening edits (`doom_loop_thrash_threshold = 4`, resetting when verification passes or the error changes) and nudges or stops runaway loops (`DOOM_LOOP`). If an execution container stops running (`env.is_running == False`, verified via `docker inspect` when `DockerEnvironment` encounters daemon/container errors), `AgentLoop` and `run_steps` short-circuit immediately with `ENVIRONMENT_ERROR` (`"environment_error"`) instead of retrying failing commands into `DOOM_LOOP`, allowing benchmark `--resume` to retry interrupted tasks.
3. **`review_loop_guard`**: Caps successful review subagent passes per genuine user turn (`review_loop_max_per_turn = 2`, `review_loop_agents = ["reviewer", "review-fix"]`) and resets automatically on `pre_turn` and new genuine user turns in `Memory`.

An optional built-in **`finish_verification_gate`** (`finish_verification_gate = true` / `--finish-gate` / `hooks` config) tracks modified files across `POST_TOOL` and blocks `finish` (`PRE_TOOL`, bounded by `finish_gate_max_blocks = 1`) whenever files were edited after the last passing check or the most recent verification check failed. When `verify_command_pattern` is unset, pure VCS/inspection/cleanup `bash` commands (such as `git status`, `git add && git commit`, `ls`, or `grep`) are ignored so post-edit housekeeping does not clear unverified state or falsely trigger a verification failure. Verification `bash` commands whose exit code may be masked (pipelines without `set -o pipefail`, such as `pytest | tail -20`, or pipelines followed by `;`, `||`, or newline) also keep `dirty_files` uncleared until an unmasked passing check runs. When `finish_gate_require_unfiltered = true` (CLI `--finish-gate-require-unfiltered`, hook spec `require_unfiltered: true`, or presets such as `skilled-solo`), passing filtered/subset test runs matching `finish_gate_filter_rules` in `core/defaults.json` (e.g., `pytest -k` / `::` / `--lf`, `go test -run`, `python -m unittest <single_test>` / `-k`, `stestr run <regex>` / `stestr last`, `cargo test <filter>`, `jest -t` / `vitest -t`, including wrapper invocations like `uv run`, `npx`, and `python -m`, with shell redirections like `2>&1` stripped) keep `dirty_files` uncleared, record `last_verify_filtered`, and instruct the agent to run an unfiltered suite or package check before `finish`.

An optional **`finish_review_gate`** (`finish_review_gate = true` / `--finish-review-gate` / `hooks` config) complements the verification gate: on `PRE_TOOL("finish")` only — never on `max_steps`, `doom_loop`, timeouts, or other harness-driven stops — it blocks `finish` once per edit cycle (bounded by `finish_review_gate_max_blocks = 1`, reset by a successful review) until a `subagent(agent="review-fix")` call succeeds after the latest edits, detected via `POST_TOOL` state plus a digest of the workspace `git diff`. The block message includes the genuine user instructions from the loop `Memory` verbatim (autonomous runs: the single task message; interactive sessions: all genuine user turns in order, excluding harness nudges/compaction summaries; bounded by `finish_review_gate_max_task_chars`), and `review-fix` then runs in a clean `Memory` with file, `bash`, and `git_read` tools, writes and runs adversarial tests, and fixes confirmed gaps in place. A failed subagent call does not satisfy the gate, and edit-free runs are never blocked.

Command hooks and Python hook objects can also be configured in `config.json` (project command hooks require `--trust-project-tools`).

---

## 7. Checkpoints (`/undo`) & Tracing (`core/checkpoints.py`, `core/tracer.py`)

- **Pre-Turn Checkpoints**: Before each interactive turn, `CheckpointManager` captures lightweight workspace state (via isolated `git write-tree` with a temporary `GIT_INDEX_FILE` in git repos, or scoped file backups outside git). Running `/undo` reverts workspace edits and memory to the pre-turn checkpoint without touching `HEAD` or git branches.
- **Session Tracing & O(1) Sidecar Index**: Every run writes machine-readable `trace.json`, human-readable `trace.md`, append-only `trajectory.jsonl`, `patch.diff` (in git repos), and a lightweight `<run_dir>/meta.json` sidecar (<1 KB, written atomically via temp file + `os.replace` on run start, step/title/model updates, resume/fork, and finalization with `schema_version`, `task_id`, `workspace`, `model`, `title`, `started_at`, `updated_at`, `step_count`, `finish_reason`, and optional `passed`) inside `~/.microharness/runs/<run_id>/`. Session discovery (`_describe_session()` / `find_recent_sessions()` used by `/resume` and ACP `session/list`) prefers `meta.json` directly without opening `trace.json` or `trajectory.jsonl`, transparently falling back to `trace.json` / `trajectory.jsonl` for legacy or corrupt sidecars.

---

## 8. CLI Architecture (`main.py`, `core/cli/`, `benchmarks/cli.py`)

`main.py` serves as the slim top-level CLI entrypoint (`microharness = "main:main"`), handling top-level argument parsing, `CliContext` assembly, model resolution, single-task `--batch` execution, and interactive TUI launch while routing domain subcommands to dedicated modules:

- **`core/cli/context.py`**: Shared `CliContext` dataclass, plugin model loader (`load_cli_model_plugins`), and run summary formatting (`print_run_summary`).
- **`core/cli/auth.py`**: `microharness auth` (`login`, `list`, `logout`) credential management CLI (`run_auth_cli`).
- **`core/cli/plugin.py`**: `microharness plugin` (`install`, `list`, `enable`, `disable`, `update`, `remove`) lifecycle CLI (`run_plugin_cli`).
- **`core/cli/acp.py`**: `microharness acp` / `--acp` JSON-RPC 2.0 stdio server entrypoint (`run_acp_cli`, `serve_acp`).
- **`benchmarks/cli.py`**: Benchmark suite dispatch (`dispatch_benchmark`, `BENCHMARK_RUNNERS`, built-in demos, Mini-SWE, Compaction-Stress, MCP-Mode, DeepSWE-mini) and `microharness experiments` (`backfill`, `list`, `export`) CLI (`run_experiments_cli`).

---

## 9. Modular Harness Architecture (`core/harness/`)

`Harness` is structured as a modular subpackage behind a backwards-compatible `core/harness/__init__.py` facade (`from core.harness import Harness, ...`):

- **`core/harness/orchestrator.py`**: Thin `Harness` chassis coordinating 3-stage configuration/plugin/hook initialization, `Environment` creation, `_setup_run`, and one-shot `run()` batch execution.
- **`core/harness/models.py`**: `ModelSessionManager` handling model resolution, dynamic `/model` hot-switching, subagent model construction, per-model context-window caps, prompt-cache/reasoning toggles, and provider credential `login`/`logout`/OAuth flows.
- **`core/harness/tools.py`**: `ToolBootstrapper` handling plugin discovery, declarative skill/subagent/command/tool loading, two-pass `ToolProvider` lifecycle management, `CodeModeToolProvider` startup/teardown, and `ToolRegistry` assembly.
- **`core/harness/checkpoint.py`**: Checkpoint replay execution orchestration (`run_from_checkpoint`, `resolve_checkpoint_subagent_tool`), delegating pure task, memory-restoration, finish-reason, and lineage-metadata helpers to `core/checkpoint_replay.py`.
- **`core/harness/interactive.py`**: Interactive `CommandRouter` wiring, TUI state hydration, resumed-session transcript replay, and full-screen TUI lifecycle (`run_tui_session`).
