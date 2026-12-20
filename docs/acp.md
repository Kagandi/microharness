# Agent Client Protocol (ACP)

`microharness` includes a zero-dependency **Agent Client Protocol (ACP)** server (`core/acp/`: `rpc.py`, `env.py`, `session.py`, `server.py`, and `__init__.py` facade) speaking newline-delimited **JSON-RPC 2.0 over `stdio`**. Editors and orchestrators such as Zed, JetBrains IDEs, and T3 Code can launch `microharness` as a headless coding agent backend while keeping [`AgentLoop`](https://github.com/Kagandi/microharness/blob/main/core/loop.py) completely protocol-agnostic.

---

## Launching the ACP Server

Run `microharness acp` (or pass `--acp`):

```bash
# Default workspace & configured provider/model
uv run microharness acp

# Explicit provider, model, and interactive permission prompts
uv run microharness acp --provider openrouter --model anthropic/claude-5.5-sonnet --permission-mode ask

# Sandboxed / offline-hardened ACP backend
uv run microharness acp --sandbox --no-network-tools --no-mcp
```

### Stream Separation (`stdout` vs. `stderr`)

- **`stdout`** is reserved strictly for newline-delimited JSON-RPC 2.0 responses, notifications, and server-to-client requests.
- **`stderr`** receives all diagnostic logs, warnings, model connection banners, and plugin notices (`sys.stdout` is redirected to `sys.stderr` before CLI/model/harness setup).

---

## Setting Up in T3 Code & Other ACP Clients

### Option 1: Global CLI Install *(Recommended)*

Install `microharness` once so ACP clients can launch it from any workspace directory without `uv run` environment-resolution overhead:

```bash
# From PyPI (once released)
uv tool install microharness

# Or track a local git checkout cleanly
uv tool install --editable /path/to/microharness
```

Ensure global credentials and default model configuration exist in `~/.microharness/auth.json` and `~/.microharness/config.json`:

```bash
microharness auth login openrouter   # or google-ai-studio / openai / etc.
```

In **T3 Code** (**Local command**):

- **Executable:** `/Users/<you>/.local/bin/microharness` *(use the full path from `which microharness`, since desktop apps may not inherit shell `PATH`)*
- **Arguments** *(one argument per row)*:
  - `acp`
  - *(Optional)* `--permission-mode` and `ask` to route mutating tool approvals to T3 Code cards
  - *(Optional)* `--no-mcp` to skip connecting configured MCP servers during `session/new` for faster session startup

### Option 2: Direct from a Local Checkout (`uv run`)

If you prefer running directly from the repository without `uv tool install`, always pass `--directory` so `uv` resolves the `microharness` project regardless of the ACP client's working directory:

- **Executable:** `/path/to/uv` *(e.g., `/Users/<you>/.local/bin/uv`)*
- **Arguments:**
  - `run`
  - `--directory`
  - `/path/to/microharness`
  - `microharness`
  - `acp`

!!! warning "Avoid bare `uv run microharness acp` in ACP clients"
    Passing `uv` + `["run", "microharness", "acp"]` without `--directory` causes test sessions and external workspaces to fail (*"The ACP agent could not create a test session"*) because `uv run` looks for `pyproject.toml` in the client's working directory instead of the `microharness` checkout. Calling the installed `microharness` binary directly also avoids `uv run` startup checks.

---

## Supported Protocol Surface (ACP v1)

### Lifecycle & Session Methods

| Method | Direction | Behavior |
| :--- | :--- | :--- |
| `initialize` | Client → Agent | Negotiates `protocolVersion` (`1`), returns `agentInfo` (`microharness`, package version) and `agentCapabilities` (`loadSession`, `sessionCapabilities.close`, `sessionCapabilities.fork`, `sessionCapabilities.list`, `promptCapabilities.image`, `promptCapabilities.embeddedContext`, `mcpCapabilities.http/sse`). |
| `session/new` | Client → Agent | Validates an absolute workspace `cwd`, sanitizes client-supplied `mcpServers`, initializes an isolated `Harness` + `AgentLoop` session returning `{sessionId, models, modes, configOptions}`, and emits initial `available_commands_update` and `usage_update` notifications. |
| `session/load` | Client → Agent | Resumes a persisted session from `runs_dir` (retaining `sessionId` in the loaded run's `task_id` and `x-session-id` affinity, tail-reading oversized `trajectory.jsonl` / trace headers via `load_session`, scanning up to `acp_session_scan_limit` runs), replays text (including `finish` tool summaries), image, and tool call history (preserving recorded tool `exitCode` status and resolved `locations`) via `session/update`, emits `available_commands_update` + `usage_update`, and returns `{models, modes, configOptions}`. |
| `session/list` | Client → Agent | Lists active and persisted sessions (supporting optional `cwd` workspace filtering and `cursor` pagination, reading persisted runs via their lightweight `meta.json` sidecars without opening `trace.json` / `trajectory.jsonl` and falling back cleanly for legacy runs) with `sessionId`, `cwd`, `title`, and ISO-8601 `updatedAt`. |
| `session/fork` | Client → Agent | Forks an idle active session (optionally sliced at a recorded `checkpointId` and inheriting active model/mode/effort/cache settings) or a persisted session from `runs_dir` into an isolated new `sessionId`, returning `{sessionId, models, modes, configOptions}` and emitting `available_commands_update`, `usage_update`, and `session_info_update`. |
| `session/set_config_option` | Client → Agent | Dynamically switches session `model`, `thought_level` (adapted to the active model's `reasoning_format`: full `off`..`max` for `openrouter`/`gateway`, `off`..`high` for `standard`/`explicit_none`, omitted for `none`), `mode` (`auto`, `ask`, `read-only`), or `cache_ttl` (adapted to `cache_strategy`: `5m`/`1h`/`off` for `anthropic_block`, `5m`/`off` for `gateway_auto`/`openai_breakpoint`/`implicit`, omitted for `none`) and emits `config_option_update` (plus `usage_update` on model switches; legacy `session/set_model` and `session/set_mode` are also supported). |
| `session/prompt` | Client → Agent | Maps `text`, `image` (base64 `data` / `mimeType` or HTTP/data `uri`), `resource`, and `resource_link` prompt blocks into `Message` content, dispatches built-in slash commands (`/compact`, `/undo`, `/status`, `/new`) and custom commands / skills (`/skill`, `/agent`, `/<command>`), allows complete answers, questions, and async waits to finish naturally (`require_finish_tool=False` by default in `microharness acp`) while recovering clearly incomplete no-tool turns (`runaway_abort`, `finish_reason="length"`, empty responses, or short trailing-colon narration up to `max_turn_nudges`), enforces `finish`-tool continuation nudges when `require_finish_tool=True`, streams live `session/update` notifications on a worker thread, and returns `{stopReason, usage?}` (`end_turn`, `cancelled`, `max_turn_requests`, or `refusal`, plus per-turn `inputTokens`, `outputTokens`, `totalTokens`, and optional `cachedReadTokens` when reported). |
| `session/cancel` | Client → Agent *(Notification)* | Triggers immediate mid-turn cancellation across in-flight `HttpChatModel` requests (`core/http_transport.py`, including DNS/connect/TLS/TTFB/SSE and retry backoff), `AgentLoop` tool batches, local `Environment.execute_bash` subprocess groups and `DockerEnvironment.execute_bash` containers (`signal_exec`, `cancel_poll_interval`), `McpToolProvider` stdio/SSE calls (`mcp_cancel_poll_interval`), and pending reverse client RPCs, drops incomplete tool turns cleanly via `Memory.drop_incomplete_tool_turn()`, emits `usage_update`, and resolves the active `session/prompt` with `stopReason: "cancelled"`. |
| `session/close` | Client → Agent | Cancels any active turn on the session, tears down `ToolProvider`s and `Environment`, and finalizes `trace.json` / `trace.md`. |

### Live Streaming (`session/update`)

- **`available_commands_update`**: Emitted when a session is created, loaded, or forked, advertising built-in ACP commands (`compact`, `undo`, `status`, `new`, `skill`, `agent`) alongside discovered project/global commands and skills.
- **`session_info_update`**: Emitted when a session's `title` is derived on the first turn, cleared via `/new`, or created via `session/fork`, carrying `title` and ISO-8601 `updatedAt`.
- **`agent_thought_chunk`**: Emitted from `StreamingModel` `STREAM_REASONING` deltas (or non-streaming assistant reasoning fields).
- **`agent_message_chunk`**: Emitted from `StreamingModel` `STREAM_TEXT` deltas (or non-streaming assistant content), and preserves distinct `finish` tool summaries even when a step also streamed a short lead-in.
- **`tool_call` / `tool_call_update`**: Emitted via `PRE_TOOL` / `POST_TOOL` hooks with `core/tracer.py` action titles, ACP `kind` (`read`, `edit`, `search`, `execute`, `think`, `fetch`, `other`), workspace-resolved `locations`, `rawInput`, `rawOutput`, `status` (`pending` → `in_progress` → `completed` / `failed`), structured `diff` content blocks (`path`, `oldText`, `newText`) on successful `edit_file` / `write_file` calls, live `terminal` content blocks (`terminalId`) when delegating `bash` to client terminals, and live `SubagentTool.on_step` action summaries (`↳ [agent] ...`) streamed onto the active parent `subagent` `toolCallId` (`status: "in_progress"`).
- **`usage_update`**: Emitted on session start/load, after each step, on cancellation rollback, and when switching models with calibrated active context occupancy (`used`), the active model's context window capacity (`size`), and optional gateway-reported cumulative USD `cost` (`{"amount": ..., "currency": "USD"}`, preserved across model switches and including subagent cost rollups).

---

## Permissions, Client Callbacks & Security Guards

### `session/request_permission` (`--permission-mode ask`)

When running with `--permission-mode ask`, `GuardedEnvironment.confirm_action` issues a bidirectional `session/request_permission` request to the client with four options (`allow_once`, `allow_always`, `reject_once`, `reject_always`).

- `allow_always` and `reject_always` are cached per action within the session.
- Denials, `cancelled` outcomes, timeouts, malformed responses, and `stdin` disconnects **fail closed**.

### Client `fs/*` & `terminal/*` Delegation

When the client advertises `clientCapabilities.fs.readTextFile`, `clientCapabilities.fs.writeTextFile`, or `clientCapabilities.terminal` (and neither `--sandbox` nor `--docker` is active):

- `AcpClientEnvironment` delegates workspace file reads/writes (`fs/read_text_file`, `fs/write_text_file`) and shell execution (`terminal/create` with `command: "/bin/bash", args: ["-c", ...]` and `/bin/sh` fallback on `-32002` resource-not-found, `terminal/wait_for_exit`, `terminal/output`, `terminal/kill`, `terminal/release`) to the client.
- `Environment.resolve_read_path` / `resolve_path` path-traversal checks and `GuardedEnvironment` (`read-only` / `ask`) checks still execute **before** any client callback is issued, and reads outside the workspace (such as spilled logs or `~/.microharness/skills/`) stay local.

### Client-Supplied `mcpServers` Trust Boundary

`sanitize_acp_mcp_servers` validates `mcpServers` passed in `session/new` / `session/load`:

- Rejects reserved internal bypass keys (`scope`, `allow_in_sandbox`, `sandbox`, `required`) and `env:` / `bearer env:` secret indirections.
- Validates `http`/`https` URLs and stdio `command`/`args`/`env` schemas.
- Respects `--no-mcp`, `--no-network-tools`, `--sandbox`/`--docker`, and `--trust-project-tools` (project `.microharness/config.json` servers and `.microharness/tools/*.py` remain blocked unless `--trust-project-tools` is set).

---

## Declarative Defaults

Operational ACP defaults live in [`core/defaults.json`](https://github.com/Kagandi/microharness/blob/main/core/defaults.json):

| Key | Default | Description |
| :--- | :--- | :--- |
| `acp_protocol_version` | `1` | Negotiated ACP protocol version |
| `acp_request_timeout` | `300.0` | Timeout (seconds) for server-to-client requests |
| `acp_max_steps_per_turn` | `500` | Default step budget per `session/prompt` turn (unified with `tui_max_steps_per_turn`) |
| `acp_max_sessions` | `32` | Maximum concurrent active sessions per ACP process |
| `acp_max_message_bytes` | `10485760` | Maximum incoming JSON-RPC frame size (`10 MiB`) |
| `acp_cancel_join_timeout` | `5.0` | Grace timeout (seconds) when joining worker threads on close/EOF |
| `acp_terminal_cleanup_timeout` | `2.0` | Timeout (seconds) for `terminal/kill`, `terminal/output`, and `terminal/release` cleanup RPCs |
| `acp_subagent_progress_max_lines` | `100` | Maximum child step lines retained in parent `subagent` `tool_call_update` progress |
| `acp_usage_cost_currency` | `"USD"` | Currency code attached to gateway-reported `usage_update.cost` payloads |
| `acp_session_list_limit` | `50` | Page size returned per `session/list` response |
| `acp_session_scan_limit` | `500` | Maximum persisted sessions scanned per `session/list` call |
| `max_turn_nudges` | `3` | Maximum per-turn continuation nudges in interactive incomplete-turn guard mode |
| `incomplete_narration_max_chars` | `400` | Maximum length for trailing-colon narration detection in interactive guard mode |
| `cancel_poll_interval` | `0.05` | Poll interval (seconds) for cancellable HTTP transport (`core/http_transport.py`), retry backoff, and local/Docker `execute_bash` cancellation |
| `http_max_redirects` | `5` | Maximum HTTP `301/302/303/307/308` redirects followed by the cancellable HTTP transport |
| `http_read_chunk_bytes` | `8192` | Socket buffer size (bytes) for the cancellable HTTP transport |
