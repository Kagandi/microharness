# Interactive CLI & TUI

`microharness` ships a full-screen curses TUI (`core/tui/`, `core/tui_session.py`) and a line-oriented interactive fallback (`core/session.py`), both backed by a single shared command router (`core/interactive.py`) so slash commands behave identically across frontends.

---

## Launching Interactive Mode

```bash
# Start full-screen TUI in the current repository
uv run microharness

# Start with an initial task and stay interactive afterward
uv run microharness "Audit error handling in core/model.py"

# Resume the latest session (workspace-aware) or a specific run ID
uv run microharness --resume
uv run microharness --resume run-2026-10-03-xxxx
```

Between turns, the prompt displays your current context budget:

```text
─── Context: 1.4k / 8k (17.8%) ───
You:
```

---

## Built-in Slash Commands

All built-in slash commands execute locally with **zero model calls**:

| Command | Aliases | Purpose |
| :--- | :--- | :--- |
| `/model [name\|idx]` | `/models` | List configured models or switch active model live (Tab-autocompleted in TUI). Unrecognized names are rejected with the valid list. |
| `/reasoning [level]` | — | Inspect or switch reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`, token budget, or `off`). |
| `/cache [5m\|1h\|off]` | — | Inspect or switch prompt caching TTL on the fly. |
| `/status` | `/context` | Show context window size, message breakdown, budget usage, active preset, and cache hit rates. |
| `/compact` | — | Manually trigger memory compaction to collapse older tool observations. |
| `/undo` | — | Revert workspace changes from the last agent turn using the pre-turn checkpoint. |
| `/permissions [auto\|ask\|ro]` | `/permission`, `/mode` | Inspect or switch host execution permission mode (`auto`, `ask`, or `read-only` / `ro`). |
| `/skill [name]` | `/skills` | List discovered skills or activate a skill directly into conversation context. |
| `/agent [name] [task]` | `/agents`, `/subagent`, `/subagents` | List built-in and `.microharness/agents/*.md` subagents, inspect config, or delegate a task directly. |
| `/preset` | `/presets` | Show the active agent preset and list available presets. |
| `/plugin [subcommand]` | `/plugins` | List or manage plugins (`list`, `install`, `enable`, `disable`, `update`, `remove`). |
| `/mcp [server]` | — | Show configured MCP servers, their live status (`connected`, `skipped`, `failed`, `disabled`, `disconnected`), transport, exposure mode, and per-server tools (Tab-autocompleted in TUI). |
| `/copy [last\|code\|all]` | — | Copy the last assistant response (`last`), last fenced code block (`code`), or full conversation transcript (`all`) to the clipboard. |
| `/mouse [on\|off]` | — | Toggle TUI mouse capture (`on` for wheel scrolling + drag-to-select copy, `off` for native terminal click-and-drag selection). |
| `/resume [id\|idx]` | `/resumes` | List recent sessions for the current workspace (falling back to a full scan if needed) or resume one in-place. |
| `/login [provider]` | — | Inspect credential sources or store an API key in `~/.microharness/auth.json`. |
| `/logout [provider]` | — | Remove stored credentials for a provider from `auth.json`. |
| `/image [path\|clear]` | `/img` | Attach a local image file (`.png`, `.jpg`, `.gif`, `.webp`) for the next message, inspect queued images, or clear them. |
| `/paste` | — | Paste an image from the system clipboard (`Ctrl+V` / `Alt+V` shortcut in TUI) for the next message. |
| `/new` | `/reset` | Clear conversation history while keeping workspace files intact. |
| `/help` | — | List all built-in, custom (`.microharness/commands/*.md`), and discovered commands. |
| `/exit` | `/quit` | Finalize, save session trace (`trace.json` / `trace.md`), and exit. |

---

## `@file` Tagging, Images & TUI Features

- **`@file` & `@image` expansion**: Mentioning `@path/to/file.py` injects file text, while `@path/to/screenshot.png` (or dragging/pasting an absolute image path, `/image <path>`, `/paste`, or `Ctrl+V` / `Alt+V`) attaches validated multimodal `image_url` blocks via `core/discovery.py` and `core/types.py`.
- **Floating Tab Autocomplete**: Typing `/` or `@` in the TUI opens interactive completion for slash commands, models, providers, MCP servers, subagents, and workspace files (including workspace images labeled `[image]`); items can be navigated with `Tab`/`↑`/`↓` or clicked directly with the mouse.
- **Copying Text in the TUI**: Drag across transcript lines with the mouse to highlight and automatically copy clean text (with soft-wrapped lines rejoined and markdown/gutter chrome stripped) via the OS clipboard (`pbcopy`, `wl-copy`, `xclip`, `xsel`, `clip`) or OSC 52 fallback (`tui_osc52_max_bytes` in `core/defaults.json`); press **`Ctrl+Y`** to copy the active selection or the last assistant response; run **`/copy [last|code|all]`**; or run **`/mouse off`** anytime to disable mouse capture for native terminal selection.
- **Live SSE Streaming**: Models implementing `StreamingModel` (such as `HttpChatModel`) stream reasoning previews, assistant text tokens, and tool-call preparation live into both the TUI (`TUIState` / `TuiTurnRunner`) and CLI (`CliStreamRenderer`), falling back cleanly to blocking JSON when an endpoint rejects `stream: true` (or when `--no-stream` / `"stream": false` is configured).
- **Turn Visuals, Mouse, Scrolling & Multiline Paste**: Supports mouse and keyboard scrolling, clicking inside the input box to position the cursor, display-width-safe wrapping and clipping across transcript/thinking/status rows, terminal bracketed paste (`\x1b[?2004h`, including split markers), unbracketed multiline paste burst fallback, and `Ctrl+V` / `Alt+V` multiline paste without premature Enter submission, `Shift+Enter` / `Alt+Enter` newlines, Markdown rendering, unified `Enter`/`Tab` input behavior, live subagent child-step action lines, per-turn-capped incomplete-turn continuation recovery for real models (allowing normal answers, questions, and waits to finish without requiring `finish`), and explicit `max_steps` stop notices.

---

## Cancelling a Running Turn

Both **`Esc`** and **`Ctrl+C`** immediately cancel an active turn (status bar: `[Esc / Ctrl+C to cancel]`). In the TUI, **`Esc`** dismisses any active transcript selection or open autocomplete menu (`@file` or `/` command/subcommand menu) first without cancelling a running turn—press **`Esc`** again once dismissed to cancel the active turn:

- **In-flight HTTP requests**: Whenever an interactive cancel probe is active, `HttpChatModel` executes requests over the zero-dependency stdlib `http.client` + `selectors` transport (`core/http_transport.py`), polling `cancel_probe` every `cancel_poll_interval` (`0.05s`) across DNS resolution, TCP connect, proxy `CONNECT`, TLS handshake, waiting for HTTP headers / TTFB, body reads, SSE chunks, and retry/backoff waits—closing the socket cleanly and printing `Cancelling… aborting the active request.`
- **Tools, subprocesses & subagents**: Active local `bash` subprocess groups, Docker `execute_bash` commands (signaled in-container via `signal_exec`), stdio/SSE MCP calls, queued parallel tool calls, and child subagents abort cleanly.
- **Rollback semantics**: Cancelling mid-request leaves `Memory` unchanged; cancelling mid-tool-batch drops the incomplete assistant tool-call turn cleanly via `Memory.drop_incomplete_tool_turn()` so the session remains valid and responsive. Workspace file edits from earlier completed steps stay on disk and can be reverted explicitly with `/undo`.
