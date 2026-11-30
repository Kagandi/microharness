# Interactive CLI & TUI

`microharness` ships a full-screen curses TUI (`core/tui.py`, `core/tui_session.py`) and a line-oriented interactive fallback (`core/session.py`), both backed by a single shared command router (`core/interactive.py`) so slash commands behave identically across frontends.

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
| `/resume [id\|idx]` | `/resumes` | List recent sessions for the current workspace (falling back to a full scan if needed) or resume one in-place. |
| `/login [provider]` | — | Inspect credential sources or store an API key in `~/.microharness/auth.json`. |
| `/logout [provider]` | — | Remove stored credentials for a provider from `auth.json`. |
| `/new` | `/reset` | Clear conversation history while keeping workspace files intact. |
| `/help` | — | List all built-in, custom (`.microharness/commands/*.md`), and discovered commands. |
| `/exit` | `/quit` | Finalize, save session trace (`trace.json` / `trace.md`), and exit. |

---

## `@file` Tagging & TUI Features

- **`@file` expansion**: Mentioning `@path/to/file.py` in a user prompt expands and injects file context cleanly via `core/discovery.py`.
- **Floating Tab Autocomplete**: Typing `/` or `@` in the TUI opens interactive completion for slash commands, models, providers, subagents, and workspace files.
- **Turn Visuals & Scrolling**: Supports mouse and keyboard scrolling, Markdown rendering, unified `Enter`/`Tab` input behavior, and live subagent child-step action lines.

---

## Cancelling a Running Turn

The two cancel keys behave differently while a turn is active:

- **`Ctrl+C` (Immediate Abort)**: Aborts the active step immediately, including an in-flight model request. The incomplete tool turn is dropped cleanly and the session remains usable.
- **`Esc` (Cooperative Cancel)**: Takes effect at the next step boundary and immediately abandons retry/backoff waits (for example during rate-limit throttling), printing `Cancelling… aborting the pending model request`.

!!! info "Why `Esc` does not interrupt an active HTTP read"
    The HTTP socket timeout covers time-to-first-byte for slow reasoning models, so shortening it would break legitimate responses. Use `Ctrl+C` when you want to kill an in-flight request immediately.
