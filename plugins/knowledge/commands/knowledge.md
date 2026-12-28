Inspect, save, verify, prune, or archive cross-session repository knowledge

Handle the user's `/knowledge` request using `read_file` and the `knowledge` tool (`action`: `"search"`, `"save"`, or `"delete"`):

Request: $ARGUMENTS

Guidelines:
- `list` (or empty arguments): Call `knowledge(action="search", query="")` (set `include_archived: true` if asked) and summarize each topic's scope, status (`active`, `needs_recheck`, `stale`, `archived`), summary, readable path, and anchored paths.
- `show <slug>`: Open `.microharness/knowledge/<slug>.md` with `read_file` (or call `knowledge(action="search", query="<slug>", include_archived=true)` to find archived paths).
- `save ...`: Verify every concrete claim against the live repository first, then call `knowledge(action="save", topic=..., title=..., summary=..., content=..., paths=[...])`. Save ONLY: (1) user preferences, (2) short verified recipes for bigger solved problems, (3) resolved failures and how they were fixed, (4) infra/build/env/test quirks, or (5) confirmed business logic and unwritten domain terms. Never summarize easily greppable code, never save unverified guesses, unresolved diffs, speculation, transcripts, one-off task logs, or secrets, and do not churn saves when no stored fact actually changed.
- `delete <slug> [reason]` / `archive <slug> [reason]`: Call `knowledge(action="delete", topic="<slug>", reason="<reason>")` (soft-archives to `_archive/` by default; only set `hard: true` if explicitly requested).
- `prune`: Call `knowledge(action="search", query="")`, check every `needs_recheck` or `stale` note against the live repository, update confirmed notes with `knowledge(action="save", ...)`, and archive obsolete notes with `knowledge(action="delete", ...)`.
- `restore <slug>`: Locate the archived file via `knowledge(action="search", query="<slug>", include_archived=true)`, read it with `read_file`, verify its facts against the current repo, and re-save it with `knowledge(action="save", ...)`.
- Never edit `AGENTS.md` unless the user explicitly asks to update `AGENTS.md`.
