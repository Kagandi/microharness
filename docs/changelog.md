# Changelog

All notable changes to `microharness` are documented here and in [`CHANGELOG.md`](https://github.com/Kagandi/microharness/blob/main/CHANGELOG.md). See [GitHub Releases](https://github.com/Kagandi/microharness/releases) and [PyPI](https://pypi.org/project/microharness/) for published artifacts.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Exclude `eval_failed` from default `escalate_on` (`core/defaults.json`, `docs/configuration.md`, `docs/presets.md`, `docs/benchmarks.md`, `tests/test_escalation.py`):** Removed `eval_failed` from the default `escalate_on` trigger list so task-boundary escalation defaults to agent-side failure modes (`doom_loop`, `max_steps_exceeded`, `runaway_generation`, `finish_gate_blocked`) without leaking held-out benchmark verifier output unless explicitly opted in (`--escalate-on eval_failed`), and separated non-blind `eval_failed` DeepSWE-mini results from the blind 1-shot benchmark table and progression SVG.

### Added
- **Escalation handoff CLI flags & detailed ablation export (`main.py`, `core/config.py`, `core/presets.py`, `core/cli/`, `benchmarks/cli.py`, `benchmarks/experiments.py`, `docs/`, `tests/`):**
  - Added `--escalate-max-handoff-diff-chars` and `--escalate-max-handoff-output-chars` CLI flags (sharing `parse_non_negative_int` validation with preset frontmatter and config resolution) and persisted `escalate_clean_workspace`, `escalate_max_handoff_diff_chars`, and `escalate_max_handoff_output_chars` into benchmark metadata and `experiments.csv` (`RUN_COLUMNS`).
  - Added conditional `Escalation` summary column and `--detailed` export mode on `microharness experiments export` (`Steps/Task`, compact `Prompt / Output` tokens, `Cost / Pass`, and per-task escalation tags), fixed `merge_experiment_cohort()` to deduplicate across `(task_id, attempt)` and recompute `escalated_tasks`, `repeat`, `pass@k`, and `pass^k` for multi-batch cohorts, and updated `format_experiments_svg()` (expanding `repeat > 1` attempts via `task_rows`) to render multi-run / same-config slots as a range box + per-run dots under one X-label (#138).

## [0.7.1] - 2026-12-11

### Fixed
- **ACP `terminal/create` shell args, no-op `doom_loop` detection, `session/load` persistence/affinity, & tail-based session loading (`core/acp/`, `core/defaults.json`, `core/hooks.py`, `core/model.py`, `core/session.py`, `core/tui_session.py`, `docs/acp.md`, `docs/configuration.md`, `tests/`):**
  - Updated `AcpClientEnvironment._create_client_terminal()` to pass `"command": "/bin/bash", "args": ["-c", command]` (falling back to `"/bin/sh"` on `-32002` resource-not-found) instead of sending a raw shell string as `command`, fixing `FileNotFoundError` / `Resource not found` failures in `exec`-based ACP hosts such as Harbor.
  - Added `doom_loop_repeat_threshold` (`5` in `core/defaults.json`) to `make_doom_loop_hook()` to detect consecutive identical non-modifying calls with identical output digests (e.g., `bash("true")` loops), nudging once before halting with `doom_loop`.
  - Unified `acp_max_steps_per_turn` and `tui_max_steps_per_turn` at `500` in `core/defaults.json`.
  - Retained the ACP `session_id` in `handle_session_load` run directory `task_id`s and `HttpChatModel` `x-session-id` affinity (`HttpChatModel.set_session_id()`), and treated re-selecting the already-active pass-through model in `AcpSession._apply_model_config_option()` as a no-op.
  - Added bounded header + reverse `trajectory.jsonl` tail-reading in `core/session.py` (`load_session_messages`, `_describe_session`) so multi-hundred-megabyte `trace.json` / `trajectory.jsonl` runs resume and list without loading the full trace into memory.
- **Streaming repetition/channel-leak guard, prompt directive, & interactive runaway nudge (`core/defaults.json`, `core/model.py`, `core/prompts.py`, `core/session.py`, `docs/configuration.md`, `tests/test_prompts.py`, `tests/test_streaming.py`, `tests/test_session.py`):**
  - Tightened `DEFAULT_SYSTEM_PROMPT` continuation guidance to call the next tool directly instead of prompting models to write progress notes before tool calls (which induced reasoning/tool-channel spirals in models such as `muse-ember-1.1`).
  - Lowered streaming runaway thresholds (`stream_no_tool_max_chars = 16384`, `stream_repetition_min_chars = 2048`, `stream_repetition_window_chars = 2048`, declarative `stream_repetition_check_interval_chars = 512`), fixed `_is_repetitive_tail()` so character n-gram detection still runs when `words >= ngram_words * 8`, and selected `DEFAULT_INTERACTIVE_RUNAWAY_NUDGE` (omitting `finish`) when `require_finish_tool=False`.

## [0.7.0] - 2026-12-11

### Fixed
- **Escalation handoff failure visibility & Attempt 2 repair framing (`core/escalation.py`, `benchmarks/harbor.py`, `core/defaults.json`, `docs/configuration.md`, `tests/test_escalation.py`, `tests/test_harbor.py`):**
  - Added `truncate_preserving_matching_lines` in `core/escalation.py` and `format_harbor_output_preview` (`harbor_output_preview_chars = 4000`) in `benchmarks/harbor.py` so oversized Harbor/test outputs drop pre-grade noise and pin every unique failing test header (`[verifier] ✗`, `FAILED `, `--- FAIL:`, `FAIL\t`) up top instead of slicing out middle test failures.
  - Added changed-file summaries (`- path (+adds / -dels)`) when `patch_diff` exceeds `escalate_max_handoff_diff_chars`, and updated Attempt 2 instructions to diagnose existing workspace edits directly rather than repeating greenfield discovery when `escalate_clean_workspace` is `false`.
- **Interactive ACP/TUI incomplete-turn guard, ACP `locations`/`finish` emission, & cooperative `bash`/MCP cancellation (`core/defaults.json`, `core/prompts.py`, `core/model.py`, `core/loop.py`, `core/session.py`, `core/environment.py`, `core/acp/`, `core/tui_session.py`, `core/cli/`, `core/harness.py`, `plugins/mcp/`, `main.py`, `docs/`, `tests/`):**
  - Switched interactive ACP and TUI entrypoints to `require_finish_tool=False` with a bounded `guard_incomplete_turns=True` policy (`max_turn_nudges = 3`, `incomplete_narration_max_chars = 400`) while keeping `require_finish_tool=True` for headless/batch runs, added `DEFAULT_SYSTEM_PROMPT` guidance against standalone narration turns without a tool call, captured provider `finish_reason` (`"length"`, etc.) on `HttpChatModel` / `AgentLoop`, nudged only clearly incomplete no-tool turns (`runaway_abort`, `finish_reason="length"`, empty responses, or short trailing-colon announcements) without spamming `"↪️ No tool call..."` thought chunks in interactive ACP, and allowed direct answers, questions, and async waits to finish cleanly.
  - Resolved ACP `tool_call.locations` paths against the session workspace, preserved `finish` summaries in `agent_message_chunk` even when a prefix was streamed in the same step, and replayed `finish` summaries on `session/load`.
  - Wired cooperative `cancel_probe` cancellation into `LocalEnvironment.execute_bash` (polling at `cancel_poll_interval = 0.05` and killing the subprocess group immediately), `AgentLoop.step()` between sequential tool calls, and `McpToolProvider` stdio/SSE requests (`mcp_cancel_poll_interval = 0.05` with `notifications/cancelled`).

### Added
- **Unfiltered verification enforcement in `finish_verification_gate` (`core/hooks.py`, `core/defaults.json`, `core/config.py`, `core/presets.py`, `core/harness.py`, `core/cli/`, `main.py`, `examples/presets/skilled-solo/agent.md`, `docs/`, `tests/`):** Added declarative `finish_gate_filter_rules` in `core/defaults.json` and configurable `finish_gate_require_unfiltered` (CLI `--finish-gate-require-unfiltered` / `--no-finish-gate-require-unfiltered`, config, hook spec `require_unfiltered`, preset frontmatter, and enabled in `skilled-solo`) to detect filtered/subset test commands (including `pytest -k` / `::` / `--lf`, `go test -run`, `unittest <single_test>` / `-k`, `stestr run <regex>` / `stestr last`, `cargo test <filter>`, `jest -t` / `vitest -t`, and `uv run` / `npx` / `python -m` wrapper invocations), keep `dirty_files` uncleared with `last_verify_filtered` tracking, and provide an actionable block message identifying the filtered command (#112).
- **Task-boundary compact-handoff model/effort escalation (`core/escalation.py`, `core/defaults.json`, `core/config.py`, `core/presets.py`, `core/types.py`, `core/tracer.py`, `core/harness.py`, `benchmarks/runner.py`, `benchmarks/experiments.py`, `main.py`, `docs/`, `tests/test_escalation.py`):** Added cache-preserving task-boundary escalation (`escalate_model`, `escalate_reasoning_effort`, `escalate_on`, `escalate_clean_workspace`, `escalate_max_handoff_diff_chars`, `escalate_max_handoff_output_chars`) via CLI (`--escalate-model`, `--escalate-reasoning-effort`, `--escalate-on`, `--escalate-clean-workspace`), config, and preset frontmatter, seeding Attempt 2 in a fresh `Memory` with the original instruction, compact Attempt 1 outcome summary, and workspace `git diff`, while honoring `max_cost_usd` and aggregating steps, tokens, duration, and USD cost across attempts in `RunResult`, `trace.json` / `trace.md`, `BenchmarkReport`, and `experiments.csv` / `experiments_tasks.csv` (#93).

### Changed
- **Decomposed `Harness` setup, prompt assembly, and run finalization (`core/harness.py`, `core/prompts.py`, `core/escalation.py`, `SPEC.md`, `tests/test_prompts.py`, `tests/test_escalation.py`):** Moved `Harness` prompt/context assembly (`resolve_base_system_prompt`, `load_preset_agents_instructions`, `discover_context_skills`, `discover_context_commands`, `discover_context_subagents`, `collect_provider_prompt_summaries`, `assemble_harness_system_prompt`) into `core/prompts.py`, extracted post-run finalization and escalation orchestration (`evaluate_run`, `write_run_patch`, `check_escalation_guards`, `reset_workspace_for_escalation`, `merge_escalated_attempts`, `build_run_telemetry`, `finalize_run_result`, and subagent budget helpers) into `core/escalation.py`, decomposed `Harness.__init__`, `_build_tool_providers`, `_init_tools`, and `run()` into clean stage helpers preserving all public signatures and telemetry invariants, and synced the `SPEC.md` repository layout tree (#122).
- **Declarative `HarnessConfig` setting specs (`core/config.py`, `tests/test_config.py`):** Replaced the manual field cascade in `HarnessConfig.resolve()` with a frozen `_SettingSpec` dataclass and `_SCALAR_SETTING_SPECS` specification table resolved in a shared loop, kept custom multi-layer/enum fields (`hooks`, `disabled_hooks`, `plugins`, `disabled_plugins`, `escalate_on`, `permission_mode`) in explicit helpers, and preserved strict precedence and scoped `ValueError` diagnostics (#118).
- **Modular CLI subpackages (`core/cli/`, `benchmarks/cli.py`, `main.py`, `docs/`, `tests/test_cli.py`):** Extracted `auth`, `plugin`, and `acp` subcommand CLIs plus shared `CliContext` helpers into `core/cli/` (`__init__.py`, `context.py`, `auth.py`, `plugin.py`, `acp.py`) and benchmark/demo dispatch and `microharness experiments` CLI into `benchmarks/cli.py`, keeping `main.py` focused on top-level argument parsing, model resolution, session launch, and backward-compatible re-exports (#116).
- **Modular `core/acp/` subpackage (`core/acp/__init__.py`, `core/acp/rpc.py`, `core/acp/env.py`, `core/acp/session.py`, `core/acp/server.py`, `tests/test_acp.py`):** Split the monolithic `core/acp.py` into focused `rpc`, `env`, `session`, and `server` submodules behind a backwards-compatible `core/acp/__init__.py` facade (`from core.acp import ...`), introduced the `AcpTransport` protocol, replaced `_dispatch_message`'s `if/elif` router with a declarative JSON-RPC handler table on `AcpServer`, and decomposed `build_session_state`, `apply_config_option`, `replay_history`, and `run_prompt_turn` (#120).
- **Modularized `core/tui` subpackage (`core/tui/__init__.py`, `core/tui/markdown.py`, `core/tui/input.py`, `core/tui/state.py`, `core/tui/runner.py`, `tests/test_tui.py`, `tests/test_multimodal.py`, `docs/`):** Split `core/tui.py` into focused submodules separating pure markdown-to-TUI rendering (`markdown.py`), terminal escape/mouse/paste decoding (`input.py`), headless state management (`state.py`), and curses rendering/event-loop control (`runner.py`) with a key-dispatch table and flat modal/event-loop helpers, preserving `core.tui` facade re-exports (#119).
- **Split `core/plugins.py` into `core/plugins/` subpackage (`core/plugins/__init__.py`, `core/plugins/manifest.py`, `core/plugins/runtime.py`, `core/plugins/manager.py`, `core/plugins/loader.py`, `README.md`, `SPEC.md`, `docs/plugins.md`, `tests/test_plugins.py`):** Separated plugin manifest/discovery/trust validation (`manifest.py`), isolated `uv`/venv runtime & stdio JSON-RPC host (`runtime.py`), CLI/interactive package management (`manager.py`), and component/provider/CLI option wiring (`loader.py`), while preserving all `from core.plugins import ...` exports via `core/plugins/__init__.py` (#121).

### Fixed
- **Multi-attempt `HarborEvaluator` state isolation (`benchmarks/harbor.py`, `tests/test_harbor.py`):** Cleared stale `/logs/artifacts/*` and `/logs/verifier/*` outputs before each `HarborEvaluator.evaluate()` run and snapshotted/restored `/workspace` around `collect_script` + `/tests/test.sh`, preventing Attempt 2 escalation runs from short-circuiting on Attempt 1's `reward.json` or seeing leaked hidden `test.patch` files in `/workspace` (#133).

## [0.6.1] - 2026-12-11

### Added
- **Benchmark progression SVG exporter & cohort merging (`benchmarks/experiments.py`, `main.py`, `docs/benchmarks.md`, `docs/assets/deepswe_progression.svg`):** Added pure-stdlib `format_experiments_svg()`, `merge_experiment_cohort()`, and `resolve_export_data()` alongside `--write-svg`, `--svg-title`, and `--run LABEL=RUN1,RUN2` / `RUN1+RUN2` cohort syntax on `microharness experiments export`, generating self-contained MkDocs-compatible SVG charts for pass rate, steps/task, output/prompt tokens/task, and cache hit rate across versions and models.
- **Intra-step streaming repetition guard, `max_completion_tokens` cap, & runaway-turn memory sanitization (`core/defaults.json`, `core/config.py`, `core/presets.py`, `core/types.py`, `core/model.py`, `core/loop.py`, `core/session.py`, `core/harness.py`, `main.py`, `docs/`):** Added SSE streaming detection for intra-step no-tool word/character repetition loops (`stream_repetition_min_chars = 8192`, `stream_repetition_window_chars = 4096`, `stream_repetition_max_unique_ratio = 0.5`) and excessive no-tool text (`stream_no_tool_max_chars = 32768`), optional `"max_completion_tokens"` / `--max-completion-tokens` payload cap (`max_tokens`), compact `Memory` truncation on aborted runaway turns (`max_runaway_memory_chars = 1500`) to preserve prefix KV caches, and `RUNAWAY_GENERATION = "runaway_generation"` termination after `max_runaway_aborts = 4` (#101).
- **Model-agnostic `skilled-solo` preset & enriched verification skills (`examples/presets/skilled-solo/`, `examples/presets/hy4-skilled/skills/`, `docs/presets.md`, `tests/test_presets.py`):** Added `examples/presets/skilled-solo` (solo loop with `finish_verification_gate: true`, `include_builtin_subagents: false`, and no pinned `model`) and updated `spec-contract` / `adversarial-tests` with canonical test-runner discovery (`tox.ini`, `.stestr.conf`, `Makefile`) and differential parity testing (#102).

### Fixed
- **`CompactionAwareEvaluator` multi-compaction post-step accounting (`benchmarks/compaction.py`, `tests/test_compaction_benchmarks.py`):** Computed `post_compaction_steps` and `post_compaction_cache_hit` relative to the first compaction turn (`compaction_indices[0]`) instead of `compaction_indices[-1]`, so a follow-up compaction right before `finish` no longer discards earlier post-compaction work and scores `0.50` (`post_compaction_steps=0`) while still rejecting runs that compact only on the final step.
- **`compaction-stress` context budget calibration & `--preset` ceiling precedence (`core/defaults.json`, `main.py`, `tests/test_compaction_benchmarks.py`, `docs/benchmarks.md`):** Raised `compaction_stress_max_context_tokens` from `8192` to `16384` (aligning with `examples/presets/compaction-stress/agent.md` so initial spec/log reads do not force per-step compaction thrashing at ~`6,553` tokens) and preserved explicit `--preset` `max_context_tokens` ceilings in `_run_python_benchmark_suite()` instead of clamping them to the suite default.
- **UTC alignment for run directory timestamps (`core/harness.py`, `tests/test_harness.py`):** Generated `run_dir` folder timestamps in UTC (`datetime.now(timezone.utc)`) instead of naive local time so run directory names match `started_at`, `finished_at`, and step timestamps across `trace.json`, `trace.md`, and `trajectory.jsonl`.
- **`finish` enforcement, continuation nudging, & explicit stop reasons in ACP and TUI (`core/session.py`, `core/acp.py`, `core/tui_session.py`, `core/harness.py`, `main.py`, `docs/acp.md`, `docs/interactive-tui.md`, `tests/`):** Extracted `TurnContinuationState` and `extract_finish_tool_output()` in `core/session.py` and wired `require_finish_tool` into `AcpSession`, `TuiTurnRunner`, `Harness.run_tui()`, and CLI entrypoints (`_run_acp_cli`, interactive `main()`) for real models, preventing plain-text progress updates or runaway aborts from prematurely ending interactive/ACP turns without calling `finish`, surfacing `finish` summaries when assistant text is empty, and reporting explicit `max_steps` stop messages in TUI turns.
- **Dead Docker container fast-fail & `--resume` recovery (`core/types.py`, `core/environment.py`, `core/loop.py`, `core/session.py`, `benchmarks/runner.py`, `tests/`, `docs/architecture.md`):** Detected Docker daemon/container lifecycle failures in `DockerEnvironment.execute_bash()` / `_cleanup_timed_out_exec()` via `docker inspect` confirmation (flipping `is_running = False` without false-positives on in-container output), aborted `AgentLoop.step()` and `run_steps()` cleanly with `ENVIRONMENT_ERROR = "environment_error"` before burning extra LLM calls or misclassifying container deaths as `doom_loop`, and included `"environment_error"` in benchmark `--resume` re-run eligibility (#104).
- **`finish_verification_gate` non-verification `bash` filtering (`core/hooks.py`, `tests/test_hooks.py`, `docs/architecture.md`):** Prevented pure VCS/inspection/cleanup `bash` commands (e.g. `git status`, `git add && git commit`, `ls`, `grep`) from falsely clearing `dirty_files` or setting `last_verify_failed` when `verify_command_pattern` is unset, while still recognizing compound verification commands such as `python -c ... && git status` (#102).

## [0.6.0] - 2026-12-08

### Added
- **Compaction-stress eval suite & profile (`benchmarks/compaction.py`, `examples/presets/compaction-stress/`, `core/defaults.json`, `core/types.py`, `core/tracer.py`, `core/harness.py`, `main.py`, `docs/`):** Added `--benchmark compaction-stress` (`Compaction-Stress` suite with 3 multi-module root-cause debugging tasks: `log_cascade`, `schema_migration`, `scheduler_deadlock`), `CompactionAwareEvaluator` (verifying pristine tests, `>= 1` memory compaction, post-compaction completion, and post-compaction cache telemetry), optional `Task.max_context_tokens` / `Task.trigger_ratio` overrides backed by `compaction_stress_max_context_tokens` (`8192`) in `core/defaults.json`, `telemetry["compactions"]` in `trace.json`, and the reusable `examples/presets/compaction-stress` preset (`max_context_tokens: 16384`, `trigger_ratio: 0.80`) (#95).
- **USD spend ceiling (`max_cost_usd` / `--max-cost`) & parent/subagent cost attribution (`core/defaults.json`, `core/config.py`, `core/presets.py`, `core/types.py`, `core/usage.py`, `core/session.py`, `core/subagents.py`, `core/harness.py`, `core/tracer.py`, `benchmarks/runner.py`, `benchmarks/experiments.py`, `main.py`, `docs/`):** Added declarative `"max_cost_usd": null` budget enforcement across parent `run_steps` and delegated `SubagentTool` child runs (including `COST_LIMIT = "cost_limit"` clean termination, `<= 0` validation, and graceful warning when providers omit cost telemetry), exposed `--max-cost` across CLI/benchmark runners and preset frontmatter, added `summarize_run_attribution` / `RunAttribution` in `core/usage.py`, recorded `telemetry.parent` and `telemetry.subagents` step/token/cost breakdowns in `trace.json` / `trace.md`, and surfaced `subagent_steps`, `subagent_*_tokens`, `parent_cost_usd`, `subagent_cost_usd`, and `max_cost_usd` in `TaskReport`, `BenchmarkReport`, `experiments.csv`, and `experiments_tasks.csv` with backfill support (#94).
- **Semantic `finish` verification gate & signature-based anti-thrash guard (`core/hooks.py`, `core/loop.py`, `core/tools.py`, `core/config.py`, `core/presets.py`, `core/harness.py`, `core/defaults.json`, `main.py`, `docs/architecture.md`, `docs/getting-started.md`, `docs/presets.md`):** Shared loop `_hook_state` across `PRE_TOOL`/`POST_TOOL` and `POST_STEP` in `ToolRegistry.dispatch` and `AgentLoop.step`, extended `doom_loop_detection` with normalized diagnostic error-signature anti-thrash tracking across intervening edits (`doom_loop_thrash_threshold = 4`, resetting when verification passes or the error changes), and added configurable `finish_verification_gate` (`make_finish_verification_hook`, `finish_verification_gate` config/preset flag, `--finish-gate`/`--no-finish-gate`, and `finish_gate_max_blocks` / `finish_gate_verify_tools` defaults in `core/defaults.json`) to block `finish` when edited files remain unverified or the latest verification command failed (#92).
- **Parallel benchmark runner (`--jobs`) & multi-seed `pass@k` / `pass^k` (`--repeat`) (`benchmarks/runner.py`, `benchmarks/experiments.py`, `core/defaults.json`, `main.py`, `docs/benchmarks.md`, `docs/getting-started.md`, `README.md`):** Added `--jobs` (`benchmark_jobs`) concurrent trial execution using per-worker isolated models (`CliContext.harness(..., isolate_model=True)`) and isolated `Task` copies, `--repeat` (`benchmark_repeat`) repeated trial scheduling with empirical `pass@k` and `pass^k` aggregation in `BenchmarkReport`, atomic `(task_id, attempt)` checkpoint/resume support, thread-safe CSV upserts (`repeat`, `pass_at_k`, `pass_pow_k`, and `attempt` columns), and grouped multi-attempt Markdown export (#91).
- **Benchmark & CSV `total_cost_usd` tracking (`core/usage.py`, `core/types.py`, `core/harness.py`, `core/tracer.py`, `benchmarks/runner.py`, `benchmarks/experiments.py`, `main.py`, `docs/benchmarks.md`, `README.md`):** Propagated provider-reported USD spend (`total_cost_usd`) into `RunResult` (using per-task delta accounting on shared models plus subagent/step fallbacks), `Tracer` Markdown headers (`trace.md`), `TaskReport` and `BenchmarkReport` summaries/scorecards (`*_report.json` / `*_report.md`), single-run CLI summaries (`_print_run_summary`), `experiments.csv` / `experiments_tasks.csv` (`total_cost_usd` column), historical `backfill_runs` recovery from `trace.json` `telemetry.total_cost_usd`, and conditional `Cost` columns in `microharness experiments list` and `microharness experiments export` when cost telemetry is present.
- **External Claude subscription plugin (`examples/plugins/claude/`, `tests/test_claude_plugin.py`, `docs/plugins.md`, `docs/getting-started.md`, `README.md`):** Added an unbundled `examples/plugins/claude/` plugin (`ClaudeModelProvider`, `ClaudeAuthFlow`, `ClaudeMessagesModel` with `UsageTelemetry`) that connects `microharness` to a Claude subscription through OAuth PKCE (`code=true` manual `CODE#STATE` paste), automatic token refresh, native Anthropic Messages API streaming with tool calls, vision, adaptive thinking, and thinking-block replay, 1-hour `cache/claude_models.json` catalog caching with login invalidation and offline fallback, and `microharness plugin install` support. Install it explicitly with `microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude` and run `microharness auth login claude`.

### Fixed
- **ACP & interactive trace filtering in experiment tracking (`benchmarks/experiments.py`, `tests/test_experiments.py`, `docs/benchmarks.md`):** Excluded `acp_sess_*`, `acp_load_*`, and `acp_fork_*` ACP session traces (by directory prefix and standalone `task.id`) from `backfill_runs` so interactive ACP sessions are never imported as `Standalone` benchmark rows, and filtered interactive/ACP rows from `load_experiment_runs` / `select_experiment_runs` (`experiments list` / `experiments export`) by default (#95).
- **TUI multiline bracketed paste, unbracketed burst fallback, & clipboard text normalization (`core/tui.py`, `tests/test_tui.py`, `docs/interactive-tui.md`):** Enabled terminal bracketed paste mode (`\x1b[?2004h` / `\x1b[?2004l`) after initial draw and cleanly disabled it on exit in `CursesTUI.run()`, added `\x1b[200~` / `\x1b[201~` handling (including buffering partial marker prefixes split across reads) plus unbracketed multiline burst detection so pasted multiline text is inserted intact into the input buffer instead of submitting the first line on the first newline; coalesced chunked paste bursts, normalized `CR`/`CRLF`/`LF` line endings (including across read boundaries) and tabs, suppressed embedded escape/control sequences and modal prompt leakage during paste, and shared the normalization helper with `Ctrl+V` / `Alt+V` clipboard text paste.
- **TUI mouse click cursor positioning, menu selection, & gibberish prevention (`core/tui.py`, `tests/test_tui.py`, `docs/interactive-tui.md`):** Handled left-click coordinates across `curses.KEY_MOUSE`, SGR (`1006`), and X10 mouse events to reposition the caret inside single-line, multiline, and horizontally scrolled inputs and select/open items in floating command, subcommand, and `@file` autocomplete menus; enabled full `ALL_MOUSE_EVENTS` masking when curses wheel tracking is active; drained and reconstructed leftover X10/SGR payloads when `curses.getmouse()` returns `ERR`; and stopped `_read_pending()` from converting `curses.KEY_*` integers (`>= 256`, such as `KEY_MOUSE`) into printable Unicode gibberish.

## [0.5.0] - 2026-12-05

### Added
- **External ChatGPT Codex plugin & git subdirectory install (`examples/plugins/codex/`, `core/plugins.py`, `tests/test_codex_plugin.py`, `docs/plugins.md`, `docs/getting-started.md`, `README.md`):** Added an unbundled `examples/plugins/codex/` plugin (`CodexModelProvider`, `CodexAuthFlow`, `CodexResponsesModel` with `UsageTelemetry`, `x-codex-turn-state` sticky prompt caching, PKCE OAuth with token refresh, and 1-hour `cache/codex_models.json` catalog cache with login invalidation and offline fallback), plus git subdirectory support (`#subdirectory=...` and GitHub `/tree/<ref>/<path>` URLs with `plugin update` / `plugin remove` tracking) in `install_plugin()` so users can manually install it via `microharness plugin install`.
- **Pluggable `ModelProvider`, `ModelCatalogProvider`, `AuthFlowProvider`, & structured `auth.json` records (`core/protocols.py`, `core/auth_store.py`, `core/plugins.py`, `core/providers.py`, `core/harness.py`, `core/interactive.py`, `main.py`, `docs/plugins.md`, `docs/pluggability.md`, `docs/configuration.md`, `docs/getting-started.md`):** Added `ModelProvider`, optional `ModelCatalogProvider` (`list_models()` dynamic catalog discovery feeding `Harness.get_available_models()`, `/model`, `/login` TUI refresh, ACP, and `--list-models`), and `AuthFlowProvider` protocols alongside `PluginContribution` fields (`model_providers`, `provider_profiles`, `auth_signers`, `auth_flows`), declarative `"providers"` (`providers.json`) + `"provides"` manifest discovery (`load_model_plugins` / `load_auth_plugins` wired at startup and in `Harness`), `load_provider_registry(..., plugin_providers=...)` precedence (`built-in -> plugin -> global -> project -> inline`), `build_model_from_spec(..., model_providers=...)` dispatch across startup, `Harness.switch_model`, and `Harness.build_subagent_model`, and generalized `save_auth_record()` / `get_auth_record()` storage for structured `"oauth"` or plugin-typed records invoked by `microharness auth login` and `/login`.
- **Gateway session affinity & declarative `provider_options` (`core/providers.json`, `core/providers.py`, `core/model.py`, `docs/configuration.md`):** Added `session_affinity_header` (set to `"x-session-id"` on `vercel` in `core/providers.json`) so `HttpChatModel` emits a stable per-session identifier header while prompt caching is enabled (`5m`/`1h`), preserving upstream cluster affinity for KV-cache hits; and added `provider_options` + `provider_options_key` support on `models.<alias>`, `config.json`, and `providers.json` (deep-merged into `payload["providerOptions"]` on `vercel` / default or `payload["provider"]` on `openrouter` for routing rules such as `{"gateway": {"only": [...]}}` or `{"only": ["anthropic"]}`).
- **ACP gateway USD `cost` in `usage_update` & parent-scoped `subagent` progress (`core/usage.py`, `core/subagents.py`, `core/acp.py`, `core/defaults.json`, `docs/acp.md`):** Added `extract_usage_cost` and cumulative `total_cost_usd` tracking on `UsageTelemetry` and `SubagentTool` (resetting copied `EndpointAwareModel` cost before rolling child spend onto the parent), surfaced `usage_update.cost` (`{amount, currency: "USD"}`) across model switches and `/new` resets, and routed `SubagentTool.on_step` child progress (`↳ [agent] ...`) onto the active parent `subagent` `tool_call_update` (`status: "in_progress"`, including parallel `tasks=[...]` worker threads) instead of `agent_thought_chunk`.
- **ACP `session/fork`, `session_info_update`, and model-aware `configOptions` (`core/acp.py`, `core/checkpoints.py`, `docs/acp.md`, `tests/test_acp.py`):** Advertised `sessionCapabilities.fork` and added `session/fork` (supporting active sessions with optional `checkpointId` memory slicing as well as persisted `runs_dir` sessions), emitted live `session_info_update` notifications (`title`, `updatedAt`) on first prompt title assignment, `/new` reset, and `session/fork`, and dynamically adapted `thought_level` and `cache_ttl` `configOptions` (with option clamping and validation) to the active model's `reasoning_format` and `cache_strategy` capabilities on model switches.

### Fixed
- **Step and summary cache-rate formatting fallback (`core/tracer.py`, `tests/test_tracer.py`):** Updated `_token_suffix()` and Markdown summary telemetry rendering in `Tracer` to normalize token fields via `core.usage.normalize_usage()` and compute `cache_hit_rate_pct` when a plugin or model reports `cached_tokens` without precomputing `cache_hit_rate_pct` or `total_*` summary keys.
- **Provider-scoped default model fallback (`main.py`, `core/providers.py`, `docs/configuration.md`, `tests/test_providers.py`):** Stopped `_startup_model_spec()` from unconditionally populating `config["model"]` onto CLI startup specs and scoped `config["default_model"]` / `config["defaultModel"]` / `config["model"]` fallback in `resolve_connection()` and `resolve_model_context_tokens()` to matching providers (canonicalized via `PROVIDER_ALIASES` and guarded against `config["models"]` aliases pinned to another provider/endpoint), so `--provider <other>` without `--model` / `MODEL_NAME` cleanly falls back to the target provider profile's `default_model` (or `LAST_RESORT_MODEL`).
- **ACP client environment & `session/load` replay edge cases (`core/acp.py`, `core/session.py`, `core/defaults.json`, `tests/test_acp.py`):** Preserved unsaved client buffer `oldText` on existing-file `AcpClientEnvironment.write_file` diffs via `fs/read_text_file`, added `self._inner.write_file` fallback in `AcpClientEnvironment.edit_file` when `fs/write_text_file` returns `Method not found`, bounded terminal cleanup RPC timeouts via `acp_terminal_cleanup_timeout` (`2.0s`) and skipped them after transport close, preserved persisted `steps[].tool_results[].exit_code` during `session/load` replay (`status: "failed"` + `rawOutput.exitCode`), expanded `session/load` scan limit to `acp_session_scan_limit`, and added `background_shell` ACP permission/cleanup regression coverage.

## [0.4.1] - 2026-12-05

### Added
- **ACP token & context-window usage reporting (`core/acp.py`, `docs/acp.md`, `tests/test_acp.py`):** Emits live `session/update` (`usage_update` with calibrated `used` context tokens and model `size` capacity) on session creation/load, after each prompt step, on cancellation rollback, and on model switches, and includes per-turn `usage` (`inputTokens`, `outputTokens`, `totalTokens`, and `cachedReadTokens` when present, including subagent usage deltas) in `session/prompt` responses.
- **Complete ACP session, command, diff, terminal, cache, and subagent support (`core/acp.py`, `core/defaults.json`, `docs/acp.md`, `tests/test_acp.py`):** Added `session/list` (`sessionCapabilities.list` with `cwd` filtering and `nextCursor` pagination across active and persisted runs), `available_commands_update` + slash-command/skill dispatch (`/compact`, `/undo`, `/status`, `/new`, `/skill`, `/agent`, and discovered project/global commands and skills), structured `diff` content blocks on `edit_file` / `write_file`, live `terminal` content blocks in `AcpClientEnvironment.execute_bash`, `cache_ttl` (`5m`, `1h`, `off`) session `configOptions`, and `SubagentTool.on_step` progress streaming via `agent_thought_chunk`.

### Fixed
- **TUI scrolling & event-loop hang (`core/tui.py`):** Fixed `_read_pending()` resetting `stdscr` from its 50ms poll timeout to blocking mode on real `curses.window` instances (which lack `gettimeout()`), preventing the UI/spinner/streaming view from freezing after any escape sequence until the next keypress or message; enabled direct SGR (`1006`) + X10 mouse wheel fallback when `curses.BUTTON5_PRESSED` is unavailable (macOS system ncurses) so scrolling down works reliably after scrolling up; and split concatenated escape/mouse-wheel bursts in `_drain_escape_sequence()` while handling `KEY_SPREVIOUS` / `KEY_SNEXT` and clicked wheel masks.

## [0.4.0] - 2026-12-02

### Added
- **Zero-dependency Agent Client Protocol (ACP) `stdio` support (`core/acp.py`, `core/defaults.json`, `main.py`):** Added a stdlib-only newline-delimited JSON-RPC 2.0 ACP server (`AcpServer`, `AcpSession`, `JsonRpcTransport`, `AcpClientEnvironment`) and `microharness acp` / `--acp` CLI entrypoint routing all diagnostics to `stderr` while keeping `stdout` strictly JSON-RPC framed. Supports `initialize` capability negotiation, `session/new` (with sanitized `mcpServers` pass-through honoring `trust_project_tools`, `--no-mcp`, `--no-network-tools`, and sandbox/Docker guards), `session/load` (`trace.json` / `trajectory.jsonl` resumption and `session/update` history replay), live `configOptions` / `models` / `modes` discovery and switching (`session/set_config_option`, `session/set_model`, `session/set_mode` for model, `thought_level` reasoning effort, and permission mode), `session/prompt` (streaming `agent_thought_chunk`, `agent_message_chunk`, `tool_call`, and `tool_call_update` notifications via `StreamingModel` + `core/tracer.py` action formatters), `session/cancel` (cooperative `CancellableModel` cancellation), `session/close`, bidirectional `session/request_permission` wired to `GuardedEnvironment` (`ask` mode, fail-closed on deny/cancel/disconnect), and optional `fs/read_text_file`, `fs/write_text_file`, and `terminal/*` client callbacks while keeping `AgentLoop` protocol-agnostic (#58).
- **Multimodal image message support & MCP image pass-through (`core/types.py`, `core/memory.py`, `core/model.py`, `core/providers.py`, `core/providers.json`, `core/tools.py`, `core/loop.py`, `core/tracer.py`, `core/discovery.py`, `core/interactive.py`, `core/tui.py`, `plugins/mcp/`, `main.py`):** Extended `Message` to support structured multimodal content parts alongside plain `str` with pure-stdlib magic-byte MIME detection, base64/data-URI validation (`max_image_bytes`, `allowed_image_mime_types` in `core/defaults.json`), fixed-budget image token estimation (`image_token_estimate`), base64-safe compaction tombstones and `trace.json` / `trajectory.jsonl` / `trace.md` sanitization, declarative `supports_vision` provider/model capability flags with graceful text-placeholder fallback on non-vision models, `ToolOutput`-backed MCP image extraction forwarded cleanly as follow-up `user` multimodal turns after `role="tool"` responses, repeatable `--image` CLI flag, and interactive TUI image input (`@image.png` tagging/autocomplete, `/image <path>`, `/paste`, `Ctrl+V` / `Alt+V` clipboard paste, and dragged-in image paths) (#60).

- **ACP multimodal image prompts (`core/acp.py`, `docs/acp.md`, `tests/test_acp.py`):** Enabled `promptCapabilities.image` in ACP `initialize`, added validated `image` content block parsing (`prompt_blocks_to_content`) for `session/prompt`, and supported multimodal `user_message_chunk` replay in `session/load` (#60).

### Changed
- **ACP T3 Code & IDE setup docs (`docs/acp.md`):** Documented global `uv tool install` setup, T3 Code `Executable` + `Arguments` configuration, `--directory` guidance for `uv run`, and troubleshooting for test-session failures and startup latency.
- **Documentation updates & policy (`AGENTS.md`, `README.md`, `docs/plugins.md`, `docs/getting-started.md`):** Documented the bundled `plugins/background_shell/` plugin (`bg_start`, `bg_status`, `bg_write`, `bg_kill`, `bg` `code_mode` helper, `--background-shell` / `--no-background-shell`, `defaults.json`, and sandbox/teardown guarantees), added `--stream`/`--no-stream` and `--code-mode` to the CLI reference, updated `README.md` for `plugins/mcp/`, `plugins/background_shell/`, `core/sandbox.py`, and `core/plugins.py`, and codified documentation sync + `mkdocs build --strict` verification in `AGENTS.md`.

### Fixed
- **Release docs deployment (`.github/workflows/publish.yml`):** Changed `deploy_docs` to dispatch `docs.yml` on `main` for the released tag instead of invoking `docs.yml` via `workflow_call` from `refs/pull/<n>/merge`, which `github-pages` environment protection rules rejected during `v0.3.0`.

### Removed
- **Legacy `mini-harness` CLI entrypoint (`pyproject.toml`, `docs/getting-started.md`, `AGENTS.md`):** Removed the legacy `mini-harness` console script alias from `[project.scripts]` so only `microharness` is installed.

## [0.3.0] - 2026-12-02

### Added
- **Background shell process management (`plugins/background_shell/`, `core/environment.py`, `core/tools.py`):** Added a first-party zero-dependency `background_shell` plugin (`BackgroundShellToolProvider`) exposing `bg_start`, `bg_status` (with `wait_for` readiness matching and tail logs), `bg_write`, and `bg_kill` (plus `bg` `code_mode` helper and `--background-shell` / `--no-background-shell` CLI flags), bounded in-memory ring-buffer + file spillover logs in `logs_dir`, `ReadOnlyEnvironment` / `GuardedEnvironment` (`ask` mode) enforcement, workspace `cwd` trapping, host secret stripping, `--sandbox` / `--docker` container execution (`DockerEnvironment.signal_exec`), and deterministic `SIGTERM -> grace -> SIGKILL` process-group cleanup via `ToolProvider.teardown()` and `Environment.register_teardown_hook()` (#61).
- **Pure-stdlib SSE token, reasoning, and tool-call streaming (`core/model.py`, `core/protocols.py`, `core/types.py`, `core/loop.py`, `core/tui_session.py`, `core/tui.py`, `core/session.py`, `core/harness.py`, `main.py`):** Added runtime-checkable `StreamingModel` (`generate_stream`) and `StreamEvent` callbacks with stdlib `iter_sse_data` SSE parsing in `HttpChatModel` (reassembling fragmented JSON tool calls, `usage` telemetry via `stream_options`, and `reasoning_content` / `reasoning` / `reasoning_details` replay fields), cooperative mid-stream `Esc` cancellation and deadline checks, automatic fallback when `stream_options` or `stream: true` is rejected, live TUI (`TUIState`, `TuiTurnRunner`) and CLI (`CliStreamRenderer`) streaming, `--stream` / `--no-stream` CLI flags, and declarative flags in `core/defaults.json` and `core/providers.json`.
- **User-facing plugin system (`core/plugins.py`, `main.py`, `core/interactive.py`):** Added zero-dependency plugin bundle discovery (`plugins/<name>/`, `~/.microharness/plugins/<name>/`, `.microharness/plugins/<name>/`, preset `plugins/`, and opt-in `microharness.plugins` entry points via `enable_entrypoint_plugins`), JSONC `plugin.json` manifests (supporting `ToolProvider` factories, `tools/`, `skills/`, `subagents/`, `commands/`, `hooks`, `mcp_servers`, CLI flag contributions, `frontmatter_keys`, `defer`/`defer_tools`, and lazy `activate_on_config_keys`), `microharness plugin {install,list,enable,disable,update,remove}` CLI + `/plugin` slash command, `plugins.json` enable/source tracking, and `trust_project_tools` enforcement for project plugins.
- **Sandboxed MCP servers & `code_mode` stdio bridge (`core/sandbox.py`, `core/code_mode.py`, `plugins/mcp/`, `core/plugins.py`):** Added zero-dependency execution sandboxing (`docker exec -i` for containers, macOS `sandbox-exec`, and Linux `bwrap`) with granular per-server/per-runtime `sandbox` policies (`mode`, `filesystem`, `read_paths`, `write_paths`, `network`, `allowed_hosts`, `env_passthrough`, `inherit_host_env`) and declarative defaults in `core/defaults.json` and `plugins/mcp/defaults.json`; added an authenticated newline-delimited JSON-RPC `stdio` bridge (`_ToolBridgeDispatcher`) enabling `code_mode` and workspace-local `stdio` MCP servers inside `--docker` (including `--docker-network none`) and `--sandbox` while preserving `ToolRegistry.dispatch()` hooks, permission guards, host secret stripping, and HTTP/SSE `allowed_hosts` redirect/endpoint enforcement.
- **Generic deferred tool discovery (`core/tools.py`, `core/code_mode.py`, `core/subagents.py`):** Added `ToolSearchTool` (`tool_search`), `ToolRegistry.activate()`, `tools.search()` in `code_mode` (`_ToolBridgeServer /search`), and per-plugin `defer` / `defer_tools` deferral so large installed plugin toolsets stay out of upfront prompt schemas until searched.
- **Isolated plugin runtimes & `CodeModeHelperProvider` (`core/plugins.py`, `core/protocols.py`, `core/code_mode.py`):** Added `StdioPluginToolProvider` (newline-delimited JSON-RPC 2.0 over `stdio` with `uv`/`python`/`npx`/`stdio` runtime specs and `prepare_plugin_venv`), `CodeModeHelperProvider` / `CodeModeHelper` so plugins can inject custom client helpers into `code_mode`, and `--code-mode` / `enable_code_mode`.
- **Harness engineering & economics documentation (`docs/architecture.md`, `docs/benchmarks.md`, `docs/subagents.md`, `docs/presets.md`):** Documented `edit_file` and `--no-tool-docs` schema minimalism, deterministic tombstoning vs. LLM summarization, the `7.5`-ping prompt-cache break-even formula and gateway replica/wait caveats, DeepSWE-mini cost/token breakdowns with `N=1` variance and `--docker-network none` notes, and empirical multi-agent cost/role heuristics.

### Changed
- **Release-synced documentation deployment & stage indicator (`.github/workflows/docs.yml`, `.github/workflows/publish.yml`, `.github/scripts/release.py`, `docs/index.md`):** Stopped auto-deploying unreleased `main` docs to GitHub Pages on push (keeping `mkdocs build --strict` on PRs), wired release documentation deployment into `publish.yml` + manual `workflow_dispatch`, and added a PyPI `Development Status` stage badge and heading label synced automatically from `pyproject.toml`.
- **Migrated `plugins/mcp` onto the generic plugin contract (`plugins/mcp/`, `core/config.py`, `core/harness.py`, `core/defaults.json`):** Converted `plugins/mcp.py` into a `plugins/mcp/` bundle with `plugin.json`, `defaults.json`, `config.py`, and `plugin.py`, moving `MCP_MODES`, `resolve_mcp_server_configs`, `--no-mcp`/`--mcp-mode` CLI flags, `mcp_*` defaults, and the `mcp` `code_mode` helper out of `core/`.

## [0.2.2] - 2026-11-30

### Added
- **Multi-PR release automation (`.github/workflows/release.yml`, `.github/workflows/publish.yml`, `.github/scripts/release.py`):** Added a `Prepare Release` workflow (`workflow_dispatch`) that promotes `## [Unreleased]

### Changed
- **Exclude `eval_failed` from default `escalate_on` (`core/defaults.json`, `docs/configuration.md`, `docs/presets.md`, `docs/benchmarks.md`, `tests/test_escalation.py`):** Removed `eval_failed` from the default `escalate_on` trigger list so task-boundary escalation defaults to agent-side failure modes (`doom_loop`, `max_steps_exceeded`, `runaway_generation`, `finish_gate_blocked`) without leaking held-out benchmark verifier output unless explicitly opted in (`--escalate-on eval_failed`), and separated non-blind `eval_failed` DeepSWE-mini results from the blind 1-shot benchmark table and progression SVG.

### Added
- **Escalation handoff CLI flags & detailed ablation export (`main.py`, `core/config.py`, `core/presets.py`, `core/cli/`, `benchmarks/cli.py`, `benchmarks/experiments.py`, `docs/`, `tests/`):**
  - Added `--escalate-max-handoff-diff-chars` and `--escalate-max-handoff-output-chars` CLI flags (sharing `parse_non_negative_int` validation with preset frontmatter and config resolution) and persisted `escalate_clean_workspace`, `escalate_max_handoff_diff_chars`, and `escalate_max_handoff_output_chars` into benchmark metadata and `experiments.csv` (`RUN_COLUMNS`).
  - Added conditional `Escalation` summary column and `--detailed` export mode on `microharness experiments export` (`Steps/Task`, compact `Prompt / Output` tokens, `Cost / Pass`, and per-task escalation tags), fixed `merge_experiment_cohort()` to deduplicate across `(task_id, attempt)` and recompute `escalated_tasks`, `repeat`, `pass@k`, and `pass^k` for multi-batch cohorts, and updated `format_experiments_svg()` (expanding `repeat > 1` attempts via `task_rows`) to render multi-run / same-config slots as a range box + per-run dots under one X-label (#138).

### Changed
- **Modular CLI subpackages (`core/cli/`, `benchmarks/cli.py`, `main.py`, `docs/`, `tests/test_cli.py`):** Extracted `auth`, `plugin`, and `acp` subcommand CLIs plus shared `CliContext` helpers into `core/cli/` (`__init__.py`, `context.py`, `auth.py`, `plugin.py`, `acp.py`) and benchmark/demo dispatch and `microharness experiments` CLI into `benchmarks/cli.py`, keeping `main.py` focused on top-level argument parsing, model resolution, session launch, and backward-compatible re-exports (#116).` changelog entries, bumps versions across package/docs/`uv.lock`, and opens a `release`-labeled Release PR, plus automatic GitHub Release creation and PyPI OIDC publishing when that Release PR merges into `main`.

## [0.2.1] - 2026-11-29

### Added
- **Benchmark docs exporter (`microharness experiments export`):** Added `select_experiment_runs`, `load_experiment_tasks`, `format_experiments_markdown`, and `update_markdown_results_block` in `benchmarks/experiments.py` (plus CLI `microharness experiments export --write ...`) to render sanitized run summaries and per-task matrices without exposing local paths.
- **DeepSWE-mini benchmark results (`docs/benchmarks.md`):** Published DeepSWE-mini benchmark tables (`exp-hy4-skilled-v0123`, `exp-hy4-solo-v0123`, and `deepseek-flash-suite`) between `BENCHMARK_RESULTS` markers for one-command future updates.

## [0.2.0] - 2026-11-29

### Added
- **Zero-dependency MCP plugin (`plugins/mcp.py`):** Added a stdlib-only Model Context Protocol client supporting `stdio`, Streamable HTTP, and legacy HTTP+SSE transports (`env:VAR` secret resolution, fail-open startup, `annotations.readOnlyHint` permission enforcement, and lazy loading when `mcp_servers` is configured).
- **Generic `ToolProvider` & deferred tools (`core/protocols.py`, `core/tools.py`):** Added lifecycle-managed `ToolProvider` registration and `deferred` tool support so tools can remain dispatchable without bloating model schemas.
- **Python Code Mode (`core/code_mode.py`):** Added `--mcp-mode code_mode` (plus `"progressive"` default and `"direct"` modes) backed by an authenticated `127.0.0.1` loopback bridge (`tools.call`, `mcp.search`, `mcp.call`) routed through `ToolRegistry.dispatch()`.
- **MCP CLI flags & docs (`main.py`, `docs/mcp.md`):** Added `--no-mcp` and `--mcp-mode`, documented exposure modes and security boundaries, and added `mkdocs-material` + GitHub Pages deployment (`.github/workflows/docs.yml`).

## [0.1.23] - 2026-11-28

### Added
- **Lean main-agent toolset & prompt options (`--inspection-tools`, `--no-tool-docs`):** Made `grep`, `glob`, and `git_read` opt-in on the main agent (kept active in read-only subagents and when requested by presets) and allowed omitting prose tool descriptions when native schemas are used.
- **Pre-evaluation git patch capture (`Environment.get_git_head`, `get_git_patch(base_ref=...)`):** Captured the initial `HEAD` commit before execution and extracted `patch.diff` prior to grading so commits created during a run are preserved alongside uncommitted edits.

## [0.1.22] - 2026-11-26

### Added
- **Named agent config presets:** Added `core/presets.py` (`AgentPreset`, `discover_presets`, `load_preset`, `resolve_preset`) to load self-contained preset folders (`agent.md`, optional `config.json`, `subagents/`, `tools/`, `skills/`, `commands/`) from global/project `presets/` or arbitrary paths, with layered/isolated inheritance and `trust_project_tools` enforcement.
- **Preset CLI & interactive commands:** Added `--preset` / `--agent`, `--list-presets` / `--list-agents`, and `/preset` / `/status` reporting.
- **Central CSV experiment tracking:** Added `benchmarks/experiments.py` (`CsvExperimentTracker`, `ExperimentTracker`, `backfill_runs`, `collect_agent_metadata`, `collect_subagents_summary`), persisting run-level (`~/.microharness/experiments.csv`) and per-task (`~/.microharness/experiments_tasks.csv`) agent versions, git commit/dirty state, configurations, active preset, subagent presets, and scores/token telemetry automatically across benchmark runs and `--resume`.
- **Experiments CLI:** Added `microharness experiments backfill` and `microharness experiments list` to import existing saved reports and inspect runs directly from the terminal.

## [0.1.21] - 2026-11-26

### Added
- **Atomic multi-hunk `edit_file`:** Added `apply_text_edits` (`core/editing.py`) and updated `EditFileTool` / `Environment.edit_file` / `ReadOnlyEnvironment` / `GuardedEnvironment` / `core/tracer.py` to support sequential `edits: [{old_str, new_str}, ...]` batches with atomic all-or-nothing rollback.
- **Advertised `edit_file(path, edits)` schema:** Simplified the LLM tool schema to require `edits` directly (preserving internal `old_str`/`new_str` fallback compatibility in `EditFileTool.execute`).
- **Brace expansion in `glob`:** Added `{a,b}` alternative support to `_compile_glob_pattern` in `core/tools.py` (fixing failures on patterns such as `**/*.{ts,tsx,json,md}`).
- **Project changelog:** Added `CHANGELOG.md` documenting releases `0.1.0` through `0.1.21`.

## [0.1.20] - 2026-11-24

### Added
- **Benchmark task exclusions & `arm64` guard (#38):** Added `!term` / `-term` exclusion filters to `benchmarks/runner.py`, `benchmarks/harbor.py`, and `benchmarks/mini_swe.py`, and automatically skip `narwhals-rolling-window-suite` on `arm64` hosts where prebuilt wheels fail.

## [0.1.19] - 2026-11-24

### Added
- **Dedicated read-only inspection tools (#37):** Added `grep`, `glob`, and `git_read` (`parallel_safe=True`), switched `explore` and `reviewer` subagent presets to `[read_file, grep, glob, git_read]`, and surfaced explicit `read-only` access labels in `render_subagents_index`.

### Fixed
- **Shell chaining validation:** Fixed `&&` / `||` operator parsing in `core/environment.py`.

## [0.1.18] - 2026-11-24

### Fixed
- **Container skills & capped subagents (#36):** Skip host repository skills inside container sandboxes and ensure subagents that hit `max_steps` produce a structured wrap-up summary.

## [0.1.17] - 2026-11-23

### Fixed
- **Benchmark ergonomics & metadata (#35):** Added multi-task filter support, deferred live context-window probing until needed, tightened task filter matching, and fixed macOS curses test compatibility.

## [0.1.16] - 2026-11-23

### Fixed
- **Sandbox project discovery (#34):** Discovered project `.microharness/` config, subagent presets, and project skills inside sandbox workspaces without duplicate discovery.

## [0.1.15] - 2026-11-22

### Fixed
- **Subagent context & spill logs (#33):** Resolved per-subagent model context windows, bumped default `bash_timeout` to `300s`, and prevented log spill file collisions.

## [0.1.14] - 2026-11-22

### Added
- **UTC trace timestamps (#32):** Added ISO-8601 UTC timestamps to trajectories and run traces.

## [0.1.13] - 2026-11-22

### Fixed
- **TUI interaction polish (#31):** Required leading `/` for slash commands, added mouse/keyboard scrolling, unified `Enter`/`Tab` input behavior, and added visual turn separators.

## [0.1.12] - 2026-11-21

### Changed
- **Declarative defaults (#30):** Centralized operational defaults in `core/defaults.json` and `core/providers.json`, and raised the default fallback context window to `256k`.

## [0.1.11] - 2026-11-21

### Added
- **Dynamic context-window discovery (#29):** Auto-detected model context windows from provider `/models` endpoints.

## [0.1.10] - 2026-11-21

### Fixed
- **Docker path resolution & fail-fast HTTP errors (#28):** Resolved container relative paths cleanly and failed fast on non-retryable `4xx` HTTP responses instead of burning retry budgets.

## [0.1.9] - 2026-11-21

### Fixed
- **Permissions & review cleanup (#27):** Added `/permissions ro` alias, deduplicated config/environment helpers, and removed dead hook code.

## [0.1.7] - 2026-11-21

### Added
- **Lifecycle hooks & loop guardrails (#25):** Added `HookRegistry` (`pre_turn`, `post_turn`, `pre_step`, `post_step`, `pre_tool`, `post_tool`), built-in `python_syntax_diagnostics` via `ast.parse`, and `doom_loop_detection`.
- **Checkpoints & permission guardrails (#26):** Added pre-turn git/file checkpoints with `/undo`, `GuardedEnvironment` (`auto`/`ask`/`read-only`/`ro`), and Docker resource limits.

### Fixed
- **Hooks & Python 3.12+ proxy compatibility:** Fired `post_step` on final steps, passed turn outcome to `post_turn`, and preserved `ContainerEnvironment` protocol compliance in `GuardedEnvironment`.

## [0.1.5] - 2026-11-21

### Fixed
- **Preset defaults:** Tightened read-only preset defaults for subagent roles.

## [0.1.4] - 2026-11-21

### Added
- **KV-cache friendly memory compaction (#24):** Added immutable prefix preservation, `prompt_tokens`-calibrated budgeting, structured compaction summaries, and read-only Docker `/logs` inspection.
- **Resilient editing & parallel reads (#21):** Extracted `core/editing.py` with whitespace/dedent fallback and `difflib` closest-match hints, enabled `parallel_safe` on `read_file`, and improved JSON parse error feedback.
- **Subagent isolation hardening (#22):** Hardened `ReadOnlyEnvironment` isolation, prevented concurrent write-worker races, and added configurable `max_steps` per preset.

## [0.1.3] - 2026-11-20

### Added
- **Subagent orchestration (#14):** Added `SubagentTool` (`parallel_safe=True`), `.microharness/agents/` Markdown presets (`explore`, `worker`, `reviewer`), concurrent `tasks` batching, and per-call `bash` timeout up to `1800s`.

### Fixed
- **Provider routing & reasoning replay:** Prevented non-local global endpoints from hijacking local presets, and preserved assistant `reasoning` / `reasoning_details` / `reasoning_content` across tool turns.

## [0.1.2] - 2026-11-17

### Added
- **`finish` tool & sandbox hardening (#12):** Added explicit `FinishTool`, Docker `--network none` isolation, bash timeout hardening, and preserved trailing newlines in `get_git_patch`.
- **Static type checking & CI (#8, #13):** Added GitHub Actions CI (`ruff`, `ty`, `pytest` across Python 3.11–3.13), CodeQL security scanning, and `.pre-commit-config.yaml`.

## [0.1.1] - 2026-11-15

### Added
- **Global auth store & Vercel AI Gateway (#9, #10, #11):** Added global credential storage, CLI login, `/login` command, Vercel AI Gateway provider support, and CodeQL secret-taint hardening.

## [0.1.0] - 2026-11-08

### Added
- **Initial PyPI release (#1–#7):** Modular stdlib-only core (`Model`, `Tool`, `Evaluator` protocols), curses TUI with caret editing and `/help` command router, local provider presets, Amazon Bedrock OpenAI-compatible shim with SigV4/SSO auth, cascading `AGENTS.md` and skills discovery, Mini-SWE & DeepSWE-mini benchmark runners, and PyPI OIDC Trusted Publishing workflow (`.github/workflows/publish.yml`).
