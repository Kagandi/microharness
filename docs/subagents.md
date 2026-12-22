# Subagents

`microharness` supports delegating isolated subtasks to child agent loops via the `subagent` tool (`core/subagents.py`). Each child starts with a clean `Memory` (zero parent context bias), scoped tools, and optional model/effort overrides.

---

## Built-in Subagent Presets

| Name | Access | Default Tools | Purpose |
| :--- | :--- | :--- | :--- |
| `explore` | Read-only | `read_file`, `grep`, `glob`, `git_read` | Fast codebase search and discovery |
| `reviewer` | Read-only | `read_file`, `grep`, `glob`, `git_read` | Independent, adversarial read-only code review: builds a spec coverage matrix, audits boundaries/parity/test collisions, reports `VERDICT: CLEAN\|ISSUES_FOUND` + missing verification probes |
| `worker` | Read/Write | Inherits workspace tools (excluding recursive `subagent` and `code_mode`) | General-purpose implementation & test execution |
| `review-fix` | Read/Write | `read_file`, `write_file`, `edit_file`, `bash`, `grep`, `glob`, `git_read` | Blind adversarial review-and-fix from a clean context: adversarial tests, in-place fixes, `VERDICT:` report |

Read-only subagents execute inside `ReadOnlyEnvironment`, which blocks file writes and mutating operations.

---

## Blind `review-fix` & the `finish_review_gate` Hook

`review-fix` is a writable built-in subagent that starts from a clean `Memory`, treats its `task` message as the sole specification, inspects the change with `git_read`, reads every modified file plus callers and existing tests, builds a spec coverage matrix (including negations and equivalence-to-baseline clauses), sweeps numeric limits at 0/1/limit-1/limit/limit+1, asserts exact metric/counter values per spec category, runs differential probes against baseline modes end-to-end at default parallelism, writes and runs adversarial tests for suspected gaps before fixing, and re-runs every probe plus the relevant suite unfiltered. Its report starts with `VERDICT: CLEAN`, `VERDICT: FIXED`, or `VERDICT: UNRESOLVED`.

Use it on demand in any mode that exposes the `subagent` tool — interactive TUI/ACP, one-shot runs, or autonomous `Harness.run()` — by passing the original task **verbatim** as `task` (never a summary of the author's work). A same-model `review-fix` shares the implementer's blind spots, so for hard tasks run it asymmetrically with a different/stronger model — per call via the `model`/`effort` overrides, pinned in a preset-local `review-fix.md` frontmatter (`model:` / `effort:`), or configured on the gate itself (`finish_review_gate_model` / `finish_review_gate_effort` in config/preset frontmatter, `--finish-review-gate-model` / `--finish-review-gate-effort`, or the hook spec's `model`/`effort`), which puts the overrides in the block message and is enforced by the `subagent` tool itself when a call omits them, so proactive and interactive review calls run cross-model too — and measure pass rate against the extra tokens/latency over repeated runs. When the reviewer model is paid, also set `finish_review_gate_max_cost_usd` / `--finish-review-gate-max-cost-usd` (or preset frontmatter): the `subagent` tool enforces it as a per-pass cap even when the parent has no global `max_cost_usd`, and it tightens — never loosens — any global budget; prefer a cheap different-family flash/haiku-class reviewer for routine asymmetry and reserve frontier-priced models for capped, one-off reviews (verify current per-token pricing with the provider first, and note the cap still depends on provider cost telemetry):

```text
subagent(agent="review-fix", task="<original task instruction, verbatim>")
```

Optionally enforce it at completion time with `finish_review_gate` (config, preset frontmatter, `--finish-review-gate`, or `Harness(..., finish_review_gate=True)`; a `hooks` spec can override `agent` / `max_blocks` / `max_task_chars`). The gate evaluates **only** when the agent itself calls `finish` — it never runs on `max_steps`, `doom_loop`, timeouts, or other harness-driven stops. After edits it blocks `finish` with the verbatim original task until a successful `review-fix` call covers the latest diff (a failed call does not count; post-review edits require a fresh review), then lets the parent address `UNRESOLVED` findings and finish. In interactive conversations the gate only fires when the agent calls `finish` (a plain-text turn end never triggers it), and the instructions it hands over are the session's genuine user turns — `review-fix` treats later user turns as superseding earlier ones on conflict. Nudges are capped per edit cycle (`finish_review_gate_max_blocks`, default `1`) so a run can never deadlock, and edit-free runs are unblocked. The parent needs the `subagent` tool in its tool surface. The gate is **opt-in only**: no preset enables it or ships `review-fix` by default (removed from `skilled-solo` after DeepSWE-mini evaluations showed same-model `review-fix` produced `0` task flips at `~24%` extra prompt token cost). Built-in `review-fix` remains available whenever `subagent` is included in `tools` or targeted via `--from-run --subagent review-fix`, and `finish_review_gate` can be disabled at any time with `--no-finish-review-gate` or `disabled_hooks: ["finish_review_gate"]`.

### Re-running `review-fix` from a checkpoint (without re-running the parent)

A finished run is its own checkpoint: `runs/<task_id>/trace.json` stores the original instruction and `patch.diff` stores the parent's resulting workspace diff (there is no model-weight checkpoint — the checkpoint is the task + workspace state). `--review-from-run <RUN_DIR>` loads that checkpoint and launches one standalone `review-fix` per `--reviewer-model` (repeatable, in order), each in a fresh copy of `--dir` with the checkpoint patch applied, so reviewers never see each other's edits and the original workspace is untouched. Patch reconstruction covers tracked/committed/non-ignored untracked changes but cannot represent gitignored/generated files; to capture the workspace **exactly as the parent finished**, enable `checkpoint_workspace_snapshot` (config/preset frontmatter, `--checkpoint-workspace-snapshot`, or `Harness(..., checkpoint_workspace_snapshot=True)`, default `false` in `core/defaults.json`) and each finished run also copies its workspace verbatim to `<RUN_DIR>/workspace_snapshot/` — a later `--review-from-run` then restores that snapshot directly (no base `--dir` or patch application needed, recorded as `"workspace_source": "workspace_snapshot"` in `summary.json`). Variants run sequentially — parallel write-capable batches on one workspace are rejected by design — and each writes `output.txt`, `patch.diff` (its fixes on top of the checkpoint), and a shared `summary.json` under `--reviewer-out` (default `<RUN_DIR>/reviews`). `--reviewer-effort`, `--reviewer-max-cost-usd` (per-variant cap), and `--reviewer-max-steps` apply to every variant:

```bash
uv run python main.py --dir <base-workspace> \
  --review-from-run runs/<task_id> \
  --reviewer-model muse-ember-1.1 --reviewer-model deepseek --reviewer-model haiku-5.5 \
  --reviewer-max-cost-usd 0.25
```

`--dir` must be the workspace at its pre-parent (base) state so the checkpoint patch applies cleanly (unless a workspace snapshot exists, above); a mismatched patch fails loudly before any reviewer model is called. With `--harbor-task <TASK_DIR>` (requires `--review-from-run` or `--from-run`), each variant instead runs inside the Harbor task's Docker image from `task.toml` (`docker_image`/`init_workdir`/network): the image's baked workdir is synced into the copy, the checkpoint snapshot or patch is applied inside the container, and reviewer bash never touches the host — full filesystem isolation plus the task's exact toolchain (`go`, `stestr`, …) instead of host substitutes. Result patches are collected against the checkpoint copy's base commit, so reviewers that commit still yield a patch. Reviewer bash is additionally leak-guarded (mode `ask` with a handler denying commands that reference outside-workspace paths or verifier/run-history markers such as `trace.json`, `test.patch`, `grader`, or `~/.microharness/runs`) and the `review-fix` prompt forbids leaving the workspace — defence in depth against mining host run histories for verifier output, not a kernel sandbox against a determined model. For an interactive session whose files are already implemented in place, resume it (`--resume`) and call `review-fix` subagents on demand instead — those run sequentially in the live workspace, so later reviewers see earlier reviewers' fixes.

### Generalized checkpoint replay & branching (`--from-run`)

Beyond standalone `review-fix` sweeps, `--from-run <RUN_OR_SUITE_DIR>` loads either a single run directory (`trace.json` / `trajectory.jsonl`, `patch.diff`, `workspace/`, `workspace_snapshot/`) or an entire suite run directory (`*_report.json` or child run folders) and branches from it with arbitrary configuration swaps:

- **End or mid-run branching (`--from-step N`)**: Omit `--from-step` to branch from the finished run state, or pass `--from-step N` to slice `trajectory.jsonl` at step `N`. `--mid-run-workspace auto` (default, from `core/defaults.json`) reconstructs the workspace cleanly whenever deterministic `write_file` / `edit_file` calls and read-only `bash` allow exact reconstruction (or when suffix steps after `N` made no mutations), and fails loudly on ambiguous mid-run `bash` / write-capable subagent mutations unless `--mid-run-workspace replay-edits`, `end`, or `base` is explicitly chosen.
- **Arbitrary execution target (`--subagent`)**: Defaults to `parent` (direct parent `AgentLoop` continuation from reconstructed `Memory`, refreshing the system prompt if `--preset` changed and appending any positional follow-up instruction), or any built-in/preset/custom subagent such as `review-fix`, `worker`, `reviewer`, `explore`, or a preset-defined agent.
- **Configuration & model sweeps**: Swap `--model`, `--provider`, `--reasoning`, `--preset` (skills, prompts, tools), or pass repeatable `--variant-model` to sweep multiple models. Use `--only-failed` and `--task` to filter suite checkpoints, and `--jobs` for concurrent execution.
- **Automatic grading & lineage tracking**: Resolves `HarborEvaluator` (`--harbor-task` / `--harbor-suite` / auto-detected `datasets/deep-swe/tasks`), in-repo suite evaluators (`Mini-SWE`, `Compaction-Stress`, demos), or `--eval-cmd` (disable with `--no-eval`), and logs results with `checkpoint_source`, `checkpoint_step`, `replay_agent`, `checkpoint_source_passed`, and `checkpoint_workspace_source` into `experiments.csv` and `experiments_tasks.csv`.

```bash
# Branch failed DeepSWE-mini runs from step 18 with a swapped model + preset, graded in Docker:
uv run microharness --from-run runs/deepswe_baseline --only-failed --from-step 18 \
  --model openrouter/deepseek/deepseek-chat --reasoning high --preset skilled-solo \
  --harbor-suite datasets/deep-swe/tasks --docker-network none --jobs 2
```

---

## Custom Subagent Files (`.microharness/agents/*.md`)

Define custom subagents as Markdown files with optional YAML frontmatter in:

- **Global**: `~/.microharness/agents/*.md` (`[global]`)
- **Project**: `.microharness/agents/*.md` (`[project]`, shadows global and built-in presets)
- **Preset-scoped**: `<preset>/subagents/*.md` (see [Agent Config Presets](presets.md))

```markdown
---
name: security-reviewer
description: Audits diffs and auth logic for security flaws
tools: [read_file, grep, glob, git_read]
model: fast
effort: high
max_steps: 10
read_only: true
---
You are a focused security reviewer starting with a clean context.
Inspect changed files, trace authentication and trust boundaries, and report exact file paths and line numbers.
```

### Supported Frontmatter Fields

- `name`: Subagent identifier (defaults to filename stem).
- `description`: Shown in `Available Subagents` prompt index and `/agent`.
- `tools`: Comma-separated or YAML list (`read`, `write`, `edit` aliases supported).
- `model`: Model alias from `config.json` or `provider/model` spec.
- `effort` (aliases: `reasoning_effort`, `thinking`): Child reasoning effort override.
- `max_steps` (alias: `max_turns`): Step cap for the child loop (when unset, inherits `subagent_max_steps` from config, `null` by default).
- `read_only`: Enforce `ReadOnlyEnvironment` isolation (`true` / `false`).

---

## Parallel Delegation & Isolation

- **Concurrent Fan-Out**: Emitting multiple `subagent` tool calls in one turn or passing `tasks: [{agent, task, ...}, ...]` runs child loops concurrently and aggregates findings.
- **Parallel Write-Capable Workers (Optional Worktree Plugin)**: By default, write-capable subagents (`worker`, `review-fix`) are serialized on the shared workspace to prevent edit races. Enable the opt-in [`plugins/worktree/`](plugins.md#pluginsworktree-git-worktree-subagent-isolation-opt-in) plugin (`--worktree-isolation` or `"enable_worktree_isolation": true`) to isolate concurrent or Best-of-N `worker` runs in temporary git worktrees (supporting `.worktreeinclude`, optional verification, `patch.diff` capture, `worktree_apply_on_success` defaulting to `true`—set `false` for Best-of-N—and deterministic cleanup on failure/timeout/`Esc`/`Ctrl+C`). Note: OS ports and global lockfiles outside the worktree are not isolated.
- **Safety Boundaries**:
  - Child subagents do not recursively invoke `subagent` or `code_mode` (preventing bypass of child tool allowlists).
  - Read-only subagents (`explore`, `reviewer`, `read_only: true`) never share mutable write paths with concurrent `worker` subagents.
  - Subagents that reach `max_steps` produce a structured wrap-up summary of findings/progress so work is not lost.
  - Each subagent resolves its own model context window independently (`per-subagent` cap).

---

## Interactive Usage (`/agent`)

In the interactive CLI or TUI:

```text
/agent                     # List built-in and discovered subagents
/agent reviewer            # Inspect reviewer's tools, model, effort, and max_steps
/agent explore Find all callers of ToolRegistry.dispatch
```

Tab autocomplete works for `/agent` names in the TUI, and live child-step action lines stream inline while a subagent executes.

---

## Empirical Guidelines & Cost Trade-Offs

Findings from `DeepSWE-mini` multi-agent sweeps and frontier cost simulations highlight when subagent delegation helps vs. hurts:

- **Match model size to role:** Small local models (e.g., `1.7B`) handle bounded read-only `explore` searches cleanly, but spin in long loops when assigned mutating `worker` edits.
- **Avoid tight `max_steps` caps on `explore` and `reviewer`:** Small step caps (`15`–`35`) often halt `reviewer` mid-inspection before returning a synthesis. Leave `max_steps` unset or use generous insurance caps (`100`+).
- **Skills vs. same-model `review-fix` vs. cross-model `reviewer`:** On `DeepSWE-mini`, req-by-req skills in the main loop reached `11/15` (`0.9972`) with `0` subagent calls, whereas adding same-model `muse-ember-1.1` `review-fix` yielded `0` net flips (`11/15 -> 11/15`) and `0` partial-score change at `+531` steps (`24.4%` of prompt spend). Meanwhile, `main-reviewer` (bare main + `hy4-flash` read-only `reviewer`) scored `10/15` at baseline (`expr`/`yaegi` regressions vs. Bare Solo `11/15`) and recovered only `expr`/`yaegi` with req-by-req prompts while still failing `bandit`/`scc`/`termenv` (`0/3`), even when `hy4-flash` spotted defects textually—showing that sequential review waits can expire `5m` KV caches without beating skills-only solo when the reviewer/main handoff doesn't close the fix.
- **Cap review loops per user turn (`review_loop_guard`):** Unbounded re-reviewing (`4x–6x` passes/task) multiplies cost without commensurate gains; `review_loop_guard` in `core/hooks.py` caps `reviewer`/`review-fix` calls at `review_loop_max_per_turn` (`2` by default) per genuine user turn and resets on each new user message, keeping long multi-turn interactive sessions unrestricted while preventing single-turn review spin. See [Issue #15 Case Study](benchmarks.md#issue-15-case-study-req-by-req-verification-skills-vs-same-model-vs-cross-model).
- **When `Main + Explore + Workers` pays off:** Orchestrating workers for small single-repo bugfixes can burn more parent output tokens planning and reviewing than solving directly—and under frontier pricing (`$5/$25` or `$4/$20` per 1M tokens), keeping a full-context frontier parent orchestrating cheap `hy4-flash` workers roughly doubles total simulated cost (`~$97 -> ~$199` across 15 `DeepSWE-mini` tasks). Subagent workers pay for themselves when delegation collapses the parent's own context and step count on large multi-module repositories, or when inverting the flow (**fast cheap main + frontier review** on unresolved failures, cutting simulated frontier cost by `41%–80%`).
