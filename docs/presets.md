# Agent Config Presets

A **preset** is a self-contained directory that packages a runnable agent persona—its system prompt, model/runtime defaults, subagents, custom tools, progressive-disclosure skills, and slash commands—into one portable bundle.

!!! note "Reference presets in `examples/presets/`"
    Unlike the built-in subagent roles (`explore`, `reviewer`, `worker`) and provider profiles (`core/providers.json`), agent config presets are opt-in via `--preset` / `preset=...`. Ready-to-run experiment and reference presets live under [`examples/presets/`](https://github.com/Kagandi/microharness/tree/main/examples/presets) — run them by path (`--preset ./examples/presets/<name>`) or copy them into `~/.microharness/presets/`.

## Directory Layout

Place presets under `~/.microharness/presets/<name>/` (global, trusted) or `.microharness/presets/<name>/` (project-local, shadows global presets sharing the same ID), or load any folder directly by path.

```text
~/.microharness/presets/
└── paper-researcher/
    ├── agent.md          # YAML frontmatter + base system prompt (or AGENT.md)
    ├── config.json       # Optional JSONC overrides (HarnessConfig, hooks, models)
    ├── subagents/        # Preset-scoped subagents (*.md or <name>/AGENT.md; agents/ also supported)
    ├── tools/            # Preset-scoped Python tool plugins (*.py)
    ├── skills/           # Preset-scoped skills (<name>/SKILL.md or *.md)
    └── commands/         # Optional preset-scoped slash commands (*.md)
```

---

## Usage

```bash
# List discovered presets (global + project)
uv run microharness --list-presets        # alias: --list-agents

# Run with a named preset (matched by directory ID or frontmatter display name)
uv run microharness --preset paper-researcher "Summarize the attached paper"
uv run microharness --agent "Paper Researcher" --batch "Summarize the attached paper"

# Or load a preset from any filesystem path
uv run microharness --preset ./path/to/my-preset
```

Inside an interactive session or TUI, `/preset` (or `/presets`) displays the active preset and lists all available presets, and `/status` includes the active preset banner.

In Python:

```python
from microharness import Harness

harness = Harness(
    model=my_model,
    workspace_dir=".",
    preset="paper-researcher",
)
```

---

## `agent.md` Frontmatter Reference

`agent.md` (or `AGENT.md`) uses optional YAML frontmatter followed by the Markdown body, which replaces `DEFAULT_SYSTEM_PROMPT` as the root agent's base system prompt.

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `name` | string | Human-readable display name (defaults to directory name) |
| `description` | string | One-line summary shown in `--list-presets` and `/preset` |
| `model` | string | Model alias from `config.json` or `provider/model` spec (overridden by `--model`) |
| `provider`, `endpoint`, `api_key` | string | Optional provider/endpoint overrides |
| `reasoning_effort` (`effort`, `thinking`, `reasoning`) | string | `low`, `medium`, `high`, `xhigh`, `max`, numeric token budget, or `off` |
| `cache_ttl` | string | `5m`, `1h`, or `off` |
| `permission_mode` | string | `auto`, `ask`, or `read-only` |
| `enable_mcp`, `mcp_mode`, `mcp_auto_direct_max_tools` | bool / string / int | Enable MCP (`true`), set exposure mode (`progressive`, `direct`, `code_mode`, `auto`), or tune auto direct tool threshold |
| `tools` | list / CSV | Tool allow-list (`read`/`write`/`edit` aliases supported; `[]` disables all tools; `*`/`all` or omitted allows all) |
| `disable_default_tools` | bool | Skip registering built-in coding tools (`bash`, `read_file`, etc.) |
| `auto_discover_tools`, `allow_network_tools` | bool | Control plugin auto-discovery and network tool filtering |
| `sandbox`, `docker`, `docker_image`, `docker_network` | bool / string | Execution environment defaults |
| `max_steps`, `max_context_tokens`, `max_tool_tokens`, `bash_timeout`, `subagent_max_steps`, `max_cost_usd` | int / float / `null` | Budget and timeout defaults |
| `disabled_hooks` | list / CSV | Hook names to disable (supports inline or YAML `- item` lists) |
| `finish_verification_gate` | bool | Require a passing verification command after edits before `finish` (default `false`) |
| `finish_gate_require_unfiltered` | bool | Reject filtered/subset test runs (e.g., `pytest -k`, `go test -run`, `cargo test <filter>`, `jest -t`) when clearing `finish_verification_gate` (default `false`) |
| `finish_review_gate` | bool | Block `finish` after edits until the `review-fix` subagent runs from a clean context on the original task (default `false`; requires the `subagent` tool in `tools`) |
| `finish_review_gate_model`, `finish_review_gate_effort` | string | Model/effort the gate asks the agent to pass to `review-fix` for asymmetric cross-model review (default `null`: inherit parent model/effort) |
| `finish_review_gate_max_cost_usd` | float | Maximum USD spend for one `review-fix` pass (default `null`: no per-review cap beyond global `max_cost_usd`) |
| `checkpoint_workspace_snapshot` | bool | Copy the exact finished workspace to `<run_dir>/workspace_snapshot` at run end for verbatim `--review-from-run` restore (default `false`) |
| `isolated` | bool | Shorthand setting all four `inherit_*` / `include_*` flags below to `false` |
| `include_builtin_subagents` | bool | Include built-in `explore`, `reviewer`, `worker`, and `review-fix` subagents (default `true`, or `false` when `isolated: true`) |
| `inherit_global` | bool | Inherit global `skills/`, `tools/`, `agents/`, `commands/`, `AGENTS.md`, and `hooks` |
| `inherit_project` | bool | Inherit project `.microharness/` config, `skills/`, `tools/`, `agents/`, and `commands/` |
| `include_workspace_agents_md` | bool | Append workspace `AGENTS.md` to the system prompt |

---

## Heterogeneous Multi-Model Combos

Multi-agent presets are most effective when different roles use different models or reasoning efforts—for example, pairing a strong reasoning model for the main loop with a fast, low-cost model for read-only exploration or a second model family for independent code review:

```yaml
# .microharness/presets/main-explore/agent.md
---
name: Main + Explore
description: DeepSeek main agent delegating broad discovery to Gemini Flash Lite
model: deepseek
reasoning_effort: high
include_builtin_subagents: false
tools: [bash, read_file, grep, glob, git_read, write_file, edit_file, subagent]
---
Delegate open-ended multi-file discovery to `explore` subagents; edit and test directly in the main loop.
```

```yaml
# .microharness/presets/main-explore/subagents/explore.md
---
name: explore
description: Fast read-only codebase exploration specialist
model: google/gemini-3.5-flash-lite
effort: low
tools: [read_file, grep, glob, git_read]
read_only: true
---
Search and read relevant files in parallel and report exact file paths, symbols, and line numbers.
```

Notes from benchmark runs:
- Setting `include_builtin_subagents: false` keeps `Available Subagents` scoped strictly to the subagents defined in the preset's `subagents/` folder.
- Avoid overly tight `max_steps` caps on subagents working in large repositories; leaving `max_steps` unset inherits `subagent_max_steps` (`null` by default).

---

## Precedence & Security Boundary

- **Config precedence (lowest to highest):** Built-in defaults → Global `~/.microharness/config.json` → Preset (`config.json`, then `agent.md` frontmatter) → Project `.microharness/config.json` (unless `inherit_project: false` / `isolated: true`) → Explicit CLI flags / `Harness(...)` kwargs.
- **Resource precedence:** Global → Preset → Project (later layers shadow earlier ones with the same ID).
- **Trust boundary (`tools/`, `mcp_servers`, & command hooks):** Presets discovered in `<global_dir>/presets/` are trusted automatically. Presets loaded from a repository (`.microharness/presets/`) or an explicit path (`--preset ./dir`) have their `tools/*.py` plugins, `mcp_servers` entries, and command hooks skipped unless `--trust-project-tools` (or `"trust_project_tools": true` in `~/.microharness/config.json`) is set.

---

## Reference & Benchmark Presets (`examples/presets/`)

The repository includes the presets used in our Mini-SWE and DeepSWE-mini evaluations under [`examples/presets/`](https://github.com/Kagandi/microharness/tree/main/examples/presets):

| Preset | Architecture | Subagents / Skills | Usage |
| :--- | :--- | :--- | :--- |
| [`single-agent`](https://github.com/Kagandi/microharness/tree/main/examples/presets/single-agent) | Single coding loop (no subagent delegation) | Built-in coding + inspection tools | `uv run microharness --preset ./examples/presets/single-agent` |
| [`solo`](https://github.com/Kagandi/microharness/tree/main/examples/presets/solo) | Model-agnostic isolated solo baseline (`include_tool_docs: false`, no finish gate) | None (`bash`, `read_file`, `write_file`, `edit_file`) | `uv run microharness --preset ./examples/presets/solo --provider openrouter --model <model>` |
| [`solo-checklist`](https://github.com/Kagandi/microharness/tree/main/examples/presets/solo-checklist) | Model-agnostic isolated solo loop + inline 5-step checklist + `finish_verification_gate` (`finish_gate_require_unfiltered: true`, no skill-file hops) | None (`bash`, `read_file`, `write_file`, `edit_file`) | `uv run microharness --preset ./examples/presets/solo-checklist --provider vercel-token-pass --model deepseek/deepseek-v4.1-flash-1214` |
| [`hy4-solo`](https://github.com/Kagandi/microharness/tree/main/examples/presets/hy4-solo) | Legacy HY4-pinned isolated solo baseline (`model: hy4-flash`; prefer `solo` for other models) | None (`bash`, `read_file`, `write_file`, `edit_file`) | `uv run microharness --preset ./examples/presets/hy4-solo` |
| [`hy4-skilled`](https://github.com/Kagandi/microharness/tree/main/examples/presets/hy4-skilled) | Solo loop with structured skill gates | Skills: `spec-contract`, `adversarial-tests`, `self-review` | `uv run microharness --preset ./examples/presets/hy4-skilled` |
| [`skilled-solo`](https://github.com/Kagandi/microharness/tree/main/examples/presets/skilled-solo) | Model-agnostic solo loop + `finish_verification_gate` (`finish_gate_require_unfiltered: true`, no `subagent` overhead) | Skills: `spec-contract`, `adversarial-tests`, `self-review` | `uv run microharness --preset ./examples/presets/skilled-solo --provider vercel --model meta/muse-ember-1.1` |
| [`main-explore`](https://github.com/Kagandi/microharness/tree/main/examples/presets/main-explore) | Main developer + fast read-only discovery | Subagent: `explore` (`google/gemini-3.5-flash-lite`) | `uv run microharness --preset ./examples/presets/main-explore` |
| [`main-reviewer`](https://github.com/Kagandi/microharness/tree/main/examples/presets/main-reviewer) | Main developer + independent verbatim-spec code review | Subagent: `reviewer` (`hy4-flash`, read-only, requirement-by-requirement coverage matrix) | `uv run microharness --preset ./examples/presets/main-reviewer` |
| [`plan-explore-workers`](https://github.com/Kagandi/microharness/tree/main/examples/presets/plan-explore-workers) | Orchestrator planning & dispatching workers | Subagents: `explore` (`gemini-3.5-flash-lite`), `worker` (`hy4-flash`) | `uv run microharness --preset ./examples/presets/plan-explore-workers` |
| [`compaction-stress`](https://github.com/Kagandi/microharness/tree/main/examples/presets/compaction-stress) | Constrained context window (`16384` tokens, `trigger_ratio: 0.80`) | None (`bash`, `read_file`, `write_file`, `edit_file`) | `uv run microharness --preset ./examples/presets/compaction-stress --benchmark compaction-stress` |

### Choosing a Solo Tier

Empirical DeepSWE-mini ablations ([Issue #159](benchmarks.md#issue-159-case-study-solo-vs-solo-checklist-vs-skilled-solo)) show the right prompt ceremony depends on model family:

- **`solo`** — Lowest churn baseline (no prompt rules, no skill reads); best default for strong reasoning models like `deepseek/deepseek-v4.1-flash-1214` when minimizing steps and prompt tokens matters (`9/15` vs. `7/15` for `skilled-solo`).
- **`solo-checklist`** — Keeps `finish_verification_gate` (`finish_gate_require_unfiltered: true`) and a concise 5-step inline checklist (including preserving exported/public function signatures) with **zero extra `read_file` skill hops**. Cut steps `-11.4%` (`440 -> 390`) vs. `skilled-solo` on the 4-task `deepseek-v4.1-flash-1214` ablation and delivered the fastest runs on `aiomonitor` (`76` steps / `396s`) and `prometheus-typed-label-sorting` (`54` steps / `677s`).
- **`skilled-solo`** — Best suited to models that benefit from explicit staged verification skills (e.g., `tencent/hy4-flash`: `12/15` vs. `10/15`, `-17.6%` steps; `mistralai/mistral-5-flash`: `13/15`). Avoid assuming the 3-skill workflow helps every reasoning model: on `deepseek-v4.1-flash-1214` (`rest10`), it added `+14.4%` steps and `+38.3%` prompt tokens.

Override the preset's default `model` at runtime by passing `--model <provider/model>` (e.g., `uv run microharness --preset ./examples/presets/single-agent --model openai/gpt-4o`). For cost/accuracy trade-offs across single-loop, review, and planner/worker presets, see [Subagents — Empirical Guidelines](subagents.md#empirical-guidelines-cost-trade-offs) and [Benchmarks & Experiments](benchmarks.md#cost-token-economics).
