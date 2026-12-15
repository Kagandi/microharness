# Benchmarks & Experiments

`microharness` includes built-in benchmark harnesses and CSV experiment tracking under [`benchmarks/`](https://github.com/Kagandi/microharness/tree/main/benchmarks).

---

## Mini-SWE (Pure-Python Sanity Suite)

**Mini-SWE** is a fast, zero-Docker, 5-task engineering benchmark designed for rapid local sanity testing and loop verification:

1. `rate_limiter`: Token Bucket rate limiter losing fractional refills under rapid polling.
2. `circular_serializer`: Circular JSON serializer cycle detection & ISO-8601 formatting.
3. `auth_middleware`: HTTP auth middleware case-insensitive headers & whitespace tolerance.
4. `lru_ttl_cache`: LRU cache with TTL updating existing keys & refreshing MRU order.
5. `query_builder`: SQL query builder AST precedence grouping & single-quote escaping.

```bash
# Run all 5 Mini-SWE tasks
uv run microharness --benchmark mini-swe

# Filter to specific tasks (supports comma-separated IDs and !exclusions)
uv run microharness --benchmark mini-swe --task rate_limiter,query_builder
uv run microharness --benchmark mini-swe --task "!circular_serializer"
```

### Anti-Cheating Evaluator (`PristineTestEvaluator`)

Evaluators restore pristine test files before executing verification so an agent cannot pass by weakening or deleting test assertions. Results are printed as a terminal scorecard and exported to `~/.microharness/runs/benchmark_report.json`.

---

## Compaction-Stress & Multi-Module Debugging (`compaction-stress`)

Because standard 1-file `Mini-SWE` tasks finish before approaching `max_context_tokens`, **`Compaction-Stress`** (`benchmarks/compaction.py`) supplements smoke tests with 3 interacting multi-module debugging tasks packed with realistic service logs and migration specs under a bounded `compaction_stress_max_context_tokens` (`16384`, `trigger_ratio=0.80`, `compaction_stress_max_steps=25`) budget:

1. `log_cascade`: Sliding quota window boundary/high-water monotonicity, `Decimal` ledger precision & `request_id` idempotency, and quota-rejection rollback across `src/window.py`, `src/ledger.py`, and `src/pipeline.py`.
2. `schema_migration`: Deep tenant overlay isolation, falsy overrides, `x_*` extension retention, timeout precedence, list-of-dict ref resolution, and cycle detection across `src/overlay.py`, `src/migrations.py`, and `src/validator.py`.
3. `scheduler_deadlock`: Diamond DAG ordering, `NonRetryableError` abort + delay clamping, and cascading `BLOCKED` state propagation across `src/dag.py`, `src/retry.py`, and `src/executor.py`.

Each task is graded by `CompactionAwareEvaluator`, which reuses `PristineTestEvaluator` and additionally verifies `compactions >= 1` (`StepTrace.compaction_applied`) and post-compaction task completion alongside post-compaction cache-hit diagnostics:

```bash
# Run the 3-task compaction-stress suite (zero-Docker)
uv run microharness --benchmark compaction-stress

# Filter to one compaction-stress task
uv run microharness --benchmark compaction-stress --task log_cascade

# Apply the reusable compaction-stress preset (16384-token window, trigger_ratio=0.80) to any suite
uv run microharness --benchmark deepswe-mini --preset ./examples/presets/compaction-stress --docker
```

Verified baseline (`meta/muse-ember-1.1`, `high`, `--jobs 3`): **3/3 passed (100.0%)**, `1.00` mean score, `70.5s` total (`55.0%` overall cache hit; `log_cascade` `15` steps / `4` compactions / `12` post-compaction steps, `schema_migration` `18` steps / `7` compactions / `15` post-compaction steps, `scheduler_deadlock` `6` steps / `1` compaction / `3` post-compaction steps).

---

## MCP Exposure-Mode Benchmark (`mcp-mode`)

To measure when Code Mode saves tokens and turns versus Direct and Progressive tool disclosure ([#66](https://github.com/Kagandi/microharness/issues/66)), **`MCP-Mode`** (`benchmarks/mcp_mode.py`) pairs a deterministic pure-stdlib local `stdio` MCP server (`benchmarks/mcp_bench_server.py`) with 4 zero-Docker workloads graded by `McpAnswerEvaluator`:

1. `mcp_small_catalog_1shot`: **4 tools**, 1–2 targeted lookups (`checkout-api` owner & error budget).
2. `mcp_large_catalog_1shot`: **40 overlapping tools**, 1–2 targeted lookups (`checkout_v2_routing` flag & prod overrides).
3. `mcp_paginated_search_filter`: **40 tools**, scan 20 paginated audit-event pages (500 events) and filter by multi-field predicate.
4. `mcp_cross_resource_fanout_join`: **40 tools**, list 20 prod services and join per-service SLO + incident summaries (`41` MCP calls).

```bash
# Compare MCP exposure modes against the local stdio benchmark server (zero-Docker)
uv run microharness --benchmark mcp-mode --mcp-mode auto --runs-dir ~/.microharness/runs/mcp-auto
uv run microharness --benchmark mcp-mode --mcp-mode direct --runs-dir ~/.microharness/runs/mcp-direct
uv run microharness --benchmark mcp-mode --mcp-mode progressive --runs-dir ~/.microharness/runs/mcp-progressive
uv run microharness --benchmark mcp-mode --mcp-mode code_mode --runs-dir ~/.microharness/runs/mcp-code-mode

# Optional hybrid arm (non-deferred mcp_call alongside code_mode)
uv run microharness --benchmark mcp-mode --mcp-mode progressive --code-mode --runs-dir ~/.microharness/runs/mcp-hybrid
```

### Verified Results (`meta/muse-ember-1.1`, `high` & `low`, `--repeat 3`, `--jobs 1`)

| Arm (`high` reasoning) | Pass Rate | pass@3 / pass^3 | Steps | Duration | Prompt / Output | Cache Hit | Actual Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hybrid (`progressive` + `--code-mode`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `66` (`5.5`/trial) | `83.5s` | **`396.1k` / `12.7k`** (`90.1k` uncached) | `77.3%` | `$0.0000` |
| **Code Mode (`code_mode`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `76` (`6.3`/trial) | `84.0s` | `462.3k` / `14.5k` (**`89.7k` uncached**) | **`80.6%`** | `$0.0000` |
| **Direct (`direct`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `64` (`5.3`/trial) | `108.0s` | `1.17M` / `29.1k` (`383.1k` uncached) | `67.4%` | `$0.0000` |
| **Progressive (`progressive`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `95` (`7.9`/trial) | `229.2s` | `1.59M` / `34.7k` (`436.0k` uncached) | `72.6%` | `$0.0000` |

| Arm (`low` reasoning) | Pass Rate | pass@3 / pass^3 | Steps | Duration | Prompt / Output | Cache Hit | Actual Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Auto (`auto`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | **`62` (`5.2`/trial)** | **`105.0s`** | `371.1k` / `11.0k` (**`72.1k` uncached**) | **`80.6%`** | `$0.0000` |
| **Code Mode (`code_mode`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `64` (`5.3`/trial) | `121.9s` | **`362.4k` / `10.8k`** (`80.2k` uncached) | `77.9%` | `$0.0000` |
| **Hybrid (`progressive` + `--code-mode`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `65` (`5.4`/trial) | **`107.5s`** | `372.7k` / `11.6k` (**`79.1k` uncached**) | **`78.8%`** | `$0.0000` |
| **Progressive (`progressive`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `77` (`6.4`/trial) | `188.7s` | `1.06M` / `28.2k` (`420.4k` uncached) | `60.4%` | `$0.0000` |
| **Direct (`direct`)** | **12/12 (100.00%)** | `100.00%` / `100.00%` | `66` (`5.5`/trial) | `153.4s` | `1.23M` / `23.4k` (`426.2k` uncached) | `65.4%` | `$0.0000` |

- **Small-catalog 1-shot (4 tools):** `direct` is fastest/lightest in both `high` (`4.0` steps, `15.97k` mean input) and `low` (`4.0` steps, `15.70k` mean input).
- **Large-catalog 1-shot (40 tools):** `progressive` (`26.1k` `high`, `23.0k` `low`) and `code_mode` (`26.6k` `high`, `22.6k` `low`) avoid shipping all 40 schemas on every turn (`direct`: `43.6k` mean input).
- **Paginated filter (20 pages) & fan-out join (20 services × 2 calls):** `hybrid` and `code_mode` filter/aggregate in-sandbox and cut total input tokens by **`66%–75%` (`high`) / `65%–70%` (`low`)** (**`~10×–13×` on pagination**), cutting uncached input tokens by **`~77%–81%`** and output tokens by **`~50%–62%`**.
- **Behavior across all `96` trials (`48` `high` + `48` `low`, `96/96` identical ground-truth `answer.json`):** At both `high` and `low` reasoning, `hybrid` spontaneously chose `mcp_call` for 1-shot lookups and `code_mode` for pagination and fan-out joins with **zero tool errors** (`code_mode`-only had `1` runtime traceback retry at `high`, `0` at `low`). At `low`, skipping long reasoning chains even trimmed `code_mode` / `hybrid` tokens slightly (`362.4k` / `372.7k` vs `462.3k` / `396.1k`).

#### Counterfactual API Cost Across Model Tiers (`high` / `low`, `N=3`, 12 trials/arm)

Simulated from the observed `high` (`low`) `(uncached_input, cached_input, output)` totals above using Vercel AI Gateway / provider per-1M rates:

| Model Tier (`in / cache / out` per 1M) | `auto` (`low`) | `hybrid` (`high` / `low`) | `code_mode` (`high` / `low`) | `direct` (`high` / `low`) | `progressive` (`high` / `low`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tencent/hy4-flash`** (`$0.070 / $0.003 / $0.281`) | **`$0.0090`** | `$0.0108 / $0.0097` | `$0.0115 / $0.0094` | `$0.0374 / $0.0388` | `$0.0437 / $0.0393` |
| **`meta/muse-spark-1.3-contributor`** (`$0.10 / $0.002 / $0.20`) | **`$0.0100`** | `$0.0122 / $0.0108` | `$0.0126 / $0.0107` | `$0.0457 / $0.0489` | `$0.0529 / $0.0489` |
| **`deepseek-v4.1-flash-1214`** (off-peak `$0.15 / $0.003 / $0.60`) | **`$0.0183`** | `$0.0221 / $0.0197` | `$0.0233 / $0.0194` | `$0.0773 / $0.0804` | `$0.0897 / $0.0819` |
| **`google/gemini-3.5-flash`** (`$1.50 / $0.15 / $9.00`) | **`$0.2518`** | `$0.2957 / $0.2666` | `$0.3207 / $0.2600` | `$0.9556 / $0.9703` | `$1.1396 / $0.9799` |
| **`openai/gpt-5.4`** (`$2.50 / $0.25 / $15.00`) | **`$0.4197`** | `$0.4928 / $0.4444` | `$0.5344 / $0.4333` | `$1.5926 / $1.6172` | `$1.8993 / $1.6332` |
| **`anthropic/claude-sonnet-4.6`** (`$3.00 / $0.30 / $15.00`) | **`$0.4707`** | `$0.5531 / $0.4988` | `$0.5979 / $0.4875` | `$1.8237 / $1.8706` | `$2.1749 / $1.8756` |

- **Adaptive routing (`--mcp-mode auto`):** With `mcp_auto_direct_max_tools = 6`, `auto` routes `mcp_small_catalog_1shot` (`4` tools) to `direct` (`4.0` steps, `15.70k` mean input) and Suites B/C/D (`40` tools) to `code_mode`, achieving the lowest uncached input (`72.1k`), highest cache hit (`80.6%`), fewest steps (`62`), fastest duration (`105.0s`), and lowest counterfactual API cost across all `low`-reasoning arms (`$0.0090` on `hy4-flash` / `$0.4707` on Sonnet 4.6).
- **Real-world MCP & zero-MCP Docker validation (`meta/muse-ember-1.1`, `high`):**
  - On real `stdio` servers (`chrome-devtools-mcp` `37` tools, `uvx mcp-server-git` `14` tools), `--mcp-mode auto` selected `code_mode` (`mcp_call` deferred) on both and passed `2/2` (`1.00`): `chrome-devtools-mcp` finished in `6` steps / `13.6s` / `51,376` in (`12,280` uncached, `-72.6%` vs `direct` `187,657`), and `mcp-server-git` finished in `9` steps / `36.0s` / `127,366` in (`37,362` uncached, `-66.4%` vs `progressive` `378,600` and `-67.2%` vs `direct` `387,754`).
  - On Docker `DeepSWE-mini` (`ofetch,textual` under `--docker --docker-network none`), where host MCP servers are skipped (`0` connected servers), `--mcp-mode auto` suppressed `code_mode` and kept only the standard coding tools (`8.94M` prompt tokens vs `9.21M` with standalone `--code-mode`, `94.4%` cache hit, `$0.0000`, `ofetch` passed `1.00`, `textual` partial `0.9875`).

---

## DeepSWE-mini (Harbor Format & Docker)

`microharness` natively supports **DeepSWE-mini** (16 curated real-world repositories across Python, Go, and TypeScript):

- Parses Harbor `task.toml` metadata using Python 3.11's standard library `tomllib`.
- Pulls task container images, mounts behavioral verifiers, captures `model.patch`, and grades via `tests/grader.py`.
- Automatically skips `narwhals-rolling-window-suite` on `arm64` hosts where prebuilt wheels fail.

```bash
# Clone task definitions once
git clone --depth 1 https://github.com/datacurve-ai/deep-swe datasets/deep-swe

# Run the suite inside Docker
uv run microharness --benchmark deepswe-mini --docker

# Run tasks concurrently (--jobs) or across repeated trials (--repeat) for pass@k / pass^k
uv run microharness --benchmark deepswe-mini --jobs 4 --repeat 3 --docker

# Run a single task with custom budgets
uv run microharness --benchmark deepswe-mini --task aiomonitor --max-steps 500 --timeout 7200 --docker

# Run via Datacurve Pier adapter (benchmarks/pier_agent.py)
uvx --from datacurve-pier pier run -p datasets/deep-swe/tasks/aiomonitor-task-snapshots-diff \
  --agent-import-path benchmarks.pier_agent:MicroharnessAgent --env docker
```

---

## Experiment Tracking (`microharness experiments`)

Benchmark runs automatically upsert run-level summaries (`~/.microharness/experiments.csv`) and per-task outcomes (`~/.microharness/experiments_tasks.csv`) via `benchmarks/experiments.py` and `benchmarks/cli.py`, recording:

- `harness_version`, `git_commit`, dirty state
- Active `preset`, `subagents`, model configuration
- Pass/fail scores, `repeat` / `attempt` / `pass@k` / `pass^k`, `max_cost_usd`, durations, token/cache telemetry, and provider-reported USD cost (`total_cost_usd`, plus parent/subagent breakdown columns `subagent_steps`, `subagent_*_tokens`, `parent_cost_usd`, and `subagent_cost_usd` in `experiments_tasks.csv`, including backfill recovery from saved `trace.json` telemetry)

```bash
# Inspect recent benchmark runs
uv run microharness experiments list --limit 20

# Backfill historical *_report.json and standalone trace.json runs into CSV
# (skips interactive/ACP sessions: interactive_session_*, tui_session_*, acp_sess_*, acp_load_*, acp_fork_*)
uv run microharness experiments backfill

# Export sanitized Markdown tables for specific runs (add --detailed for Steps/Task, Prompt/Output tokens, and Cost/Pass)
uv run microharness experiments export --suite DeepSWE-mini --min-tasks 15
uv run microharness experiments export --suite DeepSWE-mini --min-tasks 15 --detailed
```

---

## DeepSWE-mini Benchmark Results

Recorded runs from `~/.microharness/experiments.csv` under Docker sandboxing (`--max-steps 500`). On `arm64` hosts, `narwhals-rolling-window-suite` is skipped automatically (`15/16` tasks). The preset definitions used in these evaluations live under [`examples/presets/`](https://github.com/Kagandi/microharness/tree/main/examples/presets) (see [Agent Config Presets](presets.md#reference-benchmark-presets-examplespresets)).

![DeepSWE-mini Progression by Harness Version and Model](assets/deepswe_progression.svg)

<!-- BENCHMARK_RESULTS:START -->
| Run | Version | Model | Preset | Pass Rate | pass@k / pass^k | Mean Score | Steps | Duration | Cache Hit | Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp-hy4-skilled-v0123` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-skilled` | **12/15 (80.00%)** | — | `0.9955` | `1236` | 4.26h (15346s) | `97.6%` | — |
| `exp-hy4-solo-v0123` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-solo` | **10/15 (66.67%)** | — | `0.9918` | `1500` | 3.18h (11437s) | `97.6%` | — |
| `deepseek-flash-suite` | pre-`0.1.22` | `deepseek-flash` (`high`) | — | **11/16 (68.75%)** | — | `0.8683` | `1868` | 4.36h (15687s) | `98.1%` | — |
| `muse-ember-1.1-deepswe-mini` | `0.5.0` | `meta/muse-ember-1.1` (`high`) | — | **11/15 (73.33%)** | — | `0.9967` | `1100` | 3.23h (11645s) | `80.4%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-deepswe-mini` | `0.6.0` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **12/15 (80.00%)** | — | `0.9981` | `1126` | 1467.0s | `85.6%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-repeat3` | `0.6.0` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **33/45 (73.33%)** | `80.00%` / `60.00%` | `0.9967` | `3438` | 5.41h (19463s) | `83.8%` | `$0.0000` |

### Per-Task Breakdown

| Task | `exp-hy4-skilled-v0123` | `exp-hy4-solo-v0123` | `deepseek-flash-suite` | `muse-ember-1.1-deepswe-mini` | `muse-ember-1.1-skilled-solo-deepswe-mini` | `muse-ember-1.1-skilled-solo-repeat3` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `aiomonitor-task-snapshots-diff` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `bandit-structured-nosec-directives` | PASS (1.00) | FAIL (0.99) | FAIL (1.00) | FAIL (1.00) | FAIL (0.99) | 0/3 PASS |
| `dasel-html-document-format` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `dynamodb-toolbox-lazy-recursive-schemas` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `expr-try-catch-errors` | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 2/3 PASS |
| `ipython-session-bundle-replay` | PASS (1.00) | FAIL (0.98) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `koota-composite-trait-aspects` | FAIL (0.99) | PASS (1.00) | FAIL (0.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `narwhals-rolling-window-suite` | — | — | FAIL (0.00) | — | — | — |
| `ofetch-per-origin-circuit-breaker` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `prometheus-transactional-reload-status` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 2/3 PASS |
| `prometheus-typed-label-sorting` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `scc-bounded-memory-spilling` | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.99) | FAIL (0.99) | 0/3 PASS |
| `termenv-preserve-ansi-resets` | FAIL (0.97) | FAIL (0.99) | PASS (1.00) | FAIL (0.98) | FAIL (0.99) | 0/3 PASS |
| `textual-kitty-key-phases` | FAIL (0.97) | FAIL (0.91) | FAIL (0.94) | FAIL (0.99) | PASS (1.00) | 2/3 PASS |
| `valibot-recursive-schema-composition` | PASS (1.00) | PASS (1.00) | FAIL (0.96) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
| `yaegi-go-embed-directives` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS |
<!-- BENCHMARK_RESULTS:END -->

### Cost & Token Economics

Published `DeepSWE-mini` runs prioritize affordable fast models over flagship pricing:

- **`exp-hy4-skilled-v0123`** (`tencent/hy4-flash`, `$0.035/$0.0015/$0.1405` per 1M tokens): **`$0.3409` total** (`$0.0284/pass`) across 15 tasks (`100.81M` prompt tokens, `97.6%` cached, `769.7k` completion tokens). Removing bloated main-loop schemas (`--no-tool-docs` + opt-in `--inspection-tools` in `v0.1.23`) lifted the exact same 3-skill preset from `7/15 (46.7%, $0.3655)` in `v0.1.22` to **`12/15 (80.0%, $0.3409)`** in fewer steps (`1,236` vs. `1,500` for `hy4-solo`).
- **`exp-hy4-solo-v0123`** (`tencent/hy4-flash`): **`$0.3759` total** (`$0.0376/pass`) across 15 tasks (`115.56M` prompt tokens, `97.6%` cached, `782.9k` completion tokens).
- **`deepseek-flash-suite`** (`deepseek-flash` off-peak `$0.15/$0.003/$0.60`): **`$1.3198`** across the 15 ARM64-compatible tasks (`11/15`, `$1.44–$2.87` across all 16 tasks off-peak → peak).
- **`muse-ember-1.1-deepswe-mini`** (`meta/muse-ember-1.1`, bare default, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$4.4323` counterfactual at `meta/muse-ember` rates `$0.10/$0.004/$0.50`) across 15 tasks (`11/15`, `139.18M` prompt tokens, `80.4%` cached, `2.52M` completion tokens, `1,100` steps).
- **`muse-ember-1.1-skilled-solo-deepswe-mini`** (`meta/muse-ember-1.1`, [`skilled-solo`](presets.md#reference-benchmark-presets-examplespresets) on `main` `f5d35e4`, `--jobs 2`, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$2.5899` counterfactual at `$0.10/$0.004/$0.50`, `-41.6%` vs. bare) across 15 tasks, lifting pass rate to **`12/15 (80.00%)`** with the highest mean score (`0.9981`), cutting completion tokens by **`65.8%`** (`2.52M -> 863.1k`, including `1.71M -> 63.2k` with `0` compactions on `yaegi-go-embed-directives`), and lifting cache hit rate from `80.4%` to **`85.6%`** (`120.81M` prompt tokens, `1,126` steps). *(Table duration `1467.0s` reflects the final `--resume` pass for the last 2 tasks; cumulative per-task execution time across all 15 tasks was `11,352s` under `--jobs 2`.)*
- **`muse-ember-1.1-skilled-solo-repeat3`** (`meta/muse-ember-1.1`, [`skilled-solo`](presets.md#reference-benchmark-presets-examplespresets) on `main` `0251ff2`, `--jobs 2 --repeat 3`, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$2.7108` counterfactual per 15-task sweep, `-38.8%` vs. bare) across 45 trials (`15 tasks × 3`), averaging **`11.00/15 (73.33%)`** per sweep (**`33/45`**, **`pass@3: 80.00%`**, **`pass^3: 60.00%`**, `0.9967` mean score; individual sweeps `12/15`, `10/15`, `11/15`) at **`1,146.0` steps**, **`116.28M` prompt tokens**, **`83.8%` cache hit**, and **`874.3k` completion tokens** per sweep (`-65.4%` output tokens vs. `0.5.0` bare). Across repeats, `9/15` tasks passed `3/3`, `3/15` passed `2/3` (`expr-try-catch-errors`, `prometheus-transactional-reload-status`, `textual-kitty-key-phases`), and `3/15` failed `0/3` (`bandit-structured-nosec-directives`, `scc-bounded-memory-spilling`, `termenv-preserve-ansi-resets`).

### Historical Note: Removed Task-Boundary Escalation

Task-boundary escalation (Attempt 2 handoff on failure, including the non-blind `eval_failed` verifier-assisted mode) has been removed and is no longer reproducible. Earlier `experiments.csv` / `experiments_tasks.csv` rows and `trace.json` files that recorded escalation (`escalated_tasks`, `escalate_*`, `escalated`, `escalation_reason`, `escalated_from`, `escalated_to`) still load, merge into cohorts, and export; the `Escalation` column and `--detailed` per-task tags appear only when such historical data is selected. Those runs are not part of the blind 1-shot results above.

### Methodology & Reading Benchmark Numbers

- **`N=1` variance:** Single 15-task sweeps are directional (`N=1`) engineering signals rather than statistical proof. Individual boundary edge cases routinely flip a repository between `1.00` and `0.99` (`34/35`); multi-seed `pass@k` runs are required for final comparative claims.
- **Network isolation matters:** On `deepseek-flash`, allowing unrestricted container networking inflated the pass rate to **`13/16 (81.25%)`**, compared to **`11/16 (68.75%)`** under `--docker-network none`. Always enforce `--docker-network none` for honest local-only evaluation.

### Updating Published Results

After completing a new benchmark sweep, regenerate the summary/per-task tables and the progression SVG directly from your local experiment CSVs (without exposing local trace or workspace paths). Batched subset runs can also be combined into deduplicated cohorts with `LABEL=RUN1,RUN2,...`:

```bash
uv run microharness experiments export \
  --suite DeepSWE-mini \
  --run exp-hy4-skilled-v0123 \
  --run exp-hy4-solo-v0123 \
  --run deepseek-flash-suite \
  --run muse-ember-1.1-deepswe-mini \
  --run muse-ember-1.1-skilled-solo-deepswe-mini \
  --run muse-ember-1.1-skilled-solo-repeat3 \
  --write docs/benchmarks.md

uv run microharness experiments export \
  --suite DeepSWE-mini \
  --min-tasks 15 \
  --run deepseek-flash-suite \
  --run "hy4-v0.1.20=batch1-v0.1.20-hy4-deepseek,batch2-v0.1.20-hy4-deepseek,batch3-v0.1.20-hy4-deepseek" \
  --run "deepseek-v4.1-v0.1.20=exp-deepseek-main-hy4-rev,exp-deepseek-main-hy4-rev-rest" \
  --run "hy4-skilled-v0.1.22=exp-hy4-skilled-failed-sweep,exp-hy4-skilled-rest,exp-hy4-skilled-deepswe-val" \
  --run exp-hy4-solo-v0123 \
  --run exp-hy4-skilled-v0123 \
  --run muse-ember-1.1-deepswe-mini \
  --run muse-ember-1.1-skilled-solo-deepswe-mini \
  --run muse-ember-1.1-skilled-solo-repeat3 \
  --write-svg docs/assets/deepswe_progression.svg
```

Pass additional `--run <run_name>` flags (or `--min-tasks 15 --limit 5` to auto-select the newest full-suite sweeps) and commit the updated [docs/benchmarks.md](benchmarks.md) and [docs/assets/deepswe_progression.svg](assets/deepswe_progression.svg).
