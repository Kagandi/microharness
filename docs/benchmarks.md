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

### Issue #15 Case Study: Req-by-Req Verification (Skills vs. Same-Model vs. Cross-Model)

To evaluate whether requirement-by-requirement verification belongs in **in-loop skills**, a **same-model clean-context subagent**, or a **cross-model read-only `reviewer` subagent** ([Issue #15](https://github.com/Kagandi/microharness/issues/15)), we compared all configurations on `meta/muse-ember-1.1` (`reasoning=high`, `DeepSWE-mini`, `--docker --jobs 2`):

#### 1. Apples-to-Apples 15-Task Comparison (`meta/muse-ember-1.1`)

| Configuration | 15-Task Pass Rate | Mean Score | Parent Steps | Subagent Steps | Prompt / Output Tokens | Spend |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bare** (`v0.5.0`, no skills/subagent) | `11/15` (`73.33%`) | `0.9967` | `1,100` | `0` | `139.18M` / `2.52M` | `$0.0000` |
| **Skills only** (`skilled-solo` `v0.6.0`, 3× avg) | `11.0/15` (`73.33%`) | `0.9967` | `1,146` | `0` | `116.28M` / `874.3k` | `$0.0000` |
| **Skills v2 (req-by-req, pre-`review-fix`)** *(2)* | `11/15` (`73.33%`) | `0.9972` | `≤1,097` | `0` | `≤117.64M` / `≤917.9k` | *(1)* |
| **Skills v2 + clean-context `review-fix`** (`#15`, 11+4) | `11/15` (`73.33%`) | `0.9972` | `1,097` (`-8.0%`) | `531` (`-19.4%`) | `155.61M` / `1.29M` | *(1)* |
| **Skills v1 + clean-context `muse-ember-1.1` `review-fix`** (`v0.7.1`) | `11/15` (`73.33%`) | `0.9986` | `1,193` | `659` | `179.89M` / `1.38M` | `$0.0000` |
| **`main-reviewer` baseline** (bare main + `hy4-flash` `reviewer`) | `10/15` (`66.67%`) | `0.9308` | `1,233` | `407` | `152.04M` / `1.33M` | `$0.2551` |

*(1) The upgraded `skilled-solo` cohort combines the 11 clean non-sleep tasks from the initial 15-task sweep with a clean `caffeinate -i` re-run of the 4 tasks interrupted by overnight Mac sleep; Vercel AI Gateway transitioned `meta/muse-ember-1.1` from `$0` promo to paid pricing mid-cohort (`$0.4082` total across the 15 merged tasks: `$0.2659` parent + `$0.1423` `review-fix`, dominated by `$0.1061` on `yaegi` and `$0.3021` on the 4 re-runs).*
*(2) Reconstructed exact pre-`review-fix` workspaces across all 15 tasks (4 tasks with `0` subagent calls + 11 tasks with all `review-fix` edits cleanly reversed) and re-graded via Harbor in Docker at `$0.00` LLM cost: every single task (`11` PASS `1.0000`, `4` FAIL: `bandit 0.9886`, `scc 0.9905`, `termenv 0.9918`, `textual 0.9875`) had the exact same pass/fail outcome and partial score (`0.9972` mean) before `review-fix` ran.*

#### 2. Hard-5 Controlled Comparison (`main-reviewer` Without vs. With Req-by-Req)

On the 5 tasks that failed in the `main-reviewer` baseline (`bandit-structured-nosec-directives`, `expr-try-catch-errors`, `scc-bounded-memory-spilling`, `termenv-preserve-ansi-resets`, `yaegi-go-embed-directives`—note `main-reviewer` runs a bare main agent with **no skills**, and its `10/15` baseline trailed Bare Solo `11/15` because `expr` and `yaegi` regressed while `textual` passed):

| Task | Baseline `main-reviewer` | Req-by-Req `main-reviewer` (Unbounded Loops) | Single-Pass `--from-run` Diag (`hy4-flash`) |
| :--- | :--- | :--- | :--- |
| `bandit-structured-nosec-directives` | FAIL `0.9886` (`47`s, `20` sub, `$0.0115`) | FAIL `0.9972` (`100`s, `114` sub / `6x`, `$0.1029`) | Caught `none` stack, dedent comment, & multi-line `end` (`18`s, `$0.0171`) |
| `expr-try-catch-errors` | FAIL `1.0000` *(Bare: PASS)* | **PASS `1.0000`** (`106`s, `71` sub / `2x`, `$0.0430`) | Caught global message-keyed `errtype` bug (`44`s, `$0.0195`) |
| `scc-bounded-memory-spilling` | FAIL `0.9905` (`48`s, `22` sub, `$0.0102`) | FAIL `0.9905` (`77`s, `130` sub / `5x`, `$0.0856`) | Flagged missing `csv-stream:stdout` parity probes (`10`s, `$0.0110`) |
| `termenv-preserve-ansi-resets` | FAIL `0.9836` (`45`s, `10` sub, `$0.0089`) | FAIL `0.9918` (`60`s, `41` sub / `4x`, `$0.0409`) | Caught early-return final reset & `width<=0` zero-width drop (`11`s, `$0.0121`) |
| `yaegi-go-embed-directives` | FAIL `0.0000` *(Bare: PASS)* | **PASS `1.0000`** (`121`s, `277` sub / `6x`, `$0.1571`) | Caught `defineXStmt` initializer & defined-type bugs (`37`s, `$0.0208`) |
| **Hard-5 Total** | **0/5 (`0.0%`)**, mean `0.7925`, `$0.0694` | **2/5 (`40.0%`)**, mean `0.9959`, `$0.4295` | **5/5 defect/probe detection**, `120`s, `$0.0805` (`+16%`) |

#### 3. Key Conclusions

- **Req-by-req prompts improve precision across every architecture:** Upgraded `skilled-solo` skills achieved the same `11/15` pass rate with `8.0%` fewer parent steps (`1,193 -> 1,097`), `19.4%` fewer subagent steps (`659 -> 531`), `13.5%` fewer prompt tokens, and flipped `expr` cleanly with `0` subagent calls. On `main-reviewer`, req-by-req `reviewer` lifted Hard-5 from `0/5` (`0.7925`) to `2/5` (`0.9959`).
- **Same-model clean-context subagents hit the same ceiling (`11/15`) with ~24–31% token overhead:** Reconstructing the pre-`review-fix` checkpoints across all 15 tasks in the req-by-req `skilled-solo` cohort proved that all `11/15` passing tasks had already passed at `1.0000` *before* `review-fix` was invoked, and every failing score (`bandit 0.9886`, `scc 0.9905`, `termenv 0.9918`, `textual 0.9875`) was identical before vs. after—meaning `531` same-model subagent steps (`37.97M` prompt / `375.3k` completion tokens, `24.4%` of prompt spend) yielded **0 net task flips** and **0 partial-score gains** due to shared model blind spots (and in `v0.7.1`, `659` subagent steps nudged mean partial score `0.9967 -> 0.9986` while staying at `11/15`).
- **Cross-model `reviewer` vs. Skills ceiling & loop caps:** Single-pass `hy4-flash` caught missed root causes across all 5 failed checkpoints for `+16%` spend (`$0.0805` vs `$0.0694`), and req-by-req `reviewer` lifted `main-reviewer` Hard-5 from `0/5` (`0.7925`) to `2/5` (`0.9959`). However, those 2 recovered tasks (`expr`, `yaegi`) were already solved by Bare Solo and pure req-by-req Skills (`11/15`) without any subagent, while all 3 genuine failures (`bandit`, `scc`, `termenv`) still failed `0/3` even after `2x–6x` review loops (`$0.4295`, often triggered by `reviewer` failing `VERDICT` over uncommitted working-tree state). This motivated capping review loops per genuine user turn (`review_loop_guard`, default `2` passes/turn) and preventing `reviewer` from failing `VERDICT` solely on commit/branch hygiene.
- **Practical selection guide:** Default to pure **req-by-req Skills**—based on these results, `skilled-solo` disables/removes `review-fix` (`subagent` tool removed) so it runs with `0` subagent overhead by default; reserve a **capped (1–2 pass) cross-model read-only `reviewer`** (`main-reviewer`) or **writable cross-model `review-fix`** (on-demand via `--from-run` / custom presets) strictly for high-risk or stuck tasks where a different model family is warranted.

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
