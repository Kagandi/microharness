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

## Terminal-Bench Mini (`terminal-bench-mini`)

`microharness` also supports the curated 14-task [`LocalLLaMA/terminal-bench-mini`](https://huggingface.co/datasets/LocalLLaMA/terminal-bench-mini) subset of **Terminal-Bench 2.0** (`harborframework/terminal-bench` / `laude-institute/terminal-bench-2`) via `HarborEvaluator`:

- Grades **live container state** (`collect_patch=False`), skipping `git add/commit/checkout/clean` so non-git tasks (databases, services, system files) are preserved.
- Reads `/logs/verifier/reward.json` when present and falls back to `/logs/verifier/reward.txt` (`1` / `0` / float).
- Honors per-task `[verifier].timeout_sec` and `[environment].allow_internet` (only forcing `--docker-network none` when passed explicitly or when `allow_internet = false`).
- Supports **air-gapped solving + online grading** via any Docker `--internal` network (e.g., `docker network create --internal mh_offline` + `--docker-network mh_offline`): `HarborEvaluator` automatically attaches `bridge` only during `bash /tests/test.sh` and disconnects it in `finally`.
- Persists full raw verifier output under `<run_dir>/logs/verifier.log` via `EvalResult.raw_output`.

```bash
# Clone Terminal-Bench 2.0 task definitions once
git clone --depth 1 https://github.com/laude-institute/terminal-bench-2 datasets/terminal-bench-2

# Run the curated 14-task mini subset inside Docker (Harbor default networking)
uv run microharness --benchmark terminal-bench-mini --docker --jobs 2

# Air-gapped solve + online verifier grading (prevents outbound repo lookups during solving)
docker network create --internal mh_offline
uv run microharness --benchmark terminal-bench-mini --docker --docker-network mh_offline --task mteb-retrieve

# Filter specific tasks
uv run microharness --benchmark terminal-bench-mini --task regex-log,db-wal-recovery --docker
```

### Verified Results (`solo-checklist`, `reasoning=high`)

#### `deepseek/deepseek-v4.1-flash-1214` (`vercel-token-pass`)

First full 14-task sweep on `main` (`864ac89`, `reasoning=high`, `--docker --jobs 2 --no-mcp --no-network-tools`, plus `mteb-retrieve` re-run air-gapped on `mh_offline`):

| Run | Pass Rate | Steps | Prompt / Output | Cache Hit | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw (Harbor default `public`) | `11/14 (78.6%)` | `755` | `63.1M` / `634.8k` | `97.3%` | `$0.0824` |
| **Honest (`mteb-retrieve` air-gapped)** | **`10/14 (71.4%)`** *(1)* | `748` | `63.1M` / `640.7k` | `97.4%` | **`$0.0819`** |

*(1) **`10/13 (76.9%)`** excluding `qemu-alpine-ssh`, whose verifier hit an upstream Debian `bullseye-security` `404 Not Found` installing `curl` (`uvx` never ran). On the original `public`-network run, `mteb-retrieve` passed by fetching `laude-institute/terminal-bench` via Python `urllib.request` (`solution.sh` / `tests/test_outputs.py`); re-running `mteb-retrieve` air-gapped on `mh_offline` (`$0.0013`, `14` steps) confirmed a clean `0.00` failure (`LiveBench` vs. expected `MTEB`).*

#### `tencent/hy4.1-flash` (OpenRouter `tencent/fp8`, 50% promo)

Full 14-task sweep on `b3a9e6c` (`v0.10.0` + `#187`, `reasoning=high`, `--docker --docker-network mh_offline --jobs 2 --no-mcp --no-network-tools`, plus `build-pmars` re-run on Harbor's default `public` network):

| Run | Pass Rate | Steps | Prompt / Output | Cache Hit | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Air-gapped (`mh_offline`, all 14) | `8/14 (57.1%)` | `932` | `61.49M` / `628.8k` | `98.0%` | `$0.2218` |
| **Cohort (`build-pmars` on `public`)** | **`9/14 (64.3%)`** *(2)* | `890` (`597` excl. `qemu`) | `57.60M` / `553.4k` | `98.0%` | `$0.2024` (`$0.1045` excl. `qemu`) |

*(2) **`9/13 (69.2%)`** excluding `qemu-alpine-ssh` (same upstream Debian `bullseye-security` `404 Not Found` installing `curl`; burned `293` steps / `$0.0979`). Under `mh_offline`, `build-pmars` failed because Debian `pmars` source could not be fetched; re-running `build-pmars` on `public` passed cleanly (`4/4`, `60` steps vs. `ds1214`'s `72`, `$0.0049`). `install-windows-3.11` remained offline on `hy4.1-flash` (`ds1214` also failed it on `public`), `filter-js-from-html` and air-gapped `mteb-retrieve` (`OSWorld` vs. expected `MTEB`) failed for both, and `mcmc-sampling-stan` (`test_outputs.py:173`) was the only genuine coding/stats miss separating `hy4.1-flash` from `ds1214`.*

*(Note: verify ARM64/emulation compatibility on your host for tasks like `install-windows-3.11` and `qemu-alpine-ssh`.)*

---

## Knowledge Transfer Benchmark (`knowledge`)

Because single-session suites cannot measure cross-session learning, **`Knowledge-Transfer`** (`benchmarks/knowledge_bench.py`) evaluates [`plugins/knowledge/`](plugins.md#pluginsknowledge-cross-session-repository-knowledge-opt-in) across four git repositories with **strictly held-out grading tests** (injected only by `PristineTestEvaluator` at evaluation time) and **per-session Docker isolation** (`python:3.11`, `--network none` by default via the CLI so host `~/.microharness/` and sibling workspaces are never reachable; host mode is kept only for unit tests). Only `.microharness/knowledge/` is carried across S1 → S2 → S3:

- **`sanity_retry_trap`:** Minimal same-task sanity check (`banker-floor-bps` QA feedback in S1 → clean reset repeating the same task with no clarification in S2 → `rules.py` drift in S3).
- **`term_freeze_semantics`, `term_soft_void_ledger`, `term_quarantine_envelope`:** Generalization scenarios where S1 learns an unwritten domain term/invariant via PR clarification, S2 resets source code and implements a **different function/module** with no clarification, and S3 drifts the underlying contract module and removes the legacy anchor.

```bash
# Run with cross-session knowledge enabled vs. control arm
uv run microharness --benchmark knowledge --knowledge --repeat 2
uv run microharness --benchmark knowledge --no-knowledge --repeat 2

# Filter scenarios
uv run microharness --benchmark knowledge --knowledge --task freeze --repeat 2
```

#### Docker-Isolated A/B Results (`deepseek/deepseek-v4.1-flash-1214`, `vercel-token-pass`, `reasoning: high`, `--repeat 2`)

Run inside isolated `python:3.11` (`--network none`) containers with zero host or sibling-run file leakage (`24` sessions per arm; `vercel-token-pass` reports `cost=None`):

| Arm | Run ID | Overall | `pass@2` / `pass^2` | `s1_discover` | `s2_transfer` | `s3_drift` | Steps | Prompt Tokens | Uncached | Output | Cache % | Wall Time |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Control (`--no-knowledge`) | `kb-docker-control` | `8/24 (33.3%)` | `33.3%` / `33.3%` | `8/8 (100.0%)` | `0/8 (0.0%)` | `0/8 (0.0%)` | `252` | `2,019,908` | `223,044` | `189,932` | `89.0%` | `1,929.2s` |
| **Knowledge (`--knowledge`)** | `kb-docker-knowledge` | **`20/24 (83.3%)`** (`+50.0 pp`) | **`83.3%` / `83.3%`** | `8/8 (100.0%)` | **`6/8 (75.0%)`** (`+75.0 pp`) | **`6/8 (75.0%)`** (`+75.0 pp`) | `258` | **`1,820,067`** (`-9.9%`) | **`201,123`** (`-9.8%`) | **`130,332`** (`-31.4%`) | `88.9%` | **`986.7s`** (`-48.9%`) |

Key findings:

- **S1 save compliance drives the entire remaining gap:** When S1 saved a note (`6/8` chains: `sanity_retry_trap`, `term_freeze_semantics`, `term_quarantine_envelope`), S2 + S3 passed **`12/12 (100.0%)`**. When S1 skipped saving (`2/8` chains: both `term_soft_void_ledger` attempts), S2 + S3 passed **`0/4 (0.0%)`**.
- **Net token and speed win:** Even including S1 save overhead (`432,339` vs. `245,054` prompt tokens), Knowledge cut S2 prompt tokens by `34.0%` (`592,399` vs. `897,491`) and output tokens by `53.3%`, finishing `~2×` faster overall.
- **Schema friction:** With `knowledge_max_summary_chars = 320`, only `2/22` `save` calls hit validation errors (`359` and `531` chars vs. max `320`, both in `s3_drift`), with `0` path/format errors.
- **Scope caveat:** These synthetic repos validate the cross-session capture, transfer, and drift mechanism cleanly; real-repo lift remains to be validated on continual SWE suites (e.g., `SWE-Bench-CL`).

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
| `deepseek-flash-suite` | pre-`0.1.22` | `deepseek-flash` (`high`) | — | **11/16 (68.75%)** | — | `0.8683` | `1868` | 4.36h (15687s) | `98.1%` | — |
| `hy4-v0.1.20` | pre-`0.1.22` | `tencent/hy4-flash` (`high`) | — | **9/15 (60.00%)** | — | `0.9818` | `1730` | 6.57h (23665s) | `96.5%` | — |
| `deepseek-v4.1-v0.1.20` | pre-`0.1.22` | `deepseek/deepseek-v4.1-flash` (`high`) | — | **10/15 (66.67%)** | — | `0.9309` | `2178` | 5.85h (21057s) | `99.0%` | — |
| `hy4-skilled-v0.1.22` | `0.1.22` | `tencent/hy4-flash` (`high`) | `hy4-skilled` | **7/15 (46.67%)** | — | `0.9773` | `1238` | 3.93h (14154s) | `97.4%` | — |
| `exp-hy4-solo-v0123` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-solo` | **10/15 (66.67%)** | — | `0.9918` | `1500` | 3.18h (11437s) | `97.6%` | — |
| `exp-hy4-skilled-v0123` | `0.1.23` | `tencent/hy4-flash` (`high`) | `hy4-skilled` | **12/15 (80.00%)** | — | `0.9955` | `1236` | 4.26h (15346s) | `97.6%` | — |
| `muse-ember-1.1-deepswe-mini` | `0.5.0` | `meta/muse-ember-1.1` (`high`) | — | **11/15 (73.33%)** | — | `0.9967` | `1100` | 3.23h (11645s) | `80.4%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-deepswe-mini` | `0.6.0` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **12/15 (80.00%)** | — | `0.9981` | `1126` | 1467.0s | `85.6%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-repeat3` | `0.6.0` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **33/45 (73.33%)** | `80.00%` / `60.00%` | `0.9967` | `3438` | 5.41h (19463s) | `83.8%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-v071` | `0.7.1` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **11/15 (73.33%)** | — | `0.9986` | `1193` | 1.06h (3815s) | `96.4%` | `$0.0000` |
| `muse-ember-1.1-skilled-solo-issue15` | `0.7.1` | `meta/muse-ember-1.1` (`high`) | `skilled-solo` | **11/15 (73.33%)** | — | `0.9972` | `1097` | 4.72h (16984s) | `95.9%` | `$0.4082` |
| `muse-ember-1.1-main-reviewer` | `0.7.1` | `meta/muse-ember-1.1` (`high`) | `main-reviewer` | **10/15 (66.67%)** | — | `0.9308` | `1233` | 2454.0s | `96.4%` | `$0.2551` |
| `mistral-5-flash-skilled-solo-deepswe-mini` | `0.8.0` | `mistralai/mistral-5-flash` (`high`) | `skilled-solo` | **13/15 (86.67%)** | — | `0.9995` | `893` | 3.08h (11078s) | `97.8%` | `$1.7971` |
| `mistral-5-nano-skilled-solo-deepswe-mini` | `0.8.0` | `mistralai/mistral-5-nano` (`high`) | `skilled-solo` | **8/15 (53.33%)** | — | `0.9244` | `1416` | 3.14h (11320s) | `97.8%` | `$1.6126` |
| `deepseek-v4.1-flash-1214-skilled-solo` | `0.8.0` | `deepseek/deepseek-v4.1-flash-1214` (`high`) | `skilled-solo` | **7/15 (46.67%)** | — | `0.9151` | `1505` | 6.36h (22904s) | `98.8%` | `$0.9567` |
| `deepseek-v4.1-flash-1214-cf-solo-deepswe-mini` | `0.8.0` | `deepseek/deepseek-v4.1-flash-1214` (`high`) | `solo` | **9/15 (60.00%)** | — | `0.9971` | `1404` | 3.29h (11840s) | `98.4%` | `$0.5674` |
| `tp-deepseek-v4.1-flash-1214-solo-checklist` | `0.9.0` | `deepseek/deepseek-v4.1-flash-1214` (`high`) | `solo-checklist` | **9/15 (60.00%)** | — | `0.9196` | `1442` | 4.84h (17408s) | `97.5%` | `$0.1959` |
| `tp-ds1214-v0100-solo-checklist` | `0.10.0` | `deepseek/deepseek-v4.1-flash-1214` (`high`) | `solo-checklist` | **10/15 (66.67%)** | — | `0.9864` | `1663` | 7.00h (25182s) | `99.2%` | `$0.1559` |
| `hy41-flash-or-v0100-skilled-solo` | `0.10.0` | `tencent/hy4.1-flash` (`high`) | `skilled-solo` | **10/15 (66.67%)** | — | `0.7893` | `1577` | 3.11h (11185s) | `98.5%` | `$0.4443` |

### Per-Task Breakdown

| Task | `deepseek-flash-suite` | `hy4-v0.1.20` | `deepseek-v4.1-v0.1.20` | `hy4-skilled-v0.1.22` | `exp-hy4-solo-v0123` | `exp-hy4-skilled-v0123` | `muse-ember-1.1-deepswe-mini` | `muse-ember-1.1-skilled-solo-deepswe-mini` | `muse-ember-1.1-skilled-solo-repeat3` | `muse-ember-1.1-skilled-solo-v071` | `muse-ember-1.1-skilled-solo-issue15` | `muse-ember-1.1-main-reviewer` | `mistral-5-flash-skilled-solo-deepswe-mini` | `mistral-5-nano-skilled-solo-deepswe-mini` | `deepseek-v4.1-flash-1214-skilled-solo` | `deepseek-v4.1-flash-1214-cf-solo-deepswe-mini` | `tp-deepseek-v4.1-flash-1214-solo-checklist` | `tp-ds1214-v0100-solo-checklist` | `hy41-flash-or-v0100-skilled-solo` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `aiomonitor-task-snapshots-diff` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.97) | FAIL (0.97) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `bandit-structured-nosec-directives` | FAIL (1.00) | FAIL (0.99) | FAIL (1.00) | FAIL (1.00) | FAIL (0.99) | PASS (1.00) | FAIL (1.00) | FAIL (0.99) | 0/3 PASS | FAIL (1.00) | FAIL (0.99) | FAIL (0.99) | FAIL (1.00) | FAIL (1.00) | FAIL (1.00) | FAIL (1.00) | FAIL (1.00) | FAIL (1.00) | FAIL (1.00) |
| `dasel-html-document-format` | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) |
| `dynamodb-toolbox-lazy-recursive-schemas` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `expr-try-catch-errors` | PASS (1.00) | FAIL (1.00) | FAIL (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 2/3 PASS | FAIL (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) | FAIL (1.00) | FAIL (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) |
| `ipython-session-bundle-replay` | PASS (1.00) | FAIL (0.93) | PASS (1.00) | PASS (1.00) | FAIL (0.98) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `koota-composite-trait-aspects` | FAIL (0.00) | PASS (1.00) | PASS (1.00) | FAIL (0.98) | PASS (1.00) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (1.00) | FAIL (0.00) | PASS (1.00) | FAIL (0.00) | PASS (1.00) | FAIL (-1.00) |
| `narwhals-rolling-window-suite` | FAIL (0.00) | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| `ofetch-per-origin-circuit-breaker` | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.98) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `prometheus-transactional-reload-status` | PASS (1.00) | FAIL (0.82) | PASS (1.00) | FAIL (0.82) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 2/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.95) | FAIL (0.82) | PASS (1.00) | FAIL (0.82) | FAIL (0.82) | FAIL (0.00) |
| `prometheus-typed-label-sorting` | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.96) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.96) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `scc-bounded-memory-spilling` | PASS (1.00) | PASS (1.00) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.99) | FAIL (0.99) | 0/3 PASS | FAIL (0.99) | FAIL (0.99) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | FAIL (0.99) | FAIL (0.99) | FAIL (0.99) | FAIL (0.99) | PASS (1.00) |
| `termenv-preserve-ansi-resets` | PASS (1.00) | FAIL (0.99) | FAIL (0.98) | FAIL (0.93) | FAIL (0.99) | FAIL (0.97) | FAIL (0.98) | FAIL (0.99) | 0/3 PASS | FAIL (0.99) | FAIL (0.99) | FAIL (0.98) | PASS (1.00) | PASS (1.00) | FAIL (0.99) | FAIL (0.99) | FAIL (0.98) | FAIL (0.98) | FAIL (0.99) |
| `textual-kitty-key-phases` | FAIL (0.94) | FAIL (0.99) | PASS (1.00) | FAIL (0.99) | FAIL (0.91) | FAIL (0.97) | FAIL (0.99) | PASS (1.00) | 2/3 PASS | PASS (1.00) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | FAIL (0.97) | PASS (1.00) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | FAIL (0.85) |
| `valibot-recursive-schema-composition` | FAIL (0.96) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `yaegi-go-embed-directives` | PASS (1.00) | PASS (1.00) | FAIL (0.00) | FAIL (0.98) | PASS (1.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | 3/3 PASS | PASS (1.00) | PASS (1.00) | FAIL (0.00) | PASS (1.00) | PASS (1.00) | PASS (1.00) | FAIL (0.99) | PASS (1.00) | PASS (1.00) | PASS (1.00) |
<!-- BENCHMARK_RESULTS:END -->

### Cost & Token Economics

Published `DeepSWE-mini` runs prioritize affordable fast models over flagship pricing:

- **`exp-hy4-skilled-v0123`** (`tencent/hy4-flash`, `$0.035/$0.0015/$0.1405` per 1M tokens): **`$0.3409` total** (`$0.0284/pass`) across 15 tasks (`100.81M` prompt tokens, `97.6%` cached, `769.7k` completion tokens). Removing bloated main-loop schemas (`--no-tool-docs` + opt-in `--inspection-tools` in `v0.1.23`) lifted the exact same 3-skill preset from `7/15 (46.7%, $0.3655)` in `v0.1.22` to **`12/15 (80.0%, $0.3409)`** in fewer steps (`1,236` vs. `1,500` for `hy4-solo`).
- **`exp-hy4-solo-v0123`** (`tencent/hy4-flash`): **`$0.3759` total** (`$0.0376/pass`) across 15 tasks (`115.56M` prompt tokens, `97.6%` cached, `782.9k` completion tokens).
- **`deepseek-flash-suite`** (`deepseek-flash` off-peak `$0.15/$0.003/$0.60`): **`$1.3198`** across the 15 ARM64-compatible tasks (`11/15`, `$1.44–$2.87` across all 16 tasks off-peak → peak).
- **`muse-ember-1.1-deepswe-mini`** (`meta/muse-ember-1.1`, bare default, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$4.4323` counterfactual at `meta/muse-ember` rates `$0.10/$0.004/$0.50`) across 15 tasks (`11/15`, `139.18M` prompt tokens, `80.4%` cached, `2.52M` completion tokens, `1,100` steps).
- **`muse-ember-1.1-skilled-solo-deepswe-mini`** (`meta/muse-ember-1.1`, [`skilled-solo`](presets.md#reference-benchmark-presets-examplespresets) on `main` `f5d35e4`, `--jobs 2`, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$2.5899` counterfactual at `$0.10/$0.004/$0.50`, `-41.6%` vs. bare) across 15 tasks, lifting pass rate to **`12/15 (80.00%)`** with the highest mean score (`0.9981`), cutting completion tokens by **`65.8%`** (`2.52M -> 863.1k`, including `1.71M -> 63.2k` with `0` compactions on `yaegi-go-embed-directives`), and lifting cache hit rate from `80.4%` to **`85.6%`** (`120.81M` prompt tokens, `1,126` steps). *(Table duration `1467.0s` reflects the final `--resume` pass for the last 2 tasks; cumulative per-task execution time across all 15 tasks was `11,352s` under `--jobs 2`.)*
- **`muse-ember-1.1-skilled-solo-repeat3`** (`meta/muse-ember-1.1`, [`skilled-solo`](presets.md#reference-benchmark-presets-examplespresets) on `main` `0251ff2`, `--jobs 2 --repeat 3`, Vercel AI Gateway `$0/$0`): **`$0.0000` actual** (`$2.7108` counterfactual per 15-task sweep, `-38.8%` vs. bare) across 45 trials (`15 tasks × 3`), averaging **`11.00/15 (73.33%)`** per sweep (**`33/45`**, **`pass@3: 80.00%`**, **`pass^3: 60.00%`**, `0.9967` mean score; individual sweeps `12/15`, `10/15`, `11/15`) at **`1,146.0` steps**, **`116.28M` prompt tokens**, **`83.8%` cache hit**, and **`874.3k` completion tokens** per sweep (`-65.4%` output tokens vs. `0.5.0` bare). Across repeats, `9/15` tasks passed `3/3`, `3/15` passed `2/3` (`expr-try-catch-errors`, `prometheus-transactional-reload-status`, `textual-kitty-key-phases`), and `3/15` failed `0/3` (`bandit-structured-nosec-directives`, `scc-bounded-memory-spilling`, `termenv-preserve-ansi-resets`).
- **`muse-ember-1.1-skilled-solo-v071` & `muse-ember-1.1-skilled-solo-issue15`** (`meta/muse-ember-1.1`, `v0.7.1` `skilled-solo` + `review-fix`): both 15-task sweeps averaged **`11/15 (73.33%)`** (`0.9986` / `0.9972` mean score; `1,193` parent + `659` subagent steps, `179.89M` prompt / `1.38M` completion tokens, `96.4%` cache hit, `$0.0000` promo in `v071`; `1,097` parent + `531` subagent steps, `155.61M` prompt / `1.29M` completion tokens, `95.9%` cache hit, `$0.4082` in `issue15` after Vercel transitioned `muse-ember-1.1` to paid pricing mid-cohort).
- **`muse-ember-1.1-main-reviewer`** (`meta/muse-ember-1.1` bare main + `tencent/hy4-flash` `reviewer`, `v0.7.1`): **`10/15 (66.67%)`** (`0.9308` mean score, `1,233` parent + `407` subagent steps, `152.04M` prompt / `1.33M` completion tokens, `96.4%` cache hit, `$0.2551` actual `hy4-flash` spend; see the [Issue #15 Case Study](#issue-15-case-study-req-by-req-verification-skills-vs-same-model-vs-cross-model) below).
- **`mistral-5-flash-skilled-solo-deepswe-mini`** (`mistralai/mistral-5-flash`, `v0.8.0` `skilled-solo`, `reasoning=high`, OpenRouter `mistral/zdr` 50% promo `$0.105/$0.0125/$0.30`): **`13/15 (86.67%)`** (`0.9995` mean score, new high score, fewest steps at `893`, `106.59M` prompt tokens, `97.8%` cached, `836.6k` completion tokens, **`$1.7971` actual** / `$0.1382/pass`, or `$3.5942` at full list rates). Only misses: `bandit-structured-nosec-directives` (`281/282` P2P) and `valibot-recursive-schema-composition` (`TS2589` type-check gate).
- **`mistral-5-nano-skilled-solo-deepswe-mini`** (`mistralai/mistral-5-nano`, `v0.8.0` `skilled-solo`, `reasoning=high`, OpenRouter `mistral/zdr` `$0.0525/$0.00625/$0.15`): **`8/15 (53.33%)`** (`0.9244` mean score, `1,416` steps, `196.14M` prompt tokens, `97.8%` cached, `1.24M` completion tokens, `$1.6126` actual / `$0.2016/pass`)—nearly the same total spend as `flash` due to `+59%` steps and `+84%` prompt tokens.
- **`deepseek-v4.1-flash-1214-skilled-solo`** (`deepseek/deepseek-v4.1-flash-1214`, `skilled-solo`, `reasoning=high`; cohort of `hard5` on `v0.7.1` Vercel `deepseek` + `rest10` on `v0.8.0` OpenRouter `cloudflare`): **`7/15 (46.67%)`** (`0.9151` mean score, `1,505` steps, `189.16M` prompt tokens, `98.8%` cached, `1.54M` completion tokens, `$0.9567` actual / `$0.1367/pass`; `$0.6477` if all 15 tasks are re-priced at Cloudflare `$0.075/$0.0001/$0.30`).
- **`deepseek-v4.1-flash-1214-cf-solo-deepswe-mini`** (`deepseek/deepseek-v4.1-flash-1214`, `v0.8.0` [`solo`](presets.md#reference-benchmark-presets-examplespresets), `reasoning=high`, OpenRouter `cloudflare` `$0.075/$0.0001/$0.30`): **`9/15 (60.00%)`** (`0.9971` mean score with zero `0.00` crashes, `1,404` steps, `145.25M` prompt tokens, `98.4%` cached, `1.28M` completion tokens, **`$0.5674` actual / `$0.0630/pass`**—lowest cost per pass after `hy4-flash`). All 4 `rest10` tasks that failed under `skilled-solo` passed under bare `solo` both in the 4-task ablation (`4/4`, `1.0000` mean, `$0.1657`, vs. `2/4` for `single-agent` at `$0.1440` and `0/4` for `skilled-solo` at `$0.1594`) and in the full 15-task sweep (`9/10` on `rest10`, `0/5` on `hard5`). A controlled `hard5` A/B against `deepseek/deepseek-v4.1-flash-1017` under the same `solo` + OpenRouter `cloudflare` setup (`2/5`, `0.9878` mean, `413` steps, `$0.2551` vs. `1214`'s `0/5`, `0.9934` mean, `440` steps, `$0.1805`) was within `N=5` single-test noise (Fisher's exact `p = 0.444`).
- **`tp-deepseek-v4.1-flash-1214-solo-checklist`** (`deepseek/deepseek-v4.1-flash-1214`, `v0.9.0` [`solo-checklist`](presets.md#choosing-a-solo-tier), `reasoning=high`, `vercel-token-pass` coding-agent surface; cohort of `fail4` on `c15888e` + `rest11` on `7960868`, `--docker --jobs 2 --no-mcp`): **`9/15 (60.00%)`** (`0.9196` mean score, `1,442` steps, `169.77M` prompt tokens, `97.5%` cached, `1.36M` completion tokens, `0` rate-limit waits, **`$0.1959` actual / `$0.0218/pass`**). Matched `solo`'s `9/15` pass rate while beating `skilled-solo` (`7/15`, `p = 0.6250`) in `-4.2%` steps (`1,442` vs. `1,505`), `-10.3%` prompt tokens, `-11.7%` completion tokens, and `-24.0%` cumulative task time (`17,408s` vs. `22,904s`).
- **`tp-ds1214-v0100-solo-checklist`** (`deepseek/deepseek-v4.1-flash-1214`, `v0.10.0` [`solo-checklist`](presets.md#choosing-a-solo-tier), `reasoning=high`, `vercel-token-pass`; cohort of initial 15-task sweep + `retry4` for 4 infra/timeout hits + `ofetch` re-run with `model_timeout=180s` [`#187`], `--docker-network none --no-mcp --no-network-tools`): **`10/15 (66.67%)`** (`0.9864` mean score, `1,663` steps, `177.50M` prompt tokens, **`99.2%` cached**, `1.36M` completion tokens, **`$0.1559` actual / `$0.0156/pass`**—lowest total spend and cost per pass of any published 15-task sweep). Confirms zero regression after the `-2,154`-line anti-bloat cleanups (`#183` + `#185`), flips `dasel` (`0.998 -> 1.00`) and `koota` (`0.00 -> 1.00`) up, and confirms via `logs/verifier.log` that `prometheus-transactional-reload-status` (`0.8247`) failed due to a Go verifier `[build failed]` error. Raising `model_timeout` from `90s` to `180s` resolved the `6 × 90s + 62s` TTFB timeout loop on `ofetch` (step 5 took `421.0s`, step 17 took `119.6s`; `47/47 F2P`, `13/13 P2P`).
- **`hy41-flash-or-v0100-skilled-solo`** (`tencent/hy4.1-flash`, `v0.10.0` [`skilled-solo`](presets.md#reference-benchmark-presets-examplespresets), `reasoning=high`, OpenRouter pinned to `tencent/fp8` 50% promo `$0.035/$0.0015/$0.1405`, `--docker-network none --no-mcp --no-network-tools`, `b3a9e6c`): **`10/15 (66.67%)`** (`0.7893` mean score, `1,577` steps, `155.80M` prompt tokens, `98.5%` cached, `945.8k` completion tokens, `0` compactions/timeouts/rate-limit waits, **`$0.4443` actual / `$0.0444/pass`**—`2.85×` pricier than `ds1214` Token Pass at the same `10/15`). Flips `expr-try-catch-errors` (`1.00`) and `scc-bounded-memory-spilling` (`1.00`) vs. `ds1214`, while missing `bandit` (`0.9972`, `281/282` P2P), `termenv` (`0.9918`, `34/35` F2P), `textual` (`0.85`, missing `:` in Kitty regex `_re_kitty_key`), `prometheus-transactional-reload-status` (`0.00`, Harbor's `test.patch` overwrote `transactional_reload_test.go` and dropped `assertRFC3339` used by the agent's leftover `transactional_reload_integration_test.go`), and `koota` (`-1.00`, verifier `exit 124` `1800s` timeout on a `150 KB` patch). On pass rate, `10/15` matches `hy4-flash`'s 4-run average (`9.5/15`, range `7`–`12`), though it took `+27.6%` more steps (`1,577` vs. `1,236`) and `-13.5%` fewer reasoning chars/step than `exp-hy4-skilled-v0123`; a 4-task controlled ablation (`hy41-flash-or-v0100-oldskills4`: `bandit`, `dasel`, `prometheus-transactional`, `prometheus-typed`) reverting to the exact `v0.1.23` skills (`5,996` vs. `9,039` chars from `#147`) barely shifted volume (`387 -> 369` steps, `28.04M -> 27.55M` prompt tokens, `2/4 -> 0/4`, `$0.0951`). *(First-party `tencent/hy4-flash` is no longer available on OpenRouter or Vercel AI Gateway, so an exact backend-matched `hy4-flash` replay on `v0.10.0` is no longer possible.)*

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

### Issue #159 Case Study: `solo` vs. `solo-checklist` vs. `skilled-solo`

In `v0.8.0`, `skilled-solo` lifted `tencent/hy4-flash` (`10/15 -> 12/15`, `-17.6%` steps) and hit `13/15` on `mistralai/mistral-5-flash`, but trailed `solo` on `deepseek/deepseek-v4.1-flash-1214` (`7/15` vs. `9/15`; `0/4` vs. `4/4` on the 4 `rest10` tasks that failed under `skilled-solo`). Trace forensics across all 45 saved `skilled-solo` runs (`deepseek-v4.1-flash-1214`, `mistral-5-flash`, `mistral-5-nano`) plus a 4-task `solo-checklist` Token Pass ablation ([Issue #159](https://github.com/Kagandi/microharness/issues/159)) isolated what actually happened:

1. **`finish_verification_gate` + `finish_gate_require_unfiltered` did not cause the regression:** `0` gate blocks across all 45 `skilled-solo` runs.
2. **Skill-file compaction/bloat did not cause it either:** all 3 `SKILL.md` files total `8,472` chars (~`2,118` tokens) and `0` compactions occurred across all 45 runs.
3. **Efficiency/churn diverges by model family, while binary pass rates are variance-dominated:**
   - Paired exact McNemar tests: `ds1214` full 15 (`solo` `9/15` vs. `skilled-solo` `7/15`, `p = 0.6875`); `ds1214` matched-CF `rest10` (`9/10` vs. `6/10`, `p = 0.125`); `hy4-flash` full 15 (`10/15` vs. `12/15`, `p = 0.625`); pooled 30 pairs (`19/30` vs. `19/30`, **`p = 1.0`**).
   - On matched-CF `rest10`, `skilled-solo` added **`+14.4%` steps** (`964 -> 1,103`), **`+38.3%` prompt tokens** (`103.13M -> 142.63M`), **`+21.7%` completion tokens** (`867.0k -> 1,055.1k`), and **`+20.9%` cost** (`$0.3869 -> $0.4678`) on `ds1214`, whereas on `hy4-flash` it cut steps `-17.6%` (`1,500 -> 1,236`).
4. **4-task `rest10` ablation (`deepseek/deepseek-v4.1-flash-1214`, including `vercel-token-pass` `solo-checklist`):**

| Preset | Pass | Mean Score | Steps | Prompt / Output Tok | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`solo` (full-15 run)** | **4/4** | **1.0000** | **346** | **33.90M** / 361.4k | $0.1596 *(CF)* |
| **`single-agent` (fail4)** | **4/4** | **1.0000** | 409 | 45.99M / 368.3k | $0.1657 *(CF)* |
| **`solo` (fail4)** | 2/4 | 0.9539 | 400 | 39.68M / **321.1k** | $0.1440 *(CF)* |
| **`solo-checklist` (Token Pass)** | 2/4 | 0.7062 | 390 | 42.00M / 340.0k | **$0.0453** *(TP)* |
| **`skilled-solo` (rest10)** | 0/4 | 0.6869 | 440 | 45.62M / 358.0k | $0.1594 *(CF)* |

- **`solo-checklist`** ([`examples/presets/solo-checklist`](presets.md#choosing-a-solo-tier), inline 5-step checklist, zero `SKILL.md` reads) cut steps `-11.4%` (`440 -> 390`) vs. `skilled-solo` and set the fastest recorded runs on `aiomonitor` (`76` steps / `396.1s` / `$0.0105`) and `prometheus-typed-label-sorting` (`54` steps / `676.9s` / `$0.0062`).
- Two failures repeated across presets: `prometheus-transactional-reload-status` (`0.8247`, `F2P 0/15, P2P 80/82` missing-test compile signature in `3/5` runs: `skilled-solo`, `solo-fail4`, `solo-checklist`) and `koota-composite-trait-aspects` (`0.00`, 600s verifier timeout in `2/5` runs: `skilled-solo`, `solo-checklist`).
- The 4-task Token Pass run (`--jobs 2`, `--docker`, `98.0%` cache hit rate, `0` rate-limit waits, `0` errors) also validated `vercel-token-pass` (#176), `meta.json` live sidecars (#167), parallel tool batches up to `max_batch=5` (#168), and the `core/harness/` + audit fixes (#171, #173–#175) in live Docker execution.
5. **Full 15-task `solo-checklist` completion (`deepseek/deepseek-v4.1-flash-1214`, `v0.9.0`, `vercel-token-pass`):** Completing the remaining 11 ARM64 tasks (`rest11`: `7/11`, `1.00` mean score, `1,052` steps, `127.78M` prompt / `1.02M` completion tokens, `97.3%` cached, `$0.1506`, `99` parallel tool batches up to `max_batch=6`, `11/11` `meta.json` sidecars, `0` errors/compactions at peak context `312,137`) brought `solo-checklist` to **`9/15 (60.00%)`** at **`$0.1959` total** (`$0.0218/pass`):

| Preset (`n=15`, `ds1214`) | Pass | Mean Score | Steps | Prompt / Output Tok | Task Time | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`solo` (OpenRouter)** | **`9/15`** | **`0.9971`** | **`1,404`** | **`145.25M`** / `1.28M` | `20,760.0s` | `$0.5674` *(CF)* |
| **`solo-checklist` (Token Pass)** | **`9/15`** | `0.9196` | `1,442` | `169.77M` / `1.36M` | **`17,408.3s`** | **`$0.1959`** *(TP)* |
| **`skilled-solo` (OR/Vercel)** | `7/15` | `0.9151` | `1,505` | `189.16M` / `1.54M` | `22,904.0s` | `$0.9567` |

- **Paired exact McNemar (`n=15`):** `solo-checklist` vs. `solo`: `3` vs. `3` (`p = 1.0000`, flipping `expr-try-catch-errors` — the only preset to pass it — plus `textual-kitty-key-phases` and `yaegi-go-embed-directives`); `solo-checklist` vs. `skilled-solo`: `3` vs. `1` (`p = 0.6250`).
- **Pass union across all 3 runs:** **`12/15`** passed at least once; the 3 never-passed tasks (`bandit 0.9972`, `scc 0.9905`, `termenv 0.9836`) are all single-test/near-miss boundary failures, while `solo-checklist`'s `0.9196` mean-score gap vs. `solo` comes entirely from the repeat `koota` `0.00` verifier timeout and `prometheus-transactional` `0.8247` missing-test report.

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
  --run muse-ember-1.1-skilled-solo-v071 \
  --run "muse-ember-1.1-skilled-solo-issue15=muse-ember-1.1-skilled-solo-issue15,muse-ember-1.1-skilled-solo-issue15-rest" \
  --run muse-ember-1.1-main-reviewer \
  --run mistral-5-flash-skilled-solo-deepswe-mini \
  --run mistral-5-nano-skilled-solo-deepswe-mini \
  --run "deepseek-v4.1-flash-1214-skilled-solo=deepseek-v4.1-flash-1214-skilled-solo-hard5,deepseek-v4.1-flash-1214-cf-skilled-solo-rest10" \
  --run deepseek-v4.1-flash-1214-cf-solo-deepswe-mini \
  --run "tp-deepseek-v4.1-flash-1214-solo-checklist=tp-deepseek-v4.1-flash-1214-solo-checklist-fail4,tp-deepseek-v4.1-flash-1214-solo-checklist-rest11" \
  --run "tp-ds1214-v0100-solo-checklist=tp-ds1214-v0100-solo-checklist,tp-ds1214-v0100-solo-checklist-retry4,tp-ds1214-v0100-ofetch-180s" \
  --run hy41-flash-or-v0100-skilled-solo \
  --write docs/benchmarks.md \
  --write-svg docs/assets/deepswe_progression.svg
```

Pass additional `--run <run_name>` flags (or `--min-tasks 15 --limit 5` to auto-select the newest full-suite sweeps) and commit the updated [docs/benchmarks.md](benchmarks.md) and [docs/assets/deepswe_progression.svg](assets/deepswe_progression.svg).
