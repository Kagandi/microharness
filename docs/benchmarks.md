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

# Run a single task with custom budgets
uv run microharness --benchmark deepswe-mini --task aiomonitor --max-steps 500 --timeout 7200 --docker

# Run via Datacurve Pier adapter (benchmarks/pier_agent.py)
uvx --from datacurve-pier pier run -p datasets/deep-swe/tasks/aiomonitor-task-snapshots-diff \
  --agent-import-path benchmarks.pier_agent:MicroharnessAgent --env docker
```

---

## Experiment Tracking (`microharness experiments`)

Benchmark runs automatically upsert run-level summaries (`~/.microharness/experiments.csv`) and per-task outcomes (`~/.microharness/experiments_tasks.csv`) via `benchmarks/experiments.py`, recording:

- `harness_version`, `git_commit`, dirty state
- Active `preset`, `subagents`, model configuration
- Pass/fail scores, durations, and token/cache telemetry

```bash
# Inspect recent benchmark runs
uv run microharness experiments list --limit 20

# Backfill historical *_report.json and standalone trace.json runs into CSV
uv run microharness experiments backfill
```
