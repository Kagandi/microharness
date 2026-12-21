# Getting Started

## Installation

`microharness` requires **Python 3.11+** and has **zero external runtime dependencies**.

=== "uv (Recommended)"

    ```bash
    # Add to an existing project
    uv add microharness

    # Or run directly without installing into your environment
    uvx microharness "Inspect the files in this directory"
    ```

=== "pip"

    ```bash
    pip install microharness
    ```

=== "From Source"

    ```bash
    git clone https://github.com/Kagandi/microharness.git
    cd microharness
    uv sync
    uv run microharness --help
    ```

`microharness` registers the `microharness` CLI entrypoint (`main:main`) during installation.

---

## Configuring Credentials (`microharness auth`)

Store provider API keys once in `~/.microharness/auth.json` (written with `0600` file permissions) instead of duplicating secrets across config files:

```bash
# Store or update a provider key interactively (masked prompt)
uv run microharness auth login openrouter

# Pick from an interactive numbered list of known providers
uv run microharness auth login

# Inspect configured providers and effective credential sources (secrets masked)
uv run microharness auth list

# Remove a stored credential
uv run microharness auth logout openrouter
```

Pass `--global-dir <dir>` (or `-d <project-dir>`) to any `microharness auth` subcommand to target a custom directory.

Credentials resolve in this order:

1. Explicit `--api-key` CLI flag or model-spec key
2. Provider environment variables (`env_keys` in `providers.json`, e.g. `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AI_GATEWAY_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`)
3. `~/.microharness/auth.json`
4. `providers.json` `api_key` (literal or `env:VAR`)
5. Fallback `MODEL_API_KEY` environment variable
6. Top-level `config.json` `"api_key"`

### Built-in Provider Profiles

Built-in provider presets live in [`core/providers.json`](https://github.com/Kagandi/microharness/blob/main/core/providers.json):

| Provider | Default Model | Env Key(s) |
| :--- | :--- | :--- |
| `google-ai-studio` | `gemini-2.5-flash` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| `openrouter` | `anthropic/claude-5.5-sonnet` | `OPENROUTER_API_KEY` |
| `vercel` | `anthropic/claude-sonnet-5.5` | `AI_GATEWAY_API_KEY`, `VERCEL_AI_GATEWAY_API_KEY`, `VERCEL_OIDC_TOKEN` |
| `vercel-token-pass` | `zai/glm-5.3` | `TOKEN_PASS_API_KEY`, `AI_GATEWAY_API_KEY`, `VERCEL_AI_GATEWAY_API_KEY`, `VERCEL_OIDC_TOKEN` |
| `openai` | `gpt-4o` | `OPENAI_API_KEY` |
| `anthropic` | `claude-5.5-sonnet` | `ANTHROPIC_API_KEY` |
| `bedrock` | `us.openai.gpt-5.6-sol` | `BEDROCK_API_KEY` (or AWS SSO / SigV4) |
| `deepseek` | `deepseek-chat` | `DEEPSEEK_API_KEY` |
| `groq` | `llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| `ollama`, `lmstudio`, `vllm`, `llamacpp`, `local` | Local endpoint defaults | None required |

### Vercel Token Pass

`vercel-token-pass` (aliases: `token-pass`, `token_pass`, `tokenpass`, `vercel_token_pass`) targets Vercel AI Gateway's coding-agent surface (`https://ai-gateway.vercel.sh/coding-agent/v1`) and pins routing to `"providerOptions": {"gateway": {"only": ["token-pass"]}}` so requests only spend Token Pass credit rather than falling back to regular AI Gateway credits.

```bash
export TOKEN_PASS_API_KEY="vck_..."   # optional Token Pass-scoped key (or reuse AI_GATEWAY_API_KEY)
uv run microharness --provider vercel-token-pass "Refactor auth.py"
# Or pick another featured model:
uv run microharness --model "vercel-token-pass/moonshotai/kimi-k3" "Refactor auth.py"
```

- **Featured models**: `zai/glm-5.3` (default), `zai/glm-5.3-flash`, `moonshotai/kimi-k3`, `moonshotai/kimi-k3.1-pro`, `deepseek/deepseek-v4.1-flash`, `deepseek/deepseek-v4.1-flash-1017`, `deepseek/deepseek-v4.1-flash-1214`, `amazon/ergo-1.0`.
- **Fallback behavior**: `TOKEN_PASS_API_KEY` is intentionally isolated from global fallback lookup so a scoped key is never sent to unrelated providers. For automatic failover to regular AI Gateway credits when Token Pass runs out, use `--provider vercel --model zai/glm-5.3` with a standard `AI_GATEWAY_API_KEY`.
- **Stored credentials**: `microharness auth login vercel-token-pass` stores a dedicated key in `~/.microharness/auth.json` separate from `vercel`.
- **Override routing**: Because `provider_options` deep-merges `profile < config < alias`, override `only` explicitly if you want to allow other providers on a standard key.

### Amazon Bedrock (Zero-Config AWS SSO)

`bedrock` targets Bedrock's OpenAI-compatible endpoint with pure-stdlib AWS SigV4 signing (`core/auth_sigv4.py`). On a machine with active AWS SSO (`aws sso login`), it works without extra packages or shelling out to the AWS CLI:

```bash
uv run microharness --model "bedrock/us.openai.gpt-5.6-sol" "Refactor auth.py"
```

- **Region resolution**: `config.json` `"region"` → `AWS_REGION` → `AWS_DEFAULT_REGION` → `~/.aws/config` profile region (profile from `config.json` `"aws_profile"` or `AWS_PROFILE`, default `default`).
- **API key override**: Setting `BEDROCK_API_KEY` uses bearer auth instead of SigV4 SSO.
- **Supported models**: Only models whose Bedrock model card supports Chat Completions work on this endpoint.

### ChatGPT Codex (Manual Plugin Install)

An external [`examples/plugins/codex/`](https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex) plugin (not bundled in PyPI wheels) provides ChatGPT Codex OAuth (PKCE) and dynamic `/codex/models` discovery. Install and sign in manually:

```bash
# Install from GitHub (or ./examples/plugins/codex from a local clone)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex
uv run microharness auth login codex
uv run microharness --list-models
uv run microharness --model codex/gpt-6-luna "Inspect this repository"
```

### Claude Subscription (Manual Plugin Install)

An external [`examples/plugins/claude/`](https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude) plugin (not bundled in PyPI wheels) provides Claude subscription OAuth (PKCE) and dynamic `/v1/models` discovery over Anthropic's native Messages API. Install and sign in manually:

```bash
# Install from GitHub (or ./examples/plugins/claude from a local clone)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude
uv run microharness auth login claude
uv run microharness --list-models
uv run microharness --model claude/claude-sonnet-5-5 "Inspect this repository"
```

---

## Running Your First Session

### Interactive TUI (Default)

By default, `microharness` operates directly on your current working directory (like Claude Code or Aider), respecting git and leaving zero artifacts in your project root:

```bash
# Launch full-screen TUI in the current directory
uv run microharness

# Target another project directory
uv run microharness -d /path/to/my-project "Fix the bug in auth.py"

# Resume the latest session (or a specific run ID)
uv run microharness --resume
uv run microharness --resume run-2026-10-03-xxxx
```

### Batch Mode & Sandboxing

```bash
# One-shot batch execution (exits immediately after task completion)
uv run microharness "Run pytest and fix any failures" --batch

# Disposable sandbox copy inside ~/.microharness/runs/
uv run microharness --sandbox "Experiment with writing a new scraper"

# Full Docker container isolation (OrbStack or Docker Desktop)
uv run microharness --docker --docker-image python:3.11 "Run pytest and fix bugs"
```

### Built-in Demos

If no model credentials are configured, built-in demos run cleanly using `MockModel` inside a sandbox:

```bash
uv run microharness --demo calculator
uv run microharness --demo greeting
```

---

## CLI Reference

| Flag | Purpose |
| :--- | :--- |
| `instruction` | Optional initial prompt / task for the agent |
| `-d`, `--dir DIR` | Target project workspace (default: `.`) |
| `--sandbox` | Run in an isolated disposable copy under runs directory |
| `--global-dir DIR` | Global configuration directory (default: `~/.microharness`) |
| `--runs-dir DIR` | Run logs, traces, and artifacts directory (default: `~/.microharness/runs`) |
| `--preset`, `--agent NAME_OR_PATH` | Load a named agent preset or preset folder path |
| `--list-presets`, `--list-agents` | List discovered presets and exit |
| `--list-models` | List configured and plugin-discovered models and exit |
| `--batch` | Run one task and exit without entering interactive chat |
| `--acp` | Run the Agent Client Protocol (ACP) JSON-RPC 2.0 server over `stdio` (also `microharness acp`) |
| `--resume [RUN_ID]` | Resume the most recent session or a specific run ID |
| `--max-steps N` | Cap the maximum steps per task |
| `--timeout SEC` | Task wall-clock timeout in seconds |
| `--bash-timeout SEC` | Per-command timeout for `bash` (default: `300.0`s) |
| `--max-cost USD` | Cumulative USD spend ceiling across parent loop and subagents (`max_cost_usd`, stops with `cost_limit`) |
| `--provider`, `--endpoint`, `--model`, `--api-key` | Override provider profile, URL, model ID, or API key |
| `--cache-ttl {5m,1h,off}` | Prompt cache TTL mode |
| `--reasoning LEVEL` | Reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`, token budget, or `off`) |
| `--permission-mode {auto,ask,read-only}` | Host execution permission mode |
| `--docker`, `--docker-image`, `--docker-network` | Docker container sandboxing and network mode (`none` blocks network) |
| `--docker-memory`, `--docker-cpus`, `--docker-pids-limit` | Container resource limits |
| `--no-network-tools` | Disable outbound network tool plugins and HTTP/SSE MCP servers |
| `--no-tool-docs` | Omit redundant prose tool snippets when native schemas are sent |
| `--inspection-tools` | Also expose read-only `grep`, `glob`, and `git_read` to the main agent |
| `--trust-project-tools` | Allow project-scoped `.microharness/tools/*.py`, `plugins/`, `mcp_servers`, and command hooks |
| `--stream`, `--no-stream` | Enable or disable live SSE token streaming (default from config) |
| `--finish-gate`, `--no-finish-gate` | Require passing verification after edits before `finish` (`finish_verification_gate`, default `false`) |
| `--finish-gate-require-unfiltered`, `--no-finish-gate-require-unfiltered` | Require an unfiltered verification run (not subset filters like `pytest -k` or `go test -run`) to clear `finish_verification_gate` (`finish_gate_require_unfiltered`, default `false`) |
| `--finish-review-gate`, `--no-finish-review-gate` | Require one blind `review-fix` subagent pass after edits before `finish` (`finish_review_gate`, default `false`) |
| `--finish-review-gate-model MODEL`, `--finish-review-gate-effort LEVEL` | Model/effort the review gate asks the agent to use for `review-fix` (asymmetric cross-model review; default: inherit parent model) |
| `--code-mode` | Enable standalone Python `code_mode` for batching local and plugin tools |
| `--no-mcp`, `--mcp-mode {progressive,direct,code_mode,auto}` | Disable MCP or choose MCP/Code Mode exposure |
| `--background-shell`, `--no-background-shell` | Enable or disable background shell process tools (`bg_start`, `bg_status`, `bg_write`, `bg_kill`) |
| `--benchmark {mini-swe,compaction-stress,mcp-mode,calculator,all,deepswe-mini}` | Run a benchmark suite (`--task` filters by comma-separated ID or `!exclude`) |
| `--jobs N` | Run benchmark trials concurrently across `N` workers (`benchmark_jobs`, default `1`) |
| `--repeat K` | Repeat each benchmark task `K` times to compute `pass@k` and `pass^k` (`benchmark_repeat`, default `1`) |
| `--demo {calculator,greeting}` | Run a built-in educational demo |
| `--from-run RUN_OR_SUITE_DIR` | Generalized checkpoint replay from a single run or suite directory (supports `--from-step`, `--mid-run-workspace`, `--subagent`, `--variant-model`, `--only-failed`, `--harbor-suite`, `--eval-cmd`, `--eval`/`--no-eval`, `--replay-out`) |
| `--review-from-run RUN_DIR` | Run standalone blind `review-fix` variants from a finished run (`--reviewer-model`, `--reviewer-effort`, `--reviewer-max-cost-usd`, `--reviewer-max-steps`, `--reviewer-out`, `--harbor-task`) |
| `--checkpoint-workspace-snapshot` | Copy the exact finished workspace into `<run_dir>/workspace_snapshot` at run end (`checkpoint_workspace_snapshot`, default `false`) |
