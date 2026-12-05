# ChatGPT Codex Plugin (`codex`)

Zero-dependency external `ModelProvider`, `ModelCatalogProvider`, and `AuthFlowProvider` plugin connecting `microharness` to ChatGPT's Codex backend (`chatgpt.com/backend-api/codex/responses`) using stdlib OAuth PKCE (`S256` browser flow with manual callback paste fallback), automatic token refresh, disk-cached `/codex/models` discovery, and `UsageTelemetry` + `x-codex-turn-state` sticky prompt caching.

## Install

```bash
# Install directly from GitHub (global ~/.microharness/plugins/codex/)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/codex

# Or from a local clone
uv run microharness plugin install ./examples/plugins/codex
```

## Authenticate & Run

```bash
uv run microharness auth login codex
uv run microharness --list-models
uv run microharness --model codex/gpt-6-luna "Inspect this repository"
```

Update later with `uv run microharness plugin update codex`, or uninstall with `uv run microharness plugin remove codex`.
