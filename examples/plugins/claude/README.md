# Claude Subscription Plugin (`claude`)

Zero-dependency external `ModelProvider`, `ModelCatalogProvider`, and `AuthFlowProvider` plugin connecting `microharness` to a Claude subscription through Anthropic's OAuth (PKCE) login and the native Messages API (`api.anthropic.com/v1/messages`). It mirrors the `examples/plugins/codex` plugin: OAuth login with a manual code paste, automatic token refresh, cached `/v1/models` discovery, streaming SSE with tool calls, vision, adaptive thinking, and `UsageTelemetry`.

The plugin uses the public Claude Code OAuth client. It is an unofficial integration. Anthropic can change or revoke the OAuth contract at any time, and since April 2026 it can meter third-party OAuth use against a separate prepaid balance that may be empty. The subscription backend also classifies requests by system prompt and tool names. This plugin sends the Claude Code identity first and leaves your harness tool names unchanged, so some accounts may still reject requests.

## Install

```bash
# Install directly from GitHub (global ~/.microharness/plugins/claude/)
uv run microharness plugin install https://github.com/Kagandi/microharness/tree/main/examples/plugins/claude

# Or from a local clone
uv run microharness plugin install ./examples/plugins/claude
```

## Authenticate & Run

```bash
uv run microharness auth login claude
uv run microharness --list-models
uv run microharness --model claude/claude-sonnet-5-5 "Inspect this repository"
```

`auth login claude` opens `claude.ai/oauth/authorize`. After you approve, the callback page shows a value like `CODE#STATE`. Paste it back into the terminal.

Update later with `uv run microharness plugin update claude`, or uninstall with `uv run microharness plugin remove claude`.

## What it provides

- `ClaudeAuthFlow`: OAuth 2.0 authorization code + PKCE (`S256`) with `code=true` manual paste, state validation, and JSON token exchange.
- `ClaudeMessagesModel`: native Anthropic Messages API streaming client with tool calls, tool results, images, prompt caching, adaptive thinking, cancellation, deadlines, and token telemetry.
- `ClaudeModelProvider`: `/v1/models` catalog discovery with a 1-hour disk cache (`cache/claude_models.json`) and offline fallback to the configured default model.

## Settings

All operational values live in [`defaults.json`](defaults.json) and can be overridden in `config.json` under `plugins.claude` or in the plugin entry. Do not edit `provider.py` to change them.

| Key | Default | Purpose |
| :--- | :--- | :--- |
| `claude_client_id` | `9d1c250a-e61b-44d9-88ed-5944d1962f5e` | Public Claude Code OAuth client |
| `claude_authorize_url` | `https://claude.ai/oauth/authorize` | Browser authorization endpoint |
| `claude_token_url` | `https://platform.claude.com/v1/oauth/token` | Code exchange and refresh endpoint |
| `claude_redirect_uri` | `https://platform.claude.com/oauth/code/callback` | Manual paste callback |
| `claude_scope` | `org:create_api_key user:profile user:inference` | Requested scopes |
| `claude_messages_url` | `https://api.anthropic.com/v1/messages` | Inference endpoint |
| `claude_models_url` | `https://api.anthropic.com/v1/models` | Catalog endpoint |
| `claude_anthropic_version` | `2023-06-01` | Required `anthropic-version` header |
| `claude_anthropic_beta` | `oauth-2025-04-20,claude-code-20250219,fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14,context-1m-2025-08-07` | Required OAuth and feature beta headers |
| `claude_extended_cache_beta` | `extended-cache-ttl-2025-04-11` | Beta header added when the cache TTL is `1h` |
| `claude_cache_max_breakpoints` | `4` | Hard cap on total `cache_control` breakpoints per request |
| `claude_cache_rolling_breakpoints` | `2` | Rolling conversation `cache_control` breakpoints placed on recent turn boundaries |
| `claude_user_agent` | `claude-cli/2.1.333 (external, cli)` | Inference User-Agent the subscription backend expects |
| `claude_x_app` | `cli` | Required `x-app` header |
| `claude_direct_browser_access` | `true` | Sends `anthropic-dangerous-direct-browser-access: true` |
| `claude_max_tokens` | `32000` | Default response budget |
| `claude_default_expires_in_s` | `28800` | Fallback token lifetime when the token response omits `expires_in` |
| `claude_context_tokens` | `1000000` | Fallback context window for the default model |
| `claude_system_spoof` | `You are Claude Code, Anthropic's official CLI for Claude.` | First system block the subscription backend expects |
| `claude_adaptive_thinking_prefixes` | `claude-fable-5`, `claude-opus-5`, `claude-sonnet-5`, ... | Model prefixes that accept adaptive thinking |
| `claude_effort_levels` | `low`/`medium`/`high`/`xhigh`/`max` | Effort levels forwarded as `output_config.effort` |
| `claude_effort_beta` | `effort-2025-11-24` | Beta header added when an effort level is sent |

## Notes

- Tokens are stored as an `oauth` record in `~/.microharness/auth.json` with `0o600` permissions. Access tokens expire after 8 hours and refresh automatically.
- The OAuth token is accepted for inference only when the request looks like Claude Code. The plugin sends the identity string as its own first system block and keeps your prompt in a second block. Do not merge them.
- Prompt caching uses `cache_control` on the real system block, the last tool definition, and up to `claude_cache_rolling_breakpoints` (`2`) rolling conversation turn boundaries (last cacheable `text`, `image`, `tool_use`, or `tool_result` block—never `thinking`/`redacted_thinking`), strictly capped at `claude_cache_max_breakpoints` (`4`). Selecting `1h` also adds the `extended-cache-ttl-2025-04-11` beta.
- Adaptive thinking is on by default on current Claude models. The plugin sends `thinking: {"type": "adaptive", "display": "summarized"}` for models that accept it so reasoning streams to the harness, and maps `--reasoning` to `output_config.effort`. It never sends the manual `enabled`/`budget_tokens` form, which current models reject.
- Thinking requires replaying signed thinking blocks. The model stores them in assistant `reasoning_details` and replays them on the next turn; older turns are pruned by memory compaction, which is safe.
- The catalog falls back to the provider `default_model` when `/v1/models` is unavailable.
