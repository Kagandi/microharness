"""Stdlib-only Claude subscription OAuth (PKCE) & Anthropic Messages API plugin for microharness."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.auth_store import AUTH_TYPE_OAUTH, get_auth_record, save_auth_record
from core.defaults import load_defaults
from core.http_transport import open_http_request
from core.plugins import PluginContext, PluginContribution
from core.protocols import ModelCancelledError, StreamCallback
from core.providers import PROVIDER_ALIASES, Connection
from core.types import (
    STREAM_DONE,
    STREAM_REASONING,
    STREAM_TEXT,
    STREAM_TOOL_CALL,
    STREAM_USAGE,
    Message,
    StreamEvent,
    ToolCall,
    normalize_image_part,
    parse_image_data_uri,
)
from core.usage import UsageTelemetry

_EMPTY_TOOL_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}
_UNCACHEABLE_BLOCK_TYPES: frozenset[str] = frozenset({"thinking", "redacted_thinking"})


def _strict_non_negative_int(value: Any) -> int | None:
    """Returns ``value`` only when it is a genuine non-negative int (never bool/float/str)."""
    return value if type(value) is int and value >= 0 else None


def _last_cacheable_block_index(blocks: Any) -> int | None:
    """Returns the index of the last Anthropic content block eligible for ``cache_control``."""
    if not isinstance(blocks, list):
        return None
    for idx in range(len(blocks) - 1, -1, -1):
        block = blocks[idx]
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type in _UNCACHEABLE_BLOCK_TYPES:
            continue
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str) or not text:
                continue
        return idx
    return None


def _select_rolling_anthropic_indices(
    built_messages: list[dict[str, Any]],
    budget: int,
) -> list[tuple[int, int]]:
    """Selects up to ``budget`` ``(message_idx, block_idx)`` pairs for rolling breakpoints.

    Marks the last cacheable block of recent ``user`` turns (which carry user
    prompts and merged ``tool_result`` batches). If the conversation ends on a
    cacheable ``assistant`` turn, that trailing turn is also included.
    """
    if budget <= 0 or not built_messages:
        return []
    candidates: list[tuple[int, int]] = []
    for idx, msg in enumerate(built_messages):
        if msg.get("role") != "user":
            continue
        block_idx = _last_cacheable_block_index(msg.get("content"))
        if block_idx is not None:
            candidates.append((idx, block_idx))
    if built_messages[-1].get("role") == "assistant":
        tail_block_idx = _last_cacheable_block_index(built_messages[-1].get("content"))
        if tail_block_idx is not None:
            candidates.append((len(built_messages) - 1, tail_block_idx))
    return candidates[-budget:]


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout_s: float,
    user_agent: str,
) -> dict[str, Any]:
    """Executes a JSON POST request and returns the parsed JSON object."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": user_agent,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def _resolve_plugin_settings(ctx: PluginContext) -> dict[str, Any]:
    """Resolves declarative Claude plugin settings from defaults, config, and explicit overrides."""
    settings = dict(ctx.plugin.defaults)
    merged = ctx.layers.merged if ctx.layers is not None else {}
    plug_cfg = merged.get("plugins")
    if isinstance(plug_cfg, Mapping):
        entry = plug_cfg.get(ctx.plugin.id)
        if isinstance(entry, Mapping):
            settings.update(entry)
    settings.update(ctx.explicit_config)
    return settings


def _pkce_pair() -> tuple[str, str]:
    """Returns a PKCE ``(verifier, S256 challenge)`` pair without padding."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _parse_callback_input(raw_input: str, expected_state: str) -> tuple[str, str]:
    """Parses a pasted ``CODE#STATE`` value, callback URL, or plain code into ``(code, state)``."""
    text = raw_input.strip()
    if not text:
        raise RuntimeError("No authorization code provided.")
    code = ""
    state = ""
    if text.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(text)
        qs = urllib.parse.parse_qs(parsed.query)
        error = (qs.get("error") or [None])[0]
        if error:
            description = (qs.get("error_description") or [error])[0]
            raise RuntimeError(f"OAuth authorization error: {description}")
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        if not state and parsed.fragment:
            fragment = urllib.parse.parse_qs(parsed.fragment)
            state = (fragment.get("state") or [parsed.fragment])[0].strip()
    elif "#" in text:
        code, _, state = text.partition("#")
        code = code.strip()
        state = state.strip()
    elif "code=" in text:
        qs = urllib.parse.parse_qs(text)
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
    else:
        code = text
    if not code:
        raise RuntimeError("Callback did not contain an authorization code.")
    return code, state or expected_state


def _apply_account_fields(record: dict[str, Any], token_data: Mapping[str, Any]) -> None:
    """Copies non-secret account, organization, and scope metadata into an auth record."""
    account = token_data.get("account")
    if isinstance(account, Mapping):
        account_id = str(account.get("uuid") or "").strip()
        email = str(account.get("email_address") or "").strip()
        if account_id:
            record["account_id"] = account_id
        if email:
            record["account_email"] = email
    organization = token_data.get("organization")
    if isinstance(organization, Mapping):
        organization_id = str(organization.get("uuid") or "").strip()
        if organization_id:
            record["organization_id"] = organization_id
    scope = token_data.get("scope")
    if isinstance(scope, str) and scope.strip():
        record["scope"] = scope.strip()


def _expires_at(token_data: Mapping[str, Any], settings: Mapping[str, Any]) -> int:
    """Computes an absolute expiry timestamp from a token endpoint response."""
    default_ttl = int(settings["claude_default_expires_in_s"])
    try:
        expires_in = int(token_data.get("expires_in") or default_ttl)
    except (TypeError, ValueError):
        expires_in = default_ttl
    return int(time.time()) + expires_in


def _refresh_oauth_record(
    rec: Mapping[str, Any],
    *,
    settings: Mapping[str, Any],
    global_dir: Path | None,
    provider: str = "claude",
) -> dict[str, Any]:
    """Refreshes an expired Claude OAuth record and persists it to auth.json."""
    refresh_token = str(rec.get("refresh_token") or "").strip()
    if not refresh_token:
        raise RuntimeError(
            "Claude OAuth token expired and no refresh_token is stored. "
            "Run `microharness auth login claude`."
        )
    token_data = _post_json(
        str(settings["claude_token_url"]),
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": str(settings["claude_client_id"]),
        },
        timeout_s=float(settings["claude_request_timeout_s"]),
        user_agent=str(settings["claude_token_user_agent"]),
    )
    access_token = str(token_data.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Claude token refresh response missing access_token.")
    updated = dict(rec)
    updated["type"] = AUTH_TYPE_OAUTH
    updated["access_token"] = access_token
    new_refresh = str(token_data.get("refresh_token") or "").strip()
    if new_refresh:
        updated["refresh_token"] = new_refresh
    updated["expires_at"] = _expires_at(token_data, settings)
    _apply_account_fields(updated, token_data)
    if global_dir is not None:
        save_auth_record(global_dir, provider, updated, aliases=PROVIDER_ALIASES)
    return updated


def _resolve_oauth_bearer(
    rec: Mapping[str, Any],
    *,
    settings: Mapping[str, Any],
    global_dir: Path | None,
    provider: str = "claude",
    force_refresh: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Returns ``(access_token, current_record)``, refreshing it when expired or forced."""
    current = dict(rec)
    access_token = str(current.get("access_token") or "").strip()
    if access_token:
        expires_at = current.get("expires_at")
        skew = int(settings["claude_refresh_skew_s"])
        expired = isinstance(expires_at, (int, float)) and time.time() + skew >= expires_at
        if force_refresh or expired:
            current = _refresh_oauth_record(
                current,
                settings=settings,
                global_dir=global_dir,
                provider=provider,
            )
            access_token = str(current["access_token"])
        return access_token, current
    if current.get("refresh_token"):
        current = _refresh_oauth_record(
            current,
            settings=settings,
            global_dir=global_dir,
            provider=provider,
        )
        return str(current["access_token"]), current
    raise RuntimeError(
        "No Claude OAuth credentials found. Run `microharness auth login claude` or `/login claude`."
    )


def _models_cache_path(global_dir: Path | None, settings: Mapping[str, Any]) -> Path | None:
    """Returns the resolved catalog cache path within ``global_dir``, if valid."""
    if global_dir is None:
        return None
    rel = str(settings.get("claude_models_cache_file") or "").strip()
    if not rel:
        return None
    base = global_dir.resolve()
    candidate = (base / rel).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    return candidate


def _invalidate_models_cache(global_dir: Any, settings: Mapping[str, Any]) -> None:
    """Removes any persisted catalog cache after fresh auth or logout."""
    if global_dir is None:
        return
    cache_path = _models_cache_path(Path(global_dir), settings)
    if cache_path is not None:
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            pass


def _read_disk_catalog_cache(
    cache_path: Path | None, *, cache_identity: str, ttl_s: float
) -> tuple[bool, float, list[dict[str, Any]]]:
    """Reads cached Claude models from disk -> ``(is_fresh, remaining_ttl_s, entries)``."""
    if cache_path is None or not cache_path.is_file():
        return False, 0.0, []
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, 0.0, []
    if not isinstance(raw, Mapping):
        return False, 0.0, []
    if str(raw.get("cache_identity") or "") != cache_identity:
        return False, 0.0, []
    models = raw.get("models")
    if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
        return False, 0.0, []
    entries = [dict(m) for m in models]
    fetched_at = raw.get("fetched_at")
    if not isinstance(fetched_at, (int, float)):
        return False, 0.0, entries
    age = max(0.0, time.time() - float(fetched_at))
    remaining = max(0.0, ttl_s - age)
    return remaining > 0.0, remaining, entries


def _write_disk_catalog_cache(
    cache_path: Path | None, *, cache_identity: str, entries: list[dict[str, Any]]
) -> None:
    """Atomically persists pulled catalog entries with ``0o600`` mode."""
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "fetched_at": time.time(),
                "cache_identity": cache_identity,
                "models": entries,
            },
            indent=2,
        )
        tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.replace(tmp_path, cache_path)
    except OSError:
        pass


def _message_text(content: Any) -> str:
    """Extracts concatenated text from a plain string or content part list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type", "text") == "text":
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def _image_block(part: dict[str, Any]) -> dict[str, Any] | None:
    """Converts an OpenAI-style image part into an Anthropic image block."""
    try:
        normalized = normalize_image_part(part)
    except (TypeError, ValueError):
        return None
    raw = normalized.get("image_url")
    url = raw.get("url") if isinstance(raw, dict) else ""
    if not isinstance(url, str) or not url:
        return None
    parsed = parse_image_data_uri(url)
    if parsed is not None:
        media_type, data, _ = parsed
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
    if url.startswith(("http://", "https://")):
        return {"type": "image", "source": {"type": "url", "url": url}}
    return None


def _user_blocks(content: Any, *, supports_vision: bool) -> list[dict[str, Any]]:
    """Converts user content into Anthropic text and image blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        text = str(content or "")
        return [{"type": "text", "text": text}] if text else []
    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                blocks.append({"type": "text", "text": part})
        elif isinstance(part, dict):
            part_type = part.get("type", "text")
            if part_type == "text":
                text = part.get("text")
                if isinstance(text, str) and text:
                    blocks.append({"type": "text", "text": text})
            elif part_type in ("image_url", "image") and supports_vision:
                block = _image_block(part)
                if block is not None:
                    blocks.append(block)
    return blocks


def _stored_thinking_blocks(msg: Message) -> list[dict[str, Any]] | None:
    """Returns signed Anthropic thinking blocks stored for an assistant turn, if any."""
    if not msg.extra_fields:
        return None
    stored = msg.extra_fields.get("reasoning_details")
    if not isinstance(stored, list):
        return None
    if not any(
        isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking") for b in stored
    ):
        return None
    return [copy.deepcopy(b) for b in stored if isinstance(b, dict)]


def _assistant_blocks(msg: Message) -> list[dict[str, Any]]:
    """Converts an assistant message into Anthropic text and tool_use blocks."""
    stored = _stored_thinking_blocks(msg)
    if stored is not None:
        return stored
    blocks: list[dict[str, Any]] = []
    text = _message_text(msg.content)
    if text:
        blocks.append({"type": "text", "text": text})
    for tool_call in msg.tool_calls or ():
        call_id = tool_call.id or f"toolu_{uuid.uuid4().hex[:12]}"
        arguments = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call_id,
                "name": tool_call.name,
                "input": arguments,
            }
        )
    return blocks


def _tool_result_block(msg: Message) -> dict[str, Any]:
    """Converts a tool message into an Anthropic tool_result block."""
    call_id = msg.tool_call_id or f"toolu_{uuid.uuid4().hex[:12]}"
    return {
        "type": "tool_result",
        "tool_use_id": call_id,
        "content": _message_text(msg.content),
    }


def _append_message(
    messages: list[dict[str, Any]], role: str, blocks: list[dict[str, Any]]
) -> None:
    """Appends blocks, merging consecutive same-role turns and leading tool results."""
    if not blocks:
        return
    if not messages and role == "assistant":
        messages.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    if messages and messages[-1]["role"] == role:
        existing = messages[-1]["content"]
        if role == "user" and all(b.get("type") == "tool_result" for b in blocks):
            messages[-1]["content"] = blocks + existing
        else:
            messages[-1]["content"] = existing + blocks
        return
    messages.append({"role": role, "content": list(blocks)})


def _build_messages(messages: list[Message], *, supports_vision: bool) -> list[dict[str, Any]]:
    """Converts harness messages into Anthropic Messages turns."""
    converted: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results() -> None:
        if pending_tool_results:
            _append_message(converted, "user", list(pending_tool_results))
            pending_tool_results.clear()

    for msg in messages:
        if msg.role == "system":
            continue
        if msg.role == "tool":
            pending_tool_results.append(_tool_result_block(msg))
            continue
        flush_tool_results()
        if msg.role == "user":
            _append_message(
                converted, "user", _user_blocks(msg.content, supports_vision=supports_vision)
            )
        elif msg.role == "assistant":
            _append_message(converted, "assistant", _assistant_blocks(msg))
    flush_tool_results()
    return converted


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converts OpenAI-style tool schemas into Anthropic tool definitions."""
    converted: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        spec = function if isinstance(function, dict) else tool
        name = spec.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        parameters = spec.get("parameters")
        if not isinstance(parameters, dict):
            parameters = dict(_EMPTY_TOOL_SCHEMA)
        converted.append(
            {
                "name": name,
                "description": str(spec.get("description") or ""),
                "input_schema": parameters,
            }
        )
    return converted


def _cache_control(ttl: str | None) -> dict[str, Any]:
    """Builds an Anthropic ephemeral cache_control block for the given TTL."""
    control: dict[str, Any] = {"type": "ephemeral"}
    if ttl == "1h":
        control["ttl"] = "1h"
    return control


def _oauth_headers(settings: Mapping[str, Any], token: str, *, accept: str) -> dict[str, str]:
    """Builds the shared Anthropic OAuth headers that the subscription backend expects."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": accept,
        "anthropic-version": str(settings["claude_anthropic_version"]),
        "User-Agent": str(settings["claude_user_agent"]),
    }
    beta = str(settings.get("claude_anthropic_beta") or "").strip()
    if beta:
        headers["anthropic-beta"] = beta
    x_app = str(settings.get("claude_x_app") or "").strip()
    if x_app:
        headers["x-app"] = x_app
    if bool(settings.get("claude_direct_browser_access")):
        headers["anthropic-dangerous-direct-browser-access"] = "true"
    return headers


class ClaudeAuthFlow:
    """Interactive Claude subscription OAuth PKCE login flow."""

    provider = "claude"

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self._cfg = dict(settings)

    def _build_record(self, token_data: Mapping[str, Any]) -> dict[str, Any]:
        """Builds an auth.json record from a token endpoint response."""
        access_token = str(token_data.get("access_token") or "").strip()
        if not access_token:
            raise RuntimeError("OAuth token response missing access_token.")
        record: dict[str, Any] = {
            "type": AUTH_TYPE_OAUTH,
            "access_token": access_token,
            "expires_at": _expires_at(token_data, self._cfg),
        }
        refresh_token = str(token_data.get("refresh_token") or "").strip()
        if refresh_token:
            record["refresh_token"] = refresh_token
        _apply_account_fields(record, token_data)
        account = str(record.get("account_email") or record.get("account_id") or "personal")
        record["message"] = f"Authenticated Claude subscription (account: {account})."
        return record

    def login(
        self,
        *,
        global_dir: Any,
        config: Mapping[str, Any] | None = None,
        profile: Mapping[str, Any] | None = None,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> Mapping[str, Any]:
        """Runs the browser-plus-paste PKCE flow and returns the credential record."""
        verifier, challenge = _pkce_pair()
        state = secrets.token_urlsafe(24)
        client_id = str(self._cfg["claude_client_id"])
        redirect_uri = str(self._cfg["claude_redirect_uri"])
        params = {
            "code": "true",
            "client_id": client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "scope": str(self._cfg["claude_scope"]),
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
        }
        auth_url = f"{self._cfg['claude_authorize_url']}?{urllib.parse.urlencode(params)}"
        print("\nOpen this URL to sign in with Claude:\n", auth_url, flush=True)
        try:
            webbrowser.open(auth_url)
        except (OSError, webbrowser.Error):
            pass
        if prompt_fn is None:
            raise RuntimeError(
                "Claude login needs an interactive terminal to paste the authorization code."
            )
        raw_input = prompt_fn("Paste the Claude authorization code (CODE#STATE) or callback URL: ")
        if not raw_input or not raw_input.strip():
            return {"saved": False, "message": "Login cancelled."}
        code, got_state = _parse_callback_input(raw_input, state)
        if got_state != state:
            raise RuntimeError("OAuth state mismatch; aborting login for safety.")
        token_data = _post_json(
            str(self._cfg["claude_token_url"]),
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": client_id,
                "code_verifier": verifier,
                "state": state,
            },
            timeout_s=float(self._cfg["claude_request_timeout_s"]),
            user_agent=str(self._cfg["claude_token_user_agent"]),
        )
        _invalidate_models_cache(global_dir, self._cfg)
        return self._build_record(token_data)


class ClaudeMessagesModel(UsageTelemetry):
    """Anthropic Messages API streaming client using a Claude OAuth access token."""

    def __init__(
        self,
        *,
        connection: Connection,
        settings: Mapping[str, Any],
        cache_ttl: str | None = "5m",
        reasoning_effort: str | None = None,
        global_dir: Path | str | None = None,
        context_window: int | None = None,
    ) -> None:
        self.endpoint = connection.endpoint or str(settings["claude_messages_url"])
        self.model = connection.model
        self.provider = connection.provider or "claude"
        self.supports_vision = connection.supports_vision
        self.auth_scheme = connection.auth_scheme
        self._settings = dict(settings)
        self._global_dir = Path(global_dir) if global_dir is not None else None
        self._context_window = (
            context_window if type(context_window) is int and context_window > 0 else None
        )
        self._record: dict[str, Any] = dict(connection.auth_record or {})
        self._init_cache_telemetry(cache_ttl)
        core_defaults = load_defaults()
        raw_max_bp = self._settings.get("claude_cache_max_breakpoints")
        if raw_max_bp is None:
            self.cache_max_breakpoints: int = int(core_defaults["cache_max_breakpoints"])
        else:
            parsed_max_bp = _strict_non_negative_int(raw_max_bp)
            if parsed_max_bp is None:
                raise ValueError(
                    f"Unsupported claude_cache_max_breakpoints: {raw_max_bp!r}. "
                    "Must be an integer >= 0."
                )
            self.cache_max_breakpoints = parsed_max_bp
        raw_rolling_bp = self._settings.get("claude_cache_rolling_breakpoints")
        if raw_rolling_bp is None:
            self.cache_rolling_breakpoints: int = int(core_defaults["cache_rolling_breakpoints"])
        else:
            parsed_rolling_bp = _strict_non_negative_int(raw_rolling_bp)
            if parsed_rolling_bp is None:
                raise ValueError(
                    f"Unsupported claude_cache_rolling_breakpoints: {raw_rolling_bp!r}. "
                    "Must be an integer >= 0."
                )
            self.cache_rolling_breakpoints = parsed_rolling_bp
        self._reasoning_effort = reasoning_effort
        self._deadline: float | None = None
        self._cancel_probe: Callable[[], bool] | None = None
        self._last_assistant_fields: dict[str, Any] = {}
        self.total_rate_limit_wait_s = 0.0

    def set_cache_ttl(self, ttl: str | None) -> str | None:
        return super().set_cache_ttl(ttl)

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        self._reasoning_effort = effort
        return self._reasoning_effort

    def get_reasoning_effort(self) -> str | None:
        return self._reasoning_effort

    def set_deadline(self, deadline: float | None) -> None:
        self._deadline = deadline

    def set_cancel_probe(self, probe: Callable[[], bool] | None) -> None:
        self._cancel_probe = probe

    def get_context_window(self) -> int | None:
        return self._context_window

    def get_last_assistant_fields(self) -> dict[str, Any]:
        return dict(self._last_assistant_fields)

    def reset(self) -> None:
        super().reset()
        self._last_assistant_fields = {}

    def _cancelled(self) -> bool:
        probe = self._cancel_probe
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:
            return False

    def _check_cancelled(self) -> None:
        if self._cancelled():
            raise ModelCancelledError("Generation cancelled by user.")

    def _open_request(self, request: urllib.request.Request, *, timeout: float) -> Any:
        probe = self._cancelled if self._cancel_probe is not None else None
        return open_http_request(
            request,
            timeout=timeout,
            cancel_probe=probe,
            deadline=self._deadline,
        )

    def _current_record(self) -> dict[str, Any]:
        if not self._record and self._global_dir is not None:
            stored = get_auth_record(self._global_dir, self.provider, aliases=PROVIDER_ALIASES)
            if isinstance(stored, dict):
                self._record = stored
        return self._record

    def _ensure_bearer_token(self, *, force_refresh: bool = False) -> str:
        token, updated = _resolve_oauth_bearer(
            self._current_record(),
            settings=self._settings,
            global_dir=self._global_dir,
            provider=self.provider,
            force_refresh=force_refresh,
        )
        self._record = updated
        return token

    def _supports_adaptive_thinking(self) -> bool:
        model_id = self.model.strip().lower()
        prefixes = self._settings.get("claude_adaptive_thinking_prefixes")
        if not isinstance(prefixes, list):
            return False
        return any(
            model_id.startswith(str(prefix).strip().lower())
            for prefix in prefixes
            if str(prefix).strip()
        )

    def _payload_effort(self) -> str | None:
        effort = str(self._reasoning_effort or "").strip().lower()
        levels = self._settings.get("claude_effort_levels")
        if not effort or not isinstance(levels, list):
            return None
        return effort if effort in {str(level) for level in levels} else None

    def _build_payload(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        used_breakpoints = 0
        system_blocks: list[dict[str, Any]] = []
        spoof = str(self._settings.get("claude_system_spoof") or "").strip()
        if spoof:
            system_blocks.append({"type": "text", "text": spoof})
        system_chunks: list[str] = []
        for msg in messages:
            if msg.role == "system":
                text = _message_text(msg.content).strip()
                if text:
                    system_chunks.append(text)
        if system_chunks:
            system_blocks.append({"type": "text", "text": "\n\n".join(system_chunks)})
        if self.cache_ttl and system_chunks and used_breakpoints < self.cache_max_breakpoints:
            system_blocks[-1]["cache_control"] = _cache_control(self.cache_ttl)
            used_breakpoints += 1

        converted_tools = _convert_tools(tools)
        if converted_tools and self.cache_ttl and used_breakpoints < self.cache_max_breakpoints:
            converted_tools[-1]["cache_control"] = _cache_control(self.cache_ttl)
            used_breakpoints += 1

        built_messages = _build_messages(messages, supports_vision=self.supports_vision)
        if (
            self.cache_ttl
            and built_messages
            and self.cache_rolling_breakpoints > 0
            and used_breakpoints < self.cache_max_breakpoints
        ):
            rolling_budget = min(
                self.cache_rolling_breakpoints,
                self.cache_max_breakpoints - used_breakpoints,
            )
            for msg_idx, block_idx in _select_rolling_anthropic_indices(
                built_messages, rolling_budget
            ):
                built_messages[msg_idx]["content"][block_idx]["cache_control"] = _cache_control(
                    self.cache_ttl
                )
                used_breakpoints += 1

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self._settings["claude_max_tokens"]),
            "messages": built_messages
            or [{"role": "user", "content": [{"type": "text", "text": "Continue."}]}],
            "stream": True,
        }
        if system_blocks:
            payload["system"] = system_blocks
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = {"type": "auto"}
        if self._supports_adaptive_thinking():
            payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        effort = self._payload_effort()
        if effort is not None:
            payload["output_config"] = {"effort": effort}
        return payload

    def _build_headers(self, token: str) -> dict[str, str]:
        beta = str(self._settings["claude_anthropic_beta"]).strip()
        extra_betas: list[str] = []
        if self.cache_ttl == "1h":
            extra_betas.append(str(self._settings["claude_extended_cache_beta"]).strip())
        if self._payload_effort() is not None:
            extra_betas.append(str(self._settings["claude_effort_beta"]).strip())
        for extra in extra_betas:
            if extra and extra not in beta:
                beta = f"{beta},{extra}" if beta else extra
        settings = {**self._settings, "claude_anthropic_beta": beta}
        headers = _oauth_headers(settings, token, accept="application/json")
        headers["Content-Type"] = "application/json"
        return headers

    def _effective_timeout(self) -> float:
        base = float(self._settings["claude_request_timeout_s"])
        if self._deadline is None:
            return base
        remaining = self._deadline - time.time()
        if remaining <= 0:
            raise TimeoutError("Model deadline reached before request started.")
        return min(base, remaining)

    def _parse_sse(self, resp: Any, on_event: StreamCallback | None) -> tuple[str, list[ToolCall]]:
        text_parts: list[str] = []
        blocks: dict[int, dict[str, Any]] = {}
        block_order: list[int] = []
        usage = {"input": 0, "cache_creation": 0, "cache_read": 0, "output": 0}
        usage_emitted = False
        event_data_lines: list[str] = []

        def emit_usage() -> None:
            nonlocal usage_emitted
            prompt_tokens = usage["input"] + usage["cache_creation"] + usage["cache_read"]
            normalized = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": usage["output"],
                "cached_tokens": usage["cache_read"],
            }
            self._update_usage(normalized)
            usage_emitted = True
            if on_event:
                on_event(StreamEvent(kind=STREAM_USAGE, usage=self.get_last_step_usage()))

        def block_for(index: int, block_type: str) -> dict[str, Any]:
            if index not in blocks:
                block_order.append(index)
                blocks[index] = {"type": block_type}
            return blocks[index]

        def flush_event() -> None:
            if not event_data_lines:
                return
            raw = "\n".join(event_data_lines).strip()
            event_data_lines.clear()
            if not raw:
                return
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                return
            event_type = str(event.get("type") or "")
            if event_type == "message_start":
                message = event.get("message")
                start_usage = message.get("usage") if isinstance(message, dict) else None
                if isinstance(start_usage, dict):
                    usage["input"] = int(start_usage.get("input_tokens") or 0)
                    usage["cache_creation"] = int(
                        start_usage.get("cache_creation_input_tokens") or 0
                    )
                    usage["cache_read"] = int(start_usage.get("cache_read_input_tokens") or 0)
            elif event_type == "content_block_start":
                index = int(event.get("index") or 0)
                content = event.get("content_block")
                if not isinstance(content, dict):
                    return
                block_type = str(content.get("type") or "")
                block = block_for(index, block_type)
                if block_type == "text":
                    block["text"] = str(content.get("text") or "")
                elif block_type == "thinking":
                    block["thinking"] = str(content.get("thinking") or "")
                    block["signature"] = str(content.get("signature") or "")
                elif block_type == "redacted_thinking":
                    block["data"] = str(content.get("data") or "")
                elif block_type == "tool_use":
                    block["id"] = str(content.get("id") or "")
                    block["name"] = str(content.get("name") or "")
                    block["input_json"] = ""
                    if on_event:
                        on_event(
                            StreamEvent(
                                kind=STREAM_TOOL_CALL,
                                tool_index=index,
                                tool_call_id=block["id"],
                                tool_name=block["name"],
                            )
                        )
            elif event_type == "content_block_delta":
                index = int(event.get("index") or 0)
                delta = event.get("delta")
                if not isinstance(delta, dict):
                    return
                block = blocks.get(index)
                if block is None:
                    return
                delta_type = str(delta.get("type") or "")
                if delta_type == "text_delta":
                    text = str(delta.get("text") or "")
                    if text:
                        block["text"] = str(block.get("text") or "") + text
                        text_parts.append(text)
                        if on_event:
                            on_event(StreamEvent(kind=STREAM_TEXT, text=text))
                elif delta_type == "thinking_delta":
                    thinking = str(delta.get("thinking") or "")
                    if thinking:
                        block["thinking"] = str(block.get("thinking") or "") + thinking
                        if on_event:
                            on_event(StreamEvent(kind=STREAM_REASONING, text=thinking))
                elif delta_type == "signature_delta":
                    block["signature"] = str(block.get("signature") or "") + str(
                        delta.get("signature") or ""
                    )
                elif delta_type == "input_json_delta":
                    partial = str(delta.get("partial_json") or "")
                    if partial:
                        block["input_json"] = str(block.get("input_json") or "") + partial
                        if on_event:
                            on_event(
                                StreamEvent(
                                    kind=STREAM_TOOL_CALL,
                                    tool_index=index,
                                    tool_call_id=str(block.get("id") or ""),
                                    tool_name=str(block.get("name") or ""),
                                    arguments_delta=partial,
                                )
                            )
            elif event_type == "message_delta":
                delta_usage = event.get("usage")
                if isinstance(delta_usage, dict):
                    usage["output"] = int(delta_usage.get("output_tokens") or 0)
                emit_usage()
            elif event_type == "error":
                error = event.get("error") or event
                raise RuntimeError(f"Claude API error: {error}")

        while True:
            self._check_cancelled()
            raw_line = resp.readline()
            if not raw_line:
                flush_event()
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                flush_event()
                continue
            if line.startswith("data:"):
                event_data_lines.append(line[5:].lstrip())

        if not usage_emitted:
            emit_usage()
        if on_event:
            on_event(StreamEvent(kind=STREAM_DONE))

        text = "".join(text_parts)
        tool_calls: list[ToolCall] = []
        for index in block_order:
            block = blocks[index]
            if block.get("type") != "tool_use":
                continue
            raw_args = str(block.get("input_json") or "").strip() or "{}"
            try:
                parsed = json.loads(raw_args)
                arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                arguments = {"_raw": raw_args}
            tool_calls.append(
                ToolCall(
                    id=str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    name=str(block.get("name") or ""),
                    arguments=arguments,
                )
            )

        if any(block.get("type") in ("thinking", "redacted_thinking") for block in blocks.values()):
            replay: list[dict[str, Any]] = []
            for index in block_order:
                block = blocks[index]
                block_type = block.get("type")
                if block_type == "text":
                    replay.append({"type": "text", "text": str(block.get("text") or "")})
                elif block_type == "thinking":
                    replay.append(
                        {
                            "type": "thinking",
                            "thinking": str(block.get("thinking") or ""),
                            "signature": str(block.get("signature") or ""),
                        }
                    )
                elif block_type == "redacted_thinking":
                    replay.append(
                        {"type": "redacted_thinking", "data": str(block.get("data") or "")}
                    )
                elif block_type == "tool_use":
                    raw_args = str(block.get("input_json") or "").strip() or "{}"
                    try:
                        parsed = json.loads(raw_args)
                        tool_input = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        tool_input = {"_raw": raw_args}
                    replay.append(
                        {
                            "type": "tool_use",
                            "id": str(block.get("id") or ""),
                            "name": str(block.get("name") or ""),
                            "input": tool_input,
                        }
                    )
            self._last_assistant_fields = {"reasoning_details": replay}
        return text, tool_calls

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None = None,
    ) -> tuple[str, list[ToolCall]]:
        self.last_usage = {}
        self._last_assistant_fields = {}
        payload = self._build_payload(messages, tools)
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(2):
            self._check_cancelled()
            token = self._ensure_bearer_token(force_refresh=(attempt > 0))
            headers = self._build_headers(token)
            req = urllib.request.Request(self.endpoint, data=body, method="POST", headers=headers)
            try:
                with self._open_request(req, timeout=self._effective_timeout()) as resp:
                    return self._parse_sse(resp, on_event)
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0 and self._current_record().get("refresh_token"):
                    continue
                raise RuntimeError(f"Claude HTTP {exc.code} ({self.model}): {err_text}") from exc

        raise RuntimeError("Claude request failed after token refresh.")

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        return self.generate_stream(messages, tools, on_event=None)


def _cache_identity(rec: Mapping[str, Any]) -> str:
    """Returns a stable per-account cache key without storing the raw token."""
    account_id = str(rec.get("account_id") or "").strip()
    if account_id:
        return account_id
    token = str(rec.get("access_token") or "").strip()
    if token:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    return "anonymous"


class ClaudeModelProvider:
    """ModelProvider + ModelCatalogProvider for Claude subscriptions."""

    name = "claude"

    def __init__(
        self,
        settings: Mapping[str, Any],
        default_global_dir: Path | None = None,
    ) -> None:
        self._settings = dict(settings)
        self._default_global_dir = default_global_dir
        self._context_windows: dict[str, int] = {}

    def supports(self, connection: Connection) -> bool:
        return (connection.provider or "").strip().lower() == "claude"

    def _models_url(self) -> str:
        base_url = str(self._settings["claude_models_url"]).strip()
        try:
            limit = int(self._settings["claude_models_limit"])
        except (TypeError, ValueError):
            return base_url
        if limit <= 0:
            return base_url
        separator = "&" if "?" in base_url else "?"
        return f"{base_url}{separator}{urllib.parse.urlencode({'limit': limit})}"

    def _fetch_models_payload(
        self, rec: Mapping[str, Any], *, global_dir: Path | None
    ) -> dict[str, Any]:
        url = self._models_url()
        timeout_s = float(self._settings["claude_request_timeout_s"])
        current = dict(rec)
        for attempt in range(2):
            token, current = _resolve_oauth_bearer(
                current,
                settings=self._settings,
                global_dir=global_dir,
                provider=self.name,
                force_refresh=(attempt > 0),
            )
            headers = _oauth_headers(self._settings, token, accept="application/json")
            req = urllib.request.Request(url, method="GET", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return payload if isinstance(payload, dict) else {}
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0 and current.get("refresh_token"):
                    continue
                raise RuntimeError(f"Claude models HTTP {exc.code}: {err_text}") from exc
        return {}

    def _parse_models_payload(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        raw_models = payload.get("data")
        if not isinstance(raw_models, list):
            return []
        default_context = self._settings.get("claude_context_tokens")
        entries: list[dict[str, Any]] = []
        for item in raw_models:
            if not isinstance(item, Mapping):
                continue
            model_id = str(item.get("id") or "").strip()
            if not model_id:
                continue
            display = str(item.get("display_name") or "").strip()
            entry: dict[str, Any] = {
                "name": f"claude/{model_id}",
                "model": model_id,
                "provider": "claude",
                "description": display or f"Claude model {model_id}",
                "supports_vision": True,
            }
            context_window = (
                item.get("max_input_tokens") or item.get("context_window") or default_context
            )
            if type(context_window) is int and context_window > 0:
                entry["max_context_tokens"] = context_window
                self._context_windows[model_id.lower()] = context_window
            entries.append(entry)
        return entries

    def _fallback_entries(
        self, registry: Mapping[str, Mapping[str, Any]] | None
    ) -> list[dict[str, Any]]:
        profile = registry.get("claude") if isinstance(registry, Mapping) else None
        model_id = str((profile or {}).get("default_model") or "").strip()
        if not model_id:
            return []
        context_window = self._settings.get("claude_context_tokens")
        entry: dict[str, Any] = {
            "name": f"claude/{model_id}",
            "model": model_id,
            "provider": "claude",
            "description": f"Claude default ({model_id})",
            "supports_vision": True,
        }
        if type(context_window) is int and context_window > 0:
            entry["max_context_tokens"] = context_window
            self._context_windows[model_id.lower()] = context_window
        return [entry]

    def list_models(
        self,
        *,
        config: Mapping[str, Any] | None = None,
        registry: Mapping[str, Mapping[str, Any]] | None = None,
        global_dir: Any = None,
    ) -> list[dict[str, Any]]:
        effective_dir = Path(global_dir) if global_dir is not None else self._default_global_dir
        if effective_dir is None:
            return []
        rec = get_auth_record(effective_dir, self.name, aliases=PROVIDER_ALIASES)
        if not isinstance(rec, Mapping) or not str(rec.get("access_token") or "").strip():
            return []

        identity = _cache_identity(rec)
        cache_path = _models_cache_path(effective_dir, self._settings)
        try:
            ttl_s = float(self._settings["claude_models_cache_ttl_s"])
        except (TypeError, ValueError):
            ttl_s = 0.0
        fresh, _, disk_entries = _read_disk_catalog_cache(
            cache_path, cache_identity=identity, ttl_s=ttl_s
        )
        if fresh and disk_entries:
            for entry in disk_entries:
                model_id = str(entry.get("model") or "").lower()
                context_window = entry.get("max_context_tokens")
                if model_id and type(context_window) is int and context_window > 0:
                    self._context_windows[model_id] = context_window
            return disk_entries

        stale = disk_entries
        try:
            payload = self._fetch_models_payload(rec, global_dir=effective_dir)
            entries = self._parse_models_payload(payload)
        except (OSError, ValueError, RuntimeError, TypeError):
            return stale or self._fallback_entries(registry)
        if not entries:
            return stale or self._fallback_entries(registry)
        _write_disk_catalog_cache(cache_path, cache_identity=identity, entries=entries)
        return entries

    def create_model(
        self,
        connection: Connection,
        *,
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
        global_dir: Any = None,
        config: Mapping[str, Any] | None = None,
    ) -> ClaudeMessagesModel:
        effective_dir = global_dir if global_dir is not None else self._default_global_dir
        context_window = self._context_windows.get(connection.model.strip().lower())
        if context_window is None:
            raw = self._settings.get("claude_context_tokens")
            context_window = raw if type(raw) is int and raw > 0 else None
        return ClaudeMessagesModel(
            connection=connection,
            settings=self._settings,
            cache_ttl=cache_ttl,
            reasoning_effort=reasoning_effort,
            global_dir=effective_dir,
            context_window=context_window,
        )


def create_plugin(ctx: PluginContext) -> PluginContribution:
    """Entry point invoked by core/plugins/loader.py."""
    settings = _resolve_plugin_settings(ctx)
    return PluginContribution(
        model_providers=[ClaudeModelProvider(settings, default_global_dir=ctx.global_dir)],
        auth_flows=[ClaudeAuthFlow(settings)],
    )
