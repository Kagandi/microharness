"""Stdlib-only ChatGPT Codex OAuth (PKCE) & Responses API plugin for microharness."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import sys
import threading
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
)
from core.usage import UsageTelemetry


def _decode_jwt_claims(token: str | None) -> dict[str, Any]:
    """Best-effort decode of JWT payload claims without signature verification."""
    if not token or not isinstance(token, str):
        return {}
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    payload = parts[1]
    padding = "=" * (-len(payload) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload + padding)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def _extract_account_id(token_data: Mapping[str, Any], claim_ns: str) -> str | None:
    """Extracts chatgpt_account_id from OpenAI id_token or access_token claims."""
    for key in ("id_token", "access_token"):
        claims = _decode_jwt_claims(token_data.get(key))
        ns_claims = claims.get(claim_ns)
        if isinstance(ns_claims, dict):
            acct = ns_claims.get("chatgpt_account_id")
            if isinstance(acct, str) and acct.strip():
                return acct.strip()
        acct = claims.get("chatgpt_account_id")
        if isinstance(acct, str) and acct.strip():
            return acct.strip()
    return None


def _post_form_json(url: str, form: Mapping[str, str], timeout_s: float) -> dict[str, Any]:
    """Executes an OAuth form-urlencoded POST returning parsed JSON."""
    body = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc


def _refresh_oauth_record(
    rec: Mapping[str, Any],
    *,
    settings: Mapping[str, Any],
    global_dir: Path | None,
    provider: str = "codex",
) -> dict[str, Any]:
    """Refreshes an expired Codex OAuth record and persists it to auth.json."""
    refresh_tok = str(rec.get("refresh_token") or "").strip()
    if not refresh_tok:
        raise RuntimeError(
            "Codex OAuth token expired and no refresh_token is stored. "
            "Run `microharness auth login codex`."
        )
    token_data = _post_form_json(
        str(settings["codex_token_url"]),
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_tok,
            "client_id": str(settings["codex_client_id"]),
        },
        timeout_s=float(settings["codex_request_timeout_s"]),
    )
    new_access = str(token_data.get("access_token") or "").strip()
    if not new_access:
        raise RuntimeError("Codex token refresh response missing access_token.")
    updated = dict(rec)
    updated["type"] = AUTH_TYPE_OAUTH
    updated["access_token"] = new_access
    if token_data.get("refresh_token"):
        updated["refresh_token"] = str(token_data["refresh_token"]).strip()
    expires_in = int(token_data.get("expires_in", 3600))
    updated["expires_at"] = int(time.time()) + expires_in
    acct = _extract_account_id(token_data, str(settings["codex_token_claim_ns"]))
    if acct:
        updated["account_id"] = acct
    if global_dir is not None:
        save_auth_record(global_dir, provider, updated, aliases=PROVIDER_ALIASES)
    return updated


def _models_cache_path(global_dir: Path | None, settings: Mapping[str, Any]) -> Path | None:
    """Returns the resolved disk cache path within ``global_dir``, if valid."""
    if global_dir is None:
        return None
    rel = str(settings.get("codex_models_cache_file") or "").strip()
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
    """Removes any persisted model catalog cache after fresh auth or logout."""
    if global_dir is None:
        return
    cache_path = _models_cache_path(Path(global_dir), settings)
    if cache_path is not None:
        try:
            cache_path.unlink(missing_ok=True)
        except OSError:
            pass


def _read_disk_catalog_cache(
    cache_path: Path | None, *, account_id: str, ttl_s: float
) -> tuple[bool, float, list[dict[str, Any]]]:
    """Reads cached Codex models from disk -> ``(is_fresh, remaining_ttl_s, entries)``."""
    if cache_path is None or not cache_path.is_file():
        return False, 0.0, []
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, 0.0, []
    if not isinstance(raw, Mapping):
        return False, 0.0, []
    if str(raw.get("account_id") or "") != account_id:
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
    cache_path: Path | None, *, account_id: str, entries: list[dict[str, Any]]
) -> None:
    """Atomically persists pulled Codex model catalog entries with ``0o600`` mode."""
    if cache_path is None:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "fetched_at": time.time(),
                "account_id": account_id,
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


def _resolve_oauth_bearer(
    rec: Mapping[str, Any],
    *,
    settings: Mapping[str, Any],
    global_dir: Path | None,
    provider: str = "codex",
    api_key: str | None = None,
    force_refresh: bool = False,
) -> tuple[str, str | None, dict[str, Any]]:
    """Returns ``(bearer_token, account_id, current_record)``, refreshing if expired."""
    current = dict(rec)
    access_tok = str(current.get("access_token") or "").strip()
    if access_tok:
        skew = int(settings["codex_refresh_skew_s"])
        expires_at = current.get("expires_at")
        expired = isinstance(expires_at, (int, float)) and time.time() + skew >= expires_at
        if force_refresh or expired:
            current = _refresh_oauth_record(
                current,
                settings=settings,
                global_dir=global_dir,
                provider=provider,
            )
            access_tok = str(current["access_token"])
        acct = str(current.get("account_id") or "").strip() or None
        return access_tok, acct, current
    if api_key:
        return api_key, None, current
    raise RuntimeError(
        "No Codex OAuth credentials found. Run `microharness auth login codex` or `/login codex`."
    )


def _resolve_plugin_settings(ctx: PluginContext) -> dict[str, Any]:
    """Resolves declarative Codex plugin settings (defaults < merged config < explicit plugin config)."""
    settings = dict(ctx.plugin.defaults)
    merged = ctx.layers.merged if ctx.layers is not None else {}
    plug_cfg = merged.get("plugins")
    if isinstance(plug_cfg, Mapping):
        entry = plug_cfg.get(ctx.plugin.id)
        if isinstance(entry, Mapping):
            settings.update(entry)
    settings.update(ctx.explicit_config)
    return settings


class _ReuseAddrHTTPServer(http.server.HTTPServer):
    allow_reuse_address = True


class CodexAuthFlow:
    """Interactive OAuth PKCE browser login flow for ChatGPT Codex."""

    provider = "codex"

    def __init__(self, settings: Mapping[str, Any]) -> None:
        self._cfg = dict(settings)

    def _build_record(self, token_data: Mapping[str, Any]) -> dict[str, Any]:
        access_token = str(token_data.get("access_token") or "").strip()
        if not access_token:
            raise RuntimeError("OAuth token response missing access_token.")
        refresh_token = str(token_data.get("refresh_token") or "").strip()
        expires_in_raw = token_data.get("expires_in", 3600)
        try:
            expires_in = int(expires_in_raw)
        except (TypeError, ValueError):
            expires_in = 3600
        account_id = _extract_account_id(token_data, str(self._cfg["codex_token_claim_ns"]))
        record: dict[str, Any] = {
            "type": AUTH_TYPE_OAUTH,
            "access_token": access_token,
            "expires_at": int(time.time()) + expires_in,
        }
        if refresh_token:
            record["refresh_token"] = refresh_token
        if account_id:
            record["account_id"] = account_id
        record["message"] = f"Authenticated ChatGPT Codex (account: {account_id or 'personal'})."
        return record

    def _parse_code_and_state(self, raw_input: str, expected_state: str) -> tuple[str, str]:
        text = raw_input.strip()
        if text.startswith(("http://", "https://", "/")):
            parsed = urllib.parse.urlparse(text)
            qs = urllib.parse.parse_qs(parsed.query)
        elif "code=" in text:
            qs = urllib.parse.parse_qs(text)
        else:
            return text, expected_state
        err = (qs.get("error") or [None])[0]
        if err:
            desc = (qs.get("error_description") or [err])[0]
            raise RuntimeError(f"OAuth authorization error: {desc}")
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [""])[0].strip()
        if not code:
            raise RuntimeError("Callback URL did not contain an authorization code.")
        return code, state

    def login(
        self,
        *,
        global_dir: Any,
        config: Mapping[str, Any] | None = None,
        profile: Mapping[str, Any] | None = None,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> Mapping[str, Any]:
        verifier = secrets.token_urlsafe(64)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        state = secrets.token_urlsafe(24)

        client_id = str(self._cfg["codex_client_id"])
        redirect_uri = str(self._cfg["codex_redirect_uri"])
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": str(self._cfg["codex_scope"]),
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": state,
            "id_token_add_organizations": "true",
            "codex_cli_simplified_flow": "true",
            "originator": str(self._cfg["codex_originator"]),
        }
        auth_url = f"{self._cfg['codex_authorize_url']}?{urllib.parse.urlencode(params)}"
        timeout_s = float(self._cfg["codex_login_timeout_s"])
        port = int(self._cfg["codex_callback_port"])

        result_box: dict[str, str] = {}
        done_event = threading.Event()

        class _CallbackHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/auth/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                if "error" in qs:
                    result_box["error"] = (qs.get("error_description") or qs["error"])[0]
                elif "code" in qs:
                    result_box["code"] = qs["code"][0]
                    result_box["state"] = (qs.get("state") or [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                html = (
                    "<html><body><h2>ChatGPT Codex login received.</h2>"
                    "<p>You can close this tab and return to microharness.</p></body></html>"
                )
                self.wfile.write(html.encode("utf-8"))
                done_event.set()

            def log_message(self, format: str, *args: Any) -> None:
                return None

        server: _ReuseAddrHTTPServer | None = None
        server_thread: threading.Thread | None = None
        try:
            server = _ReuseAddrHTTPServer(("127.0.0.1", port), _CallbackHandler)
            server.timeout = 0.5
            server_thread = threading.Thread(
                target=_serve_until,
                args=(server, done_event, timeout_s),
                daemon=True,
            )
            server_thread.start()
        except OSError as exc:
            server = None
            print(
                f"Note: localhost:{port} callback listener unavailable ({exc}); "
                "using manual callback URL paste.",
                file=sys.stderr,
            )

        print("\nOpen this URL to sign in with ChatGPT Codex:\n", auth_url, flush=True)
        try:
            webbrowser.open(auth_url)
        except (OSError, webbrowser.Error):
            pass

        try:
            if server is not None:
                print(
                    f"Waiting up to {int(timeout_s)}s for browser callback on localhost:{port}...",
                    flush=True,
                )
                done_event.wait(timeout=timeout_s)
            if "error" in result_box:
                raise RuntimeError(f"OAuth callback error: {result_box['error']}")
            code = result_box.get("code", "")
            got_state = result_box.get("state", "")
            if not code:
                if prompt_fn is None:
                    raise RuntimeError("Timed out waiting for OAuth callback.")
                raw_redirect = prompt_fn(
                    "Paste the redirect URL (http://localhost:1455/auth/callback?code=...) or code: "
                )
                if not raw_redirect or not raw_redirect.strip():
                    return {"saved": False, "message": "Login cancelled."}
                code, got_state = self._parse_code_and_state(raw_redirect, state)
            if got_state != state:
                raise RuntimeError("OAuth state mismatch; aborting login for safety.")
        finally:
            done_event.set()
            if server is not None:
                server.server_close()

        token_data = _post_form_json(
            str(self._cfg["codex_token_url"]),
            {
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": redirect_uri,
            },
            timeout_s=float(self._cfg["codex_request_timeout_s"]),
        )
        _invalidate_models_cache(global_dir, self._cfg)
        return self._build_record(token_data)


def _serve_until(
    server: http.server.HTTPServer, stop_event: threading.Event, max_seconds: float
) -> None:
    deadline = time.monotonic() + max_seconds
    while not stop_event.is_set() and time.monotonic() < deadline:
        server.handle_request()


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return ""


def _convert_user_content(content: Any, *, supports_vision: bool) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "input_text", "text": str(content or "")}]
    out: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            out.append({"type": "input_text", "text": str(part.get("text") or "")})
        elif ptype == "image_url" and supports_vision:
            img = part.get("image_url")
            url = img.get("url") if isinstance(img, dict) else None
            if isinstance(url, str) and url:
                out.append({"type": "input_image", "image_url": url})
    return out or [{"type": "input_text", "text": ""}]


class CodexResponsesModel(UsageTelemetry):
    """ChatGPT Codex backend Responses API streaming client."""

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
        self.endpoint = connection.endpoint or "https://chatgpt.com/backend-api/codex/responses"
        self.model = connection.model
        self.provider = connection.provider or "codex"
        self.supports_vision = connection.supports_vision
        self.auth_scheme = connection.auth_scheme
        self._settings = dict(settings)
        self._global_dir = Path(global_dir) if global_dir is not None else None
        self._context_window = (
            context_window if type(context_window) is int and context_window > 0 else None
        )
        self._record: dict[str, Any] = dict(connection.auth_record or {})
        self._api_key = connection.api_key
        self._init_cache_telemetry(cache_ttl)
        self._reasoning_effort = reasoning_effort
        self._deadline: float | None = None
        self._cancel_probe: Callable[[], bool] | None = None
        self._session_id = f"mh-{uuid.uuid4().hex[:16]}"
        self._turn_state: str | None = None
        self._turn_state_account: str | None = None
        self.total_rate_limit_wait_s = 0.0

    def set_cache_ttl(self, ttl: str | None) -> str | None:
        normalized = super().set_cache_ttl(ttl)
        if not normalized:
            self._turn_state = None
            self._turn_state_account = None
        return normalized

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

    def reset(self) -> None:
        super().reset()
        self._session_id = f"mh-{uuid.uuid4().hex[:16]}"
        self._turn_state = None
        self._turn_state_account = None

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

    def _ensure_bearer_token(self, *, force_refresh: bool = False) -> tuple[str, str | None]:
        tok, acct, updated = _resolve_oauth_bearer(
            self._current_record(),
            settings=self._settings,
            global_dir=self._global_dir,
            provider=self.provider,
            api_key=self._api_key,
            force_refresh=force_refresh,
        )
        self._record = updated
        return tok, acct

    def _build_payload(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        system_chunks: list[str] = []
        input_items: list[dict[str, Any]] = []
        pending_call_ids: list[str] = []

        for msg in messages:
            if msg.role == "system":
                txt = _message_text(msg.content).strip()
                if txt:
                    system_chunks.append(txt)
            elif msg.role == "user":
                input_items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": _convert_user_content(
                            msg.content, supports_vision=self.supports_vision
                        ),
                    }
                )
            elif msg.role == "assistant":
                txt = _message_text(msg.content)
                if txt:
                    input_items.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": txt}],
                        }
                    )
                for tc in msg.tool_calls or ():
                    call_id = tc.id or f"call_{uuid.uuid4().hex[:12]}"
                    pending_call_ids.append(call_id)
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments or {}),
                        }
                    )
            elif msg.role == "tool":
                cid = msg.tool_call_id or (
                    pending_call_ids.pop(0) if pending_call_ids else f"call_{uuid.uuid4().hex[:12]}"
                )
                if cid in pending_call_ids:
                    pending_call_ids.remove(cid)
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": cid,
                        "output": _message_text(msg.content),
                    }
                )

        flat_tools: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function")
            if isinstance(fn, dict):
                flat_tools.append(
                    {
                        "type": "function",
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            elif tool.get("name"):
                flat_tools.append(tool)

        instructions = "\n\n".join(system_chunks).strip() or str(
            self._settings["codex_fallback_instructions"]
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": instructions,
            "input": input_items,
            "stream": True,
            "store": False,
        }
        if flat_tools:
            payload["tools"] = flat_tools
            payload["tool_choice"] = "auto"
        if self.cache_ttl:
            payload["prompt_cache_key"] = self._session_id
        if self._reasoning_effort:
            payload["reasoning"] = {
                "effort": str(self._reasoning_effort).strip().lower(),
                "summary": "auto",
            }
        return payload

    def _effective_timeout(self) -> float:
        base = float(self._settings["codex_request_timeout_s"])
        if self._deadline is None:
            return base
        rem = self._deadline - time.time()
        if rem <= 0:
            raise TimeoutError("Model deadline reached before request started.")
        return min(base, rem)

    def _parse_sse(self, resp: Any, on_event: StreamCallback | None) -> tuple[str, list[ToolCall]]:
        text_parts: list[str] = []
        calls_by_item: dict[str, dict[str, Any]] = {}
        ordered_items: list[str] = []
        event_data_lines: list[str] = []

        def _flush_event() -> None:
            if not event_data_lines:
                return
            raw = "\n".join(event_data_lines).strip()
            event_data_lines.clear()
            if not raw or raw == "[DONE]":
                return
            try:
                ev = json.loads(raw)
            except json.JSONDecodeError:
                return
            etype = str(ev.get("type") or "")

            if etype == "response.output_text.delta":
                delta = str(ev.get("delta") or "")
                if delta:
                    text_parts.append(delta)
                    if on_event:
                        on_event(StreamEvent(kind=STREAM_TEXT, text=delta))

            elif etype in (
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            ):
                delta = str(ev.get("delta") or "")
                if delta and on_event:
                    on_event(StreamEvent(kind=STREAM_REASONING, text=delta))

            elif etype == "response.output_item.added":
                item = ev.get("item")
                if isinstance(item, dict) and item.get("type") == "function_call":
                    item_id = str(item.get("id") or item.get("call_id") or len(ordered_items))
                    call_id = str(item.get("call_id") or item_id)
                    name = str(item.get("name") or "")
                    idx = len(ordered_items)
                    ordered_items.append(item_id)
                    calls_by_item[item_id] = {
                        "id": call_id,
                        "name": name,
                        "args": [],
                        "index": idx,
                    }
                    if on_event:
                        on_event(
                            StreamEvent(
                                kind=STREAM_TOOL_CALL,
                                tool_index=idx,
                                tool_call_id=call_id,
                                tool_name=name,
                            )
                        )

            elif etype == "response.function_call_arguments.delta":
                item_id = str(ev.get("item_id") or "")
                delta = str(ev.get("delta") or "")
                entry = calls_by_item.get(item_id)
                if entry is not None and delta:
                    entry["args"].append(delta)
                    if on_event:
                        on_event(
                            StreamEvent(
                                kind=STREAM_TOOL_CALL,
                                tool_index=entry["index"],
                                tool_call_id=entry["id"],
                                tool_name=entry["name"],
                                arguments_delta=delta,
                            )
                        )

            elif etype == "response.output_item.done":
                item = ev.get("item")
                if isinstance(item, dict) and item.get("type") == "function_call":
                    item_id = str(item.get("id") or item.get("call_id") or "")
                    entry = calls_by_item.get(item_id)
                    if entry is None:
                        idx = len(ordered_items)
                        ordered_items.append(item_id)
                        created: dict[str, Any] = {
                            "id": str(item.get("call_id") or item_id),
                            "name": str(item.get("name") or ""),
                            "args": [],
                            "index": idx,
                        }
                        calls_by_item[item_id] = created
                        entry = created
                    args_list: list[str] = entry["args"]
                    if item.get("arguments") and not args_list:
                        args_list.append(str(item["arguments"]))

            elif etype in ("response.completed", "response.done"):
                response_obj = ev.get("response") or ev
                usage = response_obj.get("usage") if isinstance(response_obj, dict) else None
                if isinstance(usage, dict):
                    prompt_tok = int(usage.get("input_tokens") or 0)
                    comp_tok = int(usage.get("output_tokens") or 0)
                    details = usage.get("input_tokens_details")
                    cached_tok = (
                        int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
                    )
                    normalized = {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "cached_tokens": cached_tok,
                    }
                    self._update_usage(normalized)
                    if on_event:
                        on_event(StreamEvent(kind=STREAM_USAGE, usage=self.get_last_step_usage()))

            elif etype in ("response.failed", "error"):
                err = ev.get("error") or (ev.get("response") or {}).get("error") or ev
                raise RuntimeError(f"Codex API error: {err}")

        while True:
            self._check_cancelled()
            raw_line = resp.readline()
            if not raw_line:
                _flush_event()
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                _flush_event()
                continue
            if line.startswith("data:"):
                event_data_lines.append(line[5:].lstrip())

        if on_event:
            on_event(StreamEvent(kind=STREAM_DONE))

        tool_calls: list[ToolCall] = []
        for item_id in ordered_items:
            entry = calls_by_item[item_id]
            raw_args = "".join(entry["args"]).strip() or "{}"
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
            tool_calls.append(ToolCall(id=entry["id"], name=entry["name"], arguments=parsed_args))
        return "".join(text_parts), tool_calls

    def generate_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        on_event: StreamCallback | None = None,
    ) -> tuple[str, list[ToolCall]]:
        self.last_usage = {}
        payload = self._build_payload(messages, tools)
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(2):
            self._check_cancelled()
            token, account_id = self._ensure_bearer_token(force_refresh=(attempt > 0))
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "originator": str(self._settings["codex_originator"]),
                "OpenAI-Beta": str(self._settings["codex_openai_beta"]),
                "session_id": self._session_id,
            }
            if account_id:
                headers["ChatGPT-Account-Id"] = account_id
            if self.cache_ttl and self._turn_state and self._turn_state_account == account_id:
                headers["x-codex-turn-state"] = self._turn_state

            req = urllib.request.Request(self.endpoint, data=body, method="POST", headers=headers)
            try:
                with self._open_request(req, timeout=self._effective_timeout()) as resp:
                    if self.cache_ttl:
                        turn_state = resp.headers.get("x-codex-turn-state")
                        if turn_state:
                            self._turn_state = turn_state
                            self._turn_state_account = account_id
                    return self._parse_sse(resp, on_event)
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0 and self._current_record().get("refresh_token"):
                    continue
                raise RuntimeError(f"Codex HTTP {exc.code} ({self.model}): {err_text}") from exc

        raise RuntimeError("Codex request failed after token refresh.")

    def generate(
        self, messages: list[Message], tools: list[dict[str, Any]]
    ) -> tuple[str, list[ToolCall]]:
        return self.generate_stream(messages, tools, on_event=None)


class CodexModelProvider:
    """ModelProvider + ModelCatalogProvider for ChatGPT Codex."""

    name = "codex"

    def __init__(
        self,
        settings: Mapping[str, Any],
        default_global_dir: Path | None = None,
    ) -> None:
        self._settings = dict(settings)
        self._default_global_dir = default_global_dir
        self._cache_lock = threading.Lock()
        self._catalog_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]]]] = {}
        self._context_windows: dict[str, int] = {}

    def supports(self, connection: Connection) -> bool:
        return (connection.provider or "").strip().lower() == "codex"

    def _models_url(self) -> str:
        base_url = str(self._settings["codex_models_url"]).strip()
        client_ver = str(self._settings["codex_client_version"]).strip()
        sep = "&" if "?" in base_url else "?"
        return f"{base_url}{sep}{urllib.parse.urlencode({'client_version': client_ver})}"

    def _fetch_models_payload(
        self, rec: Mapping[str, Any], *, global_dir: Path | None
    ) -> dict[str, Any]:
        url = self._models_url()
        timeout_s = float(self._settings["codex_request_timeout_s"])
        current_rec = dict(rec)
        for attempt in range(2):
            tok, acct, current_rec = _resolve_oauth_bearer(
                current_rec,
                settings=self._settings,
                global_dir=global_dir,
                provider=self.name,
                force_refresh=(attempt > 0),
            )
            headers = {
                "Authorization": f"Bearer {tok}",
                "Accept": "application/json",
                "originator": str(self._settings["codex_originator"]),
            }
            if acct:
                headers["ChatGPT-Account-Id"] = acct
            req = urllib.request.Request(url, method="GET", headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return payload if isinstance(payload, dict) else {}
            except urllib.error.HTTPError as exc:
                err_text = exc.read().decode("utf-8", errors="replace")
                if exc.code == 401 and attempt == 0 and current_rec.get("refresh_token"):
                    continue
                raise RuntimeError(f"Codex models HTTP {exc.code}: {err_text}") from exc
        return {}

    def _parse_models_payload(self, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            return []
        candidates: list[tuple[int, int, dict[str, Any]]] = []
        for idx, item in enumerate(raw_models):
            if not isinstance(item, Mapping):
                continue
            slug = str(item.get("slug") or "").strip()
            if not slug or item.get("supported_in_api") is False:
                continue
            prio = item.get("priority")
            order_key = prio if type(prio) is int else 9999
            candidates.append((order_key, idx, dict(item)))
        candidates.sort(key=lambda pair: (pair[0], pair[1]))

        visible = [
            item
            for _, _, item in candidates
            if str(item.get("visibility") or "").strip().lower() == "list"
        ]
        selected = visible or [item for _, _, item in candidates]

        entries: list[dict[str, Any]] = []
        for item in selected:
            slug = str(item["slug"]).strip()
            display = str(item.get("display_name") or "").strip()
            desc = str(item.get("description") or "").strip()
            if display and desc and display.lower() not in desc.lower():
                full_desc = f"{display} — {desc}"
            else:
                full_desc = desc or display or f"Codex {slug}"
            modalities = item.get("input_modalities") or ()
            entry: dict[str, Any] = {
                "name": f"codex/{slug}",
                "model": slug,
                "provider": "codex",
                "description": full_desc,
                "supports_vision": "image" in modalities if isinstance(modalities, list) else True,
            }
            ctx_win = item.get("context_window") or item.get("max_context_window")
            if type(ctx_win) is int and ctx_win > 0:
                entry["max_context_tokens"] = ctx_win
                self._context_windows[slug.lower()] = ctx_win
            entries.append(entry)
        return entries

    def _record_context_windows(self, entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            slug = str(entry.get("model") or "").strip().lower()
            ctx_win = entry.get("max_context_tokens")
            if slug and type(ctx_win) is int and ctx_win > 0:
                self._context_windows[slug] = ctx_win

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

        account_id = str(rec.get("account_id") or "")
        cache_key = (str(effective_dir), account_id)
        ttl_s = float(self._settings.get("codex_models_cache_ttl_s", 3600.0))
        now = time.monotonic()
        stale: list[dict[str, Any]] = []
        with self._cache_lock:
            cached = self._catalog_cache.get(cache_key)
            if cached is not None:
                expires_at, cached_entries = cached
                if now < expires_at:
                    return [dict(e) for e in cached_entries]
                stale = [dict(e) for e in cached_entries]

        cache_path = _models_cache_path(effective_dir, self._settings)
        disk_fresh, remaining_ttl, disk_entries = _read_disk_catalog_cache(
            cache_path, account_id=account_id, ttl_s=ttl_s
        )
        if disk_fresh and disk_entries:
            self._record_context_windows(disk_entries)
            with self._cache_lock:
                self._catalog_cache[cache_key] = (
                    time.monotonic() + remaining_ttl,
                    [dict(e) for e in disk_entries],
                )
            return disk_entries
        if not stale and disk_entries:
            stale = disk_entries

        try:
            payload = self._fetch_models_payload(rec, global_dir=effective_dir)
            entries = self._parse_models_payload(payload)
        except (OSError, ValueError, RuntimeError, TypeError):
            if stale:
                self._record_context_windows(stale)
            return stale

        self._record_context_windows(entries)
        _write_disk_catalog_cache(cache_path, account_id=account_id, entries=entries)
        with self._cache_lock:
            self._catalog_cache[cache_key] = (
                time.monotonic() + max(0.0, ttl_s),
                [dict(e) for e in entries],
            )
        return entries

    def create_model(
        self,
        connection: Connection,
        *,
        cache_ttl: str | None = None,
        reasoning_effort: str | None = None,
        global_dir: Any = None,
        config: Mapping[str, Any] | None = None,
    ) -> CodexResponsesModel:
        effective_dir = global_dir if global_dir is not None else self._default_global_dir
        ctx_win = self._context_windows.get(connection.model.strip().lower())
        return CodexResponsesModel(
            connection=connection,
            settings=self._settings,
            cache_ttl=cache_ttl,
            reasoning_effort=reasoning_effort,
            global_dir=effective_dir,
            context_window=ctx_win,
        )


def create_plugin(ctx: PluginContext) -> PluginContribution:
    """Entry point invoked by core/plugins/loader.py."""
    settings = _resolve_plugin_settings(ctx)
    return PluginContribution(
        model_providers=[CodexModelProvider(settings, default_global_dir=ctx.global_dir)],
        auth_flows=[CodexAuthFlow(settings)],
    )
