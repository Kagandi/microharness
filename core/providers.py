"""The declarative provider registry and model-spec resolution.

Provider knowledge lives in ``core/providers.json`` (endpoint, default model,
API-key environment variables, reasoning/cache dialects) and is layered with
user-global, project-local, and inline config. This module resolves a model
specification — a bare id, a ``provider/model`` pair, a config alias, or a
mapping — against those layers and instantiates the client.
"""

from __future__ import annotations

import copy
import fnmatch
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.auth import get_signer, resolve_auth
from core.auth_sigv4 import resolve_aws_credentials, resolve_aws_region
from core.auth_store import (
    AUTH_TYPE_API_KEY,
    get_auth_credential,
    get_auth_record,
    get_auth_store_path,
    load_auth_store,
    remove_auth_credential,
    save_auth_credential,
    save_auth_record,
)
from core.config import _coerce_bool, read_jsonc
from core.defaults import load_defaults
from core.protocols import AuthFlowProvider, Model, ModelCatalogProvider, ModelProvider

PROVIDER_ALIASES: dict[str, str] = {
    "google_ai_studio": "google-ai-studio",
    "google ai studio": "google-ai-studio",
    "open-router": "openrouter",
    "lm-studio": "lmstudio",
    "llama-cpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "vercel-ai-gateway": "vercel",
    "vercel_ai_gateway": "vercel",
    "vercel-gateway": "vercel",
    "vercel_gateway": "vercel",
    "ai-gateway": "vercel",
    "aigateway": "vercel",
    "vercel_token_pass": "vercel-token-pass",
    "token-pass": "vercel-token-pass",
    "token_pass": "vercel-token-pass",
    "tokenpass": "vercel-token-pass",
}

# Last-resort API key lookup when neither the spec nor the provider profile names one.
FALLBACK_ENV_KEYS: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "AI_GATEWAY_API_KEY",
    "VERCEL_AI_GATEWAY_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "GROQ_API_KEY",
)

# Used only when no profile and no config supply a model at all.
LAST_RESORT_MODEL = "cohere/north-mini-code:free"


def get_builtin_providers_path() -> Path:
    """Returns the path to the repository's built-in providers.json file."""
    return Path(__file__).parent / "providers.json"


def load_builtin_providers() -> dict[str, dict[str, Any]]:
    """Loads declarative provider definitions from the committed core/providers.json file."""
    data = read_jsonc(get_builtin_providers_path())
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def seed_user_providers(global_dir: Path | None = None) -> Path | None:
    """Seeds ``~/.microharness/providers.json`` from the built-ins when it is missing.

    Returns the written path, or ``None`` when there was nothing to seed.
    """
    if not global_dir:
        return None
    try:
        global_path = Path(global_dir)
        global_path.mkdir(parents=True, exist_ok=True)
        dest = global_path / "providers.json"
        if dest.exists():
            return None
        builtin_path = get_builtin_providers_path()
        if not builtin_path.is_file():
            return None
        dest.write_text(builtin_path.read_text(encoding="utf-8"), encoding="utf-8")
        return dest
    except Exception:
        return None


def deep_merge_dicts(
    base: dict[str, Any] | None, override: dict[str, Any] | None
) -> dict[str, Any]:
    """Deep-merges two mappings without mutating either input."""
    merged: dict[str, Any] = copy.deepcopy(base) if isinstance(base, dict) else {}
    if not isinstance(override, dict):
        return merged
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _extract_provider_options(mapping: dict[str, Any] | None) -> dict[str, Any]:
    """Reads optional ``provider_options`` (or ``providerOptions``) from a config mapping."""
    if not isinstance(mapping, dict):
        return {}
    raw = mapping.get("provider_options")
    if raw is None:
        raw = mapping.get("providerOptions")
    return copy.deepcopy(raw) if isinstance(raw, dict) else {}


def _merge_profiles(
    registry: dict[str, dict[str, Any]], data: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Shallow-merges profile mappings, letting later layers override earlier keys."""
    for key, profile in data.items():
        if isinstance(profile, Mapping):
            registry[key] = {**registry.get(key, {}), **dict(profile)}
    return registry


def load_provider_registry(
    global_dir: Path | None = None,
    project_dir: Path | None = None,
    inline_providers: dict[str, Any] | None = None,
    plugin_providers: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Loads and deep-merges providers across built-in, plugin, user global, project, and inline sources.

    Resolution order (later layers override earlier ones):
    1. Built-in: ``core/providers.json``
    2. Plugins: ``plugin.json`` ``providers`` / ``PluginContribution.provider_profiles``
    3. User Global: ``~/.microharness/providers.json``
    4. Project Local: ``<project_dir>/.microharness/providers.json`` (or ``providers.json``)
    5. Inline Config: ``config.json`` ``providers`` dictionary
    """
    registry = load_builtin_providers()
    builtin_defaults = {name: dict(profile) for name, profile in registry.items()}

    if isinstance(plugin_providers, Mapping):
        normalized_plugin = {
            str(k).strip().lower(): dict(v)
            for k, v in plugin_providers.items()
            if str(k).strip() and isinstance(v, Mapping)
        }
        _merge_profiles(registry, normalized_plugin)

    if global_dir:
        _merge_profiles(registry, read_jsonc(Path(global_dir) / "providers.json"))

    if project_dir:
        project = Path(project_dir)
        project_file = project / ".microharness" / "providers.json"
        if not project_file.is_file():
            project_file = project / "providers.json"
        _merge_profiles(registry, read_jsonc(project_file))

    if isinstance(inline_providers, dict):
        _merge_profiles(registry, inline_providers)

    # Migration backfill: a user copy predating a new built-in key (e.g. the
    # bedrock ``auth`` block) gains the ABSENT keys. User-set keys always win.
    # Values are deep-copied so mutating the returned registry (e.g. a nested
    # ``auth`` dict) can never alias the built-in defaults.
    for name, builtin_profile in builtin_defaults.items():
        merged = registry.get(name)
        if isinstance(merged, dict):
            for key, value in builtin_profile.items():
                merged.setdefault(key, copy.deepcopy(value))

    return registry


def resolve_provider(
    registry: dict[str, dict[str, Any]],
    provider_name: str | None,
) -> tuple[str | None, dict[str, Any]]:
    """Resolves a provider profile from the registry, honouring aliases and casing."""
    if not provider_name:
        return None, {}
    clean_name = str(provider_name).strip().lower()
    canonical = PROVIDER_ALIASES.get(clean_name, clean_name)
    if canonical in registry:
        return canonical, dict(registry[canonical])
    for key, profile in registry.items():
        if key.lower() == canonical:
            return key, dict(profile)
    return canonical, {}


def find_provider_by_endpoint(
    registry: dict[str, dict[str, Any]],
    endpoint: str | None,
) -> tuple[str | None, dict[str, Any]]:
    """Finds the provider profile whose endpoint URL prefixes ``endpoint``.

    A ``{region}`` placeholder in the profile endpoint (Bedrock) matches any
    concrete region host, so a regional URL is attributed back to the profile.
    """
    if not endpoint:
        return None, {}
    clean_ep = endpoint.rstrip("/").lower()
    for name, profile in registry.items():
        profile_ep = (profile.get("endpoint") or "").rstrip("/").lower()
        if not profile_ep:
            continue
        if "{region}" in profile_ep:
            if fnmatch.fnmatch(clean_ep, profile_ep.replace("{region}", "*")):
                return name, dict(profile)
            continue
        if clean_ep == profile_ep or clean_ep.startswith(profile_ep):
            return name, dict(profile)
    return None, {}


def resolve_region(config: dict[str, Any] | None = None) -> str | None:
    """Resolves the AWS region: config ``region``, the AWS environment, then the shared file."""
    return resolve_aws_region(config)


def _aws_profile_name(config: dict[str, Any] | None = None) -> str:
    """Names the AWS profile for shared-file/SSO lookups (config, then environment)."""
    cfg = config or {}
    if cfg.get("aws_profile"):
        return str(cfg["aws_profile"])
    return os.getenv("AWS_PROFILE") or "default"


def _apply_region(endpoint: str | None, config: dict[str, Any] | None = None) -> str | None:
    """Substitutes ``{region}`` in a regional endpoint template.

    Returns ``None`` (offline) when the template cannot be filled, so no caller
    ever receives a literal ``{region}`` URL.
    """
    if not endpoint or "{region}" not in endpoint:
        return endpoint
    region = resolve_region(config)
    if not region:
        return None
    return endpoint.replace("{region}", region)


def _provider_prefix(model: str) -> str | None:
    """Returns the ``provider`` part of a ``provider/model`` string, if present."""
    provider, separator, _ = model.partition("/")
    return provider if separator else None


def _entry_from_string(
    name: str, model: str, registry: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Builds a listing entry for a bare model id, described by its provider profile."""
    provider_name, profile = resolve_provider(registry, _provider_prefix(model))
    return {
        "name": name,
        "model": model,
        "provider": provider_name or "",
        "description": profile.get("description", f"Model {model}"),
    }


def _entry_from_mapping(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Builds a listing entry for a fully-specified mapping (endpoint/keys included)."""
    model = str(spec.get("model") or name).strip()
    return {
        "name": name,
        "model": model,
        "provider": spec.get("provider") or _provider_prefix(model) or "",
        "endpoint": spec.get("endpoint"),
        "api_key": spec.get("api_key"),
        "description": spec.get("description", f"Model {model}"),
    }


def _configured_models(
    config: dict[str, Any], registry: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Normalizes ``config['models']`` given either as a list or as an alias mapping."""
    cfg_models = config.get("models")
    if isinstance(cfg_models, list):
        pairs: list[tuple[str | None, Any]] = [(None, item) for item in cfg_models]
    elif isinstance(cfg_models, dict):
        pairs = [(str(alias), item) for alias, item in cfg_models.items()]
    else:
        return []

    entries: list[dict[str, Any]] = []
    for alias, item in pairs:
        if isinstance(item, str) and item.strip():
            model = item.strip()
            entries.append(_entry_from_string(alias or model, model, registry))
        elif isinstance(item, dict) and (item.get("model") or item.get("endpoint")):
            name = alias or item.get("name") or item.get("alias") or str(item["model"])
            entries.append(_entry_from_mapping(str(name), item))
    return entries


def _discovered_models(
    config: dict[str, Any], registry: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Falls back to the configured default model plus each provider's default model."""
    entries: list[dict[str, Any]] = []
    current = config.get("default_model") or config.get("defaultModel") or config.get("model")
    if current and str(current).strip():
        model = str(current).strip()
        entries.append(
            {
                "name": model,
                "model": model,
                "provider": config.get("provider") or _provider_prefix(model) or "",
                "description": f"Configured default model ({model})",
            }
        )

    for provider, profile in sorted(registry.items()):
        default_model = profile.get("default_model")
        if default_model:
            entries.append(
                {
                    "name": f"{provider}/{default_model}",
                    "model": default_model,
                    "provider": provider,
                    "description": f"{provider.title()} default ({default_model})",
                }
            )
    return entries


def _normalize_catalog_entry(
    item: Any,
    default_provider: str,
    registry: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Normalizes one item returned by :meth:`ModelCatalogProvider.list_models`."""
    if isinstance(item, str):
        clean = item.strip()
        if not clean:
            return None
        if "/" not in clean and default_provider:
            entry = _entry_from_string(f"{default_provider}/{clean}", clean, registry)
            if not entry.get("provider"):
                entry["provider"] = default_provider
            return entry
        entry = _entry_from_string(clean, clean, registry)
        if not entry.get("provider") and default_provider:
            entry["provider"] = default_provider
        return entry

    if not isinstance(item, Mapping):
        return None
    raw_model = item.get("model") or item.get("id") or item.get("slug") or item.get("name")
    if not isinstance(raw_model, str) or not raw_model.strip():
        return None
    model = raw_model.strip()
    raw_provider = item.get("provider") or _provider_prefix(model) or default_provider
    provider = raw_provider.strip() if isinstance(raw_provider, str) else default_provider
    raw_name = item.get("name") or item.get("alias")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else ""
    if not name:
        name = f"{provider}/{model}" if provider and "/" not in model else model
    merged_spec: dict[str, Any] = {**dict(item), "model": model, "provider": provider}
    entry = _entry_from_mapping(name, merged_spec)
    ctx = item.get("max_context_tokens") or item.get("context_tokens") or item.get("context_window")
    if type(ctx) is int and ctx > 0:
        entry["max_context_tokens"] = ctx
    if isinstance(item.get("supports_vision"), bool):
        entry["supports_vision"] = item["supports_vision"]
    return entry


def _collect_catalog_models(
    model_providers: Sequence[Any],
    *,
    config: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    global_dir: Any = None,
) -> list[dict[str, Any]]:
    """Queries registered :class:`ModelCatalogProvider` plugins safely."""
    collected: list[dict[str, Any]] = []
    for provider_impl in model_providers:
        if not isinstance(provider_impl, ModelCatalogProvider):
            continue
        default_provider = str(getattr(provider_impl, "name", "") or "").strip()
        try:
            raw_items = provider_impl.list_models(
                config=config,
                registry=registry,
                global_dir=global_dir,
            )
        except Exception:
            continue
        if not raw_items:
            continue
        for item in raw_items:
            entry = _normalize_catalog_entry(item, default_provider, registry)
            if entry is not None:
                collected.append(entry)
    return collected


def get_available_models_from_config(
    config: dict[str, Any],
    registry: dict[str, dict[str, Any]] | None = None,
    *,
    model_providers: Sequence[Any] | None = None,
    global_dir: Any = None,
) -> list[dict[str, Any]]:
    """Extracts a structured list of available models from config, registry, and plugins.

    Supports:
    1. ``config['models']`` as a list: ``["gpt-4o", "claude-3-5-sonnet", ...]``
    2. ``config['models']`` as a dict: ``{"fast": "gemini-2.5-flash", "smart": {"model": "gpt-4o"}}``
    3. Fallback: ``config['model']`` plus each provider's ``default_model``.
    4. Optional dynamic catalogs from registered :class:`ModelCatalogProvider` instances.
    """
    resolved = load_builtin_providers() if registry is None else registry
    configured = _configured_models(config, resolved)
    from_configured = bool(configured)
    entries = list(configured) if from_configured else _discovered_models(config, resolved)
    if not model_providers:
        return entries

    catalog = _collect_catalog_models(
        model_providers,
        config=config,
        registry=resolved,
        global_dir=global_dir,
    )
    if not catalog:
        return entries

    index_by_name = {
        entry["name"].lower(): idx for idx, entry in enumerate(entries) if entry.get("name")
    }
    for item in catalog:
        key = item["name"].lower()
        existing_idx = index_by_name.get(key)
        if existing_idx is not None:
            if not from_configured:
                entries[existing_idx] = item
            continue
        index_by_name[key] = len(entries)
        entries.append(item)
    return entries


@dataclass(frozen=True)
class ModelRequest:
    """A model specification after alias resolution, before provider defaults are applied."""

    model: str | None = None
    provider: str | None = None
    endpoint: str | None = None
    api_key: str | None = None
    headers: dict[str, Any] = field(default_factory=dict)
    supports_vision: bool | None = None
    provider_options: dict[str, Any] = field(default_factory=dict)


def _follow_config_alias(spec: str | dict[str, Any], config: dict[str, Any]) -> Any:
    """Replaces a spec that names an alias in ``config['models']`` with its definition."""
    cfg_models = config.get("models")
    if isinstance(spec, str) and isinstance(cfg_models, dict) and spec in cfg_models:
        return cfg_models[spec]
    return spec


def _normalize_endpoint(value: Any) -> str:
    """Normalizes an endpoint URL for comparison (trailing slash and case ignored)."""
    if not isinstance(value, str):
        return ""
    return value.rstrip("/").lower()


def _canonical_provider_name(name: str | None) -> str | None:
    """Maps a provider name through aliases and casing to its canonical form."""
    if not name:
        return None
    clean = str(name).strip().lower()
    return PROVIDER_ALIASES.get(clean, clean)


def _is_local_endpoint(value: Any) -> bool:
    """Mirrors Connection.is_local for endpoint strings (loopback hosts)."""
    if not isinstance(value, str):
        return False
    lowered = value.lower()
    return "localhost" in lowered or "127.0.0.1" in lowered or "::1" in lowered


def _merge_alias_into_dict_spec(
    spec: str | dict[str, Any], config: dict[str, Any]
) -> str | dict[str, Any]:
    """Merges a config alias entry underneath a dict spec that names the alias.

    Only dict specs whose ``model`` is a non-empty string matching a key in
    ``config['models']`` are merged: a dict entry is laid underneath with the
    spec's non-None values winning (headers merge entry-under-spec), while a
    string entry becomes the spec's model id. Anything else passes through
    untouched, so :func:`_follow_config_alias` string behavior is unchanged.
    """
    if not isinstance(spec, dict):
        return spec
    model_ref = spec.get("model")
    if not isinstance(model_ref, str) or not model_ref:
        return spec
    cfg_models = config.get("models")
    if not isinstance(cfg_models, dict):
        return spec
    entry = cfg_models.get(model_ref)
    if isinstance(entry, str):
        if not entry.strip():
            return spec
        merged_str = dict(spec)
        merged_str["model"] = entry.strip()
        return merged_str
    if not isinstance(entry, dict):
        return spec
    merged: dict[str, Any] = dict(entry)
    for key, value in spec.items():
        if key == "model" or value is None:
            continue
        if key == "headers" and isinstance(value, dict):
            base = merged.get("headers")
            merged["headers"] = {**(base if isinstance(base, dict) else {}), **value}
        elif key in ("provider_options", "providerOptions") and isinstance(value, dict):
            merged["provider_options"] = deep_merge_dicts(_extract_provider_options(merged), value)
            merged.pop("providerOptions", None)
        else:
            merged[key] = value
    if not isinstance(merged.get("model"), str) or not merged["model"]:
        merged["model"] = model_ref
    return merged


def parse_model_spec(
    spec: str | dict[str, Any],
    config: dict[str, Any],
    registry: dict[str, dict[str, Any]],
) -> ModelRequest:
    """Parses a bare id, a ``provider/model`` pair, a config alias, or a mapping."""
    resolved = _follow_config_alias(spec, config)

    if isinstance(resolved, dict):
        headers = resolved.get("headers")
        raw_vision = resolved.get("supports_vision")
        return ModelRequest(
            model=resolved.get("model"),
            provider=resolved.get("provider"),
            endpoint=resolved.get("endpoint"),
            api_key=resolved.get("api_key"),
            headers=dict(headers) if isinstance(headers, dict) else {},
            supports_vision=_coerce_bool(raw_vision) if raw_vision is not None else None,
            provider_options=_extract_provider_options(resolved),
        )

    raw = str(resolved).strip()
    provider = _provider_prefix(raw)
    if provider:
        canonical = _canonical_provider_name(provider)
        registry_keys = {k.lower() for k in registry}
        if canonical and canonical in registry_keys:
            return ModelRequest(model=raw[len(provider) + 1 :], provider=canonical)
    return ModelRequest(model=raw)


def _resolve_profile_api_key(profile: dict[str, Any]) -> str | None:
    """Resolves a provider profile's ``api_key`` (literal or ``env:VAR``)."""
    raw = profile.get("api_key")
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("env:"):
        var_name = stripped[len("env:") :].strip()
        if not var_name:
            return None
        value = (os.getenv(var_name) or "").strip()
        return value or None
    return stripped


def _profile_source_label(profile: dict[str, Any]) -> str | None:
    """Returns a non-secret source label when the profile configures a credential."""
    raw = profile.get("api_key")
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.startswith("env:"):
        return "providers.json (env)" if _resolve_profile_api_key(profile) else None
    return "providers.json"


def resolve_api_key(
    request: ModelRequest,
    profile: dict[str, Any],
    config: dict[str, Any],
    provider: str | None = None,
    global_dir: Path | str | None = None,
) -> str | None:
    """Finds an API key across explicit request, env, auth.json, profile, fallback env, and config.

    Precedence:
    1. Explicit request (``--api-key``, ``MODEL_API_KEY``, or per-model mapping ``api_key``)
    2. Provider environment variables (``profile["env_keys"]``)
    3. Global credential store (``<global_dir>/auth.json[canonical_provider]``)
    4. Provider profile ``api_key`` in ``providers.json`` (literal or ``env:VAR``)
    5. Well-known fallback environment variables (``FALLBACK_ENV_KEYS``, when profile names no ``env_keys``)
    6. Top-level ``config.get("api_key")``
    """
    if request.api_key:
        return request.api_key

    profile_env_keys = profile.get("env_keys") or []
    for env_key in profile_env_keys:
        if value := os.getenv(env_key):
            return value

    canonical = _canonical_provider_name(provider or profile.get("name"))
    if global_dir and canonical:
        if stored := get_auth_credential(global_dir, canonical, aliases=PROVIDER_ALIASES):
            return stored

    profile_key = _resolve_profile_api_key(profile)
    if profile_key:
        return profile_key

    if not profile_env_keys:
        for env_key in FALLBACK_ENV_KEYS:
            if value := os.getenv(env_key):
                return value

    return config.get("api_key")


def inspect_provider_auth_statuses(
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
    global_dir: Path | str | None = None,
    *,
    auth_flows: Mapping[str, Any] | Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Returns per-provider credential status and source without exposing full secrets."""
    cfg = dict(config or {})
    store = load_auth_store(global_dir, aliases=PROVIDER_ALIASES) if global_dir else {}
    config_key = cfg.get("api_key")
    has_config_key = isinstance(config_key, str) and bool(config_key.strip())

    flow_providers: set[str] = set()
    if isinstance(auth_flows, Mapping):
        for k in auth_flows:
            canon = _canonical_provider_name(str(k))
            if canon:
                flow_providers.add(canon)
    elif isinstance(auth_flows, Sequence) and not isinstance(auth_flows, (str, bytes)):
        for flow in auth_flows:
            canon = _canonical_provider_name(getattr(flow, "provider", None))
            if canon:
                flow_providers.add(canon)

    canonical_profiles: dict[str, dict[str, Any]] = {}
    for name, profile in registry.items():
        canon = _canonical_provider_name(name) or name
        canonical_profiles[canon] = dict(profile)
    for canon in sorted(flow_providers):
        canonical_profiles.setdefault(canon, {})
    for name in store:
        canonical_profiles.setdefault(name, {})

    statuses: list[dict[str, Any]] = []
    for provider in sorted(canonical_profiles):
        profile = canonical_profiles[provider]
        env_var_name: str | None = None
        for candidate in profile.get("env_keys") or []:
            if (os.getenv(candidate) or "").strip():
                env_var_name = candidate
                break

        has_stored_key = (
            bool(get_auth_credential(global_dir, provider, aliases=PROVIDER_ALIASES))
            if global_dir
            else False
        )
        raw_record = store.get(provider)
        record_type = (
            str(raw_record.get("type") or AUTH_TYPE_API_KEY).strip()
            if isinstance(raw_record, dict) and raw_record
            else None
        )
        has_non_key_record = bool(
            isinstance(raw_record, dict)
            and raw_record
            and record_type
            and record_type != AUTH_TYPE_API_KEY
        )
        has_auth_json = has_stored_key or has_non_key_record
        auth_json_label = (
            f"auth.json ({record_type})" if has_non_key_record and record_type else "auth.json"
        )
        profile_source = _profile_source_label(profile)

        try:
            auth_scheme, _ = resolve_auth(profile)
        except Exception:
            auth_scheme = "bearer"
        is_local = _is_local_endpoint(profile.get("endpoint"))

        other_sources: list[str] = []
        if env_var_name:
            effective_source = f"env ({env_var_name})"
            effective_masked = "****"
            configured = True
            if has_auth_json:
                other_sources.append(auth_json_label)
            if profile_source:
                other_sources.append(profile_source)
            if has_config_key:
                other_sources.append("config")
        elif has_stored_key:
            effective_source = "auth.json"
            effective_masked = "****"
            configured = True
            if profile_source:
                other_sources.append(profile_source)
            if has_config_key:
                other_sources.append("config")
        elif has_non_key_record:
            effective_source = auth_json_label
            effective_masked = "****"
            configured = True
            if profile_source:
                other_sources.append(profile_source)
            if has_config_key:
                other_sources.append("config")
        elif profile_source:
            effective_source = profile_source
            effective_masked = "****"
            configured = True
            if has_config_key:
                other_sources.append("config")
        elif auth_scheme == "sigv4":
            aws_ok = resolve_aws_credentials(_aws_profile_name(cfg)) is not None
            effective_source = "sigv4 (aws)" if aws_ok else "sigv4 (not configured)"
            effective_masked = ""
            configured = aws_ok
        elif auth_scheme == "none" or is_local:
            effective_source = "local (no key needed)" if is_local else "none"
            effective_masked = ""
            configured = True
        elif has_config_key:
            effective_source = "config"
            effective_masked = "****"
            configured = True
        else:
            effective_source = "not configured"
            effective_masked = ""
            configured = False

        statuses.append(
            {
                "provider": provider,
                "configured": configured,
                "effective_source": effective_source,
                "effective_masked": effective_masked,
                "has_auth_json": has_auth_json,
                "auth_json_masked": "****" if has_auth_json else "",
                "auth_record_type": record_type if has_auth_json else None,
                "has_login_flow": provider in flow_providers,
                "env_key": env_var_name,
                "has_profile_key": bool(profile_source),
                "has_config_key": has_config_key,
                "is_local": is_local,
                "auth_scheme": auth_scheme,
                "other_sources": other_sources,
            }
        )
    return statuses


def format_provider_auth_line(entry: dict[str, Any], *, index: int | None = None) -> str:
    """Formats one provider status entry without exposing full secrets."""
    source = entry.get("effective_source") or "not configured"
    masked = entry.get("effective_masked") or ""
    preview = f" ({masked})" if masked else ""
    others = entry.get("other_sources") or []
    extra = f" [also in {', '.join(others)}]" if others else ""
    if index is None:
        return f"  {entry['provider']:<18} {source}{preview}{extra}"
    return f"  {index}. {entry['provider']:<18} - {source}{preview}{extra}"


def resolve_auth_provider(
    spec: str,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
    global_dir: Path | str | None = None,
    *,
    statuses: list[dict[str, Any]] | None = None,
    auth_flows: Mapping[str, Any] | Sequence[Any] | None = None,
) -> tuple[bool, str, str]:
    """Resolves a provider name, alias, or 1-based index into a canonical provider."""
    clean = str(spec or "").strip()
    if not clean:
        return False, "", "Provider name cannot be empty."
    resolved_statuses = (
        inspect_provider_auth_statuses(registry, config, global_dir, auth_flows=auth_flows)
        if statuses is None
        else statuses
    )
    if clean.isdigit():
        idx = int(clean) - 1
        if 0 <= idx < len(resolved_statuses):
            return True, resolved_statuses[idx]["provider"], ""
        return (
            False,
            "",
            f"Invalid provider selection '{clean}' (1-{len(resolved_statuses)}).",
        )
    canonical, profile = resolve_provider(registry, clean)
    has_flow = canonical in {s["provider"] for s in resolved_statuses if s.get("has_login_flow")}
    if not canonical or (not profile and not has_flow):
        known = ", ".join(s["provider"] for s in resolved_statuses) or "none"
        return False, "", f"Unknown provider '{clean}'. Available providers: {known}"
    return True, canonical, ""


def login_provider_credential(
    provider: str,
    api_key: str,
    *,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
    global_dir: Path | str | None = None,
) -> tuple[bool, str, str]:
    """Validates and saves a provider API key to ``<global_dir>/auth.json``.

    Returns ``(ok, canonical_provider, message)``.
    """
    ok, canonical, error = resolve_auth_provider(provider, registry, config, global_dir)
    if not ok:
        return False, "", error
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return False, canonical, "API key cannot be empty."
    try:
        dest = save_auth_credential(global_dir, canonical, clean_key, aliases=PROVIDER_ALIASES)
    except Exception as exc:
        return False, canonical, f"Failed to save credentials for '{canonical}': {exc}"

    profile = registry.get(canonical, {})
    note = ""
    for env_key in profile.get("env_keys") or []:
        if os.getenv(env_key):
            note = f" (Note: {env_key} in environment overrides auth.json)"
            break
    return (
        True,
        canonical,
        f"Saved credentials for '{canonical}' to {dest}{note}",
    )


def resolve_auth_flow(
    provider: str,
    auth_flows: Sequence[AuthFlowProvider] | None,
) -> AuthFlowProvider | None:
    """Returns the first registered :class:`AuthFlowProvider` matching ``provider``."""
    canonical = _canonical_provider_name(provider)
    if not canonical or not auth_flows:
        return None
    for flow in auth_flows:
        if isinstance(flow, AuthFlowProvider):
            flow_provider = _canonical_provider_name(getattr(flow, "provider", None))
            if flow_provider == canonical:
                return flow
    return None


def login_provider_with_flow(
    provider: str,
    flow: AuthFlowProvider,
    *,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
    global_dir: Path | str | None = None,
    prompt_fn: Any = None,
    secret_fn: Any = None,
) -> tuple[bool, str, str]:
    """Executes a plugin :class:`AuthFlowProvider` and saves its credential record to ``auth.json``."""
    ok, canonical, error = resolve_auth_provider(
        provider, registry, config, global_dir, auth_flows=[flow]
    )
    if not ok:
        return False, "", error

    _, profile = resolve_provider(registry, canonical)
    try:
        raw_result = flow.login(
            global_dir=global_dir,
            config=config,
            profile=profile,
            prompt_fn=prompt_fn,
            secret_fn=secret_fn,
        )
    except (EOFError, KeyboardInterrupt):
        return False, canonical, "Login cancelled."
    except Exception as exc:
        return False, canonical, f"Login failed for '{canonical}': {exc}"

    if not isinstance(raw_result, Mapping):
        return False, canonical, f"Login flow for '{canonical}' returned invalid result."

    record = dict(raw_result)
    custom_message = record.pop("message", None)
    if record.get("saved") is False:
        msg = str(custom_message or f"Login aborted for '{canonical}'.")
        return False, canonical, msg

    record.pop("saved", None)
    if "type" not in record:
        msg = str(custom_message or f"Login flow for '{canonical}' did not return credentials.")
        return False, canonical, msg

    try:
        dest = save_auth_record(global_dir, canonical, record, aliases=PROVIDER_ALIASES)
    except Exception as exc:
        return False, canonical, f"Failed to save credentials for '{canonical}': {exc}"

    msg = (
        str(custom_message).strip()
        if isinstance(custom_message, str) and custom_message.strip()
        else f"Saved {record['type']} credentials for '{canonical}' to {dest}"
    )
    return True, canonical, msg


def logout_provider_credential(
    provider: str,
    *,
    registry: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
    global_dir: Path | str | None = None,
) -> tuple[bool, bool, str, str]:
    """Removes stored credentials for ``provider`` from ``<global_dir>/auth.json``.

    Returns ``(ok, removed, canonical_provider, message)`` where ``ok=False``
    indicates invalid input or a storage failure, and ``removed`` indicates
    whether an entry existed.
    """
    clean = str(provider or "").strip()
    if not clean:
        return False, False, "", "Provider name cannot be empty."
    if clean.isdigit():
        stored = [
            s
            for s in inspect_provider_auth_statuses(registry, config, global_dir)
            if s.get("has_auth_json")
        ]
        idx = int(clean) - 1
        if not (0 <= idx < len(stored)):
            msg = (
                f"Invalid stored provider index {clean} (1-{len(stored)})."
                if stored
                else "No stored credentials found in auth.json."
            )
            return False, False, "", msg
        canonical = stored[idx]["provider"]
    else:
        canonical, _ = resolve_provider(registry, clean)
        if not canonical:
            return False, False, "", "Provider name cannot be empty."

    try:
        removed = remove_auth_credential(global_dir, canonical, aliases=PROVIDER_ALIASES)
    except Exception as exc:
        return False, False, canonical, f"Failed to remove credentials for '{canonical}': {exc}"

    if not removed:
        return True, False, canonical, f"No stored credentials found for '{canonical}'."
    auth_path = get_auth_store_path(global_dir) or "auth.json"
    return (
        True,
        True,
        canonical,
        f"Removed stored credentials for '{canonical}' from {auth_path}.",
    )


@dataclass(frozen=True)
class Connection:
    """Everything needed to construct a client, after the registry has been applied."""

    model: str
    endpoint: str | None = None
    provider: str | None = None
    api_key: str | None = None
    headers: dict[str, Any] = field(default_factory=dict)
    reasoning_format: str = "standard"
    cache_strategy: str = "implicit"
    cache_max_breakpoints: int | None = None
    cache_rolling_breakpoints: int | None = None
    session_affinity_header: str | None = None
    provider_options: dict[str, Any] = field(default_factory=dict)
    provider_options_key: str = "providerOptions"
    supports_streaming: bool = True
    supports_stream_usage: bool = True
    supports_vision: bool = False
    auth_scheme: str = "bearer"
    auth_options: dict = field(default_factory=dict)
    auth_error: str | None = None
    auth_record: dict[str, Any] | None = field(default=None, repr=False)

    @property
    def is_offline(self) -> bool:
        """True when no endpoint could be resolved, so no HTTP client is possible."""
        return not self.endpoint

    @property
    def is_local(self) -> bool:
        """True when the endpoint targets a local development server without API auth."""
        if not self.endpoint:
            return False
        ep = self.endpoint.lower()
        return "localhost" in ep or "127.0.0.1" in ep or "::1" in ep

    @property
    def missing_credentials(self) -> bool:
        """True when the connection's auth scheme has no usable credentials."""
        if self.is_offline or self.is_local:
            return False
        if self.auth_scheme == "none":
            return False
        if self.auth_scheme == "sigv4":
            try:
                profile = None
                if isinstance(self.auth_options, dict):
                    profile = self.auth_options.get("aws_profile") or self.auth_options.get(
                        "profile"
                    )
                return resolve_aws_credentials(profile) is None
            except Exception:
                return True
        if self.auth_scheme == "header":
            source = None
            if isinstance(self.auth_options, dict):
                source = self.auth_options.get("value_source")
            if isinstance(source, str) and source.startswith("env:"):
                return not bool(os.getenv(source[len("env:") :]))
            return False
        if self.auth_scheme == "oauth":
            return not isinstance(self.auth_record, dict) or not bool(self.auth_record)
        if self.auth_scheme != "bearer":
            return not (
                bool(self.api_key)
                or (isinstance(self.auth_record, dict) and bool(self.auth_record))
            )
        return not bool(self.api_key)


def _cfg_default_model(cfg: dict[str, Any]) -> str | None:
    """Returns the top-level configured fallback model name, if any."""
    for key in ("default_model", "defaultModel", "model"):
        raw = cfg.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _alias_entry_matches_provider(
    alias_name: str,
    target_provider: str,
    cfg: dict[str, Any],
    registry: dict[str, dict[str, Any]],
) -> bool:
    """Returns False when ``alias_name`` in ``cfg['models']`` is pinned to a different provider."""
    cfg_models = cfg.get("models")
    if not isinstance(cfg_models, dict) or alias_name not in cfg_models:
        return True
    entry = cfg_models[alias_name]
    if isinstance(entry, dict):
        entry_provider = entry.get("provider")
        if isinstance(entry_provider, str) and entry_provider.strip():
            return _canonical_provider_name(entry_provider) == target_provider
        entry_ep = entry.get("endpoint")
        if isinstance(entry_ep, str) and entry_ep.strip():
            detected, _ = find_provider_by_endpoint(registry, entry_ep)
            if detected:
                return _canonical_provider_name(detected) == target_provider
            _, target_profile = resolve_provider(registry, target_provider)
            target_ep = target_profile.get("endpoint")
            if target_ep:
                return _normalize_endpoint(entry_ep) == _normalize_endpoint(target_ep)
        return True
    if (
        isinstance(entry, str)
        and entry.strip()
        and not _canonical_provider_name(cfg.get("provider"))
    ):
        parsed = parse_model_spec(entry.strip(), {}, registry)
        if parsed.provider:
            return _canonical_provider_name(parsed.provider) == target_provider
    return True


def _is_cfg_model_compatible(
    cfg_model: str,
    cfg: dict[str, Any],
    registry: dict[str, dict[str, Any]],
    *,
    request_provider: str | None = None,
    request_endpoint: str | None = None,
) -> bool:
    """Returns True when ``cfg['model']`` / ``cfg['default_model']`` applies to the request."""
    canon_req = _canonical_provider_name(request_provider)
    canon_cfg = _canonical_provider_name(cfg.get("provider"))

    endpoint_provider: str | None = None
    if not canon_req and not canon_cfg and request_endpoint:
        detected, _ = find_provider_by_endpoint(registry, request_endpoint)
        endpoint_provider = _canonical_provider_name(detected)

    target_override = canon_req or endpoint_provider
    if not target_override:
        return True

    if canon_cfg and canon_cfg != target_override:
        return False

    return _alias_entry_matches_provider(cfg_model, target_override, cfg, registry)


def _apply_cfg_model_fallback(
    spec: str | dict[str, Any],
    request: ModelRequest,
    cfg: dict[str, Any],
    registry: dict[str, dict[str, Any]],
) -> tuple[str | dict[str, Any], ModelRequest]:
    """Applies provider-scoped ``cfg['default_model']`` / ``cfg['model']`` when ``request.model`` is unset."""
    if isinstance(request.model, str) and request.model.strip():
        return spec, request
    cfg_model = _cfg_default_model(cfg)
    if not cfg_model or not _is_cfg_model_compatible(
        cfg_model,
        cfg,
        registry,
        request_provider=request.provider,
        request_endpoint=request.endpoint,
    ):
        return spec, request
    fallback_spec = dict(spec) if isinstance(spec, dict) else {}
    fallback_spec["model"] = cfg_model
    merged = _merge_alias_into_dict_spec(fallback_spec, cfg)
    return merged, parse_model_spec(merged, cfg, registry)


def resolve_connection(
    spec: str | dict[str, Any],
    config: dict[str, Any] | None = None,
    registry: dict[str, dict[str, Any]] | None = None,
    global_dir: Path | str | None = None,
) -> Connection:
    """Resolves a model specification into concrete connection settings.

    ``endpoint`` may be ``None``, which means the caller has no way to reach a
    provider and should fall back to an offline model. Callers that want to show
    what was selected (the CLI, for instance) can inspect the result before
    handing it to :func:`build_model_from_spec`.
    """
    cfg = dict(config or {})
    resolved_registry = load_builtin_providers() if registry is None else registry
    merged_spec = _merge_alias_into_dict_spec(spec, cfg)
    request = parse_model_spec(merged_spec, cfg, resolved_registry)
    merged_spec, request = _apply_cfg_model_fallback(merged_spec, request, cfg, resolved_registry)

    provider_name, profile = resolve_provider(
        resolved_registry, request.provider or cfg.get("provider")
    )

    # Endpoint precedence: an explicit request endpoint (flag/env, alias entry,
    # or direct) always wins. Otherwise the profile endpoint and the global
    # config endpoint compete: when both are present but different, the config
    # endpoint is attributed to a provider — it wins when unattributable or
    # when it belongs to the selected provider, else the profile wins.
    profile_endpoint = profile.get("endpoint")
    cfg_endpoint = cfg.get("endpoint") or os.getenv("MODEL_ENDPOINT")
    if request.endpoint:
        endpoint = request.endpoint
    else:
        norm_profile = _normalize_endpoint(profile_endpoint)
        norm_cfg = _normalize_endpoint(cfg_endpoint)
        if norm_profile and norm_cfg and norm_profile != norm_cfg:
            profile_local = _is_local_endpoint(profile_endpoint)
            cfg_local = _is_local_endpoint(cfg_endpoint)
            if profile_local != cfg_local:
                # Local and cloud endpoints are never cross-routed by global defaults.
                endpoint = profile_endpoint
            else:
                attributed, _ = find_provider_by_endpoint(resolved_registry, cfg_endpoint)
                if attributed is None or _canonical_provider_name(
                    attributed
                ) == _canonical_provider_name(provider_name):
                    endpoint = cfg_endpoint
                else:
                    endpoint = profile_endpoint
        elif norm_profile:
            endpoint = profile_endpoint
        else:
            endpoint = cfg_endpoint or None

    if not profile and endpoint:
        detected_name, detected_profile = find_provider_by_endpoint(resolved_registry, endpoint)
        if detected_profile:
            provider_name, profile = detected_name, detected_profile

    headers = {**(profile.get("headers") or {}), **(cfg.get("headers") or {})}
    headers.update(request.headers)

    # Auth precedence: spec-dict auth > config auth > profile auth. The merged
    # spec carries alias-entry auth for dict specs; a string spec naming an
    # alias is followed to its definition (a raw dict spec is unchanged).
    resolved_spec = _follow_config_alias(merged_spec, cfg)
    spec_auth = resolved_spec.get("auth") if isinstance(resolved_spec, dict) else None
    if spec_auth is not None:
        auth_scheme, auth_options = resolve_auth({"auth": spec_auth})
    elif cfg.get("auth") is not None:
        auth_scheme, auth_options = resolve_auth({"auth": cfg.get("auth")})
    else:
        auth_scheme, auth_options = resolve_auth(profile)

    auth_error: str | None = None
    if auth_scheme == "sigv4":
        aws_profile = _aws_profile_name(cfg)
        auth_options = {**auth_options, "aws_profile": aws_profile}
        aws_region = resolve_aws_region(cfg)
        print(
            f"SigV4 auth: AWS profile '{aws_profile}', region '{aws_region or 'unset'}'",
            file=sys.stderr,
        )
        if resolve_aws_credentials(aws_profile) is None:
            auth_error = (
                f"missing AWS credentials for SigV4 auth (provider "
                f"'{provider_name or profile.get('name') or 'unknown'}'): no environment, "
                f"shared-file, or SSO credentials found for profile '{aws_profile}'. "
                f"Run `aws sso login` (or set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY)."
            )

    defaults = load_defaults()
    raw_streaming = profile.get("supports_streaming")
    supports_streaming = _coerce_bool(
        defaults["stream"] if raw_streaming is None else raw_streaming
    )
    raw_stream_usage = profile.get("supports_stream_usage")
    supports_stream_usage = _coerce_bool(
        defaults["stream_include_usage"] if raw_stream_usage is None else raw_stream_usage
    )
    raw_vision = (
        request.supports_vision
        if request.supports_vision is not None
        else (
            cfg.get("supports_vision")
            if cfg.get("supports_vision") is not None
            else profile.get("supports_vision")
        )
    )
    supports_vision = _coerce_bool(
        defaults["supports_vision"] if raw_vision is None else raw_vision
    )

    raw_affinity = (
        cfg.get("session_affinity_header")
        if cfg.get("session_affinity_header") is not None
        else profile.get("session_affinity_header")
    )
    session_affinity_header = (
        str(raw_affinity).strip() or None if isinstance(raw_affinity, str) else None
    )
    provider_options = deep_merge_dicts(
        deep_merge_dicts(
            _extract_provider_options(profile),
            _extract_provider_options(cfg),
        ),
        request.provider_options,
    )
    raw_po_key = (
        cfg.get("provider_options_key")
        if cfg.get("provider_options_key") is not None
        else profile.get("provider_options_key")
    )
    provider_options_key = (
        str(raw_po_key).strip() or "providerOptions"
        if isinstance(raw_po_key, str)
        else "providerOptions"
    )
    raw_max_bp = (
        cfg.get("cache_max_breakpoints")
        if cfg.get("cache_max_breakpoints") is not None
        else profile.get("cache_max_breakpoints")
    )
    cache_max_breakpoints = _strict_non_negative_int(raw_max_bp)
    if raw_max_bp is not None and cache_max_breakpoints is None:
        raise ValueError(
            f"Unsupported cache_max_breakpoints: {raw_max_bp!r}. Must be an integer >= 0."
        )
    raw_rolling_bp = (
        cfg.get("cache_rolling_breakpoints")
        if cfg.get("cache_rolling_breakpoints") is not None
        else profile.get("cache_rolling_breakpoints")
    )
    cache_rolling_breakpoints = _strict_non_negative_int(raw_rolling_bp)
    if raw_rolling_bp is not None and cache_rolling_breakpoints is None:
        raise ValueError(
            f"Unsupported cache_rolling_breakpoints: {raw_rolling_bp!r}. Must be an integer >= 0."
        )

    resolved_provider = provider_name or profile.get("name")
    auth_record = (
        get_auth_record(global_dir, resolved_provider, aliases=PROVIDER_ALIASES)
        if (global_dir and resolved_provider)
        else None
    )
    return Connection(
        model=(
            request.model
            or os.getenv("MODEL_NAME")
            or profile.get("default_model", LAST_RESORT_MODEL)
        ),
        endpoint=_apply_region(endpoint, cfg),
        provider=resolved_provider,
        api_key=resolve_api_key(
            request,
            profile,
            cfg,
            provider=resolved_provider,
            global_dir=global_dir,
        ),
        headers=headers,
        reasoning_format=profile.get("reasoning_format", "standard"),
        cache_strategy=profile.get("cache_strategy", "implicit"),
        cache_max_breakpoints=cache_max_breakpoints,
        cache_rolling_breakpoints=cache_rolling_breakpoints,
        session_affinity_header=session_affinity_header,
        provider_options=provider_options,
        provider_options_key=provider_options_key,
        supports_streaming=supports_streaming,
        supports_stream_usage=supports_stream_usage,
        supports_vision=supports_vision,
        auth_scheme=auth_scheme,
        auth_options=auth_options,
        auth_error=auth_error,
        auth_record=auth_record,
    )


def build_model_from_spec(
    spec: str | dict[str, Any],
    config: dict[str, Any] | None = None,
    registry: dict[str, dict[str, Any]] | None = None,
    cache_ttl: str | None = None,
    reasoning_effort: str | None = None,
    global_dir: Path | str | None = None,
    *,
    model_providers: Sequence[ModelProvider] | None = None,
) -> Model:
    """Instantiates a :class:`~core.protocols.Model` from a name, alias, or mapping specification."""
    # Imported here because core.model re-exports this module's helpers; a module-level
    # import would close the cycle.
    from core.model import HttpChatModel, MockModel

    if not spec:
        raise ValueError("Model specification cannot be empty.")
    if not isinstance(spec, (str, dict)):
        raise ValueError(f"Expected model spec as str or dict, got {type(spec).__name__}")

    connection = resolve_connection(spec, config, registry, global_dir=global_dir)
    for model_provider in model_providers or ():
        if isinstance(model_provider, ModelProvider) and model_provider.supports(connection):
            return model_provider.create_model(
                connection,
                cache_ttl=cache_ttl,
                reasoning_effort=reasoning_effort,
                global_dir=global_dir,
                config=config,
            )

    if connection.is_offline:
        message = "Mock response (offline mode)"
        profile = resolve_provider(registry or load_builtin_providers(), connection.provider)[1]
        if "{region}" in str(profile.get("endpoint") or ""):
            message += ": a Bedrock endpoint needs a region (set AWS_REGION or 'region' in config)"
        return MockModel([(message, [])])
    effective_scheme = connection.auth_scheme
    auth_error = connection.auth_error
    # Bearer override only when the profile's own token env var is set (e.g.
    # BEDROCK_API_KEY) or stored in auth.json. A resolved api_key alone is not
    # proof: global configs commonly carry api_key "none" for keyless local
    # endpoints, which must never flip SigV4 to bearer.
    _, override_profile = resolve_provider(
        registry or load_builtin_providers(), connection.provider
    )
    bearer_env_set = any(os.getenv(key) for key in (override_profile.get("env_keys") or []))
    bearer_stored = bool(
        global_dir
        and connection.provider
        and get_auth_credential(global_dir, connection.provider, aliases=PROVIDER_ALIASES)
    )
    if (
        connection.auth_scheme == "sigv4"
        and connection.api_key
        and (bearer_env_set or bearer_stored)
    ):
        print(
            "SigV4 auth: profile token present, using bearer auth override",
            file=sys.stderr,
        )
        effective_scheme = "bearer"
        auth_error = None
    try:
        get_signer(effective_scheme)
    except KeyError:
        raise ValueError(f"unknown auth scheme: {effective_scheme!r}") from None
    if auth_error:
        return MockModel([(auth_error, [])])

    if effective_scheme == "sigv4":
        aws_profile = connection.auth_options.get("aws_profile") or _aws_profile_name(config or {})
        auth_secrets: dict[str, Any] = resolve_aws_credentials(aws_profile) or {}
        auth_secrets["region"] = resolve_aws_region(config or {})
    elif connection.api_key:
        auth_secrets = {"api_key": connection.api_key}
    else:
        auth_secrets = {}

    assert connection.endpoint is not None
    return HttpChatModel(
        base_url=connection.endpoint,
        model=connection.model,
        api_key=connection.api_key,
        headers=connection.headers,
        cache_ttl=cache_ttl,
        reasoning_effort=reasoning_effort,
        reasoning_format=connection.reasoning_format,
        cache_strategy=connection.cache_strategy,
        cache_max_breakpoints=connection.cache_max_breakpoints,
        cache_rolling_breakpoints=connection.cache_rolling_breakpoints,
        session_affinity_header=connection.session_affinity_header,
        provider_options=connection.provider_options,
        provider_options_key=connection.provider_options_key,
        supports_streaming=connection.supports_streaming,
        supports_stream_usage=connection.supports_stream_usage,
        supports_vision=connection.supports_vision,
        provider=connection.provider,
        auth_scheme=effective_scheme,
        auth_options=connection.auth_options,
        auth_secrets=auth_secrets,
    )


def resolve_model_spec(
    spec: str,
    available: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str, str]:
    """Resolves a user-supplied model name to a canonical spec.

    Accepts a configured alias, the underlying model id of one, or a provider
    name (``openai`` or ``openai/gpt-4o``) present in the provider registry.

    Returns:
        ``(ok, canonical_spec, error)``
    """
    clean = spec.strip()
    if not clean:
        return False, "", "Model specification cannot be empty."

    registry = registry or {}
    by_alias: dict[str, str] = {}
    by_model_id: dict[str, str] = {}
    for entry in available:
        alias = entry.get("name", "")
        if alias:
            by_alias.setdefault(alias.lower(), alias)
        model_id = entry.get("model", "")
        if model_id and alias:
            by_model_id.setdefault(model_id.lower(), alias)
    lowered = clean.lower()

    if lowered in by_alias:
        return True, by_alias[lowered], ""
    if lowered in by_model_id:
        return True, by_model_id[lowered], ""
    registry_keys = {k.lower() for k in registry}
    if "/" in clean:
        prefix = _canonical_provider_name(clean.split("/", 1)[0])
        if prefix and prefix in registry_keys:
            return True, clean, ""
    canonical_lowered = _canonical_provider_name(lowered)
    if lowered in registry_keys or (canonical_lowered and canonical_lowered in registry_keys):
        return True, clean, ""

    valid = ", ".join(m["name"] for m in available) or "none configured"
    return False, "", f"Unknown model '{spec}'. Available models: {valid}"


def _strict_context_tokens(value: Any) -> int | None:
    """Returns ``value`` only when it is a genuine positive int (never coerced)."""
    if type(value) is int and value > 0:
        return value
    return None


def _strict_non_negative_int(value: Any) -> int | None:
    """Returns ``value`` only when it is a genuine non-negative int (never bool/float/str)."""
    if type(value) is int and value >= 0:
        return value
    return None


def resolve_model_context_tokens(
    spec: str | dict[str, Any] | None,
    cfg: dict[str, Any] | None = None,
    registry: dict[str, dict[str, Any]] | None = None,
) -> int | None:
    """Resolves the per-model context cap without ever naming a provider.

    Precedence: direct-dict ``max_context_tokens`` > config-alias dict entry
    ``max_context_tokens`` > provider-profile ``context_tokens`` > the global
    triple (``max_context_tokens`` / ``max_tokens`` / ``context_tokens``).
    Each level is strict (``type(x) is int and x > 0``); anything else skips
    the level. Returns ``None`` when nothing is declared.
    """
    config = cfg if isinstance(cfg, dict) else {}
    resolved_registry = load_builtin_providers() if registry is None else registry

    effective_spec: str | dict[str, Any] | None = spec
    if isinstance(spec, dict):
        hit = _strict_context_tokens(spec.get("max_context_tokens"))
        if hit is not None:
            return hit
        merged_spec = _merge_alias_into_dict_spec(spec, config)
        try:
            parsed_req = parse_model_spec(merged_spec, config, resolved_registry)
        except Exception:
            parsed_req = None
        if parsed_req is not None:
            effective_spec, _ = _apply_cfg_model_fallback(
                merged_spec, parsed_req, config, resolved_registry
            )
        if isinstance(effective_spec, dict):
            hit = _strict_context_tokens(effective_spec.get("max_context_tokens"))
            if hit is not None:
                return hit

    if isinstance(effective_spec, str):
        models = config.get("models")
        if isinstance(models, dict):
            entry = models.get(effective_spec)
            if isinstance(entry, dict):
                hit = _strict_context_tokens(entry.get("max_context_tokens"))
                if hit is not None:
                    return hit

    if isinstance(effective_spec, (str, dict)):
        try:
            request = parse_model_spec(effective_spec, config, resolved_registry)
        except Exception:
            request = None
        if request is not None:
            provider_name = request.provider or config.get("provider")
            if provider_name is None and isinstance(effective_spec, str):
                provider_name = effective_spec.strip() or None
            _, profile = resolve_provider(resolved_registry, provider_name)
            hit = _strict_context_tokens(profile.get("context_tokens"))
            if hit is not None:
                return hit

    for key in ("max_context_tokens", "max_tokens", "context_tokens"):
        hit = _strict_context_tokens(config.get(key))
        if hit is not None:
            return hit
    return None
