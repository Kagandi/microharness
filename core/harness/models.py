"""Model resolution, hot-switching, context-cap, and auth credential management for :class:`Harness`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from core.auth_store import canonicalize_provider
from core.config import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    normalize_cache_ttl,
    normalize_reasoning_effort,
)
from core.model import (
    CacheAwareModel,
    ContextWindowAwareModel,
    Model,
    ReasoningAwareModel,
    load_provider_registry,
)
from core.plugins import PluginContribution, register_plugin_auth_signers
from core.presets import resolve_preset_context_cap
from core.protocols import AuthFlowProvider, ModelProvider
from core.providers import (
    PROVIDER_ALIASES,
    ModelRequest,
    build_model_from_spec,
    get_available_models_from_config,
    inspect_provider_auth_statuses,
    login_provider_credential,
    login_provider_with_flow,
    logout_provider_credential,
    resolve_api_key,
    resolve_auth_flow,
    resolve_auth_provider,
    resolve_connection,
    resolve_model_context_tokens,
    resolve_model_spec,
    resolve_provider,
)

if TYPE_CHECKING:
    from core.harness.orchestrator import Harness


EMPTY_SPEC_ERROR = "Model specification cannot be empty."


class ModelSessionManager:
    """Manages active/subagent models, provider registry, context caps, and auth credentials."""

    def __init__(self, harness: Harness) -> None:
        self._harness = harness

    def reload_provider_registry(self) -> dict[str, dict[str, Any]]:
        h = self._harness
        return load_provider_registry(
            global_dir=h.global_dir,
            project_dir=h.explicit_workspace_dir,
            inline_providers=h.merged_config.get("providers"),
            plugin_providers=h.plugin_provider_profiles,
        )

    def set_cache_ttl(self, ttl: str | None) -> str | None:
        """Dynamically switches prompt caching duration on the fly ('5m', '1h', or 'off'/None)."""
        h = self._harness
        h.cache_ttl = normalize_cache_ttl(ttl)
        if isinstance(h.model, CacheAwareModel):
            return h.model.set_cache_ttl(h.cache_ttl)
        return h.cache_ttl

    def get_cache_stats(self) -> dict[str, Any]:
        """Returns prompt cache TTL and token performance metrics."""
        h = self._harness
        if isinstance(h.model, CacheAwareModel):
            stats = h.model.get_cache_stats()
            if isinstance(stats, dict):
                return stats
        return {"cache_ttl": h.cache_ttl}

    def set_reasoning_effort(self, effort: str | None) -> str | None:
        """Dynamically switches reasoning effort level ('low', 'medium', 'high', numeric budget, or 'off'/None)."""
        h = self._harness
        h.reasoning_effort = normalize_reasoning_effort(effort)
        if isinstance(h.model, ReasoningAwareModel):
            return h.model.set_reasoning_effort(h.reasoning_effort)
        return h.reasoning_effort

    def get_reasoning_effort(self) -> str | None:
        """Returns the current reasoning effort level or None."""
        h = self._harness
        if isinstance(h.model, ReasoningAwareModel):
            effort = h.model.get_reasoning_effort()
            if isinstance(effort, str) or effort is None:
                return effort
        return getattr(h, "reasoning_effort", None)

    def get_available_models(self) -> list[dict[str, Any]]:
        """Returns configured, discovered, and plugin-catalog models for dynamic /model switching."""
        h = self._harness
        return get_available_models_from_config(
            h.merged_config,
            h.provider_registry,
            model_providers=h.model_providers,
            global_dir=h.global_dir,
        )

    def active_model_name(self) -> str:
        """Display name for the model in use, empty when it does not report one."""
        return getattr(self._harness.model, "model", "") or ""

    def resolve_model_spec(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a user-supplied model name to a canonical spec."""
        h = self._harness
        return resolve_model_spec(spec, h.get_available_models(), h.provider_registry)

    def canonical_model_spec(
        self, spec: str | dict[str, Any]
    ) -> tuple[bool, str | dict[str, Any] | None, str]:
        """Turns a /model argument (name or 1-based index) into a buildable spec."""
        if not spec:
            return False, None, EMPTY_SPEC_ERROR
        if not isinstance(spec, (str, dict)):
            return (
                False,
                None,
                f"Expected model spec as str or dict, got {type(spec).__name__}",
            )

        if isinstance(spec, dict):
            return True, spec, ""

        clean = spec.strip()
        if not clean:
            return False, None, EMPTY_SPEC_ERROR

        h = self._harness
        available = h.get_available_models()
        if clean.isdigit():
            index = int(clean) - 1
            if 0 <= index < len(available):
                return True, available[index]["name"], ""
            return (
                False,
                None,
                f"Invalid model selection: index {spec} out of range (1-{len(available)})",
            )

        ok, canonical, error = h.resolve_model_spec(clean)
        if ok:
            return (True, canonical, "")
        if h.model_providers:
            try:
                conn = resolve_connection(
                    clean,
                    config=h.merged_config,
                    registry=h.provider_registry,
                    global_dir=h.global_dir,
                )
                if any(
                    isinstance(mp, ModelProvider) and mp.supports(conn) for mp in h.model_providers
                ):
                    return (True, clean, "")
            except Exception:
                pass
        return (False, None, error)

    def resolve_model_context_cap(
        self,
        spec: str | dict[str, Any] | None,
        model: Model,
        cfg: dict[str, Any] | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
    ) -> int | None:
        """Resolves a model's context cap via static config, then live ``/models`` probe."""
        h = self._harness
        value = resolve_model_context_tokens(
            spec,
            h.merged_config if cfg is None else cfg,
            h.provider_registry if registry is None else registry,
        )
        if value is None and isinstance(model, ContextWindowAwareModel):
            value = model.get_context_window()
        return value if type(value) is int and value > 0 else None

    def apply_model_context_tokens(
        self,
        spec: str | dict[str, Any] | None,
        cfg: dict[str, Any] | None = None,
        registry: dict[str, dict[str, Any]] | None = None,
    ) -> int | None:
        """Applies the per-model context cap for ``spec`` in place, honoring preset caps."""
        h = self._harness
        value = self.resolve_model_context_cap(spec, h.model, cfg=cfg, registry=registry)
        if value is None:
            return None
        preset_cap = resolve_preset_context_cap(h.preset)
        if preset_cap is not None:
            value = min(value, preset_cap)
        h.max_context_tokens = value
        loop = h.active_loop
        memory = getattr(loop, "memory", None) if loop is not None else None
        if memory is not None:
            memory.max_context_tokens = value
        return value

    def resolve_subagent_context_tokens(
        self, spec: str | dict[str, Any], model: Model
    ) -> int | None:
        """Resolves a subagent model's context cap without mutating the parent harness."""
        target_spec: str | dict[str, Any] = spec
        if isinstance(spec, str):
            ok, canonical, _ = self.canonical_model_spec(spec)
            if ok and canonical is not None:
                target_spec = canonical
        return self.resolve_model_context_cap(target_spec, model)

    def switch_model(self, spec: str | dict[str, Any]) -> tuple[bool, str, Model]:
        """Switches active model dynamically using config and provider registry."""
        h = self._harness
        ok, target_spec, error = self.canonical_model_spec(spec)
        if not ok or target_spec is None:
            return False, error, h.model

        try:
            new_model = build_model_from_spec(
                spec=target_spec,
                config=h.merged_config,
                registry=h.provider_registry,
                cache_ttl=h.cache_ttl,
                reasoning_effort=h.reasoning_effort,
                global_dir=h.global_dir,
                model_providers=h.model_providers,
            )
        except Exception as exc:
            return False, f"Failed to switch model to '{spec}': {exc}", h.model

        h.model = new_model
        if h.max_completion_tokens is not None:
            set_limit = getattr(new_model, "set_max_completion_tokens", None)
            if callable(set_limit):
                set_limit(h.max_completion_tokens)
        if h.active_loop is not None:
            h.active_loop.model = new_model
        applied = h.apply_model_context_tokens(target_spec)
        if applied is None:
            cfg = h.merged_config if isinstance(h.merged_config, dict) else {}
            fallback = DEFAULT_MAX_CONTEXT_TOKENS
            for key in ("max_context_tokens", "max_tokens", "context_tokens"):
                value = cfg.get(key)
                if type(value) is int and value > 0:
                    fallback = value
                    break
            h.max_context_tokens = fallback
            loop = h.active_loop
            memory = getattr(loop, "memory", None) if loop is not None else None
            if memory is not None:
                memory.max_context_tokens = fallback

        provider = getattr(new_model, "provider", "") or ""
        suffix = f" [{provider}]" if provider else ""
        name = h.active_model_name() or str(target_spec)
        return True, f"Switched model to {name}{suffix}", new_model

    def build_subagent_model(
        self, spec: str | dict[str, Any], effort: str | None = None
    ) -> tuple[bool, str, Model]:
        """Resolves and constructs a Model for a subagent without mutating the parent model."""
        h = self._harness
        ok, target_spec, error = self.canonical_model_spec(spec)
        if not ok or target_spec is None:
            return False, error, h.model

        effective_effort = effort if effort is not None else h.reasoning_effort
        try:
            new_model = build_model_from_spec(
                spec=target_spec,
                config=h.merged_config,
                registry=h.provider_registry,
                cache_ttl=h.cache_ttl,
                reasoning_effort=effective_effort,
                global_dir=h.global_dir,
                model_providers=h.model_providers,
            )
        except Exception as exc:
            return False, f"Failed to build subagent model '{spec}': {exc}", h.model
        return True, "", new_model

    def merge_model_plugin_contrib(self, contrib: PluginContribution) -> None:
        """Merges plugin-contributed model providers, profiles, signers, and auth flows."""
        h = self._harness
        if contrib.auth_signers:
            register_plugin_auth_signers(contrib.auth_signers)
        for prov_key, profile in contrib.provider_profiles.items():
            norm_key = str(prov_key).strip().lower()
            if norm_key:
                h.plugin_provider_profiles[norm_key] = {
                    **h.plugin_provider_profiles.get(norm_key, {}),
                    **dict(profile),
                }
        seen_models = {getattr(p, "name", "") or f"id:{id(p)}" for p in h.model_providers}
        for mp in contrib.model_providers:
            mkey = getattr(mp, "name", "") or f"id:{id(mp)}"
            if mkey in seen_models:
                continue
            seen_models.add(mkey)
            h.model_providers.append(mp)
        seen_flows = {
            canonicalize_provider(getattr(f, "provider", None), aliases=PROVIDER_ALIASES)
            or f"id:{id(f)}"
            for f in h.auth_flows
        }
        for af in contrib.auth_flows:
            fkey = (
                canonicalize_provider(getattr(af, "provider", None), aliases=PROVIDER_ALIASES)
                or f"id:{id(af)}"
            )
            if fkey in seen_flows:
                continue
            seen_flows.add(fkey)
            h.auth_flows.append(af)

    def get_auth_statuses(self) -> list[dict[str, Any]]:
        """Returns per-provider credential statuses without exposing full secrets."""
        h = self._harness
        return inspect_provider_auth_statuses(
            h.provider_registry,
            h.merged_config,
            h.global_dir,
            auth_flows=h.auth_flows,
        )

    def get_auth_flow(self, provider: str) -> AuthFlowProvider | None:
        """Returns a plugin :class:`AuthFlowProvider` registered for ``provider``, if any."""
        return resolve_auth_flow(provider, self._harness.auth_flows)

    def login_provider_flow(
        self,
        provider: str,
        *,
        prompt_fn: Callable[[str], str] | None = None,
        secret_fn: Callable[[str], str] | None = None,
    ) -> tuple[bool, str]:
        """Runs a registered :class:`AuthFlowProvider` for ``provider`` and stores credentials."""
        h = self._harness
        flow = h.get_auth_flow(provider)
        if flow is None:
            return False, f"No interactive auth plugin registered for '{provider}'."
        ok, canonical, message = login_provider_with_flow(
            provider,
            flow,
            registry=h.provider_registry,
            config=h.merged_config,
            global_dir=h.global_dir,
            prompt_fn=prompt_fn,
            secret_fn=secret_fn,
        )
        if ok:
            self.refresh_active_model_api_key(canonical)
        return ok, message

    def resolve_auth_provider(self, spec: str) -> tuple[bool, str, str]:
        """Resolves a provider name, alias, or 1-based index into a canonical provider."""
        h = self._harness
        return resolve_auth_provider(
            spec,
            h.provider_registry,
            h.merged_config,
            h.global_dir,
            auth_flows=h.auth_flows,
        )

    def refresh_active_model_api_key(self, canonical: str) -> None:
        """Syncs the active model's in-memory credentials after login/logout."""
        h = self._harness
        active_provider, _ = resolve_provider(
            h.provider_registry, getattr(h.model, "provider", None)
        )
        if active_provider != canonical:
            return
        active_scheme = getattr(h.model, "auth_scheme", "bearer") or "bearer"
        active_name = h.active_model_name()
        if active_name and (active_scheme != "bearer" or h.model_providers):
            try:
                spec_str = active_name if "/" in active_name else f"{canonical}/{active_name}"
                rebuilt = build_model_from_spec(
                    spec=spec_str,
                    config=h.merged_config,
                    registry=h.provider_registry,
                    cache_ttl=h.cache_ttl,
                    reasoning_effort=h.reasoning_effort,
                    global_dir=h.global_dir,
                    model_providers=h.model_providers,
                )
                if h.max_completion_tokens is not None:
                    set_limit = getattr(rebuilt, "set_max_completion_tokens", None)
                    if callable(set_limit):
                        set_limit(h.max_completion_tokens)
                h.model = rebuilt
                if h.active_loop is not None:
                    h.active_loop.model = rebuilt
                return
            except Exception:
                pass
        if active_scheme != "bearer":
            return
        profile = h.provider_registry.get(canonical, {})
        effective = resolve_api_key(
            ModelRequest(),
            profile,
            h.merged_config,
            provider=canonical,
            global_dir=h.global_dir,
        )
        if hasattr(h.model, "api_key"):
            setattr(h.model, "api_key", effective)
        auth_secrets = getattr(h.model, "auth_secrets", None)
        if isinstance(auth_secrets, dict):
            if effective is None:
                auth_secrets.pop("api_key", None)
            else:
                auth_secrets["api_key"] = effective

    def login_provider(self, provider: str, api_key: str) -> tuple[bool, str]:
        """Saves an API key for ``provider`` to ``<global_dir>/auth.json``."""
        h = self._harness
        ok, canonical, message = login_provider_credential(
            provider,
            api_key,
            registry=h.provider_registry,
            config=h.merged_config,
            global_dir=h.global_dir,
        )
        if not ok:
            return False, message

        self.refresh_active_model_api_key(canonical)
        return True, message

    def logout_provider(self, provider: str) -> tuple[bool, str]:
        """Removes stored credentials for ``provider`` from ``<global_dir>/auth.json``."""
        h = self._harness
        ok, removed, canonical, message = logout_provider_credential(
            provider,
            registry=h.provider_registry,
            config=h.merged_config,
            global_dir=h.global_dir,
        )
        if ok and removed and canonical:
            self.refresh_active_model_api_key(canonical)
        return (ok and removed), message
