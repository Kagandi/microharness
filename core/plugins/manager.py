"""CLI & interactive plugin lifecycle management (install, list, enable, disable, update, remove)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import urllib.parse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import ConfigLayers, get_default_global_dir
from core.plugins.manifest import (
    DEFAULT_PLUGIN_INSTALL_TIMEOUT,
    PLUGIN_MANIFEST_FILENAME,
    PluginInstallResult,
    PluginStatus,
    discover_plugins,
    get_bundled_plugins_dir,
    is_plugin_trusted,
    load_plugin_manifest,
    load_plugin_state,
    resolve_plugin_enabled,
    save_plugin_state,
    validate_plugin_id,
)


def _is_git_source(source: str) -> bool:
    lowered = source.strip().lower()
    base = lowered.split("#", 1)[0]
    return lowered.startswith(
        ("https://", "http://", "ssh://", "git://", "git+", "file://", "git@")
    ) or base.endswith(".git")


def _normalize_git_url(source: str) -> str:
    cleaned = source.strip()
    if cleaned.startswith("git+"):
        cleaned = cleaned[4:]
    return cleaned


def _validate_git_subpath(raw_subpath: str) -> str:
    cleaned = raw_subpath.strip().strip("/")
    if not cleaned:
        raise ValueError("Git plugin subdirectory cannot be empty.")
    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Invalid plugin subdirectory path: '{raw_subpath}'")
    return "/".join(parts)


def _parse_git_plugin_source(
    source: str, ref: str | None = None
) -> tuple[str, str | None, str | None, str]:
    """Parses git URL, optional ref, optional subdirectory, and canonical recorded URL."""
    recorded_url = _normalize_git_url(source)
    repo_url = recorded_url
    subdir: str | None = None
    effective_ref = ref

    if "#" in repo_url:
        base, frag = repo_url.split("#", 1)
        frag_qs = urllib.parse.parse_qs(frag, keep_blank_values=True)
        if "subdirectory" in frag_qs:
            raw_sub = (frag_qs["subdirectory"] or [""])[0]
            subdir = _validate_git_subpath(raw_sub)
            repo_url = base

    parsed = urllib.parse.urlsplit(repo_url)
    if (
        subdir is None
        and parsed.scheme in ("http", "https")
        and parsed.netloc.lower() == "github.com"
    ):
        parts = [urllib.parse.unquote(p) for p in parsed.path.split("/") if p]
        if len(parts) >= 5 and parts[2] == "tree":
            repo_url = f"https://github.com/{parts[0]}/{parts[1]}.git"
            effective_ref = effective_ref or parts[3]
            subdir = _validate_git_subpath("/".join(parts[4:]))

    return repo_url, effective_ref, subdir, recorded_url


def _git_head_sha(repo_dir: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def _target_scope_root(
    *,
    global_dir: Path,
    workspace: Path | None,
    project: bool,
) -> tuple[Path, str]:
    if project:
        if workspace is None:
            raise ValueError("Project scope requested, but no workspace directory was provided.")
        return Path(workspace).resolve() / ".microharness", "project"
    return Path(global_dir).resolve(), "global"


def _copy_plugin_dir(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        src,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv"),
    )


def install_plugin(
    source: str,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    name: str | None = None,
    ref: str | None = None,
    force: bool = False,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> PluginInstallResult:
    """Installs a plugin bundle from a local directory or git URL (including subdirectories)."""
    cleaned_source = source.strip()
    if not cleaned_source:
        raise ValueError("Plugin source cannot be empty.")

    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    plugins_root = base_dir / "plugins"
    plugins_root.mkdir(parents=True, exist_ok=True)

    staging_parent = Path(tempfile.mkdtemp(prefix="mh_plugin_install_"))
    try:
        staging_dir = staging_parent / "repo"
        if _is_git_source(cleaned_source):
            git_url, effective_ref, subdir, recorded_url = _parse_git_plugin_source(
                cleaned_source, ref
            )
            clone_target = staging_parent / "clone" if subdir else staging_dir
            cmd = ["git", "clone", "--depth", "1"]
            if effective_ref:
                cmd.extend(["--branch", effective_ref])
            cmd.extend([git_url, str(clone_target)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.returncode != 0:
                err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"Failed to clone plugin '{git_url}': {err}")
            commit_sha = _git_head_sha(clone_target)
            if subdir:
                sub_src = (clone_target / subdir).resolve()
                if not sub_src.is_relative_to(clone_target.resolve()) or not sub_src.is_dir():
                    raise FileNotFoundError(
                        f"Plugin subdirectory '{subdir}' not found in repository '{git_url}'."
                    )
                _copy_plugin_dir(sub_src, staging_dir)
            source_meta: dict[str, Any] = {
                "type": "git",
                "url": recorded_url,
                "ref": effective_ref or "",
                "commit": commit_sha,
            }
            if subdir:
                source_meta["subpath"] = subdir
        else:
            local_src = Path(cleaned_source).expanduser()
            if not local_src.is_absolute() and resolved_ws is not None:
                ws_cand = (resolved_ws / local_src).resolve()
                if ws_cand.exists():
                    local_src = ws_cand
            local_src = local_src.resolve()
            if not local_src.is_dir():
                raise FileNotFoundError(f"Plugin source directory not found: '{source}'")
            _copy_plugin_dir(local_src, staging_dir)
            source_meta = {
                "type": "local",
                "path": str(local_src),
            }

        manifest = load_plugin_manifest(staging_dir, scope=scope, plugin_id=name)
        dest_dir = plugins_root / manifest.id
        if dest_dir.exists() and not force:
            raise FileExistsError(
                f"Plugin '{manifest.id}' is already installed at '{dest_dir}'. "
                "Use --force to reinstall or `plugin update`."
            )

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(staging_dir), str(dest_dir))

        source_meta["installed_at"] = datetime.now(timezone.utc).isoformat()
        state = load_plugin_state(base_dir)
        entry = dict(state["plugins"].get(manifest.id) or {})
        entry["enabled"] = True
        entry["source"] = source_meta
        state["plugins"][manifest.id] = entry
        save_plugin_state(base_dir, state)

        return PluginInstallResult(
            id=manifest.id,
            path=dest_dir,
            scope=scope,
            source=source_meta,
            updated=False,
        )
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)


def list_plugin_statuses(
    workspace: Path | str | None = None,
    global_dir: Path | str | None = None,
    *,
    layers: ConfigLayers | None = None,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> list[PluginStatus]:
    """Returns resolved status entries for all discovered plugins."""
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    active_layers = layers or ConfigLayers.load(resolved_global, resolved_ws)
    global_state = load_plugin_state(resolved_global)
    project_state = load_plugin_state(resolved_ws / ".microharness" if resolved_ws else None)

    discovered = discover_plugins(
        workspace=resolved_ws,
        global_dir=resolved_global,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    )
    statuses: list[PluginStatus] = []
    for pid in sorted(discovered):
        manifest = discovered[pid].manifest
        enabled = resolve_plugin_enabled(
            manifest,
            active_layers,
            global_state=global_state,
            project_state=project_state,
        )
        trusted = is_plugin_trusted(
            manifest,
            trust_project_tools=trust_project_tools,
            enable_entrypoint_plugins=enable_entrypoint_plugins,
        )
        state_src: dict[str, Any] = {}
        state_entry = (
            project_state["plugins"].get(pid)
            if manifest.scope == "project"
            else global_state["plugins"].get(pid)
        )
        if isinstance(state_entry, Mapping) and isinstance(state_entry.get("source"), Mapping):
            state_src = dict(state_entry["source"])
        statuses.append(
            PluginStatus(
                id=manifest.id,
                name=manifest.name,
                version=manifest.version,
                description=manifest.description,
                scope=manifest.scope,
                path=manifest.path,
                enabled=enabled,
                trusted=trusted or not manifest.has_executable_surface,
                source=state_src,
            )
        )
    return statuses


def format_plugin_listing(statuses: Sequence[PluginStatus]) -> str:
    """Formats discovered plugins for ``microharness plugin list`` and ``/plugin``."""
    if not statuses:
        return (
            "No plugins found. Install one with `microharness plugin install <git-url|path>` "
            "or place a bundle under ~/.microharness/plugins/<name>/plugin.json."
        )
    lines = ["Plugins:"]
    for idx, st in enumerate(statuses, start=1):
        state_label = "enabled" if st.enabled else "disabled"
        if st.enabled and not st.trusted:
            state_label = "untrusted (pass --trust-project-tools)"
        lines.append(
            f"  {idx}. {st.id} ({st.version}) [{st.scope}] [{state_label}] - {st.description}"
        )
    return "\n".join(lines)


def set_plugin_enabled(
    name: str,
    enabled: bool,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    trust_project_tools: bool = False,
    enable_entrypoint_plugins: bool = False,
) -> PluginStatus:
    """Enables or disables a discovered plugin in global or project ``plugins.json``."""
    pid = validate_plugin_id(name)
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    discovered = discover_plugins(
        workspace=resolved_ws,
        global_dir=resolved_global,
        enable_entrypoint_plugins=enable_entrypoint_plugins,
    )
    if pid not in discovered:
        available = ", ".join(sorted(discovered)) or "none"
        raise ValueError(f"Unknown plugin '{name}'. Available plugins: {available}.")

    base_dir, _ = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    state = load_plugin_state(base_dir)
    entry = dict(state["plugins"].get(pid) or {})
    entry["enabled"] = bool(enabled)
    state["plugins"][pid] = entry
    save_plugin_state(base_dir, state)

    manifest = discovered[pid].manifest
    return PluginStatus(
        id=manifest.id,
        name=manifest.name,
        version=manifest.version,
        description=manifest.description,
        scope=manifest.scope,
        path=manifest.path,
        enabled=bool(enabled),
        trusted=(
            is_plugin_trusted(
                manifest,
                trust_project_tools=trust_project_tools,
                enable_entrypoint_plugins=enable_entrypoint_plugins,
            )
            or not manifest.has_executable_surface
        ),
    )


def update_plugins(
    name: str | None = None,
    *,
    all_plugins: bool = False,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> list[PluginInstallResult]:
    """Updates one or all installed plugins from their recorded git or local source."""
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    state = load_plugin_state(base_dir)
    plugins_root = base_dir / "plugins"

    if all_plugins:
        targets = (
            sorted(
                p.name
                for p in plugins_root.iterdir()
                if p.is_dir() and (p / PLUGIN_MANIFEST_FILENAME).is_file()
            )
            if plugins_root.is_dir()
            else []
        )
    elif name:
        targets = [validate_plugin_id(name)]
    else:
        raise ValueError("Specify a plugin name or pass --all to update installed plugins.")

    if not targets:
        raise ValueError(f"No installed {scope} plugins found to update.")

    results: list[PluginInstallResult] = []
    for pid in targets:
        plugin_dir = plugins_root / pid
        if not plugin_dir.is_dir():
            raise FileNotFoundError(
                f"Installed {scope} plugin '{pid}' not found at '{plugin_dir}'."
            )

        entry = dict(state["plugins"].get(pid) or {})
        source_meta = (
            dict(entry.get("source") or {}) if isinstance(entry.get("source"), Mapping) else {}
        )
        src_type = str(source_meta.get("type") or "")

        if (plugin_dir / ".git").exists() or src_type == "git":
            if (plugin_dir / ".git").exists():
                proc = subprocess.run(
                    ["git", "-C", str(plugin_dir), "pull", "--ff-only"],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                if proc.returncode != 0:
                    err = (
                        proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
                    )
                    raise RuntimeError(f"Failed to update git plugin '{pid}': {err}")
                source_meta["commit"] = _git_head_sha(plugin_dir)
            elif source_meta.get("url"):
                res = install_plugin(
                    str(source_meta["url"]),
                    global_dir=resolved_global,
                    workspace=resolved_ws,
                    project=project,
                    name=pid,
                    ref=str(source_meta.get("ref") or "") or None,
                    force=True,
                    timeout=timeout,
                )
                results.append(
                    PluginInstallResult(
                        id=res.id,
                        path=res.path,
                        scope=res.scope,
                        source=res.source,
                        updated=True,
                    )
                )
                continue
            else:
                raise ValueError(f"Plugin '{pid}' has no git repository or recorded remote URL.")
        elif src_type == "local" and source_meta.get("path"):
            local_src = Path(str(source_meta["path"])).resolve()
            if not local_src.is_dir():
                raise FileNotFoundError(
                    f"Original local source for plugin '{pid}' no longer exists: '{local_src}'."
                )
            load_plugin_manifest(local_src, scope=scope, plugin_id=pid)
            _copy_plugin_dir(local_src, plugin_dir)
        else:
            if all_plugins:
                print(
                    f"⚠️ Warning: Skipping unmanaged plugin '{pid}' (no recorded install source).",
                    file=sys.stderr,
                )
                continue
            raise ValueError(
                f"Plugin '{pid}' has no recorded install source and cannot be updated automatically."
            )

        load_plugin_manifest(plugin_dir, scope=scope, plugin_id=pid)
        source_meta["updated_at"] = datetime.now(timezone.utc).isoformat()
        entry["source"] = source_meta
        state["plugins"][pid] = entry
        save_plugin_state(base_dir, state)
        results.append(
            PluginInstallResult(
                id=pid,
                path=plugin_dir,
                scope=scope,
                source=source_meta,
                updated=True,
            )
        )
    return results


def remove_plugin(
    name: str,
    *,
    global_dir: Path | str | None = None,
    workspace: Path | str | None = None,
    project: bool = False,
) -> Path:
    """Removes an installed plugin directory and cleans up its entry in ``plugins.json``."""
    pid = validate_plugin_id(name)
    resolved_global = (
        Path(global_dir).resolve() if global_dir is not None else get_default_global_dir()
    )
    resolved_ws = Path(workspace).resolve() if workspace is not None else None
    base_dir, scope = _target_scope_root(
        global_dir=resolved_global,
        workspace=resolved_ws,
        project=project,
    )
    target = (base_dir / "plugins" / pid).resolve()
    plugins_root = (base_dir / "plugins").resolve()
    if not target.is_relative_to(plugins_root) or target == plugins_root:
        raise ValueError(f"Invalid plugin path for '{name}'.")

    if not target.exists():
        if not project and (get_bundled_plugins_dir() / pid).is_dir():
            raise ValueError(
                f"Plugin '{pid}' is a bundled first-party plugin and cannot be removed. "
                f"Disable it instead with `microharness plugin disable {pid}`."
            )
        raise FileNotFoundError(f"Installed {scope} plugin '{pid}' not found at '{target}'.")

    shutil.rmtree(target)
    state = load_plugin_state(base_dir)
    if pid in state["plugins"]:
        state["plugins"].pop(pid, None)
        save_plugin_state(base_dir, state)
    return target
