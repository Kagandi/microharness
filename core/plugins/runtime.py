"""Isolated plugin runtimes, provider factory invocation, and stdio JSON-RPC tool host."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core import __version__ as _CORE_VERSION
from core.environment import Environment, is_read_only_environment
from core.plugins.manifest import (
    DEFAULT_PLUGIN_INSTALL_TIMEOUT,
    PluginContext,
    PluginContribution,
    PluginManifest,
    PluginRuntimeSpec,
    _resolve_env_dict,
    get_bundled_plugins_dir,
    is_plugin_trusted,
)
from core.protocols import AuthFlowProvider, ModelProvider, ToolProvider
from core.sandbox import (
    DEFAULT_SANDBOX_TEARDOWN_TIMEOUT,
    PreparedSandboxCommand,
    prepare_sandboxed_command,
    resolve_sandbox_backend,
)
from core.tools import Tool


def _import_object_from_spec(plugin: PluginManifest, spec: str) -> Any:
    """Resolves ``file.py:attr``, ``file.py``, or ``module.path:attr`` inside ``plugin.path``."""
    target, sep, attr = spec.partition(":")
    target = target.strip()
    attr = attr.strip() if sep else ""

    if target.endswith(".py") or "/" in target or "\\" in target:
        file_path = (plugin.path / target).resolve()
        if not file_path.is_relative_to(plugin.path):
            raise ValueError(f"Plugin '{plugin.id}' provider path '{target}' escapes plugin dir.")
        if not file_path.is_file():
            raise FileNotFoundError(f"Plugin '{plugin.id}' provider file not found: '{file_path}'.")
        # Prefer regular package import when inside bundled/importable packages, else file loader
        bundled_root = get_bundled_plugins_dir().parent
        if file_path.is_relative_to(bundled_root):
            rel_parts = file_path.relative_to(bundled_root).with_suffix("").parts
            if rel_parts and rel_parts[-1] == "__init__":
                rel_parts = rel_parts[:-1]
            mod = importlib.import_module(".".join(rel_parts))
        else:
            mod_name = f"_mh_plugin_{plugin.id}_{abs(hash(str(file_path)))}"
            mod_spec = importlib.util.spec_from_file_location(mod_name, file_path)
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(f"Cannot load module from '{file_path}'.")
            mod = importlib.util.module_from_spec(mod_spec)
            sys.modules[mod_name] = mod
            try:
                mod_spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(mod_name, None)
                raise
    else:
        mod = importlib.import_module(target)

    if attr:
        return getattr(mod, attr)
    for candidate in ("create_plugin", "create_provider", "get_provider", "provider"):
        if hasattr(mod, candidate):
            return getattr(mod, candidate)
    raise ValueError(
        f"Plugin '{plugin.id}' module '{target}' does not expose create_plugin/create_provider."
    )


def _classify_provider_items(items: Sequence[Any]) -> PluginContribution:
    """Partitions direct provider instances into a :class:`PluginContribution`."""
    tool_providers: list[ToolProvider] = []
    model_providers: list[ModelProvider] = []
    auth_flows: list[AuthFlowProvider] = []
    for item in items:
        if isinstance(item, ToolProvider):
            tool_providers.append(item)
        if isinstance(item, ModelProvider):
            model_providers.append(item)
        if isinstance(item, AuthFlowProvider):
            auth_flows.append(item)
    return PluginContribution(
        tool_providers=tool_providers,
        model_providers=model_providers,
        auth_flows=auth_flows,
    )


def _invoke_provider_factory(target: Any, ctx: PluginContext) -> PluginContribution:
    """Normalizes a plugin factory/class/instance into a :class:`PluginContribution`."""
    if not inspect.isclass(target) and isinstance(
        target, (ToolProvider, ModelProvider, AuthFlowProvider)
    ):
        return _classify_provider_items([target])

    if callable(target):
        sig = inspect.signature(target)
        params = sig.parameters
        if "ctx" in params:
            res = target(ctx=ctx)
        elif "context" in params:
            res = target(context=ctx)
        elif any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            res = target(ctx=ctx)
        elif len(params) == 1:
            res = target(ctx)
        else:
            res = target()
    else:
        res = target

    if isinstance(res, PluginContribution):
        return res
    if isinstance(res, (ToolProvider, ModelProvider, AuthFlowProvider)):
        return _classify_provider_items([res])
    if isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
        return _classify_provider_items(res)
    if res is None:
        return PluginContribution()
    raise TypeError(
        f"Plugin '{ctx.plugin.id}' provider returned unsupported object of type {type(res).__name__}."
    )


def build_runtime_command(
    plugin: PluginManifest,
    runtime: PluginRuntimeSpec,
) -> tuple[list[str], dict[str, str], Path | None]:
    """Resolves the subprocess command, environment, and cwd for an isolated plugin runtime."""
    env = os.environ.copy()
    env.update(_resolve_env_dict(runtime.env))

    cwd: Path | None = None
    if runtime.cwd:
        cand = Path(runtime.cwd)
        cwd = (plugin.path / cand).resolve() if not cand.is_absolute() else cand.resolve()
    else:
        cwd = plugin.path

    def _resolve_arg(arg: str) -> str:
        cand = plugin.path / arg
        if not Path(arg).is_absolute() and (arg.endswith(".py") or "/" in arg) and cand.is_file():
            return str(cand)
        return arg

    resolved_args = [_resolve_arg(a) for a in runtime.args]
    venv_python = plugin.path / ".venv" / "bin" / "python"

    if runtime.type == "uv":
        if venv_python.is_file() and not runtime.dependencies:
            cmd = [str(venv_python)]
        else:
            cmd = ["uv", "run", "--no-project"]
            if runtime.python:
                cmd.extend(["--python", runtime.python])
            for dep in runtime.dependencies:
                cmd.extend(["--with", dep])
            if runtime.command and runtime.command not in ("python", "python3"):
                cmd.append(_resolve_arg(runtime.command))
            else:
                cmd.append("python")
        cmd.extend(resolved_args)
    elif runtime.type == "python":
        py_bin = str(venv_python) if venv_python.is_file() else (runtime.command or sys.executable)
        cmd = [py_bin, *resolved_args]
    elif runtime.type == "npx":
        exe = runtime.command or "npx"
        cmd = [exe, *resolved_args]
    else:
        exe = _resolve_arg(runtime.command)
        cmd = [exe, *resolved_args]

    return cmd, env, cwd


def prepare_plugin_venv(
    plugin: PluginManifest,
    *,
    timeout: float = DEFAULT_PLUGIN_INSTALL_TIMEOUT,
) -> Path:
    """Creates a dedicated ``.venv`` inside ``plugin.path`` via ``uv`` and installs dependencies."""
    deps = plugin.runtime.dependencies if plugin.runtime is not None else plugin.dependencies
    venv_dir = plugin.path / ".venv"
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        raise RuntimeError("`uv` is required to prepare an isolated plugin environment.")
    py_args = (
        ["--python", plugin.runtime.python] if (plugin.runtime and plugin.runtime.python) else []
    )
    subprocess.run(
        [uv_bin, "venv", str(venv_dir), *py_args],
        cwd=str(plugin.path),
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if deps:
        venv_py = venv_dir / "bin" / "python"
        subprocess.run(
            [uv_bin, "pip", "install", "--python", str(venv_py), *deps],
            cwd=str(plugin.path),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    return venv_dir


class StdioPluginTool:
    """Tool wrapper delegating execution to an isolated ``StdioPluginToolProvider``."""

    def __init__(
        self,
        provider: StdioPluginToolProvider,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        read_only: bool = False,
        requires_network: bool = False,
        env: Environment | None = None,
    ):
        self._provider = provider
        self.name = name
        self.description = description
        self.parameters = parameters
        self.modifies_files = not read_only
        self.parallel_safe = read_only
        self.requires_network = requires_network
        self.env = env

    def execute(self_, /, **kwargs: Any) -> tuple[int, str]:
        if is_read_only_environment(self_.env) and self_.modifies_files:
            return (
                1,
                f"Error: Plugin tool '{self_.name}' is not marked read-only and is blocked in read-only mode.",
            )
        return self_._provider.call_tool(self_.name, dict(kwargs))


class StdioPluginToolProvider:
    """Generic newline-delimited JSON-RPC 2.0 stdio ``ToolProvider`` for isolated plugins."""

    def __init__(
        self,
        plugin: PluginManifest,
        runtime: PluginRuntimeSpec,
        *,
        trust_project_tools: bool = False,
        allow_network_tools: bool = True,
        sandboxed: bool = False,
        docker: bool = False,
        enable_entrypoint_plugins: bool = False,
    ):
        self.name = plugin.id
        self.plugin = plugin
        self.runtime = runtime
        self.trust_project_tools = trust_project_tools
        self.allow_network_tools = allow_network_tools
        self.sandboxed = sandboxed
        self.docker = docker
        self.enable_entrypoint_plugins = enable_entrypoint_plugins
        self._proc: subprocess.Popen[str] | None = None
        self._prepared: PreparedSandboxCommand | None = None
        self._use_process_group = False
        self._reader_thread: threading.Thread | None = None
        self._pending: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self._next_id = 0
        self._tool_specs: list[dict[str, Any]] = []
        self._env: Environment | None = None

    def startup(self, env: Any) -> None:
        self.teardown()
        self._env = env if isinstance(env, Environment) else None
        if not is_plugin_trusted(
            self.plugin,
            trust_project_tools=self.trust_project_tools,
            enable_entrypoint_plugins=self.enable_entrypoint_plugins,
        ):
            return
        if self.runtime.requires_network and not self.allow_network_tools:
            return
        if self.runtime.sandbox.network in ("full", "allowlist") and not self.allow_network_tools:
            return

        backend, reason = resolve_sandbox_backend(
            self.runtime.sandbox,
            env=env,
            sandboxed=self.sandboxed,
            docker=self.docker,
            allow_in_sandbox=self.runtime.allow_in_sandbox,
        )
        if backend is None:
            print(
                f"⚠️ Warning: Skipping plugin '{self.name}' stdio runtime: {reason}.",
                file=sys.stderr,
            )
            return

        cmd, _, cwd = build_runtime_command(self.plugin, self.runtime)
        explicit_env = _resolve_env_dict(self.runtime.env)
        prepared = prepare_sandboxed_command(
            cmd,
            backend=backend,
            policy=self.runtime.sandbox,
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            explicit_env=explicit_env,
            extra_read_paths=(str(self.plugin.path),),
            allow_network_tools=self.allow_network_tools,
            inherit_host_env_when_unsandboxed=True,
        )
        self._prepared = prepared
        self._use_process_group = os.name == "posix" and prepared.backend != "docker"
        try:
            self._proc = subprocess.Popen(
                prepared.cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=prepared.cwd,
                env=prepared.env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=self._use_process_group,
            )
        except Exception:
            self.teardown()
            raise
        self._reader_thread = threading.Thread(
            target=self._read_loop,
            name=f"microharness-plugin-{self.name}",
            daemon=True,
        )
        self._reader_thread.start()

        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "microharness", "version": _CORE_VERSION},
                    "capabilities": {},
                },
                timeout=self.runtime.startup_timeout,
            )
            self._notify("notifications/initialized", {})
            res = self._request("tools/list", {}, timeout=self.runtime.startup_timeout)
            raw_tools = res.get("tools") or []
            if isinstance(raw_tools, list):
                self._tool_specs = [dict(item) for item in raw_tools if isinstance(item, Mapping)]
        except Exception:
            self.teardown()
            raise

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped)
                except Exception:
                    continue
                if not isinstance(msg, dict) or "id" not in msg:
                    continue
                req_id = msg["id"]
                with self._lock:
                    q = self._pending.get(req_id)
                if q is not None:
                    q.put(msg)
        finally:
            with self._lock:
                pending = list(self._pending.values())
            for q in pending:
                try:
                    q.put_nowait(
                        {"error": {"message": f"Plugin '{self.name}' stdio process closed stdout."}}
                    )
                except queue.Full:
                    pass

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"Plugin '{self.name}' stdio process is not running.")
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        with self._lock:
            proc.stdin.write(payload)
            proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError(f"Plugin '{self.name}' stdio process is not running.")
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = q
            payload = (
                json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
                + "\n"
            )
            proc.stdin.write(payload)
            proc.stdin.flush()

        try:
            resp = q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Plugin '{self.name}' request '{method}' timed out after {timeout}s."
            ) from exc
        finally:
            with self._lock:
                self._pending.pop(req_id, None)

        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
            raise RuntimeError(msg)
        result = resp.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def get_tools(self) -> Sequence[Tool]:
        out: list[Tool] = []
        for spec in self._tool_specs:
            name = str(spec.get("name") or "").strip()
            if not name:
                continue
            desc = str(spec.get("description") or name)
            raw_params = spec.get("inputSchema") or spec.get("parameters")
            if isinstance(raw_params, Mapping):
                params = {str(k): v for k, v in raw_params.items() if k != "$schema"}
                raw_props = params.get("properties")
                params["properties"] = (
                    {
                        str(k): dict(v) if isinstance(v, Mapping) else {"type": "any"}
                        for k, v in raw_props.items()
                    }
                    if isinstance(raw_props, Mapping)
                    else {}
                )
            else:
                params = {"type": "object", "properties": {}}
            annotations = spec.get("annotations")
            read_only = bool(
                annotations.get("readOnlyHint", False)
                if isinstance(annotations, Mapping)
                else spec.get("read_only", False)
            )
            out.append(
                StdioPluginTool(
                    self,
                    name=name,
                    description=desc,
                    parameters=params,
                    read_only=read_only,
                    requires_network=self.runtime.requires_network,
                    env=self._env,
                )
            )
        return out

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> tuple[int, str]:
        try:
            res = self._request(
                "tools/call",
                {"name": tool_name, "arguments": arguments},
                timeout=self.runtime.call_timeout,
            )
        except Exception as exc:
            return 1, f"Error executing plugin tool '{self.name}/{tool_name}': {exc}"
        is_error = bool(res.get("isError", False))
        content = res.get("content")
        if isinstance(content, list):
            parts = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, Mapping) and "text" in item
            ]
            text = "\n".join(parts)
        elif "output" in res:
            text = str(res["output"])
        else:
            text = json.dumps(res)
        return (1 if is_error else 0), text

    def prompt_summary(self) -> str:
        if not self._tool_specs:
            return ""
        names = ", ".join(str(s.get("name", "")) for s in self._tool_specs if s.get("name"))
        return f"Plugin '{self.name}' tools available: {names}" if names else ""

    def teardown(self) -> None:
        proc = self._proc
        self._proc = None
        prepared = self._prepared
        self._prepared = None
        self._tool_specs = []
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                if prepared is not None and prepared.backend == "docker":
                    prepared.cleanup_container_exec()
                try:
                    if self._use_process_group:
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=DEFAULT_SANDBOX_TEARDOWN_TIMEOUT)
                except Exception:
                    try:
                        if self._use_process_group:
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except Exception:
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:
                pass
        if prepared is not None:
            prepared.cleanup()
