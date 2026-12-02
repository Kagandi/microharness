"""Zero-dependency execution sandboxing for MCP servers, plugins, and Code Mode.

Provides declarative :class:`SandboxPolicy` normalization, host allowlist
matching, a stdlib HTTP/HTTPS CONNECT allowlist proxy, and backend command
builders for Docker containers (``docker exec -i``), macOS ``sandbox-exec``,
and Linux ``bwrap``.
"""

from __future__ import annotations

import os
import select
import shlex
import shutil
import socket
import sys
import tempfile
import threading
import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import _coerce_string_list
from core.defaults import get_default
from core.environment import ContainerEnvironment, Environment, is_read_only_environment

DEFAULT_SANDBOX_SAFE_ENV_KEYS: tuple[str, ...] = tuple(get_default("sandbox_safe_env_keys"))
DEFAULT_SANDBOX_PROXY_TIMEOUT: float = float(get_default("sandbox_proxy_timeout"))
DEFAULT_SANDBOX_TEARDOWN_TIMEOUT: float = float(get_default("sandbox_teardown_timeout"))

_MODE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "docker": "docker",
    "os": "os",
    "sandbox-exec": "sandbox-exec",
    "bwrap": "bwrap",
    "off": "off",
    "host": "off",
    "none": "off",
}
_FILESYSTEM_ALIASES: dict[str, str] = {
    "none": "none",
    "workspace-ro": "workspace-ro",
    "ro": "workspace-ro",
    "read-only": "workspace-ro",
    "readonly": "workspace-ro",
    "workspace": "workspace",
    "rw": "workspace",
}
_NETWORK_ALIASES: dict[str, str] = {
    "none": "none",
    "off": "none",
    "disabled": "none",
    "allowlist": "allowlist",
    "full": "full",
    "allow": "full",
    "inherit": "inherit",
}

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

_MACOS_SYSTEM_READ_ROOTS: tuple[str, ...] = (
    "/usr",
    "/bin",
    "/sbin",
    "/System",
    "/Library",
    "/opt",
    "/private/etc/ssl",
    "/private/var/db",
)
_LINUX_SYSTEM_READ_ROOTS: tuple[str, ...] = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/alternatives",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
)
_LINUX_NETWORK_READ_FILES: tuple[str, ...] = ("/etc/resolv.conf", "/etc/hosts")

_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def _forbidden_auto_read_roots() -> frozenset[Path]:
    roots: set[Path] = {
        Path("/"),
        Path("/Users"),
        Path("/home"),
        Path("/tmp"),
        Path("/private/tmp"),
        Path("/var"),
        Path("/private/var"),
        Path("/var/folders"),
        Path("/private/var/folders"),
    }
    try:
        roots.add(Path.home().resolve())
    except Exception:
        pass
    return frozenset(roots)


def _coerce_policy_bool(val: Any, field_name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in {"0", "false", "no", "off", "disable", "disabled"}:
            return False
        if norm in {"1", "true", "yes", "on", "enable", "enabled"}:
            return True
    raise ValueError(f"Unsupported {field_name}: {val!r}. Must be a boolean.")


def _normalize_enum(raw: Any, aliases: Mapping[str, str], field_name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Unsupported {field_name}: {raw!r}.")
    cleaned = raw.strip().lower()
    if cleaned not in aliases:
        valid = sorted(set(aliases.values()))
        raise ValueError(f"Unsupported {field_name}: {raw!r}. Valid options: {valid}.")
    return aliases[cleaned]


def parse_host_rule(rule: str) -> tuple[str, int | None]:
    """Parses a host allowlist rule (``host``, ``*.domain``, ``host:port``, or ``[::1]:port``)."""
    if not isinstance(rule, str):
        raise ValueError(f"Host rule must be a string, got {type(rule).__name__}.")
    raw = rule.strip().lower()
    if not raw or any(ch in raw for ch in ("/", "\\", "?", "#", "@", " ")):
        raise ValueError(
            f"Invalid host rule {rule!r}: must be a host or host:port without scheme/path."
        )

    host: str
    port: int | None = None
    if raw.startswith("["):
        end_bracket = raw.find("]")
        if end_bracket == -1:
            raise ValueError(f"Invalid IPv6 host rule {rule!r}: missing closing ']'.")
        host = raw[1:end_bracket]
        rest = raw[end_bracket + 1 :]
        if rest:
            if not rest.startswith(":"):
                raise ValueError(f"Invalid host rule {rule!r}.")
            port_str = rest[1:]
            if not port_str.isdigit():
                raise ValueError(f"Invalid port in host rule {rule!r}.")
            port = int(port_str)
    elif raw.count(":") == 1:
        host_part, port_part = raw.split(":", 1)
        if not port_part.isdigit():
            raise ValueError(f"Invalid port in host rule {rule!r}.")
        host = host_part
        port = int(port_part)
    else:
        host = raw

    host = host.rstrip(".")
    if not host or host in {"*", "*."}:
        raise ValueError(f"Invalid host in rule {rule!r}.")
    if "*" in host:
        if not host.startswith("*.") or "*" in host[2:] or len(host) <= 2:
            raise ValueError(
                f"Invalid wildcard host rule {rule!r}: only leading '*.' wildcards are supported."
            )
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Invalid port {port} in host rule {rule!r}: must be 1..65535.")
    return host, port


def is_host_allowed(host: str, port: int | None, allowed_hosts: Sequence[str]) -> bool:
    """Returns True if ``(host, port)`` matches any rule in ``allowed_hosts``."""
    norm_host = host.strip().lower().strip("[]").rstrip(".")
    if not norm_host or not allowed_hosts:
        return False

    for raw_rule in allowed_hosts:
        try:
            rule_host, rule_port = parse_host_rule(raw_rule)
        except ValueError:
            continue
        if rule_port is not None and port != rule_port:
            continue
        if rule_host.startswith("*."):
            suffix = rule_host[2:]
            if norm_host.endswith("." + suffix) and len(norm_host) > len(suffix) + 1:
                return True
        elif norm_host == rule_host:
            return True
    return False


def validate_url_allowed_hosts(url: str, allowed_hosts: Sequence[str]) -> tuple[bool, str]:
    """Validates that an ``http(s)`` URL targets a host permitted by ``allowed_hosts``."""
    if not isinstance(url, str) or not url.strip():
        return False, "URL must be a non-empty string."
    parsed = urllib.parse.urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return False, f"URL scheme {parsed.scheme!r} is not allowed; expected http or https."
    hostname = parsed.hostname
    if not hostname:
        return False, f"URL {url!r} is missing a hostname."
    try:
        explicit_port = parsed.port
    except ValueError:
        return False, f"URL {url!r} contains an invalid port."
    effective_port = (
        explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    )
    if not allowed_hosts:
        return False, "Sandbox allowed_hosts is empty."
    if is_host_allowed(hostname, effective_port, allowed_hosts):
        return True, ""
    return (
        False,
        f"Host '{hostname}:{effective_port}' is not permitted by sandbox allowed_hosts {list(allowed_hosts)}.",
    )


@dataclass(frozen=True)
class SandboxPolicy:
    """Declarative sandbox policy for an MCP server, plugin runtime, or Code Mode run."""

    mode: str = "auto"
    filesystem: str = "workspace"
    read_paths: tuple[str, ...] = ()
    write_paths: tuple[str, ...] = ()
    network: str = "none"
    allowed_hosts: tuple[str, ...] = ()
    env_passthrough: tuple[str, ...] = ()
    inherit_host_env: bool = False
    explicit: bool = False
    filesystem_explicit: bool | None = None
    network_explicit: bool | None = None

    @property
    def has_explicit_filesystem(self) -> bool:
        if self.filesystem_explicit is not None:
            return self.filesystem_explicit
        return self.explicit or self.filesystem != "workspace"

    @property
    def has_explicit_network(self) -> bool:
        if self.network_explicit is not None:
            return self.network_explicit
        return self.explicit

    @classmethod
    def from_raw(
        cls,
        raw: Any,
        *,
        field_prefix: str = "sandbox",
        default_mode: str = "auto",
        default_filesystem: str = "workspace",
        default_network: str = "none",
        default_inherit_host_env: bool = False,
    ) -> SandboxPolicy:
        norm_default_mode = _normalize_enum(default_mode, _MODE_ALIASES, f"{field_prefix}.mode")
        norm_default_fs = _normalize_enum(
            default_filesystem, _FILESYSTEM_ALIASES, f"{field_prefix}.filesystem"
        )
        norm_default_net = _normalize_enum(
            default_network, _NETWORK_ALIASES, f"{field_prefix}.network"
        )

        if raw is None:
            return cls(
                mode=norm_default_mode,
                filesystem=norm_default_fs,
                network=norm_default_net,
                inherit_host_env=bool(default_inherit_host_env),
                explicit=False,
                filesystem_explicit=False,
                network_explicit=False,
            )

        if isinstance(raw, bool):
            mode = ("auto" if norm_default_mode == "off" else norm_default_mode) if raw else "off"
            return cls(
                mode=mode,
                filesystem=norm_default_fs,
                network=norm_default_net,
                inherit_host_env=bool(default_inherit_host_env),
                explicit=True,
                filesystem_explicit=False,
                network_explicit=False,
            )

        if isinstance(raw, str):
            mode = _normalize_enum(raw, _MODE_ALIASES, f"{field_prefix}.mode")
            return cls(
                mode=mode,
                filesystem=norm_default_fs,
                network=norm_default_net,
                inherit_host_env=bool(default_inherit_host_env),
                explicit=True,
                filesystem_explicit=False,
                network_explicit=False,
            )

        if not isinstance(raw, Mapping):
            raise ValueError(
                f"Unsupported {field_prefix} value {raw!r}: expected boolean, mode string, or object."
            )

        mode = norm_default_mode
        if raw.get("mode") is not None:
            raw_mode = raw["mode"]
            if isinstance(raw_mode, bool):
                mode = "auto" if raw_mode else "off"
            else:
                mode = _normalize_enum(raw_mode, _MODE_ALIASES, f"{field_prefix}.mode")

        filesystem = norm_default_fs
        filesystem_explicit = raw.get("filesystem") is not None
        if filesystem_explicit:
            filesystem = _normalize_enum(
                raw["filesystem"], _FILESYSTEM_ALIASES, f"{field_prefix}.filesystem"
            )

        read_paths = tuple(_coerce_string_list(raw.get("read_paths"), f"{field_prefix}.read_paths"))
        write_paths = tuple(
            _coerce_string_list(raw.get("write_paths"), f"{field_prefix}.write_paths")
        )
        for rp in read_paths:
            if "\x00" in rp:
                raise ValueError(f"Unsupported NUL byte in {field_prefix}.read_paths: {rp!r}.")
        for wp in write_paths:
            if "\x00" in wp:
                raise ValueError(f"Unsupported NUL byte in {field_prefix}.write_paths: {wp!r}.")

        raw_hosts = _coerce_string_list(raw.get("allowed_hosts"), f"{field_prefix}.allowed_hosts")
        for host_rule in raw_hosts:
            parse_host_rule(host_rule)
        allowed_hosts = tuple(raw_hosts)

        raw_env_pass = _coerce_string_list(
            raw.get("env_passthrough"), f"{field_prefix}.env_passthrough"
        )
        for env_name in raw_env_pass:
            if "=" in env_name or "\x00" in env_name:
                raise ValueError(
                    f"Unsupported {field_prefix}.env_passthrough variable name {env_name!r}."
                )
        env_passthrough = tuple(raw_env_pass)

        network_explicit = (raw.get("network") is not None) or bool(allowed_hosts)
        if raw.get("network") is not None:
            network = _normalize_enum(raw["network"], _NETWORK_ALIASES, f"{field_prefix}.network")
        elif allowed_hosts:
            network = "allowlist"
        else:
            network = norm_default_net

        if network == "allowlist" and not allowed_hosts:
            raise ValueError(
                f"{field_prefix}.network='allowlist' requires a non-empty 'allowed_hosts' list."
            )

        inherit_host_env = bool(default_inherit_host_env)
        if raw.get("inherit_host_env") is not None:
            inherit_host_env = _coerce_policy_bool(
                raw["inherit_host_env"], f"{field_prefix}.inherit_host_env"
            )

        explicit = True
        if "explicit" in raw and raw["explicit"] is not None:
            explicit = _coerce_policy_bool(raw["explicit"], f"{field_prefix}.explicit")

        return cls(
            mode=mode,
            filesystem=filesystem,
            read_paths=read_paths,
            write_paths=write_paths,
            network=network,
            allowed_hosts=allowed_hosts,
            env_passthrough=env_passthrough,
            inherit_host_env=inherit_host_env,
            explicit=explicit,
            filesystem_explicit=filesystem_explicit,
            network_explicit=network_explicit,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "filesystem": self.filesystem,
            "read_paths": list(self.read_paths),
            "write_paths": list(self.write_paths),
            "network": self.network,
            "allowed_hosts": list(self.allowed_hosts),
            "env_passthrough": list(self.env_passthrough),
            "inherit_host_env": self.inherit_host_env,
            "explicit": self.explicit,
        }


def unwrap_inner_env(env: Any) -> Any:
    """Unwraps nested environment wrappers (e.g. ``GuardedEnvironment``) safely."""
    seen: set[int] = set()
    cur = env
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "_inner", None)
        if inner is None:
            break
        cur = inner
    return cur


def get_container_env(env: Any) -> ContainerEnvironment | None:
    """Returns the underlying :class:`ContainerEnvironment` if ``env`` wraps one."""
    inner = unwrap_inner_env(env)
    return inner if isinstance(inner, ContainerEnvironment) else None


_SCRIPT_INTERPRETER_NAMES: frozenset[str] = frozenset(
    {
        "node",
        "nodejs",
        "deno",
        "bun",
        "tsx",
        "ts-node",
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "fish",
        "ruby",
        "perl",
        "php",
        "lua",
        "pwsh",
    }
)
_INLINE_SCRIPT_FLAGS: frozenset[str] = frozenset({"-c", "-m", "-e", "--eval", "-p", "--print"})
_VALUE_TAKING_INTERPRETER_FLAGS: frozenset[str] = frozenset(
    {
        "-W",
        "-X",
        "-r",
        "--require",
        "--import",
        "--loader",
        "--conditions",
        "--env-file",
        "--directory",
        "--project",
        "--python",
        "--with",
        "--with-requirements",
        "--from",
    }
)


def _is_path_inside_workspace(raw: str, ws: Path) -> bool:
    part = raw.strip()
    if not part or part.startswith("-"):
        return False
    if part == "/workspace" or part.startswith("/workspace/"):
        return True
    p = Path(os.path.expanduser(part))
    if p.is_absolute():
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p.absolute()
        return resolved.is_relative_to(ws) and resolved != ws
    if part in (".", "./"):
        return False
    try:
        cand = (ws / p).resolve()
    except OSError:
        return False
    return cand.is_relative_to(ws) and cand != ws and cand.is_file()


def _is_script_interpreter_name(exe_name: str) -> bool:
    norm = exe_name.lower()
    if norm.endswith(".exe"):
        norm = norm[:-4]
    if norm == "python" or norm.startswith("python3") or norm.startswith("python2"):
        return True
    return norm in _SCRIPT_INTERPRETER_NAMES or norm == "uv"


def is_workspace_local_command(cmd: Sequence[str], workspace_dir: Path | None) -> bool:
    """Returns True if ``cmd`` invokes a workspace-local executable or interpreter script."""
    if workspace_dir is None or not cmd:
        return False
    parts = [part.strip() for part in cmd if isinstance(part, str) and part.strip()]
    if not parts:
        return False
    ws = workspace_dir.resolve()

    # Unwrap leading `env` wrapper (`env [OPTION]... [NAME=VALUE]... COMMAND [ARG]...`).
    exe_idx = 0
    while exe_idx < len(parts):
        exe_base = Path(parts[exe_idx]).name.lower()
        if exe_base != "env":
            break
        i = exe_idx + 1
        while i < len(parts):
            tok = parts[i]
            if tok == "--":
                i += 1
                break
            if tok in ("-u", "-C", "-P"):
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            if "=" in tok and not tok.startswith("/"):
                i += 1
                continue
            break
        exe_idx = i

    if exe_idx >= len(parts):
        return False

    exe = parts[exe_idx]
    if _is_path_inside_workspace(exe, ws):
        return True

    exe_name = Path(exe).name.lower()
    if exe_name.endswith(".exe"):
        exe_name = exe_name[:-4]
    if not _is_script_interpreter_name(exe_name):
        return False

    rest = parts[exe_idx + 1 :]
    if not rest:
        return False

    if exe_name == "uv":
        if rest[0] != "run":
            return False
        rest = rest[1:]
    elif exe_name in ("deno", "bun") and rest[0] == "run":
        rest = rest[1:]

    idx = 0
    while idx < len(rest):
        tok = rest[idx]
        if tok == "--":
            if idx + 1 >= len(rest):
                return False
            return _is_path_inside_workspace(rest[idx + 1], ws)
        if tok in _INLINE_SCRIPT_FLAGS:
            return False
        if tok in _VALUE_TAKING_INTERPRETER_FLAGS:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        return _is_path_inside_workspace(tok, ws)
    return False


def detect_os_sandbox_backend() -> str | None:
    """Detects an available OS-level sandbox wrapper for the current host platform."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    return None


def resolve_sandbox_backend(
    policy: SandboxPolicy,
    *,
    env: Any = None,
    sandboxed: bool = False,
    docker: bool = False,
    allow_in_sandbox: bool = False,
) -> tuple[str | None, str]:
    """Resolves the concrete execution backend for ``policy`` and runtime flags.

    Returns ``(backend, error_reason)`` where ``backend`` is one of
    ``'docker'``, ``'sandbox-exec'``, ``'bwrap'``, ``'host'``, or ``None``
    when the policy cannot be satisfied safely (fail-closed).
    """
    container = get_container_env(env)
    is_docker = bool(docker or container is not None)
    is_sandboxed = bool(sandboxed or is_docker)

    if policy.mode == "off":
        if is_sandboxed and not allow_in_sandbox:
            return (
                None,
                "unsandboxed host execution is blocked in sandbox/Docker mode "
                "(set allow_in_sandbox=true to override)",
            )
        return "host", ""

    if policy.mode == "docker":
        if container is None:
            return None, "sandbox mode 'docker' requires an active Docker container environment"
        if not container.is_running:
            return None, "Docker container is not running"
        return "docker", ""

    if policy.mode == "sandbox-exec":
        if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
            return None, "sandbox mode 'sandbox-exec' requires macOS with 'sandbox-exec' installed"
        return "sandbox-exec", ""

    if policy.mode == "bwrap":
        if not sys.platform.startswith("linux") or not shutil.which("bwrap"):
            return None, "sandbox mode 'bwrap' requires Linux with 'bwrap' (bubblewrap) installed"
        return "bwrap", ""

    if policy.mode == "os":
        os_backend = detect_os_sandbox_backend()
        if os_backend is None:
            return None, "sandbox mode 'os' requires 'sandbox-exec' (macOS) or 'bwrap' (Linux)"
        return os_backend, ""

    # policy.mode == "auto"
    if is_docker:
        if allow_in_sandbox and not policy.explicit:
            return "host", ""
        if container is not None and container.is_running:
            return "docker", ""
        if container is not None:
            return None, "Docker container is not running"
        return None, "Docker mode is active but no container environment is available"

    if sandboxed:
        if allow_in_sandbox and not policy.explicit:
            return "host", ""
        os_backend = detect_os_sandbox_backend()
        if os_backend is not None:
            return os_backend, ""
        return (
            None,
            "no OS sandbox backend ('sandbox-exec' or 'bwrap') is available for sandbox mode",
        )

    if policy.explicit:
        os_backend = detect_os_sandbox_backend()
        if os_backend is not None:
            return os_backend, ""
        return (
            None,
            "explicit sandbox requested, but no OS sandbox backend ('sandbox-exec' or 'bwrap') is available",
        )

    return "host", ""


class _HostAllowlistProxy:
    """Lightweight stdlib HTTP/CONNECT proxy enforcing ``allowed_hosts``."""

    def __init__(self, allowed_hosts: Sequence[str]):
        self._allowed_hosts = tuple(allowed_hosts)
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.port: int = 0

    def start(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(32)
        sock.settimeout(0.5)
        self._sock = sock
        self.port = int(sock.getsockname()[1])
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve,
            name="microharness-sandbox-proxy",
            daemon=True,
        )
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            sock = self._sock
            if sock is None:
                break
            try:
                client, _ = sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._handle_client,
                args=(client,),
                daemon=True,
            ).start()

    def _relay(self, left: socket.socket, right: socket.socket) -> None:
        left_open = True
        right_open = True
        sockets = [left, right]
        while sockets and not self._stop.is_set():
            try:
                readable, _, _ = select.select(sockets, [], [], 0.5)
            except OSError:
                break
            for s in readable:
                peer = right if s is left else left
                try:
                    chunk = s.recv(65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    if s in sockets:
                        sockets.remove(s)
                    try:
                        peer.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    if s is left:
                        left_open = False
                    else:
                        right_open = False
                    if not left_open and not right_open:
                        return
                else:
                    try:
                        peer.sendall(chunk)
                    except OSError:
                        return

    def _send_error(self, client: socket.socket, status: str, body: str) -> None:
        payload = body.encode("utf-8")
        resp = (
            f"HTTP/1.1 {status}\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n"
        ).encode("ascii") + payload
        try:
            client.sendall(resp)
        except OSError:
            pass

    def _handle_client(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        try:
            client.settimeout(DEFAULT_SANDBOX_PROXY_TIMEOUT)
            buf = b""
            while b"\r\n\r\n" not in buf and len(buf) < 65536:
                chunk = client.recv(4096)
                if not chunk:
                    return
                buf += chunk
            sep = buf.find(b"\r\n\r\n")
            if sep == -1:
                self._send_error(client, "400 Bad Request", "Header too large")
                return
            head_bytes, rest = buf[:sep], buf[sep + 4 :]
            lines = head_bytes.decode("iso-8859-1", errors="replace").split("\r\n")
            if not lines:
                return
            parts = lines[0].split()
            if len(parts) != 3:
                self._send_error(client, "400 Bad Request", "Invalid request line")
                return
            method, target, version = parts

            if method.upper() == "CONNECT":
                try:
                    host, explicit_port = parse_host_rule(target)
                except ValueError:
                    self._send_error(client, "400 Bad Request", "Invalid CONNECT target")
                    return
                port = explicit_port if explicit_port is not None else 443
                if not is_host_allowed(host, port, self._allowed_hosts):
                    self._send_error(client, "403 Forbidden", "Forbidden")
                    return
                try:
                    upstream = socket.create_connection(
                        (host, port), timeout=DEFAULT_SANDBOX_PROXY_TIMEOUT
                    )
                except OSError as exc:
                    self._send_error(client, "502 Bad Gateway", f"Upstream failed: {exc}")
                    return
                client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                if rest:
                    upstream.sendall(rest)
                self._relay(client, upstream)
                return

            split = urllib.parse.urlsplit(target)
            if split.scheme:
                if split.scheme.lower() != "http" or not split.hostname:
                    self._send_error(client, "400 Bad Request", "Unsupported proxy URL")
                    return
                host = split.hostname
                try:
                    explicit_port = split.port
                except ValueError:
                    self._send_error(client, "400 Bad Request", "Invalid URL port")
                    return
                port = explicit_port if explicit_port is not None else 80
                path_qs = (split.path or "/") + (f"?{split.query}" if split.query else "")
            else:
                host_hdr = next(
                    (
                        line.split(":", 1)[1].strip()
                        for line in lines[1:]
                        if line.lower().startswith("host:")
                    ),
                    "",
                )
                if not host_hdr:
                    self._send_error(client, "400 Bad Request", "Missing Host header")
                    return
                try:
                    host, explicit_port = parse_host_rule(host_hdr)
                except ValueError:
                    self._send_error(client, "400 Bad Request", "Invalid Host header")
                    return
                port = explicit_port if explicit_port is not None else 80
                path_qs = target

            if not is_host_allowed(host, port, self._allowed_hosts):
                self._send_error(client, "403 Forbidden", "Forbidden")
                return

            try:
                upstream = socket.create_connection(
                    (host, port), timeout=DEFAULT_SANDBOX_PROXY_TIMEOUT
                )
            except OSError as exc:
                self._send_error(client, "502 Bad Gateway", f"Upstream failed: {exc}")
                return

            forwarded_headers = [
                h
                for h in lines[1:]
                if h and not h.lower().startswith(("proxy-connection:", "connection:"))
            ]
            forwarded_headers.append("Connection: close")
            rebuilt = (
                f"{method} {path_qs} {version}\r\n" + "\r\n".join(forwarded_headers) + "\r\n\r\n"
            ).encode("iso-8859-1", errors="replace")
            upstream.sendall(rebuilt)
            if rest:
                upstream.sendall(rest)
            self._relay(client, upstream)
        except OSError:
            pass
        finally:
            if upstream is not None:
                try:
                    upstream.close()
                except OSError:
                    pass
            try:
                client.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=DEFAULT_SANDBOX_TEARDOWN_TIMEOUT)


@dataclass
class PreparedSandboxCommand:
    """Resolved command, environment, cwd, and cleanup handles for sandbox execution."""

    backend: str
    cmd: list[str]
    env: dict[str, str] | None
    cwd: str | None
    exec_id: str | None = None
    container_env: Any = None
    _temp_dir: Path | None = None
    _proxy: _HostAllowlistProxy | None = None

    def cleanup_container_exec(self) -> str | None:
        """Terminates in-container processes tagged with ``exec_id`` when running in Docker."""
        if self.backend != "docker" or not self.exec_id or self.container_env is None:
            return None
        cleanup_fn = getattr(self.container_env, "_cleanup_timed_out_exec", None)
        if callable(cleanup_fn):
            res = cleanup_fn(self.exec_id)
            return str(res) if res else None
        return None

    def cleanup(self) -> None:
        """Stops any allowlist proxy and deletes temporary sandbox directories."""
        proxy = self._proxy
        self._proxy = None
        if proxy is not None:
            try:
                proxy.close()
            except Exception:
                pass
        temp_dir = self._temp_dir
        self._temp_dir = None
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _escape_sbpl_str(value: Path | str) -> str:
    text = str(value)
    if any(ch in text for ch in ("\x00", "\n", "\r")):
        raise ValueError(
            f"Sandbox Seatbelt path {text!r} contains disallowed control characters (NUL/CR/LF)."
        )
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _looks_like_python_cmd(cmd: Sequence[str]) -> bool:
    if not cmd:
        return False
    name = Path(cmd[0]).name.lower()
    if name.startswith("python"):
        return True
    resolved_exe = shutil.which(cmd[0])
    if resolved_exe:
        try:
            return Path(resolved_exe).resolve().name.lower().startswith("python")
        except OSError:
            pass
    return False


def _extract_shell_command_executables(script: str) -> list[str]:
    """Extracts leading executable tokens from simple segments of a ``sh -c`` script."""
    if not isinstance(script, str) or not script.strip():
        return []
    try:
        tokens = shlex.split(script)
    except ValueError:
        tokens = script.split()
    exes: list[str] = []
    at_cmd_start = True
    for tok in tokens:
        if tok in (";", "&&", "||", "|", "&"):
            at_cmd_start = True
            continue
        if not at_cmd_start:
            continue
        if tok in ("exec", "env", "command", "nohup"):
            continue
        if "=" in tok and not tok.startswith(("/", "./", "../")):
            continue
        exes.append(tok)
        at_cmd_start = False
    return exes


def _collect_command_runtime_roots(cmd: Sequence[str]) -> list[Path]:
    """Collects non-sensitive binary/stdlib prefixes needed for ``cmd`` to start."""
    if not cmd:
        return []
    forbidden = _forbidden_auto_read_roots()
    candidates: list[Path] = []
    seen_candidates: set[Path] = set()

    def _add_candidate(path: Path) -> None:
        if path not in seen_candidates:
            seen_candidates.add(path)
            candidates.append(path)

    def _trace_executable(raw_bin: str) -> None:
        found = shutil.which(raw_bin)
        exe_str = found or raw_bin
        cur = Path(os.path.abspath(exe_str))
        _add_candidate(cur)
        for _ in range(32):
            try:
                if not os.path.islink(cur):
                    break
                link_target = os.readlink(cur)
            except OSError:
                break
            nxt_raw = (
                link_target
                if os.path.isabs(link_target)
                else os.path.join(str(cur.parent), link_target)
            )
            nxt = Path(os.path.normpath(nxt_raw))
            _add_candidate(nxt)
            cur = nxt
        try:
            _add_candidate(Path(os.path.abspath(exe_str)).resolve())
        except OSError:
            pass

    _trace_executable(cmd[0])
    needs_python_roots = _looks_like_python_cmd(cmd)

    # Also inspect executables invoked inside `sh -c <script>` / `bash -c <script>` wrappers.
    shell_name = Path(cmd[0]).name.lower()
    if shell_name in ("sh", "bash", "dash", "zsh") and len(cmd) >= 3 and cmd[1] == "-c":
        for exe_tok in _extract_shell_command_executables(cmd[2]):
            if shutil.which(exe_tok) or Path(exe_tok).is_file():
                _trace_executable(exe_tok)
                if _looks_like_python_cmd([exe_tok]):
                    needs_python_roots = True

    roots: list[Path] = []
    seen: set[Path] = set()

    def _add_root(path: Path) -> None:
        norm = Path(os.path.normpath(str(path)))
        try:
            resolved = norm.resolve()
        except OSError:
            return
        if resolved in forbidden or not resolved.exists():
            return
        # Keep both the symlinked path (e.g. uv version aliases) and canonical target
        for cand_root in (norm, resolved):
            if cand_root in forbidden or not cand_root.exists():
                continue
            if cand_root not in seen:
                seen.add(cand_root)
                roots.append(cand_root)

    for exe in candidates:
        parent = exe.parent
        prefix = parent.parent if parent.name == "bin" else parent
        try:
            prefix_resolved = prefix.resolve()
        except OSError:
            prefix_resolved = prefix
        if prefix_resolved not in forbidden and prefix.exists():
            _add_root(prefix)
        else:
            _add_root(parent)

    if needs_python_roots:
        for py_root in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix):
            if py_root:
                _add_root(Path(py_root))

    return roots


def _resolve_policy_paths(
    paths: Sequence[str],
    workspace_dir: Path | None,
) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        if "\x00" in raw:
            raise ValueError(f"Sandbox path {raw!r} contains disallowed NUL byte.")
        if not raw or not raw.strip():
            continue
        p = Path(os.path.expanduser(raw.strip()))
        if not p.is_absolute() and workspace_dir is not None:
            p = workspace_dir / p
        try:
            norm = p.resolve()
        except OSError:
            norm = p.absolute()
        if norm not in seen:
            seen.add(norm)
            resolved.append(norm)
    return resolved


def _is_path_under_any(target: Path, roots: Sequence[Path]) -> bool:
    for root in roots:
        if target == root or target.is_relative_to(root):
            return True
    return False


def _resolve_os_sandbox_cwd(
    *,
    raw_cwd: str | None,
    workspace_dir: Path | None,
    effective_fs: str,
    fallback_dir: Path,
    allowed_roots: Sequence[Path],
) -> str:
    if raw_cwd is None:
        if effective_fs == "none" or workspace_dir is None:
            return str(fallback_dir)
        return str(workspace_dir)

    p = Path(os.path.expanduser(raw_cwd))
    if not p.is_absolute():
        base = workspace_dir if workspace_dir is not None else fallback_dir
        p = base / p
    resolved = p.resolve()
    if not _is_path_under_any(resolved, allowed_roots):
        raise PermissionError(
            f"Sandbox cwd '{raw_cwd}' resolves outside permitted sandbox filesystem scope."
        )
    return str(resolved)


def _all_loopback_hosts(allowed_hosts: Sequence[str]) -> bool:
    if not allowed_hosts:
        return False
    for rule in allowed_hosts:
        try:
            host, _ = parse_host_rule(rule)
        except ValueError:
            return False
        if host not in _LOOPBACK_HOSTS:
            return False
    return True


def build_sandbox_env(
    *,
    backend: str,
    policy: SandboxPolicy,
    explicit_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    sandbox_temp_dir: str | None = None,
    inherit_host_env_when_unsandboxed: bool = False,
) -> dict[str, str]:
    """Builds the child environment mapping according to ``backend`` and ``policy``."""
    if backend == "docker":
        env_map: dict[str, str] = {}
        for key in policy.env_passthrough:
            if key in os.environ:
                env_map[key] = os.environ[key]
        if explicit_env:
            env_map.update({str(k): str(v) for k, v in explicit_env.items()})
        if extra_env:
            env_map.update({str(k): str(v) for k, v in extra_env.items()})
        return env_map

    if backend == "host" and inherit_host_env_when_unsandboxed and not policy.explicit:
        env_map = dict(os.environ)
        if explicit_env:
            env_map.update({str(k): str(v) for k, v in explicit_env.items()})
        if extra_env:
            env_map.update({str(k): str(v) for k, v in extra_env.items()})
        return env_map

    if policy.inherit_host_env:
        env_map = dict(os.environ)
    else:
        env_map = {k: os.environ[k] for k in DEFAULT_SANDBOX_SAFE_ENV_KEYS if k in os.environ}
        if sandbox_temp_dir is not None:
            env_map["HOME"] = sandbox_temp_dir
            env_map["TMPDIR"] = sandbox_temp_dir
            env_map["TEMP"] = sandbox_temp_dir
            env_map["TMP"] = sandbox_temp_dir

    for key in policy.env_passthrough:
        if key in os.environ:
            env_map[key] = os.environ[key]
    if explicit_env:
        env_map.update({str(k): str(v) for k, v in explicit_env.items()})
    if extra_env:
        env_map.update({str(k): str(v) for k, v in extra_env.items()})
    return env_map


def build_seatbelt_profile(
    *,
    cmd: Sequence[str],
    workspace_dir: Path | None,
    temp_dir: Path,
    filesystem: str,
    read_paths: Sequence[Path],
    write_paths: Sequence[Path],
    network: str,
    allowed_hosts: Sequence[str],
    proxy_port: int | None = None,
) -> str:
    """Builds a macOS Seatbelt (``sandbox-exec -p``) profile enforcing filesystem & network bounds."""
    lines: list[str] = [
        "(version 1)",
        "(deny default)",
        '(import "system.sb")',
        "(allow process-exec)",
        "(allow process-fork)",
        "(allow signal (target self))",
        "(allow file-read-metadata)",
    ]

    ro_roots: list[Path] = []
    for sys_root in _MACOS_SYSTEM_READ_ROOTS:
        p = Path(sys_root)
        if p.exists():
            ro_roots.append(p)
    ro_roots.extend(_collect_command_runtime_roots(cmd))

    seen_rules: set[str] = set()

    def _emit_path_rule(op: str, path: Path) -> None:
        clause = "literal" if path.is_file() else "subpath"
        rule = f'({op} ({clause} "{_escape_sbpl_str(path)}"))'
        if rule not in seen_rules:
            seen_rules.add(rule)
            lines.append(rule)

    for root in ro_roots:
        _emit_path_rule("allow file-read*", root)

    _emit_path_rule("allow file-read* file-write*", temp_dir)

    if workspace_dir is not None:
        ws_resolved = workspace_dir.resolve()
        if filesystem == "workspace":
            _emit_path_rule("allow file-read* file-write*", ws_resolved)
        elif filesystem == "workspace-ro":
            _emit_path_rule("allow file-read*", ws_resolved)

    for rp in read_paths:
        _emit_path_rule("allow file-read*", rp)
    for wp in write_paths:
        _emit_path_rule("allow file-read* file-write*", wp)

    if network == "none":
        lines.append("(deny network*)")
    elif network == "full":
        lines.append("(allow network*)")
    elif network == "allowlist":
        if proxy_port is not None:
            lines.append(f'(allow network-outbound (remote ip "localhost:{proxy_port}"))')
        else:
            for rule in allowed_hosts:
                _, port = parse_host_rule(rule)
                port_spec = str(port) if port is not None else "*"
                lines.append(f'(allow network-outbound (remote ip "localhost:{port_spec}"))')

    return "\n".join(lines)


def build_bwrap_command(
    *,
    bwrap_bin: str,
    cmd: Sequence[str],
    workspace_dir: Path | None,
    cwd: str,
    filesystem: str,
    read_paths: Sequence[Path],
    write_paths: Sequence[Path],
    network: str,
) -> list[str]:
    """Builds a Linux ``bwrap`` (bubblewrap) invocation enforcing mount and network namespaces."""
    if network == "allowlist":
        raise ValueError(
            "Linux 'bwrap' cannot kernel-enforce per-host 'allowed_hosts' allowlists; "
            "use network='none', network='full', or Docker network policies."
        )

    bwrap_cmd: list[str] = [
        bwrap_bin,
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if network == "none":
        bwrap_cmd.append("--unshare-net")
    bwrap_cmd.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

    ro_binds: list[Path] = [Path(p) for p in _LINUX_SYSTEM_READ_ROOTS if Path(p).exists()]
    if network != "none":
        ro_binds.extend(Path(p) for p in _LINUX_NETWORK_READ_FILES if Path(p).exists())
    ro_binds.extend(_collect_command_runtime_roots(cmd))
    ro_binds.extend(p for p in read_paths if p.exists())

    seen_ro: set[Path] = set()
    for p in ro_binds:
        if p not in seen_ro:
            seen_ro.add(p)
            bwrap_cmd.extend(["--ro-bind", str(p), str(p)])

    if workspace_dir is not None:
        ws_resolved = workspace_dir.resolve()
        if filesystem == "workspace":
            bwrap_cmd.extend(["--bind", str(ws_resolved), str(ws_resolved)])
        elif filesystem == "workspace-ro":
            bwrap_cmd.extend(["--ro-bind", str(ws_resolved), str(ws_resolved)])

    for wp in write_paths:
        if wp.exists():
            bwrap_cmd.extend(["--bind", str(wp), str(wp)])

    bwrap_cmd.extend(["--chdir", cwd, "--", *cmd])
    return bwrap_cmd


def _map_host_path_to_container(
    raw_path: str,
    workspace_dir: Path | None,
    init_workdir: str | None,
) -> str | None:
    if raw_path == "/workspace" or raw_path.startswith("/workspace/"):
        return raw_path
    if isinstance(init_workdir, str):
        norm_init = init_workdir.rstrip("/")
        if norm_init and (raw_path == norm_init or raw_path.startswith(f"{norm_init}/")):
            return raw_path
    if workspace_dir is None:
        return None
    ws_resolved = workspace_dir.resolve()
    cand = Path(raw_path)
    if not cand.is_absolute():
        return None
    try:
        resolved = cand.resolve()
    except OSError:
        resolved = cand.absolute()
    if resolved == ws_resolved:
        return "/workspace"
    if resolved.is_relative_to(ws_resolved):
        return f"/workspace/{resolved.relative_to(ws_resolved).as_posix()}"
    return None


def _get_container_network(container_env: ContainerEnvironment) -> str | None:
    network = getattr(container_env, "network", None)
    if isinstance(network, str) and network.strip():
        return network.strip().lower()
    raw_args = getattr(container_env, "docker_args", ()) or ()
    args = [str(a) for a in raw_args]
    for i, arg in enumerate(args):
        if arg in ("--network", "--net") and i + 1 < len(args):
            val = args[i + 1].strip().lower()
            if val:
                return val
        elif arg.startswith("--network="):
            val = arg.split("=", 1)[1].strip().lower()
            if val:
                return val
        elif arg.startswith("--net="):
            val = arg.split("=", 1)[1].strip().lower()
            if val:
                return val
    return None


def _prepare_docker_command(
    cmd: Sequence[str],
    *,
    policy: SandboxPolicy,
    container_env: ContainerEnvironment,
    workspace_dir: Path | None,
    cwd: str | None,
    effective_fs: str,
    effective_net: str,
    explicit_env: Mapping[str, str] | None,
    extra_env: Mapping[str, str] | None,
) -> PreparedSandboxCommand:
    if effective_net == "allowlist":
        raise ValueError(
            "Docker sandbox backend cannot enforce per-host 'allowed_hosts' allowlists; "
            "use network='none' with '--docker-network none', network='full', or an OS sandbox."
        )
    container_net = _get_container_network(container_env)
    if effective_net == "none" and policy.has_explicit_network and container_net != "none":
        raise ValueError(
            f"Sandbox policy explicitly requires network='none', but the active Docker "
            f"container network is {container_net!r} (restart with --docker-network none)."
        )
    workspace_ro = bool(getattr(container_env, "workspace_read_only", False))
    if policy.has_explicit_filesystem and policy.filesystem in ("none", "workspace-ro"):
        if policy.filesystem == "none" or not workspace_ro:
            raise ValueError(
                f"Docker sandbox backend cannot enforce filesystem={policy.filesystem!r} "
                "because the container mounts '/workspace' read-write."
            )

    exec_id = f"mh_{uuid.uuid4().hex[:12]}"
    init_workdir = getattr(container_env, "init_workdir", None)

    if cwd is None:
        container_cwd = "/tmp" if effective_fs == "none" else "/workspace"
    else:
        mapped_cwd = _map_host_path_to_container(cwd, workspace_dir, init_workdir)
        if mapped_cwd is not None:
            if effective_fs == "none":
                raise PermissionError(
                    f"Sandbox cwd '{cwd}' is not permitted when filesystem='none'."
                )
            container_cwd = mapped_cwd
        elif workspace_dir is not None and not Path(cwd).is_absolute():
            if effective_fs == "none":
                raise PermissionError(
                    f"Sandbox cwd '{cwd}' is not permitted when filesystem='none'."
                )
            resolved_rel = (workspace_dir.resolve() / cwd).resolve()
            if not resolved_rel.is_relative_to(workspace_dir.resolve()):
                raise PermissionError(f"Sandbox cwd '{cwd}' escapes container workspace.")
            rel = resolved_rel.relative_to(workspace_dir.resolve()).as_posix()
            container_cwd = "/workspace" if rel in ("", ".") else f"/workspace/{rel}"
        elif cwd == "/tmp" or cwd.startswith("/tmp/"):
            container_cwd = cwd
        else:
            raise PermissionError(f"Sandbox cwd '{cwd}' escapes container workspace.")

    mapped_cmd = [
        _map_host_path_to_container(arg, workspace_dir, init_workdir) or arg for arg in cmd
    ]

    container_vars = build_sandbox_env(
        backend="docker",
        policy=policy,
        explicit_env=explicit_env,
        extra_env=extra_env,
    )
    container_vars["_MH_EXEC_ID"] = exec_id

    docker_cmd = ["docker", "exec", "-i", "-w", container_cwd]
    for k in container_vars:
        if not k or "=" in k or "\x00" in k:
            raise ValueError(f"Invalid Docker environment variable name {k!r}.")
        docker_cmd.extend(["-e", k])
    docker_cmd.append(container_env.container_name)
    docker_cmd.extend(mapped_cmd)

    docker_host_env = dict(os.environ)
    docker_host_env.update(container_vars)

    return PreparedSandboxCommand(
        backend="docker",
        cmd=docker_cmd,
        env=docker_host_env,
        cwd=None,
        exec_id=exec_id,
        container_env=container_env,
    )


def prepare_sandboxed_command(
    cmd: Sequence[str],
    *,
    backend: str,
    policy: SandboxPolicy,
    env: Any = None,
    cwd: str | None = None,
    explicit_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    extra_read_paths: Sequence[str] = (),
    allow_network_tools: bool = True,
    inherit_host_env_when_unsandboxed: bool = False,
) -> PreparedSandboxCommand:
    """Builds a :class:`PreparedSandboxCommand` enforcing ``policy`` on ``backend``."""
    cmd_list = [str(part) for part in cmd]
    if not cmd_list:
        raise ValueError("Sandboxed command cannot be empty.")

    inner_env = unwrap_inner_env(env)
    workspace_dir: Path | None = (
        inner_env.workspace_dir if isinstance(inner_env, Environment) else None
    )

    read_only = is_read_only_environment(env)
    effective_fs = policy.filesystem
    if read_only and effective_fs == "workspace":
        effective_fs = "workspace-ro"

    if not allow_network_tools:
        effective_net = "none"
    elif policy.network == "inherit":
        effective_net = "full" if backend == "host" else "none"
    else:
        effective_net = policy.network

    if backend == "docker":
        container_env = get_container_env(env)
        if container_env is None or not container_env.is_running:
            raise RuntimeError("Docker container environment is not running.")
        return _prepare_docker_command(
            cmd_list,
            policy=policy,
            container_env=container_env,
            workspace_dir=workspace_dir,
            cwd=cwd,
            effective_fs=effective_fs,
            effective_net=effective_net,
            explicit_env=explicit_env,
            extra_env=extra_env,
        )

    resolved_reads = _resolve_policy_paths([*policy.read_paths, *extra_read_paths], workspace_dir)
    resolved_writes = [] if read_only else _resolve_policy_paths(policy.write_paths, workspace_dir)

    if backend == "host":
        host_env = build_sandbox_env(
            backend="host",
            policy=policy,
            explicit_env=explicit_env,
            extra_env=extra_env,
            inherit_host_env_when_unsandboxed=inherit_host_env_when_unsandboxed,
        )
        host_cwd = cwd
        if host_cwd is None and workspace_dir is not None:
            host_cwd = str(workspace_dir)
        elif (
            host_cwd is not None and workspace_dir is not None and not Path(host_cwd).is_absolute()
        ):
            host_cwd = str((workspace_dir / host_cwd).resolve())
        return PreparedSandboxCommand(
            backend="host",
            cmd=cmd_list,
            env=host_env,
            cwd=host_cwd,
        )

    if backend == "sandbox-exec":
        sb_bin = shutil.which("sandbox-exec")
        if not sb_bin:
            raise RuntimeError("'sandbox-exec' executable not found on host.")
        sb_tmp = Path(tempfile.mkdtemp(prefix="mh_sb_")).resolve()
        proxy: _HostAllowlistProxy | None = None
        merged_extra_env = dict(extra_env or {})
        try:
            allowed_roots: list[Path] = [sb_tmp, *resolved_reads, *resolved_writes]
            if effective_fs != "none" and workspace_dir is not None:
                allowed_roots.append(workspace_dir.resolve())
            effective_cwd = _resolve_os_sandbox_cwd(
                raw_cwd=cwd,
                workspace_dir=workspace_dir,
                effective_fs=effective_fs,
                fallback_dir=sb_tmp,
                allowed_roots=allowed_roots,
            )

            proxy_port: int | None = None
            if effective_net == "allowlist" and not _all_loopback_hosts(policy.allowed_hosts):
                proxy = _HostAllowlistProxy(policy.allowed_hosts)
                proxy.start()
                proxy_port = proxy.port
                proxy_url = f"http://127.0.0.1:{proxy_port}"
                for key in _PROXY_ENV_KEYS:
                    merged_extra_env[key] = proxy_url
                merged_extra_env["NO_PROXY"] = ""
                merged_extra_env["no_proxy"] = ""

            profile = build_seatbelt_profile(
                cmd=cmd_list,
                workspace_dir=workspace_dir,
                temp_dir=sb_tmp,
                filesystem=effective_fs,
                read_paths=resolved_reads,
                write_paths=resolved_writes,
                network=effective_net,
                allowed_hosts=policy.allowed_hosts,
                proxy_port=proxy_port,
            )
            proc_env = build_sandbox_env(
                backend="sandbox-exec",
                policy=policy,
                explicit_env=explicit_env,
                extra_env=merged_extra_env,
                sandbox_temp_dir=str(sb_tmp),
            )
            return PreparedSandboxCommand(
                backend="sandbox-exec",
                cmd=[sb_bin, "-p", profile, *cmd_list],
                env=proc_env,
                cwd=effective_cwd,
                _temp_dir=sb_tmp,
                _proxy=proxy,
            )
        except Exception:
            if proxy is not None:
                proxy.close()
            shutil.rmtree(sb_tmp, ignore_errors=True)
            raise

    if backend == "bwrap":
        bwrap_bin = shutil.which("bwrap")
        if not bwrap_bin:
            raise RuntimeError("'bwrap' executable not found on host.")
        allowed_roots = [Path("/tmp"), *resolved_reads, *resolved_writes]
        if effective_fs != "none" and workspace_dir is not None:
            allowed_roots.append(workspace_dir.resolve())
        effective_cwd = _resolve_os_sandbox_cwd(
            raw_cwd=cwd,
            workspace_dir=workspace_dir,
            effective_fs=effective_fs,
            fallback_dir=Path("/tmp"),
            allowed_roots=allowed_roots,
        )
        bwrap_cmd = build_bwrap_command(
            bwrap_bin=bwrap_bin,
            cmd=cmd_list,
            workspace_dir=workspace_dir,
            cwd=effective_cwd,
            filesystem=effective_fs,
            read_paths=resolved_reads,
            write_paths=resolved_writes,
            network=effective_net,
        )
        proc_env = build_sandbox_env(
            backend="bwrap",
            policy=policy,
            explicit_env=explicit_env,
            extra_env=extra_env,
            sandbox_temp_dir="/tmp",
        )
        return PreparedSandboxCommand(
            backend="bwrap",
            cmd=bwrap_cmd,
            env=proc_env,
            cwd=None,
        )

    raise ValueError(f"Unsupported sandbox backend: {backend!r}")
