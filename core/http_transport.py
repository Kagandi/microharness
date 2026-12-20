"""Zero-dependency cancellable HTTP/HTTPS transport built on stdlib ``http.client``.

Provides a drop-in request opener compatible with ``urllib.request.Request`` and
``urllib.error.HTTPError`` / ``URLError`` that polls a cooperative ``cancel_probe``
across every blocking network phase (DNS resolution, TCP connect, HTTP proxy
``CONNECT`` tunnel, TLS handshake, request upload, HTTP status/header wait / TTFB,
response body reads, and SSE line iteration).
"""

from __future__ import annotations

import base64
import errno
import http.client
import io
import os
import selectors
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

from core.defaults import load_defaults
from core.protocols import ModelCancelledError

_DEFAULTS = load_defaults()
DEFAULT_CANCEL_POLL_INTERVAL_S: float = float(_DEFAULTS["cancel_poll_interval"])
DEFAULT_HTTP_MAX_REDIRECTS: int = int(_DEFAULTS["http_max_redirects"])
DEFAULT_HTTP_READ_CHUNK_BYTES: int = int(_DEFAULTS["http_read_chunk_bytes"])

# Captured at import time so HttpChatModel can detect when tests monkeypatch
# urllib.request.urlopen and preserve backwards-compatible mock interception.
STDLIB_URLOPEN = urllib.request.urlopen

_DEFAULT_USER_AGENT = f"Python-urllib/{sys.version_info.major}.{sys.version_info.minor}"
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_CROSS_ORIGIN_STRIP_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "cookie2",
        "set-cookie",
        "host",
    }
)
_CROSS_ORIGIN_STRIP_PREFIXES: tuple[str, ...] = ("x-amz-", "x-aws-", "aws-")
_CROSS_ORIGIN_STRIP_SUBSTRINGS: tuple[str, ...] = (
    "auth",
    "key",
    "token",
    "secret",
    "credential",
    "cookie",
    "password",
    "passwd",
)
_CONNECT_IN_PROGRESS_ERRNOS: frozenset[int] = frozenset(
    code
    for code in (
        getattr(errno, "EINPROGRESS", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EALREADY", None),
        getattr(errno, "WSAEWOULDBLOCK", None),
        getattr(errno, "WSAEINPROGRESS", None),
        getattr(errno, "WSAEALREADY", None),
    )
    if code is not None
)


def _is_sensitive_header(name: str) -> bool:
    """Returns True for credential, session, or host headers that must not cross origins."""
    lower = name.lower()
    if lower in _CROSS_ORIGIN_STRIP_HEADERS:
        return True
    if lower.startswith(_CROSS_ORIGIN_STRIP_PREFIXES):
        return True
    return any(sub in lower for sub in _CROSS_ORIGIN_STRIP_SUBSTRINGS)


def _parse_url_port(parsed: urllib.parse.SplitResult, default_port: int) -> int:
    """Extracts a validated TCP port from a parsed URL, wrapping malformed values as ``URLError``."""
    try:
        port = parsed.port
    except ValueError as exc:
        raise urllib.error.URLError(exc) from exc
    return port if port is not None else default_port


def _probe_cancelled(cancel_probe: Callable[[], bool] | None) -> bool:
    if cancel_probe is None:
        return False
    try:
        return bool(cancel_probe())
    except Exception:
        return False


def _remaining_seconds(op_deadline: float, wall_deadline: float | None) -> float:
    remaining = op_deadline - time.monotonic()
    if wall_deadline is not None:
        remaining = min(remaining, wall_deadline - time.time())
    return remaining


def _resolve_addresses(
    host: str,
    port: int,
    *,
    cancel_probe: Callable[[], bool] | None,
    op_deadline: float,
    wall_deadline: float | None,
    poll_interval: float,
) -> list[tuple[Any, Any, int, str, Any]]:
    """Resolves ``(host, port)`` with cooperative cancellation support."""
    if _probe_cancelled(cancel_probe):
        raise ModelCancelledError("Cancelled by user before DNS resolution.")

    # Fast path for IP literals (no network DNS lookup).
    try:
        return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM, 0, socket.AI_NUMERICHOST)
    except OSError:
        pass

    if cancel_probe is None:
        try:
            return socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except OSError as exc:
            raise urllib.error.URLError(exc) from exc

    done = threading.Event()
    result_box: list[list[tuple[Any, Any, int, str, Any]]] = []
    error_box: list[BaseException] = []

    def _lookup() -> None:
        try:
            result_box.append(socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM))
        except BaseException as exc:
            error_box.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=_lookup, daemon=True)
    worker.start()

    while not done.is_set():
        if _probe_cancelled(cancel_probe):
            raise ModelCancelledError("Cancelled by user during DNS resolution.")
        remaining = _remaining_seconds(op_deadline, wall_deadline)
        if remaining <= 0:
            raise TimeoutError(f"HTTP request timed out resolving host {host!r}")
        done.wait(timeout=min(poll_interval, remaining))

    if error_box:
        exc = error_box[0]
        if isinstance(exc, OSError):
            raise urllib.error.URLError(exc) from exc
        raise exc
    return result_box[0]


def _wait_raw_socket(
    sock: socket.socket,
    events: int,
    *,
    cancel_probe: Callable[[], bool] | None,
    op_deadline: float,
    wall_deadline: float | None,
    poll_interval: float,
    context: str,
) -> None:
    """Waits on ``sock`` for ``events`` using ``selectors``, polling ``cancel_probe``."""
    with selectors.DefaultSelector() as sel:
        sel.register(sock, events)
        while True:
            if _probe_cancelled(cancel_probe):
                raise ModelCancelledError(f"Cancelled by user {context}.")
            remaining = _remaining_seconds(op_deadline, wall_deadline)
            if remaining <= 0:
                raise TimeoutError(f"HTTP request timed out {context}")
            wait_s = min(poll_interval, remaining) if cancel_probe is not None else remaining
            ready = sel.select(timeout=max(0.0, wait_s))
            if ready:
                if _probe_cancelled(cancel_probe):
                    raise ModelCancelledError(f"Cancelled by user {context}.")
                return


def _connect_socket(
    host: str,
    port: int,
    *,
    timeout: float,
    wall_deadline: float | None,
    cancel_probe: Callable[[], bool] | None,
    poll_interval: float,
) -> socket.socket:
    """Establishes a non-blocking TCP connection with cancellable connect polling."""
    op_deadline = time.monotonic() + max(0.0, timeout)
    infos = _resolve_addresses(
        host,
        port,
        cancel_probe=cancel_probe,
        op_deadline=op_deadline,
        wall_deadline=wall_deadline,
        poll_interval=poll_interval,
    )
    if not infos:
        raise urllib.error.URLError(OSError(f"getaddrinfo returned an empty list for {host!r}"))

    last_err: BaseException | None = None
    for af, socktype, proto, _canonname, sa in infos:
        if _probe_cancelled(cancel_probe):
            raise ModelCancelledError("Cancelled by user before TCP connect.")
        remaining = _remaining_seconds(op_deadline, wall_deadline)
        if remaining <= 0:
            raise TimeoutError(f"HTTP request timed out connecting to {host}:{port}")

        sock: socket.socket | None = None
        connected = False
        try:
            sock = socket.socket(af, socktype, proto)
            sock.setblocking(False)
            err = sock.connect_ex(sa)
            if err in _CONNECT_IN_PROGRESS_ERRNOS:
                _wait_raw_socket(
                    sock,
                    selectors.EVENT_WRITE,
                    cancel_probe=cancel_probe,
                    op_deadline=op_deadline,
                    wall_deadline=wall_deadline,
                    poll_interval=poll_interval,
                    context=f"while connecting to {host}:{port}",
                )
                so_err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                if so_err != 0:
                    raise OSError(so_err, os.strerror(so_err))
            elif err != 0:
                raise OSError(err, os.strerror(err))
            connected = True
            return sock
        except (ModelCancelledError, KeyboardInterrupt):
            raise
        except TimeoutError as exc:
            last_err = exc
            if _remaining_seconds(op_deadline, wall_deadline) <= 0:
                raise
        except OSError as exc:
            last_err = exc
        finally:
            if not connected and sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    if isinstance(last_err, TimeoutError):
        raise last_err
    if last_err is not None:
        raise urllib.error.URLError(last_err) from last_err
    raise urllib.error.URLError(OSError(f"Could not connect to {host}:{port}"))


def _default_ssl_context() -> ssl.SSLContext:
    """Builds a default TLS client context enforcing TLS 1.2 or newer."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _wrap_tls_socket(
    raw_sock: socket.socket,
    *,
    server_hostname: str,
    timeout: float,
    wall_deadline: float | None,
    cancel_probe: Callable[[], bool] | None,
    poll_interval: float,
    ssl_context: ssl.SSLContext | None = None,
) -> ssl.SSLSocket:
    """Wraps ``raw_sock`` with TLS and performs a non-blocking cancellable handshake."""
    ctx = ssl_context or _default_ssl_context()
    op_deadline = time.monotonic() + max(0.0, timeout)
    ssl_sock: ssl.SSLSocket | None = None
    succeeded = False
    try:
        ssl_sock = ctx.wrap_socket(
            raw_sock,
            server_hostname=server_hostname,
            do_handshake_on_connect=False,
        )
        ssl_sock.setblocking(False)
        while True:
            if _probe_cancelled(cancel_probe):
                raise ModelCancelledError("Cancelled by user during TLS handshake.")
            remaining = _remaining_seconds(op_deadline, wall_deadline)
            if remaining <= 0:
                raise TimeoutError(f"TLS handshake timed out for {server_hostname}")
            try:
                ssl_sock.do_handshake()
                succeeded = True
                return ssl_sock
            except ssl.SSLWantReadError:
                _wait_raw_socket(
                    ssl_sock,
                    selectors.EVENT_READ,
                    cancel_probe=cancel_probe,
                    op_deadline=op_deadline,
                    wall_deadline=wall_deadline,
                    poll_interval=poll_interval,
                    context="during TLS handshake",
                )
            except ssl.SSLWantWriteError:
                _wait_raw_socket(
                    ssl_sock,
                    selectors.EVENT_WRITE,
                    cancel_probe=cancel_probe,
                    op_deadline=op_deadline,
                    wall_deadline=wall_deadline,
                    poll_interval=poll_interval,
                    context="during TLS handshake",
                )
    except (ModelCancelledError, TimeoutError):
        raise
    except OSError as exc:
        raise urllib.error.URLError(exc) from exc
    finally:
        if not succeeded:
            target: socket.socket = ssl_sock if ssl_sock is not None else raw_sock
            try:
                target.close()
            except OSError:
                pass


class _CancellableRawIO(io.RawIOBase):
    """RawIOBase adapter backed by a cancellable socket wrapper for ``http.client.HTTPResponse``."""

    def __init__(self, csock: _CancellableSocket | _TLSTunnelSocket):
        super().__init__()
        self._csock = csock

    def readable(self) -> bool:
        return True

    def readinto(self, b: Any) -> int:
        if self.closed:
            return 0
        return self._csock.recv_into(b)

    def close(self) -> None:
        if not self.closed:
            super().close()
            self._csock._release_io_ref()


class _CancellableSocket:
    """Non-blocking socket wrapper presenting a blocking-style interface to ``http.client``.

    Tracks ``_io_refs`` created by :meth:`makefile` just like CPython's
    ``socket.socket``, because ``http.client.HTTPConnection.getresponse()`` calls
    ``conn.close()`` immediately when ``will_close`` is true while ``HTTPResponse``
    still owns the ``makefile()`` reader.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        timeout: float,
        wall_deadline: float | None,
        cancel_probe: Callable[[], bool] | None,
        poll_interval: float,
        read_chunk_bytes: int = DEFAULT_HTTP_READ_CHUNK_BYTES,
    ):
        self._sock: socket.socket | None = sock
        self._timeout = max(0.0, float(timeout))
        self._wall_deadline = wall_deadline
        self._cancel_probe = cancel_probe
        self._poll_interval = max(0.005, float(poll_interval))
        self._read_chunk_bytes = max(1024, int(read_chunk_bytes))
        self._selector: selectors.BaseSelector | None = None
        self._selector_events: int = 0
        self._io_refs: int = 0
        self._close_requested: bool = False
        self._closed: bool = False
        sock.setblocking(False)

    def _ensure_selector(self, events: int) -> selectors.BaseSelector:
        sock = self._sock
        if sock is None or sock.fileno() < 0:
            raise OSError("Socket is closed")
        if self._selector is None:
            self._selector = selectors.DefaultSelector()
            self._selector.register(sock, events)
            self._selector_events = events
        elif self._selector_events != events:
            self._selector.modify(sock, events)
            self._selector_events = events
        return self._selector

    def _close_selector(self) -> None:
        if self._selector is not None:
            try:
                self._selector.close()
            except Exception:
                pass
            self._selector = None
            self._selector_events = 0

    def _check_cancelled(self, context: str) -> None:
        if _probe_cancelled(self._cancel_probe):
            self.force_close()
            raise ModelCancelledError(f"Cancelled by user {context}.")

    def _wait_ready(self, events: int, op_deadline: float, context: str) -> None:
        while True:
            self._check_cancelled(context)
            remaining = _remaining_seconds(op_deadline, self._wall_deadline)
            if remaining <= 0:
                self.force_close()
                raise TimeoutError(f"HTTP request timed out {context}")
            sel = self._ensure_selector(events)
            wait_s = (
                min(self._poll_interval, remaining) if self._cancel_probe is not None else remaining
            )
            ready = sel.select(timeout=max(0.0, wait_s))
            if ready:
                self._check_cancelled(context)
                return

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        sock = self._sock
        if self._closed or sock is None:
            raise OSError("Socket is closed")
        view = memoryview(data).cast("B")
        total = len(view)
        offset = 0
        op_deadline = time.monotonic() + self._timeout
        while offset < total:
            self._check_cancelled("while sending HTTP request")
            try:
                sent = sock.send(view[offset:])
            except (BlockingIOError, ssl.SSLWantWriteError):
                self._wait_ready(selectors.EVENT_WRITE, op_deadline, "while sending HTTP request")
                continue
            except ssl.SSLWantReadError:
                self._wait_ready(selectors.EVENT_READ, op_deadline, "while sending HTTP request")
                continue
            if sent == 0:
                raise ConnectionResetError("Socket connection broken during send")
            offset += sent
            op_deadline = time.monotonic() + self._timeout

    def recv_into(self, buf: Any) -> int:
        sock = self._sock
        if self._closed or sock is None:
            return 0
        op_deadline = time.monotonic() + self._timeout
        while True:
            self._check_cancelled("while waiting for HTTP response")
            try:
                return sock.recv_into(buf)
            except (BlockingIOError, ssl.SSLWantReadError):
                self._wait_ready(
                    selectors.EVENT_READ, op_deadline, "while waiting for HTTP response"
                )
            except ssl.SSLWantWriteError:
                self._wait_ready(
                    selectors.EVENT_WRITE, op_deadline, "while waiting for HTTP response"
                )

    def recv(self, bufsize: int) -> bytes:
        buf = bytearray(max(1, bufsize))
        n = self.recv_into(buf)
        return bytes(buf[:n])

    def makefile(self, mode: str = "r", buffering: int | None = None, *_args: Any, **_kwargs: Any):
        if "r" not in mode:
            raise ValueError(f"Unsupported socket makefile mode: {mode!r}")
        self._io_refs += 1
        raw = _CancellableRawIO(self)
        buf_size = (
            self._read_chunk_bytes
            if (buffering is None or buffering < 0)
            else max(1, int(buffering))
        )
        return io.BufferedReader(raw, buffer_size=buf_size)

    def _release_io_ref(self) -> None:
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._io_refs <= 0 and self._close_requested:
            self.force_close()

    def settimeout(self, timeout: float | None) -> None:
        if timeout is not None:
            self._timeout = max(0.0, float(timeout))

    def gettimeout(self) -> float:
        return self._timeout

    def fileno(self) -> int:
        if self._sock is None:
            return -1
        return self._sock.fileno()

    def detach_raw_socket(self) -> socket.socket:
        """Detaches and returns the raw socket without closing it (used for TLS upgrade)."""
        self._close_selector()
        sock = self._sock
        if sock is None:
            raise OSError("Socket already closed")
        self._sock = None
        return sock

    def force_close(self) -> None:
        """Unconditionally closes the selector and underlying socket immediately."""
        if self._closed:
            return
        self._closed = True
        self._close_requested = True
        self._close_selector()
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        """Marks the socket closed; defers OS close while ``makefile()`` readers remain open."""
        self._close_requested = True
        if self._io_refs <= 0:
            self.force_close()


class _TLSTunnelSocket:
    """TLS-in-TLS socket wrapper using stdlib ``ssl.MemoryBIO`` over an outer ``_CancellableSocket``.

    Used when connecting to an ``https://`` target through an ``https://`` proxy so the
    inner TLS session never detaches or corrupts the outer proxy TLS socket.
    """

    def __init__(
        self,
        outer: _CancellableSocket,
        *,
        server_hostname: str,
        timeout: float,
        wall_deadline: float | None,
        cancel_probe: Callable[[], bool] | None,
        read_chunk_bytes: int = DEFAULT_HTTP_READ_CHUNK_BYTES,
        ssl_context: ssl.SSLContext | None = None,
    ):
        self._outer = outer
        self._server_hostname = server_hostname
        self._timeout = max(0.0, float(timeout))
        self._wall_deadline = wall_deadline
        self._cancel_probe = cancel_probe
        self._read_chunk_bytes = max(1024, int(read_chunk_bytes))
        self._incoming = ssl.MemoryBIO()
        self._outgoing = ssl.MemoryBIO()
        ctx = ssl_context or _default_ssl_context()
        self._sslobj = ctx.wrap_bio(
            self._incoming,
            self._outgoing,
            server_hostname=server_hostname,
        )
        self._io_refs: int = 0
        self._close_requested: bool = False
        self._closed: bool = False
        self._outer.settimeout(self._timeout)

    def _flush_outgoing(self) -> None:
        data = self._outgoing.read()
        if data:
            self._outer.sendall(data)

    def _fill_incoming(self) -> None:
        chunk = self._outer.recv(self._read_chunk_bytes)
        if not chunk:
            self._incoming.write_eof()
        else:
            self._incoming.write(chunk)

    def do_handshake(self) -> None:
        op_deadline = time.monotonic() + self._timeout
        while True:
            if _probe_cancelled(self._cancel_probe):
                self.force_close()
                raise ModelCancelledError("Cancelled by user during TLS handshake.")
            remaining = _remaining_seconds(op_deadline, self._wall_deadline)
            if remaining <= 0:
                self.force_close()
                raise TimeoutError(f"TLS handshake timed out for {self._server_hostname}")
            try:
                self._sslobj.do_handshake()
                self._flush_outgoing()
                self._outer.settimeout(self._timeout)
                return
            except ssl.SSLWantReadError:
                try:
                    self._outer.settimeout(max(0.0, remaining))
                    self._flush_outgoing()
                    self._fill_incoming()
                except (ModelCancelledError, TimeoutError):
                    self.force_close()
                    raise
                except OSError as exc:
                    self.force_close()
                    raise urllib.error.URLError(exc) from exc
            except ssl.SSLWantWriteError:
                try:
                    self._outer.settimeout(max(0.0, remaining))
                    self._flush_outgoing()
                except (ModelCancelledError, TimeoutError):
                    self.force_close()
                    raise
                except OSError as exc:
                    self.force_close()
                    raise urllib.error.URLError(exc) from exc
            except (ModelCancelledError, TimeoutError):
                self.force_close()
                raise
            except OSError as exc:
                self.force_close()
                raise urllib.error.URLError(exc) from exc

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        if self._closed:
            raise OSError("Socket is closed")
        view = memoryview(data).cast("B")
        total = len(view)
        offset = 0
        while offset < total:
            self._outer._check_cancelled("while sending HTTP request")
            try:
                sent = self._sslobj.write(view[offset:])
                offset += sent
                self._flush_outgoing()
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                self._fill_incoming()
            except ssl.SSLWantWriteError:
                self._flush_outgoing()

    def recv_into(self, buf: Any) -> int:
        if self._closed:
            return 0
        view = memoryview(buf).cast("B")
        if len(view) == 0:
            return 0
        while True:
            self._outer._check_cancelled("while waiting for HTTP response")
            try:
                result: int | bytes = self._sslobj.read(len(view), view)
                if isinstance(result, bytes):
                    n = len(result)
                    view[:n] = result
                    return n
                return result
            except ssl.SSLZeroReturnError:
                return 0
            except ssl.SSLEOFError:
                return 0
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                self._fill_incoming()
            except ssl.SSLWantWriteError:
                self._flush_outgoing()

    def recv(self, bufsize: int) -> bytes:
        buf = bytearray(max(1, bufsize))
        n = self.recv_into(buf)
        return bytes(buf[:n])

    def makefile(self, mode: str = "r", buffering: int | None = None, *_args: Any, **_kwargs: Any):
        if "r" not in mode:
            raise ValueError(f"Unsupported socket makefile mode: {mode!r}")
        self._io_refs += 1
        raw = _CancellableRawIO(self)
        buf_size = (
            self._read_chunk_bytes
            if (buffering is None or buffering < 0)
            else max(1, int(buffering))
        )
        return io.BufferedReader(raw, buffer_size=buf_size)

    def _release_io_ref(self) -> None:
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._io_refs <= 0 and self._close_requested:
            self.force_close()

    def settimeout(self, timeout: float | None) -> None:
        if timeout is not None:
            self._timeout = max(0.0, float(timeout))
            self._outer.settimeout(self._timeout)

    def gettimeout(self) -> float:
        return self._timeout

    def fileno(self) -> int:
        return self._outer.fileno()

    def force_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_requested = True
        self._outer.force_close()

    def close(self) -> None:
        self._close_requested = True
        if self._io_refs <= 0:
            self.force_close()


def _format_authority(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _establish_proxy_tunnel(
    csock: _CancellableSocket,
    *,
    target_host: str,
    target_port: int,
    proxy_auth_header: str | None,
) -> None:
    """Performs a cancellable HTTP ``CONNECT`` handshake over ``csock`` without over-reading."""
    authority = _format_authority(target_host, target_port)
    lines = [
        f"CONNECT {authority} HTTP/1.1",
        f"Host: {authority}",
    ]
    if proxy_auth_header:
        lines.append(f"Proxy-Authorization: {proxy_auth_header}")
    lines.append("")
    lines.append("")
    csock.sendall("\r\n".join(lines).encode("latin-1"))

    # Read byte-by-byte until CRLFCRLF (or LFLF) so we never over-read post-tunnel bytes.
    header_buf = bytearray()
    max_header_bytes = 65536
    while True:
        chunk = csock.recv(1)
        if not chunk:
            raise urllib.error.URLError(OSError("Proxy closed connection during CONNECT handshake"))
        header_buf.extend(chunk)
        if header_buf.endswith(b"\r\n\r\n") or header_buf.endswith(b"\n\n"):
            break
        if len(header_buf) > max_header_bytes:
            raise urllib.error.URLError(OSError("Proxy CONNECT response headers exceeded limit"))

    status_line = header_buf.split(b"\n", 1)[0].strip().decode("latin-1", errors="replace")
    parts = status_line.split(None, 2)
    if len(parts) < 2:
        raise urllib.error.URLError(OSError(f"Malformed proxy CONNECT response: {status_line!r}"))
    try:
        status_code = int(parts[1])
    except ValueError as exc:
        raise urllib.error.URLError(
            OSError(f"Malformed proxy CONNECT status: {status_line!r}")
        ) from exc
    if status_code != 200:
        reason = parts[2] if len(parts) >= 3 else ""
        raise urllib.error.URLError(
            OSError(f"Proxy tunnel connection failed: {status_code} {reason}".strip())
        )


def _proxy_bypass_env(host: str, port: int, proxies: dict[str, str]) -> bool:
    """Checks ``NO_PROXY`` / ``no_proxy`` rules from ``proxies`` against ``host[:port]``."""
    no_proxy = proxies.get("no")
    if not no_proxy:
        return False
    host_lower = host.strip("[]").lower()
    host_port_lower = _format_authority(host_lower, port)
    for raw_entry in no_proxy.split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if entry.startswith("*."):
            entry = entry[2:]
        entry = entry.lstrip(".")
        if entry.startswith("[") and entry.endswith("]"):
            entry = entry[1:-1]
        if not entry:
            continue
        if host_lower == entry or host_port_lower == entry:
            return True
        suffix = f".{entry}"
        if host_lower.endswith(suffix) or host_port_lower.endswith(suffix):
            return True
    return False


def _select_proxy(scheme: str, host: str, port: int) -> tuple[str, str, int, str | None] | None:
    """Resolves active proxy ``(proxy_scheme, proxy_host, proxy_port, auth_header)`` if any."""
    env_proxies = urllib.request.getproxies_environment()
    proxies = env_proxies if env_proxies else urllib.request.getproxies()
    if not proxies:
        return None

    proxy_url = proxies.get(scheme) or proxies.get("all")
    if not proxy_url:
        return None

    host_port = _format_authority(host, port)
    if _proxy_bypass_env(host, port, proxies):
        return None
    if not env_proxies and urllib.request.proxy_bypass(host_port):
        return None

    parsed = urllib.parse.urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    proxy_scheme = (parsed.scheme or "http").lower()
    if proxy_scheme not in ("http", "https"):
        raise urllib.error.URLError(OSError(f"Unsupported proxy scheme {proxy_scheme!r}"))
    proxy_host = parsed.hostname
    if not proxy_host:
        raise urllib.error.URLError(OSError(f"Malformed proxy URL: {proxy_url!r}"))
    proxy_port = _parse_url_port(parsed, 443 if proxy_scheme == "https" else 80)

    auth_header: str | None = None
    if parsed.username is not None or parsed.password is not None:
        user = urllib.parse.unquote(parsed.username or "")
        password = urllib.parse.unquote(parsed.password or "")
        token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
        auth_header = f"Basic {token}"

    return proxy_scheme, proxy_host, proxy_port, auth_header


class _CancellableHTTPConnection(http.client.HTTPConnection):
    """``http.client.HTTPConnection`` backed by a cancellable non-blocking socket."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        use_tls: bool,
        timeout: float,
        wall_deadline: float | None,
        cancel_probe: Callable[[], bool] | None,
        poll_interval: float,
        read_chunk_bytes: int,
        proxy: tuple[str, str, int, str | None] | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ):
        super().__init__(host=host, port=port, timeout=timeout)
        self._use_tls = use_tls
        self._op_timeout = max(0.0, float(timeout))
        self._wall_deadline = wall_deadline
        self._cancel_probe = cancel_probe
        self._poll_interval = poll_interval
        self._read_chunk_bytes = read_chunk_bytes
        self._proxy = proxy
        self._ssl_context = ssl_context

    def connect(self) -> None:
        if self._proxy is not None:
            proxy_scheme, proxy_host, proxy_port, proxy_auth = self._proxy
            raw_sock = _connect_socket(
                proxy_host,
                proxy_port,
                timeout=self._op_timeout,
                wall_deadline=self._wall_deadline,
                cancel_probe=self._cancel_probe,
                poll_interval=self._poll_interval,
            )
            if proxy_scheme == "https":
                raw_sock = _wrap_tls_socket(
                    raw_sock,
                    server_hostname=proxy_host,
                    timeout=self._op_timeout,
                    wall_deadline=self._wall_deadline,
                    cancel_probe=self._cancel_probe,
                    poll_interval=self._poll_interval,
                    ssl_context=self._ssl_context,
                )
            if self._use_tls:
                try:
                    tunnel_sock = _CancellableSocket(
                        raw_sock,
                        timeout=self._op_timeout,
                        wall_deadline=self._wall_deadline,
                        cancel_probe=self._cancel_probe,
                        poll_interval=self._poll_interval,
                        read_chunk_bytes=self._read_chunk_bytes,
                    )
                except BaseException:
                    try:
                        raw_sock.close()
                    except OSError:
                        pass
                    raise
                try:
                    _establish_proxy_tunnel(
                        tunnel_sock,
                        target_host=self.host,
                        target_port=self.port,
                        proxy_auth_header=proxy_auth,
                    )
                except BaseException:
                    tunnel_sock.force_close()
                    raise
                if proxy_scheme == "https":
                    # Layer inner TLS via MemoryBIO so the outer proxy SSLSocket stays intact.
                    try:
                        inner_tls = _TLSTunnelSocket(
                            tunnel_sock,
                            server_hostname=self.host,
                            timeout=self._op_timeout,
                            wall_deadline=self._wall_deadline,
                            cancel_probe=self._cancel_probe,
                            read_chunk_bytes=self._read_chunk_bytes,
                            ssl_context=self._ssl_context,
                        )
                    except BaseException:
                        tunnel_sock.force_close()
                        raise
                    try:
                        inner_tls.do_handshake()
                    except BaseException:
                        inner_tls.force_close()
                        raise
                    self.sock = inner_tls  # type: ignore[assignment]
                    return
                upgraded_raw = tunnel_sock.detach_raw_socket()
                tls_sock = _wrap_tls_socket(
                    upgraded_raw,
                    server_hostname=self.host,
                    timeout=self._op_timeout,
                    wall_deadline=self._wall_deadline,
                    cancel_probe=self._cancel_probe,
                    poll_interval=self._poll_interval,
                    ssl_context=self._ssl_context,
                )
                try:
                    self.sock = _CancellableSocket(  # type: ignore[assignment]
                        tls_sock,
                        timeout=self._op_timeout,
                        wall_deadline=self._wall_deadline,
                        cancel_probe=self._cancel_probe,
                        poll_interval=self._poll_interval,
                        read_chunk_bytes=self._read_chunk_bytes,
                    )
                except BaseException:
                    try:
                        tls_sock.close()
                    except OSError:
                        pass
                    raise
                return

            try:
                self.sock = _CancellableSocket(  # type: ignore[assignment]
                    raw_sock,
                    timeout=self._op_timeout,
                    wall_deadline=self._wall_deadline,
                    cancel_probe=self._cancel_probe,
                    poll_interval=self._poll_interval,
                    read_chunk_bytes=self._read_chunk_bytes,
                )
            except BaseException:
                try:
                    raw_sock.close()
                except OSError:
                    pass
                raise
            return

        raw_sock = _connect_socket(
            self.host,
            self.port,
            timeout=self._op_timeout,
            wall_deadline=self._wall_deadline,
            cancel_probe=self._cancel_probe,
            poll_interval=self._poll_interval,
        )
        if self._use_tls:
            raw_sock = _wrap_tls_socket(
                raw_sock,
                server_hostname=self.host,
                timeout=self._op_timeout,
                wall_deadline=self._wall_deadline,
                cancel_probe=self._cancel_probe,
                poll_interval=self._poll_interval,
                ssl_context=self._ssl_context,
            )
        try:
            self.sock = _CancellableSocket(  # type: ignore[assignment]
                raw_sock,
                timeout=self._op_timeout,
                wall_deadline=self._wall_deadline,
                cancel_probe=self._cancel_probe,
                poll_interval=self._poll_interval,
                read_chunk_bytes=self._read_chunk_bytes,
            )
        except BaseException:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


class CancellableHTTPResponse:
    """Context-managed HTTP response wrapper compatible with ``urllib.request.urlopen``."""

    def __init__(
        self,
        conn: http.client.HTTPConnection,
        resp: http.client.HTTPResponse,
        url: str,
    ):
        self._conn = conn
        self._resp = resp
        self.url = url
        self.status = resp.status
        self.reason = resp.reason
        self.headers = resp.headers
        self._closed = False

    def read(self, amt: int | None = None) -> bytes:
        return self._resp.read(amt)

    def readline(self, limit: int = -1) -> bytes:
        return self._resp.readline(limit)

    def __iter__(self) -> Iterator[bytes]:
        while True:
            line = self._resp.readline()
            if not line:
                return
            yield line

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._resp.close()
        except Exception:
            pass
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> CancellableHTTPResponse:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _request_headers_dict(request: urllib.request.Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.header_items():
        headers[key] = value
    return headers


def _send_single_request(
    *,
    url: str,
    method: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    wall_deadline: float | None,
    cancel_probe: Callable[[], bool] | None,
    poll_interval: float,
    read_chunk_bytes: int,
    ssl_context: ssl.SSLContext | None,
) -> tuple[_CancellableHTTPConnection, http.client.HTTPResponse]:
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise urllib.error.URLError(OSError(f"Unsupported URL scheme: {scheme!r}"))
    host = parsed.hostname
    if not host:
        raise urllib.error.URLError(OSError(f"URL missing host: {url!r}"))
    use_tls = scheme == "https"
    default_port = 443 if use_tls else 80
    port = _parse_url_port(parsed, default_port)

    proxy = _select_proxy(scheme, host, port)
    path_target = parsed.path or "/"
    if parsed.query:
        path_target = f"{path_target}?{parsed.query}"

    request_target = path_target
    wire_headers = dict(headers)
    if proxy is not None and not use_tls:
        # Plain HTTP over proxy uses absolute-form request-target.
        authority = _format_authority(host, port) if port != default_port else host
        if ":" in host and port == default_port and not host.startswith("["):
            authority = f"[{host}]"
        request_target = f"http://{authority}{path_target}"
        if proxy[3]:
            existing_lower = {k.lower() for k in wire_headers}
            if "proxy-authorization" not in existing_lower:
                wire_headers["Proxy-Authorization"] = proxy[3]

    lower_keys = {k.lower() for k in wire_headers}
    if "user-agent" not in lower_keys:
        wire_headers["User-Agent"] = _DEFAULT_USER_AGENT
    if "connection" not in lower_keys:
        wire_headers["Connection"] = "close"

    conn = _CancellableHTTPConnection(
        host=host,
        port=port,
        use_tls=use_tls,
        timeout=timeout,
        wall_deadline=wall_deadline,
        cancel_probe=cancel_probe,
        poll_interval=poll_interval,
        read_chunk_bytes=read_chunk_bytes,
        proxy=proxy,
        ssl_context=ssl_context,
    )
    try:
        conn.putrequest(
            method,
            request_target,
            skip_host="host" in lower_keys,
            skip_accept_encoding="accept-encoding" in lower_keys,
        )
        for key, value in wire_headers.items():
            conn.putheader(key, value)
        if body is not None and "content-length" not in lower_keys:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(message_body=body)
        resp = conn.getresponse()
        return conn, resp
    except (ModelCancelledError, TimeoutError, urllib.error.URLError):
        conn.close()
        raise
    except OSError as exc:
        conn.close()
        raise urllib.error.URLError(exc) from exc
    except BaseException:
        conn.close()
        raise


def open_cancellable_request(
    request: urllib.request.Request,
    *,
    timeout: float,
    cancel_probe: Callable[[], bool] | None = None,
    deadline: float | None = None,
    poll_interval: float = DEFAULT_CANCEL_POLL_INTERVAL_S,
    max_redirects: int = DEFAULT_HTTP_MAX_REDIRECTS,
    read_chunk_bytes: int = DEFAULT_HTTP_READ_CHUNK_BYTES,
    ssl_context: ssl.SSLContext | None = None,
) -> CancellableHTTPResponse:
    """Executes ``request`` over stdlib ``http.client`` with true mid-flight cancellation.

    Follows HTTP redirects up to ``max_redirects``, raises ``urllib.error.HTTPError``
    for HTTP status codes ``>= 400``, ``TimeoutError`` on timeout/deadline expiry,
    ``urllib.error.URLError`` on connection/TLS/DNS failure, and ``ModelCancelledError``
    within ``poll_interval`` whenever ``cancel_probe()`` returns ``True``.
    """
    current_url = request.full_url
    method = request.get_method()
    headers = _request_headers_dict(request)
    raw_data = request.data
    body: bytes | None
    if raw_data is None:
        body = None
    elif isinstance(raw_data, (bytes, bytearray)):
        body = bytes(raw_data)
    elif isinstance(raw_data, memoryview):
        body = raw_data.tobytes()
    else:
        raise TypeError(f"Unsupported request data type: {type(raw_data).__name__}")

    redirects_remaining = max(0, int(max_redirects))
    while True:
        if _probe_cancelled(cancel_probe):
            raise ModelCancelledError("Cancelled by user before HTTP request.")
        conn, resp = _send_single_request(
            url=current_url,
            method=method,
            headers=headers,
            body=body,
            timeout=timeout,
            wall_deadline=deadline,
            cancel_probe=cancel_probe,
            poll_interval=poll_interval,
            read_chunk_bytes=read_chunk_bytes,
            ssl_context=ssl_context,
        )

        handed_off = False
        try:
            if resp.status in _REDIRECT_STATUSES:
                location = resp.headers.get("Location")
                if location and redirects_remaining > 0:
                    redirects_remaining -= 1
                    next_url = urllib.parse.urljoin(current_url, location)
                    old_parsed = urllib.parse.urlsplit(current_url)
                    new_parsed = urllib.parse.urlsplit(next_url)
                    old_scheme = (old_parsed.scheme or "").lower()
                    new_scheme = (new_parsed.scheme or "").lower()
                    if new_scheme not in ("http", "https"):
                        raise urllib.error.URLError(
                            OSError(f"Unsupported redirect URL scheme: {new_scheme!r}")
                        )
                    old_origin = (
                        old_scheme,
                        (old_parsed.hostname or "").lower(),
                        _parse_url_port(old_parsed, 443 if old_scheme == "https" else 80),
                    )
                    new_origin = (
                        new_scheme,
                        (new_parsed.hostname or "").lower(),
                        _parse_url_port(new_parsed, 443 if new_scheme == "https" else 80),
                    )
                    if resp.status in (301, 302, 303) and method != "HEAD":
                        method = "GET"
                        body = None
                        headers = {
                            k: v
                            for k, v in headers.items()
                            if k.lower() not in ("content-length", "content-type")
                        }
                    if old_origin != new_origin:
                        headers = {k: v for k, v in headers.items() if not _is_sensitive_header(k)}
                    else:
                        headers = {k: v for k, v in headers.items() if k.lower() != "host"}
                    current_url = next_url
                    continue

                # Redirect limit reached or missing Location: surface as HTTPError.
                err_body = resp.read()
                raise urllib.error.HTTPError(
                    url=current_url,
                    code=resp.status,
                    msg=resp.reason,
                    hdrs=resp.headers,
                    fp=io.BytesIO(err_body),
                )

            if resp.status >= 400:
                err_body = resp.read()
                raise urllib.error.HTTPError(
                    url=current_url,
                    code=resp.status,
                    msg=resp.reason,
                    hdrs=resp.headers,
                    fp=io.BytesIO(err_body),
                )

            wrapped = CancellableHTTPResponse(conn, resp, current_url)
            handed_off = True
            return wrapped
        finally:
            if not handed_off:
                try:
                    resp.close()
                finally:
                    conn.close()


def open_http_request(
    request: urllib.request.Request,
    *,
    timeout: float,
    cancel_probe: Callable[[], bool] | None = None,
    deadline: float | None = None,
    poll_interval: float = DEFAULT_CANCEL_POLL_INTERVAL_S,
) -> Any:
    """Opens ``request`` using the cancellable transport when active and unpatched.

    - If ``urllib.request.urlopen`` has been monkeypatched (e.g. unit tests), delegates
      directly to ``urllib.request.urlopen`` for full backwards compatibility.
    - When ``cancel_probe`` is installed on a live connection, uses
      :func:`open_cancellable_request` for bounded-latency mid-flight cancellation.
    - When ``cancel_probe`` is ``None`` (non-interactive batch/benchmark runs), uses
      stdlib ``urllib.request.urlopen`` directly to preserve existing behavior.
    """
    if urllib.request.urlopen is not STDLIB_URLOPEN or cancel_probe is None:
        return urllib.request.urlopen(request, timeout=timeout)
    return open_cancellable_request(
        request,
        timeout=timeout,
        cancel_probe=cancel_probe,
        deadline=deadline,
        poll_interval=poll_interval,
    )
