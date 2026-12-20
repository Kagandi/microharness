"""Unit tests for security and reliability invariants in ``core.http_transport``."""

from __future__ import annotations

import http.server
import os
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.http_transport import (
    _connect_socket,
    _proxy_bypass_env,
    _select_proxy,
    _wrap_tls_socket,
    open_cancellable_request,
)
from core.protocols import ModelCancelledError


def _generate_self_signed_cert(directory: Path, common_name: str) -> tuple[Path, Path]:
    cert_path = directory / f"{common_name}.crt"
    key_path = directory / f"{common_name}.key"
    ext_path = directory / f"{common_name}.ext"
    ext_path.write_text(
        f"subjectAltName=DNS:{common_name},DNS:localhost,IP:127.0.0.1\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            f"/CN={common_name}",
            "-addext",
            f"subjectAltName=DNS:{common_name},DNS:localhost,IP:127.0.0.1",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cert_path, key_path


class TestHttpTransportSecurityAndEdgeCases(unittest.TestCase):
    def test_cross_origin_redirect_strips_all_sensitive_headers(self) -> None:
        """Cross-origin redirects strip API keys, STS/AWS headers, cookies, auth, and host; same-origin retains them."""
        captured_cross: dict[str, str] = {}
        captured_same: dict[str, str] = {}

        class TargetHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/same-start":
                    self.send_response(302)
                    self.send_header("Location", "/same-end")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/same-end":
                    captured_same.update({k.lower(): v for k, v in self.headers.items()})
                elif self.path == "/cross-end":
                    captured_cross.update({k.lower(): v for k, v in self.headers.items()})
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
        target_port = target_srv.server_address[1]
        target_thread = threading.Thread(target=target_srv.serve_forever, daemon=True)
        target_thread.start()

        class OriginHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/cross-end")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                return None

        origin_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler)
        origin_port = origin_srv.server_address[1]
        origin_thread = threading.Thread(target=origin_srv.serve_forever, daemon=True)
        origin_thread.start()

        sensitive_headers = {
            "Authorization": "Bearer top-secret",
            "Proxy-Authorization": "Basic cHJveHk=",
            "Cookie": "sid=abc123",
            "X-Api-Key": "sk-ant-secret",
            "Api-Key": "openai-secret",
            "X-Goog-Api-Key": "AIza-secret",
            "X-Auth-Token": "tok-1",
            "X-Custom-Auth": "custom-auth-val",
            "X-Session-Token": "sess-tok",
            "X-Service-Secret": "shhh",
            "X-Client-Credential": "cred-val",
            "X-Amz-Security-Token": "aws-sts-token",
            "X-Amz-Date": "20261220T000000Z",
            "X-Amz-Content-Sha256": "e3b0c442",
        }
        benign_headers = {
            "X-Trace-Id": "trace-42",
            "Accept": "application/json",
        }
        all_headers = {**sensitive_headers, **benign_headers}

        try:
            # Same-origin redirect keeps sensitive headers (only Host is rewritten).
            same_req = urllib.request.Request(
                f"http://127.0.0.1:{target_port}/same-start",
                headers=all_headers,
                method="GET",
            )
            with open_cancellable_request(same_req, timeout=5.0, cancel_probe=lambda: False) as r:
                self.assertEqual(r.read(), b"ok")
            for key, val in all_headers.items():
                self.assertEqual(captured_same.get(key.lower()), val)

            # Cross-origin redirect strips every sensitive header while preserving benign ones.
            cross_req = urllib.request.Request(
                f"http://127.0.0.1:{origin_port}/start",
                headers=all_headers,
                method="GET",
            )
            with open_cancellable_request(cross_req, timeout=5.0, cancel_probe=lambda: False) as r:
                self.assertEqual(r.read(), b"ok")
            for key in sensitive_headers:
                self.assertNotIn(key.lower(), captured_cross)
            for key, val in benign_headers.items():
                self.assertEqual(captured_cross.get(key.lower()), val)
            self.assertEqual(captured_cross.get("host"), f"127.0.0.1:{target_port}")
        finally:
            origin_srv.shutdown()
            origin_srv.server_close()
            origin_thread.join(timeout=2.0)
            target_srv.shutdown()
            target_srv.server_close()
            target_thread.join(timeout=2.0)

    def test_no_proxy_handles_ipv6_brackets_wildcard_subdomain_and_star_in_list(self) -> None:
        """NO_PROXY matches bracketed IPv6, *.domain suffixes, and '*' anywhere in a list."""
        # Standalone '*' anywhere in comma-separated list bypasses everything.
        self.assertTrue(_proxy_bypass_env("api.example.com", 443, {"no": "localhost, *, internal"}))
        self.assertTrue(_proxy_bypass_env("1.2.3.4", 80, {"no": "*,localhost"}))
        self.assertTrue(_proxy_bypass_env("example.org", 443, {"no": "*"}))

        # Bracketed IPv6 with and without port.
        self.assertTrue(_proxy_bypass_env("::1", 443, {"no": "[::1]"}))
        self.assertTrue(_proxy_bypass_env("[::1]", 443, {"no": "[::1]"}))
        self.assertTrue(_proxy_bypass_env("::1", 8080, {"no": "[::1]:8080"}))
        self.assertFalse(_proxy_bypass_env("::1", 9090, {"no": "[::1]:8080"}))
        self.assertFalse(_proxy_bypass_env("::2", 443, {"no": "[::1]"}))
        self.assertTrue(_proxy_bypass_env("2001:db8::1", 443, {"no": "foo, [2001:db8::1]"}))

        # *.domain and .domain suffixes match subdomains cleanly without false positives.
        self.assertTrue(_proxy_bypass_env("api.example.com", 443, {"no": "*.example.com"}))
        self.assertTrue(_proxy_bypass_env("a.b.example.com", 443, {"no": "*.example.com"}))
        self.assertTrue(_proxy_bypass_env("example.com", 443, {"no": "*.example.com"}))
        self.assertTrue(_proxy_bypass_env("api.example.com", 8443, {"no": "*.example.com:8443"}))
        self.assertFalse(_proxy_bypass_env("api.example.com", 443, {"no": "*.example.com:8443"}))
        self.assertFalse(_proxy_bypass_env("notexample.com", 443, {"no": "*.example.com"}))
        self.assertFalse(_proxy_bypass_env("example.org", 443, {"no": ".example.com, localhost"}))

    def test_malformed_ports_raise_urlerror_and_close_redirect_resources(self) -> None:
        """Malformed ports in request URLs, proxy URLs, and redirects raise URLError and close resp/conn."""
        req_bad = urllib.request.Request("http://127.0.0.1:notaport/v1", method="GET")
        with self.assertRaises(urllib.error.URLError):
            open_cancellable_request(req_bad, timeout=2.0, cancel_probe=lambda: False)

        with patch.dict(
            os.environ,
            {
                "HTTP_PROXY": "http://127.0.0.1:99999",
                "http_proxy": "http://127.0.0.1:99999",
                "NO_PROXY": "",
                "no_proxy": "",
            },
            clear=False,
        ):
            with self.assertRaises(urllib.error.URLError):
                _select_proxy("http", "upstream.example.invalid", 80)

        fake_resp = MagicMock()
        fake_resp.status = 302
        fake_resp.headers = {"Location": "http://127.0.0.1:badport/next"}
        fake_conn = MagicMock()
        req = urllib.request.Request("http://127.0.0.1:8000/start", method="GET")
        with patch(
            "core.http_transport._send_single_request",
            return_value=(fake_conn, fake_resp),
        ):
            with self.assertRaises(urllib.error.URLError):
                open_cancellable_request(req, timeout=2.0, cancel_probe=lambda: False)
        fake_resp.close.assert_called_once()
        fake_conn.close.assert_called_once()

        # Unsupported redirect scheme also raises URLError and closes resp/conn.
        fake_resp2 = MagicMock()
        fake_resp2.status = 302
        fake_resp2.headers = {"Location": "file:///etc/passwd"}
        fake_conn2 = MagicMock()
        with patch(
            "core.http_transport._send_single_request",
            return_value=(fake_conn2, fake_resp2),
        ):
            with self.assertRaises(urllib.error.URLError):
                open_cancellable_request(req, timeout=2.0, cancel_probe=lambda: False)
        fake_resp2.close.assert_called_once()
        fake_conn2.close.assert_called_once()

    def test_wrap_tls_socket_and_connect_socket_close_raw_sock_on_error(self) -> None:
        """_wrap_tls_socket and _connect_socket close raw sockets on wrap errors and BaseException."""
        raw_sock = MagicMock()
        ctx = MagicMock()
        ctx.wrap_socket.side_effect = OSError("wrap failed")
        with self.assertRaises(urllib.error.URLError):
            _wrap_tls_socket(
                raw_sock,
                server_hostname="example.com",
                timeout=2.0,
                wall_deadline=None,
                cancel_probe=lambda: False,
                poll_interval=0.05,
                ssl_context=ctx,
            )
        raw_sock.close.assert_called_once()

        raw_sock2 = MagicMock()
        ssl_sock2 = MagicMock()
        ssl_sock2.do_handshake.side_effect = KeyboardInterrupt()
        ctx2 = MagicMock()
        ctx2.wrap_socket.return_value = ssl_sock2
        with self.assertRaises(KeyboardInterrupt):
            _wrap_tls_socket(
                raw_sock2,
                server_hostname="example.com",
                timeout=2.0,
                wall_deadline=None,
                cancel_probe=lambda: False,
                poll_interval=0.05,
                ssl_context=ctx2,
            )
        ssl_sock2.close.assert_called_once()

        created_sock = MagicMock()
        created_sock.connect_ex.side_effect = KeyboardInterrupt()
        with (
            patch(
                "core.http_transport._resolve_addresses",
                return_value=[(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 80))],
            ),
            patch("socket.socket", return_value=created_sock),
        ):
            with self.assertRaises(KeyboardInterrupt):
                _connect_socket(
                    "127.0.0.1",
                    80,
                    timeout=2.0,
                    wall_deadline=None,
                    cancel_probe=lambda: False,
                    poll_interval=0.05,
                )
        created_sock.close.assert_called_once()

    def test_https_proxy_closes_tunnel_if_wrap_bio_init_fails(self) -> None:
        """If _TLSTunnelSocket construction fails (e.g. wrap_bio error), tunnel_sock is closed."""
        from core.http_transport import _CancellableHTTPConnection

        raw_sock = MagicMock()
        bad_ctx = MagicMock()
        bad_ctx.wrap_bio.side_effect = ssl.SSLError("wrap_bio failed")
        conn = _CancellableHTTPConnection(
            host="upstream.example.invalid",
            port=443,
            use_tls=True,
            timeout=2.0,
            wall_deadline=None,
            cancel_probe=lambda: False,
            poll_interval=0.05,
            read_chunk_bytes=8192,
            proxy=("https", "proxy.example.invalid", 8443, None),
            ssl_context=bad_ctx,
        )
        with (
            patch("core.http_transport._connect_socket", return_value=raw_sock),
            patch("core.http_transport._wrap_tls_socket", return_value=raw_sock),
            patch("core.http_transport._establish_proxy_tunnel"),
        ):
            with self.assertRaises(ssl.SSLError):
                conn.connect()
        raw_sock.close.assert_called_once()

    @unittest.skipIf(shutil.which("openssl") is None, "openssl binary required for TLS-in-TLS test")
    def test_https_target_behind_https_proxy_tls_in_tls_and_cancel(self) -> None:
        """HTTPS request tunneled through an HTTPS proxy completes cleanly via MemoryBIO TLS-in-TLS."""
        with tempfile.TemporaryDirectory() as tmp:
            cert_path, key_path = _generate_self_signed_cert(Path(tmp), "localhost")
            server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            server_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

            client_ctx = ssl.create_default_context(cafile=str(cert_path))
            client_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

            # Start real HTTPS origin server.
            class OriginHandler(http.server.BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0"))
                    req_body = self.rfile.read(length) if length else b""
                    payload = b'{"tls_in_tls":true,"echo":"' + req_body + b'"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

                def log_message(self, format: str, *args: object) -> None:
                    return None

            origin_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OriginHandler)
            origin_srv.socket = server_ctx.wrap_socket(origin_srv.socket, server_side=True)
            origin_port = origin_srv.server_address[1]
            origin_thread = threading.Thread(target=origin_srv.serve_forever, daemon=True)
            origin_thread.start()

            # Start real HTTPS CONNECT proxy forwarding encrypted bytes to the origin.
            proxy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            proxy_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            proxy_sock.bind(("127.0.0.1", 0))
            proxy_sock.listen(16)
            proxy_port = proxy_sock.getsockname()[1]
            stop_proxy = threading.Event()
            connect_seen = threading.Event()
            seen_auth: list[str | None] = []
            stall_mode = [False]

            def _pipe(src: socket.socket, dst: socket.socket) -> None:
                try:
                    while True:
                        chunk = src.recv(4096)
                        if not chunk:
                            break
                        dst.sendall(chunk)
                except OSError:
                    pass
                finally:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass

            def _handle_proxy_client(raw_client: socket.socket) -> None:
                try:
                    with server_ctx.wrap_socket(raw_client, server_side=True) as tls_client:
                        header_buf = bytearray()
                        while b"\r\n\r\n" not in header_buf:
                            ch = tls_client.recv(1)
                            if not ch:
                                return
                            header_buf.extend(ch)
                        lines = header_buf.decode("latin-1").split("\r\n")
                        target = lines[0].split()[1]
                        auth_val = None
                        for line in lines[1:]:
                            if line.lower().startswith("proxy-authorization:"):
                                auth_val = line.split(":", 1)[1].strip()
                        seen_auth.append(auth_val)
                        host_part, port_part = target.rsplit(":", 1)
                        connect_seen.set()
                        if stall_mode[0]:
                            stop_proxy.wait(timeout=5.0)
                            return
                        with socket.create_connection(
                            (host_part, int(port_part)), timeout=5.0
                        ) as upstream:
                            tls_client.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                            t_up = threading.Thread(
                                target=_pipe, args=(tls_client, upstream), daemon=True
                            )
                            t_dn = threading.Thread(
                                target=_pipe, args=(upstream, tls_client), daemon=True
                            )
                            t_up.start()
                            t_dn.start()
                            t_up.join(timeout=5.0)
                            t_dn.join(timeout=5.0)
                except OSError:
                    pass
                finally:
                    try:
                        raw_client.close()
                    except OSError:
                        pass

            def _accept_loop() -> None:
                proxy_sock.settimeout(0.2)
                while not stop_proxy.is_set():
                    try:
                        client, _ = proxy_sock.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    threading.Thread(
                        target=_handle_proxy_client, args=(client,), daemon=True
                    ).start()

            proxy_thread = threading.Thread(target=_accept_loop, daemon=True)
            proxy_thread.start()
            try:
                env_patch = {
                    "HTTPS_PROXY": f"https://u:p@127.0.0.1:{proxy_port}",
                    "https_proxy": f"https://u:p@127.0.0.1:{proxy_port}",
                    "NO_PROXY": "",
                    "no_proxy": "",
                }
                with patch.dict(os.environ, env_patch, clear=False):
                    req = urllib.request.Request(
                        f"https://127.0.0.1:{origin_port}/hello",
                        data=b"ping",
                        method="POST",
                    )
                    with open_cancellable_request(
                        req,
                        timeout=5.0,
                        cancel_probe=lambda: False,
                        ssl_context=client_ctx,
                    ) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(
                            resp.read(),
                            b'{"tls_in_tls":true,"echo":"ping"}',
                        )
                self.assertEqual(seen_auth[0], "Basic dTpw")

                # Verify mid-request cancellation also works over HTTPS proxy CONNECT.
                stall_mode[0] = True
                connect_seen.clear()
                cancel_event = threading.Event()

                def _fire_cancel() -> None:
                    if connect_seen.wait(timeout=3.0):
                        cancel_event.set()

                canceller = threading.Thread(target=_fire_cancel, daemon=True)
                canceller.start()
                with patch.dict(os.environ, env_patch, clear=False):
                    req_stall = urllib.request.Request(
                        f"https://127.0.0.1:{origin_port}/stall",
                        data=b"ping",
                        method="POST",
                    )
                    with self.assertRaises(ModelCancelledError):
                        open_cancellable_request(
                            req_stall,
                            timeout=10.0,
                            cancel_probe=cancel_event.is_set,
                            ssl_context=client_ctx,
                        )
                canceller.join(timeout=2.0)
            finally:
                stop_proxy.set()
                proxy_sock.close()
                proxy_thread.join(timeout=2.0)
                origin_srv.shutdown()
                origin_srv.server_close()
                origin_thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
