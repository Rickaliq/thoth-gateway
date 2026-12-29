"""Fail-closed Bearer-authenticated reverse proxy for remote/Docker 0-thoth access.

Keeps local loopback (`127.0.0.1:18380`) untouched while exposing only an
allowlisted, inference-scoped subset of endpoints behind mandatory constant-time
Bearer API-key verification. Unlike `KeyStore.verify_headers()`, this proxy
NEVER falls back to open access when no keys are configured.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlsplit

ALLOWED_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/v1/models"),
        ("GET", "/props"),
        ("GET", "/slots"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/embeddings"),
        ("POST", "/v1/responses"),
    }
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def load_key_hashes(keys_file: Path | None = None, env_sha256: str | None = None) -> tuple[str, ...]:
    """Load lowercase SHA-256 hex token hashes; never returns empty on valid input."""
    hashes: list[str] = []
    if env_sha256:
        for part in env_sha256.split(","):
            digest = part.strip().lower()
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                hashes.append(digest)
            elif digest:
                raise ValueError("Invalid SHA-256 digest in THOTH_REMOTE_PROXY_KEY_SHA256")
    if keys_file is not None:
        if not keys_file.exists():
            raise FileNotFoundError(f"Remote proxy keys file not found: {keys_file}")
        raw = json.loads(keys_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Remote proxy keys file must contain a JSON list")
        for item in raw:
            if not isinstance(item, dict):
                continue
            digest = str(item.get("token_hash") or "").strip().lower()
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                hashes.append(digest)
    return tuple(dict.fromkeys(hashes))


def verify_bearer(auth_header: str | None, allowed_hashes: tuple[str, ...]) -> bool:
    """Strictly fail-closed constant-time Bearer token verification."""
    if not allowed_hashes or not auth_header or not isinstance(auth_header, str):
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    token = parts[1].strip()
    if not token:
        return False
    presented = hash_token(token)
    matched = False
    for expected in allowed_hashes:
        if hmac.compare_digest(presented, expected):
            matched = True
    return matched


def make_proxy_handler(
    *,
    upstream_url: str,
    allowed_hashes: tuple[str, ...],
    allowed_routes: frozenset[tuple[str, str]] = ALLOWED_ROUTES,
    timeout: float = 120.0,
) -> type[BaseHTTPRequestHandler]:
    if not allowed_hashes:
        raise ValueError("Refusing to construct remote proxy handler without configured key hashes")
    parsed = urlsplit(upstream_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid upstream URL: {upstream_url!r}")
    upstream_host = parsed.hostname
    upstream_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    upstream_tls = parsed.scheme == "https"

    class ThothRemoteProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _handle(self) -> None:
            path = self.path.split("?", 1)[0]
            if self.command == "GET" and path == "/health":
                self._send_json(200, {"ok": True, "service": "thoth-remote-proxy"})
                return

            if not verify_bearer(self.headers.get("Authorization"), allowed_hashes):
                self._send_json(
                    401,
                    {"error": {"message": "Invalid or missing API key.", "type": "authentication_error"}},
                )
                return

            if (self.command, path) not in allowed_routes:
                self._send_json(
                    403,
                    {"error": {"message": f"Route not allowed on scoped remote proxy: {self.command} {path}", "type": "permission_error"}},
                )
                return

            body = b""
            if self.command in {"POST", "PUT", "PATCH"}:
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(400, {"error": {"message": "Invalid Content-Length", "type": "invalid_request_error"}})
                    return
                if length > 0:
                    body = self.rfile.read(length)

            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in _HOP_BY_HOP_HEADERS or kl in {"authorization", "host", "content-length"}:
                    continue
                fwd_headers[k] = v
            fwd_headers["Host"] = f"{upstream_host}:{upstream_port}"
            if body:
                fwd_headers["Content-Length"] = str(len(body))

            conn: http.client.HTTPConnection | None = None
            try:
                conn_cls = http.client.HTTPSConnection if upstream_tls else http.client.HTTPConnection
                conn = conn_cls(upstream_host, upstream_port, timeout=timeout)
                conn.request(self.command, self.path, body=body or None, headers=fwd_headers)
                resp = conn.getresponse()
                ctype = (resp.getheader("Content-Type") or "").lower()
                is_stream = "text/event-stream" in ctype or (resp.getheader("Transfer-Encoding") or "").lower() == "chunked"
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    kl = k.lower()
                    if kl in _HOP_BY_HOP_HEADERS or kl == "content-length":
                        continue
                    self.send_header(k, v)
                if is_stream:
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    raw = resp.read()
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if raw:
                        self.wfile.write(raw)
            except OSError as exc:
                self._send_json(
                    502,
                    {"error": {"message": f"Upstream 0-thoth unreachable: {type(exc).__name__}", "type": "upstream_error"}},
                )
            finally:
                if conn is not None:
                    conn.close()

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def do_PUT(self) -> None:
            self._handle()

        def do_DELETE(self) -> None:
            self._handle()

        def do_PATCH(self) -> None:
            self._handle()

    return ThothRemoteProxyHandler


def create_remote_proxy_server(
    host: str,
    port: int,
    *,
    upstream_url: str,
    allowed_hashes: tuple[str, ...],
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(
        (host, port),
        make_proxy_handler(upstream_url=upstream_url, allowed_hashes=allowed_hashes),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed scoped Bearer-auth proxy for 0-thoth")
    parser.add_argument("--host", default=os.environ.get("THOTH_REMOTE_PROXY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("THOTH_REMOTE_PROXY_PORT", "18382")))
    parser.add_argument("--upstream", default=os.environ.get("THOTH_REMOTE_PROXY_UPSTREAM", "http://127.0.0.1:18380"))
    parser.add_argument("--keys-file", type=Path, default=None)
    args = parser.parse_args(argv)

    keys_file = args.keys_file
    if keys_file is None and os.environ.get("THOTH_REMOTE_KEYS_FILE"):
        keys_file = Path(os.environ["THOTH_REMOTE_KEYS_FILE"])
    try:
        allowed_hashes = load_key_hashes(keys_file=keys_file, env_sha256=os.environ.get("THOTH_REMOTE_PROXY_KEY_SHA256"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"Refusing to start thoth-remote-proxy: {exc}\n")
        return 2
    if not allowed_hashes:
        sys.stderr.write(
            "Refusing to start thoth-remote-proxy without configured key hashes "
            "(--keys-file or THOTH_REMOTE_PROXY_KEY_SHA256)\n"
        )
        return 2

    srv = create_remote_proxy_server(
        args.host,
        args.port,
        upstream_url=args.upstream,
        allowed_hashes=allowed_hashes,
    )
    sys.stderr.write(f"thoth-remote-proxy listening on http://{args.host}:{args.port} -> {args.upstream}\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
