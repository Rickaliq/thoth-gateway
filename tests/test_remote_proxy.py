"""Tests for the fail-closed scoped remote auth proxy."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from thoth_gateway.remote_proxy import (
    create_remote_proxy_server,
    hash_token,
    load_key_hashes,
    main,
)


def _req(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: dict | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        hdrs.update(headers)
    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=5.0) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


@pytest.fixture()
def proxy_env():
    seen: list[tuple[str, str, str | None]] = []

    class FakeUpstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _reply(self):
            seen.append((self.command, self.path, self.headers.get("Authorization")))
            payload = json.dumps({"ok": True, "path": self.path, "method": self.command}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            self._reply()

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            if length:
                self.rfile.read(length)
            self._reply()

        def do_DELETE(self):
            self._reply()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    u_port = upstream.server_address[1]
    ut = threading.Thread(target=upstream.serve_forever, daemon=True)
    ut.start()

    secret = "unit-test-bearer-value-for-proxy"
    proxy = create_remote_proxy_server(
        "127.0.0.1",
        0,
        upstream_url=f"http://127.0.0.1:{u_port}",
        allowed_hashes=(hash_token(secret),),
    )
    p_port = proxy.server_address[1]
    pt = threading.Thread(target=proxy.serve_forever, daemon=True)
    pt.start()

    try:
        yield {
            "base": f"http://127.0.0.1:{p_port}",
            "token": secret,
            "seen": seen,
        }
    finally:
        proxy.shutdown()
        proxy.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_refuses_to_start_without_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THOTH_REMOTE_PROXY_KEY_SHA256", raising=False)
    monkeypatch.delenv("THOTH_REMOTE_KEYS_FILE", raising=False)
    empty_file = tmp_path / "empty_keys.json"
    empty_file.write_text("[]", encoding="utf-8")
    assert main(["--keys-file", str(empty_file), "--port", "0"]) == 2
    assert main(["--port", "0"]) == 2


def test_health_and_fail_closed_auth_and_route_allowlist(proxy_env) -> None:
    base = proxy_env["base"]
    auth = {"Authorization": f"Bearer {proxy_env['token']}"}

    # Health works without touching upstream.
    code, body = _req(f"{base}/health")
    assert code == 200
    assert json.loads(body)["ok"] is True
    assert proxy_env["seen"] == []

    # Missing/wrong token fails closed (401).
    assert _req(f"{base}/v1/models")[0] == 401
    assert _req(f"{base}/v1/models", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert proxy_env["seen"] == []

    # Allowed inference routes succeed and strip caller Authorization upstream.
    code, body = _req(f"{base}/v1/models", headers=auth)
    assert code == 200
    assert json.loads(body)["path"] == "/v1/models"
    assert proxy_env["seen"][-1] == ("GET", "/v1/models", None)

    code, _body = _req(
        f"{base}/v1/chat/completions",
        method="POST",
        headers=auth,
        body={"model": "role:router_triage", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert code == 200

    # Admin/key-mutation/unload routes stay blocked even with valid scoped token (403).
    for method, path in [
        ("GET", "/api/keys"),
        ("POST", "/api/keys"),
        ("DELETE", "/api/keys/abc"),
        ("POST", "/api/admin/reload"),
        ("POST", "/unload"),
    ]:
        code, _body = _req(f"{base}{path}", method=method, headers=auth)
        assert code == 403, f"expected 403 for {method} {path}, got {code}"


def test_load_key_hashes_from_file_and_env(tmp_path: Path) -> None:
    h1 = hash_token("tok-1")
    h2 = hash_token("tok-2")
    kf = tmp_path / "keys.json"
    kf.write_text(json.dumps([{"id": "k1", "token_hash": h1}]), encoding="utf-8")
    loaded = load_key_hashes(keys_file=kf, env_sha256=f"{h2},{h1}")
    assert set(loaded) == {h1, h2}
    with pytest.raises(ValueError):
        load_key_hashes(env_sha256="not-a-sha256")
