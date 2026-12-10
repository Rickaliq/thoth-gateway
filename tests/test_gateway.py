"""Unit tests for thoth-gateway core server, auth, and harvested dataplane."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from thoth_gateway.auth import KeyStore
from thoth_gateway.server import create_gateway_app


def test_health_and_proxy_status(tmp_path: Path) -> None:
    keys = KeyStore(tmp_path / "keys.json")
    app = create_gateway_app(key_store=keys)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["gateway"] == "thoth-gateway"

    proxy_resp = client.get("/api/proxy")
    assert proxy_resp.status_code == 200
    assert proxy_resp.json()["online"] is True


def test_key_lifecycle(tmp_path: Path) -> None:
    keys = KeyStore(tmp_path / "keys.json")
    app = create_gateway_app(key_store=keys)
    client = TestClient(app)

    # No keys configured -> open local access
    assert keys.verify_headers({}) is True

    created = client.post("/api/keys", json={"name": "bench"}).json()
    assert created["token"].startswith("sk-thoth-")
    assert keys.verify_headers({"Authorization": f"Bearer {created['token']}"}) is True
    assert keys.verify_headers({"Authorization": "Bearer wrong"}) is False

    rotated = client.post(f"/api/keys/{created['id']}/rotate").json()
    assert rotated["token"] != created["token"]
    assert keys.verify_headers({"Authorization": f"Bearer {rotated['token']}"}) is True

    deleted = client.delete(f"/api/keys/{created['id']}")
    assert deleted.status_code == 200
    assert client.get("/api/keys").json()["keys"] == []
