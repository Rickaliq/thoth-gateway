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


def test_bearer_auth_enforced_when_keys_exist(tmp_path: Path) -> None:
    keys = KeyStore(tmp_path / "keys.json")
    app = create_gateway_app(key_store=keys)
    client = TestClient(app)

    # Open access before any key is created
    assert client.get("/api/proxy").status_code == 200

    created = client.post("/api/keys", json={"name": "client"}).json()
    token = created["token"]

    # /health stays open; protected routes require bearer token
    assert client.get("/health").status_code == 200
    assert client.get("/api/proxy").status_code == 401
    assert client.get("/api/admin/leases").status_code == 401
    assert client.post("/api/models/test-model/load").status_code == 401

    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/proxy", headers=headers).status_code == 200
    assert client.get("/api/admin/leases", headers=headers).status_code == 200


def test_cli_init_validate_doctor_and_keys(tmp_path: Path, monkeypatch) -> None:
    from thoth_gateway.cli import main

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "qwen-7b.gguf").write_bytes(b"GGUF")
    (models_dir / "mmproj-qwen.gguf").write_bytes(b"GGUF")

    manifest = tmp_path / "thoth.yaml"
    assert main(["init", "--models-dir", str(models_dir), "--output", str(manifest)]) == 0
    assert manifest.is_file()
    assert "qwen-7b" in manifest.read_text(encoding="utf-8")
    assert "mmproj-qwen" not in manifest.read_text(encoding="utf-8")

    assert main(["validate", "--config", str(manifest)]) == 0
    assert main(["doctor", "--config", str(manifest)]) == 0

    monkeypatch.setenv("THOTH_DATA_DIR", str(tmp_path / "data"))
    assert main(["keys", "create", "--name", "cli-test"]) == 0
    assert main(["keys", "list"]) == 0
