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

    # Once a key exists, /api/keys* requires bearer auth.
    assert client.get("/api/keys").status_code == 401
    auth = {"Authorization": f"Bearer {created['token']}"}

    rotated = client.post(f"/api/keys/{created['id']}/rotate", headers=auth).json()
    assert rotated["token"] != created["token"]
    assert keys.verify_headers({"Authorization": f"Bearer {rotated['token']}"}) is True

    new_auth = {"Authorization": f"Bearer {rotated['token']}"}
    deleted = client.delete(f"/api/keys/{created['id']}", headers=new_auth)
    assert deleted.status_code == 200
    # No keys remain -> open local access restored.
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


def test_registry_error_response_and_runtime_hud(tmp_path: Path) -> None:
    from thoth_gateway.dataplane.dataplane import StudioDataPlane
    from thoth_gateway.dataplane.registry import (
        ProcessRegistry,
        RegistryError,
        _normalize_target_gpu,
    )

    status, payload, code = RegistryError.response(RegistryError("boom"))
    assert status == 502
    assert payload == {"error": "boom"}
    assert code == "engine_unavailable"

    q_status, _, q_code = RegistryError.response(RegistryError("model request queue timed out"))
    assert q_status == 429
    assert q_code == "queue_timeout"

    assert _normalize_target_gpu("AMD Radeon") == "amd"
    assert _normalize_target_gpu("NVIDIA CUDA") == "nvidia"
    assert _normalize_target_gpu("rocm0") == "amd"
    assert _normalize_target_gpu("auto") == "auto"
    assert _normalize_target_gpu("bogus") is None

    async def _no_launch(model_id: str):
        raise RuntimeError(f"no launch for {model_id}")

    registry = ProcessRegistry(launch_factory=_no_launch)
    dataplane = StudioDataPlane(
        registry=registry,
        resolve_model=lambda m: None,
        catalog=lambda: [],
    )
    keys = KeyStore(tmp_path / "keys.json")
    app = create_gateway_app(key_store=keys, dataplane=dataplane)
    client = TestClient(app)
    hud = client.get("/api/runtime/hud")
    assert hud.status_code == 200
    body = hud.json()
    assert body["ok"] is True
    assert body["thoth_online"] is True
    assert isinstance(body["active_models"], list)


def test_uvicorn_and_systemd_have_bounded_shutdown() -> None:
    import configparser

    from thoth_gateway.cli import DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT, _build_uvicorn_config

    cfg = _build_uvicorn_config(create_gateway_app(), host="127.0.0.1", port=18380)
    assert cfg.timeout_graceful_shutdown == DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT
    assert 0 < cfg.timeout_graceful_shutdown <= 15

    unit_path = Path(__file__).resolve().parents[1] / "systemd" / "0-thoth-gateway.service"
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read(unit_path, encoding="utf-8")
    raw_stop = parser.get("Service", "TimeoutStopSec")
    stop_seconds = int(raw_stop.rstrip("s"))
    assert stop_seconds > cfg.timeout_graceful_shutdown
    assert stop_seconds <= 30
