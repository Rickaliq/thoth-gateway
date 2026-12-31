"""Contract tests for /api/admin/validate-spec, /api/admin/ensure-spec, and /api/admin/layers."""
from __future__ import annotations

from fastapi.testclient import TestClient

from thoth_gateway.server import create_gateway_app


class _FakeGen:
    def __init__(self) -> None:
        self.inflight = 1


class _FakeRegistry:
    def __init__(self) -> None:
        self.released: list[_FakeGen] = []

    def snapshot(self) -> list[dict]:
        return []

    async def ensure_spec(self, model_id: str, **kwargs):
        return _FakeGen(), True

    def release(self, gen: _FakeGen) -> None:
        gen.inflight = max(0, gen.inflight - 1)
        self.released.append(gen)


def test_validate_spec_and_ensure_spec_reject_malformed_payloads() -> None:
    app = create_gateway_app(registry=_FakeRegistry())
    client = TestClient(app)

    r_missing = client.post("/api/admin/validate-spec", json={"model_id": "m1"})
    assert r_missing.status_code == 400
    assert r_missing.json()["code"] == "missing_launch_spec"

    r_bad = client.post("/api/admin/ensure-spec", json={"model_id": "m1", "launch_spec": {"model_id": "m1"}})
    assert r_bad.status_code == 400
    assert r_bad.json()["code"] == "invalid_launch_spec"

    from thoth_gateway.dataplane.spec_validation import compute_spec_config_sha256

    launch_spec = {
        "model_id": "m1",
        "hardware_id": "amd_vulkan",
        "executable": "/usr/bin/llama-server",
        "argv": ["-m", "/models/m1.gguf"],
    }
    expected_sha = compute_spec_config_sha256(
        model_id="m1",
        hardware_id="amd_vulkan",
        launch_spec=launch_spec,
    )
    valid_payload = {
        "model_id": "m1",
        "hardware_id": "amd_vulkan",
        "config_sha256": expected_sha,
        "launch_spec": launch_spec,
    }
    r_ok_val = client.post("/api/admin/validate-spec", json=valid_payload)
    assert r_ok_val.status_code == 200
    assert r_ok_val.json()["ok"] is True

    r_ok_ens = client.post("/api/admin/ensure-spec", json=valid_payload)
    assert r_ok_ens.status_code == 200
    assert r_ok_ens.json()["config_sha256"] == expected_sha


def test_admin_layers_preset_toggle() -> None:
    app = create_gateway_app(registry=_FakeRegistry())
    client = TestClient(app)

    r = client.post("/api/admin/layers", json={"preset": "benchmark_raw"})
    assert r.status_code == 200
    data = r.json()
    assert data["preset"] == "benchmark_raw"
    effective = data.get("effective") or data.get("settings") or {}
    assert effective.get("hooks_enabled") is False
    assert effective.get("request_filters") is False
