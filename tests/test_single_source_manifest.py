"""Regression tests for Option B+ single-source manifest, ROCm mapping, and fail-closed roles."""
from __future__ import annotations

import yaml
from fastapi.testclient import TestClient

from thoth_gateway.config import VALID_ENGINE_IDS
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import ProcessRegistry
from thoth_gateway.runtime.dynamic_resolver import (
    LAST_RESOLUTION_ERROR,
    LAST_RESOLVED_PROVENANCE,
    DynamicControlPlaneProvider,
)
from thoth_gateway.runtime.launch_spec import EnvSpec, LaunchSpec
from thoth_gateway.runtime.manifest_loader import (
    ModelEntry,
    ReloadableManifestProvider,
    load_gateway_config,
)
from thoth_gateway.server import create_gateway_app


def test_valid_engine_ids_include_rocm_sm61_and_bonsai() -> None:
    required = {
        "unsloth_llama_rocm",
        "llama_rocm_rdna_boosts",
        "ik_llama_hip",
        "llama_cuda_sm61",
        "bonsai",
    }
    assert required.issubset(VALID_ENGINE_IDS)


def test_dynamic_resolver_infers_rocm_hip_and_fails_closed_on_role() -> None:
    def fake_get_offline(url: str) -> tuple[int, dict]:
        raise ConnectionError("18381 down")

    fb = [
        ModelEntry(
            id="rocm-model",
            cmd=["/bin/true", "--device", "ROCm0", "--port", "${PORT}"],
            aliases=["role:coding_worker"],
        ),
        ModelEntry(
            id="hip-model",
            cmd=["/bin/true", "-dev", "HIP0", "--port", "${PORT}"],
        ),
        ModelEntry(
            id="explicit-hw-model",
            cmd=["/bin/true", "--port", "${PORT}"],
            hardware_id="rx6800_vulkan1",
        ),
    ]
    provider = DynamicControlPlaneProvider(
        resolver_url="http://127.0.0.1:18381",
        fallback_entries=fb,
        http_get=fake_get_offline,
    )
    assert provider._infer_fallback_hardware_id("rocm-model") == "rx6800_hip"
    assert provider._infer_fallback_hardware_id("hip-model") == "rx6800_hip"
    assert provider._infer_fallback_hardware_id("explicit-hw-model") == "rx6800_vulkan1"

    err_tok = LAST_RESOLUTION_ERROR.set(None)
    try:
        assert provider.resolve_model("role:coding_worker") is None
        err = LAST_RESOLUTION_ERROR.get()
        assert err is not None
        assert err["status_code"] == 503
        assert err["code"] == "control_plane_unreachable"
    finally:
        LAST_RESOLUTION_ERROR.reset(err_tok)


def test_dynamic_resolver_409_and_503_via_ensure_loaded() -> None:
    def fake_get(url: str) -> tuple[int, dict]:
        if "/api/roles/missing_role/resolve" in url:
            return 409, {"ok": False, "code": "no_qualified_model_for_role", "error": "none promoted"}
        raise ConnectionError("control plane offline")

    async def _noop_launch(mid: str):
        return LaunchSpec(mid, "llama_cpp", "test", "/bin/true", [], None, EnvSpec()), "rev", None

    provider = DynamicControlPlaneProvider(http_get=fake_get)
    registry = ProcessRegistry(_noop_launch)
    dp = StudioDataPlane(registry=registry, resolve_model=provider.resolve_model)
    app = create_gateway_app(registry=registry, dataplane=dp, dynamic_provider=provider)
    client = TestClient(app)

    er409 = client.post("/api/roles/missing_role/ensure-loaded")
    assert er409.status_code == 409
    assert er409.json()["code"] == "no_qualified_model_for_role"

    er503 = client.post("/api/roles/coding_worker/ensure-loaded")
    assert er503.status_code == 503
    assert er503.json()["code"] == "control_plane_unreachable"


def test_manifest_reload_provenance_and_role_fail_closed(tmp_path) -> None:
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "idle_ttl_seconds": 600,
                "models": [
                    {
                        "id": "model-a",
                        "cmd": ["/bin/true", "--port", "${PORT}"],
                        "env": {"HIP_VISIBLE_DEVICES": "0"},
                        "engine_id": "unsloth_llama_rocm",
                        "hardware_id": "rx6800_hip",
                        "canonical_role_id": "coding_worker",
                        "config_sha256": "sha_aaa",
                        "always_resident": True,
                        "aliases": ["role:coding_worker", "role:coding_worker@rx6800_hip"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    settings, entries = load_gateway_config(manifest)
    assert settings["idle_ttl_seconds"] == 600.0
    assert entries[0].engine_id == "unsloth_llama_rocm"
    assert entries[0].hardware_id == "rx6800_hip"
    assert entries[0].config_sha256 == "sha_aaa"
    assert entries[0].always_resident is True

    mp = ReloadableManifestProvider(manifest, initial_entries=entries)
    registry = ProcessRegistry(
        mp.build_launch_factory(),
        always_resident_models=mp.always_resident_models,
    )
    dp = StudioDataPlane(
        registry=registry,
        resolve_model=mp.resolve_model,
        catalog=mp.build_catalog_provider(),
    )
    app = create_gateway_app(registry=registry, dataplane=dp, manifest_provider=mp)
    client = TestClient(app)

    tok = LAST_RESOLVED_PROVENANCE.set(None)
    etok = LAST_RESOLUTION_ERROR.set(None)
    try:
        res = mp.resolve_model("role:coding_worker@rx6800_hip")
        assert res is not None and res.model_id == "model-a"
        assert res.engine_id == "unsloth_llama_rocm"
        prov = LAST_RESOLVED_PROVENANCE.get()
        assert prov["resolved_model"] == "model-a"
        assert prov["role_id"] == "coding_worker"
        assert prov["hardware_id"] == "rx6800_hip"
        assert prov["config_sha256"] == "sha_aaa"
        assert prov["resolution_source"] == "manifest"
    finally:
        LAST_RESOLUTION_ERROR.reset(etok)
        LAST_RESOLVED_PROVENANCE.reset(tok)

    # Missing role fails closed with 409 on both ensure-loaded and dataplane.
    r_role_miss = client.post("/api/roles/vision_worker/ensure-loaded")
    assert r_role_miss.status_code == 409
    assert r_role_miss.json()["code"] == "no_qualified_model_for_role"

    r_dp_miss = client.post("/v1/completions", json={"model": "role:vision_worker", "prompt": "hi"})
    assert r_dp_miss.status_code == 409
    assert r_dp_miss.json()["error"]["code"] == "no_qualified_model_for_role"

    # Atomic manifest update + reload via /api/admin/reload-manifest
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "idle_ttl_seconds": 600,
                "models": [
                    {
                        "id": "model-b",
                        "cmd": ["/bin/true", "--port", "${PORT}"],
                        "env": {"set": {"CUDA_VISIBLE_DEVICES": "0"}, "unset": []},
                        "engine_id": "llama_cuda_sm61",
                        "hardware_id": "gtx1070",
                        "canonical_role_id": "omni_sensory",
                        "config_sha256": "sha_bbb",
                        "always_resident": True,
                        "aliases": ["role:omni_sensory", "role:omni_sensory@gtx1070"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_reload = client.post("/api/admin/reload-manifest")
    assert r_reload.status_code == 200
    assert r_reload.json()["model_count"] == 1
    assert r_reload.json()["always_resident_models"] == ["model-b"]
    assert registry.is_always_resident("model-b") is True
    assert registry.is_always_resident("model-a") is False
    assert mp.resolve_model("role:omni_sensory").model_id == "model-b"

    # Invalid YAML leaves previous manifest intact (atomic fail-closed).
    manifest.write_text("models: [invalid: yaml: :", encoding="utf-8")
    r_bad = client.post("/api/admin/reload-manifest")
    assert r_bad.status_code == 422
    assert mp.resolve_model("role:omni_sensory").model_id == "model-b"

    # invalidate-cache triggers manifest reload in Option B+ mode.
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "idle_ttl_seconds": 600,
                "models": [
                    {
                        "id": "model-c",
                        "cmd": ["/bin/true", "--port", "${PORT}"],
                        "env": {},
                        "aliases": ["role:router_triage"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    r_inv = client.post("/api/admin/invalidate-cache")
    assert r_inv.status_code == 200
    assert r_inv.json()["manifest_reloaded"] is True
    assert mp.resolve_model("role:router_triage").model_id == "model-c"


def test_realtime_websocket_has_no_hardcoded_omni_model() -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    async def _noop_launch(mid: str):
        raise AssertionError(f"must not launch hardcoded model {mid!r}")

    registry = ProcessRegistry(_noop_launch)
    dp = StudioDataPlane(registry=registry, resolve_model=lambda _: None)
    app = create_gateway_app(registry=registry, dataplane=dp)
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/v1/realtime"):
            pass
    assert exc_info.value.code == 1008
