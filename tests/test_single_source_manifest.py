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
    assert provider._infer_fallback_hardware_id("rocm-model") == "amd_hip"
    assert provider._infer_fallback_hardware_id("hip-model") == "amd_hip"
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
                        "hardware_id": "nvidia_cuda",
                        "canonical_role_id": "omni_sensory",
                        "config_sha256": "sha_bbb",
                        "always_resident": True,
                        "aliases": ["role:omni_sensory", "role:omni_sensory@nvidia_cuda"],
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

    # invalidate-cache fails closed (422) on invalid YAML while preserving prior manifest.
    manifest.write_text("models: [broken: :", encoding="utf-8")
    r_inv_bad = client.post("/api/admin/invalidate-cache")
    assert r_inv_bad.status_code == 422
    assert r_inv_bad.json()["ok"] is False
    assert r_inv_bad.json()["manifest_reloaded"] is False
    assert r_inv_bad.json()["code"] == "manifest_reload_failed"
    assert mp.resolve_model("role:router_triage").model_id == "model-c"

    # invalidate-cache fails closed (503) when manifest disappears.
    manifest.unlink()
    r_inv_missing = client.post("/api/admin/invalidate-cache")
    assert r_inv_missing.status_code == 503
    assert r_inv_missing.json()["ok"] is False
    assert r_inv_missing.json()["manifest_reloaded"] is False
    assert r_inv_missing.json()["code"] == "manifest_not_found"


def test_omni_sensory_gtx1070_cuda0_provenance_headers_and_ensure_loaded(tmp_path) -> None:
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        "# AUTO-GENERATED by control-plane LaunchSpecCompiler.export_thoth_manifest() - DO NOT EDIT BY HAND.\n"
        + yaml.safe_dump(
            {
                "version": 1,
                "idle_ttl_seconds": 600,
                "models": [
                    {
                        "id": "lfm3-omni-2b:no-think-precise",
                        "cmd": ["/bin/true", "--port", "${PORT}", "--host", "${HOST}"],
                        "env": {"CUDA_VISIBLE_DEVICES": "0"},
                        "cwd": "/tmp",
                        "health_path": "/health",
                        "ready_timeout": 300,
                        "always_resident": True,
                        "engine_id": "llama_cuda_sm61",
                        "hardware_id": "gtx1070_cuda0",
                        "canonical_role_id": "omni_sensory",
                        "vram_estimate_mib": 2400,
                        "config_sha256": "deadbeef" * 8,
                        "aliases": ["role:omni_sensory", "role:omni_sensory@gtx1070_cuda0"],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    _, entries = load_gateway_config(manifest)
    assert entries[0].hardware_id == "gtx1070_cuda0"
    assert entries[0].placement_id == "gtx1070_cuda0"
    assert entries[0].vram_estimate_mib == 2400

    class _FakeGen:
        def __init__(self) -> None:
            self.inflight = 1

    class _FakeRegistry:
        def __init__(self) -> None:
            self._always_resident_models = {"lfm3-omni-2b:no-think-precise"}
            self.acquired: list[str] = []
            self.released: list[_FakeGen] = []

        def set_always_resident(self, model_id: str, enabled: bool = True) -> None:
            if enabled:
                self._always_resident_models.add(model_id)
            else:
                self._always_resident_models.discard(model_id)

        async def acquire(self, model_id: str):
            self.acquired.append(model_id)
            return _FakeGen()

        def release(self, gen: _FakeGen) -> None:
            gen.inflight = max(0, gen.inflight - 1)
            self.released.append(gen)

    mp = ReloadableManifestProvider(manifest, initial_entries=entries)
    reg = _FakeRegistry()
    app = create_gateway_app(registry=reg, manifest_provider=mp)  # type: ignore[arg-type]
    client = TestClient(app)

    r = client.post("/api/roles/omni_sensory/ensure-loaded?hardware_id=gtx1070_cuda0")
    assert r.status_code == 200
    body = r.json()
    assert body["model_id"] == "lfm3-omni-2b:no-think-precise"
    assert body["hardware_id"] == "gtx1070_cuda0"
    assert body["resolution_source"] == "manifest"
    assert reg.acquired == ["lfm3-omni-2b:no-think-precise"]
    assert r.headers["x-thoth-resolved-model"] == "lfm3-omni-2b:no-think-precise"
    assert r.headers["x-thoth-role"] == "omni_sensory"
    assert r.headers["x-thoth-config-hash"] == "deadbeef" * 8
    assert r.headers["x-thoth-resolution-source"] == "manifest"


def test_ensure_loaded_surfaces_registry_error() -> None:
    from thoth_gateway.dataplane.registry import RegistryError

    def fake_get(url: str) -> tuple[int, dict]:
        return 200, {
            "ok": True,
            "model_id": "m1",
            "studio_model_id": "m1",
            "canonical_role_id": "coding_worker",
            "hardware_id": "rx6800_hip",
            "config_sha256": "abc",
        }

    class _FailingRegistry:
        async def acquire(self, model_id: str):
            raise RegistryError(f"failed to start {model_id}")

    provider = DynamicControlPlaneProvider(http_get=fake_get)
    app = create_gateway_app(registry=_FailingRegistry(), dynamic_provider=provider)  # type: ignore[arg-type]
    client = TestClient(app)

    r_err = client.post("/api/roles/coding_worker/ensure-loaded")
    assert r_err.status_code == 502
    assert r_err.json()["ok"] is False
    assert r_err.json()["code"] == "engine_unavailable"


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

    # Explicit unresolved role selector also fails closed with 1008 without acquiring.
    with pytest.raises(WebSocketDisconnect) as exc_role:
        with client.websocket_connect("/v1/realtime?model=role:omni_sensory"):
            pass
    assert exc_role.value.code == 1008


def test_realtime_websocket_logs_and_closes_1011_on_resolver_exception(caplog) -> None:
    import logging

    import pytest
    from starlette.websockets import WebSocketDisconnect

    async def _noop_launch(mid: str):
        raise AssertionError(f"must not launch {mid!r}")

    def _broken_resolver(requested: str):
        raise RuntimeError(f"resolver exploded for {requested}")

    registry = ProcessRegistry(_noop_launch)
    dp = StudioDataPlane(registry=registry, resolve_model=_broken_resolver)
    app = create_gateway_app(registry=registry, dataplane=dp)
    client = TestClient(app)

    with caplog.at_level(logging.ERROR, logger="thoth_gateway.server"):
        with pytest.raises(WebSocketDisconnect) as exc_default:
            with client.websocket_connect("/v1/realtime"):
                pass
    assert exc_default.value.code == 1011
    assert "Failed to resolve default role:omni_sensory" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="thoth_gateway.server"):
        with pytest.raises(WebSocketDisconnect) as exc_explicit:
            with client.websocket_connect("/v1/realtime?model=role:omni_sensory"):
                pass
    assert exc_explicit.value.code == 1011
    assert "Failed to resolve model 'role:omni_sensory'" in caplog.text


def test_manifest_alias_thinking_defaults_override_shared_model(tmp_path: Path) -> None:
    import yaml

    from thoth_gateway.runtime.manifest_loader import (
        build_catalog_provider,
        build_model_resolver,
        load_gateway_config,
    )

    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "models": [
                    {
                        "id": "shared-qwen4",
                        "cmd": ["/bin/echo", "${PORT}"],
                        "aliases": [
                            "role:coding_worker",
                            "role:coding_worker@rx6800_hip",
                            "role:summarizer_reducer",
                            "role:summarizer_reducer@rx6800_hip",
                        ],
                        "thinking_defaults": {
                            "thinking_control": "hybrid",
                            "enable_thinking": True,
                            "reasoning_effort": "high",
                        },
                        "alias_thinking_defaults": {
                            "role:summarizer_reducer": {
                                "thinking_control": "hybrid",
                                "enable_thinking": False,
                                "reasoning_effort": "off",
                            },
                            "role:summarizer_reducer@rx6800_hip": {
                                "thinking_control": "hybrid",
                                "enable_thinking": False,
                                "reasoning_effort": "off",
                            },
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    _, entries = load_gateway_config(manifest)
    resolver = build_model_resolver(entries)

    assert resolver("shared-qwen4").thinking_defaults == {
        "thinking_control": "hybrid",
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert resolver("role:coding_worker").thinking_defaults == {
        "thinking_control": "hybrid",
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert resolver("role:summarizer_reducer").thinking_defaults == {
        "thinking_control": "hybrid",
        "enable_thinking": False,
        "reasoning_effort": "off",
    }
    assert resolver("role:summarizer_reducer@rx6800_hip").thinking_defaults == {
        "thinking_control": "hybrid",
        "enable_thinking": False,
        "reasoning_effort": "off",
    }
    assert resolver("role:summarizer_reducer@auto").thinking_defaults == {
        "thinking_control": "hybrid",
        "enable_thinking": False,
        "reasoning_effort": "off",
    }
    catalog = build_catalog_provider(entries)()
    assert "role:summarizer_reducer" in catalog[0]["alias_thinking_defaults"]

    bad_manifest = tmp_path / "bad_thoth.yaml"
    bad_manifest.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "models": [
                    {
                        "id": "bad",
                        "cmd": ["/bin/echo"],
                        "alias_thinking_defaults": "not-a-mapping",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="alias_thinking_defaults must be a mapping"):
        load_gateway_config(bad_manifest)
