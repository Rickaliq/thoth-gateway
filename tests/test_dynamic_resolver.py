from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from thoth_gateway.runtime.dynamic_resolver import DynamicControlPlaneProvider, parse_role_selector
from thoth_gateway.runtime.manifest_loader import ModelEntry
from thoth_gateway.server import create_gateway_app


def test_parse_role_selector():
    assert parse_role_selector("role:coding_worker") == ("coding_worker", "auto")
    assert parse_role_selector("role:summarizer_reducer@gtx1070_vulkan0") == (
        "summarizer_reducer",
        "gtx1070_vulkan0",
    )
    assert parse_role_selector("qwen-coder-14b") is None


def test_dynamic_resolver_caches_invalidates_and_falls_back():
    calls: list[str] = []

    def fake_get(url: str) -> tuple[int, dict]:
        calls.append(url)
        if "/api/roles/coding_worker/resolve" in url:
            return 200, {
                "ok": True,
                "model_id": "qwen-coder-14b",
                "studio_model_id": "qwen-coder-14b:no-think-precise",
                "canonical_role_id": "coding_worker",
                "engine_id": "llama_cpp",
                "hardware_id": "rx6800_vulkan1",
                "config_sha256": "abc123def456",
                "launch_spec": {
                    "schema_version": 1,
                    "model_id": "qwen-coder-14b:no-think-precise",
                    "engine_id": "llama_cpp",
                    "engine_install_id": "llama_cpp",
                    "executable": "/usr/local/bin/llama-server",
                    "argv": ["--model", "/models/qwen.gguf", "--port", {"runtime": "port"}],
                    "cwd": "/usr/local/bin",
                    "env": {"set": {"CUDA_VISIBLE_DEVICES": ""}, "unset": []},
                },
            }
        if "/api/roles/unknown_role/resolve" in url:
            return 409, {"ok": False, "code": "no_qualified_model_for_role"}
        raise ConnectionError("offline")

    fb = [
        ModelEntry(
            id="fallback-small",
            cmd=["/bin/echo", "--port", "${PORT}"],
        )
    ]
    provider = DynamicControlPlaneProvider(
        resolver_url="http://127.0.0.1:18381",
        fallback_entries=fb,
        http_get=fake_get,
    )

    resolved = provider.resolve_model("role:coding_worker")
    assert resolved is not None
    assert resolved.model_id == "qwen-coder-14b:no-think-precise"
    assert resolved.routing_revision == "abc123def456"

    # Cached on second call
    provider.resolve_model("role:coding_worker")
    assert len(calls) == 1

    # Cache invalidation forces re-fetch
    inv = provider.invalidate_cache()
    assert inv["roles_cleared"] == 1
    provider.resolve_model("role:coding_worker")
    assert len(calls) == 2

    # Unqualified role fails closed (no fallback)
    assert provider.resolve_model("role:unknown_role") is None

    # Fallback manifest works when control plane is unreachable for explicit fallback model
    fb_res = provider.resolve_model("fallback-small")
    assert fb_res is not None
    assert fb_res.model_id == "fallback-small"
    assert provider.get_provenance("fallback-small")["resolution_source"] == "fallback-manifest"

    # Launch factory builds LaunchSpec
    spec, rev, _ = asyncio.run(provider.build_launch_factory()("qwen-coder-14b:no-think-precise"))
    assert spec.model_id == "qwen-coder-14b:no-think-precise"
    assert rev == "abc123def456"


def test_server_role_endpoints():
    def fake_get(url: str) -> tuple[int, dict]:
        if "/api/roles/coding_worker/resolve" in url:
            return 200, {
                "ok": True,
                "model_id": "qwen-coder-14b",
                "studio_model_id": "qwen-coder-14b:no-think-precise",
                "canonical_role_id": "coding_worker",
                "engine_id": "llama_cpp",
                "hardware_id": "rx6800_vulkan1",
                "config_sha256": "deadbeef",
                "launch_spec": {
                    "schema_version": 1,
                    "model_id": "qwen-coder-14b:no-think-precise",
                    "engine_id": "llama_cpp",
                    "engine_install_id": "llama_cpp",
                    "executable": "/usr/local/bin/llama-server",
                    "argv": ["--port", {"runtime": "port"}],
                },
            }
        return 409, {"ok": False, "code": "no_qualified_model_for_role"}

    provider = DynamicControlPlaneProvider(http_get=fake_get)
    app = create_gateway_app(dynamic_provider=provider)
    client = TestClient(app)

    r_ok = client.post("/api/roles/coding_worker/ensure-loaded")
    assert r_ok.status_code == 200
    assert r_ok.json()["model_id"] == "qwen-coder-14b:no-think-precise"
    assert r_ok.json()["config_sha256"] == "deadbeef"

    r_miss = client.post("/api/roles/vision_worker/ensure-loaded")
    assert r_miss.status_code == 409
    assert r_miss.json()["code"] == "no_qualified_model_for_role"

    r_inv = client.post("/api/admin/invalidate-cache")
    assert r_inv.status_code == 200
    assert r_inv.json()["dynamic_resolver_enabled"] is True


def test_validate_spec_requires_explicit_hardware_id_and_warns_defaults():
    app = create_gateway_app()
    client = TestClient(app)

    r_missing = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "test-model",
            "launch_spec": {
                "executable": "/usr/local/bin/llama-server",
                "argv": ["--port", {"runtime": "port"}],
            },
        },
    )
    assert r_missing.status_code == 422
    assert r_missing.json()["code"] == "missing_hardware_id"

    r_auto = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "test-model",
            "hardware_id": "auto",
            "launch_spec": {
                "executable": "/usr/local/bin/llama-server",
                "argv": ["--port", {"runtime": "port"}],
            },
        },
    )
    assert r_auto.status_code == 422
    assert r_auto.json()["code"] == "missing_hardware_id"

    r_ok = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "test-model",
            "launch_spec": {
                "hardware_id": "nvidia_cuda",
                "executable": "/usr/local/bin/llama-server",
                "argv": ["--port", {"runtime": "port"}],
            },
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["hardware_id"] == "nvidia_cuda"
    assert len(r_ok.json()["warnings"]) == 2

