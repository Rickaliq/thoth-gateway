"""Regression tests for bounded default ttl_seconds and HUD VRAM cache invalidation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import (
    EnvSpec,
    Generation,
    LaunchSpec,
    ProcessRegistry,
)
from thoth_gateway.dataplane.vram import VramAdmission
from thoth_gateway.dataplane.vram_probe import (
    invalidate_hw_probe_cache,
    probe_all_gpus_cached,
)
from thoth_gateway.server import create_gateway_app


def _make_spec(model_id: str, *, engine_id: str = "custom") -> LaunchSpec:
    return LaunchSpec(
        model_id=model_id,
        engine_id=engine_id,
        engine_install_id="test",
        executable=sys.executable,
        argv=["-c", "import time; time.sleep(30)"],
        cwd=None,
        env=EnvSpec(),
    )


def _fake_gpu_doc(used_mib: int, total_mib: int = 16368) -> dict:
    return {
        "vendor": "amd",
        "tooling": "drm",
        "error": None,
        "gpus": [
            {
                "index": 0,
                "vendor_index": 0,
                "vendor": "amd",
                "uuid": "amd-0000:2d:00.0",
                "name": "AMD Radeon",
                "total_mib": total_mib,
                "used_mib": used_mib,
                "free_mib": max(0, total_mib - used_mib),
            }
        ],
    }


@pytest.mark.asyncio
async def test_spawned_generation_sets_bounded_ttl_and_honors_resident(
    tmp_path: Path,
) -> None:
    async def _factory(model_id: str):
        return _make_spec(model_id), "rev1", None

    async def _ready(_gen: Generation) -> None:
        return None

    registry = ProcessRegistry(
        _factory,
        idle_ttl=600.0,
        state_dir=tmp_path / "leases",
        always_resident_models={"pinned-model"},
    )
    registry._wait_ready = _ready
    try:
        gen_normal = await registry.acquire("normal-model")
        assert gen_normal.ttl_seconds == 600.0
        assert registry.describe(gen_normal)["ttl_seconds"] == 600.0
        leases = {row["model_id"]: row for row in registry.list_leases()}
        assert leases["normal-model"]["ttl_seconds"] == 600.0
        registry.release(gen_normal)

        gen_pinned = await registry.acquire("pinned-model")
        assert gen_pinned.always_resident is True
        assert gen_pinned.ttl_seconds is None
        assert registry.describe(gen_pinned)["ttl_seconds"] is None
        leases = {row["model_id"]: row for row in registry.list_leases()}
        assert leases["pinned-model"]["ttl_seconds"] is None
        registry.release(gen_pinned)
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_ensure_spec_always_gets_bounded_ttl_even_without_idle_ttl(
    tmp_path: Path,
) -> None:
    async def _factory(model_id: str):
        return _make_spec(model_id), "rev1", None

    async def _ready(_gen: Generation) -> None:
        return None

    registry = ProcessRegistry(
        _factory,
        idle_ttl=None,
        state_dir=tmp_path / "leases",
    )
    registry._wait_ready = _ready
    try:
        spec_doc = {
            "model_id": "transient-model",
            "engine_id": "custom",
            "executable": sys.executable,
            "argv": ["-c", "import time; time.sleep(30)"],
            "hardware_id": "rx6800_hip",
        }
        gen, reloaded = await registry.ensure_spec(
            "transient-model",
            launch_spec=spec_doc,
            config_sha256="sha-1",
        )
        assert reloaded is True
        assert gen.ttl_seconds == ProcessRegistry.DEFAULT_IDLE_TTL_SECONDS
        assert gen.ttl_seconds is not None and gen.ttl_seconds > 0
        assert registry.describe(gen)["ttl_seconds"] == ProcessRegistry.DEFAULT_IDLE_TTL_SECONDS
        leases = {row["model_id"]: row for row in registry.list_leases()}
        assert leases["transient-model"]["ttl_seconds"] == ProcessRegistry.DEFAULT_IDLE_TTL_SECONDS
        registry.release(gen)

        # Fast-path hit when an active non-pinned generation somehow has ttl_seconds=None
        gen.ttl_seconds = None
        gen_same, reloaded_same = await registry.ensure_spec(
            "transient-model",
            launch_spec=spec_doc,
            config_sha256="sha-1",
        )
        assert gen_same is gen
        assert reloaded_same is False
        assert gen_same.ttl_seconds == ProcessRegistry.DEFAULT_IDLE_TTL_SECONDS
        assert registry._reaper is not None
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_ensure_spec_transient_always_resident_reverts_on_delete() -> None:
    async def _factory(model_id: str):
        return _make_spec(model_id), "rev1", None

    async def _ready(_gen: Generation) -> None:
        return None

    registry = ProcessRegistry(
        _factory,
        idle_ttl=120.0,
        always_resident_models={"manifest-pinned"},
    )
    registry._wait_ready = _ready
    app = create_gateway_app(registry=registry)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            from thoth_gateway.dataplane.spec_validation import compute_spec_config_sha256

            ls_doc = {
                "model_id": "temp-pinned",
                "engine_id": "custom",
                "hardware_id": "rx6800_hip",
                "executable": sys.executable,
                "argv": ["-c", "import time; time.sleep(30)"],
            }
            ls_sha = compute_spec_config_sha256(
                model_id="temp-pinned",
                hardware_id="rx6800_hip",
                launch_spec=ls_doc,
            )
            r = await client.post(
                "/api/admin/ensure-spec",
                json={
                    "model_id": "temp-pinned",
                    "hardware_id": "rx6800_hip",
                    "config_sha256": ls_sha,
                    "always_resident": True,
                    "launch_spec": ls_doc,
                },
            )
            assert r.status_code == 200
            assert registry.is_always_resident("temp-pinned") is True

            r_del = await client.delete("/api/admin/ensure-spec/temp-pinned")
            assert r_del.status_code == 200
            assert registry.is_always_resident("temp-pinned") is False
            assert registry.is_always_resident("manifest-pinned") is True
    finally:
        await registry.close()


@pytest.mark.asyncio
async def test_hud_vram_cache_refreshes_immediately_on_unload() -> None:
    current_used = {"mib": 13530}
    probe_calls = {"count": 0}

    async def _fake_probe() -> dict:
        probe_calls["count"] += 1
        return _fake_gpu_doc(current_used["mib"])

    vram = VramAdmission(probe=_fake_probe)
    vram.apply_settings({"vram_admission": "warn", "workstation_envelope": "work"})
    # Seed the cached probe state with high VRAM (simulating a loaded model).
    await vram._probe(force=True)
    assert vram.snapshot()["probe"]["devices"][0]["used_mib"] == 13530

    async def _factory(model_id: str):
        return _make_spec(model_id), "rev1", None

    registry = ProcessRegistry(_factory, idle_ttl=60.0, admission=vram)
    dataplane = StudioDataPlane(registry=registry, resolve_model=lambda _m: None)
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        text=True,
        start_new_session=True,
    )
    gen = Generation("heavy-model", "rev1", 65201, proc, is_rocm=False)
    gen.ready = True
    registry._active["heavy-model"] = gen
    registry._generations[proc.pid] = gen

    try:
        # While still within PROBE_TTL_SECONDS, HUD returns cached value without re-probing.
        client = TestClient(app)
        calls_before_hud = probe_calls["count"]
        hud_before = client.get("/api/runtime/hud")
        assert hud_before.status_code == 200
        assert hud_before.json()["vram"]["devices"][0]["used_mib"] == 13530
        assert probe_calls["count"] == calls_before_hud

        # Model unloads and live GPU memory drops to 730 MiB.
        current_used["mib"] = 730
        stopped = await registry.stop("heavy-model")
        assert stopped is True
        assert probe_calls["count"] > calls_before_hud
        assert vram.snapshot()["probe"]["devices"][0]["used_mib"] == 730

        # HUD reflects live post-unload VRAM immediately.
        hud_after = client.get("/api/runtime/hud")
        assert hud_after.status_code == 200
        assert hud_after.json()["active_models"] == []
        assert hud_after.json()["vram"]["devices"][0]["used_mib"] == 730
        assert hud_after.json()["vram"]["devices"][0]["free_mib"] == 16368 - 730

        # DELETE /api/admin/ensure-spec/{model_id} also forces a fresh probe even if
        # the model was already gone (e.g. VRAM dropped out-of-band).
        current_used["mib"] = 680
        r_del = client.delete("/api/admin/ensure-spec/heavy-model")
        assert r_del.status_code == 200
        hud_post_del = client.get("/api/runtime/hud")
        assert hud_post_del.status_code == 200
        assert hud_post_del.json()["vram"]["devices"][0]["used_mib"] == 680
    finally:
        await registry.close()


def test_invalidate_hw_probe_cache_clears_module_cache() -> None:
    calls = 0

    def _fake_probe(_drm_root=None):
        nonlocal calls
        calls += 1
        return _fake_gpu_doc(1000 if calls == 1 else 700)

    r1 = probe_all_gpus_cached(ttl_seconds=60.0, force=True, probe_fn=_fake_probe)
    r2 = probe_all_gpus_cached(ttl_seconds=60.0, probe_fn=_fake_probe)
    assert calls == 1
    assert r1["gpus"][0]["used_mib"] == 1000
    assert r2["gpus"][0]["used_mib"] == 1000

    invalidate_hw_probe_cache()
    r3 = probe_all_gpus_cached(ttl_seconds=60.0, probe_fn=_fake_probe)
    assert calls == 2
    assert r3["gpus"][0]["used_mib"] == 700


@pytest.mark.asyncio
async def test_unmatched_api_probes_return_local_404_without_inflating_client_errors() -> None:
    async def _factory(model_id: str):
        return _make_spec(model_id), "rev1", None

    registry = ProcessRegistry(_factory, idle_ttl=60.0)
    dataplane = StudioDataPlane(registry=registry, resolve_model=lambda _m: None)
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        text=True,
        start_new_session=True,
    )
    gen = Generation("active-model", "rev1", 65202, proc, is_rocm=False)
    gen.ready = True
    registry._active["active-model"] = gen
    registry._generations[proc.pid] = gen

    try:
        client = TestClient(app)
        for probe_path in ("/api/gpu-info", "/api/models/foo/budget"):
            resp = client.get(probe_path)
            assert resp.status_code == 404
            assert resp.json() == {"error": "not_found", "path": probe_path}
        assert gen.client_error_count == 0
    finally:
        await registry.close()
