"""Tests for standalone request accounting DB resolution and metadata-only logging."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from thoth_gateway.dataplane.accounting import Accounting, get_accounting
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import ProcessRegistry
from thoth_gateway.runtime.manifest_loader import load_gateway_config
from thoth_gateway.server import create_gateway_app


def test_get_accounting_uses_explicit_path_and_env(tmp_path: Path, monkeypatch) -> None:
    db_arg = tmp_path / "explicit.sqlite3"
    acc_arg = get_accounting(db_arg)
    assert isinstance(acc_arg, Accounting)
    assert Path(acc_arg.path) == db_arg.resolve()
    assert db_arg.is_file()

    db_env = tmp_path / "env.sqlite3"
    monkeypatch.setenv("THOTH_ACCOUNTING_DB", str(db_env))
    acc_env = get_accounting()
    assert Path(acc_env.path) == db_env.resolve()
    assert db_env.is_file()


def test_manifest_loader_parses_accounting_db(tmp_path: Path) -> None:
    manifest = tmp_path / "thoth.yaml"
    db_path = tmp_path / "proxy-accounting.sqlite3"
    manifest.write_text(
        f"""
idle_ttl_seconds: 120
accounting_db: "{db_path}"
models: []
""",
        encoding="utf-8",
    )
    settings, entries = load_gateway_config(manifest)
    assert settings["accounting_db"] == str(db_path)
    assert entries == []


@pytest.mark.asyncio
async def test_local_requests_without_identity_resolver_are_recorded(tmp_path: Path) -> None:
    db_path = tmp_path / "proxy-accounting.sqlite3"
    accounting = Accounting(str(db_path))

    async def _noop_factory(model_id: str):
        raise AssertionError(f"should not spawn {model_id}")

    registry = ProcessRegistry(_noop_factory)
    dataplane = StudioDataPlane(
        registry=registry,
        resolve_model=lambda _m: None,
        accounting=accounting,
    )
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/chat/completions", json={"model": "missing-model", "messages": []})
            assert resp.status_code == 404
        await asyncio.to_thread(accounting.flush)
    finally:
        await dataplane.close()

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT state, status, payload FROM requests").fetchall()
    assert len(rows) == 1
    state, status, _payload = rows[0]
    assert status == 404
    assert state == "rejected"


@pytest.mark.asyncio
async def test_active_engine_provider_prevents_double_counting_loaded_model() -> None:
    async def _probe():
        return {
            "vendor": "amd",
            "tooling": "drm",
            "gpus": [
                {
                    "index": 0,
                    "vendor_index": 0,
                    "vendor": "amd",
                    "uuid": "amd-0",
                    "name": "RX 6800",
                    "total_mib": 16368,
                    "used_mib": 13300,
                    "free_mib": 3068,
                }
            ],
        }

    from thoth_gateway.dataplane.registry import Generation
    from thoth_gateway.dataplane.vram import VramAdmission
    from thoth_gateway.runtime.launch_spec import EnvSpec, LaunchSpec

    async def _noop_factory(_model_id: str):
        raise AssertionError("unused")

    vram = VramAdmission(probe=_probe)
    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "workstation_envelope": "work",
            "vram_estimates": {"small-model": 1500},
        }
    )
    reg = ProcessRegistry(_noop_factory, admission=vram)
    fake_proc = SimpleNamespace(pid=12345, poll=lambda: None, returncode=None)
    gen = Generation("resident-model", "r1", 19000, fake_proc, is_rocm=True, gpu_cooldown_key="amd")
    gen.ready = True
    gen.vram = {"devices": [{"index": 0, "used_mib": 13300, "delta_mib": 12500}]}
    reg._active["resident-model"] = gen

    spec = LaunchSpec(
        model_id="small-model",
        engine_id="unsloth_llama_rocm",
        engine_install_id="test",
        executable="/usr/bin/fake",
        argv=["--device", "ROCm0"],
        cwd=None,
        env=EnvSpec(set={"HIP_VISIBLE_DEVICES": "0"}),
    )
    tok = await vram.admit(spec)
    assert tok is not None
    last = vram.snapshot()["last_admission"]
    assert last["decision"] == "admitted"
    assert last["devices"][0]["desktop_used_mib"] == 800
    assert last["devices"][0]["engine_used_mib"] == 12500
    assert last["devices"][0]["margin_mib"] == 2048
    assert last["available_mib"] == 1820
    vram.release(tok)


@pytest.mark.asyncio
async def test_runtime_lanes_exposes_per_engine_vram_fields() -> None:
    from thoth_gateway.dataplane.registry import Generation

    async def _noop_factory(_model_id: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(_noop_factory)
    fake_proc = SimpleNamespace(pid=22334, poll=lambda: None, returncode=None)
    gen = Generation(
        "qwen4-test",
        "r1",
        19001,
        fake_proc,
        is_rocm=True,
        gpu_cooldown_key="amd",
        hardware_id="rx6800_hip",
        device="ROCm0",
    )
    gen.ready = True
    gen.vram = {
        "estimate_mib": 12544,
        "observed_mib": 12800,
        "devices": [{"index": 0, "used_mib": 13600, "delta_mib": 12800}],
    }
    reg._active["qwen4-test"] = gen

    dataplane = StudioDataPlane(registry=reg, resolve_model=lambda _m: None)
    app = create_gateway_app(registry=reg, dataplane=dataplane)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/runtime/lanes")
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["running"]) == 1
        row = payload["running"][0]
        assert row["hardware_id"] == "rx6800_hip"
        assert row["vram_used_mib"] == 12800
        assert row["vram_used_gib"] == 12.5
        assert row["estimated_vram_gib"] == 12.25
    finally:
        await dataplane.close()
