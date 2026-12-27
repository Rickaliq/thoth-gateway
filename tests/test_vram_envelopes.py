"""Tests for dynamic workstation envelope VRAM safety margins in VramAdmission."""
from __future__ import annotations

import pytest

from thoth_gateway.dataplane.vram import VramAdmission


def test_workstation_envelope_margins() -> None:
    vram = VramAdmission()
    assert vram.effective_margin_mib("amd") == 2048
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("idle")
    assert vram.effective_margin_mib("amd") == 2048
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("heavy")
    assert vram.effective_margin_mib("amd") == 16384
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("gaming")
    assert vram.effective_margin_mib("amd") == 16384
    assert vram.effective_margin_mib("nvidia") == 0

    with pytest.raises(ValueError):
        vram.set_workstation_envelope("unknown")


def test_dynamic_amd_desktop_vram_policy_and_device_rows() -> None:
    from thoth_gateway.dataplane.vram_selection import (
        DEFAULT_AMD_DESKTOP_LEEWAY_MIB,
        DEFAULT_AMD_MAX_MODEL_BUDGET_MIB,
        DEFAULT_AMD_MIN_RESERVE_MIB,
        compute_amd_desktop_vram_policy,
        device_rows,
    )

    # 1. Light desktop (< 1 GiB): floor reserve 2048 MiB, capped at 14336 MiB budget.
    light = compute_amd_desktop_vram_policy(total_mib=16384, used_mib=800, engine_used_mib=0)
    assert light == {
        "desktop_used_mib": 800,
        "effective_reserve_mib": DEFAULT_AMD_MIN_RESERVE_MIB,
        "effective_max_model_budget_mib": DEFAULT_AMD_MAX_MODEL_BUDGET_MIB,
        "available_for_models_mib": DEFAULT_AMD_MAX_MODEL_BUDGET_MIB,
    }

    # 2. Heavy desktop (> 1 GiB): reserve grows to desktop_used + 1024 MiB leeway.
    heavy_desk = compute_amd_desktop_vram_policy(total_mib=16384, used_mib=3072, engine_used_mib=0)
    assert heavy_desk == {
        "desktop_used_mib": 3072,
        "effective_reserve_mib": 3072 + DEFAULT_AMD_DESKTOP_LEEWAY_MIB,
        "effective_max_model_budget_mib": 16384 - 4096,
        "available_for_models_mib": 12288,
    }

    # 3. Loaded engine is NOT double-counted as desktop usage.
    with_engine = compute_amd_desktop_vram_policy(
        total_mib=16368, used_mib=13300, engine_used_mib=12500
    )
    assert with_engine["desktop_used_mib"] == 800
    assert with_engine["effective_reserve_mib"] == 2048
    assert with_engine["effective_max_model_budget_mib"] == 14320
    assert with_engine["available_for_models_mib"] == 1820

    devices = [
        {"index": 0, "vendor": "amd", "total_mib": 16368, "used_mib": 13300, "free_mib": 3068},
        {"index": 1, "vendor": "nvidia", "total_mib": 8192, "used_mib": 1000, "free_mib": 7192},
    ]
    rows, available, total_margin = device_rows(
        devices,
        reserved={},
        margin_for_vendor=lambda v: 2048 if v == "amd" else 0,
        engine_used_by_device={0: 12500},
        dynamic_amd_desktop=True,
    )
    assert rows[0]["desktop_used_mib"] == 800
    assert rows[0]["engine_used_mib"] == 12500
    assert rows[0]["margin_mib"] == 2048
    assert rows[0]["available_mib"] == 1820
    # NVIDIA stays untouched.
    assert rows[1]["margin_mib"] == 0
    assert rows[1]["available_mib"] == 7192
    assert "desktop_used_mib" not in rows[1]
    assert available == 1820 + 7192
    assert total_margin == 2048

    # 4. heavy/gaming full-block envelope (margin >= 16384) still returns 0 available for AMD.
    rows_blocked, avail_blocked, margin_blocked = device_rows(
        devices[:1],
        reserved={},
        margin_for_vendor=lambda _v: 16384,
        engine_used_by_device={0: 0},
        dynamic_amd_desktop=True,
    )
    assert rows_blocked[0]["available_mib"] == 0
    assert avail_blocked == 0
    assert margin_blocked == 16384


def test_admin_workstation_envelope_endpoint(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from thoth_gateway.dataplane.vram import VramAdmission
    from thoth_gateway.server import create_gateway_app

    class _DummyRegistry:
        def __init__(self) -> None:
            self.vram = VramAdmission()

        def snapshot(self) -> list:
            return []

    app = create_gateway_app(registry=_DummyRegistry())
    client = TestClient(app)

    r_ok = client.post("/api/admin/workstation-envelope", json={"envelope": "gaming"})
    assert r_ok.status_code == 200
    data = r_ok.json()
    assert data["ok"] is True
    assert data["envelope"] == "gaming"
    assert data["amd_margin_mib"] == 16384

    r_bad = client.post("/api/admin/workstation-envelope", json={"envelope": "invalid_mode"})
    assert r_bad.status_code == 400


def test_cli_retires_legacy_proxy_port_and_defaults_resolver_none(monkeypatch) -> None:
    import asyncio

    from thoth_gateway import cli

    with pytest.raises(SystemExit, match="retired"):
        asyncio.run(cli._serve_async("127.0.0.1", 18380, legacy_proxy_port=2000))

    captured: dict = {}

    async def _fake_serve_async(host, port, legacy_proxy_port=None, **kwargs):
        captured["resolver_url"] = kwargs.get("resolver_url")
        captured["legacy_proxy_port"] = legacy_proxy_port

    monkeypatch.setattr(cli, "_serve_async", _fake_serve_async)
    monkeypatch.delenv("THOTH_RESOLVER_URL", raising=False)
    monkeypatch.delenv("THOTH_CONFIG", raising=False)
    cli.main(["serve"])
    assert captured["resolver_url"] is None
    assert captured["legacy_proxy_port"] is None
