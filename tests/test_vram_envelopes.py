"""Tests for dynamic workstation envelope VRAM safety margins in VramAdmission."""
from __future__ import annotations

import pytest

from thoth_gateway.dataplane.vram import VramAdmission


def test_workstation_envelope_margins() -> None:
    vram = VramAdmission()
    assert vram.effective_margin_mib("amd") >= 2560
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("idle")
    assert vram.effective_margin_mib("amd") == 1024
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("heavy")
    assert vram.effective_margin_mib("amd") == 16384
    assert vram.effective_margin_mib("nvidia") == 0

    vram.set_workstation_envelope("gaming")
    assert vram.effective_margin_mib("amd") == 16384
    assert vram.effective_margin_mib("nvidia") == 0

    with pytest.raises(ValueError):
        vram.set_workstation_envelope("unknown")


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
