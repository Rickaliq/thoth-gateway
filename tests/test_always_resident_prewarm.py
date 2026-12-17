"""Tests for always_resident startup pre-warm in thoth_gateway.server."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

from thoth_gateway.server import create_gateway_app


class _FakeRegistry:
    def __init__(self, resident_models: set[str], *, fail_error: Exception | None = None) -> None:
        self._always_resident_models = set(resident_models)
        self._fail_error = fail_error
        self.acquired: list[str] = []
        self.released: list[object] = []

    def reconcile_orphans(self) -> None:
        return None

    async def acquire(self, model_id: str):
        self.acquired.append(model_id)
        if self._fail_error is not None:
            raise self._fail_error
        return SimpleNamespace(model_id=model_id)

    def release(self, gen: object) -> None:
        self.released.append(gen)


def test_startup_prewarms_always_resident_models() -> None:
    reg = _FakeRegistry({"omni-router"})
    app = create_gateway_app(registry=reg)
    with TestClient(app):
        pass
    assert reg.acquired == ["omni-router"]
    assert len(reg.released) == 1


def test_startup_skips_non_resident_models() -> None:
    reg = _FakeRegistry(set())
    app = create_gateway_app(registry=reg)
    with TestClient(app):
        pass
    assert reg.acquired == []
    assert reg.released == []


def test_startup_prewarm_vram_denial_does_not_crash() -> None:
    reg = _FakeRegistry({"omni-router"}, fail_error=RuntimeError("BUSY_GAMING: insufficient VRAM headroom"))
    app = create_gateway_app(registry=reg)
    with TestClient(app) as client:
        resp = client.get("/healthz")
        assert resp.status_code in (200, 404)
    assert reg.acquired == ["omni-router"]
    assert reg.released == []
