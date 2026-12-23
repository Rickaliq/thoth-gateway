"""Contract tests ensuring 0-thoth never auto-spawns models on boot."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from thoth_gateway.server import create_gateway_app


class _FakeRegistry:
    def __init__(self, resident_models: set[str], *, fail_error: Exception | None = None) -> None:
        self._always_resident_models = set(resident_models)
        self._fail_error = fail_error
        self.acquired: list[str] = []
        self.released: list[object] = []
        self.reconciled = False

    def reconcile_orphans(self) -> None:
        self.reconciled = True

    async def acquire(self, model_id: str):
        self.acquired.append(model_id)
        if self._fail_error is not None:
            raise self._fail_error
        return SimpleNamespace(model_id=model_id)

    def release(self, gen: object) -> None:
        self.released.append(gen)


def test_startup_never_autospawns_always_resident_models() -> None:
    reg = _FakeRegistry({"omni-router", "vl-2b"})
    app = create_gateway_app(registry=reg)
    with TestClient(app):
        pass
    assert reg.reconciled is True
    assert reg.acquired == []
    assert reg.released == []


def test_startup_skips_non_resident_models() -> None:
    reg = _FakeRegistry(set())
    app = create_gateway_app(registry=reg)
    with TestClient(app):
        pass
    assert reg.reconciled is True
    assert reg.acquired == []
    assert reg.released == []


def test_health_exposes_git_sha_and_started_at() -> None:
    reg = _FakeRegistry(set())
    app = create_gateway_app(registry=reg)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert isinstance(body.get("git_sha"), str) and body["git_sha"]
        assert isinstance(body.get("started_at"), str) and body["started_at"].endswith("Z")
