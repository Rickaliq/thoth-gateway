"""Tests for always_resident idle-reap exemption and /v1/realtime WebSocket proxy."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
import websockets
from fastapi.testclient import TestClient

from thoth_gateway.dataplane.registry import LaunchSpec, ProcessRegistry
from thoth_gateway.runtime.manifest_loader import load_gateway_config
from thoth_gateway.server import create_gateway_app


def test_manifest_parses_always_resident(tmp_path: Path) -> None:
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        """
idle_ttl_seconds: 60
models:
  - id: omni-router
    cmd: ["python3", "-m", "http.server", "${PORT}"]
    always_resident: true
  - id: temp-model
    cmd: ["python3", "-m", "http.server", "${PORT}"]
""",
        encoding="utf-8",
    )
    settings, entries = load_gateway_config(manifest)
    assert settings["idle_ttl_seconds"] == 60.0
    by_id = {e.id: e for e in entries}
    assert by_id["omni-router"].always_resident is True
    assert by_id["temp-model"].always_resident is False


@pytest.mark.asyncio
async def test_always_resident_skips_idle_reap() -> None:
    async def _launch(model_id: str):
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        spec = LaunchSpec(
            model_id=model_id,
            engine_id="custom",
            engine_install_id="test",
            executable=sys.executable,
            argv=["-c", "import time; time.sleep(30)"],
            cwd=None,
            env={"set": {}, "unset": []},
        )
        return spec, "http://127.0.0.1:1", None

    registry = ProcessRegistry(
        _launch,
        idle_ttl=0.1,
        always_resident_models={"omni-router"},
    )
    try:
        # Inject two active mock generations directly without waiting for HTTP health
        p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
        p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], text=True)
        from thoth_gateway.dataplane.registry import Generation

        g1 = Generation("omni-router", "r1", 65001, p1, always_resident=True)
        g2 = Generation("temp-model", "r1", 65002, p2, always_resident=False)
        g1.ready = True
        g2.ready = True
        g1.last_used = 0.0
        g2.last_used = 0.0
        registry._active = {"omni-router": g1, "temp-model": g2}
        registry._generations = {p1.pid: g1, p2.pid: g2}

        reaper = asyncio.create_task(registry._reap_idle())
        await asyncio.sleep(0.25)
        registry._closed = True
        reaper.cancel()
        try:
            await reaper
        except asyncio.CancelledError:
            pass

        assert "omni-router" in registry._active
        assert "temp-model" not in registry._active
    finally:
        for gen in list(registry._generations.values()):
            if gen.process.poll() is None:
                gen.process.terminate()
                gen.process.wait(timeout=3)


@pytest.mark.asyncio
async def test_realtime_websocket_proxy_relays_messages() -> None:
    async def _echo_realtime(ws):
        async for msg in ws:
            payload = json.loads(msg)
            await ws.send(json.dumps({"type": "echo", "received": payload}))

    server = await websockets.serve(_echo_realtime, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    class _FakeGen:
        def __init__(self, p: int) -> None:
            self.model_id = "omni-router"
            self.port = p
            self.inflight = 0

    class _FakeRegistry:
        def __init__(self, p: int) -> None:
            self._gen = _FakeGen(p)
            self._active = {"omni-router": self._gen}
            self._always_resident_models = {"omni-router"}
            self.released = False

        async def acquire(self, model_id: str):
            assert model_id == "omni-router"
            self._gen.inflight += 1
            return self._gen

        def release(self, gen) -> None:
            gen.inflight = max(0, gen.inflight - 1)
            self.released = True

    fake_reg = _FakeRegistry(port)
    app = create_gateway_app(registry=fake_reg)  # type: ignore[arg-type]

    try:
        def _run_client() -> dict:
            with TestClient(app) as client:
                with client.websocket_connect("/v1/realtime?model=omni-router") as ws:
                    ws.send_text(json.dumps({"type": "ping"}))
                    return json.loads(ws.receive_text())

        reply = await asyncio.to_thread(_run_client)
        assert reply == {"type": "echo", "received": {"type": "ping"}}
        assert fake_reg.released is True
        assert fake_reg._gen.inflight == 0
    finally:
        server.close()
        await server.wait_closed()
