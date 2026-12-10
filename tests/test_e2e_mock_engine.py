"""End-to-end test for standalone thoth-gateway with thoth.yaml and a mock HTTP engine."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import httpx
import pytest

from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import ProcessRegistry
from thoth_gateway.runtime.manifest_loader import (
    build_catalog_provider,
    build_launch_factory,
    build_model_resolver,
    load_gateway_config,
    load_manifest,
)
from thoth_gateway.server import create_gateway_app


MOCK_ENGINE_SCRIPT = textwrap.dedent(
    """\
    import json
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer

    port = int(sys.argv[1])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/v1/models":
                self.wfile.write(b'{"object":"list","data":[{"id":"mock-model"}]}')
            else:
                self.wfile.write(b'{"status":"ok"}')

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/v1/chat/completions":
                resp = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": body.get("model", "mock-model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello from mock engine"},
                            "finish_reason": "stop",
                        }
                    ],
                }
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            return

    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """
)


@pytest.mark.asyncio
async def test_e2e_manifest_lazy_spawn_and_chat_completion(tmp_path: Path) -> None:
    engine_py = tmp_path / "mock_engine.py"
    engine_py.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")

    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        textwrap.dedent(
            f"""\
            models:
              - id: mock-model
                aliases: [mock-alias]
                cmd: ["{sys.executable}", "{engine_py}", "${{PORT}}"]
                health_path: /health
            """
        ),
        encoding="utf-8",
    )

    entries = load_manifest(manifest)
    registry = ProcessRegistry(build_launch_factory(entries), readiness_timeout=10.0)
    dataplane = StudioDataPlane(
        registry=registry,
        resolve_model=build_model_resolver(entries),
        catalog=build_catalog_provider(entries),
    )
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. /health
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["gateway"] == "thoth-gateway"

            # 2. /v1/models
            r_models = await client.get("/v1/models")
            assert r_models.status_code == 200
            ids = [m["id"] for m in r_models.json()["data"]]
            assert "mock-model" in ids

            # 3. /v1/chat/completions via alias -> lazy-spawns mock_engine.py
            r_chat = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-alias",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r_chat.status_code == 200, r_chat.text
            data = r_chat.json()
            assert data["choices"][0]["message"]["content"] == "hello from mock engine"

            # 4. /metrics (Prometheus exposition)
            r_metrics = await client.get("/metrics")
            assert r_metrics.status_code == 200
            body = r_metrics.text
            assert "thoth_gateway_info" in body
            assert "thoth_requests_total" in body
            assert "thoth_models_loaded 1" in body
            assert 'thoth_model_loaded{model="mock-model"' in body
    finally:
        if hasattr(registry, "stop_all"):
            await registry.stop_all()


@pytest.mark.asyncio
async def test_e2e_idle_ttl_eviction(tmp_path: Path) -> None:
    import asyncio

    engine_py = tmp_path / "mock_engine.py"
    engine_py.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")

    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        textwrap.dedent(
            f"""\
            idle_ttl_seconds: 0.25
            models:
              - id: mock-idle
                cmd: ["{sys.executable}", "{engine_py}", "${{PORT}}"]
                health_path: /health
            """
        ),
        encoding="utf-8",
    )

    settings, entries = load_gateway_config(manifest)
    assert settings["idle_ttl_seconds"] == 0.25
    registry = ProcessRegistry(
        build_launch_factory(entries),
        readiness_timeout=10.0,
        idle_ttl=settings["idle_ttl_seconds"],
    )
    dataplane = StudioDataPlane(
        registry=registry,
        resolve_model=build_model_resolver(entries),
        catalog=build_catalog_provider(entries),
    )
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_chat = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-idle", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_chat.status_code == 200, r_chat.text
            assert len(registry.snapshot()) == 1

            # Wait for idle-TTL reaper to evict the idle model
            for _ in range(30):
                if len(registry.snapshot()) == 0:
                    break
                await asyncio.sleep(0.1)
            assert len(registry.snapshot()) == 0
    finally:
        if hasattr(registry, "stop_all"):
            await registry.stop_all()
