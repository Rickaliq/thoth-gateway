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


@pytest.mark.asyncio
async def test_model_lifecycle_summary_load_unload_and_filter_bypass(tmp_path: Path) -> None:
    """Verify /api/models/configured-summary, /api/models/{id}/load|unload, and request_filters bypass."""
    from thoth_gateway.runtime.manifest_loader import ModelEntry

    mock_script = tmp_path / "mock_engine.py"
    mock_script.write_text(MOCK_ENGINE_SCRIPT, encoding="utf-8")

    entries = [
        ModelEntry(
            id="mock-a",
            cmd=[sys.executable, str(mock_script), "${PORT}"],
            aliases=["alias-a"],
        ),
        ModelEntry(
            id="mock-b",
            cmd=[sys.executable, str(mock_script), "${PORT}"],
            aliases=["alias-b"],
        ),
    ]
    registry = ProcessRegistry(build_launch_factory(entries))
    base_resolve = build_model_resolver(entries)

    def _resolve_with_filters(name: str):
        res = base_resolve(name)
        if res is not None:
            res.filters = {"stripParams": "seed"}
        return res

    dataplane = StudioDataPlane(
        registry=registry,
        resolve_model=_resolve_with_filters,
        catalog=build_catalog_provider(entries),
    )
    app = create_gateway_app(registry=registry, dataplane=dataplane)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            summary_0 = await client.get("/api/models/configured-summary")
            assert summary_0.status_code == 200
            body_0 = summary_0.json()
            assert body_0["ok"] is True
            assert body_0["runtime_state_known"] is True
            by_id_0 = {m["id"]: m for m in body_0["models"]}
            assert by_id_0["mock-a"]["active"] is False
            assert by_id_0["mock-a"]["routing_aliases"] == ["alias-a"]

            load_a = await client.post("/api/models/alias-a/load", json={"keep_alive": -1})
            assert load_a.status_code == 200
            assert load_a.json()["ok"] is True
            assert load_a.json()["model"] == "mock-a"

            summary_1 = await client.get("/api/models/configured-summary")
            by_id_1 = {m["id"]: m for m in summary_1.json()["models"]}
            assert by_id_1["mock-a"]["active"] is True
            assert by_id_1["mock-b"]["active"] is False

            # Load mock-b with stop_others=true
            load_b = await client.post(
                "/api/models/mock-b/load", json={"stop_others": True, "keep_alive": 60}
            )
            assert load_b.status_code == 200
            assert load_b.json()["model"] == "mock-b"

            summary_2 = await client.get("/api/models/configured-summary")
            by_id_2 = {m["id"]: m for m in summary_2.json()["models"]}
            assert by_id_2["mock-a"]["active"] is False
            assert by_id_2["mock-b"]["active"] is True

            # Unload mock-b (and verify idempotent 200 when already stopped)
            unload_b = await client.post("/api/models/mock-b/unload")
            assert unload_b.status_code == 200
            assert unload_b.json() == {"ok": True, "model": "mock-b", "stopped": True}

            unload_b2 = await client.post("/api/models/mock-b/unload")
            assert unload_b2.status_code == 200
            assert unload_b2.json() == {"ok": True, "model": "mock-b", "stopped": False}

            # Unknown model returns 404
            unload_missing = await client.post("/api/models/nonexistent/unload")
            assert unload_missing.status_code == 404

            # Verify request_filters provenance on chat completions
            chat_default = await client.post(
                "/v1/chat/completions",
                json={"model": "mock-a", "seed": 42, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_default.status_code == 200
            assert chat_default.headers.get("x-thoth-layers-active") == "request_filters"

            chat_raw = await client.post(
                "/v1/chat/completions",
                headers={"X-Thoth-Layer-Preset": "benchmark_raw"},
                json={"model": "mock-a", "seed": 42, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_raw.status_code == 200
            assert chat_raw.headers.get("x-thoth-layers-active") == "none"
            assert chat_raw.headers.get("x-thoth-layer-preset") == "benchmark_raw"

            # Missing model routes to the single loaded model (mock-a)
            chat_omitted = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_omitted.status_code == 200
            assert chat_omitted.json()["model"] == "mock-a"

            # Unknown model still returns 404
            chat_unknown = await client.post(
                "/v1/chat/completions",
                json={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_unknown.status_code == 404

            # Missing model when 0 models are loaded returns 400 Bad Request
            await client.post("/api/models/mock-a/unload")
            chat_no_loaded = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
            )
            assert chat_no_loaded.status_code == 400
            assert chat_no_loaded.json()["error"]["code"] == "missing_model"
    finally:
        if hasattr(registry, "stop_all"):
            await registry.stop_all()
