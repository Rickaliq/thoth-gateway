"""Tests for Phase 1 runtime stream guards, advisory loop flags, and ctx_per_slot exposure."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from thoth_gateway.dataplane.compat import openai_model
from thoth_gateway.dataplane.dataplane import ResolvedModel, StudioDataPlane
from thoth_gateway.dataplane.runtime_defaults import RUNTIME_DEFAULTS
from thoth_gateway.dataplane.stream_guards import (
    LoopFlagDetector,
    compute_context_slot_metrics,
)


def _sse_chunk(delta: dict, *, finish_reason: str | None = None) -> bytes:
    payload = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class _StubRegistry:
    def __init__(self, generation=None, *, snapshots=None):
        self._gen = generation
        self._snapshots = list(snapshots or [])

    def snapshot(self):
        return list(self._snapshots)

    def active(self, model_id: str):
        return self._gen if self._gen and self._gen.model == model_id else None

    def generation(self, model_id: str):
        return self.active(model_id)

    def describe(self, generation):
        return {
            "model": generation.model,
            "state": "ready",
            "ready": True,
            "pid": 1234,
            "port": 18080,
        }

    async def acquire(self, model_id: str):
        return self._gen

    def release(self, generation):
        pass


class _StubGen:
    def __init__(self, model: str = "m1", upstream: str = "http://engine.local", argv=None):
        self.model = model
        self.upstream = upstream
        self.ready = True
        self.launched_argv = list(argv or [])
        self.launched_env = {}
        self.launched_env_unset = []
        self.revision = "manifest"
        self.config_sha256 = "abc"
        self.engine_id = "llama_cpp"
        self.hardware_id = "rx6800_hip"
        self.canonical_role_id = "coding_worker"
        self.device = "ROCm0"
        self.ttl_seconds = 600


class _AsyncChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[tuple[float, bytes]]):
        self._chunks = chunks

    async def __aiter__(self):
        for delay, data in self._chunks:
            if delay > 0:
                await asyncio.sleep(delay)
            yield data


def _make_dp(
    handler,
    *,
    stream_idle_timeout: float | None = 30.0,
    max_turn_wall_seconds: float | None = 120.0,
    loop_flag_enabled: bool = True,
    argv=None,
    catalog_rows=None,
):
    gen = _StubGen("m1", "http://engine.local", argv=argv)
    reg = _StubRegistry(
        gen,
        snapshots=[{"model": "m1", "state": "ready", "ready": True, "pid": 1234, "port": 18080}],
    )
    dp = StudioDataPlane(
        reg,
        lambda req: ResolvedModel(model_id="m1", engine_id="llama_cpp"),
        catalog=(lambda: list(catalog_rows or [])),
        stream_idle_timeout=stream_idle_timeout,
        max_turn_wall_seconds=max_turn_wall_seconds,
        loop_flag_enabled=loop_flag_enabled,
    )
    old_client = dp.client
    dp.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return dp, old_client


async def _call_asgi(dp: StudioDataPlane, method: str, path: str, body: bytes = b""):
    sent: list[dict] = []
    body_sent = False
    keep_open = asyncio.Event()

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await keep_open.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        sent.append(msg)
        if msg["type"] == "http.response.body" and not msg.get("more_body", True):
            keep_open.set()

    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await dp(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    chunks = [m.get("body", b"") for m in sent if m["type"] == "http.response.body"]
    return start["status"], dict(start.get("headers") or []), b"".join(chunks)


def test_runtime_defaults_include_guard_settings():
    assert RUNTIME_DEFAULTS["max_turn_wall_seconds"] == 120.0
    assert RUNTIME_DEFAULTS["stream_idle_timeout_seconds"] == 30.0
    assert RUNTIME_DEFAULTS["loop_flag_enabled"] is True


def test_compute_context_slot_metrics_precedence():
    # argv total ctx_size / parallel wins over props/catalog
    info = compute_context_slot_metrics(
        argv=["llama-server", "--ctx-size", "32768", "--parallel", "2"],
        props={"default_generation_settings": {"n_ctx": 9999}, "total_slots": 4},
        row={"context_length": 8192, "max_output_tokens": 4096},
    )
    assert info == {
        "ctx_size": 32768,
        "parallel": 2,
        "ctx_per_slot": 16384,
        "ctx_per_slot_source": "argv",
        "max_output_tokens": 4096,
    }

    # live props n_ctx is per-slot
    live = compute_context_slot_metrics(
        props={"default_generation_settings": {"n_ctx": 16384}, "total_slots": 2},
    )
    assert live == {
        "ctx_size": 32768,
        "parallel": 2,
        "ctx_per_slot": 16384,
        "ctx_per_slot_source": "live_props",
        "max_output_tokens": None,
    }

    # catalog fallback
    cat = compute_context_slot_metrics(row={"context_length": 16384, "parallel": 2})
    assert cat["ctx_size"] == 16384
    assert cat["parallel"] == 2
    assert cat["ctx_per_slot"] == 8192
    assert cat["ctx_per_slot_source"] == "catalog"

    model_entry = openai_model(
        {"id": "qwen4", "engine": "llama_cpp", "context_length": 32768, "parallel": 2, "max_output_tokens": 8192}
    )
    assert model_entry["ctx_size"] == 32768
    assert model_entry["parallel"] == 2
    assert model_entry["ctx_per_slot"] == 16384
    assert model_entry["max_output_tokens"] == 8192


def test_loop_flag_detector_is_advisory_for_text_and_tool_calls():
    line = '{"status":"ok","category":"infrastructure_health_check","message":"all services nominal"}'
    det = LoopFlagDetector(sse=True)
    for _ in range(4):
        det.feed(_sse_chunk({"content": line + "\n"}))
    det.finish()
    assert det.suspected_loop is True
    assert det.reason == "consecutive_repeated_segment"
    assert "infrastructure_health_check" in det.tail

    det_tools = LoopFlagDetector(sse=True)
    for _ in range(3):
        det_tools.feed(
            _sse_chunk(
                {"tool_calls": [{"index": 0, "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
                finish_reason="tool_calls",
            )
        )
    det_tools.finish()
    assert det_tools.suspected_loop is True
    assert det_tools.reason == "consecutive_repeated_tool_call"

    # Productive diverse text should not trigger
    clean = LoopFlagDetector(sse=True)
    for idx in range(10):
        clean.feed(
            _sse_chunk(
                {"reasoning_content": f"Step {idx}: inspecting module_{idx}.py for invariants and verifying boundary conditions.\n"}
            )
        )
    clean.finish()
    assert clean.suspected_loop is False


@pytest.mark.asyncio
async def test_proxy_stream_repetitive_json_does_not_abort():
    rep_line = '{"row":"constant_table_entry","service":"alpha","description":"steady state health check ok"}\n'
    chunks = [
        (0.0, _sse_chunk({"content": rep_line}))
        for _ in range(5)
    ] + [(0.0, b"data: [DONE]\n\n")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_AsyncChunkStream(chunks),
        )

    dp, old_client = _make_dp(handler, stream_idle_timeout=1.0, max_turn_wall_seconds=5.0)
    try:
        status, _hdrs, raw = await _call_asgi(
            dp,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "m1", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
        )
    finally:
        await old_client.aclose()
        await dp.close()

    assert status == 200
    expected = b"".join(data for _, data in chunks)
    # Advisory loop detection MUST NOT abort or alter forwarded bytes.
    assert raw == expected


@pytest.mark.asyncio
async def test_proxy_stream_prefill_grace_and_stall_abort():
    # Prefill takes 0.15s (> idle timeout 0.08s), then next chunk stalls 0.5s -> stream_stall.
    chunks = [
        (0.15, _sse_chunk({"content": "first chunk after prefill"})),
        (0.50, _sse_chunk({"content": "too late"})),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_AsyncChunkStream(chunks),
        )

    dp, old_client = _make_dp(handler, stream_idle_timeout=0.08, max_turn_wall_seconds=2.0)
    try:
        _status, _hdrs, raw = await _call_asgi(
            dp,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "m1", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
        )
    finally:
        await old_client.aclose()
        await dp.close()

    assert b"first chunk after prefill" in raw
    assert b"too late" not in raw
    assert b'"stop_reason":"stream_stall"' in raw


@pytest.mark.asyncio
async def test_proxy_stream_wall_clock_turn_timeout():
    chunks = [
        (0.0, _sse_chunk({"content": "chunk1"})),
        (0.08, _sse_chunk({"content": "chunk2"})),
        (0.08, _sse_chunk({"content": "chunk3"})),
        (0.08, _sse_chunk({"content": "chunk4"})),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_AsyncChunkStream(chunks),
        )

    dp, old_client = _make_dp(handler, stream_idle_timeout=1.0, max_turn_wall_seconds=0.12)
    try:
        _status, _hdrs, raw = await _call_asgi(
            dp,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "m1", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
        )
    finally:
        await old_client.aclose()
        await dp.close()

    assert b"chunk1" in raw
    assert b"chunk4" not in raw
    assert b'"stop_reason":"turn_timeout"' in raw


@pytest.mark.asyncio
async def test_runtime_config_and_hud_expose_ctx_per_slot():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 16384}, "total_slots": 2})
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 16384}, {"id": 1, "n_ctx": 16384}])
        return httpx.Response(404)

    dp, old_client = _make_dp(
        handler,
        argv=["llama-server", "--ctx-size", "32768", "--parallel", "2"],
        catalog_rows=[{"id": "m1", "engine": "llama_cpp", "context_length": 32768, "parallel": 2, "max_output_tokens": 8192}],
    )
    try:
        status_rc, _hdrs, body_rc = await _call_asgi(dp, "GET", "/api/models/m1/runtime-config")
        status_hud, _hdrs, body_hud = await _call_asgi(dp, "GET", "/api/runtime/hud")
        status_models, _hdrs, body_models = await _call_asgi(dp, "GET", "/v1/models")
    finally:
        await old_client.aclose()
        await dp.close()

    assert status_rc == 200
    rc = json.loads(body_rc)
    assert rc["ctx_size"] == 32768
    assert rc["parallel"] == 2
    assert rc["ctx_per_slot"] == 16384
    assert rc["ctx_per_slot_source"] == "argv"
    assert rc["max_output_tokens"] == 8192

    assert status_hud == 200
    hud = json.loads(body_hud)
    assert hud["active_models"][0]["ctx_size"] == 32768
    assert hud["active_models"][0]["parallel"] == 2
    assert hud["active_models"][0]["ctx_per_slot"] == 16384

    assert status_models == 200
    models = json.loads(body_models)
    assert models["data"][0]["ctx_per_slot"] == 16384


@pytest.mark.asyncio
async def test_stopped_model_runtime_config_uses_manifest_and_override_cmd():
    from thoth_gateway.runtime.manifest_loader import ModelEntry, build_catalog_provider

    entry = ModelEntry(
        id="stopped-m1",
        cmd=["llama-server", "--model", "x.gguf", "--ctx-size", "32768", "--parallel", "2"],
    )
    catalog_rows = build_catalog_provider([entry])()
    assert catalog_rows[0]["ctx_size"] == 32768
    assert catalog_rows[0]["parallel"] == 2
    assert catalog_rows[0]["ctx_per_slot"] == 16384

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    dp, old_client = _make_dp(handler, argv=None, catalog_rows=catalog_rows)
    # Force stopped state (no active generation).
    dp.registry.generation = lambda _mid: None
    dp.registry.active = lambda _mid: None
    try:
        status_cat, _h, body_cat = await _call_asgi(dp, "GET", "/api/models/stopped-m1/runtime-config")
        rc_cat = json.loads(body_cat)
        dp.registry.get_spec_override = lambda mid: (
            {
                "launch_spec": {"args": ["--ctx-size", "32768", "--parallel", "1"]},
                "config_sha256": "abc123",
            }
            if mid == "stopped-m1"
            else None
        )
        status_ovr, _h2, body_ovr = await _call_asgi(dp, "GET", "/api/models/stopped-m1/runtime-config")
        rc_ovr = json.loads(body_ovr)
    finally:
        await old_client.aclose()
        await dp.close()

    assert status_cat == 200
    assert rc_cat["state"] == "stopped"
    assert rc_cat["ctx_size"] == 32768
    assert rc_cat["parallel"] == 2
    assert rc_cat["ctx_per_slot"] == 16384
    assert rc_cat["ctx_per_slot_source"] == "catalog"

    assert status_ovr == 200
    assert rc_ovr["state"] == "stopped"
    assert rc_ovr["ctx_size"] == 32768
    assert rc_ovr["parallel"] == 1
    assert rc_ovr["ctx_per_slot"] == 32768
    assert rc_ovr["ctx_per_slot_source"] == "spec_override"

