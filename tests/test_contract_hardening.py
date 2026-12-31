"""Regression tests for 0-thoth PR 2 contract hardening (Phases 3 & 4)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from thoth_gateway.auth import KeyStore
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.http_helpers import ResolvedModel, _prepare_body
from thoth_gateway.dataplane.proxy_stream import proxy_upstream, verify_slot_released
from thoth_gateway.dataplane.registry import ProcessRegistry, RegistryError
from thoth_gateway.dataplane.registry_process import Generation
from thoth_gateway.dataplane.spec_validation import (
    SpecValidationError,
    apply_model_defaults,
    compute_spec_config_sha256,
    validate_spec_payload,
)
from thoth_gateway.hooks import HookConfig, TurnHookPipeline, TurnHooksConfig
from thoth_gateway.layers import LayerController, LayerSettings
from thoth_gateway.runtime.manifest_loader import load_gateway_config
from thoth_gateway.server import create_gateway_app


class _FakeProc:
    def __init__(self, pid: int = 99999) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        return None


def _fake_proc() -> Any:
    return _FakeProc()


def test_spec_validation_rejects_unknown_keys_and_hash_mismatch_and_wires_defaults() -> None:
    app = create_gateway_app()
    client = TestClient(app)

    base_ls = {
        "model_id": "m1",
        "hardware_id": "amd_vulkan",
        "executable": "/usr/bin/llama-server",
        "argv": ["-m", "/models/m1.gguf"],
    }
    r_unk = client.post(
        "/api/admin/validate-spec",
        json={"model_id": "m1", "hardware_id": "amd_vulkan", "launch_spec": base_ls, "bogus": 1},
    )
    assert r_unk.status_code == 422
    assert r_unk.json()["code"] == "unknown_field"

    r_unk_ls = client.post(
        "/api/admin/validate-spec",
        json={"model_id": "m1", "hardware_id": "amd_vulkan", "launch_spec": {**base_ls, "nope": True}},
    )
    assert r_unk_ls.status_code == 422
    assert r_unk_ls.json()["code"] == "unknown_field"

    r_bad_sha = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "m1",
            "hardware_id": "amd_vulkan",
            "config_sha256": "deadbeef",
            "launch_spec": base_ls,
        },
    )
    assert r_bad_sha.status_code == 422
    assert r_bad_sha.json()["code"] == "config_sha256_mismatch"

    sampling = {"temperature": 0.2, "top_p": 0.9}
    thinking = {"enable_thinking": False}
    sha_with_defaults = compute_spec_config_sha256(
        model_id="m1",
        hardware_id="amd_vulkan",
        launch_spec=base_ls,
        sampling_defaults=sampling,
        thinking_defaults=thinking,
    )
    sha_without_defaults = compute_spec_config_sha256(
        model_id="m1",
        hardware_id="amd_vulkan",
        launch_spec=base_ls,
    )
    assert sha_with_defaults != sha_without_defaults

    r_ok = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "m1",
            "hardware_id": "amd_vulkan",
            "config_sha256": sha_with_defaults,
            "launch_spec": base_ls,
            "sampling_defaults": sampling,
            "thinking_defaults": thinking,
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["sampling_defaults"] == sampling
    assert body["thinking_defaults"] == thinking
    assert body["warnings"] == []

    ls_with_runtime = {**base_ls, "ready_timeout": 180.0, "vram_estimate_mib": 4096}
    r_rt_ok = client.post(
        "/api/admin/validate-spec",
        json={"model_id": "m1", "hardware_id": "amd_vulkan", "launch_spec": ls_with_runtime},
    )
    assert r_rt_ok.status_code == 200

    for bad_ls in (
        {**base_ls, "ready_timeout": 0},
        {**base_ls, "ready_timeout": -5},
        {**base_ls, "vram_estimate_mib": -1},
        {**base_ls, "vram_estimate_mib": True},
    ):
        r_bad = client.post(
            "/api/admin/validate-spec",
            json={"model_id": "m1", "hardware_id": "amd_vulkan", "launch_spec": bad_ls},
        )
        assert r_bad.status_code == 422
        assert r_bad.json()["code"] == "invalid_launch_spec"

    for effort in ("off", "xhigh", "max"):
        r_eff = client.post(
            "/api/admin/validate-spec",
            json={
                "model_id": "m1",
                "hardware_id": "amd_vulkan",
                "launch_spec": base_ls,
                "thinking_defaults": {"thinking_control": "hybrid", "reasoning_effort": effort},
            },
        )
        assert r_eff.status_code == 200
        assert r_eff.json()["thinking_defaults"] == {
            "thinking_control": "hybrid",
            "reasoning_effort": effort,
        }

    r_bad_tc = client.post(
        "/api/admin/validate-spec",
        json={
            "model_id": "m1",
            "hardware_id": "amd_vulkan",
            "launch_spec": base_ls,
            "thinking_defaults": {"thinking_control": "   "},
        },
    )
    assert r_bad_tc.status_code == 422
    assert r_bad_tc.json()["code"] == "invalid_thinking_defaults"

    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SpecValidationError) as exc_info:
            validate_spec_payload(
                {
                    "model_id": "m1",
                    "hardware_id": "amd_vulkan",
                    "launch_spec": {**base_ls, "ready_timeout": non_finite},
                }
            )
        assert exc_info.value.status_code == 422
        assert exc_info.value.code == "invalid_launch_spec"

    applied = apply_model_defaults(
        {"model": "m1", "messages": []},
        thinking_defaults={"thinking_control": "hybrid", "reasoning_effort": "xhigh"},
    )
    assert "thinking_control" not in applied
    assert applied["reasoning_effort"] == "xhigh"


def test_prepare_body_applies_sampling_and_thinking_defaults_without_overriding() -> None:
    resolved = ResolvedModel(
        model_id="m1",
        sampling_defaults={"temperature": 0.3, "top_p": 0.85},
        thinking_defaults={"enable_thinking": False},
    )
    raw = json.dumps({"model": "m1", "temperature": 0.9, "messages": []}).encode()
    prepared = json.loads(_prepare_body(raw, resolved, "m1", apply_filters=True))
    assert prepared["temperature"] == 0.9  # caller wins
    assert prepared["top_p"] == 0.85  # default applied
    assert prepared["chat_template_kwargs"] == {"enable_thinking": False}

    raw_mode = json.loads(_prepare_body(raw, resolved, "m1", apply_filters=False))
    assert "top_p" not in raw_mode
    assert "chat_template_kwargs" not in raw_mode


@pytest.mark.asyncio
async def test_ensure_spec_checks_active_gen_sha_and_rejects_empty_sha() -> None:
    async def _factory(_mid: str):
        raise AssertionError("should not spawn")

    reg = ProcessRegistry(_factory)
    with pytest.raises(RegistryError, match="config_sha256 is required"):
        await reg.ensure_spec("m1", launch_spec={}, config_sha256="")

    gen = Generation(
        "m1",
        "rev-sha-1",
        19999,
        _fake_proc(),
        engine_id="llama_cpp",
        config_sha256="manifest-sha-123",
        launched_argv=["llama-server", "--parallel", "1"],
    )
    gen.ready = True
    reg._active["m1"] = gen
    assert reg.effective_per_model_concurrency("m1") == 1

    # Matching active_gen.config_sha256 avoids reload even when _spec_overrides is empty.
    got, reloaded = await reg.ensure_spec("m1", launch_spec={}, config_sha256="manifest-sha-123")
    assert got is gen
    assert reloaded is False


@pytest.mark.asyncio
async def test_verify_slot_released_erases_busy_slot() -> None:
    state = {"busy": True, "erased": False}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots" and request.method == "GET":
            return httpx.Response(200, json=[{"id": 0, "is_processing": state["busy"]}])
        if request.url.path == "/slots/0" and request.method == "POST":
            state["erased"] = True
            state["busy"] = False
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    gen = Generation("m1", "r1", 19001, _fake_proc(), ready=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await verify_slot_released(client, gen, timeout=1.0) is True
    assert state["erased"] is True


@pytest.mark.asyncio
async def test_buffered_timeout_returns_504_with_slot_released_and_strips_x_thoth_headers() -> None:
    seen_headers: dict[str, str] = {}

    class _SlowBodyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"id":"1",'
            await asyncio.sleep(2.0)
            yield b'"choices":[]}'

        async def aclose(self) -> None:
            return None

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0, "is_processing": False}])
        seen_headers.update({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=_SlowBodyStream(),
        )

    async def _noop(_mid: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(_noop)
    dp = StudioDataPlane(
        registry=reg,
        resolve_model=lambda m: ResolvedModel(model_id=m),
        max_turn_wall_seconds=0.1,
    )
    old_client = dp.client
    dp.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gen = Generation("m1", "r1", 19002, _fake_proc(), ready=True)
    sent: list[dict[str, Any]] = []

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"x-thoth-layer-preset", b"benchmark_raw"), (b"content-type", b"application/json")],
        "query_string": b"",
        "studio.trace": {},
    }
    try:
        status, _b, _in, _out = await proxy_upstream(
            dp, scope, _send, gen, ResolvedModel(model_id="m1"), "/v1/chat/completions", b'{"model":"m1"}', ""
        )
    finally:
        await old_client.aclose()
        await dp.close()

    assert status == 504
    assert not any(k.startswith("x-thoth-") for k in seen_headers)
    start_msg = next(m for m in sent if m["type"] == "http.response.start")
    assert start_msg["status"] == 504
    body = json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))
    assert body["thoth_meta"]["stop_reason"] == "turn_timeout"
    assert body["thoth_meta"]["slot_released"] is True


@pytest.mark.asyncio
async def test_provenance_honesty_invalid_layer_400_and_preset_runtime_config() -> None:
    calls = {"props": 0, "slots": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            calls["props"] += 1
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}})
        if request.url.path == "/slots":
            calls["slots"] += 1
            return httpx.Response(200, json=[{"id": 0, "n_ctx": 8192, "is_processing": False}])
        return httpx.Response(404)

    async def _noop(_mid: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(_noop)
    gen = Generation(
        "m1",
        "r1",
        19003,
        _fake_proc(),
        ready=True,
        launched_argv=["llama-server", "--ctx-size", "8192", "--parallel", "2"],
        sampling_defaults={"temperature": 0.4},
        thinking_defaults={"enable_thinking": True},
    )
    reg._active["m1"] = gen
    dp = StudioDataPlane(
        registry=reg,
        resolve_model=lambda m: ResolvedModel(model_id="m1") if m == "m1" else None,
        catalog=lambda: [{"id": "m1"}],
        max_turn_wall_seconds=99.0,
        stream_idle_timeout=22.0,
        default_output_tokens=2048,
    )
    old_client = dp.client
    dp.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_gateway_app(registry=reg, dataplane=dp)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # /v1/models should NOT carry hook-layer headers
            r_models = await client.get("/v1/models")
            assert r_models.status_code == 200
            assert "x-thoth-layers-active" not in r_models.headers

            # Invalid layer header returns fail-closed 400
            r_bad = await client.post(
                "/v1/chat/completions",
                headers={"X-Thoth-Layer-Preset": "no_such_preset"},
                json={"model": "m1", "messages": []},
            )
            assert r_bad.status_code == 400

            # runtime-config honors preset header & exposes effective limits + defaults + caches probes
            r_rc1 = await client.get(
                "/api/models/m1/runtime-config",
                headers={"X-Thoth-Layer-Preset": "benchmark_raw"},
            )
            assert r_rc1.status_code == 200
            rc1 = r_rc1.json()
            assert rc1["layer_preset"] == "benchmark_raw"
            assert rc1["layers_active"] == []
            assert rc1["max_turn_wall_seconds"] == 99.0
            assert rc1["stream_idle_timeout_seconds"] == 22.0
            assert rc1["default_output_tokens"] == 2048
            assert rc1["per_model_concurrency"] == 2
            assert rc1["loop_flag_enabled"] is True
            assert rc1["sampling_defaults"] == {"temperature": 0.4}
            assert rc1["thinking_defaults"] == {"enable_thinking": True}
            assert r_rc1.headers["x-thoth-layer-preset"] == "benchmark_raw"

            # Second call within TTL hits cache
            r_rc2 = await client.get(
                "/api/models/m1/runtime-config",
                headers={"X-Thoth-Layer-Preset": "benchmark_raw"},
            )
            assert r_rc2.status_code == 200
            assert calls["props"] == 1
            assert calls["slots"] == 1
    finally:
        await old_client.aclose()
        await dp.close()


def test_keystore_caching_unified_headers_and_admin_fail_closed(tmp_path: Path) -> None:
    # Missing keys.json fails closed when require_keys=True or is_admin=True
    ks_strict = KeyStore(tmp_path / "missing.json", require_keys=True)
    assert ks_strict.verify_headers({}) is False
    ks_local = KeyStore(tmp_path / "missing.json", require_keys=False)
    assert ks_local.verify_headers({}, is_admin=True) is False
    assert ks_local.verify_headers({}) is True

    # Corrupt keys.json fails closed
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not-json", encoding="utf-8")
    assert KeyStore(corrupt_path).verify_headers({}) is False

    # Unified auth headers work
    ks = KeyStore(tmp_path / "keys.json")
    token = ks.create_key("svc")["token"]
    assert ks.verify_headers({"Authorization": f"Bearer {token}"}) is True
    assert ks.verify_headers({"x-api-key": token}) is True
    assert ks.verify_headers({"x-studio-service-key": token}) is True
    assert ks.verify_headers({"x-api-key": "wrong"}) is False


@pytest.mark.asyncio
async def test_streaming_hook_no_deadlock_truncation_event_and_post_turn_drain() -> None:
    # 1. Downstream exits without sending response.start -> must not deadlock
    pipeline = TurnHookPipeline(
        TurnHooksConfig(enabled=True, on_tool_calls=[HookConfig(type="subprocess", command=[sys.executable, "-c", "print('{}')"])])
    )
    from fastapi import FastAPI

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def _boom():
        raise RuntimeError("boom before headers")

    from thoth_gateway.interceptor import register_hook_interceptor

    lc = LayerController(LayerSettings(hooks_enabled=True, on_tool_calls=True))
    register_hook_interceptor(app, pipeline, layer_controller=lc)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await asyncio.wait_for(
            client.post("/v1/chat/completions", json={"model": "m1", "stream": True, "messages": []}),
            timeout=2.0,
        )
        assert r.status_code == 500

    # 2. SSE finish_reason=length records output_truncated and emits harness_events chunk
    from thoth_gateway.hooks import LAST_HARNESS_EVENTS

    ev: dict[str, Any] = {}
    tok = LAST_HARNESS_EVENTS.set(ev)
    try:
        async def _sse():
            yield b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"length"}]}\n\n'
            yield b"data: [DONE]\n\n"

        out = [chunk async for chunk in pipeline.stream_with_hooks(_sse())]
    finally:
        LAST_HARNESS_EVENTS.reset(tok)
    assert ev.get("output_truncated") == 1
    assert any(b'"harness_events":{"output_truncated":1}' in c for c in out)

    await pipeline.close()


def test_manifest_loader_rejects_unknown_keys_and_non_positive_idle_ttl(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("idle_ttl_seconds: 60\nunknown_knob: 123\nmodels: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level key"):
        load_gateway_config(bad_key)

    bad_ttl = tmp_path / "bad_ttl.yaml"
    bad_ttl.write_text("idle_ttl_seconds: 0\nmodels: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="idle_ttl_seconds must be > 0"):
        load_gateway_config(bad_ttl)

    good = tmp_path / "good.yaml"
    good.write_text(
        "version: 1\nidle_ttl_seconds: 60\nmax_turn_wall_seconds: 45\nstream_idle_timeout_seconds: 15\nper_model_concurrency: 2\nloop_flag_enabled: false\nmodels: []\n",
        encoding="utf-8",
    )
    settings, _ = load_gateway_config(good)
    assert settings["max_turn_wall_seconds"] == 45.0
    assert settings["stream_idle_timeout_seconds"] == 15.0
    assert settings["per_model_concurrency"] == 2
    assert settings["loop_flag_enabled"] is False
