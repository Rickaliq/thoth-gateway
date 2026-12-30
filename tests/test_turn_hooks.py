"""Unit tests for TurnHookPipeline and /v1/chat/completions interceptor."""
from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from thoth_gateway.hooks import HookConfig, TurnHookPipeline, TurnHooksConfig
from thoth_gateway.server import create_gateway_app


@pytest.mark.asyncio
async def test_static_prefix_and_dynamic_suffix_preserve_cache_prefix(tmp_path: Any) -> None:
    inst_file = tmp_path / "static.txt"
    inst_file.write_text("STATIC_RULE_1", encoding="utf-8")

    async def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"inject_suffix": "DYNAMIC_CONTEXT_XYZ"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    cfg = TurnHooksConfig(
        enabled=True,
        static_instructions=[str(inst_file), "STATIC_RULE_2"],
        pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre")],
    )
    pipeline = TurnHookPipeline(cfg, http_client=client)

    payload = {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "BASE_SYSTEM"},
            {"role": "user", "content": "Hello"},
        ],
    }
    modified, block = await pipeline.on_request(payload)
    assert block is None
    sys_content = modified["messages"][0]["content"]
    assert sys_content.startswith("STATIC_RULE_1\n\nSTATIC_RULE_2\n\nBASE_SYSTEM")
    assert sys_content.endswith("DYNAMIC_CONTEXT_XYZ")
    # Original payload must not be mutated
    assert payload["messages"][0]["content"] == "BASE_SYSTEM"
    await client.aclose()


@pytest.mark.asyncio
async def test_pre_turn_block_fail_closed() -> None:
    async def _failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_failing_handler))
    cfg = TurnHooksConfig(
        enabled=True,
        pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre", fail_closed=True)],
    )
    pipeline = TurnHookPipeline(cfg, http_client=client)
    _, block = await pipeline.on_request({"messages": [{"role": "user", "content": "hi"}]})
    assert block is not None
    assert "Request blocked:" in block["choices"][0]["message"]["content"]
    await client.aclose()


@pytest.mark.asyncio
async def test_pre_turn_explicit_block() -> None:
    async def _block_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"block": True, "reason": "policy violation"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_block_handler))
    cfg = TurnHooksConfig(
        enabled=True,
        pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre")],
    )
    pipeline = TurnHookPipeline(cfg, http_client=client)
    _, block = await pipeline.on_request({"messages": [{"role": "user", "content": "hi"}]})
    assert block is not None
    assert "policy violation" in block["choices"][0]["message"]["content"]
    await client.aclose()


@pytest.mark.asyncio
async def test_on_tool_calls_allow_deny_rewrite_non_streaming() -> None:
    sample_resp = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    # Allow
    async def _allow(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"decision": "allow"})

    c_allow = httpx.AsyncClient(transport=httpx.MockTransport(_allow))
    p_allow = TurnHookPipeline(
        TurnHooksConfig(on_tool_calls=[HookConfig(type="http", url="http://h/allow")]),
        http_client=c_allow,
    )
    res_allow = await p_allow.on_response(sample_resp)
    assert res_allow["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    await c_allow.aclose()

    # Rewrite
    rewritten_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "safe.txt"}'},
        }
    ]

    async def _rewrite(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"decision": "rewrite", "tool_calls": rewritten_calls})

    c_rewrite = httpx.AsyncClient(transport=httpx.MockTransport(_rewrite))
    p_rewrite = TurnHookPipeline(
        TurnHooksConfig(on_tool_calls=[HookConfig(type="http", url="http://h/rewrite")]),
        http_client=c_rewrite,
    )
    res_rewrite = await p_rewrite.on_response(sample_resp)
    assert (
        res_rewrite["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        == '{"path": "safe.txt"}'
    )
    await c_rewrite.aclose()

    # Deny
    async def _deny(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"decision": "deny", "reason": "forbidden tool"})

    c_deny = httpx.AsyncClient(transport=httpx.MockTransport(_deny))
    p_deny = TurnHookPipeline(
        TurnHooksConfig(on_tool_calls=[HookConfig(type="http", url="http://h/deny")]),
        http_client=c_deny,
    )
    res_deny = await p_deny.on_response(sample_resp)
    assert "tool_calls" not in res_deny["choices"][0]["message"]
    assert "forbidden tool" in res_deny["choices"][0]["message"]["content"]
    assert res_deny["choices"][0]["finish_reason"] == "stop"
    await c_deny.aclose()


@pytest.mark.asyncio
async def test_stream_with_hooks_deny_and_rewrite() -> None:
    sse_events = [
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"Thinking..."},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"exec","arguments":"{\\"cmd\\":"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"ls\\"}"}}]},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    async def _gen():
        for ev in sse_events:
            yield ev

    async def _deny(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"decision": "deny", "reason": "no exec"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_deny))
    pipeline = TurnHookPipeline(
        TurnHooksConfig(on_tool_calls=[HookConfig(type="http", url="http://h/deny")]),
        http_client=client,
    )
    out_chunks = [c.decode("utf-8") async for c in pipeline.stream_with_hooks(_gen())]
    joined = "".join(out_chunks)
    assert "Thinking..." in joined
    assert "[Tool call denied: no exec]" in joined
    assert '"finish_reason": "stop"' in joined
    assert "data: [DONE]" in joined
    await client.aclose()


@pytest.mark.asyncio
async def test_disabled_pipeline_zero_overhead_passthrough() -> None:
    pipeline = TurnHookPipeline(TurnHooksConfig(enabled=False, static_instructions=["IGNORED"]))
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    mod, block = await pipeline.on_request(payload)
    assert mod is payload
    assert block is None
    resp = {"choices": [{"message": {"content": "ok"}}]}
    assert await pipeline.on_response(resp) is resp


def test_gateway_interceptor_end_to_end() -> None:
    dummy_dataplane = FastAPI()

    @dummy_dataplane.post("/v1/chat/completions")
    async def _chat(request: Request) -> JSONResponse:
        body = await request.json()
        return JSONResponse(
            {
                "id": "chatcmpl-dp",
                "echo_system": body["messages"][0]["content"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        )

    pipeline = TurnHookPipeline(TurnHooksConfig(enabled=True, static_instructions=["GATEWAY_STATIC"]))
    app = create_gateway_app(dataplane=dummy_dataplane, hook_pipeline=pipeline)
    client = TestClient(app)
    r = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    data = r.json()
    assert data["echo_system"] == "GATEWAY_STATIC"


def test_manifest_loader_preserves_hooks_section(tmp_path) -> None:
    from thoth_gateway.runtime.manifest_loader import load_gateway_config

    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        "idle_ttl_seconds: 60\n"
        "hooks:\n"
        "  enabled: true\n"
        "  static_instructions:\n"
        "    - FROM_MANIFEST\n",
        encoding="utf-8",
    )
    settings, entries = load_gateway_config(manifest)
    assert entries == []
    assert settings["hooks"]["enabled"] is True
    cfg = TurnHooksConfig.from_dict(settings["hooks"])
    assert cfg.static_instructions == ["FROM_MANIFEST"]


@pytest.mark.asyncio
async def test_gateway_streaming_hooks_and_layer_controls() -> None:
    """Verify streaming /v1/chat/completions hooks, /api/admin/layers, and per-request headers."""
    import asyncio

    dummy_dataplane = FastAPI()

    @dummy_dataplane.post("/v1/chat/completions")
    async def _chat(request: Request):
        body = await request.json()
        if body.get("stream"):
            sse_events = [
                b'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n',
                b'data: {"id":"s1","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"exec","arguments":"{}"}}]},"finish_reason":null}]}\n\n',
                b'data: {"id":"s1","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
                b"data: [DONE]\n\n",
            ]

            async def _gen():
                for ev in sse_events:
                    yield ev

            return StreamingResponse(_gen(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chatcmpl-dp",
                "first_role": body["messages"][0]["role"],
                "first_content": body["messages"][0]["content"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        )

    post_turn_calls: list[dict] = []

    async def _hook_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tool":
            return httpx.Response(200, json={"decision": "deny", "reason": "blocked-in-stream"})
        if req.url.path == "/post":
            post_turn_calls.append(json.loads(req.content))
            return httpx.Response(200, json={"ok": True})
        if req.url.path == "/pre":
            payload = json.loads(req.content)["payload"]
            if payload["messages"][-1]["content"] == "BLOCK_ME":
                return httpx.Response(200, json={"block": True, "reason": "policy-block"})
            return httpx.Response(200, json={"allow": True})
        return httpx.Response(200, json={})

    hook_client = httpx.AsyncClient(transport=httpx.MockTransport(_hook_handler))
    pipeline = TurnHookPipeline(
        TurnHooksConfig(
            enabled=True,
            static_instructions=["STATIC_SYS"],
            pre_turn_hooks=[HookConfig(type="http", url="http://h/pre")],
            on_tool_calls=[HookConfig(type="http", url="http://h/tool")],
            post_turn_hooks=[HookConfig(type="http", url="http://h/post")],
        ),
        http_client=hook_client,
    )
    app = create_gateway_app(dataplane=dummy_dataplane, hook_pipeline=pipeline)

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Inspect admin layers
            r_layers = await client.get("/api/admin/layers")
            assert r_layers.status_code == 200
            assert r_layers.json()["preset"] == "default"
            assert set(r_layers.json()["active_layers"]) == {
                "static_instructions",
                "pre_turn_hooks",
                "on_tool_calls",
                "post_turn_hooks",
                "request_filters",
            }

            # 2. Streaming request invokes on_tool_calls & post_turn_hooks
            r_stream = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "stream": True, "messages": [{"role": "user", "content": "run"}]},
            )
            assert r_stream.status_code == 200
            assert "[Tool call denied: blocked-in-stream]" in r_stream.text
            assert "static_instructions" in r_stream.headers["x-thoth-layers-active"]
            await asyncio.sleep(0.05)
            assert len(post_turn_calls) == 1

            # 3. Per-request X-Thoth-Bypass-Hooks disables hooks without mutating global state
            r_bypass = await client.post(
                "/v1/chat/completions",
                headers={"X-Thoth-Bypass-Hooks": "true"},
                json={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert r_bypass.status_code == 200
            assert r_bypass.json()["first_role"] == "user"
            assert r_bypass.json()["first_content"] == "hello"
            assert r_bypass.headers["x-thoth-layers-active"] == "request_filters"

            # Global state untouched
            r_default = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "hello"}]},
            )
            assert r_default.json()["first_role"] == "system"
            assert r_default.json()["first_content"] == "STATIC_SYS"

            # 4. Runtime toggle via PUT /api/admin/layers
            r_put = await client.put("/api/admin/layers", json={"preset": "benchmark_raw"})
            assert r_put.status_code == 200
            assert r_put.json()["active_layers"] == []

            r_raw = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "BLOCK_ME"}]},
            )
            assert r_raw.status_code == 200
            assert r_raw.json()["first_content"] == "BLOCK_ME"
            assert r_raw.headers["x-thoth-layers-active"] == "none"

            # Restore default & verify blocked requests are still counted in /metrics
            await client.put("/api/admin/layers", json={"preset": "default"})
            r_metrics_before = await client.get("/metrics")
            before_total = int(
                next(
                    line.split()[-1]
                    for line in r_metrics_before.text.splitlines()
                    if line.startswith("thoth_requests_total ")
                )
            )
            r_block = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "BLOCK_ME"}]},
            )
            assert r_block.status_code == 200
            assert "policy-block" in r_block.json()["choices"][0]["message"]["content"]
            r_metrics_after = await client.get("/metrics")
            after_total = int(
                next(
                    line.split()[-1]
                    for line in r_metrics_after.text.splitlines()
                    if line.startswith("thoth_requests_total ")
                )
            )
            assert after_total == before_total + 2
            assert "thoth_requests_inflight 1" in r_metrics_after.text
    finally:
        await hook_client.aclose()


def test_interceptor_forwards_model_and_hardware_metadata() -> None:
    import asyncio

    seen: list[tuple[str, dict[str, Any]]] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((request.url.path, body))
        if request.url.path == "/tool":
            return httpx.Response(200, json={"decision": "allow"})
        return httpx.Response(200, json={})

    dummy_dataplane = FastAPI()

    @dummy_dataplane.post("/v1/chat/completions")
    async def _chat(request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "id": "chatcmpl-meta",
                "model": "studio-local-e86183abe55f70c7c6ff",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path": "README.md"}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        )

    async def _run() -> None:
        hook_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        try:
            pipeline = TurnHookPipeline(
                TurnHooksConfig(
                    enabled=True,
                    pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre")],
                    on_tool_calls=[HookConfig(type="http", url="http://hook.local/tool")],
                    post_turn_hooks=[HookConfig(type="http", url="http://hook.local/post")],
                ),
                http_client=hook_client,
            )
            app = create_gateway_app(dataplane=dummy_dataplane, hook_pipeline=pipeline)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "x-thoth-hardware-profile": "rx6800_vulkan1",
                        "x-thoth-conversation-id": "conv-meta-1",
                        "x-thoth-work-unit-id": "wu-meta-1",
                    },
                    json={
                        "model": "studio-local-e86183abe55f70c7c6ff",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r.status_code == 200
                await asyncio.sleep(0.05)
        finally:
            await hook_client.aclose()

    asyncio.run(_run())
    by_path = {path: body for path, body in seen}
    for path in ("/pre", "/tool", "/post"):
        assert path in by_path
        assert by_path[path]["model_id"] == "studio-local-e86183abe55f70c7c6ff"
        assert by_path[path]["hardware_profile"] == "rx6800_vulkan1"
        assert by_path[path]["conversation_id"] == "conv-meta-1"
        assert by_path[path]["work_unit_id"] == "wu-meta-1"


@pytest.mark.asyncio
async def test_pre_turn_projected_tools_updates_payload_without_mutating_caller() -> None:
    narrowed = [{"type": "function", "function": {"name": "read_file"}}]

    async def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"projected_tools": narrowed})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    pipeline = TurnHookPipeline(
        TurnHooksConfig(
            enabled=True,
            pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre")],
        ),
        http_client=client,
    )
    payload = {
        "model": "studio-local-e86183abe55f70c7c6ff",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "bloat_tool"}},
        ],
    }
    mod, block = await pipeline.on_request(payload)
    assert block is None
    assert mod["tools"] == narrowed
    assert len(payload["tools"]) == 2
    await client.aclose()


def test_interceptor_emits_x_thoth_harness_events_header() -> None:
    import asyncio

    dummy_dataplane = FastAPI()

    @dummy_dataplane.post("/v1/chat/completions")
    async def _chat(req: Request) -> JSONResponse:
        return JSONResponse(
            {
                "id": "chatcmpl-ev-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"limit":"5"}'}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        )

    async def _hook_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/pre":
            return httpx.Response(
                200,
                json={
                    "projected_tools": [{"type": "function", "function": {"name": "read_file"}}],
                    "stripped_tools": ["bloat_a", "bloat_b"],
                    "surface_mode": "narrow_native",
                },
            )
        if request.url.path == "/tool":
            return httpx.Response(
                200,
                json={
                    "decision": "rewrite",
                    "repairs": ["limit:str->int"],
                    "truncated": True,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"limit":5}'}}
                    ],
                },
            )
        return httpx.Response(200, json={"ok": True})

    async def _run() -> dict[str, str]:
        hook_client = httpx.AsyncClient(transport=httpx.MockTransport(_hook_handler))
        try:
            pipeline = TurnHookPipeline(
                TurnHooksConfig(
                    enabled=True,
                    pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre")],
                    on_tool_calls=[HookConfig(type="http", url="http://hook.local/tool")],
                ),
                http_client=hook_client,
            )
            app = create_gateway_app(dataplane=dummy_dataplane, hook_pipeline=pipeline)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw.local") as client:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "demo-model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": [{"type": "function", "function": {"name": "read_file"}}],
                    },
                )
                assert r.status_code == 200
                return {k.lower(): v for k, v in r.headers.items()}
        finally:
            await hook_client.aclose()

    hdrs = asyncio.run(_run())
    assert "x-thoth-harness-events" in hdrs
    ev = json.loads(hdrs["x-thoth-harness-events"])
    assert ev["tools_stripped"] == 2
    assert ev["surface_mode"] == "narrow_native"
    assert ev["coerced_arg"] == 1
    assert ev["output_truncated"] == 1
    assert hdrs.get("x-thoth-harness-version", "").startswith("thoth-")
    assert len(hdrs.get("x-thoth-harness-sha256", "")) == 64


def test_harness_version_headers_and_fingerprint_change_with_hooks(tmp_path: Any) -> None:
    from thoth_gateway.layers import LayerController, LayerSettings, compute_harness_fingerprint

    script = tmp_path / "hook.py"
    script.write_text("print('{}')\n", encoding="utf-8")
    p1 = TurnHookPipeline(
        TurnHooksConfig(
            enabled=True,
            static_instructions=["RULE A"],
            pre_turn_hooks=[HookConfig(type="subprocess", command=f"python3 {script}")],
        )
    )
    settings = LayerSettings()
    ver1, sha1 = compute_harness_fingerprint(settings, git_sha="abcdef123456", hook_pipeline=p1)
    assert ver1 == f"thoth-abcdef12-{sha1[:8]}"
    assert len(sha1) == 64

    # Same inputs are deterministic
    ver1b, sha1b = compute_harness_fingerprint(settings, git_sha="abcdef123456", hook_pipeline=p1)
    assert (ver1, sha1) == (ver1b, sha1b)

    # Mutating hook script changes sha256
    script.write_text("print('{\"block\": false}')\n", encoding="utf-8")
    ver2, sha2 = compute_harness_fingerprint(settings, git_sha="abcdef123456", hook_pipeline=p1)
    assert sha2 != sha1
    assert ver2 != ver1

    # Disabling a layer changes sha256
    raw_settings = LayerSettings(
        hooks_enabled=False,
        static_instructions=False,
        pre_turn_hooks=False,
        on_tool_calls=False,
        post_turn_hooks=False,
        request_filters=False,
    )
    _, sha_raw = compute_harness_fingerprint(raw_settings, git_sha="abcdef123456", hook_pipeline=p1)
    assert sha_raw != sha2

    ctrl = LayerController(git_sha="abcdef123456", hook_pipeline=p1)
    state = ctrl.get_state()
    assert state["harness_version"] == ver2
    assert state["harness_config_sha256"] == sha2
    hdrs = ctrl.provenance_headers(settings, "default", harness_version=ver2, harness_sha256=sha2)
    assert hdrs["X-Thoth-Harness-Version"] == ver2
    assert hdrs["X-Thoth-Harness-Sha256"] == sha2


def test_catalog_provider_and_runtime_config_expose_declared_fit() -> None:
    from thoth_gateway.dataplane.compat_routes import extract_declared_fit
    from thoth_gateway.runtime.manifest_loader import ModelEntry, build_catalog_provider

    entries = [
        ModelEntry(id="fit-on", cmd=["llama-server", "--fit", "on", "--fit-target", "2560"]),
        ModelEntry(id="fit-eq-off", cmd=["llama-server", "--fit=off"]),
        ModelEntry(id="no-fit", cmd=["llama-server", "--ctx-size", "4096"]),
    ]
    rows = {r["id"]: r for r in build_catalog_provider(entries)()}
    assert rows["fit-on"]["declared_fit"] is True
    assert rows["fit-eq-off"]["declared_fit"] is False
    assert "declared_fit" not in rows["no-fit"]
    assert "cmd" not in rows["fit-on"]

    assert extract_declared_fit({"fit": "auto"}) is True
    assert extract_declared_fit({"fit": "off"}) is False
    assert extract_declared_fit({"extra_args": ["--fit", "on"]}) is True
    assert extract_declared_fit({"argv": ["--fit=1"]}) is True
    assert extract_declared_fit({"cmd": ["--ctx-size", "8192"]}, direct_value=True) is True


def test_hooked_non_streaming_preserves_resolution_provenance_headers() -> None:
    from collections.abc import Callable
    from typing import Any, cast

    from thoth_gateway.dataplane.dataplane import StudioDataPlane
    from thoth_gateway.runtime.dynamic_resolver import LAST_RESOLVED_PROVENANCE

    class _FakeRegistry:
        def snapshot(self) -> list[dict[str, Any]]:
            return []

        def reconcile_orphans(self) -> None:
            return None

    class _ProvenanceDataPlane(StudioDataPlane):
        async def _handle(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
            LAST_RESOLVED_PROVENANCE.set(
                {
                    "resolved_model": "model-x",
                    "role_id": "mcp_agent",
                    "config_sha256": "abc123",
                    "resolution_source": "manifest",
                }
            )
            body = b'{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body, "more_body": False})

    dp = _ProvenanceDataPlane(registry=cast(Any, _FakeRegistry()), resolve_model=lambda _: None)
    pipeline = TurnHookPipeline(TurnHooksConfig(enabled=True, static_instructions=["RULE"]))
    app = create_gateway_app(dataplane=dp, hook_pipeline=pipeline)
    client = TestClient(app)
    r = client.post(
        "/v1/chat/completions",
        headers={"X-Thoth-Layer-Preset": "benchmark_raw", "X-Thoth-Enable-Layers": "static_instructions"},
        json={"model": "model-x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert r.headers.get("x-thoth-layers-active") == "static_instructions"
    assert r.headers.get("x-thoth-resolved-model") == "model-x"
    assert r.headers.get("x-thoth-role") == "mcp_agent"
    assert r.headers.get("x-thoth-config-hash") == "abc123"
    assert r.headers.get("x-thoth-resolution-source") == "manifest"



