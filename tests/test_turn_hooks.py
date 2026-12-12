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
