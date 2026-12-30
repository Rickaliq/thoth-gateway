"""Tests for opt-in conditional pre_turn / post_turn hook skipping."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from thoth_gateway.hooks import HookConfig, TurnHookPipeline, TurnHooksConfig


@pytest.mark.asyncio
async def test_only_when_tools_skips_pre_turn_without_tools() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pipe = TurnHookPipeline(
            TurnHooksConfig(
                enabled=True,
                pre_turn_hooks=[HookConfig(type="http", url="http://hook.local/pre", only_when_tools=True)],
            ),
            http_client=client,
        )
        await pipe.on_request({"messages": [{"role": "user", "content": "hi"}]})
        assert calls == []
        await pipe.on_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            }
        )
        assert calls == ["/pre"]


@pytest.mark.asyncio
async def test_only_when_session_meta_skips_post_turn_without_meta_unless_truncated() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pipe = TurnHookPipeline(
            TurnHooksConfig(
                enabled=True,
                post_turn_hooks=[
                    HookConfig(type="http", url="http://hook.local/post", only_when_session_meta=True)
                ],
            ),
            http_client=client,
        )
        await pipe.on_response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
        await asyncio.sleep(0.05)
        assert len(calls) == 0

        await pipe.on_response(
            {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}]}
        )
        await asyncio.sleep(0.05)
        assert len(calls) == 1

        await pipe.on_response(
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
            model_meta={"conversation_id": "conv-123"},
        )
        await asyncio.sleep(0.05)
        assert len(calls) == 2
