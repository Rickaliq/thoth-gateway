"""HTTP interceptor for /v1/chat/completions turn hooks."""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from thoth_gateway.hooks import TurnHookPipeline


async def _iter_sse_lines(body_iterator: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Yield complete SSE lines/events from a streaming response body."""
    buffer = b""
    async for chunk in body_iterator:
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            yield line + b"\n"
    if buffer:
        yield buffer


def register_hook_interceptor(
    app: FastAPI, hook_pipeline: Optional[TurnHookPipeline]
) -> None:
    """Register the /v1/chat/completions hook interceptor if pipeline is enabled."""
    if hook_pipeline is None or not hook_pipeline.enabled:
        return

    class _TurnHookMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.asgi_app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if (
                scope.get("type") != "http"
                or scope.get("method") != "POST"
                or scope.get("path") != "/v1/chat/completions"
            ):
                await self.asgi_app(scope, receive, send)
                return

            body_chunks: list[bytes] = []
            while True:
                message = await receive()
                if message.get("type") == "http.request":
                    body_chunks.append(message.get("body", b""))
                    if not message.get("more_body", False):
                        break
                elif message.get("type") == "http.disconnect":
                    break
            raw_body = b"".join(body_chunks)

            async def _replay_receive(data: bytes) -> Callable[[], Any]:
                sent = False

                async def _recv() -> dict[str, Any]:
                    nonlocal sent
                    if not sent:
                        sent = True
                        return {"type": "http.request", "body": data, "more_body": False}
                    return await receive()

                return _recv

            try:
                payload = json.loads(raw_body) if raw_body else {}
            except json.JSONDecodeError:
                await self.asgi_app(scope, await _replay_receive(raw_body), send)
                return

            modified_payload, early_block = await hook_pipeline.on_request(payload)
            if early_block is not None:
                resp = JSONResponse(early_block, status_code=200)
                await resp(scope, receive, send)
                return

            new_body = json.dumps(modified_payload).encode("utf-8")
            is_stream = bool(modified_payload.get("stream"))
            if is_stream:
                await self.asgi_app(scope, await _replay_receive(new_body), send)
                return

            resp_status = 200
            resp_headers: list[tuple[bytes, bytes]] = []
            resp_body_chunks: list[bytes] = []

            async def _capture_send(message: dict[str, Any]) -> None:
                nonlocal resp_status, resp_headers
                if message.get("type") == "http.response.start":
                    resp_status = int(message.get("status", 200))
                    resp_headers = list(message.get("headers") or [])
                elif message.get("type") == "http.response.body":
                    resp_body_chunks.append(message.get("body", b""))

            await self.asgi_app(scope, await _replay_receive(new_body), _capture_send)
            resp_bytes = b"".join(resp_body_chunks)
            try:
                resp_data = json.loads(resp_bytes)
            except json.JSONDecodeError:
                await send({"type": "http.response.start", "status": resp_status, "headers": resp_headers})
                await send({"type": "http.response.body", "body": resp_bytes, "more_body": False})
                return

            updated = await hook_pipeline.on_response(resp_data)
            headers_dict = {
                k.decode("latin-1"): v.decode("latin-1")
                for k, v in resp_headers
                if k.lower() not in (b"content-length", b"transfer-encoding")
            }
            out = JSONResponse(updated, status_code=resp_status, headers=headers_dict)
            await out(scope, receive, send)

    app.add_middleware(_TurnHookMiddleware)
