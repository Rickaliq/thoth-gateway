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

    @app.middleware("http")
    async def _turn_hook_middleware(request: Request, call_next: Callable[..., Any]) -> Any:
        if request.method != "POST" or request.url.path != "/v1/chat/completions":
            return await call_next(request)

        raw_body = await request.body()
        try:
            payload = json.loads(raw_body) if raw_body else {}
        except json.JSONDecodeError:
            return await call_next(request)

        modified_payload, early_block = await hook_pipeline.on_request(payload)
        if early_block is not None:
            return JSONResponse(early_block, status_code=200)

        new_body = json.dumps(modified_payload).encode("utf-8")

        async def _receive() -> dict[str, Any]:
            return {"type": "http.request", "body": new_body, "more_body": False}

        request._receive = _receive  # type: ignore[attr-defined]
        request._body = new_body  # type: ignore[attr-defined]

        response = await call_next(request)
        content_type = response.headers.get("content-type", "")
        is_stream = bool(modified_payload.get("stream")) or content_type.startswith(
            "text/event-stream"
        )

        if is_stream:
            headers = {
                k: v
                for k, v in response.headers.items()
                if k.lower() not in ("content-length", "transfer-encoding")
            }
            return StreamingResponse(
                hook_pipeline.stream_with_hooks(_iter_sse_lines(response.body_iterator)),
                status_code=response.status_code,
                headers=headers,
                media_type="text/event-stream",
            )

        chunks: list[bytes] = []
        async for chunk in response.body_iterator:
            chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode("utf-8"))
        resp_bytes = b"".join(chunks)
        try:
            resp_data = json.loads(resp_bytes)
        except json.JSONDecodeError:
            return response

        updated = await hook_pipeline.on_response(resp_data)
        headers = {
            k: v
            for k, v in response.headers.items()
            if k.lower() not in ("content-length", "transfer-encoding")
        }
        return JSONResponse(updated, status_code=response.status_code, headers=headers)
