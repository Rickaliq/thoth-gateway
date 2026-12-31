"""HTTP interceptor for /v1/chat/completions turn hooks and layer provenance."""
from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from thoth_gateway.hooks import LAST_HARNESS_EVENTS, TurnHookPipeline
from thoth_gateway.layers import LAST_LAYER_PROVENANCE, LayerController, LayerSettings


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


def _merge_provenance_headers(
    raw_headers: list[tuple[bytes, bytes]],
    prov_headers: dict[str, str],
    *,
    strip_content_length: bool = False,
) -> list[tuple[bytes, bytes]]:
    if not prov_headers and not strip_content_length:
        return raw_headers
    skip = {k.lower().encode("latin-1") for k in prov_headers}
    if strip_content_length:
        skip.add(b"content-length")
        skip.add(b"transfer-encoding")
    merged = [(k, v) for k, v in raw_headers if k.lower() not in skip]
    for k, v in prov_headers.items():
        merged.append((k.encode("latin-1"), v.encode("latin-1")))
    return merged


def _header_map(raw_headers: list[tuple[bytes, bytes]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in raw_headers:
        out[k.decode("latin-1").lower()] = v.decode("latin-1").strip()
    return out


def _extract_request_model_meta(
    payload: dict[str, Any], raw_headers: list[tuple[bytes, bytes]]
) -> dict[str, str]:
    headers = _header_map(raw_headers)
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    meta: dict[str, str] = {}
    model_id = str(payload.get("model") or headers.get("x-thoth-model-id") or "").strip()
    hw = str(
        headers.get("x-thoth-hardware-profile")
        or payload.get("hardware_profile")
        or metadata.get("hardware_profile")
        or ""
    ).strip()
    conv_id = str(
        headers.get("x-thoth-conversation-id")
        or payload.get("conversation_id")
        or metadata.get("conversation_id")
        or ""
    ).strip()
    wu_id = str(
        headers.get("x-thoth-work-unit-id")
        or payload.get("work_unit_id")
        or metadata.get("work_unit_id")
        or ""
    ).strip()
    if model_id:
        meta["model_id"] = model_id
    if hw:
        meta["hardware_profile"] = hw
    if conv_id:
        meta["conversation_id"] = conv_id
    if wu_id:
        meta["work_unit_id"] = wu_id
    return meta


def register_hook_interceptor(
    app: FastAPI,
    hook_pipeline: TurnHookPipeline | None,
    layer_controller: LayerController | None = None,
) -> None:
    """Register the /v1/chat/completions hook & layer interceptor."""
    if layer_controller is None and (hook_pipeline is None or not hook_pipeline.enabled):
        return

    class _TurnHookMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.asgi_app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.asgi_app(scope, receive, send)
                return

            path = str(scope.get("path") or "")
            effective_settings: LayerSettings | None = None
            prov_headers: dict[str, str] = {}
            token = None
            ev_token = None
            harness_events: dict[str, Any] = {}

            is_hook_route = scope.get("method") == "POST" and path == "/v1/chat/completions"
            if layer_controller is not None:
                try:
                    effective_settings, preset_label = layer_controller.resolve_for_headers(
                        scope.get("headers")
                    )
                except ValueError as exc:
                    resp = JSONResponse({"error": str(exc)}, status_code=400)
                    await resp(scope, receive, send)
                    return
                harness_version, harness_sha256 = layer_controller.harness_identity(effective_settings)
                computed_prov = layer_controller.provenance_headers(
                    effective_settings,
                    preset_label,
                    harness_version=harness_version,
                    harness_sha256=harness_sha256,
                )
                if is_hook_route or path.endswith("/runtime-config"):
                    prov_headers = computed_prov
                token = LAST_LAYER_PROVENANCE.set(computed_prov)
            if is_hook_route:
                ev_token = LAST_HARNESS_EVENTS.set(harness_events)

            async def _send_with_provenance(message: dict[str, Any]) -> None:
                if prov_headers and message.get("type") == "http.response.start":
                    active_prov = LAST_LAYER_PROVENANCE.get() or prov_headers
                    msg = dict(message)
                    msg["headers"] = _merge_provenance_headers(
                        list(message.get("headers") or []), active_prov
                    )
                    await send(msg)
                    return
                await send(message)

            try:
                if (
                    scope.get("method") != "POST"
                    or path != "/v1/chat/completions"
                    or hook_pipeline is None
                ):
                    await self.asgi_app(scope, receive, _send_with_provenance)
                    return

                hooks_active = (
                    effective_settings.hooks_enabled
                    if effective_settings is not None
                    else hook_pipeline.enabled
                )
                if not hooks_active:
                    await self.asgi_app(scope, receive, _send_with_provenance)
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
                    await self.asgi_app(
                        scope, await _replay_receive(raw_body), _send_with_provenance
                    )
                    return

                model_meta = _extract_request_model_meta(payload, list(scope.get("headers") or []))
                modified_payload, early_block = await hook_pipeline.on_request(
                    payload,
                    effective_settings=effective_settings,
                    model_meta=model_meta,
                )
                if early_block is not None:
                    resp = JSONResponse(early_block, status_code=200, headers=prov_headers)
                    await resp(scope, receive, send)
                    return

                new_body = (
                    raw_body
                    if modified_payload is payload
                    else json.dumps(modified_payload).encode("utf-8")
                )
                is_stream = bool(modified_payload.get("stream"))
                if is_stream:
                    stream_hooks_active = (
                        effective_settings.on_tool_calls or effective_settings.post_turn_hooks
                        if effective_settings is not None
                        else hook_pipeline.enabled
                    )
                    if not stream_hooks_active:
                        await self.asgi_app(
                            scope, await _replay_receive(new_body), _send_with_provenance
                        )
                        return

                    await self._handle_streaming_hooks(
                        scope,
                        await _replay_receive(new_body),
                        send,
                        effective_settings=effective_settings,
                        prov_headers=prov_headers,
                        model_meta=model_meta,
                    )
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
                    await send(
                        {
                            "type": "http.response.start",
                            "status": resp_status,
                            "headers": _merge_provenance_headers(resp_headers, prov_headers),
                        }
                    )
                    await send({"type": "http.response.body", "body": resp_bytes, "more_body": False})
                    return

                updated = await hook_pipeline.on_response(
                    resp_data,
                    effective_settings=effective_settings,
                    model_meta=model_meta,
                )
                headers_dict = {
                    k.decode("latin-1"): v.decode("latin-1")
                    for k, v in resp_headers
                    if k.lower() not in (b"content-length", b"transfer-encoding")
                }
                headers_dict.update(LAST_LAYER_PROVENANCE.get() or prov_headers)
                if harness_events:
                    headers_dict["x-thoth-harness-events"] = json.dumps(
                        harness_events, separators=(",", ":"), sort_keys=True
                    )
                out = JSONResponse(updated, status_code=resp_status, headers=headers_dict)
                await out(scope, receive, send)
            finally:
                if ev_token is not None:
                    LAST_HARNESS_EVENTS.reset(ev_token)
                if token is not None:
                    LAST_LAYER_PROVENANCE.reset(token)

        async def _handle_streaming_hooks(
            self,
            scope: dict[str, Any],
            replay_receive: Callable[[], Any],
            send: Any,
            *,
            effective_settings: LayerSettings | None,
            prov_headers: dict[str, str],
            model_meta: dict[str, str] | None = None,
        ) -> None:
            assert hook_pipeline is not None
            resp_status = 200
            resp_headers: list[tuple[bytes, bytes]] = []
            started_event = asyncio.Event()
            chunk_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

            async def _queue_send(message: dict[str, Any]) -> None:
                nonlocal resp_status, resp_headers
                msg_type = message.get("type")
                if msg_type == "http.response.start":
                    resp_status = int(message.get("status", 200))
                    resp_headers = list(message.get("headers") or [])
                    started_event.set()
                elif msg_type == "http.response.body":
                    body = message.get("body", b"")
                    if body:
                        await chunk_queue.put(body)
                    if not message.get("more_body", False):
                        await chunk_queue.put(None)

            downstream_task = asyncio.create_task(
                self.asgi_app(scope, replay_receive, _queue_send)
            )
            start_wait_task = asyncio.create_task(started_event.wait())
            try:
                await asyncio.wait(
                    {start_wait_task, downstream_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not start_wait_task.done():
                    start_wait_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await start_wait_task
                if not started_event.is_set():
                    await downstream_task
                    return
                content_type = ""
                for k, v in resp_headers:
                    if k.lower() == b"content-type":
                        content_type = v.decode("latin-1").lower()
                        break

                is_sse = resp_status < 400 and "text/event-stream" in content_type
                active_prov = dict(LAST_LAYER_PROVENANCE.get() or prov_headers)
                pre_events = LAST_HARNESS_EVENTS.get()
                if pre_events:
                    active_prov["x-thoth-harness-events"] = json.dumps(
                        pre_events, separators=(",", ":"), sort_keys=True
                    )
                await send(
                    {
                        "type": "http.response.start",
                        "status": resp_status,
                        "headers": _merge_provenance_headers(
                            resp_headers,
                            active_prov,
                            strip_content_length=is_sse,
                        ),
                    }
                )

                async def _iter_queue() -> AsyncIterator[bytes]:
                    while True:
                        item = await chunk_queue.get()
                        if item is None:
                            break
                        yield item

                if not is_sse:
                    async for raw_chunk in _iter_queue():
                        await send(
                            {"type": "http.response.body", "body": raw_chunk, "more_body": True}
                        )
                else:
                    async for out_chunk in hook_pipeline.stream_with_hooks(
                        _iter_sse_lines(_iter_queue()),
                        effective_settings=effective_settings,
                        model_meta=model_meta,
                    ):
                        if out_chunk:
                            await send(
                                {"type": "http.response.body", "body": out_chunk, "more_body": True}
                            )

                await send({"type": "http.response.body", "body": b"", "more_body": False})
                await downstream_task
            finally:
                if not downstream_task.done():
                    downstream_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await downstream_task

    app.add_middleware(_TurnHookMiddleware)
