"""Streaming upstream HTTP forwarding and usage observation for StudioDataPlane."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from thoth_gateway.dataplane.http_helpers import (
    _UI_COOKIE,
    ResolvedModel,
    _json_response,
    _late_error,
    _rewrite_html_base,
    _safe_upstream_headers,
    _send_response_start,
    _strip_credential_pairs,
)
from thoth_gateway.dataplane.stream_guards import LoopFlagDetector
from thoth_gateway.dataplane.trace_helpers import (
    _sync_observer,
    _touch_output_timing,
    _usage_tokens,
)
from thoth_gateway.dataplane.usage import UsageContentDecoder, UsageObserver


def _remaining_budget(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _chunk_timeout(
    *,
    wall_deadline: float | None,
    idle_timeout: float | None,
    saw_first_byte: bool,
) -> tuple[float | None, str | None]:
    """Return ``(timeout_seconds, stop_reason_if_expired)`` for the next raw chunk."""
    wall_rem = _remaining_budget(wall_deadline)
    if wall_rem is not None and wall_rem <= 0:
        return 0.0, "turn_timeout"
    if saw_first_byte and idle_timeout is not None:
        if wall_rem is None or idle_timeout < wall_rem:
            return idle_timeout, "stream_stall"
    if wall_rem is not None:
        return wall_rem, "turn_timeout"
    return None, None


_MAX_BUFFERED_JSON_BYTES = 16 * 1024 * 1024


def _slots_all_idle(slots: Any) -> bool:
    if not isinstance(slots, list):
        return False
    for slot in slots:
        if not isinstance(slot, dict):
            continue
        if slot.get("is_processing") is True:
            return False
        state = slot.get("state")
        if state is not None and state != 0:
            return False
    return True


async def verify_slot_released(
    client: httpx.AsyncClient,
    generation: Any,
    *,
    timeout: float = 2.0,
) -> bool:
    """Bounded /slots probe (+ best-effort erase) to confirm engine slot release."""
    upstream = getattr(generation, "upstream", None)
    if not upstream or not getattr(generation, "ready", False):
        return False
    deadline = time.monotonic() + max(0.1, float(timeout))
    erased_attempted = False
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        probe_timeout = min(1.0, remaining)
        try:
            resp = await client.request(
                "GET",
                f"{upstream}/slots",
                headers={"accept": "application/json"},
                timeout=probe_timeout,
            )
        except httpx.HTTPError:
            return False
        if resp.status_code != 200:
            return False
        try:
            slots = resp.json()
        except ValueError:
            return False
        if not isinstance(slots, list):
            return False
        if _slots_all_idle(slots):
            return True
        if not erased_attempted:
            erased_attempted = True
            for slot in slots:
                if not isinstance(slot, dict):
                    continue
                is_busy = slot.get("is_processing") is True or (
                    slot.get("state") is not None and slot.get("state") != 0
                )
                slot_id = slot.get("id")
                if is_busy and isinstance(slot_id, int) and not isinstance(slot_id, bool):
                    erase_rem = deadline - time.monotonic()
                    if erase_rem <= 0:
                        return False
                    try:
                        await client.request(
                            "POST",
                            f"{upstream}/slots/{slot_id}?action=erase",
                            timeout=min(0.5, erase_rem),
                        )
                    except httpx.HTTPError:
                        pass
        sleep_s = min(0.05, max(0.0, deadline - time.monotonic()))
        if sleep_s <= 0:
            return False
        await asyncio.sleep(sleep_s)


async def proxy_upstream(
    dp: Any,
    scope: dict[str, Any],
    send: Callable,
    generation: Any,
    resolved: ResolvedModel,
    upstream_path: str,
    body: bytes,
    origin: str,
) -> tuple[int, int, int, int]:
    """Forward a request to a live engine generation and stream bytes unchanged."""
    connection_tokens = {
        token.strip().lower().encode("latin-1")
        for key, value in scope.get("headers", [])
        if key.lower() == b"connection"
        for token in value.decode("latin-1").split(",")
        if token.strip()
    }
    excluded_headers = {
        b"host",
        b"content-length",
        b"connection",
        b"keep-alive",
        b"proxy-connection",
        b"te",
        b"trailer",
        b"transfer-encoding",
        b"upgrade",
        b"x-studio-service-key",
        b"authorization",
        b"x-api-key",
        b"x-api-key-id",
        *connection_tokens,
    }
    headers = {
        key.decode("latin-1"): value.decode("latin-1")
        for key, value in scope.get("headers", [])
        # Studio's credentials and internal x-thoth-* control headers stop at
        # this boundary; hop-by-hop fields only describe the downstream link.
        if key.lower() not in excluded_headers and not key.lower().startswith(b"x-thoth-")
    }
    # Keep the proxy's UI-grant cookie out of the engine; the page's own
    # cookies (if any) still pass through untouched.
    if _UI_COOKIE in headers.get("cookie", ""):
        pairs = [
            pair
            for pair in headers["cookie"].split(";")
            if pair.strip().split("=", 1)[0] != _UI_COOKIE
        ]
        if pairs:
            headers["cookie"] = ";".join(pairs)
        else:
            del headers["cookie"]
    headers["X-Studio-Model"] = resolved.model_id
    # Browser-supplied proxy credentials (?key=) stop at this boundary:
    # engines only ever see the business parameters of the request. The
    # raw pairs are kept verbatim so passthrough stays byte-faithful.
    query = _strip_credential_pairs(scope.get("query_string", b"").decode("latin-1"))
    url = generation.upstream + upstream_path + (("?" + query) if query else "")
    request = dp.client.build_request(
        scope.get("method", "GET"), url, headers=headers, content=body
    )
    trace = scope.get("studio.trace", {})
    raw_wall = getattr(dp, "max_turn_wall_seconds", None)
    wall_timeout = float(raw_wall) if isinstance(raw_wall, (int, float)) and raw_wall > 0 else None
    raw_idle = getattr(dp, "stream_idle_timeout", None)
    idle_timeout = float(raw_idle) if isinstance(raw_idle, (int, float)) and raw_idle > 0 else None
    loop_flag_enabled = bool(getattr(dp, "loop_flag_enabled", True))
    # Start the turn wall clock AFTER cold model load/queueing completes so
    # readiness latency never eats into the generation SLA.
    upstream_started = time.monotonic()
    wall_deadline = (upstream_started + wall_timeout) if wall_timeout is not None else None
    scope["studio.needs_slot_verify"] = True
    try:
        send_coro = dp.client.send(request, stream=True)
        wall_rem = _remaining_budget(wall_deadline)
        upstream = (
            await asyncio.wait_for(send_coro, timeout=wall_rem)
            if wall_rem is not None
            else await send_coro
        )
    except asyncio.TimeoutError:
        slot_released = await verify_slot_released(dp.client, generation)
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "turn_timeout"
        trace["stop_reason"] = "turn_timeout"
        trace["slot_released"] = slot_released
        await _json_response(
            send,
            504,
            {
                "error": f"turn wall-clock timeout ({wall_timeout:.1f}s) exceeded",
                "thoth_meta": {
                    "stop_reason": "turn_timeout",
                    "suspected_loop": False,
                    "slot_released": slot_released,
                },
            },
            origin=origin,
        )
        return 504, 0, 0, 0
    except httpx.PoolTimeout as exc:
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "upstream_pool_timeout"
        await _json_response(send, 429, {"error": str(exc)}, origin=origin)
        return 429, 0, 0, 0
    except httpx.TimeoutException as exc:
        slot_released = await verify_slot_released(dp.client, generation)
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "upstream_timeout"
        trace["stop_reason"] = "upstream_timeout"
        trace["slot_released"] = slot_released
        await _json_response(
            send,
            504,
            {
                "error": str(exc),
                "thoth_meta": {
                    "stop_reason": "upstream_timeout",
                    "suspected_loop": False,
                    "slot_released": slot_released,
                },
            },
            origin=origin,
        )
        return 504, 0, 0, 0
    except httpx.HTTPError as exc:
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "upstream_connection_error"
        if hasattr(dp.registry, "inspect_generation_fault"):
            dp.registry.inspect_generation_fault(generation, hint=str(exc))
        await _json_response(send, 502, {"error": str(exc)}, origin=origin)
        return 502, 0, 0, 0
    response_started = False
    try:
        output_bytes = 0
        content_type = upstream.headers.get("content-type", "").lower()
        is_sse = "text/event-stream" in content_type
        is_json = "json" in content_type
        observer = UsageObserver(is_sse)
        loop_detector = LoopFlagDetector(sse=is_sse) if (loop_flag_enabled and (is_sse or is_json)) else None
        buffered_json_chunks: list[bytes] = []
        buffered_json_bytes = 0
        trace = scope.get("studio.trace", {})
        if is_sse:
            trace["response_transport"] = "sse"
        elif is_json:
            trace["response_transport"] = "buffered"
        elif "text/html" in content_type:
            trace["response_transport"] = "html"
        else:
            trace["response_transport"] = "opaque"
        # A buffered response has no observable first-output event until its
        # complete body arrives, so it stays in "forwarding" (not
        # "streaming") for the whole generation.
        trace["state"] = "streaming" if is_sse else "forwarding"
        observe_usage = is_json or is_sse
        usage_decoder = UsageContentDecoder(
            upstream.headers.get("content-encoding", "").lower()
        )
        if "text/html" in content_type:
            html = await upstream.aread()
            html = _rewrite_html_base(html, resolved.model_id)
            response_headers = _safe_upstream_headers(
                upstream, drop=("etag", "content-encoding")
            )
            response_headers.append(("content-length", str(len(html))))
            await _send_response_start(send, upstream.status_code, response_headers, origin)
            response_started = True
            await send({"type": "http.response.body", "body": html})
            prompt_tokens, completion_tokens = _usage_tokens(html)
            trace["observed_input_tokens"] = prompt_tokens if prompt_tokens else None
            trace["observed_output_tokens"] = completion_tokens if completion_tokens else None
            trace["usage_reported"] = bool(prompt_tokens or completion_tokens)
            trace["transport_complete"] = True
            trace["structural_complete"] = True
            trace["usage_authoritative"] = bool(prompt_tokens or completion_tokens)
            trace["output_authoritative"] = bool(prompt_tokens or completion_tokens)
            scope["studio.needs_slot_verify"] = False
            return upstream.status_code, len(html), prompt_tokens, completion_tokens
        defer_headers = is_json and not is_sse
        deferred_chunks: list[bytes] = []
        deferred_bytes = 0
        if not defer_headers:
            await _send_response_start(
                send, upstream.status_code, _safe_upstream_headers(upstream), origin
            )
            response_started = True
        request_started = scope.get("studio.started", time.monotonic())
        raw_iter = upstream.aiter_raw().__aiter__()
        saw_first_byte = False
        while True:
            timeout_s, timeout_reason = _chunk_timeout(
                wall_deadline=wall_deadline,
                idle_timeout=idle_timeout if is_sse else None,
                saw_first_byte=saw_first_byte,
            )
            try:
                if timeout_reason is not None and timeout_s is not None:
                    if timeout_s <= 0:
                        raise asyncio.TimeoutError()
                    chunk = await asyncio.wait_for(raw_iter.__anext__(), timeout=timeout_s)
                else:
                    chunk = await raw_iter.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                stop_reason = timeout_reason or "turn_timeout"
                slot_released = await verify_slot_released(dp.client, generation)
                scope["studio.needs_slot_verify"] = False
                trace["error"] = stop_reason
                trace["stop_reason"] = stop_reason
                trace["slot_released"] = slot_released
                loop_meta: dict[str, Any] = {"suspected_loop": False}
                if loop_detector is not None:
                    if not is_sse and buffered_json_chunks:
                        loop_detector.feed_buffered_json(b"".join(buffered_json_chunks))
                    else:
                        loop_detector.finish()
                    loop_meta = loop_detector.meta()
                    trace.update(loop_meta)
                _sync_observer(trace, observer, usage_decoder)
                meta_payload = {"stop_reason": stop_reason, "slot_released": slot_released, **loop_meta}
                if is_sse:
                    meta_event = (
                        b"data: "
                        + json.dumps({"thoth_meta": meta_payload}, separators=(",", ":")).encode("utf-8")
                        + b"\n\n"
                    )
                    await send({"type": "http.response.body", "body": meta_event, "more_body": True})
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                elif not response_started:
                    await _json_response(
                        send,
                        504,
                        {"error": stop_reason, "thoth_meta": meta_payload},
                        origin=origin,
                    )
                else:
                    await _late_error(send, 504, stop_reason, response_started, thoth_meta=meta_payload, is_sse=False)
                return 504, output_bytes, observer.input_tokens, observer.output_tokens
            saw_first_byte = True
            output_bytes += len(chunk)
            if trace.get("first_byte_ms") is None:
                trace["first_byte_ms"] = (time.monotonic() - request_started) * 1000
            before_events = observer.output_event_count
            if observe_usage:
                for decoded in usage_decoder.chunks(chunk):
                    observer.feed(decoded)
                    if loop_detector is not None:
                        if is_sse:
                            loop_detector.feed(decoded)
                        elif buffered_json_bytes + len(decoded) <= 2 * 1024 * 1024:
                            buffered_json_chunks.append(decoded)
                            buffered_json_bytes += len(decoded)
            _touch_output_timing(trace, observer, request_started, before_events)
            _sync_observer(trace, observer, usage_decoder)
            if defer_headers:
                deferred_chunks.append(chunk)
                deferred_bytes += len(chunk)
                if deferred_bytes > _MAX_BUFFERED_JSON_BYTES:
                    await _send_response_start(
                        send, upstream.status_code, _safe_upstream_headers(upstream), origin
                    )
                    response_started = True
                    defer_headers = False
                    for buffered in deferred_chunks:
                        await send({"type": "http.response.body", "body": buffered, "more_body": True})
                    deferred_chunks.clear()
            else:
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
        if defer_headers:
            await _send_response_start(
                send, upstream.status_code, _safe_upstream_headers(upstream), origin
            )
            response_started = True
            full_body = b"".join(deferred_chunks)
            deferred_chunks.clear()
            await send({"type": "http.response.body", "body": full_body, "more_body": False})
        else:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        scope["studio.needs_slot_verify"] = False
        before_finish = observer.output_event_count
        observer.finish()
        if loop_detector is not None:
            if is_sse:
                loop_detector.finish()
            elif buffered_json_chunks:
                loop_detector.feed_buffered_json(b"".join(buffered_json_chunks))
            loop_meta = loop_detector.meta()
            if loop_meta.get("suspected_loop"):
                trace.update(loop_meta)
        _touch_output_timing(trace, observer, request_started, before_finish)
        if upstream_path.endswith("/embeddings") and observer.input_tokens is not None:
            observer.output_tokens = 0
        _sync_observer(trace, observer, usage_decoder)
        trace["transport_complete"] = bool(observe_usage and usage_decoder.complete)
        trace["structural_complete"] = bool(observer.structural_complete)
        trace["usage_authoritative"] = bool(
            observe_usage and usage_decoder.complete and observer.usage_authoritative
        )
        trace["output_authoritative"] = bool(
            observe_usage and usage_decoder.complete and observer.output_authoritative
        )
        trace["output_event_count"] = observer.output_event_count
        return upstream.status_code, output_bytes, observer.input_tokens, observer.output_tokens
    except httpx.PoolTimeout as exc:
        trace["error"] = "upstream_pool_timeout"
        _sync_observer(trace, observer, usage_decoder)
        await _late_error(send, 429, str(exc), response_started)
        return 429, output_bytes, observer.input_tokens, observer.output_tokens
    except httpx.TimeoutException as exc:
        slot_released = await verify_slot_released(dp.client, generation)
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "upstream_stream_timeout"
        trace["stop_reason"] = "upstream_stream_timeout"
        trace["slot_released"] = slot_released
        _sync_observer(trace, observer, usage_decoder)
        meta_payload = {"stop_reason": "upstream_stream_timeout", "slot_released": slot_released}
        await _late_error(
            send, 504, str(exc), response_started, thoth_meta=meta_payload, is_sse=is_sse
        )
        return 504, output_bytes, observer.input_tokens, observer.output_tokens
    except httpx.HTTPError as exc:
        scope["studio.needs_slot_verify"] = False
        trace["error"] = "upstream_stream_error"
        if hasattr(dp.registry, "inspect_generation_fault"):
            dp.registry.inspect_generation_fault(generation, hint=str(exc))
        _sync_observer(trace, observer, usage_decoder)
        await _late_error(send, 502, str(exc), response_started, is_sse=is_sse)
        return 502, output_bytes, observer.input_tokens, observer.output_tokens
    finally:
        await upstream.aclose()
