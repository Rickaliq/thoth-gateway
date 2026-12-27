"""Streaming upstream HTTP forwarding and usage observation for StudioDataPlane."""

from __future__ import annotations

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
from thoth_gateway.dataplane.trace_helpers import (
    _sync_observer,
    _touch_output_timing,
    _usage_tokens,
)
from thoth_gateway.dataplane.usage import UsageContentDecoder, UsageObserver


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
        # Studio's credentials are consumed here; hop-by-hop fields only
        # describe the downstream connection.
        if key.lower() not in excluded_headers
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
    try:
        upstream = await dp.client.send(request, stream=True)
    except httpx.PoolTimeout as exc:
        trace["error"] = "upstream_pool_timeout"
        await _json_response(send, 429, {"error": str(exc)}, origin=origin)
        return 429, 0, 0, 0
    except httpx.TimeoutException as exc:
        trace["error"] = "upstream_timeout"
        await _json_response(send, 504, {"error": str(exc)}, origin=origin)
        return 504, 0, 0, 0
    except httpx.HTTPError as exc:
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
        observer = UsageObserver(is_sse)
        trace = scope.get("studio.trace", {})
        if is_sse:
            trace["response_transport"] = "sse"
        elif "json" in content_type:
            trace["response_transport"] = "buffered"
        elif "text/html" in content_type:
            trace["response_transport"] = "html"
        else:
            trace["response_transport"] = "opaque"
        # A buffered response has no observable first-output event until its
        # complete body arrives, so it stays in "forwarding" (not
        # "streaming") for the whole generation.
        trace["state"] = "streaming" if is_sse else "forwarding"
        observe_usage = "json" in content_type or is_sse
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
            return upstream.status_code, len(html), prompt_tokens, completion_tokens
        await _send_response_start(
            send, upstream.status_code, _safe_upstream_headers(upstream), origin
        )
        response_started = True
        request_started = scope.get("studio.started", time.monotonic())
        async for chunk in upstream.aiter_raw():
            output_bytes += len(chunk)
            if trace.get("first_byte_ms") is None:
                trace["first_byte_ms"] = (time.monotonic() - request_started) * 1000
            before_events = observer.output_event_count
            if observe_usage:
                for decoded in usage_decoder.chunks(chunk):
                    observer.feed(decoded)
            _touch_output_timing(trace, observer, request_started, before_events)
            _sync_observer(trace, observer, usage_decoder)
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})
        before_finish = observer.output_event_count
        observer.finish()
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
        trace["error"] = "upstream_stream_timeout"
        _sync_observer(trace, observer, usage_decoder)
        await _late_error(send, 504, str(exc), response_started)
        return 504, output_bytes, observer.input_tokens, observer.output_tokens
    except httpx.HTTPError as exc:
        trace["error"] = "upstream_stream_error"
        if hasattr(dp.registry, "inspect_generation_fault"):
            dp.registry.inspect_generation_fault(generation, hint=str(exc))
        _sync_observer(trace, observer, usage_decoder)
        await _late_error(send, 502, str(exc), response_started)
        return 502, output_bytes, observer.input_tokens, observer.output_tokens
    finally:
        await upstream.aclose()
