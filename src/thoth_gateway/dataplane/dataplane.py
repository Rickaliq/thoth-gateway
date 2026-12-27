"""Streaming ASGI dataplane for the native Studio proxy.

Request routing, CORS, and auth behavior is adapted from llama-swap
(internal/server, MIT); see THIRD_PARTY_NOTICES.md.

Internal implementation is decomposed across cohesive submodules:
- ``http_helpers``: HTTP/ASGI, cookie, query, HTML, and JSON primitives
- ``trace_helpers``: observation timing, protocol metadata, and token budgeting
- ``compat_routes``: discovery/compatibility routes and live engine inspection
- ``admin_routes``: proxy-owned admin/control routes and model load lifecycle
- ``proxy_stream``: streaming upstream forwarding and usage observation
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from http.cookiejar import CookieJar
from typing import Any, Callable, Optional

import httpx

from thoth_gateway.dataplane.accounting import Accounting, AdmissionError
from thoth_gateway.dataplane.admin_routes import handle_admin_route, handle_model_load
from thoth_gateway.dataplane.compat_routes import (
    _COMPAT_DISCOVERY_PATHS,
    _COMPAT_MODEL_PREFIX,
    catalog_payload,
    compat_engine_json,
    compat_model,
    handle_compat_route,
    handle_runtime_config,
    handle_strict_slots,
    permitted_catalog,
    query_engine_json,
    resolve_override_or_active,
    select_live_compat_target,
)
from thoth_gateway.dataplane.cors import cors_headers, cors_preflight
from thoth_gateway.dataplane.http_helpers import (
    Authorizer,
    BodyTooLarge,
    CatalogProvider,
    DEFAULT_MAX_BODY_BYTES,
    ModelAuthorizer,
    ModelResolver,
    NoUpstreamCookieStorage,
    RequestDisconnected,
    ResolvedModel,
    STRIPPED_ROUTE_PREFIXES,
    _LANDING,
    _UI_COOKIE,
    _is_strict_props,
    _json_body,
    _json_response,
    _landing_page,
    _late_error,
    _model_route,
    _prepare_body,
    _query_key,
    _quota_headers,
    _read_body,
    _redirect_with_ui_cookie,
    _requested_model,
    _requested_stream,
    _rewrite_html_base,
    _safe_upstream_headers,
    _send_response_start,
    _strip_credential_pairs,
    _strip_version_prefix,
    _ui_cookie_grants,
    _ui_cookie_value,
)
from thoth_gateway.dataplane.observation import (
    PROTOCOL_UNKNOWN,
    SCHEMA_VERSION,
    finalize_observation,
)
from thoth_gateway.dataplane.proxy_stream import proxy_upstream
from thoth_gateway.dataplane.registry import ProcessRegistry, RegistryError
from thoth_gateway.dataplane.tokenization import count_input, count_route_supported
from thoth_gateway.dataplane.trace_helpers import (
    _engine_build_label,
    _protocol_for_request,
    _sequence_scope,
    _sync_observer,
    _touch_output_timing,
    _usage_tokens,
    budget_request_body,
)
from thoth_gateway.dataplane.transport import UpstreamTransport

__all__ = [
    "Authorizer",
    "BodyTooLarge",
    "CatalogProvider",
    "DEFAULT_MAX_BODY_BYTES",
    "ModelAuthorizer",
    "ModelResolver",
    "NoUpstreamCookieStorage",
    "RequestDisconnected",
    "ResolvedModel",
    "STRIPPED_ROUTE_PREFIXES",
    "StudioDataPlane",
]


class StudioDataPlane:
    """Resolve a model, acquire its generation and stream bytes unchanged."""

    def __init__(
        self,
        registry: ProcessRegistry,
        resolve_model: ModelResolver,
        authorize: Optional[Authorizer] = None,
        catalog: Optional[CatalogProvider] = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        authorize_admin: Optional[Authorizer] = None,
        verify_token: Optional[Callable[[str], bool]] = None,
        global_concurrency: Optional[int] = None,
        queue_timeout: float = 30.0,
        request_timeout: Optional[float] = None,
        authorize_model: Optional[ModelAuthorizer] = None,
        accounting: Accounting | None = None,
        identity_resolver: Callable | None = None,
        resolve_in_executor: bool = False,
        max_queue_size: int = 100,
        stream_idle_timeout: float | None = None,
        pool_timeout: float = 10,
        max_connections: int = 200,
        max_keepalive_connections: int = 40,
        history_retention_days: int = 7,
        history_max_rows: int = 100000,
        default_output_tokens: int = 4096,
        capture_request_payloads: bool = False,
        layer_controller: Optional[Any] = None,
    ) -> None:
        self.accounting = accounting
        self.identity_resolver = identity_resolver
        self.resolve_in_executor = resolve_in_executor
        self.request_timeout = request_timeout
        self.max_queue_size = max_queue_size
        self.max_inflight = max_connections + max_queue_size
        self._waiting = 0
        self._observed_count = 0
        self._queued: dict[str, int] = {}
        self._ticket = 0
        self._flush_task = None
        self.history_retention_days = history_retention_days
        self.history_max_rows = history_max_rows
        self.default_output_tokens = default_output_tokens
        self.capture_request_payloads = bool(capture_request_payloads)
        self.layer_controller = layer_controller
        self.registry = registry
        self.resolve_model = resolve_model
        self.authorize = authorize
        self.authorize_model = authorize_model
        # Proxy administration (unload, logs, activity) needs more than an
        # inference key: the internal service credential. Without an injected
        # admin verifier, planes fall back to the plain authorizer (tests).
        self.authorize_admin = authorize_admin
        # Verifies ?key= / UI-grant-cookie credentials for browser contexts
        # that cannot attach Authorization headers.
        self.verify_token = verify_token
        self.catalog = catalog
        self.max_body_bytes = int(max_body_bytes)
        self.queue_timeout = max(0.1, float(queue_timeout))
        self._global_slots = asyncio.Semaphore(
            min(int(global_concurrency), max_connections) if global_concurrency else max_connections
        )
        self.client = httpx.AsyncClient(
            transport=UpstreamTransport(max_connections, max_keepalive_connections),
            cookies=CookieJar(policy=NoUpstreamCookieStorage()),
            timeout=httpx.Timeout(
                connect=10.0,
                read=stream_idle_timeout,
                write=float(request_timeout) if request_timeout else None,
                pool=pool_timeout,
            ),
            limits=httpx.Limits(
                max_connections=max_connections, max_keepalive_connections=max_keepalive_connections
            ),
            trust_env=False,
        )

    async def close(self) -> None:
        if self._flush_task:
            self._flush_task.cancel()
            await asyncio.gather(self._flush_task, return_exceptions=True)
        try:
            if self.accounting:
                await asyncio.to_thread(
                    self.accounting.flush, self.history_retention_days, self.history_max_rows
                )
        finally:
            await self.client.aclose()

    async def _flush_history(self):
        from logging import getLogger as get_logger

        while True:
            await asyncio.sleep(1)
            try:
                await asyncio.to_thread(
                    self.accounting.flush, self.history_retention_days, self.history_max_rows
                )
            except Exception:
                get_logger(__name__).exception("Proxy history flush failed")

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        path = scope.get("path", "/")
        control = path in {
            "/",
            "/index.html",
            "/health",
            "/wol-health",
            "/ui",
            "/ui/",
            "/running",
            "/unload",
            "/api/models",
            "/api/models/unload",
            "/api/profiles",
            "/api/engines",
            "/api/version",
            "/api/events",
            "/api/events/logs",
        }
        control |= path in ("/models", "/v1/models") and scope.get("method") == "GET"
        control |= path in _COMPAT_DISCOVERY_PATHS and scope.get("method") in ("GET", "HEAD")
        control |= path == "/api/show" and scope.get("method") == "POST"
        control |= path.startswith(_COMPAT_MODEL_PREFIX) and scope.get("method") in (
            "GET",
            "HEAD",
        )
        control |= path.startswith("/api/models/unload/") or (
            path.startswith("/api/models/")
            and (path.endswith("/logs") or path.endswith("/runtime-config"))
        )
        control |= path == "/slots" and scope.get("method") in ("GET", "HEAD") and _is_strict_props(scope)
        control |= path == "/api/profiles/active" and scope.get("method") == "PUT"
        observed = scope.get("type") == "http" and scope.get("method") != "OPTIONS" and not control
        if not observed:
            return await self._handle(scope, receive, send)
        if self.accounting and (self._flush_task is None or self._flush_task.done()):
            self._flush_task = asyncio.create_task(self._flush_history())
        started = time.monotonic()
        trace = {
            "id": uuid.uuid4().hex,
            "schema_version": SCHEMA_VERSION,
            "started_at": time.time(),
            "state": "received",
            "method": scope.get("method"),
            "path": path[:4096],
            "input_bytes": 0,
            "output_bytes": 0,
            "input_tokens": None,
            "output_tokens": None,
            "usage_source": "unknown",
            "usage_status": "missing",
            "usage_complete": False,
            "observation_reasons": [],
            "queue_ms": 0.0,
            "loading_ms": 0.0,
            "ttft_ms": None,
            "first_byte_ms": None,
            "first_output_ms": None,
            "last_output_ms": None,
            "first_visible_text_ms": None,
            "terminal_ms": None,
            "output_interval_ms": None,
            "generation_ms": None,
            "proxy_decode_tokens_per_second": None,
            "output_tokens_per_second": None,
            "request_effective_tokens_per_second": None,
            "decode_rate_quality": None,
            "sequence_scope": "single",
            "output_event_count": 0,
            "status": 0,
            "requested_stream": None,
            "response_transport": "",
        }
        scope = {**scope, "studio.trace": trace, "studio.started": started}
        self._observed_count += 1
        if self.accounting:
            self.accounting.begin(trace)
        scope["studio.overloaded"] = self._observed_count > self.max_inflight
        body_done = asyncio.Event()
        response_started = False
        response_finished = False

        async def tracked_receive():
            message = await receive()
            if message["type"] == "http.disconnect" or (
                message["type"] == "http.request" and not message.get("more_body", False)
            ):
                body_done.set()
            return message

        async def tracked_send(message):
            nonlocal response_started, response_finished
            if message["type"] == "http.response.start":
                trace["status"] = message["status"]
                trace["http_status"] = message["status"]
                response_started = True
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"x-request-id", trace["id"].encode()),
                        *scope.get("studio.limit_headers", []),
                    ],
                }
            elif message["type"] == "http.response.body":
                trace["output_bytes"] += len(message.get("body", b""))
                if not message.get("more_body", False):
                    response_finished = True
            try:
                await send(message)
            except OSError as exc:
                raise RequestDisconnected() from exc

        async def watch_disconnect():
            await body_done.wait()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    if response_finished:
                        await asyncio.Future()
                    return
                await asyncio.sleep(0.01)

        work = asyncio.create_task(self._handle(scope, tracked_receive, tracked_send))
        watcher = asyncio.create_task(watch_disconnect())
        try:
            done, _ = await asyncio.wait(
                (work, watcher), timeout=self.request_timeout, return_when=asyncio.FIRST_COMPLETED
            )
            if work in done:
                await work
                if trace["state"] != "cancelled":
                    trace["state"] = (
                        "completed"
                        if 0 < trace["status"] < 400
                        else ("failed" if trace.get("dispatched") else "rejected")
                    )
            elif watcher in done:
                trace.update(state="cancelled", status=499, error="client_disconnected")
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
            else:
                trace.update(state="failed", status=504, error="request_deadline_exceeded")
                work.cancel()
                await asyncio.gather(work, return_exceptions=True)
                if not response_started:
                    await tracked_send(
                        {
                            "type": "http.response.start",
                            "status": 504,
                            "headers": [(b"content-type", b"application/json")],
                        }
                    )
                    await tracked_send(
                        {
                            "type": "http.response.body",
                            "body": b'{"error":"request deadline exceeded"}',
                        }
                    )
                else:
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
        except asyncio.CancelledError:
            trace.update(state="cancelled", status=499, error="request_cancelled")
            raise
        except RequestDisconnected:
            trace.update(state="cancelled", status=499, error="client_disconnected")
        except Exception as exc:
            trace.update(state="failed", status=502, error=type(exc).__name__)
            if not response_started:
                await tracked_send(
                    {
                        "type": "http.response.start",
                        "status": 502,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await tracked_send(
                    {"type": "http.response.body", "body": b'{"error":"proxy request failed"}'}
                )
            elif not response_finished:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            work.cancel()
            watcher.cancel()
            await asyncio.gather(work, watcher, return_exceptions=True)
            trace["completed_at"] = time.time()
            trace["latency_ms"] = (time.monotonic() - started) * 1000
            if trace.get("first_byte_ms") is not None:
                trace["response_streaming_ms"] = max(
                    0, trace["latency_ms"] - trace["first_byte_ms"]
                )
            dispatched = bool(trace.get("dispatched"))
            observation = finalize_observation(
                engine=str(trace.get("engine") or ""),
                engine_revision=str(trace.get("engine_revision") or ""),
                engine_build=str(trace.get("engine_build") or ""),
                protocol=str(trace.get("protocol") or PROTOCOL_UNKNOWN),
                input_total=trace.get("observed_input_tokens"),
                input_cached=trace.get("observed_input_cached"),
                input_cache_write=trace.get("observed_input_cache_write"),
                input_processed=trace.get("observed_input_processed"),
                output_total=trace.get("observed_output_tokens"),
                output_reasoning=trace.get("observed_output_reasoning"),
                native_timing=trace.get("native_timing"),
                usage_reported=bool(trace.get("usage_reported")),
                usage_authoritative=bool(trace.get("usage_authoritative")),
                output_authoritative=bool(trace.get("output_authoritative")),
                preflight_input=trace.get("counted_input_tokens"),
                reserved_input=trace.get("input_reserved"),
                reserved_output=trace.get("output_reserved"),
                observed_input=trace.get("observed_input_tokens"),
                observed_output=trace.get("observed_output_tokens"),
                dispatched=dispatched,
                transport_complete=bool(trace.get("transport_complete")),
                structural_complete=bool(trace.get("structural_complete")),
                terminal_kind=str(trace.get("terminal_kind") or "none"),
                terminal_error=bool(trace.get("terminal_error")),
                error_after_usage=bool(trace.get("error_after_usage")),
                reasons=[
                    *trace.get("observer_reasons", []),
                    *(["upstream_error"] if trace.get("error") and dispatched else []),
                ],
                first_output_ms=trace.get("first_output_ms"),
                last_output_ms=trace.get("last_output_ms"),
                first_visible_text_ms=trace.get("first_visible_text_ms"),
                terminal_ms=trace.get("terminal_ms"),
                ttft_ms=trace.get("ttft_ms"),
                first_byte_ms=trace.get("first_byte_ms"),
                latency_ms=trace["latency_ms"],
                output_event_count=int(trace.get("output_event_count") or 0),
                bundled_output_events=bool(trace.get("bundled_output_events")),
                sequence_scope=str(trace.get("sequence_scope") or "single"),
                requested_stream=trace.get("requested_stream"),
                response_transport=str(trace.get("response_transport") or ""),
            )
            trace.update(observation)
            trace.pop("phase_started_at", None)
            if dispatched and trace.get("usage_status") in ("partial", "missing"):
                unresolved = [
                    name
                    for name, value in (
                        ("input", trace.get("input_tokens")),
                        ("output", trace.get("output_tokens")),
                    )
                    if value is None
                ]
                if unresolved:
                    trace["retained_charge_reason"] = (
                        "Unknown " + " and ".join(unresolved) + " token count retained"
                    )
            if not dispatched:
                trace.update(
                    input_tokens=0,
                    output_tokens=0,
                    usage_source="not_dispatched",
                    usage_status="not_dispatched",
                )
            if trace.get("reserved"):
                settlement = (
                    trace["id"],
                    trace["input_tokens"],
                    trace["output_tokens"],
                    dispatched,
                )
                try:
                    # Disk work cannot be cancelled; a durable reservation must
                    # always be reconciled or queued for a conservative retry.
                    await asyncio.shield(self.accounting.settle_async(*settlement))
                except Exception:
                    self.accounting.defer_settlement(*settlement)
                    trace["accounting_note"] = "Usage reconciliation was deferred"
            if (
                trace.get("reserved")
                and dispatched
                and trace.get("usage_status") in ("partial", "missing")
                and (trace.get("input_reserved", 0) + trace.get("output_reserved", 0))
            ):
                trace["usage_source"] = "reservation"
            generation = scope.get("studio.generation")
            captured_headers = trace.pop("_capture_headers", None)
            captured_body = trace.pop("_capture_request_body", None)
            record_request = getattr(self.registry, "record_request", None)
            if generation is not None and dispatched and record_request is not None:
                record_request(
                    generation,
                    status=int(trace.get("status") or trace.get("http_status") or 0),
                    latency_ms=trace["latency_ms"],
                    input_bytes=int(trace.get("request_bytes") or 0),
                    output_bytes=int(trace.get("output_bytes") or 0),
                    input_tokens=trace.get("input_tokens"),
                    output_tokens=trace.get("output_tokens"),
                    method=str(trace.get("method") or ""),
                    path=str(trace.get("path") or ""),
                    observation=trace,
                    request_headers=captured_headers,
                    request_body=captured_body,
                )
            trace.pop("reserved", None)
            self._observed_count -= 1
            if self.accounting:
                self.accounting.finish(trace)
            if self.accounting and len(self.accounting._pending) >= 1000:
                try:
                    await asyncio.to_thread(
                        self.accounting.flush, self.history_retention_days, self.history_max_rows
                    )
                except Exception:
                    # The periodic writer retries; the bounded buffer exposes
                    # any dropped metadata in gateway diagnostics.
                    pass

    async def _handle(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await _json_response(send, 404, {"error": "not found"})
            return
        path = scope.get("path", "/")
        method = scope.get("method", "GET").upper()
        request_headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }

        # CORS mirrors Studio proxy's legacy permissive default: any origin, and
        # preflight is answered before auth because browsers send no key on it.
        origin = request_headers.get("origin", "")
        if method == "OPTIONS":
            await cors_preflight(send, origin)
            return

        if path in ("/health", "/wol-health"):
            await _json_response(send, 200, {"status": "ok"}, origin=origin)
            return
        if path in ("/", "/index.html"):
            await _landing_page(send, origin=origin)
            return
        if path in ("/ui", "/ui/"):
            # Studio proxy's admin UI namespace; the Studio landing page fills it.
            await send(
                {
                    "type": "http.response.start",
                    "status": 302,
                    "headers": [(b"location", b"/"), *cors_headers(origin)],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        browser_key = _query_key(scope) if method in ("GET", "HEAD") else ""
        cookie_key = (
            _ui_cookie_value(request_headers)
            if method in ("GET", "HEAD") and path.startswith("/ui/")
            else ""
        )
        # Resolve all accepted credential transports into the same principal.
        # Explicit header credentials take precedence; an invalid header must
        # not fall through to a more permissive cookie or URL credential.
        has_header = bool(
            request_headers.get("authorization")
            or request_headers.get("x-api-key")
            or request_headers.get("x-studio-service-key")
        )
        identity_headers = request_headers
        if not has_header and (browser_key or cookie_key):
            identity_headers = {
                **request_headers,
                "authorization": f"Bearer {browser_key or cookie_key}",
            }
        identity = self.identity_resolver(identity_headers) if self.identity_resolver else None
        trace = scope.get("studio.trace", {})
        if identity:
            trace.update(key_id=identity["id"], key_name=identity["name"])
        authorized = (
            identity is not None
            if self.identity_resolver
            else bool(self.authorize is None or self.authorize(identity_headers))
        )
        if (
            not self.identity_resolver
            and not authorized
            and not has_header
            and (browser_key or cookie_key)
            and self.verify_token
        ):
            authorized = bool(self.verify_token(browser_key or cookie_key))
        # Browser credentials can never be the private service credential.
        if self.identity_resolver:
            admin = bool(identity and identity.get("internal") and has_header)
        elif self.authorize_admin:
            admin = bool(self.authorize_admin(request_headers))
        else:
            admin = self.authorize is None
        if not authorized:
            trace["error"] = "invalid_or_missing_key"
            await _json_response(
                send,
                401,
                {"error": "Invalid or missing inference key"},
                origin=origin,
                extra_headers=[(b"www-authenticate", b'Bearer realm="studio"')],
            )
            return

        if (
            self.identity_resolver
            and identity
            and not identity.get("internal")
            and not identity.get("anonymous")
            and (
                path
                in (
                    "/v1/models",
                    "/models",
                    "/api/models",
                    "/running",
                    "/api/engines",
                    "/api/tags",
                    "/api/v1/models",
                    "/api/show",
                )
                or path.startswith(_COMPAT_MODEL_PREFIX)
            )
            and "models:read" not in identity.get("scopes", [])
        ):
            await _json_response(
                send, 403, {"error": "Key lacks models:read permission"}, origin=origin
            )
            return
        scope["studio.identity"] = identity
        if await self._admin_route(send, receive, scope, method, path, origin, admin=admin):
            return

        if scope.get("studio.overloaded"):
            trace["error"] = "queue_full"
            await _json_response(
                send,
                429,
                {"error": "Proxy admission capacity is full", "code": "queue_full"},
                origin=origin,
                extra_headers=[(b"retry-after", b"1")],
            )
            return
        try:
            body = await _read_body(receive, self.max_body_bytes)
        except BodyTooLarge as exc:
            trace["error"] = "body_too_large"
            await _json_response(
                send, 413, {"error": str(exc), "limit_bytes": exc.limit}, origin=origin
            )
            return
        except RequestDisconnected:
            # There is no downstream left to answer. Most importantly, do not
            # resolve/start an engine using a truncated request body.
            trace.update(state="cancelled", status=499, error="client_disconnected")
            return
        trace["input_bytes"] = len(body)
        if self.capture_request_payloads:
            # Kept out of the accounting payload: popped before persistence and
            # handed only to the registry's bounded in-memory replay window.
            trace["_capture_headers"] = dict(request_headers)
            trace["_capture_request_body"] = body
        trace["requested_stream"] = _requested_stream(body)
        route_model, upstream_path = _model_route(path)
        upstream_passthrough = bool(route_model) or upstream_path != path
        requested = route_model or _requested_model(scope, body)
        if len(requested) > 4096:
            trace["error"] = "invalid_model_id"
            await _json_response(send, 400, {"error": "Model ID is too long"}, origin=origin)
            return
        trace["requested_model"] = requested
        resolved = (
            await asyncio.to_thread(self.resolve_model, requested)
            if self.resolve_in_executor
            else self.resolve_model(requested)
        )
        if resolved is None and not requested:
            running = {
                str(item.get("model") or "")
                for item in self.registry.snapshot()
                if item.get("state") not in ("failed", "stopped")
            }
            running.discard("")
            if len(running) == 1:
                single_model = next(iter(running))
                resolved = (
                    await asyncio.to_thread(self.resolve_model, single_model)
                    if self.resolve_in_executor
                    else self.resolve_model(single_model)
                )
                if resolved is None:
                    resolved = self._resolve_override_or_active(single_model)
        if resolved is None and requested:
            from thoth_gateway.runtime.dynamic_resolver import LAST_RESOLUTION_ERROR

            res_err = LAST_RESOLUTION_ERROR.get()
            if res_err is None:
                resolved = self._resolve_override_or_active(requested)
        if resolved is None:
            if not requested:
                trace["error"] = "missing_model"
                await _json_response(
                    send,
                    400,
                    {
                        "error": {
                            "message": "Missing required parameter: 'model'",
                            "type": "invalid_request_error",
                            "param": "model",
                            "code": "missing_model",
                        }
                    },
                    origin=origin,
                )
                return
            from thoth_gateway.runtime.dynamic_resolver import LAST_RESOLUTION_ERROR

            res_err = LAST_RESOLUTION_ERROR.get()
            if res_err:
                status_code = int(res_err.get("status_code") or 409)
                err_code = str(res_err.get("code") or "role_resolution_failed")
                err_msg = str(res_err.get("error") or f"Failed to resolve model: {requested}")
                trace["error"] = err_code
                await _json_response(
                    send,
                    status_code,
                    {
                        "error": {
                            "message": err_msg,
                            "type": "role_resolution_error",
                            "code": err_code,
                            "role_id": res_err.get("role_id"),
                            "hardware_id": res_err.get("hardware_id"),
                        }
                    },
                    origin=origin,
                )
                return
            trace["error"] = "unknown_model"
            await _json_response(
                send,
                404,
                {"error": f"unknown model: {requested}"},
                origin=origin,
            )
            return
        trace["model"] = resolved.model_id
        trace["routing_revision"] = resolved.routing_revision
        if (
            self.identity_resolver
            and identity
            and not identity.get("internal")
            and not identity.get("anonymous")
        ):
            if "inference" not in (identity.get("scopes") or ["inference"]) or (
                identity.get("models") and resolved.model_id not in identity["models"]
            ):
                trace["error"] = "model_or_scope_forbidden"
                await _json_response(
                    send,
                    403,
                    {"error": "Key is not permitted for this model or scope"},
                    origin=origin,
                )
                return
        if (
            not self.identity_resolver
            and self.authorize_model is not None
            and not self.authorize_model(identity_headers, resolved.model_id)
        ):
            await _json_response(
                send,
                403,
                {"error": "inference key is not permitted for this model or is rate limited"},
                origin=origin,
            )
            return
        if method == "GET" and browser_key and path.startswith("/ui/"):
            # Only mint the cookie after canonical model/scope authorization.
            await _redirect_with_ui_cookie(send, scope, browser_key, origin)
            return
        if not upstream_passthrough:
            upstream_path = _strip_version_prefix(upstream_path)
            apply_filters = True
            if self.layer_controller is not None:
                try:
                    eff, _ = self.layer_controller.resolve_for_headers(request_headers)
                    apply_filters = eff.request_filters
                except ValueError:
                    apply_filters = True
            body = _prepare_body(body, resolved, requested, apply_filters=apply_filters)
        needs_count = False
        if (
            self.accounting
            and identity
            and not identity.get("internal")
            and not identity.get("anonymous")
        ):
            admission_started = time.monotonic()
            try:
                ui_asset = method in ("GET", "HEAD") and path.startswith("/ui/")
                if ui_asset:
                    safe_ui = upstream_path in (
                        "/",
                        "/index.html",
                        "/props",
                        "/health",
                        "/v1/models",
                        "/models",
                    ) or upstream_path.endswith(
                        (
                            ".js",
                            ".css",
                            ".ico",
                            ".svg",
                            ".png",
                            ".jpg",
                            ".woff",
                            ".woff2",
                            ".map",
                            ".html",
                        )
                    )
                    limited = any(
                        identity.get(name)
                        for name in (
                            "input_tokens_per_minute",
                            "output_tokens_per_minute",
                            "daily_token_budget",
                            "monthly_token_budget",
                            "max_output_tokens",
                        )
                    )
                    if limited and not safe_ui:
                        raise AdmissionError(
                            "This UI GET endpoint cannot be token-accounted",
                            "unsupported_accounting",
                            400,
                        )
                    estimate = output_reservation = 0
                else:
                    token_limited = any(
                        identity.get(name)
                        for name in (
                            "input_tokens_per_minute",
                            "output_tokens_per_minute",
                            "daily_token_budget",
                            "monthly_token_budget",
                        )
                    )
                    needs_count = token_limited and count_route_supported(
                        resolved.engine_id, upstream_path
                    )
                    if (
                        token_limited
                        and identity.get("token_accounting") == "exact"
                        and not needs_count
                    ):
                        raise AdmissionError(
                            "This engine has no exact token-count adapter",
                            "exact_token_count_unavailable",
                            503,
                        )
                    trace["input_reserved_source"] = (
                        "pending_engine_count" if needs_count else "byte_estimate"
                    )
                    body, estimate, output_reservation = self._budget_body(
                        body,
                        identity,
                        upstream_path,
                        engine_count=needs_count,
                        engine=resolved.engine_id,
                    )
                bounded_admission = any(
                    identity.get(name)
                    for name in (
                        "rate_limit_per_minute",
                        "input_tokens_per_minute",
                        "output_tokens_per_minute",
                        "daily_token_budget",
                        "monthly_token_budget",
                        "max_concurrent_requests",
                    )
                )
                if not bounded_admission:
                    # No allowance can be overspent. Record usage with the
                    # batched history transaction instead of syncing a zero
                    # reservation before every unlimited request.
                    reservation = {"input_reserved": 0, "output_reserved": 0}
                    trace.update(
                        reservation,
                        accounting_mode="batched_usage",
                        admission_ms=(time.monotonic() - admission_started) * 1000,
                    )
                else:
                    admission = asyncio.create_task(
                        self.accounting.reserve_async(
                            trace["id"], identity, estimate, output_reservation
                        )
                    )
                    try:
                        reservation = await asyncio.shield(admission)
                    except asyncio.CancelledError:
                        # A worker-thread transaction cannot be cancelled. Wait for
                        # its result so the outer finally can release its charge.
                        try:
                            reservation = await admission
                        except Exception:
                            raise asyncio.CancelledError() from None
                        trace.update(reservation, reserved=True)
                        raise
                    trace.update(
                        reservation,
                        reserved=True,
                        admission_ms=(time.monotonic() - admission_started) * 1000,
                    )
                scope["studio.limit_headers"] = _quota_headers(trace)
            except AdmissionError as exc:
                trace["error"] = exc.code
                await _json_response(
                    send,
                    exc.status,
                    {"error": str(exc), "code": exc.code},
                    origin=origin,
                    extra_headers=[(b"retry-after", str(exc.retry_after).encode())]
                    if exc.status == 429
                    else [],
                )
                return
        global_slot = model_slot = False
        generation = None
        queued = False
        queue_started = time.monotonic()
        loading_started = None
        try:
            # A bounded admission queue includes waiters for model slots even
            # when the global slot is available. No second hidden pool queue.
            if self._waiting >= self.max_queue_size:
                trace["error"] = "queue_full"
                await _json_response(
                    send,
                    429,
                    {"error": "Proxy queue is full", "code": "queue_full"},
                    origin=origin,
                    extra_headers=[(b"retry-after", b"1")],
                )
                return
            self._waiting += 1
            self._ticket += 1
            self._queued[trace.get("id", str(id(scope)))] = self._ticket
            queued = True
            trace.update(state="queued", queue_position=self._waiting, phase_started_at=time.time())

            async def _acquire_slots() -> None:
                nonlocal global_slot, model_slot
                if self._global_slots is not None:
                    await self._global_slots.acquire()
                    global_slot = True
                enter_request = getattr(self.registry, "enter_request", None)
                if enter_request is not None:
                    await enter_request(resolved.model_id)
                    model_slot = True

            if self.queue_timeout is None:
                await _acquire_slots()
            else:
                await asyncio.wait_for(_acquire_slots(), timeout=self.queue_timeout)
            self._waiting -= 1
            self._queued.pop(trace.get("id", str(id(scope))), None)
            queued = False
            trace.update(
                queue_ms=(time.monotonic() - queue_started) * 1000,
                queue_position=None,
                state="loading",
            )
            loading_started = time.monotonic()
            trace["phase_started_at"] = time.time()
            generation = await self.registry.acquire(resolved.model_id)
            scope["studio.generation"] = generation
            trace.update(
                loading_ms=(time.monotonic() - loading_started) * 1000,
                engine=getattr(generation, "engine_id", ""),
                engine_revision=getattr(generation, "revision", ""),
                engine_build=_engine_build_label(getattr(generation, "engine_install_id", "")),
                protocol=_protocol_for_request(upstream_path, resolved.engine_id),
                sequence_scope=_sequence_scope(body, upstream_path),
                request_bytes=len(body),
                pid=getattr(getattr(generation, "process", None), "pid", None),
                state="forwarding",
            )
            if needs_count:
                trace["state"] = "counting"
                count_started = time.monotonic()
                counted = await count_input(
                    self.client,
                    generation.upstream,
                    resolved.engine_id,
                    upstream_path,
                    json.loads(body),
                    revision=str(
                        getattr(generation, "engine_install_id", "")
                        or getattr(generation, "revision", "")
                        or ""
                    ),
                )
                if counted is None:
                    if identity.get("token_accounting") == "exact":
                        raise AdmissionError(
                            "Installed engine does not support exact counts for this request",
                            "exact_token_count_unavailable",
                            503,
                        )
                    # Text fallback is visible. Complex/stateful requests still
                    # fail closed unless the engine counted the actual context.
                    _, exact_input, _ = self._budget_body(
                        body, identity, upstream_path, engine=resolved.engine_id
                    )
                    trace["input_reserved_source"] = "byte_estimate"
                else:
                    exact_input = counted.tokens
                    trace["input_reserved_source"] = "engine"
                    trace["counted_input_tokens"] = exact_input
                    trace["token_count_endpoint"] = counted.source
                adjustment = asyncio.create_task(
                    self.accounting.adjust_async(trace["id"], identity, exact_input)
                )
                try:
                    updated = await asyncio.shield(adjustment)
                except asyncio.CancelledError:
                    try:
                        trace.update(await adjustment)
                    except Exception:
                        pass
                    raise
                trace.update(
                    updated,
                    token_count_ms=(time.monotonic() - count_started) * 1000,
                    state="forwarding",
                )
            scope["studio.limit_headers"] = _quota_headers(trace)
            trace["dispatched"] = True
            status = (
                await self._proxy(scope, send, generation, resolved, upstream_path, body, origin)
            )[0]
            trace["status"] = status
        except AdmissionError as exc:
            trace["error"] = exc.code
            await _json_response(
                send,
                exc.status,
                {"error": str(exc), "code": exc.code},
                origin=origin,
                extra_headers=[(b"retry-after", str(exc.retry_after).encode())]
                if exc.status == 429
                else [],
            )
        except asyncio.TimeoutError:
            trace["error"] = "queue_timeout"
            await _json_response(
                send,
                429,
                {"error": "proxy request queue timed out", "code": "queue_timeout"},
                origin=origin,
                extra_headers=[(b"retry-after", b"1")],
            )
        except (RegistryError, ValueError, OSError) as exc:
            status, payload, error_code = RegistryError.response(exc)
            trace["error"] = error_code
            await _json_response(send, status, payload, origin=origin)
        finally:
            if generation is None and loading_started is not None:
                trace["loading_ms"] = (time.monotonic() - loading_started) * 1000
            if queued:
                self._waiting -= 1
                self._queued.pop(trace.get("id", str(id(scope))), None)
                trace["queue_ms"] = (time.monotonic() - queue_started) * 1000
            for position, request_id in enumerate(self._queued, 1):
                if self.accounting and request_id in self.accounting.live:
                    self.accounting.live[request_id]["queue_position"] = position
            if generation is not None:
                self.registry.release(generation)
            if model_slot:
                self.registry.leave_request(resolved.model_id)
            if global_slot and self._global_slots is not None:
                self._global_slots.release()

    def _budget_body(
        self,
        body: bytes,
        key: dict,
        path: str,
        *,
        engine_count: bool = False,
        engine: str | None = None,
    ) -> tuple[bytes, int, int]:
        return budget_request_body(
            body,
            key,
            path,
            default_output_tokens=self.default_output_tokens,
            engine_count=engine_count,
            engine=engine,
        )

    async def _admin_route(
        self,
        send: Callable,
        receive: Callable,
        scope: dict[str, Any],
        method: str,
        path: str,
        origin: str,
        *,
        admin: bool = False,
    ) -> bool:
        return await handle_admin_route(
            self, send, receive, scope, method, path, origin, admin=admin
        )

    async def _handle_model_load(
        self,
        send: Callable,
        receive: Callable,
        model: str,
        origin: str,
    ) -> bool:
        return await handle_model_load(self, send, receive, model, origin)

    async def _compat_route(
        self,
        send: Callable,
        receive: Callable,
        scope: dict[str, Any],
        method: str,
        path: str,
        origin: str,
    ) -> bool:
        return await handle_compat_route(self, send, receive, scope, method, path, origin)

    def _select_live_compat_target(
        self, scope: dict[str, Any]
    ) -> tuple[Optional[str], Optional[dict], set[str], str]:
        return select_live_compat_target(self, scope)

    async def _query_engine_json(
        self,
        method: str,
        path: str,
        model_id: str,
        *,
        require_dict: bool = False,
        timeout: float = 5.0,
    ) -> tuple[Optional[Any], Optional[str]]:
        return await query_engine_json(
            self, method, path, model_id, require_dict=require_dict, timeout=timeout
        )

    async def _handle_strict_slots(
        self,
        send: Callable,
        scope: dict[str, Any],
        method: str,
        origin: str,
    ) -> bool:
        return await handle_strict_slots(self, send, scope, method, origin)

    async def _handle_runtime_config(
        self,
        send: Callable,
        scope: dict[str, Any],
        raw_model_id: str,
        origin: str,
    ) -> bool:
        return await handle_runtime_config(self, send, scope, raw_model_id, origin)

    def _resolve_override_or_active(self, model_id: str) -> Optional[ResolvedModel]:
        return resolve_override_or_active(self, model_id)

    async def _compat_model(self, scope: dict[str, Any]) -> tuple[Optional[dict], list[dict]]:
        return await compat_model(self, scope)

    async def _compat_engine_json(
        self, method: str, path: str, row: Optional[dict]
    ) -> Optional[dict]:
        return await compat_engine_json(self, method, path, row)

    def _permitted_catalog(self, identity: Optional[dict] = None) -> list[dict]:
        return permitted_catalog(self, identity)

    def _catalog_payload(self, identity: Optional[dict] = None) -> Optional[dict]:
        return catalog_payload(self, identity)

    async def _proxy(
        self,
        scope: dict[str, Any],
        send: Callable,
        generation: Any,
        resolved: ResolvedModel,
        upstream_path: str,
        body: bytes,
        origin: str,
    ) -> tuple[int, int, int, int]:
        return await proxy_upstream(
            self, scope, send, generation, resolved, upstream_path, body, origin
        )
