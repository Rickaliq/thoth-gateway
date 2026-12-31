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
import time
from collections.abc import Callable
from http.cookiejar import CookieJar
from typing import Any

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
    DEFAULT_MAX_BODY_BYTES,
    STRIPPED_ROUTE_PREFIXES,
    Authorizer,
    BodyTooLarge,
    CatalogProvider,
    ModelAuthorizer,
    ModelResolver,
    NoUpstreamCookieStorage,
    RequestDisconnected,
    ResolvedModel,
    _json_response,
    _landing_page,
    _model_route,
    _prepare_body,
    _query_key,
    _quota_headers,
    _read_body,
    _redirect_with_ui_cookie,
    _requested_model,
    _requested_stream,
    _strip_version_prefix,
    _ui_cookie_value,
)
from thoth_gateway.dataplane.proxy_stream import proxy_upstream
from thoth_gateway.dataplane.registry import ProcessRegistry, RegistryError
from thoth_gateway.dataplane.runtime_defaults import RUNTIME_DEFAULTS
from thoth_gateway.dataplane.trace_helpers import (
    _engine_build_label,
    _protocol_for_request,
    _sequence_scope,
    admit_and_reserve_accounting,
    budget_request_body,
    finalize_request_trace,
    is_control_path,
    new_request_trace,
    reconcile_engine_token_count,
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
        authorize: Authorizer | None = None,
        catalog: CatalogProvider | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        authorize_admin: Authorizer | None = None,
        verify_token: Callable[[str], bool] | None = None,
        global_concurrency: int | None = None,
        queue_timeout: float = 30.0,
        request_timeout: float | None = None,
        authorize_model: ModelAuthorizer | None = None,
        accounting: Accounting | None = None,
        identity_resolver: Callable | None = None,
        resolve_in_executor: bool = False,
        max_queue_size: int = 100,
        stream_idle_timeout: float | None = float(RUNTIME_DEFAULTS["stream_idle_timeout_seconds"]),
        max_turn_wall_seconds: float | None = float(RUNTIME_DEFAULTS["max_turn_wall_seconds"]),
        loop_flag_enabled: bool = bool(RUNTIME_DEFAULTS["loop_flag_enabled"]),
        pool_timeout: float = 10,
        max_connections: int = 200,
        max_keepalive_connections: int = 40,
        history_retention_days: int = 7,
        history_max_rows: int = 100000,
        default_output_tokens: int = 4096,
        capture_request_payloads: bool = False,
        layer_controller: Any | None = None,
    ) -> None:
        self.accounting = accounting
        self.identity_resolver = identity_resolver
        self.resolve_in_executor = resolve_in_executor
        self.request_timeout = request_timeout
        self.stream_idle_timeout = (
            float(stream_idle_timeout) if stream_idle_timeout and float(stream_idle_timeout) > 0 else None
        )
        self.max_turn_wall_seconds = (
            float(max_turn_wall_seconds) if max_turn_wall_seconds and float(max_turn_wall_seconds) > 0 else None
        )
        self.loop_flag_enabled = bool(loop_flag_enabled)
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
                # Per-chunk stall watchdog is enforced in proxy_upstream after the
                # first byte arrives so prefill latency is bounded by
                # max_turn_wall_seconds rather than stream_idle_timeout.
                read=None,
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
        control = is_control_path(
            scope,
            path,
            compat_discovery_paths=_COMPAT_DISCOVERY_PATHS,
            compat_model_prefix=_COMPAT_MODEL_PREFIX,
        )
        observed = scope.get("type") == "http" and scope.get("method") != "OPTIONS" and not control
        if not observed:
            return await self._handle(scope, receive, send)
        if self.accounting and (self._flush_task is None or self._flush_task.done()):
            self._flush_task = asyncio.create_task(self._flush_history())
        started = time.monotonic()
        trace = new_request_trace(scope, path)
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
                raw_headers = [
                    *message.get("headers", []),
                    (b"x-request-id", trace["id"].encode()),
                    *scope.get("studio.limit_headers", []),
                ]
                from thoth_gateway.runtime.dynamic_resolver import LAST_RESOLVED_PROVENANCE

                prov = LAST_RESOLVED_PROVENANCE.get()
                if prov:
                    existing_keys = {k.lower() for k, _ in raw_headers}
                    for hdr_key, prov_key in (
                        (b"x-thoth-resolved-model", "resolved_model"),
                        (b"x-thoth-role", "role_id"),
                        (b"x-thoth-config-hash", "config_sha256"),
                        (b"x-thoth-resolution-source", "resolution_source"),
                    ):
                        val = prov.get(prov_key)
                        if val and hdr_key not in existing_keys:
                            raw_headers.append((hdr_key, str(val).encode("latin-1", errors="replace")))
                message = {
                    **message,
                    "headers": raw_headers,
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
            dispatched = finalize_request_trace(trace, started)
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
        if (
            path.startswith("/api/")
            and path
            not in (
                "/api/chat",
                "/api/generate",
                "/api/tags",
                "/api/show",
                "/api/embed",
                "/api/embeddings",
                "/api/ps",
                "/api/version",
                "/api/pull",
                "/api/push",
                "/api/create",
                "/api/copy",
                "/api/delete",
            )
            and not path.startswith("/api/blobs/")
        ):
            trace["error"] = "not_found"
            await _json_response(
                send,
                404,
                {"error": "not_found", "path": path},
                origin=origin,
            )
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
            has_filters = bool(resolved.filters)
            if self.layer_controller is not None:
                try:
                    eff, preset_label = self.layer_controller.resolve_for_headers(request_headers)
                    apply_filters = eff.request_filters
                    from thoth_gateway.layers import LAST_LAYER_PROVENANCE

                    hv, hsha = self.layer_controller.harness_identity(eff)
                    LAST_LAYER_PROVENANCE.set(
                        self.layer_controller.provenance_headers(
                            eff,
                            preset_label,
                            harness_version=hv,
                            harness_sha256=hsha,
                            has_request_filters=has_filters,
                        )
                    )
                except ValueError as exc:
                    trace["error"] = "invalid_layer_header"
                    await _json_response(
                        send,
                        400,
                        {"error": str(exc), "code": "invalid_layer_header"},
                        origin=origin,
                    )
                    return
            body = _prepare_body(body, resolved, requested, apply_filters=apply_filters)
        needs_count = False
        if (
            self.accounting
            and identity
            and not identity.get("internal")
            and not identity.get("anonymous")
        ):
            rejected, body, needs_count = await admit_and_reserve_accounting(
                self,
                scope,
                trace,
                body,
                identity,
                resolved,
                upstream_path,
                method,
                path,
                send,
                origin,
            )
            if rejected:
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
                await reconcile_engine_token_count(
                    self, trace, body, identity, resolved, upstream_path, generation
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
                if scope.get("studio.needs_slot_verify"):
                    from thoth_gateway.dataplane.proxy_stream import verify_slot_released

                    try:
                        slot_released = await asyncio.shield(
                            verify_slot_released(self.client, generation, timeout=2.0)
                        )
                        trace["slot_released"] = slot_released
                    except Exception:
                        trace["slot_released"] = False
                    scope["studio.needs_slot_verify"] = False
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
    ) -> tuple[str | None, dict | None, set[str], str]:
        return select_live_compat_target(self, scope)

    async def _query_engine_json(
        self,
        method: str,
        path: str,
        model_id: str,
        *,
        require_dict: bool = False,
        timeout: float = 5.0,
    ) -> tuple[Any | None, str | None]:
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

    def _resolve_override_or_active(self, model_id: str) -> ResolvedModel | None:
        return resolve_override_or_active(self, model_id)

    async def _compat_model(self, scope: dict[str, Any]) -> tuple[dict | None, list[dict]]:
        return await compat_model(self, scope)

    async def _compat_engine_json(
        self, method: str, path: str, row: dict | None
    ) -> dict | None:
        return await compat_engine_json(self, method, path, row)

    def _permitted_catalog(self, identity: dict | None = None) -> list[dict]:
        return permitted_catalog(self, identity)

    def _catalog_payload(self, identity: dict | None = None) -> dict | None:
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
