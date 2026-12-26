"""Streaming ASGI dataplane for the native Studio proxy.

Request routing, CORS, and auth behavior is adapted from llama-swap
(internal/server, MIT); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import json
import asyncio
import time
import uuid
from dataclasses import dataclass
from http.cookies import SimpleCookie
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, quote, unquote

import httpx

from thoth_gateway.dataplane.accounting import Accounting, AdmissionError
from thoth_gateway.dataplane.compat import (
    find_model,
    llama_props,
    lmstudio_models,
    ollama_show,
    ollama_tags,
    openai_model,
    openai_model_list,
    version_payload,
)
from thoth_gateway.dataplane.usage import UsageObserver, UsageContentDecoder
from thoth_gateway.dataplane.observation import (
    PROTOCOL_NATIVE_AUDIO,
    PROTOCOL_NATIVE_SGLANG,
    PROTOCOL_UNKNOWN,
    SCHEMA_VERSION,
    finalize_observation,
    protocol_for_path,
)
from thoth_gateway.runtime.capabilities import VLLM_FAMILY, SGLANG_FAMILY, capabilities_for
from thoth_gateway.dataplane.transport import UpstreamTransport
from thoth_gateway.dataplane.tokenization import count_input, count_route_supported
from thoth_gateway.dataplane.filters import apply_request_filters
from thoth_gateway.dataplane.cors import cors_headers, cors_preflight
from thoth_gateway.dataplane.registry import ProcessRegistry, RegistryError

ModelResolver = Callable[[str], Optional["ResolvedModel"]]
CatalogProvider = Callable[[], list[dict]]
Authorizer = Callable[[dict[str, str]], bool]
ModelAuthorizer = Callable[[dict[str, str], str], bool]

# Versionless and aliased route prefixes rewritten before upstream dispatch
# (Studio proxy's stripVersionPrefix/stripAudioAPIPrefix, issue #728).
STRIPPED_ROUTE_PREFIXES = ("/v/", "/audioapi/")

# Server-wide discovery routes common clients probe before they choose an
# engine protocol. They are answered by Studio (or a running engine that owns
# the route) instead of being resolved as an inference model.
_COMPAT_DISCOVERY_PATHS = frozenset(
    {"/version", "/props", "/v1/props", "/api/tags", "/api/v1/models"}
)
_COMPAT_MODEL_PREFIX = "/v1/models/"

# Cookie holding the inference key for browser navigation of engine UIs,
# which cannot attach Authorization headers to page navigation or asset GETs.
# HttpOnly (page scripts cannot read it), SameSite=Lax (no cross-site POST),
# and it only ever grants GET/HEAD passthrough — never admin or inference.
_UI_COOKIE = "studio_ui_grant"

DEFAULT_MAX_BODY_BYTES = 256 * 1024 * 1024


class NoUpstreamCookieStorage(DefaultCookiePolicy):
    """A reverse proxy forwards caller cookies; it is not a shared browser."""

    def set_ok(self, cookie, request):
        return False


class BodyTooLarge(Exception):
    def __init__(self, limit: int) -> None:
        super().__init__(f"request body exceeds {limit} bytes")
        self.limit = limit


class RequestDisconnected(Exception):
    """The downstream vanished before its request body was complete."""


@dataclass
class ResolvedModel:
    model_id: str
    use_model_name: Optional[str] = None
    filters: Optional[dict] = None
    routing_revision: Optional[str] = None
    engine_id: Optional[str] = None
    request_name: Optional[str] = None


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
        limited_tokens = any(
            key.get(name)
            for name in (
                "input_tokens_per_minute",
                "output_tokens_per_minute",
                "daily_token_budget",
                "monthly_token_budget",
            )
        )
        cap = key.get("max_output_tokens")
        if not limited_tokens and not cap:
            return body, 0, 0
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            raise AdmissionError(
                "Token-limited keys require a JSON inference request", "unsupported_accounting", 400
            ) from None
        if not isinstance(payload, dict) or not any(
            path.endswith(suffix)
            for suffix in ("/chat/completions", "/completions", "/embeddings", "/responses")
        ):
            raise AdmissionError(
                "Token budgets support text completions, responses and embeddings",
                "unsupported_accounting",
                400,
            )
        # A byte reservation deliberately overestimates ordinary text tokenizers.
        # Binary/multimodal tokenization is engine-specific and cannot be safely
        # admitted under text-token budgets without an engine tokenizer adapter.
        raw_input = json.dumps(
            {
                k: v
                for k, v in payload.items()
                if k in ("messages", "prompt", "input", "instructions", "tools")
            },
            ensure_ascii=False,
        ).encode()
        if not engine_count and any(
            marker in raw_input
            for marker in (
                b'"image_url"',
                b'"input_audio"',
                b'"input_image"',
                b'"video_url"',
                b'"file_id"',
            )
        ):
            raise AdmissionError(
                "Multimodal token budgets require engine tokenization support",
                "unsupported_accounting",
                400,
            )
        if (
            limited_tokens
            and not engine_count
            and any(payload.get(name) for name in ("previous_response_id", "conversation"))
        ):
            raise AdmissionError(
                "Stateful conversation context cannot be reserved without engine tokenization",
                "unsupported_accounting",
                400,
            )
        output = 0
        if not path.endswith("/embeddings"):
            fields = [
                name
                for name in ("max_tokens", "max_completion_tokens", "max_output_tokens")
                if name in payload
            ]
            for name in fields:
                if (
                    isinstance(payload[name], bool)
                    or not isinstance(payload[name], int)
                    or payload[name] < 1
                ):
                    raise AdmissionError(
                        "Output token limit must be a positive integer", "invalid_output_limit", 400
                    )
            requested = max(
                (payload[name] for name in fields), default=cap or self.default_output_tokens
            )
            if cap and requested > cap:
                raise AdmissionError(
                    "Requested output exceeds this key's output limit", "max_output_tokens", 400
                )
            output = requested
            if not fields:
                payload["max_output_tokens" if path.endswith("/responses") else "max_tokens"] = (
                    requested
                )
            # Usage is optional in OpenAI streams; request it for budgeted
            # traffic. Chat is supported broadly; completion streams only for
            # adapters whose completion schema declares stream_options.
            family = capabilities_for(engine).family if engine else ""
            wants_usage = bool(payload.get("stream")) and (
                path.endswith("/chat/completions") or family in (VLLM_FAMILY, SGLANG_FAMILY)
            )
            if wants_usage:
                if payload.get("stream_options") is not None and not isinstance(
                    payload["stream_options"], dict
                ):
                    raise AdmissionError(
                        "stream_options must be an object", "invalid_stream_options", 400
                    )
                payload["stream_options"] = {
                    **(payload.get("stream_options") or {}),
                    "include_usage": True,
                }
            n = payload.get("n", 1)
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise AdmissionError("n must be a positive integer", "invalid_n", 400)
            best_of = payload.get("best_of", 1)
            if isinstance(best_of, bool) or not isinstance(best_of, int) or best_of < 1:
                raise AdmissionError("best_of must be a positive integer", "invalid_best_of", 400)
            prompts = payload.get("prompt")
            batch_size = (
                len(prompts)
                if path.endswith("/completions")
                and not path.endswith("/chat/completions")
                and isinstance(prompts, list)
                and prompts
                and (
                    all(isinstance(item, str) for item in prompts)
                    or all(isinstance(item, list) for item in prompts)
                )
                else 1
            )
            output *= n * batch_size * best_of
            if output > 10**12:
                raise AdmissionError("Output allowance is too large", "invalid_output_limit", 400)
            if cap and output > cap:
                raise AdmissionError(
                    "Combined output across choices exceeds the key output limit",
                    "max_output_tokens",
                    400,
                )
        return (
            json.dumps(payload).encode(),
            len(raw_input) if limited_tokens and not engine_count else 0,
            output if limited_tokens else 0,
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
        """Handle proxy-owned endpoints. True when the request was answered.

        ``admin`` marks the internal service credential. Inference keys may
        read the model/engines/running catalog but never unload models, tail
        raw engine logs, or watch the activity stream: those expose every
        model's traffic and lifecycle to any key holder.
        """
        sensitive = (
            path == "/api/models/unload"
            or path == "/unload"
            or path.startswith("/api/models/unload/")
            or (path.startswith("/api/models/") and (path.endswith("/unload") or path.endswith("/stop")))
            or path == "/api/events"
            or path == "/api/events/logs"
            or (path.startswith("/api/models/") and path.endswith("/logs"))
            or (path == "/api/profiles/active" and method == "PUT")
        )
        if sensitive and not admin:
            await _json_response(
                send,
                403,
                {"error": "proxy administration requires the Studio service credential"},
                origin=origin,
            )
            return True
        if await self._compat_route(send, receive, scope, method, path, origin):
            return True
        if path in ("/v1/models", "/models") and method == "GET":
            payload = self._catalog_payload(scope.get("studio.identity") or {})
            if payload is None:
                return False
            await _json_response(send, 200, payload, origin=origin)
            return True

        def visible_running():
            identity = scope.get("studio.identity") or {}
            allowed = identity.get("models") or []
            return [
                row
                for row in self.registry.snapshot()
                if row.get("state") not in ("failed", "stopped")
                and (not allowed or row.get("model") in allowed)
            ]

        if path == "/api/models":
            await _json_response(send, 200, visible_running(), origin=origin)
            return True
        if path == "/api/models/configured-summary" and method == "GET":
            identity = scope.get("studio.identity") or {}
            allowed = set(identity.get("models") or [])
            running_by_model = {
                str(row.get("model") or ""): row
                for row in self.registry.snapshot()
                if row.get("model")
            }
            models_summary: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for row in self._permitted_catalog(identity):
                mid = str(row.get("id") or "")
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                live = running_by_model.get(mid)
                state = str(live.get("state") or "") if live else "stopped"
                active = bool(live and state not in ("failed", "stopped"))
                ready = bool(live and live.get("ready"))
                aliases = list(row.get("routing_aliases") or row.get("aliases") or [])
                models_summary.append(
                    {
                        "id": mid,
                        "object": row.get("object", "model"),
                        "owned_by": row.get("owned_by", "thoth-gateway"),
                        "routing_aliases": aliases,
                        "active": active,
                        "ready": ready,
                        "state": state,
                        "pid": live.get("pid") if live else None,
                        "port": live.get("port") if live else None,
                        "failure_reason": live.get("failure_reason") if live else None,
                        "exit_code": live.get("exit_code") if live else None,
                    }
                )
            for mid, live in running_by_model.items():
                if mid in seen_ids:
                    continue
                if allowed and mid not in allowed:
                    continue
                state = str(live.get("state") or "")
                active = state not in ("failed", "stopped")
                models_summary.append(
                    {
                        "id": mid,
                        "object": "model",
                        "owned_by": "thoth-gateway",
                        "routing_aliases": [],
                        "active": active,
                        "ready": bool(live.get("ready")),
                        "state": state,
                        "pid": live.get("pid"),
                        "port": live.get("port"),
                        "failure_reason": live.get("failure_reason"),
                        "exit_code": live.get("exit_code"),
                    }
                )
            await _json_response(
                send,
                200,
                {"ok": True, "runtime_state_known": True, "models": models_summary},
                origin=origin,
            )
            return True
        if path == "/running":
            # Studio proxy shape: internal callers and runtime observation parse
            # the "running" list and its per-model state ("running"/"loading").
            await _json_response(send, 200, {"running": visible_running()}, origin=origin)
            return True
        if path == "/api/profiles":
            # Profiles are a llama-swap feature Studio does not implement. The
            # routing UI polls this passthrough; an empty set keeps it inert.
            await _json_response(send, 200, {"active": None, "profiles": []}, origin=origin)
            return True
        if path == "/api/profiles/active" and method == "PUT":
            # Clearing the active profile (name=null) is a no-op; selecting one
            # is refused because the Studio proxy has no profile feature.
            try:
                payload = _json_body(await _read_body(receive, 1_048_576))
            except BodyTooLarge as exc:
                await _json_response(send, 413, {"error": str(exc)}, origin=origin)
                return True
            if str(payload.get("name") or ""):
                await _json_response(
                    send,
                    400,
                    {"error": "profiles are not supported by the Studio proxy"},
                    origin=origin,
                )
            else:
                await _json_response(send, 200, {"active": None}, origin=origin)
            return True
        if path == "/api/engines":
            running = visible_running()
            await _json_response(
                send,
                200,
                {
                    "engines": running,
                    "summary": {
                        "running": len(running),
                        "loading": sum(not item.get("ready", False) for item in running),
                    },
                },
                origin=origin,
            )
            return True
        if path == "/api/version":
            from thoth_gateway import __version__ as APP_VERSION

            await _json_response(
                send, 200, {"version": APP_VERSION, "proxy": "studio"}, origin=origin
            )
            return True
        if path == "/api/events":
            after = 0
            for key, value in scope.get("headers", []):
                if key.lower() == b"last-event-id":
                    try:
                        after = int(value)
                    except ValueError:
                        after = 0
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream"),
                        (b"cache-control", b"no-cache, no-store"),
                        (b"x-accel-buffering", b"no"),
                        *cors_headers(origin),
                    ],
                }
            )
            async for item in self.registry.activities.subscribe(after):
                data = json.dumps(item.value, separators=(",", ":")).encode()
                chunk = b"id: " + str(item.sequence).encode() + b"\ndata: " + data + b"\n\n"
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            # Iterator end = disconnect or overflow close (bounded subscriber
            # queue). Close the chunked body; SSE clients resume via
            # Last-Event-ID replay from the ring.
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return True
        if path == "/api/events/logs":
            # Studio proxy's per-monitor log stream. One consolidated stream per
            # running model keeps the UI's subscription model intact.
            await _json_response(
                send, 200, {"generations": self.registry.snapshot()}, origin=origin
            )
            return True
        if path.startswith("/api/models/") and path.endswith("/logs"):
            model_id = path[len("/api/models/") : -len("/logs")].strip("/")
            generation = self.registry.active(model_id)
            await _json_response(
                send,
                200,
                {"model": model_id, "lines": generation.logs.values() if generation else []},
                origin=origin,
            )
            return True
        if path.startswith("/api/models/") and path.endswith("/runtime-config") and method in ("GET", "HEAD"):
            raw_model_id = unquote(path[len("/api/models/") : -len("/runtime-config")]).strip("/")
            if not raw_model_id:
                await _json_response(send, 400, {"ok": False, "error": "model_id is required"}, origin=origin)
                return True
            return await self._handle_runtime_config(send, scope, raw_model_id, origin)
        if path == "/api/runtime/hud" and method == "GET":
            active_models = []
            for row in visible_running():
                mid = str(row.get("model") or "")
                gpu_target = (
                    self.registry.get_active_gpu_target(mid)
                    if hasattr(self.registry, "get_active_gpu_target")
                    else None
                )
                active_models.append(
                    {
                        "model_id": mid,
                        "id": mid,
                        "state": row.get("state"),
                        "ready": bool(row.get("ready")),
                        "pid": row.get("pid"),
                        "port": row.get("port"),
                        "device": gpu_target or "auto",
                        "gpu_devices": [gpu_target] if gpu_target else [],
                        "engine": row.get("engine") or "llama_cpp",
                    }
                )
            cooldowns = (
                self.registry.cooldown_status()
                if hasattr(self.registry, "cooldown_status")
                else []
            )
            vram_obj = getattr(self.registry, "vram", None)
            vram_payload: dict[str, Any] = {"devices": []}
            if vram_obj is not None and hasattr(vram_obj, "snapshot"):
                snap = vram_obj.snapshot()
                probe = snap.get("probe") or {}
                vram_payload = {
                    "mode": snap.get("mode"),
                    "workstation_envelope": snap.get("workstation_envelope"),
                    "amd_margin_mib": snap.get("amd_margin_mib"),
                    "nvidia_margin_mib": snap.get("nvidia_margin_mib"),
                    "devices": list(probe.get("devices") or []),
                }
            await _json_response(
                send,
                200,
                {
                    "ok": True,
                    "thoth_online": True,
                    "active_models": active_models,
                    "vram": vram_payload,
                    "gpu_cooldowns": cooldowns,
                },
                origin=origin,
            )
            return True
        if path.startswith("/api/models/load/"):
            if method != "POST":
                return False
            model = unquote(path[len("/api/models/load/") :]).strip("/")
            return await self._handle_model_load(send, receive, model, origin)
        if path.startswith("/api/models/") and (path.endswith("/load") or path.endswith("/start")):
            if method != "POST":
                return False
            suffix = "/load" if path.endswith("/load") else "/start"
            model = unquote(path[len("/api/models/") : -len(suffix)]).strip("/")
            if not model:
                return False
            return await self._handle_model_load(send, receive, model, origin)
        if path == "/api/models/unload" or path == "/unload":
            stopped = 0
            for item in list(self.registry.snapshot()):
                stopped += int(await self.registry.stop(str(item.get("model") or "")))
            await _json_response(send, 200, {"stopped": stopped}, origin=origin)
            return True
        if path.startswith("/api/models/unload/"):
            model = unquote(path[len("/api/models/unload/") :])
            resolved = self.resolve_model(model)
            target = resolved.model_id if resolved else model
            if not await self.registry.stop(target):
                await _json_response(send, 404, {"error": "model is not running"}, origin=origin)
            else:
                await _json_response(send, 200, {"model": target, "stopped": True}, origin=origin)
            return True
        if path.startswith("/api/models/") and (path.endswith("/unload") or path.endswith("/stop")):
            if method != "POST":
                return False
            suffix = "/unload" if path.endswith("/unload") else "/stop"
            model = unquote(path[len("/api/models/") : -len(suffix)]).strip("/")
            if not model:
                return False
            resolved = self.resolve_model(model)
            target = resolved.model_id if resolved else model
            stopped = bool(await self.registry.stop(target))
            if not stopped and resolved is None:
                await _json_response(
                    send,
                    404,
                    {"ok": False, "error": f"model '{model}' not found"},
                    origin=origin,
                )
            else:
                await _json_response(
                    send,
                    200,
                    {"ok": True, "model": target, "stopped": stopped},
                    origin=origin,
                )
            return True
        return False

    async def _handle_model_load(
        self,
        send: Callable,
        receive: Callable,
        model: str,
        origin: str,
    ) -> bool:
        resolved = self.resolve_model(model)
        if resolved is None:
            await _json_response(
                send, 404, {"ok": False, "error": f"model '{model}' not found"}, origin=origin
            )
            return True
        try:
            payload = _json_body(await _read_body(receive, 65_536))
        except BodyTooLarge as exc:
            await _json_response(send, 413, {"error": str(exc)}, origin=origin)
            return True
        keep_alive = payload.get("keep_alive")
        target_gpu_raw = payload.get("target_gpu") or payload.get("gpu") or payload.get("device")
        target_gpu = None
        if target_gpu_raw is not None and hasattr(self.registry, "set_gpu_override"):
            from thoth_gateway.dataplane.registry import _normalize_target_gpu

            norm_gpu = _normalize_target_gpu(str(target_gpu_raw))
            if norm_gpu is None:
                await _json_response(
                    send,
                    400,
                    {"ok": False, "error": f"unsupported target_gpu '{target_gpu_raw}'"},
                    origin=origin,
                )
                return True
            target_gpu = None if norm_gpu == "auto" else norm_gpu
            self.registry.set_gpu_override(resolved.model_id, target_gpu)
            current_gpu = (
                self.registry.get_active_gpu_target(resolved.model_id)
                if hasattr(self.registry, "get_active_gpu_target")
                else None
            )
            if (
                target_gpu is not None
                and self.registry.active(resolved.model_id) is not None
                and current_gpu != target_gpu
            ):
                await self.registry.stop(resolved.model_id)
        ttl_override: int | None = None
        if keep_alive is not None:
            if str(keep_alive).strip().lower() in ("-1", "never", "forever", "inf"):
                ttl_override = 0
            else:
                try:
                    ttl_override = max(0, int(keep_alive))
                except (TypeError, ValueError):
                    ttl_override = None
        if payload.get("stop_others"):
            for item in list(self.registry.snapshot()):
                other = str(item.get("model") or "")
                if other and other != resolved.model_id:
                    await self.registry.stop(other)
        try:
            generation = await self.registry.acquire(resolved.model_id)
        except Exception as exc:
            from thoth_gateway.dataplane.registry import RegistryError

            status, body, _code = RegistryError.response(exc)
            if status == 502 and "exceeds" in str(exc) and "VRAM limit" in str(exc):
                status = 422
            if "ok" not in body:
                body = {"ok": False, **body}
            if status == 502 and body.get("error") == str(exc):
                body["error"] = f"failed to load model '{resolved.model_id}': {exc}"
            await _json_response(send, status, body, origin=origin)
            return True
        try:
            if ttl_override is not None:
                generation.ttl_seconds = ttl_override
                if ttl_override > 0 and hasattr(self.registry, "_ensure_reaper"):
                    self.registry._ensure_reaper()
            pid = getattr(getattr(generation, "process", None), "pid", None)
            ttl = getattr(generation, "ttl_seconds", None)
        finally:
            self.registry.release(generation)
        active_gpu = (
            self.registry.get_active_gpu_target(resolved.model_id)
            if hasattr(self.registry, "get_active_gpu_target")
            else target_gpu
        )
        await _json_response(
            send,
            200,
            {
                "ok": True,
                "model": resolved.model_id,
                "loaded": True,
                "target_gpu": active_gpu or "auto",
                "ttl_seconds": ttl,
                "pid": pid,
            },
            origin=origin,
        )
        return True

    async def _compat_route(
        self,
        send: Callable,
        receive: Callable,
        scope: dict[str, Any],
        method: str,
        path: str,
        origin: str,
    ) -> bool:
        """Answer server-wide discovery routes common clients probe.

        These routes do not identify a model in their path. Studio renders them
        from the catalog so a discovery probe never cold-starts an engine. The
        two routes an engine may own (``/props`` and ``/version``) are first
        forwarded to an already-running model; when that engine answers 404/405
        or returns a non-JSON body the proxy synthesizes the compatibility
        shape instead.
        """
        if path == "/api/show":
            if method != "POST":
                return False
            try:
                payload = _json_body(await _read_body(receive, 1_048_576))
            except BodyTooLarge as exc:
                await _json_response(send, 413, {"error": str(exc)}, origin=origin)
                return True
            rows = self._permitted_catalog(scope.get("studio.identity") or {})
            name = str(payload.get("name") or payload.get("model") or "").strip()
            row = find_model(rows, name)
            if row is None:
                await _json_response(
                    send, 404, {"error": f"model '{name}' not found"}, origin=origin
                )
            else:
                await _json_response(send, 200, ollama_show(row), origin=origin)
            return True

        if path.startswith(_COMPAT_MODEL_PREFIX):
            if method not in ("GET", "HEAD"):
                return False
            requested = unquote(path[len(_COMPAT_MODEL_PREFIX) :]).strip("/")
            rows = self._permitted_catalog(scope.get("studio.identity") or {})
            row = find_model(rows, requested)
            if row is None:
                await _json_response(
                    send,
                    404,
                    {
                        "error": {
                            "message": f"model '{requested}' not found",
                            "type": "invalid_request_error",
                            "param": None,
                            "code": "model_not_found",
                        }
                    },
                    origin=origin,
                )
            else:
                await _json_response(
                    send, 200, openai_model(row, response_id=requested), origin=origin
                )
            return True

        if path == "/slots" and method in ("GET", "HEAD") and _is_strict_props(scope):
            return await self._handle_strict_slots(send, scope, method, origin)

        if path not in _COMPAT_DISCOVERY_PATHS or method not in ("GET", "HEAD"):
            return False

        identity = scope.get("studio.identity") or {}
        rows = self._permitted_catalog(identity)
        if path == "/api/tags":
            await _json_response(send, 200, ollama_tags(rows), origin=origin)
            return True
        if path == "/api/v1/models":
            running = {
                str(item.get("model") or "")
                for item in self.registry.snapshot()
                if item.get("state") == "ready"
            }
            await _json_response(send, 200, lmstudio_models(rows, running), origin=origin)
            return True

        if path == "/version":
            row, _rows = await self._compat_model(scope)
            payload = await self._compat_engine_json(method, path, row)
            await _json_response(send, 200, payload or version_payload(), origin=origin)
            return True
        if path in ("/props", "/v1/props"):
            strict = _is_strict_props(scope)
            if strict:
                target_id, _row, running_ids, reason = self._select_live_compat_target(scope)
                if reason == "ambiguous":
                    await _json_response(
                        send,
                        409,
                        {
                            "error": "Multiple models are running; specify ?model=<id> for strict /props.",
                            "code": "ambiguous_model",
                            "running": sorted(running_ids),
                            "source": "unavailable",
                        },
                        origin=origin,
                        extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                    )
                    return True
                if not target_id or reason != "ok":
                    await _json_response(
                        send,
                        503,
                        {
                            "error": f"No ready engine available for /props ({reason}).",
                            "code": "engine_not_ready",
                            "model_id": target_id or None,
                            "source": "unavailable",
                        },
                        origin=origin,
                        extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                    )
                    return True
                payload, err = await self._query_engine_json(method, path, target_id, require_dict=True)
                if payload is None and path == "/v1/props" and err == "upstream returned HTTP 404":
                    payload, err = await self._query_engine_json(method, "/props", target_id, require_dict=True)
                if payload is None:
                    await _json_response(
                        send,
                        503,
                        {
                            "error": err or f"Engine '{target_id}' did not return live /props.",
                            "code": "upstream_props_error",
                            "model_id": target_id,
                            "source": "unavailable",
                        },
                        origin=origin,
                        extra_headers=[(b"x-thoth-props-source", b"unavailable")],
                    )
                    return True
                live_payload = {**payload, "source": "live"}
                await _json_response(
                    send,
                    200,
                    live_payload,
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"live")],
                )
                return True

            row, _rows = await self._compat_model(scope)
            payload = await self._compat_engine_json(method, path, row)
            if payload is None and path == "/v1/props":
                payload = await self._compat_engine_json(method, "/props", row)
            if payload is not None:
                live_payload = {**payload, "source": "live"}
                await _json_response(
                    send,
                    200,
                    live_payload,
                    origin=origin,
                    extra_headers=[(b"x-thoth-props-source", b"live")],
                )
                return True
            synthetic_payload = llama_props(row)
            synthetic_payload["source"] = "synthetic"
            await _json_response(
                send,
                200,
                synthetic_payload,
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"synthetic")],
            )
            return True
        return False

    def _select_live_compat_target(
        self, scope: dict[str, Any]
    ) -> tuple[Optional[str], Optional[dict], set[str], str]:
        """Resolve an already-running model without spawning for strict /props or /slots."""
        identity = scope.get("studio.identity") or {}
        allowed = set(identity.get("models") or [])
        rows = self._permitted_catalog(identity)
        running_items = [
            item
            for item in self.registry.snapshot()
            if item.get("state") not in ("failed", "stopped")
            and item.get("model")
            and (not allowed or str(item.get("model")) in allowed)
        ]
        running_ids = {str(item.get("model") or "") for item in running_items}
        requested = _requested_model(scope, b"")
        if requested:
            row = find_model(rows, requested)
            if row is not None:
                target_id = str(row.get("id") or "")
                return target_id, dict(row), running_ids, "ok" if target_id in running_ids else "not_ready"
            if requested in running_ids:
                return requested, None, running_ids, "ok"
            # Try non-spawning alias resolution without leaking thread-local headers.
            from thoth_gateway.runtime.dynamic_resolver import (
                LAST_RESOLUTION_ERROR,
                LAST_RESOLVED_PROVENANCE,
            )

            ptok = LAST_RESOLVED_PROVENANCE.set(None)
            etok = LAST_RESOLUTION_ERROR.set(None)
            try:
                resolved = self.resolve_model(requested)
            except Exception:
                resolved = None
            finally:
                LAST_RESOLUTION_ERROR.reset(etok)
                LAST_RESOLVED_PROVENANCE.reset(ptok)
            if resolved is not None and (not allowed or resolved.model_id in allowed):
                target_id = resolved.model_id
                row = find_model(rows, target_id)
                return target_id, dict(row) if row else None, running_ids, (
                    "ok" if target_id in running_ids else "not_ready"
                )
            return requested, None, running_ids, "not_found"
        if len(running_ids) == 1:
            only_id = next(iter(running_ids))
            row = find_model(rows, only_id)
            return only_id, dict(row) if row else None, running_ids, "ok"
        if len(running_ids) > 1:
            return None, None, running_ids, "ambiguous"
        return None, None, running_ids, "not_ready"

    async def _query_engine_json(
        self,
        method: str,
        path: str,
        model_id: str,
        *,
        require_dict: bool = False,
        timeout: float = 5.0,
    ) -> tuple[Optional[Any], Optional[str]]:
        """Query an already-ready engine for JSON; never cold-start."""
        active_fn = getattr(self.registry, "active", None)
        generation = active_fn(model_id) if callable(active_fn) and model_id else None
        if generation is None or not getattr(generation, "ready", False):
            return None, f"engine '{model_id}' is not ready"
        try:
            response = await self.client.request(
                method,
                generation.upstream + path,
                headers={"accept": "application/json", "x-studio-model": model_id},
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            return None, f"{type(exc).__name__}: {exc}"
        if response.status_code != 200:
            return None, f"upstream returned HTTP {response.status_code}"
        if "json" not in response.headers.get("content-type", "").lower():
            return None, "upstream returned non-JSON content-type"
        try:
            payload = response.json()
        except ValueError:
            return None, "upstream returned invalid JSON"
        if require_dict and not isinstance(payload, dict):
            return None, "upstream returned non-object JSON"
        if not isinstance(payload, (dict, list)):
            return None, "upstream returned unsupported JSON value"
        return payload, None

    async def _handle_strict_slots(
        self,
        send: Callable,
        scope: dict[str, Any],
        method: str,
        origin: str,
    ) -> bool:
        target_id, _row, running_ids, reason = self._select_live_compat_target(scope)
        if reason == "ambiguous":
            await _json_response(
                send,
                409,
                {
                    "error": "Multiple models are running; specify ?model=<id> for strict /slots.",
                    "code": "ambiguous_model",
                    "running": sorted(running_ids),
                    "source": "unavailable",
                },
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"unavailable")],
            )
            return True
        if not target_id or reason != "ok":
            await _json_response(
                send,
                503,
                {
                    "error": f"No ready engine available for /slots ({reason}).",
                    "code": "engine_not_ready",
                    "model_id": target_id or None,
                    "source": "unavailable",
                },
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"unavailable")],
            )
            return True
        query_pairs = [
            pair
            for pair in _strip_credential_pairs(scope.get("query_string", b"").decode("latin-1")).split("&")
            if pair and pair.partition("=")[0].lower() not in ("strict", "model")
        ]
        upstream_path = "/slots" + (("?" + "&".join(query_pairs)) if query_pairs else "")
        payload, err = await self._query_engine_json(method, upstream_path, target_id, require_dict=False)
        if payload is None:
            await _json_response(
                send,
                503,
                {
                    "error": err or f"Engine '{target_id}' did not return live /slots.",
                    "code": "upstream_slots_error",
                    "model_id": target_id,
                    "source": "unavailable",
                },
                origin=origin,
                extra_headers=[(b"x-thoth-props-source", b"unavailable")],
            )
            return True
        await _json_response(
            send,
            200,
            payload,
            origin=origin,
            extra_headers=[(b"x-thoth-props-source", b"live")],
        )
        return True

    async def _handle_runtime_config(
        self,
        send: Callable,
        scope: dict[str, Any],
        raw_model_id: str,
        origin: str,
    ) -> bool:
        """Return live launched config + props/slots without ever spawning an engine."""
        from thoth_gateway.dataplane.registry import redact_runtime_env
        from thoth_gateway.runtime.dynamic_resolver import (
            LAST_RESOLUTION_ERROR,
            LAST_RESOLVED_PROVENANCE,
        )

        identity = scope.get("studio.identity") or {}
        allowed = set(identity.get("models") or [])
        rows = self._permitted_catalog(identity)

        canonical_id = raw_model_id
        ptok = LAST_RESOLVED_PROVENANCE.set(None)
        etok = LAST_RESOLUTION_ERROR.set(None)
        try:
            resolved = self.resolve_model(raw_model_id)
        except Exception:
            resolved = None
        finally:
            LAST_RESOLUTION_ERROR.reset(etok)
            LAST_RESOLVED_PROVENANCE.reset(ptok)

        if resolved is not None and getattr(resolved, "model_id", None):
            canonical_id = str(resolved.model_id)

        row = find_model(rows, canonical_id) or find_model(rows, raw_model_id)
        if row is not None and row.get("id"):
            canonical_id = str(row["id"])

        if allowed and canonical_id not in allowed:
            await _json_response(
                send,
                403,
                {"ok": False, "error": "Key is not permitted for this model."},
                origin=origin,
            )
            return True

        gen_fn = getattr(self.registry, "generation", None)
        active_fn = getattr(self.registry, "active", None)
        generation = (
            gen_fn(canonical_id)
            if callable(gen_fn)
            else (active_fn(canonical_id) if callable(active_fn) else None)
        )
        spec_override = (
            self.registry.get_spec_override(canonical_id)
            if hasattr(self.registry, "get_spec_override")
            else None
        )

        if generation is None and row is None and spec_override is None:
            await _json_response(
                send,
                404,
                {"ok": False, "error": f"model '{raw_model_id}' not found"},
                origin=origin,
            )
            return True

        described: dict[str, Any] = {}
        if generation is not None and hasattr(self.registry, "describe"):
            described = self.registry.describe(generation)
        state = str(described.get("state") or ("ready" if (generation is not None and getattr(generation, "ready", False)) else "stopped"))
        ready = bool(described.get("ready", generation is not None and getattr(generation, "ready", False)))
        pid = described.get("pid") if generation is not None else None
        port = described.get("port") if generation is not None else None

        override_ls = (spec_override or {}).get("launch_spec") or {}
        row_dict = dict(row) if row is not None else {}

        argv = list(getattr(generation, "launched_argv", None) or []) if generation is not None else None
        env_raw = dict(getattr(generation, "launched_env", None) or {}) if generation is not None else {}
        env_redacted = redact_runtime_env(env_raw) if env_raw else {}
        env_unset = list(getattr(generation, "launched_env_unset", None) or []) if generation is not None else []

        revision = str(getattr(generation, "revision", "") or "") if generation is not None else ""
        config_sha256 = str(
            (getattr(generation, "config_sha256", "") if generation is not None else "")
            or (spec_override or {}).get("config_sha256")
            or row_dict.get("config_sha256")
            or (revision if revision not in ("manifest", "override") else "")
            or ""
        )
        engine_id = str(
            (getattr(generation, "engine_id", "") if generation is not None else "")
            or override_ls.get("engine_id")
            or row_dict.get("engine_id")
            or row_dict.get("engine")
            or ""
        )
        hardware_id = str(
            (getattr(generation, "hardware_id", "") if generation is not None else "")
            or override_ls.get("hardware_id")
            or row_dict.get("hardware_id")
            or ""
        )
        canonical_role_id = str(
            (getattr(generation, "canonical_role_id", "") if generation is not None else "")
            or override_ls.get("canonical_role_id")
            or row_dict.get("canonical_role_id")
            or ""
        )
        device = (
            (getattr(generation, "device", "") if generation is not None else "")
            or (
                self.registry.get_active_gpu_target(canonical_id)
                if hasattr(self.registry, "get_active_gpu_target")
                else ""
            )
            or None
        )
        ttl_seconds = getattr(generation, "ttl_seconds", None) if generation is not None else None

        props_data: Optional[dict[str, Any]] = None
        props_error: Optional[str] = None
        slots_data: Optional[Any] = None
        slots_error: Optional[str] = None
        if ready and generation is not None:
            raw_props, props_error = await self._query_engine_json("GET", "/props", canonical_id, require_dict=True, timeout=3.0)
            if raw_props is not None:
                props_data = {**raw_props, "source": "live"}
            slots_data, slots_error = await self._query_engine_json("GET", "/slots", canonical_id, require_dict=False, timeout=3.0)
        else:
            props_error = f"engine_not_ready:{state}"
            slots_error = f"engine_not_ready:{state}"

        await _json_response(
            send,
            200,
            {
                "ok": True,
                "model_id": canonical_id,
                "state": state,
                "ready": ready,
                "pid": pid,
                "port": port,
                "argv": argv,
                "env": env_redacted,
                "env_unset": env_unset,
                "config_sha256": config_sha256,
                "revision": revision,
                "device": device,
                "engine_id": engine_id,
                "hardware_id": hardware_id,
                "canonical_role_id": canonical_role_id,
                "ttl_seconds": ttl_seconds,
                "props": props_data,
                "props_error": props_error,
                "slots": slots_data,
                "slots_error": slots_error,
            },
            origin=origin,
        )
        return True

    def _resolve_override_or_active(self, model_id: str) -> Optional[ResolvedModel]:
        """Resolve a model from spec overrides or active registry state."""
        spec_override = (
            self.registry.get_spec_override(model_id)
            if hasattr(self.registry, "get_spec_override")
            else None
        )
        if isinstance(spec_override, dict) or self.registry.active(model_id) is not None:
            ls = (spec_override or {}).get("launch_spec") or {}
            return ResolvedModel(
                model_id=model_id,
                routing_revision=str((spec_override or {}).get("config_sha256") or "override"),
                engine_id=str(ls.get("engine_id") or "llama_cpp"),
            )
        return None

    async def _compat_model(self, scope: dict[str, Any]) -> tuple[Optional[dict], list[dict]]:
        """Select the model a model-less discovery route describes.

        Explicit ``?model=`` wins, then the routing default, then the single
        registered/running model. Ambiguous multi-model servers return ``None``
        and render a server-wide payload.
        """
        rows = self._permitted_catalog(scope.get("studio.identity") or {})
        requested = _requested_model(scope, b"")
        if requested:
            return find_model(rows, requested), rows
        if len(rows) == 1:
            return rows[0], rows
        resolved = None
        try:
            if self.resolve_in_executor:
                resolved = await asyncio.to_thread(self.resolve_model, "")
            else:
                resolved = self.resolve_model("")
        except Exception:
            resolved = None
        if resolved is not None:
            row = find_model(rows, resolved.model_id)
            if row is not None:
                return row, rows
        running = {
            str(item.get("model") or "")
            for item in self.registry.snapshot()
            if item.get("state") not in ("failed", "stopped")
        }
        if len(running) == 1:
            row = find_model(rows, next(iter(running)))
            if row is not None:
                return row, rows
        return None, rows

    async def _compat_engine_json(
        self, method: str, path: str, row: Optional[dict]
    ) -> Optional[dict]:
        """Return a running engine's JSON answer for a model-less discovery route.

        Only an already-ready generation is consulted. A discovery probe must
        not load a model, and a failed/absent engine falls back to Studio's
        synthesized compatibility payload.
        """
        if not row:
            return None
        model_id = str(row.get("id") or "")
        active = getattr(self.registry, "active", None)
        generation = active(model_id) if active and model_id else None
        if generation is None:
            return None
        try:
            response = await self.client.request(
                method,
                generation.upstream + path,
                headers={"accept": "application/json", "x-studio-model": model_id},
                timeout=5.0,
            )
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        if "json" not in response.headers.get("content-type", "").lower():
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        return payload if isinstance(payload, dict) else None

    def _permitted_catalog(self, identity: Optional[dict] = None) -> list[dict]:
        rows = list(self.catalog() if self.catalog else [])
        allowed = set((identity or {}).get("models") or [])
        if not allowed:
            return rows
        permitted = set()
        for row in rows:
            model_id = str(row.get("id") or "")
            if model_id in allowed:
                permitted.add(model_id)
                permitted.update(str(alias) for alias in (row.get("aliases") or []))
        return [row for row in rows if str(row.get("id") or "") in permitted]

    def _catalog_payload(self, identity: Optional[dict] = None) -> Optional[dict]:
        if self.catalog is None:
            return None
        return openai_model_list(self._permitted_catalog(identity))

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
        request = self.client.build_request(
            scope.get("method", "GET"), url, headers=headers, content=body
        )
        trace = scope.get("studio.trace", {})
        try:
            upstream = await self.client.send(request, stream=True)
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
            if hasattr(self.registry, "inspect_generation_fault"):
                self.registry.inspect_generation_fault(generation, hint=str(exc))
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
            if hasattr(self.registry, "inspect_generation_fault"):
                self.registry.inspect_generation_fault(generation, hint=str(exc))
            _sync_observer(trace, observer, usage_decoder)
            await _late_error(send, 502, str(exc), response_started)
            return 502, output_bytes, observer.input_tokens, observer.output_tokens
        finally:
            await upstream.aclose()


def _quota_headers(record):
    return [
        (name.encode(), str(value).encode())
        for name, value in (
            ("x-ratelimit-remaining-requests", record.get("remaining_requests")),
            ("x-ratelimit-remaining-tokens-day", record.get("remaining_daily_tokens")),
            ("x-ratelimit-remaining-tokens-month", record.get("remaining_monthly_tokens")),
        )
        if value is not None
    ]


def _sync_observer(trace: dict, observer: UsageObserver, decoder=None) -> None:
    """Copy bounded observation evidence; finalization decides authority."""
    reasons = list(observer.reasons)
    if decoder is not None:
        if not decoder.enabled:
            reasons.append("unsupported_content_encoding")
        elif not decoder.complete:
            reasons.append("incomplete_content_encoding")
    trace["observed_input_tokens"] = observer.input_tokens
    trace["observed_input_cached"] = observer.input_tokens_cached
    trace["observed_input_cache_write"] = observer.input_tokens_cache_write
    trace["observed_input_processed"] = observer.input_tokens_processed
    trace["observed_output_tokens"] = observer.output_tokens
    trace["observed_output_reasoning"] = observer.output_reasoning_tokens
    trace["native_timing"] = dict(observer.native_timing)
    trace["usage_reported"] = bool(observer.usage_reported)
    trace["output_authoritative"] = bool(observer.output_authoritative)
    trace["terminal_kind"] = observer.terminal_kind
    trace["terminal_error"] = bool(observer.terminal_error)
    trace["error_after_usage"] = bool(observer.error_after_usage)
    trace["output_event_count"] = observer.output_event_count
    trace["observer_reasons"] = reasons


def _touch_output_timing(
    trace: dict, observer: UsageObserver, request_started: float, events_before: int
) -> None:
    elapsed_ms = (time.monotonic() - request_started) * 1000
    if observer.finished and trace.get("terminal_ms") is None:
        trace["terminal_ms"] = elapsed_ms
    delta = observer.output_event_count - events_before
    if delta <= 0:
        return
    if trace.get("first_output_ms") is None:
        trace["first_output_ms"] = elapsed_ms
    trace["last_output_ms"] = elapsed_ms
    if trace.get("ttft_ms") is None:
        trace["ttft_ms"] = elapsed_ms
    if delta > 1:
        # Several generated-output events in one transport chunk share the
        # observation time; the derived decode rate is approximate.
        trace["bundled_output_events"] = True
    if observer.saw_text and trace.get("first_visible_text_ms") is None:
        trace["first_visible_text_ms"] = elapsed_ms


def _protocol_for_request(path: str, engine: str | None) -> str:
    capabilities = capabilities_for(engine)
    if capabilities.audio:
        return PROTOCOL_NATIVE_AUDIO
    if path.endswith("/generate") or "/generate" in path:
        return PROTOCOL_NATIVE_SGLANG
    return protocol_for_path(path)


def _engine_build_label(raw: str | None) -> str:
    """Compact request metadata label; full identity stays in launch manifests."""
    if not raw:
        return ""
    try:
        identity = json.loads(raw)
    except (TypeError, ValueError):
        return str(raw)[:160]
    if not isinstance(identity, dict):
        return str(raw)[:160]
    version = str(identity.get("version") or "").strip()
    commit = str(identity.get("source_commit") or identity.get("commit") or "").strip()
    if version and commit:
        return f"{version}@{commit[:12]}"
    return version or (f"commit {commit[:12]}" if commit else str(raw)[:160])


def _sequence_scope(body: bytes, path: str) -> str:
    payload = _json_body(body)
    n = payload.get("n", 1)
    if isinstance(n, int) and not isinstance(n, bool) and n > 1:
        return "multi_choice"
    if path.endswith("/responses") and (
        payload.get("previous_response_id") or payload.get("conversation")
    ):
        return "stateful"
    prompt = payload.get("prompt")
    if (
        not path.endswith("/chat/completions")
        and isinstance(prompt, list)
        and prompt
        and all(isinstance(item, str) for item in prompt)
    ):
        return "batched_prompts"
    return "single"


def _usage_tokens(body: bytes) -> tuple[int, int]:
    """Extract OpenAI usage from JSON or SSE without buffering unbounded output."""
    candidates = [body]
    if body.startswith(b"data:") or b"\ndata:" in body:
        candidates = [
            line[5:].strip()
            for line in body.splitlines()
            if line.startswith(b"data:") and line[5:].strip() not in (b"", b"[DONE]")
        ]
    prompt = completion = 0
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except (ValueError, UnicodeDecodeError):
            continue
        usage = payload.get("usage") if isinstance(payload, dict) else None
        if not isinstance(usage, dict):
            continue
        prompt = max(prompt, int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0))
        completion = max(
            completion,
            int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        )
    return prompt, completion


def _safe_upstream_headers(upstream: httpx.Response, *, drop: tuple[str, ...] = ()) -> list:
    # Strip hop-by-hop headers and the upstream's own CORS headers. The daemon
    # is the only CORS authority (Studio proxy issue #85: duplicated
    # Access-Control-Allow-Origin values break strict clients).
    connection_tokens = {
        token.strip().lower()
        for token in upstream.headers.get("connection", "").split(",")
        if token.strip()
    }
    skip = {
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-connection",
        "te",
        "trailer",
        "upgrade",
        *connection_tokens,
    }
    skip.update(drop)
    return [
        (key, value)
        for key, value in upstream.headers.multi_items()
        if key.lower() not in skip and not key.lower().startswith("access-control-")
    ]


async def _send_response_start(send: Callable, status: int, headers: list, origin: str) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(key.encode("latin-1"), value.encode("latin-1")) for key, value in headers]
            + cors_headers(origin),
        }
    )


def _is_strict_props(scope: dict[str, Any]) -> bool:
    """Return True when ``?strict=1`` or ``X-Thoth-Strict-Props: 1`` is set."""
    truthy = {"1", "true", "yes", "on"}
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "strict" and values and values[0].strip().lower() in truthy:
            return True
    for key, value in scope.get("headers", []):
        if key.lower() == b"x-thoth-strict-props":
            return value.decode("latin-1").strip().lower() in truthy
    return False


def _requested_model(scope: dict[str, Any], body: bytes) -> str:
    for key, value in scope.get("headers", []):
        if key.lower() in (b"x-studio-model", b"x-llama-swap-model"):
            return value.decode("utf-8", "replace").strip()
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() == "model" and values:
            return values[0].strip()
    payload = _json_body(body)
    return str(payload.get("model") or "").strip()


def _requested_stream(body: bytes) -> bool | None:
    """Return the client's explicit ``stream`` intent, or None when absent."""
    if not body:
        return None
    payload = _json_body(body)
    value = payload.get("stream")
    return value if isinstance(value, bool) else None


def _prepare_body(
    body: bytes,
    resolved: ResolvedModel,
    requested: str,
    *,
    apply_filters: bool = True,
) -> bytes:
    """Apply Studio proxy filter semantics and useModelName to a JSON body."""
    if not body:
        return body
    payload = _json_body(body)
    if not payload:
        return body
    if apply_filters and resolved.filters:
        payload = apply_request_filters(
            payload, resolved.filters, resolved.request_name or requested
        )
    if resolved.use_model_name and payload.get("model") != resolved.use_model_name:
        payload["model"] = resolved.use_model_name
    elif not payload.get("model"):
        payload["model"] = resolved.model_id
    return json.dumps(payload, separators=(",", ":")).encode()


def _strip_version_prefix(path: str) -> str:
    """Versionless /v/... routes reach the upstream as /... (Studio proxy #728)."""
    if path.startswith("/v/"):
        return path[len("/v") :]
    if path.startswith("/audioapi/"):
        return path[len("/audioapi") :]
    return path


def _model_route(path: str) -> tuple[str, str]:
    prefix = next(
        (
            item
            for item in ("/ui/", "/upstream/", "/audiocpp/", "/comfyui/")
            if path.startswith(item)
        ),
        "",
    )
    if not prefix:
        return "", path
    if prefix in ("/audiocpp/", "/comfyui/"):
        # Fixed-model passthroughs from Studio proxy. Studio has no fixed model;
        # resolve via ?model= or a single registered model in the resolver.
        return "", path[len(prefix) - 1 :]
    rest = path[len(prefix) :]
    encoded_model, separator, suffix = rest.partition("/")
    if not encoded_model:
        return "", path
    return unquote(encoded_model), "/" + suffix if separator else "/"


def _rewrite_html_base(body: bytes, model_id: str) -> bytes:
    """Pin relative UI assets and links to this model's proxy namespace."""
    base = f'<base href="/ui/{quote(model_id, safe="")}/">'.encode()
    lower = body.lower()
    start = lower.find(b"<base ")
    if start >= 0:
        end = lower.find(b">", start)
        if end >= 0:
            return body[:start] + base + body[end + 1 :]
    head = lower.find(b"<head")
    if head >= 0:
        end = lower.find(b">", head)
        if end >= 0:
            return body[: end + 1] + base + body[end + 1 :]
    return base + body


_LANDING = """<!doctype html>
<html><head><meta charset="utf-8"><title>Studio inference proxy</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family: system-ui, sans-serif; margin: 2rem; max-width: 46rem">
<h1>Studio inference proxy</h1>
<p>This port is served by Studio's native proxy. Engine interfaces appear here
once their model is running.</p>
<p id="auth" hidden>Access keys are enabled. Paste an inference key (stored in
this browser only): <input id="key" type="password" size="40"
autocomplete="off"><button id="save">Save</button></p>
<ul id="models"></ul>
<script>
async function load() {
  const list = document.getElementById('models');
  const auth = document.getElementById('auth');
  const key = localStorage.getItem('studio-proxy-key') || '';
  const url = '/running' + (key ? '?key=' + encodeURIComponent(key) : '');
  let data;
  try {
    const r = await fetch(url);
    if (r.status === 401 || r.status === 403) { auth.hidden = false; return; }
    data = await r.json();
  } catch (e) { return; }
  auth.hidden = true;
  for (const item of data.running || []) {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = '/ui/' + encodeURIComponent(item.model) + '/' +
      (key ? '?key=' + encodeURIComponent(key) : '');
    a.textContent = item.model + ' (' + item.state + ')';
    li.appendChild(a);
    list.appendChild(li);
  }
}
document.getElementById('save').addEventListener('click', () => {
  localStorage.setItem('studio-proxy-key', document.getElementById('key').value.trim());
  document.getElementById('models').innerHTML = '';
  load();
});
load();
</script></body></html>
"""


async def _landing_page(send: Callable, *, origin: str = "") -> None:
    body = _LANDING.encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/html; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _read_body(receive: Callable, limit: int = DEFAULT_MAX_BODY_BYTES) -> bytes:
    """Buffer a request body, refusing anything over ``limit`` (Studio proxy 413).

    The cap is enforced while reading, so a hostile Content-Length (or none
    at all) cannot make this coroutine accumulate without bound.
    """
    chunks: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise RequestDisconnected()
        chunk = message.get("body", b"")
        total += len(chunk)
        if total > limit:
            raise BodyTooLarge(limit)
        chunks.append(chunk)
        if not message.get("more_body", False):
            break
    return b"".join(chunks)


def _query_key(scope: dict[str, Any]) -> str:
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() in ("key", "api_key") and values:
            return values[0].strip()
    return ""


def _strip_credential_pairs(query: str) -> str:
    """Drop key/api_key pairs from a raw query string, keeping the rest intact."""
    return "&".join(
        pair
        for pair in query.split("&")
        if pair and pair.partition("=")[0].lower() not in ("key", "api_key")
    )


def _ui_cookie_value(request_headers: dict[str, str]) -> str:
    cookie = SimpleCookie()
    try:
        cookie.load(request_headers.get("cookie", ""))
    except ValueError:
        return ""
    morsel = cookie.get(_UI_COOKIE)
    return morsel.value if morsel else ""


def _ui_cookie_grants(request_headers: dict[str, str], verify_token: Callable[[str], bool]) -> bool:
    """True when the UI grant cookie carries a valid inference key.

    Grants browser navigation (GET/HEAD) only: callers must check the method
    before consulting this, and admin routes never see it.
    """
    value = _ui_cookie_value(request_headers)
    return bool(value and verify_token(value))


async def _redirect_with_ui_cookie(
    send: Callable, scope: dict[str, Any], key: str, origin: str
) -> None:
    """Set the UI grant cookie and re-enter the path with ?key= stripped."""
    query = _strip_credential_pairs(scope.get("query_string", b"").decode("latin-1"))
    location = scope.get("path", "/")
    if query:
        location += "?" + query
    await send(
        {
            "type": "http.response.start",
            "status": 302,
            "headers": [
                (b"location", location.encode("latin-1")),
                (
                    b"set-cookie",
                    (
                        f"{_UI_COOKIE}={quote(key, safe='')}; Path=/ui/{quote(_model_route(scope.get('path', '/'))[0], safe='')}/; HttpOnly; SameSite=Lax"
                    ).encode("latin-1"),
                ),
                (b"content-length", b"0"),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": b""})


def _json_body(body: bytes) -> dict:
    if not body:
        return {}
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


async def _json_response(
    send: Callable,
    status: int,
    payload: Any,
    *,
    origin: str = "",
    extra_headers: Optional[list] = None,
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *(extra_headers or []),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _late_error(send: Callable, status: int, detail: str, started: bool = True) -> None:
    # Never attempt a second response-start after streaming headers were sent.
    if started:
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    else:
        await _json_response(send, status, {"error": detail})
