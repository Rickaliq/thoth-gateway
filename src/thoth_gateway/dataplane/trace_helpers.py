"""Observation timing, protocol metadata, and token-budget helpers for StudioDataPlane."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from thoth_gateway.dataplane.accounting import AdmissionError
from thoth_gateway.dataplane.http_helpers import (
    _json_body,
    _json_response,
    _quota_headers,
)
from thoth_gateway.dataplane.observation import (
    PROTOCOL_NATIVE_AUDIO,
    PROTOCOL_NATIVE_SGLANG,
    PROTOCOL_UNKNOWN,
    SCHEMA_VERSION,
    finalize_observation,
    protocol_for_path,
)
from thoth_gateway.dataplane.tokenization import count_input, count_route_supported
from thoth_gateway.dataplane.usage import UsageObserver
from thoth_gateway.runtime.capabilities import SGLANG_FAMILY, VLLM_FAMILY, capabilities_for

logger = logging.getLogger(__name__)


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


def budget_request_body(
    body: bytes,
    key: dict,
    path: str,
    *,
    default_output_tokens: int,
    engine_count: bool = False,
    engine: str | None = None,
) -> tuple[bytes, int, int]:
    """Validate token/output budgets and reserve conservative input/output bounds."""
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
            (payload[name] for name in fields), default=cap or default_output_tokens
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


_STATIC_CONTROL_PATHS = frozenset(
    {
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
)


def is_control_path(
    scope: dict[str, Any],
    path: str,
    *,
    compat_discovery_paths: Any,
    compat_model_prefix: str,
) -> bool:
    """Return True if *scope*/*path* is a control/discovery route not tracked as inference."""
    method = scope.get("method")
    control = path in _STATIC_CONTROL_PATHS
    control |= path in ("/models", "/v1/models") and method == "GET"
    control |= path in compat_discovery_paths and method in ("GET", "HEAD")
    control |= path == "/api/show" and method == "POST"
    control |= path.startswith(compat_model_prefix) and method in ("GET", "HEAD")
    control |= path.startswith("/api/models/unload/") or (
        path.startswith("/api/models/")
        and (path.endswith("/logs") or path.endswith("/runtime-config"))
    )
    control |= path == "/slots" and method in ("GET", "HEAD")
    control |= path == "/api/profiles/active" and method == "PUT"
    return control


_TRACE_TAG_HEADERS = {
    "x-trace-project": "project",
    "x-trace-task": "task",
    "x-trace-phase": "phase",
    "x-trace-session": "session",
    "x-trace-run-id": "run_id",
    "x-trace-attempt": "attempt",
    "x-trace-lane": "lane",
    "x-trace-role": "role",
}
_TRACE_KEY_RE = re.compile(r"^[a-z0-9_.-]{1,48}$")
_TRACE_MAX_KEYS = 12
_TRACE_MAX_JSON_BYTES = 1024
_TRACE_MAX_VALUE_LEN = 160


def _sanitize_tag_value(value: Any) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
    else:
        return None
    if not text or len(text) > _TRACE_MAX_VALUE_LEN:
        return None
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in text):
        return None
    return text


def extract_trace_tags(scope: dict[str, Any]) -> dict[str, str]:
    """Parse bounded, printable-ASCII opaque correlation tags from X-Trace-* headers."""
    raw_headers = scope.get("headers") or ()
    tags: dict[str, str] = {}
    json_raw = ""
    for k_bytes, v_bytes in raw_headers:
        try:
            key = k_bytes.decode("latin-1").strip().lower()
            val = v_bytes.decode("latin-1").strip()
        except Exception:
            continue
        if key == "x-trace-tags":
            json_raw = val
            continue
        mapped = _TRACE_TAG_HEADERS.get(key)
        if mapped and len(tags) < _TRACE_MAX_KEYS:
            clean = _sanitize_tag_value(val)
            if clean is not None:
                tags[mapped] = clean
    if json_raw and len(json_raw.encode("utf-8")) <= _TRACE_MAX_JSON_BYTES:
        try:
            parsed = json.loads(json_raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            for rk, rv in parsed.items():
                if len(tags) >= _TRACE_MAX_KEYS:
                    break
                lk = str(rk).strip().lower()
                if not _TRACE_KEY_RE.match(lk):
                    continue
                clean = _sanitize_tag_value(rv)
                if clean is not None:
                    tags[lk] = clean
    if tags:
        encoded = json.dumps(tags, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if len(encoded) > _TRACE_MAX_JSON_BYTES:
            return {}
    return tags


def new_request_trace(scope: dict[str, Any], path: str) -> dict[str, Any]:
    """Initialize a request observation trace dictionary."""
    trace: dict[str, Any] = {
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
    tags = extract_trace_tags(scope)
    if tags:
        trace["tags"] = tags
    return trace


def finalize_request_trace(trace: dict[str, Any], started: float) -> bool:
    """Finalize timing and observation metadata on *trace*, returning ``dispatched``."""
    trace["completed_at"] = time.time()
    trace["latency_ms"] = (time.monotonic() - started) * 1000
    if trace.get("first_byte_ms") is not None:
        trace["response_streaming_ms"] = max(0, trace["latency_ms"] - trace["first_byte_ms"])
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
    return dispatched


_SAFE_UI_PATHS = frozenset({"/", "/index.html", "/props", "/health", "/v1/models", "/models"})
_SAFE_UI_SUFFIXES = (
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
_TOKEN_LIMIT_FIELDS = (
    "input_tokens_per_minute",
    "output_tokens_per_minute",
    "daily_token_budget",
    "monthly_token_budget",
)
_BOUNDED_ADMISSION_FIELDS = (
    "rate_limit_per_minute",
    *_TOKEN_LIMIT_FIELDS,
    "max_concurrent_requests",
)


async def admit_and_reserve_accounting(
    plane: Any,
    scope: dict[str, Any],
    trace: dict[str, Any],
    body: bytes,
    identity: dict[str, Any],
    resolved: Any,
    upstream_path: str,
    method: str,
    path: str,
    send: Callable,
    origin: str,
) -> tuple[bool, bytes, bool]:
    """Run accounting preflight and durable reservation for a non-internal key.

    Returns ``(rejected, body, needs_count)``.
    """
    needs_count = False
    admission_started = time.monotonic()
    try:
        ui_asset = method in ("GET", "HEAD") and path.startswith("/ui/")
        if ui_asset:
            safe_ui = upstream_path in _SAFE_UI_PATHS or upstream_path.endswith(_SAFE_UI_SUFFIXES)
            limited = any(
                identity.get(name) for name in (*_TOKEN_LIMIT_FIELDS, "max_output_tokens")
            )
            if limited and not safe_ui:
                raise AdmissionError(
                    "This UI GET endpoint cannot be token-accounted",
                    "unsupported_accounting",
                    400,
                )
            estimate = output_reservation = 0
        else:
            token_limited = any(identity.get(name) for name in _TOKEN_LIMIT_FIELDS)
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
            body, estimate, output_reservation = plane._budget_body(
                body,
                identity,
                upstream_path,
                engine_count=needs_count,
                engine=resolved.engine_id,
            )
        bounded_admission = any(identity.get(name) for name in _BOUNDED_ADMISSION_FIELDS)
        if not bounded_admission:
            # No allowance can be overspent. Record usage with the batched
            # history transaction instead of syncing a zero reservation.
            reservation = {"input_reserved": 0, "output_reserved": 0}
            trace.update(
                reservation,
                accounting_mode="batched_usage",
                admission_ms=(time.monotonic() - admission_started) * 1000,
            )
        else:
            admission = asyncio.create_task(
                plane.accounting.reserve_async(trace["id"], identity, estimate, output_reservation)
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
        return True, body, needs_count
    return False, body, needs_count


async def reconcile_engine_token_count(
    plane: Any,
    trace: dict[str, Any],
    body: bytes,
    identity: dict[str, Any],
    resolved: Any,
    upstream_path: str,
    generation: Any,
) -> None:
    """Adjust the accounting reservation using the engine's exact token count."""
    trace["state"] = "counting"
    count_started = time.monotonic()
    counted = await count_input(
        plane.client,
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
        _, exact_input, _ = plane._budget_body(
            body, identity, upstream_path, engine=resolved.engine_id
        )
        trace["input_reserved_source"] = "byte_estimate"
    else:
        exact_input = counted.tokens
        trace["input_reserved_source"] = "engine"
        trace["counted_input_tokens"] = exact_input
        trace["token_count_endpoint"] = counted.source
    adjustment = asyncio.create_task(
        plane.accounting.adjust_async(trace["id"], identity, exact_input)
    )
    try:
        updated = await asyncio.shield(adjustment)
    except asyncio.CancelledError:
        try:
            trace.update(await adjustment)
        except Exception as exc:
            logger.debug("Ignoring adjustment error during cancellation cleanup: %s", exc)
        raise
    trace.update(
        updated,
        token_count_ms=(time.monotonic() - count_started) * 1000,
        state="forwarding",
    )
