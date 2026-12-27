"""Payload capture redaction, progress parsing, and generation telemetry helpers."""

from __future__ import annotations

import math
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping
from typing import Any

# Captured payloads are deliberately memory-only: they are never written to the
# accounting database or logs. The window is small and bodies are capped so an
# operator can replay a recent request without turning the proxy into a
# transcript store.
CAPTURE_MAX_REQUESTS = 200
CAPTURE_MAX_BODY_BYTES = 256 * 1024
_SENSITIVE_CAPTURE_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "anthropic-api-key",
        "openai-api-key",
        "x-auth-token",
        "x-access-token",
    }
)
_SENSITIVE_HEADER_TOKENS = frozenset(
    {"authorization", "auth", "key", "token", "secret", "cookie", "password"}
)
_SKIP_CAPTURE_HEADERS = frozenset(
    {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}
)

_SENSITIVE_ENV_TOKENS = frozenset(
    {
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "key",
        "apikey",
        "auth",
        "bearer",
        "cookie",
        "private",
    }
)

_PERCENT_PROGRESS = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%")
_FRACTION_PROGRESS = re.compile(r"(?:load|loading)[^\d]{0,20}(\d+)\s*/\s*(\d+)", re.I)


def _is_sensitive_capture_header(name: str) -> bool:
    if name in _SENSITIVE_CAPTURE_HEADERS:
        return True
    # Vendor keys use names such as x-custom-api-key or x-goog-api-key.
    tokens = [part for part in re.split(r"[-_]+", name) if part]
    return any(token in _SENSITIVE_HEADER_TOKENS for token in tokens)


def _sanitize_captured_headers(headers: Any) -> tuple[dict[str, str], list[str]]:
    if not isinstance(headers, Mapping):
        return {}, []
    captured: dict[str, str] = {}
    redacted: list[str] = []
    for name, value in headers.items():
        lower = str(name).strip().lower()
        if not lower:
            continue
        if _is_sensitive_capture_header(lower):
            redacted.append(lower)
            continue
        if lower in _SKIP_CAPTURE_HEADERS:
            continue
        captured[lower] = str(value)
    return captured, redacted


def _is_sensitive_env_name(name: str) -> bool:
    tokens = [part.lower() for part in re.split(r"[^A-Za-z0-9]+", str(name or "")) if part]
    return any(tok in _SENSITIVE_ENV_TOKENS for tok in tokens)


def redact_runtime_env(values: Mapping[str, Any]) -> dict[str, str]:
    """Return a copy of *values* with secret-bearing env vars redacted."""
    return {
        str(k): ("***" if _is_sensitive_env_name(str(k)) else str(v))
        for k, v in values.items()
    }


def _capture_body_text(body: Any) -> tuple[str | None, bool]:
    if body is None or body == b"" or body == "":
        return None, False
    if isinstance(body, bytes):
        raw = body
    else:
        raw = str(body).encode("utf-8", "replace")
    truncated = len(raw) > CAPTURE_MAX_BODY_BYTES
    return raw[:CAPTURE_MAX_BODY_BYTES].decode("utf-8", "replace"), truncated


def _loading_progress(line: str) -> float | None:
    """Parse common engine progress lines without coupling to one logger."""
    match = _PERCENT_PROGRESS.search(line)
    if match:
        return min(100.0, float(match.group(1)))
    match = _FRACTION_PROGRESS.search(line)
    if match and int(match.group(2)) > 0:
        return min(100.0, 100.0 * int(match.group(1)) / int(match.group(2)))
    return None


def _generation_vram_fields(vram_doc: Any) -> tuple[int | None, float | None, float | None]:
    """Derive flat MiB/GiB VRAM fields from a generation's vram observation dict."""
    if not isinstance(vram_doc, dict):
        return None, None, None
    observed_mib: int | None = None
    raw_obs = vram_doc.get("observed_mib")
    if isinstance(raw_obs, (int, float)) and not isinstance(raw_obs, bool) and raw_obs >= 0:
        observed_mib = int(raw_obs)
    elif isinstance(vram_doc.get("devices"), list) and vram_doc["devices"]:
        total_delta = 0
        for dev in vram_doc["devices"]:
            if isinstance(dev, dict) and dev.get("delta_mib") is not None:
                try:
                    total_delta += max(0, int(dev["delta_mib"]))
                except (TypeError, ValueError):
                    continue
        observed_mib = total_delta
    observed_gib = round(observed_mib / 1024.0, 2) if observed_mib is not None else None
    raw_est = vram_doc.get("estimate_mib")
    estimated_gib = (
        round(float(raw_est) / 1024.0, 2)
        if isinstance(raw_est, (int, float)) and not isinstance(raw_est, bool) and raw_est > 0
        else None
    )
    return observed_mib, observed_gib, estimated_gib


def describe_generation(item: Any) -> dict[str, Any]:
    exited = item.process.poll()
    ready = item.ready and exited is None and not item._terminated
    state = (
        "failed"
        if item.failure_reason or (exited is not None and not item.draining)
        else "stopped"
        if item._terminated
        else "draining"
        if item.draining
        else "ready"
        if ready
        else "loading"
    )
    samples = sorted(item.latency_samples.values())
    ttft_samples = sorted(item.ttft_samples.values())
    decode_samples = sorted(item.decode_samples.values())

    def percentile(fraction: float, values: list[float] | None = None) -> float | None:
        values = samples if values is None else values
        if not values:
            return None
        return values[min(len(values) - 1, max(0, math.ceil(len(values) * fraction) - 1))]

    now_wall = time.time()
    # Bound the retained completion increments without pretending they are
    # token-event observations; windows are explicitly completion-attributed.
    while item.output_events and item.output_events[0][0] < now_wall - 300:
        item.output_events.popleft()

    def rolling_rate(seconds: float) -> float | None:
        cutoff = now_wall - seconds
        tokens = sum(count for timestamp, count in item.output_events if timestamp >= cutoff)
        return tokens / seconds

    lifetime_rate = item.output_tokens / max(0.001, now_wall - item.stats_since)
    vram_used_mib, vram_used_gib, estimated_vram_gib = _generation_vram_fields(item.vram)
    return {
        "model": item.model_id,
        "engine": item.engine_id,
        "engine_build": item.engine_install_id,
        "revision": item.revision,
        "pid": item.process.pid,
        "port": item.port,
        "ready": ready,
        "state": state,
        "ttl_seconds": item.ttl_seconds,
        "device": item.device or None,
        "config_sha256": item.config_sha256 or "",
        "hardware_id": item.hardware_id or "",
        "canonical_role_id": item.canonical_role_id or "",
        "exit_code": item.exit_code if item.exit_code is not None else exited,
        "failure_reason": item.failure_reason,
        "log_truncated_bytes": item.log_truncated_bytes,
        "vram": item.vram,
        "vram_used_mib": vram_used_mib,
        "vram_used_gib": vram_used_gib,
        "estimated_vram_gib": estimated_vram_gib,
        "loading_progress": item.loading_progress,
        "draining": item.draining,
        "inflight": item.inflight,
        "created_at": item.created_at,
        "request_count": item.request_count,
        "error_count": item.error_count,
        "client_error_count": item.client_error_count,
        "server_error_count": item.server_error_count,
        "input_bytes": item.input_bytes,
        "output_bytes": item.output_bytes,
        "input_tokens": item.input_tokens,
        "output_tokens": item.output_tokens,
        "input_tokens_cached": item.input_tokens_cached,
        "cache_known_requests": item.cache_known_requests,
        "cache_hit_ratio": (
            item.input_tokens_cached / item.input_tokens_cache_known
            if item.input_tokens_cache_known
            else None
        ),
        "confirmed_requests": item.confirmed_requests,
        "partial_requests": item.partial_requests,
        # Deprecated alias kept for older clients; this is wall-clock
        # throughput including idle time, never generation speed.
        "output_tokens_per_second": lifetime_rate,
        "lifetime_output_tokens_per_second": lifetime_rate,
        "rolling_10s_output_tokens_per_second": rolling_rate(10),
        "rolling_60s_output_tokens_per_second": rolling_rate(60),
        "average_latency_ms": (
            item.latency_total_ms / item.request_count if item.request_count else None
        ),
        "p50_latency_ms": percentile(0.50),
        "p95_latency_ms": percentile(0.95),
        "p50_ttft_ms": percentile(0.50, ttft_samples),
        "p95_ttft_ms": percentile(0.95, ttft_samples),
        "p50_decode_tokens_per_second": percentile(0.50, decode_samples),
        "p95_decode_tokens_per_second": percentile(0.95, decode_samples),
    }


def remember_replay_payload(
    replay_payloads: OrderedDict[str, dict[str, Any]],
    request_id: str,
    *,
    model: str,
    method: str,
    path: str,
    headers: Any,
    body: Any,
) -> None:
    """Keep a bounded, memory-only capture for replay and export."""
    if not request_id:
        return
    captured_headers, redacted = _sanitize_captured_headers(headers)
    captured_body, body_truncated = _capture_body_text(body)
    if not captured_headers and captured_body is None:
        return
    replay_payloads[request_id] = {
        "id": request_id,
        "model": str(model or ""),
        "method": str(method or "POST").upper(),
        "path": str(path or "/"),
        "headers": captured_headers,
        "redacted_headers": redacted,
        "body": captured_body,
        "body_truncated": body_truncated,
    }
    replay_payloads.move_to_end(request_id)
    while len(replay_payloads) > CAPTURE_MAX_REQUESTS:
        replay_payloads.popitem(last=False)


def record_generation_request(
    requests_ring: Any,
    remember_fn: Callable[..., None],
    generation: Any,
    *,
    status: int,
    latency_ms: float,
    input_bytes: int,
    output_bytes: int,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    method: str = "",
    path: str = "",
    observation: Mapping[str, Any] | None = None,
    request_headers: Mapping[str, Any] | None = None,
    request_body: Any = None,
) -> None:
    """Consume a finalized observation, never raw pre-normalization counts.

    ``observation`` is the record produced by ``finalize_observation``.
    Unknown counts stay unknown and are not folded into committed totals.
    """
    record = dict(observation or {})
    if input_tokens is not None and record.get("input_tokens") is None:
        record["input_tokens"] = input_tokens
    if output_tokens is not None and record.get("output_tokens") is None:
        record["output_tokens"] = output_tokens
    timestamp = time.time()
    request_id = record.get("id") or uuid.uuid4().hex
    requests_ring.append(
        {
            "id": request_id,
            "completed_at": timestamp,
            "model": generation.model_id,
            "engine": generation.engine_id,
            "method": method,
            "path": path,
            "status": status,
            "latency_ms": latency_ms,
            "input_bytes": input_bytes,
            "output_bytes": output_bytes,
            "input_tokens": record.get("input_tokens"),
            "output_tokens": record.get("output_tokens"),
            "input_tokens_cached": record.get("input_tokens_cached"),
            "usage_status": record.get("usage_status"),
            "schema_version": record.get("schema_version"),
            "pid": generation.process.pid,
        }
    )
    if request_headers is not None or request_body is not None:
        remember_fn(
            request_id,
            model=generation.model_id,
            method=method,
            path=path,
            headers=request_headers,
            body=request_body,
        )
    generation.request_count += 1
    generation.error_count += int(status >= 400)
    generation.client_error_count += int(400 <= status < 500)
    generation.server_error_count += int(status >= 500)
    generation.input_bytes += max(0, input_bytes)
    generation.output_bytes += max(0, output_bytes)
    generation.latency_total_ms += max(0.0, latency_ms)
    generation.latency_samples.append(max(0.0, latency_ms))
    # Only confirmed/finalized counts are attributed to committed totals
    # and rolling windows. A retained reservation is not measured output.
    confirmed_output = record.get("output_tokens")
    if confirmed_output is not None:
        generation.output_tokens += max(0, int(confirmed_output))
        generation.output_events.append((timestamp, max(0, int(confirmed_output))))
        while len(generation.output_events) > 10000:
            generation.output_events.popleft()
    confirmed_input = record.get("input_tokens_total")
    if confirmed_input is not None:
        generation.input_tokens += max(0, int(confirmed_input))
    cached_input = record.get("input_tokens_cached")
    if confirmed_input is not None and cached_input is not None:
        generation.input_tokens_cached += max(0, int(cached_input))
        generation.input_tokens_cache_known += max(0, int(confirmed_input))
        generation.cache_known_requests += 1
    if record.get("usage_status") == "authoritative":
        generation.confirmed_requests += 1
    elif record.get("usage_status") in ("partial", "missing"):
        generation.partial_requests += 1
    ttft = record.get("ttft_ms")
    if isinstance(ttft, (int, float)) and ttft >= 0:
        generation.ttft_samples.append(float(ttft))
    decode_rate = record.get("proxy_decode_tokens_per_second")
    if isinstance(decode_rate, (int, float)) and decode_rate > 0:
        generation.decode_samples.append(float(decode_rate))


def reset_generation_stats(generations: Iterable[Any]) -> None:
    for generation in generations:
        for name in (
            "request_count",
            "error_count",
            "client_error_count",
            "server_error_count",
            "input_bytes",
            "output_bytes",
            "input_tokens",
            "output_tokens",
            "input_tokens_cached",
            "input_tokens_cache_known",
            "confirmed_requests",
            "partial_requests",
            "cache_known_requests",
            "latency_total_ms",
        ):
            setattr(generation, name, 0)
        generation.latency_samples.clear()
        generation.ttft_samples.clear()
        generation.decode_samples.clear()
        generation.output_events.clear()
        generation.stats_since = time.time()
