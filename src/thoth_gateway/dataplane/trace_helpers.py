"""Observation timing, protocol metadata, and token-budget helpers for StudioDataPlane."""

from __future__ import annotations

import json
import time

from thoth_gateway.dataplane.accounting import AdmissionError
from thoth_gateway.dataplane.http_helpers import _json_body
from thoth_gateway.dataplane.observation import (
    PROTOCOL_NATIVE_AUDIO,
    PROTOCOL_NATIVE_SGLANG,
    protocol_for_path,
)
from thoth_gateway.dataplane.usage import UsageObserver
from thoth_gateway.runtime.capabilities import SGLANG_FAMILY, VLLM_FAMILY, capabilities_for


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
