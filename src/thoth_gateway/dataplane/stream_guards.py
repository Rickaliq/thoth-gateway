"""Advisory streaming repetition detection and effective per-slot context helpers."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

_WS_RE = re.compile(r"\s+")
_MAX_CAPTURE_LINE = 262_144


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _positive_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def _extract_argv_flag(argv: Sequence[str], *flags: str) -> str | None:
    tokens = [str(tok) for tok in argv]
    for idx, tok in enumerate(tokens):
        for flag in flags:
            if tok == flag and idx + 1 < len(tokens):
                return tokens[idx + 1].strip()
            if tok.startswith(f"{flag}="):
                return tok.split("=", 1)[1].strip()
    return None


def compute_context_slot_metrics(
    *,
    argv: Sequence[str] | None = None,
    props: Mapping[str, Any] | None = None,
    slots: Sequence[Any] | None = None,
    row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute truthful ``ctx_size``, ``parallel``, ``ctx_per_slot``, and ``max_output_tokens``.

    Precedence:
    1. Launched ``argv`` (``--ctx-size``/``-c`` is total pool; ``--parallel``/``-np`` defaults to 1).
    2. Live ``/slots`` + ``/props`` (llama.cpp ``default_generation_settings.n_ctx`` is per-slot).
    3. Catalog ``row`` metadata (``context_length``, ``parallel``, ``max_output_tokens``).
    """
    ctx_size: int | None = None
    parallel: int | None = None
    ctx_per_slot: int | None = None
    source: str | None = None

    if argv:
        argv_ctx = _positive_int_or_none(_extract_argv_flag(argv, "--ctx-size", "-c"))
        argv_par = _positive_int_or_none(_extract_argv_flag(argv, "--parallel", "-np"))
        if argv_ctx is not None:
            ctx_size = argv_ctx
            parallel = argv_par if argv_par is not None else 1
            ctx_per_slot = ctx_size // parallel
            source = "argv"
        elif argv_par is not None:
            parallel = argv_par

    slot_list = list(slots) if isinstance(slots, Sequence) and not isinstance(slots, (str, bytes)) else []
    props_map = props if isinstance(props, Mapping) else {}
    default_gen = (
        props_map.get("default_generation_settings")
        if isinstance(props_map.get("default_generation_settings"), Mapping)
        else {}
    )

    if parallel is None:
        parallel = _positive_int_or_none(props_map.get("total_slots"))
    if parallel is None and slot_list:
        parallel = len(slot_list)

    if ctx_per_slot is None:
        slot_ctx = None
        if slot_list and isinstance(slot_list[0], Mapping):
            slot_ctx = _positive_int_or_none(slot_list[0].get("n_ctx"))
        prop_ctx = _positive_int_or_none(props_map.get("n_ctx")) or _positive_int_or_none(
            default_gen.get("n_ctx")
        )
        live_per_slot = slot_ctx or prop_ctx
        if live_per_slot is not None:
            ctx_per_slot = live_per_slot
            par = parallel if parallel is not None else 1
            parallel = par
            ctx_size = live_per_slot * par
            source = "live_slots" if slot_ctx is not None else "live_props"

    row_map = row if isinstance(row, Mapping) else {}
    if ctx_size is None:
        row_ctx = _positive_int_or_none(row_map.get("ctx_size")) or _positive_int_or_none(
            row_map.get("context_length")
        )
        if row_ctx is not None:
            ctx_size = row_ctx
            row_par = _positive_int_or_none(row_map.get("parallel"))
            parallel = parallel or row_par or 1
            ctx_per_slot = ctx_size // parallel
            source = "catalog"
    elif parallel is None:
        parallel = _positive_int_or_none(row_map.get("parallel")) or 1

    max_output_tokens = _positive_int_or_none(row_map.get("max_output_tokens"))
    if max_output_tokens is None:
        caps = row_map.get("capabilities")
        if isinstance(caps, Mapping):
            max_output_tokens = _positive_int_or_none(caps.get("max_output_tokens"))

    return {
        "ctx_size": ctx_size,
        "parallel": parallel,
        "ctx_per_slot": ctx_per_slot,
        "ctx_per_slot_source": source,
        "max_output_tokens": max_output_tokens,
    }


def extract_stream_deltas(payload: Mapping[str, Any]) -> tuple[str, list[tuple[int, str, str]]]:
    """Extract text (``content`` + ``reasoning_content``) and tool-call deltas from an OpenAI chunk."""
    text_parts: list[str] = []
    tool_deltas: list[tuple[int, str, str]] = []
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return "", tool_deltas
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        container = choice.get("delta") if isinstance(choice.get("delta"), Mapping) else choice.get("message")
        if not isinstance(container, Mapping):
            continue
        for key in ("reasoning_content", "content"):
            val = container.get(key)
            if isinstance(val, str) and val:
                text_parts.append(val)
        calls = container.get("tool_calls")
        if isinstance(calls, list):
            for idx, call in enumerate(calls):
                if not isinstance(call, Mapping):
                    continue
                call_idx = call.get("index")
                slot = int(call_idx) if isinstance(call_idx, int) and not isinstance(call_idx, bool) else idx
                fn = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                name = str(fn.get("name") or "")
                args = fn.get("arguments")
                arg_str = args if isinstance(args, str) else (json.dumps(args, sort_keys=True) if args is not None else "")
                tool_deltas.append((slot, name, arg_str))
    return "".join(text_parts), tool_deltas


class LoopFlagDetector:
    """Non-aborting repetition detector for streaming SSE / buffered JSON responses.

    Flags ``suspected_loop = True`` with ``reason`` and a bounded ``tail`` for
    post-hoc review without ever killing an in-flight response.
    """

    def __init__(
        self,
        *,
        sse: bool = True,
        consecutive_repeat_threshold: int = 4,
        window_repeat_threshold: int = 6,
        min_segment_chars: int = 64,
        consecutive_tool_threshold: int = 3,
        tail_chars: int = 512,
        window_size: int = 64,
    ) -> None:
        self.sse = sse
        self.consecutive_repeat_threshold = max(2, int(consecutive_repeat_threshold))
        self.window_repeat_threshold = max(3, int(window_repeat_threshold))
        self.min_segment_chars = max(16, int(min_segment_chars))
        self.consecutive_tool_threshold = max(2, int(consecutive_tool_threshold))
        self.tail_chars = max(64, int(tail_chars))
        self._window: deque[str] = deque(maxlen=max(8, int(window_size)))
        self._last_seg = ""
        self._consec_seg = 0
        self._text_buf = ""
        self._tail = ""
        self._pending_tools: dict[int, tuple[str, str]] = {}
        self._last_tool = ""
        self._consec_tool = 0
        self._sse_line = bytearray()
        self._sse_discard = False
        self._sse_frame = bytearray()
        self._sse_discard_frame = False

        self.suspected_loop = False
        self.reason: str | None = None

    @property
    def tail(self) -> str:
        return self._tail

    def _flag(self, reason: str) -> None:
        if not self.suspected_loop:
            self.suspected_loop = True
            self.reason = reason

    def _record_segment(self, raw: str) -> None:
        norm = _normalize_text(raw)
        if len(norm) < self.min_segment_chars:
            return
        if norm == self._last_seg:
            self._consec_seg += 1
        else:
            self._last_seg = norm
            self._consec_seg = 1
        if self._consec_seg >= self.consecutive_repeat_threshold:
            self._flag("consecutive_repeated_segment")
        self._window.append(norm)
        if self._window.count(norm) >= self.window_repeat_threshold:
            self._flag("windowed_repeated_segment")

    def _feed_text(self, text: str) -> None:
        if not text:
            return
        self._tail = (self._tail + text)[-self.tail_chars :]
        self._text_buf += text
        while "\n" in self._text_buf:
            line, self._text_buf = self._text_buf.split("\n", 1)
            self._record_segment(line)
        # Handle long single-line loops by slicing fixed min_segment_chars windows.
        while len(self._text_buf) >= self.min_segment_chars * 2:
            seg = self._text_buf[: self.min_segment_chars]
            self._text_buf = self._text_buf[self.min_segment_chars :]
            self._record_segment(seg)

    def _flush_pending_tools(self) -> None:
        for slot in sorted(self._pending_tools):
            name, args = self._pending_tools[slot]
            sig = f"{name}|{_normalize_text(args)}"
            if not name and not args.strip():
                continue
            if sig == self._last_tool:
                self._consec_tool += 1
            else:
                self._last_tool = sig
                self._consec_tool = 1
            if self._consec_tool >= self.consecutive_tool_threshold:
                self._flag("consecutive_repeated_tool_call")
        self._pending_tools.clear()

    def _feed_tool_deltas(self, tool_deltas: list[tuple[int, str, str]]) -> None:
        for slot, name, arg_str in tool_deltas:
            if slot in self._pending_tools and name and self._pending_tools[slot][0]:
                # A new tool call reused the same slot index.
                self._flush_pending_tools()
            cur_name, cur_args = self._pending_tools.get(slot, ("", ""))
            if name:
                cur_name = name
            if arg_str:
                cur_args = (cur_args + arg_str)[:4096]
            self._pending_tools[slot] = (cur_name, cur_args)

    def _handle_payload(self, payload: Any) -> None:
        if not isinstance(payload, Mapping):
            return
        text, tool_deltas = extract_stream_deltas(payload)
        if text:
            self._feed_text(text)
        if tool_deltas:
            self._feed_tool_deltas(tool_deltas)
        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, Mapping) and choice.get("finish_reason") in (
                    "stop",
                    "tool_calls",
                    "length",
                ):
                    self._flush_pending_tools()

    def _handle_sse_line(self, line: bytes) -> None:
        line = line.rstrip(b"\r\n")
        if not line:
            if self._sse_frame and not self._sse_discard_frame:
                raw = bytes(self._sse_frame).strip()
                if raw == b"[DONE]":
                    self._flush_pending_tools()
                else:
                    try:
                        self._handle_payload(json.loads(raw))
                    except (ValueError, UnicodeDecodeError):
                        pass
            self._sse_frame.clear()
            self._sse_discard_frame = False
        elif line.startswith(b"data:") and not self._sse_discard_frame:
            data = line[5:].lstrip(b" ")
            if len(self._sse_frame) + len(data) + 1 > _MAX_CAPTURE_LINE:
                self._sse_frame.clear()
                self._sse_discard_frame = True
            else:
                if self._sse_frame:
                    self._sse_frame.extend(b"\n")
                self._sse_frame.extend(data)

    def feed(self, chunk: bytes) -> None:
        if not self.sse or not chunk:
            return
        for part in chunk.splitlines(keepends=True):
            if not self._sse_discard:
                if len(self._sse_line) + len(part) <= _MAX_CAPTURE_LINE:
                    self._sse_line.extend(part)
                else:
                    self._sse_line.clear()
                    self._sse_discard = True
                    self._sse_discard_frame = True
            if part.endswith(b"\n"):
                if not self._sse_discard:
                    self._handle_sse_line(bytes(self._sse_line))
                self._sse_line.clear()
                self._sse_discard = False

    def feed_buffered_json(self, body: bytes) -> None:
        """Scan a bounded buffered JSON body for repetition signals."""
        if not body or len(body) > 2 * 1024 * 1024:
            return
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return
        self._handle_payload(payload)
        self.finish()

    def finish(self) -> None:
        if self.sse:
            if self._sse_line and not self._sse_discard:
                self._handle_sse_line(bytes(self._sse_line))
            self._sse_line.clear()
            self._handle_sse_line(b"")
        if self._text_buf:
            self._record_segment(self._text_buf)
            self._text_buf = ""
        self._flush_pending_tools()

    def meta(self) -> dict[str, Any]:
        return {
            "suspected_loop": bool(self.suspected_loop),
            **({"suspected_loop_reason": self.reason} if self.reason else {}),
            **({"suspected_loop_tail": self._tail} if self.suspected_loop and self._tail else {}),
        }
