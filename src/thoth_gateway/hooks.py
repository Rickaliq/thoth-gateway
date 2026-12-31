"""Generic, open-source turn hook pipeline for thoth-gateway."""
from __future__ import annotations

import asyncio
import copy
import json
import shlex
from collections.abc import AsyncIterator
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
import yaml
from pydantic import BaseModel, Field, model_validator

if TYPE_CHECKING:
    from thoth_gateway.layers import LayerSettings

LAST_HARNESS_EVENTS: ContextVar[dict[str, Any] | None] = ContextVar(
    "thoth_last_harness_events",
    default=None,
)


def _record_harness_event(key: str, value: Any = 1, *, increment: bool = True) -> None:
    """Record a bounded harness friction/intervention count for the active request."""
    bucket = LAST_HARNESS_EVENTS.get()
    if bucket is None:
        return
    if increment and isinstance(value, (int, float)):
        bucket[key] = int(bucket.get(key) or 0) + int(value)
    else:
        bucket[key] = value


class HookConfig(BaseModel):
    """Configuration for a single HTTP or subprocess hook."""

    type: Literal["http", "subprocess"] = "http"
    url: str | None = None
    command: str | list[str] | None = None
    timeout_ms: int = 5000
    fail_closed: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    only_when_tools: bool = False
    only_when_session_meta: bool = False


class TurnHooksConfig(BaseModel):
    """Configuration for the turn hook pipeline (loadable from YAML or dict)."""

    enabled: bool = True
    static_instructions: list[str] = Field(default_factory=list)
    pre_turn_hooks: list[HookConfig] = Field(default_factory=list)
    on_tool_calls: list[HookConfig] = Field(default_factory=list)
    post_turn_hooks: list[HookConfig] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "post_llm_tool_hooks" in data and "on_tool_calls" not in data:
                data["on_tool_calls"] = data.pop("post_llm_tool_hooks")
            if isinstance(data.get("static_instructions"), str):
                data["static_instructions"] = [data["static_instructions"]]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TurnHooksConfig:
        """Load TurnHooksConfig from a dictionary."""
        return cls.model_validate(data or {})

    @classmethod
    def from_yaml(cls, path: str | Path) -> TurnHooksConfig:
        """Load TurnHooksConfig from a YAML file (reads `hooks:` section if present)."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and "hooks" in raw and isinstance(raw["hooks"], dict):
            raw = raw["hooks"]
        return cls.from_dict(raw if isinstance(raw, dict) else {})


def _resolve_static_instructions(items: list[str]) -> str:
    """Resolve static instruction strings or file paths into a single prefix."""
    parts: list[str] = []
    for item in items:
        if not item:
            continue
        p = Path(item)
        try:
            if p.is_file():
                text = p.read_text(encoding="utf-8").strip()
                if text:
                    parts.append(text)
                continue
        except OSError:
            pass
        parts.append(str(item).strip())
    return "\n\n".join(p for p in parts if p)


def _block_response(reason: str) -> dict[str, Any]:
    """Build an OpenAI-compatible early-block response."""
    return {
        "id": "chatcmpl-hook-blocked",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"[Request blocked: {reason}]",
                },
                "finish_reason": "stop",
            }
        ],
    }


def _extract_model_meta(
    *,
    payload: dict[str, Any] | None = None,
    response: dict[str, Any] | None = None,
    model_meta: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Normalize model/hardware/session metadata forwarded to turn hooks."""
    meta: dict[str, str] = {}
    if isinstance(model_meta, dict):
        for key in ("model_id", "hardware_profile", "conversation_id", "work_unit_id"):
            val = str(model_meta.get(key) or "").strip()
            if val:
                meta[key] = val
    if "model_id" not in meta:
        for src in (payload, response):
            if isinstance(src, dict) and src.get("model"):
                meta["model_id"] = str(src["model"]).strip()
                break
    if "hardware_profile" not in meta and isinstance(payload, dict):
        hw = payload.get("hardware_profile")
        if not hw and isinstance(payload.get("metadata"), dict):
            hw = payload["metadata"].get("hardware_profile")
        if hw:
            meta["hardware_profile"] = str(hw).strip()
    if "conversation_id" not in meta and isinstance(payload, dict):
        cid = payload.get("conversation_id")
        if not cid and isinstance(payload.get("metadata"), dict):
            cid = payload["metadata"].get("conversation_id")
        if cid:
            meta["conversation_id"] = str(cid).strip()
    if "work_unit_id" not in meta and isinstance(payload, dict):
        wu = payload.get("work_unit_id")
        if not wu and isinstance(payload.get("metadata"), dict):
            wu = payload["metadata"].get("work_unit_id")
        if wu:
            meta["work_unit_id"] = str(wu).strip()
    return meta


class TurnHookPipeline:
    """Executes static prefix injection, pre-turn hooks, tool-call hooks, and post-turn hooks."""

    def __init__(
        self,
        config: TurnHooksConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._http_client = http_client
        self._owns_http_client = False
        self._post_turn_tasks: set[asyncio.Task[Any]] = set()
        self._static_prefix = _resolve_static_instructions(config.static_instructions)

    def _ensure_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
            self._owns_http_client = True
        return self._http_client

    async def close(self, *, drain_timeout: float = 5.0) -> None:
        """Drain pending post-turn tasks and close any owned HTTP client."""
        if self._post_turn_tasks:
            pending = list(self._post_turn_tasks)
            _, still_pending = await asyncio.wait(pending, timeout=max(0.1, drain_timeout))
            for task in still_pending:
                task.cancel()
            if still_pending:
                await asyncio.gather(*still_pending, return_exceptions=True)
            self._post_turn_tasks.clear()
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
            self._owns_http_client = False

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    async def _invoke_hook(self, hook: HookConfig, payload: dict[str, Any]) -> dict[str, Any]:
        """Invoke a single HTTP or subprocess hook and return its parsed JSON dict."""
        timeout_s = max(0.05, hook.timeout_ms / 1000.0)
        if hook.type == "http":
            if not hook.url:
                raise ValueError("HTTP hook requires 'url'")
            client = self._ensure_http_client()
            resp = await client.post(
                hook.url, json=payload, headers=hook.headers, timeout=timeout_s
            )
            resp.raise_for_status()
            return resp.json()

        # subprocess
        if not hook.command:
            raise ValueError("Subprocess hook requires 'command'")
        cmd = shlex.split(hook.command) if isinstance(hook.command, str) else list(hook.command)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_bytes = json.dumps(payload).encode("utf-8")
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise TimeoutError(f"Subprocess hook timed out after {hook.timeout_ms}ms") from exc
        if proc.returncode != 0:
            raise RuntimeError(
                f"Subprocess hook exited with {proc.returncode}: {stderr.decode('utf-8', errors='replace')}"
            )
        text = stdout.decode("utf-8", errors="replace").strip()
        return json.loads(text) if text else {}

    def _inject_prefix_and_suffix(
        self, payload: dict[str, Any], prefix: str, suffixes: list[str]
    ) -> dict[str, Any]:
        """Inject static prefix at top of system message and dynamic suffixes at end."""
        suffix_block = "\n\n".join(s for s in suffixes if s)
        if not prefix and not suffix_block:
            return payload
        out = copy.deepcopy(payload)
        messages = list(out.get("messages") or [])

        sys_idx = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
        if prefix:
            if sys_idx is not None:
                existing = str(messages[sys_idx].get("content") or "")
                messages[sys_idx]["content"] = f"{prefix}\n\n{existing}" if existing else prefix
            else:
                messages.insert(0, {"role": "system", "content": prefix})
                sys_idx = 0

        if suffix_block:
            if sys_idx is not None:
                existing = str(messages[sys_idx].get("content") or "")
                messages[sys_idx]["content"] = f"{existing}\n\n{suffix_block}" if existing else suffix_block
            else:
                user_idx = next(
                    (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
                    None,
                )
                if user_idx is not None:
                    existing = str(messages[user_idx].get("content") or "")
                    messages[user_idx]["content"] = (
                        f"{existing}\n\n{suffix_block}" if existing else suffix_block
                    )
                else:
                    messages.append({"role": "system", "content": suffix_block})

        out["messages"] = messages
        return out

    async def on_request(
        self,
        payload: dict[str, Any],
        effective_settings: LayerSettings | None = None,
        model_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Run static prefix injection and pre-turn hooks.

        Returns (modified_payload, early_block_response_or_None).
        """
        if effective_settings is not None:
            if not effective_settings.hooks_enabled:
                return payload, None
            run_static = effective_settings.static_instructions
            run_pre = effective_settings.pre_turn_hooks
        else:
            if not self.enabled:
                return payload, None
            run_static = True
            run_pre = True

        suffixes: list[str] = []
        prefix = self._static_prefix if run_static else ""
        current_payload = self._inject_prefix_and_suffix(payload, prefix, [])
        meta = _extract_model_meta(payload=current_payload, model_meta=model_meta)

        if run_pre:
            has_tools = bool(current_payload.get("tools"))
            for hook in self.config.pre_turn_hooks:
                if hook.only_when_tools and not has_tools:
                    continue
                try:
                    res = await self._invoke_hook(
                        hook, {"payload": current_payload, **meta}
                    )
                except Exception as exc:
                    if hook.fail_closed:
                        return current_payload, _block_response(f"pre-turn hook error: {exc}")
                    continue
                if res.get("block"):
                    _record_harness_event("pre_turn_blocks", 1)
                    return current_payload, _block_response(
                        str(res.get("reason") or "blocked by pre-turn hook")
                    )
                if isinstance(res.get("stripped_tools"), list) and res["stripped_tools"]:
                    _record_harness_event("tools_stripped", len(res["stripped_tools"]))
                if res.get("surface_mode"):
                    _record_harness_event("surface_mode", str(res["surface_mode"]), increment=False)
                if isinstance(res.get("projected_tools"), list):
                    current_payload = copy.deepcopy(current_payload)
                    current_payload["tools"] = res["projected_tools"]
                if res.get("inject_suffix"):
                    suffixes.append(str(res["inject_suffix"]))

        if suffixes:
            current_payload = self._inject_prefix_and_suffix(current_payload, "", suffixes)

        return current_payload, None

    async def _evaluate_tool_calls(
        self, tool_calls: list[dict[str, Any]], context: dict[str, Any]
    ) -> tuple[str, list[dict[str, Any]], str | None]:
        """Run on_tool_calls hooks. Returns (decision, tool_calls, reason)."""
        current = copy.deepcopy(tool_calls)
        for hook in self.config.on_tool_calls:
            try:
                res = await self._invoke_hook(hook, {"tool_calls": current, **context})
            except Exception as exc:
                if hook.fail_closed:
                    return "deny", [], f"tool hook error: {exc}"
                continue
            decision = str(res.get("decision") or "allow").lower()
            if decision == "deny":
                err_cls = str(res.get("error_class") or "").strip().lower()
                if err_cls == "malformed_json":
                    _record_harness_event("malformed_json", 1)
                else:
                    _record_harness_event("policy_denials", 1)
                return "deny", [], str(res.get("reason") or "tool call denied by hook")
            if decision == "rewrite" and isinstance(res.get("tool_calls"), list):
                repairs = res.get("repairs")
                _record_harness_event("coerced_arg", len(repairs) if isinstance(repairs, list) and repairs else 1)
                if res.get("truncated"):
                    _record_harness_event("output_truncated", 1)
                current = res["tool_calls"]
        return "allow", current, None

    def _fire_post_turn(
        self,
        data: dict[str, Any],
        *,
        has_session_meta: bool = True,
        is_truncated: bool = False,
    ) -> None:
        """Schedule post-turn hooks asynchronously without blocking, retaining task refs."""
        if not self.config.post_turn_hooks:
            return
        for hook in self.config.post_turn_hooks:
            if hook.only_when_session_meta and not has_session_meta and not is_truncated:
                continue
            task = asyncio.create_task(self._safe_post_turn(hook, data))
            self._post_turn_tasks.add(task)
            task.add_done_callback(self._post_turn_tasks.discard)

    async def _safe_post_turn(self, hook: HookConfig, data: dict[str, Any]) -> None:
        try:
            await self._invoke_hook(hook, data)
        except Exception:
            pass

    async def on_response(
        self,
        response_data: dict[str, Any],
        effective_settings: LayerSettings | None = None,
        model_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Inspect non-streaming LLM response, apply on_tool_calls hooks, and fire post_turn_hooks."""
        if effective_settings is not None:
            if not effective_settings.hooks_enabled:
                return response_data
            run_tool_calls = effective_settings.on_tool_calls
            run_post_turn = effective_settings.post_turn_hooks
        else:
            if not self.enabled:
                return response_data
            run_tool_calls = True
            run_post_turn = True

        choices = response_data.get("choices") or []
        out = response_data
        meta = _extract_model_meta(response=out, model_meta=model_meta)
        if run_tool_calls and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls and self.config.on_tool_calls:
                decision, updated_calls, reason = await self._evaluate_tool_calls(
                    tool_calls, {"response": out, **meta}
                )
                out = copy.deepcopy(response_data)
                choices = out.get("choices") or []
                msg = choices[0].get("message") or {}
                if decision == "deny":
                    msg.pop("tool_calls", None)
                    existing_content = str(msg.get("content") or "").strip()
                    denial_note = f"[Tool call denied: {reason}]"
                    msg["content"] = f"{existing_content}\n{denial_note}".strip()
                    choices[0]["finish_reason"] = "stop"
                else:
                    msg["tool_calls"] = updated_calls

        if choices and isinstance(choices[0], dict):
            if str(choices[0].get("finish_reason") or "").strip().lower() == "length":
                _record_harness_event("output_truncated", 1)
        if run_post_turn:
            has_session_meta = bool(meta.get("conversation_id") or meta.get("work_unit_id"))
            is_truncated = bool(
                choices
                and isinstance(choices[0], dict)
                and str(choices[0].get("finish_reason") or "").strip().lower() == "length"
            )
            self._fire_post_turn(
                {"response": out, **meta},
                has_session_meta=has_session_meta,
                is_truncated=is_truncated,
            )
        return out

    async def stream_with_hooks(
        self,
        sse_lines: AsyncIterator[bytes],
        effective_settings: LayerSettings | None = None,
        model_meta: dict[str, Any] | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream delta.content immediately; buffer delta.tool_calls until finish_reason."""
        if effective_settings is not None:
            active = effective_settings.hooks_enabled and (
                effective_settings.on_tool_calls or effective_settings.post_turn_hooks
            )
            run_tool_calls = effective_settings.on_tool_calls
            run_post_turn = effective_settings.post_turn_hooks
        else:
            active = self.enabled
            run_tool_calls = True
            run_post_turn = True

        if not active:
            async for line in sse_lines:
                yield line
            return

        buffered_tool_calls: dict[int, dict[str, Any]] = {}
        last_meta: dict[str, Any] = {}
        stream_truncated = False
        stream_model_meta = _extract_model_meta(model_meta=model_meta)

        async for raw_line in sse_lines:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.startswith("data: "):
                yield raw_line
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                if run_post_turn:
                    merged_meta = _extract_model_meta(
                        response=last_meta, model_meta=stream_model_meta
                    )
                    has_session_meta = bool(
                        merged_meta.get("conversation_id") or merged_meta.get("work_unit_id")
                    )
                    self._fire_post_turn(
                        {"stream_completed": True, **merged_meta},
                        has_session_meta=has_session_meta,
                        is_truncated=stream_truncated,
                    )
                harness_events = LAST_HARNESS_EVENTS.get()
                if harness_events:
                    ev_line = (
                        b"data: "
                        + json.dumps(
                            {"thoth_meta": {"harness_events": dict(harness_events)}},
                            separators=(",", ":"),
                            sort_keys=True,
                        ).encode("utf-8")
                        + b"\n\n"
                    )
                    yield ev_line
                yield raw_line
                continue
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                yield raw_line
                continue

            last_meta = {k: chunk[k] for k in ("id", "object", "created", "model") if k in chunk}
            choices = chunk.get("choices") or []
            if not choices:
                yield raw_line
                continue

            choice = choices[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")
            if str(finish_reason or "").strip().lower() == "length":
                stream_truncated = True
                _record_harness_event("output_truncated", 1)

            if run_tool_calls and self.config.on_tool_calls and delta.get("tool_calls"):
                for tc in delta["tool_calls"]:
                    idx = int(tc.get("index", 0))
                    entry = buffered_tool_calls.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    if tc.get("type"):
                        entry["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]

                # Emit any content in the same delta immediately, stripping tool_calls
                if delta.get("content") is not None:
                    stripped = copy.deepcopy(chunk)
                    stripped["choices"][0]["delta"].pop("tool_calls", None)
                    yield f"data: {json.dumps(stripped)}\n\n".encode()
                continue

            if finish_reason is not None and buffered_tool_calls:
                assembled = [buffered_tool_calls[k] for k in sorted(buffered_tool_calls)]
                buffered_tool_calls.clear()
                merged_meta = _extract_model_meta(
                    response=last_meta, model_meta=stream_model_meta
                )
                decision, updated_calls, reason = await self._evaluate_tool_calls(
                    assembled, {"stream": True, **merged_meta}
                )
                if decision == "deny":
                    deny_chunk = {
                        **last_meta,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": f"\n[Tool call denied: {reason}]"},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(deny_chunk)}\n\n".encode()
                    stop_chunk = {
                        **last_meta,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(stop_chunk)}\n\n".encode()
                else:
                    tc_delta = [
                        {"index": i, **tc} for i, tc in enumerate(updated_calls)
                    ]
                    tc_chunk = {
                        **last_meta,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": tc_delta},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(tc_chunk)}\n\n".encode()
                    yield raw_line
                continue

            yield raw_line
