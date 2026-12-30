"""Proxy-owned admin/control routes and model load lifecycle for StudioDataPlane."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any
from urllib.parse import unquote

from thoth_gateway.dataplane.cors import cors_headers
from thoth_gateway.dataplane.http_helpers import (
    BodyTooLarge,
    _json_body,
    _json_response,
    _read_body,
)


async def handle_admin_route(
    dp: Any,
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
    if await dp._compat_route(send, receive, scope, method, path, origin):
        return True
    if path in ("/v1/models", "/models") and method == "GET":
        payload = dp._catalog_payload(scope.get("studio.identity") or {})
        if payload is None:
            return False
        await _json_response(send, 200, payload, origin=origin)
        return True

    def visible_running():
        identity = scope.get("studio.identity") or {}
        allowed = identity.get("models") or []
        return [
            row
            for row in dp.registry.snapshot()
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
            for row in dp.registry.snapshot()
            if row.get("model")
        }
        models_summary: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for row in dp._permitted_catalog(identity):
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
        async for item in dp.registry.activities.subscribe(after):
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
            send, 200, {"generations": dp.registry.snapshot()}, origin=origin
        )
        return True
    if path.startswith("/api/models/") and path.endswith("/logs"):
        model_id = path[len("/api/models/") : -len("/logs")].strip("/")
        generation = dp.registry.active(model_id)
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
        return await dp._handle_runtime_config(send, scope, raw_model_id, origin)
    if path == "/api/runtime/hud" and method == "GET":
        from thoth_gateway.dataplane.stream_guards import compute_context_slot_metrics

        catalog_by_id = {
            str(item.get("id") or ""): item
            for item in dp._permitted_catalog(scope.get("studio.identity") or {})
            if item.get("id")
        }
        gen_fn = getattr(dp.registry, "generation", None)
        active_fn = getattr(dp.registry, "active", None)
        active_models = []
        for row in visible_running():
            mid = str(row.get("model") or "")
            gpu_target = (
                dp.registry.get_active_gpu_target(mid)
                if hasattr(dp.registry, "get_active_gpu_target")
                else None
            )
            gen = (
                gen_fn(mid)
                if callable(gen_fn)
                else (active_fn(mid) if callable(active_fn) else None)
            )
            gen_argv = getattr(gen, "launched_argv", None) if gen is not None else None
            slot_info = compute_context_slot_metrics(argv=gen_argv, row=catalog_by_id.get(mid))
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
                    **(
                        {"ctx_size": slot_info["ctx_size"]}
                        if slot_info["ctx_size"] is not None
                        else {}
                    ),
                    **(
                        {"parallel": slot_info["parallel"]}
                        if slot_info["parallel"] is not None
                        else {}
                    ),
                    **(
                        {"ctx_per_slot": slot_info["ctx_per_slot"]}
                        if slot_info["ctx_per_slot"] is not None
                        else {}
                    ),
                    **(
                        {"max_output_tokens": slot_info["max_output_tokens"]}
                        if slot_info["max_output_tokens"] is not None
                        else {}
                    ),
                }
            )
        cooldowns = (
            dp.registry.cooldown_status()
            if hasattr(dp.registry, "cooldown_status")
            else []
        )
        vram_obj = getattr(dp.registry, "vram", None)
        vram_payload: dict[str, Any] = {"devices": []}
        if vram_obj is not None and hasattr(vram_obj, "snapshot"):
            refresh_probe = getattr(vram_obj, "refresh_probe", None)
            if callable(refresh_probe):
                await refresh_probe()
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
        return await dp._handle_model_load(send, receive, model, origin)
    if path.startswith("/api/models/") and (path.endswith("/load") or path.endswith("/start")):
        if method != "POST":
            return False
        suffix = "/load" if path.endswith("/load") else "/start"
        model = unquote(path[len("/api/models/") : -len(suffix)]).strip("/")
        if not model:
            return False
        return await dp._handle_model_load(send, receive, model, origin)
    if path == "/api/models/unload" or path == "/unload":
        stopped = 0
        for item in list(dp.registry.snapshot()):
            stopped += int(await dp.registry.stop(str(item.get("model") or "")))
        await _json_response(send, 200, {"stopped": stopped}, origin=origin)
        return True
    if path.startswith("/api/models/unload/"):
        model = unquote(path[len("/api/models/unload/") :])
        resolved = dp.resolve_model(model)
        target = resolved.model_id if resolved else model
        if not await dp.registry.stop(target):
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
        resolved = dp.resolve_model(model)
        target = resolved.model_id if resolved else model
        stopped = bool(await dp.registry.stop(target))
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


async def handle_model_load(
    dp: Any,
    send: Callable,
    receive: Callable,
    model: str,
    origin: str,
) -> bool:
    """Resolve, optionally override target GPU/TTL, and acquire a model generation."""
    resolved = dp.resolve_model(model)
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
    if target_gpu_raw is not None and hasattr(dp.registry, "set_gpu_override"):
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
        dp.registry.set_gpu_override(resolved.model_id, target_gpu)
        current_gpu = (
            dp.registry.get_active_gpu_target(resolved.model_id)
            if hasattr(dp.registry, "get_active_gpu_target")
            else None
        )
        if (
            target_gpu is not None
            and dp.registry.active(resolved.model_id) is not None
            and current_gpu != target_gpu
        ):
            await dp.registry.stop(resolved.model_id)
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
        for item in list(dp.registry.snapshot()):
            other = str(item.get("model") or "")
            if other and other != resolved.model_id:
                await dp.registry.stop(other)
    try:
        generation = await dp.registry.acquire(resolved.model_id)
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
            if ttl_override > 0 and hasattr(dp.registry, "_ensure_reaper"):
                dp.registry._ensure_reaper()
        pid = getattr(getattr(generation, "process", None), "pid", None)
        ttl = getattr(generation, "ttl_seconds", None)
    finally:
        dp.registry.release(generation)
    active_gpu = (
        dp.registry.get_active_gpu_target(resolved.model_id)
        if hasattr(dp.registry, "get_active_gpu_target")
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
