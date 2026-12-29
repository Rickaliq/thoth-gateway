"""Unified single-port FastAPI + ASGI gateway server for thoth-gateway."""
from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse

from thoth_gateway import __version__
from thoth_gateway.auth import KeyStore
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import ProcessRegistry, RegistryError
from thoth_gateway.hooks import TurnHookPipeline
from thoth_gateway.interceptor import register_hook_interceptor
from thoth_gateway.layers import LAYER_NAMES, LayerController, LayerSettings
from thoth_gateway.runtime.dynamic_resolver import (
    LAST_RESOLUTION_ERROR,
    LAST_RESOLVED_PROVENANCE,
    parse_role_selector,
)

logger = logging.getLogger(__name__)


def _default_layer_controller(hook_pipeline: TurnHookPipeline | None) -> LayerController:
    hooks_enabled = bool(hook_pipeline is not None and hook_pipeline.enabled)
    cfg = hook_pipeline.config if hook_pipeline is not None else None
    defaults = LayerSettings(
        hooks_enabled=hooks_enabled,
        static_instructions=bool(hooks_enabled and cfg and cfg.static_instructions),
        pre_turn_hooks=bool(hooks_enabled and cfg and cfg.pre_turn_hooks),
        on_tool_calls=bool(hooks_enabled and cfg and cfg.on_tool_calls),
        post_turn_hooks=bool(hooks_enabled and cfg and cfg.post_turn_hooks),
        request_filters=True,
    )
    return LayerController(default_settings=defaults)


def create_gateway_app(
    *,
    registry: ProcessRegistry | None = None,
    dataplane: StudioDataPlane | None = None,
    key_store: KeyStore | None = None,
    dynamic_provider: Any = None,
    manifest_provider: Any = None,
    hook_pipeline: TurnHookPipeline | None = None,
    layer_controller: LayerController | None = None,
    extra_setup: Callable[[FastAPI], None] | None = None,
) -> FastAPI:
    """Build the unified single-port FastAPI application."""
    proc_registry = registry

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if proc_registry is not None and hasattr(proc_registry, "reconcile_orphans"):
            # Strict contract: NEVER auto-spawn models on gateway boot.
            # always_resident only exempts a model from idle TTL eviction
            # after an explicit load request.
            proc_registry.reconcile_orphans()
        try:
            yield
        finally:
            if proc_registry is not None and (
                hasattr(proc_registry, "close")
                or hasattr(proc_registry, "shutdown")
                or hasattr(proc_registry, "stop_all")
            ):
                if hasattr(proc_registry, "close"):
                    await proc_registry.close()
                elif hasattr(proc_registry, "shutdown"):
                    await proc_registry.shutdown()
                elif hasattr(proc_registry, "stop_all"):
                    await proc_registry.stop_all()
                if hasattr(proc_registry, "reconcile_orphans"):
                    proc_registry.reconcile_orphans()

    app = FastAPI(title="thoth-gateway", version=__version__, lifespan=_lifespan)
    keys = key_store or KeyStore()
    controller = layer_controller or _default_layer_controller(hook_pipeline)
    app.state.layer_controller = controller
    if dataplane is not None and getattr(dataplane, "layer_controller", None) is None:
        dataplane.layer_controller = controller
    metrics_state = {"requests_total": 0, "requests_inflight": 0}

    class _TrackRequestsMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.asgi_app = asgi_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.asgi_app(scope, receive, send)
                return

            path = str(scope.get("path") or "")
            if (
                path.startswith(("/v1/", "/api/admin/", "/api/roles/", "/api/models/", "/api/keys/"))
                or path
                in (
                    "/api/proxy",
                    "/api/runtime/lanes",
                    "/api/runtime/hud",
                    "/api/keys",
                    "/api/models",
                    "/unload",
                    "/props",
                    "/slots",
                )
            ):
                req_headers = {
                    k.decode("latin-1"): v.decode("latin-1")
                    for k, v in (scope.get("headers") or [])
                }
                if not keys.verify_headers(req_headers):
                    resp = JSONResponse(
                        {"error": {"message": "Invalid or missing API key.", "type": "authentication_error"}},
                        status_code=401,
                    )
                    await resp(scope, receive, send)
                    return

            metrics_state["requests_total"] += 1
            metrics_state["requests_inflight"] += 1
            token = LAST_RESOLVED_PROVENANCE.set(None)
            err_token = LAST_RESOLUTION_ERROR.set(None)

            async def _send_wrapper(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    prov = LAST_RESOLVED_PROVENANCE.get()
                    if prov:
                        raw_headers = list(message.get("headers") or [])
                        if prov.get("resolved_model"):
                            raw_headers.append(
                                (b"x-thoth-resolved-model", str(prov["resolved_model"]).encode("latin-1", errors="replace"))
                            )
                        if prov.get("role_id"):
                            raw_headers.append(
                                (b"x-thoth-role", str(prov["role_id"]).encode("latin-1", errors="replace"))
                            )
                        if prov.get("config_sha256"):
                            raw_headers.append(
                                (b"x-thoth-config-hash", str(prov["config_sha256"]).encode("latin-1", errors="replace"))
                            )
                        if prov.get("resolution_source"):
                            raw_headers.append(
                                (b"x-thoth-resolution-source", str(prov["resolution_source"]).encode("latin-1", errors="replace"))
                            )
                        message["headers"] = raw_headers
                await send(message)

            try:
                await self.asgi_app(scope, receive, _send_wrapper)
            finally:
                LAST_RESOLUTION_ERROR.reset(err_token)
                LAST_RESOLVED_PROVENANCE.reset(token)
                metrics_state["requests_inflight"] = max(0, metrics_state["requests_inflight"] - 1)

    def _detect_git_sha() -> str:
        import subprocess
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[2]
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
            logger.debug(
                "git rev-parse returned %s for %s: %s",
                proc.returncode,
                repo_root,
                proc.stderr.strip(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Failed to detect gateway git SHA at %s: %s", repo_root, exc)
        return "unknown"

    _gateway_git_sha = _detect_git_sha()
    _gateway_started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    controller.set_harness_context(git_sha=_gateway_git_sha, hook_pipeline=hook_pipeline)
    if dataplane is not None:
        dataplane.layer_controller = controller

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "gateway": "thoth-gateway",
            "version": __version__,
            "git_sha": _gateway_git_sha,
            "started_at": _gateway_started_at,
        }

    @app.get("/api/keys")
    def list_keys() -> dict[str, Any]:
        return {"keys": keys.list_keys()}

    @app.post("/api/keys")
    def create_key(payload: dict[str, Any] | None = None) -> JSONResponse:
        name = str((payload or {}).get("name") or "default").strip() or "default"
        return JSONResponse(keys.create_key(name=name), status_code=201)

    @app.post("/api/keys/{key_id}/rotate")
    def rotate_key(key_id: str) -> JSONResponse:
        rotated = keys.rotate_key(key_id)
        if not rotated:
            return JSONResponse({"error": "Key not found"}, status_code=404)
        return JSONResponse(rotated, status_code=200)

    @app.delete("/api/keys/{key_id}")
    def delete_key(key_id: str) -> JSONResponse:
        if not keys.delete_key(key_id):
            return JSONResponse({"error": "Key not found"}, status_code=404)
        return JSONResponse({"deleted": True, "id": key_id}, status_code=200)

    @app.get("/api/proxy")
    def proxy_status() -> dict[str, Any]:
        running = []
        if hasattr(proc_registry, "snapshot"):
            running = proc_registry.snapshot()
        cooldowns = (
            proc_registry.cooldown_status()
            if hasattr(proc_registry, "cooldown_status")
            else []
        )
        return {
            "online": True,
            "gateway": "thoth-gateway",
            "running": running,
            "gpu_cooldowns": cooldowns,
        }

    @app.get("/api/runtime/lanes")
    def runtime_lanes() -> dict[str, Any]:
        running = proc_registry.snapshot() if hasattr(proc_registry, "snapshot") else []
        return {
            "ok": True,
            "dynamic_resolver_enabled": dynamic_provider is not None,
            "running": running,
        }

    def _sync_always_resident(new_resident: set[str]) -> None:
        if proc_registry is None or not hasattr(proc_registry, "set_always_resident"):
            return
        prev_resident = set(getattr(proc_registry, "_always_resident_models", set()) or ())
        for mid in prev_resident - new_resident:
            proc_registry.set_always_resident(mid, False)
        for mid in new_resident:
            proc_registry.set_always_resident(mid, True)

    @app.post("/api/admin/reload-manifest")
    def reload_manifest() -> JSONResponse:
        if manifest_provider is None:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "No reloadable manifest is configured.",
                    "code": "manifest_unavailable",
                },
                status_code=503,
            )
        try:
            res = manifest_provider.reload()
        except FileNotFoundError as exc:
            logger.warning("Manifest reload failed (file not found): %s", exc)
            return JSONResponse(
                {"ok": False, "error": str(exc), "code": "manifest_not_found"},
                status_code=503,
            )
        except Exception as exc:
            logger.exception("Manifest reload failed")
            return JSONResponse(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}", "code": "manifest_reload_failed"},
                status_code=422,
            )
        _sync_always_resident(set(res.get("always_resident_models") or ()))
        return JSONResponse(res, status_code=200)

    @app.post("/api/admin/invalidate-cache")
    def invalidate_resolver_cache() -> JSONResponse:
        payload: dict[str, Any] = {
            "ok": True,
            "roles_cleared": 0,
            "specs_cleared": 0,
            "dynamic_resolver_enabled": dynamic_provider is not None,
        }
        if dynamic_provider is not None:
            payload.update(dynamic_provider.invalidate_cache())
            payload["dynamic_resolver_enabled"] = True
        if manifest_provider is not None:
            try:
                reload_res = manifest_provider.reload()
                _sync_always_resident(set(reload_res.get("always_resident_models") or ()))
                payload["manifest_reloaded"] = True
                payload["model_count"] = reload_res.get("model_count", 0)
            except FileNotFoundError as exc:
                logger.warning("Manifest reload during invalidate-cache failed (file not found): %s", exc)
                payload["ok"] = False
                payload["manifest_reloaded"] = False
                payload["manifest_error"] = str(exc)
                payload["code"] = "manifest_not_found"
                return JSONResponse(payload, status_code=503)
            except Exception as exc:
                logger.exception("Manifest reload during invalidate-cache failed")
                payload["ok"] = False
                payload["manifest_reloaded"] = False
                payload["manifest_error"] = f"{type(exc).__name__}: {exc}"
                payload["code"] = "manifest_reload_failed"
                return JSONResponse(payload, status_code=422)
        return JSONResponse(payload, status_code=200)

    @app.post("/api/roles/{role_id}/ensure-loaded")
    async def ensure_role_loaded(role_id: str, hardware_id: str = "auto") -> JSONResponse:
        if dynamic_provider is None:
            if manifest_provider is not None:
                selector = f"role:{role_id}" if hardware_id in ("", "auto") else f"role:{role_id}@{hardware_id}"
                resolved = manifest_provider.resolve_model(selector)
                if resolved is None:
                    res_err = LAST_RESOLUTION_ERROR.get() or {}
                    status_code = int(res_err.get("status_code") or 409)
                    return JSONResponse(
                        {
                            "ok": False,
                            "error": str(
                                res_err.get("error")
                                or f"No qualified model promoted for role {role_id!r} (hardware={hardware_id!r})."
                            ),
                            "code": str(res_err.get("code") or "no_qualified_model_for_role"),
                        },
                        status_code=status_code,
                    )
                prov = LAST_RESOLVED_PROVENANCE.get() or {}
                target_model = resolved.model_id
                if proc_registry is not None and target_model:
                    try:
                        gen = await proc_registry.acquire(target_model)
                    except RegistryError as exc:
                        err_status, err_payload, err_code = RegistryError.response(exc)
                        logger.warning(
                            "ensure-loaded failed for role=%s model=%s (%s): %s",
                            role_id,
                            target_model,
                            err_code,
                            exc,
                        )
                        return JSONResponse({"ok": False, "code": err_code, **err_payload}, status_code=err_status)
                    try:
                        pass
                    finally:
                        proc_registry.release(gen)
                return JSONResponse(
                    {
                        "ok": True,
                        "role_id": prov.get("role_id") or role_id,
                        "model_id": target_model,
                        "hardware_id": prov.get("hardware_id") or hardware_id,
                        "config_sha256": prov.get("config_sha256") or (resolved.routing_revision or ""),
                        "resolution_source": prov.get("resolution_source") or "manifest",
                    },
                    status_code=200,
                )
            return JSONResponse(
                {"ok": False, "error": "Dynamic role resolver is not configured.", "code": "dynamic_resolver_disabled"},
                status_code=503,
            )
        rec = dynamic_provider.resolve_role_payload(role_id, hardware_id=hardware_id)
        if rec is None:
            res_err = LAST_RESOLUTION_ERROR.get() or {}
            status_code = int(res_err.get("status_code") or 409)
            return JSONResponse(
                {
                    "ok": False,
                    "error": str(
                        res_err.get("error")
                        or f"No qualified model promoted for role {role_id!r} (hardware={hardware_id!r})."
                    ),
                    "code": str(res_err.get("code") or "no_qualified_model_for_role"),
                },
                status_code=status_code,
            )
        target_model = str(rec.get("studio_model_id") or rec.get("model_id") or "").strip()
        if proc_registry is not None and target_model:
            try:
                gen = await proc_registry.acquire(target_model)
            except RegistryError as exc:
                err_status, err_payload, err_code = RegistryError.response(exc)
                logger.warning(
                    "ensure-loaded failed for role=%s model=%s (%s): %s",
                    role_id,
                    target_model,
                    err_code,
                    exc,
                )
                return JSONResponse({"ok": False, "code": err_code, **err_payload}, status_code=err_status)
            try:
                pass
            finally:
                proc_registry.release(gen)
        return JSONResponse(
            {
                "ok": True,
                "role_id": rec.get("canonical_role_id") or role_id,
                "model_id": target_model,
                "hardware_id": rec.get("hardware_id") or hardware_id,
                "config_sha256": rec.get("config_sha256") or "",
                "resolution_source": rec.get("resolution_source") or "control-plane",
            },
            status_code=200,
        )

    @app.post("/api/admin/validate-spec")
    async def admin_validate_spec(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            logger.debug("Invalid JSON body on /api/admin/validate-spec: %s", exc)
            return JSONResponse({"ok": False, "error": "Invalid JSON body", "code": "invalid_json"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "JSON body must be an object", "code": "invalid_json"}, status_code=400)
        launch_spec = body.get("launch_spec")
        if not isinstance(launch_spec, dict) or not launch_spec:
            return JSONResponse(
                {"ok": False, "error": "launch_spec object is required.", "code": "missing_launch_spec"},
                status_code=400,
            )
        model_id = str(
            body.get("studio_model_id")
            or body.get("model_id")
            or launch_spec.get("model_id")
            or ""
        ).strip()
        if not model_id:
            return JSONResponse(
                {"ok": False, "error": "model_id is required.", "code": "missing_model_id"},
                status_code=400,
            )
        if not str(launch_spec.get("executable") or "").strip() or not isinstance(launch_spec.get("argv"), list):
            return JSONResponse(
                {"ok": False, "error": "launch_spec must include executable and argv list.", "code": "invalid_launch_spec"},
                status_code=400,
            )
        hw_id = str(body.get("hardware_id") or launch_spec.get("hardware_id") or "").strip()
        if not hw_id or hw_id.lower() == "auto":
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Explicit hardware_id is required in launch_spec or request body.",
                    "code": "missing_hardware_id",
                },
                status_code=422,
            )
        warnings: list[str] = []
        if not (body.get("sampling_defaults") or launch_spec.get("sampling_defaults")):
            warnings.append("No sampling_defaults provided; engine/request defaults will apply.")
        if not (body.get("thinking_defaults") or launch_spec.get("thinking_defaults")):
            warnings.append("No thinking_defaults provided; model default thinking behavior will apply.")
        return JSONResponse(
            {
                "ok": True,
                "model_id": model_id,
                "hardware_id": hw_id,
                "config_sha256": str(body.get("config_sha256") or "").strip(),
                "warnings": warnings,
            },
            status_code=200,
        )

    @app.post("/api/admin/ensure-spec")
    async def admin_ensure_spec(request: Request) -> JSONResponse:
        if proc_registry is None:
            return JSONResponse(
                {"ok": False, "error": "ProcessRegistry is not configured.", "code": "registry_disabled"},
                status_code=503,
            )
        try:
            body = await request.json()
        except Exception as exc:
            logger.debug("Invalid JSON body on /api/admin/ensure-spec: %s", exc)
            return JSONResponse({"ok": False, "error": "Invalid JSON body", "code": "invalid_json"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "JSON body must be an object", "code": "invalid_json"}, status_code=400)
        launch_spec = body.get("launch_spec") if isinstance(body.get("launch_spec"), dict) else {}
        model_id = str(
            body.get("studio_model_id")
            or body.get("model_id")
            or launch_spec.get("model_id")
            or ""
        ).strip()
        if not model_id:
            return JSONResponse(
                {"ok": False, "error": "model_id is required.", "code": "missing_model_id"},
                status_code=400,
            )
        if not launch_spec or not str(launch_spec.get("executable") or "").strip() or not isinstance(launch_spec.get("argv"), list):
            return JSONResponse(
                {"ok": False, "error": "launch_spec must include executable and argv list.", "code": "invalid_launch_spec"},
                status_code=400,
            )
        hw_id = str(body.get("hardware_id") or launch_spec.get("hardware_id") or "").strip()
        if not hw_id or hw_id.lower() == "auto":
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Explicit hardware_id is required in launch_spec or request body.",
                    "code": "missing_hardware_id",
                },
                status_code=422,
            )
        config_sha256 = str(body.get("config_sha256") or "").strip()
        sampling_defaults = body.get("sampling_defaults") or launch_spec.get("sampling_defaults") or {}
        thinking_defaults = body.get("thinking_defaults") or launch_spec.get("thinking_defaults") or {}
        warnings: list[str] = []
        if not sampling_defaults:
            warnings.append("No sampling_defaults provided; engine/request defaults will apply.")
        if not thinking_defaults:
            warnings.append("No thinking_defaults provided; model default thinking behavior will apply.")
        try:
            gen, reloaded = await proc_registry.ensure_spec(
                model_id,
                launch_spec=launch_spec,
                config_sha256=config_sha256,
                sampling_defaults=sampling_defaults if isinstance(sampling_defaults, dict) else {},
                thinking_defaults=thinking_defaults if isinstance(thinking_defaults, dict) else {},
            )
        except Exception as exc:
            from thoth_gateway.dataplane.registry import RegistryError

            if isinstance(exc, RegistryError):
                status, body, _code = RegistryError.response(exc)
                if "ok" not in body:
                    body = {"ok": False, **body}
                return JSONResponse(body, status_code=status)
            logger.exception("ensure_spec failed for model=%s", model_id)
            return JSONResponse(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}", "code": "ensure_spec_failed"},
                status_code=500,
            )
        try:
            if bool(body.get("always_resident") or launch_spec.get("always_resident")) and hasattr(
                proc_registry, "set_always_resident"
            ):
                was_resident = (
                    proc_registry.is_always_resident(model_id)
                    if hasattr(proc_registry, "is_always_resident")
                    else False
                )
                proc_registry.set_always_resident(model_id, True)
                if not was_resident:
                    spec_overrides = getattr(proc_registry, "_spec_overrides", None)
                    if isinstance(spec_overrides, dict) and isinstance(
                        spec_overrides.get(model_id), dict
                    ):
                        spec_overrides[model_id]["granted_always_resident"] = True
        finally:
            proc_registry.release(gen)
        return JSONResponse(
            {
                "ok": True,
                "model_id": model_id,
                "hardware_id": hw_id,
                "config_sha256": config_sha256,
                "reloaded": reloaded,
                "warnings": warnings,
            },
            status_code=200,
        )

    @app.delete("/api/admin/ensure-spec/{model_id}")
    async def admin_clear_ensure_spec(model_id: str) -> JSONResponse:
        if proc_registry is None:
            return JSONResponse({"ok": True, "model_id": model_id, "cleared": False}, status_code=200)
        proc_registry.clear_spec_override(model_id)
        stop_fn = getattr(proc_registry, "stop", None)
        if callable(stop_fn):
            await stop_fn(model_id)
        vram = getattr(proc_registry, "vram", None)
        if vram is not None:
            invalidate = getattr(vram, "invalidate_probe", None)
            if callable(invalidate):
                try:
                    invalidate()
                except Exception:
                    logger.debug("Could not invalidate VRAM probe cache on ensure-spec clear", exc_info=True)
            refresh = getattr(vram, "refresh_probe", None)
            if callable(refresh):
                try:
                    await refresh(force=True)
                except Exception:
                    logger.debug("Could not refresh VRAM probe cache on ensure-spec clear", exc_info=True)
        return JSONResponse({"ok": True, "model_id": model_id, "cleared": True}, status_code=200)

    @app.post("/api/admin/workstation-envelope")
    async def admin_set_workstation_envelope(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            logger.debug("Invalid JSON body on /api/admin/workstation-envelope: %s", exc)
            return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
        if not isinstance(body, dict) or "envelope" not in body:
            return JSONResponse({"ok": False, "error": "missing_envelope"}, status_code=400)
        vram = getattr(proc_registry, "vram", None) if proc_registry is not None else None
        if vram is None:
            return JSONResponse({"ok": False, "error": "vram_admission_unavailable"}, status_code=503)
        try:
            active = vram.set_workstation_envelope(str(body["envelope"]))
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "envelope": active,
                "amd_margin_mib": vram.effective_margin_mib("amd"),
                "nvidia_margin_mib": vram.effective_margin_mib("nvidia"),
            },
            status_code=200,
        )

    @app.post("/api/admin/gpu-cooldown/clear")
    async def admin_clear_gpu_cooldown(request: Request) -> JSONResponse:
        if proc_registry is None or not hasattr(proc_registry, "clear_gpu_cooldown"):
            return JSONResponse(
                {"ok": False, "error": "ProcessRegistry cooldown control is unavailable."},
                status_code=503,
            )
        device: str | None = None
        try:
            raw = await request.body()
            if raw and raw.strip():
                body = await request.json()
                if not isinstance(body, dict):
                    return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
                if body.get("device") is not None:
                    device = str(body["device"])
        except Exception as exc:
            logger.debug("Invalid JSON body on /api/admin/gpu-cooldown/clear: %s", exc)
            return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
        cleared = proc_registry.clear_gpu_cooldown(device)
        remaining = (
            proc_registry.cooldown_status()
            if hasattr(proc_registry, "cooldown_status")
            else []
        )
        return JSONResponse(
            {"ok": True, "cleared": cleared, "gpu_cooldowns": remaining},
            status_code=200,
        )

    @app.get("/metrics")
    def prometheus_metrics() -> PlainTextResponse:
        running = proc_registry.snapshot() if hasattr(proc_registry, "snapshot") else []
        lines = [
            "# HELP thoth_gateway_info Static gateway metadata.",
            "# TYPE thoth_gateway_info gauge",
            f'thoth_gateway_info{{version="{__version__}"}} 1',
            "# HELP thoth_requests_total Total HTTP requests handled by thoth-gateway.",
            "# TYPE thoth_requests_total counter",
            f"thoth_requests_total {metrics_state['requests_total']}",
            "# HELP thoth_requests_inflight Currently active HTTP requests.",
            "# TYPE thoth_requests_inflight gauge",
            f"thoth_requests_inflight {metrics_state['requests_inflight']}",
            "# HELP thoth_models_loaded Number of currently loaded model processes.",
            "# TYPE thoth_models_loaded gauge",
            f"thoth_models_loaded {len(running)}",
            "# HELP thoth_api_keys_active Number of configured gateway API keys.",
            "# TYPE thoth_api_keys_active gauge",
            f"thoth_api_keys_active {len(keys.list_keys())}",
        ]
        idle_ttl = getattr(proc_registry, "idle_ttl", None)
        if idle_ttl is not None:
            lines.extend([
                "# HELP thoth_idle_ttl_seconds Configured idle model eviction TTL in seconds.",
                "# TYPE thoth_idle_ttl_seconds gauge",
                f"thoth_idle_ttl_seconds {float(idle_ttl)}",
            ])
        if running:
            lines.extend([
                "# HELP thoth_model_loaded Loaded model process status (1 = loaded).",
                "# TYPE thoth_model_loaded gauge",
                "# HELP thoth_model_inflight In-flight requests per loaded model.",
                "# TYPE thoth_model_inflight gauge",
            ])
            for item in running:
                mid = str(item.get("model") or item.get("model_id") or "unknown").replace('"', '\\"')
                state = str(item.get("state", "running")).replace('"', '\\"')
                inflight = int(item.get("inflight", 0) or 0)
                lines.append(f'thoth_model_loaded{{model="{mid}",state="{state}"}} 1')
                lines.append(f'thoth_model_inflight{{model="{mid}"}} {inflight}')
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")

    def _layers_payload() -> dict[str, Any]:
        state = controller.get_state()
        cfg = hook_pipeline.config if hook_pipeline is not None else None
        state["configured_hooks"] = {
            "enabled": bool(hook_pipeline is not None and hook_pipeline.enabled),
            "static_instructions": len(cfg.static_instructions) if cfg else 0,
            "pre_turn_hooks": len(cfg.pre_turn_hooks) if cfg else 0,
            "on_tool_calls": len(cfg.on_tool_calls) if cfg else 0,
            "post_turn_hooks": len(cfg.post_turn_hooks) if cfg else 0,
        }
        return state

    @app.get("/api/admin/leases")
    def get_admin_leases() -> dict[str, Any]:
        leases = proc_registry.list_leases() if proc_registry is not None and hasattr(proc_registry, "list_leases") else []
        return {"ok": True, "leases": leases}

    @app.post("/api/admin/leases/reconcile")
    def post_admin_reconcile_leases() -> dict[str, Any]:
        actions = proc_registry.reconcile_orphans() if proc_registry is not None and hasattr(proc_registry, "reconcile_orphans") else []
        return {"ok": True, "actions": actions}

    @app.get("/api/admin/layers")
    def get_admin_layers() -> dict[str, Any]:
        return _layers_payload()

    @app.put("/api/admin/layers")
    @app.post("/api/admin/layers")
    async def update_admin_layers(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception as exc:
            logger.debug("Invalid JSON body on /api/admin/layers: %s", exc)
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "JSON body must be an object"}, status_code=400)
        preset = body.get("preset")
        overrides = {k: body[k] for k in LAYER_NAMES if k in body}
        unknown = [k for k in body if k != "preset" and k not in LAYER_NAMES]
        if unknown:
            return JSONResponse(
                {"error": f"Unknown layer fields: {', '.join(unknown)}"},
                status_code=400,
            )
        try:
            controller.update(preset=preset, overrides=overrides)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse(_layers_payload(), status_code=200)

    @app.websocket("/v1/realtime")
    async def realtime_websocket_proxy(websocket: WebSocket) -> None:
        if proc_registry is None:
            await websocket.close(code=1013, reason="ProcessRegistry is not configured")
            return
        import asyncio

        import websockets

        requested_model = str(websocket.query_params.get("model") or "").strip()
        if not requested_model:
            # Prefer an active always-resident or omni model, else resolve role:omni_sensory.
            active = getattr(proc_registry, "_active", {}) or {}
            resident = getattr(proc_registry, "_always_resident_models", set()) or set()
            for candidate in (*resident, *active.keys()):
                if "omni" in candidate.lower() or "realtime" in candidate.lower() or candidate in resident:
                    requested_model = candidate
                    break
            if not requested_model:
                resolve_candidate = getattr(dataplane, "resolve_model", None) if dataplane is not None else None
                if callable(resolve_candidate):
                    try:
                        role_res = resolve_candidate("role:omni_sensory")
                        if role_res is not None and getattr(role_res, "model_id", None):
                            requested_model = str(role_res.model_id)
                    except Exception as exc:
                        logger.exception("Failed to resolve default role:omni_sensory for /v1/realtime")
                        await websocket.close(
                            code=1011,
                            reason=f"Role resolution failed: {exc}"[:120],
                        )
                        return
            if not requested_model:
                res_err = LAST_RESOLUTION_ERROR.get() or {}
                reason = str(
                    res_err.get("error") or "No model specified and no omni/realtime model active"
                )[:120]
                if res_err:
                    logger.warning("Closing /v1/realtime without model: %s", reason)
                await websocket.close(
                    code=1008,
                    reason=reason,
                )
                return

        resolved_id = requested_model
        resolve_fn = (
            getattr(dataplane, "resolve_model", None) or getattr(dataplane, "_resolve_model", None)
            if dataplane is not None
            else None
        )
        if callable(resolve_fn):
            try:
                resolved = resolve_fn(requested_model)
            except Exception as exc:
                logger.exception("Failed to resolve model %r for /v1/realtime", requested_model)
                await websocket.close(
                    code=1011,
                    reason=f"Model resolution failed: {exc}"[:120],
                )
                return
            if resolved is not None and getattr(resolved, "model_id", None):
                resolved_id = str(resolved.model_id)
            else:
                res_err = LAST_RESOLUTION_ERROR.get() or {}
                if res_err or parse_role_selector(requested_model) is not None:
                    reason = str(
                        res_err.get("error") or f"No qualified model resolved for {requested_model!r}"
                    )[:120]
                    logger.warning("Closing /v1/realtime for unresolved selector %r: %s", requested_model, reason)
                    await websocket.close(code=1008, reason=reason)
                    return

        try:
            gen = await proc_registry.acquire(resolved_id)
        except Exception as exc:
            logger.warning("Failed to acquire %s for /v1/realtime: %s", resolved_id, exc)
            await websocket.close(code=1011, reason=f"Model unavailable: {exc}"[:120])
            return

        await websocket.accept()
        query = f"?{websocket.url.query}" if websocket.url.query else ""
        upstream_url = f"ws://127.0.0.1:{gen.port}/v1/realtime{query}"
        try:
            async with websockets.connect(upstream_url, max_size=None) as upstream_ws:
                async def _client_to_upstream() -> None:
                    try:
                        while True:
                            msg = await websocket.receive()
                            msg_type = msg.get("type")
                            if msg_type == "websocket.disconnect":
                                break
                            if msg.get("text") is not None:
                                await upstream_ws.send(msg["text"])
                            elif msg.get("bytes") is not None:
                                await upstream_ws.send(msg["bytes"])
                    except WebSocketDisconnect:
                        return

                async def _upstream_to_client() -> None:
                    async for data in upstream_ws:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(str(data))

                t_c2u = asyncio.create_task(_client_to_upstream())
                t_u2c = asyncio.create_task(_upstream_to_client())
                done, pending = await asyncio.wait(
                    {t_c2u, t_u2c},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                for task in done:
                    exc = task.exception()
                    if exc is not None and not isinstance(exc, (WebSocketDisconnect, websockets.ConnectionClosed)):
                        raise exc
        except Exception as exc:
            logger.warning("Realtime websocket proxy error for %s: %s", resolved_id, exc, exc_info=True)
            try:
                await websocket.close(code=1011)
            except Exception as close_exc:
                logger.debug("Ignoring websocket close error for %s: %s", resolved_id, close_exc)
        finally:
            proc_registry.release(gen)

    register_hook_interceptor(app, hook_pipeline, layer_controller=controller)

    if extra_setup is not None:
        extra_setup(app)

    # Register request tracking last so it is outermost around _TurnHookMiddleware.
    app.add_middleware(_TrackRequestsMiddleware)

    if dataplane is not None:
        app.mount("/", dataplane)

    return app
