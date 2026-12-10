"""Unified single-port FastAPI + ASGI gateway server for thoth-gateway."""
from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from thoth_gateway import __version__
from thoth_gateway.auth import KeyStore
from thoth_gateway.dataplane.dataplane import StudioDataPlane
from thoth_gateway.dataplane.registry import ProcessRegistry


def create_gateway_app(
    *,
    registry: Optional[ProcessRegistry] = None,
    dataplane: Optional[StudioDataPlane] = None,
    key_store: Optional[KeyStore] = None,
    extra_setup: Optional[Callable[[FastAPI], None]] = None,
) -> FastAPI:
    """Build the unified single-port FastAPI application."""
    app = FastAPI(title="thoth-gateway", version=__version__)
    keys = key_store or KeyStore()
    proc_registry = registry
    metrics_state = {"requests_total": 0, "requests_inflight": 0}

    @app.middleware("http")
    async def _track_requests(request: Request, call_next: Callable[..., Any]) -> Any:
        metrics_state["requests_total"] += 1
        metrics_state["requests_inflight"] += 1
        try:
            return await call_next(request)
        finally:
            metrics_state["requests_inflight"] = max(0, metrics_state["requests_inflight"] - 1)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "gateway": "thoth-gateway",
            "version": __version__,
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
        return {"online": True, "gateway": "thoth-gateway", "running": running}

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

    if extra_setup is not None:
        extra_setup(app)

    if proc_registry is not None and (hasattr(proc_registry, "shutdown") or hasattr(proc_registry, "stop_all")):
        @app.on_event("shutdown")
        async def _shutdown_registry() -> None:
            if hasattr(proc_registry, "shutdown"):
                await proc_registry.shutdown()
            elif hasattr(proc_registry, "stop_all"):
                await proc_registry.stop_all()

    if dataplane is not None:
        app.mount("/", dataplane)

    return app
