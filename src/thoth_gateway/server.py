"""Unified single-port FastAPI + ASGI gateway server for thoth-gateway."""
from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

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

    if extra_setup is not None:
        extra_setup(app)

    if proc_registry is not None and hasattr(proc_registry, "shutdown"):
        @app.on_event("shutdown")
        async def _shutdown_registry() -> None:
            await proc_registry.shutdown()

    if dataplane is not None:
        app.mount("/", dataplane)

    return app
