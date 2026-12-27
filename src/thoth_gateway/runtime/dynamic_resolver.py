"""Dynamic control-plane LaunchSpec & role resolver for thoth-gateway (:18380)."""
from __future__ import annotations

import contextvars
import json
import os
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from thoth_gateway.dataplane.dataplane import ResolvedModel
from thoth_gateway.runtime.launch_spec import LaunchSpec
from thoth_gateway.runtime.manifest_loader import ModelEntry, build_launch_factory

HttpGetFn = Callable[[str], tuple[int, dict[str, Any]]]
LAST_RESOLVED_PROVENANCE: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "thoth_last_resolved_provenance", default=None
)
LAST_RESOLUTION_ERROR: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "thoth_last_resolution_error", default=None
)


def _default_http_get(url: str, *, timeout_s: float = 5.0) -> tuple[int, dict[str, Any]]:
    req = Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), json.loads(raw) if raw else {}
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"ok": False, "error": raw}
        return int(exc.code), payload
    except (URLError, OSError, TimeoutError) as exc:
        raise ConnectionError(f"Control plane unreachable at {url}: {exc}") from exc


def parse_role_selector(requested: str) -> tuple[str, str] | None:
    """Parse 'role:<role_id>' or 'role:<role_id>@<hardware_id>' into (role_id, hardware_id)."""
    raw = str(requested or "").strip()
    if not raw.lower().startswith("role:"):
        return None
    body = raw.split(":", 1)[1].strip()
    if not body:
        return None
    if "@" in body:
        role_id, hw_id = body.split("@", 1)
        return role_id.strip(), (hw_id.strip() or "auto")
    return body, "auto"


class DynamicControlPlaneProvider:
    """Queries control plane (default :18381) for role resolution & compiled LaunchSpecs."""

    def __init__(
        self,
        *,
        resolver_url: str = "http://127.0.0.1:18381",
        fallback_entries: list[ModelEntry] | None = None,
        cache_ttl_s: float = 30.0,
        http_get: HttpGetFn | None = None,
    ) -> None:
        self.resolver_url = resolver_url.rstrip("/")
        self.fallback_entries = list(fallback_entries or [])
        self.cache_ttl_s = max(1.0, float(cache_ttl_s))
        self._http_get = http_get or _default_http_get
        self._lock = threading.Lock()
        self._role_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._spec_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._provenance_by_model: dict[str, dict[str, Any]] = {}
        self._fallback_by_id: dict[str, ModelEntry] = {e.id: e for e in self.fallback_entries}
        self._fallback_aliases: dict[str, str] = {}
        for e in self.fallback_entries:
            self._fallback_aliases[e.id] = e.id
            for alias in e.aliases:
                self._fallback_aliases[alias] = e.id
        self._fallback_launch = build_launch_factory(self.fallback_entries) if self.fallback_entries else None

    def invalidate_cache(self) -> dict[str, Any]:
        with self._lock:
            roles_cleared = len(self._role_cache)
            specs_cleared = len(self._spec_cache)
            self._role_cache.clear()
            self._spec_cache.clear()
        return {
            "ok": True,
            "roles_cleared": roles_cleared,
            "specs_cleared": specs_cleared,
        }

    def resolve_role_payload(self, role_id: str, *, hardware_id: str = "auto") -> dict[str, Any] | None:
        cache_key = f"{role_id}@{hardware_id}"
        now = time.monotonic()
        with self._lock:
            cached = self._role_cache.get(cache_key)
            if cached and (now - cached[0]) < self.cache_ttl_s:
                return dict(cached[1])

        url = f"{self.resolver_url}/api/roles/{quote(role_id, safe='')}/resolve?hardware_id={quote(hardware_id, safe='')}"
        try:
            status, payload = self._http_get(url)
        except ConnectionError as exc:
            LAST_RESOLUTION_ERROR.set({
                "status_code": 503,
                "code": "control_plane_unreachable",
                "error": str(exc) or f"Control plane unreachable at {self.resolver_url}.",
                "role_id": role_id,
                "hardware_id": hardware_id,
            })
            return None

        if status != 200 or not isinstance(payload, dict) or not payload.get("ok"):
            err_code = str((payload or {}).get("code") or "") if isinstance(payload, dict) else ""
            err_msg = str((payload or {}).get("error") or "") if isinstance(payload, dict) else ""
            if status == 409 or err_code == "no_qualified_model_for_role":
                LAST_RESOLUTION_ERROR.set({
                    "status_code": 409,
                    "code": err_code or "no_qualified_model_for_role",
                    "error": err_msg or f"No qualified model promoted for role {role_id!r} (hardware={hardware_id!r}).",
                    "role_id": role_id,
                    "hardware_id": hardware_id,
                })
            else:
                LAST_RESOLUTION_ERROR.set({
                    "status_code": 503,
                    "code": err_code or "control_plane_error",
                    "error": err_msg or f"Control plane returned HTTP {status} for role {role_id!r}.",
                    "role_id": role_id,
                    "hardware_id": hardware_id,
                })
            return None

        LAST_RESOLUTION_ERROR.set(None)

        record = {
            **payload,
            "resolution_source": "control-plane",
        }
        target_model = str(record.get("studio_model_id") or record.get("model_id") or "").strip()
        with self._lock:
            self._role_cache[cache_key] = (now, record)
            if target_model:
                self._spec_cache[target_model] = (now, record)
                self._provenance_by_model[target_model] = {
                    "resolved_model": target_model,
                    "role_id": str(record.get("canonical_role_id") or role_id),
                    "hardware_id": str(record.get("hardware_id") or hardware_id),
                    "config_sha256": str(record.get("config_sha256") or ""),
                    "resolution_source": "control-plane",
                }
        return record

    def _infer_fallback_hardware_id(self, model_id: str) -> str | None:
        canonical = self._fallback_aliases.get(model_id, model_id)
        entry = self._fallback_by_id.get(canonical)
        if entry is None:
            return None
        if entry.hardware_id:
            return entry.hardware_id
        cmd = [str(x) for x in (entry.cmd or [])]
        for i, tok in enumerate(cmd):
            if tok in ("--device", "-dev") and i + 1 < len(cmd):
                dev = cmd[i + 1].strip().upper()
                if dev.startswith("ROCM") or dev.startswith("HIP"):
                    return os.environ.get("THOTH_DEFAULT_ROCM_HARDWARE_ID", "amd_hip")
                if dev.startswith("CUDA"):
                    return os.environ.get("THOTH_DEFAULT_CUDA_HARDWARE_ID", "nvidia_cuda")
                if dev.startswith("VULKAN"):
                    return os.environ.get("THOTH_DEFAULT_VULKAN_HARDWARE_ID", "amd_vulkan")
        return None

    def resolve_model_payload(self, model_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            cached = self._spec_cache.get(model_id)
            if cached and (now - cached[0]) < self.cache_ttl_s:
                return dict(cached[1])

        hw_id = self._infer_fallback_hardware_id(model_id)
        if not hw_id:
            return None
        url = f"{self.resolver_url}/api/launch-spec/{quote(model_id, safe='')}?hardware_id={quote(hw_id, safe='')}"
        try:
            status, payload = self._http_get(url)
        except ConnectionError:
            return None

        if status != 200 or not isinstance(payload, dict) or not payload.get("ok"):
            return None

        record = {
            **payload,
            "resolution_source": "control-plane",
        }
        target_model = str(record.get("studio_model_id") or record.get("model_id") or model_id).strip()
        with self._lock:
            self._spec_cache[model_id] = (now, record)
            self._spec_cache[target_model] = (now, record)
            self._provenance_by_model[target_model] = {
                "resolved_model": target_model,
                "role_id": str(record.get("canonical_role_id") or record.get("role_id") or ""),
                "hardware_id": str(record.get("hardware_id") or ""),
                "config_sha256": str(record.get("config_sha256") or ""),
                "resolution_source": "control-plane",
            }
        return record

    def get_provenance(self, model_or_role: str) -> dict[str, Any] | None:
        parsed = parse_role_selector(model_or_role)
        if parsed is not None:
            role_id, hw_id = parsed
            with self._lock:
                cached = self._role_cache.get(f"{role_id}@{hw_id}")
            if cached:
                rec = cached[1]
                target = str(rec.get("studio_model_id") or rec.get("model_id") or "")
                return {
                    "resolved_model": target,
                    "role_id": str(rec.get("canonical_role_id") or role_id),
                    "hardware_id": str(rec.get("hardware_id") or hw_id),
                    "config_sha256": str(rec.get("config_sha256") or ""),
                    "resolution_source": str(rec.get("resolution_source") or "control-plane"),
                }
        with self._lock:
            prov = self._provenance_by_model.get(model_or_role)
            return dict(prov) if prov else None

    def resolve_model(self, requested: str) -> ResolvedModel | None:
        parsed = parse_role_selector(requested)
        if parsed is not None:
            role_id, hw_id = parsed
            rec = self.resolve_role_payload(role_id, hardware_id=hw_id)
            if rec is None:
                # Fail closed on role:* selectors — never silently fall back to static aliases.
                if LAST_RESOLUTION_ERROR.get() is None:
                    LAST_RESOLUTION_ERROR.set({
                        "status_code": 409,
                        "code": "no_qualified_model_for_role",
                        "error": f"No qualified model promoted for role {role_id!r} (hardware={hw_id!r}).",
                        "role_id": role_id,
                        "hardware_id": hw_id,
                    })
                return None
            target = str(rec.get("studio_model_id") or rec.get("model_id") or "").strip()
            if not target:
                return None
            LAST_RESOLVED_PROVENANCE.set({
                "resolved_model": target,
                "role_id": str(rec.get("canonical_role_id") or role_id),
                "hardware_id": str(rec.get("hardware_id") or hw_id),
                "config_sha256": str(rec.get("config_sha256") or ""),
                "resolution_source": str(rec.get("resolution_source") or "control-plane"),
            })
            return ResolvedModel(
                model_id=target,
                use_model_name=target,
                engine_id=str(rec.get("engine_id") or "llama_cpp"),
                request_name=requested,
                routing_revision=str(rec.get("config_sha256") or ""),
            )

        rec = self.resolve_model_payload(requested)
        if rec is not None:
            target = str(rec.get("studio_model_id") or rec.get("model_id") or requested).strip()
            LAST_RESOLVED_PROVENANCE.set({
                "resolved_model": target,
                "role_id": str(rec.get("canonical_role_id") or rec.get("role_id") or ""),
                "hardware_id": str(rec.get("hardware_id") or ""),
                "config_sha256": str(rec.get("config_sha256") or ""),
                "resolution_source": str(rec.get("resolution_source") or "control-plane"),
            })
            return ResolvedModel(
                model_id=target,
                use_model_name=target,
                engine_id=str(rec.get("engine_id") or "llama_cpp"),
                request_name=requested,
                routing_revision=str(rec.get("config_sha256") or ""),
            )

        # Fallback manifest ONLY if explicitly configured and control plane unavailable/unmatched
        canonical_fb = self._fallback_aliases.get(requested)
        if canonical_fb is not None:
            prov = {
                "resolved_model": canonical_fb,
                "role_id": "",
                "hardware_id": "",
                "config_sha256": "",
                "resolution_source": "fallback-manifest",
            }
            with self._lock:
                self._provenance_by_model[canonical_fb] = prov
            LAST_RESOLVED_PROVENANCE.set(prov)
            return ResolvedModel(model_id=canonical_fb, engine_id="custom", request_name=requested)
        return None

    def build_launch_factory(self) -> Callable[[str], Any]:
        async def _launch(model_id: str) -> tuple[LaunchSpec, str, str | None]:
            rec = self.resolve_model_payload(model_id)
            if rec is not None and isinstance(rec.get("launch_spec"), dict):
                spec = LaunchSpec.from_document(rec["launch_spec"])
                rev = str(rec.get("config_sha256") or "")
                return spec, rev, None

            if self._fallback_launch is not None and model_id in self._fallback_by_id:
                return await self._fallback_launch(model_id)

            raise KeyError(f"Unable to resolve LaunchSpec for model_id={model_id!r}")

        return _launch

    def build_catalog_provider(self) -> Callable[[], list[dict[str, Any]]]:
        def _catalog() -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            seen: set[str] = set()
            try:
                status, payload = self._http_get(f"{self.resolver_url}/api/roles/catalog")
                if status == 200 and isinstance(payload, dict):
                    for role in payload.get("roles") or []:
                        if not isinstance(role, dict):
                            continue
                        cid = str(role.get("canonical_role_id") or role.get("id") or "").strip()
                        if role.get("covered") and cid:
                            role_key = f"role:{cid}"
                            if role_key not in seen:
                                seen.add(role_key)
                                items.append({
                                    "id": role_key,
                                    "object": "model",
                                    "owned_by": "control-plane-role",
                                })
                        for promo in role.get("promotions") or []:
                            mid = str(promo.get("studio_model_id") or promo.get("model_id") or "").strip()
                            if mid and mid not in seen:
                                seen.add(mid)
                                items.append({
                                    "id": mid,
                                    "object": "model",
                                    "owned_by": "control-plane-promoted",
                                })
            except ConnectionError:
                pass

            for e in self.fallback_entries:
                if e.id not in seen:
                    seen.add(e.id)
                    items.append(
                        {
                            "id": e.id,
                            "object": "model",
                            "owned_by": "thoth-fallback",
                            "routing_aliases": list(e.aliases),
                        }
                    )
            return items

        return _catalog
