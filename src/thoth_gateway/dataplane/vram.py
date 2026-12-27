"""GPU-aware admission for thoth-gateway (AMD DRM sysfs + NVIDIA SMI).

A start that cannot fit is refused with a truthful reason before a process is
spawned. The decision comes from the compiled LaunchSpec's vendor-, backend-,
and argv-aware device target (ROCm/HIP, Vulkan, CUDA), never blocking the event
loop: probes run off-loop via ``asyncio.to_thread``, and a probe failure admits
with an ``unknown`` decision (unless a protected-desktop safety guard rejects
the launch separately).

Estimate precedence (see :mod:`thoth_gateway.dataplane.vram_estimates`):

1. ``settings`` override (or manifest ``vram_estimate_mib``) (high confidence)
2. last uncontended ready-time used-memory delta (medium confidence)
3. model file-size weights-only lower bound (low confidence)
4. ``unknown``

``enforce`` refuses only a known deficit from an override or an observation.
Derived-only deficits warn, and unknown/probe failure admits. ``off`` is the
class default and performs no probe and records no decision; standalone
``thoth-gateway serve`` enables ``enforce`` by default.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import replace
from logging import getLogger as get_logger
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from thoth_gateway.dataplane.registry import RegistryError
from thoth_gateway.dataplane.vram_estimates import (
    DEFAULT_SAFETY_MARGIN_MIB,
    ESTIMATE_OBSERVED,
    ESTIMATE_SETTINGS,
    ESTIMATE_UNKNOWN,
    Estimate,
    normalize_mode,
    normalize_overrides,
    normalize_safety_margin,
    resolve_estimate,
)
from thoth_gateway.dataplane.vram_probe import (
    DEFAULT_DRM_ROOT,
    MIB,
    PROBE_TIMEOUT_SECONDS,
    PROBE_TTL_SECONDS,
    _HW_PROBE_AT,
    _HW_PROBE_CACHE,
    _HW_PROBE_LOCK,
    _read_int_sysfs,
    _read_str_sysfs,
    invalidate_hw_probe_cache,
    probe_all_gpus as _probe_all_gpus_impl,
    probe_all_gpus_cached as _probe_all_gpus_cached_impl,
    probe_amd_drm,
    probe_nvidia_smi as _probe_nvidia_smi_impl,
)
from thoth_gateway.dataplane.vram_selection import (
    DEFAULT_AMD_DESKTOP_LEEWAY_MIB,
    DEFAULT_AMD_MAX_MODEL_BUDGET_MIB,
    DEFAULT_AMD_MIN_RESERVE_MIB,
    _Reservation,
    _Selection,
    _extract_fit_target_mib,
    _iso,
    activity_payload as _activity_payload_impl,
    compute_amd_desktop_vram_policy,
    device_rows as _device_rows_impl,
    has_reservation_overlap as _has_reservation_overlap,
    probe_document as _probe_document_impl,
    reserved_by_device as _reserved_by_device_impl,
    select_devices as _select_devices_impl,
    uuid_index_map as _uuid_index_map_impl,
)
from thoth_gateway.runtime.launch_spec import (
    LaunchDeviceTarget,
    launch_device_selection,
    launch_device_target,
)

logger = get_logger(__name__)

INSUFFICIENT_VRAM = "INSUFFICIENT_VRAM"

_ACTIVITY_TYPES = {
    "warned": "vram_warning",
    "rejected": "vram_rejected",
    "unknown": "vram_unverified",
}


class VramAdmissionError(RegistryError):
    """A start refused because the selected GPU devices cannot hold the model."""

    code = INSUFFICIENT_VRAM
    http_status = 409

    def __init__(self, decision: Mapping[str, Any]) -> None:
        self.decision: Dict[str, Any] = dict(decision)
        super().__init__(str(self.decision.get("reason") or "insufficient VRAM"))

    def payload(self) -> Dict[str, Any]:
        """HTTP body for a refused start: ``{error, code, detail}``."""
        return {"error": str(self), "code": self.code, "detail": dict(self.decision)}


def probe_nvidia_smi() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query NVIDIA GPU VRAM via ``nvidia-smi`` without external dependencies."""
    return _probe_nvidia_smi_impl(which_fn=shutil.which, run_fn=subprocess.run)


def probe_all_gpus(drm_root: Path = DEFAULT_DRM_ROOT) -> Dict[str, Any]:
    """Probe AMD (DRM sysfs) and NVIDIA (nvidia-smi) GPUs into one normalized doc."""
    return _probe_all_gpus_impl(drm_root, which_fn=shutil.which, run_fn=subprocess.run)


async def _default_probe() -> Mapping[str, Any]:
    return await asyncio.to_thread(probe_all_gpus)


def probe_all_gpus_cached(
    *,
    ttl_seconds: float = PROBE_TTL_SECONDS,
    drm_root: Path = DEFAULT_DRM_ROOT,
    force: bool = False,
) -> Dict[str, Any]:
    """TTL-cached wrapper around ``probe_all_gpus`` for pre-spawn presence checks."""
    return _probe_all_gpus_cached_impl(
        ttl_seconds=ttl_seconds,
        drm_root=drm_root,
        force=force,
        probe_fn=probe_all_gpus,
    )


class VramAdmission:
    """Per-model VRAM estimates, reservations, probe state, and decisions.

    One instance belongs to the proxy manager for the life of the process, so
    the observed estimates and the last decision survive a proxy restart while
    a full Studio restart begins with no observations.
    """

    def __init__(
        self,
        *,
        model_info: Optional[Callable[[str], Any]] = None,
        probe: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._model_info = model_info
        self._probe_impl = probe or _default_probe
        self._lock = threading.RLock()
        self._activity: Optional[Callable[[str, Mapping[str, Any]], None]] = None
        self._active_engine_provider: Optional[Callable[[], Mapping[int, int]]] = None
        self._mode = "off"
        self._margin = DEFAULT_SAFETY_MARGIN_MIB
        self._workstation_envelope = "work"
        self._envelope_margins_mib: Dict[str, Dict[str, int]] = {
            "idle": {"amd": 2048, "nvidia": 0},
            "work": {"amd": 2048, "nvidia": 0},
            "heavy": {"amd": 16384, "nvidia": 0},
            "gaming": {"amd": 16384, "nvidia": 0},
        }
        self._overrides: Dict[str, int] = {}
        self._observed: Dict[str, Dict[str, Any]] = {}
        self._reservations: Dict[str, _Reservation] = {}
        self._last_admission: Optional[Dict[str, Any]] = None
        self._probe_result: Optional[Dict[str, Any]] = None
        self._probe_at = 0.0
        self._probe_stale = False
        self._probe_state: Dict[str, Any] = {
            "status": "never",
            "vendor": None,
            "at": None,
            "devices": [],
            "error": None,
            "tooling": "unknown",
        }

    # -- configuration ---------------------------------------------------

    def bind_activity(self, emitter: Optional[Callable[[str, Mapping[str, Any]], None]]) -> None:
        """Route admission activities to the registry's activity ring."""
        self._activity = emitter

    def bind_active_engine_provider(
        self, provider: Optional[Callable[[], Mapping[int, int]]]
    ) -> None:
        """Bind a provider returning live engine-used VRAM MiB per device index."""
        self._active_engine_provider = provider

    def apply_settings(self, settings: Optional[Mapping[str, Any]]) -> None:
        """Live-apply the admission fields of a proxy settings mapping."""
        source = settings if isinstance(settings, Mapping) else {}
        mode = normalize_mode(source.get("vram_admission"))
        margin = normalize_safety_margin(
            source.get("vram_safety_margin_mib", DEFAULT_SAFETY_MARGIN_MIB)
        )
        overrides = normalize_overrides(source.get("vram_estimates"))
        envelope = str(source.get("workstation_envelope") or self._workstation_envelope).strip().lower()
        if envelope not in self._envelope_margins_mib:
            envelope = self._workstation_envelope
        with self._lock:
            self._mode = mode
            self._margin = margin
            self._overrides = overrides
            self._workstation_envelope = envelope

    def set_workstation_envelope(self, envelope: str) -> str:
        """Set the active workstation envelope ('idle', 'work', 'heavy', or 'gaming')."""
        normalized = str(envelope or "work").strip().lower()
        if normalized not in self._envelope_margins_mib:
            raise ValueError(
                f"Invalid workstation_envelope {envelope!r}; expected 'idle', 'work', 'heavy', or 'gaming'."
            )
        with self._lock:
            self._workstation_envelope = normalized
            return self._workstation_envelope

    def effective_margin_mib(self, vendor: Optional[str] = None) -> int:
        """Return the effective VRAM safety margin in MiB for the active envelope and vendor."""
        with self._lock:
            if vendor:
                vendor_key = str(vendor).strip().lower()
                env_map = self._envelope_margins_mib.get(self._workstation_envelope, {})
                if vendor_key in env_map:
                    return max(self._margin, env_map[vendor_key]) if vendor_key == "amd" else env_map[vendor_key]
            return self._margin

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def enabled(self) -> bool:
        return self._mode != "off"

    # -- observation -----------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Current admission configuration, probe, reservations and decision."""
        with self._lock:
            observed = {
                name: {
                    "mib": int(value.get("mib") or 0),
                    "at": _iso(value.get("at")),
                    "devices": list(value.get("devices") or []),
                }
                for name, value in self._observed.items()
            }
            reservations = [
                {
                    "model": item.model,
                    "devices": list(item.devices),
                    "mib": item.mib,
                    "basis": item.basis,
                    "at": _iso(item.at),
                }
                for item in self._reservations.values()
            ]
            return {
                "mode": self._mode,
                "safety_margin_mib": self._margin,
                "workstation_envelope": self._workstation_envelope,
                "amd_margin_mib": self.effective_margin_mib("amd"),
                "nvidia_margin_mib": self.effective_margin_mib("nvidia"),
                "estimates_configured": dict(self._overrides),
                "observed_estimates": observed,
                "probe": dict(self._probe_state),
                "reservations": reservations,
                "last_admission": dict(self._last_admission) if self._last_admission else None,
            }

    def catalog_estimate(self, model_id: str, file_size_bytes: Any = None) -> Optional[Dict]:
        """Estimate document for a catalog row, or ``None`` when unknown."""
        with self._lock:
            overrides = dict(self._overrides)
            observed = {name: dict(value) for name, value in self._observed.items()}
        return resolve_estimate(
            model_id,
            overrides=overrides,
            observed=observed,
            file_size_bytes=file_size_bytes,
        ).document()

    # -- admission -------------------------------------------------------

    async def admit(self, spec: Any) -> Optional[Dict[str, Any]]:
        """Check one LaunchSpec before its process is spawned.

        Returns an opaque token for :meth:`release`/:meth:`observe_ready`, or
        ``None`` when admission is off or skipped. Raises
        :class:`VramAdmissionError` only for a known deficit in enforce mode.
        """
        if self._mode == "off":
            return None
        model_id = str(getattr(spec, "model_id", "") or "")
        engine_id = str(getattr(spec, "engine_id", "") or "")
        decision: Dict[str, Any] = {
            "decision": "unknown",
            "model": model_id,
            "engine": engine_id,
            "mode": self._mode,
            "estimate_mib": None,
            "estimate_source": ESTIMATE_UNKNOWN,
            "safety_margin_mib": self._margin,
            "devices": [],
            "available_mib": None,
            "deficit_mib": None,
            "reason": "",
        }
        probe = await self._probe()
        gpus = [dict(item) for item in probe.get("gpus") or [] if isinstance(item, Mapping)]
        if not gpus:
            return self._finish_without_devices(decision, probe)

        selection = self._select_devices(spec, gpus)
        if selection.error == "cpu":
            return self._finish(decision, "skipped", selection.message, activity=None)
        if selection.error:
            return self._finish(
                decision,
                "unknown",
                selection.message,
                activity="vram_unverified",
                token=self._make_token(decision, []),
            )

        file_size, model_estimate_mib = await self._model_estimate_inputs(model_id)
        with self._lock:
            overrides = dict(self._overrides)
            observed = {name: dict(value) for name, value in self._observed.items()}
        if model_estimate_mib is not None and model_id not in overrides:
            overrides[model_id] = int(model_estimate_mib)
        estimate = resolve_estimate(
            model_id,
            overrides=overrides,
            observed=observed,
            file_size_bytes=file_size,
        )
        decision["estimate_mib"] = estimate.mib
        decision["estimate_source"] = estimate.source

        devices, available, total_margin = self._device_rows(selection.devices)
        decision["devices"] = devices
        decision["available_mib"] = available
        decision["safety_margin_mib"] = total_margin

        fit_target_mib = _extract_fit_target_mib(getattr(spec, "argv", None))
        if (
            fit_target_mib is not None
            and estimate.known
            and len(devices) == 1
            and isinstance(devices[0].get("total_mib"), int)
            and devices[0]["total_mib"] > 0
        ):
            fit_cap_mib = max(0, int(devices[0]["total_mib"]) - fit_target_mib)
            if fit_cap_mib < int(estimate.mib):
                estimate = replace(
                    estimate,
                    mib=fit_cap_mib,
                    source=f"{estimate.source}+fit_target:{fit_target_mib}",
                )
                decision["estimate_mib"] = estimate.mib
                decision["estimate_source"] = estimate.source

        if not estimate.known:
            return self._finish(
                decision,
                "unknown",
                "No VRAM estimate is known for this model; admitting without a VRAM decision.",
                activity="vram_unverified",
                token=self._make_token(decision, selection.devices),
            )

        deficit = int(estimate.mib) - available
        decision["deficit_mib"] = max(0, deficit)
        if deficit <= 0:
            return self._finish(
                decision,
                "admitted",
                f"Estimate {estimate.mib} MiB ({estimate.source}) fits {available} MiB available.",
                activity=None,
                token=self._make_token(decision, selection.devices, reserve=estimate),
            )
        shortfall = (
            f"Estimate {estimate.mib} MiB ({estimate.source}) exceeds {available} MiB "
            f"available after the {total_margin} MiB safety margin"
        )
        if estimate.derived_only:
            return self._finish(
                decision,
                "warned",
                f"{shortfall}; the weights-only bound is not conclusive, so the start is admitted.",
                activity="vram_warning",
                token=self._make_token(decision, selection.devices, reserve=estimate),
            )
        if self._mode != "enforce":
            return self._finish(
                decision,
                "warned",
                f"{shortfall}; warn mode admits the start.",
                activity="vram_warning",
                token=self._make_token(decision, selection.devices, reserve=estimate),
            )
        self._finish(
            decision,
            "rejected",
            f"{shortfall}; refusing to start {model_id or 'the model'}.",
            activity="vram_rejected",
        )
        raise VramAdmissionError(decision)

    # -- reservations and ready-time observation -------------------------

    def release(self, token: Any) -> None:
        """Release a start reservation. Idempotent: tokens may be released twice."""
        token_id = token.get("id") if isinstance(token, Mapping) else token
        if not token_id:
            return
        with self._lock:
            self._reservations.pop(str(token_id), None)

    async def observe_ready(self, generation: Any, token: Any) -> None:
        """Measure the ready-time memory delta and remember it as an estimate."""
        if self._mode == "off" or not isinstance(token, Mapping):
            return
        baselines = token.get("baselines") or {}
        if not isinstance(baselines, Mapping) or not baselines:
            self.release(token)
            return
        probe = await self._probe(force=True)
        by_index = {
            int(item["index"]): item
            for item in probe.get("gpus") or []
            if isinstance(item, Mapping) and item.get("index") is not None
        }
        contended = bool(token.get("contended")) or self._has_overlap(
            token.get("devices") or (), exclude=str(token.get("id") or "")
        )
        rows: List[Dict[str, Any]] = []
        observed_mib = 0
        for index, baseline in baselines.items():
            device = by_index.get(int(index))
            if device is None:
                continue
            used_mib = int(device.get("used_mib") or 0)
            delta = max(0, used_mib - int(baseline or 0))
            observed_mib += delta
            rows.append({"index": int(index), "used_mib": used_mib, "delta_mib": delta})
        if rows:
            try:
                generation.vram = {
                    "estimate_mib": token.get("estimate_mib"),
                    "estimate_source": token.get("estimate_source"),
                    "observed_mib": observed_mib,
                    "quality": "contended" if contended else "observed",
                    "devices": rows,
                    "observed_at": _iso(),
                }
            except Exception:  # noqa: BLE001 - a display field must never fail a start
                logger.debug("Could not attach VRAM observation to generation", exc_info=True)
            model_id = str(token.get("model") or "")
            if observed_mib > 0 and not contended and model_id:
                with self._lock:
                    self._observed[model_id] = {
                        "mib": observed_mib,
                        "at": time.time(),
                        "devices": [row["index"] for row in rows],
                    }
        self.release(token)

    # -- selection and arithmetic ---------------------------------------

    def _select_devices(self, spec: Any, gpus: List[Dict[str, Any]]) -> _Selection:
        """Map the LaunchSpec's vendor/backend/argv device target onto probe devices."""
        return _select_devices_impl(spec, gpus)

    @staticmethod
    def _uuid_index_map(gpus: List[Dict[str, Any]]) -> Dict[str, int]:
        return _uuid_index_map_impl(gpus)

    def _engine_used_by_device(self) -> Dict[int, int]:
        provider = self._active_engine_provider
        if provider is None:
            return {}
        try:
            raw = provider()
        except Exception:  # noqa: BLE001 - fall back conservatively if provider fails
            logger.debug("Could not read active engine VRAM usage", exc_info=True)
            return {}
        totals: Dict[int, int] = {}
        if isinstance(raw, Mapping):
            for key, value in raw.items():
                try:
                    totals[int(key)] = max(0, int(value or 0))
                except (TypeError, ValueError):
                    continue
        return totals

    def _device_rows(
        self,
        devices: List[Dict[str, Any]],
        *,
        engine_used_by_device: Optional[Mapping[int, int]] = None,
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        engine_used = (
            engine_used_by_device
            if engine_used_by_device is not None
            else self._engine_used_by_device()
        )
        return _device_rows_impl(
            devices,
            reserved=self._reserved_by_device(),
            margin_for_vendor=self.effective_margin_mib,
            engine_used_by_device=engine_used,
            dynamic_amd_desktop=True,
        )

    def _reserved_by_device(self) -> Dict[int, float]:
        with self._lock:
            reservations = list(self._reservations.values())
        return _reserved_by_device_impl(reservations)

    def _has_overlap(self, devices: Any, *, exclude: str = "") -> bool:
        with self._lock:
            reservations = list(self._reservations.values())
        return _has_reservation_overlap(reservations, devices, exclude=exclude)

    def _make_token(
        self,
        decision: Mapping[str, Any],
        devices: List[Dict[str, Any]],
        *,
        reserve: Optional[Estimate] = None,
    ) -> Optional[Dict[str, Any]]:
        if not devices:
            return None
        indexes = tuple(int(device["index"]) for device in devices)
        token_id = uuid.uuid4().hex
        contended = self._has_overlap(indexes)
        token: Dict[str, Any] = {
            "id": token_id,
            "model": str(decision.get("model") or ""),
            "devices": indexes,
            "baselines": {
                int(device["index"]): int(device.get("used_mib") or 0) for device in devices
            },
            "estimate_mib": decision.get("estimate_mib"),
            "estimate_source": decision.get("estimate_source"),
            "contended": contended,
            "at": time.time(),
        }
        if reserve is not None and reserve.mib:
            with self._lock:
                self._reservations[token_id] = _Reservation(
                    token=token_id,
                    model=token["model"],
                    devices=indexes,
                    mib=int(reserve.mib),
                    basis=reserve.source,
                    at=token["at"],
                )
        return token

    # -- decisions -------------------------------------------------------

    def _finish_without_devices(
        self, decision: Dict[str, Any], probe: Mapping[str, Any]
    ) -> Optional[Dict[str, Any]]:
        tooling = str(probe.get("tooling") or "none")
        error = probe.get("error")
        if tooling == "none" and not error:
            return self._finish(
                decision,
                "skipped",
                "No supported GPU is present; VRAM admission is skipped.",
                activity=None,
            )
        return self._finish(
            decision,
            "unknown",
            "GPU memory probe failed; admitting without a VRAM decision."
            + (f" ({error})" if error else ""),
            activity="vram_unverified",
        )

    def _finish(
        self,
        decision: Dict[str, Any],
        outcome: str,
        message: str,
        *,
        activity: Optional[str],
        token: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        decision["decision"] = outcome
        decision["reason"] = message
        # Generic API error renderers look for detail.message; keep the
        # truthful sentence there as well.
        decision["message"] = message
        decision["at"] = _iso()
        with self._lock:
            self._last_admission = dict(decision)
        if activity and self._activity is not None:
            try:
                self._activity(activity, self._activity_payload(decision))
            except Exception:  # noqa: BLE001 - observation must never break a start
                logger.debug("Could not record VRAM admission activity", exc_info=True)
        return token

    @staticmethod
    def _activity_payload(decision: Mapping[str, Any]) -> Dict[str, Any]:
        return _activity_payload_impl(decision)

    async def _model_estimate_inputs(self, model_id: str) -> Tuple[Any, Optional[int]]:
        if self._model_info is None or not model_id:
            return None, None
        try:
            row = await self._model_info(model_id)
        except Exception:  # noqa: BLE001 - a lookup failure means an unknown estimate
            logger.debug("Could not resolve model info for %s", model_id, exc_info=True)
            return None, None
        if not isinstance(row, Mapping):
            return None, None
        file_size = row.get("file_size")
        raw_est = row.get("vram_estimate_mib")
        est_mib: Optional[int] = None
        if raw_est is not None and not isinstance(raw_est, bool):
            try:
                parsed = int(raw_est)
                if parsed > 0:
                    est_mib = parsed
            except (TypeError, ValueError, OverflowError):
                est_mib = None
        return file_size, est_mib

    async def _file_size(self, model_id: str) -> Any:
        file_size, _ = await self._model_estimate_inputs(model_id)
        return file_size

    # -- probe -----------------------------------------------------------

    def invalidate_probe(self) -> None:
        """Mark the cached VRAM probe stale so the next read re-queries hardware."""
        with self._lock:
            self._probe_result = None
            self._probe_at = 0.0
            self._probe_stale = True
        invalidate_hw_probe_cache()

    async def refresh_probe(self, *, force: bool = False) -> Dict[str, Any]:
        """Re-probe GPU VRAM when forced, invalidated, or past PROBE_TTL_SECONDS."""
        with self._lock:
            must_force = force or self._probe_stale
        return await self._probe(force=must_force)

    async def _probe(self, *, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            cached = self._probe_result
            cached_at = self._probe_at
            stale = self._probe_stale
        if (
            cached is not None
            and not force
            and not stale
            and time.monotonic() - cached_at < PROBE_TTL_SECONDS
        ):
            return dict(cached)
        try:
            raw = await asyncio.wait_for(self._probe_impl(), PROBE_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            raw = {
                "vendor": None,
                "gpus": [],
                "error": f"probe timed out after {PROBE_TIMEOUT_SECONDS:g}s",
                "tooling": "error",
            }
        except Exception as exc:  # noqa: BLE001 - a probe failure admits as unknown
            raw = {
                "vendor": None,
                "gpus": [],
                "error": f"{type(exc).__name__}: {exc}",
                "tooling": "error",
            }
        result = dict(raw) if isinstance(raw, Mapping) else {}
        result["gpus"] = [
            dict(item) for item in result.get("gpus") or [] if isinstance(item, Mapping)
        ]
        with self._lock:
            self._probe_result = result
            self._probe_at = time.monotonic()
            self._probe_stale = False
            self._probe_state = self._probe_document(result)
        return dict(result)

    @staticmethod
    def _probe_document(result: Mapping[str, Any]) -> Dict[str, Any]:
        return _probe_document_impl(result)
