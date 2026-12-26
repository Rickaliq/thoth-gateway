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
import math
import shutil
import subprocess
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from logging import getLogger as get_logger
from thoth_gateway.runtime.launch_spec import (
    LaunchDeviceTarget,
    launch_device_selection,
    launch_device_target,
)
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

logger = get_logger(__name__)

MIB = 1024 * 1024
#: A repeated admission within this window reuses one probe. Memory changes at
#: engine load timescales, so this is short enough to stay truthful and long
#: enough that a burst of starts does not run nvidia-smi once per model.
PROBE_TTL_SECONDS = 2.0
PROBE_TIMEOUT_SECONDS = 8.0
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


@dataclass(frozen=True)
class _Reservation:
    token: str
    model: str
    devices: Tuple[int, ...]
    mib: int
    basis: str
    at: float


@dataclass(frozen=True)
class _Selection:
    devices: List[Dict[str, Any]]
    error: Optional[str] = None
    message: str = ""


def _iso(timestamp: Optional[float] = None) -> str:
    moment = datetime.fromtimestamp(
        timestamp if timestamp is not None else time.time(), timezone.utc
    )
    return moment.isoformat()


DEFAULT_DRM_ROOT = Path("/sys/class/drm")


def _read_int_sysfs(path: Path) -> Optional[int]:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return int(text)
    except (OSError, ValueError):
        return None


def _read_str_sysfs(path: Path) -> Optional[str]:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return text or None
    except OSError:
        return None


def probe_amd_drm(drm_root: Path = DEFAULT_DRM_ROOT) -> List[Dict[str, Any]]:
    """Read AMD GPU VRAM totals/usage directly from Linux DRM sysfs."""
    root = Path(drm_root)
    if not root.is_dir():
        return []
    seen: set[str] = set()
    gpus: List[Dict[str, Any]] = []
    vendor_index = 0
    for dev in sorted(root.glob("card*/device")):
        try:
            resolved = dev.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        vendor_hex = (_read_str_sysfs(resolved / "vendor") or "").lower()
        if vendor_hex != "0x1002":
            continue
        total_bytes = _read_int_sysfs(resolved / "mem_info_vram_total")
        used_bytes = _read_int_sysfs(resolved / "mem_info_vram_used")
        if total_bytes is None or total_bytes <= 0 or used_bytes is None:
            continue
        total_mib = max(0, total_bytes // MIB)
        used_mib = max(0, used_bytes // MIB)
        free_mib = max(0, total_mib - used_mib)
        pci_slot = resolved.name
        device_id = (_read_str_sysfs(resolved / "device") or "").lower()
        busy_pct = _read_int_sysfs(resolved / "gpu_busy_percent")
        card_name = dev.parent.name
        name = f"AMD Radeon ({device_id})" if device_id else f"AMD GPU ({card_name})"
        gpus.append(
            {
                "index": vendor_index,
                "vendor_index": vendor_index,
                "vendor": "amd",
                "uuid": f"amd-{pci_slot}",
                "pci_slot": pci_slot,
                "device_id": device_id,
                "card": card_name,
                "name": name,
                "total_mib": total_mib,
                "used_mib": used_mib,
                "free_mib": free_mib,
                "gpu_busy_percent": busy_pct,
                "drm_path": key,
                "vram_used_path": str(resolved / "mem_info_vram_used"),
            }
        )
        vendor_index += 1
    return gpus


def probe_nvidia_smi() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Query NVIDIA GPU VRAM via ``nvidia-smi`` without external dependencies."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return [], None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return [], f"nvidia-smi failed: {type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return [], f"nvidia-smi exited {proc.returncode}: {detail[:200]}"
    gpus: List[Dict[str, Any]] = []
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            total_mib = max(0, int(float(parts[3])))
            used_mib = max(0, int(float(parts[4])))
            free_mib = max(0, int(float(parts[5])))
        except ValueError:
            continue
        gpus.append(
            {
                "index": idx,
                "vendor_index": idx,
                "vendor": "nvidia",
                "uuid": parts[1],
                "name": parts[2],
                "total_mib": total_mib,
                "used_mib": used_mib,
                "free_mib": free_mib,
            }
        )
    return gpus, None


def probe_all_gpus(drm_root: Path = DEFAULT_DRM_ROOT) -> Dict[str, Any]:
    """Probe AMD (DRM sysfs) and NVIDIA (nvidia-smi) GPUs into one normalized doc."""
    amd_gpus = probe_amd_drm(drm_root)
    nv_gpus, nv_err = probe_nvidia_smi()
    combined: List[Dict[str, Any]] = []
    next_idx = 0
    for item in (*amd_gpus, *nv_gpus):
        row = dict(item)
        row.setdefault("vendor_index", row.get("index", next_idx))
        row["index"] = next_idx
        combined.append(row)
        next_idx += 1
    tools: List[str] = []
    if amd_gpus:
        tools.append("drm")
    if nv_gpus or shutil.which("nvidia-smi"):
        tools.append("nvidia-smi")
    if amd_gpus and nv_gpus:
        vendor: Optional[str] = "mixed"
    elif amd_gpus:
        vendor = "amd"
    elif nv_gpus:
        vendor = "nvidia"
    else:
        vendor = None
    return {
        "vendor": vendor,
        "gpus": combined,
        "tooling": "+".join(tools) if tools else "none",
        "error": nv_err if (nv_err and not combined) else None,
    }


async def _default_probe() -> Mapping[str, Any]:
    return await asyncio.to_thread(probe_all_gpus)


_HW_PROBE_LOCK = threading.Lock()
_HW_PROBE_CACHE: Optional[Dict[str, Any]] = None
_HW_PROBE_AT: float = 0.0


def probe_all_gpus_cached(
    *,
    ttl_seconds: float = PROBE_TTL_SECONDS,
    drm_root: Path = DEFAULT_DRM_ROOT,
    force: bool = False,
) -> Dict[str, Any]:
    """TTL-cached wrapper around ``probe_all_gpus`` for pre-spawn presence checks."""
    global _HW_PROBE_CACHE, _HW_PROBE_AT
    now = time.monotonic()
    if not force:
        with _HW_PROBE_LOCK:
            if _HW_PROBE_CACHE is not None and (now - _HW_PROBE_AT) < ttl_seconds:
                return dict(_HW_PROBE_CACHE)
    result = probe_all_gpus(drm_root)
    with _HW_PROBE_LOCK:
        _HW_PROBE_CACHE = result
        _HW_PROBE_AT = time.monotonic()
    return dict(result)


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
        self._mode = "off"
        self._margin = DEFAULT_SAFETY_MARGIN_MIB
        self._workstation_envelope = "work"
        self._envelope_margins_mib: Dict[str, Dict[str, int]] = {
            "idle": {"amd": 1024, "nvidia": 0},
            "work": {"amd": 2560, "nvidia": 0},
            "heavy": {"amd": 16384, "nvidia": 0},
            "gaming": {"amd": 16384, "nvidia": 0},
        }
        self._overrides: Dict[str, int] = {}
        self._observed: Dict[str, Dict[str, Any]] = {}
        self._reservations: Dict[str, _Reservation] = {}
        self._last_admission: Optional[Dict[str, Any]] = None
        self._probe_result: Optional[Dict[str, Any]] = None
        self._probe_at = 0.0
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
                from dataclasses import replace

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
        target: LaunchDeviceTarget = launch_device_target(spec)
        if target.mode == "cpu":
            return _Selection([], "cpu", "CPU mode: the launch does not select a GPU.")

        pool = list(gpus)
        if target.vendor:
            vendor_pool = [
                item
                for item in gpus
                if str(item.get("vendor") or "").strip().lower() == target.vendor
            ]
            if not vendor_pool:
                return _Selection(
                    [],
                    "unmappable",
                    f"No {target.vendor} GPU is visible in the cached GPU inventory.",
                )
            pool = vendor_pool

        if target.mode == "all":
            if target.vendor:
                return _Selection(
                    pool,
                    None,
                    f"Inherit mode: every {target.vendor} GPU visible to the deployment.",
                )
            return _Selection(
                pool, None, "Inherit mode: every GPU visible to the deployment."
            )

        selection = target.tokens or launch_device_selection(spec) or ()
        by_vendor_index: Dict[int, Dict[str, Any]] = {}
        by_index: Dict[int, Dict[str, Any]] = {}
        for item in pool:
            if item.get("vendor_index") is not None:
                by_vendor_index[int(item["vendor_index"])] = item
            if item.get("index") is not None:
                by_index[int(item["index"])] = item
        uuid_index = self._uuid_index_map(pool)
        selected: List[Dict[str, Any]] = []
        unmapped: List[str] = []
        for token in selection:
            if token.lstrip("-").isdigit():
                idx = int(token)
                if target.vendor:
                    device = by_vendor_index.get(idx) or by_index.get(idx)
                else:
                    device = by_index.get(idx) or by_vendor_index.get(idx)
            else:
                index = uuid_index.get(token) or uuid_index.get(token.lower())
                device = by_index.get(int(index)) if index is not None else None
            if device is None:
                unmapped.append(token)
            elif device not in selected:
                selected.append(device)
        if unmapped:
            return _Selection(
                [],
                "unmappable",
                "GPU identity is not visible in the cached GPU inventory: " + ", ".join(unmapped),
            )
        if not selected:
            return _Selection([], "cpu", "No GPU is selected by the launch spec.")
        return _Selection(selected, None, "")

    @staticmethod
    def _uuid_index_map(gpus: List[Dict[str, Any]]) -> Dict[str, int]:
        mapping: Dict[str, int] = {}
        for item in gpus:
            if not isinstance(item, Mapping):
                continue
            uuid_value = item.get("uuid")
            pci_slot = item.get("pci_slot")
            index = item.get("index")
            if index is None:
                continue
            try:
                idx = int(index)
                for key in (uuid_value, pci_slot):
                    if key:
                        mapping.setdefault(str(key), idx)
                        mapping.setdefault(str(key).lower(), idx)
            except (TypeError, ValueError):
                continue
        return mapping

    def _device_rows(
        self, devices: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], int, int]:
        reserved = self._reserved_by_device()
        rows: List[Dict[str, Any]] = []
        available = 0
        total_margin = 0
        for device in devices:
            index = int(device.get("index") or 0)
            vendor = str(device.get("vendor") or "").strip().lower() or None
            margin = self.effective_margin_mib(vendor)
            free_mib = max(0, int(device.get("free_mib") or 0))
            reserved_mib = int(reserved.get(index, 0.0))
            usable = max(0, free_mib - margin - reserved_mib)
            available += usable
            total_margin += margin
            rows.append(
                {
                    "index": index,
                    "vendor": vendor or "unknown",
                    "uuid": str(device.get("uuid") or ""),
                    "name": str(device.get("name") or ""),
                    "total_mib": int(device.get("total_mib") or 0),
                    "free_mib": free_mib,
                    "used_mib": int(device.get("used_mib") or 0),
                    "reserved_mib": reserved_mib,
                    "margin_mib": margin,
                    "available_mib": usable,
                }
            )
        return rows, int(available), int(total_margin)

    def _reserved_by_device(self) -> Dict[int, float]:
        """Split each in-flight reservation evenly across its device set.

        The estimate is per model, not per device, and a multi-GPU start may
        spread the model unevenly. An even split keeps the aggregate arithmetic
        exact (sum of available = free - margins - reservations) instead of
        double-counting the whole estimate on every device.
        """
        totals: Dict[int, float] = defaultdict(float)
        with self._lock:
            reservations = list(self._reservations.values())
        for item in reservations:
            if not item.devices:
                continue
            share = item.mib / len(item.devices)
            for index in item.devices:
                totals[int(index)] += share
        return {index: int(math.floor(value)) for index, value in totals.items()}

    def _has_overlap(self, devices: Any, *, exclude: str = "") -> bool:
        wanted = {int(index) for index in devices or ()}
        if not wanted:
            return False
        with self._lock:
            reservations = list(self._reservations.values())
        return any(
            item.token != exclude and wanted.intersection(item.devices) for item in reservations
        )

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
        # Generic API error renderers (Studio's own included) look for
        # detail.message; keep the truthful sentence there as well.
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
        return {
            "model": decision.get("model"),
            "engine": decision.get("engine"),
            "decision": decision.get("decision"),
            "estimate_mib": decision.get("estimate_mib"),
            "estimate_source": decision.get("estimate_source"),
            "available_mib": decision.get("available_mib"),
            "deficit_mib": decision.get("deficit_mib"),
            "reason": decision.get("reason"),
            "devices": [
                {
                    "index": device.get("index"),
                    "free_mib": device.get("free_mib"),
                    "reserved_mib": device.get("reserved_mib"),
                    "available_mib": device.get("available_mib"),
                }
                for device in decision.get("devices") or []
                if isinstance(device, Mapping)
            ],
        }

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
            except (TypeError, ValueError):
                est_mib = None
        return file_size, est_mib

    async def _file_size(self, model_id: str) -> Any:
        file_size, _ = await self._model_estimate_inputs(model_id)
        return file_size

    # -- probe -----------------------------------------------------------

    async def _probe(self, *, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            cached = self._probe_result
            cached_at = self._probe_at
        if cached is not None and not force and time.monotonic() - cached_at < PROBE_TTL_SECONDS:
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
            self._probe_state = self._probe_document(result)
        return dict(result)

    @staticmethod
    def _probe_document(result: Mapping[str, Any]) -> Dict[str, Any]:
        gpus = [dict(item) for item in result.get("gpus") or [] if isinstance(item, Mapping)]
        tooling = str(result.get("tooling") or "unknown")
        error = result.get("error")
        if gpus:
            status = "ok"
        elif tooling == "none" and not error:
            status = "cpu"
        elif error:
            status = "failed"
        else:
            status = "cpu"
        return {
            "status": status,
            "vendor": result.get("vendor"),
            "at": _iso(),
            "devices": gpus,
            "error": error,
            "tooling": tooling,
        }


def _extract_fit_target_mib(argv: Any) -> Optional[int]:
    """Return ``--fit-target`` MiB from *argv* only when ``--fit on`` is also active."""
    if not isinstance(argv, (list, tuple)):
        return None
    fit_on = False
    target: Optional[int] = None
    tokens = [str(x) for x in argv]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--fit" and i + 1 < len(tokens):
            fit_on = tokens[i + 1].strip().lower() in {"on", "1", "true", "auto"}
            i += 2
            continue
        if tok.startswith("--fit="):
            fit_on = tok.split("=", 1)[1].strip().lower() in {"on", "1", "true", "auto"}
            i += 1
            continue
        if tok == "--fit-target" and i + 1 < len(tokens):
            try:
                target = max(0, int(float(tokens[i + 1].strip())))
            except ValueError:
                target = None
            i += 2
            continue
        if tok.startswith("--fit-target="):
            try:
                target = max(0, int(float(tok.split("=", 1)[1].strip())))
            except ValueError:
                target = None
            i += 1
            continue
        i += 1
    return target if (fit_on and target is not None) else None
