"""Device selection, reservation arithmetic, and decision formatting for VRAM admission."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from thoth_gateway.runtime.launch_spec import (
    LaunchDeviceTarget,
    launch_device_selection,
    launch_device_target,
)


@dataclass(frozen=True)
class _Reservation:
    token: str
    model: str
    devices: tuple[int, ...]
    mib: int
    basis: str
    at: float


@dataclass(frozen=True)
class _Selection:
    devices: list[dict[str, Any]]
    error: str | None = None
    message: str = ""


def _iso(timestamp: float | None = None) -> str:
    moment = datetime.fromtimestamp(
        timestamp if timestamp is not None else time.time(), timezone.utc
    )
    return moment.isoformat()


def uuid_index_map(gpus: list[dict[str, Any]]) -> dict[str, int]:
    """Map device UUIDs and PCI slots (exact and lowercased) to normalized GPU index."""
    mapping: dict[str, int] = {}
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


def select_devices(spec: Any, gpus: list[dict[str, Any]]) -> _Selection:
    """Map the LaunchSpec's vendor/backend/argv device target onto probe devices."""
    try:
        target: LaunchDeviceTarget = launch_device_target(spec)
    except (AttributeError, TypeError, ValueError) as exc:
        return _Selection([], "unmappable", f"Invalid launch spec for device selection: {exc}")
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
    by_vendor_index: dict[int, dict[str, Any]] = {}
    by_index: dict[int, dict[str, Any]] = {}
    for item in pool:
        if item.get("vendor_index") is not None:
            by_vendor_index[int(item["vendor_index"])] = item
        if item.get("index") is not None:
            by_index[int(item["index"])] = item
    uuid_index = uuid_index_map(pool)
    selected: list[dict[str, Any]] = []
    unmapped: list[str] = []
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


def reserved_by_device(reservations: Iterable[_Reservation]) -> dict[int, int]:
    """Split each in-flight reservation evenly across its device set.

    The estimate is per model, not per device, and a multi-GPU start may
    spread the model unevenly. An even split keeps the aggregate arithmetic
    exact (sum of available = free - margins - reservations) instead of
    double-counting the whole estimate on every device.
    """
    totals: dict[int, float] = defaultdict(float)
    for item in reservations:
        if not item.devices:
            continue
        share = item.mib / len(item.devices)
        for index in item.devices:
            totals[int(index)] += share
    return {index: int(math.floor(value)) for index, value in totals.items()}


def has_reservation_overlap(
    reservations: Iterable[_Reservation], devices: Any, *, exclude: str = ""
) -> bool:
    """Return True if any reservation other than ``exclude`` touches ``devices``."""
    wanted = {int(index) for index in devices or ()}
    if not wanted:
        return False
    return any(
        item.token != exclude and wanted.intersection(item.devices) for item in reservations
    )


DEFAULT_AMD_MIN_RESERVE_MIB = 2048
DEFAULT_AMD_DESKTOP_LEEWAY_MIB = 1024
DEFAULT_AMD_MAX_MODEL_BUDGET_MIB = 14336


def compute_amd_desktop_vram_policy(
    total_mib: int,
    used_mib: int,
    engine_used_mib: int = 0,
    *,
    min_reserve_mib: int = DEFAULT_AMD_MIN_RESERVE_MIB,
    desktop_leeway_mib: int = DEFAULT_AMD_DESKTOP_LEEWAY_MIB,
    max_model_budget_mib: int = DEFAULT_AMD_MAX_MODEL_BUDGET_MIB,
) -> dict[str, int]:
    """Compute dynamic AMD desktop VRAM reserve and model budget in MiB."""
    total = max(0, int(total_mib))
    used = max(0, int(used_mib))
    engine = max(0, int(engine_used_mib))
    desktop_used_mib = max(0, used - engine)
    effective_reserve_mib = max(int(min_reserve_mib), desktop_used_mib + int(desktop_leeway_mib))
    effective_max_model_budget_mib = max(
        0, min(int(max_model_budget_mib), total - effective_reserve_mib)
    )
    available_for_models_mib = max(0, effective_max_model_budget_mib - engine)
    return {
        "desktop_used_mib": desktop_used_mib,
        "effective_reserve_mib": effective_reserve_mib,
        "effective_max_model_budget_mib": effective_max_model_budget_mib,
        "available_for_models_mib": available_for_models_mib,
    }


def device_rows(
    devices: list[dict[str, Any]],
    *,
    reserved: Mapping[int, float],
    margin_for_vendor: Callable[[str | None], int],
    engine_used_by_device: Mapping[int, int] | None = None,
    dynamic_amd_desktop: bool = False,
) -> tuple[list[dict[str, Any]], int, int]:
    """Build per-device admission rows and aggregate available/margin MiB."""
    rows: list[dict[str, Any]] = []
    available = 0
    total_margin = 0
    for device in devices:
        index = int(device.get("index") or 0)
        vendor = str(device.get("vendor") or "").strip().lower() or None
        margin = margin_for_vendor(vendor)
        total_mib = int(device.get("total_mib") or 0)
        used_mib = int(device.get("used_mib") or 0)
        free_mib = max(0, int(device.get("free_mib") or 0))
        reserved_mib = int(reserved.get(index, 0.0))
        engine_used_mib = max(0, int((engine_used_by_device or {}).get(index, 0) or 0))
        desktop_used_mib: int | None = None
        if dynamic_amd_desktop and vendor == "amd" and margin < 16384 and total_mib > 0:
            policy = compute_amd_desktop_vram_policy(
                total_mib,
                used_mib,
                engine_used_mib,
                min_reserve_mib=max(DEFAULT_AMD_MIN_RESERVE_MIB, margin),
            )
            margin = policy["effective_reserve_mib"]
            desktop_used_mib = policy["desktop_used_mib"]
            usable = (
                0
                if free_mib == 0
                else max(0, policy["available_for_models_mib"] - reserved_mib)
            )
        else:
            usable = max(0, free_mib - margin - reserved_mib)
        available += usable
        total_margin += margin
        row: dict[str, Any] = {
            "index": index,
            "vendor": vendor or "unknown",
            "uuid": str(device.get("uuid") or ""),
            "name": str(device.get("name") or ""),
            "total_mib": total_mib,
            "free_mib": free_mib,
            "used_mib": used_mib,
            "reserved_mib": reserved_mib,
            "margin_mib": margin,
            "available_mib": usable,
        }
        if desktop_used_mib is not None:
            row["desktop_used_mib"] = desktop_used_mib
            row["engine_used_mib"] = engine_used_mib
        rows.append(row)
    return rows, int(available), int(total_margin)


def activity_payload(decision: Mapping[str, Any]) -> dict[str, Any]:
    """Build the activity ring payload for an admission decision."""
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


def probe_document(result: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a raw probe dict into the snapshot ``probe`` status document."""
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


def _extract_fit_target_mib(argv: Any) -> int | None:
    """Return ``--fit-target`` MiB from *argv* only when ``--fit on`` is also active."""
    if not isinstance(argv, (list, tuple)):
        return None
    fit_on = False
    target: int | None = None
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
                parsed = float(tokens[i + 1].strip())
                target = max(0, int(parsed)) if math.isfinite(parsed) else None
            except (ValueError, OverflowError):
                target = None
            i += 2
            continue
        if tok.startswith("--fit-target="):
            try:
                parsed = float(tok.split("=", 1)[1].strip())
                target = max(0, int(parsed)) if math.isfinite(parsed) else None
            except (ValueError, OverflowError):
                target = None
            i += 1
            continue
        i += 1
    return target if (fit_on and target is not None) else None
