"""Hardware GPU VRAM probing (AMD DRM sysfs + NVIDIA SMI) with TTL caching."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
#: A repeated admission within this window reuses one probe. Memory changes at
#: engine load timescales, so this is short enough to stay truthful and long
#: enough that a burst of starts does not run nvidia-smi once per model.
PROBE_TTL_SECONDS = 2.0
PROBE_TIMEOUT_SECONDS = 8.0
DEFAULT_DRM_ROOT = Path("/sys/class/drm")

_HW_PROBE_LOCK = threading.Lock()
_HW_PROBE_CACHE: dict[str, Any] | None = None
_HW_PROBE_AT: float = 0.0


def invalidate_hw_probe_cache() -> None:
    """Clear the module-level hardware GPU probe cache."""
    global _HW_PROBE_CACHE, _HW_PROBE_AT
    with _HW_PROBE_LOCK:
        _HW_PROBE_CACHE = None
        _HW_PROBE_AT = 0.0


def _read_int_sysfs(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return int(text)
    except (OSError, ValueError):
        return None


def _read_str_sysfs(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return text or None
    except OSError:
        return None


def probe_amd_drm(drm_root: Path = DEFAULT_DRM_ROOT) -> list[dict[str, Any]]:
    """Read AMD GPU VRAM totals/usage directly from Linux DRM sysfs."""
    root = Path(drm_root)
    if not root.is_dir():
        return []
    seen: set[str] = set()
    gpus: list[dict[str, Any]] = []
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


def probe_nvidia_smi(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> tuple[list[dict[str, Any]], str | None]:
    """Query NVIDIA GPU VRAM via ``nvidia-smi`` without external dependencies."""
    smi = which_fn("nvidia-smi")
    if not smi:
        return [], None
    try:
        proc = run_fn(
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
    gpus: list[dict[str, Any]] = []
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


def probe_all_gpus(
    drm_root: Path = DEFAULT_DRM_ROOT,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Probe AMD (DRM sysfs) and NVIDIA (nvidia-smi) GPUs into one normalized doc."""
    amd_gpus = probe_amd_drm(drm_root)
    nv_gpus, nv_err = probe_nvidia_smi(which_fn=which_fn, run_fn=run_fn)
    combined: list[dict[str, Any]] = []
    next_idx = 0
    for item in (*amd_gpus, *nv_gpus):
        row = dict(item)
        row.setdefault("vendor_index", row.get("index", next_idx))
        row["index"] = next_idx
        combined.append(row)
        next_idx += 1
    tools: list[str] = []
    if amd_gpus:
        tools.append("drm")
    if nv_gpus or which_fn("nvidia-smi"):
        tools.append("nvidia-smi")
    if amd_gpus and nv_gpus:
        vendor: str | None = "mixed"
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


def probe_all_gpus_cached(
    *,
    ttl_seconds: float = PROBE_TTL_SECONDS,
    drm_root: Path = DEFAULT_DRM_ROOT,
    force: bool = False,
    probe_fn: Callable[[Path], dict[str, Any]] = probe_all_gpus,
) -> dict[str, Any]:
    """TTL-cached wrapper around ``probe_all_gpus`` for pre-spawn presence checks."""
    global _HW_PROBE_CACHE, _HW_PROBE_AT
    now = time.monotonic()
    if not force:
        with _HW_PROBE_LOCK:
            if _HW_PROBE_CACHE is not None and (now - _HW_PROBE_AT) < ttl_seconds:
                return dict(_HW_PROBE_CACHE)
    result = probe_fn(drm_root)
    with _HW_PROBE_LOCK:
        _HW_PROBE_CACHE = result
        _HW_PROBE_AT = time.monotonic()
    return dict(result)
