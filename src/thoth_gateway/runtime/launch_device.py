"""Vendor-, backend-, and argv-aware device target extraction for LaunchSpec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from thoth_gateway.runtime.launch_spec_models import ArgvItem, LaunchSpec

_ROCM_ENGINE_IDS = frozenset(
    {"unsloth_llama_rocm", "llama_rocm_rdna_boosts", "ik_llama_hip"}
)


@dataclass(frozen=True)
class LaunchDeviceTarget:
    """Normalized GPU/backend selection extracted from a compiled LaunchSpec."""

    mode: str  # "cpu", "all", or "explicit"
    vendor: Optional[str]  # "amd", "nvidia", or None
    backend: str  # "cpu", "rocm", "cuda", "vulkan", or "unknown"
    tokens: Tuple[str, ...] = ()
    visible_tokens: Tuple[str, ...] = ()
    icd_vendors: Tuple[str, ...] = ()
    device_arg: Optional[str] = None
    is_rocm: bool = False


def _extract_argv_flag(argv: Sequence[ArgvItem], flag: str) -> Optional[str]:
    """Return the last value supplied for ``--flag val`` or ``--flag=val``."""
    found: Optional[str] = None
    prefix = f"{flag}="
    items = list(argv or ())
    idx = 0
    while idx < len(items):
        item = items[idx]
        if isinstance(item, str):
            if item == flag and idx + 1 < len(items) and isinstance(items[idx + 1], str):
                found = items[idx + 1].strip()
                idx += 2
                continue
            if item.startswith(prefix):
                found = item[len(prefix) :].strip()
        idx += 1
    return found


def _parse_visible_tokens(raw: str) -> Tuple[str, ...]:
    return tuple(part.strip() for part in str(raw or "").split(",") if part.strip())


def _icd_vendors(vk_icd: str) -> Tuple[str, ...]:
    vendors: List[str] = []
    for part in str(vk_icd or "").split(":"):
        lower = part.strip().lower()
        if not lower:
            continue
        if "radeon" in lower or "amdvlk" in lower or "amd_icd" in lower:
            vendors.append("amd")
        elif "nvidia" in lower:
            vendors.append("nvidia")
    return tuple(vendors)


def launch_device_target(spec: "LaunchSpec") -> LaunchDeviceTarget:
    """Extract vendor-, backend-, and argv-aware device target from *spec*.

    Handles ROCm/HIP (``HIP_VISIBLE_DEVICES``, ``ROCR_VISIBLE_DEVICES``,
    ``GPU_DEVICE_ORDINAL``, ``--device ROCmN``), Vulkan (``VK_ICD_FILENAMES``,
    ``--device VulkanN``), and CUDA (``CUDA_VISIBLE_DEVICES``, ``--device CUDAN``)
    without pooling unrelated vendors when ``CUDA_VISIBLE_DEVICES`` is empty.
    """
    env_set = spec.env.set if spec.env and isinstance(spec.env.set, Mapping) else {}
    env_unset = set(spec.env.unset) if spec.env and spec.env.unset else set()
    engine_id = str(getattr(spec, "engine_id", "") or "").strip().lower()
    device_arg = _extract_argv_flag(getattr(spec, "argv", ()), "--device")
    device_lower = (device_arg or "").strip().lower()

    vk_icd = "" if "VK_ICD_FILENAMES" in env_unset else str(env_set.get("VK_ICD_FILENAMES") or "")
    icd_vendors = _icd_vendors(vk_icd)

    rocm_env_present = False
    rocm_visible_raw: Optional[str] = None
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if key in env_set and key not in env_unset:
            rocm_env_present = True
            if rocm_visible_raw is None:
                rocm_visible_raw = str(env_set.get(key) or "").strip()

    cuda_in_unset = "CUDA_VISIBLE_DEVICES" in env_unset
    cuda_in_set = "CUDA_VISIBLE_DEVICES" in env_set
    cuda_raw = str(env_set.get("CUDA_VISIBLE_DEVICES") or "").strip() if cuda_in_set else ""

    is_rocm_engine = (
        engine_id in _ROCM_ENGINE_IDS
        or "rocm" in engine_id
        or "hip" in engine_id
    )

    # 1. Explicit --device flag takes highest precedence.
    if device_lower in ("cpu", "none"):
        return LaunchDeviceTarget(
            mode="cpu",
            vendor=None,
            backend="cpu",
            device_arg=device_arg,
            is_rocm=False,
        )
    if device_lower.startswith("rocm") or device_lower.startswith("hip"):
        prefix_len = 4 if device_lower.startswith("rocm") else 3
        suffix = device_lower[prefix_len:].strip()
        vis = _parse_visible_tokens(rocm_visible_raw) if rocm_visible_raw else ()
        if suffix.isdigit() and vis:
            pos = int(suffix)
            mapped = (vis[pos],) if pos < len(vis) else (suffix,)
        elif suffix.isdigit():
            mapped = (suffix,)
        elif vis and vis != ("-1",):
            mapped = vis
        else:
            mapped = ()
        return LaunchDeviceTarget(
            mode="explicit" if mapped else "all",
            vendor="amd",
            backend="rocm",
            tokens=mapped or ("all",),
            visible_tokens=vis,
            device_arg=device_arg,
            is_rocm=True,
        )
    if device_lower.startswith("vulkan"):
        suffix = device_lower[6:].strip()
        if suffix.isdigit():
            idx = int(suffix)
            if len(icd_vendors) == 1:
                return LaunchDeviceTarget(
                    mode="explicit",
                    vendor=icd_vendors[0],
                    backend="vulkan",
                    tokens=(str(idx),),
                    icd_vendors=icd_vendors,
                    device_arg=device_arg,
                    is_rocm=False,
                )
            if len(icd_vendors) > 1 and idx < len(icd_vendors):
                return LaunchDeviceTarget(
                    mode="explicit",
                    vendor=icd_vendors[idx],
                    backend="vulkan",
                    tokens=("0",),
                    icd_vendors=icd_vendors,
                    device_arg=device_arg,
                    is_rocm=False,
                )
            return LaunchDeviceTarget(
                mode="explicit",
                vendor=None,
                backend="vulkan",
                tokens=(str(idx),),
                icd_vendors=icd_vendors,
                device_arg=device_arg,
                is_rocm=False,
            )
        unique_vendors = tuple(dict.fromkeys(icd_vendors))
        vendor = unique_vendors[0] if len(unique_vendors) == 1 else None
        return LaunchDeviceTarget(
            mode="all",
            vendor=vendor,
            backend="vulkan",
            tokens=("all",),
            icd_vendors=icd_vendors,
            device_arg=device_arg,
            is_rocm=False,
        )
    if device_lower.startswith("cuda"):
        suffix = device_lower[4:].strip()
        vis = _parse_visible_tokens(cuda_raw) if cuda_raw and cuda_raw.lower() != "all" else ()
        if suffix.isdigit() and vis:
            pos = int(suffix)
            mapped = (vis[pos],) if pos < len(vis) else (suffix,)
        elif suffix.isdigit():
            mapped = (suffix,)
        elif vis and vis != ("-1",):
            mapped = vis
        else:
            mapped = ()
        return LaunchDeviceTarget(
            mode="explicit" if mapped else "all",
            vendor="nvidia",
            backend="cuda",
            tokens=mapped or ("all",),
            visible_tokens=vis,
            device_arg=device_arg,
            is_rocm=False,
        )

    # 2. ROCm/HIP environment selection (no explicit --device).
    if rocm_env_present or is_rocm_engine:
        if rocm_visible_raw is not None:
            vis = _parse_visible_tokens(rocm_visible_raw)
            if not vis or vis == ("-1",):
                return LaunchDeviceTarget(
                    mode="cpu",
                    vendor="amd",
                    backend="rocm",
                    visible_tokens=vis,
                    device_arg=device_arg,
                    is_rocm=True,
                )
            return LaunchDeviceTarget(
                mode="explicit",
                vendor="amd",
                backend="rocm",
                tokens=vis,
                visible_tokens=vis,
                device_arg=device_arg,
                is_rocm=True,
            )
        return LaunchDeviceTarget(
            mode="all",
            vendor="amd",
            backend="rocm",
            tokens=("all",),
            device_arg=device_arg,
            is_rocm=True,
        )

    # 3. Vulkan ICD environment selection (no explicit --device).
    if icd_vendors:
        unique_vendors = tuple(dict.fromkeys(icd_vendors))
        vendor = unique_vendors[0] if len(unique_vendors) == 1 else None
        return LaunchDeviceTarget(
            mode="all",
            vendor=vendor,
            backend="vulkan",
            tokens=("all",),
            icd_vendors=icd_vendors,
            device_arg=device_arg,
            is_rocm=False,
        )

    # 4. CUDA environment selection.
    if cuda_in_unset:
        return LaunchDeviceTarget(mode="cpu", vendor=None, backend="cpu")
    if cuda_in_set:
        if not cuda_raw:
            return LaunchDeviceTarget(mode="cpu", vendor=None, backend="cpu")
        if cuda_raw.lower() == "all":
            return LaunchDeviceTarget(mode="all", vendor="nvidia", backend="cuda", tokens=("all",))
        tokens = _parse_visible_tokens(cuda_raw)
        if not tokens or tokens == ("-1",):
            return LaunchDeviceTarget(mode="cpu", vendor=None, backend="cpu")
        return LaunchDeviceTarget(
            mode="explicit",
            vendor="nvidia",
            backend="cuda",
            tokens=tokens,
            visible_tokens=tokens,
        )

    return LaunchDeviceTarget(mode="all", vendor=None, backend="unknown", tokens=("all",))


def launch_device_selection(spec: "LaunchSpec") -> Optional[Tuple[str, ...]]:
    """Device selection of a compiled launch, or ``None`` for CPU mode.

    Reads the launch's environment and ``--device`` contract (CUDA, ROCm/HIP,
    and Vulkan). ``("all",)`` marks an inherit launch that pins no narrower
    selection than its vendor pool; otherwise the tuple holds the selected
    numeric ids or UUIDs in launch order.
    """
    target = launch_device_target(spec)
    if target.mode == "cpu":
        return None
    if target.mode == "all":
        return ("all",)
    return target.tokens or ("all",)
