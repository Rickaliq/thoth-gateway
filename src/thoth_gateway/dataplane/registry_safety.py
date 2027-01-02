"""Safety guardrails, GPU fault classification, and cooldown helpers for ProcessRegistry."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from thoth_gateway.runtime.launch_env import resolve_amd_vk_icd
from thoth_gateway.runtime.launch_spec import (
    EnvSpec,
    LaunchSpec,
    _extract_argv_flag,
    launch_device_target,
)


class RegistryError(RuntimeError):
    """Engine start/lifecycle failure.

    ``http_status`` and ``payload()`` are optional overrides: a subclass may pin
    a status and a structured body (admission refusals do), while plain errors
    keep the historical queue-vs-engine status split.
    """

    @classmethod
    def response(cls, exc: BaseException) -> tuple[int, dict[str, Any], str]:
        """HTTP status, JSON body and observation code for a failed start.

        Admission refusals carry their own status, code and structured detail
        (for example ``INSUFFICIENT_VRAM``); ordinary engine errors keep the
        queue-vs-engine split and the byte-compatible ``{"error": ...}`` body.
        """
        status = int(getattr(exc, "http_status", 0) or 0)
        if not status:
            status = 429 if "queue" in str(exc) or "maximum loaded" in str(exc) else 502
        payload = exc.payload() if hasattr(exc, "payload") else {"error": str(exc)}
        trace_code = payload.get("code") or (
            "queue_timeout" if status == 429 else "engine_unavailable"
        )
        return status, dict(payload), str(trace_code).lower()


class RocmSafetyError(RegistryError):
    """A ROCm/HIP launch refused by the protected-desktop safety guard."""

    code = "ROCM_SAFETY_VIOLATION"
    http_status = 422

    def __init__(self, message: str, *, detail: Mapping[str, Any] | None = None) -> None:
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(message)

    def payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": str(self),
            "code": self.code,
            "detail": dict(self.detail),
        }


class GpuCooldownError(RegistryError):
    """A launch refused because its target GPU is cooling down after a fault."""

    code = "GPU_RESET_COOLDOWN"
    http_status = 503

    def __init__(self, message: str, *, detail: Mapping[str, Any] | None = None) -> None:
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(message)

    def payload(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "ok": False,
            "error": str(self),
            "code": self.code,
            "detail": dict(self.detail),
        }
        if "retry_after" in self.detail and self.detail["retry_after"] is not None:
            body["retry_after"] = self.detail["retry_after"]
        return body


class HardwareUnavailableError(RegistryError):
    """A launch refused because the requested GPU or device index is absent."""

    code = "HARDWARE_UNAVAILABLE"
    http_status = 503

    def __init__(self, message: str, *, detail: Mapping[str, Any] | None = None) -> None:
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(message)

    def payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": str(self),
            "code": self.code,
            "detail": dict(self.detail),
        }


DEFAULT_ROCM_PROTECTED_MARGIN_MIB = 2048
DEFAULT_ROCM_MIN_FIT_TARGET_MIB = 2048
DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB = 2048
DEFAULT_SIGABRT_COOLDOWN_SECONDS = 45.0
DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS = 10.0
DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS = 0.5
_VRAM_SETTLE_TOLERANCE_MIB = 256

_GPU_RESET_LOG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"vram is lost", re.IGNORECASE),
    re.compile(r"gpu reset", re.IGNORECASE),
    re.compile(r"mode1 reset", re.IGNORECASE),
    re.compile(r"amdgpu_job_timedout", re.IGNORECASE),
    re.compile(r"ring gfx", re.IGNORECASE),
    re.compile(r"failed to suspend process", re.IGNORECASE),
    re.compile(r"ggml_cuda_error", re.IGNORECASE),
    re.compile(r"\bhiperror\b", re.IGNORECASE),
    re.compile(r"svm_range", re.IGNORECASE),
    re.compile(r"init_user_pages", re.IGNORECASE),
    re.compile(r"mtmd_subcontext", re.IGNORECASE),
    re.compile(r"amdgpu:.*fault", re.IGNORECASE),
)
_ABNORMAL_EXIT_CODES = frozenset({-6, -7, -11, 134, 135, 139})

def _env_gib_bytes(name: str, default_gib: float) -> int:
    raw = os.environ.get(name, "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return int(val * 1024**3)
        except ValueError:
            pass
    return int(default_gib * 1024**3)


_GPU_ICD_BY_TARGET: dict[str, str] = {
    "amd": os.environ.get("THOTH_AMD_VK_ICD") or resolve_amd_vk_icd() or "/usr/share/vulkan/icd.d/radeon_icd.json",
    "nvidia": os.environ.get("THOTH_NVIDIA_VK_ICD", "/usr/share/vulkan/icd.d/nvidia_icd.json"),
}
_GPU_VRAM_LIMIT_BYTES: dict[str, int] = {
    "nvidia": _env_gib_bytes("THOTH_NVIDIA_VRAM_LIMIT_GIB", 7.8),
    "amd": _env_gib_bytes("THOTH_AMD_VRAM_LIMIT_GIB", 13.5),
}


def _classify_gpu_fault(
    exit_code: int | None,
    log_lines: Iterable[str],
    failure_reason: str | None = None,
    *,
    sigabrt_cooldown_seconds: float = DEFAULT_SIGABRT_COOLDOWN_SECONDS,
) -> dict[str, Any] | None:
    """Classify an engine exit/log tail as a GPU reset or abnormal crash."""
    blob_parts = [str(line) for line in log_lines]
    if failure_reason:
        blob_parts.append(str(failure_reason))
    blob = "\n".join(blob_parts)
    for pattern in _GPU_RESET_LOG_PATTERNS:
        match = pattern.search(blob)
        if match:
            return {
                "severity": "reset",
                "latched": True,
                "cooldown_seconds": None,
                "reason": f"GPU reset/driver fault detected ({match.group(0)})",
            }
    if exit_code is not None and int(exit_code) in _ABNORMAL_EXIT_CODES:
        return {
            "severity": "crash",
            "latched": False,
            "cooldown_seconds": max(1.0, float(sigabrt_cooldown_seconds)),
            "reason": f"Engine exited abnormally (code {exit_code})",
        }
    return None


def _argv_flag_present(argv: Iterable[Any], flag: str) -> bool:
    prefix = f"{flag}="
    for item in argv:
        if isinstance(item, str) and (item == flag or item.startswith(prefix)):
            return True
    return False


def _argv_bool_enabled(argv: list[Any], flag: str) -> bool:
    """Return True when ``--flag`` is enabled (bare flag or on/true/1/yes)."""
    prefix = f"{flag}="
    found = False
    for idx, item in enumerate(argv):
        if not isinstance(item, str):
            continue
        if item.startswith(prefix):
            val = item[len(prefix) :].strip().lower()
            found = val in ("on", "true", "1", "yes")
        elif item == flag:
            if idx + 1 < len(argv) and isinstance(argv[idx + 1], str):
                nxt = argv[idx + 1].strip().lower()
                if nxt.startswith("-"):
                    found = True
                else:
                    found = nxt in ("on", "true", "1", "yes")
            else:
                found = True
    return found


def _default_vram_used_mib_reader(path: str) -> int | None:
    try:
        raw = Path(path).read_text(encoding="utf-8").strip()
        return max(0, int(raw) // (1024 * 1024))
    except (OSError, ValueError):
        return None


def _discover_amd_vram_used_paths(drm_root: Path = Path("/sys/class/drm")) -> list[str]:
    if not drm_root.is_dir():
        return []
    seen: set[str] = set()
    paths: list[str] = []
    for dev in sorted(drm_root.glob("card*/device")):
        try:
            resolved = dev.resolve()
        except OSError:
            continue
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        try:
            vendor = (resolved / "vendor").read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if vendor == "0x1002" and (resolved / "mem_info_vram_used").is_file():
            paths.append(str(resolved / "mem_info_vram_used"))
    return paths


def _cooldown_key_for_spec(spec: LaunchSpec) -> str | None:
    target = launch_device_target(spec)
    if target.vendor in ("amd", "nvidia"):
        return target.vendor
    return None


def _normalize_target_gpu(raw: str | None) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    if not val or val == "auto":
        return "auto"
    if any(tok in val for tok in ("amd", "radeon", "rocm", "hip", "card0", "card1")):
        return "amd"
    if any(tok in val for tok in ("nvidia", "cuda", "geforce")):
        return "nvidia"
    if val in ("both", "cpu"):
        return val
    amd_aliases = {
        tok.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        for tok in os.environ.get("THOTH_GPU_ALIAS_AMD", "").split(",")
        if tok.strip()
    }
    if any(tok in val for tok in amd_aliases):
        return "amd"
    nvidia_aliases = {
        tok.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
        for tok in os.environ.get("THOTH_GPU_ALIAS_NVIDIA", "").split(",")
        if tok.strip()
    }
    if any(tok in val for tok in nvidia_aliases):
        return "nvidia"
    return None


def _normalize_cooldown_key(raw: str | None) -> str | None:
    if raw is None:
        return None
    norm = _normalize_target_gpu(raw)
    if norm in ("amd", "nvidia"):
        return norm
    val = str(raw).strip().lower()
    return val if val else None


def _infer_gpu_target_from_spec(spec: LaunchSpec) -> str | None:
    env_set = spec.env.set if spec.env and isinstance(spec.env.set, dict) else {}
    vk_icd = str(env_set.get("VK_ICD_FILENAMES") or "").lower()
    if "radeon_icd" in vk_icd:
        return "amd"
    if "nvidia_icd" in vk_icd:
        return "nvidia"
    return None


def _model_weight_bytes_from_argv(argv: list[Any]) -> int | None:
    for idx, item in enumerate(argv):
        if str(item) in ("-m", "--model") and idx + 1 < len(argv):
            candidate = str(argv[idx + 1])
            if candidate and os.path.isfile(candidate):
                try:
                    return os.path.getsize(candidate)
                except OSError:
                    return None
    return None


def _apply_gpu_target_to_spec(spec: LaunchSpec, target_gpu: str) -> None:
    icd = _GPU_ICD_BY_TARGET.get(target_gpu)
    if not icd:
        return
    weight_bytes = _model_weight_bytes_from_argv(spec.argv)
    limit = _GPU_VRAM_LIMIT_BYTES.get(target_gpu)
    if weight_bytes is not None and limit is not None and weight_bytes > limit:
        raise RegistryError(
            f"model '{spec.model_id}' ({weight_bytes / (1024**3):.2f} GiB weights) "
            f"exceeds {target_gpu} VRAM limit ({limit / (1024**3):.1f} GiB)"
        )
    if spec.env is None:
        spec.env = EnvSpec()
    spec.env.set["VK_ICD_FILENAMES"] = icd
    spec.env.set["CUDA_VISIBLE_DEVICES"] = ""
    if "VK_ICD_FILENAMES" in spec.env.unset:
        spec.env.unset.remove("VK_ICD_FILENAMES")
    if "CUDA_VISIBLE_DEVICES" in spec.env.unset:
        spec.env.unset.remove("CUDA_VISIBLE_DEVICES")
    argv = list(spec.argv)
    replaced = False
    for idx, item in enumerate(argv):
        if str(item) == "--device" and idx + 1 < len(argv):
            argv[idx + 1] = "Vulkan0"
            replaced = True
            break
    if not replaced:
        argv.extend(["--device", "Vulkan0"])
    spec.argv = argv


def is_protected_desktop_amd(spec: LaunchSpec, admission: Any | None) -> bool:
    target = launch_device_target(spec)
    if target.vendor != "amd":
        return False
    if admission is None:
        return True
    fn = getattr(admission, "effective_margin_mib", None)
    if not callable(fn):
        return True
    try:
        return int(fn("amd")) >= DEFAULT_ROCM_PROTECTED_MARGIN_MIB
    except Exception:  # fail closed on protected desktop
        return True


def check_rocm_safety(
    spec: LaunchSpec,
    *,
    admission: Any | None,
    activities: Any,
    log: logging.Logger,
) -> None:
    """Fail closed on unsafe ROCm/HIP launches targeting protected-desktop AMD GPUs."""
    target = launch_device_target(spec)
    if not target.is_rocm:
        return
    if not is_protected_desktop_amd(spec, admission):
        return
    argv = list(spec.argv or ())
    fit_enabled = _argv_bool_enabled(argv, "--fit")
    fit_target_raw = _extract_argv_flag(argv, "--fit-target")
    fit_target: int | None = None
    if fit_target_raw is not None:
        try:
            fit_target = int(fit_target_raw)
        except ValueError:
            fit_target = None

    mmproj_raw = _extract_argv_flag(argv, "--mmproj")
    mmproj_cpu = _argv_flag_present(argv, "--no-mmproj-offload") or (
        _extract_argv_flag(argv, "--mmproj-offload") or ""
    ).strip().lower() in ("off", "false", "0", "no")

    ngl_raw = _extract_argv_flag(argv, "--n-gpu-layers") or _extract_argv_flag(argv, "-ngl")
    aggressive_ngl = False
    if ngl_raw is not None:
        norm_ngl = ngl_raw.strip().lower()
        if norm_ngl in ("99", "all", "-1"):
            aggressive_ngl = True
        else:
            try:
                aggressive_ngl = int(norm_ngl) > 0
            except ValueError:
                aggressive_ngl = True
    else:
        aggressive_ngl = True

    def _reject(reason: str, **extra: Any) -> None:
        detail = {
            "model": spec.model_id,
            "engine": spec.engine_id,
            "backend": target.backend,
            "device": target.device_arg,
            "fit_enabled": fit_enabled,
            "fit_target_mib": fit_target,
            "mmproj": bool(mmproj_raw),
            "mmproj_cpu": mmproj_cpu,
            "n_gpu_layers": ngl_raw,
            "min_fit_target_mib": DEFAULT_ROCM_MIN_FIT_TARGET_MIB,
            "recommended_fit_target_mib": DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB,
            **extra,
        }
        activities.append(
            {"type": "rocm_safety_rejected", **detail, "reason": reason, "timestamp": time.time()}
        )
        raise RocmSafetyError(reason, detail=detail)

    if mmproj_raw and not mmproj_cpu:
        if not fit_enabled or fit_target is None or fit_target < DEFAULT_ROCM_MIN_FIT_TARGET_MIB:
            _reject(
                f"ROCm/HIP launch for '{spec.model_id}' uses --mmproj on protected-desktop "
                "AMD GPU without --no-mmproj-offload or --fit on --fit-target >= "
                f"{DEFAULT_ROCM_MIN_FIT_TARGET_MIB} MiB."
            )

    if aggressive_ngl and (
        not fit_enabled or fit_target is None or fit_target < DEFAULT_ROCM_MIN_FIT_TARGET_MIB
    ):
        _reject(
            f"ROCm/HIP launch for '{spec.model_id}' offloads layers to protected-desktop "
            "AMD GPU without --fit on --fit-target >= "
            f"{DEFAULT_ROCM_MIN_FIT_TARGET_MIB} MiB (got --fit={fit_enabled}, "
            f"--fit-target={fit_target_raw!r})."
        )

    if (
        fit_enabled
        and fit_target is not None
        and DEFAULT_ROCM_MIN_FIT_TARGET_MIB <= fit_target < DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB
    ):
        warning = (
            f"ROCm/HIP launch for '{spec.model_id}' uses --fit-target {fit_target} MiB "
            f"below recommended desktop reserve {DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB} MiB."
        )
        log.warning(warning)
        activities.append(
            {
                "type": "rocm_safety_warning",
                "model": spec.model_id,
                "fit_target_mib": fit_target,
                "recommended_fit_target_mib": DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB,
                "reason": warning,
                "timestamp": time.time(),
            }
        )


async def probe_live_gpus(
    *,
    hardware_probe: Callable[[], Any] | None,
    admission: Any | None,
) -> Mapping[str, Any]:
    if hardware_probe is not None:
        res = hardware_probe()
        return await res if inspect.isawaitable(res) else res
    if admission is not None and callable(getattr(admission, "_probe", None)):
        return await admission._probe()
    from thoth_gateway.dataplane.vram import probe_all_gpus_cached

    return await asyncio.to_thread(probe_all_gpus_cached)


async def check_hardware_presence(
    spec: LaunchSpec,
    *,
    probe_fn: Callable[[], Any],
    device_lister: Callable[[LaunchSpec], Any] | None,
    activities: Any,
) -> None:
    """Fail closed before spawning when a requested GPU or device index is absent."""
    target = launch_device_target(spec)
    if target.mode == "cpu":
        return
    requires_gpu = target.vendor in ("amd", "nvidia") or target.backend in (
        "vulkan",
        "rocm",
        "cuda",
    )
    if not requires_gpu:
        return

    probe = await probe_fn()
    gpus = [dict(item) for item in (probe.get("gpus") or []) if isinstance(item, Mapping)]
    pool = gpus
    if target.vendor:
        pool = [
            item
            for item in gpus
            if str(item.get("vendor") or "").strip().lower() == target.vendor
        ]
        if not pool:
            detail = {
                "model": spec.model_id,
                "engine": spec.engine_id,
                "backend": target.backend,
                "vendor": target.vendor,
                "device": target.device_arg,
                "available_devices": [
                    {
                        "index": g.get("index"),
                        "vendor_index": g.get("vendor_index"),
                        "vendor": g.get("vendor"),
                        "name": g.get("name"),
                    }
                    for g in gpus
                ],
                "probe_error": probe.get("error"),
            }
            msg = (
                f"Requested {target.vendor.upper()} GPU for model '{spec.model_id}' "
                f"(backend={target.backend}, device={target.device_arg or 'auto'}) is not available."
            )
            activities.append(
                {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
            )
            raise HardwareUnavailableError(msg, detail=detail)
    elif target.backend == "vulkan" and not pool:
        detail = {
            "model": spec.model_id,
            "engine": spec.engine_id,
            "backend": target.backend,
            "vendor": None,
            "device": target.device_arg,
            "available_devices": [],
            "probe_error": probe.get("error"),
        }
        msg = (
            f"Requested Vulkan device '{target.device_arg or 'auto'}' for model "
            f"'{spec.model_id}' is not available (no GPUs detected)."
        )
        activities.append(
            {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
        )
        raise HardwareUnavailableError(msg, detail=detail)

    if target.mode == "explicit" and target.tokens:
        by_vendor_index = {
            int(item["vendor_index"]): item
            for item in pool
            if item.get("vendor_index") is not None
        }
        by_index = {
            int(item["index"]): item
            for item in pool
            if item.get("index") is not None
        }
        identities = {
            str(val).strip().lower()
            for item in pool
            for val in (item.get("uuid"), item.get("pci_slot"))
            if val
        }
        missing: list[str] = []
        for tok in target.tokens:
            if tok.lstrip("-").isdigit():
                idx = int(tok)
                found = (
                    by_vendor_index.get(idx)
                    if target.vendor
                    else by_index.get(idx) or by_vendor_index.get(idx)
                )
                if found is None:
                    missing.append(tok)
            elif tok.strip().lower() not in identities:
                missing.append(tok)
        if missing:
            detail = {
                "model": spec.model_id,
                "engine": spec.engine_id,
                "backend": target.backend,
                "vendor": target.vendor,
                "device": target.device_arg,
                "missing_devices": missing,
                "available_devices": [
                    {
                        "index": g.get("index"),
                        "vendor_index": g.get("vendor_index"),
                        "vendor": g.get("vendor"),
                        "name": g.get("name"),
                    }
                    for g in pool
                ],
            }
            msg = (
                f"Requested device '{target.device_arg or ','.join(missing)}' for model "
                f"'{spec.model_id}' is not available (found {len(pool)} "
                f"{target.vendor or 'GPU'} device(s))."
            )
            activities.append(
                {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
            )
            raise HardwareUnavailableError(msg, detail=detail)

    if device_lister is not None and target.device_arg:
        listed_res = device_lister(spec)
        listed = await listed_res if inspect.isawaitable(listed_res) else listed_res
        if listed is not None:
            norm_listed = {str(d).strip().lower() for d in listed if str(d).strip()}
            if target.device_arg.strip().lower() not in norm_listed:
                detail = {
                    "model": spec.model_id,
                    "engine": spec.engine_id,
                    "backend": target.backend,
                    "vendor": target.vendor,
                    "device": target.device_arg,
                    "listed_devices": list(listed),
                }
                msg = (
                    f"Requested device '{target.device_arg}' for model '{spec.model_id}' "
                    f"is not reported by device list ({list(listed)})."
                )
                activities.append(
                    {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
                )
                raise HardwareUnavailableError(msg, detail=detail)


def prune_expired_cooldowns(cooldowns: dict[str, dict[str, Any]]) -> None:
    now = time.monotonic()
    expired = [
        key
        for key, entry in cooldowns.items()
        if not entry.get("latched")
        and entry.get("until_monotonic") is not None
        and now >= float(entry["until_monotonic"])
    ]
    for key in expired:
        cooldowns.pop(key, None)


def cooldown_status(cooldowns: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Return active GPU fault cooldowns with remaining retry_after seconds."""
    prune_expired_cooldowns(cooldowns)
    now = time.monotonic()
    rows: list[dict[str, Any]] = []
    for key, entry in sorted(cooldowns.items()):
        until = entry.get("until_monotonic")
        retry_after = (
            None if entry.get("latched") or until is None else round(max(0.0, float(until) - now), 2)
        )
        rows.append(
            {
                "device": key,
                "reason": entry.get("reason"),
                "severity": entry.get("severity"),
                "latched": bool(entry.get("latched")),
                "retry_after": retry_after,
                "opened_at": entry.get("opened_at"),
                "model": entry.get("model"),
                "exit_code": entry.get("exit_code"),
                "pid": entry.get("pid"),
            }
        )
    return rows


def clear_gpu_cooldown(
    cooldowns: dict[str, dict[str, Any]],
    activities: Any,
    device: str | None = None,
) -> list[str]:
    """Clear one GPU cooldown (or all active cooldowns when *device* is None)."""
    if device is None or str(device).strip().lower() in ("", "all"):
        cleared = sorted(cooldowns.keys())
        cooldowns.clear()
    else:
        key = _normalize_cooldown_key(device)
        cleared = [key] if key and cooldowns.pop(key, None) is not None else []
    if cleared:
        activities.append(
            {
                "type": "gpu_cooldown_cleared",
                "devices": cleared,
                "timestamp": time.time(),
            }
        )
    return cleared


def check_gpu_cooldown(cooldowns: dict[str, dict[str, Any]], spec: LaunchSpec) -> None:
    prune_expired_cooldowns(cooldowns)
    key = _cooldown_key_for_spec(spec)
    if not key:
        return
    entry = cooldowns.get(key)
    if entry is None:
        return
    now = time.monotonic()
    until = entry.get("until_monotonic")
    retry_after = (
        None if entry.get("latched") or until is None else round(max(0.1, float(until) - now), 2)
    )
    detail = {
        "device": key,
        "model": spec.model_id,
        "reason": entry.get("reason"),
        "severity": entry.get("severity"),
        "latched": bool(entry.get("latched")),
        "retry_after": retry_after,
        "source_model": entry.get("model"),
    }
    if entry.get("latched"):
        msg = (
            f"GPU '{key}' is latched in reset cooldown ({entry.get('reason')}); "
            "clear via POST /api/admin/gpu-cooldown/clear after verifying driver health."
        )
    else:
        msg = (
            f"GPU '{key}' is in post-crash cooldown ({entry.get('reason')}); "
            f"retry in {retry_after:.1f}s."
        )
    raise GpuCooldownError(msg, detail=detail)


def inspect_generation_fault(
    generation: Any,
    cooldowns: dict[str, dict[str, Any]],
    activities: Any,
    *,
    sigabrt_cooldown_seconds: float,
    hint: str | None = None,
    log: logging.Logger,
) -> dict[str, Any] | None:
    """Classify a generation's exit code/logs and open a GPU cooldown if faulted."""
    key = generation.gpu_cooldown_key
    if not key:
        return None
    exit_code = generation.exit_code
    if exit_code is None and generation.process is not None:
        try:
            polled = generation.process.poll()
        except Exception:
            polled = None
        if polled is not None:
            exit_code = polled
            generation.exit_code = polled
    log_tail = generation.logs.values()[-40:] if getattr(generation, "logs", None) is not None else []
    info = _classify_gpu_fault(
        exit_code,
        log_tail,
        hint or generation.failure_reason,
        sigabrt_cooldown_seconds=sigabrt_cooldown_seconds,
    )
    if info is None:
        return None
    existing = cooldowns.get(key)
    # Never downgrade a latched reset cooldown to a timed crash cooldown.
    if existing and existing.get("latched") and not info.get("latched"):
        return existing
    until = (
        None
        if info.get("latched")
        else time.monotonic() + float(info.get("cooldown_seconds") or sigabrt_cooldown_seconds)
    )
    entry = {
        "device": key,
        "reason": info["reason"],
        "severity": info["severity"],
        "latched": bool(info.get("latched")),
        "until_monotonic": until,
        "opened_at": time.time(),
        "model": generation.model_id,
        "exit_code": exit_code,
        "pid": getattr(getattr(generation, "process", None), "pid", None),
    }
    cooldowns[key] = entry
    log.error("GPU cooldown opened device=%s severity=%s reason=%s", key, entry["severity"], entry["reason"])
    activities.append(
        {
            "type": "gpu_cooldown_opened",
            "device": key,
            "severity": entry["severity"],
            "latched": entry["latched"],
            "reason": entry["reason"],
            "model": generation.model_id,
            "exit_code": exit_code,
            "timestamp": time.time(),
        }
    )
    return entry


def read_total_vram_used_mib(
    paths: list[str],
    reader: Callable[[str], int | None],
) -> int | None:
    if not paths:
        return None
    total = 0
    got_any = False
    for path in paths:
        val = reader(path)
        if val is not None:
            total += max(0, int(val))
            got_any = True
    return total if got_any else None


async def wait_vram_settled(
    generation: Any,
    *,
    reader: Callable[[str], int | None],
    settle_timeout: float,
    terminate_cooldown: float,
    log: logging.Logger,
) -> None:
    if not generation.is_rocm:
        return
    paths = list(generation.vram_used_paths)
    baseline = generation.vram_baseline_mib
    if paths and settle_timeout > 0:
        deadline = time.monotonic() + settle_timeout
        prev_val: int | None = None
        saw_drop = False
        settled = False
        while time.monotonic() < deadline:
            cur = read_total_vram_used_mib(paths, reader)
            if cur is None:
                settled = True
                break
            if baseline is not None and cur <= baseline + _VRAM_SETTLE_TOLERANCE_MIB:
                settled = True
                break
            if prev_val is not None:
                if cur < prev_val - 64:
                    saw_drop = True
                elif baseline is None and saw_drop and abs(cur - prev_val) <= 32:
                    settled = True
                    break
            prev_val = cur
            await asyncio.sleep(0.25)
        if not settled:
            log.warning(
                "AMD/ROCm VRAM did not settle within %.1fs after terminating model=%s (baseline=%s)",
                settle_timeout,
                generation.model_id,
                baseline,
            )
    if terminate_cooldown > 0:
        await asyncio.sleep(terminate_cooldown)
