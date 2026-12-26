"""Process generations for Studio's native inference proxy.

Behavior adapted from llama-swap's process/log monitoring design (MIT), using
Studio's structured LaunchSpec as the source of truth.
"""

from __future__ import annotations

import asyncio
import codecs
import ctypes
import inspect
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

import httpx

from logging import getLogger as get_logger
from thoth_gateway.runtime.launch_spec import (
    EnvSpec,
    LaunchSpec,
    _extract_argv_flag,
    launch_device_target,
)
from thoth_gateway.dataplane.ring import EventRing
from thoth_gateway.dataplane.state_lease import StateLeaseStore, read_proc_start_ticks

logger = get_logger(__name__)

_PR_SET_PDEATHSIG = 1
_LIBC = None
if sys.platform.startswith("linux"):
    try:
        _LIBC = ctypes.CDLL(None)
    except OSError:
        _LIBC = None


def _make_pdeathsig_preexec(parent_pid: int) -> Optional[Callable[[], None]]:
    """Return a preexec_fn that delivers SIGTERM to the child if the parent dies."""
    libc = _LIBC
    if libc is None:
        return None

    def _set_pdeathsig() -> None:
        try:
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        except Exception:
            return
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)

    return _set_pdeathsig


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

    def __init__(self, message: str, *, detail: Optional[Mapping[str, Any]] = None) -> None:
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

    def __init__(self, message: str, *, detail: Optional[Mapping[str, Any]] = None) -> None:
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

    def __init__(self, message: str, *, detail: Optional[Mapping[str, Any]] = None) -> None:
        self.detail: dict[str, Any] = dict(detail or {})
        super().__init__(message)

    def payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": str(self),
            "code": self.code,
            "detail": dict(self.detail),
        }


DEFAULT_ROCM_PROTECTED_MARGIN_MIB = 2560
DEFAULT_ROCM_MIN_FIT_TARGET_MIB = 2048
DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB = 2560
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


def _classify_gpu_fault(
    exit_code: Optional[int],
    log_lines: Iterable[str],
    failure_reason: Optional[str] = None,
    *,
    sigabrt_cooldown_seconds: float = DEFAULT_SIGABRT_COOLDOWN_SECONDS,
) -> Optional[dict[str, Any]]:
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


def _default_vram_used_mib_reader(path: str) -> Optional[int]:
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


def _cooldown_key_for_spec(spec: LaunchSpec) -> Optional[str]:
    target = launch_device_target(spec)
    if target.vendor in ("amd", "nvidia"):
        return target.vendor
    return None


def _normalize_cooldown_key(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    norm = _normalize_target_gpu(raw)
    if norm == "rx6800":
        return "amd"
    if norm == "gtx1070":
        return "nvidia"
    val = str(raw).strip().lower()
    return val if val else None


_GPU_ICD_BY_TARGET: dict[str, str] = {
    "rx6800": "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
    "gtx1070": "/usr/share/vulkan/icd.d/nvidia_icd.json",
}
_GPU_VRAM_LIMIT_BYTES: dict[str, int] = {
    "gtx1070": int(7.8 * 1024**3),
    "rx6800": int(13.5 * 1024**3),
}


def _normalize_target_gpu(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    val = str(raw).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    if not val or val == "auto":
        return "auto"
    if any(tok in val for tok in ("rx6800", "6800", "amd", "radeon", "card0", "card1")):
        return "rx6800"
    if any(tok in val for tok in ("gtx1070", "1070", "nvidia", "cuda", "geforce")):
        return "gtx1070"
    if val in ("both", "cpu"):
        return val
    return None


def _infer_gpu_target_from_spec(spec: LaunchSpec) -> Optional[str]:
    env_set = spec.env.set if spec.env and isinstance(spec.env.set, dict) else {}
    vk_icd = str(env_set.get("VK_ICD_FILENAMES") or "").lower()
    if "radeon_icd" in vk_icd:
        return "rx6800"
    if "nvidia_icd" in vk_icd:
        return "gtx1070"
    return None


def _model_weight_bytes_from_argv(argv: list[Any]) -> Optional[int]:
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


# Captured payloads are deliberately memory-only: they are never written to the
# accounting database or logs. The window is small and bodies are capped so an
# operator can replay a recent request without turning the proxy into a
# transcript store.
CAPTURE_MAX_REQUESTS = 200
CAPTURE_MAX_BODY_BYTES = 256 * 1024
_SENSITIVE_CAPTURE_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "anthropic-api-key",
        "openai-api-key",
        "x-auth-token",
        "x-access-token",
    }
)
_SENSITIVE_HEADER_TOKENS = frozenset(
    {"authorization", "auth", "key", "token", "secret", "cookie", "password"}
)
_SKIP_CAPTURE_HEADERS = frozenset(
    {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}
)


def _is_sensitive_capture_header(name: str) -> bool:
    if name in _SENSITIVE_CAPTURE_HEADERS:
        return True
    # Vendor keys use names such as x-custom-api-key or x-goog-api-key.
    tokens = [part for part in re.split(r"[-_]+", name) if part]
    return any(token in _SENSITIVE_HEADER_TOKENS for token in tokens)


def _sanitize_captured_headers(headers: Any) -> tuple[dict[str, str], list[str]]:
    if not isinstance(headers, Mapping):
        return {}, []
    captured: dict[str, str] = {}
    redacted: list[str] = []
    for name, value in headers.items():
        lower = str(name).strip().lower()
        if not lower:
            continue
        if _is_sensitive_capture_header(lower):
            redacted.append(lower)
            continue
        if lower in _SKIP_CAPTURE_HEADERS:
            continue
        captured[lower] = str(value)
    return captured, redacted


_SENSITIVE_ENV_TOKENS = frozenset(
    {
        "token",
        "secret",
        "password",
        "passwd",
        "pwd",
        "credential",
        "credentials",
        "key",
        "apikey",
        "auth",
        "bearer",
        "cookie",
        "private",
    }
)


def _is_sensitive_env_name(name: str) -> bool:
    tokens = [part.lower() for part in re.split(r"[^A-Za-z0-9]+", str(name or "")) if part]
    return any(tok in _SENSITIVE_ENV_TOKENS for tok in tokens)


def redact_runtime_env(values: Mapping[str, Any]) -> dict[str, str]:
    """Return a copy of *values* with secret-bearing env vars redacted."""
    return {
        str(k): ("***" if _is_sensitive_env_name(str(k)) else str(v))
        for k, v in values.items()
    }


def _capture_body_text(body: Any) -> tuple[Optional[str], bool]:
    if body is None or body == b"" or body == "":
        return None, False
    if isinstance(body, bytes):
        raw = body
    else:
        raw = str(body).encode("utf-8", "replace")
    truncated = len(raw) > CAPTURE_MAX_BODY_BYTES
    return raw[:CAPTURE_MAX_BODY_BYTES].decode("utf-8", "replace"), truncated


# Engines explicitly known to expose no /health route. For these only, a
# persistent 404 on /health falls back to probing "/" for liveness. Every
# engine Studio ships (llama.cpp family, vllm, sglang, lmdeploy, audio.cpp)
# serves /health that reports load completion, so this set is deliberately
# empty; add an engine id only after verifying it has no health endpoint.
ENGINES_WITHOUT_HEALTH_ROUTE: frozenset[str] = frozenset({"koboldcpp"})


@dataclass
class Generation:
    model_id: str
    revision: str
    port: int
    process: subprocess.Popen[str]
    engine_id: str = ""
    engine_install_id: str = ""
    created_at: float = field(default_factory=time.time)
    stats_since: float = field(default_factory=time.time)
    ready: bool = False
    loading_progress: Optional[float] = None
    draining: bool = False
    inflight: int = 0
    request_count: int = 0
    error_count: int = 0
    client_error_count: int = 0
    server_error_count: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_tokens_cached: int = 0
    input_tokens_cache_known: int = 0
    confirmed_requests: int = 0
    partial_requests: int = 0
    cache_known_requests: int = 0
    latency_total_ms: float = 0.0
    latency_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    ttft_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    decode_samples: EventRing[float] = field(default_factory=lambda: EventRing(1000))
    # Completion-attributed output increments for explicit rolling windows.
    output_events: deque[tuple[float, int]] = field(default_factory=deque)
    last_used: float = field(default_factory=time.monotonic)
    logs: EventRing[str] = field(default_factory=lambda: EventRing(2000))
    exit_code: Optional[int] = None
    failure_reason: Optional[str] = None
    log_truncated_bytes: int = 0
    # Additive GPU observation: filled by the admission observer once the
    # generation is ready, and by admission itself for the selected devices.
    vram: Optional[dict[str, Any]] = None
    # Opaque VRAM-admission reservation; released on terminate (and at ready
    # observation, when the probe already reflects the loaded model).
    admission_token: Optional[Any] = field(default=None, repr=False)
    lease_expires_at: Optional[float] = None
    lease_owner: Optional[str] = None
    always_resident: bool = False
    ttl_seconds: Optional[float] = None
    health_path: Optional[str] = None
    is_rocm: bool = False
    gpu_cooldown_key: Optional[str] = None
    vram_used_paths: list[str] = field(default_factory=list)
    vram_baseline_mib: Optional[int] = None
    launched_argv: list[str] = field(default_factory=list)
    launched_env: dict[str, str] = field(default_factory=dict)
    launched_env_unset: list[str] = field(default_factory=list)
    config_sha256: str = ""
    hardware_id: str = ""
    canonical_role_id: str = ""
    device: str = ""
    _partial_log: dict[str, int] = field(default_factory=dict, repr=False)
    _terminated: bool = False
    _terminate_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    _watch_task: Optional[asyncio.Task] = field(default=None, repr=False)
    _drained: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _log_tasks: list[asyncio.Task[None]] = field(default_factory=list, repr=False)

    @property
    def upstream(self) -> str:
        return f"http://127.0.0.1:{self.port}"


LaunchFactory = Callable[[str], Awaitable[tuple[LaunchSpec, str, Optional[str]]]]


class ProcessRegistry:
    def __init__(
        self,
        launch_factory: LaunchFactory,
        *,
        readiness_timeout: float = 2700.0,
        drain_timeout: float = 30.0,
        idle_ttl: Optional[float] = None,
        max_loaded_models: Optional[int] = None,
        per_model_concurrency: Optional[int] = None,
        queue_timeout: float = 30.0,
        admission: Optional[Any] = None,
        state_dir: Optional[str | Path] = None,
        always_resident_models: Optional[Iterable[str]] = None,
        vram_used_reader: Optional[Callable[[str], Optional[int]]] = None,
        vram_settle_timeout: float = DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS,
        rocm_terminate_cooldown: float = DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS,
        sigabrt_cooldown_seconds: float = DEFAULT_SIGABRT_COOLDOWN_SECONDS,
        hardware_probe: Optional[Callable[[], Any]] = None,
        device_lister: Optional[Callable[[LaunchSpec], Any]] = None,
    ) -> None:
        self._launch_factory = launch_factory
        self.readiness_timeout = readiness_timeout
        self.drain_timeout = drain_timeout
        self.idle_ttl = idle_ttl
        self.max_loaded_models = max_loaded_models
        self.per_model_concurrency = per_model_concurrency
        self.queue_timeout = queue_timeout
        self._lease_store: Optional[StateLeaseStore] = (
            StateLeaseStore(state_dir) if state_dir else None
        )
        self._active: dict[str, Generation] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._loads: dict[str, asyncio.Task] = {}
        self._waiters: dict[asyncio.Task, int] = {}
        self._stops: dict[str, asyncio.Task] = {}
        self._failed: dict[str, Generation] = {}
        self._request_slots: dict[str, asyncio.Semaphore] = {}
        # Generations whose process is spawned but not yet ready. Reported in
        # snapshots with llama-swap's "loading" state.
        self._starting: dict[str, Generation] = {}
        # Includes draining generations, not only the currently routed one.
        # Shutdown must never leave a replaced process group behind.
        self._generations: dict[int, Generation] = {}
        self.activities: EventRing[dict[str, Any]] = EventRing(1000)
        self.requests: EventRing[dict[str, Any]] = EventRing(100)
        # Request-id -> captured method/path/headers/body for replay/export.
        # Bounded and in-memory only (never persisted by accounting).
        self.replay_payloads: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._closed = False
        self._reaper: Optional[asyncio.Task[None]] = None
        self._background: set[asyncio.Task[None]] = set()
        self._observer: Optional[Callable[[LaunchSpec, str, int], None]] = None
        self._spec_overrides: dict[str, dict[str, Any]] = {}
        self._gpu_overrides: dict[str, str] = {}
        self._active_gpu_targets: dict[str, str] = {}
        self._always_resident_models: set[str] = set(always_resident_models or ())
        self._gpu_cooldowns: dict[str, dict[str, Any]] = {}
        self._vram_used_reader = vram_used_reader or _default_vram_used_mib_reader
        self.vram_settle_timeout = max(0.0, float(vram_settle_timeout))
        self.rocm_terminate_cooldown = max(0.0, float(rocm_terminate_cooldown))
        self.sigabrt_cooldown_seconds = max(1.0, float(sigabrt_cooldown_seconds))
        self._hardware_probe = hardware_probe
        self._device_lister = device_lister
        # VRAM admission runs after the LaunchSpec is known and before any
        # process is spawned. It is optional so CPU-only and test registries are
        # unchanged; ``off`` is the manager's default.
        self._admission = admission
        if admission is not None:
            binder = getattr(admission, "bind_activity", None)
            if binder is not None:
                binder(self._record_admission_activity)

    @property
    def vram(self) -> Optional[Any]:
        """Expose the wired VRAM admission controller for admin endpoints."""
        return self._admission

    def _is_protected_desktop_amd(self, spec: LaunchSpec) -> bool:
        target = launch_device_target(spec)
        if target.vendor != "amd":
            return False
        if self._admission is None:
            return True
        fn = getattr(self._admission, "effective_margin_mib", None)
        if not callable(fn):
            return True
        try:
            return int(fn("amd")) >= DEFAULT_ROCM_PROTECTED_MARGIN_MIB
        except Exception:  # noqa: BLE001 - fail closed on protected desktop
            return True

    def _check_rocm_safety(self, spec: LaunchSpec) -> None:
        """Fail closed on unsafe ROCm/HIP launches targeting protected-desktop AMD GPUs."""
        target = launch_device_target(spec)
        if not target.is_rocm:
            return
        if not self._is_protected_desktop_amd(spec):
            return
        argv = list(spec.argv or ())
        fit_enabled = _argv_bool_enabled(argv, "--fit")
        fit_target_raw = _extract_argv_flag(argv, "--fit-target")
        fit_target: Optional[int] = None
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
            self.activities.append(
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
            logger.warning(warning)
            self.activities.append(
                {
                    "type": "rocm_safety_warning",
                    "model": spec.model_id,
                    "fit_target_mib": fit_target,
                    "recommended_fit_target_mib": DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB,
                    "reason": warning,
                    "timestamp": time.time(),
                }
            )

    async def _probe_live_gpus(self) -> Mapping[str, Any]:
        if self._hardware_probe is not None:
            res = self._hardware_probe()
            return await res if inspect.isawaitable(res) else res
        if self._admission is not None and callable(getattr(self._admission, "_probe", None)):
            return await self._admission._probe()
        from thoth_gateway.dataplane.vram import probe_all_gpus_cached

        return await asyncio.to_thread(probe_all_gpus_cached)

    async def _check_hardware_presence(self, spec: LaunchSpec) -> None:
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

        probe = await self._probe_live_gpus()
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
                self.activities.append(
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
            self.activities.append(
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
                self.activities.append(
                    {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
                )
                raise HardwareUnavailableError(msg, detail=detail)

        if self._device_lister is not None and target.device_arg:
            listed_res = self._device_lister(spec)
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
                    self.activities.append(
                        {"type": "hardware_unavailable", **detail, "reason": msg, "timestamp": time.time()}
                    )
                    raise HardwareUnavailableError(msg, detail=detail)

    def _prune_expired_cooldowns(self) -> None:
        now = time.monotonic()
        expired = [
            key
            for key, entry in self._gpu_cooldowns.items()
            if not entry.get("latched")
            and entry.get("until_monotonic") is not None
            and now >= float(entry["until_monotonic"])
        ]
        for key in expired:
            self._gpu_cooldowns.pop(key, None)

    def cooldown_status(self) -> list[dict[str, Any]]:
        """Return active GPU fault cooldowns with remaining retry_after seconds."""
        self._prune_expired_cooldowns()
        now = time.monotonic()
        rows: list[dict[str, Any]] = []
        for key, entry in sorted(self._gpu_cooldowns.items()):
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

    def clear_gpu_cooldown(self, device: Optional[str] = None) -> list[str]:
        """Clear one GPU cooldown (or all active cooldowns when *device* is None)."""
        if device is None or str(device).strip().lower() in ("", "all"):
            cleared = sorted(self._gpu_cooldowns.keys())
            self._gpu_cooldowns.clear()
        else:
            key = _normalize_cooldown_key(device)
            cleared = [key] if key and self._gpu_cooldowns.pop(key, None) is not None else []
        if cleared:
            self.activities.append(
                {
                    "type": "gpu_cooldown_cleared",
                    "devices": cleared,
                    "timestamp": time.time(),
                }
            )
        return cleared

    def _check_gpu_cooldown(self, spec: LaunchSpec) -> None:
        self._prune_expired_cooldowns()
        key = _cooldown_key_for_spec(spec)
        if not key:
            return
        entry = self._gpu_cooldowns.get(key)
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
        self, generation: Generation, *, hint: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Classify a generation's exit code/logs and open a GPU cooldown if faulted."""
        key = generation.gpu_cooldown_key
        if not key:
            return None
        exit_code = generation.exit_code
        if exit_code is None and generation.process is not None:
            try:
                polled = generation.process.poll()
            except Exception:  # noqa: BLE001
                polled = None
            if polled is not None:
                exit_code = polled
                generation.exit_code = polled
        log_tail = generation.logs.values()[-40:] if getattr(generation, "logs", None) is not None else []
        info = _classify_gpu_fault(
            exit_code,
            log_tail,
            hint or generation.failure_reason,
            sigabrt_cooldown_seconds=self.sigabrt_cooldown_seconds,
        )
        if info is None:
            return None
        existing = self._gpu_cooldowns.get(key)
        # Never downgrade a latched reset cooldown to a timed crash cooldown.
        if existing and existing.get("latched") and not info.get("latched"):
            return existing
        until = (
            None
            if info.get("latched")
            else time.monotonic() + float(info.get("cooldown_seconds") or self.sigabrt_cooldown_seconds)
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
        self._gpu_cooldowns[key] = entry
        logger.error("GPU cooldown opened device=%s severity=%s reason=%s", key, entry["severity"], entry["reason"])
        self.activities.append(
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

    def _read_total_vram_used_mib(self, paths: list[str]) -> Optional[int]:
        if not paths:
            return None
        total = 0
        got_any = False
        for path in paths:
            val = self._vram_used_reader(path)
            if val is not None:
                total += max(0, int(val))
                got_any = True
        return total if got_any else None

    async def _wait_vram_settled(self, generation: Generation) -> None:
        if not generation.is_rocm:
            return
        paths = list(generation.vram_used_paths)
        baseline = generation.vram_baseline_mib
        if paths and self.vram_settle_timeout > 0:
            deadline = time.monotonic() + self.vram_settle_timeout
            prev_val: Optional[int] = None
            saw_drop = False
            settled = False
            while time.monotonic() < deadline:
                cur = self._read_total_vram_used_mib(paths)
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
                logger.warning(
                    "AMD/ROCm VRAM did not settle within %.1fs after terminating model=%s (baseline=%s)",
                    self.vram_settle_timeout,
                    generation.model_id,
                    baseline,
                )
        if self.rocm_terminate_cooldown > 0:
            await asyncio.sleep(self.rocm_terminate_cooldown)

    def reconcile_orphans(self, *, kill_grace_s: float = 2.0) -> list[dict[str, Any]]:
        """Reap any orphaned engine processes recorded in durable state leases."""
        if self._lease_store is None:
            return []
        active_pids = set(self._generations.keys())
        return self._lease_store.reconcile_orphans(
            kill_grace_s=kill_grace_s,
            active_pids=active_pids,
        )

    def list_leases(self) -> list[dict[str, Any]]:
        """Return durable state leases currently recorded on disk."""
        if self._lease_store is None:
            return []
        return self._lease_store.list_leases()

    def set_launch_observer(
        self, observer: Optional[Callable[[LaunchSpec, str, int], None]]
    ) -> None:
        """Called after a process spawns with (spec, revision, pid).

        The manager writes the durable launch receipt here so apply journals
        and restart reconciliation recognize natively-launched generations.
        """
        self._observer = observer

    def get_spec_override(self, model_id: str) -> Optional[dict[str, Any]]:
        return self._spec_overrides.get(model_id)

    def clear_spec_override(self, model_id: str) -> None:
        self._spec_overrides.pop(model_id, None)

    def set_gpu_override(self, model_id: str, target_gpu: Optional[str]) -> Optional[str]:
        norm = _normalize_target_gpu(target_gpu)
        if norm in (None, "", "auto"):
            self._gpu_overrides.pop(model_id, None)
            return None
        self._gpu_overrides[model_id] = norm
        return norm

    def get_gpu_override(self, model_id: str) -> Optional[str]:
        return self._gpu_overrides.get(model_id)

    def get_active_gpu_target(self, model_id: str) -> Optional[str]:
        return self._active_gpu_targets.get(model_id)

    async def ensure_spec(
        self,
        model_id: str,
        *,
        launch_spec: dict[str, Any] | None = None,
        config_sha256: str = "",
        sampling_defaults: dict[str, Any] | None = None,
        thinking_defaults: dict[str, Any] | None = None,
    ) -> tuple[Generation, bool]:
        """Ensure *model_id* is running with *config_sha256*, reloading on drift.

        Returns ``(generation, reloaded)``.
        """
        existing_override = self._spec_overrides.get(model_id) or {}
        active_gen = self.active(model_id)
        if (
            active_gen is not None
            and config_sha256
            and existing_override.get("config_sha256") == config_sha256
        ):
            active_gen.last_used = time.monotonic()
            return active_gen, False

        self._spec_overrides[model_id] = {
            "config_sha256": str(config_sha256 or ""),
            "launch_spec": dict(launch_spec or {}),
            "sampling_defaults": dict(sampling_defaults or {}),
            "thinking_defaults": dict(thinking_defaults or {}),
        }
        if active_gen is not None:
            stop_fn = getattr(self, "stop", None)
            if callable(stop_fn):
                await stop_fn(model_id)
        gen = await self.acquire(model_id)
        return gen, True

    def active(self, model_id: str) -> Optional[Generation]:
        generation = self._active.get(model_id)
        if generation and generation.process.poll() is None:
            return generation
        return None

    def generation(self, model_id: str) -> Optional[Generation]:
        """Return a live ready or starting generation for observation."""
        return self.active(model_id) or self._starting.get(model_id) or self._failed.get(model_id)

    def remove_failed_instance(self, model_id: str) -> bool:
        """Forget a failed instance and reset the status it contributed.

        Only terminal failures are removable. A model that is active or still
        starting is never discarded here; that would hide a live process.
        """
        generation = self._failed.get(model_id)
        if generation is None:
            return False
        if generation.process.poll() is None:
            return False
        if self._active.get(model_id) is generation or self._starting.get(model_id) is generation:
            return False
        self._failed.pop(model_id, None)
        self._generations.pop(generation.process.pid, None)
        generation.failure_reason = None
        generation.exit_code = None
        generation.ready = False
        generation.loading_progress = None
        generation.draining = False
        generation._terminated = True
        generation.log_truncated_bytes = 0
        generation.logs.clear()
        generation._partial_log.clear()
        return True

    def snapshot(self) -> list[dict[str, Any]]:
        rows = [self.describe(item) for item in self._active.values()]
        for model_id, item in self._starting.items():
            if self._active.get(model_id) is not item:
                rows.append(self.describe(item))
        for model_id, item in self._failed.items():
            if model_id not in self._active and model_id not in self._starting:
                rows.append(self.describe(item))
        return rows

    @staticmethod
    def describe(item: Generation) -> dict[str, Any]:
        exited = item.process.poll()
        ready = item.ready and exited is None and not item._terminated
        state = (
            "failed"
            if item.failure_reason or (exited is not None and not item.draining)
            else "stopped"
            if item._terminated
            else "draining"
            if item.draining
            else "ready"
            if ready
            else "loading"
        )
        samples = sorted(item.latency_samples.values())
        ttft_samples = sorted(item.ttft_samples.values())
        decode_samples = sorted(item.decode_samples.values())

        def percentile(fraction: float, values: Optional[list[float]] = None) -> Optional[float]:
            values = samples if values is None else values
            if not values:
                return None
            return values[min(len(values) - 1, max(0, math.ceil(len(values) * fraction) - 1))]

        now_wall = time.time()
        # Bound the retained completion increments without pretending they are
        # token-event observations; windows are explicitly completion-attributed.
        while item.output_events and item.output_events[0][0] < now_wall - 300:
            item.output_events.popleft()

        def rolling_rate(seconds: float) -> Optional[float]:
            cutoff = now_wall - seconds
            tokens = sum(count for timestamp, count in item.output_events if timestamp >= cutoff)
            return tokens / seconds

        lifetime_rate = item.output_tokens / max(0.001, now_wall - item.stats_since)
        return {
            "model": item.model_id,
            "engine": item.engine_id,
            "engine_build": item.engine_install_id,
            "revision": item.revision,
            "pid": item.process.pid,
            "port": item.port,
            "ready": ready,
            "state": state,
            "ttl_seconds": item.ttl_seconds,
            "device": item.device or None,
            "config_sha256": item.config_sha256 or "",
            "hardware_id": item.hardware_id or "",
            "canonical_role_id": item.canonical_role_id or "",
            "exit_code": item.exit_code if item.exit_code is not None else exited,
            "failure_reason": item.failure_reason,
            "log_truncated_bytes": item.log_truncated_bytes,
            "vram": item.vram,
            "loading_progress": item.loading_progress,
            "draining": item.draining,
            "inflight": item.inflight,
            "created_at": item.created_at,
            "request_count": item.request_count,
            "error_count": item.error_count,
            "client_error_count": item.client_error_count,
            "server_error_count": item.server_error_count,
            "input_bytes": item.input_bytes,
            "output_bytes": item.output_bytes,
            "input_tokens": item.input_tokens,
            "output_tokens": item.output_tokens,
            "input_tokens_cached": item.input_tokens_cached,
            "cache_known_requests": item.cache_known_requests,
            "cache_hit_ratio": (
                item.input_tokens_cached / item.input_tokens_cache_known
                if item.input_tokens_cache_known
                else None
            ),
            "confirmed_requests": item.confirmed_requests,
            "partial_requests": item.partial_requests,
            # Deprecated alias kept for older clients; this is wall-clock
            # throughput including idle time, never generation speed.
            "output_tokens_per_second": lifetime_rate,
            "lifetime_output_tokens_per_second": lifetime_rate,
            "rolling_10s_output_tokens_per_second": rolling_rate(10),
            "rolling_60s_output_tokens_per_second": rolling_rate(60),
            "average_latency_ms": (
                item.latency_total_ms / item.request_count if item.request_count else None
            ),
            "p50_latency_ms": percentile(0.50),
            "p95_latency_ms": percentile(0.95),
            "p50_ttft_ms": percentile(0.50, ttft_samples),
            "p95_ttft_ms": percentile(0.95, ttft_samples),
            "p50_decode_tokens_per_second": percentile(0.50, decode_samples),
            "p95_decode_tokens_per_second": percentile(0.95, decode_samples),
        }

    def remember_replay_payload(
        self,
        request_id: str,
        *,
        model: str,
        method: str,
        path: str,
        headers: Any,
        body: Any,
    ) -> None:
        """Keep a bounded, memory-only capture for replay and export."""
        if not request_id:
            return
        captured_headers, redacted = _sanitize_captured_headers(headers)
        captured_body, body_truncated = _capture_body_text(body)
        if not captured_headers and captured_body is None:
            return
        self.replay_payloads[request_id] = {
            "id": request_id,
            "model": str(model or ""),
            "method": str(method or "POST").upper(),
            "path": str(path or "/"),
            "headers": captured_headers,
            "redacted_headers": redacted,
            "body": captured_body,
            "body_truncated": body_truncated,
        }
        self.replay_payloads.move_to_end(request_id)
        while len(self.replay_payloads) > CAPTURE_MAX_REQUESTS:
            self.replay_payloads.popitem(last=False)

    def replay_payload(self, request_id: str) -> Optional[dict[str, Any]]:
        payload = self.replay_payloads.get(str(request_id or ""))
        return dict(payload) if payload else None

    async def enter_request(self, model_id: str) -> None:
        if not self.per_model_concurrency:
            return
        slot = self._request_slots.setdefault(
            model_id, asyncio.Semaphore(self.per_model_concurrency)
        )
        try:
            await asyncio.wait_for(slot.acquire(), timeout=self.queue_timeout)
        except asyncio.TimeoutError as exc:
            raise RegistryError("model request queue timed out") from exc

    def leave_request(self, model_id: str) -> None:
        if self.per_model_concurrency:
            slot = self._request_slots.get(model_id)
            if slot is not None:
                slot.release()

    def record_request(
        self,
        generation: Generation,
        *,
        status: int,
        latency_ms: float,
        input_bytes: int,
        output_bytes: int,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        method: str = "",
        path: str = "",
        observation: Mapping[str, Any] | None = None,
        request_headers: Mapping[str, Any] | None = None,
        request_body: Any = None,
    ) -> None:
        """Consume a finalized observation, never raw pre-normalization counts.

        ``observation`` is the record produced by ``finalize_observation``.
        Unknown counts stay unknown and are not folded into committed totals.
        """
        record = dict(observation or {})
        if input_tokens is not None and record.get("input_tokens") is None:
            record["input_tokens"] = input_tokens
        if output_tokens is not None and record.get("output_tokens") is None:
            record["output_tokens"] = output_tokens
        timestamp = time.time()
        request_id = record.get("id") or uuid.uuid4().hex
        self.requests.append(
            {
                "id": request_id,
                "completed_at": timestamp,
                "model": generation.model_id,
                "engine": generation.engine_id,
                "method": method,
                "path": path,
                "status": status,
                "latency_ms": latency_ms,
                "input_bytes": input_bytes,
                "output_bytes": output_bytes,
                "input_tokens": record.get("input_tokens"),
                "output_tokens": record.get("output_tokens"),
                "input_tokens_cached": record.get("input_tokens_cached"),
                "usage_status": record.get("usage_status"),
                "schema_version": record.get("schema_version"),
                "pid": generation.process.pid,
            }
        )
        if request_headers is not None or request_body is not None:
            self.remember_replay_payload(
                request_id,
                model=generation.model_id,
                method=method,
                path=path,
                headers=request_headers,
                body=request_body,
            )
        generation.request_count += 1
        generation.error_count += int(status >= 400)
        generation.client_error_count += int(400 <= status < 500)
        generation.server_error_count += int(status >= 500)
        generation.input_bytes += max(0, input_bytes)
        generation.output_bytes += max(0, output_bytes)
        generation.latency_total_ms += max(0.0, latency_ms)
        generation.latency_samples.append(max(0.0, latency_ms))
        # Only confirmed/finalized counts are attributed to committed totals
        # and rolling windows. A retained reservation is not measured output.
        confirmed_output = record.get("output_tokens")
        if confirmed_output is not None:
            generation.output_tokens += max(0, int(confirmed_output))
            generation.output_events.append((timestamp, max(0, int(confirmed_output))))
            while len(generation.output_events) > 10000:
                generation.output_events.popleft()
        confirmed_input = record.get("input_tokens_total")
        if confirmed_input is not None:
            generation.input_tokens += max(0, int(confirmed_input))
        cached_input = record.get("input_tokens_cached")
        if confirmed_input is not None and cached_input is not None:
            generation.input_tokens_cached += max(0, int(cached_input))
            generation.input_tokens_cache_known += max(0, int(confirmed_input))
            generation.cache_known_requests += 1
        if record.get("usage_status") == "authoritative":
            generation.confirmed_requests += 1
        elif record.get("usage_status") in ("partial", "missing"):
            generation.partial_requests += 1
        ttft = record.get("ttft_ms")
        if isinstance(ttft, (int, float)) and ttft >= 0:
            generation.ttft_samples.append(float(ttft))
        decode_rate = record.get("proxy_decode_tokens_per_second")
        if isinstance(decode_rate, (int, float)) and decode_rate > 0:
            generation.decode_samples.append(float(decode_rate))

    def reset_stats(self) -> None:
        for generation in self._generations.values():
            for name in (
                "request_count",
                "error_count",
                "client_error_count",
                "server_error_count",
                "input_bytes",
                "output_bytes",
                "input_tokens",
                "output_tokens",
                "input_tokens_cached",
                "input_tokens_cache_known",
                "confirmed_requests",
                "partial_requests",
                "cache_known_requests",
                "latency_total_ms",
            ):
                setattr(generation, name, 0)
            generation.latency_samples.clear()
            generation.ttft_samples.clear()
            generation.decode_samples.clear()
            generation.output_events.clear()
            generation.stats_since = time.time()

    async def acquire(self, model_id: str) -> Generation:
        """Share one process-owned start; cancelling a waiter does not cancel peers.

        Adapted from llama-swap v265's EnsureReady/run-loop guarantees. A stop
        owns teardown and subsequent acquires wait for it rather than launching
        a replacement underneath the drain.
        """
        while True:
            if self._closed:
                raise RegistryError("proxy registry is closed")
            stop = self._stops.get(model_id)
            if stop is not None and not stop.done():
                await asyncio.shield(stop)
                continue
            task = self._loads.get(model_id)
            if task is not None and (
                task.cancelling()
                or (task.done() and (task.cancelled() or task.exception() is not None))
            ):
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
                if self._loads.get(model_id) is task:
                    self._loads.pop(model_id, None)
                # Recheck stop/load publication after every asynchronous wait.
                continue
            if task is None:
                task = asyncio.create_task(self._load(model_id))
                self._loads[model_id] = task
            break
        self._waiters[task] = self._waiters.get(task, 0) + 1
        try:
            try:
                generation = await asyncio.shield(task)
            except asyncio.CancelledError:
                if not asyncio.current_task().cancelling():
                    raise RegistryError("engine startup was stopped") from None
                raise
            if self._closed or generation.draining or generation.process.poll() is not None:
                raise RegistryError("engine is no longer available")
            generation.inflight += 1
            generation._drained.clear()
            generation.last_used = time.monotonic()
            return generation
        finally:
            remaining = self._waiters[task] - 1
            if remaining:
                self._waiters[task] = remaining
            else:
                self._waiters.pop(task, None)
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if self._loads.get(model_id) is task:
                    self._loads.pop(model_id, None)

    async def _load(self, model_id: str) -> Generation:
        async with self._locks.setdefault(model_id, asyncio.Lock()):
            if self._closed:
                raise RegistryError("proxy registry is closed")
            self._ensure_capacity(model_id)
            # A live generation keeps its launch. Desired/published changes are
            # applied by stopping this process first (restart_now, reload,
            # unload); demand must never replace a healthy engine underneath
            # in-flight work. This also means an engine version install cannot
            # make the next proxied request try to start a second engine while
            # the first still owns the GPU.
            current = self.active(model_id)
            if current is not None and not current.draining:
                return current
            override = self._spec_overrides.get(model_id)
            override_doc = override.get("launch_spec") if isinstance(override, dict) else None
            if isinstance(override_doc, dict) and override_doc.get("executable"):
                spec = LaunchSpec.from_document(override_doc)
                revision = str((override or {}).get("config_sha256") or "override")
                spec.config_sha256 = str((override or {}).get("config_sha256") or "")  # type: ignore[attr-defined]
                if override_doc.get("hardware_id") and not getattr(spec, "hardware_id", ""):
                    spec.hardware_id = str(override_doc.get("hardware_id") or "")  # type: ignore[attr-defined]
                if override_doc.get("canonical_role_id") and not getattr(spec, "canonical_role_id", ""):
                    spec.canonical_role_id = str(override_doc.get("canonical_role_id") or "")  # type: ignore[attr-defined]
                artifact_dir = None
            else:
                spec, revision, artifact_dir = await self._launch_factory(model_id)
            target_gpu = self._gpu_overrides.get(model_id)
            if target_gpu:
                _apply_gpu_target_to_spec(spec, target_gpu)
            self._ensure_capacity(model_id)
            admission_token = await self._admit_launch_with_eviction(model_id, spec)
            try:
                replacement = await self._start(
                    spec, revision, artifact_dir, admission_token=admission_token
                )
            except BaseException:
                # A refusal raised by admission itself never reaches here; this
                # covers a failed spawn/readiness after a reservation was made.
                self._release_admission(admission_token)
                raise
            old = self._active.get(model_id)
            self._active[model_id] = replacement
            inferred_target = _infer_gpu_target_from_spec(spec)
            if inferred_target:
                self._active_gpu_targets[model_id] = inferred_target
            else:
                self._active_gpu_targets.pop(model_id, None)
            self._failed.pop(model_id, None)
            if old:
                old.draining = True
                self._spawn_background(self._drain_and_stop(old))
            self._ensure_reaper()
            return replacement

    def _ensure_capacity(self, model_id: str) -> None:
        live_models = {*self._active.keys(), *self._starting.keys()}
        if (
            self.max_loaded_models
            and model_id not in live_models
            and len(live_models) >= self.max_loaded_models
        ):
            raise RegistryError(f"maximum loaded models reached ({self.max_loaded_models})")

    def release(self, generation: Generation) -> None:
        generation.inflight = max(0, generation.inflight - 1)
        generation.last_used = time.monotonic()
        if generation.inflight == 0:
            generation._drained.set()
        if self._lease_store is not None and generation.lease_expires_at is None:
            is_pinned = (
                generation.always_resident
                or generation.model_id in self._always_resident_models
                or generation.ttl_seconds == 0
            )
            effective_ttl = (
                None
                if is_pinned
                else (
                    float(generation.ttl_seconds)
                    if generation.ttl_seconds is not None and generation.ttl_seconds > 0
                    else self.idle_ttl
                )
            )
            self._lease_store.update_lease(
                generation.process.pid,
                ttl_seconds=effective_ttl,
                clear_expiry=is_pinned,
            )

    async def stop(self, model_id: str) -> bool:
        task = self._stops.get(model_id)
        if task is None:
            task = asyncio.create_task(self._stop_model(model_id))
            self._stops[model_id] = task
            task.add_done_callback(
                lambda done: (
                    self._stops.pop(model_id, None) if self._stops.get(model_id) is done else None
                )
            )
        return await asyncio.shield(task)

    async def _stop_model(self, model_id: str) -> bool:
        load = self._loads.get(model_id)
        was_loading = load is not None and not load.done()
        if was_loading:
            load.cancel()
            await asyncio.gather(load, return_exceptions=True)
        async with self._locks.setdefault(model_id, asyncio.Lock()):
            generation = self._active.pop(model_id, None) or self._starting.get(model_id)
            if generation is None:
                return was_loading
            generation.draining = True
            await self._drain_and_stop(generation)
            return True

    async def close(self) -> None:
        self._closed = True
        if self._reaper:
            self._reaper.cancel()
            await asyncio.gather(self._reaper, return_exceptions=True)
            self._reaper = None
        loads = tuple(self._loads.values())
        for task in loads:
            task.cancel()
        await asyncio.gather(*loads, return_exceptions=True)
        tasks = tuple(self._background) + tuple(self._stops.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        generations = list(self._generations.values())
        self._active.clear()
        for item in generations:
            item.draining = True
        await asyncio.gather(*(self._terminate(item) for item in generations))

    async def _start(
        self,
        spec: LaunchSpec,
        revision: str,
        artifact_dir: Optional[str],
        *,
        admission_token: Optional[Any] = None,
    ) -> Generation:
        self._check_gpu_cooldown(spec)
        self._check_rocm_safety(spec)
        await self._check_hardware_presence(spec)
        target = launch_device_target(spec)
        vram_used_paths = _discover_amd_vram_used_paths() if target.is_rocm else []
        vram_baseline_mib = self._read_total_vram_used_mib(vram_used_paths) if vram_used_paths else None
        port = _free_loopback_port()
        argv = [_resolve_arg(item, port, artifact_dir) for item in spec.argv]
        env = dict(os.environ)
        env.update({key: str(value) for key, value in spec.env.set.items()})
        for key in spec.env.unset:
            env.pop(key, None)
        if spec.env.set:
            import logging as _logging
            _logging.getLogger(__name__).info(
                "spawning model=%s engine=%s env_gpu={VK_ICD_FILENAMES=%r, CUDA_VISIBLE_DEVICES=%r, HIP_VISIBLE_DEVICES=%r}",
                spec.model_id,
                spec.engine_id,
                env.get("VK_ICD_FILENAMES"),
                env.get("CUDA_VISIBLE_DEVICES"),
                env.get("HIP_VISIBLE_DEVICES"),
            )
        process = subprocess.Popen(
            [spec.executable, *argv],
            cwd=spec.cwd or None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
            preexec_fn=_make_pdeathsig_preexec(os.getpid()),
        )
        is_resident = spec.model_id in self._always_resident_models
        if self._lease_store is not None:
            self._lease_store.write_lease(
                model_id=spec.model_id,
                pid=process.pid,
                pgid=process.pid,
                start_ticks=read_proc_start_ticks(process.pid),
                executable=spec.executable,
                ttl_seconds=None if is_resident else self.idle_ttl,
            )
        resolved_device = (
            target.device_arg
            or _infer_gpu_target_from_spec(spec)
            or (f"{target.vendor}:{','.join(target.tokens)}" if target.vendor and target.tokens else (target.vendor or target.backend))
        )
        generation = Generation(
            spec.model_id,
            revision,
            port,
            process,
            spec.engine_id,
            engine_install_id=getattr(spec, "engine_install_id", "") or "",
            admission_token=admission_token,
            always_resident=is_resident,
            health_path=getattr(spec, "health_path", None) or None,
            is_rocm=target.is_rocm,
            gpu_cooldown_key=target.vendor if target.vendor in ("amd", "nvidia") else None,
            vram_used_paths=vram_used_paths,
            vram_baseline_mib=vram_baseline_mib,
            launched_argv=[str(spec.executable), *[str(a) for a in argv]],
            launched_env=redact_runtime_env(spec.env.set if spec.env and isinstance(spec.env.set, Mapping) else {}),
            launched_env_unset=list(spec.env.unset if spec.env and spec.env.unset else ()),
            config_sha256=str(getattr(spec, "config_sha256", "") or (revision if revision not in ("manifest", "override") else "")),
            hardware_id=str(getattr(spec, "hardware_id", "") or ""),
            canonical_role_id=str(getattr(spec, "canonical_role_id", "") or ""),
            device=str(resolved_device or ""),
        )
        # A restarted build may expose a different optional counting route than
        # the previous process under the same nominal revision. Re-probe once.
        from thoth_gateway.runtime.capabilities import probe_cache

        probe_cache.invalidate(spec.engine_id, generation.engine_install_id or revision)
        self._generations[process.pid] = generation
        self._starting[spec.model_id] = generation
        generation._log_tasks = [
            asyncio.create_task(self._pump(stream, generation, label))
            for stream, label in ((process.stdout, "stdout"), (process.stderr, "stderr"))
            if stream is not None
        ]
        generation._watch_task = asyncio.create_task(self._watch_exit(generation))
        self._emit("starting", generation)
        try:
            # A launch without its durable receipt cannot be reconciled after
            # a crash. Treat receipt persistence as part of starting and kill
            # the process if it fails instead of serving an unowned runtime.
            if self._observer:
                self._observer(spec, revision, process.pid)
            await self._wait_ready(generation)
            if generation.process.poll() is not None:
                raise RegistryError(
                    f"engine exited before readiness (code {generation.process.returncode})"
                )
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                generation.failure_reason = str(exc)[:512] or type(exc).__name__
                self.inspect_generation_fault(generation, hint=generation.failure_reason)
                self._remember_failure(generation)
            else:
                generation.draining = True
            # Covers asyncio.CancelledError (a BaseException): a request that
            # disconnects mid-cold-start must still tree-kill the spawn, or
            # the engine is orphaned and the next request launches a second
            # generation for the same model.
            self._starting.pop(spec.model_id, None)
            cleanup = asyncio.create_task(self._terminate(generation))
            try:
                await asyncio.shield(cleanup)
            except BaseException:
                pass  # cleanup keeps running detached; the error re-raises
            raise
        generation.ready = True
        generation.last_used = time.monotonic()
        self._starting.pop(spec.model_id, None)
        self._emit("ready", generation)
        self._observe_admission(generation)
        return generation

    async def _wait_ready(self, generation: Generation) -> None:
        # Only a success status on the engine's /health proves model weights
        # finished loading. A 401/404/503 there means still initializing and
        # must keep us waiting — never route early. "/" is not a readiness
        # signal for any engine (WebUIs and redirects can answer long before
        # the model loads), so it is only used as a fallback for engine ids
        # explicitly known to lack /health entirely.
        declarative_health_path = str(getattr(generation, "health_path", "") or "").strip()
        if declarative_health_path and not declarative_health_path.startswith("/"):
            declarative_health_path = "/" + declarative_health_path
        allow_models_fallback = (
            str(generation.engine_id or "").strip().lower() in ENGINES_WITHOUT_HEALTH_ROUTE
            or "koboldcpp" in str(getattr(generation, "engine_install_id", "") or "").lower()
        )
        probe_path = declarative_health_path or ("/v1/models" if allow_models_fallback else "/health")
        deadline = time.monotonic() + self.readiness_timeout
        consecutive_missing = 0
        async with httpx.AsyncClient(timeout=1.0) as client:
            while time.monotonic() < deadline:
                code = generation.process.poll()
                if code is not None:
                    tail = "\n".join(generation.logs.values()[-20:])
                    raise RegistryError(f"engine exited with status {code}\n{tail}")
                try:
                    response = await client.get(generation.upstream + probe_path)
                except httpx.HTTPError:
                    consecutive_missing = 0
                    await asyncio.sleep(0.1)
                    continue
                if 200 <= response.status_code < 300:
                    return
                if allow_models_fallback and response.status_code == 404:
                    consecutive_missing += 1
                    if consecutive_missing % 10 == 1:
                        try:
                            root = await client.get(generation.upstream + "/")
                        except httpx.HTTPError:
                            root = None
                        if root is not None and root.status_code < 300:
                            return
                else:
                    consecutive_missing = 0
                await asyncio.sleep(0.1)
        raise RegistryError(f"engine readiness timed out after {self.readiness_timeout:g}s")

    async def _pump(self, stream: Any, generation: Generation, label: str) -> None:
        """Drain bounded pipe chunks without occupying an executor worker.

        Both ``\\n`` and ``\\r`` terminate a write. A bare carriage return is a
        terminal redraw (progress bars, load percentages), so it replaces the
        previous line in place instead of appending a new one.
        """
        reader = asyncio.StreamReader(limit=65536)
        protocol = asyncio.StreamReaderProtocol(reader)
        transport = None
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = ""
        inline = False

        def deliver(text: str, *, partial: bool, commit: bool = True) -> None:
            if len(text) > 8192:
                generation.log_truncated_bytes += len(text) - 8192
                text = text[:8192]
            self._log_line(generation, label, text, partial=partial, commit=commit)

        try:
            transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: protocol, stream
            )
            while True:
                chunk = await reader.read(16384)
                text = decoder.decode(chunk, final=not chunk)
                pending += text
                while pending:
                    newline = pending.find("\n")
                    carriage = pending.find("\r")
                    if newline == -1 and carriage == -1:
                        break
                    if carriage != -1 and (newline == -1 or carriage < newline):
                        line = pending[:carriage]
                        if carriage + 1 < len(pending) and pending[carriage + 1] == "\n":
                            pending = pending[carriage + 2 :]
                            deliver(line, partial=inline, commit=True)
                            inline = False
                        else:
                            pending = pending[carriage + 1 :]
                            if line:
                                deliver(line, partial=True, commit=False)
                            inline = True
                    else:
                        line = pending[:newline]
                        pending = pending[newline + 1 :]
                        deliver(line, partial=inline, commit=True)
                        inline = False
                if len(pending) > 8192:
                    generation.log_truncated_bytes += len(pending) - 8192
                    pending = pending[-8192:]
                if not chunk:
                    if pending:
                        deliver(pending, partial=inline, commit=True)
                    return
        finally:
            if transport:
                transport.close()

    def _log_line(
        self,
        generation: Generation,
        label: str,
        line: str,
        *,
        partial: bool = False,
        commit: bool = True,
    ):
        clean = line.rstrip()
        if partial and not clean:
            if commit:
                generation._partial_log.pop(label, None)
            return
        prefixed = f"{label}: {clean}"
        if partial:
            sequence = generation._partial_log.get(label)
            if sequence is not None and generation.logs.last_sequence == sequence:
                generation.logs.replace_last(prefixed)
            else:
                item = generation.logs.append(prefixed)
                generation._partial_log[label] = item.sequence
            if commit:
                generation._partial_log.pop(label, None)
        else:
            generation.logs.append(prefixed)
            generation._partial_log.pop(label, None)
        progress = _loading_progress(clean)
        if progress is not None and progress != generation.loading_progress:
            generation.loading_progress = progress
            self._emit("loading_progress", generation)

    def _remember_failure(self, generation: Generation):
        generation.ready = False
        self._failed[generation.model_id] = generation
        if len(self._failed) > 100:
            self._failed.pop(next(iter(self._failed)))

    async def _watch_exit(self, generation: Generation):
        while generation.process.poll() is None:
            await asyncio.sleep(0.05)
        generation.exit_code = generation.process.returncode
        if not generation.draining and not self._closed:
            generation.failure_reason = f"Engine exited unexpectedly (code {generation.exit_code})"
            self.inspect_generation_fault(generation, hint=generation.failure_reason)
            self._remember_failure(generation)
            if self._active.get(generation.model_id) is generation:
                self._active.pop(generation.model_id, None)
            self._emit("exited", generation)
            await self._terminate(generation)

    async def _drain_and_stop(self, generation: Generation) -> None:
        if generation.inflight:
            generation._drained.clear()
            try:
                await asyncio.wait_for(generation._drained.wait(), self.drain_timeout)
            except asyncio.TimeoutError:
                self._emit("drain_timeout", generation)
        await self._terminate(generation)

    async def _terminate(self, generation: Generation) -> None:
        async with generation._terminate_lock:
            if generation._terminated:
                return
            process = generation.process
            # Like llama-swap's Unix runtime, signal the process group and cap
            # shutdown even when descendants retain stdout/stderr pipes.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 5
            while process.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            try:
                # Also clean descendants after a wrapper/root exited first.
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            while process.poll() is None:
                await asyncio.sleep(0.01)
            # Ensure all descendants in the process group are gone before
            # releasing VRAM reservations or spawning the next engine.
            pg_deadline = time.monotonic() + 5.0
            while time.monotonic() < pg_deadline:
                try:
                    os.killpg(process.pid, 0)
                except (ProcessLookupError, PermissionError, OSError):
                    break
                await asyncio.sleep(0.05)
            generation.exit_code = process.returncode
            generation._terminated = True
            generation.ready = False
            if generation._log_tasks:
                # Preserve final crash diagnostics, but never wait indefinitely
                # on a descendant retaining an inherited pipe (v265 WaitDelay).
                await asyncio.wait(generation._log_tasks, timeout=0.1)
            for task in generation._log_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*generation._log_tasks, return_exceptions=True)
            watch = generation._watch_task
            if watch and watch is not asyncio.current_task() and not watch.done():
                watch.cancel()
                await asyncio.gather(watch, return_exceptions=True)
            if not generation.draining and not self._closed:
                self.inspect_generation_fault(generation)
            if generation.is_rocm:
                await self._wait_vram_settled(generation)
            self._generations.pop(process.pid, None)
            if self._lease_store is not None:
                self._lease_store.remove_lease(process.pid)
            if self._starting.get(generation.model_id) is generation:
                self._starting.pop(generation.model_id, None)
            if self._active.get(generation.model_id) is generation:
                self._active.pop(generation.model_id, None)
            self._release_admission(generation.admission_token)
            generation.admission_token = None
            self._emit("failed" if generation.failure_reason else "stopped", generation)

    def _emit(self, kind: str, generation: Generation) -> None:
        self.activities.append(
            {"type": kind, **self.describe(generation), "timestamp": time.time()}
        )

    def _record_admission_activity(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append a VRAM admission activity to the same ring as lifecycle events."""
        self.activities.append({"type": kind, **dict(payload), "timestamp": time.time()})

    def _eviction_candidates(
        self,
        target_model_id: str,
        target_vendor: Optional[str],
    ) -> list[tuple[str, Generation]]:
        """Return idle, unpinned, same-GPU active models ordered LRU-first."""
        now = time.monotonic()
        candidates: list[tuple[str, Generation]] = []
        for mid, gen in self._active.items():
            if mid == target_model_id or gen.draining or gen.inflight > 0:
                continue
            if gen.always_resident or mid in self._always_resident_models:
                continue
            if gen.lease_expires_at is not None and now < gen.lease_expires_at:
                continue
            if target_vendor is not None:
                cand_vendor = gen.gpu_cooldown_key
                if cand_vendor is None and isinstance(gen.vram, dict):
                    devs = gen.vram.get("devices") or []
                    vendors = {
                        str(d.get("vendor")).strip().lower()
                        for d in devs
                        if isinstance(d, dict) and d.get("vendor")
                    }
                    if len(vendors) == 1:
                        cand_vendor = next(iter(vendors))
                if cand_vendor != target_vendor:
                    continue
            candidates.append((mid, gen))
        candidates.sort(key=lambda item: item[1].last_used)
        return candidates

    async def _admit_launch_with_eviction(
        self,
        model_id: str,
        spec: LaunchSpec,
    ) -> Optional[Any]:
        """Admit *spec*, evicting LRU idle models on the same GPU if VRAM is tight."""
        from thoth_gateway.dataplane.vram import VramAdmissionError

        try:
            return await self._admit_launch(spec)
        except VramAdmissionError as exc:
            last_exc = exc

        target_vendor = _cooldown_key_for_spec(spec)
        if target_vendor is None:
            devs = last_exc.decision.get("devices") if isinstance(last_exc.decision, dict) else None
            if isinstance(devs, list):
                vendors = {
                    str(d.get("vendor")).strip().lower()
                    for d in devs
                    if isinstance(d, dict) and d.get("vendor")
                }
                if len(vendors) == 1:
                    target_vendor = next(iter(vendors))

        tried: set[str] = set()
        evicted_any = False
        while True:
            candidates = [
                (mid, gen)
                for mid, gen in self._eviction_candidates(model_id, target_vendor)
                if mid not in tried
            ]
            if not candidates:
                break
            cand_id, _ = candidates[0]
            tried.add(cand_id)
            detail = last_exc.decision if isinstance(last_exc.decision, dict) else {}
            self._record_admission_activity(
                "vram_eviction",
                {
                    "evicted_model": cand_id,
                    "requested_model": model_id,
                    "vendor": target_vendor,
                    "deficit_mib": detail.get("deficit_mib"),
                },
            )
            logger.info(
                "VRAM pressure for model=%s (vendor=%s, deficit_mib=%s); evicting idle model=%s",
                model_id,
                target_vendor,
                detail.get("deficit_mib"),
                cand_id,
            )
            stopped = await self.stop(cand_id)
            if not stopped:
                continue
            evicted_any = True
            try:
                return await self._admit_launch(spec)
            except VramAdmissionError as exc:
                last_exc = exc

        if evicted_any:
            # Allow brief driver/DRM VRAM reclaim lag after terminating a process.
            settle_deadline = time.monotonic() + 1.5
            while time.monotonic() < settle_deadline:
                await asyncio.sleep(0.2)
                try:
                    return await self._admit_launch(spec)
                except VramAdmissionError as exc:
                    last_exc = exc
        raise last_exc

    async def _admit_launch(self, spec: LaunchSpec) -> Optional[Any]:
        """Run cooldown, ROCm safety, hardware presence, and VRAM admission checks before spawning."""
        self._check_gpu_cooldown(spec)
        self._check_rocm_safety(spec)
        await self._check_hardware_presence(spec)
        if self._admission is None:
            return None
        admit = getattr(self._admission, "admit", None)
        if admit is None:
            return None
        from thoth_gateway.dataplane.vram import VramAdmissionError

        try:
            return await admit(spec)
        except (VramAdmissionError, RocmSafetyError, GpuCooldownError, HardwareUnavailableError):
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed on protected-desktop AMD
            if self._is_protected_desktop_amd(spec):
                logger.exception(
                    "VRAM admission check failed for protected-desktop AMD target model=%s; refusing launch",
                    spec.model_id,
                )
                raise RocmSafetyError(
                    f"VRAM admission check failed for protected-desktop AMD launch '{spec.model_id}': "
                    f"{type(exc).__name__}: {exc}",
                    detail={"model": spec.model_id, "exception": type(exc).__name__},
                ) from exc
            logger.exception("VRAM admission check failed; admitting the launch")
            return None

    def _release_admission(self, token: Optional[Any]) -> None:
        if self._admission is None or token is None:
            return
        release = getattr(self._admission, "release", None)
        if release is None:
            return
        try:
            release(token)
        except Exception:  # noqa: BLE001 - teardown must not fail on observation state
            logger.debug("Could not release VRAM admission reservation", exc_info=True)

    def _observe_admission(self, generation: Generation) -> None:
        """Sample the ready-time VRAM delta without delaying readiness."""
        observer = getattr(self._admission, "observe_ready", None)
        if observer is None or generation.admission_token is None:
            return

        async def run() -> None:
            try:
                await observer(generation, generation.admission_token)
            except Exception:  # noqa: BLE001 - observation is additive, never fatal
                logger.debug("VRAM ready observation failed", exc_info=True)

        self._spawn_background(run())

    def _ensure_reaper(self) -> None:
        has_per_gen_ttl = any(
            g.ttl_seconds is not None and g.ttl_seconds > 0 for g in self._active.values()
        )
        if (self.idle_ttl or has_per_gen_ttl) and (self._reaper is None or self._reaper.done()):
            self._reaper = asyncio.create_task(self._reap_idle())

    def _spawn_background(self, coroutine: Awaitable[None]) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    MAX_LEASE_TTL_SECONDS: float = 14400.0

    def acquire_lease(
        self,
        model_id: str,
        ttl_seconds: float,
        owner: str = "caller",
    ) -> Optional[float]:
        """Extend or set a bounded idle-reap override lease on an active generation."""
        generation = self._active.get(model_id)
        if generation is None:
            return None
        bounded = min(max(float(ttl_seconds), 1.0), self.MAX_LEASE_TTL_SECONDS)
        expires_at = time.monotonic() + bounded
        generation.lease_expires_at = expires_at
        generation.lease_owner = owner
        if self._lease_store is not None:
            self._lease_store.update_lease(
                generation.process.pid,
                ttl_seconds=bounded,
                owner=owner,
            )
        return expires_at

    async def release_lease(
        self,
        model_id: str,
        owner: Optional[str] = None,
        unload_if_idle: bool = False,
    ) -> bool:
        """Clear a lease on an active generation and optionally unload it if idle."""
        generation = self._active.get(model_id)
        if generation is None:
            return False
        if owner is not None and generation.lease_owner not in (None, owner):
            return False
        generation.lease_expires_at = None
        generation.lease_owner = None
        if self._lease_store is not None:
            self._lease_store.update_lease(
                generation.process.pid,
                ttl_seconds=self.idle_ttl,
                owner="thoth",
                clear_expiry=(self.idle_ttl is None),
            )
        if unload_if_idle and not generation.inflight:
            return await self.stop(model_id)
        return True

    def set_always_resident(self, model_id: str, enabled: bool = True) -> None:
        """Mark or unmark a model as always_resident (exempt from idle TTL eviction)."""
        if enabled:
            self._always_resident_models.add(model_id)
        else:
            self._always_resident_models.discard(model_id)
        generation = self._active.get(model_id)
        if generation is not None:
            generation.always_resident = enabled
            if self._lease_store is not None and generation.lease_expires_at is None:
                self._lease_store.update_lease(
                    generation.process.pid,
                    ttl_seconds=None if enabled else self.idle_ttl,
                    clear_expiry=enabled or (self.idle_ttl is None),
                )

    def is_always_resident(self, model_id: str) -> bool:
        generation = self._active.get(model_id)
        return bool(
            (generation is not None and generation.always_resident)
            or model_id in self._always_resident_models
        )

    async def _reap_idle(self) -> None:
        while not self._closed:
            per_gen_ttls = [
                float(g.ttl_seconds)
                for g in self._active.values()
                if g.ttl_seconds is not None and g.ttl_seconds > 0
            ]
            poll_base = min(
                [t for t in ([self.idle_ttl] if self.idle_ttl else []) + per_gen_ttls] or [1.0]
            )
            await asyncio.sleep(min(max(poll_base, 0.1), 5.0))
            now = time.monotonic()
            expired = []
            for model_id, generation in self._active.items():
                if generation.inflight:
                    continue
                if generation.always_resident or model_id in self._always_resident_models:
                    continue
                if generation.ttl_seconds == 0:
                    continue
                if generation.lease_expires_at is not None:
                    if now < generation.lease_expires_at:
                        continue
                    generation.lease_expires_at = None
                    generation.lease_owner = None
                effective_ttl = (
                    float(generation.ttl_seconds)
                    if generation.ttl_seconds is not None and generation.ttl_seconds > 0
                    else (self.idle_ttl or float("inf"))
                )
                if now - generation.last_used >= effective_ttl:
                    expired.append(model_id)
            for model_id in expired:
                await self.stop(model_id)


def _free_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_arg(item: object, port: int, artifact_dir: Optional[str]) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, Mapping) and item.get("runtime") == "port":
        return str(port)
    if isinstance(item, Mapping) and item.get("runtime") == "loopback_addr":
        return f"127.0.0.1:{port}"
    if isinstance(item, Mapping) and item.get("artifact") and artifact_dir:
        name = str(item["artifact"])
        candidate = os.path.realpath(os.path.join(artifact_dir, name))
        root = os.path.realpath(artifact_dir)
        if candidate != root and not candidate.startswith(root + os.sep):
            raise RegistryError("artifact path escapes generation")
        return candidate
    raise RegistryError(f"unsupported launch argument: {item!r}")


_PERCENT_PROGRESS = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*%")
_FRACTION_PROGRESS = re.compile(r"(?:load|loading)[^\d]{0,20}(\d+)\s*/\s*(\d+)", re.I)


def _loading_progress(line: str) -> Optional[float]:
    """Parse common engine progress lines without coupling to one logger."""
    match = _PERCENT_PROGRESS.search(line)
    if match:
        return min(100.0, float(match.group(1)))
    match = _FRACTION_PROGRESS.search(line)
    if match and int(match.group(2)) > 0:
        return min(100.0, 100.0 * int(match.group(1)) / int(match.group(2)))
    return None
