"""Process generations for Studio's native inference proxy.

Behavior adapted from llama-swap's process/log monitoring design (MIT), using
Studio's structured LaunchSpec as the source of truth.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from logging import getLogger as get_logger
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

from thoth_gateway.dataplane.registry_admission import (
    admit_launch,
    admit_launch_with_eviction,
    ensure_capacity,
    eviction_candidates,
    observe_admission,
    release_admission,
)
from thoth_gateway.dataplane.registry_process import (
    ENGINES_WITHOUT_HEALTH_ROUTE,
    _LIBC,
    _PR_SET_PDEATHSIG,
    _free_loopback_port,
    _make_pdeathsig_preexec,
    _resolve_arg,
    pump_pipe_stream,
    record_log_line,
    spawn_engine_process,
    terminate_process_group,
    wait_engine_ready,
)
from thoth_gateway.dataplane.registry_safety import (
    DEFAULT_ROCM_MIN_FIT_TARGET_MIB,
    DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS,
    DEFAULT_ROCM_PROTECTED_MARGIN_MIB,
    DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB,
    DEFAULT_SIGABRT_COOLDOWN_SECONDS,
    DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS,
    _ABNORMAL_EXIT_CODES,
    _GPU_ICD_BY_TARGET,
    _GPU_RESET_LOG_PATTERNS,
    _GPU_VRAM_LIMIT_BYTES,
    _VRAM_SETTLE_TOLERANCE_MIB,
    GpuCooldownError,
    HardwareUnavailableError,
    RegistryError,
    RocmSafetyError,
    _apply_gpu_target_to_spec,
    _argv_bool_enabled,
    _argv_flag_present,
    _classify_gpu_fault,
    _cooldown_key_for_spec,
    _default_vram_used_mib_reader,
    _discover_amd_vram_used_paths,
    _infer_gpu_target_from_spec,
    _model_weight_bytes_from_argv,
    _normalize_cooldown_key,
    _normalize_target_gpu,
    check_gpu_cooldown,
    check_hardware_presence,
    check_rocm_safety,
    clear_gpu_cooldown as _clear_gpu_cooldown,
    cooldown_status as _cooldown_status,
    inspect_generation_fault as _inspect_generation_fault,
    is_protected_desktop_amd,
    probe_live_gpus,
    prune_expired_cooldowns,
    read_total_vram_used_mib,
    wait_vram_settled,
)
from thoth_gateway.dataplane.registry_telemetry import (
    CAPTURE_MAX_BODY_BYTES,
    CAPTURE_MAX_REQUESTS,
    _FRACTION_PROGRESS,
    _PERCENT_PROGRESS,
    _SENSITIVE_CAPTURE_HEADERS,
    _SENSITIVE_ENV_TOKENS,
    _SENSITIVE_HEADER_TOKENS,
    _SKIP_CAPTURE_HEADERS,
    _capture_body_text,
    _is_sensitive_capture_header,
    _is_sensitive_env_name,
    _loading_progress,
    _sanitize_captured_headers,
    describe_generation,
    record_generation_request,
    redact_runtime_env,
    remember_replay_payload as _remember_replay_payload,
    reset_generation_stats,
)
from thoth_gateway.dataplane.ring import EventRing
from thoth_gateway.dataplane.state_lease import StateLeaseStore, read_proc_start_ticks
from thoth_gateway.runtime.launch_spec import EnvSpec, LaunchSpec, launch_device_target

logger = get_logger(__name__)

__all__ = [
    "CAPTURE_MAX_BODY_BYTES",
    "CAPTURE_MAX_REQUESTS",
    "DEFAULT_ROCM_MIN_FIT_TARGET_MIB",
    "DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS",
    "DEFAULT_ROCM_PROTECTED_MARGIN_MIB",
    "DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB",
    "DEFAULT_SIGABRT_COOLDOWN_SECONDS",
    "DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS",
    "ENGINES_WITHOUT_HEALTH_ROUTE",
    "EnvSpec",
    "Generation",
    "GpuCooldownError",
    "HardwareUnavailableError",
    "LaunchFactory",
    "LaunchSpec",
    "ProcessRegistry",
    "RegistryError",
    "RocmSafetyError",
    "_ABNORMAL_EXIT_CODES",
    "_FRACTION_PROGRESS",
    "_GPU_ICD_BY_TARGET",
    "_GPU_RESET_LOG_PATTERNS",
    "_GPU_VRAM_LIMIT_BYTES",
    "_LIBC",
    "_PERCENT_PROGRESS",
    "_PR_SET_PDEATHSIG",
    "_SENSITIVE_CAPTURE_HEADERS",
    "_SENSITIVE_ENV_TOKENS",
    "_SENSITIVE_HEADER_TOKENS",
    "_SKIP_CAPTURE_HEADERS",
    "_VRAM_SETTLE_TOLERANCE_MIB",
    "_apply_gpu_target_to_spec",
    "_argv_bool_enabled",
    "_argv_flag_present",
    "_capture_body_text",
    "_classify_gpu_fault",
    "_cooldown_key_for_spec",
    "_default_vram_used_mib_reader",
    "_discover_amd_vram_used_paths",
    "_free_loopback_port",
    "_infer_gpu_target_from_spec",
    "_is_sensitive_capture_header",
    "_is_sensitive_env_name",
    "_loading_progress",
    "_make_pdeathsig_preexec",
    "_model_weight_bytes_from_argv",
    "_normalize_cooldown_key",
    "_normalize_target_gpu",
    "_resolve_arg",
    "_sanitize_captured_headers",
    "os",
    "redact_runtime_env",
    "subprocess",
]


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
    MAX_LEASE_TTL_SECONDS: float = 14400.0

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
        return is_protected_desktop_amd(spec, self._admission)

    def _check_rocm_safety(self, spec: LaunchSpec) -> None:
        check_rocm_safety(
            spec,
            admission=self._admission,
            activities=self.activities,
            log=logger,
        )

    async def _probe_live_gpus(self) -> Mapping[str, Any]:
        return await probe_live_gpus(
            hardware_probe=self._hardware_probe,
            admission=self._admission,
        )

    async def _check_hardware_presence(self, spec: LaunchSpec) -> None:
        await check_hardware_presence(
            spec,
            probe_fn=self._probe_live_gpus,
            device_lister=self._device_lister,
            activities=self.activities,
        )

    def _prune_expired_cooldowns(self) -> None:
        prune_expired_cooldowns(self._gpu_cooldowns)

    def cooldown_status(self) -> list[dict[str, Any]]:
        """Return active GPU fault cooldowns with remaining retry_after seconds."""
        return _cooldown_status(self._gpu_cooldowns)

    def clear_gpu_cooldown(self, device: Optional[str] = None) -> list[str]:
        """Clear one GPU cooldown (or all active cooldowns when *device* is None)."""
        return _clear_gpu_cooldown(self._gpu_cooldowns, self.activities, device)

    def _check_gpu_cooldown(self, spec: LaunchSpec) -> None:
        check_gpu_cooldown(self._gpu_cooldowns, spec)

    def inspect_generation_fault(
        self, generation: Generation, *, hint: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        """Classify a generation's exit code/logs and open a GPU cooldown if faulted."""
        return _inspect_generation_fault(
            generation,
            self._gpu_cooldowns,
            self.activities,
            sigabrt_cooldown_seconds=self.sigabrt_cooldown_seconds,
            hint=hint,
            log=logger,
        )

    def _read_total_vram_used_mib(self, paths: list[str]) -> Optional[int]:
        return read_total_vram_used_mib(paths, self._vram_used_reader)

    async def _wait_vram_settled(self, generation: Generation) -> None:
        await wait_vram_settled(
            generation,
            reader=self._vram_used_reader,
            settle_timeout=self.vram_settle_timeout,
            terminate_cooldown=self.rocm_terminate_cooldown,
            log=logger,
        )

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
        return describe_generation(item)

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
        _remember_replay_payload(
            self.replay_payloads,
            request_id,
            model=model,
            method=method,
            path=path,
            headers=headers,
            body=body,
        )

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
        """Consume a finalized observation, never raw pre-normalization counts."""
        record_generation_request(
            self.requests,
            self.remember_replay_payload,
            generation,
            status=status,
            latency_ms=latency_ms,
            input_bytes=input_bytes,
            output_bytes=output_bytes,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            method=method,
            path=path,
            observation=observation,
            request_headers=request_headers,
            request_body=request_body,
        )

    def reset_stats(self) -> None:
        reset_generation_stats(self._generations.values())

    async def acquire(self, model_id: str) -> Generation:
        """Share one process-owned start; cancelling a waiter does not cancel peers."""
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
            current = self.active(model_id)
            if current is not None and not current.draining:
                return current
            override = self._spec_overrides.get(model_id)
            override_doc = override.get("launch_spec") if isinstance(override, dict) else None
            if isinstance(override_doc, dict) and override_doc.get("executable"):
                spec = LaunchSpec.from_document(override_doc)
                revision = str((override or {}).get("config_sha256") or "override")
                spec.config_sha256 = str((override or {}).get("config_sha256") or "")
                if override_doc.get("hardware_id") and not getattr(spec, "hardware_id", ""):
                    spec.hardware_id = str(override_doc.get("hardware_id") or "")
                if override_doc.get("canonical_role_id") and not getattr(spec, "canonical_role_id", ""):
                    spec.canonical_role_id = str(override_doc.get("canonical_role_id") or "")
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
        ensure_capacity(
            model_id,
            active=self._active,
            starting=self._starting,
            max_loaded_models=self.max_loaded_models,
        )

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
            logger.info(
                "spawning model=%s engine=%s env_gpu={VK_ICD_FILENAMES=%r, CUDA_VISIBLE_DEVICES=%r, HIP_VISIBLE_DEVICES=%r}",
                spec.model_id,
                spec.engine_id,
                env.get("VK_ICD_FILENAMES"),
                env.get("CUDA_VISIBLE_DEVICES"),
                env.get("HIP_VISIBLE_DEVICES"),
            )
        # Always resolve subprocess.Popen from this module at call time so
        # tests monkeypatching registry.subprocess.Popen intercept spawns.
        process = spawn_engine_process(
            spec,
            argv,
            env,
            popen_fn=subprocess.Popen,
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
            self._starting.pop(spec.model_id, None)
            cleanup = asyncio.create_task(self._terminate(generation))
            try:
                await asyncio.shield(cleanup)
            except BaseException:
                pass
            raise
        generation.ready = True
        generation.last_used = time.monotonic()
        self._starting.pop(spec.model_id, None)
        self._emit("ready", generation)
        self._observe_admission(generation)
        return generation

    async def _wait_ready(self, generation: Generation) -> None:
        await wait_engine_ready(generation, readiness_timeout=self.readiness_timeout)

    async def _pump(self, stream: Any, generation: Generation, label: str) -> None:
        await pump_pipe_stream(stream, generation, label, log_line_fn=self._log_line)

    def _log_line(
        self,
        generation: Generation,
        label: str,
        line: str,
        *,
        partial: bool = False,
        commit: bool = True,
    ) -> None:
        record_log_line(
            generation,
            label,
            line,
            partial=partial,
            commit=commit,
            emit_fn=self._emit,
        )

    def _remember_failure(self, generation: Generation) -> None:
        generation.ready = False
        self._failed[generation.model_id] = generation
        if len(self._failed) > 100:
            self._failed.pop(next(iter(self._failed)))

    async def _watch_exit(self, generation: Generation) -> None:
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
            # Always resolve os.killpg from this module at call time so tests
            # monkeypatching registry.os.killpg intercept teardown signals.
            await terminate_process_group(process, killpg_fn=os.killpg)
            generation.exit_code = process.returncode
            generation._terminated = True
            generation.ready = False
            if generation._log_tasks:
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
        return eviction_candidates(
            target_model_id,
            target_vendor,
            active=self._active,
            always_resident_models=self._always_resident_models,
        )

    async def _admit_launch_with_eviction(
        self,
        model_id: str,
        spec: LaunchSpec,
    ) -> Optional[Any]:
        """Admit *spec*, evicting LRU idle models on the same GPU if VRAM is tight."""
        return await admit_launch_with_eviction(
            model_id,
            spec,
            admit_fn=self._admit_launch,
            eviction_candidates_fn=self._eviction_candidates,
            stop_fn=self.stop,
            record_activity=self._record_admission_activity,
            log=logger,
        )

    async def _admit_launch(self, spec: LaunchSpec) -> Optional[Any]:
        """Run cooldown, ROCm safety, hardware presence, and VRAM admission checks before spawning."""
        return await admit_launch(
            spec,
            admission=self._admission,
            check_cooldown=self._check_gpu_cooldown,
            check_rocm=self._check_rocm_safety,
            check_hardware=self._check_hardware_presence,
            is_protected_amd=self._is_protected_desktop_amd,
            log=logger,
        )

    def _release_admission(self, token: Optional[Any]) -> None:
        release_admission(self._admission, token, log=logger)

    def _observe_admission(self, generation: Generation) -> None:
        observe_admission(
            self._admission,
            generation,
            spawn_background=self._spawn_background,
            log=logger,
        )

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
