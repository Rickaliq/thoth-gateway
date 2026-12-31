"""Process generations for Studio's native inference proxy.

Behavior adapted from llama-swap's process/log monitoring design (MIT), using
Studio's structured LaunchSpec as the source of truth.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping
from logging import getLogger as get_logger
from pathlib import Path
from typing import Any

from thoth_gateway.dataplane.registry_admission import (
    acquire_generation_lease,
    admit_launch,
    admit_launch_with_eviction,
    ensure_capacity,
    eviction_candidates,
    observe_admission,
    reap_idle_loop,
    release_admission,
    release_generation_lease,
    set_generation_always_resident,
    update_lease_on_release,
)
from thoth_gateway.dataplane.registry_process import (
    _LIBC,
    _PR_SET_PDEATHSIG,
    ENGINES_WITHOUT_HEALTH_ROUTE,
    Generation,
    _free_loopback_port,
    _make_pdeathsig_preexec,
    _resolve_arg,
    build_spawned_generation,
    cancel_and_remember_failed,
    drain_and_stop_generation,
    prepare_spawn_argv_env,
    pump_pipe_stream,
    record_log_line,
    remove_failed_generation,
    resolve_launch_spec,
    spawn_engine_process,
    terminate_and_cleanup_generation,
    wait_engine_ready,
    watch_generation_exit,
)
from thoth_gateway.dataplane.registry_safety import (
    _ABNORMAL_EXIT_CODES,
    _GPU_ICD_BY_TARGET,
    _GPU_RESET_LOG_PATTERNS,
    _GPU_VRAM_LIMIT_BYTES,
    _VRAM_SETTLE_TOLERANCE_MIB,
    DEFAULT_ROCM_MIN_FIT_TARGET_MIB,
    DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS,
    DEFAULT_ROCM_PROTECTED_MARGIN_MIB,
    DEFAULT_ROCM_RECOMMENDED_FIT_TARGET_MIB,
    DEFAULT_SIGABRT_COOLDOWN_SECONDS,
    DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS,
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
    is_protected_desktop_amd,
    probe_live_gpus,
    prune_expired_cooldowns,
    read_total_vram_used_mib,
    wait_vram_settled,
)
from thoth_gateway.dataplane.registry_safety import clear_gpu_cooldown as _clear_gpu_cooldown
from thoth_gateway.dataplane.registry_safety import cooldown_status as _cooldown_status
from thoth_gateway.dataplane.registry_safety import inspect_generation_fault as _inspect_generation_fault
from thoth_gateway.dataplane.registry_telemetry import (
    _FRACTION_PROGRESS,
    _PERCENT_PROGRESS,
    _SENSITIVE_CAPTURE_HEADERS,
    _SENSITIVE_ENV_TOKENS,
    _SENSITIVE_HEADER_TOKENS,
    _SKIP_CAPTURE_HEADERS,
    CAPTURE_MAX_BODY_BYTES,
    CAPTURE_MAX_REQUESTS,
    _capture_body_text,
    _is_sensitive_capture_header,
    _is_sensitive_env_name,
    _loading_progress,
    _sanitize_captured_headers,
    describe_generation,
    record_generation_request,
    redact_runtime_env,
    reset_generation_stats,
)
from thoth_gateway.dataplane.registry_telemetry import remember_replay_payload as _remember_replay_payload
from thoth_gateway.dataplane.ring import EventRing
from thoth_gateway.dataplane.runtime_defaults import RUNTIME_DEFAULTS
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


LaunchFactory = Callable[[str], Awaitable[tuple[LaunchSpec, str, str | None]]]


class ProcessRegistry:
    MAX_LEASE_TTL_SECONDS: float = 14400.0
    DEFAULT_IDLE_TTL_SECONDS: float = float(RUNTIME_DEFAULTS["idle_ttl_seconds"])

    def __init__(
        self,
        launch_factory: LaunchFactory,
        *,
        readiness_timeout: float = 2700.0,
        drain_timeout: float = 30.0,
        idle_ttl: float | None = None,
        max_loaded_models: int | None = None,
        per_model_concurrency: int | None = None,
        queue_timeout: float = 30.0,
        admission: Any | None = None,
        state_dir: str | Path | None = None,
        always_resident_models: Iterable[str] | None = None,
        vram_used_reader: Callable[[str], int | None] | None = None,
        vram_settle_timeout: float = DEFAULT_VRAM_SETTLE_TIMEOUT_SECONDS,
        rocm_terminate_cooldown: float = DEFAULT_ROCM_POST_TERMINATE_SLEEP_SECONDS,
        sigabrt_cooldown_seconds: float = DEFAULT_SIGABRT_COOLDOWN_SECONDS,
        hardware_probe: Callable[[], Any] | None = None,
        device_lister: Callable[[LaunchSpec], Any] | None = None,
    ) -> None:
        self._launch_factory = launch_factory
        self.readiness_timeout = readiness_timeout
        self.drain_timeout = drain_timeout
        self.idle_ttl = idle_ttl
        self.max_loaded_models = max_loaded_models
        self.per_model_concurrency = per_model_concurrency
        self.queue_timeout = queue_timeout
        self._lease_store: StateLeaseStore | None = (
            StateLeaseStore(state_dir) if state_dir else None
        )
        self._active: dict[str, Generation] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._loads: dict[str, asyncio.Task] = {}
        self._waiters: dict[asyncio.Task, int] = {}
        self._stops: dict[str, asyncio.Task] = {}
        self._failed: dict[str, Generation] = {}
        self._request_slots: dict[str, asyncio.Semaphore] = {}
        self._request_slot_limits: dict[str, int] = {}
        self._request_slot_inflight: dict[str, int] = {}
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
        self._reaper: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[None]] = set()
        self._observer: Callable[[LaunchSpec, str, int], None] | None = None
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
            engine_binder = getattr(admission, "bind_active_engine_provider", None)
            if engine_binder is not None:
                engine_binder(self._active_engine_used_by_device)

    def _active_engine_used_by_device(self) -> dict[int, int]:
        """Sum observed resident VRAM MiB per GPU index across active generations."""
        totals: dict[int, int] = {}
        for gen in list(self._active.values()):
            vram_doc = getattr(gen, "vram", None)
            if not isinstance(vram_doc, dict):
                continue
            for dev in vram_doc.get("devices") or ():
                if not isinstance(dev, dict) or dev.get("index") is None:
                    continue
                try:
                    idx = int(dev["index"])
                    delta = max(0, int(dev.get("delta_mib") or 0))
                except (TypeError, ValueError):
                    continue
                if delta > 0:
                    totals[idx] = totals.get(idx, 0) + delta
        return totals

    @property
    def vram(self) -> Any | None:
        """Expose the wired VRAM admission controller for admin endpoints."""
        return self._admission

    def _is_protected_desktop_amd(self, spec: LaunchSpec) -> bool:
        return is_protected_desktop_amd(spec, self._admission)

    def _check_rocm_safety(self, spec: LaunchSpec) -> None:
        check_rocm_safety(spec, admission=self._admission, activities=self.activities, log=logger)

    async def _probe_live_gpus(self) -> Mapping[str, Any]:
        return await probe_live_gpus(hardware_probe=self._hardware_probe, admission=self._admission)

    async def _check_hardware_presence(self, spec: LaunchSpec) -> None:
        await check_hardware_presence(spec, probe_fn=self._probe_live_gpus, device_lister=self._device_lister, activities=self.activities)

    def _prune_expired_cooldowns(self) -> None:
        prune_expired_cooldowns(self._gpu_cooldowns)

    def cooldown_status(self) -> list[dict[str, Any]]:
        """Return active GPU fault cooldowns with remaining retry_after seconds."""
        return _cooldown_status(self._gpu_cooldowns)

    def clear_gpu_cooldown(self, device: str | None = None) -> list[str]:
        """Clear one GPU cooldown (or all active cooldowns when *device* is None)."""
        return _clear_gpu_cooldown(self._gpu_cooldowns, self.activities, device)

    def _check_gpu_cooldown(self, spec: LaunchSpec) -> None:
        check_gpu_cooldown(self._gpu_cooldowns, spec)

    def inspect_generation_fault(self, generation: Generation, *, hint: str | None = None) -> dict[str, Any] | None:
        """Classify a generation's exit code/logs and open a GPU cooldown if faulted."""
        return _inspect_generation_fault(
            generation, self._gpu_cooldowns, self.activities,
            sigabrt_cooldown_seconds=self.sigabrt_cooldown_seconds, hint=hint, log=logger,
        )

    def _read_total_vram_used_mib(self, paths: list[str]) -> int | None:
        return read_total_vram_used_mib(paths, self._vram_used_reader)

    async def _wait_vram_settled(self, generation: Generation) -> None:
        await wait_vram_settled(
            generation, reader=self._vram_used_reader,
            settle_timeout=self.vram_settle_timeout, terminate_cooldown=self.rocm_terminate_cooldown, log=logger,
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
        self, observer: Callable[[LaunchSpec, str, int], None] | None
    ) -> None:
        """Called after a process spawns with (spec, revision, pid).

        The manager writes the durable launch receipt here so apply journals
        and restart reconciliation recognize natively-launched generations.
        """
        self._observer = observer

    def get_spec_override(self, model_id: str) -> dict[str, Any] | None:
        return self._spec_overrides.get(model_id)

    def _effective_ttl_for_model(self, model_id: str, *, is_resident: bool) -> float | None:
        if is_resident:
            return None
        if self.idle_ttl is not None and float(self.idle_ttl) > 0:
            return float(self.idle_ttl)
        return self.DEFAULT_IDLE_TTL_SECONDS

    def clear_spec_override(self, model_id: str) -> None:
        override = self._spec_overrides.pop(model_id, None)
        if isinstance(override, dict) and override.get("granted_always_resident"):
            self.set_always_resident(model_id, False)

    def set_gpu_override(self, model_id: str, target_gpu: str | None) -> str | None:
        norm = _normalize_target_gpu(target_gpu)
        if norm in (None, "", "auto"):
            self._gpu_overrides.pop(model_id, None)
            return None
        self._gpu_overrides[model_id] = norm
        return norm

    def get_gpu_override(self, model_id: str) -> str | None:
        return self._gpu_overrides.get(model_id)

    def get_active_gpu_target(self, model_id: str) -> str | None:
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
        norm_sha = str(config_sha256 or "").strip()
        if not norm_sha:
            raise RegistryError("config_sha256 is required for ensure_spec")
        existing_override = self._spec_overrides.get(model_id) or {}
        active_gen = self.active(model_id)
        active_sha = str(getattr(active_gen, "config_sha256", "") or "").strip() if active_gen is not None else ""
        if active_gen is not None and (
            active_sha == norm_sha
            or existing_override.get("config_sha256") == norm_sha
        ):
            active_gen.last_used = time.monotonic()
            if not self.is_always_resident(model_id) and active_gen.ttl_seconds is None:
                active_gen.ttl_seconds = self._effective_ttl_for_model(
                    model_id, is_resident=False
                )
                self._ensure_reaper()
            return active_gen, False

        self._spec_overrides[model_id] = {
            "config_sha256": norm_sha,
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

    def active(self, model_id: str) -> Generation | None:
        generation = self._active.get(model_id)
        if generation and generation.process.poll() is None:
            return generation
        return None

    def generation(self, model_id: str) -> Generation | None:
        """Return a live ready or starting generation for observation."""
        return self.active(model_id) or self._starting.get(model_id) or self._failed.get(model_id)

    def remove_failed_instance(self, model_id: str) -> bool:
        """Forget a failed instance and reset the status it contributed.

        Only terminal failures are removable. A model that is active or still
        starting is never discarded here; that would hide a live process.
        """
        return remove_failed_generation(
            self._failed, self._active, self._starting, self._generations, model_id
        )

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

    def replay_payload(self, request_id: str) -> dict[str, Any] | None:
        payload = self.replay_payloads.get(str(request_id or ""))
        return dict(payload) if payload else None

    def _derive_parallel_limit(self, model_id: str, generation: Generation | None = None) -> int | None:
        from thoth_gateway.dataplane.stream_guards import (
            _extract_argv_flag,
            _positive_int_or_none,
        )

        if self.per_model_concurrency and int(self.per_model_concurrency) > 0:
            return int(self.per_model_concurrency)
        gen = generation if generation is not None else self.active(model_id)
        argv: list[str] = []
        engine_id = ""
        if gen is not None:
            argv = [str(tok) for tok in (getattr(gen, "launched_argv", None) or ())]
            engine_id = str(getattr(gen, "engine_id", "") or "").lower()
        if not argv:
            ovr = self._spec_overrides.get(model_id) or {}
            ls = ovr.get("launch_spec") if isinstance(ovr, dict) else {}
            if isinstance(ls, dict):
                engine_id = engine_id or str(ls.get("engine_id") or "").lower()
                for key in ("argv", "cmd"):
                    cand = ls.get(key)
                    if isinstance(cand, (list, tuple)) and cand:
                        argv = [str(tok) for tok in cand]
                        break
        if argv:
            par = _positive_int_or_none(_extract_argv_flag(argv, "--parallel", "-np"))
            if par is not None:
                return par
            if "llama" in engine_id or any("llama-server" in tok for tok in argv[:1]):
                return 1
        return None

    def effective_per_model_concurrency(self, model_id: str) -> int | None:
        """Return explicit or argv-derived per-model concurrency limit."""
        if self.per_model_concurrency and int(self.per_model_concurrency) > 0:
            return int(self.per_model_concurrency)
        derived = self._derive_parallel_limit(model_id)
        if derived is not None:
            return derived
        return self._request_slot_limits.get(model_id)

    def _sync_request_slot_limit(self, model_id: str, generation: Generation) -> None:
        if self.per_model_concurrency and int(self.per_model_concurrency) > 0:
            return
        derived = self._derive_parallel_limit(model_id, generation=generation)
        if derived is None:
            return
        inflight = self._request_slot_inflight.get(model_id, 0)
        if inflight == 0 and self._request_slot_limits.get(model_id) != derived:
            self._request_slots[model_id] = asyncio.Semaphore(derived)
            self._request_slot_limits[model_id] = derived

    async def enter_request(self, model_id: str) -> None:
        limit = self.effective_per_model_concurrency(model_id)
        if not limit:
            return
        slot = self._request_slots.get(model_id)
        if slot is None or (
            self._request_slot_inflight.get(model_id, 0) == 0
            and self._request_slot_limits.get(model_id) != limit
        ):
            slot = asyncio.Semaphore(limit)
            self._request_slots[model_id] = slot
            self._request_slot_limits[model_id] = limit
        try:
            await asyncio.wait_for(slot.acquire(), timeout=self.queue_timeout)
        except asyncio.TimeoutError as exc:
            raise RegistryError("model request queue timed out") from exc
        self._request_slot_inflight[model_id] = self._request_slot_inflight.get(model_id, 0) + 1

    def leave_request(self, model_id: str) -> None:
        inflight = self._request_slot_inflight.get(model_id, 0)
        if inflight <= 0:
            return
        slot = self._request_slots.get(model_id)
        if slot is not None:
            self._request_slot_inflight[model_id] = inflight - 1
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
            spec, revision, artifact_dir = await resolve_launch_spec(
                model_id, self._spec_overrides, self._launch_factory
            )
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
        update_lease_on_release(
            self._lease_store,
            generation,
            always_resident_models=self._always_resident_models,
            idle_ttl=self.idle_ttl,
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
        artifact_dir: str | None,
        *,
        admission_token: Any | None = None,
    ) -> Generation:
        self._check_gpu_cooldown(spec)
        self._check_rocm_safety(spec)
        await self._check_hardware_presence(spec)
        target = launch_device_target(spec)
        vram_used_paths = _discover_amd_vram_used_paths() if target.is_rocm else []
        vram_baseline_mib = self._read_total_vram_used_mib(vram_used_paths) if vram_used_paths else None
        port = _free_loopback_port()
        argv, env = prepare_spawn_argv_env(spec, port, artifact_dir)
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
        effective_ttl = self._effective_ttl_for_model(
            spec.model_id, is_resident=is_resident
        )
        if self._lease_store is not None:
            self._lease_store.write_lease(
                model_id=spec.model_id,
                pid=process.pid,
                pgid=process.pid,
                start_ticks=read_proc_start_ticks(process.pid),
                executable=spec.executable,
                ttl_seconds=effective_ttl,
            )
        generation = build_spawned_generation(
            spec,
            revision,
            port,
            process,
            argv,
            target=target,
            admission_token=admission_token,
            is_resident=is_resident,
            ttl_seconds=effective_ttl,
            vram_used_paths=vram_used_paths,
            vram_baseline_mib=vram_baseline_mib,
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
            cancel_and_remember_failed(
                generation,
                exc,
                inspect_fault_fn=self.inspect_generation_fault,
                remember_failure_fn=self._remember_failure,
                starting=self._starting,
                model_id=spec.model_id,
            )
            cleanup = asyncio.create_task(self._terminate(generation))
            try:
                await asyncio.shield(cleanup)
            except BaseException:
                pass
            raise
        generation.ready = True
        generation.last_used = time.monotonic()
        self._starting.pop(spec.model_id, None)
        self._sync_request_slot_limit(spec.model_id, generation)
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
        await watch_generation_exit(
            generation, is_closed=lambda: self._closed, inspect_fault_fn=self.inspect_generation_fault,
            remember_failure_fn=self._remember_failure, active=self._active, emit_fn=self._emit,
            terminate_fn=self._terminate,
        )

    async def _drain_and_stop(self, generation: Generation) -> None:
        await drain_and_stop_generation(
            generation, drain_timeout=self.drain_timeout, emit_fn=self._emit, terminate_fn=self._terminate
        )

    async def _terminate(self, generation: Generation) -> None:
        # Always resolve os.killpg from this module at call time so tests
        # monkeypatching registry.os.killpg intercept teardown signals.
        await terminate_and_cleanup_generation(
            generation,
            killpg_fn=os.killpg,
            is_closed=lambda: self._closed,
            inspect_fault_fn=self.inspect_generation_fault,
            wait_vram_settled_fn=self._wait_vram_settled,
            generations=self._generations,
            lease_store=self._lease_store,
            starting=self._starting,
            active=self._active,
            release_admission_fn=self._release_admission,
            emit_fn=self._emit,
        )
        await self._refresh_vram_probe()

    async def _refresh_vram_probe(self) -> None:
        vram = self._admission
        if vram is None:
            return
        invalidate = getattr(vram, "invalidate_probe", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:  # teardown must not fail on observation state
                logger.debug("Could not invalidate VRAM probe cache", exc_info=True)
        refresh = getattr(vram, "refresh_probe", None)
        if callable(refresh):
            try:
                await refresh(force=True)
            except Exception:  # teardown must not fail on observation state
                logger.debug("Could not refresh VRAM probe cache", exc_info=True)

    def _emit(self, kind: str, generation: Generation) -> None:
        self.activities.append(
            {"type": kind, **self.describe(generation), "timestamp": time.time()}
        )

    def _record_admission_activity(self, kind: str, payload: Mapping[str, Any]) -> None:
        """Append a VRAM admission activity to the same ring as lifecycle events."""
        self.activities.append({"type": kind, **dict(payload), "timestamp": time.time()})

    def _eviction_candidates(self, target_model_id: str, target_vendor: str | None) -> list[tuple[str, Generation]]:
        """Return idle, unpinned, same-GPU active models ordered LRU-first."""
        return eviction_candidates(target_model_id, target_vendor, active=self._active, always_resident_models=self._always_resident_models)

    async def _admit_launch_with_eviction(self, model_id: str, spec: LaunchSpec) -> Any | None:
        """Admit *spec*, evicting LRU idle models on the same GPU if VRAM is tight."""
        return await admit_launch_with_eviction(
            model_id, spec, admit_fn=self._admit_launch, eviction_candidates_fn=self._eviction_candidates,
            stop_fn=self.stop, record_activity=self._record_admission_activity, log=logger,
        )

    async def _admit_launch(self, spec: LaunchSpec) -> Any | None:
        """Run cooldown, ROCm safety, hardware presence, and VRAM admission checks before spawning."""
        return await admit_launch(
            spec, admission=self._admission, check_cooldown=self._check_gpu_cooldown, check_rocm=self._check_rocm_safety,
            check_hardware=self._check_hardware_presence, is_protected_amd=self._is_protected_desktop_amd, log=logger,
        )

    def _release_admission(self, token: Any | None) -> None:
        release_admission(self._admission, token, log=logger)

    def _observe_admission(self, generation: Generation) -> None:
        observe_admission(self._admission, generation, spawn_background=self._spawn_background, log=logger)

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
    ) -> float | None:
        """Extend or set a bounded idle-reap override lease on an active generation."""
        return acquire_generation_lease(
            self._active,
            self._lease_store,
            model_id,
            ttl_seconds,
            max_lease_ttl_seconds=self.MAX_LEASE_TTL_SECONDS,
            owner=owner,
        )

    async def release_lease(
        self,
        model_id: str,
        owner: str | None = None,
        unload_if_idle: bool = False,
    ) -> bool:
        """Clear a lease on an active generation and optionally unload it if idle."""
        return await release_generation_lease(
            self._active,
            self._lease_store,
            model_id,
            idle_ttl=self.idle_ttl,
            stop_fn=self.stop,
            owner=owner,
            unload_if_idle=unload_if_idle,
        )

    def set_always_resident(self, model_id: str, enabled: bool = True) -> None:
        """Mark or unmark a model as always_resident (exempt from idle TTL eviction)."""
        set_generation_always_resident(
            self._active,
            self._always_resident_models,
            self._lease_store,
            model_id,
            idle_ttl=self._effective_ttl_for_model(model_id, is_resident=False),
            enabled=enabled,
        )

    def is_always_resident(self, model_id: str) -> bool:
        generation = self._active.get(model_id)
        return bool(
            (generation is not None and generation.always_resident)
            or model_id in self._always_resident_models
        )

    async def _reap_idle(self) -> None:
        await reap_idle_loop(
            is_closed=lambda: self._closed,
            active=self._active,
            always_resident_models=self._always_resident_models,
            get_idle_ttl=lambda: self.idle_ttl,
            stop_fn=self.stop,
        )
