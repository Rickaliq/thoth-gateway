"""Slot capacity, VRAM admission, eviction, and observation helpers."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Mapping, Optional

from thoth_gateway.dataplane.registry_safety import (
    GpuCooldownError,
    HardwareUnavailableError,
    RegistryError,
    RocmSafetyError,
    _cooldown_key_for_spec,
)
from thoth_gateway.runtime.launch_spec import LaunchSpec


def ensure_capacity(
    model_id: str,
    *,
    active: Mapping[str, Any],
    starting: Mapping[str, Any],
    max_loaded_models: Optional[int],
) -> None:
    live_models = {*active.keys(), *starting.keys()}
    if (
        max_loaded_models
        and model_id not in live_models
        and len(live_models) >= max_loaded_models
    ):
        raise RegistryError(f"maximum loaded models reached ({max_loaded_models})")


def eviction_candidates(
    target_model_id: str,
    target_vendor: Optional[str],
    *,
    active: Mapping[str, Any],
    always_resident_models: set[str],
) -> list[tuple[str, Any]]:
    """Return idle, unpinned, same-GPU active models ordered LRU-first."""
    now = time.monotonic()
    candidates: list[tuple[str, Any]] = []
    for mid, gen in active.items():
        if mid == target_model_id or gen.draining or gen.inflight > 0:
            continue
        if gen.always_resident or mid in always_resident_models:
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


async def admit_launch(
    spec: LaunchSpec,
    *,
    admission: Optional[Any],
    check_cooldown: Callable[[LaunchSpec], None],
    check_rocm: Callable[[LaunchSpec], None],
    check_hardware: Callable[[LaunchSpec], Awaitable[None]],
    is_protected_amd: Callable[[LaunchSpec], bool],
    log: logging.Logger,
) -> Optional[Any]:
    """Run cooldown, ROCm safety, hardware presence, and VRAM admission checks before spawning."""
    check_cooldown(spec)
    check_rocm(spec)
    await check_hardware(spec)
    if admission is None:
        return None
    admit = getattr(admission, "admit", None)
    if admit is None:
        return None
    from thoth_gateway.dataplane.vram import VramAdmissionError

    try:
        return await admit(spec)
    except (VramAdmissionError, RocmSafetyError, GpuCooldownError, HardwareUnavailableError):
        raise
    except Exception as exc:  # fail closed on protected-desktop AMD
        if is_protected_amd(spec):
            log.exception(
                "VRAM admission check failed for protected-desktop AMD target model=%s; refusing launch",
                spec.model_id,
            )
            raise RocmSafetyError(
                f"VRAM admission check failed for protected-desktop AMD launch '{spec.model_id}': "
                f"{type(exc).__name__}: {exc}",
                detail={"model": spec.model_id, "exception": type(exc).__name__},
            ) from exc
        log.exception("VRAM admission check failed; admitting the launch")
        return None


async def admit_launch_with_eviction(
    model_id: str,
    spec: LaunchSpec,
    *,
    admit_fn: Callable[[LaunchSpec], Awaitable[Optional[Any]]],
    eviction_candidates_fn: Callable[[str, Optional[str]], list[tuple[str, Any]]],
    stop_fn: Callable[[str], Awaitable[bool]],
    record_activity: Callable[[str, Mapping[str, Any]], None],
    log: logging.Logger,
) -> Optional[Any]:
    """Admit *spec*, evicting LRU idle models on the same GPU if VRAM is tight."""
    from thoth_gateway.dataplane.vram import VramAdmissionError

    try:
        return await admit_fn(spec)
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
            for mid, gen in eviction_candidates_fn(model_id, target_vendor)
            if mid not in tried
        ]
        if not candidates:
            break
        cand_id, _ = candidates[0]
        tried.add(cand_id)
        detail = last_exc.decision if isinstance(last_exc.decision, dict) else {}
        record_activity(
            "vram_eviction",
            {
                "evicted_model": cand_id,
                "requested_model": model_id,
                "vendor": target_vendor,
                "deficit_mib": detail.get("deficit_mib"),
            },
        )
        log.info(
            "VRAM pressure for model=%s (vendor=%s, deficit_mib=%s); evicting idle model=%s",
            model_id,
            target_vendor,
            detail.get("deficit_mib"),
            cand_id,
        )
        stopped = await stop_fn(cand_id)
        if not stopped:
            continue
        evicted_any = True
        try:
            return await admit_fn(spec)
        except VramAdmissionError as exc:
            last_exc = exc

    if evicted_any:
        # Allow brief driver/DRM VRAM reclaim lag after terminating a process.
        settle_deadline = time.monotonic() + 1.5
        while time.monotonic() < settle_deadline:
            await asyncio.sleep(0.2)
            try:
                return await admit_fn(spec)
            except VramAdmissionError as exc:
                last_exc = exc
    raise last_exc


def release_admission(
    admission: Optional[Any],
    token: Optional[Any],
    *,
    log: logging.Logger,
) -> None:
    if admission is None or token is None:
        return
    release = getattr(admission, "release", None)
    if release is None:
        return
    try:
        release(token)
    except Exception:  # teardown must not fail on observation state
        log.debug("Could not release VRAM admission reservation", exc_info=True)


def observe_admission(
    admission: Optional[Any],
    generation: Any,
    *,
    spawn_background: Callable[[Awaitable[None]], None],
    log: logging.Logger,
) -> None:
    """Sample the ready-time VRAM delta without delaying readiness."""
    observer = getattr(admission, "observe_ready", None)
    if observer is None or generation.admission_token is None:
        return

    async def run() -> None:
        try:
            await observer(generation, generation.admission_token)
        except Exception:  # observation is additive, never fatal
            log.debug("VRAM ready observation failed", exc_info=True)

    spawn_background(run())
