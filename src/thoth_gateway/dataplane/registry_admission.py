"""Slot capacity, VRAM admission, eviction, and observation helpers."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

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
    max_loaded_models: int | None,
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
    target_vendor: str | None,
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
    admission: Any | None,
    check_cooldown: Callable[[LaunchSpec], None],
    check_rocm: Callable[[LaunchSpec], None],
    check_hardware: Callable[[LaunchSpec], Awaitable[None]],
    is_protected_amd: Callable[[LaunchSpec], bool],
    log: logging.Logger,
) -> Any | None:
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
    admit_fn: Callable[[LaunchSpec], Awaitable[Any | None]],
    eviction_candidates_fn: Callable[[str, str | None], list[tuple[str, Any]]],
    stop_fn: Callable[[str], Awaitable[bool]],
    record_activity: Callable[[str, Mapping[str, Any]], None],
    log: logging.Logger,
) -> Any | None:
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
    admission: Any | None,
    token: Any | None,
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
    admission: Any | None,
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


def update_lease_on_release(
    lease_store: Any | None,
    generation: Any,
    *,
    always_resident_models: set[str],
    idle_ttl: float | None,
) -> None:
    """Update the durable lease TTL when the last inflight request finishes."""
    if lease_store is None or generation.lease_expires_at is not None:
        return
    is_pinned = (
        generation.always_resident
        or generation.model_id in always_resident_models
        or generation.ttl_seconds == 0
    )
    effective_ttl = (
        None
        if is_pinned
        else (
            float(generation.ttl_seconds)
            if generation.ttl_seconds is not None and generation.ttl_seconds > 0
            else idle_ttl
        )
    )
    lease_store.update_lease(
        generation.process.pid,
        ttl_seconds=effective_ttl,
        clear_expiry=is_pinned,
    )


def acquire_generation_lease(
    active: Mapping[str, Any],
    lease_store: Any | None,
    model_id: str,
    ttl_seconds: float,
    *,
    max_lease_ttl_seconds: float,
    owner: str = "caller",
) -> float | None:
    """Extend or set a bounded idle-reap override lease on an active generation."""
    generation = active.get(model_id)
    if generation is None:
        return None
    bounded = min(max(float(ttl_seconds), 1.0), max_lease_ttl_seconds)
    expires_at = time.monotonic() + bounded
    generation.lease_expires_at = expires_at
    generation.lease_owner = owner
    if lease_store is not None:
        lease_store.update_lease(
            generation.process.pid,
            ttl_seconds=bounded,
            owner=owner,
        )
    return expires_at


async def release_generation_lease(
    active: Mapping[str, Any],
    lease_store: Any | None,
    model_id: str,
    *,
    idle_ttl: float | None,
    stop_fn: Callable[[str], Awaitable[bool]],
    owner: str | None = None,
    unload_if_idle: bool = False,
) -> bool:
    """Clear a lease on an active generation and optionally unload it if idle."""
    generation = active.get(model_id)
    if generation is None:
        return False
    if owner is not None and generation.lease_owner not in (None, owner):
        return False
    generation.lease_expires_at = None
    generation.lease_owner = None
    if lease_store is not None:
        lease_store.update_lease(
            generation.process.pid,
            ttl_seconds=idle_ttl,
            owner="thoth",
            clear_expiry=(idle_ttl is None),
        )
    if unload_if_idle and not generation.inflight:
        return await stop_fn(model_id)
    return True


def set_generation_always_resident(
    active: Mapping[str, Any],
    always_resident_models: set[str],
    lease_store: Any | None,
    model_id: str,
    *,
    idle_ttl: float | None,
    enabled: bool = True,
) -> None:
    """Mark or unmark a model as always_resident (exempt from idle TTL eviction)."""
    if enabled:
        always_resident_models.add(model_id)
    else:
        always_resident_models.discard(model_id)
    generation = active.get(model_id)
    if generation is not None:
        generation.always_resident = enabled
        if enabled:
            generation.ttl_seconds = None
        elif generation.ttl_seconds is None:
            generation.ttl_seconds = idle_ttl
        if lease_store is not None and generation.lease_expires_at is None:
            lease_store.update_lease(
                generation.process.pid,
                ttl_seconds=None if enabled else generation.ttl_seconds,
                clear_expiry=enabled or (generation.ttl_seconds is None),
            )


def collect_expired_models(
    active: Mapping[str, Any],
    always_resident_models: set[str],
    *,
    idle_ttl: float | None,
    now: float,
) -> list[str]:
    """Return active model IDs whose idle TTL and override leases have expired."""
    expired: list[str] = []
    for model_id, generation in active.items():
        if generation.inflight:
            continue
        if generation.always_resident or model_id in always_resident_models:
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
            else (idle_ttl or float("inf"))
        )
        if now - generation.last_used >= effective_ttl:
            expired.append(model_id)
    return expired


async def reap_idle_loop(
    *,
    is_closed: Callable[[], bool],
    active: Mapping[str, Any],
    always_resident_models: set[str],
    get_idle_ttl: Callable[[], float | None],
    stop_fn: Callable[[str], Awaitable[bool]],
) -> None:
    """Background loop that stops idle unpinned generations after their TTL."""
    while not is_closed():
        idle_ttl = get_idle_ttl()
        per_gen_ttls = [
            float(g.ttl_seconds)
            for g in active.values()
            if g.ttl_seconds is not None and g.ttl_seconds > 0
        ]
        poll_base = min([t for t in ([idle_ttl] if idle_ttl else []) + per_gen_ttls] or [1.0])
        await asyncio.sleep(min(max(poll_base, 0.1), 5.0))
        expired = collect_expired_models(
            active,
            always_resident_models,
            idle_ttl=get_idle_ttl(),
            now=time.monotonic(),
        )
        for model_id in expired:
            await stop_fn(model_id)
