"""Adversarial offline tests for VRAM admission, reserve floors, leases, and invalid specs."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from thoth_gateway.dataplane.registry import (
    DEFAULT_ROCM_PROTECTED_MARGIN_MIB,
    Generation,
    ProcessRegistry,
    RocmSafetyError,
)
from thoth_gateway.dataplane.vram import VramAdmission, VramAdmissionError
from thoth_gateway.dataplane.vram_estimates import (
    DEFAULT_SAFETY_MARGIN_MIB,
    ESTIMATE_UNKNOWN,
    MAX_ESTIMATE_MIB,
    MAX_SAFETY_MARGIN_MIB,
    normalize_mode,
    normalize_overrides,
    normalize_safety_margin,
    resolve_estimate,
    weights_only_lower_bound_mib,
)
from thoth_gateway.dataplane.vram_selection import (
    _extract_fit_target_mib,
    _Reservation,
    device_rows,
    reserved_by_device,
    select_devices,
)
from thoth_gateway.runtime.launch_spec import EnvSpec, LaunchSpec


def _spec(
    model_id: str = "model-a",
    engine_id: str = "engine-rocm",
    executable: str = "/usr/bin/fake-engine",
    argv: list[str] | None = None,
    env_set: dict[str, str] | None = None,
    env_unset: list[str] | None = None,
) -> LaunchSpec:
    return LaunchSpec(
        model_id=model_id,
        engine_id=engine_id,
        engine_install_id="test",
        executable=executable,
        argv=list(argv or []),
        cwd=None,
        env=EnvSpec(set=dict(env_set or {}), unset=list(env_unset or [])),
    )


def _gpu(
    index: int = 0,
    *,
    vendor: str = "amd",
    name: str = "Generic GPU A",
    total_mib: int = 16384,
    used_mib: int = 1024,
    vendor_index: int | None = 0,
    uuid: str = "GPU-generic-0",
    pci_slot: str = "0000:00:01.0",
) -> dict:
    return {
        "index": index,
        "vendor_index": index if vendor_index is None else vendor_index,
        "vendor": vendor,
        "name": name,
        "total_mib": total_mib,
        "used_mib": used_mib,
        "free_mib": max(0, total_mib - used_mib),
        "uuid": uuid,
        "pci_slot": pci_slot,
    }


def _fake_generation(model_id: str = "model-a", pid: int = 4242) -> Generation:
    proc = MagicMock()
    proc.pid = pid
    proc.poll.return_value = None
    proc.returncode = None
    return Generation(
        model_id=model_id,
        revision="rev-1",
        port=18999,
        process=proc,
        engine_id="engine-generic",
    )


# ---------------------------------------------------------------------------
# 1. NaN / Inf / negative / overflow VRAM budgets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf"), -1, -10**9, 0, True, False, "not-a-num", None],
)
def test_weights_lower_bound_rejects_non_finite_and_invalid_sizes(bad_value) -> None:
    assert weights_only_lower_bound_mib(bad_value) is None


def test_weights_lower_bound_handles_very_large_integer() -> None:
    huge = 10**24
    result = weights_only_lower_bound_mib(huge)
    assert isinstance(result, int)
    assert result > 0


@pytest.mark.parametrize(
    "bad_margin,expected",
    [
        (float("nan"), DEFAULT_SAFETY_MARGIN_MIB),
        (float("inf"), DEFAULT_SAFETY_MARGIN_MIB),
        (float("-inf"), DEFAULT_SAFETY_MARGIN_MIB),
        (-512, 0),
        (-1, 0),
        (True, DEFAULT_SAFETY_MARGIN_MIB),
        (False, DEFAULT_SAFETY_MARGIN_MIB),
        ("bad", DEFAULT_SAFETY_MARGIN_MIB),
        (MAX_SAFETY_MARGIN_MIB + 999999, MAX_SAFETY_MARGIN_MIB),
    ],
)
def test_normalize_safety_margin_clamps_and_guards_non_finite(bad_margin, expected: int) -> None:
    assert normalize_safety_margin(bad_margin) == expected


def test_normalize_overrides_drops_nan_inf_negative_bool_and_overflow() -> None:
    raw = {
        "nan-model": float("nan"),
        "inf-model": float("inf"),
        "ninf-model": float("-inf"),
        "neg-model": -2048,
        "zero-model": 0,
        "bool-true": True,
        "bool-false": False,
        "overflow-model": MAX_ESTIMATE_MIB + 1,
        "str-bad": "invalid",
        "   ": 1024,
        "valid-model": 4096,
    }
    normalized = normalize_overrides(raw)
    assert normalized == {"valid-model": 4096}


def test_resolve_estimate_rejects_non_finite_and_bool_observations() -> None:
    for bad in (float("nan"), float("inf"), float("-inf"), -100, 0, True, False, "abc"):
        est = resolve_estimate(
            "model-x",
            overrides={"model-x": bad},  # type: ignore[dict-item]
            observed={"model-x": {"mib": bad}},
            file_size_bytes=bad,
        )
        assert est.source == ESTIMATE_UNKNOWN
        assert est.mib is None


@pytest.mark.parametrize(
    "raw_mode,expected",
    [
        ("ENFORCE", "enforce"),
        ("Warn", "warn"),
        ("invalid", "off"),
        (None, "off"),
        (float("nan"), "off"),
        (123, "off"),
    ],
)
def test_normalize_mode_fails_safe_to_off(raw_mode, expected: str) -> None:
    assert normalize_mode(raw_mode) == expected


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["--fit", "on", "--fit-target", "nan"], None),
        (["--fit", "on", "--fit-target", "inf"], None),
        (["--fit", "on", "--fit-target", "-inf"], None),
        (["--fit=on", "--fit-target=inf"], None),
        (["--fit", "on", "--fit-target", "-256"], 0),
        (["--fit", "on", "--fit-target", "2048"], 2048),
        (["--fit", "off", "--fit-target", "2048"], None),
        ("not-a-list", None),
    ],
)
def test_extract_fit_target_guards_non_finite_values(argv, expected) -> None:
    assert _extract_fit_target_mib(argv) == expected


def test_device_rows_never_produce_negative_available_or_free() -> None:
    devices = [
        _gpu(0, total_mib=8192, used_mib=12000),  # free clamped to 0
        _gpu(1, total_mib=8192, used_mib=6000),
    ]
    rows, available, total_margin = device_rows(
        devices,
        reserved={0: 99999, 1: 4000},
        margin_for_vendor=lambda _vendor: 2560,
    )
    assert all(r["free_mib"] >= 0 for r in rows)
    assert all(r["available_mib"] >= 0 for r in rows)
    assert available == 0
    assert total_margin == 5120


def test_reserved_by_device_handles_empty_devices_and_multi_gpu_split() -> None:
    res = [
        _Reservation(token="t0", model="m0", devices=(), mib=4096, basis="settings", at=1.0),
        _Reservation(token="t1", model="m1", devices=(0, 1, 2), mib=1000, basis="settings", at=2.0),
    ]
    totals = reserved_by_device(res)
    assert totals == {0: 333, 1: 333, 2: 333}


# ---------------------------------------------------------------------------
# 2. Desktop reserve floor invariants
# ---------------------------------------------------------------------------


def test_desktop_reserve_floor_holds_across_settings_and_envelopes() -> None:
    vram = VramAdmission()

    # Even if settings attempt a negative or zero safety margin, the protected
    # desktop reserve floor for the AMD envelope remains enforced.
    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "vram_safety_margin_mib": -5000,
            "workstation_envelope": "work",
        }
    )
    assert vram.effective_margin_mib("amd") >= DEFAULT_ROCM_PROTECTED_MARGIN_MIB

    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "vram_safety_margin_mib": 0,
            "workstation_envelope": "heavy",
        }
    )
    assert vram.effective_margin_mib("amd") == 16384

    # An unknown envelope must not lower or corrupt the active envelope.
    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "vram_safety_margin_mib": 512,
            "workstation_envelope": "nonexistent",
        }
    )
    assert vram.effective_margin_mib("amd") == 16384

    # Raising the global safety margin strictly increases the AMD floor.
    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "vram_safety_margin_mib": 20480,
            "workstation_envelope": "idle",
        }
    )
    assert vram.effective_margin_mib("amd") == 20480


def test_enforce_mode_rejects_launch_that_breaches_desktop_reserve_floor() -> None:
    async def _probe():
        return {
            "vendor": "amd",
            "tooling": "drm",
            "gpus": [_gpu(0, vendor="amd", name="Primary GPU", total_mib=16384, used_mib=4096)],
        }

    vram = VramAdmission(probe=_probe)
    vram.apply_settings(
        {
            "vram_admission": "enforce",
            "vram_safety_margin_mib": 0,
            "workstation_envelope": "work",
            # total=16384, used=4096 -> reserve=max(2048, 4096+1024)=5120, usable=11264
            "vram_estimates": {"tight-model": 11500},
        }
    )
    spec = _spec(
        model_id="tight-model",
        engine_id="engine-rocm",
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(VramAdmissionError) as exc_info:
        asyncio.run(vram.admit(spec))
    assert exc_info.value.decision["decision"] == "rejected"
    assert exc_info.value.decision["safety_margin_mib"] == 5120
    assert exc_info.value.decision["deficit_mib"] == 11500 - 11264


def test_rocm_safety_guard_rejects_missing_fit_and_unbounded_kv() -> None:
    async def _noop_factory(_model_id: str):
        raise AssertionError("not called")

    vram = VramAdmission()
    vram.apply_settings({"vram_admission": "enforce", "workstation_envelope": "work"})
    registry = ProcessRegistry(_noop_factory, admission=vram)

    bad_spec = _spec(
        model_id="unsafe-model",
        engine_id="unsloth_llama_rocm",
        argv=["--model", "/models/test.gguf"],  # missing --fit on and --fit-target
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(RocmSafetyError):
        registry._check_rocm_safety(bad_spec)


# ---------------------------------------------------------------------------
# 3. Concurrent lease contention
# ---------------------------------------------------------------------------


def test_concurrent_vram_reservations_serialize_and_prevent_overcommit() -> None:
    async def _run() -> None:
        async def _probe():
            return {
                "vendor": "nvidia",
                "tooling": "nvidia-smi",
                "gpus": [
                    _gpu(
                        0,
                        vendor="nvidia",
                        name="Secondary GPU",
                        total_mib=10240,
                        used_mib=0,
                        uuid="GPU-sec-0",
                    )
                ],
            }

        vram = VramAdmission(probe=_probe)
        vram.apply_settings(
            {
                "vram_admission": "enforce",
                "vram_safety_margin_mib": 0,
                "workstation_envelope": "idle",
                "vram_estimates": {"model-1": 6000, "model-2": 6000},
            }
        )
        spec_1 = _spec("model-1", "engine-cuda", env_set={"CUDA_VISIBLE_DEVICES": "0"})
        spec_2 = _spec("model-2", "engine-cuda", env_set={"CUDA_VISIBLE_DEVICES": "0"})

        token_1 = await vram.admit(spec_1)
        assert token_1 is not None

        # Second concurrent launch sees model-1's active reservation and must be rejected.
        with pytest.raises(VramAdmissionError) as exc_info:
            await vram.admit(spec_2)
        assert exc_info.value.decision["available_mib"] == 4240

        # Idempotent double release restores capacity.
        vram.release(token_1)
        vram.release(token_1)
        token_2 = await vram.admit(spec_2)
        assert token_2 is not None
        vram.release(token_2)

    asyncio.run(_run())


def test_concurrent_acquire_lease_and_release_lease_respect_owner(tmp_path) -> None:
    async def _run() -> None:
        async def _noop_factory(_model_id: str):
            raise AssertionError("not called")

        registry = ProcessRegistry(_noop_factory, state_dir=tmp_path)
        gen = _fake_generation("model-a", pid=9001)
        registry._active["model-a"] = gen

        # Bounds negative, zero, and absurdly large TTL values.
        exp_min = registry.acquire_lease("model-a", -10.0, owner="worker-a")
        exp_max = registry.acquire_lease("model-a", 10**9, owner="worker-a")
        assert exp_min is not None and exp_max is not None
        assert exp_max > exp_min

        # Different owner cannot steal or release worker-a's lease.
        released_wrong = await registry.release_lease("model-a", owner="worker-b")
        assert released_wrong is False
        assert gen.lease_owner == "worker-a"

        # Matching owner releases cleanly.
        released_ok = await registry.release_lease("model-a", owner="worker-a")
        assert released_ok is True
        assert gen.lease_owner is None
        assert gen.lease_expires_at is None

        # Non-existent model returns None / False without raising.
        assert registry.acquire_lease("missing", 30.0, owner="worker-a") is None
        assert await registry.release_lease("missing", owner="worker-a") is False

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Invalid engine spec inputs
# ---------------------------------------------------------------------------


def test_select_devices_handles_invalid_and_unmappable_specs() -> None:
    gpus = [_gpu(0, vendor="amd", uuid="GPU-a-0", pci_slot="0000:00:01.0")]

    # Unknown UUID token must return unmappable, not crash.
    sel_bad_uuid = select_devices(
        _spec(env_set={"HIP_VISIBLE_DEVICES": "GPU-does-not-exist"}), gpus
    )
    assert sel_bad_uuid.error == "unmappable"
    assert sel_bad_uuid.devices == []

    # Out-of-range GPU index must return unmappable.
    sel_bad_idx = select_devices(_spec(env_set={"HIP_VISIBLE_DEVICES": "99"}), gpus)
    assert sel_bad_idx.error == "unmappable"

    # Malformed vendor / missing nvidia GPU in AMD-only inventory.
    sel_wrong_vendor = select_devices(
        _spec(engine_id="engine-cuda", env_set={"CUDA_VISIBLE_DEVICES": "0"}), gpus
    )
    assert sel_wrong_vendor.error == "unmappable"

    # Completely degenerate spec object with missing attributes must not crash.
    sel_degenerate = select_devices(SimpleNamespace(), gpus)
    assert sel_degenerate.error in (None, "cpu", "unmappable")


def test_vram_admission_admits_unknown_when_model_info_raises_or_returns_garbage() -> None:
    async def _run() -> None:
        async def _probe():
            return {
                "vendor": "nvidia",
                "tooling": "nvidia-smi",
                "gpus": [_gpu(0, vendor="nvidia", total_mib=8192, used_mib=0)],
            }

        async def _bad_info(_model_id: str):
            raise RuntimeError("catalog unavailable")

        vram = VramAdmission(model_info=_bad_info, probe=_probe)
        vram.apply_settings({"vram_admission": "enforce", "workstation_envelope": "idle"})
        spec = _spec("mystery-model", "engine-cuda", env_set={"CUDA_VISIBLE_DEVICES": "0"})
        token = await vram.admit(spec)
        assert token is not None
        assert vram.snapshot()["last_admission"]["decision"] == "unknown"
        vram.release(token)

        # Invalid numeric strings in model_info must also degrade gracefully.
        async def _garbage_info(_model_id: str):
            return {"file_size": "not-an-int", "vram_estimate_mib": float("inf")}

        vram2 = VramAdmission(model_info=_garbage_info, probe=_probe)
        vram2.apply_settings({"vram_admission": "enforce", "workstation_envelope": "idle"})
        token2 = await vram2.admit(spec)
        assert token2 is not None
        assert vram2.snapshot()["last_admission"]["decision"] == "unknown"
        vram2.release(token2)

    asyncio.run(_run())


def test_vram_admission_handles_probe_exception_and_empty_gpu_list() -> None:
    async def _run() -> None:
        async def _boom_probe():
            raise OSError("driver unreachable")

        vram = VramAdmission(probe=_boom_probe)
        vram.apply_settings({"vram_admission": "enforce"})
        spec = _spec("model-a", "engine-cuda", env_set={"CUDA_VISIBLE_DEVICES": "0"})
        token = await vram.admit(spec)
        assert token is None
        assert vram.snapshot()["last_admission"]["decision"] == "unknown"

        # Empty GPU list with no tooling means CPU-only skip.
        async def _cpu_probe():
            return {"vendor": None, "tooling": "none", "gpus": [], "error": None}

        vram_cpu = VramAdmission(probe=_cpu_probe)
        vram_cpu.apply_settings({"vram_admission": "enforce"})
        assert await vram_cpu.admit(spec) is None
        assert vram_cpu.snapshot()["last_admission"]["decision"] == "skipped"

    asyncio.run(_run())
