"""Offline CPU-only tests for ROCm/AMD VRAM admission, safety guards, and reset cooldown."""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from thoth_gateway import cli
from thoth_gateway.dataplane.dataplane import ResolvedModel, StudioDataPlane
from thoth_gateway.dataplane.registry import (
    _GPU_VRAM_LIMIT_BYTES,
    Generation,
    GpuCooldownError,
    ProcessRegistry,
    RegistryError,
    RocmSafetyError,
    _classify_gpu_fault,
)
from thoth_gateway.dataplane.runtime_defaults import LIVE_APPLIED_SETTINGS
from thoth_gateway.dataplane.vram import (
    VramAdmission,
    VramAdmissionError,
    probe_all_gpus,
    probe_amd_drm,
    probe_nvidia_smi,
)
from thoth_gateway.runtime.launch_spec import (
    EnvSpec,
    LaunchSpec,
    launch_device_selection,
    launch_device_target,
)
from thoth_gateway.runtime.manifest_loader import load_gateway_config
from thoth_gateway.server import create_gateway_app


def _spec(
    model_id: str = "test-model",
    engine_id: str = "unsloth_llama_rocm",
    argv: list[str] | None = None,
    env_set: dict[str, str] | None = None,
    env_unset: list[str] | None = None,
) -> LaunchSpec:
    return LaunchSpec(
        model_id=model_id,
        engine_id=engine_id,
        engine_install_id="test",
        executable="/usr/bin/fake-engine",
        argv=list(argv or []),
        cwd=None,
        env=EnvSpec(set=dict(env_set or {}), unset=list(env_unset or [])),
    )


def _make_fake_drm(tmp_path: Path, *, total_mib: int = 16384, used_mib: int = 1024) -> Path:
    drm = tmp_path / "drm"
    pci = tmp_path / "0000:2d:00.0"
    pci.mkdir(parents=True)
    (pci / "vendor").write_text("0x1002\n", encoding="utf-8")
    (pci / "device").write_text("0x73bf\n", encoding="utf-8")
    (pci / "mem_info_vram_total").write_text(str(total_mib * 1024 * 1024) + "\n", encoding="utf-8")
    (pci / "mem_info_vram_used").write_text(str(used_mib * 1024 * 1024) + "\n", encoding="utf-8")
    (pci / "gpu_busy_percent").write_text("12\n", encoding="utf-8")

    card1 = drm / "card1"
    card1.mkdir(parents=True)
    (card1 / "device").symlink_to(pci)

    # Duplicate symlink pointing to same PCI slot must be deduped.
    card2 = drm / "card2"
    card2.mkdir(parents=True)
    (card2 / "device").symlink_to(pci)

    # Non-AMD card must be skipped.
    nv_pci = tmp_path / "0000:01:00.0"
    nv_pci.mkdir(parents=True)
    (nv_pci / "vendor").write_text("0x10de\n", encoding="utf-8")
    card0 = drm / "card0"
    card0.mkdir(parents=True)
    (card0 / "device").symlink_to(nv_pci)

    return drm


def test_probe_amd_drm_and_nvidia_smi_mixed(tmp_path: Path) -> None:
    drm = _make_fake_drm(tmp_path, total_mib=16384, used_mib=2048)
    amd = probe_amd_drm(drm)
    assert len(amd) == 1
    assert amd[0]["vendor"] == "amd"
    assert amd[0]["total_mib"] == 16384
    assert amd[0]["used_mib"] == 2048
    assert amd[0]["free_mib"] == 14336
    assert amd[0]["pci_slot"] == "0000:2d:00.0"
    assert amd[0]["vendor_index"] == 0

    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="0, GPU-abc-123, NVIDIA GeForce GTX 1070, 8192, 512, 7680\n",
        stderr="",
    )
    with patch("thoth_gateway.dataplane.vram.shutil.which", return_value="/usr/bin/nvidia-smi"):
        with patch("thoth_gateway.dataplane.vram.subprocess.run", return_value=fake_proc):
            nv, err = probe_nvidia_smi()
            assert err is None
            assert len(nv) == 1
            assert nv[0]["vendor"] == "nvidia"
            assert nv[0]["uuid"] == "GPU-abc-123"
            assert nv[0]["free_mib"] == 7680

            combined = probe_all_gpus(drm)
            assert combined["vendor"] == "mixed"
            assert combined["tooling"] == "drm+nvidia-smi"
            assert len(combined["gpus"]) == 2
            assert [g["index"] for g in combined["gpus"]] == [0, 1]
            assert [g["vendor"] for g in combined["gpus"]] == ["amd", "nvidia"]
            assert [g["vendor_index"] for g in combined["gpus"]] == [0, 0]


def test_launch_device_target_and_selection_never_pool_mixed_vendors() -> None:
    rocm = _spec(
        engine_id="unsloth_llama_rocm",
        argv=["--device", "ROCm0", "--n-gpu-layers", "99"],
        env_set={"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "GPU_DEVICE_ORDINAL": "0"},
    )
    t_rocm = launch_device_target(rocm)
    assert t_rocm.vendor == "amd"
    assert t_rocm.backend == "rocm"
    assert t_rocm.is_rocm is True
    assert launch_device_selection(rocm) == ("0",)

    # Dual-ICD Vulkan1 targets second ICD (AMD), never pooling NVIDIA+AMD.
    vk_dual_amd = _spec(
        engine_id="llama_cpp",
        argv=["--device", "Vulkan1"],
        env_set={
            "CUDA_VISIBLE_DEVICES": "",
            "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
        },
    )
    t_vk1 = launch_device_target(vk_dual_amd)
    assert t_vk1.vendor == "amd"
    assert t_vk1.backend == "vulkan"
    assert t_vk1.is_rocm is False
    assert t_vk1.tokens == ("0",)

    # Single-ICD NVIDIA Vulkan0 targets NVIDIA.
    vk_nv = _spec(
        engine_id="llama_cpp",
        argv=["--device", "Vulkan0"],
        env_set={
            "CUDA_VISIBLE_DEVICES": "",
            "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
        },
    )
    t_vk0 = launch_device_target(vk_nv)
    assert t_vk0.vendor == "nvidia"
    assert t_vk0.backend == "vulkan"
    assert t_vk0.tokens == ("0",)

    # CPU selections.
    assert launch_device_selection(_spec(engine_id="llama_cpp", argv=["--device", "CPU"])) is None
    assert launch_device_selection(_spec(engine_id="llama_cpp", env_set={"CUDA_VISIBLE_DEVICES": "-1"})) is None
    assert launch_device_selection(_spec(engine_id="llama_cpp", env_unset=["CUDA_VISIBLE_DEVICES"])) is None
    assert launch_device_selection(_spec(engine_id="llama_cpp", env_set={"CUDA_VISIBLE_DEVICES": ""})) is None


def test_vram_admission_respects_argv_fit_target_cap() -> None:
    async def _probe():
        return {
            "vendor": "amd",
            "tooling": "drm",
            "gpus": [
                {
                    "index": 0,
                    "vendor_index": 0,
                    "vendor": "amd",
                    "uuid": "amd-0000:2d:00.0",
                    "name": "RX 6800",
                    "total_mib": 16368,
                    "used_mib": 877,
                    "free_mib": 15491,
                }
            ],
        }

    async def _model_info(_model_id: str):
        return {"vram_estimate_mib": 14500, "file_size": None}

    vram = VramAdmission(model_info=_model_info, probe=_probe)
    vram.apply_settings({"vram_admission": "enforce", "workstation_envelope": "work"})

    # desktop=877 MiB -> reserve=2048, available=min(14336, 16368-2048)=14320.
    # fit_target=1024 -> cap 15344 > 14500, so static 14500 > 14320 rejects (409).
    tight = _spec(
        model_id="muse",
        engine_id="llama_rocm_rdna_boosts",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "1024"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(VramAdmissionError):
        asyncio.run(vram.admit(tight))

    # fit_target=3584 -> cap 12784 <= 14320, admitted cleanly with +fit_target provenance!
    safe = _spec(
        model_id="muse",
        engine_id="llama_rocm_rdna_boosts",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "3584"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    tok = asyncio.run(vram.admit(safe))
    assert tok is not None
    last = vram.snapshot()["last_admission"]
    assert last["decision"] == "admitted"
    assert last["estimate_mib"] == 12784
    assert "fit_target:3584" in last["estimate_source"]
    vram.release(tok)


def test_vram_admission_mixed_vendor_per_device_margins() -> None:
    async def _probe():
        return {
            "vendor": "mixed",
            "tooling": "drm+nvidia-smi",
            "gpus": [
                {
                    "index": 0,
                    "vendor_index": 0,
                    "vendor": "amd",
                    "uuid": "amd-0000:2d:00.0",
                    "name": "RX 6800",
                    "total_mib": 16384,
                    "used_mib": 2000,
                    "free_mib": 14384,
                },
                {
                    "index": 1,
                    "vendor_index": 0,
                    "vendor": "nvidia",
                    "uuid": "GPU-1070",
                    "name": "GTX 1070",
                    "total_mib": 8192,
                    "used_mib": 1000,
                    "free_mib": 7192,
                },
            ],
        }

    async def _model_info(model_id: str):
        if model_id == "amd-big":
            return {"vram_estimate_mib": 13500, "file_size": None}
        if model_id == "nv-fit":
            return {"vram_estimate_mib": 7000, "file_size": None}
        if model_id == "amd-derived":
            return {"vram_estimate_mib": None, "file_size": 14000 * 1024 * 1024}
        return None

    vram = VramAdmission(model_info=_model_info, probe=_probe)
    vram.apply_settings({"vram_admission": "enforce", "workstation_envelope": "work"})

    # AMD dynamic desktop: desktop=2000 -> reserve=max(2048, 2000+1024)=3024, available=13360.
    rocm_spec = _spec(
        model_id="amd-big",
        engine_id="unsloth_llama_rocm",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "2048"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(VramAdmissionError) as exc_info:
        asyncio.run(vram.admit(rocm_spec))
    assert exc_info.value.http_status == 409
    assert exc_info.value.code == "INSUFFICIENT_VRAM"
    assert exc_info.value.decision["safety_margin_mib"] == 3024
    assert exc_info.value.decision["available_mib"] == 13360

    # NVIDIA work envelope: margin is 0 MiB -> 7000 fits 7192!
    nv_spec = _spec(
        model_id="nv-fit",
        engine_id="llama_cpp",
        argv=["--device", "Vulkan0"],
        env_set={
            "CUDA_VISIBLE_DEVICES": "",
            "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
        },
    )
    tok = asyncio.run(vram.admit(nv_spec))
    assert tok is not None
    assert vram.snapshot()["last_admission"]["decision"] == "admitted"
    assert vram.snapshot()["last_admission"]["safety_margin_mib"] == 0
    vram.release(tok)

    # Derived-only file_size deficit warns instead of rejecting in enforce mode.
    derived_spec = _spec(
        model_id="amd-derived",
        engine_id="unsloth_llama_rocm",
        argv=["--device", "ROCm0"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    tok2 = asyncio.run(vram.admit(derived_spec))
    assert tok2 is not None
    assert vram.snapshot()["last_admission"]["decision"] == "warned"
    vram.release(tok2)


def test_rx6800_limit_and_live_applied_settings() -> None:
    assert _GPU_VRAM_LIMIT_BYTES["amd"] == int(13.5 * 1024**3)
    assert "workstation_envelope" in LIVE_APPLIED_SETTINGS


def test_cli_build_vram_admission_and_manifest_settings(tmp_path: Path, monkeypatch) -> None:
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"0" * (2 * 1024 * 1024))
    manifest = tmp_path / "thoth.yaml"
    manifest.write_text(
        f"""
idle_ttl_seconds: 120
vram_admission: warn
workstation_envelope: heavy
models:
  - id: m1
    cmd: [fake-engine, -m, "{gguf}", --port, "${{PORT}}"]
    vram_estimate_mib: 4096
""",
        encoding="utf-8",
    )
    settings, entries = load_gateway_config(manifest)
    assert settings["vram_admission"] == "warn"
    assert settings["workstation_envelope"] == "heavy"

    # Env overrides win; defaults when omitted are enforce + work.
    monkeypatch.delenv("THOTH_VRAM_ADMISSION", raising=False)
    monkeypatch.delenv("THOTH_WORKSTATION_ENVELOPE", raising=False)
    adm = cli._build_vram_admission(settings, entries)
    assert adm.mode == "warn"
    assert adm.effective_margin_mib("amd") == 16384

    adm_default = cli._build_vram_admission({}, entries)
    assert adm_default.mode == "enforce"
    assert adm_default.effective_margin_mib("amd") == 2048

    file_size, est = asyncio.run(adm._model_estimate_inputs("m1"))
    assert file_size == 2 * 1024 * 1024
    assert est == 4096


def test_rocm_safety_guard_blocks_unsafe_launches_and_fails_closed() -> None:
    async def _noop_factory(model_id: str):
        raise AssertionError("should not be called")

    vram = VramAdmission()
    vram.apply_settings({"vram_admission": "off", "workstation_envelope": "work"})
    reg = ProcessRegistry(_noop_factory, admission=vram)

    # 1. Missing --fit / --fit-target with --n-gpu-layers 99 -> 422.
    with pytest.raises(RocmSafetyError) as exc1:
        reg._check_rocm_safety(
            _spec(
                argv=["--device", "ROCm0", "--n-gpu-layers", "99"],
                env_set={"HIP_VISIBLE_DEVICES": "0"},
            )
        )
    assert exc1.value.http_status == 422
    assert exc1.value.code == "ROCM_SAFETY_VIOLATION"

    # 2. --fit-target too low (< 2048), using = syntax -> 422.
    with pytest.raises(RocmSafetyError):
        reg._check_rocm_safety(
            _spec(
                argv=["--device=ROCm0", "--n-gpu-layers=99", "--fit=on", "--fit-target=1024"],
                env_set={"HIP_VISIBLE_DEVICES": "0"},
            )
        )

    # 3. --mmproj without --no-mmproj-offload or --fit -> 422.
    with pytest.raises(RocmSafetyError):
        reg._check_rocm_safety(
            _spec(
                argv=["--device", "ROCm0", "--mmproj", "/tmp/mmproj.gguf", "--n-gpu-layers", "0"],
                env_set={"HIP_VISIBLE_DEVICES": "0"},
            )
        )

    # 4. --fit-target 2048 passes cleanly (matches recommended desktop reserve 2048 MiB).
    reg._check_rocm_safety(
        _spec(
            argv=["--device", "ROCm0", "--n-gpu-layers", "99", "--fit", "on", "--fit-target", "2048"],
            env_set={"HIP_VISIBLE_DEVICES": "0"},
        )
    )

    # 5. --fit-target 2560 + --mmproj with --no-mmproj-offload passes cleanly.
    reg._check_rocm_safety(
        _spec(
            argv=[
                "--device",
                "ROCm0",
                "--n-gpu-layers",
                "99",
                "--mmproj",
                "/tmp/mmproj.gguf",
                "--no-mmproj-offload",
                "--fit",
                "on",
                "--fit-target",
                "2560",
            ],
            env_set={"HIP_VISIBLE_DEVICES": "0"},
        )
    )

    # 6. Idle envelope keeps protected AMD reserve floor at 2048 MiB -> guard still blocks unsafe launch.
    vram.set_workstation_envelope("idle")
    with pytest.raises(RocmSafetyError):
        reg._check_rocm_safety(
            _spec(
                argv=["--device", "ROCm0", "--n-gpu-layers", "99"],
                env_set={"HIP_VISIBLE_DEVICES": "0"},
            )
        )

    # 7. Unexpected exception inside admission.admit() fails closed on protected-desktop AMD.
    class _BrokenAdmission:
        def bind_activity(self, emitter):
            pass

        def effective_margin_mib(self, vendor=None):
            return 2560 if vendor == "amd" else 0

        async def admit(self, spec):
            raise RuntimeError("probe exploded")

    def _fake_amd_probe():
        return {"gpus": [{"index": 0, "vendor_index": 0, "vendor": "amd", "name": "RX 6800"}]}

    reg_fail_closed = ProcessRegistry(
        _noop_factory, admission=_BrokenAdmission(), hardware_probe=_fake_amd_probe
    )
    safe_rocm = _spec(
        argv=["--device", "ROCm0", "--n-gpu-layers", "99", "--fit", "on", "--fit-target", "2560"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(RocmSafetyError, match="probe exploded"):
        asyncio.run(reg_fail_closed._admit_launch(safe_rocm))


def test_gpu_fault_classifier_and_cooldown_circuit_breaker() -> None:
    sig = _classify_gpu_fault(-6, ["normal shutdown"])
    assert sig is not None and sig["severity"] == "crash" and sig["latched"] is False

    rst = _classify_gpu_fault(1, ["fatal: VRAM is lost due to GPU reset!"])
    assert rst is not None and rst["severity"] == "reset" and rst["latched"] is True

    async def _noop_factory(model_id: str):
        raise AssertionError("should not spawn")

    reg = ProcessRegistry(_noop_factory, sigabrt_cooldown_seconds=45.0)
    fake_proc = SimpleNamespace(pid=999999, poll=lambda: -6, returncode=-6)
    gen = Generation(
        model_id="qwen3-6-14b",
        revision="r1",
        port=12345,
        process=fake_proc,  # type: ignore[arg-type]
        engine_id="unsloth_llama_rocm",
        is_rocm=True,
        gpu_cooldown_key="amd",
    )
    reg.inspect_generation_fault(gen)
    status = reg.cooldown_status()
    assert len(status) == 1
    assert status[0]["device"] == "amd"
    assert status[0]["latched"] is False
    assert status[0]["retry_after"] is not None and status[0]["retry_after"] > 0

    # Blocks subsequent AMD launch (even on Vulkan1!).
    vk_amd = _spec(
        model_id="lfm2-5-vl",
        engine_id="llama_cpp",
        argv=["--device", "Vulkan1"],
        env_set={
            "CUDA_VISIBLE_DEVICES": "",
            "VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
        },
    )
    with pytest.raises(GpuCooldownError) as exc_cd:
        asyncio.run(reg._admit_launch(vk_amd))
    assert exc_cd.value.http_status == 503
    assert exc_cd.value.code == "GPU_RESET_COOLDOWN"
    assert exc_cd.value.payload()["retry_after"] > 0

    # Escalate to latched reset cooldown; subsequent SIGABRT must not downgrade it.
    gen.logs.append("stderr: ggml_cuda_error in mtmd_subcontext::encode")
    reg.inspect_generation_fault(gen)
    assert reg.cooldown_status()[0]["latched"] is True
    gen.logs.clear()
    reg.inspect_generation_fault(gen)
    assert reg.cooldown_status()[0]["latched"] is True

    # Admin routes expose cooldowns and clear them.
    app = create_gateway_app(registry=reg)
    client = TestClient(app)
    assert len(client.get("/api/proxy").json()["gpu_cooldowns"]) == 1

    r_clear = client.post("/api/admin/gpu-cooldown/clear", json={"device": "amd"})
    assert r_clear.status_code == 200
    assert r_clear.json()["cleared"] == ["amd"]
    assert r_clear.json()["gpu_cooldowns"] == []


def test_terminate_waits_for_rocm_vram_settling() -> None:
    readings = iter([9000, 5000, 1200])
    calls: list[str] = []

    def _reader(path: str) -> int:
        calls.append(path)
        return next(readings, 1200)

    async def _noop_factory(model_id: str):
        raise AssertionError("unused")

    reg = ProcessRegistry(
        _noop_factory,
        vram_used_reader=_reader,
        vram_settle_timeout=3.0,
        rocm_terminate_cooldown=0.0,
    )
    fake_proc = SimpleNamespace(pid=999998, poll=lambda: 0, returncode=0)
    gen = Generation(
        model_id="rocm-m",
        revision="r1",
        port=12346,
        process=fake_proc,  # type: ignore[arg-type]
        engine_id="unsloth_llama_rocm",
        is_rocm=True,
        gpu_cooldown_key="amd",
        vram_used_paths=["/fake/card1/mem_info_vram_used"],
        vram_baseline_mib=1024,
        draining=True,
    )
    with patch("thoth_gateway.dataplane.registry.os.killpg", side_effect=ProcessLookupError):
        asyncio.run(reg._terminate(gen))
    assert len(calls) == 3


def test_registry_vram_property_and_error_propagation_routes() -> None:
    async def _noop_factory(model_id: str):
        raise AssertionError("unused")

    vram = VramAdmission()
    reg = ProcessRegistry(_noop_factory, admission=vram)
    assert reg.vram is vram

    # Structured RegistryError.response() contract for RocmSafetyError & GpuCooldownError.
    s_status, s_body, s_code = RegistryError.response(
        RocmSafetyError("missing --fit-target", detail={"model": "m1"})
    )
    assert s_status == 422
    assert s_body["code"] == "ROCM_SAFETY_VIOLATION"
    assert s_code == "rocm_safety_violation"

    async def _fail_cooldown(model_id: str, **kwargs):
        raise GpuCooldownError(
            "GPU amd cooling down",
            detail={"device": "amd", "retry_after": 30.0, "latched": False},
        )

    reg.acquire = _fail_cooldown  # type: ignore[method-assign]

    dataplane = StudioDataPlane(
        registry=reg,
        resolve_model=lambda m: ResolvedModel(model_id=m, use_model_name=m, engine_id="unsloth_llama_rocm", request_name=m),
    )
    app = create_gateway_app(registry=reg, dataplane=dataplane)
    client = TestClient(app)

    # Real ProcessRegistry exposes .vram -> 200 (not 503).
    r_env = client.post("/api/admin/workstation-envelope", json={"envelope": "work"})
    assert r_env.status_code == 200
    assert r_env.json()["amd_margin_mib"] == 2048

    # /api/models/{id}/load preserves GpuCooldownError 503 + retry_after.
    r_load = client.post("/api/models/m1/load")
    assert r_load.status_code == 503
    assert r_load.json()["code"] == "GPU_RESET_COOLDOWN"
    assert r_load.json()["retry_after"] == 30.0

    # /api/runtime/hud exposes gpu_cooldowns and vram summary.
    r_hud = client.get("/api/runtime/hud")
    assert r_hud.status_code == 200
    assert "gpu_cooldowns" in r_hud.json()
    assert r_hud.json()["vram"]["workstation_envelope"] == "work"


def test_admit_launch_evicts_lru_idle_same_gpu_and_respects_guards() -> None:
    import time

    from thoth_gateway.dataplane.vram import VramAdmissionError

    async def _noop_factory(model_id: str):
        raise AssertionError("unused")

    stopped: list[str] = []
    admit_calls = 0

    class _FakeAdmission:
        async def admit(self, spec: LaunchSpec):
            nonlocal admit_calls
            admit_calls += 1
            if "idle-amd-old" not in stopped:
                raise VramAdmissionError(
                    {
                        "decision": "rejected",
                        "model": spec.model_id,
                        "deficit_mib": 11000,
                        "available_mib": 1500,
                        "estimate_mib": 12500,
                        "safety_margin_mib": 2560,
                        "devices": [{"vendor": "amd", "index": 0}],
                        "reason": "insufficient vram",
                    }
                )
            return {"token": "ok"}

        def release(self, token):
            pass

    def _fake_amd_probe():
        return {"gpus": [{"index": 0, "vendor_index": 0, "vendor": "amd", "name": "RX 6800"}]}

    reg = ProcessRegistry(
        _noop_factory, admission=_FakeAdmission(), hardware_probe=_fake_amd_probe
    )

    async def _fake_stop(model_id: str) -> bool:
        stopped.append(model_id)
        reg._active.pop(model_id, None)
        return True

    reg.stop = _fake_stop  # type: ignore[method-assign]

    now = time.monotonic()
    fake_proc = SimpleNamespace(pid=1, poll=lambda: None, returncode=None)
    # Must NOT evict: different GPU, always_resident, inflight>0, or active lease.
    reg._active["idle-nvidia"] = Generation(
        model_id="idle-nvidia", revision="r", port=1, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="nvidia", last_used=now - 500,
    )
    reg._active["pinned-amd"] = Generation(
        model_id="pinned-amd", revision="r", port=2, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", always_resident=True, last_used=now - 400,
    )
    reg._active["busy-amd"] = Generation(
        model_id="busy-amd", revision="r", port=3, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", inflight=1, last_used=now - 300,
    )
    reg._active["leased-amd"] = Generation(
        model_id="leased-amd", revision="r", port=4, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", lease_expires_at=now + 60.0, last_used=now - 250,
    )
    # Eligible LRU idle models on AMD:
    reg._active["idle-amd-old"] = Generation(
        model_id="idle-amd-old", revision="r", port=5, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", last_used=now - 200,
    )
    reg._active["idle-amd-new"] = Generation(
        model_id="idle-amd-new", revision="r", port=6, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", last_used=now - 10,
    )

    rocm_spec = _spec(
        model_id="muse-glimmer",
        engine_id="llama_rocm_rdna_boosts",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "3840"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    token = asyncio.run(reg._admit_launch_with_eviction("muse-glimmer", rocm_spec))
    assert token == {"token": "ok"}
    assert stopped == ["idle-amd-old"]
    assert admit_calls == 2
    assert "idle-nvidia" in reg._active
    assert "pinned-amd" in reg._active
    assert "busy-amd" in reg._active
    assert "leased-amd" in reg._active
    assert "idle-amd-new" in reg._active
    assert any(
        a.value["type"] == "vram_eviction" and a.value["evicted_model"] == "idle-amd-old"
        for a in reg.activities
    )


def test_admit_launch_eviction_fails_closed_when_nothing_evictable() -> None:
    import time

    from thoth_gateway.dataplane.vram import VramAdmissionError

    async def _noop_factory(model_id: str):
        raise AssertionError("unused")

    class _AlwaysReject:
        async def admit(self, spec: LaunchSpec):
            raise VramAdmissionError(
                {
                    "decision": "rejected",
                    "model": spec.model_id,
                    "deficit_mib": 5000,
                    "available_mib": 1000,
                    "estimate_mib": 6000,
                    "safety_margin_mib": 2560,
                    "devices": [{"vendor": "amd", "index": 0}],
                    "reason": "still full",
                }
            )

    def _fake_amd_probe():
        return {"gpus": [{"index": 0, "vendor_index": 0, "vendor": "amd", "name": "RX 6800"}]}

    reg = ProcessRegistry(
        _noop_factory, admission=_AlwaysReject(), hardware_probe=_fake_amd_probe
    )
    fake_proc = SimpleNamespace(pid=2, poll=lambda: None, returncode=None)
    reg._active["busy-amd"] = Generation(
        model_id="busy-amd", revision="r", port=1, process=fake_proc,  # type: ignore[arg-type]
        gpu_cooldown_key="amd", inflight=1, last_used=time.monotonic() - 100,
    )
    rocm_spec = _spec(
        model_id="muse-glimmer",
        engine_id="llama_rocm_rdna_boosts",
        argv=["--device", "ROCm0", "--fit", "on", "--fit-target", "3840"],
        env_set={"HIP_VISIBLE_DEVICES": "0"},
    )
    with pytest.raises(VramAdmissionError):
        asyncio.run(reg._admit_launch_with_eviction("muse-glimmer", rocm_spec))
