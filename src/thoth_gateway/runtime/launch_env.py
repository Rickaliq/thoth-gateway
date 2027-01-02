"""Environment compilation, flag hygiene, and GPU contract validation."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from thoth_gateway.runtime.launch_spec_models import (
    _SECRET_NAME_RE,
    EnvSpec,
    LaunchCompileError,
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STUDIO_PREFIX = "LLAMA_STUDIO_"
# SGLang SM70 forks whose runtime accepts numeric CUDA ids only and expects the
# current allocator-conf spelling.
_SM70_SGLANG_ENGINES = frozenset({"sglang_v100", "sglang_sxm2"})
_COMPOSITIONAL_KEYS = frozenset({"PATH", "LD_LIBRARY_PATH"})
AMD_VK_ICD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/vulkan/icd.d/radeon_icd.json",
    "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
)


def resolve_amd_vk_icd() -> str | None:
    """Return the installed AMD RADV Vulkan ICD manifest path, or None if absent."""
    for candidate in AMD_VK_ICD_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    return None


def is_amd_vk_icd_path(path: str | None) -> bool:
    """Return True if path matches a known AMD RADV Vulkan ICD manifest location."""
    return str(path or "").strip() in AMD_VK_ICD_CANDIDATES
_BASELINE_KEYS = (
    "HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "PATH",
    "USER",
    "LOGNAME",
    "SHELL",
    "HF_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)
_OWNED_PORT_FLAGS = frozenset({"--port", "--server-port", "--host"})


def _launch_policy(engine: str) -> dict[str, Any]:
    """The engine's declared launch policy (R5), read from its spec.

    Generated engines declare it in ``backend/engines/registry.py`` and the
    exporter writes it into their definitions; authoritative YAML engines
    declare it in their own file. Absent means "no constraints".
    """
    from backend.engines.registry import get_engine_spec

    spec = get_engine_spec(str(engine or ""))
    return dict(spec.launch_policy) if spec is not None else {}


def _cpu_supported(engine: str) -> bool:
    return bool(_launch_policy(engine).get("cpu_supported", True))


def _gpu_only_invariants(engine: str) -> tuple[str, ...]:
    raw = _launch_policy(engine).get("gpu_only_invariants") or ()
    return tuple(str(item) for item in raw)


def _reject_owned_flags(tokens: Sequence[Any], *, owned: set | None = None) -> None:
    owned_flags = _OWNED_PORT_FLAGS if owned is None else owned
    for token in tokens:
        if not isinstance(token, str):
            continue
        flag = token.split("=", 1)[0]
        if flag in owned_flags:
            raise LaunchCompileError(
                f"{flag} is Studio-owned and cannot be repeated in custom arguments",
                field=flag,
            )


def _user_env(config: Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    raw = config.get("runtime_env")
    values: dict[str, str] = {}
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise LaunchCompileError("runtime_env must be a mapping", field="runtime_env")
    for key, value in raw.items():
        name = str(key)
        _validate_env_name(name, field="runtime_env")
        if value is None:
            raise LaunchCompileError(
                f"{name} is null; use runtime_env_unset to remove it",
                field=name,
            )
        text = value if isinstance(value, str) else str(value)
        if "\x00" in text:
            raise LaunchCompileError(f"{name} contains a NUL byte", field=name)
        values[name] = text
    unset_raw = config.get("runtime_env_unset") or []
    if not isinstance(unset_raw, list):
        raise LaunchCompileError(
            "runtime_env_unset must be a list",
            field="runtime_env_unset",
        )
    unset: list[str] = []
    for item in unset_raw:
        name = str(item).strip()
        _validate_env_name(name, field="runtime_env_unset")
        if name in values:
            raise LaunchCompileError(
                f"{name} is both set and unset",
                field=name,
            )
        if name not in unset:
            unset.append(name)
    return values, unset


def _validate_env_name(name: str, *, field: str) -> None:
    if not name or not _ENV_NAME_RE.match(name) or "\x00" in name:
        raise LaunchCompileError(f"Invalid environment name {name!r}", field=field)
    if name.startswith(_STUDIO_PREFIX):
        raise LaunchCompileError(
            f"{name} is reserved by Studio",
            field=name,
        )


def _baseline_env() -> dict[str, str]:
    found: dict[str, str] = {}
    for key in _BASELINE_KEYS:
        if _SECRET_NAME_RE.search(key):
            continue
        value = os.environ.get(key)
        if value is None or "\x00" in value:
            continue
        found[key] = value
    return found


def _split_paths(value: str | None) -> list[str]:
    if not value:
        return []
    return [part for part in str(value).split(os.pathsep) if part]


def _compose_path(required: Sequence[str], user: str | None, baseline: str | None) -> str:
    ordered: list[str] = []
    seen = set()
    chunks: list[str] = list(required)
    if user:
        chunks.extend(_split_paths(user))
    if baseline:
        chunks.extend(_split_paths(baseline))
    for part in chunks:
        if part in seen:
            continue
        seen.add(part)
        ordered.append(part)
    return os.pathsep.join(ordered)


def _compile_env(
    config: Mapping[str, Any],
    *,
    engine: str,
    required_ld: Sequence[str],
    required_path: Sequence[str],
    engine_defaults: Mapping[str, str],
    active: Mapping[str, Any],
) -> EnvSpec:
    user_set, user_unset = _user_env(config)
    if engine in _SM70_SGLANG_ENGINES and "PYTORCH_CUDA_ALLOC_CONF" in user_set:
        user_set.setdefault("PYTORCH_ALLOC_CONF", user_set["PYTORCH_CUDA_ALLOC_CONF"])
        user_set.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    _apply_gpu_contract(config, user_set, user_unset, engine=engine, active=active)
    merged: dict[str, str] = {}
    baseline = _baseline_env()
    for key, value in baseline.items():
        if key in _COMPOSITIONAL_KEYS:
            continue
        merged[key] = value
    for key, value in engine_defaults.items():
        if key in _COMPOSITIONAL_KEYS:
            continue
        merged[key] = value
    for key, value in user_set.items():
        if key in _COMPOSITIONAL_KEYS:
            continue
        if key in {"CUDA_HOME", "CUDA_PATH"}:
            _validate_cuda_toolkit(value, field=key)
        merged[key] = value
    # A managed XDG_CACHE_HOME is the catch-all for JIT caches, but HF_HOME and
    # TORCH_HOME derive their default from it. Left alone, model WEIGHTS would
    # land inside the version's cache tree and be deleted by a rebuild flush.
    # Keep downloads in Studio's shared model cache unless the service/user
    # already chose a location.
    if "XDG_CACHE_HOME" in engine_defaults:
        from backend.paths import studio_data_dir

        model_cache_root = os.environ.get("HF_HOME") or os.path.join(studio_data_dir(), "hf-cache")
        for name, subdir in (("HF_HOME", ""), ("TORCH_HOME", "torch")):
            if name in merged or name in user_unset:
                continue
            merged[name] = os.path.join(model_cache_root, subdir) if subdir else model_cache_root
    for key in user_unset:
        if key in _COMPOSITIONAL_KEYS:
            if required_ld and key == "LD_LIBRARY_PATH":
                raise LaunchCompileError(
                    "Cannot unset LD_LIBRARY_PATH while the engine requires library paths",
                    field=key,
                )
            if required_path and key == "PATH":
                raise LaunchCompileError(
                    "Cannot unset PATH while the engine requires executable paths",
                    field=key,
                )
        for required in _gpu_only_invariants(engine):
            if key == required:
                raise LaunchCompileError(
                    f"{engine} requires {key}",
                    field=key,
                )
        merged.pop(key, None)
    path_user = user_set.get("PATH")
    if "PATH" not in user_unset:
        composed = _compose_path(required_path, path_user, baseline.get("PATH"))
        if composed:
            merged["PATH"] = composed
    ld_user = user_set.get("LD_LIBRARY_PATH")
    if "LD_LIBRARY_PATH" not in user_unset:
        composed_ld = _compose_path(
            required_ld,
            ld_user,
            baseline.get("LD_LIBRARY_PATH"),
        )
        if composed_ld:
            merged["LD_LIBRARY_PATH"] = composed_ld
    unset = [key for key in user_unset if key not in merged]
    return EnvSpec(set=merged, unset=unset)


def _validate_cuda_toolkit(path: str, *, field: str) -> None:
    if not path.strip():
        raise LaunchCompileError(f"{field} cannot be an empty toolkit path", field=field)
    if not os.path.isdir(path):
        raise LaunchCompileError(
            f"{field} does not describe an installed CUDA toolkit: {path}",
            field=field,
        )
    if not (os.path.isdir(os.path.join(path, "bin")) or os.path.isdir(os.path.join(path, "lib64"))):
        raise LaunchCompileError(
            f"{field} is not a CUDA toolkit prefix: {path}",
            field=field,
        )


def _apply_gpu_contract(
    config: Mapping[str, Any],
    user_set: dict[str, str],
    user_unset: list[str],
    *,
    engine: str,
    active: Mapping[str, Any],
) -> None:
    mode = str(config.get("gpu_mode") or "").strip().lower()
    devices = config.get("gpu_devices")
    raw = user_set.get("CUDA_VISIBLE_DEVICES")
    if mode and mode not in {"inherit", "selected", "cpu"}:
        raise LaunchCompileError(
            "gpu_mode must be inherit, selected, or cpu",
            field="gpu_mode",
        )
    if mode == "cpu":
        backend = str(config.get("backend") or active.get("build_config", {}).get("backend") or "")
        if not _cpu_supported(engine):
            raise LaunchCompileError(
                f"{engine} does not support CPU mode",
                field="gpu_mode",
            )
        if engine == "audio_cpp" and backend.lower() not in {"", "cpu"}:
            raise LaunchCompileError(
                "audio.cpp CPU mode conflicts with the selected backend",
                field="gpu_mode",
            )
        if raw not in (None, "", "-1"):
            raise LaunchCompileError(
                "CPU mode conflicts with CUDA_VISIBLE_DEVICES",
                field="CUDA_VISIBLE_DEVICES",
            )
        user_set.pop("CUDA_VISIBLE_DEVICES", None)
        if "CUDA_VISIBLE_DEVICES" not in user_unset:
            user_unset.append("CUDA_VISIBLE_DEVICES")
        return
    if mode == "selected":
        if not isinstance(devices, list) or not devices:
            raise LaunchCompileError(
                "Selected GPU mode requires an ordered non-empty gpu_devices list",
                field="gpu_devices",
            )
        ordered = [str(item).strip() for item in devices]
        if any(not item for item in ordered):
            raise LaunchCompileError("GPU identity is empty", field="gpu_devices")
        _reject_missing_devices(ordered)
        effective = _cuda_device_ids_for_engine(ordered, engine)
        joined = ",".join(effective)
        saved_joined = ",".join(ordered)
        if raw is not None and raw not in {saved_joined, joined}:
            raise LaunchCompileError(
                "gpu_devices conflicts with CUDA_VISIBLE_DEVICES",
                field="CUDA_VISIBLE_DEVICES",
            )
        user_set["CUDA_VISIBLE_DEVICES"] = joined
        # gpu_mode/gpu_devices are the authoritative representation. Older
        # saves and rapid UI mode changes can retain the CPU-mode unset marker;
        # selecting GPUs supersedes that stale marker.
        user_unset[:] = [name for name in user_unset if name != "CUDA_VISIBLE_DEVICES"]
        if len(ordered) == 1 and "VK_ICD_FILENAMES" not in user_set and "VK_ICD_FILENAMES" not in user_unset:
            sel = ordered[0]
            if sel.startswith("GPU-") and os.path.isfile("/usr/share/vulkan/icd.d/nvidia_icd.json"):
                user_set["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
            elif sel.startswith(("amd-", "card")):
                amd_icd = resolve_amd_vk_icd()
                if amd_icd:
                    user_set["VK_ICD_FILENAMES"] = amd_icd
                    user_set["CUDA_VISIBLE_DEVICES"] = ""
        _validate_parallelism(config, ordered)
        return
    if mode == "inherit":
        if isinstance(devices, list) and devices:
            raise LaunchCompileError(
                "Inherit mode cannot also pin gpu_devices",
                field="gpu_devices",
            )
        if raw is None:
            baseline = _inherit_cuda_baseline()
            if baseline:
                user_set["CUDA_VISIBLE_DEVICES"] = baseline
        return
    if raw is not None:
        parts = [part for part in raw.split(",") if part.strip()]
        _validate_parallelism(config, parts)
        if len(parts) == 1 and parts[0].startswith("GPU-") and "VK_ICD_FILENAMES" not in user_set and "VK_ICD_FILENAMES" not in user_unset:
            if os.path.isfile("/usr/share/vulkan/icd.d/nvidia_icd.json"):
                user_set["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    if is_amd_vk_icd_path(user_set.get("VK_ICD_FILENAMES")) and "CUDA_VISIBLE_DEVICES" not in user_set and "CUDA_VISIBLE_DEVICES" not in user_unset:
        user_set["CUDA_VISIBLE_DEVICES"] = ""


def _cuda_device_ids_for_engine(ordered: Sequence[str], engine: str) -> list[str]:
    """Translate UUID selections for runtimes that only accept numeric CUDA ids."""
    if engine not in _SM70_SGLANG_ENGINES:
        return list(ordered)
    try:
        from backend.services.model_metadata import get_startup_gpu_list

        inventory = get_startup_gpu_list() or {}
    except Exception:
        return list(ordered)
    gpus = inventory.get("gpus") if isinstance(inventory, dict) else None
    if not isinstance(gpus, list):
        return list(ordered)
    uuid_to_index = {
        str(gpu["uuid"]): str(gpu["index"])
        for gpu in gpus
        if isinstance(gpu, dict) and gpu.get("uuid") and gpu.get("index") is not None
    }
    return [uuid_to_index.get(device, device) for device in ordered]


def _inherit_cuda_baseline() -> str | None:
    """Deployment CUDA visibility for inherit mode.

    An unset value, ``all``, or a list of every device the process can see is
    not a selection. Copying that into the launch spec pins the model to every
    GPU. A narrower parent value is the deployment baseline.
    """
    baseline = os.environ.get("CUDA_VISIBLE_DEVICES")
    if baseline is None:
        return None
    text = baseline.strip()
    if not text or text.lower() == "all":
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts or _lists_every_visible_gpu(parts):
        return None
    return text


def _lists_every_visible_gpu(parts: Sequence[str]) -> bool:
    try:
        from backend.services.model_metadata import get_startup_gpu_list

        inventory = get_startup_gpu_list() or {}
    except Exception:
        return False
    gpus = inventory.get("gpus") if isinstance(inventory, dict) else None
    if not isinstance(gpus, list) or not gpus:
        return False
    indexes = []
    uuids = []
    for gpu in gpus:
        if not isinstance(gpu, dict):
            continue
        if gpu.get("index") is not None:
            indexes.append(str(gpu["index"]))
        if gpu.get("uuid"):
            uuids.append(str(gpu["uuid"]))
    selected = set(parts)
    if indexes and selected == set(indexes):
        return True
    if uuids and selected == set(uuids):
        return True
    return False


def _reject_missing_devices(ordered: Sequence[str]) -> None:
    try:
        from backend.services.model_metadata import get_startup_gpu_list

        inventory = get_startup_gpu_list() or {}
    except Exception:
        return
    gpus = inventory.get("gpus") if isinstance(inventory, dict) else None
    if not isinstance(gpus, list) or not gpus:
        if isinstance(inventory, dict) and inventory.get("cpu_only_mode"):
            raise LaunchCompileError(
                "Selected GPUs are not visible in this deployment",
                field="gpu_devices",
            )
        return
    known = set()
    for gpu in gpus:
        if not isinstance(gpu, dict):
            continue
        if gpu.get("uuid"):
            known.add(str(gpu["uuid"]))
        if gpu.get("index") is not None:
            known.add(str(gpu["index"]))
    missing = [item for item in ordered if item not in known]
    if missing:
        raise LaunchCompileError(
            "GPU identity is not visible in this deployment: " + ", ".join(missing),
            field="gpu_devices",
        )


def _validate_parallelism(config: Mapping[str, Any], devices: Sequence[str]) -> None:
    count = len(devices)
    if count <= 0:
        return
    for key in ("tensor_parallel_size", "tp", "pipeline_parallel_size"):
        raw = config.get(key)
        if raw in (None, ""):
            continue
        try:
            size = int(raw)
        except (TypeError, ValueError):
            continue
        if size > count:
            raise LaunchCompileError(
                f"{key}={size} exceeds the {count} selected GPU(s)",
                field=key,
            )
    raw_main = config.get("main_gpu")
    if raw_main not in (None, ""):
        try:
            main = int(raw_main)
        except (TypeError, ValueError):
            main = -1
        if main < 0 or main >= count:
            raise LaunchCompileError(
                "main_gpu is outside the effective CUDA device order",
                field="main_gpu",
            )


def _ld_from_lines(lines: Sequence[str]) -> list[str]:
    for line in lines:
        if line.startswith("LD_LIBRARY_PATH="):
            return _split_paths(line.split("=", 1)[1])
    return []
