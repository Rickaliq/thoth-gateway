"""Pure launch and proxy specs for every registered inference engine.

The compiler emits structured argv before any shell rendering. Placeholders are
typed objects, never interpolated strings. Preview and manifest publication
share this output.

This module is a backward-compatible facade re-exporting the cohesive
submodules:

- ``thoth_gateway.runtime.launch_spec_models``: dataclasses, schema, hashing, redaction
- ``thoth_gateway.runtime.launch_device``: device target and selection parsing
- ``thoth_gateway.runtime.launch_env``: environment compilation and GPU contracts
- ``thoth_gateway.runtime.launch_compiler``: argv formatting, preview, and compilation
"""

from __future__ import annotations

from thoth_gateway.runtime.launch_compiler import (
    _active_row,
    _compile_audio,
    _compile_launch,
    _compile_profile_launch,
    _file_identity,
    _install_identity,
    _interpreter,
    _launch_profile_digest,
    _use_model_name,
    annotate_preview,
    compile_model_runtime,
    format_argv,
    stable_launcher_argv,
    stable_launcher_command,
)
from thoth_gateway.runtime.launch_device import (
    LaunchDeviceTarget,
    _ROCM_ENGINE_IDS,
    _extract_argv_flag,
    _icd_vendors,
    _parse_visible_tokens,
    launch_device_selection,
    launch_device_target,
)
from thoth_gateway.runtime.launch_env import (
    _BASELINE_KEYS,
    _COMPOSITIONAL_KEYS,
    _ENV_NAME_RE,
    _OWNED_PORT_FLAGS,
    _SM70_SGLANG_ENGINES,
    _STUDIO_PREFIX,
    _apply_gpu_contract,
    _baseline_env,
    _compile_env,
    _compose_path,
    _cpu_supported,
    _cuda_device_ids_for_engine,
    _gpu_only_invariants,
    _inherit_cuda_baseline,
    _launch_policy,
    _ld_from_lines,
    _lists_every_visible_gpu,
    _reject_missing_devices,
    _reject_owned_flags,
    _split_paths,
    _user_env,
    _validate_cuda_toolkit,
    _validate_env_name,
    _validate_parallelism,
)
from thoth_gateway.runtime.launch_spec_models import (
    ArgvItem,
    CompiledModel,
    EnvSpec,
    LOOPBACK_ADDR_PLACEHOLDER,
    LaunchCompileError,
    LaunchSpec,
    PORT_PLACEHOLDER,
    ProxyModelSpec,
    SCHEMA_VERSION,
    _SECRET_NAME_RE,
    artifact_digest,
    compiler_engine_ids,
    launch_manifests_enabled,
    launch_revision,
    manifest_document,
    redact_env_map,
    redact_env_value,
)

__all__ = [
    "ArgvItem",
    "CompiledModel",
    "EnvSpec",
    "LOOPBACK_ADDR_PLACEHOLDER",
    "LaunchCompileError",
    "LaunchDeviceTarget",
    "LaunchSpec",
    "PORT_PLACEHOLDER",
    "ProxyModelSpec",
    "SCHEMA_VERSION",
    "annotate_preview",
    "artifact_digest",
    "compile_model_runtime",
    "compiler_engine_ids",
    "format_argv",
    "launch_device_selection",
    "launch_device_target",
    "launch_manifests_enabled",
    "launch_revision",
    "manifest_document",
    "redact_env_map",
    "redact_env_value",
    "stable_launcher_argv",
    "stable_launcher_command",
]
