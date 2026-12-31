"""Shared schema validation, hashing, and request-prep defaults for LaunchSpec payloads."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ALLOWED_SPEC_BODY_KEYS: frozenset[str] = frozenset(
    {
        "model_id",
        "studio_model_id",
        "hardware_id",
        "config_sha256",
        "launch_spec",
        "sampling_defaults",
        "thinking_defaults",
        "always_resident",
    }
)

ALLOWED_LAUNCH_SPEC_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "model_id",
        "engine_id",
        "engine_install_id",
        "hardware_id",
        "canonical_role_id",
        "executable",
        "argv",
        "cwd",
        "env",
        "artifacts",
        "file_identities",
        "health_requires_loaded",
        "health_path",
        "ready_timeout",
        "vram_estimate_mib",
        "always_resident",
        "sampling_defaults",
        "thinking_defaults",
    }
)

_NUMERIC_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "min_p",
        "typical_p",
        "repeat_penalty",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "mirostat_tau",
        "mirostat_eta",
        "dry_multiplier",
        "dry_base",
        "xtc_probability",
        "xtc_threshold",
        "tfs_z",
    }
)
_INT_SAMPLING_KEYS: frozenset[str] = frozenset(
    {
        "top_k",
        "seed",
        "max_tokens",
        "max_completion_tokens",
        "n_predict",
        "mirostat",
        "dry_allowed_length",
        "dry_penalty_last_n",
        "repeat_last_n",
    }
)
_BOOL_SAMPLING_KEYS: frozenset[str] = frozenset({"ignore_eos"})
_STOP_SAMPLING_KEYS: frozenset[str] = frozenset({"stop"})

ALLOWED_SAMPLING_DEFAULT_KEYS: frozenset[str] = (
    _NUMERIC_SAMPLING_KEYS | _INT_SAMPLING_KEYS | _BOOL_SAMPLING_KEYS | _STOP_SAMPLING_KEYS
)

ALLOWED_THINKING_DEFAULT_KEYS: frozenset[str] = frozenset(
    {
        "enable_thinking",
        "thinking_budget",
        "budget_tokens",
        "reasoning_effort",
        "thinking",
        "thinking_control",
        "chat_template_kwargs",
    }
)

_VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"off", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


class SpecValidationError(ValueError):
    """Structured fail-closed error returned by validate-spec / ensure-spec."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int = 422,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = int(status_code)
        self.extra = dict(extra or {})

    def to_payload(self) -> dict[str, Any]:
        return {"ok": False, "error": str(self), "code": self.code, **self.extra}


@dataclass(frozen=True)
class ValidatedSpecPayload:
    model_id: str
    hardware_id: str
    launch_spec: dict[str, Any]
    sampling_defaults: dict[str, Any]
    thinking_defaults: dict[str, Any]
    config_sha256: str
    always_resident: bool
    warnings: list[str]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_sampling_defaults(raw: Any) -> dict[str, Any]:
    """Validate and copy a sampling_defaults mapping."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SpecValidationError(
            "sampling_defaults must be an object.",
            code="invalid_sampling_defaults",
            status_code=422,
        )
    unknown = sorted(str(k) for k in raw if str(k) not in ALLOWED_SAMPLING_DEFAULT_KEYS)
    if unknown:
        raise SpecValidationError(
            f"Unknown sampling_defaults key(s): {', '.join(unknown)}",
            code="unknown_field",
            status_code=422,
            extra={"unknown_keys": unknown, "scope": "sampling_defaults"},
        )
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if v is None:
            continue
        if key in _NUMERIC_SAMPLING_KEYS:
            if not _is_number(v):
                raise SpecValidationError(
                    f"sampling_defaults.{key} must be a number.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            fval = float(v)
            if key in ("top_p", "min_p", "typical_p", "xtc_probability", "xtc_threshold", "tfs_z") and not (
                0.0 <= fval <= 1.0
            ):
                raise SpecValidationError(
                    f"sampling_defaults.{key} must be in [0, 1].",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            if key == "temperature" and fval < 0.0:
                raise SpecValidationError(
                    "sampling_defaults.temperature must be >= 0.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            out[key] = v
        elif key in _INT_SAMPLING_KEYS:
            if not _is_int(v):
                raise SpecValidationError(
                    f"sampling_defaults.{key} must be an integer.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            if key in ("max_tokens", "max_completion_tokens", "n_predict") and v <= 0:
                raise SpecValidationError(
                    f"sampling_defaults.{key} must be > 0.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            if key == "top_k" and v < 0:
                raise SpecValidationError(
                    "sampling_defaults.top_k must be >= 0.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            out[key] = v
        elif key in _BOOL_SAMPLING_KEYS:
            if not isinstance(v, bool):
                raise SpecValidationError(
                    f"sampling_defaults.{key} must be a boolean.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
            out[key] = v
        elif key in _STOP_SAMPLING_KEYS:
            if isinstance(v, str):
                out[key] = v
            elif isinstance(v, list) and all(isinstance(item, str) for item in v):
                out[key] = list(v)
            else:
                raise SpecValidationError(
                    "sampling_defaults.stop must be a string or list of strings.",
                    code="invalid_sampling_defaults",
                    status_code=422,
                )
    return out


def validate_thinking_defaults(raw: Any) -> dict[str, Any]:
    """Validate and copy a thinking_defaults mapping."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise SpecValidationError(
            "thinking_defaults must be an object.",
            code="invalid_thinking_defaults",
            status_code=422,
        )
    unknown = sorted(str(k) for k in raw if str(k) not in ALLOWED_THINKING_DEFAULT_KEYS)
    if unknown:
        raise SpecValidationError(
            f"Unknown thinking_defaults key(s): {', '.join(unknown)}",
            code="unknown_field",
            status_code=422,
            extra={"unknown_keys": unknown, "scope": "thinking_defaults"},
        )
    out: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if v is None:
            continue
        if key == "enable_thinking":
            if not isinstance(v, bool):
                raise SpecValidationError(
                    "thinking_defaults.enable_thinking must be a boolean.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = v
        elif key in ("thinking_budget", "budget_tokens"):
            if not _is_int(v) or v < -1:
                raise SpecValidationError(
                    f"thinking_defaults.{key} must be an integer >= -1.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = v
        elif key == "reasoning_effort":
            if not isinstance(v, str) or v.strip().lower() not in _VALID_REASONING_EFFORTS:
                raise SpecValidationError(
                    f"thinking_defaults.reasoning_effort must be one of {sorted(_VALID_REASONING_EFFORTS)}.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = v.strip().lower()
        elif key == "thinking_control":
            if not isinstance(v, str) or not v.strip():
                raise SpecValidationError(
                    "thinking_defaults.thinking_control must be a non-empty string.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = v.strip()
        elif key == "thinking":
            if not isinstance(v, (bool, Mapping)):
                raise SpecValidationError(
                    "thinking_defaults.thinking must be a boolean or object.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = copy.deepcopy(dict(v)) if isinstance(v, Mapping) else v
        elif key == "chat_template_kwargs":
            if not isinstance(v, Mapping):
                raise SpecValidationError(
                    "thinking_defaults.chat_template_kwargs must be an object.",
                    code="invalid_thinking_defaults",
                    status_code=422,
                )
            out[key] = copy.deepcopy(dict(v))
    return out


def compute_spec_config_sha256(
    *,
    model_id: str,
    hardware_id: str,
    launch_spec: Mapping[str, Any],
    sampling_defaults: Mapping[str, Any] | None = None,
    thinking_defaults: Mapping[str, Any] | None = None,
) -> str:
    """Compute canonical SHA-256 over a spec payload including sampling & thinking defaults."""
    norm_spec = {
        str(k): v
        for k, v in launch_spec.items()
        if str(k) not in ("sampling_defaults", "thinking_defaults")
    }
    canonical_doc = {
        "model_id": str(model_id).strip(),
        "hardware_id": str(hardware_id).strip(),
        "launch_spec": norm_spec,
        "sampling_defaults": dict(sampling_defaults or {}),
        "thinking_defaults": dict(thinking_defaults or {}),
    }
    blob = json.dumps(canonical_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def _merge_defaults_field(
    body: Mapping[str, Any],
    launch_spec: Mapping[str, Any],
    field_name: str,
    validator: Any,
) -> dict[str, Any]:
    has_body = field_name in body and body.get(field_name) is not None
    has_spec = field_name in launch_spec and launch_spec.get(field_name) is not None
    if has_body and has_spec:
        body_norm = validator(body.get(field_name))
        spec_norm = validator(launch_spec.get(field_name))
        if body_norm != spec_norm:
            raise SpecValidationError(
                f"Conflicting {field_name} between request body and launch_spec.",
                code="conflicting_defaults",
                status_code=422,
                extra={"field": field_name},
            )
        return body_norm
    if has_body:
        return validator(body.get(field_name))
    if has_spec:
        return validator(launch_spec.get(field_name))
    return {}


def validate_spec_payload(
    body: Any,
    *,
    require_config_sha256: bool = False,
) -> ValidatedSpecPayload:
    """Single fail-closed schema validator for /api/admin/validate-spec and /api/admin/ensure-spec."""
    if not isinstance(body, Mapping):
        raise SpecValidationError(
            "JSON body must be an object",
            code="invalid_json",
            status_code=400,
        )
    unknown_top = sorted(str(k) for k in body if str(k) not in ALLOWED_SPEC_BODY_KEYS)
    if unknown_top:
        raise SpecValidationError(
            f"Unknown field(s): {', '.join(unknown_top)}",
            code="unknown_field",
            status_code=422,
            extra={"unknown_keys": unknown_top, "scope": "body"},
        )
    launch_spec = body.get("launch_spec")
    if not isinstance(launch_spec, Mapping) or not launch_spec:
        raise SpecValidationError(
            "launch_spec object is required.",
            code="missing_launch_spec",
            status_code=400,
        )
    unknown_ls = sorted(str(k) for k in launch_spec if str(k) not in ALLOWED_LAUNCH_SPEC_KEYS)
    if unknown_ls:
        raise SpecValidationError(
            f"Unknown launch_spec field(s): {', '.join(unknown_ls)}",
            code="unknown_field",
            status_code=422,
            extra={"unknown_keys": unknown_ls, "scope": "launch_spec"},
        )
    model_id = str(
        body.get("studio_model_id")
        or body.get("model_id")
        or launch_spec.get("model_id")
        or ""
    ).strip()
    if not model_id:
        raise SpecValidationError(
            "model_id is required.",
            code="missing_model_id",
            status_code=400,
        )
    if not str(launch_spec.get("executable") or "").strip() or not isinstance(
        launch_spec.get("argv"), list
    ):
        raise SpecValidationError(
            "launch_spec must include executable and argv list.",
            code="invalid_launch_spec",
            status_code=400,
        )
    if "ready_timeout" in launch_spec and launch_spec["ready_timeout"] is not None:
        rt = launch_spec["ready_timeout"]
        if not _is_number(rt) or float(rt) <= 0 or float(rt) != float(rt) or float(rt) == float("inf"):
            raise SpecValidationError(
                "launch_spec.ready_timeout must be a positive finite number.",
                code="invalid_launch_spec",
                status_code=422,
            )
    if "vram_estimate_mib" in launch_spec and launch_spec["vram_estimate_mib"] is not None:
        vm = launch_spec["vram_estimate_mib"]
        if not _is_int(vm) or vm < 0:
            raise SpecValidationError(
                "launch_spec.vram_estimate_mib must be a non-negative integer.",
                code="invalid_launch_spec",
                status_code=422,
            )
    hw_id = str(body.get("hardware_id") or launch_spec.get("hardware_id") or "").strip()
    if not hw_id or hw_id.lower() == "auto":
        raise SpecValidationError(
            "Explicit hardware_id is required in launch_spec or request body.",
            code="missing_hardware_id",
            status_code=422,
        )

    sampling_defaults = _merge_defaults_field(
        body, launch_spec, "sampling_defaults", validate_sampling_defaults
    )
    thinking_defaults = _merge_defaults_field(
        body, launch_spec, "thinking_defaults", validate_thinking_defaults
    )
    normalized_spec = copy.deepcopy(dict(launch_spec))
    normalized_spec.setdefault("model_id", model_id)
    normalized_spec.setdefault("hardware_id", hw_id)
    if sampling_defaults:
        normalized_spec["sampling_defaults"] = dict(sampling_defaults)
    else:
        normalized_spec.pop("sampling_defaults", None)
    if thinking_defaults:
        normalized_spec["thinking_defaults"] = dict(thinking_defaults)
    else:
        normalized_spec.pop("thinking_defaults", None)

    computed_sha256 = compute_spec_config_sha256(
        model_id=model_id,
        hardware_id=hw_id,
        launch_spec=normalized_spec,
        sampling_defaults=sampling_defaults,
        thinking_defaults=thinking_defaults,
    )
    provided_sha256 = str(body.get("config_sha256") or "").strip()
    if require_config_sha256 and not provided_sha256:
        raise SpecValidationError(
            "config_sha256 is required.",
            code="missing_config_sha256",
            status_code=422,
            extra={"expected_config_sha256": computed_sha256},
        )
    if provided_sha256 and provided_sha256 != computed_sha256:
        raise SpecValidationError(
            f"config_sha256 mismatch: expected {computed_sha256}, got {provided_sha256}.",
            code="config_sha256_mismatch",
            status_code=422,
            extra={
                "expected_config_sha256": computed_sha256,
                "received_config_sha256": provided_sha256,
            },
        )

    warnings: list[str] = []
    if not sampling_defaults:
        warnings.append("No sampling_defaults provided; engine/request defaults will apply.")
    if not thinking_defaults:
        warnings.append("No thinking_defaults provided; model default thinking behavior will apply.")

    return ValidatedSpecPayload(
        model_id=model_id,
        hardware_id=hw_id,
        launch_spec=normalized_spec,
        sampling_defaults=sampling_defaults,
        thinking_defaults=thinking_defaults,
        config_sha256=provided_sha256 or computed_sha256,
        always_resident=bool(body.get("always_resident") or launch_spec.get("always_resident")),
        warnings=warnings,
    )


def apply_model_defaults(
    payload: dict[str, Any],
    *,
    sampling_defaults: Mapping[str, Any] | None = None,
    thinking_defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply model sampling_defaults and thinking_defaults only where request omits them."""
    if not sampling_defaults and not thinking_defaults:
        return payload
    out = copy.deepcopy(payload)
    if sampling_defaults:
        for key, value in sampling_defaults.items():
            if key not in out and value is not None:
                out[key] = copy.deepcopy(value)
    if thinking_defaults:
        for key, value in thinking_defaults.items():
            if value is None:
                continue
            if key == "thinking_control":
                continue
            if key == "enable_thinking":
                ctk = out.get("chat_template_kwargs")
                if not isinstance(ctk, dict):
                    ctk = {}
                    out["chat_template_kwargs"] = ctk
                ctk.setdefault("enable_thinking", bool(value))
            elif key == "chat_template_kwargs" and isinstance(value, Mapping):
                ctk = out.get("chat_template_kwargs")
                if not isinstance(ctk, dict):
                    ctk = {}
                    out["chat_template_kwargs"] = ctk
                for ck, cv in value.items():
                    ctk.setdefault(str(ck), copy.deepcopy(cv))
            elif key == "thinking_budget":
                if "thinking_budget" not in out:
                    out["thinking_budget"] = value
            elif key == "budget_tokens":
                thinking_obj = out.get("thinking")
                if not isinstance(thinking_obj, dict):
                    if "thinking" not in out:
                        out["thinking"] = {"type": "enabled", "budget_tokens": value}
                else:
                    thinking_obj.setdefault("budget_tokens", value)
            elif key not in out:
                out[key] = copy.deepcopy(value)
    return out
