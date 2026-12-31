"""Granular runtime and per-request layer controls for 0-thoth."""

from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from pydantic import BaseModel

LAYER_NAMES: tuple[str, ...] = (
    "hooks_enabled",
    "static_instructions",
    "pre_turn_hooks",
    "on_tool_calls",
    "post_turn_hooks",
    "request_filters",
)

HOOK_STAGE_NAMES: tuple[str, ...] = (
    "static_instructions",
    "pre_turn_hooks",
    "on_tool_calls",
    "post_turn_hooks",
)

_LAYER_ALIASES: dict[str, str] = {
    "hooks": "hooks_enabled",
    "filters": "request_filters",
    "static": "static_instructions",
    "pre_turn": "pre_turn_hooks",
    "tool_calls": "on_tool_calls",
    "post_turn": "post_turn_hooks",
}

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

LAST_LAYER_PROVENANCE: ContextVar[dict[str, str] | None] = ContextVar(
    "thoth_last_layer_provenance",
    default=None,
)


class LayerSettings(BaseModel):
    """Boolean toggles for all in-between gateway layers."""

    hooks_enabled: bool = True
    static_instructions: bool = True
    pre_turn_hooks: bool = True
    on_tool_calls: bool = True
    post_turn_hooks: bool = True
    request_filters: bool = True


NAMED_PRESETS: dict[str, LayerSettings] = {
    "benchmark_raw": LayerSettings(
        hooks_enabled=False,
        static_instructions=False,
        pre_turn_hooks=False,
        on_tool_calls=False,
        post_turn_hooks=False,
        request_filters=False,
    ),
    "benchmark_filtered": LayerSettings(
        hooks_enabled=False,
        static_instructions=False,
        pre_turn_hooks=False,
        on_tool_calls=False,
        post_turn_hooks=False,
        request_filters=True,
    ),
    "benchmark_hooked": LayerSettings(
        hooks_enabled=True,
        static_instructions=True,
        pre_turn_hooks=True,
        on_tool_calls=True,
        post_turn_hooks=True,
        request_filters=True,
    ),
}


def _normalize_headers(
    headers: Mapping[str, str] | Sequence[tuple[bytes, bytes]] | None,
) -> dict[str, str]:
    if not headers:
        return {}
    normalized: dict[str, str] = {}
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            normalized[str(key).strip().lower()] = str(value).strip()
        return normalized
    for raw_key, raw_value in headers:
        key = raw_key.decode("latin-1").strip().lower()
        value = raw_value.decode("latin-1").strip()
        normalized[key] = value
    return normalized


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in _TRUTHY_VALUES


def _resolve_layer_token(token: str) -> str:
    clean = token.strip().lower()
    if clean in LAYER_NAMES:
        return clean
    if clean in _LAYER_ALIASES:
        return _LAYER_ALIASES[clean]
    raise ValueError(f"Unknown layer name: {token!r}")


_HOOK_SHA_CACHE: dict[tuple[str, int, int], str] = {}


def _resolve_hook_file_sha256(command: str | list[str] | None) -> str | None:
    if not command:
        return None
    parts = shlex.split(command) if isinstance(command, str) else [str(p) for p in command]
    for tok in parts:
        p = Path(tok)
        try:
            st = p.stat()
            if not p.is_file():
                continue
            cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
            cached = _HOOK_SHA_CACHE.get(cache_key)
            if cached is not None:
                return cached
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if len(_HOOK_SHA_CACHE) > 256:
                _HOOK_SHA_CACHE.clear()
            _HOOK_SHA_CACHE[cache_key] = digest
            return digest
        except OSError:
            continue
    return None


def _canonical_hook_entry(hook: Any) -> dict[str, Any]:
    headers = getattr(hook, "headers", None) or {}
    entry: dict[str, Any] = {
        "type": str(getattr(hook, "type", "")),
        "url": getattr(hook, "url", None),
        "command": getattr(hook, "command", None),
        "timeout_ms": int(getattr(hook, "timeout_ms", 0) or 0),
        "fail_closed": bool(getattr(hook, "fail_closed", False)),
        "header_keys": sorted(str(k).lower() for k in headers),
    }
    if entry["type"] == "subprocess":
        file_sha = _resolve_hook_file_sha256(entry["command"])
        if file_sha:
            entry["script_sha256"] = file_sha
    return entry


def compute_harness_fingerprint(
    settings: LayerSettings,
    *,
    git_sha: str = "unknown",
    hook_pipeline: Any | None = None,
) -> tuple[str, str]:
    """Return deterministic (harness_version, harness_config_sha256) for active layers & hooks."""
    payload: dict[str, Any] = {
        "settings": settings.model_dump(),
        "active_layers": LayerController.active_layer_names(settings),
    }
    if hook_pipeline is not None:
        cfg = getattr(hook_pipeline, "config", None)
        static_prefix = str(getattr(hook_pipeline, "_static_prefix", "") or "")
        if static_prefix:
            payload["static_prefix_sha256"] = hashlib.sha256(static_prefix.encode("utf-8")).hexdigest()
        if cfg is not None:
            payload["hooks_config_enabled"] = bool(getattr(cfg, "enabled", False))
            payload["pre_turn_hooks"] = [_canonical_hook_entry(h) for h in (getattr(cfg, "pre_turn_hooks", None) or [])]
            payload["on_tool_calls"] = [_canonical_hook_entry(h) for h in (getattr(cfg, "on_tool_calls", None) or [])]
            payload["post_turn_hooks"] = [_canonical_hook_entry(h) for h in (getattr(cfg, "post_turn_hooks", None) or [])]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    full_sha = hashlib.sha256(canonical).hexdigest()
    short_git = str(git_sha or "unknown").strip()[:8] or "unknown"
    return f"thoth-{short_git}-{full_sha[:8]}", full_sha


class LayerController:
    """Manages global runtime layer toggles and per-request header overrides."""

    def __init__(
        self,
        default_settings: LayerSettings | None = None,
        *,
        git_sha: str = "unknown",
        hook_pipeline: Any | None = None,
    ) -> None:
        self._default_settings = (default_settings or LayerSettings()).model_copy()
        self._settings = self._default_settings.model_copy()
        self._preset = "default"
        self._git_sha = str(git_sha or "unknown").strip() or "unknown"
        self._hook_pipeline = hook_pipeline

    def set_harness_context(
        self,
        *,
        git_sha: str | None = None,
        hook_pipeline: Any | None = None,
    ) -> None:
        if git_sha is not None:
            self._git_sha = str(git_sha).strip() or "unknown"
        if hook_pipeline is not None:
            self._hook_pipeline = hook_pipeline

    def harness_identity(self, settings: LayerSettings | None = None) -> tuple[str, str]:
        target = settings if settings is not None else self._settings
        return compute_harness_fingerprint(
            target,
            git_sha=self._git_sha,
            hook_pipeline=self._hook_pipeline,
        )

    @property
    def settings(self) -> LayerSettings:
        return self._settings.model_copy()

    @property
    def preset(self) -> str:
        return self._preset

    @property
    def available_presets(self) -> list[str]:
        return ["default", *NAMED_PRESETS.keys()]

    def preset_settings(self, preset_name: str) -> LayerSettings:
        name = preset_name.strip().lower()
        if name == "default":
            return self._default_settings.model_copy()
        if name in NAMED_PRESETS:
            return NAMED_PRESETS[name].model_copy()
        raise ValueError(
            f"Unknown layer preset {preset_name!r}; expected one of {', '.join(self.available_presets)}"
        )

    @staticmethod
    def active_layer_names(
        settings: LayerSettings,
        *,
        has_request_filters: bool = True,
    ) -> list[str]:
        active: list[str] = []
        if settings.hooks_enabled:
            for stage in HOOK_STAGE_NAMES:
                if getattr(settings, stage):
                    active.append(stage)
        if settings.request_filters and has_request_filters:
            active.append("request_filters")
        return active

    @classmethod
    def provenance_headers(
        cls,
        settings: LayerSettings,
        preset: str,
        *,
        harness_version: str | None = None,
        harness_sha256: str | None = None,
        has_request_filters: bool = True,
    ) -> dict[str, str]:
        active = cls.active_layer_names(settings, has_request_filters=has_request_filters)
        if not harness_version or not harness_sha256:
            harness_version, harness_sha256 = compute_harness_fingerprint(settings)
        return {
            "X-Thoth-Layers-Active": ",".join(active) if active else "none",
            "X-Thoth-Layer-Preset": preset,
            "X-Thoth-Harness-Version": harness_version,
            "X-Thoth-Harness-Sha256": harness_sha256,
        }

    def get_state(self) -> dict[str, Any]:
        current = self._settings.model_copy()
        harness_version, harness_sha256 = self.harness_identity(current)
        return {
            "preset": self._preset,
            "settings": current.model_dump(),
            "active_layers": self.active_layer_names(current),
            "available_presets": self.available_presets,
            "harness_version": harness_version,
            "harness_config_sha256": harness_sha256,
        }

    def update(
        self,
        *,
        preset: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        next_settings = self._settings.model_copy()
        next_preset = self._preset

        if preset is not None:
            normalized_preset = preset.strip().lower()
            next_settings = self.preset_settings(normalized_preset)
            next_preset = normalized_preset

        if overrides:
            valid_overrides: dict[str, bool] = {}
            for key, value in overrides.items():
                if value is None:
                    continue
                if key not in LAYER_NAMES:
                    raise ValueError(f"Unknown layer setting: {key!r}")
                if not isinstance(value, bool):
                    raise ValueError(f"Layer setting {key!r} must be a boolean")
                valid_overrides[key] = value
            if valid_overrides:
                next_settings = next_settings.model_copy(update=valid_overrides)
                if preset is None:
                    next_preset = "custom"
                else:
                    next_preset = f"{next_preset}+custom"

        self._settings = next_settings
        self._preset = next_preset
        return self.get_state()

    def resolve_for_headers(
        self,
        headers: Mapping[str, str] | Sequence[tuple[bytes, bytes]] | None,
    ) -> tuple[LayerSettings, str]:
        normalized = _normalize_headers(headers)
        effective = self._settings.model_copy()
        preset_label = self._preset
        customized = False

        preset_header = normalized.get("x-thoth-layer-preset")
        if preset_header:
            preset_label = preset_header.strip().lower()
            effective = self.preset_settings(preset_label)

        if _is_truthy(normalized.get("x-thoth-bypass-hooks")):
            effective = effective.model_copy(
                update={
                    "hooks_enabled": False,
                    "static_instructions": False,
                    "pre_turn_hooks": False,
                    "on_tool_calls": False,
                    "post_turn_hooks": False,
                }
            )
            customized = True

        if _is_truthy(normalized.get("x-thoth-bypass-filters")):
            effective = effective.model_copy(update={"request_filters": False})
            customized = True

        disable_header = normalized.get("x-thoth-disable-layers", "")
        if disable_header:
            updates: dict[str, bool] = {}
            for raw_token in disable_header.split(","):
                token = raw_token.strip()
                if not token:
                    continue
                if token.lower() == "all":
                    for name in LAYER_NAMES:
                        updates[name] = False
                    continue
                resolved = _resolve_layer_token(token)
                updates[resolved] = False
                if resolved == "hooks_enabled":
                    for stage in HOOK_STAGE_NAMES:
                        updates[stage] = False
            if updates:
                effective = effective.model_copy(update=updates)
                customized = True

        enable_header = normalized.get("x-thoth-enable-layers", "")
        if enable_header:
            updates = {}
            for raw_token in enable_header.split(","):
                token = raw_token.strip()
                if not token:
                    continue
                if token.lower() == "all":
                    for name in LAYER_NAMES:
                        updates[name] = True
                    continue
                resolved = _resolve_layer_token(token)
                updates[resolved] = True
                if resolved in HOOK_STAGE_NAMES and "hooks_enabled" not in updates:
                    updates["hooks_enabled"] = True
                elif resolved == "hooks_enabled":
                    for stage in HOOK_STAGE_NAMES:
                        updates.setdefault(stage, True)
            if updates:
                effective = effective.model_copy(update=updates)
                customized = True

        if customized and not preset_label.endswith("+custom"):
            preset_label = "custom" if preset_label == "default" else f"{preset_label}+custom"

        return effective, preset_label
