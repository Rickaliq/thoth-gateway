"""Granular runtime and per-request layer controls for 0-thoth."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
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


class LayerController:
    """Manages global runtime layer toggles and per-request header overrides."""

    def __init__(self, default_settings: LayerSettings | None = None) -> None:
        self._default_settings = (default_settings or LayerSettings()).model_copy()
        self._settings = self._default_settings.model_copy()
        self._preset = "default"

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
    def active_layer_names(settings: LayerSettings) -> list[str]:
        active: list[str] = []
        if settings.hooks_enabled:
            for stage in HOOK_STAGE_NAMES:
                if getattr(settings, stage):
                    active.append(stage)
        if settings.request_filters:
            active.append("request_filters")
        return active

    @classmethod
    def provenance_headers(cls, settings: LayerSettings, preset: str) -> dict[str, str]:
        active = cls.active_layer_names(settings)
        return {
            "X-Thoth-Layers-Active": ",".join(active) if active else "none",
            "X-Thoth-Layer-Preset": preset,
        }

    def get_state(self) -> dict[str, Any]:
        current = self._settings.model_copy()
        return {
            "preset": self._preset,
            "settings": current.model_dump(),
            "active_layers": self.active_layer_names(current),
            "available_presets": self.available_presets,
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
