"""Standalone YAML manifest loader for thoth-gateway (thoth.yaml)."""

from __future__ import annotations

import os
import shlex
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from thoth_gateway.dataplane.registry import LaunchFactory, LaunchSpec
from thoth_gateway.dataplane.runtime_defaults import RUNTIME_DEFAULTS
from thoth_gateway.dataplane.spec_validation import (
    validate_sampling_defaults,
    validate_thinking_defaults,
)

_ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        *RUNTIME_DEFAULTS.keys(),
        "version",
        "hooks",
        "vram_admission",
        "vram_safety_margin_mib",
        "workstation_envelope",
        "accounting_db",
        "vram_estimates",
        "models",
    }
)


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass(frozen=True)
class ModelEntry:
    """Single model entry parsed from thoth.yaml."""

    id: str
    cmd: list[str]
    port: int | None = None
    host: str = "127.0.0.1"
    env: dict[str, str] = field(default_factory=dict)
    env_unset: list[str] = field(default_factory=list)
    cwd: str | None = None
    aliases: list[str] = field(default_factory=list)
    health_path: str = "/health"
    ready_timeout: float = 300.0
    shutdown_timeout: float = 15.0
    placement_id: str = ""
    always_resident: bool = False
    engine_id: str = "custom"
    hardware_id: str = ""
    canonical_role_id: str = ""
    config_sha256: str = ""
    vram_estimate_mib: int | None = None
    sampling_defaults: dict[str, Any] = field(default_factory=dict)
    thinking_defaults: dict[str, Any] = field(default_factory=dict)
    alias_thinking_defaults: dict[str, dict[str, Any]] = field(default_factory=dict)


def _parse_cmd(raw_cmd: Any) -> list[str]:
    if isinstance(raw_cmd, list):
        return [str(x) for x in raw_cmd]
    if isinstance(raw_cmd, str):
        return shlex.split(raw_cmd)
    raise ValueError(f"Invalid cmd type: {type(raw_cmd).__name__}")


def load_gateway_config(path: str | Path) -> tuple[dict[str, Any], list[ModelEntry]]:
    """Load top-level settings and model entries from a thoth.yaml manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest must be a YAML mapping: {manifest_path}")
    unknown_keys = sorted(str(k) for k in raw if str(k) not in _ALLOWED_TOP_LEVEL_KEYS)
    if unknown_keys:
        raise ValueError(
            f"Unknown top-level key(s) in {manifest_path}: {', '.join(unknown_keys)}"
        )
    settings: dict[str, Any] = {}
    if raw.get("idle_ttl_seconds") is not None:
        ttl_val = float(raw["idle_ttl_seconds"])
        if ttl_val <= 0:
            raise ValueError(f"idle_ttl_seconds must be > 0, got {raw['idle_ttl_seconds']!r}")
        settings["idle_ttl_seconds"] = ttl_val
    for key in RUNTIME_DEFAULTS:
        if key == "idle_ttl_seconds" or raw.get(key) is None:
            continue
        val = raw[key]
        if key in ("loop_flag_enabled", "capture_request_payloads"):
            if not isinstance(val, bool):
                raise ValueError(f"{key} must be a boolean, got {val!r}")
            settings[key] = val
        elif key in (
            "max_body_bytes",
            "max_loaded_models",
            "global_concurrency",
            "per_model_concurrency",
            "max_queue_size",
            "max_connections",
            "max_keepalive_connections",
            "history_retention_days",
            "history_max_rows",
            "default_output_tokens",
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{key} must be a positive integer, got {val!r}")
            settings[key] = val
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0:
                raise ValueError(f"{key} must be a positive number, got {val!r}")
            settings[key] = float(val)
    if isinstance(raw.get("hooks"), dict):
        settings["hooks"] = raw["hooks"]
    if raw.get("vram_admission") is not None:
        settings["vram_admission"] = str(raw["vram_admission"])
    if raw.get("vram_safety_margin_mib") is not None:
        settings["vram_safety_margin_mib"] = raw["vram_safety_margin_mib"]
    if raw.get("workstation_envelope") is not None:
        settings["workstation_envelope"] = str(raw["workstation_envelope"])
    if raw.get("accounting_db") is not None:
        settings["accounting_db"] = str(raw["accounting_db"])
    if isinstance(raw.get("vram_estimates"), dict):
        settings["vram_estimates"] = dict(raw["vram_estimates"])
    models_raw = raw.get("models")
    if not models_raw:
        return settings, []

    entries: list[ModelEntry] = []
    if isinstance(models_raw, dict):
        items = [{"id": k, **(v or {})} for k, v in models_raw.items()]
    elif isinstance(models_raw, list):
        items = models_raw
    else:
        raise ValueError("'models' in thoth.yaml must be a list or mapping")

    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            raise ValueError(f"Each model entry must have an 'id': {item!r}")
        if not item.get("cmd"):
            raise ValueError(f"Model '{item['id']}' is missing 'cmd'")
        raw_env = item.get("env") or {}
        env_unset: list[str] = []
        if isinstance(raw_env, dict) and ("set" in raw_env or "unset" in raw_env) and isinstance(raw_env.get("set") or {}, dict):
            raw_unset = raw_env.get("unset")
            if raw_unset is not None and not isinstance(raw_unset, (list, tuple)):
                raise ValueError(f"Model '{item['id']}' env.unset must be a list")
            env = {str(k): str(v) for k, v in (raw_env.get("set") or {}).items()}
            env_unset = [str(k) for k in (raw_unset or []) if str(k).strip()]
        elif isinstance(raw_env, dict):
            env = {str(k): str(v) for k, v in raw_env.items()}
        else:
            env = {}
        aliases = [str(a) for a in (item.get("aliases") or [])]
        raw_alias_td = item.get("alias_thinking_defaults")
        alias_thinking_defaults: dict[str, dict[str, Any]] = {}
        if raw_alias_td is not None:
            if not isinstance(raw_alias_td, dict):
                raise ValueError(
                    f"Model '{item['id']}' alias_thinking_defaults must be a mapping"
                )
            for raw_alias_key, raw_alias_val in raw_alias_td.items():
                alias_key = str(raw_alias_key).strip()
                if not alias_key:
                    continue
                validated_alias_td = validate_thinking_defaults(raw_alias_val)
                if validated_alias_td:
                    alias_thinking_defaults[alias_key] = validated_alias_td
        port_val = item.get("port")
        vram_est = item.get("vram_estimate_mib")
        entries.append(
            ModelEntry(
                id=str(item["id"]),
                cmd=_parse_cmd(item["cmd"]),
                port=int(port_val) if port_val is not None else None,
                host=str(item.get("host", "127.0.0.1")),
                env=env,
                env_unset=env_unset,
                cwd=str(item["cwd"]) if item.get("cwd") else None,
                aliases=aliases,
                health_path=str(item.get("health_path", "/health")),
                ready_timeout=float(item.get("ready_timeout", 300.0)),
                shutdown_timeout=float(item.get("shutdown_timeout", 15.0)),
                placement_id=str(item.get("placement_id") or item.get("hardware_id") or ""),
                always_resident=bool(item.get("always_resident", False)),
                engine_id=str(item.get("engine_id") or "custom"),
                hardware_id=str(item.get("hardware_id") or ""),
                canonical_role_id=str(item.get("canonical_role_id") or ""),
                config_sha256=str(item.get("config_sha256") or ""),
                vram_estimate_mib=int(vram_est) if vram_est is not None else None,
                sampling_defaults=validate_sampling_defaults(item.get("sampling_defaults")),
                thinking_defaults=validate_thinking_defaults(item.get("thinking_defaults")),
                alias_thinking_defaults=alias_thinking_defaults,
            )
        )
    return settings, entries


def load_manifest(path: str | Path) -> list[ModelEntry]:
    """Load and validate a thoth.yaml manifest file."""
    _, entries = load_gateway_config(path)
    return entries


def build_launch_factory(entries: list[ModelEntry]) -> LaunchFactory:
    """Build a ProcessRegistry LaunchFactory from manifest ModelEntry items."""
    by_id: dict[str, ModelEntry] = {e.id: e for e in entries}

    async def _launch(model_id: str) -> tuple[LaunchSpec, str, str | None]:
        from thoth_gateway.runtime.launch_spec import (
            PORT_PLACEHOLDER,
            EnvSpec,
        )

        entry = by_id.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        port = entry.port if entry.port is not None else _pick_free_port(entry.host)
        host = entry.host

        argv: list[Any] = []
        for raw_arg in entry.cmd:
            if raw_arg == "${PORT}":
                argv.append(PORT_PLACEHOLDER)
            elif raw_arg == "${HOST}":
                argv.append(host)
            else:
                argv.append(
                    os.path.expandvars(
                        raw_arg.replace("${PORT}", str(port))
                        .replace("${HOST}", host)
                        .replace("${MODEL_ID}", entry.id)
                    )
                )

        env = {
            k: os.path.expandvars(
                v.replace("${PORT}", str(port)).replace("${HOST}", host)
            )
            for k, v in entry.env.items()
        }

        spec = LaunchSpec(
            model_id=entry.id,
            engine_id=entry.engine_id or "custom",
            engine_install_id="manifest",
            executable=str(argv[0]),
            argv=argv[1:],
            cwd=entry.cwd,
            env=EnvSpec(set=env, unset=list(entry.env_unset)),
            health_path=entry.health_path or None,
        )
        # Preserve entry metadata without mutating LaunchSpec.document() hashes.
        spec.hardware_id = entry.hardware_id  # type: ignore[attr-defined]
        spec.canonical_role_id = entry.canonical_role_id  # type: ignore[attr-defined]
        spec.config_sha256 = entry.config_sha256  # type: ignore[attr-defined]
        spec.sampling_defaults = dict(entry.sampling_defaults)  # type: ignore[attr-defined]
        spec.thinking_defaults = dict(entry.thinking_defaults)  # type: ignore[attr-defined]
        revision = entry.config_sha256 or "manifest"
        return spec, revision, None

    return _launch


def build_model_resolver(entries: list[ModelEntry]) -> Callable[[str], Any | None]:
    """Build a synchronous ModelResolver mapping model ids and aliases to ResolvedModel."""
    from thoth_gateway.dataplane.dataplane import ResolvedModel
    from thoth_gateway.runtime.dynamic_resolver import (
        LAST_RESOLUTION_ERROR,
        LAST_RESOLVED_PROVENANCE,
        parse_role_selector,
    )

    lookup: dict[str, ModelEntry] = {}
    for entry in entries:
        lookup[entry.id] = entry
        for alias in entry.aliases:
            lookup[alias] = entry

    def _resolve(requested: str) -> ResolvedModel | None:
        entry = lookup.get(requested)
        matched_alias = requested if entry is not None else ""
        parsed = parse_role_selector(requested)
        if entry is None and parsed is not None:
            role_id, hw_id = parsed
            candidate_alias = (
                f"role:{role_id}" if hw_id == "auto" else f"role:{role_id}@{hw_id}"
            )
            entry = lookup.get(candidate_alias)
            if entry is not None:
                matched_alias = candidate_alias
        if entry is None:
            if parsed is not None:
                role_id, hw_id = parsed
                LAST_RESOLUTION_ERROR.set({
                    "status_code": 409,
                    "code": "no_qualified_model_for_role",
                    "error": f"No qualified model promoted for role {role_id!r} (hardware={hw_id!r}).",
                    "role_id": role_id,
                    "hardware_id": hw_id,
                })
            return None
        LAST_RESOLUTION_ERROR.set(None)
        prov_role = entry.canonical_role_id or (parsed[0] if parsed is not None else "")
        prov_hw = entry.hardware_id or (parsed[1] if parsed is not None else "")
        LAST_RESOLVED_PROVENANCE.set({
            "resolved_model": entry.id,
            "role_id": prov_role,
            "hardware_id": prov_hw,
            "config_sha256": entry.config_sha256,
            "resolution_source": "manifest",
        })
        effective_thinking = (
            entry.alias_thinking_defaults.get(matched_alias)
            or entry.alias_thinking_defaults.get(requested)
            or entry.thinking_defaults
        )
        return ResolvedModel(
            model_id=entry.id,
            use_model_name=entry.id,
            engine_id=entry.engine_id or "custom",
            request_name=requested,
            routing_revision=entry.config_sha256 or None,
            sampling_defaults=dict(entry.sampling_defaults) or None,
            thinking_defaults=dict(effective_thinking) or None,
        )

    return _resolve


def build_catalog_provider(entries: list[ModelEntry]) -> Callable[[], list[dict[str, Any]]]:
    """Build a synchronous CatalogProvider for /v1/models."""
    from thoth_gateway.dataplane.compat_routes import extract_declared_fit
    from thoth_gateway.dataplane.stream_guards import compute_context_slot_metrics

    models: list[dict[str, Any]] = []
    for e in entries:
        row: dict[str, Any] = {
            "id": e.id,
            "object": "model",
            "owned_by": "thoth-gateway",
            "engine": e.engine_id or "custom",
            "engine_id": e.engine_id or "custom",
            "hardware_id": e.hardware_id,
            "canonical_role_id": e.canonical_role_id,
            "config_sha256": e.config_sha256,
            "always_resident": e.always_resident,
            "aliases": list(e.aliases),
            "routing_aliases": list(e.aliases),
            **({"sampling_defaults": dict(e.sampling_defaults)} if e.sampling_defaults else {}),
            **({"thinking_defaults": dict(e.thinking_defaults)} if e.thinking_defaults else {}),
            **(
                {"alias_thinking_defaults": {k: dict(v) for k, v in e.alias_thinking_defaults.items()}}
                if e.alias_thinking_defaults
                else {}
            ),
        }
        declared_fit = extract_declared_fit(e.cmd)
        if declared_fit is not None:
            row["declared_fit"] = declared_fit
        slot_info = compute_context_slot_metrics(argv=e.cmd)
        for key in ("ctx_size", "parallel", "ctx_per_slot"):
            if slot_info.get(key) is not None:
                row[key] = slot_info[key]
        models.append(row)

    def _catalog() -> list[dict[str, Any]]:
        return [dict(m) for m in models]

    return _catalog


class ReloadableManifestProvider:
    """Thread-safe hot-reloadable wrapper around a thoth.yaml manifest."""

    def __init__(self, config_path: str | Path, initial_entries: list[ModelEntry] | None = None) -> None:
        self.config_path = Path(config_path)
        self._lock = threading.Lock()
        self._entries: list[ModelEntry] = list(initial_entries or [])
        self._resolver = build_model_resolver(self._entries)
        self._launch = build_launch_factory(self._entries)
        self._catalog = build_catalog_provider(self._entries)
        self._settings: dict[str, Any] = {}

    @property
    def entries(self) -> list[ModelEntry]:
        with self._lock:
            return list(self._entries)

    @property
    def always_resident_models(self) -> set[str]:
        with self._lock:
            return {e.id for e in self._entries if e.always_resident}

    def reload(self) -> dict[str, Any]:
        settings, new_entries = load_gateway_config(self.config_path)
        new_resolver = build_model_resolver(new_entries)
        new_launch = build_launch_factory(new_entries)
        new_catalog = build_catalog_provider(new_entries)
        with self._lock:
            prev_count = len(self._entries)
            self._settings = settings
            self._entries = list(new_entries)
            self._resolver = new_resolver
            self._launch = new_launch
            self._catalog = new_catalog
        resident = {e.id for e in new_entries if e.always_resident}
        return {
            "ok": True,
            "path": str(self.config_path),
            "previous_model_count": prev_count,
            "model_count": len(new_entries),
            "always_resident_models": sorted(resident),
        }

    def resolve_model(self, requested: str) -> Any | None:
        with self._lock:
            resolver = self._resolver
        return resolver(requested)

    def build_launch_factory(self) -> LaunchFactory:
        async def _launch(model_id: str) -> tuple[LaunchSpec, str, str | None]:
            with self._lock:
                factory = self._launch
            return await factory(model_id)

        return _launch

    def build_catalog_provider(self) -> Callable[[], list[dict[str, Any]]]:
        def _catalog() -> list[dict[str, Any]]:
            with self._lock:
                cat = self._catalog
            return cat()

        return _catalog
