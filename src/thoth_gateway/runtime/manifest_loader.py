"""Standalone YAML manifest loader for thoth-gateway (thoth.yaml)."""

from __future__ import annotations

import os
import shlex
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

import yaml

from thoth_gateway.dataplane.registry import LaunchFactory, LaunchSpec


def _pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass(frozen=True)
class ModelEntry:
    """Single model entry parsed from thoth.yaml."""

    id: str
    cmd: List[str]
    port: Optional[int] = None
    host: str = "127.0.0.1"
    env: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    health_path: str = "/health"
    ready_timeout: float = 300.0
    shutdown_timeout: float = 15.0
    placement_id: str = ""
    always_resident: bool = False


def _parse_cmd(raw_cmd: Any) -> List[str]:
    if isinstance(raw_cmd, list):
        return [str(x) for x in raw_cmd]
    if isinstance(raw_cmd, str):
        return shlex.split(raw_cmd)
    raise ValueError(f"Invalid cmd type: {type(raw_cmd).__name__}")


def load_gateway_config(path: str | Path) -> tuple[Dict[str, Any], List[ModelEntry]]:
    """Load top-level settings and model entries from a thoth.yaml manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    settings: Dict[str, Any] = {}
    if raw.get("idle_ttl_seconds") is not None:
        settings["idle_ttl_seconds"] = float(raw["idle_ttl_seconds"])
    if isinstance(raw.get("hooks"), dict):
        settings["hooks"] = raw["hooks"]
    models_raw = raw.get("models")
    if not models_raw:
        return settings, []

    entries: List[ModelEntry] = []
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
        env = {str(k): str(v) for k, v in (item.get("env") or {}).items()}
        aliases = [str(a) for a in (item.get("aliases") or [])]
        port_val = item.get("port")
        entries.append(
            ModelEntry(
                id=str(item["id"]),
                cmd=_parse_cmd(item["cmd"]),
                port=int(port_val) if port_val is not None else None,
                host=str(item.get("host", "127.0.0.1")),
                env=env,
                cwd=str(item["cwd"]) if item.get("cwd") else None,
                aliases=aliases,
                health_path=str(item.get("health_path", "/health")),
                ready_timeout=float(item.get("ready_timeout", 300.0)),
                shutdown_timeout=float(item.get("shutdown_timeout", 15.0)),
                always_resident=bool(item.get("always_resident", False)),
            )
        )
    return settings, entries


def load_manifest(path: str | Path) -> List[ModelEntry]:
    """Load and validate a thoth.yaml manifest file."""
    _, entries = load_gateway_config(path)
    return entries


def build_launch_factory(entries: List[ModelEntry]) -> LaunchFactory:
    """Build a ProcessRegistry LaunchFactory from manifest ModelEntry items."""
    by_id: Dict[str, ModelEntry] = {e.id: e for e in entries}

    async def _launch(model_id: str) -> tuple[LaunchSpec, str, Optional[str]]:
        from thoth_gateway.runtime.launch_spec import (
            EnvSpec,
            PORT_PLACEHOLDER,
        )

        entry = by_id.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model_id: {model_id}")

        port = entry.port if entry.port is not None else _pick_free_port(entry.host)
        host = entry.host

        argv: List[Any] = []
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
            engine_id="custom",
            engine_install_id="manifest",
            executable=str(argv[0]),
            argv=argv[1:],
            cwd=entry.cwd,
            env=EnvSpec(set=env),
        )
        upstream_url = f"http://{host}:{port}"
        return spec, upstream_url, None

    return _launch


def build_model_resolver(entries: List[ModelEntry]) -> Callable[[str], Optional[Any]]:
    """Build a synchronous ModelResolver mapping model ids and aliases to ResolvedModel."""
    from thoth_gateway.dataplane.dataplane import ResolvedModel

    lookup: Dict[str, str] = {}
    for entry in entries:
        lookup[entry.id] = entry.id
        for alias in entry.aliases:
            lookup[alias] = entry.id

    def _resolve(requested: str) -> Optional[ResolvedModel]:
        canonical = lookup.get(requested)
        if canonical is None:
            return None
        return ResolvedModel(model_id=canonical, engine_id="custom")

    return _resolve


def build_catalog_provider(entries: List[ModelEntry]) -> Callable[[], List[Dict[str, Any]]]:
    """Build a synchronous CatalogProvider for /v1/models."""
    models = [
        {
            "id": e.id,
            "object": "model",
            "owned_by": "thoth-gateway",
            "routing_aliases": list(e.aliases),
        }
        for e in entries
    ]

    def _catalog() -> List[Dict[str, Any]]:
        return list(models)

    return _catalog
