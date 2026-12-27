"""Core schema, dataclasses, hashing, and redaction helpers for launch specs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Union

from thoth_gateway.config import VALID_ENGINE_IDS


def launch_manifests_enabled() -> bool:
    return True


SCHEMA_VERSION = 1
PORT_PLACEHOLDER = {"runtime": "port"}
LOOPBACK_ADDR_PLACEHOLDER = {"runtime": "loopback_addr"}
_SECRET_NAME_RE = re.compile(
    r"(TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|PRIVATE_KEY)",
    re.IGNORECASE,
)

ArgvItem = Union[str, Dict[str, str]]


class LaunchCompileError(ValueError):
    def __init__(self, message: str, *, field: Optional[str] = None):
        super().__init__(message)
        self.field = field


@dataclass
class EnvSpec:
    set: Dict[str, str] = field(default_factory=dict)
    unset: List[str] = field(default_factory=list)


@dataclass
class LaunchSpec:
    model_id: str
    engine_id: str
    engine_install_id: str
    executable: str
    argv: List[ArgvItem]
    cwd: Optional[str]
    env: EnvSpec
    artifacts: Dict[str, Any] = field(default_factory=dict)
    file_identities: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    health_requires_loaded: bool = False
    health_path: Optional[str] = None

    def document(self) -> Dict[str, Any]:
        artifact_digests = {
            name: artifact_digest(payload) for name, payload in sorted(self.artifacts.items())
        }
        doc = {
            "schema_version": SCHEMA_VERSION,
            "model_id": self.model_id,
            "engine_id": self.engine_id,
            "engine_install_id": self.engine_install_id,
            "executable": self.executable,
            "argv": self.argv,
            "cwd": self.cwd,
            "env": {"set": self.env.set, "unset": list(self.env.unset)},
            "artifacts": artifact_digests,
            "file_identities": self.file_identities,
            "health_requires_loaded": self.health_requires_loaded,
        }
        if self.health_path:
            doc["health_path"] = self.health_path
        return doc

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "LaunchSpec":
        """Rebuild the launch selected by a published manifest.

        Process creation must use the generation the user published, not a
        fresh compile of the current desired configuration: an engine install
        can activate a new version while a model is running, and that must not
        silently replace the running process. ``artifacts`` are materialized in
        the generation directory by the manifest store, so only the argv
        references survive here.
        """
        raw = document if isinstance(document, Mapping) else {}
        model_id = str(raw.get("model_id") or "").strip()
        engine_id = str(raw.get("engine_id") or "").strip()
        executable = str(raw.get("executable") or "").strip()
        argv = raw.get("argv")
        cwd = raw.get("cwd")
        env = raw.get("env")
        identities = raw.get("file_identities")
        if not model_id:
            raise ValueError("launch manifest has no model_id")
        if not engine_id:
            raise ValueError("launch manifest has no engine_id")
        if not executable:
            raise ValueError("launch manifest has no executable")
        if not isinstance(argv, list):
            raise ValueError("launch manifest argv must be a list")
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError("launch manifest cwd must be a string or null")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("launch manifest env must be a mapping")
        env_set = (env or {}).get("set")
        env_unset = (env or {}).get("unset")
        if env_set is not None and not isinstance(env_set, Mapping):
            raise ValueError("launch manifest env.set must be a mapping")
        if env_unset is not None and not isinstance(env_unset, list):
            raise ValueError("launch manifest env.unset must be a list")
        if identities is not None and not isinstance(identities, Mapping):
            raise ValueError("launch manifest file_identities must be a mapping")
        return cls(
            model_id=model_id,
            engine_id=engine_id,
            engine_install_id=str(raw.get("engine_install_id") or ""),
            executable=executable,
            argv=list(argv),
            cwd=cwd,
            env=EnvSpec(
                set={str(key): str(value) for key, value in (env_set or {}).items()},
                unset=[str(name) for name in (env_unset or [])],
            ),
            file_identities={str(key): dict(value) for key, value in (identities or {}).items()},
            health_path=str(raw.get("health_path")).strip() if raw.get("health_path") else None,
        )


@dataclass
class ProxyModelSpec:
    model_id: str
    catalog_id: str
    engine_id: str
    aliases: List[str]
    filters: Optional[Dict[str, Any]]
    use_model_name: Optional[str]
    health_endpoint: Optional[str] = None
    capabilities: Optional[Dict[str, Any]] = None


@dataclass
class CompiledModel:
    launch: LaunchSpec
    proxy: ProxyModelSpec
    revision: str
    engine_command: str
    launcher_command: str
    # Canonical digest of the authoritative definition that produced the
    # launch ("" for the generated engines, whose compilers are Python-owned).
    # It participates in the revision so a YAML/profile change is visible to
    # manifests, published pointers and staleness checks.
    profile_digest: str = ""


def compiler_engine_ids() -> frozenset:
    return frozenset(VALID_ENGINE_IDS)


def artifact_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def launch_revision(spec: LaunchSpec, *, profile_digest: str = "") -> str:
    """Revision hash of a compiled launch.

    ``profile_digest`` is added when the engine is backed by a YAML definition,
    including audio.cpp, whose argv is composed by the frozen audio family
    compiler. Any definition edit therefore changes the published revision and
    manifest identity.
    """
    body = spec.document()
    if profile_digest:
        body["profile_digest"] = profile_digest
    raw = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def manifest_document(
    spec: LaunchSpec, revision: str, *, profile_digest: str = ""
) -> Dict[str, Any]:
    """On-disk manifest. ``revision`` is excluded from the hashed body."""
    body = spec.document()
    body["artifacts_inline"] = spec.artifacts
    body["revision"] = revision
    if profile_digest:
        body["profile_digest"] = profile_digest
    return body


def redact_env_value(name: str, value: str) -> str:
    if _SECRET_NAME_RE.search(name):
        return "***"
    return value


def redact_env_map(values: Mapping[str, str]) -> Dict[str, str]:
    return {key: redact_env_value(key, value) for key, value in values.items()}
