"""Argv formatting, preview annotation, and model/engine launch compilation."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

from thoth_gateway.config import VALID_ENGINE_IDS
from thoth_gateway.runtime.launch_env import (
    _COMPOSITIONAL_KEYS,
    _compile_env,
    _ld_from_lines,
)
from thoth_gateway.runtime.launch_spec_models import (
    ArgvItem,
    CompiledModel,
    LaunchCompileError,
    LaunchSpec,
    PORT_PLACEHOLDER,
    ProxyModelSpec,
    launch_manifests_enabled,
    launch_revision,
    redact_env_value,
)


def _launch_profile_digest(engine: str) -> str:
    """Definition digest that owns this engine's launch, or "" (legacy)."""
    from backend.proxy import profile_launch

    return profile_launch.definition_digest_for(engine) or ""


def format_argv(executable: str, argv: Sequence[ArgvItem]) -> str:
    from thoth_gateway.runtime.commands import _shell_join

    tokens = [executable]
    for item in argv:
        if isinstance(item, dict) and item.get("runtime") == "port":
            tokens.append("${PORT}")
        elif isinstance(item, dict) and item.get("runtime") == "loopback_addr":
            tokens.append("127.0.0.1:${PORT}")
        elif isinstance(item, dict) and item.get("artifact"):
            tokens.append("${artifact:" + str(item["artifact"]) + "}")
        else:
            tokens.append(str(item))
    return _shell_join(tokens)


def stable_launcher_argv(model_id: str) -> List[str]:
    from thoth_gateway.runtime.manifests import model_runtime_dir

    launcher = os.path.abspath(os.path.join(os.path.dirname(__file__), "launcher.py"))
    return [
        _interpreter(),
        launcher,
        "--manifest-root",
        model_runtime_dir(model_id),
        "--port",
        "${PORT}",
    ]


def _interpreter() -> str:
    import sys

    return os.path.abspath(sys.executable)


def stable_launcher_command(model_id: str) -> str:
    from thoth_gateway.runtime.commands import _shell_join

    return _shell_join(stable_launcher_argv(model_id))


def compile_model_runtime(model: Mapping[str, Any]) -> CompiledModel:
    from backend import data_store
    from thoth_gateway.runtime.commands import (
        _model_attr,
        request_filters_and_aliases,
        model_capabilities,
    )
    from backend.models.config import effective_model_config_from_raw

    stable_id = data_store.resolve_model_id(model)
    if not stable_id:
        raise LaunchCompileError("Model has no Studio proxy id", field="model_id")
    config = effective_model_config_from_raw(model.get("config"))
    engine = str(config.get("engine") or "")
    if engine not in VALID_ENGINE_IDS:
        raise LaunchCompileError(
            f"No runtime adapter registered for engine {engine!r}",
            field="engine",
        )
    launch = _compile_launch(model, config, stable_id, engine)
    filters, aliases = request_filters_and_aliases(
        stable_id=stable_id,
        config=dict(config),
        model=model,
    )
    use_model_name = _use_model_name(model, config, stable_id, engine)
    proxy = ProxyModelSpec(
        model_id=stable_id,
        catalog_id=str(_model_attr(model, "id") or stable_id),
        engine_id=engine,
        aliases=list(aliases or []),
        filters=filters,
        use_model_name=use_model_name,
        capabilities=model_capabilities(engine, model=dict(model), config=dict(config)),
    )
    profile_digest = _launch_profile_digest(engine)
    revision = launch_revision(launch, profile_digest=profile_digest)
    return CompiledModel(
        launch=launch,
        proxy=proxy,
        revision=revision,
        engine_command=format_argv(launch.executable, launch.argv),
        launcher_command=stable_launcher_command(stable_id) if launch_manifests_enabled() else "",
        profile_digest=profile_digest,
    )


def annotate_preview(model: Mapping[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Attach the native launch and routing contract to the command preview."""
    if not payload.get("ok"):
        return payload
    try:
        compiled = compile_model_runtime(model)
    except Exception as exc:
        payload["engine_preview_error"] = str(exc)
        return payload
    payload["engine_command"] = compiled.engine_command
    payload["engine_cwd"] = compiled.launch.cwd
    payload["engine_env"] = [
        f"{key}={redact_env_value(key, value)}"
        for key, value in sorted(compiled.launch.env.set.items())
    ]
    payload["engine_env_unset"] = list(compiled.launch.env.unset)
    payload["launch_revision"] = compiled.revision
    payload["engine_id"] = compiled.launch.engine_id
    if launch_manifests_enabled():
        payload["launcher_command"] = compiled.launcher_command
    try:
        from thoth_gateway.runtime.manifests import LaunchManifestStore

        published = LaunchManifestStore().read_pointer(compiled.proxy.model_id)
        payload["published_revision"] = published.revision if published else None
    except Exception:
        payload["published_revision"] = None
    return payload


def _use_model_name(model, config, stable_id: str, engine: str) -> Optional[str]:
    from thoth_gateway.runtime.commands import _model_attr

    if engine == "audio_cpp":
        return stable_id
    # Profile-backed engines follow the profile's model-binding source; engines
    # without a profile (native GGUF) keep the historical stable-id behaviour.
    from backend.proxy import profile_launch

    definition = profile_launch.profile_launch_definition(engine)
    if definition is not None:
        profile = definition.profile("")
        if str(profile.get("launch_family") or "") == "profile_bundle_http_server":
            from backend.proxy.profile_bundle_launch import upstream_model_name

            return upstream_model_name(model, stable_id)
        if (
            str(profile.get("launch_family") or "")
            and str(profile.get("upstream_model_name") or "stable_id") == "model_stem"
        ):
            from backend.proxy.infr_launch import upstream_model_name

            return upstream_model_name(definition, model, stable_id)
        if profile_launch.profile_model_source(definition) == "huggingface_id":
            value = _model_attr(model, "huggingface_id")
            return str(value) if value else None
        return stable_id
    return stable_id


def _compile_launch(model, config: Mapping[str, Any], stable_id: str, engine: str) -> LaunchSpec:
    # Engines whose definition declares a runtime profile compile through the
    # profile interpreter FIRST (every Python-venv engine does, and a native
    # GGUF engine does once its profile declares a launch family). Engines
    # without a declaration keep the byte-frozen family compilers below.
    profiled = _compile_profile_launch(model, config, stable_id, engine)
    if profiled is not None:
        return profiled
    if engine == "audio_cpp":
        return _compile_audio(model, config, stable_id, engine)
    raise LaunchCompileError(
        f"No runtime adapter registered for engine {engine!r}",
        field="engine",
    )


def _compile_profile_launch(
    model, config: Mapping[str, Any], stable_id: str, engine: str
) -> Optional[LaunchSpec]:
    """Profile-driven launch for definition-backed engines (launch campaign R1).

    Called from two places: the GGUF branch (before the legacy GGUF
    implementation, so an engine whose profile declares a launch family — or
    any YAML-only engine that declares gguf artifacts — is profile-launched)
    and the tail of the dispatch chain. Native GGUF engines stay on the legacy
    compiler until their definition declares a family; definition-less ids
    return None so the historical "No runtime adapter registered" error keeps
    its bytes.
    """
    from backend.proxy import profile_launch

    return profile_launch.compile_profile_launch(model, config, stable_id, engine)


def _compile_audio(model, config, stable_id: str, engine: str = "") -> LaunchSpec:
    from backend import data_store

    engine = str(engine or config.get("engine") or "").strip()
    runtime_module = __import__(f"backend.engines.{engine}.runtime", fromlist=["runtime"])
    build_runtime = getattr(runtime_module, f"build_{engine}_runtime")

    runtime = build_runtime(
        data_store.get_store(),
        dict(model),
        dict(config),
        stable_id,
    )
    raw_argv = list(runtime.get("cmd_argv") or [])
    if not raw_argv:
        raise LaunchCompileError("audio.cpp command requires server arguments")
    executable = str(raw_argv[0])
    argv: List[ArgvItem] = []
    macros = runtime.get("macros") or {}
    for token in raw_argv[1:]:
        text = str(token)
        if text == "${PORT}":
            argv.append(dict(PORT_PLACEHOLDER))
        elif text.startswith("${") and text.endswith("}") and text[2:-1] in macros:
            argv.append({"artifact": "server.json"})
        else:
            argv.append(text)
    sidecar = runtime.get("sidecar") or {}
    active = _active_row(engine)
    env_lines = list(runtime.get("env") or [])
    engine_defaults = {}
    for line in env_lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in _COMPOSITIONAL_KEYS:
            continue
        engine_defaults[key] = value
    env = _compile_env(
        config,
        engine=engine,
        required_ld=_ld_from_lines(env_lines),
        required_path=[],
        engine_defaults=engine_defaults,
        active=active,
    )
    cwd = str(runtime.get("cmd_cwd") or "").strip() or None
    return LaunchSpec(
        model_id=stable_id,
        engine_id=engine,
        engine_install_id=_install_identity(active, executable),
        executable=executable,
        argv=argv,
        cwd=cwd if cwd and os.path.isdir(cwd) else None,
        env=env,
        artifacts={"server.json": sidecar},
        file_identities={"executable": _file_identity(executable)},
    )


def _active_row(engine: str) -> Dict[str, Any]:
    from backend import data_store

    try:
        return dict(data_store.get_store().get_active_engine_version(engine) or {})
    except Exception:
        return {}


def _install_identity(active: Mapping[str, Any], executable: str) -> str:
    identity = _file_identity(executable)
    payload = {
        "version": str(active.get("version") or ""),
        "source_commit": str(active.get("source_commit") or active.get("commit") or ""),
        "executable": identity,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _file_identity(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {"path": "", "present": False}
    if not os.path.isfile(path):
        return {"path": path, "present": False}
    st = os.stat(path)
    return {
        "path": os.path.realpath(path),
        "present": True,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }
