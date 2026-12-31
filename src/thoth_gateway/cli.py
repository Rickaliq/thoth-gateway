"""CLI entrypoint for thoth-gateway."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import sys
from pathlib import Path

import uvicorn
import yaml

from thoth_gateway.config import DEFAULT_HOST, DEFAULT_PORT
from thoth_gateway.server import create_gateway_app


DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT = 10


def _build_uvicorn_config(
    app,
    *,
    host: str,
    port: int,
    graceful_shutdown_timeout: int = DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT,
) -> uvicorn.Config:
    return uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        timeout_graceful_shutdown=graceful_shutdown_timeout,
    )


def _gguf_file_size_from_cmd(cmd: list[str]) -> int | None:
    idx = 0
    while idx < len(cmd):
        tok = str(cmd[idx])
        candidate: str | None = None
        if tok in ("-m", "--model") and idx + 1 < len(cmd):
            candidate = str(cmd[idx + 1])
            idx += 2
        elif tok.startswith("--model="):
            candidate = tok[len("--model=") :]
            idx += 1
        else:
            idx += 1
        if candidate:
            p = Path(candidate)
            if p.is_file():
                try:
                    return p.stat().st_size
                except OSError:
                    return None
    return None


def _build_vram_admission(
    settings: dict,
    entries: list,
    *,
    manifest_provider=None,
):
    from thoth_gateway.dataplane.vram import VramAdmission
    from thoth_gateway.dataplane.vram_estimates import DEFAULT_SAFETY_MARGIN_MIB

    async def _model_info(model_id: str) -> dict | None:
        source_entries = manifest_provider.entries if manifest_provider is not None else entries
        for entry in source_entries:
            if entry.id == model_id:
                return {
                    "vram_estimate_mib": entry.vram_estimate_mib,
                    "file_size": _gguf_file_size_from_cmd(entry.cmd),
                }
        return None

    mode = os.environ.get("THOTH_VRAM_ADMISSION")
    if mode is None:
        mode = settings.get("vram_admission", "enforce")
    envelope = os.environ.get("THOTH_WORKSTATION_ENVELOPE")
    if envelope is None:
        envelope = settings.get("workstation_envelope", "work")
    margin = os.environ.get("THOTH_VRAM_SAFETY_MARGIN_MIB")
    if margin is None:
        margin = settings.get("vram_safety_margin_mib", DEFAULT_SAFETY_MARGIN_MIB)

    admission = VramAdmission(model_info=_model_info)
    admission.apply_settings(
        {
            "vram_admission": mode,
            "workstation_envelope": envelope,
            "vram_safety_margin_mib": margin,
            "vram_estimates": settings.get("vram_estimates") or {},
        }
    )
    return admission


async def _serve_async(
    host: str,
    port: int,
    legacy_proxy_port: int | None = None,
    config_path: str | None = None,
    idle_ttl: float | None = None,
    resolver_url: str | None = None,
    hooks_config_path: str | None = None,
    runtime_overrides: dict | None = None,
) -> None:
    proc_registry = None
    dataplane = None
    dynamic_provider = None
    manifest_provider = None
    settings: dict = {}

    if resolver_url or config_path:
        from thoth_gateway.dataplane.dataplane import StudioDataPlane
        from thoth_gateway.dataplane.registry import ProcessRegistry
        from thoth_gateway.runtime.manifest_loader import (
            load_gateway_config,
        )

        entries = []
        if config_path:
            settings, entries = load_gateway_config(config_path)

        from thoth_gateway.dataplane.runtime_defaults import RUNTIME_DEFAULTS

        effective_runtime = {**RUNTIME_DEFAULTS, **settings, **(runtime_overrides or {})}
        raw_ttl = idle_ttl if idle_ttl is not None else settings.get("idle_ttl_seconds")
        if raw_ttl is None:
            raw_ttl = RUNTIME_DEFAULTS["idle_ttl_seconds"]
        ttl_val = float(raw_ttl)
        if ttl_val <= 0:
            raise SystemExit(f"idle_ttl_seconds must be > 0, got {raw_ttl!r}")
        registry_kwargs = {
            "readiness_timeout": float(effective_runtime["readiness_timeout_seconds"]),
            "drain_timeout": float(effective_runtime["drain_timeout_seconds"]),
            "idle_ttl": ttl_val,
            "max_loaded_models": effective_runtime["max_loaded_models"],
            "per_model_concurrency": effective_runtime["per_model_concurrency"],
            "queue_timeout": float(effective_runtime["queue_timeout_seconds"]),
        }
        dataplane_kwargs = {
            "global_concurrency": effective_runtime["global_concurrency"],
            "queue_timeout": float(effective_runtime["queue_timeout_seconds"]),
            "request_timeout": effective_runtime["request_timeout_seconds"],
            "max_queue_size": int(effective_runtime["max_queue_size"]),
            "stream_idle_timeout": float(effective_runtime["stream_idle_timeout_seconds"]),
            "max_turn_wall_seconds": float(effective_runtime["max_turn_wall_seconds"]),
            "loop_flag_enabled": bool(effective_runtime["loop_flag_enabled"]),
            "pool_timeout": float(effective_runtime["pool_timeout_seconds"]),
            "max_connections": int(effective_runtime["max_connections"]),
            "max_keepalive_connections": int(effective_runtime["max_keepalive_connections"]),
            "history_retention_days": int(effective_runtime["history_retention_days"]),
            "history_max_rows": int(effective_runtime["history_max_rows"]),
            "default_output_tokens": int(effective_runtime["default_output_tokens"]),
            "capture_request_payloads": bool(effective_runtime["capture_request_payloads"]),
        }
        if effective_runtime.get("max_body_bytes") is not None:
            dataplane_kwargs["max_body_bytes"] = int(effective_runtime["max_body_bytes"])
        import os
        from pathlib import Path

        state_dir = os.environ.get("THOTH_STATE_DIR") or str(
            (Path(config_path).resolve().parent if config_path else Path.cwd()) / "runtime" / "leases"
        )
        registry_kwargs["state_dir"] = state_dir

        from thoth_gateway.dataplane.accounting import get_accounting

        accounting_path = os.environ.get("THOTH_ACCOUNTING_DB") or settings.get("accounting_db") or None
        accounting_store = get_accounting(accounting_path)
        import logging as _logging

        _logging.getLogger("thoth_gateway.cli").info(
            "Request accounting DB: %s", accounting_store.path
        )

        always_resident = {e.id for e in entries if e.always_resident}
        registry_kwargs["always_resident_models"] = always_resident
        if resolver_url:
            from thoth_gateway.runtime.dynamic_resolver import DynamicControlPlaneProvider

            dynamic_provider = DynamicControlPlaneProvider(
                resolver_url=resolver_url,
                fallback_entries=entries,
            )
            vram_admission = _build_vram_admission(settings, entries)
            proc_registry = ProcessRegistry(
                dynamic_provider.build_launch_factory(),
                admission=vram_admission,
                **registry_kwargs,
            )
            dataplane = StudioDataPlane(
                registry=proc_registry,
                resolve_model=dynamic_provider.resolve_model,
                catalog=dynamic_provider.build_catalog_provider(),
                accounting=accounting_store,
                **dataplane_kwargs,
            )
        else:
            from thoth_gateway.runtime.manifest_loader import ReloadableManifestProvider

            manifest_provider = ReloadableManifestProvider(config_path, initial_entries=entries)
            vram_admission = _build_vram_admission(
                settings,
                entries,
                manifest_provider=manifest_provider,
            )
            proc_registry = ProcessRegistry(
                manifest_provider.build_launch_factory(),
                admission=vram_admission,
                **registry_kwargs,
            )
            dataplane = StudioDataPlane(
                registry=proc_registry,
                resolve_model=manifest_provider.resolve_model,
                catalog=manifest_provider.build_catalog_provider(),
                accounting=accounting_store,
                **dataplane_kwargs,
            )

    hook_pipeline = None
    if hooks_config_path:
        from thoth_gateway.hooks import TurnHookPipeline, TurnHooksConfig

        hook_pipeline = TurnHookPipeline(TurnHooksConfig.from_yaml(hooks_config_path))
    elif isinstance(settings.get("hooks"), dict):
        from thoth_gateway.hooks import TurnHookPipeline, TurnHooksConfig

        hook_pipeline = TurnHookPipeline(TurnHooksConfig.from_dict(settings["hooks"]))

    from thoth_gateway.server import _default_layer_controller

    layer_controller = _default_layer_controller(hook_pipeline)
    if dataplane is not None:
        dataplane.layer_controller = layer_controller

    app = create_gateway_app(
        registry=proc_registry,
        dataplane=dataplane,
        dynamic_provider=dynamic_provider,
        manifest_provider=manifest_provider,
        hook_pipeline=hook_pipeline,
        layer_controller=layer_controller,
    )
    if legacy_proxy_port is not None:
        raise SystemExit(
            "--legacy-proxy-port is retired; 0-thoth serves solely on --port (default 18380)."
        )
    import logging

    _pkg_logger = logging.getLogger("thoth_gateway")
    _pkg_logger.setLevel(logging.INFO)
    if not _pkg_logger.handlers and not logging.getLogger().handlers:
        _handler = logging.StreamHandler(sys.stderr)
        _handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        _pkg_logger.addHandler(_handler)

    servers = [
        uvicorn.Server(_build_uvicorn_config(app, host=host, port=port)),
    ]
    try:
        await asyncio.gather(*(srv.serve() for srv in servers))
    finally:
        if dataplane is not None:
            await dataplane.close()


def _resolve_binary(exe: str) -> str | None:
    p = Path(exe)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p)
    return shutil.which(exe)


def _cmd_validate(config_path: str, hooks_config_path: str | None = None) -> int:
    from thoth_gateway.runtime.manifest_loader import load_gateway_config

    errors: list[str] = []
    warnings: list[str] = []
    try:
        settings, entries = load_gateway_config(config_path)
    except Exception as exc:
        print(f"ERROR: Failed to load manifest {config_path}: {exc}", file=sys.stderr)
        return 1

    seen_ids: set[str] = set()
    seen_aliases: set[str] = set()
    for entry in entries:
        if entry.id in seen_ids:
            errors.append(f"Duplicate model id: {entry.id}")
        seen_ids.add(entry.id)
        for alias in entry.aliases:
            if alias in seen_aliases or alias in seen_ids:
                warnings.append(f"Alias '{alias}' on '{entry.id}' collides with another id or alias")
            seen_aliases.add(alias)

        exe = entry.cmd[0]
        if _resolve_binary(exe) is None:
            warnings.append(f"[{entry.id}] Executable not found on PATH or disk: {exe}")

        joined = " ".join(entry.cmd)
        if "${PORT}" not in joined and entry.port is None:
            warnings.append(f"[{entry.id}] cmd has no ${{PORT}} placeholder and no fixed port")

        for idx, tok in enumerate(entry.cmd):
            if tok in ("-m", "--model", "--mmproj") and idx + 1 < len(entry.cmd):
                model_file = Path(entry.cmd[idx + 1])
                if not model_file.exists():
                    warnings.append(f"[{entry.id}] Missing weight/mmproj file: {model_file}")

    if hooks_config_path:
        from thoth_gateway.hooks import TurnHooksConfig

        try:
            TurnHooksConfig.from_yaml(hooks_config_path)
        except Exception as exc:
            errors.append(f"Invalid hooks config {hooks_config_path}: {exc}")
    elif isinstance(settings.get("hooks"), dict):
        from thoth_gateway.hooks import TurnHooksConfig

        try:
            TurnHooksConfig.from_dict(settings["hooks"])
        except Exception as exc:
            errors.append(f"Invalid inline hooks section: {exc}")

    print(f"Manifest: {config_path} ({len(entries)} model(s))")
    for w in warnings:
        print(f"WARN: {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errors else 0


def _cmd_init(
    output_path: str,
    models_dir: str | None = None,
    idle_ttl: int = 300,
    force: bool = False,
) -> int:
    out = Path(output_path)
    if out.exists() and not force:
        print(f"ERROR: {out} already exists (pass --force to overwrite).", file=sys.stderr)
        return 1

    llama_bin = shutil.which("llama-server") or "llama-server"
    models: list[dict] = []

    if models_dir:
        root = Path(models_dir).expanduser()
        if not root.is_dir():
            print(f"ERROR: --models-dir does not exist: {root}", file=sys.stderr)
            return 1
        ggufs = sorted(
            p for p in root.rglob("*.gguf")
            if "mmproj" not in p.name.lower()
        )
        for idx, gguf in enumerate(ggufs):
            model_id = gguf.stem
            aliases = ["default"] if idx == 0 else []
            entry: dict = {
                "id": model_id,
                "cmd": [
                    llama_bin,
                    "-m",
                    str(gguf),
                    "--host",
                    "${HOST}",
                    "--port",
                    "${PORT}",
                    "--ctx-size",
                    "8192",
                ],
                "health_path": "/health",
                "ready_timeout": 120,
            }
            if aliases:
                entry["aliases"] = aliases
            models.append(entry)

    if not models:
        models.append(
            {
                "id": "example-model",
                "aliases": ["default"],
                "cmd": [
                    llama_bin,
                    "-m",
                    "/models/your-model.gguf",
                    "--host",
                    "${HOST}",
                    "--port",
                    "${PORT}",
                    "--ctx-size",
                    "8192",
                ],
                "health_path": "/health",
                "ready_timeout": 120,
            }
        )

    payload = {
        "idle_ttl_seconds": idle_ttl,
        "models": models,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Wrote {out} with {len(models)} model entry(s).")
    return 0


def _cmd_doctor(host: str, port: int, config_path: str | None = None) -> int:
    print(f"Python: {sys.version.split()[0]}")
    llama = _resolve_binary("llama-server")
    print(f"llama-server: {llama or 'NOT FOUND on PATH'}")

    port_free = True
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((host, port))
    except OSError:
        port_free = False
    print(f"Port {host}:{port}: {'available' if port_free else 'IN USE'}")

    gpu_tools = [t for t in ("nvidia-smi", "rocm-smi", "vulkaninfo") if shutil.which(t)]
    print(f"GPU tools: {', '.join(gpu_tools) if gpu_tools else 'none detected'}")

    if config_path:
        return _cmd_validate(config_path)
    return 0


def _cmd_keys(args: argparse.Namespace) -> int:
    from thoth_gateway.auth import KeyStore

    store = KeyStore()
    action = args.keys_action
    if action == "list":
        print(json.dumps({"keys": store.list_keys()}, indent=2))
        return 0
    if action == "create":
        print(json.dumps(store.create_key(name=args.name), indent=2))
        return 0
    if action == "rotate":
        res = store.rotate_key(args.key_id)
        if res is None:
            print(f"ERROR: Key not found: {args.key_id}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2))
        return 0
    if action == "delete":
        if not store.delete_key(args.key_id):
            print(f"ERROR: Key not found: {args.key_id}", file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, "deleted": args.key_id}))
        return 0
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="thoth-gateway",
        description="Single-port local AI model-serving gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve_p = sub.add_parser("serve", help="Run the unified gateway server.")
    serve_p.add_argument("--host", default=DEFAULT_HOST)
    serve_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve_p.add_argument(
        "--config",
        default=None,
        help="Path to thoth.yaml manifest (also used as fallback manifest when --resolver-url is set).",
    )
    serve_p.add_argument(
        "--resolver-url",
        default=None,
        help="[DEPRECATED] Optional control-plane URL (env THOTH_RESOLVER_URL; off by default).",
    )
    serve_p.add_argument(
        "--idle-ttl",
        type=float,
        default=None,
        help="Unload idle models after N seconds (overrides thoth.yaml idle_ttl_seconds).",
    )
    serve_p.add_argument(
        "--legacy-proxy-port",
        type=int,
        default=None,
        help="[RETIRED] Legacy transition port is retired; setting it fails closed.",
    )
    serve_p.add_argument(
        "--hooks-config",
        default=None,
        help="Optional path to a hooks YAML file (env THOTH_HOOKS_CONFIG; overrides hooks: in thoth.yaml).",
    )
    serve_p.add_argument("--stream-idle-timeout", type=float, default=None)
    serve_p.add_argument("--max-turn-wall-seconds", type=float, default=None)
    serve_p.add_argument("--per-model-concurrency", type=int, default=None)
    serve_p.add_argument("--global-concurrency", type=int, default=None)
    serve_p.add_argument("--max-loaded-models", type=int, default=None)
    serve_p.add_argument("--default-output-tokens", type=int, default=None)
    serve_p.add_argument("--queue-timeout", type=float, default=None)
    serve_p.add_argument("--request-timeout", type=float, default=None)
    serve_p.add_argument("--readiness-timeout", type=float, default=None)
    serve_p.add_argument("--drain-timeout", type=float, default=None)
    serve_p.add_argument("--max-queue-size", type=int, default=None)
    serve_p.add_argument("--max-body-bytes", type=int, default=None)
    serve_p.add_argument("--disable-loop-flag", action="store_true", default=False)

    val_p = sub.add_parser("validate", help="Validate a thoth.yaml manifest and optional hooks config.")
    val_p.add_argument("--config", required=True, help="Path to thoth.yaml manifest.")
    val_p.add_argument("--hooks-config", default=None, help="Optional hooks YAML path.")

    init_p = sub.add_parser("init", help="Generate a generic or GGUF-scanned thoth.yaml manifest.")
    init_p.add_argument("--models-dir", default=None, help="Directory to scan recursively for .gguf models.")
    init_p.add_argument("--output", default="thoth.yaml", help="Output manifest path (default: thoth.yaml).")
    init_p.add_argument("--idle-ttl", type=int, default=300, help="Default idle_ttl_seconds (default: 300).")
    init_p.add_argument("--force", action="store_true", help="Overwrite output file if it exists.")

    doc_p = sub.add_parser("doctor", help="Check runtime environment, GPU/VRAM, binary, and port.")
    doc_p.add_argument("--host", default=DEFAULT_HOST)
    doc_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    doc_p.add_argument("--config", default=None, help="Optional thoth.yaml manifest to validate.")

    keys_p = sub.add_parser("keys", help="Manage local API keys.")
    keys_sub = keys_p.add_subparsers(dest="keys_action", required=True)
    keys_sub.add_parser("list", help="List configured API keys.")
    keys_create = keys_sub.add_parser("create", help="Create a new API key.")
    keys_create.add_argument("--name", default="default", help="Human-readable key name.")
    keys_rotate = keys_sub.add_parser("rotate", help="Rotate an existing API key.")
    keys_rotate.add_argument("key_id", help="Key ID to rotate.")
    keys_delete = keys_sub.add_parser("delete", help="Delete an API key.")
    keys_delete.add_argument("key_id", help="Key ID to delete.")

    args = parser.parse_args(argv)
    if args.command == "serve":
        config_path = args.config or os.environ.get("THOTH_CONFIG")
        env_resolver = os.environ.get("THOTH_RESOLVER_URL")
        if args.resolver_url is not None:
            resolver_url = args.resolver_url or None
        elif env_resolver is not None:
            resolver_url = env_resolver or None
        else:
            resolver_url = None

        env_ttl = os.environ.get("THOTH_IDLE_TTL")
        idle_ttl = args.idle_ttl if args.idle_ttl is not None else (float(env_ttl) if env_ttl else None)
        hooks_config_path = args.hooks_config or os.environ.get("THOTH_HOOKS_CONFIG") or None
        runtime_overrides: dict[str, object] = {}
        for attr, key in (
            ("stream_idle_timeout", "stream_idle_timeout_seconds"),
            ("max_turn_wall_seconds", "max_turn_wall_seconds"),
            ("per_model_concurrency", "per_model_concurrency"),
            ("global_concurrency", "global_concurrency"),
            ("max_loaded_models", "max_loaded_models"),
            ("default_output_tokens", "default_output_tokens"),
            ("queue_timeout", "queue_timeout_seconds"),
            ("request_timeout", "request_timeout_seconds"),
            ("readiness_timeout", "readiness_timeout_seconds"),
            ("drain_timeout", "drain_timeout_seconds"),
            ("max_queue_size", "max_queue_size"),
            ("max_body_bytes", "max_body_bytes"),
        ):
            val = getattr(args, attr, None)
            if val is not None:
                if val <= 0:
                    raise SystemExit(f"--{attr.replace('_', '-')} must be > 0, got {val!r}")
                runtime_overrides[key] = val
        if args.disable_loop_flag:
            runtime_overrides["loop_flag_enabled"] = False
        asyncio.run(
            _serve_async(
                args.host,
                args.port,
                args.legacy_proxy_port,
                config_path=config_path,
                idle_ttl=idle_ttl,
                resolver_url=resolver_url,
                hooks_config_path=hooks_config_path,
                runtime_overrides=runtime_overrides,
            )
        )
        return 0
    if args.command == "validate":
        return _cmd_validate(args.config, hooks_config_path=args.hooks_config)
    if args.command == "init":
        return _cmd_init(
            args.output,
            models_dir=args.models_dir,
            idle_ttl=args.idle_ttl,
            force=args.force,
        )
    if args.command == "doctor":
        return _cmd_doctor(args.host, args.port, config_path=args.config)
    if args.command == "keys":
        return _cmd_keys(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
