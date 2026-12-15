"""CLI entrypoint for thoth-gateway."""
from __future__ import annotations

import argparse
import asyncio
import sys

import uvicorn

from thoth_gateway.config import DEFAULT_HOST, DEFAULT_PORT
from thoth_gateway.server import create_gateway_app


async def _serve_async(
    host: str,
    port: int,
    legacy_proxy_port: int | None = None,
    config_path: str | None = None,
    idle_ttl: float | None = None,
    resolver_url: str | None = None,
    hooks_config_path: str | None = None,
) -> None:
    proc_registry = None
    dataplane = None
    dynamic_provider = None
    settings: dict = {}

    if resolver_url or config_path:
        from thoth_gateway.dataplane.dataplane import StudioDataPlane
        from thoth_gateway.dataplane.registry import ProcessRegistry
        from thoth_gateway.runtime.manifest_loader import (
            build_catalog_provider,
            build_launch_factory,
            build_model_resolver,
            load_gateway_config,
        )

        entries = []
        if config_path:
            settings, entries = load_gateway_config(config_path)

        effective_ttl = idle_ttl if idle_ttl is not None else settings.get("idle_ttl_seconds")
        ttl_val = effective_ttl if effective_ttl and effective_ttl > 0 else None
        import os
        from pathlib import Path

        state_dir = os.environ.get("THOTH_STATE_DIR") or str(
            (Path(config_path).resolve().parent if config_path else Path.cwd()) / "runtime" / "leases"
        )

        always_resident = {e.id for e in entries if e.always_resident}
        if resolver_url:
            from thoth_gateway.runtime.dynamic_resolver import DynamicControlPlaneProvider

            dynamic_provider = DynamicControlPlaneProvider(
                resolver_url=resolver_url,
                fallback_entries=entries,
            )
            proc_registry = ProcessRegistry(
                dynamic_provider.build_launch_factory(),
                idle_ttl=ttl_val,
                state_dir=state_dir,
                always_resident_models=always_resident,
            )
            dataplane = StudioDataPlane(
                registry=proc_registry,
                resolve_model=dynamic_provider.resolve_model,
                catalog=dynamic_provider.build_catalog_provider(),
            )
        else:
            proc_registry = ProcessRegistry(
                build_launch_factory(entries),
                idle_ttl=ttl_val,
                state_dir=state_dir,
                always_resident_models=always_resident,
            )
            dataplane = StudioDataPlane(
                registry=proc_registry,
                resolve_model=build_model_resolver(entries),
                catalog=build_catalog_provider(entries),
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
        hook_pipeline=hook_pipeline,
        layer_controller=layer_controller,
    )
    servers = [
        uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="info")),
    ]
    if legacy_proxy_port is not None and legacy_proxy_port != port:
        servers.append(
            uvicorn.Server(
                uvicorn.Config(app, host=host, port=legacy_proxy_port, log_level="warning")
            )
        )
    await asyncio.gather(*(srv.serve() for srv in servers))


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
        help="0-inference control-plane URL (env THOTH_RESOLVER_URL, default http://127.0.0.1:18381).",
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
        help="Optional transition port (e.g. 2000) serving the same ASGI app.",
    )
    serve_p.add_argument(
        "--hooks-config",
        default=None,
        help="Optional path to a hooks YAML file (env THOTH_HOOKS_CONFIG; overrides hooks: in thoth.yaml).",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        import os

        config_path = args.config or os.environ.get("THOTH_CONFIG")
        resolver_url = (
            args.resolver_url
            if args.resolver_url is not None
            else os.environ.get("THOTH_RESOLVER_URL", "http://127.0.0.1:18381")
        )
        if resolver_url == "":
            resolver_url = None
        env_ttl = os.environ.get("THOTH_IDLE_TTL")
        idle_ttl = args.idle_ttl if args.idle_ttl is not None else (float(env_ttl) if env_ttl else None)
        hooks_config_path = args.hooks_config or os.environ.get("THOTH_HOOKS_CONFIG") or None
        asyncio.run(
            _serve_async(
                args.host,
                args.port,
                args.legacy_proxy_port,
                config_path=config_path,
                idle_ttl=idle_ttl,
                resolver_url=resolver_url,
                hooks_config_path=hooks_config_path,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
