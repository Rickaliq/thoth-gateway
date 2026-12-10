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
) -> None:
    proc_registry = None
    dataplane = None
    if config_path:
        from thoth_gateway.dataplane.dataplane import StudioDataPlane
        from thoth_gateway.dataplane.registry import ProcessRegistry
        from thoth_gateway.runtime.manifest_loader import (
            build_catalog_provider,
            build_launch_factory,
            build_model_resolver,
            load_manifest,
        )

        entries = load_manifest(config_path)
        proc_registry = ProcessRegistry(build_launch_factory(entries))
        dataplane = StudioDataPlane(
            registry=proc_registry,
            resolve_model=build_model_resolver(entries),
            catalog=build_catalog_provider(entries),
        )

    app = create_gateway_app(registry=proc_registry, dataplane=dataplane)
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
        help="Path to thoth.yaml manifest for standalone model supervision.",
    )
    serve_p.add_argument(
        "--legacy-proxy-port",
        type=int,
        default=None,
        help="Optional transition port (e.g. 2000) serving the same ASGI app.",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        import os

        config_path = args.config or os.environ.get("THOTH_CONFIG")
        asyncio.run(
            _serve_async(
                args.host,
                args.port,
                args.legacy_proxy_port,
                config_path=config_path,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
