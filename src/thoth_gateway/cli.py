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
) -> None:
    app = create_gateway_app()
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
        "--legacy-proxy-port",
        type=int,
        default=None,
        help="Optional transition port (e.g. 2000) serving the same ASGI app.",
    )

    args = parser.parse_args(argv)
    if args.command == "serve":
        asyncio.run(_serve_async(args.host, args.port, args.legacy_proxy_port))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
