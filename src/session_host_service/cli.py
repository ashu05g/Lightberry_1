"""CLI entrypoint for the session host HTTP server."""

import os
from typing import Annotated

import aiohttp.web
import typer
from dotenv import load_dotenv

from lightberry_service_utilities.open_telemetry_set_up import (
    OTEL_SERVICE_NAME_ENV,
    configure_opentelemetry_from_environment,
)
from lightberry_service_utilities.service_logging import setup_service_logging
from session_host_service.app import DEFAULT_OTEL_SERVICE_NAME, SessionHostService


def serve(
    host: Annotated[str, typer.Option(help="Host address to bind to.")] = "::",
    http_port: Annotated[
        int,
        typer.Option("--http-port", help="HTTP listen port."),
    ] = 80,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable verbose logging."),
    ] = False,
) -> None:
    """Start the session host HTTP server."""
    setup_service_logging(verbose=verbose)
    load_dotenv()
    os.environ.setdefault(OTEL_SERVICE_NAME_ENV, DEFAULT_OTEL_SERVICE_NAME)
    configure_opentelemetry_from_environment(default_service_name=DEFAULT_OTEL_SERVICE_NAME)
    SessionHostService(aiohttp.web.Application()).start(host=host, port=http_port)


def cli() -> None:
    """CLI entrypoint for the session host HTTP server."""
    typer.run(serve)


if __name__ == "__main__":
    cli()
