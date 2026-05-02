"""CLI entrypoint for the cloud session orchestrator HTTP server."""

import logging
import os
from typing import Annotated

import aiohttp.web
import typer
from dotenv import load_dotenv

from lightberry_service_utilities.gcp_environment import is_gcp_environment
from lightberry_service_utilities.open_telemetry_set_up import (
    OTEL_SERVICE_NAME_ENV,
    configure_opentelemetry_from_environment,
)
from lightberry_service_utilities.service_logging import setup_service_logging
from orchestration_service.app import DEFAULT_OTEL_SERVICE_NAME, OrchestrationService
from orchestration_service.gcp_session_host_discovery import DEFAULT_SESSION_HOST_INSTANCE_GROUP_PREFIX
from orchestration_service.session_host_registry import SessionHostRegistry

_LOGGER = logging.getLogger(__name__)


def serve(
    host: Annotated[str, typer.Option(help="Host address to bind to.")] = "::",
    http_port: Annotated[
        int,
        typer.Option("--http-port", help="HTTP listen port."),
    ] = 80,
    session_host_urls: Annotated[
        str,
        typer.Option(
            "--session-host-urls",
            "--session-host-url",
            help="Comma-separated session host base URLs. When set, GCP discovery is skipped.",
        ),
    ] = "",
    session_host_instance_group_prefix: Annotated[
        str,
        typer.Option(
            "--session-host-instance-group-prefix",
            help="Managed instance group name prefix used to discover session hosts (GCP only).",
        ),
    ] = DEFAULT_SESSION_HOST_INSTANCE_GROUP_PREFIX,
    session_host_http_port: Annotated[
        int,
        typer.Option(
            "--session-host-http-port",
            help="TCP port for discovered session hosts (GCP).",
        ),
    ] = 80,
    max_sessions_per_host: Annotated[
        int,
        typer.Option(
            "--max-sessions-per-host",
            help="Prefer filling each host up to this many sessions before using another (packing).",
        ),
    ] = 10,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable verbose logging."),
    ] = False,
) -> None:
    """Start the orchestrator HTTP server."""
    setup_service_logging(verbose=verbose)
    load_dotenv()
    os.environ.setdefault(OTEL_SERVICE_NAME_ENV, DEFAULT_OTEL_SERVICE_NAME)
    configure_opentelemetry_from_environment(default_service_name=DEFAULT_OTEL_SERVICE_NAME)

    on_gcp = is_gcp_environment()
    cli_urls = [part.strip() for part in session_host_urls.split(",") if part.strip()]

    if not on_gcp and not cli_urls:
        _LOGGER.error(
            "No session hosts configured: pass --session-host-urls when not running on GCP.",
        )
        raise typer.Exit(code=1)

    registry = SessionHostRegistry(())
    _LOGGER.info(
        "Session host source: %s",
        "CLI URLs" if cli_urls else "GCP discovery",
    )

    OrchestrationService(
        aiohttp.web.Application(),
        session_host_registry=registry,
        max_sessions_per_host=max_sessions_per_host,
        cli_session_host_base_urls=cli_urls,
        running_on_gcp=on_gcp,
        session_host_instance_group_prefix=session_host_instance_group_prefix,
        session_host_http_port=session_host_http_port,
    ).start(host=host, port=http_port)


def cli() -> None:
    """CLI entrypoint for the orchestrator HTTP server."""
    typer.run(serve)


if __name__ == "__main__":
    cli()
