"""Shared utilities for standalone session entrypoints."""

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from contextvars import Token
from pathlib import Path
from typing import Final

from dotenv import load_dotenv
from opentelemetry import context, trace
from opentelemetry.propagate import extract

from brains_server.brains.pipeline_configuration import (
    PipelineConfiguration,
    PipelineError,
    get_pipeline,
)
from brains_server.external_services.airtable import AirtableClient
from brains_server.external_services.open_telemetry import set_up_opentelemetry_exporter
from brains_server.utils.debug_logging import setup_debug_logging
from lightberry.v1 import cloud_interface_pb2

_LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass
class Arguments:
    """Arguments for the standalone process."""

    request_file: Path
    response_file: Path
    session_id: str
    verbose: bool


def _parse_arguments() -> Arguments:
    parser = argparse.ArgumentParser(description="Entrypoint for a single session")
    parser.add_argument(
        "--request-file",
        type=Path,
        required=True,
        help="Path to a JSON file containing the create session request.",
    )
    parser.add_argument(
        "--response-file",
        type=Path,
        required=True,
        help="Path to write the create session response.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        required=True,
        help="Explicit session ID for this process.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args()

    return Arguments(
        request_file=args.request_file,
        response_file=args.response_file,
        session_id=args.session_id,
        verbose=args.verbose,
    )


def parse_arguments_and_run(main_func: Callable[[Arguments], Coroutine[None, None, None]]) -> None:
    args = _parse_arguments()

    setup_debug_logging(verbose=args.verbose)

    load_dotenv()
    set_up_opentelemetry_exporter()

    asyncio.run(main_func(args))


_SESSION_CREATION_TRACE_CARRIER_ENV: Final = "SESSION_CREATION_TRACE_CARRIER"


def attach_session_creation_parent_context() -> Token[context.Context] | None:
    """Attach session-host trace context; returns a token for `context.detach` or `None`."""
    raw = os.environ.get(_SESSION_CREATION_TRACE_CARRIER_ENV, "").strip()
    if not raw:
        return None
    try:
        carrier = json.loads(raw)
    except json.JSONDecodeError:
        _LOGGER.warning("Invalid JSON in %s; trace link skipped", _SESSION_CREATION_TRACE_CARRIER_ENV)
        return None
    if not isinstance(carrier, dict):
        return None
    string_carrier = {str(key): str(value) for key, value in carrier.items()}
    return context.attach(extract(string_carrier))


async def create_pipeline_from_session_request(
    create_session_request: cloud_interface_pb2.CreateSessionRequest,
) -> PipelineConfiguration | None:
    """Load Airtable and build the pipeline for the given session request.

    Args:
        create_session_request: Parsed create-session payload from the client.

    Returns:
        Configured pipeline, or None if the device API key is unknown.

    Raises:
        PipelineError: If Airtable data is invalid or inconsistent.
    """
    airtable_client = await AirtableClient.from_environment()
    if create_session_request.api_key == "":
        _LOGGER.error("No API key provided in session request")
        return None

    pipeline = await get_pipeline(airtable_client, create_session_request)
    if pipeline is None:
        _LOGGER.error("Device not found for given API key")
        return None
    pipeline.tool_descriptions = list(create_session_request.available_tools.tools)
    return pipeline


@asynccontextmanager
async def prepare_session_setup(
    create_session_request: cloud_interface_pb2.CreateSessionRequest,
    *,
    tracer: trace.Tracer,
    span_name: str,
) -> AsyncIterator[PipelineConfiguration]:
    """Run the pipeline-startup dance shared across standalone session entrypoints.

    Attaches the session-host trace context, opens a `pipeline_startup` span, builds the pipeline,
    logs readiness, and yields the pipeline. Exits the process with a non-zero status if the
    pipeline cannot be built. Detaches the trace context when the caller's `async with` block exits.

    Args:
        create_session_request: Parsed create-session payload from the client.
        tracer: Tracer used to open the `pipeline_startup` span.
        span_name: Span name (typically `"standalone_xxx_session.pipeline_startup"`).

    Yields:
        The configured pipeline. Caller code runs inside the pipeline-startup span.
    """
    parent_token = attach_session_creation_parent_context()
    try:
        with tracer.start_as_current_span(span_name):
            try:
                pipeline = await create_pipeline_from_session_request(create_session_request)
            except PipelineError:
                _LOGGER.exception("Invalid pipeline configuration")
                sys.exit(1)
            if pipeline is None:
                sys.exit(1)
            _LOGGER.info("Pipeline ready for device API key %s", pipeline.device_api_key)
            yield pipeline
    finally:
        if parent_token is not None:
            context.detach(parent_token)
