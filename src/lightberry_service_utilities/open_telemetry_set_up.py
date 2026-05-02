"""OpenTelemetry tracing, metrics, and logs setup (OTLP and GCP)."""

import functools
import logging
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import google.auth
import google.auth.transport.grpc
import google.auth.transport.requests
import grpc
import opentelemetry.propagate
from google.auth.transport.grpc import AuthMetadataPlugin
from opentelemetry import _logs, metrics, trace
from opentelemetry.exporter.cloud_logging import CloudLoggingExporter
from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.propagators.cloud_trace_propagator import CloudTraceFormatPropagator
from opentelemetry.resourcedetector.gcp_resource_detector import GoogleCloudResourceDetector
from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics._internal.exemplar import TraceBasedExemplarFilter
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import View
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from lightberry_service_utilities.gcp_environment import is_gcp_environment

#: Environment variable for OpenTelemetry reporting endpoint.
OTEL_EXPORTER_OTLP_ENDPOINT_ENV: Final[str] = "OTEL_EXPORTER_OTLP_ENDPOINT"
#: Environment variable for the OpenTelemetry service name (`service.name`).
OTEL_SERVICE_NAME_ENV: Final[str] = "OTEL_SERVICE_NAME"
#: Environment variable for the OpenTelemetry service version (`service.version`).
OTEL_SERVICE_VERSION_ENV: Final[str] = "OTEL_SERVICE_VERSION"


def _service_name(*, default: str) -> str:
    """Resolve `service.name` from `OTEL_SERVICE_NAME` or `default`."""
    return os.environ.get(OTEL_SERVICE_NAME_ENV, default)


@functools.lru_cache(maxsize=1)
def _service_version() -> str:
    if OTEL_SERVICE_VERSION_ENV in os.environ:
        return os.environ[OTEL_SERVICE_VERSION_ENV]

    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except subprocess.SubprocessError:
        pass

    return "unknown"


def get_tracer(*, default_service_name: str, attributes: dict[str, str] | None = None) -> trace.Tracer:
    """Return a tracer for `OTEL_SERVICE_NAME` (falling back to `default_service_name`)."""
    return trace.get_tracer(_service_name(default=default_service_name), _service_version(), attributes=attributes)


def get_meter(*, default_service_name: str, attributes: dict[str, str] | None = None) -> metrics.Meter:
    """Return a meter for `OTEL_SERVICE_NAME` (falling back to `default_service_name`)."""
    return metrics.get_meter(
        _service_name(default=default_service_name), version=_service_version(), attributes=attributes
    )


def _set_up_tracing(
    resource: Resource,
    credentials: grpc.ChannelCredentials | None,
    traces_endpoint: str,
    metrics_endpoint: str,
    *,
    metric_views: Sequence[View] = (),
) -> None:
    """Set up OpenTelemetry tracing with the given resource and span exporter."""
    trace_provider = TracerProvider(resource=resource)
    trace_provider.add_span_processor(
        BatchSpanProcessor(
            OTLPSpanExporter(endpoint=traces_endpoint, insecure=credentials is None, credentials=credentials)
        )
    )
    trace.set_tracer_provider(trace_provider)

    metrics.set_meter_provider(
        MeterProvider(
            metric_readers=[
                PeriodicExportingMetricReader(
                    OTLPMetricExporter(
                        endpoint=metrics_endpoint, insecure=credentials is None, credentials=credentials
                    ),
                    export_interval_millis=5_000,
                )
            ],
            resource=resource,
            exemplar_filter=TraceBasedExemplarFilter(),
            views=list(metric_views),
        )
    )


def set_up_gcp_telemetry(
    *,
    default_log_name: str,
    metric_views: Sequence[View] = (),
) -> None:
    """Set up OpenTelemetry for processes on Google Cloud Platform."""
    gcp_credentials, project_id = google.auth.default()
    gcp_resource = GoogleCloudResourceDetector().detect()
    resource = gcp_resource.merge(Resource.create({"gcp.project_id": project_id or ""}))
    gcp_auth_request = google.auth.transport.requests.Request()
    auth_metadata_plugin = AuthMetadataPlugin(credentials=gcp_credentials, request=gcp_auth_request)
    channel_creds = grpc.composite_channel_credentials(
        grpc.ssl_channel_credentials(),
        grpc.metadata_call_credentials(auth_metadata_plugin),
    )

    _set_up_tracing(
        resource,
        channel_creds,
        traces_endpoint="https://telemetry.googleapis.com/v1/traces",
        metrics_endpoint="https://telemetry.googleapis.com/v1/metrics",
        metric_views=metric_views,
    )
    opentelemetry.propagate.set_global_textmap(CloudTraceFormatPropagator())

    logger_provider = LoggerProvider(resource=resource)
    exporter = CloudLoggingExporter(default_log_name=default_log_name)
    logger_provider.add_log_record_processor(BatchLogRecordProcessor(exporter))
    handler = LoggingHandler(level=logging.INFO, logger_provider=logger_provider)
    _logs.set_logger_provider(logger_provider)
    logging.getLogger().addHandler(handler)


def set_up_otlp_grpc_exporter(
    endpoint: str,
    *,
    metric_views: Sequence[View] = (),
) -> None:
    """Set up OpenTelemetry with OTLP gRPC exporters (traces, metrics, logs)."""
    resource = Resource.create({})
    _set_up_tracing(
        resource,
        None,
        traces_endpoint=endpoint,
        metrics_endpoint=endpoint,
        metric_views=metric_views,
    )

    logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(
        BatchLogRecordProcessor(
            OTLPLogExporter(
                endpoint=endpoint,
                insecure=True,
            )
        )
    )
    _logs.set_logger_provider(logger_provider)
    logging.getLogger().addHandler(LoggingHandler(logger_provider=logger_provider))


def configure_opentelemetry_from_environment(
    *,
    default_service_name: str,
    metric_views: Sequence[View] = (),
) -> None:
    """Configure exporters from the environment.

    If `OTEL_EXPORTER_OTLP_ENDPOINT` is set uses that, otherwise on GCP uses managed telemetry endpoint.
    """
    if endpoint := os.environ.get(OTEL_EXPORTER_OTLP_ENDPOINT_ENV):
        set_up_otlp_grpc_exporter(endpoint, metric_views=metric_views)
    elif is_gcp_environment():
        log_name = _service_name(default=default_service_name)
        set_up_gcp_telemetry(default_log_name=log_name, metric_views=metric_views)
    else:
        logging.getLogger(__name__).info("No OpenTelemetry exporter configured")
