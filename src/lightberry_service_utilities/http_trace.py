"""OpenTelemetry trace context propagation for aiohttp servers and outbound calls."""

from opentelemetry.propagate import inject


def inject_trace_context_headers() -> dict[str, str]:
    """Produce headers to merge into an outbound HTTP request so the trace continues."""
    carrier: dict[str, str] = {}
    inject(carrier)
    return carrier
