"""Shared HTTP application wiring for Lightberry HTTP services."""

import logging

import aiohttp.web
import opentelemetry.trace.status
from aiohttp.typedefs import Handler, Middleware
from opentelemetry import context, trace
from opentelemetry.propagate import extract, inject

from lightberry_service_utilities.common_models import ErrorResponse, HealthResponse
from lightberry_service_utilities.open_telemetry_set_up import get_tracer


def tracing_middleware_factory(tracer: trace.Tracer) -> Middleware:
    """Build aiohttp middleware that restores parent trace context and creates a server span."""

    @aiohttp.web.middleware
    async def tracing_middleware(
        request: aiohttp.web.Request,
        handler: Handler,
    ) -> aiohttp.web.StreamResponse:
        if request.path in frozenset({"/favicon.svg", "/health"}):  # Skip tracing for trivial routes.
            return await handler(request)

        carrier = dict(request.headers.items())
        extracted_context = extract(carrier)
        token = context.attach(extracted_context)
        try:
            with tracer.start_as_current_span(f"{request.method} {request.path}", kind=trace.SpanKind.SERVER) as span:
                span.set_attribute("http.request.method", request.method)
                span.set_attribute("url.path", request.path)
                if request.query_string:
                    span.set_attribute("url.query", request.query_string)
                response = await handler(request)
                span.set_attribute("http.response.status_code", response.status)
                match response.status:
                    case 200:
                        span.set_status(opentelemetry.trace.status.Status(opentelemetry.trace.status.StatusCode.OK))
                    case x if 400 <= x <= 500:
                        span.set_status(opentelemetry.trace.status.Status(opentelemetry.trace.status.StatusCode.ERROR))

                response_carrier: dict[str, str] = {}
                inject(response_carrier)
                for header_name, header_value in response_carrier.items():
                    response.headers[header_name] = header_value
                return response
        finally:
            context.detach(token)

    return tracing_middleware


class BaseHttpService:
    """Tracing middleware and shared handlers for an aiohttp `Application`."""

    def __init__(self, app: aiohttp.web.Application, *, otel_service_name: str) -> None:
        self._tracer = get_tracer(default_service_name=otel_service_name)
        self._logger = logging.getLogger(otel_service_name)
        self._app = app
        self._app.router.add_get("/health", self.handle_health)
        self._app.middlewares.append(tracing_middleware_factory(self._tracer))
        self._app.on_startup.append(self.on_start)
        self._app.on_shutdown.append(self.on_stop)

    def json_error(self, message: str, status: int) -> aiohttp.web.Response:
        """Construct a JSON error response."""
        return aiohttp.web.json_response(ErrorResponse(error=message).model_dump(), status=status)

    async def on_start(self, app: aiohttp.web.Application) -> None:
        """Called when the service is starting up."""

    async def on_stop(self, app: aiohttp.web.Application) -> None:
        """Called when the service is stopping."""

    async def handle_health(self, _request: aiohttp.web.Request) -> aiohttp.web.Response:
        """Report that the service process is up."""
        return aiohttp.web.json_response(HealthResponse().model_dump())

    def start(self, host: str, port: int) -> None:
        """Start the HTTP server."""
        self._logger.info("Starting HTTP server at http://%s%s", host, f":{port}" if port != 80 else "")
        aiohttp.web.run_app(
            self._app,
            # Listen on all interfaces if host is empty or set to wildcard
            host=host if host not in frozenset({"", "0.0.0.0", "::"}) else None,
            port=port,
        )
