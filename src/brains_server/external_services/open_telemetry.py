"""OpenTelemetry tracing and metrics setup for different environments."""

import contextlib
import gc
import time

import openai.types.completion_usage
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics.view import View

from lightberry_service_utilities import open_telemetry_set_up

#: Custom metric view for brains-server pipeline latency instrumentation.
INPUT_TO_RESPONSE_LATENCY_VIEW = View(instrument_name="input_to_response.latency")


def get_tracer(attributes: dict[str, str] | None = None) -> trace.Tracer:
    """Get an OpenTelemetry tracer."""
    return open_telemetry_set_up.get_tracer(default_service_name="brains-server", attributes=attributes)


def get_meter(attributes: dict[str, str] | None = None) -> metrics.Meter:
    """Get an OpenTelemetry meter."""
    return open_telemetry_set_up.get_meter(default_service_name="brains-server", attributes=attributes)


def genai_attributes(provider: str, model: str) -> dict[str, str]:
    """Create attributes for an AI service.

    See <https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/>
    """
    return {"gen_ai.provider.name": provider, "gen_ai.request.model": model}


def set_up_opentelemetry_exporter(service_name: str = "brains-server") -> None:
    """Set up OpenTelemetry exporter."""
    open_telemetry_set_up.configure_opentelemetry_from_environment(
        default_service_name=service_name,
        metric_views=(INPUT_TO_RESPONSE_LATENCY_VIEW,),
    )

    if not any(isinstance(callback, GcPauseTracker) for callback in gc.callbacks):
        gc.callbacks.append(GcPauseTracker(get_meter()))


class GcPauseTracker:
    """Garbage collector pause duration tracker.

    Registers a `gc.callbacks` entry that measures stop-the-world pause durations and records them to an
    OpenTelemetry histogram.
    """

    def __init__(self, meter: metrics.Meter) -> None:
        """Constructor.

        Args:
            meter: The OpenTelemetry meter to create the histogram on.
        """
        self._pause_duration = meter.create_histogram(
            name="gc.pause.duration",
            description="Garbage collector stop-the-world pause duration",
            unit="ms",
            explicit_bucket_boundaries_advisory=[
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                10.0,
                20.0,
                40.0,
                80.0,
                100.0,
                200.0,
                300.0,
                400.0,
                500.0,
                600.0,
                700.0,
                800.0,
                900.0,
                1000.0,
            ],
        )
        self._start_ns: int | None = None

    def __call__(self, phase: str, info: dict[str, int]) -> None:  # noqa: ARG002
        """Handle a GC callback event.

        Args:
            phase: `"start"` when collection begins, `"stop"` when it ends.
            info: Dict with `generation` and collection counts.
        """
        if phase == "start":
            self._start_ns = time.perf_counter_ns()
        elif phase == "stop" and self._start_ns is not None:
            elapsed_ms = (time.perf_counter_ns() - self._start_ns) / 1_000_000
            # During shutdown, some internal errors can occur
            with contextlib.suppress(TypeError):
                self._pause_duration.record(elapsed_ms)
            self._start_ns = None


class TokenCounter:
    """Counter input and output tokens for telemetry."""

    def __init__(self, meter: metrics.Meter, attributes: dict[str, str]) -> None:
        """Constructor.

        Args:
            meter: The OpenTelemetry meter to create the counters.
            attributes: The telemetry attributes attached to counter updates.
        """
        self.input_tokens = meter.create_counter(name="input_tokens", description="Input tokens used")
        self.output_tokens = meter.create_counter(name="output_tokens", description="Output tokens used")
        self.cached_tokens = meter.create_counter(name="cached_tokens", description="Token cache hits")
        self.attributes = attributes

    def add_inputs(self, count: int) -> None:
        """Count input tokens.

        Args:
            count: The number of input tokens to count.
        """
        self.input_tokens.add(count, attributes=self.attributes)

    def add_outputs(self, count: int) -> None:
        """Count output tokens.

        Args:
            count: The number of output tokens to count.
        """
        self.output_tokens.add(count, attributes=self.attributes)

    def add_cached_tokens(self, count: int) -> None:
        """Count cached tokens.

        Args:
            count: The number of cached tokens to count.
        """
        self.cached_tokens.add(count, attributes=self.attributes)

    def add_openai_usage(self, usage: openai.types.completion_usage.CompletionUsage | None) -> None:
        """Add usage from an OpenAI `CompletionUsage` object and populate the parent span's attributes.

        Args:
            usage: The OpenAI usage object.
        """
        if usage is None:
            return

        current_span = trace.get_current_span()
        current_span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
        current_span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
        if (
            usage.prompt_tokens_details is not None
            and (cached_tokens := usage.prompt_tokens_details.cached_tokens) is not None
        ):
            current_span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached_tokens)
            self.add_cached_tokens(cached_tokens)

        self.add_inputs(usage.prompt_tokens)
        self.add_outputs(usage.completion_tokens)
