"""Utilities for testing `Task`s."""

from typing import TYPE_CHECKING

from brains_server.task_system.task import Publisher

if TYPE_CHECKING:
    from opentelemetry.trace.span import SpanContext


class RecordingChannel[T]:
    """A channel that records all data sent to it for testing purposes."""

    def __init__(self) -> None:
        #: The data published to this channel.
        self.captured_data: list[T] = []


class RecordingPublisher[T](Publisher[T]):
    """A publisher that records all data published to it for testing purposes."""

    def __init__(self, recording_channel: RecordingChannel[T]) -> None:
        """Constructor.

        Args:
            recording_channel: The channel to record published data to.
        """
        self.recording_channel = recording_channel

    async def publish(self, value: T, span_context: SpanContext | None = None) -> None:  # noqa: ARG002
        """Publish data to the channel."""
        self.recording_channel.captured_data.append(value)
