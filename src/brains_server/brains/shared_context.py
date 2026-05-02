"""Providers for context shared directly between tasks."""

import asyncio
import contextlib
from collections.abc import Callable, Generator

from brains_server.brains.message_types import HasTranscriptMetadata
from brains_server.brains.pipeline_configuration import CharacterInfo
from brains_server.logging.session_logger import SessionLogger
from brains_server.task_system.context import ContextProvider
from brains_server.utils.speech_segments import SpeechSegment, SpeechSegments


class SessionId(ContextProvider[str]):
    """Context provider for session ID."""


class Characters(ContextProvider[dict[str, CharacterInfo]]):
    """Context provider for the system pipeline configuration."""

    @classmethod
    def get_character(cls, character_id: str) -> CharacterInfo:
        """Get the character info for the given character ID.

        Args:
            character_id: The ID of the character to retrieve.

        Raises:
            KeyError: If the character ID is not found.

        Returns:
            The `CharacterInfo` for the given character ID.
        """
        return cls.get()[character_id]


class Slog(ContextProvider[SessionLogger | None]):
    """Context provider for the session logger."""

    @classmethod
    def event(cls, channel: str, message: str) -> None:
        """Append a permanent log entry to the current session's logger.

        Safe to call from any thread. If no active SystemRunner exists or the logger is `None`, the call is silently
        ignored.
        """
        try:
            logger = cls.get()
        except RuntimeError:
            return
        if logger is not None:
            logger.event(channel, message)

    @classmethod
    def stream(cls, channel: str, message: str | None) -> None:
        """Create/update/finalize a streaming entry on the current session's logger.

        Safe to call from any thread. If no active SystemRunner exists or the logger is `None`, the call is silently
        ignored.
        """
        try:
            logger = cls.get()
        except RuntimeError:
            return
        if logger is not None:
            logger.stream(channel, message)

    @classmethod
    @contextlib.contextmanager
    def streaming(cls, channel: str) -> Generator[Callable[[str], None]]:
        """Context manager for a streaming log entry.

        Yields a callable that updates the stream. The stream is automatically finalized when the context exits
        (including on exceptions).
        """
        try:
            logger = cls.get()
        except RuntimeError:
            yield lambda _message: None
            return
        if logger is None:
            yield lambda _message: None
            return
        with logger.streaming(channel) as update:
            yield update


class RegisteredFaceIds(ContextProvider[dict[str, str]]):
    """Context provider mapping ExternalImageId to display name for registered faces."""


class RobotSpeakingWindows(ContextProvider[SpeechSegments]):
    """Context provider tracking the speech segments during which the robot emitted audio."""

    @classmethod
    def get_segment_containing_time(cls, time_s: float) -> SpeechSegment | None:
        """Get the segment containing `time_s`, or `None` if no segment contains `time_s`."""
        return cls.get().get_segment_containing_time(time_s)

    @classmethod
    def overlap_seconds(cls, start_s: float, end_s: float) -> float:
        """Total seconds within `[start_s, end_s]` overlapping any tracked speaking segment."""
        return cls.get().overlap_seconds(start_s, end_s)


class VisualSceneSummaryCache(ContextProvider[dict[float, asyncio.Future[str]]]):
    """Context provider for the visual scene summaries."""

    @classmethod
    def create_summary_future(cls, key: HasTranscriptMetadata) -> asyncio.Future[str]:
        """Create a future for the visual scene summary for the given transcript.

        Args:
            key: The transcript to key the future on.
        """
        future = asyncio.Future()
        cls.get()[key.metadata.transcript_end_time_s] = future
        return future

    @classmethod
    async def get_summary(cls, key: HasTranscriptMetadata) -> str | None:
        """Get the visual scene summary for the given transcript.

        Args:
            key: The transcript to get the visual scene summary for.
        """
        future = cls.get().get(key.metadata.transcript_end_time_s)
        if future is not None:
            return await future
        return None

    @classmethod
    def clear_summary(cls, key: HasTranscriptMetadata) -> None:
        """Clear the visual scene summary for the given transcript.

        Args:
            key: The transcript to clear the visual scene summary for.
        """
        cls.get().pop(key.metadata.transcript_end_time_s, None)
