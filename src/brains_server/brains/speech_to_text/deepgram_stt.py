import asyncio
import contextlib
import enum
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any, Final

import deepgram
import deepgram.listen.v1.socket_client
import websockets
from deepgram.core.events import EventType
from deepgram.extensions.types.sockets import (
    ListenV1ControlMessage,
    ListenV1ResultsEvent,
    ListenV1UtteranceEndEvent,
)
from deepgram.extensions.types.sockets.listen_v1_results_event import ListenV1Alternative
from deepgram.listen.v1.socket_client import V1SocketClientResponse
from opentelemetry import trace

from brains_server.brains.message_types import Transcript, TranscriptMetadata
from brains_server.brains.shared_context import Slog
from brains_server.external_services.open_telemetry import genai_attributes, get_meter
from brains_server.utils.data_types import PcmAudioSamples

_LOGGER = logging.getLogger(__name__)
_LOW_CONFIDENCE_WORD_THRESHOLD: Final = 0.7


class ConnectionState(enum.IntEnum):
    """The state of the speech-to-text socket connection."""

    #: Socket is not connected
    DISCONNECTED = 0
    #: Socket is connected
    CONNECTED = 1
    #: Socket encountered an error
    ERRORED = 2


class DeepgramSpeechToText:
    """Interface for Deepgram speech-to-text."""

    def __init__(
        self,
        api_key: str,
        model: str,
        sample_rate: int,
        callback: Callable[[Transcript], Coroutine[None, None, None]],
        key_terms: list[str],
        tracer: trace.Tracer,
    ) -> None:
        """Constructor.

        Args:
            api_key: The Deepgram API key.
            model: The Deepgram model to use.
            sample_rate: The sample rate of the audio being sent.
            callback: The callback to call with transcribed text.
            key_terms: The key terms to use for the transcription.
            tracer: The tracer to use for the transcription.
        """
        self.sample_rate = sample_rate
        self.transcript_callback = callback
        self.pushed_audio_seconds = 0.0
        self._key_terms = key_terms

        self._client = deepgram.AsyncDeepgramClient(api_key=api_key)
        self._model = model
        self._tracer = tracer
        self._opentelemetry_attributes = genai_attributes("deepgram", model)
        self._connection: deepgram.listen.v1.socket_client.AsyncV1SocketClient | None = None
        meter = get_meter(attributes=self._opentelemetry_attributes)
        self._transcription_latency_gauge = meter.create_gauge(
            name="deepgram.transcription.latency",
            description="Latency of the Deepgram transcription service",
            unit="ms",
        )
        self._end_of_turn_latency_gauge = meter.create_gauge(
            name="deepgram.end_of_turn.latency", description="Latency of the Deepgram end of turn detection", unit="ms"
        )
        self._disconnect_count = meter.create_counter(
            name="deepgram.stt_disconnect_count", description="Number of Deepgram STT disconnections", unit="1"
        )
        #: The state of the connection to the backend service
        self._connection_state: ConnectionState = ConnectionState.DISCONNECTED
        #: Event to signal stopping the service
        self._stop_event = asyncio.Event()
        #: Event to signal that the service has fully stopped
        self._has_stopped = asyncio.Event()
        #: Event to signal that the service has started
        self.has_started = asyncio.Event()
        #: Accumulated finalized transcript segments within the current utterance
        self._current_utterance_segments: list[str] = []
        #: Start time (in stream seconds) of the first segment in the current utterance
        self._utterance_start_s: float = 0.0
        #: End time (in stream seconds) of the last finalized segment, used for UtteranceEnd latency
        self._last_segment_end_s: float = 0.0
        #: Start time (in stream seconds) of the last appended final segment, used for deduplication
        self._last_segment_start_s: float = -1.0
        #: The current speech trace
        self._current_speech_trace: trace.Span | None = None
        #: The most recent speech started time
        self._last_speech_started_time: float | None = None

        asyncio.create_task(self.run())

    async def run(self) -> None:
        """Run the Deepgram STT service."""
        while self._stop_event.is_set() is False:
            try:
                async with self._client.listen.v1.connect(
                    model=self._model,
                    encoding="linear16",
                    sample_rate=str(self.sample_rate),
                    keyterm=self._key_terms,
                    language="multi",
                    interim_results="true",
                    utterance_end_ms="1500",
                    smart_format="true",
                    punctuate="true",
                ) as connection:
                    self._connection = connection
                    connection.on(EventType.OPEN, self._on_open)
                    connection.on(EventType.MESSAGE, self._on_message)
                    connection.on(EventType.CLOSE, self._on_close)
                    connection.on(EventType.ERROR, self._on_error)
                    await connection.start_listening()
                    self._connection = None
            except Exception:
                _LOGGER.exception("Deepgram STT connection error")
                self._connection_state = ConnectionState.ERRORED
                raise
            finally:
                self._has_stopped.set()

    def _on_close(self, _: Any) -> None:  # noqa: ANN401
        """Handle connection close."""
        self._connection_state = ConnectionState.DISCONNECTED

        # Log disconnect if not stopped intentionally
        if self._stop_event.is_set() is False:
            self._disconnect_count.add(1)
            Slog.event("stt", "WARN: Deepgram disconnected (reconnecting)")

        _LOGGER.debug("Deepgram speech-to-text connection closed")

    def _on_open(self, _: Any) -> None:  # noqa: ANN401
        """Handle connection open."""
        self._connection_state = ConnectionState.CONNECTED
        self.has_started.set()
        _LOGGER.debug("Deepgram speech-to-text connection opened")

    def _on_error(self, error: str) -> None:
        """Handle connection error."""
        _LOGGER.error("Deepgram speech-to-text error: %s", error)
        Slog.event("stt", f"ERROR: Deepgram error: {error}")

    async def _invoke_callback(
        self,
        audio_end_wall_clock_s: float,
        audio_start_s: float,
        audio_end_s: float,
        transcript: str,
        is_interim: bool = False,
    ) -> None:
        """Invoke the transcript callback."""
        transcript_attributes = {"lightberry.transcription": transcript}

        # Invoke the transcript callback within a span that accounts for the latency of the turn detection
        with self._tracer.start_as_current_span(
            "Process user speech", attributes=transcript_attributes, start_time=int(audio_end_wall_clock_s * 1e9)
        ):
            await self.transcript_callback(
                Transcript(
                    metadata=TranscriptMetadata(
                        correlation_key=audio_start_s,
                        transcript_start_time_s=audio_start_s,
                        transcript_end_time_s=audio_end_s,
                        character_id="",  # This is populated by the TranscriptionTask
                    ),
                    text=transcript,
                    is_interim=is_interim,
                )
            )

    def _build_transcript_with_confidence_markup(self, alternative: ListenV1Alternative) -> str:
        """Build a transcript string and mark low-confidence words.

        Args:
            alternative: Deepgram's transcript alternative payload.

        Returns:
            The transcript with low-confidence words wrapped like `(word?)`.
        """
        formatted_words: list[str] = []
        for word_data in alternative.words:
            formatted_words.append(  # noqa: PERF401
                f"({word_data.word}?)"
                if word_data.confidence < _LOW_CONFIDENCE_WORD_THRESHOLD
                else word_data.punctuated_word or word_data.word
            )

        return " ".join(formatted_words)

    def _flush_utterance(self, audio_end_s_in_stream: float) -> None:
        """Flush accumulated segments and invoke the transcript callback."""
        if not self._current_utterance_segments:
            return

        full_transcript = " ".join(self._current_utterance_segments)
        utterance_start_in_stream = self._utterance_start_s
        self._current_utterance_segments = []
        self._last_segment_start_s = -1.0

        latency_s = self.pushed_audio_seconds - audio_end_s_in_stream
        self._end_of_turn_latency_gauge.set(int(latency_s * 1_000))

        # Roughly compute the span of audio that produced this transcription
        monotonic_now_s = asyncio.get_running_loop().time()
        audio_end_wall_clock_s = time.time() - latency_s
        audio_end_s = monotonic_now_s - latency_s
        audio_duration_s = max(0.0, audio_end_s_in_stream - utterance_start_in_stream)
        audio_start_s = audio_end_s - audio_duration_s

        Slog.event("stt", full_transcript)
        asyncio.create_task(self._invoke_callback(audio_end_wall_clock_s, audio_start_s, audio_end_s, full_transcript))

    def _on_listen_v1_results(self, message: ListenV1ResultsEvent) -> None:
        """Process Deepgram's V1 Results message.

        See <https://developers.deepgram.com/reference/speech-to-text/listen-streaming#receive.ListenV1Results> for more details.

        Args:
            message: The Deepgram V1 Results message.
        """
        transcript = (
            self._build_transcript_with_confidence_markup(alternative[0])
            if (alternative := message.channel.alternatives)
            else ""
        )
        audio_end_s_in_stream = message.start + message.duration

        if not message.is_final:
            latency_s = self.pushed_audio_seconds - audio_end_s_in_stream
            self._transcription_latency_gauge.set(int(latency_s * 1_000))

            return

        # Final segment — accumulate (deduplicate by start time or by content)
        if not self._current_utterance_segments:
            self._utterance_start_s = message.start
            self._current_utterance_segments.append(transcript)
        elif self._last_segment_start_s == message.start:
            # Same audio window as last segment — replace
            self._current_utterance_segments[-1] = transcript
        elif transcript == " ".join(self._current_utterance_segments):
            # speech_final repeating already-accumulated text — skip
            pass
        else:
            self._current_utterance_segments.append(transcript)
        self._last_segment_start_s = message.start
        self._last_segment_end_s = audio_end_s_in_stream

        if message.speech_final:
            # End of utterance — flush accumulated segments
            self._flush_utterance(audio_end_s_in_stream)

    def _on_message(self, message: V1SocketClientResponse) -> None:
        """Handle incoming messages from Deepgram."""
        match message:
            case ListenV1UtteranceEndEvent():
                # Fallback flush: if speech_final never fired (e.g. noisy environment),
                # UtteranceEnd signals a sufficient gap in detected words.
                self._flush_utterance(message.last_word_end)
            case ListenV1ResultsEvent():
                alternative = message.channel.alternatives[0] if message.channel.alternatives else None
                transcript = (
                    self._build_transcript_with_confidence_markup(alternative) if alternative is not None else ""
                )
                # Deepgram sends a lot of empty transcripts
                if not transcript.strip():
                    return

                self._on_listen_v1_results(message)

    async def push_audio_to_socket(self, pcm16_data: PcmAudioSamples) -> bool:
        """Push audio data to the Deepgram STT service.

        Args:
            pcm16_data: The audio data in bytes.

        Returns:
            True if the audio was pushed successfully, False otherwise.
        """
        if self._connection_state is not ConnectionState.CONNECTED or self._connection is None:
            return False

        await self._connection.send_media(bytes(pcm16_data))
        return True

    async def keep_alive(self) -> None:
        if self._connection is not None:
            await self._connection.send_control(ListenV1ControlMessage(type="KeepAlive"))

    async def stop(self) -> None:
        """Stop the Deepgram STT service."""
        self._stop_event.set()
        if self._connection is not None:
            with contextlib.suppress(websockets.exceptions.ConnectionClosedOK):
                await self._connection.send_control(ListenV1ControlMessage(type="CloseStream"))

        # We use has_stopped to signal that the connection has fully closed.
        # If we shut down the event loop without a clean stop it emits a bunch of warnings about pending tasks.
        await self._has_stopped.wait()
