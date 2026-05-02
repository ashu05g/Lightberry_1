import collections
import dataclasses
import os
from datetime import timedelta
from typing import Literal

from pydantic import BaseModel, Field

from brains_server.brains.message_types import Transcript
from brains_server.brains.speech_to_text.deepgram_stt import DeepgramSpeechToText
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig, Timer, dont_instrument
from brains_server.utils.data_types import PcmAudioSamples


class DeepgramTranscriptionConfig(BaseModel):
    """Configuration for the Deepgram transcription backend."""

    #: API key for Deepgram service
    api_key: str = Field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""))
    #: Discriminant type
    backend: Literal["deepgram"] = "deepgram"
    #: Deepgram model to use
    model: Literal["nova-3"] = "nova-3"


class SonioxTranscriptionConfig(BaseModel):
    """Configuration for the Soniox transcription backend."""

    #: API key for Soniox service
    api_key: str = Field(default_factory=lambda: os.getenv("SONIOX_API_KEY", ""))
    #: Discriminant type
    backend: Literal["soniox"] = "soniox"


class TranscriptionTaskConfig(TaskConfig):
    """Configuration for the `TranscriptionTask`."""

    #: The configuration for the transcription backend
    backend: DeepgramTranscriptionConfig | SonioxTranscriptionConfig = Field(discriminator="backend")

    #: Sample rate of the input audio
    input_audio_sampling_rate_hz: int
    #: The initial character ID.
    character_id: str

    #: Key terms for speech-to-text to make sure they're transcribed correctly
    key_terms: list[str] = Field(default_factory=list)

    #: Interval for sending keep-alive messages to the STT service to maintain the connection.
    keep_alive_interval: timedelta = Field(default=timedelta(seconds=2))


@dataclasses.dataclass
class TranscriptionTaskState:
    """State for the `TranscriptionTask`."""

    #: Queue to hold incoming audio samples for transcription
    audio_queue: collections.deque[PcmAudioSamples] = dataclasses.field(default_factory=collections.deque)
    #: Current character ID used to tag transcript metadata.
    character_id: str = ""


class TranscriptionTask(Task):
    """Transcribe audio into text."""

    config: TranscriptionTaskConfig
    state: TranscriptionTaskState

    async def on_start(self, transcripts: Publisher[Transcript]) -> None:
        """Set up function.

        Args:
            transcripts: Publisher to publish transcribed utterances. This is passed to the STT service as a callback.
        """
        self.state.character_id = self.config.character_id

        async def publish_transcript_with_character_id(transcript: Transcript) -> None:
            await transcripts.publish(
                dataclasses.replace(
                    transcript,
                    metadata=dataclasses.replace(transcript.metadata, character_id=self.state.character_id),
                )
            )

        if isinstance(self.config.backend, DeepgramTranscriptionConfig):
            self.stt = DeepgramSpeechToText(
                api_key=self.config.backend.api_key,
                model=self.config.backend.model,
                sample_rate=self.config.input_audio_sampling_rate_hz,
                callback=publish_transcript_with_character_id,
                tracer=self.tracer,
                key_terms=self.config.key_terms,
            )
            # Wait for the first connection to be established before allowing the system to start
            await self.stt.has_started.wait()
        elif isinstance(self.config.backend, SonioxTranscriptionConfig):
            raise NotImplementedError("Soniox backend not implemented yet")
        else:
            raise TypeError("Unknown transcription backend")

    @dont_instrument
    async def transcribe_audio_chunk(self, input_audio_chunk: Subscribe[PcmAudioSamples]) -> None:
        """Process a chunk of audio for transcription."""
        self.stt.pushed_audio_seconds += len(input_audio_chunk) / self.config.input_audio_sampling_rate_hz

        while True:
            try:
                chunk = self.state.audio_queue.popleft()
                if await self.stt.push_audio_to_socket(chunk):
                    continue
                # Re-queue the chunk if we are unable to push currently
                self.state.audio_queue.appendleft(chunk)
                break
            except IndexError:
                break

        if await self.stt.push_audio_to_socket(input_audio_chunk):
            return
        # Queue the audio chunk for later processing if we are unable to push currently
        self.state.audio_queue.append(input_audio_chunk)

    async def update_character_id(self, new_character_id: Subscribe[str]) -> None:
        """Update the active character ID for transcript metadata."""
        self.state.character_id = new_character_id

    @dont_instrument
    async def keep_alive(self, keep_alive_interval: Timer) -> None:
        del keep_alive_interval
        await self.stt.keep_alive()

    async def on_stop(self) -> None:
        """Called when the task is being stopped.

        This shuts down the speech-to-text connection.
        """
        await self.stt.stop()
