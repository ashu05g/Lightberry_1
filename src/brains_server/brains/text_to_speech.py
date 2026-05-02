import base64
import collections
import datetime
import os
from collections.abc import AsyncGenerator
from typing import Final, Literal

import elevenlabs.types.voice_settings
import numpy as np
from elevenlabs import AsyncElevenLabs
from elevenlabs.types.character_alignment_response_model import CharacterAlignmentResponseModel
from opentelemetry import trace
from pydantic import BaseModel, Field

from brains_server.brains.message_types import AudioChunkMessage, RobotVoiceOutput
from brains_server.brains.shared_context import Characters
from brains_server.external_services.open_telemetry import TokenCounter, genai_attributes
from brains_server.task_system.task import Publisher, Subscribe, Task, TaskConfig
from brains_server.utils.audio_chunker import AudioChunker
from brains_server.utils.data_types import PcmAudioSamples
from brains_server.utils.elevenlabs_audio_tags import strip_audio_tags

#: Models whose TTS engine natively understands audio tags (e.g. [whisper], [pause]).
_AUDIO_TAG_MODELS = frozenset({"eleven_v3"})
_DEFAULT_TTS_MODEL: Final[ElevenLabsModel] = "eleven_flash_v2_5"
type ElevenLabsModel = Literal["eleven_v3", "eleven_multilingual_v2", "eleven_turbo_v2_5", "eleven_flash_v2_5"]


class ElevenLabsGenerationConfig(BaseModel):
    """Configuration for the ElevenLabs voice generation backend."""

    #: API key for ElevenLabs service
    api_key: str = Field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))
    #: Discriminant type
    backend: Literal["elevenlabs"] = "elevenlabs"


class TextToSpeechTaskConfig(TaskConfig):
    """Configuration for the `TextToSpeechTask`."""

    #: The configuration for the voice generation backend
    backend: ElevenLabsGenerationConfig = Field(discriminator="backend")
    #: Sampling rate of generated audio
    output_audio_sampling_rate_hz: int
    #: The gap between text chunks to consider them continuous.
    continuous_text_gap: datetime.timedelta = datetime.timedelta(seconds=1)
    #: The amount of audio to buffer on the client side.
    target_buffered_audio_amount: datetime.timedelta = datetime.timedelta(seconds=0.2)


class TextToSpeechTask(Task):
    """Produce voice audio from text."""

    slog_channel = "tts"

    config: TextToSpeechTaskConfig

    async def on_start(self) -> None:
        """Set up function."""
        if isinstance(self.config.backend, ElevenLabsGenerationConfig):
            self.client = AsyncElevenLabs(api_key=self.config.backend.api_key)
            self._telemetry_attributes = genai_attributes("elevenlabs", "")
            self._token_counter = TokenCounter(self.meter, self._telemetry_attributes)
            self.voice_settings = elevenlabs.types.voice_settings.VoiceSettings(
                use_speaker_boost=True,
                similarity_boost=0.8,
                stability=0.8,
                style=0.0,
            )
        else:
            raise TypeError("Unknown voice generation backend")

    async def create_speech_elevenlabs(
        self,
        client: AsyncElevenLabs,
        output: RobotVoiceOutput,
    ) -> AsyncGenerator[tuple[PcmAudioSamples, CharacterAlignmentResponseModel | None]]:
        """Process a chunk output text for voice generation using the ElevenLabs backend.

        Yields:
            Tuples of `(audio_samples, alignment)`.
        """
        audio_length = datetime.timedelta()

        voice = Characters.get_character(output.metadata.character_id).voice
        voice_model = voice.model or _DEFAULT_TTS_MODEL
        base_settings = self.voice_settings.dict(exclude_unset=True)
        if voice_model in _AUDIO_TAG_MODELS:
            base_settings["stability"] = 0.5
        voice_settings = elevenlabs.types.voice_settings.VoiceSettings(speed=voice.voice_speed, **base_settings)
        text = (
            strip_audio_tags(output.chunk_to_output) if voice_model not in _AUDIO_TAG_MODELS else output.chunk_to_output
        )

        async for response in client.text_to_speech.stream_with_timestamps(
            voice_id=voice.voice_id,
            text=text,
            voice_settings=voice_settings,
            previous_text=output.metadata.first_sentence_content if voice_model != "eleven_v3" else None,
            model_id=voice_model,
            language_code=output.language,
            output_format=f"pcm_{self.config.output_audio_sampling_rate_hz}",
        ):
            buffer = np.frombuffer(base64.b64decode(response.audio_base_64), dtype=np.int16)
            audio_length += datetime.timedelta(seconds=len(buffer) / self.config.output_audio_sampling_rate_hz)
            yield buffer, response.alignment

    async def create_speech(
        self,
        input_text_chunk: Subscribe[RobotVoiceOutput],
        output_audio_chunk: Publisher[AudioChunkMessage],
    ) -> None:
        """Process a chunk of output text for voice generation.

        Trickles audio to the device to avoid accumulating a large buffer that cannot be cancelled.
        """
        current_span = trace.get_current_span()
        current_span.set_attribute("lightberry.text", input_text_chunk.chunk_to_output)

        audio_chunker = AudioChunker(chunk_size=self.config.output_audio_sampling_rate_hz // 100)  # 10 ms chunks

        match self.config.backend:
            case ElevenLabsGenerationConfig():
                # Characters not yet attributed to an output chunk, paired with their absolute end times (seconds
                # from the start of the generation).
                pending_characters: collections.deque[tuple[str, float]] = collections.deque()
                audio_offset_from_start_s = 0.0
                chunk: AudioChunkMessage | None = None
                async for audio_chunk, alignment in self.create_speech_elevenlabs(self.client, input_text_chunk):
                    if alignment is not None:
                        for character, end_time_s in zip(
                            alignment.characters, alignment.character_end_times_seconds, strict=True
                        ):
                            pending_characters.append((character, end_time_s))

                    for fixed_sized_chunk in audio_chunker.add_audio(audio_chunk):
                        audio_offset_from_start_s += len(fixed_sized_chunk) / self.config.output_audio_sampling_rate_hz
                        chunk_text_parts = []
                        while pending_characters and pending_characters[0][1] <= audio_offset_from_start_s:
                            chunk_text_parts.append(pending_characters.popleft()[0])

                        if chunk is not None:
                            # We let the publisher lag one chunk behind to ensure we know which chunk is the final chunk
                            await output_audio_chunk.publish(chunk)

                        chunk = AudioChunkMessage(
                            metadata=input_text_chunk.metadata,
                            audio_data=fixed_sized_chunk,
                            sample_rate_hz=self.config.output_audio_sampling_rate_hz,
                            is_final_chunk=False,
                            text="".join(chunk_text_parts),
                        )

                if chunk is None:
                    self.logger.error("No audio chunk was published from the ElevenLabs stream")
                    return

                # Flush any remaining audio as the final chunk. Any leftover characters are attributed to that chunk.
                trailing_text = "".join(character for character, _ in pending_characters)

                if len(remaining := audio_chunker.flush()) > 0:
                    await output_audio_chunk.publish(chunk)
                    await output_audio_chunk.publish(
                        AudioChunkMessage(
                            metadata=input_text_chunk.metadata,
                            audio_data=remaining,
                            sample_rate_hz=self.config.output_audio_sampling_rate_hz,
                            is_final_chunk=True,
                            text=trailing_text,
                        )
                    )
                else:
                    chunk.is_final_chunk = True
                    chunk.text += trailing_text
                    await output_audio_chunk.publish(chunk)
            case _:
                raise TypeError("Unknown voice generation backend")
