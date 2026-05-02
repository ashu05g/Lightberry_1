"""Common message types."""

import dataclasses
import datetime
import enum
from typing import TYPE_CHECKING, Protocol

from brains_server.utils.data_types import ImageDataHWC, PcmAudioSamples

if TYPE_CHECKING:
    from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam


class HasTranscriptMetadata(Protocol):
    """Protocol for use in type signatures that look up transcripts."""

    @property
    def metadata(self) -> TranscriptMetadata: ...


@dataclasses.dataclass(frozen=True)
class TranscriptMetadata:
    """Metadata about the transcript that originated this output."""

    #: Utterance start_time_s identifying the input that originated this output.
    correlation_key: float
    #: The start time of the transcript.
    transcript_start_time_s: float
    #: The end time of the transcript.
    transcript_end_time_s: float
    #: Character ID active when this transcript was produced.
    character_id: str

    def is_newer_than(self, other: TranscriptMetadata) -> bool:
        """Whether this transcript is newer than another transcript.

        The transcript is newer if it starts after the other transcript starts, or in the case when they have the same
        start time, if it ends after the other transcript ends.

        Args:
            other: The other transcript to compare against.

        Returns:
            Whether this transcript is newer than the other transcript.
        """
        return (
            self.transcript_start_time_s > other.transcript_start_time_s
            or self.transcript_end_time_s >= other.transcript_end_time_s
        )


@dataclasses.dataclass(frozen=True)
class OutputSourceMetadata(TranscriptMetadata):
    """Metadata about what source of data an output was generated from."""

    #: The character ID used to generate the output.
    character_id: str
    #: The scene state at the time the output was generated.
    scene_state: TextualSceneState
    #: Proposed conversation history entries from this turn.
    staged_history: list[ChatCompletionMessageParam]


@dataclasses.dataclass(frozen=True)
class AudioSourceMetadata(OutputSourceMetadata):
    """Metadata about what source of data an audio output was generated from."""

    #: The content of the first sentence.
    #: This is populated only in the follow-up speech which is all processed together.
    first_sentence_content: str | None

    @property
    def is_first_sentence(self) -> bool:
        """Whether this is the first sentence of the output."""
        return self.first_sentence_content is None


@dataclasses.dataclass
class Transcript:
    """A transcribed utterance with timing information."""

    #: Metadata for this transcript used to correlate downstream outputs.
    metadata: TranscriptMetadata
    #: The transcribed text
    text: str
    #: Accumulated text that we have heard but chosen not to respond to.
    background_text: str = ""
    #: Whether this transcript is an interim (partial/debounced) result.
    #: Interim transcripts contain the full current utterance including prepended finals.
    is_interim: bool = False
    #: SmartTurn completeness probability (None if not evaluated).
    completeness: float | None = None
    #: Silence duration in seconds before this utterance (None if unknown).
    gap_before_s: float | None = None


@dataclasses.dataclass
class TimestampedImage:
    """An image message."""

    #: The image data
    image: ImageDataHWC
    #: The timestamp of the image in nanoseconds, from the robot's clock.
    timestamp_ns: int
    #: Wall-clock time (seconds) when the server received this image.
    #: This is in the IO-loop's time domain. Set by the session on publish.
    reception_timestamp_s: float = 0.0


@dataclasses.dataclass
class ActionResult:
    """Result of an action request."""

    #: The ID of the tool invocation that triggered the action request
    invocation_id: str
    #: The content of the result
    content: str
    #: Whether the tool call was successful
    success: bool


@dataclasses.dataclass
class ActionRequest:
    """An action request."""

    #: The ID of the tool invocation that triggered this action request
    invocation_id: str
    #: The action to perform in natural language.
    instruction: str


@dataclasses.dataclass
class RobotVoiceOutput:
    """Robot voice output data."""

    #: Output source metadata.
    metadata: AudioSourceMetadata
    #: Start of utterance timestamp in seconds.
    #: This is in the IO-loop's time domain.
    input_start_timestamp_s: float
    #: End of utterance timestamp in seconds.
    #: This is in the IO-loop's time domain.
    input_end_timestamp_s: float
    #: The sentence chunk being sent to speech-to-text to generate output audio.
    chunk_to_output: str
    #: The accumulated text of the response so far. It ends with the current chunk.
    full_accumulated_text: str
    #: Language code (ISO 639-1)
    #: See https://en.wikipedia.org/wiki/List_of_ISO_639-1_codes
    language: str = "en"


@dataclasses.dataclass
class VerbalResponseDoneMessage:
    """Message sent when a verbal response generation is complete."""

    #: Output source metadata.
    metadata: OutputSourceMetadata
    #: Whether the generated response includes multiple spoken sentences.
    has_multiple_sentences: bool
    #: The verbal response that was spoken to the user.
    verbal_response: str
    #: The requested action.
    action_request: ActionRequest | None
    #: The character ID to apply if this response is selected by output gating.
    new_character_id: str | None = None


@dataclasses.dataclass(frozen=True)
class GazeEngagementState:
    """Structured summary of nearby gaze engagement."""

    #: Number of nearby people detected in front of the robot.
    nearby_people_count: int = 0
    #: Number of nearby people with enough head-pose data to estimate gaze.
    nearby_people_with_gaze_data_count: int = 0
    #: Number of nearby people estimated to be looking at the robot.
    nearby_people_looking_at_robot_count: int = 0

    @property
    def any_person_looking_at_robot(self) -> bool:
        """Return whether any nearby person appears to be looking at the robot."""
        return self.nearby_people_looking_at_robot_count > 0


@dataclasses.dataclass(frozen=True)
class TextualSceneState:
    """Human-readable description of the robot's current scene state."""

    #: The current date, including day of week.
    current_date: datetime.date | None = None
    #: The description of the robot's current battery level.
    battery_level: str = ""
    #: The description of the robot's current mode.
    robot_mode: str = ""
    #: The description of nearby people.
    nearby_people: str = ""

    def changes(self, original: TextualSceneState) -> str:
        """Format the scene state as a multi-line string of changes from another state.

        Args:
            original: The original scene state to compare against.

        Returns:
            A multi-line string describing the changes.
        """
        parts: list[str] = []
        if self.current_date is not None and self.current_date != original.current_date:
            parts.append(
                f"The current date is {self.current_date:%A}, {self.current_date:%B} {self.current_date.day}, {self.current_date:%Y}."
            )
        if self.robot_mode != original.robot_mode:
            parts.append(f"{self.robot_mode}.")
        if self.battery_level != original.battery_level:
            parts.append(f"{self.battery_level}.")
        if self.nearby_people != original.nearby_people:
            parts.append(f"{self.nearby_people}.")
        return "\n".join(parts)


@dataclasses.dataclass
class AudioChunkMessage:
    """Audio chunk with output source metadata."""

    #: Output source metadata.
    metadata: AudioSourceMetadata
    #: The audio data.
    audio_data: PcmAudioSamples
    #: Sampling rate of `audio_data` in Hz.
    sample_rate_hz: int
    #: Whether this is the final audio chunk of the stream.
    #: This may be set twice for the same `OutputSourceMetadata` - once when the last chunk of the first sentence is
    # received (see `metadata.is_first_sentence` attribute), and again when the last chunk of the rest of the output
    # is received.
    is_final_chunk: bool
    #: The substring of the spoken text whose end times fall inside this audio chunk.
    text: str = ""

    @property
    def duration_s(self) -> float:
        """The duration of this chunk in seconds."""
        return len(self.audio_data) / self.sample_rate_hz


class ResponseAction(enum.StrEnum):
    """Public response vocabulary for the verbal response decider."""

    RESPOND = "respond"
    BEING_INTERRUPTED = "being_interrupted"
