"""Unit tests for VerbalResponseDeciderBrain."""

import asyncio
import contextlib
import json
from collections.abc import Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from brains_server.brains.message_types import GazeEngagementState, ResponseAction, Transcript, TranscriptMetadata
from brains_server.brains.pipeline_configuration import CharacterInfo, VoiceInfo
from brains_server.brains.shared_context import Characters, RobotSpeakingWindows
from brains_server.brains.verbal_response_decider import (
    ResponseDecisionMessage,
    VerbalResponseDeciderBrain,
    VerbalResponseDeciderBrainConfig,
)
from brains_server.external_services.openai import OpenAiConfig
from brains_server.task_system.test_utilities import RecordingChannel, RecordingPublisher
from brains_server.utils.speech_segments import SpeechSegments


def _make_chat_completion(content: str) -> MagicMock:
    """Create a mock ChatCompletion with the given text content."""
    message = MagicMock()
    message.content = content
    message.tool_calls = None
    choice = MagicMock()
    choice.message = message
    completion = MagicMock()
    completion.choices = [choice]
    completion.usage = MagicMock()
    return completion


def _make_score_payload(score: int, reasoning: str = "test") -> str:
    return json.dumps({"reasoning": reasoning, "score": score})


def _make_transcript(text: str, start_time_s: float = 1.0, end_time_s: float = 2.0) -> Transcript:
    return Transcript(
        metadata=TranscriptMetadata(
            correlation_key=start_time_s,
            transcript_start_time_s=start_time_s,
            transcript_end_time_s=end_time_s,
            character_id="test-character",
        ),
        text=text,
    )


@pytest.fixture
def mock_character() -> Generator[CharacterInfo]:
    """Use a test character."""
    character_info = CharacterInfo(
        name="TestBot",
        description="A test robot character",
        voice=VoiceInfo(provider_name="test", voice_id="test-voice", model=None, voice_speed=1.0),
        system_prompt="You are a helpful test robot.",
        variables={},
    )
    personalities = {"test-character": character_info}
    with (
        patch.object(Characters, "get", return_value=personalities),
        patch.object(Characters, "get_character", return_value=character_info),
    ):
        yield character_info


@pytest.fixture
def mock_robot_speaking_windows() -> Generator[SpeechSegments]:
    """Mock `RobotSpeakingWindows.get` with a shared `SpeechSegments` instance."""
    segments = SpeechSegments(max_segments=3)
    with patch.object(RobotSpeakingWindows, "get", return_value=segments):
        yield segments


@pytest.fixture
async def task(
    mock_character: CharacterInfo, mock_robot_speaking_windows: SpeechSegments
) -> VerbalResponseDeciderBrain:
    brain = VerbalResponseDeciderBrain(
        "test-decider",
        VerbalResponseDeciderBrainConfig(
            llm_config=OpenAiConfig(api_key="test-key", base_url="https://test.openai.com/v1"),
            model="test-model",
            output_audio_sampling_rate_hz=24000,
            multi_fire_query_count=1,
            wait_min_s=0.0,
            wait_max_s=0.0,
        ),
    )
    await brain.on_start()
    return brain


@pytest.fixture
def publisher() -> tuple[RecordingChannel[ResponseDecisionMessage], RecordingPublisher[ResponseDecisionMessage]]:
    """Create a recording publisher for the response_decided output."""
    channel = RecordingChannel[ResponseDecisionMessage]()
    return channel, RecordingPublisher(channel)


async def _call_process_transcript(
    task: VerbalResponseDeciderBrain,
    publisher: RecordingPublisher[ResponseDecisionMessage],
    transcript: Transcript,
    decision_content: str,
    gaze_engagement: GazeEngagementState | None = None,
) -> None:
    """Helper to call process_transcript with a mocked LLM response."""
    completion = _make_chat_completion(decision_content)
    with patch(
        "brains_server.brains.verbal_response_decider.call_and_race_coroutines", new_callable=AsyncMock
    ) as mock_race:
        mock_race.return_value = completion
        await task.process_transcript(
            verbal_input=transcript,
            gaze_engagement=gaze_engagement,
            response_decided=publisher,
        )
        if task._pending_retry_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task._pending_retry_task


async def test_high_score_publishes_respond(
    task: VerbalResponseDeciderBrain,
    publisher: tuple[RecordingChannel[ResponseDecisionMessage], RecordingPublisher[ResponseDecisionMessage]],
) -> None:
    """Score above upper_threshold publishes a RESPOND decision."""
    channel, pub = publisher

    await _call_process_transcript(task, pub, _make_transcript("hey robot"), _make_score_payload(9))

    assert len(channel.captured_data) == 1
    assert channel.captured_data[0].action is ResponseAction.RESPOND


async def test_low_score_records_chatter_without_publishing(
    task: VerbalResponseDeciderBrain,
    publisher: tuple[RecordingChannel[ResponseDecisionMessage], RecordingPublisher[ResponseDecisionMessage]],
) -> None:
    """Score below lower_threshold records chatter and does not publish."""
    channel, pub = publisher

    await _call_process_transcript(task, pub, _make_transcript("random background noise"), _make_score_payload(1))

    assert len(task.state.ignored_chatter) == 1
    assert task.state.ignored_chatter[0].text == "random background noise"
    assert len(channel.captured_data) == 0


async def test_substantial_overlap_with_robot_speech_publishes_being_interrupted(
    task: VerbalResponseDeciderBrain,
    publisher: tuple[RecordingChannel[ResponseDecisionMessage], RecordingPublisher[ResponseDecisionMessage]],
    mock_robot_speaking_windows: SpeechSegments,
) -> None:
    """A transcript that overlaps the robot's speech for >= min_overlap_for_interruption_s yields the floor."""
    channel, pub = publisher
    mock_robot_speaking_windows.open(0.0)

    await _call_process_transcript(
        task, pub, _make_transcript("stop, wait", start_time_s=1.0, end_time_s=2.0), _make_score_payload(9)
    )

    assert channel.captured_data[0].action is ResponseAction.BEING_INTERRUPTED


async def test_brief_overlap_with_robot_speech_does_not_interrupt(
    task: VerbalResponseDeciderBrain,
    publisher: tuple[RecordingChannel[ResponseDecisionMessage], RecordingPublisher[ResponseDecisionMessage]],
    mock_robot_speaking_windows: SpeechSegments,
) -> None:
    """A tail-end overlap below min_overlap_for_interruption_s should not trigger BEING_INTERRUPTED."""
    channel, pub = publisher
    mock_robot_speaking_windows.open(0.0)
    mock_robot_speaking_windows.close(1.1)

    await _call_process_transcript(
        task, pub, _make_transcript("hey robot", start_time_s=1.0, end_time_s=2.0), _make_score_payload(9)
    )

    assert len(channel.captured_data) == 1
    assert channel.captured_data[0].action is ResponseAction.RESPOND


def test_parse_score_clamps_to_range(task: VerbalResponseDeciderBrain) -> None:
    assert task._parse_score('{"reasoning": "r", "score": 5}').score == 5
    assert task._parse_score('{"reasoning": "r", "score": 15}').score == 9
    assert task._parse_score('{"reasoning": "r", "score": -3}').score == 0
    assert task._parse_score("not json").score == 0
