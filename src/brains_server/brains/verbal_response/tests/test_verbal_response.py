"""Unit tests for verbal response generation."""

import asyncio
import dataclasses
from unittest.mock import AsyncMock, MagicMock

import pytest

from brains_server.brains.message_types import (
    RobotVoiceOutput,
    Transcript,
    TranscriptMetadata,
    VerbalResponseDoneMessage,
)
from brains_server.brains.pipeline_configuration import CharacterInfo
from brains_server.brains.test_utilities.mock_context import (  # noqa: F401
    mock_character,
    mock_session_id,
    mock_visual_scene_summary_cache,
)
from brains_server.brains.verbal_response import VerbalResponseTask, VerbalResponseTaskConfig
from brains_server.brains.verbal_response.tools import (
    GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME,
)
from brains_server.external_services.exa import ExaConfig, ExaWebSearchService
from brains_server.external_services.openai import OpenAiConfig
from brains_server.external_services.test_utilities.mock_openai import (
    create_content_chunk,
    create_stop_chunk,
    create_tool_call_chunk,
    create_tool_calls_stop_chunk,
    mock_streaming_response,
)
from brains_server.task_system.test_utilities import RecordingChannel, RecordingPublisher


@dataclasses.dataclass
class MockChannels:
    """Mock publishers for channels."""

    response_channel: RecordingChannel[RobotVoiceOutput]
    verbal_response_done_channel: RecordingChannel[VerbalResponseDoneMessage]
    character_channel: RecordingChannel[str]
    face_registered_channel: RecordingChannel[str]
    response_publisher: RecordingPublisher[RobotVoiceOutput]
    verbal_response_done_publisher: RecordingPublisher[VerbalResponseDoneMessage]
    character_publisher: RecordingPublisher[str]
    face_registered_publisher: RecordingPublisher[str]


@pytest.fixture
def mock_channels() -> MockChannels:
    """Create mock channels for testing."""
    response_channel = RecordingChannel[RobotVoiceOutput]()
    verbal_response_done_channel = RecordingChannel[VerbalResponseDoneMessage]()
    character_channel = RecordingChannel[str]()
    face_registered_channel = RecordingChannel[str]()
    return MockChannels(
        response_channel=response_channel,
        verbal_response_done_channel=verbal_response_done_channel,
        character_channel=character_channel,
        face_registered_channel=face_registered_channel,
        response_publisher=RecordingPublisher(response_channel),
        verbal_response_done_publisher=RecordingPublisher(verbal_response_done_channel),
        character_publisher=RecordingPublisher(character_channel),
        face_registered_publisher=RecordingPublisher(face_registered_channel),
    )


@pytest.fixture
def task_config() -> VerbalResponseTaskConfig:
    """Create task configuration."""
    return VerbalResponseTaskConfig(
        llm_config=OpenAiConfig(api_key="test-key", base_url="https://test.openai.com/v1"),
        tool_descriptions=[],
        model="test-model",
        multimodal=True,
        exa_config=ExaConfig(api_key="test-exa-key"),
    )


@pytest.fixture
def verbal_response_task(task_config: VerbalResponseTaskConfig) -> VerbalResponseTask:
    """Create and set up a VerbalResponseTask for testing."""
    task = VerbalResponseTask("test-verbal-response", task_config)
    task._telemetry_attributes = {}
    task._token_counter = MagicMock()
    task._openai_client = MagicMock()
    task._face_registration_service = None
    task._web_search_service = ExaWebSearchService(task_config.exa_config)
    task.motor_cortex_capabilities_summary = "The motor cortex gives you the ability to wave."
    return task


async def _generate(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    transcript_text: str = "Hello, can you wave at me?",
    start_time_s: float = 1.0,
    end_time_s: float = 2.0,
) -> None:
    await verbal_response_task.generate_verbal_response(
        verbal_input=Transcript(
            metadata=TranscriptMetadata(
                correlation_key=start_time_s,
                transcript_start_time_s=start_time_s,
                transcript_end_time_s=end_time_s,
                character_id="test-character",
            ),
            text=transcript_text,
        ),
        latest_image=None,
        latest_aligned=None,
        latest_track_identities=None,
        response=mock_channels.response_publisher,
        verbal_response_done=mock_channels.verbal_response_done_publisher,
        face_registered=mock_channels.face_registered_publisher,
    )
    await asyncio.sleep(0)


@pytest.mark.parametrize(
    "verbal_chunks",
    [
        ["This is a long enough sentence that it gets chunked out."],
        ["This is a long enough sentence that it gets chunked out. "],
        ["This is a long enough sentence that it gets chunked out.\n"],
        ["This is a long enough sentence that it gets chunked out.", "Here is another sentence."],
        [
            "This is a long enough sentence that it gets chunked out.",
            "Here is another sentence. It also ends with a period.",
        ],
    ],
)
async def test_generate_verbal_response_emits_chunks(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
    verbal_chunks: list[str],
) -> None:
    """Streaming text emits sentence chunks."""
    response_text = " ".join(verbal_chunks)
    chunks = [create_content_chunk(char) for char in response_text]
    chunks.append(create_stop_chunk())

    verbal_response_task._openai_client.chat.completions.create = AsyncMock(  # type: ignore[invalid-assignment]
        return_value=mock_streaming_response(chunks)
    )

    await _generate(verbal_response_task, mock_channels)

    assert len(mock_channels.verbal_response_done_channel.captured_data) == 1
    assert mock_channels.verbal_response_done_channel.captured_data[0].has_multiple_sentences == (
        len(verbal_chunks) > 1
    )

    assert len(mock_channels.response_channel.captured_data) == len(verbal_chunks)
    for index, chunk in enumerate(verbal_chunks):
        assert mock_channels.response_channel.captured_data[index].chunk_to_output == chunk.strip()
        assert (
            mock_channels.response_channel.captured_data[index].full_accumulated_text
            == " ".join(verbal_chunks[: index + 1]).strip()
        )


async def test_generate_verbal_response_preserves_leading_audio_tags_per_chunk(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Leading audio tags are repeated across emitted speech chunks."""
    response_text = "[excited] Hello. How are you?"
    chunks = [create_content_chunk(char) for char in response_text]
    chunks.append(create_stop_chunk())
    verbal_response_task._openai_client.chat.completions.create = AsyncMock(  # type: ignore[invalid-assignment]
        return_value=mock_streaming_response(chunks)
    )

    await _generate(verbal_response_task, mock_channels)

    assert [chunk.chunk_to_output for chunk in mock_channels.response_channel.captured_data] == [
        "[excited] Hello.",
        "[excited] How are you?",
    ]


async def test_generate_verbal_response_prompt_format(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Prompt payload includes only text when no image is present."""
    completion_mock = AsyncMock(
        return_value=mock_streaming_response(
            [*(create_content_chunk(char) for char in "Hello, World!"), create_stop_chunk()]
        )
    )
    verbal_response_task._openai_client.chat.completions.create = completion_mock  # type: ignore[invalid-assignment]

    await _generate(verbal_response_task, mock_channels, transcript_text="Hello, robot.")

    completion_mock.assert_awaited_once()
    assert completion_mock.await_args is not None
    messages = completion_mock.await_args.kwargs["messages"]
    assert len(messages) == 2
    assert messages[-1]["role"] == "user"
    content = messages[-1]["content"]
    assert isinstance(content, list)
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert "# World state" in content[0]["text"]
    assert "# User Input" in content[0]["text"]


@pytest.mark.parametrize(
    "verbal_chunks",
    [
        ["This is a long enough sentence that it gets chunked out."],
        ["This is a long enough sentence that it gets chunked out.", "Here is another sentence."],
        [
            "This is a long enough sentence that it gets chunked out.",
            "Here is another sentence. It also ends with a period.",
        ],
    ],
)
async def test_actions_section_emits_action_request(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
    verbal_chunks: list[str],
) -> None:
    """Action-section content is forwarded as one ActionRequest."""
    response_text = " ".join(verbal_chunks) + "\n\n# Actions\nWave your hand."
    chunks = [*(create_content_chunk(char) for char in response_text), create_stop_chunk()]
    verbal_response_task._openai_client.chat.completions.create = AsyncMock(  # type: ignore[invalid-assignment]
        return_value=mock_streaming_response(chunks)
    )

    await _generate(verbal_response_task, mock_channels)
    await asyncio.sleep(0)

    assert len(mock_channels.response_channel.captured_data) == len(verbal_chunks)
    assert [chunk.chunk_to_output for chunk in mock_channels.response_channel.captured_data] == verbal_chunks
    assert len(mock_channels.verbal_response_done_channel.captured_data) == 1
    assert mock_channels.verbal_response_done_channel.captured_data[0].action_request
    assert mock_channels.verbal_response_done_channel.captured_data[0].action_request.instruction == "Wave your hand."


async def test_get_camera_image_tool_without_summary_uses_fallback(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Get-camera tool uses fallback text when cache has no summary."""
    tool_call_response = mock_streaming_response(
        [
            create_tool_call_chunk("call_1", GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME),
            create_tool_calls_stop_chunk(),
        ]
    )
    text_response = mock_streaming_response(
        [
            *(create_content_chunk(char) for char in "I cannot see anything right now."),
            create_stop_chunk(),
        ]
    )
    completion_mock = AsyncMock(side_effect=[tool_call_response, text_response])
    verbal_response_task._openai_client.chat.completions.create = completion_mock  # type: ignore[invalid-assignment]

    await _generate(verbal_response_task, mock_channels, transcript_text="What do you see?")

    assert completion_mock.await_count == 2
    # user + character(tool call) + tool message + character(text)
    first_verbal_response_done = mock_channels.verbal_response_done_channel.captured_data[0]
    await verbal_response_task.handle_gate_acceptance(first_verbal_response_done)
    tool_message = verbal_response_task.state.conversation_history[2]
    assert tool_message["role"] == "tool"
    assert tool_message["content"][0]["text"] == "You cannot see out of the camera."  # type: ignore[index]


async def test_get_camera_image_tool_with_cached_summary(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Get-camera tool uses cached summary and cache entry is cleared."""
    future: asyncio.Future[str] = asyncio.Future()
    future.set_result("A person waving at the camera.")
    mock_visual_scene_summary_cache[2.0] = future

    tool_call_response = mock_streaming_response(
        [
            create_tool_call_chunk("call_1", GET_CAMERA_IMAGE_SUMMARY_TOOL_NAME),
            create_tool_calls_stop_chunk(),
        ]
    )
    text_response = mock_streaming_response(
        [
            *(create_content_chunk(char) for char in "I see a person waving!"),
            create_stop_chunk(),
        ]
    )
    completion_mock = AsyncMock(side_effect=[tool_call_response, text_response])
    verbal_response_task._openai_client.chat.completions.create = completion_mock  # type: ignore[invalid-assignment]

    await _generate(verbal_response_task, mock_channels, transcript_text="What do you see?")

    first_verbal_response_done = mock_channels.verbal_response_done_channel.captured_data[0]
    await verbal_response_task.handle_gate_acceptance(first_verbal_response_done)
    tool_message = verbal_response_task.state.conversation_history[2]
    assert tool_message["role"] == "tool"
    assert tool_message["content"][0]["text"] == "A person waving at the camera."  # type: ignore[index]
    assert len(mock_visual_scene_summary_cache) == 0


async def test_handle_gate_acceptance_commits_staged_history(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Acceptance commits staged messages and clears accumulated context."""
    verbal_response_task.state.accumulated_context.extend(["earlier utterance"])
    chunks = [*(create_content_chunk(char) for char in "Hello there!"), create_stop_chunk()]
    verbal_response_task._openai_client.chat.completions.create = AsyncMock(  # type: ignore[invalid-assignment]
        return_value=mock_streaming_response(chunks)
    )

    await _generate(verbal_response_task, mock_channels, transcript_text="Hey robot")
    assert verbal_response_task.state.conversation_history == []
    first_verbal_response_done = mock_channels.verbal_response_done_channel.captured_data[0]
    await verbal_response_task.handle_gate_acceptance(first_verbal_response_done)

    assert verbal_response_task.state.accumulated_context == []
    assert len(verbal_response_task.state.conversation_history) == 2
    assert verbal_response_task.state.conversation_history[0]["role"] == "user"
    assert verbal_response_task.state.conversation_history[1]["role"] == "assistant"


async def test_accumulated_context_appears_in_prompt(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Accumulated context appears in the user prompt as Background."""
    verbal_response_task.state.accumulated_context.extend(["Hey robot", "can you help me"])
    completion_mock = AsyncMock(
        return_value=mock_streaming_response([*(create_content_chunk(c) for c in "Sure!"), create_stop_chunk()])
    )
    verbal_response_task._openai_client.chat.completions.create = completion_mock  # type: ignore[invalid-assignment]

    await _generate(verbal_response_task, mock_channels, transcript_text="with something?")

    assert completion_mock.await_args is not None
    messages = completion_mock.await_args.kwargs["messages"]
    user_message = messages[-1]
    text_content = user_message["content"][0]["text"]
    assert "# Background" in text_content
    assert '"Hey robot"' in text_content
    assert '"can you help me"' in text_content
    assert "# User Input" in text_content


async def test_empty_accumulated_context_no_background_section(
    verbal_response_task: VerbalResponseTask,
    mock_channels: MockChannels,
    mock_character: CharacterInfo,  # noqa: F811
    mock_session_id: str,  # noqa: F811
    mock_visual_scene_summary_cache: dict,  # noqa: F811
) -> None:
    """Empty accumulated context omits the Background section."""
    completion_mock = AsyncMock(
        return_value=mock_streaming_response([*(create_content_chunk(c) for c in "Hello!"), create_stop_chunk()])
    )
    verbal_response_task._openai_client.chat.completions.create = completion_mock  # type: ignore[invalid-assignment]

    await _generate(verbal_response_task, mock_channels, transcript_text="Hello robot")

    assert completion_mock.await_args is not None
    messages = completion_mock.await_args.kwargs["messages"]
    user_message = messages[-1]
    text_content = user_message["content"][0]["text"]
    assert "# Background" not in text_content
