"""Test utilities for context providers."""

from collections.abc import Generator
from unittest.mock import patch

import pytest

from brains_server.brains.pipeline_configuration import CharacterInfo, VoiceInfo
from brains_server.brains.shared_context import (
    Characters,
    RobotSpeakingWindows,
    SessionId,
    VisualSceneSummaryCache,
)
from brains_server.utils.speech_segments import SpeechSegments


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
def mock_session_id() -> Generator[str]:
    """Mock SessionId.get to return a fixed session ID."""
    session_id = "00000000-0000-00d0-0000-900000000021"
    with patch.object(SessionId, "get", return_value=session_id):
        yield session_id


@pytest.fixture
def mock_visual_scene_summary_cache() -> Generator[dict]:
    """Mock VisualSceneSummaryCache.get to return an empty dict."""
    cache: dict = {}
    with patch.object(VisualSceneSummaryCache, "get", return_value=cache):
        yield cache


@pytest.fixture
def mock_robot_speaking_windows() -> Generator[SpeechSegments]:
    """Mock `RobotSpeakingWindows.get` to return a shared `SpeechSegments` instance.

    Yields the instance so tests can stage state, e.g.:
        mock_robot_speaking_windows.open(0.0)  # robot is currently speaking
    """
    segments = SpeechSegments(max_segments=3)
    with patch.object(RobotSpeakingWindows, "get", return_value=segments):
        yield segments
