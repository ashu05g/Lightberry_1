"""Unit tests for voice activity detection edge behavior."""

from collections.abc import Sequence
from unittest.mock import AsyncMock

import numpy as np
import pytest

from brains_server.brains.voice_activity_detection_task import (
    VoiceActivityDetectionResult,
    VoiceActivityDetectionTask,
    VoiceActivityDetectionTaskConfig,
)
from brains_server.task_system.test_utilities import RecordingChannel, RecordingPublisher


def _make_task() -> VoiceActivityDetectionTask:
    """Create a VAD task with model execution mocked out."""
    task = VoiceActivityDetectionTask(
        "test-vad",
        VoiceActivityDetectionTaskConfig(speech_probability_threshold=0.5),
    )
    task.session = object()
    task.audio_input_name = "input"
    task.state_input_name = "state"
    task.probability_output_name = "probability"
    task.state_output_name = "state_out"
    task.input_context_size_samples = 2
    task.state.raw_context = np.zeros(task.input_context_size_samples, dtype=np.int16)
    task.state.recurrent_state = np.zeros((1, 1), dtype=np.float32)
    return task


async def _run_probabilities(
    task: VoiceActivityDetectionTask, probabilities: Sequence[float]
) -> list[VoiceActivityDetectionResult]:
    """Run model iterations and return published VAD results."""
    outputs = [
        [np.array([probability], dtype=np.float32), np.zeros((1, 1), dtype=np.float32)] for probability in probabilities
    ]
    task._run_session_async = AsyncMock(side_effect=outputs)  # type: ignore[method-assign]

    channel = RecordingChannel[VoiceActivityDetectionResult]()
    publisher = RecordingPublisher(channel)
    for _ in probabilities:
        await task._run_model(np.array([1, 2, 3, 4], dtype=np.int16), publisher)
    return channel.captured_data


@pytest.mark.parametrize(
    ("probabilities", "expected_is_speech", "expected_is_edge"),
    [
        ([0.8, 0.2, 0.2, 0.2], [True, False, False, False], [True, True, False, False]),
        ([0.2, 0.2, 0.2], [False, False, False], [False, False, False]),
        ([0.8, 0.2, 0.8, 0.2], [True, False, True, False], [True, True, True, True]),
    ],
)
async def test_vad_emits_edge_on_every_state_change(
    probabilities: list[float], expected_is_speech: list[bool], expected_is_edge: list[bool]
) -> None:
    """Emit a speech/non-speech edge immediately whenever the per-frame classification flips."""
    task = _make_task()

    results = await _run_probabilities(task, probabilities)

    assert [result.is_speech for result in results] == expected_is_speech
    assert [result.is_edge_timestamp_s is not None for result in results] == expected_is_edge


async def test_vad_edge_properties_match_direction() -> None:
    """Expose start/end edge direction helpers correctly."""
    task = _make_task()

    results = await _run_probabilities(task, [0.8, 0.2])

    assert [result.is_speech_start_edge for result in results] == [True, False]
    assert [result.is_speech_end_edge for result in results] == [False, True]
