import sys
from pathlib import Path

import numpy as np
import pytest
from onnx.reference import ReferenceEvaluator
from transformers import WhisperFeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessors import build_whisper_feature_extractor_head_onnx_model

CHUNK_SECONDS = 8
SAMPLE_RATE_48KHZ = 48_000
SAMPLE_RATE_16KHZ = 16_000
INPUT_PCM_SAMPLES_48KHZ = CHUNK_SECONDS * SAMPLE_RATE_48KHZ
INPUT_PCM_SAMPLES_16KHZ = CHUNK_SECONDS * SAMPLE_RATE_16KHZ


def _build_pcm_input(case: str) -> np.ndarray:
    if case == "silence":
        waveform = np.zeros(INPUT_PCM_SAMPLES_48KHZ, dtype=np.float32)
    elif case == "speech_like":
        time_values = np.arange(INPUT_PCM_SAMPLES_48KHZ, dtype=np.float32) / SAMPLE_RATE_48KHZ
        waveform = (
            0.22 * np.sin(2.0 * np.pi * 170.0 * time_values)
            + 0.17 * np.sin(2.0 * np.pi * 510.0 * time_values)
            + 0.11 * np.sin(2.0 * np.pi * 1030.0 * time_values)
        )
    else:
        time_values = np.arange(INPUT_PCM_SAMPLES_48KHZ, dtype=np.float32) / SAMPLE_RATE_48KHZ
        waveform = np.sign(np.sin(2.0 * np.pi * 440.0 * time_values)) * 0.95

    pcm = np.clip(np.round(waveform * 32767.0), -32768, 32767).astype(np.int16)
    return pcm.reshape(1, -1)


@pytest.mark.parametrize("case", ["silence", "speech_like", "clipped"])
def test_whisper_head_matches_transformers(case: str) -> None:
    preprocessor_model = build_whisper_feature_extractor_head_onnx_model()
    evaluator = ReferenceEvaluator(preprocessor_model)
    whisper_feature_extractor = WhisperFeatureExtractor(chunk_length=CHUNK_SECONDS)
    input_pcm = _build_pcm_input(case)

    actual_features = evaluator.run(["input_features"], {"pcm": input_pcm})[0]
    downsampled = (input_pcm[:, ::3].astype(np.float32) / 32767.0).reshape(INPUT_PCM_SAMPLES_16KHZ)
    expected_features = whisper_feature_extractor(
        downsampled,
        sampling_rate=SAMPLE_RATE_16KHZ,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=INPUT_PCM_SAMPLES_16KHZ,
    ).input_features.astype(np.float32)

    assert actual_features.shape == (1, 80, 800)
    assert np.isfinite(actual_features).all()
    np.testing.assert_allclose(actual_features, expected_features, rtol=2e-2, atol=2e-2)
