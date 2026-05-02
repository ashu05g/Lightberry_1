import numpy as np
import pytest

from brains_server.utils.audio_chunker import AudioChunker


def test_audio_chunker_rejects_invalid_chunk_size() -> None:
    with pytest.raises(ValueError, match="chunk_size must be > 0"):
        AudioChunker(chunk_size=0)

    with pytest.raises(ValueError, match="chunk_size must be > 0"):
        AudioChunker(chunk_size=-1)


def test_audio_chunker_rejects_non_1d() -> None:
    chunker = AudioChunker(chunk_size=4)
    with pytest.raises(ValueError, match="audio must be a 1D numpy array"):
        list(chunker.add_audio(np.zeros((2, 2), dtype=np.int16)))


@pytest.mark.parametrize(
    ("chunk_size", "inputs", "expected_chunks", "expected_flush"),
    [
        (4, [[1, 2], [3, 4, 5]], [[1, 2, 3, 4]], [5]),
        (3, [[1, 2, 3, 4, 5, 6, 7, 8]], [[1, 2, 3], [4, 5, 6]], [7, 8]),
        (5, [[1, 2, 3, 4, 5]], [[1, 2, 3, 4, 5]], []),
        (5, [[1, 2, 3, 4], [5]], [[1, 2, 3, 4, 5]], []),
        (2, [[], [1], [], [2, 3], [4]], [[1, 2], [3, 4]], []),
    ],
)
def test_audio_chunker_emits_fixed_size_chunks_and_flushes_remainder(
    chunk_size: int, inputs: list[list[int]], expected_chunks: list[list[int]], expected_flush: list[int]
) -> None:
    chunker = AudioChunker(chunk_size=chunk_size)

    chunks: list[list[int]] = []
    for input_list in inputs:
        audio = np.array(input_list, dtype=np.int16)
        chunks.extend(chunk.tolist() for chunk in chunker.add_audio(audio))

    assert chunks == expected_chunks
    assert chunker.flush().tolist() == expected_flush
    assert chunker.flush().tolist() == []
