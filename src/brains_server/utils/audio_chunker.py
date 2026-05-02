from collections.abc import Generator

import numpy as np

from brains_server.utils.data_types import PcmAudioSamples


class AudioChunker:
    """Divide audio into fixed-size chunks for processing."""

    def __init__(self, chunk_size: int = 0) -> None:
        """Constructor.

        Args:
            chunk_size: The size of audio chunks to emit.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")

        self.chunk_size = chunk_size
        self._buffer: PcmAudioSamples = np.zeros((0,), dtype=np.int16)

    def add_audio(self, audio: PcmAudioSamples) -> Generator[PcmAudioSamples]:
        """Add audio to the chunker and yield complete chunks if available.

        Args:
            audio: The audio to add.

        Yields:
            Audio chunks.
        """
        if audio.ndim != 1:
            raise ValueError(f"audio must be a 1D numpy array, got shape={audio.shape}")

        if audio.size == 0:
            return

        if self._buffer.size == 0:
            self._buffer = np.ascontiguousarray(audio)
        else:
            self._buffer = np.concatenate([self._buffer, np.ascontiguousarray(audio)])

        while self._buffer.size >= self.chunk_size:
            chunk = self._buffer[: self.chunk_size]
            self._buffer = self._buffer[self.chunk_size :]
            yield np.ascontiguousarray(chunk)

    def flush(self) -> PcmAudioSamples:
        """Flush any remaining audio as a final chunk."""
        remaining = self._buffer
        self._buffer = np.zeros((0,), dtype=np.int16)
        return np.ascontiguousarray(remaining)
