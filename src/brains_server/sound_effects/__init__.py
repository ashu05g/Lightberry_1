"""Sound effects."""

from enum import Enum
from pathlib import Path
from typing import Final

import av
import numpy as np

from brains_server.utils.data_types import PcmAudioSamples

_BOOT_UP_SOUND_PATH: Final = Path(__file__).parent


class Sound(Enum):
    """Available sound effects."""

    BOOT_UP = "boot_up.mp3"
    SHUT_DOWN = "shut_down.mp3"


def get_sound_frames(effect_name: Sound) -> list[PcmAudioSamples]:
    """Get frames from a sound.

    Args:
        effect_name: The sound effect to load.

    Returns:
        List of PCM audio in the sound effect resampled as 10ms frames.
    """
    with av.open(str(_BOOT_UP_SOUND_PATH / effect_name.value)) as container:
        frames = []
        for frame in container.decode():
            float_data = frame.to_ndarray()[np.newaxis, 0]
            pcm_data = (float_data * 32767).astype(np.int16)
            frames.append(pcm_data)
        joined_frames = np.concatenate(frames, axis=-1)[0]
    return np.split(joined_frames, len(joined_frames) // (frame.rate // 100), axis=-1)  # type: ignore[unresolved-attribute]
