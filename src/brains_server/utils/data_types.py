"""Type aliases for common data types."""

import numpy as np
import numpy.typing as npt

#: 16-bit PCM audio data
type PcmAudioSamples = npt.NDArray[np.int16]

#: RGB image data in height, width, channel format
type ImageDataHWC = npt.NDArray[np.uint8]
