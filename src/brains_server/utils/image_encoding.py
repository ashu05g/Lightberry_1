import base64
import io

import PIL
import PIL.Image

from brains_server.utils.data_types import ImageDataHWC


def encode_image_as_jpeg(image: ImageDataHWC, quality: int = 90) -> bytes:
    """Encode an RGB image as JPEG bytes.

    Args:
        image: The image in HWC RGB format.
        quality: JPEG compression quality (0-100).

    Returns:
        Raw JPEG bytes.
    """
    pil_image = PIL.Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def encode_image_as_base64_jpeg(image: ImageDataHWC) -> str:
    """Encode an RGB image as a base64-encoded JPEG string.

    Args:
        image: The image in HWC RGB format.

    Returns:
        Base64-encoded JPEG string.
    """
    return base64.b64encode(encode_image_as_jpeg(image, quality=80)).decode("ascii")


def encode_image_as_base64_jpeg_url(image: ImageDataHWC) -> str:
    """Encode an RGB image as a base64-encoded JPEG string suitable for use in a data URL.

    Args:
        image: The image in HWC RGB format.

    Returns:
        Base64-encoded JPEG string URL in the form `data:image/jpeg;base64,<base64-encoded-data>`.
    """
    return f"data:image/jpeg;base64,{encode_image_as_base64_jpeg(image)}"
