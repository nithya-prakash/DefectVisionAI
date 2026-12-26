"""sensor_msgs/Image pixel data <-> numpy, without ROS imports.

cv_bridge is not used: it would bring a second OpenCV build next to the one the detector pins, and the three
encodings a colour inspection camera usually sends are a few lines of numpy.
"""

import io

import numpy as np
from PIL import Image

CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1}


def image_to_rgb(width: int, height: int, encoding: str, step: int, data: bytes) -> np.ndarray:
    """Return the frame as a (height, width, 3) uint8 RGB array.

    `step` is the length of one row in bytes. Drivers may pad rows, so it can be larger than width * channels;
    the padding is dropped. Anything that does not add up raises ValueError instead of guessing.
    """
    channels = CHANNELS.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported encoding {encoding!r}; supported: {', '.join(CHANNELS)}")
    if width <= 0 or height <= 0:
        raise ValueError(f"empty image ({width}x{height})")
    row_bytes = width * channels
    if step < row_bytes:
        raise ValueError(f"step {step} is shorter than one row ({row_bytes} bytes)")
    buffer = np.frombuffer(data, dtype=np.uint8)
    if buffer.size != step * height:
        raise ValueError(f"data has {buffer.size} bytes, expected step * height = {step * height}")

    pixels = buffer.reshape(height, step)[:, :row_bytes].reshape(height, width, channels)
    if encoding == "bgr8":
        pixels = pixels[:, :, ::-1]
    elif encoding == "mono8":
        pixels = np.repeat(pixels, 3, axis=2)
    return np.ascontiguousarray(pixels)


def rgb_to_png(rgb: np.ndarray) -> bytes:
    """Lossless PNG bytes, which is what the existing Predictor.predict() takes."""
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, format="PNG", compress_level=1)
    return out.getvalue()
