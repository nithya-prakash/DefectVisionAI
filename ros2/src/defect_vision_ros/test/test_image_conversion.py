import io
import re

import numpy as np
import pytest
from PIL import Image

from defect_vision_ros.image_conversion import image_to_rgb, rgb_to_png


def frame(height: int = 2, width: int = 3) -> np.ndarray:
    return np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)


def test_rgb8_comes_back_unchanged():
    rgb = frame()
    assert np.array_equal(image_to_rgb(3, 2, "rgb8", 9, rgb.tobytes()), rgb)


def test_bgr8_is_reordered_to_rgb():
    rgb = frame()
    bgr = rgb[:, :, ::-1].tobytes()
    assert np.array_equal(image_to_rgb(3, 2, "bgr8", 9, bgr), rgb)


def test_mono8_becomes_three_equal_channels():
    gray = np.array([[0, 128, 255]], dtype=np.uint8)
    out = image_to_rgb(3, 1, "mono8", 3, gray.tobytes())
    assert out.shape == (1, 3, 3)
    assert np.array_equal(out[:, :, 0], gray) and np.array_equal(out[:, :, 2], gray)


def test_row_padding_is_dropped():
    rgb = frame()
    padded = np.zeros((2, 12), dtype=np.uint8)  # 9 bytes of pixels + 3 bytes of padding per row
    padded[:, :9] = rgb.reshape(2, 9)
    padded[:, 9:] = 99
    assert np.array_equal(image_to_rgb(3, 2, "rgb8", 12, padded.tobytes()), rgb)


@pytest.mark.parametrize(
    ("width", "height", "encoding", "step", "size", "message"),
    [
        (3, 2, "rgb8", 9, 17, "expected step * height"),  # one byte short
        (3, 2, "rgb8", 9, 19, "expected step * height"),  # one byte too many
        (3, 2, "rgb8", 8, 16, "shorter than one row"),
        (0, 2, "rgb8", 0, 0, "empty image"),
        (3, 2, "rgba8", 12, 24, "unsupported encoding"),
        (3, 2, "16UC1", 6, 12, "unsupported encoding"),
    ],
)
def test_frames_that_do_not_add_up_are_rejected(width, height, encoding, step, size, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        image_to_rgb(width, height, encoding, step, bytes(size))


def test_png_round_trip_is_lossless():
    rgb = np.random.default_rng(0).integers(0, 256, size=(32, 48, 3), dtype=np.uint8)
    decoded = np.asarray(Image.open(io.BytesIO(rgb_to_png(rgb))).convert("RGB"))
    assert np.array_equal(decoded, rgb)
