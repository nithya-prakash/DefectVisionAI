"""Building the two message types this package publishes."""

import array
import math
from typing import Any

import numpy as np
from builtin_interfaces.msg import Time
from defect_vision_interfaces.msg import InspectionResult
from sensor_msgs.msg import Image
from std_msgs.msg import Header


def rgb_to_image_msg(rgb: np.ndarray, stamp: Time, frame_id: str) -> Image:
    """An rgb8 sensor_msgs/Image, as a colour camera driver would publish it."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(rgb.shape[0]), int(rgb.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    # An array.array('B') is stored as is; a plain bytes object would be checked value by value (slow at ~1.5 MB).
    msg.data = array.array("B", rgb.tobytes())
    return msg


def build_result(
    header: Header, output: dict[str, Any] | None, processing_ms: float, error: str = ""
) -> InspectionResult:
    """Map Predictor.predict() output to an InspectionResult. `output=None` means the frame was not inspected."""
    msg = InspectionResult()
    msg.header = header
    msg.processing_ms = float(processing_ms)
    if output is None:
        msg.predicted_class = ""
        msg.confidence = math.nan
        msg.needs_human_review = True  # fail-closed: a part is never passed because inspection failed
        msg.anomaly_score = math.nan
        msg.error = error or "not inspected"
        return msg
    msg.predicted_class = str(output["prediction"])
    msg.confidence = float(output["confidence"])
    msg.needs_human_review = bool(output["needs_human_review"])
    score = output.get("anomaly_score")
    msg.anomaly_score = math.nan if score is None else float(score)
    msg.model_version = str(output.get("model_version") or "")
    msg.error = ""
    return msg
