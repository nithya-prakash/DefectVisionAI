"""Real ROS 2 nodes in one process: a probe node publishes frames and collects what the nodes under test publish.

CI has no trained checkpoints, so the inspector gets a stand-in predictor here. The real models are checked live
with replay_check (see ros2/README.md).
"""

import io
import math
import time
from collections.abc import Callable

import numpy as np
import pytest
import rclpy
import rclpy.time
from defect_vision_interfaces.msg import InspectionResult
from PIL import Image as PILImage
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

from defect_vision_ros.camera_sim_node import CameraSimNode
from defect_vision_ros.inspector_node import InspectorNode
from defect_vision_ros.messages import rgb_to_image_msg
from defect_vision_ros.replay_check import compare


class FakePredictor:
    def __init__(self, anomaly_score: float | None = 1.25) -> None:
        self.anomaly_score = anomaly_score
        self.fail = False
        self.images: list[np.ndarray] = []
        self.save_heatmap: list[bool] = []

    def predict(self, image_bytes: bytes, save_heatmap: bool = True) -> dict:
        if self.fail:
            raise RuntimeError("model exploded")
        self.images.append(np.asarray(PILImage.open(io.BytesIO(image_bytes)).convert("RGB")))
        self.save_heatmap.append(save_heatmap)
        return {
            "prediction": "scratch",
            "confidence": 0.62,
            "needs_human_review": True,
            "anomaly_score": self.anomaly_score,
            "model_version": "fake-v1",
        }


@pytest.fixture
def ros():
    rclpy.init()
    executor = SingleThreadedExecutor()
    yield executor
    # Destroy every node so none is still subscribed when the next test starts.
    for node in executor.get_nodes():
        node.destroy_node()
    executor.shutdown()
    rclpy.shutdown()


def spin_until(executor: SingleThreadedExecutor, condition: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        executor.spin_once(timeout_sec=0.05)


def probe_for_inspector(executor: SingleThreadedExecutor, predictor: FakePredictor):
    inspector = InspectorNode(predictor)
    probe = Node("probe")
    results: list[InspectionResult] = []
    probe.create_subscription(InspectionResult, "/inspection/result", results.append, 10)
    publisher = probe.create_publisher(Image, "/camera/image_raw", 10)
    executor.add_node(inspector)
    executor.add_node(probe)
    spin_until(executor, lambda: publisher.get_subscription_count() == 1 and probe.count_publishers("/inspection/result") == 1)
    return inspector, publisher, results


def stamped(nanoseconds: int, rgb: np.ndarray, frame_id: str = "camera") -> Image:
    return rgb_to_image_msg(rgb, rclpy.time.Time(nanoseconds=nanoseconds).to_msg(), frame_id)


def test_every_frame_gets_one_result_with_its_own_header(ros):
    predictor = FakePredictor()
    inspector, publisher, results = probe_for_inspector(ros, predictor)
    frames = [np.full((4, 5, 3), i, dtype=np.uint8) for i in range(3)]
    for i, rgb in enumerate(frames):
        publisher.publish(stamped(1_000_000_000 + i, rgb, f"cam{i}"))
        spin_until(ros, lambda n=i + 1: len(results) == n)

    assert [(r.header.stamp.nanosec, r.header.frame_id) for r in results] == [(i, f"cam{i}") for i in range(3)]
    assert all(np.array_equal(seen, sent) for seen, sent in zip(predictor.images, frames, strict=True))
    assert predictor.save_heatmap == [False, False, False]  # the node writes nothing to disk
    first = results[0]
    assert (first.predicted_class, first.needs_human_review, first.model_version, first.error) == (
        "scratch", True, "fake-v1", "")
    assert first.confidence == pytest.approx(0.62) and first.anomaly_score == pytest.approx(1.25)
    assert first.processing_ms > 0
    assert (inspector.frames_inspected, inspector.frames_failed) == (3, 0)


def test_missing_anomaly_score_is_nan_not_zero(ros):
    _, publisher, results = probe_for_inspector(ros, FakePredictor(anomaly_score=None))
    publisher.publish(stamped(1, np.zeros((2, 2, 3), dtype=np.uint8)))
    spin_until(ros, lambda: len(results) == 1)
    assert math.isnan(results[0].anomaly_score)


def test_a_broken_frame_is_sent_to_review_and_the_node_keeps_going(ros):
    predictor = FakePredictor()
    inspector, publisher, results = probe_for_inspector(ros, predictor)
    broken = stamped(1, np.zeros((2, 2, 3), dtype=np.uint8))
    broken.encoding = "rgba8"
    publisher.publish(broken)
    spin_until(ros, lambda: len(results) == 1)
    publisher.publish(stamped(2, np.zeros((2, 2, 3), dtype=np.uint8)))
    spin_until(ros, lambda: len(results) == 2)

    failed, ok = results
    assert failed.needs_human_review and failed.predicted_class == "" and math.isnan(failed.confidence)
    assert failed.error.startswith("ValueError: unsupported encoding 'rgba8'")
    assert ok.error == "" and ok.predicted_class == "scratch"
    assert len(predictor.images) == 1  # the broken frame never reached the model
    assert (inspector.frames_inspected, inspector.frames_failed) == (1, 1)


def test_a_model_error_is_sent_to_review(ros):
    predictor = FakePredictor()
    predictor.fail = True
    _, publisher, results = probe_for_inspector(ros, predictor)
    publisher.publish(stamped(1, np.zeros((2, 2, 3), dtype=np.uint8)))
    spin_until(ros, lambda: len(results) == 1)
    assert results[0].needs_human_review and results[0].error == "RuntimeError: model exploded"


def test_camera_sim_waits_for_a_subscriber_then_publishes_each_image_once(ros, tmp_path):
    for name, value in [("b.png", 200), ("a.png", 100)]:
        PILImage.fromarray(np.full((3, 4, 3), value, dtype=np.uint8)).save(tmp_path / name)
    (tmp_path / "notes.txt").write_text("not an image")

    camera = CameraSimNode(
        parameter_overrides=[
            Parameter("image_dir", value=str(tmp_path)),
            Parameter("rate_hz", value=50.0),
            Parameter("loop", value=False),
        ]
    )
    ros.add_node(camera)
    for _ in range(10):  # nobody is subscribed yet: nothing is published, nothing is used up
        ros.spin_once(timeout_sec=0.02)

    probe = Node("probe")
    frames: list[Image] = []
    probe.create_subscription(Image, "/camera/image_raw", frames.append, 10)
    ros.add_node(probe)
    spin_until(ros, lambda: len(frames) == 2)
    for _ in range(10):
        ros.spin_once(timeout_sec=0.02)

    assert len(frames) == 2  # loop=false: each image once
    assert [(f.encoding, f.width, f.height, f.step) for f in frames] == [("rgb8", 4, 3, 12)] * 2
    assert [f.data[0] for f in frames] == [100, 200]  # sorted by file name


def test_replay_check_without_an_anomaly_model_expects_nan():
    # The C++ node has no anomaly model: with anomaly=False a NaN score matches and a number does not.
    expected = {"id": "flip/014.png", "true": "flip", "pred": "flip", "confidence": 0.97, "anomaly_score": 5.5}
    msg = InspectionResult(predicted_class="flip", confidence=0.97, needs_human_review=False, anomaly_score=math.nan)
    assert compare(expected, msg, 0.74, anomaly=False)["match"]
    assert not compare(expected, msg, 0.74)["match"]  # the Python node must send the score
    msg.anomaly_score = 5.5
    assert not compare(expected, msg, 0.74, anomaly=False)["match"]
