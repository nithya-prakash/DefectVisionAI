"""ROS 2 node: runs the DefectVisionAI Predictor on every camera frame and publishes one InspectionResult each.

Simulation only: tested with a simulated camera and recorded images, never on a robot or a real camera.
"""

import time
from pathlib import Path
from typing import Any, Protocol

import rclpy
from defect_vision_interfaces.msg import InspectionResult
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from defect_vision_ros.image_conversion import image_to_rgb, rgb_to_png
from defect_vision_ros.messages import build_result


class Predictor(Protocol):
    def predict(self, image_bytes: bytes, save_heatmap: bool = True) -> dict[str, Any]: ...


def load_predictor(project_root: Path) -> Predictor:
    """The same Predictor the FastAPI service uses, with its config and checkpoints read from project_root."""
    # Imported here, not at module level: torch is heavy, and the tests use a stand-in predictor.
    from automotive_vision.inference.predictor import Predictor as DetectorPredictor
    from automotive_vision.utils.config import load_config

    config = load_config(project_root / "configs/base.yaml", project_root / "configs/inference.yaml")
    for key in ("checkpoint_path", "anomaly_checkpoint_path"):
        config["inference"][key] = str(project_root / config["inference"][key])
    return DetectorPredictor(config, device="cpu", heatmap_dir="/tmp/defect_vision_heatmaps")


class InspectorNode(Node):
    def __init__(self, predictor: Predictor | None = None) -> None:
        super().__init__("defect_inspector")
        input_topic = self.declare_parameter("input_topic", "/camera/image_raw").value
        output_topic = self.declare_parameter("output_topic", "/inspection/result").value
        queue_depth = self.declare_parameter("queue_depth", 5).value
        best_effort = self.declare_parameter("best_effort", False).value
        project_root = self.declare_parameter("project_root", "/app").value

        if predictor is None:
            start = time.perf_counter()
            predictor = load_predictor(Path(project_root))
            self.get_logger().info(f"models loaded in {time.perf_counter() - start:.1f} s")
        self._predictor = predictor
        self.frames_inspected = 0
        self.frames_failed = 0

        # Camera drivers often publish best effort; a reliable subscriber would then receive nothing, so it is a
        # parameter. Frames that arrive while one is being inspected wait in a queue of queue_depth; older ones drop.
        reliability = ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE
        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=int(queue_depth), reliability=reliability
        )
        self._publisher = self.create_publisher(InspectionResult, output_topic, 10)
        self.create_subscription(Image, input_topic, self._on_image, image_qos)
        self.get_logger().info(f"inspecting {input_topic} -> {output_topic}")

    def _on_image(self, msg: Image) -> None:
        start = time.perf_counter()
        output: dict[str, Any] | None = None
        error = ""
        try:
            rgb = image_to_rgb(msg.width, msg.height, msg.encoding, msg.step, msg.data)
            output = self._predictor.predict(rgb_to_png(rgb), save_heatmap=False)
        except Exception as exc:  # noqa: BLE001 - fail-closed: any failure still publishes a result, marked for review
            error = f"{type(exc).__name__}: {exc}"
        result = build_result(msg.header, output, (time.perf_counter() - start) * 1000, error)
        if output is None:
            self.frames_failed += 1
            stamp = f"{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}"
            self.get_logger().error(f"frame {stamp} not inspected, sent to review: {error}")
        else:
            self.frames_inspected += 1
        self._publisher.publish(result)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = InspectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.get_logger().info(f"{node.frames_inspected} inspected, {node.frames_failed} failed")
        node.destroy_node()
        rclpy.try_shutdown()
