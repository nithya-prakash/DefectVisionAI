"""Simulated camera: publishes the images in a folder as rgb8 sensor_msgs/Image at a fixed rate."""

from pathlib import Path

import numpy as np
import rclpy
from PIL import Image as PILImage
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from defect_vision_ros.messages import rgb_to_image_msg

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


class CameraSimNode(Node):
    def __init__(self, **node_kwargs) -> None:
        super().__init__("camera_sim", **node_kwargs)
        image_dir = Path(self.declare_parameter("image_dir", "/images").value)
        rate_hz = float(self.declare_parameter("rate_hz", 2.0).value)
        self._loop = bool(self.declare_parameter("loop", True).value)
        self._frame_id = str(self.declare_parameter("frame_id", "camera").value)
        # Until someone subscribes, frames would just be dropped (the inspector subscribes after loading its models).
        self._wait_for_subscriber = bool(self.declare_parameter("wait_for_subscriber", True).value)
        topic = self.declare_parameter("topic", "/camera/image_raw").value

        self._files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if not self._files:
            raise RuntimeError(f"no images found in {image_dir}")
        if rate_hz <= 0:
            raise ValueError("rate_hz must be positive")
        self._index = 0
        self._publisher = self.create_publisher(Image, topic, 10)
        self._timer = self.create_timer(1.0 / rate_hz, self._publish_next)
        self.get_logger().info(f"publishing {len(self._files)} images from {image_dir} at {rate_hz} Hz on {topic}")

    def _publish_next(self) -> None:
        if self._wait_for_subscriber and self._publisher.get_subscription_count() == 0:
            return
        if self._index == len(self._files):
            if not self._loop:
                self._timer.cancel()
                self.get_logger().info("all images published")
                return
            self._index = 0
        path = self._files[self._index]
        self._index += 1
        rgb = np.asarray(PILImage.open(path).convert("RGB"))
        self._publisher.publish(rgb_to_image_msg(rgb, self.get_clock().now().to_msg(), self._frame_id))


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = CameraSimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
