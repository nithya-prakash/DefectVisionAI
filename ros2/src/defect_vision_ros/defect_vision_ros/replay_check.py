"""Live check: publish each held-out test image once, wait for its InspectionResult, and compare it with
reports/metrics/review_policy_evaluation.json, where the same checkpoints scored the same images without ROS.

Run it while the inspector node is running:
    ros2 run defect_vision_ros replay_check --images /images --output /tmp/replay_check.json
For the C++ node, which has no anomaly model, add --no-anomaly: every score must then be NaN.
Exit code 0 only if every image matches and the review counts equal the evaluation's.
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import yaml
from defect_vision_interfaces.msg import InspectionResult
from PIL import Image as PILImage
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image

from defect_vision_ros.messages import rgb_to_image_msg

# Results travel as float32 and come from a Linux CPU build of PyTorch, not the machine that wrote the evaluation.
CONFIDENCE_TOLERANCE = 1e-4
ANOMALY_RELATIVE_TOLERANCE = 1e-3


def wait_for(node: Node, condition: Callable[[], bool], timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError(f"gave up waiting for {what} after {timeout:.0f} s")
        rclpy.spin_once(node, timeout_sec=0.05)


def compare(
    expected: dict[str, Any], msg: InspectionResult, threshold: float, anomaly: bool = True
) -> dict[str, Any]:
    confidence_diff = abs(msg.confidence - expected["confidence"])
    expected_score = expected.get("anomaly_score") if anomaly else None
    if expected_score is None:
        anomaly_diff = 0.0 if math.isnan(msg.anomaly_score) else math.inf
    else:
        anomaly_diff = abs(msg.anomaly_score - expected_score) / max(abs(expected_score), 1e-9)
    expected_review = expected["confidence"] < threshold
    match = (
        msg.error == ""
        and msg.predicted_class == expected["pred"]
        and confidence_diff <= CONFIDENCE_TOLERANCE
        and anomaly_diff <= ANOMALY_RELATIVE_TOLERANCE
        and msg.needs_human_review == expected_review
    )
    return {
        "id": expected["id"],
        "true": expected["true"],
        "pred": msg.predicted_class,
        "expected_pred": expected["pred"],
        "confidence": round(float(msg.confidence), 6),
        "confidence_diff": confidence_diff,
        "anomaly_score": round(float(msg.anomaly_score), 6),
        "anomaly_relative_diff": anomaly_diff,
        "needs_human_review": msg.needs_human_review,
        "processing_ms": round(float(msg.processing_ms), 2),
        "error": msg.error,
        "match": match,
    }


def summarize(rows: list[dict[str, Any]], round_trips: list[float], evaluation: dict[str, Any]) -> dict[str, Any]:
    auto = [r for r in rows if not r["needs_human_review"]]
    processing = [r["processing_ms"] for r in rows]
    outcome = evaluation["review_policy_frozen"]["outcome"]
    return {
        "images": len(rows),
        "matching_evaluation": sum(r["match"] for r in rows),
        "max_confidence_diff": max(r["confidence_diff"] for r in rows),
        "max_anomaly_relative_diff": max(r["anomaly_relative_diff"] for r in rows),
        "reviewed": len(rows) - len(auto),
        "auto_decided": len(auto),
        "auto_decided_correct": sum(r["pred"] == r["true"] for r in auto),
        "evaluation_reviewed": outcome["n_reviewed"],
        "evaluation_auto_decided": outcome["n_auto_decided"],
        "processing_ms_p50_p95": [round(float(v), 1) for v in np.percentile(processing, [50, 95])],
        "round_trip_ms_p50_p95": [round(float(v), 1) for v in np.percentile(round_trips, [50, 95])],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, required=True, help="folder with <defect>/<NNN>.png")
    parser.add_argument(
        "--evaluation", type=Path, default=Path("/app/reports/metrics/review_policy_evaluation.json")
    )
    parser.add_argument("--inference-config", type=Path, default=Path("/app/configs/inference.yaml"))
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for each result")
    parser.add_argument("--output", type=Path, help="write the per-image rows and the summary as JSON")
    parser.add_argument(
        "--no-anomaly", action="store_true", help="the node has no anomaly model: expect NaN scores (C++ node)"
    )
    args = parser.parse_args(remove_ros_args(sys.argv if argv is None else argv)[1:])

    evaluation = json.loads(args.evaluation.read_text())["test"]
    threshold = yaml.safe_load(args.inference_config.read_text())["inference"]["confidence_threshold"]

    rclpy.init()
    node = rclpy.create_node("replay_check")
    received: dict[tuple[int, int], tuple[InspectionResult, float]] = {}

    def on_result(msg: InspectionResult) -> None:
        received[(msg.header.stamp.sec, msg.header.stamp.nanosec)] = (msg, time.perf_counter())

    subscription = node.create_subscription(InspectionResult, "/inspection/result", on_result, 10)
    publisher = node.create_publisher(Image, "/camera/image_raw", 10)
    rows: list[dict[str, Any]] = []
    round_trips: list[float] = []
    try:
        wait_for(
            node,
            lambda: publisher.get_subscription_count() > 0 and subscription.get_publisher_count() > 0,
            args.timeout,
            "the inspector node",
        )
        for expected in evaluation["per_image"]:
            rgb = np.asarray(PILImage.open(args.images / expected["id"]).convert("RGB"))
            stamp = node.get_clock().now().to_msg()
            key = (stamp.sec, stamp.nanosec)
            sent = time.perf_counter()
            publisher.publish(rgb_to_image_msg(rgb, stamp, "camera"))
            wait_for(node, lambda key=key: key in received, args.timeout, f"the result for {expected['id']}")
            msg, arrived = received.pop(key)
            round_trips.append((arrived - sent) * 1000)
            rows.append(compare(expected, msg, threshold, anomaly=not args.no_anomaly))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    summary = summarize(rows, round_trips, evaluation)
    for r in rows:
        flag = "ok " if r["match"] else "DIFF"
        review = "review" if r["needs_human_review"] else "auto"
        print(f"{flag} {r['id']:<16} true={r['true']:<8} pred={r['pred']:<8} conf={r['confidence']:.4f} "
              f"{review:<6} anomaly={r['anomaly_score']:.3f} {r['processing_ms']:.1f} ms")
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.write_text(json.dumps({"summary": summary, "per_image": rows}, indent=2))
    counts_match = (summary["reviewed"], summary["auto_decided"]) == (
        summary["evaluation_reviewed"],
        summary["evaluation_auto_decided"],
    )
    sys.exit(0 if summary["matching_evaluation"] == len(rows) and counts_match else 1)
