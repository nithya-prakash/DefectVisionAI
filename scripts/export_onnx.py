"""Exports the trained defect classifier to ONNX for the C++ ROS 2 node (ros2/src/defect_vision_cpp).

    pip install -e ".[onnx]"
    python scripts/export_onnx.py

Writes models/onnx/defect_classifier.onnx and models/onnx/inspector_params.yaml (the C++ node's parameters),
then checks the ONNX model against the PyTorch Predictor pipeline on the 35 held-out test images.

The graph takes one RGB image already resized to 224 x 224, as uint8 (1, 224, 224, 3), and returns the raw
logits; inside it scales to [0, 1] and normalizes, as the Predictor's eval transform does. The resize stays
outside: an antialiased resize inside the graph differed from PIL's by up to 0.028 in confidence, so the C++ node
reimplements PIL's bilinear resize instead (resize.cpp). Temperature and the review threshold are node
parameters, so the decision stays in the C++ code, where it is tested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from automotive_vision.data.preprocessing import build_eval_transform
from automotive_vision.models.classifier import DefectClassifier
from automotive_vision.utils.config import load_config

MODEL_VERSION = "defect_classifier-v1-onnx"


class WithPreprocessing(torch.nn.Module):
    """uint8 (1, 224, 224, 3) RGB image, already resized -> logits, with the normalization inside the graph."""

    def __init__(self, model: torch.nn.Module, mean: list[float], std: list[float]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.permute(0, 3, 1, 2).float() / 255.0
        return self.model((x - self.mean) / self.std)


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw/mvtec_ad_metal_nut/metal_nut/test")
    parser.add_argument("--output", type=Path, default=ROOT / "models/onnx")
    args = parser.parse_args()

    config = load_config(ROOT / "configs/base.yaml", ROOT / "configs/inference.yaml")
    dataset, inference = config["dataset"], config["inference"]
    checkpoint = torch.load(ROOT / inference["checkpoint_path"], map_location="cpu", weights_only=False)
    class_names, train_cfg = checkpoint["class_names"], checkpoint["config"]
    model = DefectClassifier(
        num_classes=len(class_names),
        freeze_until_layer4=train_cfg["freeze_until_layer4"],
        dropout_p=train_cfg["dropout_p"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    size = dataset["image_size"]
    wrapped = WithPreprocessing(model, dataset["normalize_mean"], dataset["normalize_std"])
    wrapped.eval()

    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "defect_classifier.onnx"
    example = torch.zeros(1, size, size, 3, dtype=torch.uint8)
    program = torch.onnx.export(
        wrapped,
        (example,),
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
    )
    program.save(str(onnx_path), external_data=False)
    temperature, threshold = float(inference["temperature"]), float(inference["confidence_threshold"])
    (args.output / "inspector_params.yaml").write_text(
        "defect_inspector_cpp:\n"
        "  ros__parameters:\n"
        "    model_path: /app/models/onnx/defect_classifier.onnx\n"
        f"    class_names: [{', '.join(class_names)}]\n"
        f"    temperature: {temperature}\n"
        f"    confidence_threshold: {threshold}\n"
        f"    model_version: {MODEL_VERSION}\n"
        f"    image_size: {size}\n"
    )
    print(f"wrote {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # Check: ONNX Runtime on the PIL-resized image against the Predictor's path (same resize, torch model) and
    # the stored evaluation, image by image. The C++ resize is checked by the node's tests and replay_check.
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    transform = build_eval_transform(dataset["image_size"], dataset["normalize_mean"], dataset["normalize_std"])
    evaluation = json.loads((ROOT / "reports/metrics/review_policy_evaluation.json").read_text())["test"]
    rows = []
    for item in evaluation["per_image"]:
        image = Image.open(args.images / item["id"]).convert("RGB")
        with torch.no_grad():
            torch_logits = model(transform(image).unsqueeze(0))[0].numpy()
        resized = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR))
        onnx_logits = session.run(None, {"image": resized[None]})[0][0]
        p_torch, p_onnx = softmax(torch_logits, temperature), softmax(onnx_logits, temperature)
        rows.append(
            {
                "id": item["id"],
                "same_class": bool(class_names[int(p_onnx.argmax())] == item["pred"]),
                "same_review": bool((p_onnx.max() < threshold) == (item["confidence"] < threshold)),
                "diff_vs_evaluation": abs(float(p_onnx.max()) - item["confidence"]),
                "torch_diff_vs_evaluation": abs(float(p_torch.max()) - item["confidence"]),
            }
        )
    summary = {
        "images": len(rows),
        "same_class": sum(r["same_class"] for r in rows),
        "same_review_decision": sum(r["same_review"] for r in rows),
        "max_confidence_diff_onnx": max(r["diff_vs_evaluation"] for r in rows),
        "max_confidence_diff_torch_here": max(r["torch_diff_vs_evaluation"] for r in rows),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
