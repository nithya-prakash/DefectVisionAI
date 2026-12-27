"""Builds the static demo gallery (docs/demo/): the deployed checkpoint and PatchCore run once
on the 35 held-out test images, with the configured temperature and review threshold.

It stops unless every prediction and confidence matches the stored test result
(reports/metrics/review_policy_evaluation.json) and the review counts match the README,
so the page cannot drift from the reported numbers.

    python scripts/build_demo_page.py
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

from automotive_vision.inference.predictor import Predictor
from automotive_vision.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "data/raw/mvtec_ad_metal_nut/metal_nut/test"
STORED = ROOT / "reports/metrics/review_policy_evaluation.json"
OUT = ROOT / "docs/demo"
SIZE = 224  # the model's input size; also keeps the redistributed images small


def save_small(src: Path | str, dst: Path) -> None:
    Image.open(src).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(dst, quality=82)


def check(records: list[dict], stored: dict) -> list[str]:
    """Differences from the stored test result; empty when the page matches it."""
    problems = []
    by_id = {r["id"]: r for r in stored["per_image"]}
    for r in records:
        s = by_id[r["id"]]
        if r["pred"] != s["pred"] or abs(r["confidence"] - s["confidence"]) > 1e-4:
            problems.append(f"{r['id']}: {r['pred']} {r['confidence']:.4f} vs stored {s['pred']} {s['confidence']:.4f}")
    outcome = stored["review_policy_frozen"]["outcome"]
    auto = [r for r in records if not r["needs_review"]]
    if len(auto) != outcome["n_auto_decided"]:
        problems.append(f"{len(auto)} auto-decided vs stored {outcome['n_auto_decided']}")
    if auto and sum(r["correct"] for r in auto) / len(auto) != outcome["auto_accuracy"]:
        problems.append("auto-decided accuracy differs from the stored result")
    return problems


def main(args: argparse.Namespace) -> None:
    config = load_config(args.config, args.inference_config)
    stored = json.loads(STORED.read_text())["test"]
    ids = stored["test_set"]["ids"]
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory() as heatmaps:
        predictor = Predictor(config, device="cpu", heatmap_dir=heatmaps)
        for image_id in ids:
            path = TEST_DIR / image_id
            result = predictor.predict(path.read_bytes(), save_heatmap=True)
            name = image_id.replace("/", "_").removesuffix(".png")
            save_small(path, OUT / "img" / f"{name}.jpg")
            save_small(result["heatmap_path"], OUT / "img" / f"{name}_heat.jpg")
            true = image_id.split("/")[0]
            records.append(
                {
                    "id": image_id,
                    "true": true,
                    "pred": result["prediction"],
                    "confidence": round(result["confidence"], 4),
                    "anomaly_score": round(result["anomaly_score"], 3),
                    "needs_review": result["needs_human_review"],
                    "correct": result["prediction"] == true,
                    "image": f"img/{name}.jpg",
                    "heatmap": f"img/{name}_heat.jpg",
                }
            )
    problems = check(records, stored)
    if problems:
        sys.exit("The page does not match the stored test result:\n" + "\n".join(problems))
    page = {
        "threshold": config["inference"]["confidence_threshold"],
        "temperature": config["inference"]["temperature"],
        "images": records,
    }
    (OUT / "data.json").write_text(json.dumps(page, indent=1) + "\n")
    auto = sum(not r["needs_review"] for r in records)
    print(f"{len(records)} images, {auto} auto-decided, {len(records) - auto} to review; wrote {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--inference-config", default="configs/inference.yaml")
    main(parser.parse_args())
