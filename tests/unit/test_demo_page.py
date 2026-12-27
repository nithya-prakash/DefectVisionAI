"""The static demo gallery (docs/demo/) must match the stored test result it was built from."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = json.loads((ROOT / "docs/demo/data.json").read_text())
STORED = json.loads((ROOT / "reports/metrics/review_policy_evaluation.json").read_text())["test"]


def test_the_gallery_has_every_test_image_and_its_pictures():
    assert [r["id"] for r in PAGE["images"]] == STORED["test_set"]["ids"]
    for r in PAGE["images"]:
        assert (ROOT / "docs/demo" / r["image"]).is_file()
        assert (ROOT / "docs/demo" / r["heatmap"]).is_file()


def test_predictions_match_the_stored_test_result():
    stored = {s["id"]: s for s in STORED["per_image"]}
    for r in PAGE["images"]:
        assert r["pred"] == stored[r["id"]]["pred"]
        assert abs(r["confidence"] - stored[r["id"]]["confidence"]) < 1e-4
        assert r["correct"] == (r["pred"] == r["true"])


def test_review_decisions_follow_the_threshold_and_match_the_counts():
    outcome = STORED["review_policy_frozen"]["outcome"]
    assert PAGE["threshold"] == outcome["threshold"]
    for r in PAGE["images"]:
        assert r["needs_review"] == (r["confidence"] < PAGE["threshold"])
    auto = [r for r in PAGE["images"] if not r["needs_review"]]
    assert len(auto) == outcome["n_auto_decided"]
    assert all(r["correct"] for r in auto)
