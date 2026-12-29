"""Compute case metrics offline from completed leaf trials and annotations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from .evaluate_leaf import evaluate as evaluate_leaf

LABELS = ("N", "S", "V", "Af")


def evaluate_case(leaf_dir: Path, truth_csv: Path, *, tolerance_ms: float = 80.0) -> dict:
    manifest = json.loads((leaf_dir / "manifest.json").read_text(encoding="utf-8"))
    confusion = Counter()
    totals = Counter()
    for node_id in manifest.get("node_order") or manifest["nodes"]:
        if manifest["nodes"].get(node_id, {}).get("status") != "complete":
            raise ValueError(f"Missing completed trial for {node_id}")
        trial = evaluate_leaf(leaf_dir / node_id, truth_csv, tolerance_ms=tolerance_ms)
        for key in ("truth_count", "prediction_count", "matched_count", "unmatched_truth_count",
                    "unmatched_prediction_count", "abstained_u"):
            totals[key] += trial[key]
        totals["u_count"] += trial["prediction_label_counts"].get("U", 0)
        for item in trial["matched_confusion"]:
            confusion[item["truth"], item["predicted"]] += item["count"]
    per_class = {}
    for label in LABELS:
        support = sum(n for (actual, _), n in confusion.items() if actual == label)
        predicted = sum(n for (actual, pred), n in confusion.items() if actual in LABELS and pred == label)
        tp = confusion[label, label]
        per_class[label] = {
            "support": support,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + predicted) if support + predicted else None,
        }
    count = sum(row["support"] for row in per_class.values())
    correct = sum(confusion[label, label] for label in LABELS)
    result = {"schema": "holter_reader_case_metrics_v1", **totals, "tolerance_ms": tolerance_ms,
              "supported_matched": count, "accuracy": correct / count if count else None,
              "per_class": per_class}
    (leaf_dir / "case_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("leaf_dir", type=Path)
    parser.add_argument("truth_csv", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=80.0)
    args = parser.parse_args()
    print(json.dumps(evaluate_case(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
