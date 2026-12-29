"""Compare one leaf trial with timestamped beat labels, without using truth in inference."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import pandas as pd

from holter_reader.preprocessing.beat_stats import read_edf_start_time


def _state_action_count(state_path: Path) -> int:
    state = json.loads(state_path.read_text(encoding="utf-8"))
    actions = state.get("actions", state.get("trace"))
    if not isinstance(actions, list):
        raise ValueError(f"Leaf state has no action trace: {state_path}")
    return len(actions)


def evaluate(trial_dir: Path, truth_csv: Path, *, tolerance_ms: float = 80.0) -> dict:
    trial = json.loads((trial_dir / "trial_result.json").read_text(encoding="utf-8"))
    node = trial["updated_node"]
    start, end = pd.Timestamp(node["start_time"]), pd.Timestamp(node["end_time"])
    predicted_csv = Path(trial["decision"]["outputs"]["leaf_beats_csv"])
    include_end = False
    tree_path = trial.get("source_het_tree")
    if tree_path and Path(tree_path).is_file():
        tree = json.loads(Path(tree_path).read_text(encoding="utf-8"))
        include_end = end == pd.Timestamp(tree["dataset_summary"]["end_time"])
    truth: list[dict] = []
    with truth_csv.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        offset_only = "Time" not in fields and "Time Offset(ms)" in fields
        recording_start = read_edf_start_time(Path(trial["edf_path"])) if offset_only else None
        for index, row in enumerate(reader, 1):
            if offset_only:
                offset = pd.to_numeric(row["Time Offset(ms)"], errors="coerce")
                if pd.isna(offset):
                    continue
                timestamp = recording_start + pd.Timedelta(milliseconds=float(offset))
            else:
                timestamp = pd.Timestamp(str(row["Time"]).removeprefix('="').removesuffix('"'))
            if start <= timestamp < end or (include_end and timestamp == end):
                truth.append({"order": row.get("ID", str(index)), "time": timestamp,
                              "label": row["Beat Symbol"]})
    predicted: list[dict] = []
    with predicted_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            predicted.append({"order": row["beat_order"],
                              "time": pd.Timestamp(row["timestamp"]),
                              "label": row["final_symbol"], "bucket_id": row["bucket_id"]})
    truth.sort(key=lambda row: row["time"])
    predicted.sort(key=lambda row: row["time"])
    matches: list[dict] = []
    unmatched_truth: list[dict] = []
    unmatched_predicted: list[dict] = []
    i = j = 0
    while i < len(truth) and j < len(predicted):
        delta = (predicted[j]["time"] - truth[i]["time"]).total_seconds() * 1000
        if abs(delta) <= tolerance_ms:
            matches.append({"truth_order": truth[i]["order"],
                            "truth_time": str(truth[i]["time"]),
                            "truth_label": truth[i]["label"],
                            "pred_beat_order": predicted[j]["order"],
                            "pred_time": str(predicted[j]["time"]),
                            "pred_label": predicted[j]["label"],
                            "bucket_id": predicted[j]["bucket_id"],
                            "time_diff_ms": round(abs(delta), 3)})
            i += 1
            j += 1
        elif delta > 0:
            unmatched_truth.append(truth[i])
            i += 1
        else:
            unmatched_predicted.append(predicted[j])
            j += 1
    unmatched_truth.extend(truth[i:])
    unmatched_predicted.extend(predicted[j:])
    confusion = Counter((row["truth_label"], row["pred_label"]) for row in matches)
    summary = {
        "node_id": node["node_id"], "tolerance_ms": tolerance_ms,
        "truth_count": len(truth), "prediction_count": len(predicted),
        "matched_count": len(matches),
        "unmatched_truth_count": len(unmatched_truth),
        "unmatched_prediction_count": len(unmatched_predicted),
        "truth_label_counts": dict(Counter(row["label"] for row in truth)),
        "prediction_label_counts": dict(Counter(row["label"] for row in predicted)),
        "matched_confusion": [
            {"truth": truth_label, "predicted": pred_label, "count": count}
            for (truth_label, pred_label), count in sorted(confusion.items())
        ],
        "correct_n": sum(count for (truth_label, pred_label), count in confusion.items()
                         if truth_label == pred_label),
        "wrong_labeled_n": sum(count for (truth_label, pred_label), count in confusion.items()
                               if truth_label != pred_label and pred_label != "U"),
        "abstained_u": sum(count for (_, pred_label), count in confusion.items()
                           if pred_label == "U"),
        "round_count": _state_action_count(Path(trial["decision"]["state_path"])),
    }
    with (trial_dir / "truth_comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(matches[0]) if matches else [])
        if matches:
            writer.writeheader()
            writer.writerows(matches)
    (trial_dir / "truth_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path)
    parser.add_argument("truth_csv", type=Path)
    parser.add_argument("--tolerance-ms", type=float, default=80.0)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.trial_dir, args.truth_csv,
                              tolerance_ms=args.tolerance_ms), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
