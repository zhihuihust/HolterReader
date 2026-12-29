from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


SCHEMA_VERSION = "holter_reader_candidates_v1"
DEFAULT_ATRIAL_ESCAPE_LABELS: set[str] = set()
DEFAULT_VENTRICULAR_ESCAPE_LABELS: set[str] = set()


def generate_disease_candidates(
    summary_path: str | Path,
    final_beats_path: str | Path,
    patient_info_path: str | Path | None = None,
    *,
    atrial_escape_labels: set[str] | None = None,
    ventricular_escape_labels: set[str] | None = None,
) -> dict[str, Any]:
    summary_path = Path(summary_path)
    final_beats_path = Path(final_beats_path)
    patient_info = _load_optional_json(patient_info_path)
    summary = _load_summary(summary_path)
    beats = _load_final_beats(final_beats_path)
    label_distribution = _label_distribution(beats)

    atrial_escape_labels = atrial_escape_labels or DEFAULT_ATRIAL_ESCAPE_LABELS
    ventricular_escape_labels = ventricular_escape_labels or DEFAULT_VENTRICULAR_ESCAPE_LABELS

    candidates = [_dominant_rhythm_candidate()]
    if _positive_af(summary, label_distribution):
        candidates.append(
            _candidate(
                "atrial_fibrillation",
                "Atrial fibrillation or flutter",
                "rhythm",
                20,
                "summary.af_afl.event_count > 0 or Af/AFL labels in final_beats",
                ["summary.af_afl", "final_beats.final_symbol"],
            )
        )
    if _positive_ventricular(summary, label_distribution):
        candidates.append(
            _candidate(
                "ventricular_premature_beats",
                "Premature ventricular contractions",
                "ectopy",
                40,
                "summary.ventricular.total_beat_count > 0 or V/Ve labels in final_beats",
                ["summary.ventricular", "final_beats.final_symbol"],
            )
        )
    if _positive_atrial(summary, label_distribution):
        candidates.append(
            _candidate(
                "atrial_premature_beats",
                "Premature atrial contractions",
                "ectopy",
                30,
                "summary.atrial.total_beat_count > 0 or S/Se labels in final_beats",
                ["summary.atrial", "final_beats.final_symbol"],
            )
        )
    if _positive_pause(summary, beats):
        candidates.append(
            _candidate(
                "long_rr_or_pause",
                "Long RR intervals or pauses",
                "rr_interval",
                50,
                "summary.heart_rate_abnormality.pauses.event_count > 0 or rr_prev_ms >= 2000",
                ["summary.heart_rate_abnormality.pauses", "final_beats.rr_prev_ms"],
            )
        )
    if _count_labels(label_distribution, atrial_escape_labels) > 0:
        candidates.append(
            _candidate(
                "atrial_escape",
                "Atrial escape beats",
                "escape",
                60,
                "Configured atrial escape label present in final_beats",
                ["final_beats.final_symbol"],
            )
        )
    if _count_labels(label_distribution, ventricular_escape_labels) > 0:
        candidates.append(
            _candidate(
                "ventricular_escape",
                "Ventricular escape beats",
                "escape",
                70,
                "Configured ventricular escape label present in final_beats",
                ["final_beats.final_symbol"],
            )
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "summary": str(summary_path),
            "final_beats": str(final_beats_path),
            "patient_info": str(patient_info_path) if patient_info_path is not None else None,
        },
        "patient_info": patient_info,
        "label_distribution": label_distribution,
        "candidates": candidates,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HolterReader disease candidate list.")
    parser.add_argument("--summary", required=True, help="Path to precomputed summary.json.")
    parser.add_argument("--final-beats", required=True, help="Path to final_beats.csv.")
    parser.add_argument("--patient-info", default=None, help="Optional patient JSON file.")
    parser.add_argument("--out", required=True, help="Output JSON path.")
    parser.add_argument(
        "--atrial-escape-labels",
        default="",
        help="Comma-separated final_symbol labels treated as atrial escape beats.",
    )
    parser.add_argument(
        "--ventricular-escape-labels",
        default="",
        help="Comma-separated final_symbol labels treated as ventricular escape beats.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = generate_disease_candidates(
        args.summary,
        args.final_beats,
        args.patient_info,
        atrial_escape_labels=_parse_labels(args.atrial_escape_labels),
        ventricular_escape_labels=_parse_labels(args.ventricular_escape_labels),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


def _load_summary(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain a JSON object.")
    for key in ["heart_rate", "heart_rate_abnormality", "af_afl", "atrial", "ventricular"]:
        if key not in summary:
            raise ValueError(f"summary.json is missing required field: {key}")
    pauses = _nested(summary, "heart_rate_abnormality", "pauses")
    if not isinstance(pauses, dict):
        raise ValueError("summary.json is missing required field: heart_rate_abnormality.pauses")
    return summary


def _load_optional_json(path: str | Path | None) -> Any:
    if path is None:
        return None
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_final_beats(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "final_symbol" not in frame.columns:
        raise ValueError("final_beats.csv must contain 'final_symbol'.")
    frame["final_symbol"] = frame["final_symbol"].astype("string").str.strip()
    if frame["final_symbol"].isna().any():
        raise ValueError("final_beats.csv contains missing final_symbol values.")
    return frame


def _label_distribution(beats: pd.DataFrame) -> dict[str, int]:
    counts = beats["final_symbol"].value_counts(dropna=False)
    return {str(label): int(count) for label, count in counts.items()}


def _dominant_rhythm_candidate() -> dict[str, Any]:
    return _candidate(
        "dominant_rhythm",
        "Predominant rhythm",
        "rhythm",
        10,
        "Every report includes a predominant rhythm section.",
        ["summary.heart_rate", "final_beats.final_symbol"],
    )


def _candidate(
    candidate_id: str,
    name: str,
    category: str,
    priority: int,
    reason: str,
    source_refs: list[str],
) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "name": name,
        "category": category,
        "priority": priority,
        "positive": True,
        "reason": reason,
        "source_refs": source_refs,
    }


def _positive_af(summary: dict[str, Any], labels: dict[str, int]) -> bool:
    return _number(_nested(summary, "af_afl", "event_count")) > 0 or _count_labels(labels, {"Af", "AFL"}) > 0


def _positive_ventricular(summary: dict[str, Any], labels: dict[str, int]) -> bool:
    return _number(_nested(summary, "ventricular", "total_beat_count")) > 0 or _count_labels(labels, {"V", "Ve"}) > 0


def _positive_atrial(summary: dict[str, Any], labels: dict[str, int]) -> bool:
    return _number(_nested(summary, "atrial", "total_beat_count")) > 0 or _count_labels(labels, {"S", "Se"}) > 0


def _positive_pause(summary: dict[str, Any], beats: pd.DataFrame) -> bool:
    if _number(_nested(summary, "heart_rate_abnormality", "pauses", "event_count")) > 0:
        return True
    if "rr_prev_ms" not in beats.columns:
        return False
    rr_prev = pd.to_numeric(beats["rr_prev_ms"], errors="coerce")
    return bool((rr_prev >= 2000).any())


def _count_labels(label_distribution: dict[str, int], labels: set[str]) -> int:
    return sum(label_distribution.get(label, 0) for label in labels)


def _nested(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _number(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _parse_labels(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


if __name__ == "__main__":
    main()
