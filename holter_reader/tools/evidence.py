from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from statistics import median

import numpy as np
import pandas as pd

from holter_reader.workspace.data import slice_by_time, valid_rr_frame
from holter_reader.workspace.het import format_ts


@dataclass(frozen=True, slots=True)
class EvidenceConfig:
    window_minutes: int = 5
    step_minutes: int = 1
    min_persistent_minutes: int = 10
    min_rr_count: int = 20
    cluster_gap_minutes: int = 8
    center_shift_ms: float = 120.0
    width_shift_ms: float = 80.0
    trend_shift_ms: float = 160.0
    outlier_ratio_shift: float = 0.08
    strong_single_multiplier: float = 1.8

    def to_dict(self) -> dict:
        return asdict(self)


def discover_evidence(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, config: EvidenceConfig) -> dict:
    segment = slice_by_time(df, start, end)
    valid = valid_rr_frame(segment)
    windows = _build_windows(valid, start, end, config)
    candidates, raw_evidences = _detect_candidate_boundaries(windows, config)
    rr_summary = compute_rr_summary(df, start, end)
    return {
        "rr_summary": rr_summary,
        "hr_summary": compute_hr_summary(df, start, end),
        "sqi_summary": compute_sqi_summary(segment),
        "preliminary_label_distribution": preliminary_label_distribution(segment),
        "event_density_summary": compute_event_density(df, start, end),
        "lorenz_features": compute_lorenz_features(df, start, end),
        "candidate_boundaries": candidates,
        "candidate_evidences": raw_evidences,
        "evidence_windows": windows,
        "raw_tool_output_ids": [],
        "figure_ids": [],
    }


def compute_rr_summary(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    valid = valid_rr_frame(slice_by_time(df, start, end))
    values = valid["rr_prev_ms"].dropna().astype(float).to_numpy()
    if values.size == 0:
        return _empty_stats(start, end)
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    iqr = float(q75 - q25)
    rmssd = float(np.sqrt(np.mean(np.diff(values) ** 2))) if values.size > 1 else None
    return {
        "start": format_ts(start),
        "end": format_ts(end),
        "rr_count": int(values.size),
        "rr_min_ms": _round(float(np.min(values))),
        "rr_max_ms": _round(float(np.max(values))),
        "rr_mean_ms": _round(float(np.mean(values))),
        "rr_median_ms": _round(float(q50)),
        "q25_ms": _round(float(q25)),
        "q75_ms": _round(float(q75)),
        "iqr_ms": _round(iqr),
        "niqr": _round(iqr / max(float(q50), 1.0), 4),
        "rmssd_ms": _round(rmssd),
        "irregularity_index": _round((rmssd or 0.0) / max(float(q50), 1.0), 4),
    }


def compute_hr_summary(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    valid = valid_rr_frame(slice_by_time(df, start, end))
    rr = valid["rr_prev_ms"].dropna().astype(float).to_numpy()
    hr = 60000.0 / rr if rr.size else np.asarray([], dtype=float)
    if hr.size == 0:
        return {"start": format_ts(start), "end": format_ts(end), "hr_count": 0}
    q25, q50, q75 = np.percentile(hr, [25, 50, 75])
    return {
        "start": format_ts(start),
        "end": format_ts(end),
        "hr_count": int(hr.size),
        "hr_min_bpm": _round(float(np.min(hr))),
        "hr_max_bpm": _round(float(np.max(hr))),
        "hr_mean_bpm": _round(float(np.mean(hr))),
        "hr_median_bpm": _round(float(q50)),
        "hr_q25_bpm": _round(float(q25)),
        "hr_q75_bpm": _round(float(q75)),
    }


def compute_sqi_summary(segment: pd.DataFrame) -> dict:
    total = int(len(segment))
    valid = int(segment["valid"].map(lambda value: str(value).lower() in {"true", "1"} if not isinstance(value, bool) else value).sum()) if total else 0
    return {
        "source": "preprocess_valid_flag",
        "rr_count": len(valid_rr_frame(segment)) if total else 0,
        "beat_count": total,
        "valid_beat_count": valid,
        "invalid_beat_count": total - valid,
        "valid_ratio": _round(valid / total, 4) if total else None,
    }


def preliminary_label_distribution(segment: pd.DataFrame) -> dict:
    for column in ("preliminary_label", "beat_label", "label", "rhythm_label"):
        if column in segment.columns:
            counts = segment[column].fillna("").astype(str).value_counts().to_dict()
            return {str(key): int(value) for key, value in counts.items() if str(key)}
    return {}


def compute_event_density(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    valid = valid_rr_frame(slice_by_time(df, start, end))
    values = valid["rr_prev_ms"].dropna().astype(float).to_numpy()
    duration_minutes = max((end - start).total_seconds() / 60.0, 1e-6)
    if values.size == 0:
        return {"start": format_ts(start), "end": format_ts(end), "rr_count": 0}
    short = values < 600.0
    long = values > 1200.0
    very_long = values > 2000.0
    diffs = np.abs(np.diff(values)) if values.size > 1 else np.asarray([], dtype=float)
    abrupt = diffs > 250.0
    return {
        "start": format_ts(start),
        "end": format_ts(end),
        "duration_minutes": _round(duration_minutes),
        "rr_count": int(values.size),
        "short_rr_count": int(np.sum(short)),
        "long_rr_count": int(np.sum(long)),
        "very_long_rr_count": int(np.sum(very_long)),
        "abrupt_rr_change_count": int(np.sum(abrupt)),
        "short_rr_per_min": _round(float(np.sum(short)) / duration_minutes, 4),
        "long_rr_per_min": _round(float(np.sum(long)) / duration_minutes, 4),
        "abrupt_change_per_min": _round(float(np.sum(abrupt)) / duration_minutes, 4),
    }


def compute_lorenz_features(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    valid = valid_rr_frame(slice_by_time(df, start, end))
    values = valid["rr_prev_ms"].dropna().astype(float).to_numpy()
    if values.size < 3:
        return {"start": format_ts(start), "end": format_ts(end), "rr_pair_count": max(0, values.size - 1)}
    diff = np.diff(values)
    sd1 = float(np.sqrt(np.var(diff) / 2.0))
    sd2 = float(np.sqrt(max(0.0, 2.0 * np.var(values) - 0.5 * np.var(diff))))
    return {
        "start": format_ts(start),
        "end": format_ts(end),
        "rr_pair_count": int(values.size - 1),
        "sd1_ms": _round(sd1),
        "sd2_ms": _round(sd2),
        "sd1_sd2_ratio": _round(sd1 / max(sd2, 1e-6), 4),
    }


def _build_windows(valid: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, config: EvidenceConfig) -> list[dict]:
    windows: list[dict] = []
    cursor = start
    index = 0
    while cursor < end:
        window_end = min(cursor + pd.Timedelta(minutes=config.window_minutes), end)
        window = valid[(valid["r_timestamp"] >= cursor) & (valid["r_timestamp"] <= window_end)]
        values = window["rr_prev_ms"].dropna().astype(float).to_numpy()
        item = {
            "index": index,
            "start": format_ts(cursor),
            "end": format_ts(window_end),
            "rr_count": int(values.size),
            "sufficient": bool(values.size >= config.min_rr_count),
            "center_ms": None,
            "width_ms": None,
            "outlier_ratio": None,
            "inner_slope_ms_per_min": None,
        }
        if values.size >= config.min_rr_count:
            q25, q50, q75 = np.percentile(values, [25, 50, 75])
            iqr = float(q75 - q25)
            lower = float(q25 - 1.5 * max(iqr, 1.0))
            upper = float(q75 + 1.5 * max(iqr, 1.0))
            item.update(
                {
                    "center_ms": float(q50),
                    "width_ms": iqr,
                    "outlier_ratio": float(np.mean((values < lower) | (values > upper))),
                    "inner_slope_ms_per_min": _inner_slope(window, cursor),
                }
            )
        windows.append(item)
        index += 1
        cursor += pd.Timedelta(minutes=config.step_minutes)
    return windows


def _detect_candidate_boundaries(windows: list[dict], config: EvidenceConfig) -> tuple[list[dict], list[dict]]:
    evidences: list[dict] = []
    for evidence_type, threshold in (
        ("center_shift", config.center_shift_ms),
        ("width_shift", config.width_shift_ms),
        ("outlier_density_shift", config.outlier_ratio_shift),
    ):
        evidences.extend(_pairwise_evidence(windows, config, evidence_type, threshold))
    evidences.extend(_trend_evidence(windows, config))
    for index, evidence in enumerate(evidences, 1):
        evidence["evidence_id"] = f"ev_{index:04d}"
    return _cluster_evidences(evidences, config), evidences


def _pairwise_evidence(windows: list[dict], config: EvidenceConfig, evidence_type: str, threshold: float) -> list[dict]:
    min_count = max(1, ceil(config.min_persistent_minutes / config.step_minutes))
    metric = {"center_shift": "center_ms", "width_shift": "width_ms", "outlier_density_shift": "outlier_ratio"}[evidence_type]
    results: list[dict] = []
    for index in range(min_count, len(windows)):
        previous = _valid_values(window.get(metric) for window in windows[index - min_count:index])
        current = _valid_values(window.get(metric) for window in windows[index:index + min_count])
        if len(previous) < max(2, min_count // 2) or len(current) < max(2, min_count // 2):
            continue
        before = float(median(previous))
        after = float(median(current))
        delta = after - before
        score = abs(delta) / max(float(threshold), 1e-6)
        if score < 1.0:
            continue
        time = windows[index]["start"]
        results.append(
            {
                "evidence_id": "",
                "evidence_type": evidence_type,
                "time": time,
                "start": windows[max(0, index - min_count)]["start"],
                "end": windows[min(len(windows) - 1, index + min_count - 1)]["end"],
                "score": _round(score, 4),
                "strength": "strong" if score >= config.strong_single_multiplier else "medium",
                "direction": "increase" if delta > 0 else "decrease",
                "reason": _evidence_reason(evidence_type, before, after, delta),
                "suggested_tool": "get_rr_trend" if evidence_type != "outlier_density_shift" else "get_lorenz_plot",
            }
        )
    return results


def _trend_evidence(windows: list[dict], config: EvidenceConfig) -> list[dict]:
    min_count = max(3, ceil(config.min_persistent_minutes / config.step_minutes))
    results: list[dict] = []
    for index in range(0, max(0, len(windows) - min_count + 1)):
        run = windows[index:index + min_count]
        values = _valid_values(window.get("center_ms") for window in run)
        if len(values) < max(3, len(run) // 2):
            continue
        delta = values[-1] - values[0]
        score = abs(delta) / max(config.trend_shift_ms, 1e-6)
        if score < 1.0 or not _direction_consistent(values):
            continue
        results.append(
            {
                "evidence_id": "",
                "evidence_type": "center_trend",
                "time": run[len(run) // 2]["start"],
                "start": run[0]["start"],
                "end": run[-1]["end"],
                "score": _round(score, 4),
                "strength": "strong" if score >= config.strong_single_multiplier else "medium",
                "direction": "increase" if delta > 0 else "decrease",
                "reason": f"The main RR band {'rose' if delta > 0 else 'fell'} steadily over a prolonged interval by approximately {abs(delta):.1f} ms.",
                "suggested_tool": "get_rr_trend",
            }
        )
    return results


def _cluster_evidences(evidences: list[dict], config: EvidenceConfig) -> list[dict]:
    if not evidences:
        return []
    ordered = sorted(evidences, key=lambda item: pd.Timestamp(item["time"]))
    clusters: list[list[dict]] = []
    current = [ordered[0]]
    max_gap = pd.Timedelta(minutes=config.cluster_gap_minutes)
    for evidence in ordered[1:]:
        if pd.Timestamp(evidence["time"]) - pd.Timestamp(current[-1]["time"]) <= max_gap:
            current.append(evidence)
        else:
            clusters.append(current)
            current = [evidence]
    clusters.append(current)
    candidates: list[dict] = []
    for index, cluster in enumerate(clusters, 1):
        strongest = max(cluster, key=lambda item: float(item["score"]))
        type_count = len({item["evidence_type"] for item in cluster})
        strong_count = sum(1 for item in cluster if item["strength"] == "strong")
        grade = "A" if type_count >= 2 or strong_count >= 1 else "B"
        candidates.append(
            {
                "candidate_id": f"cand_{index:03d}",
                "time": strongest["time"],
                "start": min(cluster, key=lambda item: pd.Timestamp(item["start"]))["start"],
                "end": max(cluster, key=lambda item: pd.Timestamp(item["end"]))["end"],
                "grade": grade,
                "score": _round(sum(float(item["score"]) for item in cluster), 4),
                "evidence_count": len(cluster),
                "evidence_types": sorted({item["evidence_type"] for item in cluster}),
                "evidence_ids": [item["evidence_id"] for item in cluster],
                "reason": " ".join(item["reason"] for item in sorted(cluster, key=lambda item: float(item["score"]), reverse=True)[:4]),
            }
        )
    return candidates


def _empty_stats(start: pd.Timestamp, end: pd.Timestamp) -> dict:
    return {"start": format_ts(start), "end": format_ts(end), "rr_count": 0}


def _inner_slope(segment: pd.DataFrame, start: pd.Timestamp) -> float | None:
    if len(segment) < 3:
        return None
    times = (segment["r_timestamp"] - start).dt.total_seconds().to_numpy(dtype=float) / 60.0
    values = segment["rr_prev_ms"].astype(float).to_numpy()
    if np.max(times) - np.min(times) < 1e-6:
        return None
    try:
        return float(np.polyfit(times, values, 1)[0])
    except np.linalg.LinAlgError:
        return None


def _valid_values(values) -> list[float]:
    return [float(value) for value in values if value is not None and np.isfinite(value)]


def _direction_consistent(values: list[float]) -> bool:
    if len(values) < 3:
        return False
    diffs = np.diff(np.asarray(values, dtype=float))
    required = max(2, int(np.ceil(len(diffs) * 0.65)))
    return int(np.sum(diffs > 0)) >= required or int(np.sum(diffs < 0)) >= required


def _evidence_reason(evidence_type: str, before: float, after: float, delta: float) -> str:
    direction = "increased" if delta > 0 else "decreased"
    if evidence_type == "center_shift":
        return f"Main band level {direction}. Median RR shifted from approximately {before:.1f} ms to {after:.1f} ms across windows."
    if evidence_type == "width_shift":
        return f"Main band width {direction}. RR IQR shifted from approximately {before:.1f} ms to {after:.1f} ms across windows."
    return f"Outlier density {direction}. The outlier fraction changed from approximately {before:.3f} to {after:.3f} across windows."


def _round(value: float | None, digits: int = 2) -> float | int | None:
    if value is None:
        return None
    rounded = round(float(value), digits)
    return int(rounded) if rounded.is_integer() else rounded
