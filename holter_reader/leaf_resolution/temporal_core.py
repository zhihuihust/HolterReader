"""RR-based AF core candidates reused from the V4 temporal screening method.

These intervals are screening targets, not diagnostic labels. All thresholds and
boundary estimates are independent of reference beat annotations.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

def _fit_rr(values: np.ndarray, *, regular: bool) -> tuple[float, float] | None:
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 6:
        return None
    if regular:
        median = float(np.median(values))
        values = values[(values >= 0.8 * median) & (values <= 1.2 * median)]
        if values.size < 5:
            return None
    return float(np.mean(values)), max(float(np.std(values)), 60.0 if regular else 80.0)


def _log_likelihood(values: np.ndarray, parameters: tuple[float, float]) -> float:
    mean, spread = parameters
    return float(np.sum(-0.5 * ((values - mean) / spread) ** 2 - math.log(spread)))


def _boundary_index(
    seconds: np.ndarray, rr: np.ndarray, *, strong_start: float,
    strong_end: float, side: str,
) -> tuple[int | None, bool]:
    """Refine one strong-window edge using adjacent RR distributions."""
    if side == "start":
        regular = _fit_rr(rr[(seconds >= strong_start - 30) & (seconds < strong_start)], regular=True)
        irregular = _fit_rr(rr[(seconds >= strong_start + 10) &
                               (seconds < min(strong_start + 60, strong_end - 5))], regular=False)
        candidate_indices = np.flatnonzero((seconds >= strong_start) & (seconds <= strong_start + 8))
    else:
        regular = _fit_rr(rr[(seconds >= strong_end) & (seconds < strong_end + 30)], regular=True)
        irregular = _fit_rr(rr[(seconds >= max(strong_start + 5, strong_end - 60)) &
                               (seconds < strong_end - 10)], regular=False)
        candidate_indices = np.flatnonzero((seconds >= strong_end - 8) & (seconds <= strong_end + 8))
    if not candidate_indices.size:
        return None, False
    if regular is None or irregular is None:
        return int(candidate_indices[np.argmin(abs(seconds[candidate_indices] -
                                                    (strong_start if side == "start" else strong_end)))]), False
    scores: list[tuple[float, int]] = []
    for index in candidate_indices:
        boundary = seconds[index]
        if side == "start":
            left = rr[(seconds >= strong_start - 10) & (seconds < boundary)]
            right = rr[(seconds >= boundary) & (seconds < strong_start + 18)]
            score = _log_likelihood(left, regular) + _log_likelihood(right, irregular)
        else:
            left = rr[(seconds >= strong_end - 18) & (seconds < boundary)]
            right = rr[(seconds >= boundary) & (seconds < strong_end + 18)]
            score = _log_likelihood(left, irregular) + _log_likelihood(right, regular)
        scores.append((score, int(index)))
    return max(scores)[1], True


def af_core_candidates(leaf: pd.DataFrame, windows: list[dict]) -> list[dict]:
    """Find sustained strong-RR cores; uncertain edges remain outside the core."""
    strong = [item for item in windows if item.get("label") == "strong_af"]
    if not strong or leaf.empty:
        return []
    strong.sort(key=lambda item: pd.Timestamp(item["start_time"]))
    groups: list[list[dict]] = []
    for item in strong:
        if not groups or pd.Timestamp(item["start_time"]) > pd.Timestamp(groups[-1][-1]["end_time"]) + pd.Timedelta(seconds=5):
            groups.append([item])
        else:
            groups[-1].append(item)
    frame = leaf.sort_values("r_timestamp").reset_index(drop=True)
    timestamps = pd.to_datetime(frame["r_timestamp"])
    origin = timestamps.iloc[0]
    seconds = (timestamps - origin).dt.total_seconds().to_numpy(float)
    rr = pd.to_numeric(frame["rr_prev_ms"], errors="coerce").to_numpy(float)
    output: list[dict] = []
    for group in groups:
        start = pd.Timestamp(group[0]["start_time"])
        end = max(pd.Timestamp(item["end_time"]) for item in group)
        strong_start = float((start - origin).total_seconds())
        strong_end = float((end - origin).total_seconds())
        if strong_end - strong_start < 30:
            continue
        start_index, start_refined = _boundary_index(
            seconds, rr, strong_start=strong_start, strong_end=strong_end, side="start"
        )
        end_index, end_refined = _boundary_index(
            seconds, rr, strong_start=strong_start, strong_end=strong_end, side="end"
        )
        if start_index is None or end_index is None or end_index <= start_index:
            continue
        selected = frame.iloc[start_index:end_index]
        if len(selected) < 20:
            continue
        selected_rr = rr[start_index:end_index]
        positive = selected_rr[np.isfinite(selected_rr) & (selected_rr > 0)]
        output.append({
            "start_time": str(timestamps.iloc[start_index]),
            "end_time": str(timestamps.iloc[end_index]),
            "start_order": int(frame.iloc[start_index]["beat_order"]),
            "end_order_exclusive": int(frame.iloc[end_index]["beat_order"]),
            "beat_count": int(len(selected)),
            "strong_window_count": len(group),
            "strong_window_start": str(start),
            "strong_window_end": str(end),
            "boundary_refined": bool(start_refined and end_refined),
            "rr_median_ms": None if not positive.size else round(float(np.median(positive)), 1),
            "rr_cv": None if not positive.size else round(float(np.std(positive) / np.mean(positive)), 4),
            "interpretation": "sustained_RR_irregularity_candidate_not_diagnosis",
        })
    return output


def sustained_af_episode_candidates(leaf: pd.DataFrame, windows: list[dict],
                                    events: list[dict], *, guard_seconds: int = 30) -> list[dict]:
    """Keep a continuous RR event together when its window evidence is sustained.

    The broad event remains a candidate for Agent/FeatureDB review. Its first and
    last window are held out as transition guards, never silently labeled Af.
    Sparse strong windows alone must not fragment an otherwise continuous event.
    """
    if leaf.empty or not windows or not events:
        return []
    indexed = sorted(((pd.Timestamp(row["start_time"]), row) for row in windows),
                     key=lambda item: item[0])
    output = []
    previous_end = None
    for event in sorted(events, key=lambda item: pd.Timestamp(item["start_time"])):
        start, end = pd.Timestamp(event["start_time"]), pd.Timestamp(event["end_time"])
        if previous_end is not None and start < previous_end:
            continue
        previous_end = end
        if (end - start).total_seconds() < 600 or int(event.get("strong_windows") or 0) < 10:
            continue
        selected = [row for timestamp, row in indexed if start <= timestamp < end]
        if len(selected) < 20:
            continue
        supporting = sum(row.get("label") in {"strong_af", "possible_af"} for row in selected)
        support_fraction = supporting / len(selected)
        longest_negative = current_negative = 0
        for row in selected:
            current_negative = current_negative + 1 if row.get("label") == "non_af" else 0
            longest_negative = max(longest_negative, current_negative)
        if support_fraction < .90 or longest_negative > 12:
            continue
        core_start = start + pd.Timedelta(seconds=guard_seconds)
        core_end = end - pd.Timedelta(seconds=guard_seconds)
        if core_end <= core_start:
            continue
        timestamps = pd.to_datetime(leaf["r_timestamp"], format="mixed")
        count = int(((timestamps >= core_start) & (timestamps < core_end)).sum())
        if count < 100:
            continue
        output.append({
            "start_time": str(core_start), "end_time": str(core_end),
            "event_start_time": str(start), "event_end_time": str(end),
            "beat_count": count, "strong_window_count": int(event["strong_windows"]),
            "window_count": len(selected), "supporting_window_fraction": round(support_fraction, 4),
            "longest_non_af_window_run": longest_negative,
            "boundary_guard_seconds": guard_seconds, "boundary_refined": False,
            "interpretation": "continuous_RR_episode_candidate_not_diagnosis",
        })
    return output
