"""RR-based temporal candidates for reviewing heterogeneous AF-like leaves.

These intervals are screening targets, not diagnostic labels. All thresholds and
boundary estimates are independent of reference beat annotations.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def af_event_bucket_groups(
    leaf: pd.DataFrame,
    events: list[dict],
    rr_class_by_order: dict[int, str],
    rr_ratio_by_order: dict[int, float],
    *,
    background_minutes: int = 30,
    edge_seconds: int = 30,
    edge_step_seconds: int = 10,
) -> list[dict]:
    """Build disjoint AF event, boundary, and outside candidates.

    The merged RR2D event is screening context, not a final diagnosis. Strong
    windows must not be the only beats eligible for an AF background label.
    No reference annotations or final symbols are used here.
    """
    if not events:
        return []
    bounds = sorted(
        (pd.Timestamp(event["start_time"]), pd.Timestamp(event["end_time"]), event)
        for event in events
    )
    if any(end <= start for start, end, _ in bounds):
        raise ValueError("AF event has an invalid time range")
    if any(bounds[index][0] < bounds[index - 1][1] for index in range(1, len(bounds))):
        raise ValueError("AF events overlap")
    grouped: dict[str, dict] = {}
    for _, row in leaf.sort_values("r_timestamp").iterrows():
        order = int(row["beat_order"])
        timestamp = pd.Timestamp(row["r_timestamp"])
        event_index = next((index for index, (start, end, _) in enumerate(bounds, 1)
                            if start <= timestamp < end), None)
        rr_class = rr_class_by_order.get(order, "")
        ratio = rr_ratio_by_order.get(order)
        strong_early = (rr_class == "early" and ratio is not None
                        and np.isfinite(ratio) and float(ratio) <= 0.70)
        if event_index is None:
            region = sum(timestamp >= end for _, end, _ in bounds)
            region_start = bounds[region - 1][1] if region else pd.Timestamp(leaf["r_timestamp"].min())
            chunk = max(0, int((timestamp - region_start).total_seconds() //
                               (background_minutes * 60))) + 1
            role = "early_strong" if strong_early else "early_weak" if rr_class == "early" else "regular"
            key = f"outside_{region + 1:02d}_{chunk:02d}_{role}"
            candidate_group = f"outside_{role}"
            context = {"temporal_role": "outside", "outside_role": role,
                       "outside_region": region + 1, "af_event_index": None}
        else:
            start, end, event = bounds[event_index - 1]
            from_start = (timestamp - start).total_seconds()
            until_end = (end - timestamp).total_seconds()
            if from_start < edge_seconds:
                edge = int(from_start // edge_step_seconds) + 1
                role = "early_strong" if strong_early else "other"
                key = f"event_{event_index:02d}_start_{edge:02d}_{role}"
                candidate_group = "AF_boundary"
                temporal_role = "start_boundary"
            elif until_end <= edge_seconds:
                edge = int((edge_seconds - until_end) // edge_step_seconds) + 1
                role = "early_strong" if strong_early else "other"
                key = f"event_{event_index:02d}_end_{edge:02d}_{role}"
                candidate_group = "AF_boundary"
                temporal_role = "end_boundary"
            else:
                chunk = int((from_start - edge_seconds) // (background_minutes * 60)) + 1
                key = f"event_{event_index:02d}_background_{chunk:02d}"
                candidate_group = "AF"
                temporal_role = "af_background"
            context = {"temporal_role": temporal_role, "af_event_index": event_index,
                       "af_event_start": str(start), "af_event_end": str(end),
                       "af_event_window_count": event.get("window_count"),
                       "af_event_strong_windows": event.get("strong_windows")}
        if key not in grouped:
            grouped[key] = {"role": key, "candidate_group": candidate_group,
                            "beat_orders": [], **context}
        grouped[key]["beat_orders"].append(order)
    return list(grouped.values())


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
