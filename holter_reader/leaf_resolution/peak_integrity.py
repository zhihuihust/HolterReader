"""Local screening for an extra R detection between two real beats.

This is a quality flag, not a diagnostic label. An interpolated ectopic beat
can also divide a normal RR interval, so the signal slope check is essential.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.preprocessing.edf_reader import EdfReader
from holter_reader.preprocessing.recording_reader import infer_lead_map, open_recording
from holter_reader.preprocessing.processing import _bandpass


class SuspectedExtraR(ValueError):
    """An early split would consist entirely of likely extra R detections."""


def _slope_at(signal: np.ndarray, center_ms: float, start_ms: int, fs_hz: float) -> float | None:
    center = int(round((center_ms - start_ms) * fs_hz / 1000))
    radius = max(2, int(round(.055 * fs_hz)))
    part = signal[max(0, center - radius):min(len(signal), center + radius + 1)]
    if len(part) < 4 or not np.all(np.isfinite(part)):
        return None
    return float(np.max(np.abs(np.diff(part))))


def review_peak_integrity(frame: pd.DataFrame, orders: list[int],
                          reference_orders: list[int], edf_path: Path | None,
                          lead_map: dict[str, str] | None = None) -> dict:
    """Screen a small bucket using pair-sum timing and R slopes across available leads."""
    if edf_path is None or "r_peak_ms" not in frame:
        return {"status": "unavailable", "suspected_extra_r_orders": []}
    sequence = frame.sort_values("beat_order").reset_index(drop=True)
    positions = {int(order): i for i, order in enumerate(sequence["beat_order"])}
    reference = set(map(int, reference_orders))
    lead_map = infer_lead_map(edf_path) if lead_map is None else lead_map
    reader = open_recording(edf_path, edf_reader=EdfReader)
    members = []
    for order in orders:
        pos = positions.get(int(order))
        if pos is None or pos == 0 or pos + 1 >= len(sequence):
            continue
        before, target, after = (sequence.iloc[pos - 1], sequence.iloc[pos], sequence.iloc[pos + 1])
        local = sequence.iloc[max(0, pos - 20):min(len(sequence), pos + 21)]
        local_rr = pd.to_numeric(local.loc[local["beat_order"].isin(reference), "rr_prev_ms"],
                                 errors="coerce")
        local_rr = local_rr[np.isfinite(local_rr) & (local_rr > 0)]
        if len(local_rr) < 8:
            continue
        baseline = float(local_rr.median())
        rr_prev = float(target["rr_prev_ms"])
        rr_next = float(target["rr_next_ms"])
        pair_split = (np.isfinite(rr_prev) and np.isfinite(rr_next)
                      and rr_prev > 0 and rr_next > 0
                      and abs(rr_prev + rr_next - baseline) <= .10 * baseline
                      and max(rr_prev, rr_next) < .85 * baseline)
        # Only a short pair that replaces one local interval can be an extra R
        # under this screen. Avoid EDF reads for all other members.
        if not pair_split:
            continue
        centers = [float(row["r_peak_ms"]) for row in (before, target, after)]
        start_ms = int(centers[0] - 150)
        end_ms = int(centers[2] + 150)
        slope_ratios = {}
        for alias, channel in lead_map.items():
            window = reader.read_window(start_ms, end_ms, labels=[channel])[0]
            if window.values.size < 30:
                continue
            signal = _bandpass(window.values, window.fs_hz)
            slopes = [_slope_at(signal, center, start_ms, window.fs_hz) for center in centers]
            if any(value is None for value in slopes):
                continue
            neighbor = max(slopes[0], slopes[2])
            if neighbor > 0:
                slope_ratios[alias] = round(slopes[1] / neighbor, 3)
        low_slope = bool(slope_ratios) and len(slope_ratios) >= min(2, len(lead_map)) and max(slope_ratios.values()) < .30
        members.append({"beat_order": int(order), "rr_prev_ms": round(rr_prev, 1),
                        "rr_next_ms": round(rr_next, 1),
                        "local_reference_rr_ms": round(baseline, 1),
                        "rr_pair_matches_reference": bool(pair_split),
                        "r_slope_ratio_to_neighbors_by_lead": slope_ratios,
                        "low_r_slope_across_leads": bool(low_slope),
                        "suspected_extra_r": bool(pair_split and low_slope)})
    suspects = [item["beat_order"] for item in members if item["suspected_extra_r"]]
    return {"status": "screened", "assessed_count": len(members),
            "suspected_extra_r_orders": suspects, "members": members,
            "interpretation": "A short RR pair summing to the local reference plus weak candidate R slopes across leads suggests an extra R detection. This is a screening flag, not proof; do not call these beats early without independent waveform confirmation."}
