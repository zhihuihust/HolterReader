"""FeatureDB measurements for real beats and EDF-derived bucket templates.

This adapter deliberately does not infer a beat class.  The supplied R-peak
position comes from preprocessing; FeatureDB only delineates its local ECG.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.preprocessing.recording_reader import lead_map_from_header, open_recording

from holter_reader.tools.quality import qrs_boundary_quality



TEMPLATE_RATE_HZ = 500
TEMPLATE_PRE_MS = 400
TEMPLATE_POST_MS = 800


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def extract_representative_beat(
    edf_path: Path,
    *,
    r_peak_ms: float,
    preceding_rr_ms: float,
    channel: str | None = None,
) -> dict:
    """Measure a single R-aligned beat; report failures as unavailable evidence."""
    if not math.isfinite(r_peak_ms) or not math.isfinite(preceding_rr_ms) or preceding_rr_ms <= 0:
        return {"status": "unavailable", "reason": "R-peak or preceding RR is invalid"}
    reader = open_recording(edf_path)
    channel = channel or next(iter(lead_map_from_header(reader.header).values()))
    start_ms = max(0, int(r_peak_ms) - 400)
    end_ms = min(int(reader.header.duration_s * 1000), int(r_peak_ms) + 800)
    if r_peak_ms - start_ms < 300 or end_ms - r_peak_ms < 450:
        return {"status": "unavailable", "reason": "Representative beat is too close to the recording edge"}
    window = reader.read_window(start_ms, end_ms, labels=[channel])[0]
    if len(window.values) < 20 or not np.all(np.isfinite(window.values)) or float(np.std(window.values)) < 1e-8:
        return {"status": "unavailable", "reason": "ECG window is incomplete or flat"}

    from holter_reader.tools.delineator.ECGAvgBeat import extract_features
    from holter_reader.tools.delineator.NormalizeTools import normalize_sig_hist
    from holter_reader.tools.delineator.ResampleTools import resample_interp
    from holter_reader.tools.delineator.SingleBeatBounds import dwt_ecg_delineator

    output_rate = 500
    ecg = np.asarray(resample_interp(window.values, window.fs_hz, output_rate), dtype=float)
    ecg = np.asarray(normalize_sig_hist(ecg, TH=0.01), dtype=float)
    peak_index = int(round((r_peak_ms - start_ms) * output_rate / 1000))
    if peak_index <= 0 or peak_index >= len(ecg):
        return {"status": "unavailable", "reason": "R-peak falls outside extracted waveform"}
    try:
        bounds = dwt_ecg_delineator(ecg, peak_index, output_rate)
        features = extract_features(
            ecg,
            bounds["ECG_P_Onset"], bounds["ECG_P_Offset"],
            bounds["ECG_R_Onset"], bounds["ECG_R_Offset"],
            bounds["ECG_T_Onset"], bounds["ECG_T_Offset"],
            output_rate, preceding_rr_ms * output_rate / 1000,
        )
    except Exception as exc:
        return {"status": "unavailable", "reason": f"FeatureDB delineation failed: {type(exc).__name__}: {exc}"}

    qrs_onset = float(bounds["ECG_R_Onset"])
    t_offset = float(bounds["ECG_T_Offset"])
    qt_ms = round((t_offset - qrs_onset) * 1000 / output_rate) if math.isfinite(qrs_onset) and math.isfinite(t_offset) and t_offset > qrs_onset else None
    corrected = {
        "HR_bpm": round(60000 / preceding_rr_ms),
        "QT_ms": qt_ms,
        "QTc_Bazett_ms": round(qt_ms / math.sqrt(preceding_rr_ms / 1000)) if qt_ms is not None else None,
    }
    measured_features = _jsonable(features)
    # FeatureDB's legacy QT is measured from QRS offset (JT), and its HR/QTc
    # formulas treat an RR sample count as milliseconds. Expose corrected
    # values in one unambiguous location instead.
    for legacy_field in ("QT", "QTc", "HR"):
        measured_features.pop(legacy_field, None)
    return {
        "status": "ok",
        "channel": channel,
        "r_peak_ms": r_peak_ms,
        "preceding_rr_ms": preceding_rr_ms,
        "sampling_rate_hz": output_rate,
        "boundaries": _jsonable(bounds),
        "features": measured_features,
        "boundary_quality": qrs_boundary_quality(bounds, r_index=peak_index,
                                                  sampling_rate_hz=output_rate),
        "corrected_metrics": corrected,
        "measurement_scope": "one representative beat; no diagnostic class assigned",
        "quality_flags": ["automatic_waveform_boundaries_unverified", "amplitudes_are_relative_after_normalization"],
    }


def _evenly_spaced_indices(count: int, limit: int) -> list[int]:
    if count <= limit:
        return list(range(count))
    return sorted({int(round(value)) for value in np.linspace(0, count - 1, limit)})


def _compact_measurement(measurement: dict) -> dict:
    if measurement.get("status") != "ok":
        return {"status": measurement.get("status", "unavailable"),
                "reason": measurement.get("reason", "measurement failed")}
    features = measurement.get("features") or {}
    compact = {"status": "ok"}
    for group, keys in {
        "P": ("exist", "duration", "direction"),
        "PR": ("computable", "interval"),
        "QRS": ("QRSDuration", "QRSPrinciple"),
        "ST": ("computable", "duration", "form"),
        "T": ("exist", "duration", "direction"),
    }.items():
        values = features.get(group)
        if isinstance(values, dict):
            compact[group] = {key: values.get(key) for key in keys if key in values}
    compact["QT_ms"] = (measurement.get("corrected_metrics") or {}).get("QT_ms")
    if "boundary_quality" in measurement:
        compact["boundary_quality"] = measurement["boundary_quality"]
    return compact


def extract_bucket_template(
    edf_path: Path,
    rows: pd.DataFrame,
    *,
    channel: str | None = None,
    max_template_beats: int = 16,
    max_member_checks: int = 3,
) -> dict:
    """Build a physical-scale R-aligned median from real bucket members and measure it.

    The source is the EDF, not the unit-normalized morphology vector. The
    returned compact summary is suitable for an LLM; full measurements remain
    available under ``detail`` for audit.
    """
    if max_template_beats < 1 or max_member_checks < 0:
        raise ValueError("sample limits must be positive/nonnegative")
    required = {"beat_order", "r_peak_ms", "rr_prev_ms"}
    if not required.issubset(rows.columns):
        return {"status": "unavailable", "reason": "Bucket rows lack beat/R/RR fields"}
    valid = rows.copy()
    if "valid" in valid:
        valid = valid[valid["valid"].astype(str).str.lower().isin({"true", "1", "yes"})]
    valid["r_peak_ms"] = pd.to_numeric(valid["r_peak_ms"], errors="coerce")
    valid["rr_prev_ms"] = pd.to_numeric(valid["rr_prev_ms"], errors="coerce")
    valid = valid[
        np.isfinite(valid["r_peak_ms"]) & np.isfinite(valid["rr_prev_ms"])
        & (valid["rr_prev_ms"] > 0)
    ].sort_values("beat_order")
    if valid.empty:
        return {"status": "unavailable", "reason": "No valid bucket members with R and RR"}
    selected = valid.iloc[_evenly_spaced_indices(len(valid), max_template_beats)]
    try:
        reader = open_recording(edf_path)
        channel = channel or next(iter(lead_map_from_header(reader.header).values()))
        signal_spec = reader.header.signal(channel)
        channel_fs = signal_spec.samples_per_record / reader.header.duration_per_record_s
    except Exception as exc:
        return {"status": "unavailable", "reason": f"EDF/channel unavailable: {type(exc).__name__}: {exc}"}
    offsets = np.arange(-TEMPLATE_PRE_MS * TEMPLATE_RATE_HZ // 1000,
                        TEMPLATE_POST_MS * TEMPLATE_RATE_HZ // 1000) / TEMPLATE_RATE_HZ
    strips: list[np.ndarray] = []
    used_rows: list[dict] = []
    failures: list[dict] = []
    recording_ms = reader.header.duration_s * 1000
    margin_ms = int(math.ceil(1000 / channel_fs)) + 2
    for _, row in selected.iterrows():
        order = int(row["beat_order"])
        r_peak_ms = float(row["r_peak_ms"])
        start_ms = max(0, int(math.floor(r_peak_ms - TEMPLATE_PRE_MS)) - margin_ms)
        end_ms = min(int(recording_ms), int(math.ceil(r_peak_ms + TEMPLATE_POST_MS)) + margin_ms)
        if r_peak_ms - TEMPLATE_PRE_MS < 0 or r_peak_ms + TEMPLATE_POST_MS > recording_ms:
            failures.append({"beat_order": order, "reason": "recording_edge"})
            continue
        try:
            window = reader.read_window(start_ms, end_ms, labels=[channel])[0]
            samples = np.asarray(window.values, dtype=float)
            fs = float(window.fs_hz)
            sample_start_ms = math.floor(start_ms * fs / 1000) * 1000 / fs
            source_ms = sample_start_ms + np.arange(len(samples)) * 1000 / fs
            target_ms = r_peak_ms + offsets * 1000
            if (
                samples.size < 20 or not np.all(np.isfinite(samples))
                or fs <= 0 or target_ms[0] < source_ms[0]
                or target_ms[-1] > source_ms[-1]
            ):
                raise ValueError("incomplete_or_nonfinite_window")
            strip = np.interp(target_ms, source_ms, samples)
            strip -= float(np.median(strip[:50]))
            if float(np.std(strip)) < 1e-8:
                raise ValueError("flat_window")
            strips.append(strip)
            used_rows.append({"beat_order": order, "r_peak_ms": r_peak_ms,
                              "rr_prev_ms": float(row["rr_prev_ms"])})
        except Exception as exc:
            failures.append({"beat_order": order, "reason": f"{type(exc).__name__}: {exc}"})
    if not strips:
        return {"status": "unavailable", "reason": "No usable aligned EDF strips",
                "selected_beat_count": len(selected), "failures": failures}
    stack = np.stack(strips)
    template_raw = np.median(stack, axis=0)
    median_rr_ms = float(np.median([item["rr_prev_ms"] for item in used_rows]))
    from holter_reader.tools.delineator.NormalizeTools import normalize_sig_hist
    from holter_reader.tools.delineator.ECGAvgBeat import extract_features
    from holter_reader.tools.delineator.SingleBeatBounds import dwt_ecg_delineator
    normalized = np.asarray(normalize_sig_hist(template_raw.copy(), TH=0.01), dtype=float)
    peak_index = TEMPLATE_PRE_MS * TEMPLATE_RATE_HZ // 1000
    try:
        bounds = dwt_ecg_delineator(normalized, peak_index, TEMPLATE_RATE_HZ)
        features = extract_features(
            normalized, bounds["ECG_P_Onset"], bounds["ECG_P_Offset"],
            bounds["ECG_R_Onset"], bounds["ECG_R_Offset"],
            bounds["ECG_T_Onset"], bounds["ECG_T_Offset"],
            TEMPLATE_RATE_HZ, median_rr_ms * TEMPLATE_RATE_HZ / 1000,
        )
        qrs_start = float(bounds["ECG_R_Onset"])
        t_end = float(bounds["ECG_T_Offset"])
        qt_ms = round((t_end - qrs_start) * 1000 / TEMPLATE_RATE_HZ) if (
            math.isfinite(qrs_start) and math.isfinite(t_end) and t_end > qrs_start
        ) else None
        measured = _jsonable(features)
        for legacy_field in ("QT", "QTc", "HR"):
            measured.pop(legacy_field, None)
        template_measurement = {
            "status": "ok", "features": measured,
            "boundaries": _jsonable(bounds),
            "boundary_quality": qrs_boundary_quality(
                bounds, r_index=peak_index, sampling_rate_hz=TEMPLATE_RATE_HZ,
            ),
            "corrected_metrics": {"QT_ms": qt_ms},
        }
    except Exception as exc:
        template_measurement = {"status": "unavailable",
                                "reason": f"FeatureDB template delineation failed: {type(exc).__name__}: {exc}"}
    correlations = []
    centered_template = template_raw - float(np.mean(template_raw))
    template_norm = float(np.linalg.norm(centered_template))
    for strip in stack:
        centered = strip - float(np.mean(strip))
        denominator = float(np.linalg.norm(centered)) * template_norm
        if denominator > 0:
            correlations.append(float(np.dot(centered, centered_template) / denominator))
    checked = []
    checked_full = []
    if max_member_checks >= len(used_rows):
        check_indices = list(range(len(used_rows)))
    elif max_member_checks and len(correlations) == len(used_rows):
        ranked = sorted(range(len(correlations)), key=lambda index: correlations[index])
        check_indices = []
        for candidate in (ranked[-1], ranked[0], len(used_rows) // 2):
            if candidate not in check_indices:
                check_indices.append(candidate)
            if len(check_indices) == max_member_checks:
                break
        for candidate in _evenly_spaced_indices(len(used_rows), max_member_checks):
            if len(check_indices) == max_member_checks:
                break
            if candidate not in check_indices:
                check_indices.append(candidate)
        check_indices.sort()
    else:
        check_indices = _evenly_spaced_indices(len(used_rows), max_member_checks) if max_member_checks else []
    for index in check_indices:
        item = used_rows[index]
        try:
            measurement = extract_representative_beat(
                edf_path, r_peak_ms=item["r_peak_ms"],
                preceding_rr_ms=item["rr_prev_ms"], channel=channel,
            )
        except Exception as exc:
            measurement = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
        checked.append({"beat_order": item["beat_order"],
                        "measurement": _compact_measurement(measurement)})
        checked_full.append({"beat_order": item["beat_order"], "measurement": measurement})
    checked_ok = [item["measurement"] for item in checked
                  if item["measurement"].get("status") == "ok"]
    qrs_durations = [item.get("QRS", {}).get("QRSDuration") for item in checked_ok]
    qrs_durations = [float(value) for value in qrs_durations
                     if isinstance(value, (int, float)) and math.isfinite(value)]
    p_presence = [item.get("P", {}).get("exist") for item in checked_ok]
    p_presence = [value for value in p_presence if isinstance(value, bool)]
    quality_items = [template_measurement.get("boundary_quality", {})]
    quality_items.extend((item["measurement"].get("boundary_quality") or {}) for item in checked)
    if any(item.get("status") == "suspect" for item in quality_items):
        quality_status = "suspect"
    elif quality_items and all(item.get("status") == "usable" for item in quality_items):
        quality_status = "usable"
    else:
        quality_status = "unverified"
    return {
        "status": "ok" if (
            template_measurement["status"] == "ok"
            and len(used_rows) == len(selected)
            and len(checked_ok) == len(checked)
        ) else "partial",
        "channel": channel,
        "bucket_beat_count": int(len(rows)),
        "eligible_beat_count": int(len(valid)),
        "selected_beat_count": int(len(selected)),
        "selected_beat_orders": selected["beat_order"].astype(int).tolist(),
        "sample_fraction_of_eligible": round(len(selected) / len(valid), 4),
        "aligned_beat_count": len(used_rows),
        "aligned_beat_orders": [item["beat_order"] for item in used_rows],
        "alignment_failures": failures,
        "template_morphology_correlation_min": None if not correlations else round(min(correlations), 4),
        "template_morphology_correlation_median": None if not correlations else round(float(np.median(correlations)), 4),
        "template_measurement": _compact_measurement(template_measurement),
        "member_checks": checked,
        "member_variability": {
            "checked_count": len(checked), "successful_count": len(checked_ok),
            "qrs_duration_min_ms": None if not qrs_durations else min(qrs_durations),
            "qrs_duration_max_ms": None if not qrs_durations else max(qrs_durations),
            "p_present_values": p_presence,
        },
        "boundary_quality": {
            "status": quality_status,
            "suspect_checked_orders": [item["beat_order"] for item in checked
                if (item["measurement"].get("boundary_quality") or {}).get("status") == "suspect"],
            "template_status": (template_measurement.get("boundary_quality") or {}).get("status", "unverified"),
        },
        "detail": {"template_measurement": template_measurement,
                   "member_measurements": checked_full},
        "quality_flags": [
            "R_aligned_median_of_selected_real_beats",
            "automatic_boundaries_unverified",
            *(["qrs_boundary_review_required"] if quality_status == "suspect" else []),
            "relative_amplitudes_after_normalization",
            "single_channel_only",
            "template_P_wave_may_hide_member_variability",
            "template_QTc_not_reported_due_to_variable_RR",
            *(["single_member_template_cannot_estimate_variability"] if len(used_rows) < 2 else []),
            *(["template_sample_does_not_cover_all_eligible_members"] if len(selected) < len(valid) else []),
        ],
    }
