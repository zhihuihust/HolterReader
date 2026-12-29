"""Physical-scale QRS envelope measurement and fused ECG template review."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.preprocessing.edf_reader import EdfReader
from holter_reader.preprocessing.recording_reader import RecordingReader, open_recording


def measure_envelope_qrs(signal: np.ndarray, *, fs: float = 500.0, r_idx: int = 200) -> dict | None:
    """Find the quiet boundaries around the main deflection of an R-aligned strip."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or not math.isfinite(fs) or fs <= 0:
        return None

    def samples(seconds: float) -> int:
        return int(round(seconds * fs))

    margin = samples(0.160)
    if margin < 1 or r_idx < margin or len(signal) <= r_idx + margin or not np.isfinite(signal).all():
        return None
    k = max(1, samples(0.006))
    s = np.convolve(signal, np.ones(k) / k, mode="same")
    ds = np.abs(np.gradient(s)) * fs / 1000.0

    # A preceding T wave can dominate the distant baseline on short-coupled beats.
    win = max(2, samples(0.016))
    lo = max(0, r_idx - samples(0.155))
    hi = max(lo + win + 1, r_idx - samples(0.030))
    windows = np.lib.stride_tricks.sliding_window_view(s[lo:hi], win)
    deviations = np.std(windows, axis=1)
    best = int(np.argmin(deviations))
    best_std = float(deviations[best])
    c = s - float(np.median(windows[best]))

    radius = samples(0.060)
    core = slice(r_idx - radius, r_idx + radius + 1)
    peak_idx = core.start + int(np.argmax(np.abs(c[core])))
    peak_amp = float(abs(c[peak_idx]))
    peak_slope = float(np.max(ds[core]))
    if peak_amp < 1e-6 or peak_slope < 1e-6:
        return None

    amp_th = max(0.03 * peak_amp, 2.5 * best_std)
    min_on = max(0, peak_idx - samples(0.145))
    onset_idx = min_on
    back = samples(0.010)
    for i in range(peak_idx - 2, min_on - 1, -1):
        back_slope = float(np.max(ds[max(0, i - back):i + 1]))
        if ((abs(c[i]) <= amp_th and back_slope <= 0.10 * peak_slope)
                or (abs(c[i]) <= 0.02 * peak_amp and ds[i] <= 0.12 * peak_slope)):
            onset_idx = i
            break

    max_off = min(len(s) - 1, peak_idx + samples(0.145))
    offset_idx = max_off
    forward = max(1, samples(0.014))
    for i in range(peak_idx + samples(0.016), max_off + 1):
        ahead_slope = float(np.max(ds[i:i + forward]))
        if ((ahead_slope <= 0.08 * peak_slope and abs(c[i]) <= 0.35 * peak_amp)
                or (abs(c[i]) <= amp_th and ahead_slope <= 0.12 * peak_slope)):
            offset_idx = i
            break

    return {
        "qrs_ms": round((offset_idx - onset_idx) * 1000.0 / fs, 1),
        "onset_relative_r_ms": round((onset_idx - r_idx) * 1000.0 / fs, 1),
        "offset_relative_r_ms": round((offset_idx - r_idx) * 1000.0 / fs, 1),
    }


def extract_aligned_lead_strips(edf_path: Path, rows: pd.DataFrame, *, channel: str,
                                max_beats: int = 32) -> tuple[np.ndarray | None, list[np.ndarray]]:
    """Match FeatureDB's physical-scale grid and baseline on dispersed members."""
    if max_beats < 1 or not {"beat_order", "r_peak_ms", "rr_prev_ms"}.issubset(rows):
        return None, []
    valid = rows.copy()
    if "valid" in valid:
        valid = valid[valid["valid"].astype(str).str.lower().isin({"true", "1", "yes"})]
    r = pd.to_numeric(valid["r_peak_ms"], errors="coerce")
    rr = pd.to_numeric(valid["rr_prev_ms"], errors="coerce")
    valid = valid[np.isfinite(r) & np.isfinite(rr) & (rr > 0)].sort_values("beat_order")
    if valid.empty:
        return None, []
    indices = np.linspace(0, len(valid) - 1, min(max_beats, len(valid))).round().astype(int)
    try:
        reader = open_recording(edf_path, edf_reader=EdfReader)
        spec = reader.header.signal(channel)
        channel_fs = spec.samples_per_record / reader.header.duration_per_record_s
        recording_ms = reader.header.duration_s * 1000
        margin_ms = math.ceil(1000 / channel_fs) + 2
    except Exception:
        return None, []

    offsets_ms = np.arange(-400, 800, 2)
    strips = []
    for peak in valid.iloc[indices]["r_peak_ms"]:
        r_ms = float(peak)
        if r_ms - 400 < 0 or r_ms + 800 > recording_ms:
            continue
        start = max(0, math.floor(r_ms - 400) - margin_ms)
        end = min(int(recording_ms), math.ceil(r_ms + 800) + margin_ms)
        try:
            window = reader.read_window(start, end, labels=[channel])[0]
            values = np.asarray(window.values, dtype=float)
            fs = float(window.fs_hz)
        except Exception:
            continue
        if values.size < 20 or not np.isfinite(values).all() or not math.isfinite(fs) or fs <= 0:
            continue
        first_ms = math.floor(start * fs / 1000) * 1000 / fs
        source_ms = first_ms + np.arange(len(values)) * 1000 / fs
        target_ms = r_ms + offsets_ms
        if target_ms[0] < source_ms[0] or target_ms[-1] > source_ms[-1]:
            continue
        strip = np.interp(target_ms, source_ms, values)
        strip -= float(np.median(strip[:50]))
        if np.isfinite(strip).all() and np.std(strip) >= 1e-8:
            strips.append(strip)
    if not strips:
        return None, []
    return np.median(np.stack(strips), axis=0), strips


def recover_lead_qrs_if_needed(edf_path: Path, rows: pd.DataFrame, *, channel: str,
                               dwt_lead_info: dict, min_aligned_beats: int = 10,
                               min_template_corr: float = 0.90) -> dict:
    """Accept a wide envelope only when the median and individual beats agree."""
    count = dwt_lead_info.get("aligned_beat_count") or 0
    corr = dwt_lead_info.get("template_morphology_correlation_median") or 0.0
    if not (count >= min_aligned_beats and corr >= min_template_corr):
        return {"recovered": False}

    status = dwt_lead_info.get("boundary_quality_status")
    flags = set(dwt_lead_info.get("boundary_quality_flags") or [])
    width = dwt_lead_info.get("qrs_ms")
    onset = dwt_lead_info.get("onset_relative_r_ms")
    suspect_wide = status == "suspect" and (
        "duration_outside_review_range" in flags or "onset_far_before_supplied_r_peak" in flags
        or (isinstance(width, (int, float)) and width > 180.0))
    notched = (status == "usable" and isinstance(width, (int, float)) and width < 120.0
               and isinstance(onset, (int, float)) and onset > -35.0)
    if not (suspect_wide or notched):
        return {"recovered": False}

    template, strips = extract_aligned_lead_strips(edf_path, rows, channel=channel, max_beats=32)
    if template is None or len(strips) < min_aligned_beats:
        return {"recovered": False}
    envelope = measure_envelope_qrs(template)
    if envelope is None or not 120.0 <= envelope["qrs_ms"] <= 220.0:
        return {"recovered": False}
    if notched and envelope["onset_relative_r_ms"] > -65.0:
        return {"recovered": False}

    # Alignment scatter can broaden a median even when individual beats are narrow.
    widths = []
    for strip in strips:
        result = measure_envelope_qrs(strip)
        if result is not None:
            widths.append(result["qrs_ms"])
    usable = len(widths)
    if usable < max(8, math.ceil(0.70 * len(strips))):
        return {"recovered": False}
    median = float(np.median(widths))
    wide = sum(width >= 120.0 for width in widths)
    if not 120.0 <= median <= 220.0 or wide / usable < 0.60:
        return {"recovered": False}
    return {
        "recovered": True,
        "method": "envelope_recovery",
        "reason": "dwt_suspect_wide_recovery" if suspect_wide else "dwt_notched_upstroke_recovery",
        **envelope,
        "single_beat_profile": {
            "checked_count": len(strips),
            "usable_count": usable,
            "median_qrs_ms": round(median, 1),
            "wide_count": wide,
            "wide_fraction": round(wide / usable, 4),
            "method": "envelope_recovery",
        },
    }


GRID_MS = np.arange(-300.0, 321.0, 5.0)


def _aligned_strip(reader: RecordingReader, channel: str, r_ms: float) -> np.ndarray | None:
    start, end = int(np.floor(r_ms - 315)), int(np.ceil(r_ms + 335))
    window = reader.read_window(start, end, labels=[channel])[0]
    if not len(window.values) or not np.all(np.isfinite(window.values)):
        return None
    first_ms = np.floor(start * window.fs_hz / 1000) * 1000 / window.fs_hz
    source_ms = first_ms + np.arange(len(window.values)) * 1000 / window.fs_hz
    target_ms = r_ms + GRID_MS
    if target_ms[0] < source_ms[0] or target_ms[-1] > source_ms[-1]:
        return None
    strip = np.interp(target_ms, source_ms, window.values)
    return strip - float(np.median(strip[:12]))


def render_bucket_template_qrs(tools, bucket_id: str, reference_id: str | None = None) -> dict:
    """Render only the target median and optional patient-N median, for each lead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if tools.edf_path is None or bucket_id not in tools.buckets:
        return {"ok": False, "error": "EDF or bucket unavailable"}
    target = tools.leaf[tools.leaf.beat_order.isin(tools.buckets[bucket_id].beat_orders)].sort_values("beat_order")
    reference = (tools.leaf[tools.leaf.beat_order.isin(tools.buckets[reference_id].beat_orders)]
                 .sort_values("beat_order") if reference_id in tools.buckets else None)
    if target.empty:
        return {"ok": False, "error": "Target bucket has no beats"}
    # FeatureDB's numeric fused measurement still uses every eligible member.
    # Limit only this visualization's EDF reads when the bucket is very large.
    selected = target.iloc[np.linspace(0, len(target) - 1,
                                       min(512, len(target))).round().astype(int)]
    normal_selected = (reference.iloc[np.linspace(0, len(reference) - 1,
                                                   min(128, len(reference))).round().astype(int)]
                       if reference is not None and not reference.empty else None)
    reader = open_recording(tools.edf_path)
    count = len(tools.lead_map)
    fig, axes = plt.subplots(count, 1, figsize=(9, 1 + 2 * count), sharex=True, squeeze=False)
    axes = axes[:, 0]
    counts = {}
    for ax, (lead, channel) in zip(axes, tools.lead_map.items()):
        target_strips = [_aligned_strip(reader, channel, float(r)) for r in selected.r_peak_ms]
        target_strips = [strip for strip in target_strips if strip is not None]
        if not target_strips:
            continue
        counts[lead] = len(target_strips)
        target_median = np.median(target_strips, axis=0)
        ax.plot(GRID_MS, target_median, color="#cc4236", lw=1.8,
                label=f"target template ({len(target)} beats)")
        if normal_selected is not None:
            normal_strips = [_aligned_strip(reader, channel, float(r)) for r in normal_selected.r_peak_ms]
            normal_strips = [strip for strip in normal_strips if strip is not None]
            if normal_strips:
                ax.plot(GRID_MS, np.median(normal_strips, axis=0), color="#2867a2", lw=1.6,
                        label=f"patient N template ({len(reference)} beats)")
        ax.axvline(0, color="#777777", lw=.8, ls="--")
        ax.set_ylabel(f"{lead} ({reader.header.signal(channel).phys_dimension})")
        ax.grid(alpha=.18)
    axes[0].legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("Time relative to detected R (ms)")
    fig.suptitle("Bucket template ECG")
    fig.tight_layout()
    path = tools.store.figure_path(tools.node.node_id,
                                   f"template_qrs_{bucket_id.replace('/', '_')}.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    artifact = tools.store.register("template_qrs_image", path, node_id=tools.node.node_id,
                                    metadata={"bucket_id": bucket_id,
                                              "reference_bucket_id": reference_id or ""})
    return {"ok": True, "image_path": str(path), "artifact_id": artifact["artifact_id"],
            "bucket_id": bucket_id, "reference_bucket_id": reference_id,
            "bucket_beat_count": len(target), "plotted_member_count": counts,
            "reference_beat_count": len(reference) if reference is not None else 0}
