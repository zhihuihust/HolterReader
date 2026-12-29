"""Local RR evidence and a leaf-level view of proposed labels."""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.leaf_resolution.recording_time import recording_timestamp

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "holter_local_rr_mpl"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def render_reflection_rr_chart(frame: pd.DataFrame, assignments: dict[int, str], image_path: Path) -> str:
    colors = {"N": "#2b6cb0", "S": "#dd6b20", "V": "#c53030", "Af": "#805ad5",
              "Se": "#319795", "Ve": "#2c7a7b", "U": "#718096"}
    labels = frame["beat_order"].map(assignments).fillna("U")
    times = pd.to_datetime(frame["r_timestamp"])
    rr = pd.to_numeric(frame["rr_prev_ms"], errors="coerce").clip(0, 2000)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5), dpi=150)
    try:
        for symbol, color in colors.items():
            selected = labels == symbol
            if selected.any():
                ax.scatter(times[selected], rr[selected], color=color, s=6, alpha=.75,
                           edgecolors="none", label=f"{symbol} ({selected.sum()})")
        ax.set(xlabel="Time", ylabel="Previous RR (ms)", ylim=(0, 2000),
               title="Self-Reflection: Leaf RR trend by assigned labels")
        ax.grid(alpha=.2)
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=2)
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        fig.savefig(image_path)
    finally:
        plt.close(fig)
    return str(image_path)


def time_window(frame: pd.DataFrame, orders: list[int], arguments: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    selected = frame.loc[frame["beat_order"].isin(orders)].copy()
    if selected.empty:
        raise ValueError("Bucket has no beats")
    times = pd.to_datetime(selected["r_timestamp"])
    first, last = times.min(), times.max()
    start = recording_timestamp(arguments.get("start_time") or first, first)
    end = recording_timestamp(arguments.get("end_time") or last, first)
    if pd.isna(start) or pd.isna(end) or start > end or end < first or start > last:
        raise ValueError(f"RR window must overlap bucket span {first} to {last}")
    # A rounded requested minute may start seconds before the first bucket beat.
    # Use the overlapping interval and return its exact bounds to the Agent.
    return max(start, first), min(end, last)


def reference_gap(target_rr: pd.Series, reference_rr: pd.Series) -> dict | None:
    """Return a candidate interval between two observed central RR bands."""
    target = pd.to_numeric(target_rr, errors="coerce")
    reference = pd.to_numeric(reference_rr, errors="coerce")
    target = target[np.isfinite(target) & (target > 0)].to_numpy(float)
    reference = reference[np.isfinite(reference) & (reference > 0)].to_numpy(float)
    if len(target) < 3 or len(reference) < 10:
        return None
    low = float(np.percentile(target, 90))
    high = float(np.percentile(reference, 10))
    if high <= low:
        return None
    return {"low_ms": round(low, 1), "high_ms": round(high, 1),
            "gap_ms": round(high - low, 1),
            "target_count": len(target), "reference_count": len(reference),
            "definition": "target RR 90th percentile to reference RR 10th percentile",
            "meaning": "candidate timing boundary only; not an S/V diagnosis"}


def rr_evidence(frame: pd.DataFrame, orders: list[int], start: pd.Timestamp,
                end: pd.Timestamp, image_path: Path,
                reference_orders: list[int] | None = None) -> dict:
    times = pd.to_datetime(frame["r_timestamp"])
    within = frame.loc[(times >= start) & (times <= end)].copy()
    bucket = within.loc[within["beat_order"].isin(orders)].copy()
    rr = pd.to_numeric(bucket["rr_prev_ms"], errors="coerce")
    valid = rr[np.isfinite(rr) & (rr > 0)].astype(float)
    if len(valid) < 1:
        raise ValueError("RR window needs at least one valid bucket beat")
    values = np.sort(valid.to_numpy())
    count = len(values)
    gaps = []
    for i in range(1, count):
        width = float(values[i] - values[i - 1])
        if width >= 30.0:
            gaps.append({"low_ms": round(float(values[i - 1]), 2),
                         "high_ms": round(float(values[i]), 2),
                         "gap_ms": round(width, 2),
                         "count_below": i, "count_above": count - i})
    median_rr = float(np.median(values))
    low_tail_limit = max(1, min(count // 10, 24))
    for item in gaps:
        item["low_tail_boundary_candidate"] = bool(
            item["gap_ms"] >= 80 and item["count_below"] <= low_tail_limit
            and item["low_ms"] < .8 * median_rr)
    # When several gaps occur inside a tiny short-RR tail, put its outer
    # boundary first. This avoids peeling off one outlier per LLM round.
    gaps.sort(key=lambda item: (
        not item["low_tail_boundary_candidate"],
        -item["count_below"] if item["low_tail_boundary_candidate"] else -item["gap_ms"],
        -item["gap_ms"]))
    for index, item in enumerate(gaps[:8], 1):
        item["gap_id"] = f"rr_gap_{index:02d}"
        item["suggested_threshold_ms"] = round((item["low_ms"] + item["high_ms"]) / 2, 2)
    # Show every beat in this time region. A dense continuous target RR band
    # must be compared with the patient's contemporaneous reference rhythm.
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=150,
                             gridspec_kw={"width_ratios": [4, 1]})
    # Extend only single-beat windows so their neighborhood is still visible.
    pad = pd.Timedelta(minutes=2) if start == end else pd.Timedelta(0)
    plot_span = frame.loc[(times >= start - pad) & (times <= end + pad)].copy()
    selected_orders = set(map(int, bucket["beat_order"]))
    reference_set = set(map(int, reference_orders or [])) - selected_orders
    reference = within.loc[within["beat_order"].isin(reference_set)]
    reference_plot = plot_span.loc[plot_span["beat_order"].isin(reference_set)]
    context = plot_span.loc[~plot_span["beat_order"].isin(selected_orders | reference_set)]
    for data, color, label, alpha in ((context, "#8996a5", "All other beats", .5),
                                       (reference_plot, "#e69128", "Largest morphology template", .55),
                                       (bucket, "#1261a6", "Target bucket", .7)):
        axes[0].scatter(pd.to_datetime(data["r_timestamp"]),
                        pd.to_numeric(data["rr_prev_ms"], errors="coerce").clip(0, 2000),
                        s=3, alpha=alpha, c=color, edgecolors="none", label=label)
    axes[0].set(xlabel="Time", ylabel="Previous RR (ms)", ylim=(0, 2000),
                title="All beats in the same time window")
    axes[0].grid(alpha=.25)
    axes[0].legend(loc="upper right", fontsize=7)
    fig.autofmt_xdate(rotation=30)
    bins = np.arange(0, max(2025, math.ceil(float(values[-1]) / 25) * 25 + 25), 25)
    axes[1].hist(values, bins=bins, orientation="horizontal", color="#1261a6", alpha=.8)
    axes[1].set(xlabel="Count", ylabel="Previous RR (ms)", ylim=(0, 2000),
                title="25 ms histogram")
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(image_path)
    plt.close(fig)
    reference_rr = pd.to_numeric(reference["rr_prev_ms"], errors="coerce")
    valid_reference_rr = reference_rr[np.isfinite(reference_rr) & (reference_rr > 0)]
    between_band = reference_gap(rr, valid_reference_rr)
    # Summaries by time quartile expose rate drift that a single cutoff hides.
    ordered = bucket.assign(_ts=pd.to_datetime(bucket["r_timestamp"])).sort_values("_ts")
    segments = []
    for part in np.array_split(np.arange(len(ordered)), min(4, len(ordered))):
        sub = ordered.iloc[part]
        sub_rr = pd.to_numeric(sub["rr_prev_ms"], errors="coerce")
        sub_rr = sub_rr[np.isfinite(sub_rr) & (sub_rr > 0)]
        segments.append({"start_time": str(sub["_ts"].iloc[0]),
                         "end_time": str(sub["_ts"].iloc[-1]),
                         "beat_count": len(sub),
                         "median_rr_ms": round(float(sub_rr.median()), 1) if len(sub_rr) else None})
    medians = [item["median_rr_ms"] for item in segments if item["median_rr_ms"] is not None]
    return {"ok": True, "tool": "get_bucket_rr_trend", "start_time": str(start),
            "end_time": str(end), "bucket_beat_count_in_window": len(bucket),
            "all_beat_count_in_window": len(within), "plotted_beat_count": len(plot_span),
            "reference_beat_count_in_window": len(reference),
            "context_beat_count_in_plot": len(context),
            "valid_bucket_rr_count": count,
            "invalid_bucket_rr_count": len(bucket) - count,
            "rr_quantiles_ms": {str(q): round(float(np.percentile(values, q)), 1)
                                for q in (0, 10, 25, 50, 75, 90, 100)},
            "gaps_at_least_30_ms": gaps[:8],
            "context_reference_gap_ms": between_band,
            "reference_rr_quantiles_ms": ({str(q): round(float(np.percentile(
                valid_reference_rr, q)), 1) for q in (10, 50, 90)}
                if len(valid_reference_rr) else {}),
            "preferred_low_tail_gap_id": next((item["gap_id"] for item in gaps[:8]
                                               if item["low_tail_boundary_candidate"]), None),
            "time_segments": segments,
            "segment_median_spread_ms": round(max(medians) - min(medians), 1) if medians else None,
            "image_path": str(image_path),
            "reading_note": "Every beat in the selected time region is plotted. A line between blue target and orange reference bands can select early timing candidates even if the blue band has no internal gap. Check time drift and run length; this is not an S/V diagnosis."}


def exact_rr_partition(frame: pd.DataFrame, orders: list[int], start: pd.Timestamp,
                       end: pd.Timestamp, threshold_ms: float, minimum_gap_ms: float = 30.0) -> dict:
    if not math.isfinite(threshold_ms) or threshold_ms <= 0 or threshold_ms > 2000:
        raise ValueError("A finite RR threshold in (0, 2000] ms is required")
    rows = frame.set_index("beat_order", drop=False)
    short, long, other = [], [], []
    short_values, long_values = [], []
    for order in orders:
        row = rows.loc[order]
        ts = pd.Timestamp(row["r_timestamp"])
        value = float(row["rr_prev_ms"]) if pd.notna(row["rr_prev_ms"]) else float("nan")
        if ts < start or ts > end or not math.isfinite(value) or value <= 0:
            other.append(order)
        elif value < threshold_ms:
            short.append(order)
            short_values.append(value)
        else:
            long.append(order)
            long_values.append(value)
    if not short or not long:
        raise ValueError("Threshold must produce nonempty short and long RR groups in the selected window")
    gap = min(long_values) - max(short_values)
    if gap < minimum_gap_ms:
        raise ValueError(f"Threshold crosses overlapping/continuous RR values; nearest gap {gap:.1f} ms is below {minimum_gap_ms:.0f} ms")
    return {"short": short, "long": long, "other": other,
            "actual_gap_ms": round(gap, 2),
            "max_short_rr_ms": round(max(short_values), 2),
            "min_long_rr_ms": round(min(long_values), 2)}
