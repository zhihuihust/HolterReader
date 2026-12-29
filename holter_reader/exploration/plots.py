from __future__ import annotations

import os
import tempfile
import threading
from functools import wraps
from pathlib import Path

import pandas as pd

from holter_reader.rhythm import normalize_rhythm_label

os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = Path(tempfile.gettempdir()) / "holter_ate_mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

RR_GLOBAL_YMAX_MS = 2000

_CJK_FONT_CANDIDATES = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti SC",
    "Songti SC",
    "Arial Unicode MS",
    "Noto Sans CJK SC",
    "SimHei",
]
_available_fonts = {font.name for font in font_manager.fontManager.ttflist}
for _font_name in _CJK_FONT_CANDIDATES:
    if _font_name in _available_fonts:
        plt.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


PLOT_LOCK = threading.Lock()


def _locked_plot(plot):
    @wraps(plot)
    def render(*args, **kwargs):
        with PLOT_LOCK:
            return plot(*args, **kwargs)
    return render


@_locked_plot
def plot_rr_trend(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, output_path: str | Path, *, title: str | None = None) -> Path:
    segment = _slice(df, start, end)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5), dpi=110)
    ax.set_axisbelow(True)
    if not segment.empty:
        ax.scatter(
            segment["r_timestamp"],
            _clip_rr_values(segment["rr_prev_ms"]),
            s=6.5 if (end - start).total_seconds() <= 3600 else 2.2,
            alpha=0.72,
            c="#1261a6",
            edgecolors="none",
            zorder=3,
        )
    ax.set_title(title or f"RR trend {start:%Y-%m-%d %H:%M} to {end:%H:%M}", pad=12)
    ax.set_xlabel("Time")
    ax.set_ylabel("RR interval (ms)")
    ax.set_ylim(0, RR_GLOBAL_YMAX_MS)
    ax.set_xlim(start, end)
    _apply_time_ticks(ax, start, end)
    _annotate_time_bounds(ax, start, end)
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.yaxis.set_minor_locator(MultipleLocator(50))
    ax.grid(True, which="major", color="#c9d1d9", linewidth=0.55, alpha=0.8)
    ax.grid(True, which="minor", color="#e5e9ef", linewidth=0.35, alpha=0.65)
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_lorenz(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, output_path: str | Path) -> Path:
    # The scatter helper holds PLOT_LOCK for the whole render.
    return _plot_rr_scatter(df, start, end, output_path, title=f"Lorenz plot {start:%Y-%m-%d %H:%M} to {end:%H:%M}")


@_locked_plot
def plot_segmented_rr_trend(df: pd.DataFrame, segments: list[dict], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(df["r_timestamp"].min())
    end = pd.Timestamp(df["r_timestamp"].max())
    fig, ax = plt.subplots(figsize=(14, 5), dpi=110)
    ax.set_axisbelow(True)
    ax.scatter(df["r_timestamp"], _clip_rr_values(df["rr_prev_ms"]), s=2.2, alpha=0.7, c="#1261a6", edgecolors="none", zorder=3)
    for index, segment in enumerate(segments, 1):
        seg_start = pd.Timestamp(segment["start_time"] if "start_time" in segment else segment["start"])
        seg_end = pd.Timestamp(segment["end_time"] if "end_time" in segment else segment["end"])
        ax.axvline(seg_start, color="#c2410c", linewidth=1.0, alpha=0.9, zorder=4)
        mid = seg_start + (seg_end - seg_start) / 2
        label = segment.get("node_id") or f"L{index}"
        ax.text(
            mid,
            1940,
            label,
            ha="center",
            va="top",
            fontsize=8,
            color="#7c2d12",
            bbox={"facecolor": "white", "edgecolor": "#fed7aa", "alpha": 0.85},
        )
    if segments:
        last_end = pd.Timestamp(segments[-1]["end_time"] if "end_time" in segments[-1] else segments[-1]["end"])
        ax.axvline(last_end, color="#c2410c", linewidth=1.0, alpha=0.9, zorder=4)
    ax.set_title("ATE leaf RR trend", pad=12)
    ax.set_xlabel("Time")
    ax.set_ylabel("RR interval (ms)")
    ax.set_ylim(0, RR_GLOBAL_YMAX_MS)
    ax.set_xlim(start, end)
    _apply_time_ticks(ax, start, end)
    _annotate_time_bounds(ax, start, end)
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.yaxis.set_minor_locator(MultipleLocator(50))
    ax.grid(True, which="major", color="#c9d1d9", linewidth=0.55, alpha=0.8)
    ax.grid(True, which="minor", color="#e5e9ef", linewidth=0.35, alpha=0.65)
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


@_locked_plot
def plot_het_tree_rr_trend(
    df: pd.DataFrame,
    nodes: list[dict],
    leaf_nodes: list[dict],
    output_path: str | Path,
    language: str = "en",
) -> Path:
    if language not in {"en", "zh"}:
        raise ValueError("language must be en or zh")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(df["r_timestamp"].min())
    end = pd.Timestamp(df["r_timestamp"].max())
    sorted_nodes = sorted(nodes, key=lambda item: (int(item.get("depth") or 0), pd.Timestamp(item["start_time"]), item.get("node_id", "")))
    sorted_leaves = sorted(leaf_nodes, key=lambda item: pd.Timestamp(item["start_time"]))
    leaf_index = {str(leaf.get("node_id")): index for index, leaf in enumerate(sorted_leaves, 1)}
    max_depth = max([int(node.get("depth") or 0) for node in sorted_nodes] or [0])

    fig = plt.figure(figsize=(16, 6), dpi=130)
    grid = GridSpec(2, 1, height_ratios=[1.45, 5.3], hspace=0.10, figure=fig)
    tree_ax = fig.add_subplot(grid[0])
    rr_ax = fig.add_subplot(grid[1], sharex=tree_ax)

    rr_ax.set_axisbelow(True)
    rr_ax.scatter(df["r_timestamp"], _clip_rr_values(df["rr_prev_ms"]), s=2.2, alpha=0.65, c="#1261a6", edgecolors="none", zorder=3)

    for leaf in sorted_leaves:
        leaf_start = pd.Timestamp(leaf["start_time"])
        leaf_end = pd.Timestamp(leaf["end_time"])
        rhythm = _node_rhythm_label(leaf)
        color = _rhythm_color(rhythm)
        rr_ax.axvspan(leaf_start, leaf_end, color=color, alpha=0.08, linewidth=0, zorder=1)
        rr_ax.axvline(leaf_start, color=color, linewidth=1.0, alpha=0.85, zorder=4)
        mid = leaf_start + (leaf_end - leaf_start) / 2
        rr_ax.text(
            mid,
            1940,
            _leaf_label(leaf, leaf_index),
            ha="center",
            va="top",
            fontsize=8.0,
            color="#111827",
            bbox={"facecolor": "white", "edgecolor": color, "alpha": 0.86, "pad": 2},
            zorder=5,
        )
    if sorted_leaves:
        last_end = pd.Timestamp(sorted_leaves[-1]["end_time"])
        rr_ax.axvline(last_end, color="#374151", linewidth=0.9, alpha=0.7, zorder=4)

    for node in sorted_nodes:
        node_start = pd.Timestamp(node["start_time"])
        node_end = pd.Timestamp(node["end_time"])
        depth = int(node.get("depth") or 0)
        y = max_depth - depth
        is_leaf = node.get("node_type") == "leaf" and node.get("mode") == "leaf_resolution"
        rhythm = _node_rhythm_label(node)
        color = _rhythm_color(rhythm) if is_leaf else _depth_color(depth)
        x0 = mdates.date2num(node_start)
        width = mdates.date2num(node_end) - x0
        tree_ax.broken_barh(
            [(x0, width)],
            (y - 0.35, 0.7),
            facecolors=color,
            edgecolors="#111827" if depth == 0 else color,
            linewidth=0.8,
            alpha=0.32 if not is_leaf else 0.62,
            zorder=2 + depth,
        )
        tree_ax.axvline(node_start, ymin=0.04, ymax=0.96, color=color, linewidth=0.65, alpha=0.5)
        label = _tree_node_label(node, include_rhythm=is_leaf, leaf_index=leaf_index)
        if _duration_minutes(node_start, node_end) >= _min_label_minutes(start, end):
            tree_ax.text(
                node_start + (node_end - node_start) / 2,
                y,
                label,
                ha="center",
                va="center",
                fontsize=7.2,
                color="#111827",
                clip_on=True,
                zorder=10,
            )

    tree_ax.set_ylim(-0.75, max_depth + 0.75)
    tree_ax.set_yticks([max_depth - depth for depth in range(max_depth + 1)])
    tree_ax.set_yticklabels([f"depth {depth}" if language == "en" else f"层级 {depth}" for depth in range(max_depth + 1)], fontsize=8)
    tree_ax.set_title("Hierarchical Evidence Tree over RR Trend" if language == "en" else "RR 趋势分层证据树", pad=8)
    tree_ax.grid(True, axis="x", color="#d1d5db", linewidth=0.45, alpha=0.7)
    tree_ax.tick_params(axis="x", labelbottom=False)
    for spine in ("top", "right"):
        tree_ax.spines[spine].set_visible(False)

    rr_ax.set_xlabel("Time" if language == "en" else "时间")
    rr_ax.set_ylabel("RR interval (ms)" if language == "en" else "RR 间期 (ms)")
    rr_ax.set_ylim(0, RR_GLOBAL_YMAX_MS)
    rr_ax.set_xlim(start, end)
    _apply_time_ticks(rr_ax, start, end)
    _annotate_time_bounds(rr_ax, start, end, language)
    rr_ax.yaxis.set_major_locator(MultipleLocator(200))
    rr_ax.yaxis.set_minor_locator(MultipleLocator(50))
    rr_ax.grid(True, which="major", color="#c9d1d9", linewidth=0.55, alpha=0.8)
    rr_ax.grid(True, which="minor", color="#e5e9ef", linewidth=0.35, alpha=0.65)

    handles = []
    labels = []
    for rhythm in _unique_leaf_rhythms(sorted_leaves):
        label = _short_rhythm(rhythm, language)
        if label in labels:
            continue
        patch = plt.Rectangle((0, 0), 1, 1, color=_rhythm_color(rhythm), alpha=0.62)
        handles.append(patch)
        labels.append(label)
    if handles:
        rr_ax.legend(handles, labels, loc="lower left", fontsize=7.5, framealpha=0.9, ncol=min(3, len(handles)))

    _draw_leaf_table(fig, sorted_leaves, leaf_index, language)
    fig.autofmt_xdate(rotation=35)
    fig.subplots_adjust(left=0.055, right=0.80, top=0.92, bottom=0.11)
    fig.savefig(path)
    plt.close(fig)
    return path


plot_het_rr_trend = plot_het_tree_rr_trend


@_locked_plot
def _plot_rr_scatter(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, output_path: str | Path, *, title: str) -> Path:
    segment = _slice(df, start, end)
    values = _clip_rr_values(segment["rr_prev_ms"]).dropna().astype(float).to_numpy()
    x = values[:-1]
    y = values[1:]
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5), dpi=110)
    if len(x):
        ax.scatter(x, y, s=8, alpha=0.45, c="#1f77b4", edgecolors="none")
    ax.plot([250, RR_GLOBAL_YMAX_MS], [250, RR_GLOBAL_YMAX_MS], color="#666666", linewidth=1.0, alpha=0.7)
    ax.set_aspect("equal", adjustable="box")  # Preserve Lorenz slopes and cluster geometry.
    ax.set_xlim(250, RR_GLOBAL_YMAX_MS)
    ax.set_ylim(250, RR_GLOBAL_YMAX_MS)
    ax.set_xlabel("RRn (ms)")
    ax.set_ylabel("RRn+1 (ms)")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.35)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _clip_rr_values(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").clip(lower=0, upper=RR_GLOBAL_YMAX_MS)


def _node_rhythm_label(node: dict) -> str:
    memory = node.get("memory") or {}
    belief = memory.get("regional_summary") or {}
    return str(
        belief.get("regional_rhythm_label")
        or belief.get("dominant_rhythm")
        or "证据不足，需补充局部图或原始 ECG 确认"
    )


def _leaf_label(node: dict, leaf_index: dict[str, int]) -> str:
    return f"L{leaf_index.get(str(node.get('node_id')), 0)}"


def _tree_node_label(node: dict, *, include_rhythm: bool, leaf_index: dict[str, int]) -> str:
    node_id = str(node.get("node_id") or "")
    if not include_rhythm:
        return node_id
    return f"L{leaf_index.get(node_id, 0)}"


def _draw_leaf_table(fig, leaves: list[dict], leaf_index: dict[str, int], language: str) -> None:
    x = 0.815
    fig.text(x, 0.90, "Leaf Rhythm Map" if language == "en" else "叶节点节律图", fontsize=10, fontweight="bold", ha="left", va="top")
    y = 0.865
    step = min(0.046, 0.72 / max(len(leaves), 1))
    for leaf in leaves:
        node_id = str(leaf.get("node_id") or "")
        rhythm = _short_rhythm(_node_rhythm_label(leaf), language)
        start = pd.Timestamp(leaf["start_time"]).strftime("%m-%d %H:%M")
        end = pd.Timestamp(leaf["end_time"]).strftime("%H:%M")
        color = _rhythm_color(_node_rhythm_label(leaf))
        fig.text(x, y, f"L{leaf_index.get(node_id, 0)}", fontsize=8.2, color=color, fontweight="bold", ha="left", va="top")
        fig.text(x + 0.028, y, f"{node_id}  {start}-{end}", fontsize=7.2, color="#111827", ha="left", va="top")
        fig.text(x + 0.028, y - step * 0.42, rhythm, fontsize=7.2, color="#374151", ha="left", va="top")
        y -= step


_RHYTHM_EN = {
    "窦性心律": "Stable sinus",
    "窦性心律主导候选，伴散在早搏样离群点": "Sinus + ectopy",
    "频发早搏样表现": "Frequent ectopy",
    "房颤样 RR 绝对不齐表现": "AF/AFL-like",
    "证据不足，需补充局部图或原始 ECG 确认": "Insufficient evidence",
}
_RHYTHM_ZH = {value: key for key, value in _RHYTHM_EN.items()}


def _short_rhythm(label: str, language: str = "en") -> str:
    label = normalize_rhythm_label(label) or label
    if language == "en":
        return "Freq. ectopy" if label == "Frequent ectopy" else _RHYTHM_EN.get(label, label)
    label = _RHYTHM_ZH.get(label, label)
    replacements = {
        "窦性心律主导候选，伴散在早搏样离群点": "窦性主导+散在早搏样",
        "房颤样 RR 绝对不齐表现": "房颤样RR绝对不齐",
        "证据不足，需补充局部图或原始 ECG 确认": "证据不足",
    }
    return replacements.get(label, label)


def _rhythm_color(label: str) -> str:
    label = normalize_rhythm_label(label) or label
    label = _RHYTHM_ZH.get(label, label)
    if label == "窦性心律主导候选，伴散在早搏样离群点":
        return "#2563eb"
    if "房颤" in label:
        return "#dc2626"
    if "频发早搏" in label:
        return "#f97316"
    if "窦性" in label:
        return "#16a34a"
    if "证据不足" in label:
        return "#6b7280"
    return "#2563eb"


def _depth_color(depth: int) -> str:
    colors = ["#4f46e5", "#0891b2", "#7c3aed", "#0f766e", "#9333ea"]
    return colors[depth % len(colors)]


def _unique_leaf_rhythms(leaves: list[dict]) -> list[str]:
    seen: list[str] = []
    for leaf in leaves:
        label = _node_rhythm_label(leaf)
        if label not in seen:
            seen.append(label)
    return seen


def _duration_minutes(start: pd.Timestamp, end: pd.Timestamp) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60.0


def _min_label_minutes(start: pd.Timestamp, end: pd.Timestamp) -> float:
    duration = _duration_minutes(start, end)
    if duration <= 45:
        return 1.0
    if duration <= 180:
        return 8.0
    if duration <= 720:
        return 20.0
    return 75.0


def _slice(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["r_timestamp"] >= start) & (df["r_timestamp"] <= end)].copy()


def _apply_time_ticks(ax, start: pd.Timestamp, end: pd.Timestamp) -> None:
    duration_minutes = max((end - start).total_seconds() / 60.0, 1e-6)
    duration_hours = duration_minutes / 60.0
    if duration_minutes <= 15:
        major = "1min"
        minor = "30s"
        fmt = "%H:%M"
    elif duration_minutes <= 45:
        major = "2min"
        minor = "1min"
        fmt = "%H:%M"
    elif duration_minutes <= 90:
        major = "10min"
        minor = "2min"
        fmt = "%H:%M"
    elif duration_minutes <= 120:
        major = "15min"
        minor = "5min"
        fmt = "%H:%M"
    elif duration_hours <= 8:
        major = "30min"
        minor = "10min"
        fmt = "%H:%M"
    else:
        major = "1h"
        minor = "15min"
        fmt = "%m-%d %H:%M"
    major_ticks = pd.date_range(start.floor("min"), end.ceil("min"), freq=major)
    major_ticks = major_ticks[(major_ticks >= start) & (major_ticks <= end)]
    major_ticks = pd.DatetimeIndex(sorted(set(major_ticks.to_pydatetime()) | {start.to_pydatetime(), end.to_pydatetime()}))
    minor_ticks = pd.date_range(start.floor("min"), end.ceil("min"), freq=minor)
    minor_ticks = minor_ticks[(minor_ticks >= start) & (minor_ticks <= end)]
    ax.set_xticks(major_ticks)
    ax.set_xticks(minor_ticks.difference(major_ticks), minor=True)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _annotate_time_bounds(ax, start: pd.Timestamp, end: pd.Timestamp, language: str = "en") -> None:
    duration_hours = (end - start).total_seconds() / 3600.0
    time_fmt = "%m-%d %H:%M:%S" if duration_hours > 8 or start.date() != end.date() else "%H:%M:%S"
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    first, last = ("start", "end") if language == "en" else ("开始", "结束")
    for ts, label, ha in ((start, f"{first} {start:{time_fmt}}", "left"), (end, f"{last} {end:{time_fmt}}", "right")):
        ax.axvline(ts, color="#111827", linewidth=0.8, alpha=0.55, zorder=4)
        ax.text(
            ts,
            0.985,
            label,
            transform=transform,
            ha=ha,
            va="top",
            fontsize=7.5,
            color="#111827",
            bbox={"facecolor": "white", "edgecolor": "#9ca3af", "alpha": 0.82, "pad": 1.5},
            zorder=6,
        )
