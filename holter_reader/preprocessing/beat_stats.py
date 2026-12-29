from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .recording_reader import infer_lead_map, open_recording


EVENT_COLUMNS = {
    "tachycardia": ["event_id", "start_time", "end_time", "duration_seconds", "beat_count", "max_hr_bpm"],
    "bradycardia": ["event_id", "start_time", "end_time", "duration_seconds", "beat_count", "min_hr_bpm"],
    "pauses": ["event_id", "start_time", "end_time", "rr_seconds"],
    "af_afl": ["event_id", "start_time", "end_time", "duration_seconds", "beat_count", "average_hr_bpm"],
    "atrial_runs": ["event_id", "event_type", "start_time", "end_time", "duration_seconds", "beat_count", "average_hr_bpm"],
    "ventricular_runs": ["event_id", "event_type", "start_time", "end_time", "duration_seconds", "beat_count", "average_hr_bpm"],
    "atrial_bigeminy": ["event_id", "start_time", "end_time", "duration_seconds", "cycle_count", "target_beat_count"],
    "atrial_trigeminy": ["event_id", "start_time", "end_time", "duration_seconds", "cycle_count", "target_beat_count"],
    "ventricular_bigeminy": ["event_id", "start_time", "end_time", "duration_seconds", "cycle_count", "target_beat_count"],
    "ventricular_trigeminy": ["event_id", "start_time", "end_time", "duration_seconds", "cycle_count", "target_beat_count"],
}

CHINESE_SUMMARY_KEYS = {
    "input": "输入信息",
    "beats_csv": "心搏文件",
    "edf": "EDF文件",
    "duration_source": "记录时长来源",
    "labels": "标签集合",
    "normal": "正常心搏",
    "atrial": "房性",
    "ventricular": "室性",
    "af_afl": "房颤房扑",
    "artifact_excluded": "排除的伪差",
    "recording": "记录信息",
    "total_beat_count": "总心搏数",
    "excluded_artifact_beat_count": "排除的伪差心搏数",
    "ecg_channel_count": "心电通道数",
    "start_time": "开始时间",
    "last_beat_time": "最后心搏时间",
    "end_time": "结束时间",
    "duration_hms": "持续时间",
    "heart_rate": "心率",
    "global": "全局心率",
    "sinus": "窦性心率",
    "window_count": "有效窗口数",
    "average_hr_bpm": "平均心率_bpm",
    "fastest": "最快心率",
    "slowest": "最慢心率",
    "hr_bpm": "心率_bpm",
    "time": "发生时间",
    "heart_rate_abnormality": "心率异常",
    "tachycardia": "心动过速",
    "bradycardia": "心动过缓",
    "pauses": "停搏",
    "event_count": "事件次数",
    "total_duration_hms": "总持续时间",
    "longest_event": "最长事件",
    "beat_count": "心搏数",
    "longest_pause": "最长停搏",
    "rr_hms": "RR间期",
    "total_duration": "总持续时间",
    "burden_percent": "负荷百分比",
    "beat_percentage": "心搏占比百分比",
    "single_count": "单发次数",
    "pair_count": "成对次数",
    "run_count": "房速室速总次数",
    "short_run_count": "短阵次数",
    "sustained_run_count": "持续性次数",
    "longest_run": "最长事件",
    "fastest_run": "最快事件",
    "bigeminy_event_count": "二联律次数",
    "trigeminy_event_count": "三联律次数",
}


def load_beats(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "final_symbol" not in frame.columns:
        raise ValueError("Input CSV must contain 'final_symbol'.")
    timestamp_column = next((k for k in ("timestamp", "r_timestamp", "v5_r_timestamp") if k in frame), None)
    if timestamp_column not in frame.columns:
        raise ValueError("Input CSV must contain 'timestamp' or 'r_timestamp'.")

    beats = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame[timestamp_column], errors="coerce", format="mixed"),
            "final_symbol": frame["final_symbol"].astype("string"),
        }
    )
    beats["final_symbol"] = beats["final_symbol"].str.strip()
    if beats["timestamp"].isna().any():
        raise ValueError("Input CSV contains missing or unparseable timestamps.")
    if beats["final_symbol"].isna().any():
        raise ValueError("Input CSV contains missing final_symbol values.")
    if not beats["timestamp"].is_monotonic_increasing:
        raise ValueError("Beat timestamps must be sorted in increasing order.")
    if beats["timestamp"].duplicated().any():
        raise ValueError("Beat timestamps must be unique.")
    if len(beats) < 2:
        raise ValueError("At least two beats are required.")
    beats["rr_seconds"] = beats["timestamp"].diff().dt.total_seconds()
    if (beats["rr_seconds"].iloc[1:] <= 0).any():
        raise ValueError("All RR intervals must be positive.")
    return beats


def read_edf_duration_seconds(path: str | Path) -> float:
    duration = open_recording(path).header.duration_s
    if duration <= 0:
        raise ValueError(f"Recording duration must be positive: {path}")
    return duration


def read_edf_start_time(path: str | Path) -> pd.Timestamp:
    return pd.Timestamp(open_recording(path).header.start_time)


def read_edf_ecg_channel_count(path: str | Path) -> int:
    return len(infer_lead_map(path))


def analyze_beats(
    beats: pd.DataFrame,
    *,
    source_path: Path | None = None,
    edf_path: Path | None = None,
    edf_duration_seconds: float | None = None,
    recording_start: pd.Timestamp | None = None,
    ecg_channel_count: int | None = None,
    atrial_labels: set[str] | None = None,
    ventricular_labels: set[str] | None = None,
    af_labels: set[str] | None = None,
    normal_labels: set[str] | None = None,
    artifact_labels: set[str] | None = None,
    quality_gaps: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    atrial_labels = atrial_labels or {"S", "Se"}
    ventricular_labels = ventricular_labels or {"V", "Ve"}
    af_labels = af_labels or {"Af", "AFL"}
    normal_labels = normal_labels or {"N"}
    artifact_labels = artifact_labels or {"X"}
    _validate_normalized_beats(beats)

    original_beats = beats
    csv_duration = _seconds(original_beats["timestamp"].iloc[-1] - original_beats["timestamp"].iloc[0])
    recording_duration = float(edf_duration_seconds) if edf_duration_seconds is not None else csv_duration
    effective_start = pd.Timestamp(recording_start) if recording_start is not None else original_beats["timestamp"].iloc[0]
    recording_end = effective_start + pd.Timedelta(seconds=recording_duration)
    if effective_start > original_beats["timestamp"].iloc[0] or recording_end < original_beats["timestamp"].iloc[-1]:
        raise ValueError("Recording boundaries do not contain all CSV beat timestamps.")

    if quality_gaps:
        original_beats = _mark_quality_breaks(original_beats, quality_gaps)
    beats = original_beats.loc[~original_beats["final_symbol"].isin(artifact_labels)].copy().reset_index(drop=True)
    if len(beats) < 2:
        raise ValueError("At least two non-artifact beats are required.")
    beats["rr_seconds"] = beats["timestamp"].diff().dt.total_seconds()
    if quality_gaps:
        beats = _mark_quality_breaks(beats, quality_gaps)

    windows = _heart_rate_windows(beats, normal_labels)
    global_hr = _heart_rate_summary(windows, beats["rr_seconds"].iloc[1:])
    sinus_windows = _heart_rate_windows(original_beats, normal_labels, rr_count=3)
    sinus_windows = sinus_windows[sinus_windows["all_normal"]]
    normal_mask = original_beats["final_symbol"].isin(normal_labels)
    sinus_rr = original_beats.loc[normal_mask & normal_mask.shift(fill_value=False), "rr_seconds"]
    sinus_hr = _sinus_heart_rate_summary(sinus_windows, sinus_rr)

    tachy = _tachycardia_events(beats, windows, windows["hr_bpm"] > 100, max_gap_windows=30)
    brady = _bradycardia_events(beats, windows, windows["hr_bpm"] < 60, normal_labels)
    pauses = _pause_events(original_beats)
    af_events = _af_events(beats, af_labels, recording_end, max_interruption_seconds=3.0)
    atrial_all_runs = _label_runs(beats, atrial_labels, recording_end, minimum_beats=1)
    ventricular_all_runs = _label_runs(beats, ventricular_labels, recording_end, minimum_beats=1)
    atrial_runs = _classify_ectopic_runs(atrial_all_runs)
    ventricular_runs = _classify_ectopic_runs(ventricular_all_runs)

    patterns = {
        "atrial_bigeminy": _pattern_events(beats, normal_labels, atrial_labels, normal_count=1, minimum_cycles=3, max_gap_beats=6, recording_end=recording_end),
        "atrial_trigeminy": _pattern_events(beats, normal_labels, atrial_labels, normal_count=2, minimum_cycles=2, max_gap_beats=8, recording_end=recording_end),
        "ventricular_bigeminy": _pattern_events(beats, normal_labels, ventricular_labels, normal_count=1, minimum_cycles=3, max_gap_beats=6, recording_end=recording_end),
        "ventricular_trigeminy": _pattern_events(beats, normal_labels, ventricular_labels, normal_count=2, minimum_cycles=2, max_gap_beats=8, recording_end=recording_end),
    }

    events = {
        "tachycardia": tachy,
        "bradycardia": brady,
        "pauses": pauses,
        "af_afl": af_events,
        "atrial_runs": atrial_runs,
        "ventricular_runs": ventricular_runs,
        **patterns,
    }
    for name, columns in EVENT_COLUMNS.items():
        events[name] = events[name].reindex(columns=columns)

    summary = {
        "input": {
            "beats_csv": str(source_path) if source_path else None,
            "edf": str(edf_path) if edf_path else None,
            "duration_source": "edf" if edf_duration_seconds is not None else "csv_first_last_beat",
            "labels": {
                "normal": sorted(normal_labels),
                "atrial": sorted(atrial_labels),
                "ventricular": sorted(ventricular_labels),
                "af_afl": sorted(af_labels),
                "artifact_excluded": sorted(artifact_labels),
            },
        },
        "recording": {
            "total_beat_count": int(len(beats)),
            "excluded_artifact_beat_count": int(len(original_beats) - len(beats)),
            "ecg_channel_count": ecg_channel_count,
            "start_time": _iso(effective_start),
            "last_beat_time": _iso(original_beats["timestamp"].iloc[-1]),
            "end_time": _iso(recording_end),
            "duration_seconds": recording_duration,
        },
        "heart_rate": {"global": global_hr, "sinus": sinus_hr},
        "heart_rate_abnormality": {
            "tachycardia": _window_event_summary(tachy),
            "bradycardia": _window_event_summary(brady),
            "pauses": _pause_summary(pauses),
        },
        "af_afl": _af_summary(af_events, recording_duration),
        "atrial": _ectopic_summary(atrial_all_runs, atrial_runs, patterns["atrial_bigeminy"], patterns["atrial_trigeminy"], len(beats)),
        "ventricular": _ectopic_summary(ventricular_all_runs, ventricular_runs, patterns["ventricular_bigeminy"], patterns["ventricular_trigeminy"], len(beats)),
    }
    return _jsonable(summary), events


def _mark_quality_breaks(beats: pd.DataFrame, gaps: list) -> pd.DataFrame:
    beats = beats.copy()
    times = beats["timestamp"]
    previous = times.shift()
    beats["quality_break"] = False
    beats["quality_end"] = pd.NaT
    for start, end in sorted(gaps):
        crosses = previous.lt(end) & times.ge(end)
        beats.loc[crosses, ["quality_break", "rr_seconds"]] = [True, float("nan")]
        position = int(times.searchsorted(start)) - 1
        if position >= 0:
            index = beats.index[position]
            if pd.isna(beats.at[index, "quality_end"]):
                beats.at[index, "quality_end"] = start
    return beats


def _quality_group(beats: pd.DataFrame) -> pd.Series:
    return beats.get("quality_break", pd.Series(False, index=beats.index)).cumsum()


def _event_end(beats: pd.DataFrame, last_index: int, fallback: pd.Timestamp) -> pd.Timestamp:
    if "quality_end" in beats and pd.notna(beats.at[last_index, "quality_end"]):
        return beats.at[last_index, "quality_end"]
    return fallback


def write_results(summary: dict[str, Any], events: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    event_dir = out_dir / "events"
    event_dir.mkdir(parents=True, exist_ok=True)
    formatted_summary = _format_summary_output(summary)
    formatted_summary["中文汇总"] = _translate_summary_keys(formatted_summary)
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(formatted_summary, handle, ensure_ascii=False, indent=2)
    for name, frame in events.items():
        output = _format_event_output(frame)
        output.to_csv(event_dir / f"{name}.csv", index=False)


def _format_summary_output(value: Any, key: str | None = None) -> Any:
    if isinstance(value, dict):
        formatted = {}
        for child_key, child_value in value.items():
            output_key = child_key
            if child_key.endswith("_seconds"):
                output_key = f"{child_key[:-8]}_hms"
            formatted[output_key] = _format_summary_output(child_value, child_key)
        return formatted
    if isinstance(value, list):
        return [_format_summary_output(item, key) for item in value]
    if key and key.endswith("_seconds") and value is not None:
        return _duration_hms(float(value))
    if key and key.endswith("hr_bpm") and value is not None:
        return int(round(float(value)))
    if key == "beat_percentage" and value is not None:
        return round(float(value), 1)
    if key == "burden_percent" and value is not None:
        return round(float(value), 2)
    if key in {"start_time", "end_time", "last_beat_time", "time"} and value is not None:
        return _iso_seconds(value)
    return value


def _translate_summary_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            CHINESE_SUMMARY_KEYS.get(key, key): _translate_summary_keys(child)
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_translate_summary_keys(item) for item in value]
    return value


def _format_event_output(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in ("start_time", "end_time"):
        if column in output:
            output[column] = output[column].map(_iso_seconds)
    for column in list(output.columns):
        if column.endswith("_seconds"):
            output[column] = output[column].map(
                lambda value: _duration_hms(float(value)) if pd.notna(value) else None
            )
            output = output.rename(columns={column: f"{column[:-8]}_hms"})
        elif column.endswith("_hr_bpm"):
            output[column] = output[column].map(
                lambda value: int(round(float(value))) if pd.notna(value) else None
            )
    return output


def _validate_normalized_beats(beats: pd.DataFrame) -> None:
    required = {"timestamp", "final_symbol", "rr_seconds"}
    if not required.issubset(beats.columns):
        raise ValueError(f"Normalized beats are missing columns: {sorted(required - set(beats.columns))}")
    if len(beats) < 2 or beats["rr_seconds"].iloc[1:].dropna().empty:
        raise ValueError("No valid RR intervals are available.")


def _heart_rate_windows(
    beats: pd.DataFrame, normal_labels: set[str], *, rr_count: int = 8
) -> pd.DataFrame:
    rows = []
    symbols = beats["final_symbol"].astype(str).tolist()
    times = beats["timestamp"].tolist()
    window_durations = beats["rr_seconds"].rolling(rr_count).sum()
    for end in range(rr_count, len(beats)):
        duration = float(window_durations.iloc[end])
        if pd.isna(duration) or duration <= 0:
            continue
        rows.append(
            {
                "start_index": end - rr_count,
                "end_index": end,
                "start_time": times[end - rr_count],
                "end_time": times[end],
                "duration_seconds": duration,
                "beat_count": rr_count + 1,
                "hr_bpm": rr_count * 60.0 / duration,
                "center_time": times[end - rr_count] + (times[end] - times[end - rr_count]) / 2,
                "all_normal": all(
                    symbol in normal_labels for symbol in symbols[end - rr_count : end + 1]
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "start_index",
            "end_index",
            "start_time",
            "end_time",
            "duration_seconds",
            "beat_count",
            "hr_bpm",
            "center_time",
            "all_normal",
        ],
    )


def _heart_rate_summary(windows: pd.DataFrame, rr: pd.Series) -> dict[str, Any]:
    valid_rr = pd.to_numeric(rr, errors="coerce").dropna()
    valid_rr = valid_rr[valid_rr > 0]
    average = float(len(valid_rr) * 60.0 / valid_rr.sum()) if len(valid_rr) else None
    if windows.empty:
        return {"window_count": 0, "average_hr_bpm": average, "fastest": None, "slowest": None}
    fastest = windows.loc[windows["hr_bpm"].idxmax()]
    slowest = windows.loc[windows["hr_bpm"].idxmin()]
    return {
        "window_count": int(len(windows)),
        "average_hr_bpm": average,
        "fastest": {"hr_bpm": float(fastest["hr_bpm"]), "time": _iso(fastest["center_time"])},
        "slowest": {"hr_bpm": float(slowest["hr_bpm"]), "time": _iso(slowest["center_time"])},
    }


def _sinus_heart_rate_summary(windows: pd.DataFrame, rr: pd.Series) -> dict[str, Any]:
    summary = _heart_rate_summary(windows, rr)
    if summary["fastest"] is not None:
        summary["fastest"]["hr_bpm"] = math.ceil(summary["fastest"]["hr_bpm"])
        summary["slowest"]["hr_bpm"] = math.floor(summary["slowest"]["hr_bpm"])
    return summary


def _tachycardia_events(
    beats: pd.DataFrame, windows: pd.DataFrame, mask: pd.Series, max_gap_windows: int
) -> pd.DataFrame:
    selected = windows.loc[mask].copy()
    rows = []
    if selected.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS["tachycardia"])
    groups = selected["end_index"].diff().gt(max_gap_windows + 1).cumsum()
    if "quality_break" in beats:
        groups += selected["end_index"].map(_quality_group(beats)).diff().ne(0).cumsum()
    for event_id, (_, group) in enumerate(selected.groupby(groups), 1):
        end_indices = group["end_index"].astype(int)
        rows.append(
            {
                "event_id": event_id,
                "start_time": group["center_time"].iloc[0],
                "end_time": group["center_time"].iloc[-1],
                "duration_seconds": float(beats.loc[end_indices, "rr_seconds"].sum()),
                "beat_count": int(len(group)),
                "max_hr_bpm": float(group["hr_bpm"].max()),
            }
        )
    return pd.DataFrame(rows)


def _bradycardia_events(
    beats: pd.DataFrame, windows: pd.DataFrame, mask: pd.Series, normal_labels: set[str]
) -> pd.DataFrame:
    selected = windows.loc[mask].copy()
    rows = []
    if selected.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS["bradycardia"])
    groups = selected["end_index"].diff().ne(1).cumsum()
    for _, group in selected.groupby(groups):
        start_index = int(group["start_index"].iloc[0])
        end_index = int(group["end_index"].iloc[-1])
        if not beats.loc[start_index:end_index, "final_symbol"].isin(normal_labels).all():
            continue
        rows.append(
            {
                "event_id": len(rows) + 1,
                "start_time": beats.at[start_index, "timestamp"],
                "end_time": beats.at[end_index, "timestamp"],
                "duration_seconds": _seconds(beats.at[end_index, "timestamp"] - beats.at[start_index, "timestamp"]),
                "beat_count": end_index - start_index + 1,
                "min_hr_bpm": float(group["hr_bpm"].min()),
            }
        )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS["bradycardia"])


def _pause_events(beats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx in beats.index[beats["rr_seconds"] >= 2.0]:
        rows.append(
            {
                "event_id": len(rows) + 1,
                "start_time": beats.at[idx - 1, "timestamp"],
                "end_time": beats.at[idx, "timestamp"],
                "rr_seconds": float(beats.at[idx, "rr_seconds"]),
            }
        )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS["pauses"])


def _label_runs(
    beats: pd.DataFrame, labels: set[str], recording_end: pd.Timestamp, minimum_beats: int
) -> pd.DataFrame:
    target = beats["final_symbol"].isin(labels)
    groups = target.ne(target.shift(fill_value=False)).cumsum() + _quality_group(beats)
    rows = []
    for _, group in beats.loc[target].groupby(groups[target]):
        if len(group) < minimum_beats:
            continue
        last_idx = int(group.index[-1])
        end_time = _event_end(beats, last_idx,
                              beats.at[last_idx + 1, "timestamp"] if last_idx + 1 < len(beats) else recording_end)
        duration = _seconds(end_time - group["timestamp"].iloc[0])
        internal_duration = _seconds(group["timestamp"].iloc[-1] - group["timestamp"].iloc[0])
        average_hr = (len(group) - 1) * 60.0 / internal_duration if len(group) > 1 and internal_duration > 0 else None
        rows.append(
            {
                "event_id": len(rows) + 1,
                "start_time": group["timestamp"].iloc[0],
                "end_time": end_time,
                "duration_seconds": duration,
                "beat_count": int(len(group)),
                "average_hr_bpm": average_hr,
            }
        )
    return pd.DataFrame(rows)


def _af_events(
    beats: pd.DataFrame,
    labels: set[str],
    recording_end: pd.Timestamp,
    max_interruption_seconds: float,
) -> pd.DataFrame:
    target = beats["final_symbol"].isin(labels)
    quality_groups = _quality_group(beats)
    groups = target.ne(target.shift(fill_value=False)).cumsum() + quality_groups
    strict_runs = []
    for _, group in beats.loc[target].groupby(groups[target]):
        strict_runs.append(
            {
                "start_index": int(group.index[0]),
                "last_index": int(group.index[-1]),
                "start_time": group["timestamp"].iloc[0],
                "last_time": group["timestamp"].iloc[-1],
                "beat_count": int(len(group)),
            }
        )
    if not strict_runs:
        return pd.DataFrame(columns=EVENT_COLUMNS["af_afl"])

    merged = []
    current = dict(strict_runs[0])
    for run in strict_runs[1:]:
        gap_seconds = _seconds(run["start_time"] - current["last_time"])
        if (gap_seconds <= max_interruption_seconds and
                quality_groups.loc[run["start_index"]] == quality_groups.loc[current["last_index"]]):
            current["last_index"] = run["last_index"]
            current["last_time"] = run["last_time"]
            current["beat_count"] += run["beat_count"]
        else:
            merged.append(current)
            current = dict(run)
    merged.append(current)

    rows = []
    for event_id, event in enumerate(merged, 1):
        start_index = event["start_index"]
        last_index = event["last_index"]
        left_boundary = beats.at[start_index, "timestamp"]
        if start_index > 0 and quality_groups.loc[start_index] == quality_groups.loc[start_index - 1]:
            previous = beats.at[start_index - 1, "timestamp"]
            left_boundary = previous + (left_boundary - previous) / 2
        right_boundary = beats.at[last_index, "timestamp"]
        if "quality_end" in beats and pd.notna(beats.at[last_index, "quality_end"]):
            right_boundary = beats.at[last_index, "quality_end"]
        elif last_index + 1 < len(beats):
            following = beats.at[last_index + 1, "timestamp"]
            right_boundary = right_boundary + (following - right_boundary) / 2
        else:
            right_boundary = recording_end
        duration = _seconds(right_boundary - left_boundary)
        rows.append(
            {
                "event_id": event_id,
                "start_time": event["start_time"],
                "end_time": event["last_time"],
                "duration_seconds": duration,
                "beat_count": event["beat_count"],
                "average_hr_bpm": event["beat_count"] * 60.0 / duration if duration > 0 else None,
            }
        )
    return pd.DataFrame(rows, columns=EVENT_COLUMNS["af_afl"])


def _classify_ectopic_runs(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS["atrial_runs"])
    result = runs.loc[runs["beat_count"] >= 3].copy()
    result["event_type"] = result["duration_seconds"].map(
        lambda value: "short_run" if value < 30.0 else "sustained"
    )
    return result


def _pattern_events(
    beats: pd.DataFrame,
    normal_labels: set[str],
    target_labels: set[str],
    *,
    normal_count: int,
    minimum_cycles: int,
    max_gap_beats: int,
    recording_end: pd.Timestamp,
) -> pd.DataFrame:
    symbols = beats["final_symbol"].astype(str).tolist()
    quality_groups = _quality_group(beats).tolist()
    period = normal_count + 1

    def matches(index):
        return (_matches_cycle(symbols, index, normal_labels, target_labels, normal_count)
                and quality_groups[index] == quality_groups[index + normal_count])

    rows = []
    index = 0
    while index + period * minimum_cycles <= len(symbols):
        if not matches(index):
            index += 1
            continue
        start = index
        cycles = 0
        while matches(index) and quality_groups[index] == quality_groups[start]:
            cycles += 1
            index += period
        if cycles >= minimum_cycles:
            end_time = _event_end(beats, index - 1, beats.at[index, "timestamp"] if index < len(beats) else recording_end)
            rows.append(
                {
                    "start_index": start,
                    "end_index": index - 1,
                    "start_time": beats.at[start, "timestamp"],
                    "end_time": end_time,
                    "duration_seconds": _seconds(end_time - beats.at[start, "timestamp"]),
                    "cycle_count": cycles,
                    "target_beat_count": cycles,
                }
            )
        else:
            index = start + 1

    merged = []
    for row in rows:
        if (merged and row["start_index"] - merged[-1]["end_index"] - 1 <= max_gap_beats
                and quality_groups[row["start_index"]] == quality_groups[merged[-1]["end_index"]]):
            previous = merged[-1]
            previous["end_index"] = row["end_index"]
            previous["end_time"] = row["end_time"]
            previous["duration_seconds"] = _seconds(row["end_time"] - previous["start_time"])
            previous["cycle_count"] += row["cycle_count"]
            previous["target_beat_count"] += row["target_beat_count"]
        else:
            merged.append(row.copy())

    for event_id, row in enumerate(merged, start=1):
        row["event_id"] = event_id
        row.pop("start_index")
        row.pop("end_index")
    return pd.DataFrame(merged)


def _matches_cycle(
    symbols: list[str], index: int, normal_labels: set[str], target_labels: set[str], normal_count: int
) -> bool:
    end = index + normal_count
    return (
        end < len(symbols)
        and all(symbols[pos] in normal_labels for pos in range(index, end))
        and symbols[end] in target_labels
    )


def _window_event_summary(events: pd.DataFrame) -> dict[str, Any]:
    if events.empty:
        return {"event_count": 0, "total_duration_seconds": 0.0, "longest_event": None}
    longest = _last_max_row(events, "beat_count")
    return {
        "event_count": int(len(events)),
        "total_duration_seconds": float(events["duration_seconds"].sum()),
        "longest_event": {
            "beat_count": int(longest["beat_count"]),
            "duration_seconds": float(longest["duration_seconds"]),
            "start_time": _iso(longest["start_time"]),
            "end_time": _iso(longest["end_time"]),
        },
    }


def _pause_summary(events: pd.DataFrame) -> dict[str, Any]:
    if events.empty:
        return {"event_count": 0, "longest_pause": None}
    longest = events.loc[events["rr_seconds"].idxmax()]
    return {
        "event_count": int(len(events)),
        "longest_pause": {
            "rr_seconds": float(longest["rr_seconds"]),
            "start_time": _iso(longest["start_time"]),
            "end_time": _iso(longest["end_time"]),
        },
    }


def _af_summary(events: pd.DataFrame, recording_duration: float) -> dict[str, Any]:
    if events.empty:
        return {
            "event_count": 0,
            "total_beat_count": 0,
            "average_hr_bpm": None,
            "total_duration_seconds": 0.0,
            "burden_percent": 0.0,
            "longest_event": None,
        }
    total_duration = float(events["duration_seconds"].sum())
    total_beats = int(events["beat_count"].sum())
    longest = _last_max_row(events, "beat_count")
    return {
        "event_count": int(len(events)),
        "total_beat_count": total_beats,
        "average_hr_bpm": total_beats * 60.0 / total_duration if total_duration > 0 else None,
        "total_duration_seconds": total_duration,
        "burden_percent": total_duration * 100.0 / recording_duration if recording_duration > 0 else None,
        "longest_event": {
            "duration_seconds": float(longest["duration_seconds"]),
            "beat_count": int(longest["beat_count"]),
            "average_hr_bpm": float(longest["average_hr_bpm"]),
            "start_time": _iso(longest["start_time"]),
            "end_time": _iso(longest["end_time"]),
        },
    }


def _ectopic_summary(
    all_runs: pd.DataFrame,
    runs: pd.DataFrame,
    bigeminy: pd.DataFrame,
    trigeminy: pd.DataFrame,
    total_beat_count: int,
) -> dict[str, Any]:
    single_count = int((all_runs["beat_count"] == 1).sum()) if not all_runs.empty else 0
    pair_count = int((all_runs["beat_count"] == 2).sum()) if not all_runs.empty else 0
    total_beats = int(all_runs["beat_count"].sum()) if not all_runs.empty else 0
    return {
        "total_beat_count": total_beats,
        "beat_percentage": total_beats * 100.0 / total_beat_count if total_beat_count else None,
        "single_count": single_count,
        "pair_count": pair_count,
        "run_count": int(len(runs)),
        "short_run_count": int((runs["event_type"] == "short_run").sum()) if not runs.empty else 0,
        "sustained_run_count": int((runs["event_type"] == "sustained").sum()) if not runs.empty else 0,
        "longest_run": _selected_run(runs, "beat_count"),
        "fastest_run": _selected_run(runs.dropna(subset=["average_hr_bpm"]), "average_hr_bpm"),
        "bigeminy_event_count": int(len(bigeminy)),
        "trigeminy_event_count": int(len(trigeminy)),
    }


def _selected_run(runs: pd.DataFrame, column: str) -> dict[str, Any] | None:
    if runs.empty:
        return None
    row = _last_max_row(runs, column)
    return {
        "beat_count": int(row["beat_count"]),
        "duration_seconds": float(row["duration_seconds"]),
        "average_hr_bpm": float(row["average_hr_bpm"]) if pd.notna(row["average_hr_bpm"]) else None,
        "start_time": _iso(row["start_time"]),
        "end_time": _iso(row["end_time"]),
    }


def _last_max_row(frame: pd.DataFrame, column: str) -> pd.Series:
    maximum = frame[column].max()
    return frame.loc[frame[column].eq(maximum)].iloc[-1]


def _seconds(value: Any) -> float:
    return float(pd.Timedelta(value).total_seconds())


def _iso(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).isoformat()


def _iso_seconds(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).floor("s").isoformat()


def _duration_hms(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value
