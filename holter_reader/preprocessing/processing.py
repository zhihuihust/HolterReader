from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import neurokit2 as nk
import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

from .constants import (
    DETECT_CHUNK_SECONDS,
    DETECT_OVERLAP_SECONDS,
    FILTER_HIGH_HZ,
    FILTER_LOW_HZ,
    MIN_VALID_LEADS_PER_BEAT,
)
from .recording_reader import RecordingReader, center_names, lead_map_from_header, open_recording, recording_path
from .models import BeatSegment, PreprocessResult, RPeak


def _case_tag_from_edf(edf_path: Path) -> str:
    if edf_path.suffix.lower() == ".hea":
        return edf_path.stem
    return edf_path.stem.split("_", 1)[0] if "_" in edf_path.stem else edf_path.stem


def _output_dir(edf_path: Path, out_dir: str) -> Path:
    if out_dir:
        return Path(out_dir).resolve()
    return Path.cwd() / "out" / _case_tag_from_edf(edf_path) / "preprocess"


def _sample_from_ms(ms: float, fs_hz: float) -> int:
    return int(round(ms * fs_hz / 1000.0))


def _read_full_signals(
    reader: RecordingReader,
    lead_map: dict[str, str],
    max_duration_seconds: float | None,
    start_ms: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float | int]], float, float, int]:
    total_duration_ms = int(round(reader.header.duration_s * 1000))
    start_ms = max(0, min(start_ms, total_duration_ms))
    end_ms = total_duration_ms
    if max_duration_seconds is not None and max_duration_seconds > 0:
        end_ms = min(total_duration_ms, start_ms + int(round(max_duration_seconds * 1000)))
    if end_ms <= start_ms:
        raise ValueError("Requested preprocess interval is empty")

    windows = reader.read_window(start_ms, end_ms, labels=list(lead_map.values()))
    fs_values = {round(float(window.fs_hz), 6) for window in windows}
    if len(fs_values) != 1:
        raise ValueError(f"Preprocess requires equal sampling rates, got {sorted(fs_values)}")

    signals = {
        alias: np.asarray(window.values, dtype=np.float32)
        for alias, window in zip(lead_map, windows, strict=True)
    }
    summaries = {
        alias: window.to_summary()
        for alias, window in zip(lead_map, windows, strict=True)
    }
    return signals, summaries, float(windows[0].fs_hz), (end_ms - start_ms) / 1000.0, start_ms


def _bandpass(signal: np.ndarray, fs_hz: float) -> np.ndarray:
    high = min(FILTER_HIGH_HZ, fs_hz * 0.5 - 1.0)
    if high <= FILTER_LOW_HZ:
        raise ValueError(f"Sampling rate {fs_hz} Hz is too low for 0.5-40Hz filtering")
    sos = butter(4, [FILTER_LOW_HZ, high], btype="bandpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float32)).astype(np.float32, copy=False)


def _detect_rpeaks_for_lead(
    signal: np.ndarray,
    fs_hz: float,
    lead: str,
    start_ms: int,
) -> tuple[list[RPeak], list[dict[str, Any]]]:
    chunk_samples = max(int(DETECT_CHUNK_SECONDS * fs_hz), int(2 * fs_hz))
    overlap_samples = max(0, int(DETECT_OVERLAP_SECONDS * fs_hz))
    total_samples = int(signal.size)
    peaks: list[RPeak] = []
    errors: list[dict[str, Any]] = []

    for chunk_index, core_start in enumerate(range(0, total_samples, chunk_samples)):
        core_end = min(total_samples, core_start + chunk_samples)
        read_start = max(0, core_start - overlap_samples)
        read_end = min(total_samples, core_end + overlap_samples)
        chunk = np.asarray(signal[read_start:read_end], dtype=float)
        if chunk.size < max(10, int(fs_hz * 2)):
            errors.append({"lead": lead, "chunk_index": chunk_index, "error": "window_too_short"})
            continue

        try:
            _, info = nk.ecg_peaks(chunk, sampling_rate=fs_hz, method="neurokit", correct_artifacts=False)
            local_peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
        except Exception as exc:
            errors.append({"lead": lead, "chunk_index": chunk_index, "error": str(exc)})
            continue

        global_peaks = local_peaks + read_start
        core_peaks = global_peaks[(global_peaks >= core_start) & (global_peaks < core_end)]
        for sample_index in core_peaks:
            peaks.append(
                RPeak(
                    time_ms=start_ms + float(sample_index) * 1000.0 / fs_hz,
                    sample_index=int(sample_index),
                )
            )

    unique = {peak.sample_index: peak for peak in peaks}
    return sorted(unique.values(), key=lambda item: item.sample_index), errors


def _nearest_peak(
    peaks: list[RPeak],
    times: np.ndarray,
    center_ms: float,
    match_ms: float,
) -> RPeak | None:
    if not peaks:
        return None
    pos = int(np.searchsorted(times, center_ms))
    candidates: list[RPeak] = []
    if pos < len(peaks):
        candidates.append(peaks[pos])
    if pos > 0:
        candidates.append(peaks[pos - 1])
    if not candidates:
        return None
    best = min(candidates, key=lambda peak: abs(peak.time_ms - center_ms))
    return best if abs(best.time_ms - center_ms) <= match_ms else None


def _normalize_segment(segment: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(segment, dtype=np.float32)
    if arr.size < 3:
        return None
    arr = detrend(arr, type="linear").astype(np.float32, copy=False)
    arr = arr - float(np.mean(arr))
    scale = float(np.std(arr))
    if scale < 1e-8:
        return None
    return (arr / scale).astype(np.float32, copy=False)


def _segment_is_valid(
    signal: np.ndarray,
    center_sample: int,
    pre_samples: int,
    post_samples: int,
) -> bool:
    start = center_sample - pre_samples
    end = center_sample + post_samples
    expected = pre_samples + post_samples
    if start < 0 or end > signal.size or end <= start:
        return False
    segment = np.asarray(signal[start:end], dtype=np.float32)
    if segment.size != expected:
        return False
    return _normalize_segment(segment) is not None


def _build_beats(
    reader: RecordingReader,
    filtered_signals: dict[str, np.ndarray],
    rpeaks_by_lead: dict[str, list[RPeak]],
    fs_hz: float,
    pre_ms: int,
    post_ms: int,
    lead_r_match_ms: float,
    signal_start_ms: int,
) -> list[BeatSegment]:
    primary, *secondary = rpeaks_by_lead
    min_valid_leads = min(MIN_VALID_LEADS_PER_BEAT, len(rpeaks_by_lead))
    primary_peaks = rpeaks_by_lead[primary]
    pre_samples = _sample_from_ms(pre_ms, fs_hz)
    post_samples = _sample_from_ms(post_ms, fs_hz)
    rr_prev = [
        0 if index == 0 else int(round(primary_peaks[index].time_ms - primary_peaks[index - 1].time_ms))
        for index in range(len(primary_peaks))
    ]
    rr_next = [
        0 if index + 1 >= len(primary_peaks) else int(round(primary_peaks[index + 1].time_ms - primary_peaks[index].time_ms))
        for index in range(len(primary_peaks))
    ]

    beats: list[BeatSegment] = []
    peak_times_by_lead = {
        lead: np.asarray([peak.time_ms for peak in peaks], dtype=np.float64)
        for lead, peaks in rpeaks_by_lead.items()
    }
    for index, primary_peak in enumerate(primary_peaks):
        centers_ms: dict[str, float] = {primary: primary_peak.time_ms}
        center_samples_local: dict[str, int] = {primary: primary_peak.sample_index}
        center_samples: dict[str, int] = {
            primary: _sample_from_ms(primary_peak.time_ms, fs_hz)
        }
        notes: list[str] = []

        for lead in secondary:
            matched = _nearest_peak(rpeaks_by_lead[lead], peak_times_by_lead[lead], primary_peak.time_ms, lead_r_match_ms)
            if matched is None:
                centers_ms[lead] = primary_peak.time_ms
                center_samples_local[lead] = primary_peak.sample_index
                center_samples[lead] = _sample_from_ms(primary_peak.time_ms, fs_hz)
                notes.append(f"{lead}:fallback_to_primary_r")
            else:
                centers_ms[lead] = matched.time_ms
                center_samples_local[lead] = matched.sample_index
                center_samples[lead] = _sample_from_ms(matched.time_ms, fs_hz)

        invalid_leads: list[str] = []
        for lead in filtered_signals:
            if not _segment_is_valid(
                filtered_signals[lead],
                center_samples_local[lead],
                pre_samples,
                post_samples,
            ):
                invalid_leads.append(lead)

        if invalid_leads:
            notes.append(f"segment_out_of_bounds_or_flat:{','.join(invalid_leads)}")

        timestamp = (reader.header.start_time + timedelta(milliseconds=primary_peak.time_ms)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        beats.append(
            BeatSegment(
                beat_order=index + 1,
                r_ms=primary_peak.time_ms,
                r_sample_index=_sample_from_ms(primary_peak.time_ms, fs_hz),
                timestamp=timestamp,
                rr_prev_ms=rr_prev[index],
                rr_next_ms=rr_next[index],
                centers_ms=centers_ms,
                center_samples=center_samples,
                valid=len(filtered_signals) - len(invalid_leads) >= min_valid_leads,
                note=";".join(notes),
            )
        )
    return beats


def _write_beats_csv(path: Path, beats: list[BeatSegment], lead_map: dict[str, str]) -> None:
    prefixes = center_names(lead_map)
    fieldnames = [
        "beat_order",
        "r_peak_ms",
        "r_timestamp",
        "r_sample_index",
        *(f"{prefix}_center_ms" for prefix in prefixes.values()),
        *(f"{prefix}_center_sample" for prefix in prefixes.values()),
        "rr_prev_ms",
        "rr_next_ms",
        "valid",
        "note",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for beat in beats:
            writer.writerow(
                {
                    "beat_order": beat.beat_order,
                    "r_peak_ms": f"{beat.r_ms:.1f}",
                    "r_timestamp": beat.timestamp,
                    "r_sample_index": beat.r_sample_index,
                    **{f"{prefix}_center_ms": f"{beat.centers_ms[alias]:.1f}"
                       for alias, prefix in prefixes.items()},
                    **{f"{prefix}_center_sample": beat.center_samples[alias]
                       for alias, prefix in prefixes.items()},
                    "rr_prev_ms": beat.rr_prev_ms,
                    "rr_next_ms": beat.rr_next_ms,
                    "valid": str(beat.valid).lower(),
                    "note": beat.note,
                }
            )


def run_preprocess(
    edf_path: str | Path,
    out_dir: str = "",
    primary_lead: str | None = None,
    v1_lead: str | None = None,
    avr_lead: str | None = None,
    lead_r_match_ms: float = 80.0,
    pre_ms: int = 140,
    post_ms: int = 200,
    max_duration_seconds: float | None = None,
    start_time: str = "",
    start_seconds: float = 0.0,
    verbose: bool = False,
) -> PreprocessResult:
    edf = recording_path(edf_path).resolve()
    reader = open_recording(edf)
    lead_map = lead_map_from_header(reader.header, primary_lead=primary_lead,
                                    v1_lead=v1_lead, avr_lead=avr_lead)
    primary, *secondary = lead_map
    start_ms = _resolve_start_ms(reader, start_time=start_time, start_seconds=start_seconds)

    if verbose:
        print(f"Reading recording signals: {edf}", flush=True)
    raw_signals, raw_signal_summary, fs_hz, processed_duration_s, signal_start_ms = _read_full_signals(
        reader,
        lead_map,
        max_duration_seconds=max_duration_seconds,
        start_ms=start_ms,
    )

    if verbose:
        print(f"Filtering {processed_duration_s:.1f}s at {fs_hz:.1f}Hz", flush=True)
    filtered_signals = {lead: _bandpass(signal, fs_hz) for lead, signal in raw_signals.items()}

    rpeaks_by_lead: dict[str, list[RPeak]] = {}
    detect_errors: list[dict[str, Any]] = []
    for lead in filtered_signals:
        if verbose:
            print(f"Detecting R peaks: {lead}", flush=True)
        peaks, errors = _detect_rpeaks_for_lead(filtered_signals[lead], fs_hz, lead, signal_start_ms)
        rpeaks_by_lead[lead] = peaks
        detect_errors.extend(errors)

    if verbose:
        print(f"Building beat windows from {primary} R peaks: {len(rpeaks_by_lead[primary])} beats", flush=True)
    beats = _build_beats(
        reader,
        filtered_signals,
        rpeaks_by_lead,
        fs_hz=fs_hz,
        pre_ms=pre_ms,
        post_ms=post_ms,
        lead_r_match_ms=lead_r_match_ms,
        signal_start_ms=signal_start_ms,
    )

    output_dir = _output_dir(edf, out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    beats_csv = output_dir / "preprocess_beats.csv"
    summary_json = output_dir / "preprocess_summary.json"

    _write_beats_csv(beats_csv, beats, lead_map)

    valid_beat_count = sum(1 for beat in beats if beat.valid)
    fallback_counts = {
        lead: sum(1 for beat in beats if f"{lead}:fallback_to_primary_r" in beat.note)
        for lead in secondary
    }
    summary = {
        "input": {"edf_path": str(edf), "lead_map": lead_map, "channel_count": len(lead_map)},
        "lead_map": lead_map,
        "channel_count": len(lead_map),
        "parameters": {
            "filter_low_hz": FILTER_LOW_HZ,
            "filter_high_hz": FILTER_HIGH_HZ,
            "lead_r_match_ms": lead_r_match_ms,
            "pre_ms": pre_ms,
            "post_ms": post_ms,
            "min_valid_leads_per_beat": min(MIN_VALID_LEADS_PER_BEAT, len(lead_map)),
            "detect_chunk_seconds": DETECT_CHUNK_SECONDS,
            "detect_overlap_seconds": DETECT_OVERLAP_SECONDS,
            "max_duration_seconds": max_duration_seconds,
            "start_time": start_time,
            "start_seconds": start_seconds,
            "start_ms": signal_start_ms,
        },
        "edf": {
            "start_time": reader.header.start_time.isoformat(sep=" "),
            "duration_s": reader.header.duration_s,
            "num_data_records": reader.header.num_data_records,
            "duration_per_record_s": reader.header.duration_per_record_s,
        },
        "sampling_rate_hz": fs_hz,
        "processed_duration_s": processed_duration_s,
        "processed_start_time": (reader.header.start_time + timedelta(milliseconds=signal_start_ms)).isoformat(sep=" "),
        "raw_signal_summary": raw_signal_summary,
        "rpeak_counts": {lead: len(peaks) for lead, peaks in rpeaks_by_lead.items()},
        "base_beat_count": len(beats),
        "valid_beat_count": valid_beat_count,
        "invalid_beat_count": len(beats) - valid_beat_count,
        "fallback_to_primary_r_counts": fallback_counts,
        "rpeak_detection_errors": {"error_count": len(detect_errors), "errors": detect_errors[:50]},
        "outputs": {
            "beats_csv": str(beats_csv),
            "summary_json": str(summary_json),
        },
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreprocessResult(
        beats_csv=beats_csv,
        summary_json=summary_json,
        beat_count=len(beats),
        valid_beat_count=valid_beat_count,
    )


def _resolve_start_ms(reader: RecordingReader, *, start_time: str, start_seconds: float) -> int:
    if start_seconds > 0:
        return int(round(start_seconds * 1000))
    text = start_time.strip()
    if not text:
        return 0
    if ":" in text and len(text.split()) == 1:
        hour, minute, *rest = [int(part) for part in text.split(":")]
        second = rest[0] if rest else 0
        candidate = datetime.combine(reader.header.start_time.date(), datetime.min.time()).replace(
            hour=hour,
            minute=minute,
            second=second,
        )
        while candidate < reader.header.start_time:
            candidate += timedelta(days=1)
    else:
        candidate = datetime.fromisoformat(text.replace("T", " "))
    return int(round((candidate - reader.header.start_time).total_seconds() * 1000.0))
