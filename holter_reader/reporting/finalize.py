from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from scipy.signal import butter, sosfiltfilt

from holter_reader.config import resolve_api_key, resolve_base_url, resolve_model
from holter_reader.preprocessing.recording_reader import lead_map_from_header, open_recording
from .report_language import strip_title_en, strip_title_zh
from .llm_options import report_options
from .report_checks import AF_REPORT_STRIPS, CHECK_STRIPS, include_section, partial_review, partial_section_text, passed_strips


VERIFICATION_SCHEMA_VERSION = "holter_reader_conclusion_verification_v1"
FINAL_REPORT_SCHEMA_VERSION = "holter_reader_report_v1"
REPORT_ORDER = [
    "dominant_rhythm",
    "atrial_fibrillation",
    "atrial_premature_beats",
    "ventricular_premature_beats",
    "long_rr_or_pause",
    "atrial_escape",
    "ventricular_escape",
]
STATUS_VALUES = {"passed", "passed_with_review", "failed"}
FILTER_LOW_HZ = 0.5
FILTER_HIGH_HZ = 40.0
STRIP_DISPLAY_SECONDS = 7.5
AF_BOUNDARY_SEARCH_SECONDS = 60.0
# Matplotlib maintains process-wide plotting state, including during window shifts.
_RENDER_LOCK = threading.Lock()
VerificationLLM = Callable[[dict[str, Any], str, str, str], dict[str, Any]]


@dataclass(frozen=True)
class EdfSignal:
    index: int
    label: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: float
    digital_max: float
    samples_per_record: int

    @property
    def gain(self) -> float:
        return (self.physical_max - self.physical_min) / (self.digital_max - self.digital_min)

    @property
    def offset(self) -> float:
        return self.physical_min - self.digital_min * self.gain


@dataclass(frozen=True)
class EdfHeader:
    path: Path
    start_time: pd.Timestamp
    header_bytes: int
    record_count: int
    record_duration_seconds: float
    signals: list[EdfSignal]
    recording_duration: float | None = None
    selected_channels: tuple[str, ...] = ()

    @property
    def record_bytes(self) -> int:
        return sum(signal.samples_per_record for signal in self.signals) * 2

    @property
    def duration_seconds(self) -> float:
        if self.recording_duration is not None:
            return self.recording_duration
        return self.record_count * self.record_duration_seconds

    @property
    def ecg_signals(self) -> list[EdfSignal]:
        if self.selected_channels:
            return [s for s in self.signals if s.label in self.selected_channels]
        channels = [s for s in self.signals if s.label.lower() != "edf annotations"]
        return [s for s in channels if "ECG" in s.label.upper()] or channels[:3]


def verify_conclusions(
    sections_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    events_dir: str | Path,
    edf_path: str | Path,
    out_dir: str | Path,
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    llm_callable: VerificationLLM | None = None,
    max_workers: int = 4,
) -> dict[str, Any]:
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    out_dir = Path(out_dir)
    checkpoints_dir = out_dir / "verification_checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_lock = threading.Lock()
    strips_dir = out_dir / "strips"
    verification_strips_dir = out_dir / "verification_strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    verification_strips_dir.mkdir(parents=True, exist_ok=True)

    sections_payload = _read_json(Path(sections_path))
    sections = _load_sections(sections_payload)
    summary = _read_json(Path(summary_path))
    beats = _read_beats(final_beats_path)
    events = _read_events_dir(events_dir)
    edf_header = read_edf_header(edf_path)

    strip_requests = plan_strip_requests(sections, summary, beats, events)
    disease_ids = _ordered_section_ids(sections)
    requests = {disease_id: [] for disease_id in disease_ids}
    for request in strip_requests:
        requests[request["disease_id"]].append(request)

    results = {}
    pending = []
    for disease_id in disease_ids:
        if Path(disease_id).name != disease_id:
            raise ValueError(f"Invalid disease_id: {disease_id}")
        checkpoint = checkpoints_dir / f"{disease_id}.json"
        cached = _load_verification_checkpoint(checkpoint, requests[disease_id])
        if cached is None:
            pending.append(disease_id)
        else:
            results[disease_id] = cached

    if llm_callable is None and any(requests[key] for key in pending):
        # Configuration errors must not be retried as failed waveform checks.
        model = resolve_model(model)
        base_url = resolve_base_url(base_url)
        resolve_api_key(api_key_env)
    llm = llm_callable or _call_verification_llm

    def verify_one(disease_id: str) -> tuple[str, dict]:
        # Only this worker owns these requests, including any shifted replacements.
        request_by_id = {req["strip_id"]: dict(req) for req in requests[disease_id]}
        strips = [render_strip(req, edf_header, beats, strips_dir,
                               verification_strips_dir=verification_strips_dir)
                  for req in request_by_id.values()]
        if not strips:
            item = _failed_verification("No raw ECG strip was available for verification.")
        else:
            item = _verify_one_with_retries(
                disease_id, sections[disease_id], strips, model, base_url, api_key_env, llm,
                edf_header=edf_header, beats=beats, strips_dir=strips_dir,
                verification_strips_dir=verification_strips_dir, request_by_id=request_by_id,
            )
        result = {"item": item, "strips": strips}
        checkpoint = checkpoints_dir / f"{disease_id}.json"
        with checkpoint_lock:
            temp = checkpoint.with_suffix(".json.tmp")
            _write_json(temp, result)
            temp.replace(checkpoint)
        return disease_id, result

    if max_workers > 1 and len(pending) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as pool:
            results.update(pool.map(verify_one, pending))
    else:
        results.update(map(verify_one, pending))

    strips_by_id = {strip["strip_id"]: strip for result in results.values() for strip in result["strips"]}
    strip_manifest = [strips_by_id[req["strip_id"]] for req in strip_requests]
    verification = {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "verifications": {},
        "excluded_sections": {},
    }
    for disease_id in disease_ids:
        item = results[disease_id]["item"]
        verification["verifications"][disease_id] = item
        if not include_section(disease_id, item):
            verification["excluded_sections"][disease_id] = {
                "reason": _verification_failure_reason(item),
            }

    _write_json(out_dir / "strip_manifest.json", {"strips": strip_manifest})
    _write_json(out_dir / "conclusion_verification.json", verification)
    return verification


def _load_verification_checkpoint(path: Path, requests: list[dict]) -> dict | None:
    """Check IDs before rendering so a resume never overwrites a shifted strip."""
    if not path.is_file():
        return None
    try:
        cached = _read_json(path)
        strips = cached["strips"]
        if not isinstance(strips, list) or len(strips) != len(requests):
            return None
        for strip, req in zip(strips, requests):
            if strip["strip_id"] != req["strip_id"] or strip["disease_id"] != req["disease_id"]:
                return None
        _validate_verification_item(cached["item"], strips)
        return cached
    except (KeyError, TypeError, ValueError):
        return None


def assemble_final_report(sections: dict[str, Any], verification: dict[str, Any], *,
                          preverification_summary: dict | None = None) -> dict[str, Any]:
    verifications = verification.get("verifications", {})
    excluded = dict(verification.get("excluded_sections", {}))
    included = []
    paragraphs = []
    display_strips = {}
    needs_human_review = False

    for disease_id in _ordered_section_ids(sections):
        item = verifications.get(disease_id, {})
        if not include_section(disease_id, item):
            continue
        # Old verification caches may have excluded the whole section.
        excluded.pop(disease_id, None)
        if disease_id in CHECK_STRIPS:
            strips = list(passed_strips(disease_id, item).values())
            if partial_review(disease_id, item) or (
                    disease_id == "atrial_fibrillation" and len(strips) < len(AF_REPORT_STRIPS)):
                needs_human_review = True
        else:
            strips = item.get("display_strips") or []
        included.append(disease_id)
        text = sections[disease_id]["quantitative_report"]
        if (preverification_summary is not None and disease_id != "atrial_fibrillation"
                and partial_review(disease_id, item)):
            text = partial_section_text(disease_id, item, preverification_summary)
        paragraphs.append(f"{len(paragraphs) + 1}. {text}")
        if strips:
            display_strips[disease_id] = strips
        if sections[disease_id].get("needs_human_review") or item.get("status") == "passed_with_review":
            needs_human_review = True

    return {
        "schema_version": FINAL_REPORT_SCHEMA_VERSION,
        "report_text": "\n\n".join(paragraphs),
        "included_sections": included,
        "excluded_sections": excluded,
        "display_strips": display_strips,
        "needs_human_review": needs_human_review,
    }


def finalize_report(
    sections_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    events_dir: str | Path,
    edf_path: str | Path,
    out_dir: str | Path,
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    llm_callable: VerificationLLM | None = None,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    verification = verify_conclusions(
        sections_path,
        summary_path,
        final_beats_path,
        events_dir,
        edf_path,
        out_dir,
        model=model,
        base_url=base_url,
        api_key_env=api_key_env,
        llm_callable=llm_callable,
    )
    sections = _load_sections(_read_json(Path(sections_path)))
    final_report = assemble_final_report(sections, verification,
                                         preverification_summary=_read_json(Path(summary_path)))
    _write_json(out_dir / "final_report.json", final_report)
    return final_report


def plan_strip_requests(
    sections: dict[str, Any],
    summary: dict[str, Any],
    beats: pd.DataFrame,
    events: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    requests = []
    for disease_id in _ordered_section_ids(sections):
        if disease_id == "dominant_rhythm":
            requests.extend(_plan_dominant_strips(summary, beats))
        elif disease_id == "atrial_fibrillation":
            requests.extend(_plan_af_strips(summary, events, beats))
        elif disease_id == "atrial_premature_beats":
            requests.extend(_plan_atrial_strips(summary, beats))
        elif disease_id == "ventricular_premature_beats":
            requests.extend(_plan_ventricular_strips(summary, beats))
        elif disease_id == "long_rr_or_pause":
            requests.extend(_plan_long_rr_strips(summary, beats, events))
    return _dedupe_strip_requests(requests)


def read_edf_header(path: str | Path) -> EdfHeader:
    header = open_recording(path).header
    signals = [
        EdfSignal(i, s.label, s.phys_dimension, s.phys_min, s.phys_max,
                  s.dig_min, s.dig_max, s.samples_per_record)
        for i, s in enumerate(header.signals)
    ]
    return EdfHeader(header.path, pd.Timestamp(header.start_time), header.header_bytes,
                     header.num_data_records, header.duration_per_record_s, signals, header.duration_s,
                     tuple(lead_map_from_header(header).values()))


def read_edf_window(
    header: EdfHeader,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    *,
    signal_labels: list[str] | None = None,
) -> dict[str, Any]:
    requested_start_offset = (pd.Timestamp(start_time) - header.start_time).total_seconds()
    requested_end_offset = (pd.Timestamp(end_time) - header.start_time).total_seconds()
    requested_duration = max(0.0, requested_end_offset - requested_start_offset)
    start_offset = requested_start_offset
    end_offset = requested_end_offset
    if start_offset < 0:
        start_offset = 0.0
        end_offset = min(header.duration_seconds, requested_duration)
    if end_offset > header.duration_seconds:
        end_offset = header.duration_seconds
        start_offset = max(0.0, end_offset - requested_duration)
    if end_offset <= start_offset:
        raise ValueError(f"Requested EDF window is outside recording: {start_time} - {end_time}")

    selected = header.ecg_signals
    if signal_labels:
        wanted = set(signal_labels)
        selected = [signal for signal in selected if signal.label in wanted]
    if not selected:
        raise ValueError("No ECG signals selected for EDF window.")

    if header.path.suffix.lower() == ".hea":
        windows = open_recording(header.path).read_window(
            round(start_offset * 1000), round(end_offset * 1000),
            labels=[signal.label for signal in selected],
        )
        signals = {window.label: window.values for window in windows}
    else:
        signals = _edf_strip_samples(header, selected, start_offset, end_offset)
    # The strip plotter expects microvolts. WFDB physical samples are often in mV.
    for signal in selected:
        scale = {"mv": 1_000, "v": 1_000_000}.get(signal.physical_dimension.lower(), 1)
        if scale != 1:
            signals[signal.label] = signals[signal.label] * scale
    sampling_rate = selected[0].samples_per_record / header.record_duration_seconds
    time_seconds = np.arange(len(next(iter(signals.values())))) / sampling_rate
    actual_start_time = header.start_time + pd.Timedelta(seconds=start_offset)
    actual_end_time = header.start_time + pd.Timedelta(seconds=end_offset)
    return {
        "start_time": str(actual_start_time),
        "end_time": str(actual_end_time),
        "sampling_rate_hz": sampling_rate,
        "time_seconds": time_seconds,
        "signals": signals,
    }


def render_strip(
    request: dict[str, Any],
    edf_header: EdfHeader,
    beats: pd.DataFrame,
    strips_dir: Path,
    *,
    verification_strips_dir: Path | None = None,
) -> dict[str, Any]:
    start_time = pd.Timestamp(request["start_time"])
    end_time = pd.Timestamp(request["end_time"])
    window = read_edf_window(edf_header, start_time, end_time)
    window = _filter_ecg_window(window)
    image_path = strips_dir / f"{request['strip_id']}.png"
    verification_image_path = None
    with _RENDER_LOCK:
        _plot_strip(window, request, beats, image_path, show_annotations=True)
        if verification_strips_dir is not None:
            verification_image_path = verification_strips_dir / f"{request['strip_id']}_blind.png"
            _plot_strip(window, request, beats, verification_image_path, show_annotations=False)
    manifest_item = {
        "strip_id": request["strip_id"],
        "disease_id": request["disease_id"],
        "check_id": request["check_id"],
        "image_path": str(image_path),
        "verification_image_path": str(verification_image_path) if verification_image_path is not None else str(image_path),
        "start_time": window["start_time"],
        "end_time": window["end_time"],
        "requested_start_time": request["start_time"],
        "requested_end_time": request["end_time"],
        "reason": request["reason"],
        "source_refs": request.get("source_refs", []),
        "filter": window.get("filter", {}),
    }
    english_image = image_path.with_stem(image_path.stem + "_en")
    if english_image.is_file():
        manifest_item["image_path_en"] = str(english_image)
    for key in [
        "label_boundary_time",
        "refined_boundary_time",
        "boundary_shift_seconds",
        "boundary_refinement_method",
        "boundary_refinement_score",
        "boundary_refinement_confidence",
        "boundary_refinement_reason",
    ]:
        if key in request:
            manifest_item[key] = request[key]
    return manifest_item


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify HolterReader conclusions with raw ECG strips and assemble final report.")
    parser.add_argument("--sections", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--final-beats", required=True)
    parser.add_argument("--events-dir", required=True)
    parser.add_argument("--recording", "--edf", dest="edf", required=True)
    parser.add_argument("--out", required=True)
    from holter_reader.config import add_controller_options
    add_controller_options(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    finalize_report(
        args.sections,
        args.summary,
        args.final_beats,
        args.events_dir,
        args.edf,
        args.out,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )


def _plan_dominant_strips(summary: dict[str, Any], beats: pd.DataFrame) -> list[dict[str, Any]]:
    requests = []
    normal = _representative_normal_beat_time(beats)
    if normal is not None:
        requests.append(_beat_strip_request("strip_dominant_sinus_001", "dominant_rhythm", "dominant_sinus", normal, 3, "Representative sinus rhythm strip"))
    heart_rate = summary.get("heart_rate", {}) if isinstance(summary.get("heart_rate"), dict) else {}
    global_hr = heart_rate.get("global", {}) if isinstance(heart_rate.get("global"), dict) else {}
    slowest = global_hr.get("slowest", {}) if isinstance(global_hr.get("slowest"), dict) else {}
    fastest = global_hr.get("fastest", {}) if isinstance(global_hr.get("fastest"), dict) else {}
    if slowest.get("time"):
        requests.append(
            _time_window_request(
                "strip_hr_slowest_001",
                "dominant_rhythm",
                "hr_slowest",
                pd.Timestamp(slowest["time"]),
                3,
                "Minimum heart rate across the recording",
                ["summary.heart_rate.global.slowest"],
            )
        )
    if fastest.get("time"):
        requests.append(
            _time_window_request(
                "strip_hr_fastest_001",
                "dominant_rhythm",
                "hr_fastest",
                pd.Timestamp(fastest["time"]),
                3,
                "Maximum heart rate across the recording",
                ["summary.heart_rate.global.fastest"],
            )
        )
    af = summary.get("af_afl", {}) if isinstance(summary.get("af_afl"), dict) else {}
    longest = af.get("longest_event", {}) if isinstance(af.get("longest_event"), dict) else {}
    if longest.get("start_time") and longest.get("end_time"):
        requests.append(
            _time_window_request(
                "strip_dominant_abnormal_001",
                "dominant_rhythm",
                "dominant_abnormal_rhythm",
                _midpoint_time(longest["start_time"], longest["end_time"]),
                10,
                "Representative strip of the main abnormal rhythm",
                ["summary.af_afl.longest_event"],
            )
        )
    return requests


def _plan_af_strips(summary: dict[str, Any], events: dict[str, pd.DataFrame], beats: pd.DataFrame) -> list[dict[str, Any]]:
    event = _longest_event_from_summary_or_table(summary.get("af_afl", {}), events.get("af_afl"))
    if not event:
        return []
    start = pd.Timestamp(event["start_time"])
    end = pd.Timestamp(event["end_time"])
    refined_start = _refine_af_boundary_by_rr(beats, start, "onset")
    refined_end = _refine_af_boundary_by_rr(beats, end, "offset")
    return [
        _af_boundary_request("strip_af_onset_001", "af_onset", start, refined_start, "Verify AF onset"),
        _af_boundary_request("strip_af_offset_001", "af_offset", end, refined_end, "Verify AF termination"),
        _time_window_request(
            "strip_af_episode_001",
            "atrial_fibrillation",
            "af_episode",
            start + (end - start) / 2,
            10,
            "Assess RR irregularity and P/F waves during the AF episode",
            ["summary.af_afl.longest_event"],
        ),
    ]


def _plan_atrial_strips(summary: dict[str, Any], beats: pd.DataFrame) -> list[dict[str, Any]]:
    requests = []
    representative = _representative_atrial_premature_time(beats)
    if representative is not None:
        requests.append(_beat_strip_request("strip_sve_representative_001", "atrial_premature_beats", "sve_representative", representative, 3, "Representative PAC strip"))
    atrial = summary.get("atrial", {}) if isinstance(summary.get("atrial"), dict) else {}
    longest = atrial.get("longest_run", {}) if isinstance(atrial.get("longest_run"), dict) else {}
    fastest = atrial.get("fastest_run", {}) if isinstance(atrial.get("fastest_run"), dict) else {}
    if atrial.get("run_count", 0) and longest.get("start_time") and longest.get("end_time"):
        requests.append(_event_request("strip_sve_longest_run_001", "atrial_premature_beats", "sve_longest_run", longest, 3, "Verify the longest short run of atrial tachycardia"))
    if atrial.get("run_count", 0) and fastest.get("start_time") and fastest.get("end_time"):
        requests.append(_event_request("strip_sve_fastest_run_001", "atrial_premature_beats", "sve_fastest_run", fastest, 3, "Verify the fastest short run of atrial tachycardia"))
    return requests


def _plan_ventricular_strips(summary: dict[str, Any], beats: pd.DataFrame) -> list[dict[str, Any]]:
    requests = []
    representative = _first_beat_time(beats, {"V", "Ve"}, avoid_record_start=True)
    if representative is not None:
        requests.append(_beat_strip_request("strip_ve_representative_001", "ventricular_premature_beats", "ve_representative", representative, 3, "Representative PVC strip"))
    ventricular = summary.get("ventricular", {}) if isinstance(summary.get("ventricular"), dict) else {}
    longest = ventricular.get("longest_run", {}) if isinstance(ventricular.get("longest_run"), dict) else {}
    fastest = ventricular.get("fastest_run", {}) if isinstance(ventricular.get("fastest_run"), dict) else {}
    if ventricular.get("run_count", 0) and longest.get("start_time") and longest.get("end_time"):
        requests.append(_event_request("strip_ve_longest_run_001", "ventricular_premature_beats", "ve_longest_run", longest, 3, "Verify the longest short run of ventricular tachycardia"))
    if ventricular.get("run_count", 0) and fastest.get("start_time") and fastest.get("end_time"):
        requests.append(_event_request("strip_ve_fastest_run_001", "ventricular_premature_beats", "ve_fastest_run", fastest, 3, "Verify the fastest short run of ventricular tachycardia"))
    return requests


def _plan_long_rr_strips(summary: dict[str, Any], beats: pd.DataFrame, events: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    timestamp = None
    pauses = events.get("pauses")
    if pauses is not None and not pauses.empty:
        timestamp = pauses.iloc[0].get("start_time")
    if timestamp is None and "rr_prev_ms" in beats.columns and not beats.empty:
        rr = pd.to_numeric(beats["rr_prev_ms"], errors="coerce")
        if not rr.dropna().empty:
            idx = rr.idxmax()
            timestamp = beats.at[idx, "timestamp"] if "timestamp" in beats.columns else beats.at[idx, "r_timestamp"]
    if timestamp is None:
        return []
    return [
        _time_window_request(
            "strip_long_rr_001",
            "long_rr_or_pause",
            "long_rr_or_pause",
            pd.Timestamp(timestamp),
            5,
            "Inspect the strip before and after the long RR interval or pause. Exclude missed QRS complexes and lead disconnection.",
            ["summary.heart_rate_abnormality.pauses", "final_beats.rr_prev_ms"],
        )
    ]


def _call_verification_llm(context: dict[str, Any], model: str, base_url: str, api_key_env: str) -> dict[str, Any]:
    model = resolve_model(model)
    base_url = resolve_base_url(base_url)
    api_key = resolve_api_key(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url,
                    timeout=float(os.environ.get("HOLTER_REPORT_LLM_TIMEOUT_SECONDS", "600")))
    response = client.chat.completions.create(
        model=model,
        **report_options(model, base_url),
        messages=_verification_messages(context),
    )
    return _parse_llm_json(response.choices[0].message.content)


def _validated_shifts(shifts, strips):
    """Validate the entire action before replacing any images."""
    if not isinstance(shifts, list) or not shifts:
        raise ValueError("shifts must be a non-empty list.")
    indices = {strip["strip_id"]: i for i, strip in enumerate(strips)}
    validated = []
    for shift in shifts:
        if not isinstance(shift, dict):
            raise ValueError("Each shift must be an object.")
        sid = shift.get("strip_id")
        if not isinstance(sid, str) or sid not in indices:
            raise ValueError(f"Unknown or repeated strip_id in shifts: {sid}")
        delta = shift.get("delta_seconds")
        if type(delta) not in (int, float) or not 0 < abs(delta) <= 90 or not math.isfinite(delta):
            raise ValueError("delta_seconds must be a finite nonzero number in [-90, 90].")
        validated.append((indices.pop(sid), delta, str(shift.get("reason") or "")))
    return validated


def _shifted_request(request, header, delta):
    start = pd.Timestamp(request["start_time"])
    duration = pd.Timestamp(request["end_time"]) - start
    first = pd.Timestamp(header.start_time)
    end = first + pd.Timedelta(seconds=header.duration_seconds)
    duration = min(duration, end - first)
    shifted = min(max(start + pd.Timedelta(seconds=delta), first), end - duration)
    return {**request, "start_time": str(shifted), "end_time": str(shifted + duration)}


def _verify_one_with_retries(
    disease_id: str,
    section: dict[str, Any],
    strips: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key_env: str,
    llm: VerificationLLM,
    *,
    edf_header: EdfHeader | None = None,
    beats: pd.DataFrame | None = None,
    strips_dir: Path | None = None,
    verification_strips_dir: Path | None = None,
    request_by_id: dict[str, dict[str, Any]] | None = None,
    strip_manifest: list[dict[str, Any]] | None = None,
    manifest_index_by_id: dict[str, int] | None = None,
) -> dict[str, Any]:
    if strip_manifest is not None and manifest_index_by_id is None:
        manifest_index_by_id = {strip["strip_id"]: i for i, strip in enumerate(strip_manifest)}
    max_shifts = 2
    shifts_used = validation_errors = 0
    last_error: ValueError | None = None
    while validation_errors < 3:
        can_shift = edf_header is not None and shifts_used < max_shifts
        context = _verification_context(disease_id, section, strips, can_shift=can_shift)
        if last_error is not None:
            context["validation_feedback"] = {"attempt": validation_errors, "error": str(last_error)}
        try:
            result = llm(context, model, base_url, api_key_env)
            if not isinstance(result, dict) or result.get("action") != "shift_window":
                return _validate_verification_item(result, strips)
            if not can_shift:
                raise ValueError("Window shifts unavailable. Return the final verification JSON.")
            shifts = _validated_shifts(result.get("shifts"), strips)
            if request_by_id is None or beats is None or strips_dir is None or verification_strips_dir is None:
                raise ValueError("Missing EDF rendering inputs. Return the final verification JSON.")
        except ValueError as exc:
            last_error = exc
            validation_errors += 1
            continue
        for index, delta, reason in shifts:
            previous = strips[index]
            sid = previous["strip_id"]
            req = _shifted_request(request_by_id[sid], edf_header, delta)
            new_entry = render_strip(req, edf_header, beats, strips_dir,
                                     verification_strips_dir=verification_strips_dir)
            new_entry["shift_history"] = [*previous.get("shift_history", []), {
                "delta_seconds": delta, "reason": reason, "new_start_time": new_entry["start_time"],
                "new_end_time": new_entry["end_time"]}]
            request_by_id[sid] = req
            strips[index] = new_entry
            if strip_manifest is not None:
                strip_manifest[manifest_index_by_id[sid]] = new_entry
        shifts_used += 1
        last_error = None
    return _failed_verification(str(last_error), strips)


BOUNDARY_INSTRUCTIONS = (
    "For boundary checks such as af_onset and af_offset, set passed=false unless the current window directly shows the rhythm transition. "
    "This applies even after all shifts are used. Visible AF alone cannot verify an unseen onset or offset. "
)


SHIFT_INSTRUCTIONS = (
    "Before verification, request a shift if the target boundary (e.g., AF onset or offset) may lie outside the current 7.5-second window "
    "or if local artifact, lead disconnection or a suspected missed beat warrants adjacent waveform review. Return only "
    '{"action":"shift_window","shifts":[{"strip_id":"<strip_id>","delta_seconds":-20,"reason":"..."}]}. '
    "Use each strip_id for this condition at most once per round. delta_seconds must be finite, nonzero and within [-90,90]. "
    "Positive shifts move later and negative shifts earlier. Allow at most two rounds of shifts per condition. "
    "Review the new blinded images before deciding. The original event may now be off center. "
)


def _verification_context(disease_id: str, section: dict[str, Any], strips: list[dict[str, Any]],
                          *, can_shift: bool = False) -> dict[str, Any]:
    contract = {
        "required_keys": ["status", "approved_for_final_report", "checked_items", "display_strips"],
        "required_check_ids": [strip["check_id"] for strip in strips if strip.get("check_id")],
        "strip_id_format": "strip:<strip_id> is forbidden; use raw strip_id only",
    }
    if can_shift:
        contract["alternative_before_verdict"] = {"action": "shift_window", "shifts": [
            {"strip_id": "<strip_id>", "delta_seconds": -20, "reason": "..."}]}
    return {
        "schema_version": "holter_reader_strip_verification_context_v1",
        "disease_id": disease_id,
        "section": section,
        "can_shift": can_shift,
        "strip_manifest": [
            {
                key: strip[key]
                for key in [
                    "strip_id",
                    "check_id",
                    "image_path",
                    "verification_image_path",
                    "start_time",
                    "end_time",
                    "reason",
                    "source_refs",
                    "shift_history",
                ]
                if key in strip
            }
            for strip in strips
        ],
        "clinical_review_points": _checklist_for_disease(disease_id),
        "output_contract": contract,
        "instructions": [
            *([SHIFT_INSTRUCTIONS] if can_shift else []),
            BOUNDARY_INSTRUCTIONS,
            "Use only the blinded raw ECG strips supplied this turn. Exclude RR plots, templates and other figures.",
            "The strips hide automated beat labels and RR/HR values. Never rely on N/Af/S/V or other automated labels for approval.",
            "Assess P waves, P' morphology or f/F waves, QRS width and morphology, RR changes, onset and offset, noise and artifact directly.",
            "Cite at least one specific waveform feature in every comment. Repeating a label or report conclusion is insufficient.",
            "Use status passed, passed_with_review or failed.",
            "Use only strip_id values from the current strip_manifest in display_strips.",
            "Each checked_items entry requires check_id, passed, strip_ids and comment.",
            "Verify each item independently against its own strip_id. Copy the original English check_id exactly from strip_manifest "
            "(e.g., sve_representative). Never substitute a checklist description.",
            "Retain other results when an item fails. Include only passing strips in display_strips.",
            "Set approved_for_final_report=false if a key strip cannot support the complete conclusion. "
            "Never approve failed status. Approval requires nonempty checked_items.",
        ],
    }


def _verification_messages(context: dict[str, Any]) -> list[dict[str, Any]]:
    text_context = dict(context)
    text_context.pop("strip_manifest_images", None)
    content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(text_context, ensure_ascii=False, indent=2)}]
    for strip in context.get("strip_manifest", []):
        content.append(
            {
                "type": "text",
                "text": (
                    f"Blinded raw ECG strip {strip['strip_id']}. Purpose: {strip['reason']}. "
                    "Automated labels are hidden. Judge only the waveform in this window."
                ),
            }
        )
        content.append({"type": "image_url", "image_url": {"url": _image_data_url(Path(strip["verification_image_path"]))}})
    return [{"role": "system", "content": _verification_system_prompt(context.get("can_shift", False))},
            {"role": "user", "content": content}]


def _verification_system_prompt(can_shift: bool = False) -> str:
    return (SHIFT_INSTRUCTIONS if can_shift else "") + BOUNDARY_INSTRUCTIONS + (
        "Verify raw ECG strips for the final Holter report. Respond in English with valid JSON only, starting with { and ending with }. "
        "Use only blinded raw ECG strips supplied this turn. Exclude previous RR plots, templates, other figures and automated beat labels. "
        "N/Af/S/V labels and RR/HR values are hidden. Inspect the waveform directly. "
        "Support a pass with specific ECG evidence such as P-wave presence, P' morphology, f/F waves, QRS width and morphology, "
        "irregularly irregular RR intervals, visible onset or offset, noise or artifact. "
        "If the waveform cannot confirm the finding, use failed or passed_with_review. Never pass based on the report alone. "
        "Final verification JSON must contain exactly status, approved_for_final_report, checked_items and display_strips. "
        "Use only passed, passed_with_review or failed for status. Use only current strip_id values for display_strips and checked_items.strip_ids."
    )


def _validate_verification_item(item: dict[str, Any], strips: list[dict[str, Any]]) -> dict[str, Any]:
    expected = {"status", "approved_for_final_report", "checked_items", "display_strips"}
    if not isinstance(item, dict):
        raise ValueError("verification item must be an object.")
    keys = set(item)
    if keys != expected:
        raise ValueError(f"verification item must contain exactly {sorted(expected)}, got {sorted(keys)}")
    if not isinstance(item["status"], str) or item["status"] not in STATUS_VALUES:
        raise ValueError(f"unsupported verification status: {item['status']}")
    if not isinstance(item["approved_for_final_report"], bool):
        raise ValueError("approved_for_final_report must be boolean.")
    if not isinstance(item["checked_items"], list):
        raise ValueError("checked_items must be a list.")
    if item["approved_for_final_report"] and item["status"] == "failed":
        raise ValueError("A failed verification cannot be approved_for_final_report.")
    if item["approved_for_final_report"] and not item["checked_items"]:
        raise ValueError("Approval requires non-empty checked_items.")
    if not isinstance(item["display_strips"], list):
        raise ValueError("display_strips must be a list.")
    allowed = {strip["strip_id"] for strip in strips}
    for strip_id in item["display_strips"]:
        if not isinstance(strip_id, str) or strip_id not in allowed:
            raise ValueError(f"display strip not generated in this verification: {strip_id}")
    for checked in item["checked_items"]:
        if not isinstance(checked, dict):
            raise ValueError("checked_items entries must be objects.")
        for key in ["check_id", "passed", "strip_ids", "comment"]:
            if key not in checked:
                raise ValueError(f"checked item missing field: {key}")
        if not isinstance(checked["passed"], bool):
            raise ValueError("checked item passed must be boolean.")
        if not isinstance(checked["strip_ids"], list):
            raise ValueError("checked item strip_ids must be a list.")
        for strip_id in checked["strip_ids"]:
            if not isinstance(strip_id, str) or strip_id not in allowed:
                raise ValueError(f"checked item references unknown strip: {strip_id}")
        _reject_label_dependent_comment(str(checked.get("comment", "")))

    if item["status"] == "failed" and any(
        checked["check_id"] == "verification_failed" for checked in item["checked_items"]
    ):
        return item

    missing = []
    for strip in strips:
        check_id = strip.get("check_id")
        if check_id not in CHECK_STRIPS.get(strip.get("disease_id"), {}):
            continue
        strip_id = strip["strip_id"]
        if not any(checked["check_id"] == check_id and strip_id in checked["strip_ids"]
                   for checked in item["checked_items"]):
            missing.append(f"{check_id} ({strip_id})")
    if missing:
        raise ValueError(
            f"checked_items lacks these check_id and strip_id pairs: {', '.join(missing)}. "
            "Copy each original check_id from strip_manifest exactly. Never substitute a checklist description."
        )
    return item


def _reject_label_dependent_comment(comment: str) -> None:
    automatic = re.search(
        r"\b(?:(?:auto(?:matic(?:ally)?|mated)?|classification|beat|algorithm(?:ic)?)"
        r"[- ]+(?:beat[- ]+)?(?:labels?|annotations?|classifications?)|"
        r"(?:label(?:l)?ed|marked|annotated|classified)\s+(?:as|N|Af|AFL|S|V|PAC|PVC)\b|"
        r"(?:labels?|annotations?)\s+(?:show|indicate|confirm|suggest)s?)\b", comment, re.I)
    if automatic:
        raise ValueError(f"Verification must rely on ECG morphology, not automatic beat labels: {automatic[0]}")
    forbidden_phrases = [
        "标记为",
        "标签显示",
        "自动标签",
        "分类标签",
        "标注为",
    ]
    for phrase in forbidden_phrases:
        if phrase in comment:
            raise ValueError(f"verification comment appears to rely on automatic beat labels: {phrase}")


def _failed_verification(reason: str, strips: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "status": "failed",
        "approved_for_final_report": False,
        "checked_items": [
            {
                "check_id": "verification_failed",
                "passed": False,
                "strip_ids": [strip["strip_id"] for strip in strips or []],
                "comment": reason,
            }
        ],
        "display_strips": [],
    }


def _verified_af_strips(verification: dict[str, Any]) -> list[str]:
    return list(passed_strips("atrial_fibrillation", verification).values())


def _checklist_for_disease(disease_id: str) -> list[str]:
    return {
        "dominant_rhythm": ["Verify the representative sinus strip", "Verify the main abnormal rhythm strip when indicated"],
        "atrial_fibrillation": ["Verify onset and offset", "Verify irregularly irregular RR intervals",
                                "Check for absent P waves or F/flutter waves", "Exclude frequent PACs mimicking AF"],
        "atrial_premature_beats": ["Verify PAC morphology", "Count consecutive S beats in short atrial tachycardia runs",
                                   "Check that most QRS complexes are narrow"],
        "ventricular_premature_beats": ["Verify wide, abnormal QRS morphology", "Confirm prematurity",
                                        "Exclude aberrantly conducted PACs and artifact"],
        "long_rr_or_pause": ["Confirm a true long RR interval or pause", "Exclude missed QRS complexes",
                             "Exclude lead disconnection and low voltage"],
    }.get(disease_id, ["Verify that the raw ECG strip supports this conclusion"])


def _edf_strip_samples(header: EdfHeader, selected: list[EdfSignal],
                       start_offset: float, end_offset: float) -> dict[str, np.ndarray]:
    """Preserve the original nearest-sample EDF strip boundaries."""
    start_record = int(math.floor(start_offset / header.record_duration_seconds))
    end_record = int(math.ceil(end_offset / header.record_duration_seconds))
    record_offsets = _record_signal_offsets(header)
    raw_by_label = {signal.label: [] for signal in selected}
    with header.path.open("rb") as handle:
        for record in range(start_record, end_record):
            handle.seek(header.header_bytes + record * header.record_bytes)
            data = handle.read(header.record_bytes)
            if len(data) != header.record_bytes:
                break
            for signal in selected:
                offset = record_offsets[signal.index]
                count = signal.samples_per_record
                samples = np.frombuffer(data[offset : offset + count * 2], dtype="<i2").astype(float)
                raw_by_label[signal.label].append(samples)

    signals = {}
    for signal in selected:
        raw = np.concatenate(raw_by_label[signal.label]) if raw_by_label[signal.label] else np.array([])
        sampling_rate = signal.samples_per_record / header.record_duration_seconds
        record_start_offset = start_record * header.record_duration_seconds
        sample_start = int(round((start_offset - record_start_offset) * sampling_rate))
        sample_end = int(round((end_offset - record_start_offset) * sampling_rate))
        raw = raw[sample_start:sample_end]
        physical = raw * signal.gain + signal.offset
        signals[signal.label] = physical
    return signals


def _record_signal_offsets(header: EdfHeader) -> dict[int, int]:
    offsets = {}
    current = 0
    for signal in header.signals:
        offsets[signal.index] = current
        current += signal.samples_per_record * 2
    return offsets


def _filter_ecg_window(window: dict[str, Any]) -> dict[str, Any]:
    sampling_rate = float(window["sampling_rate_hz"])
    filtered = {}
    for label, values in window["signals"].items():
        filtered[label] = _bandpass_filter(np.asarray(values, dtype=float), sampling_rate)
    result = dict(window)
    result["signals"] = filtered
    result["filter"] = {
        "type": "butterworth_bandpass",
        "low_hz": FILTER_LOW_HZ,
        "high_hz": FILTER_HIGH_HZ,
    }
    return result


def _bandpass_filter(values: np.ndarray, sampling_rate: float) -> np.ndarray:
    if values.size < 30:
        return values
    high = min(FILTER_HIGH_HZ, sampling_rate / 2.0 - 1.0)
    if high <= FILTER_LOW_HZ:
        return values
    sos = butter(4, [FILTER_LOW_HZ, high], btype="bandpass", fs=sampling_rate, output="sos")
    try:
        return sosfiltfilt(sos, values)
    except ValueError:
        return values


def _configure_ecg_plot_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Arial Unicode MS",
        "Arial Unicode",
        "PingFang SC",
        "PingFang HK",
        "Heiti TC",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _setup_ecg_grid(axis: Any, duration: float, y_min: float, y_max: float) -> None:
    axis.set_xlim(0, duration)
    axis.set_ylim(y_min, y_max)
    axis.set_xticks(np.arange(0, duration + 0.2, 0.2))
    axis.set_xticks(np.arange(0, duration + 0.04, 0.04), minor=True)
    axis.set_yticks(np.arange(math.floor(y_min), math.ceil(y_max) + 0.5, 0.5))
    axis.set_yticks(np.arange(math.floor(y_min), math.ceil(y_max) + 0.1, 0.1), minor=True)
    axis.grid(which="major", color="black", linestyle="-", linewidth=0.55, alpha=0.75)
    axis.grid(which="minor", color="black", linestyle=(0, (2, 5)), linewidth=0.45, alpha=0.72)
    axis.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")


def _setup_overview_axis(axis: Any, duration: float) -> None:
    axis.set_xlim(0, duration)
    axis.set_ylim(-0.9, 0.9)
    axis.set_facecolor("white")
    axis.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("black")


def _draw_calibration_pulse(axis: Any, x_left: float, y_base: float, duration: float) -> None:
    width = max(duration * 0.018, 0.18)
    x0 = x_left
    x1 = x_left + width
    x2 = x_left + width * 2
    xs = [x0, x1, x1, x2, x2]
    ys = [y_base, y_base, y_base + 1.0, y_base + 1.0, y_base]
    axis.plot(xs, ys, color="black", linewidth=0.8, clip_on=False)


def _annotate_beats(axis: Any, markers: list[dict[str, Any]]) -> None:
    if not markers:
        return
    for marker in markers[:28]:
        x = marker["offset_seconds"]
        symbol = marker["symbol"]
        hr = marker.get("hr_bpm")
        rr = marker.get("rr_prev_ms")
        lines = [symbol]
        if hr is not None:
            lines.append(f"{int(round(hr))}")
        if rr is not None:
            lines.append(f"{int(round(rr))}")
        axis.text(
            x,
            1.01,
            "\n".join(lines),
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=11,
            clip_on=False,
        )


def _overview_signal(signals: dict[str, np.ndarray]) -> tuple[str, np.ndarray]:
    for label, values in signals.items():
        if _clean_channel_label(label) == "CH2":
            return label, values
    return next(iter(signals.items()))


def _clean_channel_label(label: str) -> str:
    text = str(label).strip()
    if text.upper().startswith("ECG_"):
        text = text[4:]
    return text


def _center_for_strip(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    centered = values - float(np.median(finite))
    return np.clip(centered, -1800, 1800)


def _format_strip_time(value: pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def _strip_title(request: dict[str, Any], markers: list[dict[str, Any]]) -> str:
    title = _display_title_for_request(request)
    heart_rate = _window_heart_rate(markers)
    if heart_rate is None:
        return title
    return f"{title}\n心率:{heart_rate} 次/分"


def _display_title_for_request(request: dict[str, Any]) -> str:
    return strip_title_zh(request)


def _window_heart_rate(markers: list[dict[str, Any]]) -> int | None:
    values = [item["hr_bpm"] for item in markers if item.get("hr_bpm") and np.isfinite(item["hr_bpm"])]
    if not values:
        return None
    return int(round(float(np.median(values))))


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _plot_strip(window: dict[str, Any], request: dict[str, Any], beats: pd.DataFrame, image_path: Path, *, show_annotations: bool) -> None:
    _configure_ecg_plot_fonts()
    signals = dict(list(window["signals"].items())[:3])
    time_seconds = window["time_seconds"]
    start_time = pd.Timestamp(window["start_time"])
    end_time = pd.Timestamp(window["end_time"])
    markers = _beat_markers(beats, start_time, end_time)
    duration = max(float(time_seconds[-1]) if len(time_seconds) else 1.0, 1.0)
    channel_count = len(signals)
    channel_gap_mv = 3.0
    top_offset_mv = channel_gap_mv * (channel_count - 1)
    y_min = -1.7
    y_max = top_offset_mv + 1.7

    fig = plt.figure(figsize=(16.4, 7.7), facecolor="white")
    main_ax = fig.add_axes([0.058, 0.165, 0.925, 0.66])
    overview_ax = fig.add_axes([0.058, 0.065, 0.925, 0.072], sharex=main_ax)

    _setup_ecg_grid(main_ax, duration, y_min, y_max)
    for index, (label, values_uv) in enumerate(signals.items()):
        offset_mv = top_offset_mv - index * channel_gap_mv
        values_mv = _center_for_strip(values_uv) / 1000.0 + offset_mv
        main_ax.plot(time_seconds, values_mv, color="black", linewidth=0.72)
        _draw_calibration_pulse(main_ax, -0.055 * duration, offset_mv, duration)
        main_ax.text(-0.012 * duration, offset_mv, _clean_channel_label(label), ha="right", va="center", fontsize=16)

    if show_annotations:
        for marker in markers[:120]:
            main_ax.axvline(marker["offset_seconds"], color="black", alpha=0.18, linewidth=0.55)
        _annotate_beats(main_ax, markers)

    _setup_overview_axis(overview_ax, duration)
    overview_label, overview_values = _overview_signal(signals)
    overview_ax.plot(time_seconds, _center_for_strip(overview_values) / 1000.0, color="black", linewidth=0.45)
    overview_ax.text(-0.012 * duration, 0, _clean_channel_label(overview_label), ha="right", va="center", fontsize=15)
    overview_ax.axvspan(0, duration, facecolor="#eeeeee", edgecolor="black", linewidth=0.8)

    fig.text(0.055, 0.93, _format_strip_time(start_time), ha="left", va="center", fontsize=18)
    title = _strip_title(request, markers) if show_annotations else "Blinded ECG review\nTarget event near the center of the initial window"
    heading = fig.text(0.5, 0.945, title, ha="center", va="center", fontsize=19, weight="bold")
    fig.text(0.972, 0.93, "25mm/s", ha="right", va="center", fontsize=16)
    fig.text(
        0.982,
        0.018,
        f"filter {FILTER_LOW_HZ:g}-{FILTER_HIGH_HZ:g}Hz",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(image_path, dpi=150)
    if show_annotations:
        title = strip_title_en(request)
        rate = _window_heart_rate(markers)
        heading.set_text(f"{title}\nHeart rate {rate} bpm" if rate is not None else title)
        fig.savefig(image_path.with_stem(image_path.stem + "_en"), dpi=150)
    plt.close(fig)


def _beat_markers(beats: pd.DataFrame, start_time: pd.Timestamp, end_time: pd.Timestamp) -> list[dict[str, Any]]:
    if "timestamp" not in beats.columns:
        return []
    times = pd.to_datetime(beats["timestamp"], errors="coerce")
    selected = beats.loc[(times >= start_time) & (times <= end_time)].copy()
    selected["_timestamp"] = times.loc[selected.index]
    markers = []
    for _, row in selected.iterrows():
        rr_prev_ms = _safe_float(row.get("rr_prev_ms"))
        markers.append(
            {
                "offset_seconds": (row["_timestamp"] - start_time).total_seconds(),
                "symbol": str(row.get("final_symbol", "")),
                "rr_prev_ms": rr_prev_ms,
                "hr_bpm": (60000.0 / rr_prev_ms) if rr_prev_ms and rr_prev_ms > 0 else None,
            }
        )
    return markers


def _load_sections(payload: dict[str, Any]) -> dict[str, Any]:
    sections = payload.get("sections")
    if not isinstance(sections, dict):
        raise ValueError("sections JSON must contain object field: sections")
    return sections


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON must contain an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _read_beats(path: str | Path) -> pd.DataFrame:
    beats = pd.read_csv(path)
    if "final_symbol" not in beats.columns:
        raise ValueError("final_beats.csv must contain final_symbol column.")
    if "timestamp" not in beats.columns and "r_timestamp" in beats.columns:
        beats["timestamp"] = beats["r_timestamp"]
    return beats


def _read_events_dir(path: str | Path) -> dict[str, pd.DataFrame]:
    path = Path(path)
    events = {}
    for name in ["af_afl", "atrial_runs", "ventricular_runs", "pauses"]:
        file_path = path / f"{name}.csv"
        if not file_path.exists():
            events[name] = pd.DataFrame()
            continue
        try:
            events[name] = pd.read_csv(file_path)
        except EmptyDataError:
            events[name] = pd.DataFrame()
    return events


def _ordered_section_ids(sections: dict[str, Any]) -> list[str]:
    ordered = [disease_id for disease_id in REPORT_ORDER if disease_id in sections]
    ordered.extend(disease_id for disease_id in sections if disease_id not in ordered)
    return ordered


def _dedupe_strip_requests(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for request in requests:
        strip_id = request["strip_id"]
        if strip_id in seen:
            continue
        seen.add(strip_id)
        result.append(request)
    return result


def _first_beat_time(beats: pd.DataFrame, symbols: set[str], *, avoid_record_start: bool = False) -> pd.Timestamp | None:
    if "final_symbol" not in beats.columns or "timestamp" not in beats.columns:
        return None
    selected = beats[beats["final_symbol"].astype(str).isin(symbols)]
    if avoid_record_start and not selected.empty:
        times = pd.to_datetime(beats["timestamp"], errors="coerce")
        first_time = times.dropna().min()
        if pd.notna(first_time):
            selected_times = pd.to_datetime(selected["timestamp"], errors="coerce")
            selected = selected.loc[selected_times >= first_time + pd.Timedelta(seconds=STRIP_DISPLAY_SECONDS)]
    if selected.empty:
        return None
    return pd.Timestamp(selected.iloc[0]["timestamp"])


def _representative_atrial_premature_time(beats: pd.DataFrame) -> pd.Timestamp | None:
    if "final_symbol" not in beats.columns or "timestamp" not in beats.columns:
        return None
    frame = beats.copy()
    frame["_timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["_symbol"] = frame["final_symbol"].astype(str)
    frame = frame.dropna(subset=["_timestamp"]).sort_values("_timestamp")
    if frame.empty:
        return None
    earliest = frame["_timestamp"].min()
    half = STRIP_DISPLAY_SECONDS / 2.0
    candidates = frame.loc[
        frame["_symbol"].isin({"S", "Se"})
        & (frame["_timestamp"] >= earliest + pd.Timedelta(seconds=STRIP_DISPLAY_SECONDS))
    ]
    best_single = None
    for _, row in candidates.iterrows():
        center = pd.Timestamp(row["_timestamp"])
        window = frame.loc[(frame["_timestamp"] >= center - pd.Timedelta(seconds=half)) & (frame["_timestamp"] <= center + pd.Timedelta(seconds=half))]
        if window["_symbol"].isin({"V", "Ve"}).any():
            continue
        max_run = _max_consecutive_symbols(window["_symbol"].tolist(), {"S", "Se"})
        if max_run >= 3:
            continue
        if max_run == 2:
            return center
        if best_single is None:
            best_single = center
    if best_single is not None:
        return best_single
    return _first_beat_time(beats, {"S", "Se"}, avoid_record_start=True)


def _max_consecutive_symbols(symbols: list[str], target_symbols: set[str]) -> int:
    best = 0
    current = 0
    for symbol in symbols:
        if symbol in target_symbols:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


def _representative_normal_beat_time(beats: pd.DataFrame) -> pd.Timestamp | None:
    if "final_symbol" not in beats.columns or "timestamp" not in beats.columns:
        return None
    frame = beats.copy()
    frame["_timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["_timestamp"])
    if frame.empty:
        return None
    earliest = frame["_timestamp"].min()
    half = STRIP_DISPLAY_SECONDS / 2.0
    normal_candidates = frame.loc[
        (frame["final_symbol"].astype(str) == "N")
        & (frame["_timestamp"] >= earliest + pd.Timedelta(seconds=STRIP_DISPLAY_SECONDS))
    ]
    for _, row in normal_candidates.iterrows():
        center = row["_timestamp"]
        start = center - pd.Timedelta(seconds=half)
        end = center + pd.Timedelta(seconds=half)
        window = frame.loc[(frame["_timestamp"] >= start) & (frame["_timestamp"] <= end)]
        symbols = set(window["final_symbol"].astype(str))
        if symbols == {"N"} and len(window) >= 4:
            return pd.Timestamp(center)
    return _first_beat_time(beats, {"N"}, avoid_record_start=True)


def _time_window_request(
    strip_id: str,
    disease_id: str,
    check_id: str,
    center_time: pd.Timestamp,
    half_window_seconds: float,
    reason: str,
    source_refs: list[str],
) -> dict[str, Any]:
    center_time = pd.Timestamp(center_time)
    half_window_seconds = STRIP_DISPLAY_SECONDS / 2.0
    return {
        "strip_id": strip_id,
        "disease_id": disease_id,
        "check_id": check_id,
        "start_time": str(center_time - pd.Timedelta(seconds=half_window_seconds)),
        "end_time": str(center_time + pd.Timedelta(seconds=half_window_seconds)),
        "reason": reason,
        "source_refs": source_refs,
    }


def _boundary_request(strip_id: str, disease_id: str, check_id: str, boundary_time: pd.Timestamp, half_window_seconds: float, reason: str) -> dict[str, Any]:
    return _time_window_request(strip_id, disease_id, check_id, boundary_time, half_window_seconds, reason, [f"events.{check_id}"])


def _af_boundary_request(strip_id: str, check_id: str, label_time: pd.Timestamp, refinement: dict[str, Any], reason: str) -> dict[str, Any]:
    refined_time = pd.Timestamp(refinement["time"])
    request = _time_window_request(
        strip_id,
        "atrial_fibrillation",
        check_id,
        refined_time,
        STRIP_DISPLAY_SECONDS / 2.0,
        reason,
        ["summary.af_afl.longest_event", "final_beats.rr_prev_ms"],
    )
    request.update(
        {
            "label_boundary_time": str(pd.Timestamp(label_time)),
            "refined_boundary_time": str(refined_time),
            "boundary_shift_seconds": round((refined_time - pd.Timestamp(label_time)).total_seconds(), 3),
            "boundary_refinement_method": refinement["method"],
            "boundary_refinement_score": refinement["score"],
            "boundary_refinement_confidence": refinement["confidence"],
            "boundary_refinement_reason": refinement["reason"],
        }
    )
    return request


def _beat_strip_request(strip_id: str, disease_id: str, check_id: str, beat_time: pd.Timestamp, half_window_seconds: float, reason: str) -> dict[str, Any]:
    return _time_window_request(strip_id, disease_id, check_id, beat_time, half_window_seconds, reason, ["final_beats.final_symbol"])


def _event_request(strip_id: str, disease_id: str, check_id: str, event: dict[str, Any], padding_seconds: float, reason: str) -> dict[str, Any]:
    center = _midpoint_time(event["start_time"], event["end_time"])
    return _time_window_request(strip_id, disease_id, check_id, center, STRIP_DISPLAY_SECONDS / 2.0, reason, [f"summary.{disease_id}.{check_id}"])


def _midpoint_time(start_time: Any, end_time: Any) -> pd.Timestamp:
    start = pd.Timestamp(start_time)
    end = pd.Timestamp(end_time)
    return start + (end - start) / 2


def _refine_af_boundary_by_rr(beats: pd.DataFrame, label_time: pd.Timestamp, mode: str) -> dict[str, Any]:
    label_time = pd.Timestamp(label_time)
    method = f"rr_irregularity_change_pm_{int(AF_BOUNDARY_SEARCH_SECONDS)}s"
    fallback = {
        "time": str(label_time),
        "method": method,
        "score": None,
        "confidence": "low",
        "reason": "Insufficient RR data. Use the original beat-label boundary time.",
    }
    if mode not in {"onset", "offset"}:
        raise ValueError(f"unsupported AF boundary mode: {mode}")
    if "timestamp" not in beats.columns or "rr_prev_ms" not in beats.columns:
        return fallback

    frame = beats.copy()
    frame["_timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["_rr"] = pd.to_numeric(frame["rr_prev_ms"], errors="coerce")
    frame = frame.dropna(subset=["_timestamp", "_rr"])
    frame = frame.loc[frame["_rr"] > 0].sort_values("_timestamp")
    if frame.empty:
        return fallback

    start = label_time - pd.Timedelta(seconds=AF_BOUNDARY_SEARCH_SECONDS)
    end = label_time + pd.Timedelta(seconds=AF_BOUNDARY_SEARCH_SECONDS)
    window = frame.loc[(frame["_timestamp"] >= start) & (frame["_timestamp"] <= end)]
    if len(window) < 10:
        return fallback

    if mode == "onset":
        sustained = _refine_af_onset_by_sustained_irregular_rr(window)
        if sustained is not None:
            sustained["method"] = method
            return sustained
    if mode == "offset":
        sustained = _refine_af_offset_by_sustained_regular_rr(window)
        if sustained is not None:
            sustained["method"] = method
            return sustained

    best_time = None
    best_score = -math.inf
    best_pre = None
    best_post = None
    for candidate_time in window["_timestamp"]:
        pre = window.loc[window["_timestamp"] < candidate_time, "_rr"].tail(8)
        post = window.loc[window["_timestamp"] >= candidate_time, "_rr"].head(8)
        if len(pre) < 4 or len(post) < 4:
            continue
        pre_score = _rr_irregularity_score(pre.to_numpy(dtype=float))
        post_score = _rr_irregularity_score(post.to_numpy(dtype=float))
        change_score = post_score - pre_score if mode == "onset" else pre_score - post_score
        if change_score > best_score:
            best_score = change_score
            best_time = pd.Timestamp(candidate_time)
            best_pre = pre_score
            best_post = post_score

    if best_time is None or not np.isfinite(best_score) or best_score <= 0:
        return fallback

    if best_score >= 0.20:
        confidence = "high"
    elif best_score >= 0.10:
        confidence = "medium"
    else:
        confidence = "low"
    direction = "increase" if mode == "onset" else "decrease"
    return {
        "time": str(best_time),
        "method": method,
        "score": round(float(best_score), 4),
        "confidence": confidence,
        "reason": (
            f"Within {int(AF_BOUNDARY_SEARCH_SECONDS)} seconds on either side of the label boundary, "
            f"this point shows the largest {direction} in RR irregularity "
            f"(pre={best_pre:.4f}, post={best_post:.4f})."
        ),
    }


def _refine_af_onset_by_sustained_irregular_rr(window: pd.DataFrame) -> dict[str, Any] | None:
    pre_beats = 8
    min_run_beats = 8
    display_lag_seconds = 0.0
    for index in range(pre_beats, len(window) - min_run_beats + 1):
        pre = window.iloc[index - pre_beats : index]
        post = window.iloc[index : index + min_run_beats]
        pre_rr = pre["_rr"].to_numpy(dtype=float)
        post_rr = post["_rr"].to_numpy(dtype=float)
        pre_score = _rr_irregularity_score(pre_rr)
        post_score = _rr_irregularity_score(post_rr)
        pre_median = float(np.median(pre_rr))
        post_median = float(np.median(post_rr))
        post_jump_ratio = _rr_large_jump_ratio(post_rr)
        if pre_score > 0.08 or pre_median < 550 or post_score < 0.18 or post_jump_ratio < 0.65:
            continue
        irregular_start = pd.Timestamp(post.iloc[0]["_timestamp"])
        target_time = irregular_start + pd.Timedelta(seconds=display_lag_seconds)
        refined_time = _nearest_beat_time(window, target_time)
        score = post_score - pre_score
        confidence = "high" if score >= 0.20 else "medium"
        return {
            "time": str(refined_time),
            "method": "",
            "score": round(float(score), 4),
            "confidence": confidence,
            "reason": (
                f"Sustained regular RR intervals give way to sustained irregularity at {irregular_start} within the search window. "
                f"Place onset near the start of irregularity "
                f"(pre={pre_score:.4f}, post={post_score:.4f}, post_jump_ratio={post_jump_ratio:.2f}, "
                f"pre_median_rr={pre_median:.0f}ms, post_median_rr={post_median:.0f}ms)."
            ),
        }
    return None


def _refine_af_offset_by_sustained_regular_rr(window: pd.DataFrame) -> dict[str, Any] | None:
    min_run_beats = 8
    pre_beats = 8
    display_lead_seconds = 3.0
    for index in range(pre_beats, len(window) - min_run_beats + 1):
        post = window.iloc[index : index + min_run_beats]
        pre = window.iloc[index - pre_beats : index]
        post_rr = post["_rr"].to_numpy(dtype=float)
        pre_rr = pre["_rr"].to_numpy(dtype=float)
        post_score = _rr_irregularity_score(post_rr)
        pre_score = _rr_irregularity_score(pre_rr)
        post_median = float(np.median(post_rr))
        if post_score > 0.08 or post_median < 550 or pre_score < 0.18:
            continue
        regular_start = pd.Timestamp(post.iloc[0]["_timestamp"])
        target_time = regular_start - pd.Timedelta(seconds=display_lead_seconds)
        refined_time = _nearest_beat_time(window, target_time)
        score = pre_score - post_score
        confidence = "high" if score >= 0.20 else "medium"
        return {
            "time": str(refined_time),
            "method": "",
            "score": round(float(score), 4),
            "confidence": confidence,
            "reason": (
                f"Sustained regular RR intervals begin at {regular_start} within the search window. "
                f"To show termination, place the display boundary about {display_lead_seconds:g} seconds before regularity returns "
                f"(pre={pre_score:.4f}, post={post_score:.4f}, post_median_rr={post_median:.0f}ms)."
            ),
        }
    return None


def _nearest_beat_time(frame: pd.DataFrame, target_time: pd.Timestamp) -> pd.Timestamp:
    deltas = (frame["_timestamp"] - pd.Timestamp(target_time)).abs()
    return pd.Timestamp(frame.loc[deltas.idxmin(), "_timestamp"])


def _rr_irregularity_score(rr_ms: np.ndarray) -> float:
    values = np.asarray(rr_ms, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 2:
        return 0.0
    mean = float(np.mean(values))
    if mean <= 0:
        return 0.0
    cv = float(np.std(values) / mean)
    successive = float(np.median(np.abs(np.diff(values))) / mean) if values.size > 2 else 0.0
    return cv + 0.5 * successive


def _rr_large_jump_ratio(rr_ms: np.ndarray) -> float:
    values = np.asarray(rr_ms, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 2:
        return 0.0
    median = float(np.median(values))
    if median <= 0:
        return 0.0
    jumps = np.abs(np.diff(values)) / median
    return float(np.mean(jumps >= 0.15))


def _longest_event_from_summary_or_table(summary_item: Any, table: pd.DataFrame | None) -> dict[str, Any] | None:
    if isinstance(summary_item, dict) and isinstance(summary_item.get("longest_event"), dict):
        event = summary_item["longest_event"]
        if event.get("start_time") and event.get("end_time"):
            return event
    if table is not None and not table.empty:
        frame = table.copy()
        if "duration_hms" in frame.columns:
            frame["_duration"] = frame["duration_hms"].map(_duration_seconds)
            row = frame.sort_values("_duration", ascending=False).iloc[0]
        else:
            row = frame.iloc[0]
        return {"start_time": row.get("start_time"), "end_time": row.get("end_time")}
    return None


def _duration_seconds(value: Any) -> float:
    try:
        parts = [float(part) for part in str(value).split(":")]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
    except (TypeError, ValueError):
        pass
    return 0.0


def _verification_failure_reason(item: dict[str, Any]) -> str:
    comments = []
    for checked in item.get("checked_items", []):
        if isinstance(checked, dict) and checked.get("comment"):
            comments.append(str(checked["comment"]))
    return ". ".join(comments) or "Verification failed."


def _parse_llm_json(content: str | None) -> dict[str, Any]:
    if not content:
        raise ValueError("LLM returned empty content for conclusion verification.")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM returned invalid JSON for conclusion verification.")
        payload = json.loads(text[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("LLM conclusion verification must be a JSON object.")
    return payload


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


if __name__ == "__main__":
    main()
