"""Keep independent waveform checks independent through generation and export."""
from __future__ import annotations

from copy import deepcopy
import re


AF_REPORT_STRIPS = {
    "af_onset": "strip_af_onset_001",
    "af_episode": "strip_af_episode_001",
    "af_offset": "strip_af_offset_001",
}
ECTOPY = {"atrial_premature_beats": ("atrial", "sve"),
          "ventricular_premature_beats": ("ventricular", "ve")}
CHECK_STRIPS = {
    "atrial_fibrillation": AF_REPORT_STRIPS,
    "dominant_rhythm": {
        "dominant_sinus": "strip_dominant_sinus_001",
        "hr_slowest": "strip_hr_slowest_001",
        "hr_fastest": "strip_hr_fastest_001",
        "dominant_abnormal_rhythm": "strip_dominant_abnormal_001",
    },
    **{disease: {f"{prefix}_{key}": f"strip_{prefix}_{key}_001"
                 for key in ("representative", "longest_run", "fastest_run")}
       for disease, (_, prefix) in ECTOPY.items()},
}


def validate_af_subtypes(text: str, labels: dict) -> None:
    """Use beat labels, never regional hypotheses, to support either subtype."""
    patterns = {
        "Af": r"\b(?:af|a[- ]?fib|atrial fibrillation)\b|房颤|心房颤动",
        "AFL": r"\b(?:afl|a[- ]?flutter|atrial flutter|fibrillation\s*(?:/|or|and)\s*flutter)\b|房扑|心房扑动",
    }
    for label, pattern in patterns.items():
        if not labels.get(label) and re.search(pattern, text, re.I):
            raise ValueError(f"AF/AFL subtype must match final labels. No {label} beat label was supplied.")


def validate_window_counts(text: str, stats: dict) -> None:
    """A count of valid rate windows cannot substitute for a beat count."""
    total = stats.get("recording", {}).get("total_beat_count")
    for kind in ("sinus", "global"):
        count = (stats.get("heart_rate", {}).get(kind) or {}).get("window_count")
        if count is None or count == total:
            continue
        number = rf"(?<![\d.]){re.escape(str(count))}(?!\d|\.\d)"
        noun = r"(?:sinus|total)\s+(?:beat(?:s| count)?|heartbeats?)|number of (?:sinus )?beats|窦性心搏|总心搏数?"
        if re.search(rf"(?:{noun})\s*(?:[:=]|约|共|为|was|of|total(?:ed|ing)?)?\s*{number}"
                     rf"|{number}\s*(?:(?:total |sinus )?(?:heart)?beats?\b(?!\s*(?:/|per))|[次个]?(?:窦性)?心搏)", text, re.I):
            raise ValueError(f"dominant_rhythm: {count} is {kind}.window_count (valid HR window count), "
                             "not a beat count. Omit it or describe it accurately.")


def passed_strips(disease: str, item: dict) -> dict[str, str]:
    """Match both the check and its strip, including cached verification files."""
    result = {}
    for key, strip in CHECK_STRIPS.get(disease, {}).items():
        matches = [row for row in item.get("checked_items", [])
                   if row.get("check_id") == key and strip in row.get("strip_ids", [])]
        if matches and all(row.get("passed") is True for row in matches):
            result[key] = strip
    return result


def include_section(disease: str, item: dict) -> bool:
    if disease == "atrial_fibrillation":
        return True  # Final beat labels supply the finding, not the boundary images.
    if disease in CHECK_STRIPS:
        return bool(passed_strips(disease, item))
    # Long RR checks all describe the same strip, not independent findings.
    checked = item.get("checked_items") or []
    return bool(item.get("approved_for_final_report")) and bool(checked) and all(
        row.get("passed") is True for row in checked
    )


def partial_review(disease: str, item: dict) -> bool:
    if disease not in CHECK_STRIPS:
        return False
    return (not item.get("approved_for_final_report") or
            any(row.get("passed") is not True for row in item.get("checked_items", [])))


def verified_summary(summary: dict, verification: dict) -> dict:
    """Project statistics onto supported subfindings without changing root data."""
    result = deepcopy(summary)
    checks = verification.get("verifications", {})
    if "dominant_rhythm" in checks:
        passed = passed_strips("dominant_rhythm", checks["dominant_rhythm"])
        rates = result.get("heart_rate", {})
        if "dominant_sinus" not in passed:
            rates.pop("sinus", None)
        for key in ("fastest", "slowest"):
            if f"hr_{key}" not in passed:
                for group in ("global", "sinus"):
                    rates.get(group, {}).pop(key, None)
    for disease, (kind, prefix) in ECTOPY.items():
        if disease not in checks or kind not in result:
            continue
        passed = passed_strips(disease, checks[disease])
        stats = result[kind]
        run_keys = ("longest_run", "fastest_run")
        if f"{prefix}_representative" not in passed:
            stats = result[kind] = {k: stats[k] for k in run_keys if k in stats}
        for key in run_keys:
            if f"{prefix}_{key}" not in passed and stats.get(key):
                stats.pop(key)
        # One verified example does not establish a count for all runs.
        if stats.get("run_count") and not all(f"{prefix}_{k}" in passed for k in run_keys):
            for key in ("run_count", "short_run_count", "sustained_run_count"):
                stats.pop(key, None)
    return result


def partial_section_text(disease: str, item: dict, summary: dict) -> str:
    """Legacy reports were drafted before verification. Rebuild only the affected paragraph."""
    passed = passed_strips(disease, item)
    parts = []
    if disease == "dominant_rhythm":
        rates = summary.get("heart_rate", {}).get("global", {})
        if "dominant_sinus" in passed:
            parts.append("Sinus rhythm on the representative strip")
        if "dominant_abnormal_rhythm" in passed:
            parts.append("An additional strip shows abnormal rhythm")
        if rates.get("average_hr_bpm") is not None:
            parts.append(f"Mean heart rate {rates['average_hr_bpm']} bpm")
        for key, label in (("slowest", "Minimum"), ("fastest", "Maximum")):
            value = (rates.get(key) or {}).get("hr_bpm")
            if f"hr_{key}" in passed and value is not None:
                parts.append(f"{label} heart rate {value} bpm")
    else:
        kind, prefix = ECTOPY[disease]
        origin = "atrial" if kind == "atrial" else "ventricular"
        stats = summary.get(kind, {})
        if f"{prefix}_representative" in passed:
            count = stats.get("total_beat_count")
            parts.append(f"Premature {origin} contractions" + (f" ({count})" if count is not None else ""))
        for key, label in (("longest_run", "Longest"), ("fastest_run", "Fastest")):
            if f"{prefix}_{key}" in passed:
                run = stats.get(key) or {}
                start = str(run.get("start_time") or "").replace("T", " ")
                parts.append(f"{label} {origin} run" + (f" at {start}" if start else ""))
    return ". ".join(parts) + "."
