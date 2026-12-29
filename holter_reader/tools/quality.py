"""Conservative quality checks for automatic ECG delineation.

These checks flag measurements for review; they never diagnose beat origin or
replace a measured boundary with a fabricated one.
"""

from __future__ import annotations

import math


def qrs_boundary_quality(bounds: dict | None, *, r_index: int,
                         sampling_rate_hz: float) -> dict:
    if not isinstance(bounds, dict):
        return {"status": "unavailable", "flags": ["missing_boundaries"]}
    try:
        onset = float(bounds["ECG_R_Onset"])
        offset = float(bounds["ECG_R_Offset"])
        rate = float(sampling_rate_hz)
    except (KeyError, TypeError, ValueError):
        return {"status": "unavailable", "flags": ["missing_boundaries"]}
    if not all(math.isfinite(value) for value in (onset, offset, rate)) or rate <= 0:
        return {"status": "unavailable", "flags": ["nonfinite_boundaries"]}
    onset_relative_ms = round((onset - r_index) * 1000 / rate, 1)
    offset_relative_ms = round((offset - r_index) * 1000 / rate, 1)
    duration_ms = round((offset - onset) * 1000 / rate, 1)
    flags = []
    # These are review triggers, not physiological limits. A genuinely broad
    # complex can trigger them and must be checked against waveform context.
    if onset_relative_ms < -120:
        flags.append("onset_far_before_supplied_r_peak")
    if onset_relative_ms >= 0 or offset_relative_ms <= 0:
        flags.append("supplied_r_peak_outside_qrs_bounds")
    if duration_ms < 30 or duration_ms > 180:
        flags.append("duration_outside_review_range")
    return {
        "status": "suspect" if flags else "usable",
        "flags": flags,
        "onset_relative_r_ms": onset_relative_ms,
        "offset_relative_r_ms": offset_relative_ms,
        "duration_ms": duration_ms,
    }


def compact_lead_evidence(measurement: dict) -> dict:
    """Carry measurement provenance and quality without claiming a diagnosis."""
    template = measurement.get("template_measurement") or {}
    checks = measurement.get("member_checks") or []
    quality = template.get("boundary_quality") or {}
    template_usable = quality.get("status") == "usable"
    suspect = [item.get("beat_order") for item in checks
               if (item.get("measurement") or {}).get("boundary_quality", {}).get("status") == "suspect"]
    usable_members = [(item.get("measurement") or {}) for item in checks
                      if (item.get("measurement") or {}).get("boundary_quality", {}).get("status") == "usable"]
    member_widths = [(item.get("QRS") or {}).get("QRSDuration") for item in usable_members]
    member_widths = [float(value) for value in member_widths
                     if isinstance(value, (int, float)) and math.isfinite(float(value))]
    return {
        "status": measurement.get("status", "unavailable"),
        "channel": measurement.get("channel"),
        "template_qrs_ms": ((template.get("QRS") or {}).get("QRSDuration")
                            if template_usable else None),
        "template_p": template.get("P") if template_usable else None,
        "template_pr": template.get("PR") if template_usable else None,
        "template_boundary_quality": quality,
        "checked_count": len(checks),
        "usable_checked_count": len(usable_members),
        "usable_member_qrs_range_ms": [min(member_widths), max(member_widths)]
        if member_widths else None,
        "usable_member_p_presence": [(item.get("P") or {}).get("exist")
                                     for item in usable_members],
        "suspect_checked_orders": suspect,
    }
