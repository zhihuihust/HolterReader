"""Conservative second-pass review of large early buckets using saved FeatureDB evidence.

The rules use no truth labels. They correct a whole-bucket V decision only when
member measurements contradict the wide-QRS premise, and resolve U only when
the wide-QRS leads have suspect boundaries and another lead is consistently
narrow. The result should still be validated on independent patients.
"""

from __future__ import annotations

from statistics import median


def _lead_profile(lead: dict) -> dict:
    compact = lead.get("member_summary") or {}
    if compact:
        usable = int(compact.get("usable_boundary_count") or 0)
        quantiles = compact.get("usable_qrs_p10_p50_p90_ms") or []
        return {
            "channel": lead.get("channel"), "usable": usable,
            "median_ms": quantiles[1] if len(quantiles) >= 2 else None,
            "wide_fraction": (int(compact.get("usable_over_120_count") or 0) / usable
                              if usable else None),
            "template_quality": (lead.get("template_boundary_quality") or {}).get("status"),
        }
    widths = [float(width) for item in lead.get("member_checks", [])
              if (item.get("measurement", {}).get("boundary_quality") or {}).get("status") == "usable"
              if isinstance(width := (item.get("measurement", {}).get("QRS") or {}).get("QRSDuration"), (int, float))]
    return {
        "channel": lead.get("channel"),
        "usable": len(widths),
        "median_ms": median(widths) if widths else None,
        "wide_fraction": sum(width > 120 for width in widths) / len(widths) if widths else None,
        "template_quality": (lead.get("template_measurement", {}).get("boundary_quality") or {}).get("status"),
    }


def review_early_bucket(bucket: dict, current_symbol: str) -> dict | None:
    """Return a proposed S correction with auditable evidence, or None."""
    if current_symbol not in {"V", "U"} or bucket.get("candidate_group") != "early":
        return None
    if int(bucket.get("beat_count") or 0) < 100:
        return None
    measurement = bucket.get("measurement") or {}
    relative = measurement.get("relative_evidence") or {}
    if relative.get("status") != "ok" or relative.get("premature_compensated") is not False:
        return None
    prev_rr = relative.get("rr_prev_median_ms")
    normal_rr = relative.get("normal_reference_rr_median_ms")
    if not isinstance(prev_rr, (int, float)) or not isinstance(normal_rr, (int, float)):
        return None
    if prev_rr >= 0.8 * normal_rr:
        return None
    leads = [_lead_profile(measurement)] + [
        _lead_profile(item) for item in measurement.get("lead_checks") or []
    ]
    narrow = [item for item in leads if item["usable"] >= 30
              and item["median_ms"] is not None and item["median_ms"] <= 110
              and item["wide_fraction"] <= 0.45]
    if current_symbol == "V":
        if len(narrow) < 2:
            return None
        rule = "two_member_majority_narrow_leads_and_no_pause"
    else:
        # One narrow lead is insufficient by itself. This clause requires the
        # other measured leads' template boundaries to be explicitly suspect.
        if not narrow or len(leads) < 3 or sum(
            item["template_quality"] == "suspect" for item in leads
        ) < 2:
            return None
        rule = "suspect_wide_templates_with_narrow_lead_and_no_pause"
    return {
        "symbol": "S", "rule": rule,
        "reason": "Premature RR without a following compensatory pause; member QRS evidence does not support a confident whole-bucket V label.",
        "lead_profiles": leads,
        "rr_prev_median_ms": prev_rr,
        "normal_reference_rr_median_ms": normal_rr,
    }
