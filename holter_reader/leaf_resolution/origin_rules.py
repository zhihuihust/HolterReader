"""Origin evidence for an early morphology bucket.

Members are checked for quality and mixing. Only the R-aligned, fused bucket
template can supply QRS-width evidence for an assignment to the whole bucket.
"""
from __future__ import annotations

import math
from itertools import combinations


QRS_WIDE_MS = 120.0
MIN_PLAUSIBLE_PR_MS = 80.0
MAX_PLAUSIBLE_PR_MS = 260.0
MAX_PLAUSIBLE_P_DURATION_MS = 140.0
MAX_ATRIAL_PR_SPREAD_MS = 60.0
N_LIKE_MIN_CORRELATION = 0.90
MEMBER_REVIEW_MIN_USABLE = 30
MEMBER_REVIEW_NARROW_MEDIAN_MS = 110.0
MEMBER_REVIEW_MAX_WIDE_FRACTION = 0.45


def member_qrs_status(member: dict) -> dict:
    usable: list[dict] = []
    leads = member.get("leads") or {}
    min_leads = min(2, len(leads))
    for alias, lead in leads.items():
        width = (lead.get("QRS") or {}).get("QRSDuration")
        quality = (lead.get("boundary_quality") or {}).get("status")
        if quality != "usable" or not isinstance(width, (int, float)) or not math.isfinite(width):
            continue
        usable.append({"lead": alias, "width_ms": float(width)})
    wide = [item for item in usable if item["width_ms"] >= QRS_WIDE_MS]
    if wide:
        status = "wide"
    elif leads and len(usable) == len(leads) and len(usable) >= min_leads:
        status = "narrow"
    else:
        status = "uncertain"
    return {"beat_order": int(member["beat_order"]), "status": status,
            "usable_leads": usable, "wide_leads": wide}


def member_width_profile(measurement: dict) -> dict:
    """Summarize independent single-beat measurements from one EDF lead."""
    checks = measurement.get("member_checks") or []
    widths = []
    for item in checks:
        result = item.get("measurement") or {}
        width = (result.get("QRS") or {}).get("QRSDuration")
        if ((result.get("boundary_quality") or {}).get("status") == "usable"
                and isinstance(width, (int, float)) and math.isfinite(width)):
            widths.append(float(width))
    widths.sort()
    count = len(widths)
    median = ((widths[(count - 1) // 2] + widths[count // 2]) / 2 if count else None)
    wide = sum(width > QRS_WIDE_MS for width in widths)
    return {"checked_count": len(checks), "usable_count": count,
            "median_qrs_ms": median, "wide_count": wide,
            "wide_fraction": wide / count if count else None}


def _narrow_member_lead(profile: dict | None) -> bool:
    if not profile:
        return False
    count = profile.get("usable_count")
    median = profile.get("median_qrs_ms")
    wide_fraction = profile.get("wide_fraction")
    return (isinstance(count, int) and count >= MEMBER_REVIEW_MIN_USABLE
            and isinstance(median, (int, float)) and median <= MEMBER_REVIEW_NARROW_MEDIAN_MS
            and isinstance(wide_fraction, (int, float))
            and wide_fraction <= MEMBER_REVIEW_MAX_WIDE_FRACTION)


def _plausible_atrial_lead(lead: dict) -> bool:
    """Exclude a preceding T wave detected as a long or distant P wave."""
    p = lead.get("p") or {}
    pr = lead.get("pr") or {}
    if p.get("exist") is not True or pr.get("computable") is not True:
        return False
    interval = pr.get("interval")
    if not isinstance(interval, (int, float)) or not math.isfinite(interval):
        return False
    if not MIN_PLAUSIBLE_PR_MS <= interval <= MAX_PLAUSIBLE_PR_MS:
        return False
    duration = p.get("duration")
    if isinstance(duration, (int, float)) and math.isfinite(duration):
        return duration <= MAX_PLAUSIBLE_P_DURATION_MS
    return True


def _has_concordant_atrial_leads(eligible: dict, atrial_leads: list[str]) -> bool:
    if len(atrial_leads) < 2:
        return False
    intervals = {alias: float(eligible[alias]["pr"]["interval"]) for alias in atrial_leads}
    return any(abs(a - b) <= MAX_ATRIAL_PR_SPREAD_MS for a, b in combinations(intervals.values(), 2))


def resolve_bucket_origin(width_members: list[dict], normal_similarity: dict | None,
                          *, fused_template: dict | None,
                          member_distribution: dict | None = None,
                          timing_context: dict | None = None,
                          morphology_consistent: bool = True,
                          normal_reference_members: list[dict] | None = None) -> dict:
    """Return V, S or U; never promote one sampled beat to a bucket decision."""
    n = len(width_members)
    counts = {status: sum(item.get("status") == status for item in width_members)
              for status in ("wide", "narrow", "uncertain")}
    scores = (normal_similarity or {}).get("members") or []
    n_like = {int(item["beat_order"]) for item in scores
              if isinstance(item.get("min_lead_correlation"), (int, float))
              and item["min_lead_correlation"] >= N_LIKE_MIN_CORRELATION}
    n_like_count = sum(int(item["beat_order"]) in n_like for item in width_members)
    reference = normal_reference_members or []
    baseline_wide = bool(reference) and sum(item.get("status") == "wide" for item in reference) > len(reference) / 2
    mostly_n_like = ((normal_similarity or {}).get("status") == "measured"
                     and bool(n) and n_like_count >= math.ceil(.75 * n))
    leads = (fused_template or {}).get("leads") or {}
    min_leads = min(2, len(leads))
    eligible = {alias: lead for alias, lead in leads.items()
                if lead.get("status") in {"ok", "partial"}
                and lead.get("boundary_quality_status") == "usable"
                and isinstance(lead.get("qrs_ms"), (int, float))
                and math.isfinite(lead["qrs_ms"])
                and isinstance(lead.get("aligned_beat_count"), int)
                and isinstance(lead.get("eligible_beat_count"), int)
                and lead["aligned_beat_count"] >= max(2, math.ceil(.9 * lead["eligible_beat_count"]))}
    wide_leads = [alias for alias, lead in eligible.items() if lead["qrs_ms"] >= QRS_WIDE_MS]
    all_narrow = bool(leads) and len(eligible) >= min_leads and len(eligible) == len(leads) and not wide_leads
    atrial_leads = [alias for alias, lead in eligible.items() if _plausible_atrial_lead(lead)]
    atrial_concordant = _has_concordant_atrial_leads(eligible, atrial_leads)
    profiles = (member_distribution or {}).get("leads") or {}
    narrow_member_leads = [alias for alias, profile in profiles.items()
                           if _narrow_member_lead(profile)]
    wide_template_contradicted = (bool(wide_leads)
                                 and all(alias in narrow_member_leads for alias in wide_leads))
    context = timing_context or {}
    reference_rr = context.get("reference_rr_median_ms")
    prev_rr = context.get("rr_prev_median_ms")
    next_rr = context.get("rr_next_median_ms")
    rr_support = (context.get("status") == "measured"
                  and isinstance(reference_rr, (int, float)) and reference_rr > 0
                  and isinstance(prev_rr, (int, float)) and prev_rr > 0
                  and isinstance(next_rr, (int, float)) and next_rr > 0
                  and prev_rr < .8 * reference_rr
                  and not (prev_rr <= .7 * reference_rr and next_rr >= 1.25 * reference_rr))
    if (wide_template_contradicted and len(narrow_member_leads) >= min_leads
            and rr_support and morphology_consistent):
        symbol = "S"
        explanation = ("wide fused-template lead(s) " + ", ".join(wide_leads)
                       + " conflict with predominantly narrow independent members in the same lead(s); "
                       + f"{len(narrow_member_leads)} leads pass member review and early RR lacks the configured pause")
    elif all_narrow and mostly_n_like:
        symbol, explanation = "S", "fused template is narrow in every lead and sampled morphology matches N"
    elif wide_leads and mostly_n_like and baseline_wide:
        symbol, explanation = "S", "fused template and patient's N reference are both wide and sampled morphology matches N"
    elif wide_leads and atrial_concordant:
        symbol, explanation = "U", ("fused template is wide in " + ", ".join(wide_leads)
                                  + "; concordant P/PR in multiple leads leaves S versus V unresolved")
    elif wide_leads and mostly_n_like:
        symbol, explanation = "U", "fused template is wide but sampled morphology resembles N; origin remains unresolved"
    elif wide_leads and all(
            isinstance((profiles.get(alias) or {}).get("median_qrs_ms"), (int, float))
            and (profiles[alias].get("usable_count") or 0) >= MEMBER_REVIEW_MIN_USABLE
            and profiles[alias]["median_qrs_ms"] < QRS_WIDE_MS
            for alias in wide_leads):
        symbol, explanation = "U", "fused template width conflicts with independent member measurements; review origin"
    elif wide_leads and morphology_consistent:
        supported_wide = [
            alias for alias in wide_leads
            if not (isinstance((profiles.get(alias) or {}).get("median_qrs_ms"), (int, float))
                    and (profiles[alias].get("usable_count") or 0) >= MEMBER_REVIEW_MIN_USABLE
                    and profiles[alias]["median_qrs_ms"] < QRS_WIDE_MS)
        ]
        symbol, explanation = "V", "fused bucket template has usable QRS >=120 ms in " + ", ".join(supported_wide or wide_leads)
    else:
        symbol, explanation = "U", "fused bucket template does not establish whole-bucket S or V origin"
    return {"symbol": symbol, "reason": explanation, "measured_member_count": n,
            "width_counts": counts, "n_like_count": n_like_count,
            "normal_reference_wide": baseline_wide,
            "morphology_consistent": bool(morphology_consistent),
            "fused_template_wide_leads": wide_leads,
            "fused_template_usable_leads": list(eligible),
            "fused_template_atrial_leads": atrial_leads,
            "fused_template_atrial_concordant": atrial_concordant,
            "narrow_member_leads": narrow_member_leads,
            "wide_template_contradicted": wide_template_contradicted,
            "timing_context": context}
