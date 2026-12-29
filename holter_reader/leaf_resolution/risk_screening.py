"""Engineering review triggers, never diagnostic thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class RiskConfig:
    lead_width_disagreement_ms: float = 35.0
    member_qrs_spread_ms: float = 25.0
    member_pr_spread_ms: float = 100.0
    template_member_qrs_gap_ms: float = 40.0
    member_p_disagreement_fraction: float = 0.25
    rr_ratio_spread: float = 0.25
    minimum_member_checks: int = 3
    large_bucket_size: int = 100
    minimum_large_bucket_checks: int = 8
    wide_early_review_ms: float = 120.0


def screen_bucket(bucket, summary: dict, config: RiskConfig = RiskConfig(),
                  *, rr_ratios: dict[int, float] | None = None) -> dict:
    """Return explainable flags with the current bucket observation as provenance."""
    m = summary.get("measurement") or {}
    obs = summary.get("observation_id")
    flags: list[dict] = []

    def add(code: str, detail: str, severity: str = "high") -> None:
        flags.append({"code": code, "detail": detail, "severity": severity,
                      "evidence_refs": [obs] if obs else []})

    template = m.get("template_measurement") or {}
    primary_quality = (template.get("boundary_quality") or {}).get("status")
    if m.get("status") != "ok":
        add("missing_featuredb", f"FeatureDB status={m.get('status')}")
    if primary_quality in {"suspect", "unavailable"}:
        add("primary_boundary_quality", f"Primary boundary={primary_quality}")
    widths = []
    if primary_quality == "usable":
        value = (template.get("QRS") or {}).get("QRSDuration")
        if isinstance(value, (int, float)):
            widths.append(float(value))
    for lead in m.get("lead_checks") or []:
        if (lead.get("template_boundary_quality") or {}).get("status") == "suspect":
            add("alternate_boundary_quality", f"{lead.get('channel')} boundary suspect")
        value = lead.get("template_qrs_ms")
        if isinstance(value, (int, float)):
            widths.append(float(value))
    if len(widths) >= 2 and max(widths) - min(widths) >= config.lead_width_disagreement_ms:
        add("cross_lead_qrs_disagreement", f"Usable lead QRS range {min(widths):.0f}–{max(widths):.0f} ms")

    checks = m.get("member_checks") or []
    usable = [item.get("measurement") or {} for item in checks
              if ((item.get("measurement") or {}).get("boundary_quality") or {}).get("status") == "usable"]
    qrs = [float(v) for item in usable if isinstance(v := (item.get("QRS") or {}).get("QRSDuration"), (int, float))]
    if len(qrs) >= 2 and max(qrs) - min(qrs) >= config.member_qrs_spread_ms:
        add("member_qrs_heterogeneity", f"Checked member QRS range {min(qrs):.0f}–{max(qrs):.0f} ms")
    template_qrs = (template.get("QRS") or {}).get("QRSDuration")
    if primary_quality == "usable" and isinstance(template_qrs, (int, float)) and len(qrs) >= 2:
        if abs(float(template_qrs) - float(median(qrs))) >= config.template_member_qrs_gap_ms:
            add("template_member_qrs_disagreement", "Template and member median QRS differ")
    polarity = {str((item.get("QRS") or {}).get("QRSPrinciple")) for item in usable
                if (item.get("QRS") or {}).get("QRSPrinciple") in {"+", "-"}}
    if len(polarity) > 1:
        add("member_qrs_polarity_disagreement", "Checked member QRS polarity differs")
    p_direction = {str((item.get("P") or {}).get("direction")) for item in usable
                   if (item.get("P") or {}).get("direction") in {"+", "-"}}
    if len(p_direction) > 1:
        add("member_p_direction_disagreement", "Automatic member P direction differs", "medium")
    pr = [float(v) for item in usable if isinstance(v := (item.get("PR") or {}).get("interval"), (int, float))]
    if len(pr) >= 2 and max(pr) - min(pr) >= config.member_pr_spread_ms:
        add("member_pr_heterogeneity", f"Automatic PR range {min(pr):.0f}–{max(pr):.0f} ms", "medium")
    p = [(item.get("P") or {}).get("exist") for item in usable]
    p = [v for v in p if isinstance(v, bool)]
    if len(p) >= 4 and min(sum(p), len(p) - sum(p)) / len(p) >= config.member_p_disagreement_fraction:
        add("member_p_heterogeneity", f"Automatic P detection differs among {len(p)} checked members", "medium")
    # Sampling coverage is reported by evidence_scope.  A fixed-size sample
    # should not make every large, otherwise coherent bucket high risk.

    ratios = rr_ratios or {}
    rr_values = [float(v) for order in bucket.beat_orders
                 if isinstance(v := ratios.get(order), (int, float))]
    if len(rr_values) >= 3:
        rr_values.sort()
        low = rr_values[round((len(rr_values) - 1) * .1)]
        high = rr_values[round((len(rr_values) - 1) * .9)]
        if high - low >= config.rr_ratio_spread:
            add("rr_heterogeneity", f"RR-ratio p10–p90 {low:.2f}–{high:.2f}",
                "medium" if bucket.candidate_group == "AF" else "high")
    if (rr_values and isinstance(template_qrs, (int, float)) and primary_quality == "usable"
            and float(template_qrs) >= config.wide_early_review_ms
            and median(rr_values) < 0.8 and bucket.candidate_group != "AF"):
        add("wide_early_origin_review", "Wide early bucket needs S/V comparison against patient reference")
    relative = m.get("relative_evidence") or {}
    if relative.get("two_lead_morphology_distinct") and relative.get("premature_compensated"):
        add("rr_morphology_origin_review", "Early timing with post-beat pause and two-lead N difference")
    if bucket.features.get("temporal_role") in {"af_boundary", "outside", "transition"}:
        add("af_temporal_boundary", f"Temporal role={bucket.features.get('temporal_role')}", "medium")
    if bucket.features.get("refinement"):
        add("refined_bucket", "Bucket was split by local RR or quality evidence", "medium")
        if (bucket.features.get("refinement") or {}).get("role") == "lower_ratio":
            add("early_rr_counterevidence", "Lower-ratio early mode needs N/S/V counterevidence; RR alone is not diagnostic")
    return {"bucket_id": bucket.bucket_id, "risk_level": "high" if any(f["severity"] == "high" for f in flags)
            else "medium" if flags else "low", "flags": flags,
            "note": "Review triggers are engineering heuristics, not medical diagnostic criteria."}
