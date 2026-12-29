"""Label-neutral evidence coverage and full-member rhythm context.

A candidate bucket is a convenient partition, not a diagnostic unit.  In
particular, a template built from selected beats and a few member FeatureDB
measurements must not silently become observations about every member.
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import median


MEMBER_DISAGREEMENT_CODES = frozenset({
    "member_qrs_heterogeneity", "member_qrs_polarity_disagreement",
    "member_p_direction_disagreement", "member_p_heterogeneity",
    "member_pr_heterogeneity", "template_member_qrs_disagreement",
})


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _runs(orders: list[int]) -> dict:
    if not orders:
        return {"run_count": 0, "isolated_count": 0, "longest_run": 0,
                "largest_runs": []}
    lengths = []
    length = 1
    for previous, current in zip(orders, orders[1:]):
        if current == previous + 1:
            length += 1
        else:
            lengths.append(length)
            length = 1
    lengths.append(length)
    lengths.sort(reverse=True)
    return {"run_count": len(lengths), "isolated_count": lengths.count(1),
            "longest_run": lengths[0], "largest_runs": lengths[:5]}


def summarize_bucket_scope(bucket, measurement: dict, backend, rows_by_order: dict,
                           risk: dict) -> dict:
    """Summarize all cheap beat data, while declaring sparse FeatureDB coverage."""
    orders = sorted(map(int, bucket.beat_orders))
    count = len(orders)
    rr_classes = Counter(str(backend.rr_class_raw_by_order.get(order) or "unknown")
                         for order in orders)
    class_runs = {name: _runs([order for order in orders
                              if str(backend.rr_class_raw_by_order.get(order) or "unknown") == name])
                  for name in rr_classes}
    prev = [_finite(rows_by_order[order].get("rr_prev_ms")) for order in orders
            if order in rows_by_order]
    next_rr = [_finite(rows_by_order[order].get("rr_next_ms")) for order in orders
               if order in rows_by_order]
    prev = [value for value in prev if value is not None]
    next_rr = [value for value in next_rr if value is not None]
    local_ratios = []
    for order in orders:
        row = rows_by_order.get(order)
        if row is None:
            continue
        before = _finite(row.get("rr_prev_ms"))
        after = _finite(row.get("rr_next_ms"))
        if before is not None and after is not None and before > 0 and after > 0:
            local_ratios.append(before / after)
    template_counts = Counter(str(backend.template_id_by_order.get(order) or "unknown")
                              for order in orders)
    checks = measurement.get("member_checks") or []
    checked_orders = sorted({int(item["beat_order"]) for item in checks
                             if item.get("beat_order") is not None})
    usable = [item for item in checks
              if ((item.get("measurement") or {}).get("boundary_quality") or {}).get("status") == "usable"]
    conflicts = sorted({flag["code"] for flag in risk.get("flags") or []
                        if flag.get("code") in MEMBER_DISAGREEMENT_CODES})
    selected = int(measurement.get("selected_beat_count") or 0)
    return {
        "meaning": "Candidate grouping is not proof of one diagnostic class",
        "all_member_rhythm": {
            "scope": "all_bucket_members", "beat_count": count,
            "rr_class_counts": dict(rr_classes), "consecutive_order_runs_by_rr_class": class_runs,
            "rr_prev_median_ms": round(median(prev), 1) if prev else None,
            "rr_next_median_ms": round(median(next_rr), 1) if next_rr else None,
            "local_prev_to_next_rr_ratio_median": round(median(local_ratios), 3) if local_ratios else None,
            "local_short_long_fraction": (round(sum(ratio < .8 for ratio in local_ratios)
                                                / len(local_ratios), 3) if local_ratios else None),
            "local_rr_pair_count": len(local_ratios),
            "template_id_counts": dict(template_counts),
        },
        "template_featuredb": {
            "scope": "sampled_template", "selected_count": selected,
            "bucket_count": count,
            "morphology_correlation_median": measurement.get("template_morphology_correlation_median"),
            "morphology_correlation_min": measurement.get("template_morphology_correlation_min"),
            "boundary_status": ((measurement.get("template_measurement") or {})
                                .get("boundary_quality") or {}).get("status"),
        },
        "member_featuredb": {
            "scope": "checked_members_only", "checked_count": len(checked_orders),
            "usable_count": len(usable), "bucket_count": count,
            "checked_beat_orders": checked_orders[:12],
            "disagreement_codes": conflicts,
        },
        "partial_member_disagreement": bool(conflicts and len(checked_orders) < count),
    }
