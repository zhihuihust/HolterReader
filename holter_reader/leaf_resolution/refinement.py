"""Deterministic, label-free refinement of coarse RR candidate buckets."""

from __future__ import annotations

import math


def split_early_ratio_gap(orders: list[int], ratios: dict[int, float], *,
                          min_gap: float = 0.08) -> dict | None:
    """Split a clearly bimodal early-RR candidate without assigning N or S.

    The gap is a candidate-partition criterion, not a diagnostic threshold.
    Both sides must contain a meaningful fraction of the bucket.
    """
    if len(orders) < 8:
        return None
    pairs = []
    for order in orders:
        try:
            ratio = float(ratios[order])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(ratio):
            return None
        pairs.append((ratio, int(order)))
    pairs.sort()
    minimum_side = max(3, math.ceil(0.1 * len(pairs)))
    candidates = [(pairs[index][0] - pairs[index - 1][0], index)
                  for index in range(minimum_side, len(pairs) - minimum_side + 1)]
    if not candidates:
        return None
    gap, index = max(candidates)
    if gap < min_gap:
        return None
    lower = [order for _, order in pairs[:index]]
    higher = [order for _, order in pairs[index:]]
    return {
        "lower_orders": sorted(lower), "higher_orders": sorted(higher),
        "gap": round(gap, 4),
        "split_ratio": round((pairs[index - 1][0] + pairs[index][0]) / 2, 4),
        "lower_ratio_range": [round(pairs[0][0], 4), round(pairs[index - 1][0], 4)],
        "higher_ratio_range": [round(pairs[index][0], 4), round(pairs[-1][0], 4)],
    }
