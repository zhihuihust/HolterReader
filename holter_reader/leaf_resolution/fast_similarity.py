"""Avoid repeated lead normalization in the morphology similarity loop.

The leaf resolver uses the LeafTools clustering algorithm. A large leaf compares each
beat with every current template, often normalizing the same arrays thousands
of times. This cache preserves the per-lead cosine computation and its
tie/threshold behavior while reusing normalized, immutable input arrays.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np


def install_cached_template_similarity() -> None:
    from holter_reader.leaf_resolution import beat_tools as legacy

    if getattr(legacy._template_similarity, "_base_cached", False):
        return
    original = legacy._template_similarity
    normalized: OrderedDict[int, tuple[np.ndarray, tuple[np.ndarray, ...]]] = OrderedDict()
    last_left: np.ndarray | None = None
    last_left_parts: tuple[np.ndarray, ...] = ()
    max_cached_arrays = 8192

    def lead_parts(vector: np.ndarray, samples: int, lead_count: int) -> tuple[np.ndarray, ...]:
        return tuple(
            legacy._normalize_vector(vector[index * samples:(index + 1) * samples])
            for index in range(lead_count)
        )

    def cached(left: np.ndarray, right: np.ndarray, lead_count: int = len(legacy.LEAD_ALIASES)) -> float:
        nonlocal last_left, last_left_parts
        if left.size != right.size or left.size == 0:
            return 0.0
        if left.size % lead_count:
            return original(left, right, lead_count)
        samples = left.size // lead_count
        if left is not last_left or len(last_left_parts) != lead_count:
            last_left = left
            last_left_parts = lead_parts(left, samples, lead_count)

        key = id(right)
        entry = normalized.get(key)
        if entry is None or entry[0] is not right or len(entry[1]) != lead_count:
            right_parts = lead_parts(right, samples, lead_count)
            normalized[key] = (right, right_parts)
        else:
            right_parts = entry[1]
        normalized.move_to_end(key)
        if len(normalized) > max_cached_arrays:
            normalized.popitem(last=False)

        values = [
            legacy._cosine_similarity(a, b)
            for a, b in zip(last_left_parts, right_parts, strict=True)
        ]
        finite = [value for value in values if np.isfinite(value)]
        return float(max(finite)) if finite else 0.0

    cached._base_cached = True  # type: ignore[attr-defined]
    legacy._template_similarity = cached
