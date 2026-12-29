"""Compare early-bucket morphology and timing with this leaf's own N rhythm.

This produces evidence, not a diagnostic label.  The  clustering uses the
best matching lead; here each lead is reported separately so a narrow aVR
measurement cannot silently override a distinct V5 waveform.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from holter_reader.leaf_resolution.beat_tools import MORPH_VECTOR_SAMPLES, _normalize_vector


def _sample(orders: list[int], limit: int = 128) -> list[int]:
    values = sorted(int(value) for value in orders)
    if len(values) <= limit:
        return values
    return [values[index] for index in sorted({int(round(value)) for value in
            np.linspace(0, len(values) - 1, limit)})]


class RelativeEvidence:
    def __init__(self, backend, reference_buckets=None) -> None:
        self.backend = backend
        self.leads = tuple(backend.lead_map)
        n_buckets = list(reference_buckets) if reference_buckets is not None else sorted(
            (bucket for bucket in backend.buckets.values()
             if bucket.candidate_group == "N" and len(bucket.beat_orders) >= 100),
            key=lambda bucket: -len(bucket.beat_orders),
        )
        selected = []
        template_ids = set()
        for bucket in n_buckets:
            template_id = str(bucket.features.get("template_id") or "")
            if template_id in template_ids:
                continue
            template_ids.add(template_id)
            selected.append(bucket)
            if len(selected) == 2:
                break
        self.reference_buckets = selected
        self.reference_rr_ms = None
        self.centroids: list[list[np.ndarray]] = []
        if not selected:
            return
        rr = pd.to_numeric(backend.leaf.loc[
            backend.leaf["beat_order"].isin(selected[0].beat_orders), "rr_prev_ms"
        ], errors="coerce").dropna()
        if not rr.empty:
            self.reference_rr_ms = float(rr.median())
        for bucket in selected:
            vectors = backend._extract_morphology_vectors(_sample(bucket.beat_orders))
            if len(vectors) < 8:
                continue
            mean = np.mean(np.stack(list(vectors.values())), axis=0)
            self.centroids.append([
                _normalize_vector(mean[index * MORPH_VECTOR_SAMPLES:(index + 1) * MORPH_VECTOR_SAMPLES])
                for index in range(len(self.leads))
            ])

    def summarize(self, bucket, rows: pd.DataFrame) -> dict:
        if not self.centroids or not self.reference_rr_ms:
            return {"status": "unavailable", "reason": "No reliable N reference"}
        vectors = self.backend._extract_morphology_vectors(_sample(bucket.beat_orders))
        similarities = []
        for vector in vectors.values():
            lead_scores = []
            for index in range(len(self.leads)):
                start = index * MORPH_VECTOR_SAMPLES
                part = _normalize_vector(vector[start:start + MORPH_VECTOR_SAMPLES])
                lead_scores.append(max(float(np.dot(part, reference[index]))
                                       for reference in self.centroids))
            similarities.append(lead_scores)
        if len(similarities) < 8:
            return {"status": "unavailable", "reason": "Too few EDF morphology vectors"}
        matrix = np.asarray(similarities)
        medians = np.median(matrix, axis=0)
        rr_prev = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
        rr_next = pd.to_numeric(rows["rr_next_ms"], errors="coerce")
        valid = np.isfinite(rr_prev) & np.isfinite(rr_next) & (rr_prev > 0) & (rr_next > 0)
        prev = rr_prev[valid].to_numpy(dtype=float)
        following = rr_next[valid].to_numpy(dtype=float)
        reference = self.reference_rr_ms
        premature = float(np.median(prev)) <= 0.7 * reference if len(prev) else False
        pause = float(np.median(following)) >= 1.25 * reference if len(following) else False
        distinct_leads = [self.leads[index] for index, value in enumerate(medians)
                          if math.isfinite(float(value)) and value < 0.96]
        return {
            "status": "ok", "normal_reference_bucket_ids": [bucket.bucket_id for bucket in self.reference_buckets],
            "normal_reference_rr_median_ms": round(reference, 1),
            "sampled_morphology_beats": len(similarities),
            "max_similarity_to_normal_median_by_lead": {
                lead: round(float(value), 4) for lead, value in zip(self.leads, medians)
            },
            "distinct_from_normal_leads": distinct_leads,
            "two_lead_morphology_distinct": len(distinct_leads) >= 2,
            "rr_prev_median_ms": round(float(np.median(prev)), 1) if len(prev) else None,
            "rr_next_median_ms": round(float(np.median(following)), 1) if len(following) else None,
            "premature_compensated": premature and pause,
            "interpretation_limit": "Supports origin review; aberrant supraventricular conduction remains possible. Automated P existence is not P-QRS linkage.",
        }
