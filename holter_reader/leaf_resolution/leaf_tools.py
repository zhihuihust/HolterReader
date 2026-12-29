"""LocalRR Leaf: morphology buckets, Agent-read RR charts, then batched labels.

No early/escape class or fixed prematurity ratio is computed before the Agent
sees the RR plot. The plot provides exact beat IDs beside its visual evidence;
the Agent may split a morphology bucket by selected IDs or an inspected RR line.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.rhythm import normalize_rhythm_label

from holter_reader.leaf_resolution.apply_decision import _apply_leaf_decision
from holter_reader.leaf_resolution.validation import validate_leaf_decision
from holter_reader.leaf_resolution.leaf_models import LEAF_DONE, LEAF_SCHEMA, LeafBucket
from holter_reader.leaf_resolution.beat_tools import LEAF_TOOL_SCHEMAS, LeafTools
from holter_reader.workspace.het import HETNode, format_ts
from holter_reader.workspace.repository import DataRepository
from holter_reader.preprocessing.recording_reader import RecordingReader, open_recording
from holter_reader.preprocessing.processing import _bandpass

from holter_reader.leaf_resolution.rr_evidence import plt, reference_gap, rr_evidence, time_window
from holter_reader.leaf_resolution.peak_integrity import SuspectedExtraR, review_peak_integrity
from holter_reader.leaf_resolution.origin_rules import member_qrs_status, member_width_profile, resolve_bucket_origin
from holter_reader.tools.template_qrs import recover_lead_qrs_if_needed, render_bucket_template_qrs
from holter_reader.tools.feature_extractor import extract_bucket_template


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


TREND_TOOL_SCHEMAS = [
    deepcopy(next(item for item in LEAF_TOOL_SCHEMAS if item["function"]["name"] == name))
    for name in ("get_leaf_beats", "build_morphology_templates", "get_bucket_context",
                 "get_bucket_featuredb", "assign_bucket_labels", "finalize_leaf_labels")
] + [
    _schema("build_morphology_buckets", "Make mutually exclusive buckets from morphology templates only; no RR early/escape voting.",
            {}, []),
    _schema("get_leaf_rr_overview", "Show the leaf RR trend with morphology buckets highlighted and numeric per-bucket RR summaries. Call before timing judgments.",
            {}, []),
    _schema("get_bucket_rr_trend", "Show every beat in a bucket's selected time region, highlighting this bucket and the dominant reference template; report their RR bands and possible boundary.",
            {"bucket_id": {"type": "string"}, "start_time": {"type": "string"}, "end_time": {"type": "string"}}, ["bucket_id"]),
    _schema("split_bucket_by_rr_evidence", "Split explicitly selected early timing candidates or use an RR line supported by the inspected chart's target/reference bands or a target-internal gap. This does not diagnose S/V.",
            {"bucket_id": {"type": "string"},
             "early_beat_orders": {"type": "array", "items": {"type": "integer"}},
             "threshold_ms": {"type": "number"},
             "start_time": {"type": "string"}, "end_time": {"type": "string"},
             "reason": {"type": "string"}}, ["bucket_id", "reason"]),
]
for _tool_schema in TREND_TOOL_SCHEMAS:
    if _tool_schema["function"]["name"] == "get_bucket_featuredb":
        _tool_schema["function"]["description"] = (
            "For an early bucket, measure FeatureDB on the R-aligned fused template "
            "of every eligible member in each lead. When that template is wide, "
            "review up to 128 dispersed individual members per lead to test whether "
            "the template width is representative. Return both measurements and an "
            "auditable S/V/U origin resolution; individual outliers never decide a bucket.")

TREND_AGENT_TOOL_SCHEMAS = [item for item in TREND_TOOL_SCHEMAS
                            if item["function"]["name"] not in {
                                "get_leaf_beats", "build_morphology_templates",
                                "build_morphology_buckets", "get_leaf_rr_overview"}]


RR_VISUAL_RULE = (
    "Read the time scatter of all beats in the same time window. Follow the rhythm track formed by "
    "all colors, including gray; the orange points only identify the largest morphology template. "
    "If the target and nearby beats move together along one continuous track, this is a shared rate "
    "change. Call timing early only for target points visibly below a contemporaneous rhythm track "
    "that continues around them. These can be isolated dots or a repeated second band. Different "
    "colors interleaving on one track and differences between template medians are not evidence of "
    "prematurity. Inspect a shorter window if the tracks are hard to read. A shared track "
    "only describes the window where you saw it. If an overview shows a distinct point "
    "elsewhere, zoom there and select its exact beat ID; leave the other beats in the bucket."
)


def trend_prompt(node: HETNode) -> str:
    label = node.memory.regional_summary.get("regional_rhythm_label", "")
    return f"""Review Holter ATE leaf {node.node_id} from {format_ts(node.start_time)} to {format_ts(node.end_time)}.
ATE rhythm pattern: {normalize_rhythm_label(label) or label}.

LocalRR groups beats by morphology first and assesses prematurity on RR plots. Local preparation runs get_leaf_beats, build_morphology_templates, build_morphology_buckets and get_leaf_rr_overview. Buckets are mutually exclusive and based solely on morphology. There are no initial early/N decisions or prior FeatureDB measurements.

Timing. Inspect all beats in the same window on the original RR plot. Targets that fall, rise or remain low along the same track as surrounding beats reflect a shared rate change. Consider prematurity only when targets fall independently below a still-visible contemporaneous rhythm track, as isolated points or a recurrent second band. In mixed buckets, separate only beats with independent visual evidence of prematurity. A dividing line implements only the separation you see.

Classification. Review every current bucket and its timing candidates. S and V denote supraventricular and ventricular premature beats. Se and Ve denote supraventricular and ventricular escape beats. Never assign Se/Ve to early candidates. For early S/V decisions, use FeatureDB as needed to inspect the three-lead template fused from all valid R-aligned bucket members, individual measurements and the patient's N reference. One wide outlier cannot establish V for the bucket. If the template is wide, the system samples up to 128 members across the bucket per lead as needed to check for consistent widening in that same lead. Consider V only when both the template and member measurements support widening. Recheck conflicting evidence including P waves and PR intervals. A reliably narrow fused template resembling N supports S. If the patient's N template is itself wide and resembles the early bucket, width alone cannot establish V. Once evidence suffices, assign N/S/V/Af/Se/Ve/U to all current buckets in one submission with reasons. The system records FeatureDB measurements and conflicts for early S/V buckets without blocking or changing your assignments, then applies them in batch and finalizes.

Do not call classify_template_rr or detect_early_escape or use a fixed RR prematurity threshold during grouping. By default only RR trends are uploaded. ECG waveforms are withheld."""


def minor_timing_exception_limit(beat_count: int) -> int:
    """Bound an accepted timing exception by both absolute and relative size."""
    return min(20, max(1, int(np.ceil(.005 * beat_count))))


def overview_consistency_flags(buckets: list[dict], frame: pd.DataFrame | None = None,
                               bucket_orders_by_id: dict[str, list[int]] | None = None) -> list[dict]:
    """Describe visible timing conflicts without assigning any early label."""
    if not buckets:
        return []
    dominant = max(buckets, key=lambda item: item["beat_count"])
    dominant_q10 = dominant.get("rr_quantiles_ms", {}).get("10")
    dominant_q50 = dominant.get("rr_quantiles_ms", {}).get("50")
    if dominant_q10 is None:
        return []
    # Require separation larger than the dominant rhythm's own 10th-to-median
    # spread. This is a conflict flag, not a fixed prematurity threshold.
    background_spread = (max(0.0, float(dominant_q50) - float(dominant_q10))
                         if dominant_q50 is not None else 0.0)
    flags = []
    for bucket in buckets:
        substantial_gaps = [gap for gap in bucket.get("low_tail_gaps_ms", [])
                            if gap["gap_ms"] >= 40 and gap["count_below"] >= 5]
        if substantial_gaps:
            affected_count = max(int(gap["count_below"]) for gap in substantial_gaps)
            minor_limit = minor_timing_exception_limit(bucket["beat_count"])
            flags.append({"kind": "within_bucket_low_tail_gap",
                          "bucket_id": bucket["bucket_id"],
                          "gaps": substantial_gaps[:2],
                          "affected_count": affected_count,
                          "affected_fraction": round(affected_count / bucket["beat_count"], 4),
                          "minor_tail": affected_count <= minor_limit,
                          "meaning": ("A few low-RR outliers do not invalidate the regular majority; "
                                      "record them without blocking a regular timing decision."
                                      if affected_count <= minor_limit else
                                      "A material low-RR subgroup needs timing review before a whole-bucket regular decision.")})
    isolated_short = []
    for bucket in buckets:
        quantiles = bucket.get("rr_quantiles_ms", {})
        q10, q90 = quantiles.get("10"), quantiles.get("90")
        between = bucket.get("context_reference_gap_ms")
        if (bucket["bucket_id"] != dominant["bucket_id"] and between
                and bucket.get("max_consecutive_same_bucket_beats", 0) <= 2
                and bucket.get("adjacent_to_dominant_template_fraction", 0) >= .7):
            flags.append({"kind": "short_interleaved_band",
                          "bucket_id": bucket["bucket_id"],
                          "context_reference_gap_ms": between,
                          "meaning": "Template distributions differ. Inspect the all-beat chart for a shared rate track or short points that separate at the same time."})
        if (bucket["bucket_id"] != dominant["bucket_id"]
                and bucket.get("max_consecutive_same_bucket_beats") == 1
                and q10 is not None and q90 is not None
                and float(q90) + background_spread < float(dominant_q10)):
            isolated_short.append((bucket, q10, q90))
            flags.append({"kind": "short_interleaved_template",
                          "bucket_id": bucket["bucket_id"],
                          "max_consecutive_beats": 1,
                          "adjacent_to_dominant_fraction": bucket["adjacent_to_dominant_template_fraction"],
                          "candidate_rr_central_band_ms": [q10, q90],
                          "dominant_rr_10th_percentile_ms": dominant_q10,
                          "meaning": "The target template is interleaved by membership. Read the all-beat time scatter to tell whether its points share the surrounding rhythm track."})
    for bucket in buckets:
        for other, q10, q90 in isolated_short:
            if bucket["bucket_id"] == other["bucket_id"]:
                continue
            overlap = [int(member["beat_order"]) for member in bucket.get("low_rr_members", [])
                       if q10 <= member["rr_prev_ms"] <= q90]
            if len(overlap) >= 2:
                overlap_count = None
                if frame is not None and bucket_orders_by_id and bucket["bucket_id"] in bucket_orders_by_id:
                    # The overview lists only the lowest 24 members. Count the
                    # complete bucket before deciding whether this is material.
                    rows = frame.loc[frame["beat_order"].isin(bucket_orders_by_id[bucket["bucket_id"]])]
                    rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
                    overlap_count = int(rr.between(q10, q90, inclusive="both").sum())
                minor_overlap = (overlap_count is not None and
                                 overlap_count <= minor_timing_exception_limit(bucket["beat_count"]))
                flags.append({"kind": "low_rr_members_overlap_interleaved_band",
                              "bucket_id": bucket["bucket_id"],
                              "related_bucket_id": other["bucket_id"],
                              "overlap_beat_orders": overlap,
                              "affected_count": overlap_count,
                              "minor_overlap": minor_overlap,
                              "meaning": ("A few short-RR members can be recorded without vetoing the regular majority."
                                          if minor_overlap else
                                          "A material short-RR subgroup needs review before a whole-bucket regular decision.")})
    return flags


def escape_on_early_assignments(assignments: list[dict], buckets: dict[str, LeafBucket]) -> list[str]:
    """Keep premature and escape symbol meanings distinct at the assignment boundary."""
    return [item["bucket_id"] for item in assignments
            if buckets[item["bucket_id"]].candidate_group == "early_timing_candidate"
            and item["symbol"] in {"Se", "Ve"}]


def regular_timing_issues(flags: list[dict], chart: dict | None, *, shared_track: bool = False) -> list[str]:
    """Block a regular decision only when the conflicting timing group is material."""
    issues = []
    for flag in flags:
        kind = flag["kind"]
        if kind in {"short_interleaved_band", "short_interleaved_template"}:
            if chart is None or (chart["payload"].get("context_reference_gap_ms") and not shared_track):
                issues.append("Inspect the time scatter. Explain if the target shares the rhythm track "
                              "or if a distinct short group remains visible at the same time.")
        elif kind == "within_bucket_low_tail_gap" and not flag.get("minor_tail", False):
            issues.append("A material low-RR subgroup conflicts with a whole-bucket regular decision. Inspect, split, or use uncertain.")
        elif kind == "low_rr_members_overlap_interleaved_band" and not flag.get("minor_overlap", False):
            issues.append("Low-RR members overlap an isolated short band. Inspect, split, or use uncertain.")
    return issues


def _bimodal_low_tail_valleys(valid: np.ndarray, bin_ms: float = 20.0) -> list[dict]:
    """Detect a dense low-RR mode separated from the main rhythm by a deep density valley."""
    if len(valid) < 150:
        return []
    med = float(np.median(valid))
    lo = float(np.floor(valid[0] / bin_ms) * bin_ms)
    hi = float(np.ceil(med / bin_ms) * bin_ms)
    if hi - lo < 120:
        return []
    edges = np.arange(lo, hi + bin_ms, bin_ms)
    counts, _ = np.histogram(valid, bins=edges)
    if len(counts) < 6:
        return []
    centers = (edges[:-1] + edges[1:]) / 2.0
    best = None
    for i in range(len(counts)):
        if centers[i] > 0.72 * med:
            break
        if counts[i] < 10 or counts[i] < int(np.max(counts[max(0, i - 2):min(len(counts), i + 3)])):
            continue
        if int(counts[max(0, i - 1):min(len(counts), i + 2)].sum()) < 20:
            continue
        for v in range(i + 2, len(counts) - 1):
            if centers[v] - centers[i] < 40:
                continue
            right_max = int(np.max(counts[v + 1:]))
            if right_max < max(int(counts[i]), 25):
                continue
            if counts[v] <= 0.25 * counts[i] and counts[v] <= 0.15 * right_max:
                threshold_ms = round(float(centers[v]), 1)
                below = int((valid < threshold_ms).sum())
                if 20 <= below <= 0.45 * len(valid):
                    cand = {"low_ms": round(float(centers[i]), 1),
                            "high_ms": round(float(centers[min(len(centers) - 1, v + 2)]), 1),
                            "gap_ms": round(float(centers[v] - centers[i]), 1),
                            "midpoint_ms": threshold_ms,
                            "count_below": below}
                    if best is None or cand["count_below"] > best["count_below"]:
                        best = cand
                    break
    return [best] if best else []


def low_tail_gaps_from_rr(values: np.ndarray) -> list[dict]:
    """Report observed low-tail gaps; the Agent chooses the timing boundary."""
    valid = np.sort(np.asarray(values, dtype=float))
    valid = valid[np.isfinite(valid) & (valid > 0)]
    if len(valid) < 4:
        return []
    lower_rr = valid[valid < float(np.percentile(valid, 10))]
    gaps = []
    for index, width in enumerate(np.diff(lower_rr)):
        if width < 20 or index + 1 < 3:
            continue
        gaps.append({"low_ms": round(float(lower_rr[index]), 1),
                     "high_ms": round(float(lower_rr[index + 1]), 1),
                     "gap_ms": round(float(width), 1),
                     "midpoint_ms": round(float((lower_rr[index] + lower_rr[index + 1]) / 2), 1),
                     "count_below": index + 1})
    for valley in _bimodal_low_tail_valleys(valid):
        if not any(abs(g["midpoint_ms"] - valley["midpoint_ms"]) < 30 and g["gap_ms"] >= 40 for g in gaps):
            gaps.append(valley)
    return sorted(gaps, key=lambda item: -item["gap_ms"])[:6]


def overview_supports_rr_line(overview: dict | None, threshold_ms: float) -> bool:
    """A line inside an observed RR gap is already grounded by the leaf chart."""
    if not overview or not np.isfinite(threshold_ms):
        return False
    return any(float(gap["low_ms"]) < threshold_ms <= float(gap["high_ms"])
               for gap in overview.get("low_tail_gaps_ms", []))


def chart_supports_rr_line(chart: dict | None, threshold_ms: float) -> bool:
    """Accept a line in any observed RR gap or between target/reference bands.

    An internal gap can sit above the bucket median when most members are
    early and only a small subgroup has long RR intervals.
    """
    if not chart or not np.isfinite(threshold_ms):
        return False
    payload = chart.get("payload", chart)
    between = payload.get("context_reference_gap_ms")
    if (between and float(between["low_ms"]) < threshold_ms < float(between["high_ms"])):
        return True
    return any(float(gap["low_ms"]) < threshold_ms <= float(gap["high_ms"])
               for gap in (*payload.get("gaps_at_least_30_ms", []),
                           *payload.get("low_tail_gaps_ms", [])))


def chart_covers_bucket(chart: dict | None, frame: pd.DataFrame,
                        beat_orders: list[int]) -> bool:
    """A cutoff for an entire bucket needs evidence spanning every member."""
    if not chart:
        return False
    payload = chart.get("payload") or {}
    if payload.get("bucket_beat_count_in_window") is not None:
        return int(payload["bucket_beat_count_in_window"]) == len(beat_orders)
    times = pd.to_datetime(frame.loc[frame["beat_order"].isin(beat_orders), "r_timestamp"])
    return bool(len(times) and chart["start"] <= times.min() and chart["end"] >= times.max())


def global_rr_line_effect(frame: pd.DataFrame, beat_orders: list[int],
                          threshold_ms: float) -> dict[str, int]:
    values = pd.to_numeric(frame.loc[frame["beat_order"].isin(beat_orders),
                                     "rr_prev_ms"], errors="coerce")
    return {"below": int((values < threshold_ms).sum()),
            "at_or_above": int((values >= threshold_ms).sum()),
            "invalid": int(values.isna().sum())}


def completion_status(trace: list[dict], buckets: dict[str, LeafBucket],
                      beat_count: int, u_count: int) -> str:
    """Distinguish a reviewed small U tail from a stalled report-sized region."""
    affected: set[int] = set()
    budget_stopped = False
    for item in trace:
        if item.get("source") != "local_resolution":
            continue
        reason = item.get("reason")
        if reason in {"token_budget", "round_budget"}:
            budget_stopped = True
        if reason != "no_progress":
            continue
        ids = item.get("unresolved_bucket_ids") or [item.get("bucket_id")]
        for bid in ids:
            if bid in buckets:
                affected.update(map(int, buckets[bid].beat_orders))
    material = max(16, int(np.ceil(.05 * beat_count)))
    if budget_stopped or len(affected) > material or u_count > material:
        return "resolved_with_unresolved_evidence"
    return "resolved"


def gap_partition_context(frame: pd.DataFrame, orders: list[int], gaps: list[dict]) -> list[dict]:
    """For each observed gap, describe short-RR runs in the full beat sequence."""
    sequence = frame.sort_values("beat_order").reset_index(drop=True)
    selected_bucket = set(map(int, orders))
    result = []
    for gap in gaps[:6]:
        threshold = float(gap["midpoint_ms"])
        mask = (sequence["beat_order"].isin(selected_bucket)
                & (pd.to_numeric(sequence["rr_prev_ms"], errors="coerce") < threshold))
        positions = np.flatnonzero(mask.to_numpy())
        runs: list[list[int]] = []
        for position in positions:
            if runs and position == runs[-1][-1] + 1:
                runs[-1].append(int(position))
            else:
                runs.append([int(position)])
        examples = []
        for run in sorted(runs, key=lambda item: (-len(item), item[0]))[:5]:
            before = run[0] - 1
            after = run[-1] + 1
            examples.append({"beat_orders": [int(sequence.iloc[i]["beat_order"]) for i in run[:8]],
                             "rr_ms": [round(float(sequence.iloc[i]["rr_prev_ms"]), 1) for i in run[:8]],
                             "preceding_rr_ms": round(float(sequence.iloc[before]["rr_prev_ms"]), 1) if before >= 0 else None,
                             "following_rr_ms": round(float(sequence.iloc[after]["rr_prev_ms"]), 1) if after < len(sequence) else None})
        result.append({"threshold_ms": threshold, "selected_count": len(positions),
                       "isolated_run_count": sum(len(run) == 1 for run in runs),
                       "multi_beat_run_count": sum(len(run) >= 2 for run in runs),
                       "max_run_length": max(map(len, runs), default=0),
                       "example_runs": examples})
    return result


def featuredb_quality_summary(members: list[dict]) -> dict:
    """Count wide QRS measurements only when their detected boundaries are usable."""
    usable_wide = suspect_wide = usable_narrow = 0
    affected_orders: list[int] = []
    for member in members:
        member_has_suspect_wide = False
        for lead in member.get("leads", {}).values():
            width = (lead.get("QRS") or {}).get("QRSDuration")
            if not isinstance(width, (int, float)) or not np.isfinite(width):
                continue
            status = (lead.get("boundary_quality") or {}).get("status")
            if status != "usable":
                if width >= 120:
                    suspect_wide += 1
                    member_has_suspect_wide = True
                continue
            if width >= 120:
                usable_wide += 1
            else:
                usable_narrow += 1
        if member_has_suspect_wide:
            affected_orders.append(int(member["beat_order"]))
    return {"usable_wide_lead_measurements": usable_wide,
            "usable_narrow_lead_measurements": usable_narrow,
            "suspect_wide_lead_measurements": suspect_wide,
            "members_with_suspect_wide_measurements": affected_orders,
            "interpretation": "Suspect QRS boundaries cannot establish wide-complex morphology; compare usable leads, P/PR, and the patient's reference."}


def assignment_evidence_gaps(assignments: list[dict], buckets: dict[str, LeafBucket],
                             evidence: dict[str, dict], chart_by_bucket: dict[str, dict],
                             unavailable_buckets: set[str] | None = None) -> list[str]:
    """Require unresolved large buckets to use available evidence before broadcast."""
    missing_by_bucket = missing_assignment_evidence(assignments, buckets, evidence,
                                                     chart_by_bucket, unavailable_buckets)
    return [f"{bid}: {len(buckets[bid].beat_orders)} beats would become U without reviewing "
            + " and ".join(missing) + "; inspect or measure before assigning U"
            for bid, missing in missing_by_bucket.items()]


def missing_assignment_evidence(assignments: list[dict], buckets: dict[str, LeafBucket],
                                evidence: dict[str, dict], chart_by_bucket: dict[str, dict],
                                unavailable_buckets: set[str] | None = None) -> dict[str, list[str]]:
    """Identify only the rows needing more evidence; other rows can be committed."""
    reviewed = {item.get("bucket_id") for item in evidence.values() if item.get("ok")}
    missing_by_bucket = {}
    for item in assignments:
        bid = item["bucket_id"]
        if bid in (unavailable_buckets or set()):
            continue
        bucket = buckets[bid]
        if item["symbol"] == "U" and len(bucket.beat_orders) >= 16:
            missing = []
            if bid not in chart_by_bucket:
                missing.append("RR chart")
            if bid not in reviewed:
                missing.append("FeatureDB")
            if missing:
                missing_by_bucket[bid] = missing
    return missing_by_bucket


def stalled_bucket_id(unresolved: list[str], buckets: dict[str, LeafBucket],
                      last_action: dict | None) -> str:
    """Confine a no-progress fallback to one attempted bucket, favoring fewer beats."""
    action = last_action or {}
    targeted = {str(action.get("bucket_id") or "")}
    targeted.update(str(item.get("bucket_id") or "") for item in action.get("assignments") or []
                    if isinstance(item, dict))
    targeted.update(str(item.get("bucket_id") or "") for item in action.get("requests") or []
                    if isinstance(item, dict))
    candidates = [bid for bid in unresolved if bid in targeted] or unresolved
    return min(candidates, key=lambda bid: len(buckets[bid].beat_orders))


def compact_classification_evidence(evidence: dict[str, dict]) -> dict[str, dict]:
    """Keep the newest successful measurement per bucket in the repeated LLM state."""
    by_bucket: dict[str, dict] = {}
    for item in evidence.values():
        bid = item.get("bucket_id")
        if bid and item.get("ok"):
            by_bucket[str(bid)] = item
    return by_bucket


def audit_early_origin(tools: "TrendLeafTools", assignments: list[dict],
                       trace: list[dict], phase: str,
                       template_reviewed: set[str] | None = None) -> list[dict]:
    """Record the measured origin beside an Agent's S/V choice; do not veto it."""
    for item in assignments:
        bid = item["bucket_id"]
        bucket = tools.buckets[bid]
        if bucket.candidate_group != "early_timing_candidate" or item["symbol"] not in {"S", "V"}:
            continue
        measurement = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
        rule = measurement.get("origin_resolution_if_early") if measurement.get("ok") else None
        trace.append({"source": "origin_audit", "phase": phase, "bucket_id": bid,
                      "agent_symbol": item["symbol"],
                      "rule_symbol": rule.get("symbol") if rule else None,
                      "reason": (rule.get("reason") if rule else
                                 f"FeatureDB unavailable: {measurement.get('error') or 'no usable result'}"),
                      "template_reviewed": bid in (template_reviewed or set()),
                      "artifact_id": measurement.get("artifact_id")})
    return assignments


def prepare_provisional_n_reference(tools: "TrendLeafTools", assignments: list[dict],
                                    trace: list[dict]) -> str | None:
    """Expose the Agent's same-round N decision to origin tools before commit."""
    candidates = [tools.buckets[item["bucket_id"]] for item in assignments
                  if item.get("symbol") == "N" and item.get("bucket_id") in tools.buckets]
    if not candidates:
        return None
    reference = max(candidates, key=lambda bucket: len(bucket.beat_orders))
    if reference.candidate_group != "N":
        reference.candidate_group = "N"
        for order in reference.beat_orders:
            tools.candidate_group_by_order[order] = "N"
    # Earlier on-demand requests may have cached "normal reference unavailable".
    # The fused template and single-beat measurements remain cached separately.
    if getattr(tools, "provisional_n_reference_id", None) != reference.bucket_id:
        tools.featuredb_by_request.clear()
        tools.provisional_n_reference_id = reference.bucket_id
        trace.append({"source": "local_preparation", "phase": "origin_reference",
                      "bucket_id": reference.bucket_id, "beat_count": len(reference.beat_orders)})
    return reference.bucket_id


def compact_peak_integrity(result: dict | None) -> dict | None:
    if not result:
        return None
    return {key: result.get(key) for key in
            ("status", "assessed_count", "suspected_extra_r_orders", "interpretation")}


def reconcile_peak_integrity_assignments(assignments: list[dict],
                                         buckets: dict[str, LeafBucket],
                                         charts: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """Keep a mostly suspect detection bucket out of cardiac beat classes."""
    result = []
    changed = []
    for item in assignments:
        bid = item["bucket_id"]
        integrity = (charts.get(bid) or {}).get("payload", {}).get("peak_integrity") or {}
        suspects = set(map(int, integrity.get("suspected_extra_r_orders", [])))
        members = set(map(int, buckets[bid].beat_orders))
        strong = (bool(members) and len(suspects & members) >= min(3, len(members))
                  and len(suspects & members) / len(members) >= .75)
        if strong and item["symbol"] != "U":
            result.append({"bucket_id": bid, "symbol": "U",
                           "reason": "U: most members have possible extra R detections; cardiac class unverified"})
            changed.append(bid)
        else:
            result.append(item)
    return result, changed


def partition_overflow_templates(profiles: list[dict], beat_orders: list[int],
                                 *, max_remainder_beats: int = 256) -> tuple[list[tuple[int, list[int]]], list[int]]:
    """Expose substantial source templates; leave only a small heterogeneous tail."""
    owned = set(map(int, beat_orders))
    parts = []
    for profile in profiles:
        selected = sorted(owned.intersection(map(int, profile["beat_orders"])))
        if selected:
            parts.append((int(profile["template_id"]), selected))
    parts.sort(key=lambda item: (-len(item[1]), item[0]))
    covered = [order for _, orders in parts for order in orders]
    if len(covered) != len(owned) or set(covered) != owned:
        raise ValueError("Overflow source templates must cover every parent beat exactly once")
    exposed = []
    remaining = set(owned)
    for template_id, orders in parts:
        if len(remaining) <= max_remainder_beats:
            break
        exposed.append((template_id, orders))
        remaining.difference_update(orders)
    return exposed, sorted(remaining)


class ReplayTrendProvider:
    """Rebuild a saved staged run locally, then pay only for its next LLM decision."""

    def __init__(self, live_provider, trace: dict, *, node_id: str, beat_count: int) -> None:
        if (trace.get("schema") != "holter_reader_trend_trace_v1"
                or trace.get("node_id") != node_id):
            raise ValueError("Replay trace is not from this LocalRR trend node")
        if int((trace.get("bucket_state") or {}).get("total_beats") or -1) != beat_count:
            raise ValueError("Replay trace beat count differs from this leaf")
        self.live_provider = live_provider
        self.actions = [item for item in trace.get("trace", []) if item.get("source") == "llm"
                        and item.get("action", {}).get("action") != "budget_stop"]
        if not self.actions:
            raise ValueError("Replay trace contains no completed LLM decisions")
        self.next_replay = 0
        self.usage_log = live_provider.usage_log

    @property
    def replayed_decision_count(self) -> int:
        return self.next_replay

    def decide(self, *, instructions: str, state: dict, image_path: str | None = None) -> dict:
        if self.next_replay < len(self.actions):
            item = self.actions[self.next_replay]
            if item.get("phase") != state.get("phase") or state.get("node_id") is None:
                raise RuntimeError("Replay phase differs from the saved decision trace")
            if (item.get("phase") == "timing" and item.get("bucket_id")
                    and item["bucket_id"] != (state.get("current_bucket") or {}).get("bucket_id")):
                raise RuntimeError("Replay timing bucket differs from the saved decision trace")
            if state.get("phase") == "timing" and any(
                    row.get("timing") in {"early", "mixed"} and "rr_pattern" not in row
                    for row in item["action"].get("decisions") or [] if isinstance(row, dict)):
                # Earlier traces expressed prematurity without the visual distinction.
                self.actions = self.actions[:self.next_replay]
                return self.live_provider.decide(instructions=instructions, state=state, image_path=image_path)
            self.next_replay += 1
            return deepcopy(item["action"])
        return self.live_provider.decide(instructions=instructions, state=state, image_path=image_path)


class TrendLeafTools(LeafTools):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.overview_seen = False
        self.overview_by_bucket: dict[str, dict] = {}
        self.overview_artifact_id: str | None = None
        self.chart_by_bucket: dict[str, dict] = {}
        self.trend_splits: list[dict] = []
        self.featuredb_by_request: dict[str, dict] = {}
        self._fused_template_by_bucket: dict[str, dict] = {}
        self._member_distribution_by_bucket: dict[str, dict] = {}
        self._origin_waveforms: dict[int, dict[str, np.ndarray]] = {}
        self._origin_reader: RecordingReader | None = None

    def _origin_waveform(self, order: int) -> dict[str, np.ndarray]:
        """Read one short, R-aligned QRS strip per lead for N comparison."""
        if order in self._origin_waveforms:
            return self._origin_waveforms[order]
        if self._origin_reader is None:
            self._origin_reader = open_recording(self.edf_path)
        row = self.leaf.loc[self.leaf["beat_order"] == order].iloc[0]
        center = float(row["r_peak_ms"])
        start, end = int(center) - 550, int(center) + 550
        grid = np.arange(-80.0, 141.0, 5.0)
        strips: dict[str, np.ndarray] = {}
        for alias, channel in self.lead_map.items():
            window = self._origin_reader.read_window(start, end, labels=[channel])[0]
            if window.values.size < 100:
                continue
            filtered = _bandpass(window.values, window.fs_hz)
            time_ms = np.arange(len(filtered)) * 1000.0 / window.fs_hz + start - center
            strip = np.interp(grid, time_ms, filtered)
            strip -= float(np.mean(strip))
            norm = float(np.linalg.norm(strip))
            if norm > 1e-9:
                strips[alias] = strip / norm
        self._origin_waveforms[order] = strips
        return strips

    def _normal_morphology_similarity(self, members: list[dict], *,
                                      target_bucket_id: str | None = None) -> dict:
        reference_source = "assigned_N"
        normal_orders = sorted(int(order) for bucket in self.buckets.values()
                               if bucket.candidate_group == "N" or bucket.symbol == "N"
                               for order in bucket.beat_orders)
        if not normal_orders:
            candidates = (bucket for bucket in self.buckets.values()
                          if bucket.bucket_id != target_bucket_id
                          and bucket.candidate_group != "early_timing_candidate"
                          and bucket.symbol not in {"S", "V", "Af", "Se", "Ve"}
                          and len(bucket.beat_orders) >= 50
                          and len(bucket.beat_orders) >= 0.25 * len(self.leaf))
            dominant = max(candidates, key=lambda bucket: len(bucket.beat_orders), default=None)
            if dominant is not None:
                normal_orders = sorted(int(order) for order in dominant.beat_orders)
                reference_source = "dominant_template_candidate"
        if not normal_orders or self.edf_path is None:
            return {"status": "unavailable", "members": []}
        reference = np.asarray(normal_orders)
        result = []
        for member in members:
            order = int(member["beat_order"])
            index = int(np.searchsorted(reference, order))
            candidates = [int(item) for item in reference[max(0, index - 2):min(len(reference), index + 2)]
                          if int(item) != order]
            if not len(candidates):
                continue
            normal_order = int(min(candidates, key=lambda item: abs(item - order)))
            target, normal = self._origin_waveform(order), self._origin_waveform(normal_order)
            by_lead = {alias: round(float(np.dot(target[alias], normal[alias])), 4)
                       for alias in target.keys() & normal.keys()}
            if by_lead:
                result.append({"beat_order": order, "normal_beat_order": normal_order,
                               "by_lead": by_lead,
                               "min_lead_correlation": round(min(by_lead.values()), 4)})
        return {"status": "measured" if result else "unavailable",
                "method": "R-aligned 0.5-40 Hz QRS correlation against nearest reference beat",
                "reference_source": reference_source,
                "members": result}

    def _fused_bucket_featuredb(self, bucket_id: str, rows: pd.DataFrame) -> dict:
        """Measure the whole bucket's physical-scale median, once per lead."""
        if bucket_id in self._fused_template_by_bucket:
            return self._fused_template_by_bucket[bucket_id]
        if self.edf_path is None:
            result = {"status": "unavailable", "reason": "EDF path unavailable", "leads": {}}
        else:
            leads = {}
            for alias, channel in self.lead_map.items():
                measured = extract_bucket_template(
                    self.edf_path, rows, channel=channel,
                    max_template_beats=len(rows), max_member_checks=0)
                template = measured.get("template_measurement") or {}
                quality = template.get("boundary_quality") or {}
                lead = {
                    "status": measured.get("status"),
                    "qrs_ms": (template.get("QRS") or {}).get("QRSDuration"),
                    "p": template.get("P"), "pr": template.get("PR"),
                    "boundary_quality_status": quality.get("status"),
                    "boundary_quality_flags": quality.get("flags") or [],
                    "onset_relative_r_ms": quality.get("onset_relative_r_ms"),
                    "eligible_beat_count": measured.get("eligible_beat_count"),
                    "aligned_beat_count": measured.get("aligned_beat_count"),
                    "template_morphology_correlation_median": measured.get("template_morphology_correlation_median"),
                }
                recovery = recover_lead_qrs_if_needed(
                    self.edf_path, rows, channel=channel, dwt_lead_info=lead)
                if recovery["recovered"]:
                    lead.update({
                        "dwt_qrs_ms": lead["qrs_ms"],
                        "dwt_boundary_quality_status": lead["boundary_quality_status"],
                        "qrs_ms": recovery["qrs_ms"],
                        "boundary_quality_status": "usable",
                        "qrs_measurement_method": recovery["method"],
                        "envelope_recovery": recovery,
                    })
                leads[alias] = lead
            result = {"status": "measured", "method": "full-bucket R-aligned median",
                      "bucket_beat_count": len(rows), "leads": leads}
        self._fused_template_by_bucket[bucket_id] = result
        return result

    def _member_distribution_featuredb(self, bucket_id: str, rows: pd.DataFrame) -> dict:
        """Review template width using individual members across the same bucket."""
        if bucket_id in self._member_distribution_by_bucket:
            return self._member_distribution_by_bucket[bucket_id]
        leads = {}
        fused_leads = (self._fused_template_by_bucket.get(bucket_id) or {}).get("leads") or {}
        if self.edf_path is not None:
            for alias, channel in self.lead_map.items():
                fused = fused_leads.get(alias) or {}
                recovery = fused.get("envelope_recovery") or {}
                if recovery.get("recovered"):
                    leads[alias] = {
                        **recovery["single_beat_profile"],
                        "selected_beat_count": fused.get("eligible_beat_count"),
                        "aligned_beat_count": fused.get("aligned_beat_count"),
                        "status": "ok",
                    }
                    continue
                try:
                    measured = extract_bucket_template(
                        self.edf_path, rows, channel=channel,
                        max_template_beats=len(rows), max_member_checks=min(128, len(rows)))
                    leads[alias] = {
                        **member_width_profile(measured),
                        "selected_beat_count": measured.get("selected_beat_count"),
                        "aligned_beat_count": measured.get("aligned_beat_count"),
                        "status": measured.get("status"),
                    }
                except Exception as exc:
                    leads[alias] = {"status": "unavailable",
                                    "reason": f"{type(exc).__name__}: {exc}"}
        result = {"status": "measured" if leads else "unavailable",
                  "method": "full-bucket template; up to 128 dispersed single-beat checks per lead",
                  "leads": leads}
        self._member_distribution_by_bucket[bucket_id] = result
        return result

    def _origin_timing_context(self, bucket_id: str, rows: pd.DataFrame) -> dict:
        """Compare an already-early bucket with a stable non-early reference."""
        candidates = sorted((bucket for bucket in self.buckets.values()
                             if bucket.bucket_id != bucket_id
                             and bucket.candidate_group in {"timing_other", "N"}
                             and len(bucket.beat_orders) >= 100),
                            key=lambda item: -len(item.beat_orders))
        reference_id = None
        reference_rr = None
        for candidate in candidates:
            candidate_rows = self.leaf[self.leaf["beat_order"].isin(candidate.beat_orders)]
            rr = pd.to_numeric(candidate_rows["rr_prev_ms"], errors="coerce")
            rr = rr[np.isfinite(rr) & (rr > 0)]
            if len(rr) < 100:
                continue
            median = float(rr.median())
            if median > 0 and float(rr.quantile(.75) - rr.quantile(.25)) <= .25 * median:
                reference_id, reference_rr = candidate.bucket_id, median
                break
        prev = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
        following = pd.to_numeric(rows["rr_next_ms"], errors="coerce")
        valid = np.isfinite(prev) & np.isfinite(following) & (prev > 0) & (following > 0)
        if reference_rr is None or not valid.any():
            return {"status": "unavailable", "reason": "stable non-early RR reference unavailable"}
        return {"status": "measured", "reference_bucket_id": reference_id,
                "reference_rr_median_ms": round(reference_rr, 1),
                "rr_prev_median_ms": round(float(prev[valid].median()), 1),
                "rr_next_median_ms": round(float(following[valid].median()), 1)}

    def agent_state(self) -> dict:
        """Persistent, bounded worklist and evidence index for every LLM turn."""
        buckets = []
        for bucket in sorted(self.buckets.values(), key=lambda item: -len(item.beat_orders)):
            bid = bucket.bucket_id
            chart = self.chart_by_bucket.get(bid)
            chart_result = chart["payload"] if chart else None
            buckets.append({
                "bucket_id": bid, "beat_count": len(bucket.beat_orders),
                "template_id": bucket.features.get("template_id"),
                "candidate_group": bucket.candidate_group,
                "assigned_symbol": bucket.symbol if all(order in self.assignments for order in bucket.beat_orders) else None,
                "rr_chart_seen": chart is not None,
                "rr_chart_summary": ({"rr_quantiles_ms": chart_result["rr_quantiles_ms"],
                    "gaps": chart_result["gaps_at_least_30_ms"][:5],
                    "low_rr_members": chart_result["low_rr_members"][:24]}
                    if chart_result else None),
                "featuredb_seen": any(item.get("bucket_id") == bid for item in self.featuredb_by_request.values()),
                "featuredb_width_summaries": [
                    {"member_width_summary": item.get("member_width_summary"),
                     "normal_reference_width_summary": item.get("normal_reference_width_summary")}
                    for item in self.featuredb_by_request.values() if item.get("bucket_id") == bid][-1:],
            })
        return {"overview_seen": self.overview_seen,
                "assigned_count": len(self.assignments), "total_beats": len(self.leaf),
                "buckets": buckets, "splits": self.trend_splits[-4:]}

    def handle(self, tool_name: str, args: dict) -> dict:
        try:
            if tool_name == "build_morphology_buckets":
                return self._build_morphology_buckets()
            if tool_name == "get_leaf_rr_overview":
                return self._get_leaf_rr_overview()
            if tool_name == "get_bucket_rr_trend":
                return self._get_bucket_rr_trend(args)
            if tool_name == "split_bucket_by_rr_evidence":
                return self._split_bucket_by_rr_evidence(args)
            if tool_name in {"classify_template_rr", "detect_early_escape", "cluster_leaf_buckets"}:
                return {"ok": False, "tool": tool_name,
                        "error": "LocalRR trend mode does not use preprocessing RR early labels"}
            if tool_name == "assign_bucket_labels" and not self.overview_seen:
                return {"ok": False, "tool": tool_name,
                        "error": "Inspect the leaf RR overview before assigning buckets"}
            if tool_name == "assign_bucket_labels":
                assignments = args.get("assignments")
                if not isinstance(assignments, list) or not assignments:
                    raise ValueError("assignments must be a nonempty list")
                ids = [str(item.get("bucket_id") or "") for item in assignments
                       if isinstance(item, dict)]
                if len(ids) != len(assignments) or len(set(ids)) != len(ids):
                    raise ValueError("assignments need distinct bucket IDs")
                for item in assignments:
                    self._bucket(str(item["bucket_id"]))
                    if item.get("symbol") not in {"N", "S", "V", "Af", "Se", "Ve", "U"}:
                        raise ValueError("invalid leaf symbol")
                    if not str(item.get("reason") or "").strip():
                        raise ValueError("assignment reason is required")
            if tool_name == "get_bucket_featuredb":
                # LLMs sometimes use positions within a bucket (1, 2, ...) where
                # the tool expects global beat_order values. Keep the request
                # useful by taking the tool's representative sample instead.
                requested_orders = args.get("beat_orders")
                selection_fallback = None
                if isinstance(requested_orders, list) and requested_orders:
                    members = set(map(int, self._bucket(str(args.get("bucket_id"))).beat_orders))
                    try:
                        requested = list(map(int, requested_orders))
                    except (TypeError, ValueError):
                        requested = []
                    if not requested or len(requested) > 16 or not set(requested) <= members:
                        selection_fallback = {
                            "reason": "requested beat_orders are not 1–16 global members of this bucket",
                            "requested_beat_orders": requested_orders,
                            "method": "representative_sample",
                        }
                        args = {**args, "beat_orders": None}
                request_key = json.dumps([args.get("bucket_id"), args.get("beat_orders")], sort_keys=True)
                if request_key in self.featuredb_by_request:
                    cached = self.featuredb_by_request[request_key]
                    became_early = (self.buckets[args["bucket_id"]].candidate_group == "early_timing_candidate"
                                    and (cached.get("fused_template") or {}).get("status") == "not_needed")
                    if not became_early:
                        return {**cached, "reused": True,
                                "message": "This exact FeatureDB request was already measured; use the existing evidence or select different members.",
                                **({"selection_fallback": selection_fallback} if selection_fallback else {})}
                full = super().handle(tool_name, args)
                if not full.get("ok"):
                    return full
                def slim_members(items: list[dict]) -> list[dict]:
                    return [{"beat_order": item["beat_order"], "rr_prev_ms": item["rr_prev_ms"],
                             "leads": {alias: {key: lead.get(key) for key in ("P", "PR", "QRS")
                                                if key in lead} | {
                                                "boundary_quality_status": (lead.get("boundary_quality") or {}).get("status")}
                                       for alias, lead in item["leads"].items()}}
                            for item in items]
                def lead_summary(items: list[dict]) -> dict:
                    result = {}
                    for alias in self.lead_map:
                        p_values = [str((item["leads"].get(alias, {}).get("P") or {}).get("exist"))
                                    for item in items]
                        pr_values = [(item["leads"].get(alias, {}).get("PR") or {}).get("interval")
                                     for item in items]
                        pr_numbers = [float(value) for value in pr_values
                                      if isinstance(value, (int, float)) and np.isfinite(value)]
                        result[alias] = {"p_exist_counts": dict(Counter(p_values)),
                                         "pr_median_ms": round(float(np.median(pr_numbers)), 1)
                                         if pr_numbers else None}
                    return result
                compact = {key: value for key, value in full.items()
                        if key not in {"members", "normal_reference"}} | {
                        "member_p_pr_summary": lead_summary(full["members"]),
                        "member_qrs_boundary_quality": featuredb_quality_summary(full["members"]),
                        "normal_reference_qrs_boundary_quality": featuredb_quality_summary(full["normal_reference"]),
                        "members": slim_members(full["members"] if len(self.buckets[args["bucket_id"]].beat_orders) <= 8
                                                else full["members"][:2]),
                        "normal_reference": slim_members(full["normal_reference"][:2])}
                width_members = [member_qrs_status(item) for item in full["members"]]
                try:
                    normal_similarity = self._normal_morphology_similarity(
                        full["members"], target_bucket_id=args["bucket_id"])
                except Exception as exc:
                    normal_similarity = {"status": "unavailable", "members": [],
                                         "reason": f"{type(exc).__name__}: {exc}"}
                coherent = self.buckets[args["bucket_id"]].features.get("template_id") is not None
                compact["member_qrs_status"] = width_members
                compact["normal_morphology_similarity"] = normal_similarity
                bucket_rows = self.leaf[self.leaf["beat_order"].isin(self.buckets[args["bucket_id"]].beat_orders)]
                fused_template = (self._fused_bucket_featuredb(args["bucket_id"], bucket_rows)
                                  if self.buckets[args["bucket_id"]].candidate_group == "early_timing_candidate"
                                  else {"status": "not_needed", "leads": {}})
                compact["fused_template"] = fused_template
                wide_template = any(
                    lead.get("boundary_quality_status") == "usable"
                    and isinstance(lead.get("qrs_ms"), (int, float))
                    and lead["qrs_ms"] >= 120
                    for lead in fused_template.get("leads", {}).values())
                review_members = (self.buckets[args["bucket_id"]].candidate_group == "early_timing_candidate"
                                  and len(bucket_rows) >= 100 and wide_template)
                distribution = (self._member_distribution_featuredb(args["bucket_id"], bucket_rows)
                                if review_members else {"status": "not_needed", "leads": {}})
                timing_context = (self._origin_timing_context(args["bucket_id"], bucket_rows)
                                  if review_members else {"status": "not_needed"})
                compact["member_width_distribution"] = distribution
                compact["origin_timing_context"] = timing_context
                compact["origin_resolution_if_early"] = resolve_bucket_origin(
                    width_members, normal_similarity, fused_template=fused_template,
                    member_distribution=distribution, timing_context=timing_context,
                    morphology_consistent=coherent,
                    normal_reference_members=[member_qrs_status(item)
                                              for item in full["normal_reference"]])
                rr_all = pd.to_numeric(bucket_rows["rr_prev_ms"], errors="coerce")
                rr_all = rr_all[np.isfinite(rr_all) & (rr_all > 0)]
                rr_measured = [float(item["rr_prev_ms"]) for item in full["members"]]
                compact["rr_coverage"] = {
                    "bucket_rr_range_ms": [round(float(rr_all.min()), 1), round(float(rr_all.max()), 1)] if len(rr_all) else None,
                    "measured_rr_range_ms": [round(min(rr_measured), 1), round(max(rr_measured), 1)] if rr_measured else None,
                    "measured_count": len(rr_measured), "bucket_count": len(self.buckets[args["bucket_id"]].beat_orders),
                    "interpretation": "FeatureDB samples need not represent every RR subgroup; use the RR chart to refine a mixed bucket."}
                self.featuredb_by_request[request_key] = compact
                return {**compact, **({"selection_fallback": selection_fallback}
                                    if selection_fallback else {})}
            if tool_name == "finalize_leaf_labels":
                if not self.overview_seen:
                    raise ValueError("RR overview was not inspected")
                unassigned = {int(order) for bucket in self.buckets.values()
                              for order in bucket.beat_orders} - set(self.assignments)
                if unassigned:
                    raise ValueError(f"Assign every bucket before finalize; {len(unassigned)} beats remain")
            return super().handle(tool_name, args)
        except SuspectedExtraR as exc:
            return {"ok": False, "tool": tool_name, "error_code": "suspected_extra_r",
                    "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "tool": tool_name,
                    "error": f"{type(exc).__name__}: {exc}"}

    def _build_morphology_buckets(self) -> dict:
        if not self.template_profiles and self._valid_beat_orders():
            raise ValueError("Call build_morphology_templates first")
        if self.buckets:
            raise ValueError("Morphology buckets already exist")
        profiles = sorted(self.template_profiles.values(),
                          key=lambda item: (-int(item["beat_count"]), int(item["template_id"])))
        # Match the old Leaf top-template/overflow scale, without RR labels.
        for profile in profiles[:12]:
            tid = int(profile["template_id"])
            orders = sorted(map(int, profile["beat_orders"]))
            bid = f"{self.node.node_id}__local_rr_morph_{tid:04d}"
            self.buckets[bid] = LeafBucket(bid, "morphology_unreviewed", orders,
                features={**self._bucket_features(orders), "template_id": tid,
                          "bucket_method": "local_rr_morphology_only",
                          "template_similarity_median": profile.get("morphology_similarity_median"),
                          "review_required": True})
            for order in orders:
                self.candidate_group_by_order[order] = "morphology_unreviewed"
        if len(profiles) > 12:
            orders = sorted(int(order) for profile in profiles[12:] for order in profile["beat_orders"])
            bid = f"{self.node.node_id}__local_rr_morph_overflow"
            self.buckets[bid] = LeafBucket(bid, "morphology_overflow", orders,
                features={**self._bucket_features(orders), "bucket_method": "local_rr_morphology_overflow",
                          "template_count": len(profiles) - 12, "review_required": True})
            for order in orders:
                self.candidate_group_by_order[order] = "morphology_overflow"
        owned = [order for bucket in self.buckets.values() for order in bucket.beat_orders]
        # Morphology templates only include beats that passed preprocessing.
        all_orders = set(self.leaf["beat_order"].astype(int))
        unassigned = sorted(all_orders - set(owned))
        if unassigned:
            bid = f"{self.node.node_id}__local_rr_invalid_beats"
            self.buckets[bid] = LeafBucket(bid, "invalid_preprocess_beats", unassigned,
                features={**self._bucket_features(unassigned), "bucket_method": "invalid_preprocess_beats",
                          "review_required": False})
            for order in unassigned:
                self.candidate_group_by_order[order] = "invalid_preprocess_beats"
            owned = [order for bucket in self.buckets.values() for order in bucket.beat_orders]
        if len(owned) != len(self.leaf) or len(all_orders) != len(owned) or set(owned) != all_orders:
            raise RuntimeError("Morphology buckets do not cover each leaf beat exactly once")
        payload = {"ok": True, "tool": "build_morphology_buckets",
                   "created_bucket_count": len(self.buckets), "template_count": len(profiles),
                   "partition_is_disjoint": True,
                   "buckets": [self._bucket_summary(bucket) for bucket in self.buckets.values()],
                   "note": "No RR early/escape threshold or class was computed"}
        artifact = self.store.write_json("leaf_tool_output", payload,
            self._tool_path("local_rr_morphology_buckets.json"), node_id=self.node.node_id)
        self._record_action("build_morphology_buckets", artifact["artifact_id"])
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def expand_overflow_templates(self, bucket_id: str, *, max_remainder_beats: int = 0,
                                  max_expanded_templates: int | None = None,
                                  min_template_beats: int = 1) -> dict:
        """Expose largest disjoint templates, optionally pooling the rest for one review."""
        if max_expanded_templates is not None and max_expanded_templates < 1:
            raise ValueError("max_expanded_templates must be positive or None")
        if min_template_beats < 1:
            raise ValueError("min_template_beats must be positive")
        consolidate = max_expanded_templates is not None or min_template_beats > 1
        parent = self._bucket(bucket_id)
        if (parent.features.get("bucket_method") not in ("overflow", "local_rr_morphology_overflow")
                and not parent.bucket_id.endswith("__local_rr_morph_overflow")):
            raise ValueError("Only a LocalRR morphology overflow bucket can be expanded")
        if any(order in self.assignments for order in parent.beat_orders):
            raise ValueError("Expand overflow before assigning any parent member")
        exposed, remainder = partition_overflow_templates(
            list(self.template_profiles.values()), parent.beat_orders,
            max_remainder_beats=max_remainder_beats)
        if consolidate:
            # The partition is already checked for exact coverage and sorted by
            # descending size, breaking ties by template ID. Pool only a suffix.
            eligible = sum(len(orders) >= min_template_beats for _, orders in exposed)
            keep = eligible or len(exposed)
            if max_expanded_templates is not None:
                keep = min(keep, max_expanded_templates)
            remainder.extend(order for _, orders in exposed[keep:] for order in orders)
            remainder.sort()
            exposed = exposed[:keep]
        child_ids = []
        for template_id, orders in exposed:
            profile = self.template_profiles[template_id]
            bid = f"{bucket_id}__template_{template_id:04d}"
            self.buckets[bid] = LeafBucket(bid, parent.candidate_group, orders,
                features={**self._bucket_features(orders),
                          "bucket_method": "local_rr_overflow_source_template",
                          "template_id": template_id,
                          "template_similarity_median": profile.get("morphology_similarity_median"),
                          "parent_bucket_id": bucket_id, "review_required": True})
            child_ids.append(bid)
        if remainder:
            bid = f"{bucket_id}__tail" if consolidate else f"{bucket_id}__small_remainder"
            self.buckets[bid] = LeafBucket(bid, parent.candidate_group, remainder,
                features={**self._bucket_features(remainder),
                          "bucket_method": ("overflow_tail" if consolidate
                                            else "local_rr_overflow_small_remainder"),
                          "parent_bucket_id": bucket_id, "review_required": True})
            child_ids.append(bid)
        del self.buckets[bucket_id]
        for bid in child_ids:
            for order in self.buckets[bid].beat_orders:
                self.candidate_group_by_order[int(order)] = self.buckets[bid].candidate_group
        owned = [int(order) for bucket in self.buckets.values() for order in bucket.beat_orders]
        if len(owned) != len(self.leaf) or len(set(owned)) != len(owned):
            raise RuntimeError("Overflow expansion lost or duplicated a beat")
        result = {"ok": True, "tool": "expand_overflow_templates",
                  "parent_bucket_id": bucket_id, "parent_beat_count": len(parent.beat_orders),
                  "exposed_template_count": len(exposed),
                  "small_remainder_beat_count": len(remainder),
                  "child_bucket_ids": child_ids,
                  "child_counts": {bid: len(self.buckets[bid].beat_orders) for bid in child_ids}}
        artifact = self.store.write_json("leaf_tool_output", result,
            self._tool_path(f"local_rr_overflow_expand_{hashlib.sha256(bucket_id.encode()).hexdigest()[:8]}.json"),
            node_id=self.node.node_id)
        self._record_action("expand_overflow_templates", artifact["artifact_id"],
                            parameters={"bucket_id": bucket_id, "max_remainder_beats": max_remainder_beats,
                                        "max_expanded_templates": max_expanded_templates,
                                        "min_template_beats": min_template_beats})
        return {**result, "artifact_id": artifact["artifact_id"]}

    def _overview_rows(self):
        """Compute membership-dependent timing statistics independently of plotting."""
        sequence = [int(order) for order in self.leaf.sort_values("beat_order")["beat_order"]]
        positions = {order: index for index, order in enumerate(sequence)}
        dominant_bucket = max(self.buckets.values(), key=lambda item: len(item.beat_orders))
        dominant_orders = set(map(int, dominant_bucket.beat_orders))
        dominant_rows = self.leaf[self.leaf["beat_order"].isin(dominant_orders)]
        for bucket in sorted(self.buckets.values(), key=lambda item: -len(item.beat_orders)):
            rows = self.leaf[self.leaf["beat_order"].isin(bucket.beat_orders)]
            rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
            valid = rr[np.isfinite(rr) & (rr > 0)].astype(float)
            low_tail_gaps = low_tail_gaps_from_rr(valid.to_numpy(float))
            ranked = rows.assign(_rr=pd.to_numeric(rows["rr_prev_ms"], errors="coerce"))
            ranked = ranked[np.isfinite(ranked["_rr"]) & (ranked["_rr"] > 0)].sort_values("_rr")
            member_positions = sorted(positions[int(order)] for order in bucket.beat_orders)
            run_lengths: list[int] = []
            previous_position = -1
            for position in member_positions:
                if run_lengths and position == previous_position + 1:
                    run_lengths[-1] += 1
                else:
                    run_lengths.append(1)
                previous_position = position
            adjacent_to_dominant = sum(
                1 for position in member_positions
                if ((position > 0 and sequence[position - 1] in dominant_orders)
                    or (position + 1 < len(sequence) and sequence[position + 1] in dominant_orders)))
            yield bucket, rows, {"bucket_id": bucket.bucket_id,
                              "template_id": bucket.features.get("template_id"),
                              "beat_count": len(rows),
                              "dominant_reference_bucket_id": dominant_bucket.bucket_id,
                              "context_reference_gap_ms": (
                                  reference_gap(rr, dominant_rows["rr_prev_ms"])
                                  if bucket.bucket_id != dominant_bucket.bucket_id else None),
                              "rr_quantiles_ms": ({str(q): round(float(np.percentile(valid, q)), 1)
                                                   for q in (0, 10, 50, 90, 100)} if len(valid) else {}),
                              "low_rr_members": [{"beat_order": int(row["beat_order"]),
                                                  "timestamp": str(row["r_timestamp"]),
                                                  "rr_prev_ms": round(float(row["_rr"]), 1)}
                                                 for _, row in ranked.head(24).iterrows()],
                              "low_rr_members_truncated": len(ranked) > 24,
                              "low_tail_gaps_ms": low_tail_gaps,
                              "max_consecutive_same_bucket_beats": max(run_lengths) if run_lengths else 0,
                              "consecutive_run_count": len(run_lengths),
                              "adjacent_to_dominant_template_fraction": round(
                                  adjacent_to_dominant / len(member_positions), 3) if member_positions else 0,
                              "template_similarity_median": bucket.features.get("template_similarity_median")}

    def _get_leaf_rr_overview(self) -> dict:
        if not self.buckets:
            raise ValueError("Build morphology buckets first")
        # Keep earlier observations reproducible when the adaptive partition changes.
        name = "local_rr_leaf_rr_overview"
        if self.overview_seen:
            name += "_" + hashlib.sha256(json.dumps(list(self.buckets)).encode()).hexdigest()[:12]
        path = self.store.figure_path(self.node.node_id, f"{name}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(14, 5), dpi=150)
        summaries = []
        colors = plt.get_cmap("tab20")
        ax.scatter(pd.to_datetime(self.leaf["r_timestamp"]),
                   pd.to_numeric(self.leaf["rr_prev_ms"], errors="coerce").clip(0, 2000),
                   s=2, alpha=.18, color="#8c98a6", edgecolors="none",
                   label=f"All beats ({len(self.leaf)})")
        for index, (bucket, rows, summary) in enumerate(self._overview_rows()):
            summaries.append(summary)
            if len(rows) > 2500:
                shown = rows.iloc[np.linspace(0, len(rows) - 1, 2500, dtype=int)]
            else:
                shown = rows
            ax.scatter(pd.to_datetime(shown["r_timestamp"]),
                       pd.to_numeric(shown["rr_prev_ms"], errors="coerce").clip(0, 2000),
                       s=4, alpha=.55, color=colors(index % 20),
                       label=f"T{bucket.features.get('template_id', 'other')} ({len(rows)})")
        ax.set(xlabel="Time", ylabel="Previous RR (ms)", ylim=(0, 2000),
               title="Leaf RR trend by morphology template (no early labels)")
        ax.grid(alpha=.2)
        ax.legend(fontsize=6, ncol=3, loc="upper right")
        fig.autofmt_xdate(rotation=30)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        payload = {"ok": True, "tool": "get_leaf_rr_overview", "bucket_count": len(self.buckets),
                   "beat_count": len(self.leaf), "buckets": summaries, "image_path": str(path),
                   "reading_note": RR_VISUAL_RULE}
        artifact = self.store.write_json("leaf_tool_output", payload,
            self._tool_path(f"{name}.json"), node_id=self.node.node_id)
        self._record_action("get_leaf_rr_overview", artifact["artifact_id"])
        self.overview_seen = True
        self.overview_by_bucket = {item["bucket_id"]: item for item in summaries}
        self.overview_artifact_id = artifact["artifact_id"]
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def _get_bucket_rr_trend(self, args: dict) -> dict:
        if not self.overview_seen:
            raise ValueError("Inspect the leaf RR overview first")
        bid = str(args.get("bucket_id") or "")
        bucket = self._bucket(bid)
        start, end = time_window(self.leaf, bucket.beat_orders, args)
        signature = hashlib.sha256(json.dumps([bucket.beat_orders, str(start), str(end)]).encode()).hexdigest()[:12]
        previous = self.chart_by_bucket.get(bid)
        if previous is not None and previous["signature"] == signature:
            return previous["payload"] | {"artifact_id": previous.get("artifact_id"), "reused": True,
                    "message": "This exact RR chart was already inspected. Use its evidence to split, assign, or request a different window."}
        path = self.store.figure_path(self.node.node_id, f"local_rr_{signature}.png")
        dominant = max(self.buckets.values(), key=lambda item: len(item.beat_orders))
        reference_orders = (dominant.beat_orders if dominant.bucket_id != bid else [])
        payload = rr_evidence(self.leaf, bucket.beat_orders, start, end, path,
                              reference_orders=reference_orders)
        rows = self.leaf[self.leaf["beat_order"].isin(bucket.beat_orders)].copy()
        rows = rows[(pd.to_datetime(rows["r_timestamp"]) >= start)
                    & (pd.to_datetime(rows["r_timestamp"]) <= end)]
        rows["_rr"] = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
        rows = rows[np.isfinite(rows["_rr"]) & (rows["_rr"] > 0)].sort_values("_rr")
        payload.update({"bucket_id": bid, "membership_signature": signature,
                        "visible_members": [
                            {"beat_order": int(row["beat_order"]), "timestamp": str(row["r_timestamp"]),
                             "rr_prev_ms": round(float(row["_rr"]), 1)}
                            for _, row in rows.sort_values("r_timestamp").iterrows()
                        ] if len(rows) <= 48 else [],
                        "low_tail_gaps_ms": low_tail_gaps_from_rr(rows["_rr"].to_numpy(float)),
                        "low_rr_members": [{"beat_order": int(row["beat_order"]),
                                            "timestamp": str(row["r_timestamp"]),
                                            "rr_prev_ms": round(float(row["_rr"]), 1)}
                                           for _, row in rows.head(128).iterrows()],
                        "low_rr_members_truncated": len(rows) > 128,
                        "reading_note": RR_VISUAL_RULE})
        if len(bucket.beat_orders) <= 16:
            try:
                payload["peak_integrity"] = review_peak_integrity(
                    self.leaf, bucket.beat_orders, reference_orders,
                    self.edf_path, self.lead_map)
            except Exception as exc:
                payload["peak_integrity"] = {"status": "unavailable",
                                             "reason": f"{type(exc).__name__}: {exc}",
                                             "suspected_extra_r_orders": []}
        payload["gap_partition_context"] = gap_partition_context(
            self.leaf, rows["beat_order"].astype(int).tolist(), payload["low_tail_gaps_ms"])
        artifact = self.store.write_json("leaf_tool_output", payload,
            self._tool_path(f"local_rr_{signature}.json"), node_id=self.node.node_id)
        self._record_action("get_bucket_rr_trend", artifact["artifact_id"],
                            parameters={"bucket_id": bid, "start_time": str(start), "end_time": str(end)})
        self.chart_by_bucket[bid] = {"signature": signature, "start": start,
                                     "artifact_id": artifact["artifact_id"],
                                     "end": end, "payload": payload}
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def visible_early_members(self, bucket: LeafBucket, chart: dict | None, orders: list) -> set[int]:
        """Validate point selection against the target points in the inspected window."""
        if chart is None or not isinstance(orders, list) or not orders:
            raise ValueError("Select exact beat IDs from an inspected chart.")
        if any(not isinstance(order, int) or isinstance(order, bool) for order in orders):
            raise ValueError("Exact beat IDs must be integers.")
        selected = set(orders)
        rows = self.leaf[self.leaf["beat_order"].isin(selected.intersection(bucket.beat_orders))]
        rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
        times = pd.to_datetime(rows["r_timestamp"])
        visible = rows.loc[times.between(chart["start"], chart["end"]) &
                           rr.gt(0) & np.isfinite(rr), "beat_order"]
        if selected != set(visible):
            raise ValueError("Exact beat IDs must belong to this bucket and be visible in the inspected window.")
        if selected == set(bucket.beat_orders):
            raise ValueError("Mixed timing must leave a nonempty remainder.")
        return selected

    def _split_bucket_by_rr_evidence(self, args: dict) -> dict:
        bid = str(args.get("bucket_id") or "")
        bucket = self._bucket(bid)
        chart = self.chart_by_bucket.get(bid)
        if any(order in self.assignments for order in bucket.beat_orders):
            raise ValueError("Split before assigning the parent bucket")
        reason = str(args.get("reason") or "").strip()
        if not reason:
            raise ValueError("Split requires the chart-based reason")
        if "early_beat_orders" in args and "threshold_ms" in args:
            raise ValueError("Choose exact beat orders or an RR line, not both")
        orders = sorted(map(int, bucket.beat_orders))
        local = True
        if "early_beat_orders" in args:
            selected = self.visible_early_members(bucket, chart, args["early_beat_orders"])
        elif "threshold_ms" in args:
            if not chart:
                raise ValueError("Call inspect_rr before choosing an RR line")
            threshold = float(args["threshold_ms"])
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("threshold_ms must be a positive finite RR value")
            # An explicit window can narrow the inspected chart, never extend it.
            start, end = chart["start"], chart["end"]
            if args.get("start_time") or args.get("end_time"):
                requested_start, requested_end = time_window(self.leaf, orders, args)
                start, end = max(start, requested_start), min(end, requested_end)
            rows = self.leaf.loc[self.leaf["beat_order"].isin(orders)]
            within = pd.to_datetime(rows["r_timestamp"]).between(start, end)
            rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
            local = not within.all()
            if not local and not rr.ge(threshold).any():
                raise ValueError("RR threshold must leave two nonempty groups across the whole bucket")
            selected = set(map(int, rows.loc[within & rr.lt(threshold), "beat_order"]))
        else:
            raise ValueError("Provide early_beat_orders or threshold_ms")
        remaining = sorted(set(orders) - selected)
        if not selected or not remaining:
            raise ValueError("Split must leave nonempty early and remaining groups")
        integrity = (chart or {}).get("payload", {}).get("peak_integrity") or {}
        suspects = set(map(int, integrity.get("suspected_extra_r_orders", [])))
        if selected <= suspects:
            raise SuspectedExtraR(
                f"All {len(selected)} proposed early members show a short RR pair plus weak R slopes "
                "across leads. Treat this bucket as detection-uncertain (U), not early; "
                "the RR gap cannot validate a possibly extra R point.")
        rr_by_order = self.leaf.set_index("beat_order")["rr_prev_ms"]
        selected_max_rr = float(pd.to_numeric(rr_by_order.loc[list(selected)], errors="coerce").max())
        residual_low_count = int((pd.to_numeric(rr_by_order.loc[remaining], errors="coerce")
                                  <= selected_max_rr).sum()) if np.isfinite(selected_max_rr) else 0
        child_ids = [f"{bid}__early_{len(self.trend_splits)+1}",
                     f"{bid}__remaining_{len(self.trend_splits)+1}"]
        source_rr_chart = chart["signature"] if chart else f"overview:{self.overview_artifact_id}"
        parent_split_depth = int(bucket.features.get("split_depth") or 0)
        parent_remaining_splits = int(bucket.features.get("remaining_split_count") or 0)
        for cid, group, candidate in zip(child_ids, [sorted(selected), remaining],
                                          ["early_timing_candidate", "timing_other"]):
            self.buckets[cid] = LeafBucket(cid, candidate, group,
                features={**self._bucket_features(group),
                          "bucket_method": "local_rr_chart_selected_split",
                          "rr_local_remainder": local and candidate == "timing_other",
                          "template_id": bucket.features.get("template_id"),
                          "template_similarity_median": bucket.features.get("template_similarity_median"),
                          "parent_bucket_id": bid,
                          "split_depth": parent_split_depth + int(candidate == "early_timing_candidate"),
                          "remaining_split_count": parent_remaining_splits + int(candidate == "timing_other"),
                          "source_rr_chart": source_rr_chart,
                          "parent_selected_max_rr_ms": selected_max_rr,
                          "parent_residual_low_rr_count": residual_low_count,
                          "review_required": True})
            for order in group:
                self.candidate_group_by_order[order] = candidate
        del self.buckets[bid]
        self.chart_by_bucket.pop(bid, None)
        covered = [order for item in self.buckets.values() for order in item.beat_orders]
        if len(covered) != len(self.leaf) or len(set(covered)) != len(covered):
            raise RuntimeError("RR split lost or duplicated a beat")
        payload = {"ok": True, "tool": "split_bucket_by_rr_evidence", "parent_bucket_id": bid,
                   "child_bucket_ids": child_ids,
                   "child_counts": {child_ids[0]: len(selected), child_ids[1]: len(remaining)},
                   "early_group_is_timing_candidate_only": True,
                   "selected_max_rr_ms": selected_max_rr,
                   "remaining_at_or_below_selected_max_rr_count": residual_low_count,
                   "reason": reason, "source_rr_chart": source_rr_chart}
        artifact = self.store.write_json("leaf_tool_output", payload,
            self._tool_path(f"local_rr_split_{len(self.trend_splits)+1}.json"), node_id=self.node.node_id)
        self._record_action("split_bucket_by_rr_evidence", artifact["artifact_id"], parameters=args)
        self.trend_splits.append(payload)
        return {**payload, "artifact_id": artifact["artifact_id"]}


def _overflow_review_summary(tools: TrendLeafTools, bucket_id: str) -> dict:
    bucket = tools.buckets[bucket_id]
    rows = tools.leaf[tools.leaf["beat_order"].isin(bucket.beat_orders)]
    rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
    valid = rr[np.isfinite(rr) & (rr > 0)].to_numpy(float)
    positions = sorted(int(i) for i in np.flatnonzero(
        tools.leaf.sort_values("beat_order")["beat_order"].isin(bucket.beat_orders).to_numpy()))
    run_lengths = []
    previous = -1
    for position in positions:
        if run_lengths and position == previous + 1:
            run_lengths[-1] += 1
        else:
            run_lengths.append(1)
        previous = position
    chart = tools.chart_by_bucket.get(bucket_id)
    chart_payload = chart["payload"] if chart else None
    return {"bucket_id": bucket_id, "beat_count": len(bucket.beat_orders),
            "template_id": bucket.features.get("template_id"),
            "template_similarity_median": bucket.features.get("template_similarity_median"),
            "candidate_group": bucket.candidate_group,
            "small_remainder": bucket.features.get("bucket_method") == "local_rr_overflow_small_remainder",
            "rr_quantiles_ms": ({str(q): round(float(np.percentile(valid, q)), 1)
                                  for q in (0, 10, 50, 90, 100)} if len(valid) else {}),
            "low_tail_gaps_ms": low_tail_gaps_from_rr(valid)[:4],
            "max_consecutive_same_bucket_beats": max(run_lengths, default=0),
            "rr_chart_seen": chart is not None,
            "rr_chart_summary": ({"gaps": chart_payload.get("gaps_at_least_30_ms", [])[:4],
                "peak_integrity": compact_peak_integrity(chart_payload.get("peak_integrity")),
                "visible_members": chart_payload.get("visible_members", []),
                "gap_partition_context": [{key: gap.get(key) for key in
                    ("threshold_ms", "selected_count", "isolated_run_count",
                     "multi_beat_run_count", "max_run_length")}
                    for gap in chart_payload.get("gap_partition_context", [])[:4]]}
                if chart_payload else None)}


def screen_overflow_peak_quality(tools: TrendLeafTools, pending: list[str],
                                 trace: list[dict], save_trace) -> list[str]:
    """Mark only multi-lead weak extra-R detections U before Agent review."""
    normal = max((bucket for bucket in tools.buckets.values()
                  if bucket.symbol == "N" and all(order in tools.assignments
                                                   for order in bucket.beat_orders)),
                 key=lambda bucket: len(bucket.beat_orders), default=None)
    if normal is None or not getattr(tools, "edf_path", None) or not getattr(tools, "lead_map", None):
        trace.append({"source": "local_preparation", "phase": "overflow_quality",
                      "status": "unavailable", "reason": "No confirmed N or ECG signal"})
        save_trace()
        return pending
    orders = [order for bid in pending for order in tools.buckets[bid].beat_orders]
    try:
        result = review_peak_integrity(tools.leaf, orders, normal.beat_orders,
                                       tools.edf_path, tools.lead_map)
    except Exception as exc:
        trace.append({"source": "local_preparation", "phase": "overflow_quality",
                      "status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"})
        save_trace()
        return pending
    suspects = set(map(int, result.get("suspected_extra_r_orders", [])))
    trace.append({"source": "local_preparation", "phase": "overflow_quality",
                  "status": result.get("status"), "assessed_count": result.get("assessed_count", 0),
                  "suspected_extra_r_orders": sorted(suspects)})
    for bid in list(pending):
        bucket = tools.buckets[bid]
        rejected = sorted(suspects.intersection(bucket.beat_orders))
        if not rejected:
            continue
        if len(rejected) == len(bucket.beat_orders):
            quality_id = bid
            pending.remove(bid)
        else:
            bucket.beat_orders = sorted(set(bucket.beat_orders) - set(rejected))
            bucket.features.update(tools._bucket_features(bucket.beat_orders))
            quality_id = f"{bid}__quality_u"
            tools.buckets[quality_id] = LeafBucket(
                quality_id, "quality_unreliable", rejected,
                features={**tools._bucket_features(rejected), "bucket_method": "extra_r_quality_screen",
                          "parent_bucket_id": bid})
            for order in rejected:
                tools.candidate_group_by_order[order] = "quality_unreliable"
        assignment = {"bucket_id": quality_id, "symbol": "U",
                      "reason": "Weak candidate R slope in multiple leads and short RR pair matching local N interval"}
        applied = tools.handle("assign_bucket_labels", {"assignments": [assignment]})
        if not applied.get("ok"):
            raise RuntimeError(f"Overflow quality assignment failed: {applied.get('error')}")
        trace.append({"source": "local_resolution", "phase": "overflow_quality",
                      "bucket_id": quality_id, "symbol": "U", "beat_count": len(rejected),
                      "artifact_id": applied.get("artifact_id")})
    save_trace()
    return pending


def review_large_overflow(tools: TrendLeafTools, provider, trace: list[dict],
                          save_trace, *, rounds: int, max_rounds: int,
                          parent_ids: list[str], batch_size: int = 24) -> int:
    """Quality-screen overflow, then let the Agent label many templates per round."""
    pending: list[str] = []
    for parent_id in parent_ids:
        result = tools.expand_overflow_templates(parent_id)
        trace.append({"source": "local_execution", "tool": "expand_overflow_templates",
                      "result": result})
        pending.extend(result["child_bucket_ids"])
        save_trace()
    pending = screen_overflow_peak_quality(tools, pending, trace, save_trace)
    evidence: dict[str, dict] = {}
    unavailable_evidence: set[str] = set()
    seen_requests: set[str] = set()
    feedback = ""
    chart_image: str | None = None
    last_snapshot: tuple | None = None
    stagnant_rounds = 0

    def mark_unresolved(bid: str, reason: str) -> None:
        result = tools.handle("assign_bucket_labels", {"assignments": [
            {"bucket_id": bid, "symbol": "U", "reason": reason}]})
        if not result.get("ok"):
            raise RuntimeError(f"Cannot record unresolved overflow bucket {bid}: {result.get('error')}")
        pending.remove(bid)
        trace.append({"source": "local_resolution", "phase": "overflow_review",
                      "bucket_id": bid, "symbol": "U", "reason": reason,
                      "artifact_id": result.get("artifact_id")})
        save_trace()

    while pending:
        if rounds >= max_rounds:
            for bid in list(pending):
                mark_unresolved(bid, "U: overflow review reached the LLM round budget")
            break
        batch = pending[:batch_size]
        snapshot = (tuple(pending), len(tools.assignments),
                    tuple(sorted((bid, item.get("signature"))
                                 for bid, item in tools.chart_by_bucket.items())),
                    tuple(sorted(evidence)), tuple(sorted(unavailable_evidence)),
                    len(tools.trend_splits))
        stagnant_rounds = stagnant_rounds + 1 if snapshot == last_snapshot else 0
        last_snapshot = snapshot
        if stagnant_rounds >= 3:
            bid = batch[0]
            mark_unresolved(bid, "U: overflow review made no evidence or assignment progress")
            feedback = f"{bid} was recorded as unresolved U after repeated unproductive actions; continue remaining buckets."
            last_snapshot = None
            stagnant_rounds = 0
            continue
        normal = max((bucket for bucket in tools.buckets.values()
                      if bucket.symbol == "N" and all(order in tools.assignments
                                                       for order in bucket.beat_orders)),
                     key=lambda bucket: len(bucket.beat_orders), default=None)
        state = {"phase": "overflow_review", "node_id": tools.node.node_id,
                 "pending_bucket_count": len(pending),
                 "current_batch": [_overflow_review_summary(tools, bid) for bid in batch],
                 "confirmed_n_reference_bucket_id": normal.bucket_id if normal else None,
                 "featuredb_evidence": {bid: item for bid, item in compact_classification_evidence(evidence).items()
                                        if bid in batch},
                 "last_feedback": feedback,
                 "allowed_outputs": [
                     {"action": "inspect_rr", "bucket_id": "one current-batch bucket",
                      "start_time": "optional", "end_time": "optional"},
                     {"action": "more_evidence", "requests": [
                         {"bucket_id": "current-batch bucket", "beat_orders": "optional 1-16 members"}]},
                     {"action": "refine_bucket", "bucket_id": "inspected current-batch bucket",
                      "early_beat_orders": "exact target IDs in the inspected chart",
                      "threshold_ms": "optional line supported by a full-span chart",
                      "reason": "why the child contains different timing groups"},
                     {"action": "assign", "assignments": [
                         {"bucket_id": "one or more current-batch bucket IDs", "symbol": "N|S|V|Af|Se|Ve|U",
                          "reason": "short evidence-based explanation"}]}]}
        action = provider.decide(instructions=(
            "Resolve this batch of morphology-template buckets together. Return one assign action "
            "with separate labels for every bucket whose existing evidence is sufficient; leave only "
            "genuinely ambiguous buckets pending. Each bucket is mutually exclusive. A template is "
            "not itself a diagnosis. " + RR_VISUAL_RULE + " "
            "Review each child on its own time scatter; its parent timing is only a candidate. "
            "Split a genuinely mixed bucket along an observed "
            "RR gap or exact chart beat IDs before broadcasting a label. Request FeatureDB "
            "only where P/PR/QRS origin or member consistency needs review; use the confirmed "
            "patient N reference. Early S/V assignments receive a commit-time FeatureDB audit "
            "that records any disagreement without changing your label: "
            "any usable wide lead overrides narrow leads for that beat; all-narrow and N-like "
            "supports S. Suspect QRS boundaries do not prove a wide ventricular beat. "
            "S/V mean premature beats, Se/Ve mean escape beats. Quality-rejected extra R "
            "detections have already been recorded as U; do not reconsider them. "
            "You may assign resolved buckets now and leave others pending; do not repeat a rejected split. "
            "Suspected extra R detections are not early beats."
        ), state=state, image_path=chart_image)
        rounds += 1
        trace.append({"source": "llm", "phase": "overflow_review", "round": rounds, "action": action})
        save_trace()
        chart_image = None
        if action.get("action") == "budget_stop":
            for bid in list(pending):
                mark_unresolved(bid, "U: overflow review reached the LLM token budget")
            break
        if action.get("action") == "inspect_rr":
            bid = str(action.get("bucket_id") or "")
            if bid not in batch:
                feedback = "Select a bucket from the current batch."
                continue
            window = {key: action[key] for key in ("start_time", "end_time") if action.get(key)}
            result = tools.handle("get_bucket_rr_trend", {"bucket_id": bid, **window})
            trace.append({"source": "tool", "tool": "get_bucket_rr_trend",
                          "bucket_id": bid, "ok": result.get("ok"),
                          "artifact_id": result.get("artifact_id")})
            chart_image = result.get("image_path") if result.get("ok") else None
            feedback = (f"RR chart for {bid} is available." if result.get("ok") else
                        str(result.get("error") or "RR chart failed"))
            save_trace()
            continue
        if action.get("action") == "more_evidence":
            measured = 0
            for request in action.get("requests") or []:
                bid = request.get("bucket_id") if isinstance(request, dict) else None
                if bid not in batch:
                    continue
                selected = request.get("beat_orders")
                args = {"bucket_id": bid}
                if isinstance(selected, list) and selected:
                    args["beat_orders"] = selected
                request_key = json.dumps(args, sort_keys=True)
                if request_key in seen_requests:
                    continue
                seen_requests.add(request_key)
                result = tools.handle("get_bucket_featuredb", args)
                trace.append({"source": "tool", "tool": "get_bucket_featuredb",
                              "arguments": args, "ok": result.get("ok"),
                              "artifact_id": result.get("artifact_id")})
                evidence[request_key] = {k: v for k, v in result.items()
                                         if k not in {"artifact_id", "image_path"}}
                measured += int(bool(result.get("ok")))
            feedback = f"Measured {measured} new requests. Use the evidence or select a different question."
            save_trace()
            continue
        if action.get("action") == "refine_bucket":
            bid = str(action.get("bucket_id") or "")
            if bid not in batch or bid not in tools.chart_by_bucket:
                feedback = "Inspect a current-batch bucket's RR chart before refining."
                continue
            args = {"bucket_id": bid, "reason": str(action.get("reason") or "").strip()}
            if action.get("threshold_ms") is not None:
                args["threshold_ms"] = action["threshold_ms"]
            elif action.get("early_beat_orders") is not None:
                args["early_beat_orders"] = action["early_beat_orders"]
            result = tools.handle("split_bucket_by_rr_evidence", args)
            trace.append({"source": "tool", "tool": "split_bucket_by_rr_evidence",
                          "parent_bucket_id": bid, "ok": result.get("ok"), "result": result})
            if result.get("ok"):
                index = pending.index(bid)
                pending[index:index + 1] = result["child_bucket_ids"]
                feedback = "The parent retired; review both new child buckets."
            elif result.get("error_code") == "suspected_extra_r":
                mark_unresolved(bid, "U: possible extra R detections; RR split would invent early beats")
                feedback = "Peak-validity evidence rejected that early split. Continue other buckets."
            else:
                feedback = str(result.get("error") or "RR split failed")
            save_trace()
            continue
        if action.get("action") != "assign":
            feedback = "Choose inspect_rr, more_evidence, refine_bucket, or assign."
            continue
        assignments = action.get("assignments")
        ids = [item.get("bucket_id") for item in assignments if isinstance(item, dict)] if isinstance(assignments, list) else []
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(batch):
            feedback = "Assign one or more distinct current-batch buckets; leave unresolved buckets pending."
            continue
        if any(item.get("symbol") not in {"N", "S", "V", "Af", "Se", "Ve", "U"}
               or not str(item.get("reason") or "").strip() for item in assignments):
            feedback = "Each assignment needs a valid symbol and reason."
            continue
        assignments, changed = reconcile_peak_integrity_assignments(
            assignments, tools.buckets, tools.chart_by_bucket)
        for bid in changed:
            trace.append({"source": "local_resolution", "phase": "overflow_review",
                          "bucket_id": bid, "symbol": "U", "reason": "suspected_extra_r"})
        if escape_on_early_assignments(assignments, tools.buckets):
            feedback = "An early timing candidate cannot be labeled as an escape beat."
            continue
        missing_evidence = missing_assignment_evidence(assignments, tools.buckets, evidence,
                                                       tools.chart_by_bucket, unavailable_evidence)
        if missing_evidence:
            ready = [item for item in assignments if item["bucket_id"] not in missing_evidence]
            if ready:
                prepare_provisional_n_reference(tools, ready, trace)
                ready = audit_early_origin(tools, ready, trace, "overflow_review")
                applied = tools.handle("assign_bucket_labels", {"assignments": ready})
                if not applied.get("ok"):
                    raise RuntimeError(f"Overflow partial assignment failed: {applied.get('error')}")
                pending = [bid for bid in pending if bid not in {item["bucket_id"] for item in ready}]
                trace.append({"source": "local_execution", "phase": "overflow_review",
                              "tool": "assign_bucket_labels", "result": applied,
                              "reason": "accepted rows with sufficient evidence"})
            reviewed = {item.get("bucket_id") for item in evidence.values() if item.get("ok")}
            acquired = []
            for item in assignments:
                bid = item["bucket_id"]
                if bid not in missing_evidence:
                    continue
                if bid not in tools.chart_by_bucket:
                    result = tools.handle("get_bucket_rr_trend", {"bucket_id": bid})
                    trace.append({"source": "required_evidence", "tool": "get_bucket_rr_trend",
                                  "bucket_id": bid, "ok": result.get("ok"),
                                  "artifact_id": result.get("artifact_id")})
                    if not result.get("ok"):
                        unavailable_evidence.add(bid)
                        acquired.append(f"RR chart unavailable for {bid}")
                        continue
                    chart_image = result.get("image_path")
                    acquired.append(f"RR chart for {bid}")
                if bid not in reviewed:
                    result = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
                    trace.append({"source": "required_evidence", "tool": "get_bucket_featuredb",
                                  "bucket_id": bid, "ok": result.get("ok"),
                                  "artifact_id": result.get("artifact_id")})
                    if not result.get("ok"):
                        unavailable_evidence.add(bid)
                        acquired.append(f"FeatureDB unavailable for {bid}")
                        continue
                    evidence[f"required:{bid}"] = {k: v for k, v in result.items()
                                                   if k not in {"artifact_id", "image_path"}}
                    acquired.append(f"FeatureDB for {bid}")
            feedback = (f"Accepted {len(ready)} ready assignments. " +
                        ("New evidence: " + ", ".join(acquired)
                         + ". Reconsider only the pending U buckets."
                         if acquired else "Review the available evidence for the pending U buckets."))
            save_trace()
            continue
        assignments = audit_early_origin(tools, assignments, trace, "overflow_review")
        result = tools.handle("assign_bucket_labels", {"assignments": assignments})
        if not result.get("ok"):
            raise RuntimeError(f"Overflow batch assignment failed: {result.get('error')}")
        trace.append({"source": "local_execution", "tool": "assign_bucket_labels",
                      "phase": "overflow_review", "result": result})
        pending = [bid for bid in pending if bid not in set(ids)]
        feedback = ""
        save_trace()
    return rounds


def resolve_trend_leaf(node: HETNode, frame: pd.DataFrame, store: DataRepository,
                    provider, *, edf_path: Path, max_rounds: int = 50) -> dict:
    """Stage the Agent's choices; runtime owns preparation, worklist and finish."""
    tools = TrendLeafTools(frame, store, node, edf_path=edf_path)
    trace: list[dict] = []
    live_path = store.root / "nodes" / node.node_id / "resolution" / "live_trace.json"
    live_path.parent.mkdir(parents=True, exist_ok=True)

    def save_trace() -> None:
        live_path.write_text(json.dumps({"schema": "holter_reader_trend_trace_v1",
            "node_id": node.node_id, "trace": trace,
            "usage_log": getattr(provider, "usage_log", []),
            "bucket_state": tools.agent_state()}, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")

    for name in ("get_leaf_beats", "build_morphology_templates",
                 "build_morphology_buckets", "get_leaf_rr_overview"):
        result = tools.handle(name, {})
        trace.append({"source": "local_preparation", "tool": name,
                      "ok": result.get("ok"), "artifact_id": result.get("artifact_id")})
        save_trace()
        if not result.get("ok"):
            raise RuntimeError(f"LocalRR trend preparation failed at {name}: {result.get('error')}")
    overview = result
    overview_buckets = overview["buckets"]
    overview_flags = overview_consistency_flags(
        overview_buckets, tools.leaf,
        {bid: bucket.beat_orders for bid, bucket in tools.buckets.items()})
    prompt = trend_prompt(node)
    prompt_path = store.node_path(node.node_id, "local_rr_trend_prompt.md")
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt, encoding="utf-8")
    rounds = 0
    timing_decisions: list[dict] = []
    timing_budget_exhausted = False
    dominant_summary = max(overview_buckets, key=lambda item: item["beat_count"])
    ordered_buckets = sorted(overview_buckets, key=lambda item: -item["beat_count"])
    for index, target in enumerate(ordered_buckets):
        bid = target["bucket_id"]
        if timing_budget_exhausted:
            timing_decisions.append({"bucket_id": bid, "timing": "uncertain",
                                     "reason": "Timing budget exhausted; continue with classification"})
            continue
        local_flags = [flag for flag in overview_flags if flag["bucket_id"] == bid]
        chart_image = overview["image_path"] if index == 0 else None
        inspected: set[str] = set()
        reviewed_full_span = False
        feedback = ""
        last_snapshot: tuple | None = None
        stagnant_rounds = 0
        while rounds < max_rounds:
            chart = tools.chart_by_bucket.get(bid)
            snapshot = (bid, chart.get("signature") if chart else None)
            stagnant_rounds = stagnant_rounds + 1 if snapshot == last_snapshot else 0
            last_snapshot = snapshot
            if stagnant_rounds >= 3:
                timing_decisions.append({"bucket_id": bid, "timing": "uncertain",
                    "reason": "No new timing evidence after repeated unsupported actions"})
                trace.append({"source": "local_resolution", "phase": "timing", "bucket_id": bid,
                              "timing": "uncertain", "reason": "no_progress"})
                save_trace()
                break
            compact_target = {**target, "low_rr_members": target["low_rr_members"][:16]}
            compact_reference = {key: dominant_summary.get(key) for key in
                                 ("bucket_id", "beat_count", "rr_quantiles_ms")}
            chart_summary = None
            if chart:
                payload = chart["payload"]
                chart_summary = {"start_time": str(chart["start"]), "end_time": str(chart["end"]),
                    "bucket_beat_count_in_window": payload.get("bucket_beat_count_in_window"),
                    "bucket_beat_count_total": len(tools.buckets[bid].beat_orders),
                    "all_beat_count_in_window": payload.get("all_beat_count_in_window"),
                    "rr_quantiles_ms": payload.get("rr_quantiles_ms"),
                    "reference_rr_quantiles_ms": payload.get("reference_rr_quantiles_ms"),
                    "context_reference_gap_ms": payload.get("context_reference_gap_ms"),
                    "peak_integrity": compact_peak_integrity(payload.get("peak_integrity")),
                    "low_rr_members": payload.get("low_rr_members", [])[:32],
                    "visible_members": payload.get("visible_members", []),
                    "gaps_at_least_30_ms": payload.get("gaps_at_least_30_ms", [])[:5],
                    "time_segments": payload.get("time_segments")}
            state = {"phase": "timing", "node_id": node.node_id,
                     "bucket_index": index + 1, "bucket_count": len(ordered_buckets),
                     "current_bucket": compact_target, "dominant_reference": compact_reference,
                     "resolved_timing": [{"bucket_id": prior["bucket_id"], "timing": prior["timing"]}
                                         for prior in timing_decisions],
                     "chart_consistency_flags": local_flags, "inspected_chart_windows": sorted(inspected),
                     "current_bucket_chart": chart_summary, "last_feedback": feedback,
                     "required_output": {"action": "timing_plan", "decisions": [{
                         "bucket_id": bid, "timing": "regular | early | mixed | uncertain",
                         "rr_pattern": "shared_track | separate_short_points | unclear, based on the chart",
                         "threshold_ms": "only for mixed; choose a line supported by this bucket's inspected chart",
                         "early_beat_orders": "exact target beat IDs from the inspected, preferably local chart",
                         "reason": "describe the pattern and say where it is visible in the time scatter"}]},
                     "optional_output": {"action": "inspect", "bucket_id": bid,
                         "start_time": "optional local start", "end_time": "optional local end"}}
            action = provider.decide(instructions=(
                "Decide timing for the ONE current morphology bucket only. " + RR_VISUAL_RULE + " "
                "On the bucket chart, blue is target. Use rr_pattern=shared_track when target points "
                "follow the same track as nearby beats. For early or mixed, review the bucket chart "
                "and use rr_pattern=separate_short_points. Early applies to the whole bucket, "
                "so use mixed if the bucket also follows the main track in some places. In mixed "
                "timing, prefer exact beat IDs from a local chart. Shared rate change in one window does not settle another window. "
                "Return one inspect action or one timing_plan with exactly this bucket. If you "
                "propose an uninspected line, the runtime will obtain its chart for review. "
                "A threshold applies to the entire morphology bucket only after its full-span chart is inspected; "
                "a local window alone cannot justify a global cutoff. "
                "A low-RR tail affecting at most 0.5% and 20 beats does not veto a regular "
                "majority; the runtime records that exception. Do not repeatedly inspect the "
                "same windows to eliminate every isolated outlier. "
                "Sustained tachycardia is different from interleaved early beats. Uncertain is allowed."
            ), state=state, image_path=chart_image)
            rounds += 1
            trace.append({"source": "llm", "phase": "timing", "round": rounds,
                          "bucket_id": bid, "action": action})
            save_trace()
            chart_image = None
            if action.get("action") == "budget_stop":
                timing_budget_exhausted = True
                timing_decisions.append({"bucket_id": bid, "timing": "uncertain",
                                         "reason": "Timing LLM token budget exhausted"})
                trace.append({"source": "local_resolution", "phase": "timing",
                              "bucket_id": bid, "timing": "uncertain", "reason": "token_budget"})
                save_trace()
                break
            inspect_args = None
            if action.get("action") == "inspect":
                inspect_args = {key: action[key] for key in ("bucket_id", "start_time", "end_time")
                                if key in action}
                inspect_args["bucket_id"] = bid
                if action.get("bucket_id") != bid:
                    feedback = f"Only inspect the current bucket {bid}."
                    continue
            elif action.get("action") == "timing_plan":
                decisions = action.get("decisions")
                if (not isinstance(decisions, list) or len(decisions) != 1
                        or not isinstance(decisions[0], dict)
                        or decisions[0].get("bucket_id") != bid):
                    feedback = f"Return exactly one decision for current bucket {bid}."
                    continue
                item = decisions[0]
                timing = item.get("timing")
                if timing not in {"regular", "early", "mixed", "uncertain"}:
                    feedback = "timing must be regular, early, mixed, or uncertain."
                    continue
                needs_chart = timing in {"early", "mixed"}
                needs_chart |= (timing == "regular" and any(
                    flag["kind"] in {"short_interleaved_band", "short_interleaved_template"}
                    for flag in local_flags))
                if needs_chart and chart is None:
                    inspect_args = {"bucket_id": bid}
                    feedback = "The proposed timing requires the all-beat chart; review it before deciding."
                elif (
                    (timing == "early" or (timing == "mixed" and item.get("threshold_ms") is not None))
                    and not chart_covers_bucket(chart, tools.leaf, tools.buckets[bid].beat_orders)
                ):
                    inspect_args = {"bucket_id": bid}
                    feedback = ("Review the full-span chart for a whole-bucket decision or global line. "
                                "You can instead select exact target beat IDs from a local chart.")
                elif (timing == "regular" and needs_chart and len(tools.buckets[bid].beat_orders) > 16
                      and chart is not None and not reviewed_full_span
                      and not chart_covers_bucket(chart, tools.leaf, tools.buckets[bid].beat_orders)):
                    inspect_args = {"bucket_id": bid}
                    feedback = ("The local shared track only covers that window. Scan the whole bucket "
                                "for other distinct points and zoom in only where needed.")
                else:
                    if (timing in {"early", "mixed"}
                            and (item.get("rr_pattern") != "separate_short_points"
                                 or not str(item.get("reason") or "").strip())):
                        feedback = ("Early or mixed timing requires rr_pattern=separate_short_points "
                                    "and a description of where the separate points appear on the chart. "
                                    "If the target follows the shared track, use regular.")
                        continue
                    integrity = (chart or {}).get("payload", {}).get("peak_integrity") or {}
                    suspects = set(map(int, integrity.get("suspected_extra_r_orders", [])))
                    if timing == "early" and set(map(int, tools.buckets[bid].beat_orders)) <= suspects:
                        timing_decisions.append({"bucket_id": bid, "timing": "uncertain",
                            "reason": "Possible extra R detections; short RR does not prove early beats"})
                        trace.append({"source": "local_resolution", "phase": "timing",
                                      "bucket_id": bid, "timing": "uncertain",
                                      "reason": "suspected_extra_r"})
                        save_trace()
                        break
                    issues: list[str] = []
                    if timing == "mixed":
                        selected = item.get("early_beat_orders") or None
                        line = item.get("threshold_ms")
                        if selected is not None and line is not None:
                            issues.append("Choose either threshold_ms or early_beat_orders, not both.")
                        elif line is not None:
                            try:
                                threshold = float(line)
                            except (TypeError, ValueError):
                                threshold = float("nan")
                            if not np.isfinite(threshold):
                                issues.append("Choose a finite RR threshold.")
                            else:
                                effect = global_rr_line_effect(tools.leaf, tools.buckets[bid].beat_orders,
                                                               threshold)
                                if not effect["below"] or not effect["at_or_above"]:
                                    issues.append("This line does not leave two nonempty groups across the whole bucket.")
                        else:
                            try:
                                tools.visible_early_members(tools.buckets[bid], chart, selected)
                            except ValueError as exc:
                                issues.append(str(exc))
                    elif timing == "regular":
                        issues.extend(regular_timing_issues(
                            local_flags, chart, shared_track=item.get("rr_pattern") == "shared_track"
                            and bool(str(item.get("reason") or "").strip())))
                    if issues:
                        feedback = " ".join(issues)
                        continue
                    if timing == "regular":
                        for flag in local_flags:
                            if ((flag["kind"] == "within_bucket_low_tail_gap" and flag.get("minor_tail"))
                                    or (flag["kind"] == "low_rr_members_overlap_interleaved_band"
                                        and flag.get("minor_overlap"))):
                                trace.append({"source": "timing_exception", "phase": "timing",
                                              "bucket_id": bid, "affected_count": flag["affected_count"],
                                              "bucket_count": target["beat_count"],
                                              "reason": "Minor low-RR group retained within the regular majority"})
                    if chart is not None:
                        item["rr_evidence_window"] = {"start_time": str(chart["start"]),
                                                     "end_time": str(chart["end"]),
                                                     "chart": chart.get("signature")}
                    timing_decisions.append(item)
                    break
            else:
                feedback = "Return inspect or timing_plan for the current bucket."
                continue
            if inspect_args is not None:
                window_key = json.dumps(inspect_args, sort_keys=True, default=str)
                if window_key in inspected:
                    feedback = "This exact window was already inspected. Use its evidence or choose another window."
                    continue
                result = tools.handle("get_bucket_rr_trend", inspect_args)
                trace.append({"source": "tool", "tool": "get_bucket_rr_trend",
                              "bucket_id": bid, "ok": result.get("ok"),
                              "artifact_id": result.get("artifact_id")})
                if result.get("ok"):
                    inspected.add(window_key)
                    chart_image = result.get("image_path")
                    reviewed_full_span |= chart_covers_bucket(
                        tools.chart_by_bucket.get(bid), tools.leaf, tools.buckets[bid].beat_orders)
                    feedback = (feedback + " " if feedback else "") + (
                        "The chart is available. Decide this bucket's timing from its full-sequence context.")
                else:
                    feedback = str(result.get("error") or "RR chart failed")
                save_trace()
        else:
            timing_budget_exhausted = True
            timing_decisions.append({"bucket_id": bid, "timing": "uncertain",
                                     "reason": "Timing LLM round budget exhausted"})
            trace.append({"source": "local_resolution", "phase": "timing",
                          "bucket_id": bid, "timing": "uncertain", "reason": "round_budget"})
            save_trace()
    timing_plan = {"action": "timing_plan", "decisions": timing_decisions}

    for item in timing_plan["decisions"]:
        bid = item["bucket_id"]
        timing = item["timing"]
        if timing == "mixed":
            split_args = {"bucket_id": bid,
                          "reason": str(item.get("reason") or "Agent selected a low RR group from the chart")}
            if item.get("threshold_ms") is not None:
                split_args["threshold_ms"] = item["threshold_ms"]
            else:
                split_args["early_beat_orders"] = item["early_beat_orders"]
            result = tools.handle("split_bucket_by_rr_evidence", split_args)
            if not result.get("ok"):
                item["timing"] = "uncertain"
                item["reason"] = f"RR split rejected: {result.get('error')}"
                item.pop("threshold_ms", None)
                item.pop("early_beat_orders", None)
                bucket = tools.buckets[bid]
                bucket.candidate_group = "timing_unresolved"
                for order in bucket.beat_orders:
                    tools.candidate_group_by_order[order] = "timing_unresolved"
                trace.append({"source": "local_resolution", "phase": "timing",
                              "bucket_id": bid, "timing": "uncertain",
                              "reason": result.get("error_code") or "split_rejected"})
                continue
            trace.append({"source": "local_execution", "tool": "split_bucket_by_rr_evidence",
                          "parent_bucket_id": bid, "result": result})
        else:
            bucket = tools.buckets[bid]
            bucket.candidate_group = {"regular": "N", "early": "early_timing_candidate",
                                      "uncertain": "timing_unresolved"}[timing]
            if timing == "regular" and item.get("rr_pattern") == "shared_track":
                bucket.features["rr_shared_track"] = True
            for order in bucket.beat_orders:
                tools.candidate_group_by_order[order] = bucket.candidate_group
    save_trace()

    evidence: dict[str, dict] = {}
    unavailable_evidence: set[str] = set()
    seen_requests: set[str] = set()
    template_reviewed: set[str] = set()
    classification_chart_image: str | None = None
    final_assignments: list[dict] | None = None
    proposals: dict[str, dict] = {}
    feedback = ""
    last_snapshot: tuple | None = None
    stagnant_rounds = 0
    last_action: dict | None = None
    while rounds < max_rounds:
        snapshot = (tuple(sorted(tools.buckets)), tuple(sorted(proposals)),
                    tuple(sorted((bid, item.get("signature"))
                                 for bid, item in tools.chart_by_bucket.items())),
                    tuple(sorted(evidence)), tuple(sorted(unavailable_evidence)),
                    tuple(sorted(template_reviewed)),
                    len(tools.trend_splits))
        stagnant_rounds = stagnant_rounds + 1 if snapshot == last_snapshot else 0
        last_snapshot = snapshot
        if stagnant_rounds >= 3:
            unresolved = [bid for bid in tools.buckets if bid not in proposals]
            if not unresolved:
                final_assignments = list(proposals.values())
                break
            stalled_bid = stalled_bucket_id(unresolved, tools.buckets, last_action)
            reviewed = {item.get("bucket_id") for item in evidence.values() if item.get("ok")}
            recovered = []
            for bid in [stalled_bid]:
                bucket = tools.buckets[bid]
                if (len(bucket.beat_orders) < 16 or
                        bucket.candidate_group != "early_timing_candidate" or bid in reviewed or
                        bid in unavailable_evidence or "__local_rr_morph_overflow" in bid):
                    continue
                result = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
                trace.append({"source": "required_evidence", "phase": "classification_recovery",
                              "tool": "get_bucket_featuredb", "bucket_id": bid,
                              "ok": result.get("ok"), "artifact_id": result.get("artifact_id")})
                if result.get("ok"):
                    evidence[f"recovery:{bid}"] = {k: v for k, v in result.items()
                                                   if k not in {"artifact_id", "image_path"}}
                    recovered.append(bid)
                else:
                    unavailable_evidence.add(bid)
            if recovered:
                feedback = ("FeatureDB representative samples are now available for pending early buckets: "
                            + ", ".join(recovered) + ". Resolve these buckets before closing them.")
                last_snapshot = None
                stagnant_rounds = 0
                save_trace()
                continue
            resolved_from_evidence = []
            current_evidence = compact_classification_evidence(evidence)
            for bid in [stalled_bid]:
                if tools.buckets[bid].candidate_group != "early_timing_candidate":
                    continue
                rule = (current_evidence.get(bid) or {}).get("origin_resolution_if_early") or {}
                if rule.get("symbol") not in {"S", "V"}:
                    continue
                proposals[bid] = {"bucket_id": bid, "symbol": rule["symbol"],
                                  "reason": "Verified early timing and FeatureDB origin: " + rule["reason"]}
                resolved_from_evidence.append(bid)
                trace.append({"source": "local_resolution", "phase": "classification",
                              "bucket_id": bid, "symbol": rule["symbol"],
                              "reason": "Agent stalled after successful origin measurement"})
            if resolved_from_evidence:
                feedback = ("Resolved previously reviewed early buckets from measured QRS/N evidence: "
                            + ", ".join(resolved_from_evidence) + ". Continue remaining buckets.")
                last_snapshot = None
                stagnant_rounds = 0
                save_trace()
                continue
            proposals[stalled_bid] = {"bucket_id": stalled_bid, "symbol": "U",
                "reason": "U: this bucket made no evidence or assignment progress"}
            trace.append({"source": "local_resolution", "phase": "classification",
                          "reason": "no_progress", "unresolved_bucket_ids": [stalled_bid]})
            feedback = (f"Only {stalled_bid} was closed as unresolved after repeated unproductive "
                        "actions. Continue assigning the other pending buckets.")
            last_snapshot = None
            stagnant_rounds = 0
            save_trace()
            continue
        bucket_summaries = []
        for bucket in tools.buckets.values():
            rows = tools.leaf[tools.leaf["beat_order"].isin(bucket.beat_orders)].copy()
            rr = pd.to_numeric(rows["rr_prev_ms"], errors="coerce")
            valid = rr[np.isfinite(rr) & (rr > 0)]
            rows["_rr"] = rr
            rows = rows[np.isfinite(rows["_rr"]) & (rows["_rr"] > 0)].sort_values("_rr")
            chart = tools.chart_by_bucket.get(bucket.bucket_id)
            chart_payload = chart["payload"] if chart else None
            bucket_summaries.append({"bucket_id": bucket.bucket_id, "beat_count": len(bucket.beat_orders),
                "timing_candidate": bucket.candidate_group,
                "template_id": bucket.features.get("template_id"),
                "parent_selected_max_rr_ms": bucket.features.get("parent_selected_max_rr_ms"),
                "parent_residual_low_rr_count": bucket.features.get("parent_residual_low_rr_count"),
                "rr_quantiles_ms": ({str(q): round(float(np.percentile(valid, q)), 1)
                                      for q in (0, 10, 50, 90, 100)} if len(valid) else {}),
                "rr_chart_seen": bucket.bucket_id in tools.chart_by_bucket,
                "rr_chart_summary": ({"gaps": chart_payload.get("gaps_at_least_30_ms", [])[:4],
                "peak_integrity": compact_peak_integrity(chart_payload.get("peak_integrity")),
                    "visible_members": chart_payload.get("visible_members", []),
                    "low_tail_gaps_ms": chart_payload.get("low_tail_gaps_ms", [])[:4],
                    "gap_partition_context": [{key: gap.get(key) for key in
                        ("threshold_ms", "selected_count", "isolated_run_count",
                         "multi_beat_run_count", "max_run_length")}
                        for gap in chart_payload.get("gap_partition_context", [])[:4]]}
                    if chart_payload else None),
                "low_rr_members": ([{"beat_order": int(row["beat_order"]),
                                     "rr_prev_ms": round(float(row["_rr"]), 1)}
                                    for _, row in rows.head(32).iterrows()]
                                   if ((bucket.candidate_group in {"early_timing_candidate", "timing_unresolved"}
                                        and len(bucket.beat_orders) <= 32)
                                       or (bucket.candidate_group == "timing_other"
                                           and bucket.features.get("parent_residual_low_rr_count", 0) >= 3))
                                   else [])})
        state = {"phase": "classification", "node_id": node.node_id,
                 "timing_plan": [{key: item.get(key) for key in ("bucket_id", "timing", "threshold_ms", "rr_pattern")
                                  if key in item} for item in timing_plan["decisions"]],
                 "buckets": bucket_summaries,
                 "pending_bucket_ids": [bid for bid in tools.buckets if bid not in proposals],
                 "resolved_assignments": [{"bucket_id": bid, "symbol": item["symbol"]}
                                          for bid, item in proposals.items()],
                 "featuredb_evidence": compact_classification_evidence(evidence),
                 "template_qrs_reviewed_bucket_ids": sorted(template_reviewed),
                 "last_feedback": feedback,
                 "allowed_outputs": [
                     {"action": "inspect_rr", "bucket_id": "one current bucket ID",
                      "start_time": "optional", "end_time": "optional"},
                     {"action": "refine_bucket", "bucket_id": "inspected current bucket ID",
                      "early_beat_orders": "exact IDs from the RR chart, or use threshold_ms",
                      "reason": "why the previous bucket mixes timing subgroups"},
                     {"action": "more_evidence", "requests": [
                         {"bucket_id": "one current bucket ID"}]},
                     {"action": "inspect_template_qrs", "bucket_id": "one early bucket ID"},
                     {"action": "assign", "assignments": [
                         {"bucket_id": "one or more pending bucket IDs", "symbol": "N|S|V|Af|Se|Ve|U",
                          "reason": "evidence-based explanation"}]}]}
        action = provider.decide(instructions=(
            "You are the beat-classification Agent. Timing candidates came from your RR chart decisions; "
            "they are not diagnoses. Use morphology and available evidence to choose N/S/V/Af/Se/Ve/U. "
            "Symbol semantics are strict: S=supraventricular premature beat, V=ventricular premature beat; "
            "Se=supraventricular escape beat, Ve=ventricular escape beat. An early timing candidate is "
            "not an escape beat and must never be labeled Se or Ve. "
            "For an early bucket, a usable wide QRS in any lead overrides narrow readings in other leads "
            "as width evidence, but width alone cannot establish ventricular origin: supraventricular "
            "beats may conduct aberrantly. Compare with this patient's N and check whether an apparent P "
            "is independent of the previous beat's T wave. A narrow N-like early bucket supports S; "
            "a wide bucket with conflicting atrial evidence needs focused origin review. "
            "When the available evidence leaves S/V uncertain, you may call inspect_template_qrs "
            "yourself. It returns one image of the "
            "fused bucket template, overlaid with the patient's N template when available. "
            "After viewing it, explain your whole-bucket decision or keep U if unresolved. "
            "If QRS origin or member consistency is uncertain, request FeatureDB for chosen buckets or members. "
            + RR_VISUAL_RULE + " "
            "If a bucket with shared-track timing appears mixed on review, split the visually separate "
            "members before assigning S/V. A narrow QRS or P wave cannot establish premature timing. "
            "Check peak_integrity when available: a short RR pair summing to a normal interval "
            "with weak candidate R slopes may be an extra detection, not a real premature beat. "
            "FeatureDB measurements around such a point do not establish that an R peak exists; "
            "use U if validity remains uncertain. "
            "Omit beat_orders for a representative sample; to request specific members, use an array of integer beat orders. "
            "Check the full RR range against the FeatureDB sample RR range. If an early-timing bucket itself "
            "contains distinct short and long RR groups, inspect_rr on that bucket and refine_bucket using "
            "the chart-supported exact beat IDs or RR line before assigning a whole-bucket label. "
            "A remaining child with parent_residual_low_rr_count > 0 still contains beats as short as the "
            "selected early group; inspect and refine it if that subgroup is material. "
            "Do not call FeatureDB on every N bucket by default. Request it when your S/V decision "
            "needs QRS or N-shape evidence; a final local measurement records any disagreement "
            "without vetoing or rewriting your choice. "
            "A large local_rr_morph_overflow bucket contains many unrelated source templates. Give it a "
            "provisional label; the runtime will review its source templates separately before "
            "finalization. Do not spend FeatureDB calls trying to prove that whole container homogeneous. "
            "In FeatureDB, use only usable QRS boundaries for the width decision. A narrow lead "
            "cannot cancel a usable wide lead from the same beat; P.exist alone does not establish S. "
            "For a large non-overflow bucket that remains U, first inspect its RR chart and "
            "measure FeatureDB; then refine it if it mixes timing groups. "
            "Assign resolved pending buckets now; leave uncertain buckets pending for further review. "
            "The runtime will broadcast each bucket label to its members; mixed buckets must already be split."
        ), state=state, image_path=classification_chart_image)
        rounds += 1
        trace.append({"source": "llm", "phase": "classification", "round": rounds, "action": action})
        last_action = action
        save_trace()
        classification_chart_image = None
        if action.get("action") == "budget_stop":
            unresolved = [bid for bid in tools.buckets if bid not in proposals]
            proposals.update({bid: {"bucket_id": bid, "symbol": "U",
                "reason": "U: LLM token budget exhausted before classification"}
                for bid in unresolved})
            trace.append({"source": "local_resolution", "phase": "classification",
                          "reason": "token_budget", "unresolved_bucket_ids": unresolved})
            final_assignments = list(proposals.values())
            break
        if action.get("action") == "inspect_rr":
            bid = str(action.get("bucket_id") or "")
            if bid not in tools.buckets:
                feedback = "Choose an existing pending bucket."
                continue
            window = {key: action[key] for key in ("start_time", "end_time") if action.get(key)}
            if bid in tools.chart_by_bucket and not window:
                cached = tools.chart_by_bucket[bid]
                classification_chart_image = cached["payload"].get("image_path")
                reviewed = any(item.get("ok") and item.get("bucket_id") == bid
                               for item in evidence.values())
                if not reviewed and len(tools.buckets[bid].beat_orders) >= 16:
                    result = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
                    trace.append({"source": "required_evidence", "tool": "get_bucket_featuredb",
                                  "bucket_id": bid, "ok": result.get("ok"),
                                  "artifact_id": result.get("artifact_id")})
                    if result.get("ok"):
                        evidence[f"repeated_chart:{bid}"] = {k: v for k, v in result.items()
                                                             if k not in {"artifact_id", "image_path"}}
                    else:
                        unavailable_evidence.add(bid)
                feedback = ("This RR chart is already available and is shown again. "
                            "Its bucket summary and any new FeatureDB measurement are in the state. "
                            "Choose assign or refine_bucket for this bucket; another identical inspect adds no evidence.")
                save_trace()
                continue
            result = tools.handle("get_bucket_rr_trend", {"bucket_id": bid, **window})
            trace.append({"source": "tool", "tool": "get_bucket_rr_trend", "bucket_id": bid,
                          "ok": result.get("ok"), "artifact_id": result.get("artifact_id")})
            classification_chart_image = result.get("image_path") if result.get("ok") else None
            feedback = ("RR chart is now available. Refine this bucket if its timing groups differ."
                        if result.get("ok") else str(result.get("error") or "RR chart failed"))
            save_trace()
            continue
        if action.get("action") == "refine_bucket":
            bid = str(action.get("bucket_id") or "")
            if bid not in tools.buckets or bid not in tools.chart_by_bucket or bid in proposals:
                feedback = "Inspect an unresolved current bucket's RR chart before refining it."
                continue
            split_args = {"bucket_id": bid, "reason": str(action.get("reason") or "").strip()}
            if action.get("early_beat_orders") is not None:
                split_args["early_beat_orders"] = action["early_beat_orders"]
            elif action.get("threshold_ms") is not None:
                split_args["threshold_ms"] = action["threshold_ms"]
            result = tools.handle("split_bucket_by_rr_evidence", split_args)
            trace.append({"source": "tool", "tool": "split_bucket_by_rr_evidence",
                          "parent_bucket_id": bid, "ok": result.get("ok"), "result": result})
            if result.get("error_code") == "suspected_extra_r":
                proposals[bid] = {"bucket_id": bid, "symbol": "U",
                    "reason": "U: possible extra R detections; RR split cannot establish early beats"}
                feedback = "Peak integrity rejected the early split; that bucket is U. Continue other buckets."
            else:
                feedback = ("Refinement created two unclassified child buckets; review both before final assignment."
                            if result.get("ok") else str(result.get("error") or "RR refinement failed"))
            save_trace()
            continue
        if action.get("action") == "inspect_template_qrs":
            bid = str(action.get("bucket_id") or "")
            if (bid not in tools.buckets or bid in proposals or
                    tools.buckets[bid].candidate_group != "early_timing_candidate"):
                feedback = "Choose one pending early bucket for template QRS inspection."
                continue
            if bid in template_reviewed:
                feedback = "This bucket's template image was already shown. Use it to assign or request different evidence."
                continue
            normal_proposals = [tools.buckets[item["bucket_id"]] for item in proposals.values()
                                if item.get("symbol") == "N" and item.get("bucket_id") in tools.buckets]
            reference = (max(normal_proposals, key=lambda bucket: len(bucket.beat_orders))
                         if normal_proposals else max(
                             (bucket for bucket in tools.buckets.values()
                              if bucket.bucket_id != bid and bucket.candidate_group in {"N", "timing_other"}),
                             key=lambda bucket: len(bucket.beat_orders), default=None))
            result = render_bucket_template_qrs(tools, bid,
                reference.bucket_id if reference is not None else None)
            trace.append({"source": "tool", "phase": "classification",
                          "tool": "inspect_template_qrs", "bucket_id": bid,
                          "reference_bucket_id": reference.bucket_id if reference else None,
                          "ok": result.get("ok"), "artifact_id": result.get("artifact_id"),
                          "error": result.get("error")})
            if result.get("ok"):
                template_reviewed.add(bid)
                classification_chart_image = result["image_path"]
                feedback = ("The requested fused template image is attached. "
                            "Compare it with the shown N reference and decide S, V or U; "
                            "do not treat an apparent P as independent without evidence.")
            else:
                feedback = str(result.get("error") or "Template image unavailable")
            save_trace()
            continue
        if action.get("action") == "more_evidence":
            requests = action.get("requests") or []
            new_count = 0
            errors = []
            for request in requests:
                if not isinstance(request, dict) or request.get("bucket_id") not in tools.buckets:
                    continue
                selection = request.get("beat_orders")
                if isinstance(selection, str):
                    if "all" in selection.lower() and len(tools.buckets[request["bucket_id"]].beat_orders) <= 16:
                        selection = list(tools.buckets[request["bucket_id"]].beat_orders)
                    else:
                        selection = None
                if selection is not None and not isinstance(selection, list):
                    selection = None
                key = json.dumps([request.get("bucket_id"), selection], sort_keys=True)
                if key in seen_requests:
                    continue
                seen_requests.add(key)
                args = {"bucket_id": request["bucket_id"]}
                if selection:
                    args["beat_orders"] = selection
                result = tools.handle("get_bucket_featuredb", args)
                trace.append({"source": "tool", "tool": "get_bucket_featuredb",
                              "arguments": args, "ok": result.get("ok"),
                              "artifact_id": result.get("artifact_id")})
                evidence[key] = {k: v for k, v in result.items() if k not in {"artifact_id", "image_path"}}
                if result.get("ok"):
                    new_count += 1
                else:
                    errors.append(f"{request['bucket_id']}: {result.get('error')}")
            feedback = (f"Measured {new_count} new FeatureDB requests. Review these results and assign, "
                        "or request a genuinely new member set." if new_count else
                        "No new FeatureDB measurement succeeded; assign from existing evidence or request valid new members.")
            if errors:
                feedback += " Errors: " + "; ".join(errors[:3])
            save_trace()
            continue
        if action.get("action") != "assign":
            feedback = "Return inspect_template_qrs, more_evidence, inspect_rr, refine_bucket or assign."
            continue
        assignments = action.get("assignments")
        ids = [item.get("bucket_id") for item in assignments if isinstance(item, dict)] if isinstance(assignments, list) else []
        pending_ids = set(tools.buckets) - set(proposals)
        if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(tools.buckets):
            feedback = "Assign distinct current bucket IDs; unknown or repeated IDs are invalid."
            continue
        # A model may resend the full proposed table after only some rows were
        # accepted. Keep accepted rows immutable and assess just the pending ones.
        assignments = [item for item in assignments if item["bucket_id"] in pending_ids]
        if not assignments:
            feedback = "Those buckets were already accepted. Pending: " + ", ".join(sorted(pending_ids))
            continue
        if any(item.get("symbol") not in {"N", "S", "V", "Af", "Se", "Ve", "U"}
               or not str(item.get("reason") or "").strip() for item in assignments):
            feedback = "Every assignment needs a valid symbol and nonempty evidence-based reason."
            continue
        assignments, changed = reconcile_peak_integrity_assignments(
            assignments, tools.buckets, tools.chart_by_bucket)
        for bid in changed:
            trace.append({"source": "local_resolution", "phase": "classification",
                          "bucket_id": bid, "symbol": "U", "reason": "suspected_extra_r"})
        escape_on_early = escape_on_early_assignments(assignments, tools.buckets)
        if escape_on_early:
            feedback = ("Symbol semantics error: Se and Ve mean escape beats, not premature beats. "
                        "Early timing candidate buckets cannot be Se/Ve: " + ", ".join(escape_on_early))
            continue
        requires_split = {
            item["bucket_id"] for item in assignments
            if item["symbol"] in {"S", "V"}
            and any(tools.buckets[item["bucket_id"]].features.get(key)
                    for key in ("rr_shared_track", "rr_local_remainder"))
        }
        overflow_parents = {item["bucket_id"] for item in assignments
                            if "__local_rr_morph_overflow" in item["bucket_id"]
                            and len(tools.buckets[item["bucket_id"]].beat_orders) > 256}
        missing_evidence = missing_assignment_evidence(
            [item for item in assignments if item["bucket_id"] not in overflow_parents],
            tools.buckets, evidence, tools.chart_by_bucket, unavailable_evidence)
        if missing_evidence or requires_split:
            pending_evidence = set(missing_evidence) | requires_split
            ready = [item for item in assignments if item["bucket_id"] not in pending_evidence]
            proposals.update({item["bucket_id"]: item for item in ready})
            if ready:
                trace.append({"source": "local_resolution", "phase": "classification",
                              "reason": "accepted rows with sufficient evidence",
                              "accepted_bucket_ids": [item["bucket_id"] for item in ready]})
            reviewed = {item.get("bucket_id") for item in evidence.values() if item.get("ok")}
            acquired = []
            for item in assignments:
                bid = item["bucket_id"]
                if bid not in missing_evidence:
                    continue
                if bid not in tools.chart_by_bucket:
                    result = tools.handle("get_bucket_rr_trend", {"bucket_id": bid})
                    trace.append({"source": "required_evidence", "tool": "get_bucket_rr_trend",
                                  "bucket_id": bid, "ok": result.get("ok"),
                                  "artifact_id": result.get("artifact_id")})
                    if not result.get("ok"):
                        unavailable_evidence.add(bid)
                        acquired.append(f"RR chart unavailable for {bid}")
                        continue
                    classification_chart_image = result.get("image_path")
                    acquired.append(f"RR chart for {bid}")
                if bid not in reviewed:
                    result = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
                    trace.append({"source": "required_evidence", "tool": "get_bucket_featuredb",
                                  "bucket_id": bid, "ok": result.get("ok"),
                                  "artifact_id": result.get("artifact_id")})
                    if not result.get("ok"):
                        unavailable_evidence.add(bid)
                        acquired.append(f"FeatureDB unavailable for {bid}")
                        continue
                    evidence[f"required:{bid}"] = {k: v for k, v in result.items()
                                                   if k not in {"artifact_id", "image_path"}}
                    acquired.append(f"FeatureDB for {bid}")
            feedback = f"Accepted {len(ready)} ready assignments."
            if missing_evidence:
                feedback += (" Required evidence is now available: " + ", ".join(acquired)
                             if acquired else " Reconsider pending U buckets using the available evidence.")
            if requires_split:
                feedback += (" Inspect the relevant window and select only distinct early points before S/V: "
                             + ", ".join(sorted(requires_split)))
            save_trace()
            continue
        proposals.update({item["bucket_id"]: item for item in assignments})
        if len(proposals) == len(tools.buckets):
            final_assignments = list(proposals.values())
            break
        feedback = f"Accepted {len(assignments)} assignments; {len(tools.buckets)-len(proposals)} buckets remain pending."
        save_trace()
    if final_assignments is None:
        unresolved = [bid for bid in tools.buckets if bid not in proposals]
        proposals.update({bid: {"bucket_id": bid, "symbol": "U",
            "reason": "U: LLM round budget exhausted before classification"}
            for bid in unresolved})
        final_assignments = list(proposals.values())
        trace.append({"source": "local_resolution", "phase": "classification",
                      "reason": "round_budget", "unresolved_bucket_ids": unresolved})
        save_trace()
    overflow_parents = [item["bucket_id"] for item in final_assignments
                        if "__local_rr_morph_overflow" in item["bucket_id"]
                        and len(tools.buckets[item["bucket_id"]].beat_orders) > 256]
    ordinary_assignments = [item for item in final_assignments
                            if item["bucket_id"] not in overflow_parents]
    prepare_provisional_n_reference(tools, ordinary_assignments, trace)
    committed = audit_early_origin(tools, ordinary_assignments, trace,
                                   "classification", template_reviewed)
    assigned = tools.handle("assign_bucket_labels", {"assignments": committed})
    if not assigned.get("ok"):
        raise RuntimeError(f"Batch assignment failed: {assigned.get('error')}")
    if overflow_parents:
        rounds = review_large_overflow(tools, provider, trace, save_trace,
                                       rounds=rounds, max_rounds=max_rounds,
                                       parent_ids=overflow_parents)
    finalized = tools.handle("finalize_leaf_labels", {})
    if not finalized.get("ok"):
        raise RuntimeError(f"Finalization failed: {finalized.get('error')}")
    trace.append({"source": "local_execution", "tool": "assign_bucket_labels", "result": assigned})
    trace.append({"source": "local_execution", "tool": "finalize_leaf_labels", "result": finalized})
    save_trace()
    summary = tools.summary_from_outputs()
    local_resolutions = [item for item in trace if item.get("source") == "local_resolution"]
    unresolved = local_resolutions
    termination = completion_status(trace, tools.buckets, len(tools.leaf),
                                    int(summary.get("symbol_counts", {}).get("U") or 0))
    raw = {"schema": LEAF_SCHEMA, "node_id": node.node_id, "decision": LEAF_DONE,
           "leaf_strategy": "morphology buckets; Agent RR-chart timing plan; on-demand FeatureDB; batched labels",
           "supporting_evidence": ["local_rr_leaf_rr_overview", *[str(item.get("reason") or "")
                                                     for item in timing_plan["decisions"]]],
           "unresolved_questions": [str(item.get("reason") or "unresolved")
                                    for item in unresolved],
           "confidence": "low" if unresolved else "medium",
           "outputs": summary.get("outputs", {})}
    decision = validate_leaf_decision(raw, node, summary)
    raw_artifact = store.write_json("leaf_llm_raw_response", {"final": raw, "trace": trace},
        Path("nodes") / node.node_id / "leaf_resolution" / "local_rr_trend_llm_raw_response.json", node_id=node.node_id)
    artifact = store.write_json("leaf_decision", decision,
        Path("nodes") / node.node_id / "leaf_resolution" / "local_rr_leaf_tools_decision.json", node_id=node.node_id)
    _apply_leaf_decision(node, decision, raw_artifact["artifact_id"], artifact["artifact_id"])
    state_path = live_path.with_name("trend_state.json")
    state_path.write_text(json.dumps({"schema": "holter_reader_leaf_trend_state_v1",
        "node_id": node.node_id, "termination": termination, "actions": trace,
        "timing_plan": timing_plan, "splits": tools.trend_splits,
        "outputs": decision["outputs"]}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    usage = list(getattr(provider, "usage_log", []))
    metrics = {"llm_rounds": rounds, "active_tool_attempts": len(tools.executed_tools),
               "llm_token_totals": {"total_tokens": sum(int(item.get("total_tokens") or 0)
                                                       for item in usage)}}
    metrics_path = state_path.with_name("trend_metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**decision, "state_path": str(state_path),
            "metrics_path": str(metrics_path),
            "summary": {**decision.get("summary", {}), "termination": termination}}
