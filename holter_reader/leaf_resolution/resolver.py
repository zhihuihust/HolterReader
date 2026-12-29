"""Resolve morphology buckets with an Agent-selected evidence loop."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from holter_reader.rhythm import normalize_rhythm_label

from holter_reader.leaf_resolution.apply_decision import _apply_leaf_decision
from holter_reader.leaf_resolution.validation import validate_leaf_decision
from holter_reader.leaf_resolution.leaf_models import LEAF_DONE, LEAF_SCHEMA, LEAF_SYMBOLS, LeafBucket
from holter_reader.leaf_resolution.beat_tools import LeafTools
from holter_reader.leaf_resolution.temporal_core import af_core_candidates, sustained_af_episode_candidates
from holter_reader.leaf_resolution.event_state import LeafResolutionState
from holter_reader.leaf_resolution.origin_rules import QRS_WIDE_MS
from holter_reader.leaf_resolution.provider import decision_kwargs
from holter_reader.leaf_resolution.rr_evidence import render_reflection_rr_chart
from holter_reader.leaf_resolution.leaf_tools import (RR_VISUAL_RULE, TrendLeafTools, chart_covers_bucket,
                          overview_consistency_flags)


SYMBOLS = LEAF_SYMBOLS
OVERFLOW_METHODS = ("overflow", "local_rr_morphology_overflow")
MAX_BATCH_ACTIONS = 6
MAX_SESSION_PROMPT_TOKENS = 45_000
MAX_BATCH_INSPECT_RR = 4
MAX_DETAILED_BUCKETS = 12
MAX_VISIBLE_PENDING = 30
MAX_SPLIT_EARLY_DEPTH = 2
MAX_REMAINING_SPLITS = 6
MIN_SPLIT_EARLY_BEATS = 4
ACTIONS = [
    {"action": "overview"},
    {"action": "screen_af", "reason": "..."},
    {"action": "inspect_rr", "bucket_id": "id", "start_time": "optional", "end_time": "optional"},
    {"action": "measure", "bucket_id": "id", "beat_orders": "optional"},
    {"action": "confirm_early", "bucket_id": "id", "rr_pattern": "separate_short_points", "reason": "..."},
    {"action": "split_early", "bucket_id": "id", "rr_pattern": "separate_short_points",
     "early_beat_orders": [0], "threshold_ms": "optional RR line from inspected chart",
     "start_time": "optional", "end_time": "optional", "reason": "..."},
    {"action": "expand", "bucket_id": "overflow id"},
    {"action": "assign", "assignments": [
        {"bucket_id": "id", "symbol": "one label from this bucket's status.next_actions", "reason": "..."}]},
]
INSTRUCTIONS = (
    "Resolve pending morphology groups using their RR overview and status.next_actions. "
    "Batch up to 25 clean buckets per assign call (including compact entries) so JSON stays compact. "
    "Expand overflow and inspect material timing flags before assigning N/U. " + RR_VISUAL_RULE +
    " A shared rate change means only ONE continuous rhythm track exists in that time window "
    "(the upper baseline disappears as rate rises); if an upper main rhythm track continues above "
    "a separate lower band (e.g., bigeminy/trigeminy), points in that lower band are EARLY even "
    "when multiple templates/colors appear together in that lower band."
    " Use confirm_early only for an entire group on a full chart. "
    "Use split_early only when listed "
    f"({MIN_SPLIT_EARLY_BEATS}+ beats, early depth < {MAX_SPLIT_EARLY_DEPTH}, "
    f"remaining splits < {MAX_REMAINING_SPLITS}). It "
    "takes either visible early_beat_orders OR a threshold_ms chosen visually from the inspected "
    "chart. For a bucket-wide bimodal lower RR band, inspect and split_early over the full bucket "
    "span (omit start_time/end_time) so all premature beats in that band are split together. "
    "Measure early groups before S/V; premature supraventricular beats with narrow/normal QRS are S (not N). "
    "V requires FeatureDB origin V, which rules out S. "
    "With origin S or U, consider S if member P/PR/QRS and similarity to patient N support it. "
    "If uncertain, inspect a narrower window or assign U. Se/Ve require delayed "
    "timing and morphology evidence. If the RR scatter shows sustained absolute irregularity "
    "suggesting possible AF/AFL, you may call screen_af once to run RR2D AF screening. "
    "Screening only identifies candidates. Review P/PR/QRS with measure and use only the labels "
    "listed in each bucket's next_actions. Return one JSON object, either a single action or "
    '{"actions": [act1, act2, ...]} with up to 6 ordered actions and at most 4 inspect_rr calls. '
    "Batch independent work: expand overflow and inspect up to 4 flagged buckets, confirm_early "
    "then measure a bucket whose chart you saw, or measure several early buckets and assign ready ones. "
    "Combine all ready bucket assignments into ONE assign action per turn (never emit multiple assign actions), "
    "and keep every reason concise (<= 25 words) to prevent output truncation. "
    "New charts arrive NEXT turn in inspection order, followed by any refreshed overview. "
    "After a session reset the overview comes first, followed by retained pending charts. "
    "Wait to view the chart before confirm_early, split_early or assign on that bucket. "
    "Act on inspected buckets (confirm_early, split_early, measure, or assign) on the very next turn "
    "before inspecting more buckets so charts stay fresh in context. "
    "Use pending_summary for current status and updated_details to replace earlier evidence. "
    "You may include regional_summary and event_updates. Each event needs event_id, kind "
    "(af_afl/atrial/ventricular), start_time, end_time, status (candidate/confirmed/rejected), "
    "reason, and evidence_refs. Unconfirmed events remain tentative."
)
REFLECTION_INSTRUCTIONS = (
    "Review the leaf RR plot colored by assigned labels. Compare the visible timing tracks with "
    "the bucket summaries and trigger reasons. Return one JSON action: confirm_finalize if the "
    "labels are consistent or uncertainty is justified, or reopen 1–3 specific buckets with a "
    "reason to recheck their evidence. Do not relabel directly. This is the only reflection turn."
)


def _screened_af_cores(tools, result):
    """Use the same temporal core and half-open boundaries in both Leaf paths."""
    screen = result
    if "windows" not in screen:
        path = tools.store.root / "nodes" / tools.node.node_id / "tools" / "rr2d_af_filter.json"
        try:
            screen = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"RR2D screening output unavailable: {exc}") from exc
    windows = screen["windows"]
    cores = sustained_af_episode_candidates(tools.leaf, windows, screen.get("events", []))
    if not cores:
        cores = [item for item in af_core_candidates(tools.leaf, windows)
                 if item["boundary_refined"] and item["beat_count"] >= 20
                 and item["strong_window_count"] >= 2]
    times = pd.to_datetime(tools.leaf["r_timestamp"])
    orders = set()
    for interval in cores:
        mask = (times >= pd.Timestamp(interval["start_time"])) & (times < pd.Timestamp(interval["end_time"]))
        orders.update(tools.leaf.loc[mask, "beat_order"].astype(int))
    return cores, orders


class AdaptiveLeafTools(TrendLeafTools):
    def expand_overflow_templates(self, bucket_id: str, *, max_remainder_beats: int = 0,
                                  max_expanded_templates: int | None = 12,
                                  min_template_beats: int = 10) -> dict:
        return super().expand_overflow_templates(
            bucket_id, max_remainder_beats=max_remainder_beats,
            max_expanded_templates=max_expanded_templates, min_template_beats=min_template_beats)

    def handle(self, tool_name, args):
        if tool_name in {"assign_bucket_labels", "finalize_leaf_labels"}:
            # The adaptive loop validates assignments and disposes of all buckets.
            return LeafTools.handle(self, tool_name, args)
        return super().handle(tool_name, args)


def _partition(tools):
    pending, resolved = {}, []
    for bucket in tools.buckets.values():
        if all(order in tools.assignments for order in bucket.beat_orders):
            resolved.append({"id": bucket.bucket_id, "label": bucket.symbol})
        else:
            pending[bucket.bucket_id] = bucket
    return pending, resolved


def _assignment_error(item, symbol):
    """Use the same evidence gates for advertised and submitted labels."""
    bid, status = item["id"], item["status"]
    if symbol == "Af":
        if item["timing"] != "af_candidate":
            return f"{bid}: Af requires screen_af candidate evidence on this bucket"
        if not status["has_featuredb"]:
            return f"{bid}: AF candidate requires measure(bucket_id='{bid}') to review P/PR/QRS before assigning Af"
    elif symbol in ("N", "U"):
        if status["needs_expand"]:
            return (f"{bid}: call expand(bucket_id='{bid}') before assigning {symbol}; "
                    "use inspect_rr if expand produces no sub-buckets")
        if status["timing_flags"] and not status["has_chart"]:
            return (f"{bid}: inspect_rr required before assigning {symbol} due to visible "
                    "RR timing separation/low-tail subgroup")
        if symbol in ("N", "U") and status["has_early_timing"] and not status["has_featuredb"]:
            return (f"{bid}: early timing is confirmed; call measure(bucket_id='{bid}') to inspect "
                    "P/PR/QRS origin before assigning S, V, or U (premature supraventricular beats are S, not N)")
    elif symbol in ("S", "V"):
        if not status["has_early_timing"]:
            return f"{bid}: call inspect_rr then establish early timing using a listed action before assigning {symbol}"
        if not status["has_featuredb"]:
            return f"{bid}: early timing is established; call measure(bucket_id='{bid}') before assigning {symbol}"
        origin = status["featuredb_origin"]
        measurement = item.get("featuredb") or {}
        rule = measurement.get("origin_resolution_if_early")
        if (symbol == "V" and origin != "V") or (symbol == "S" and origin == "V"):
            reason = rule.get("reason") if isinstance(rule, dict) else None
            limit = reason or measurement.get("interpretation_limit") or "insufficient template support"
            alternative = "consider S if member evidence supports it" if symbol == "V" else "review for V"
            return (f"{bid}: FeatureDB origin_resolution_if_early is {origin or 'U'} ({limit}); "
                    f"{alternative}, inspect a narrower window or assign U instead of whole-bucket {symbol}")
        if symbol == "S" and origin != "S" and isinstance(rule, dict):
            counts = rule.get("width_counts") or {}
            narrow = int(counts.get("narrow") or 0)
            if (not rule.get("normal_reference_wide")
                    and not rule.get("wide_template_contradicted")
                    and not rule.get("fused_template_atrial_concordant")
                    and int(rule.get("n_like_count") or 0) == 0):
                if rule.get("fused_template_wide_leads") and int(counts.get("wide") or 0) > narrow:
                    return (f"{bid}: wide fused template, predominantly wide members and non-N morphology "
                            "do not support whole-bucket S. Assign U or inspect a narrower window.")
                # Suspect boundaries can exclude every wide lead from the origin rule.
                leads = (measurement.get("fused_template") or {}).get("leads") or {}
                if narrow == 0 and any(isinstance(lead.get("qrs_ms"), (int, float))
                                       and lead["qrs_ms"] >= QRS_WIDE_MS for lead in leads.values()):
                    return (f"{bid}: wide raw fused QRS without narrow or N-like members "
                            "does not support whole-bucket S. Assign U or inspect a narrower window.")
    elif symbol in ("Se", "Ve"):
        if status["has_early_timing"]:
            return f"{bid}: early timing contradicts {symbol}; review S/V or assign U"
        if not status["has_chart"]:
            return f"{bid}: call inspect_rr to review delayed timing before assigning {symbol}"
        chart = item.get("chart") or {}
        q50 = (chart.get("rr_quantiles_ms") or {}).get("50")
        ref_q50 = (chart.get("reference_rr_quantiles_ms") or {}).get("50")
        if (isinstance(q50, (int, float)) and isinstance(ref_q50, (int, float))
                and q50 < ref_q50):
            return (f"{bid}: median RR ({q50:.0f} ms) is shorter than reference ({ref_q50:.0f} ms), "
                    f"which contradicts delayed escape {symbol}; inspect full chart for confirm_early/split_early or assign N/U")
        if not status["has_featuredb"]:
            return f"{bid}: call measure(bucket_id='{bid}') before assigning {symbol}"
    return None


def _can_split_early(beats, split_depth, remaining_split_count=0):
    return (beats >= MIN_SPLIT_EARLY_BEATS and split_depth < MAX_SPLIT_EARLY_DEPTH
            and remaining_split_count < MAX_REMAINING_SPLITS)


def _next_actions(item):
    status = item["status"]
    af_candidate = item["timing"] == "af_candidate"
    if status["needs_expand"] and not af_candidate:
        return ["expand"]
    full_chart = status["has_chart"] and item["chart"]["bucket_beat_count_in_window"] == item["beats"]
    actions = [] if full_chart else ["inspect_rr"]
    if status["needs_expand"]:
        actions.insert(0, "expand")
    if (af_candidate or status["has_early_timing"]) and not status["has_featuredb"]:
        actions.insert(0, "measure")
    if status["has_chart"]:
        if not status["has_early_timing"]:
            if full_chart:
                actions.append("confirm_early")
            if not status["has_featuredb"] and not af_candidate:
                actions.append("measure")
        features = item.get("features") or {}
        split_depth = int(features.get("split_depth") or 0)
        remaining_split_count = int(features.get("remaining_split_count") or 0)
        if _can_split_early(item["beats"], split_depth, remaining_split_count):
            actions.append("split_early")
    labels = [symbol for symbol in SYMBOLS if not _assignment_error(item, symbol)]
    if labels:
        actions.append(f"assign({'|'.join(labels)})")
    return actions


def _pending_view(items, latest):
    """Limit only the provider payload. Keep full evidence for every assignment check."""
    if len(items) <= MAX_DETAILED_BUCKETS:
        return list(items.values())

    def priority(item):
        status = item["status"]
        reviewed = status["has_chart"] or status["has_early_timing"] or status["has_featuredb"]
        flagged = status["needs_expand"] or bool(status["timing_flags"])
        return reviewed, item["id"] == latest and reviewed, flagged, item["beats"]

    ranked = sorted(items.values(), key=priority, reverse=True)
    pending = ranked[:MAX_DETAILED_BUCKETS]
    for item in ranked[MAX_DETAILED_BUCKETS:MAX_VISIBLE_PENDING]:
        quantiles = (item["rr_overview"] or {}).get("rr_quantiles_ms") or {}
        pending.append({"id": item["id"], "beats": item["beats"], "timing": item["timing"],
                        "rr_q50_ms": quantiles.get("50"),
                        "status": {"next_actions": item["status"]["next_actions"]}})
    return pending


class _Review:
    """Evidence belongs to one bucket membership and never transfers to its children."""

    def __init__(self, tools, call):
        self.tools = tools
        self.call = call
        self.reviewed = {}
        self.evidence = {}
        self.expanded_failed_ids = set()
        self.af_screen = None
        self.refresh_overview()

    def screen_af(self):
        if self.af_screen is not None:
            raise ValueError("AF screening was already run on this leaf.")
        self.af_screen = {"intervals": [], "candidate_beat_count": 0, "af_candidate_buckets": [],
                          "error": "RR2D screening did not complete"}
        # The underlying filter marks broad events as AF. Only refined pending
        # members may change group here, including when the filter fails.
        original_groups = self.tools.candidate_group_by_order.copy()
        try:
            result = self.call("run_rr2d_af_filter", {})
        finally:
            self.tools.candidate_group_by_order = original_groups
        cores, af_orders = _screened_af_cores(self.tools, result)
        pending, _ = _partition(self.tools)
        candidates = []
        for bid, bucket in pending.items():
            members = set(bucket.beat_orders)
            overlap = sorted(members & af_orders)
            if not overlap:
                continue
            remainder = sorted(members - af_orders)
            if remainder:
                del self.tools.buckets[bid]
                self._forget_bucket(bid)
                features = {**bucket.features, "bucket_method": "af_screen_split", "parent_bucket_id": bid}
                candidate_id, other_id = f"{bid}__af_cand", f"{bid}__non_af"
                self.tools.buckets[candidate_id] = LeafBucket(candidate_id, "af_candidate", overlap,
                                                               features=features.copy())
                self.tools.buckets[other_id] = LeafBucket(other_id, bucket.candidate_group, remainder,
                                                           features=features.copy())
                self.tools.candidate_group_by_order.update(dict.fromkeys(remainder, bucket.candidate_group))
            else:
                candidate_id = bid
                bucket.candidate_group = "af_candidate"
            self.tools.candidate_group_by_order.update(dict.fromkeys(overlap, "af_candidate"))
            candidates.append(candidate_id)
        self.af_screen = {"intervals": cores, "candidate_beat_count": len(af_orders),
                          "af_candidate_buckets": candidates}

    def _forget_bucket(self, bid):
        self.reviewed.pop(bid, None)
        self.evidence.pop(bid, None)
        self.tools.chart_by_bucket.pop(bid, None)
        self.expanded_failed_ids.discard(bid)

    def refresh_overview(self):
        result = self.call("get_leaf_rr_overview", {})
        self.image = result["image_path"]
        self.set_overview_stats(result["buckets"])

    def set_overview_stats(self, rows):
        self.overview = {row["bucket_id"]: {k: row.get(k) for k in (
            "rr_quantiles_ms", "low_tail_gaps_ms", "context_reference_gap_ms",
            "max_consecutive_same_bucket_beats", "adjacent_to_dominant_template_fraction",
            "low_rr_members_truncated")} for row in rows}
        flags = overview_consistency_flags(rows, self.tools.leaf,
            {b.bucket_id: b.beat_orders for b in self.tools.buckets.values()})
        self.flags = {}
        primary_flags = {"within_bucket_low_tail_gap", "short_interleaved_band", "short_interleaved_template"}
        for flag in flags:
            kind = flag["kind"]
            bid = flag["bucket_id"]
            if kind not in primary_flags or flag.get("minor_tail"):
                continue
            if kind == "short_interleaved_template" and len(self.tools.buckets[bid].beat_orders) < 3:
                continue
            self.flags.setdefault(bid, []).append(kind)

    def compact_images(self, active, turn_images):
        """Keep only pending RR charts that will be visible in the new session."""
        charts = self.tools.chart_by_bucket
        paths = {bid: charts[bid]["payload"].get("image_path") for bid in active
                 if bid in self.reviewed and bid in charts}
        recent = {path: index for index, path in enumerate(turn_images)}

        def priority(bid):
            return (recent.get(paths[bid], len(recent)), not self.flags.get(bid),
                    -len(active[bid].beat_orders))

        kept = []
        for bid in sorted(paths, key=priority):
            path = paths[bid]
            if path and path != self.image and path not in kept:
                kept.append(path)
                if len(kept) == MAX_BATCH_INSPECT_RR:
                    break
        for bid in active:
            if paths.get(bid) not in kept:
                self.reviewed.pop(bid, None)
                charts.pop(bid, None)
        return [self.image, *kept]

    def pending_item(self, bucket):
        bid = bucket.bucket_id
        measurement = self.evidence.get(bid)
        origin = (measurement or {}).get("origin_resolution_if_early")
        # FeatureDB emits a rule with a symbol and reason. Also accept a bare symbol.
        if isinstance(origin, dict):
            origin = origin.get("symbol")
        overflow = bucket.features.get("bucket_method") in OVERFLOW_METHODS
        status = {"has_chart": bid in self.reviewed,
                  "has_early_timing": bucket.candidate_group == "early_timing_candidate",
                  "has_featuredb": bid in self.evidence, "featuredb_origin": origin,
                  "needs_expand": overflow and bid not in self.expanded_failed_ids and bid not in self.reviewed,
                  "timing_flags": self.flags.get(bid, [])}
        item = {"id": bid, "beats": len(bucket.beat_orders), "timing": bucket.candidate_group,
                "features": {k: bucket.features.get(k) for k in (
                    "template_id", "bucket_method", "template_similarity_median")},
                "rr_overview": self.overview.get(bid), "chart": self.reviewed.get(bid),
                "featuredb": measurement, "status": status}
        item["features"]["split_depth"] = int(bucket.features.get("split_depth") or 0)
        item["features"]["remaining_split_count"] = int(bucket.features.get("remaining_split_count") or 0)
        status["next_actions"] = _next_actions(item)
        return item

    def collect(self, bucket, action):
        bid, name = bucket.bucket_id, action["action"]
        args = {"bucket_id": bid}
        window = {k: action[k] for k in ("start_time", "end_time") if action.get(k)}
        if name == "inspect_rr":
            result = self.call("get_bucket_rr_trend", {**args, **window})
            if result.get("reused"):
                raise ValueError(f"{bid}: this exact RR chart was already inspected; choose another "
                                 "listed action or inspect a narrower start_time/end_time window")
            self.reviewed[bid] = {k: result.get(k) for k in (
                "start_time", "end_time", "bucket_beat_count_in_window", "rr_quantiles_ms",
                "reference_rr_quantiles_ms", "gaps_at_least_30_ms", "context_reference_gap_ms",
                "low_tail_gaps_ms", "time_segments", "visible_members", "peak_integrity")}
            self.reviewed[bid]["low_rr_members"] = result.get("low_rr_members", [])[:24]
            return result["image_path"]
        if name == "measure":
            if action.get("beat_orders"):
                args["beat_orders"] = action["beat_orders"]
            result = self.call("get_bucket_featuredb", args)
            self.evidence[bid] = {k: result.get(k) for k in (
                "origin_resolution_if_early", "member_width_summary", "fused_template",
                "member_p_pr_summary", "member_qrs_boundary_quality", "rr_coverage",
                "normal_reference_width_summary", "normal_morphology_similarity", "interpretation_limit")}
            return None
        if name == "expand":
            if bucket.features.get("bucket_method") not in OVERFLOW_METHODS:
                raise ValueError(f"{bid}: expand requires an overflow bucket; call inspect_rr")
            try:
                self.call("expand_overflow_templates", args)
            except ValueError as exc:
                self.expanded_failed_ids.add(bid)
                raise ValueError(f"{bid}: expansion failed ({exc}); call inspect_rr") from exc
            if bid in self.tools.buckets:
                self.expanded_failed_ids.add(bid)
                return None
        elif name in ("confirm_early", "split_early"):
            if name == "split_early":
                split_depth = int(bucket.features.get("split_depth") or 0)
                remaining_split_count = int(bucket.features.get("remaining_split_count") or 0)
                if not _can_split_early(len(bucket.beat_orders), split_depth, remaining_split_count):
                    raise ValueError(f"{bid}: split_early depth/size limit reached "
                                     f"(depth {split_depth}, remaining_split_count {remaining_split_count}, "
                                     f"{len(bucket.beat_orders)} beats); "
                                     "call measure or assign directly")
            chart = self.tools.chart_by_bucket.get(bid)
            if not chart or bid not in self.reviewed:
                raise ValueError(f"{bid}: call inspect_rr before {name}")
            if action.get("rr_pattern") != "separate_short_points" or not _has_reason(action):
                raise ValueError(f"{bid}: provide rr_pattern=separate_short_points and a chart-based reason")
            if name == "confirm_early":
                if not chart_covers_bucket(chart, self.tools.leaf, bucket.beat_orders):
                    raise ValueError(f"{bid}: inspect_rr over the full bucket or choose another listed action")
                suspects = (chart["payload"].get("peak_integrity") or {}).get("suspected_extra_r_orders", [])
                if set(bucket.beat_orders).issubset(suspects):
                    raise ValueError(f"{bid}: all selected R peaks are doubtful. Review morphology or assign U.")
                if bucket.candidate_group != "early_timing_candidate":
                    # Pre-timing measurements omit the fused template needed for S/V.
                    self.evidence.pop(bid, None)
                bucket.candidate_group = "early_timing_candidate"
                for order in bucket.beat_orders:
                    self.tools.candidate_group_by_order[order] = bucket.candidate_group
                return None
            selection = {k: action[k] for k in ("early_beat_orders", "threshold_ms")
                         if action.get(k) is not None}
            self.call("split_bucket_by_rr_evidence", {**args, **window, **selection, "reason": action["reason"]})
        else:
            raise ValueError("Choose one listed action for a pending bucket.")

        self._forget_bucket(bid)
        return None


def _has_reason(row):
    return isinstance(row.get("reason"), str) and bool(row["reason"].strip())


def _validate_assignments(rows, items, assignment_error=_assignment_error):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Submit a nonempty assignments list with bucket_id, symbol and reason.")
    targets = Counter(row["bucket_id"] for row in rows
                      if isinstance(row, dict) and isinstance(row.get("bucket_id"), str))
    accepted, rejected = [], {}
    for row in rows:
        bid = row.get("bucket_id") if isinstance(row, dict) else None
        if not isinstance(bid, str) or bid not in items:
            rejected[None] = f"{bid}: specify a pending bucket_id"
        elif targets[bid] > 1:
            rejected[bid] = f"{bid}: submit only one assignment per bucket"
        elif row.get("symbol") not in SYMBOLS or not _has_reason(row):
            rejected[bid] = f"{bid}: provide a valid symbol and nonempty assignment reason"
        elif error := assignment_error(items[bid], row["symbol"]):
            rejected[bid] = error
        else:
            accepted.append(row)
    return accepted, rejected


def _record_rejection(counts, bid, name, reason):
    previous, count = counts.get(bid, (None, 0))
    key = (name, reason)
    count = count + 1 if previous == key else 1
    counts[bid] = (key, count)
    return count


def _normalize_actions(raw):
    """Separate round-level claims from ordered actions, including wrapped singles."""
    if not isinstance(raw, dict):
        return [], {}
    meta = {key: raw[key] for key in ("regional_summary", "event_updates") if key in raw}
    single = raw.get("action")
    if isinstance(single, str) and single.strip():
        return [raw], meta
    if isinstance(single, dict):
        single = {**meta, **single}
        if isinstance(single.get("action"), str) and single["action"].strip():
            return [single], {key: single[key] for key in ("regional_summary", "event_updates") if key in single}
    batch = raw.get("actions")
    if not isinstance(batch, list):
        return [], meta
    valid = [item for item in batch if isinstance(item, dict)
             and isinstance(item.get("action"), str) and item["action"].strip()]
    if len(valid) > MAX_BATCH_ACTIONS:
        meta["dropped"] = len(valid) - MAX_BATCH_ACTIONS
    return valid[:MAX_BATCH_ACTIONS], meta


def _normalize_action(raw):
    """Protected AF and reflection still consume exactly one action."""
    actions, meta = _normalize_actions(raw)
    if not actions:
        return raw, 0
    dropped = meta.pop("dropped", 0)
    return {**meta, **actions[0]}, len(actions) - 1 + dropped


def _reflection_triggers(tools, review, stalled_unresolved) -> list[str]:
    triggers = []
    if stalled_unresolved:
        triggers.append("stalled_buckets")
    u_beats = sum(row["symbol"] == "U" for row in tools.assignments.values())
    if u_beats >= 10 and u_beats / max(1, len(tools.leaf)) > .05:
        triggers.append("high_u_fraction")
    if any(len(b.beat_orders) >= 50 and b.symbol == "N" and review.flags.get(b.bucket_id)
           for b in tools.buckets.values()):
        triggers.append("flagged_large_n_bucket")
    return triggers


def _reflection_state(tools, review, stalled_unresolved, triggers, labels):
    stalled = set(stalled_unresolved)
    buckets = []
    for bid, bucket in tools.buckets.items():
        quantiles = review.overview.get(bid, {}).get("rr_quantiles_ms") or {}
        buckets.append({"id": bid, "beats": len(bucket.beat_orders), "assigned_symbol": bucket.symbol,
                        "rr_quantiles_ms": {q: quantiles.get(q) for q in ("10", "50", "90")},
                        "timing_flags": review.flags.get(bid, []),
                        "was_stalled": f"{bid}: stalled_bucket" in stalled})
    buckets.sort(key=lambda b: (b["was_stalled"], b["assigned_symbol"] == "U",
                                bool(b["timing_flags"]), b["beats"]), reverse=True)
    return {"phase": "reflection", "node_id": tools.node.node_id, "trigger_reasons": triggers,
            "label_counts": dict(Counter(labels.values())), "buckets": buckets[:MAX_VISIBLE_PENDING],
            "available_actions": [
                {"action": "confirm_finalize", "reason": "..."},
                {"action": "reopen", "bucket_ids": ["1 to 3 bucket IDs to re-review"], "reason": "..."}]}


def _reopen_buckets(action, tools, stagnation_counts, stalled_unresolved):
    if not isinstance(action, dict) or action.get("action") != "reopen":
        return []
    ids = action.get("bucket_ids")
    if not isinstance(ids, list):
        return []
    selected = list(dict.fromkeys(bid for bid in ids if isinstance(bid, str) and bid in tools.buckets))[:3]
    for bid in selected:
        bucket = tools.buckets[bid]
        for order in bucket.beat_orders:
            tools.assignments.pop(order, None)
        bucket.symbol, bucket.label_reason = "U", ""
        stagnation_counts.pop(bid, None)
        marker = f"{bid}: stalled_bucket"
        if marker in stalled_unresolved:
            stalled_unresolved.remove(marker)
    return selected


def _delta_state(state, previous, items, visible):
    """Send current visibility and the evidence changed by the preceding exchange."""
    delta = {key: state[key] for key in ("round", "node_id", "phase", "feedback")}
    delta.update(
        action_results=previous["action_results"],
        newly_resolved=previous["newly_resolved"],
        pending_total_count=len(items),
        pending_hidden_count=len(items) - len(visible),
        pending_summary=[{key: items[row["id"]][key] for key in ("id", "beats", "timing", "status")}
                         for row in visible],
        updated_details=[item for bid, item in items.items() if bid in previous["changed"]],
    )
    if previous.get("af_screen") is not None:
        delta["af_screen"] = previous["af_screen"]
    if state["phase"] == "reflection":
        delta.update(state)
    return delta


class _Batch:
    """One ordered exchange. All actions share a snapshot of charts already delivered."""

    def __init__(self, review, resolution, stagnation_counts, stalled_unresolved, entry):
        self.review = review
        self.tools = review.tools
        self.resolution = resolution
        self.counts = stagnation_counts
        self.stalled = stalled_unresolved
        self.entry = entry
        self.prior_charts = self.tools.chart_by_bucket.copy()
        self.inspected_this_round = set()
        self.inspections = 0
        self.consumed = set()
        self.changed = set()
        self.images = []
        self.notes = []
        self.latest = None
        self.overview_dirty = False
        self.stats_dirty = False
        self.screened = False

    def _skip_reason(self, bid, name):
        if not isinstance(bid, str):
            return None
        if bid in self.consumed:
            return f"{bid}: bucket was consumed earlier in this batch."
        if (name in ("confirm_early", "split_early", "assign")
                and bid in self.inspected_this_round and bid not in self.prior_charts):
            return (f"{bid}: View the newly generated RR chart in the next turn before "
                    "confirm_early/split_early/assign")
        return None

    def _assign(self, rows, active, result):
        eligible, skipped = [], []
        if isinstance(rows, list):
            for row in rows:
                bid = row.get("bucket_id") if isinstance(row, dict) else None
                reason = self._skip_reason(bid, "assign")
                if reason:
                    skipped.append(reason)
                else:
                    eligible.append(row)
        if skipped:
            result["skipped"] = skipped
            self.notes.extend(skipped)
            if not eligible:
                result["status"] = "skipped"
                return {}

        # A split can change the dominant reference even for an unrelated bucket.
        # Apply the same numerical gates now, but render only the final partition.
        if self.stats_dirty and any(isinstance(row, dict) and row.get("symbol") in ("N", "U")
                                    for row in eligible):
            self.review.set_overview_stats([summary for _, _, summary in self.tools._overview_rows()])
            self.stats_dirty = False
        items = {bid: self.review.pending_item(bucket) for bid, bucket in active.items()}
        accepted, rejected = _validate_assignments(eligible, items)
        if accepted:
            try:
                self.review.call("assign_bucket_labels", {"assignments": accepted})
            except ValueError as exc:
                rejected.update({row["bucket_id"]: str(exc) for row in accepted})
            else:
                self.entry["accepted"].extend(accepted)
                result["assigned_count"] = len(accepted)
                self.consumed.update(row["bucket_id"] for row in accepted)
        return rejected

    def _collect(self, bucket, action, result):
        bid, name = bucket.bucket_id, action["action"]
        # A second inspection may have changed the window. Only a chart seen
        # before this batch can authorize a threshold, member list or full review.
        charts = self.tools.chart_by_bucket
        if name in ("confirm_early", "split_early") and bid in self.inspected_this_round:
            new_chart = charts[bid]
            charts[bid] = self.prior_charts[bid]
            try:
                self.review.collect(bucket, action)
            finally:
                if bid in self.tools.buckets:
                    charts[bid] = new_chart
        else:
            image = self.review.collect(bucket, action)
            if image:
                self.inspected_this_round.add(bid)
                self.images.append(image)
                result["chart"] = len(self.images)
        self.latest = bid
        self.counts.pop(bid, None)
        self.changed.add(bid)
        if name == "expand" and bid in self.review.expanded_failed_ids:
            result["note"] = f"{bid}: no sub-buckets. Call inspect_rr or assign an available label."
            self.notes.append(result["note"])
        elif name == "measure":
            result["featuredb_origin"] = self.review.pending_item(bucket)["status"]["featuredb_origin"]

    def _reject(self, name, rejected, result):
        isolated = []
        for bid, reason in rejected.items():
            if bid is None:
                self.notes.append(reason)
                continue
            self.changed.add(bid)
            count = _record_rejection(self.counts, bid, name, reason)
            if count == 2:
                self.notes.append(f"Warning: {reason}. The next identical rejection without new "
                                  f"evidence will isolate {bid} as U.")
            elif count == 3:
                isolated.append({"bucket_id": bid, "symbol": "U",
                                 "reason": "Unresolved: repeated rejected action without new evidence"})
            else:
                self.notes.append(reason)
        if isolated:
            self.review.call("assign_bucket_labels", {"assignments": isolated})
            self.entry.setdefault("isolated", []).extend(isolated)
            for row in isolated:
                bid = row["bucket_id"]
                self.consumed.add(bid)
                self.stalled.append(f"{bid}: stalled_bucket")
                self.notes.append(f"{bid} isolated as U. Continue with the remaining buckets.")
        self.entry["rejected"].extend(rejected.values())
        result.update(status="rejected", error="; ".join(rejected.values()))

    def execute(self, action):
        active, _ = _partition(self.tools)
        name = action.get("action")
        bid = action.get("bucket_id")
        target = bid if isinstance(bid, str) and bid in active else None
        result = {"action": name, "bucket_id": bid, "status": "ok"}
        self.entry["action_results"].append(result)
        skip = None
        if name != "assign" or not action.get("assignments"):
            skip = self._skip_reason(bid, name)
        if name == "inspect_rr":
            self.inspections += 1
            if self.inspections > MAX_BATCH_INSPECT_RR:
                skip = f"{bid}: limit of {MAX_BATCH_INSPECT_RR} inspect_rr actions per turn."
        if skip:
            self.notes.append(skip)
            result.update(status="skipped", note=skip)
            return

        rejected = {}
        original_ids = set(self.tools.buckets)
        before = len(self.resolution.observations)
        try:
            if not name:
                raise ValueError("Missing action. Return one JSON object with a listed action.")
            if name == "assign":
                rejected = self._assign(action.get("assignments"), active, result)
            elif name == "overview":
                self.overview_dirty = True
                self.notes.append("Review the overview and select a pending bucket.")
            elif name == "screen_af":
                self.screened = True
                self.review.screen_af()
                candidates = self.review.af_screen["af_candidate_buckets"]
                result["candidate_count"] = len(candidates)
                self.changed.update(candidates)
                for candidate_id in candidates:
                    self.counts.pop(candidate_id, None)
            elif target is not None:
                self._collect(active[target], action, result)
            else:
                raise ValueError("Choose one listed action and specify a pending bucket_id.")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            rejected[target] = str(exc)

        if rejected:
            self._reject(name, rejected, result)
            return
        if name in ("expand", "split_early", "screen_af"):
            self.overview_dirty = True
            removed = active.keys() - self.tools.buckets.keys()
            if removed:
                self.stats_dirty = True
                self.consumed.update(removed)
                created = [key for key in self.tools.buckets if key not in original_ids]
                self.changed.update(created)
                result["created"] = created
        if len(self.resolution.observations) > before:
            result["artifact_id"] = self.resolution.observations[-1]["artifact_id"]
        if result["status"] == "ok" and not result.get("skipped") and name != "overview":
            self.resolution.update(action)

    def run(self, actions, meta):
        dropped = meta.pop("dropped", 0)
        if dropped:
            self.notes.append(f"Dropped {dropped} actions above the limit of {MAX_BATCH_ACTIONS} per turn.")
        for action in actions or [{}]:
            if action.get("action") == "budget_stop":
                self.entry["action_results"].append({"action": "budget_stop", "status": "skipped",
                                                     "note": "token_limit"})
                self.notes.append("token_limit")
                break
            self.execute(action)
        if self.overview_dirty:
            self.review.refresh_overview()
            self.images.append(self.review.image)
        results = self.entry["action_results"]
        # Never publish batch-level claims after partial validation or a soft skip.
        if (meta and not dropped and any(row["action"] != "overview" for row in results)
                and all(row["status"] == "ok" and not row.get("skipped") for row in results)):
            self.resolution.update(meta)
        self.entry["error"] = "; ".join(self.entry["rejected"]) or None
        self.entry["feedback"] = " ".join(self.notes) or "Evidence or assignments updated."


def resolve_leaf(node, frame: pd.DataFrame, store, provider, *, edf_path: Path,
                       max_rounds: int = 50) -> dict:
    tools = AdaptiveLeafTools(frame, store, node, edf_path=edf_path)
    resolution = LeafResolutionState(node)
    usage = getattr(provider, "usage_log", [])
    folder = store.node_path(node.node_id, "resolution")
    folder.mkdir(parents=True, exist_ok=True)
    live_path = folder / "live_trace.json"
    trace, stagnation_counts, stalled_unresolved = [], {}, []

    def save_trace():
        live_path.write_text(json.dumps({"schema": "holter_reader_leaf_trace_v1",
            "node_id": node.node_id, "trace": trace, "usage_log": usage},
            ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def call(tool, args):
        if tool == "expand_overflow_templates":
            result = tools.expand_overflow_templates(args["bucket_id"])
        else:
            result = tools.handle(tool, args)
        reused = bool(result.get("reused"))
        trace.append({"source": "tool", "tool": tool, "arguments": args,
                      "ok": result.get("ok"), "artifact_id": result.get("artifact_id"),
                      "error": result.get("error"), "reused": reused})
        if not result.get("ok"):
            raise ValueError(result.get("error") or f"{tool} failed")
        if not reused:
            resolution.observe(tool, result.get("artifact_id"))
        return result

    try:
        for tool in ("get_leaf_beats", "build_morphology_templates", "build_morphology_buckets"):
            call(tool, {})
        review = _Review(tools, call)
    except ValueError as exc:
        save_trace()
        raise RuntimeError(f"Leaf preparation failed: {exc}") from exc

    feedback, turn_images, stop_reason = "", [review.image], "round_limit"
    latest = previous = None
    rounds = 0
    reflection_done = reflection_triggered = False
    reflection_reopened: list[str] = []

    def decide(instructions, state, pending):
        last_prompt = int(usage[-1].get("prompt_tokens") or 0) if usage else 0
        compact_reset = (rounds > 1 and state.get("phase") == "adaptive"
                         and last_prompt >= MAX_SESSION_PROMPT_TOKENS)
        images_for_turn = turn_images
        delta = None
        if compact_reset:
            images_for_turn = review.compact_images(pending, turn_images)
        items = {bid: review.pending_item(bucket) for bid, bucket in pending.items()}
        visible = _pending_view(items, latest)
        if pending:
            state.update(pending=visible, pending_total_count=len(items),
                         pending_hidden_count=len(items) - len(visible))
        if not compact_reset and previous is not None:
            delta = _delta_state(state, previous, items, visible)
        kwargs = decision_kwargs(provider, instructions=instructions, state=state,
                                 image_path=images_for_turn[0] if images_for_turn else None,
                                 image_paths=images_for_turn, delta_state=delta,
                                 reset_session=rounds == 1 or compact_reset)
        return provider.decide(**kwargs)

    while rounds < max_rounds:
        active, resolved = _partition(tools)
        if not active:
            if reflection_done:
                break
            triggers = _reflection_triggers(tools, review, stalled_unresolved)
            if not triggers:
                break
            reflection_done = reflection_triggered = True
            rounds += 1
            labels = {order: row["symbol"] for order, row in tools.assignments.items()}
            image = render_reflection_rr_chart(tools.leaf, labels,
                store.figure_path(node.node_id, "reflection_rr.png"))
            artifact = store.register("leaf_reflection_rr", image, node_id=node.node_id)
            state = _reflection_state(tools, review, stalled_unresolved, triggers, labels)
            state.update(round=rounds, feedback=feedback)
            turn_images = [*turn_images, image]
            action, _ = _normalize_action(decide(REFLECTION_INSTRUCTIONS, state, {}))
            turn_images = []
            reflection_reopened = _reopen_buckets(action, tools, stagnation_counts, stalled_unresolved)
            reflection_results = [{"action": action.get("action") if isinstance(action, dict) else None,
                                   "status": "ok", "reopened": reflection_reopened}]
            trace.append({"source": "llm", "phase": "reflection", "round": rounds, "action": action,
                          "action_results": reflection_results, "trigger_reasons": triggers,
                          "artifact_id": artifact["artifact_id"], "image_path": image,
                          "reopened": reflection_reopened})
            save_trace()
            if reflection_reopened:
                previous = {"changed": set(reflection_reopened), "action_results": reflection_results,
                            "newly_resolved": []}
                feedback = (f"Reflection reopened {', '.join(reflection_reopened)}: "
                            f"{action.get('reason') or 're-verify timing and origin'}")
                continue
            break

        rounds += 1
        state = {"node_id": node.node_id, "phase": "adaptive", "round": rounds,
                 "ate_rhythm": normalize_rhythm_label(node.memory.regional_summary.get("regional_rhythm_label")),
                 "resolved": resolved,
                 "resolution": resolution.context(), "feedback": feedback, "available_actions": ACTIONS}
        if review.af_screen is not None:
            state["af_screen"] = review.af_screen
            state["available_actions"] = [a for a in ACTIONS if a["action"] != "screen_af"]
        raw_action = decide(INSTRUCTIONS, state, active)
        actions, meta = _normalize_actions(raw_action)
        # Single actions already carry their claims. Preserve the entire batch
        # in the audit trail even when only one of its actions is executable.
        is_batch = isinstance(raw_action, dict) and isinstance(raw_action.get("actions"), list)
        entry = {"source": "llm", "phase": "adaptive", "round": rounds,
                 "action": actions[0] if actions and not is_batch else raw_action,
                 "action_results": [], "accepted": [], "rejected": [], "error": None}
        trace.append(entry)
        batch = _Batch(review, resolution, stagnation_counts, stalled_unresolved, entry)
        batch.run(actions, meta if is_batch else {})
        feedback = entry["feedback"]
        turn_images = list(dict.fromkeys(batch.images))
        latest = batch.latest or latest
        previous = {"changed": batch.changed, "action_results": entry["action_results"],
                    "newly_resolved": [{"id": row["bucket_id"], "label": row["symbol"]}
                                       for row in [*entry["accepted"], *entry.get("isolated", [])]]}
        if batch.screened:
            previous["af_screen"] = review.af_screen
        save_trace()
        if entry["action_results"][-1]["action"] == "budget_stop":
            stop_reason = "token_limit"
            break

    pending, _ = _partition(tools)
    if pending:
        call("assign_bucket_labels", {"assignments": [
            {"bucket_id": bid, "symbol": "U", "reason": f"Unresolved at {stop_reason}"}
            for bid in pending]})
    call("finalize_leaf_labels", {})
    summary = tools.summary_from_outputs()
    event_state = resolution.finalize(summary["outputs"]["leaf_beats_csv"])
    state_artifact = store.write_json("leaf_resolution_state", event_state,
        Path("nodes") / node.node_id / "leaf_resolution" / "resolution_state.json", node_id=node.node_id)
    unresolved = stalled_unresolved + [f"{bid}: {stop_reason}" for bid in pending]
    completion = stop_reason if pending else ("stalled_bucket" if stalled_unresolved else "all_buckets_resolved")
    outcome = {"termination": "resolved", "completion": completion,
               "stalled_bucket_count": len(stalled_unresolved), "unresolved_bucket_count": len(unresolved)}
    raw = {"schema": LEAF_SCHEMA, "node_id": node.node_id, "decision": LEAF_DONE,
           "leaf_strategy": "adaptive RR and morphology evidence",
           "supporting_evidence": [row["artifact_id"] for row in trace
                                   if row.get("artifact_id") and not row.get("reused")],
           "unresolved_questions": unresolved,
           "confidence": "low" if unresolved else "medium", "outputs": summary["outputs"]}
    decision = validate_leaf_decision(raw, node, summary)
    decision["summary"].update(outcome)
    raw_artifact = store.write_json("leaf_llm_raw_response", raw,
        Path("nodes") / node.node_id / "leaf_resolution" / "adaptive_response.json", node_id=node.node_id)
    artifact = store.write_json("leaf_decision", decision,
        Path("nodes") / node.node_id / "leaf_resolution" / "adaptive_decision.json", node_id=node.node_id)
    _apply_leaf_decision(node, decision, raw_artifact["artifact_id"], artifact["artifact_id"])
    node.memory.regional_summary["rhythm_description"] = event_state["regional_summary"]
    node.memory.provenance["leaf_resolution_state"] = state_artifact["path"]
    node.memory.clinical_evidence.setdefault("events", []).extend(
        {**row, "artifact_id": state_artifact["artifact_id"]}
        for row in event_state["event_candidates"] if row["status"] == "confirmed")
    save_trace()
    metrics = folder / "adaptive_metrics.json"
    metrics.write_text(json.dumps({**outcome, "llm_rounds": rounds, "active_tool_attempts": len(tools.executed_tools),
        "reflection_triggered": reflection_triggered, "reflection_reopened": reflection_reopened,
        "llm_token_totals": {"total_tokens": sum(int(item.get("total_tokens") or 0) for item in usage)}}))
    return {**decision, "state_path": str(live_path), "metrics_path": str(metrics)}
