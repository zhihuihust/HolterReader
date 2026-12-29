"""Temporal active evidence review built on the ECG preparation runtime."""
from __future__ import annotations

import json
import math
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.rhythm import AF_LIKE, normalize_rhythm_label

from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.leaf_resolution.beat_tools import _rr2d_stats
from holter_reader.leaf_resolution.base_engine import BaseLeafEngine, _ref, _preview
from holter_reader.leaf_resolution.fast_similarity import install_cached_template_similarity
from holter_reader.tools.feature_extractor import extract_bucket_template
from holter_reader.leaf_resolution.relative_evidence import RelativeEvidence

from holter_reader.leaf_resolution.evidence_scope import summarize_bucket_scope
from holter_reader.leaf_resolution.investigation import Investigation
from holter_reader.leaf_resolution.prompts import instructions as prompt_instructions
from holter_reader.leaf_resolution.risk_screening import RiskConfig, screen_bucket
from holter_reader.leaf_resolution.temporal_core import af_core_candidates, sustained_af_episode_candidates


def _review_text_list(value) -> list[str]:
    """Keep a model's scalar text as one item instead of splitting characters."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


class TemporalEngine(BaseLeafEngine):
    review_unreviewed_before_deep_investigation = False
    def __init__(self, *args, mode: str = "agent", risk_config: RiskConfig | None = None,
                 per_bucket_tool_budget: int | None = 2, leaf_tool_budget: int | None = 20,
                 allow_image_upload: bool = False, **kwargs):
        if mode not in {"direct", "rule_review", "agent"}:
            raise ValueError("mode must be direct, rule_review, or agent")
        if any(value is not None and value < 0 for value in (per_bucket_tool_budget, leaf_tool_budget)):
            raise ValueError("tool budgets cannot be negative")
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.risk_config = risk_config or RiskConfig()
        self.per_bucket_tool_budget = per_bucket_tool_budget
        self.leaf_tool_budget = leaf_tool_budget
        self.allow_image_upload = allow_image_upload
        self.investigations: dict[str, Investigation] = {}
        self.tool_calls: list[dict] = []
        self._active_tool_calls = 0
        self._agent_signatures: set[str] = set()
        self._rule_active = False
        self._member_cache: dict[tuple[int, str], dict] = {}
        self.initial_bucket_signature = ""
        self.initial_evidence_signature = ""
        self.evidence_scope: dict[str, dict] = {}
        self.scope_guard_rejections = 0

    def instructions(self) -> str:
        return prompt_instructions(self.mode,
                                   per_bucket_budget=("unlimited" if self.per_bucket_tool_budget is None
                                                      else self.per_bucket_tool_budget),
                                   leaf_budget=("unlimited" if self.leaf_tool_budget is None
                                                else self.leaf_tool_budget))

    def _bucket_tools_exhausted(self, inv: Investigation) -> bool:
        return self.per_bucket_tool_budget is not None and inv.tool_calls >= self.per_bucket_tool_budget

    def _leaf_tools_exhausted(self) -> bool:
        return self.leaf_tool_budget is not None and self._active_tool_calls >= self.leaf_tool_budget

    def _tools_remaining(self, inv: Investigation | None = None) -> int | None:
        limits = []
        if self.leaf_tool_budget is not None:
            limits.append(self.leaf_tool_budget - self._active_tool_calls)
        if inv is not None and self.per_bucket_tool_budget is not None:
            limits.append(self.per_bucket_tool_budget - inv.tool_calls)
        return max(0, min(limits)) if limits else None

    def _prepare_candidates(self) -> None:
        super()._prepare_candidates()
        initial = [(bid, sorted(map(int, bucket.beat_orders)))
                   for bid, bucket in sorted(self.backend.buckets.items())]
        self.initial_bucket_signature = hashlib.sha256(
            json.dumps(initial, separators=(",", ":")).encode("utf-8")).hexdigest()
        for bucket_id in self.backend.buckets:
            self._refresh_investigation(bucket_id)
        evidence = [(bid, self.bucket_feature_summaries[bid]["measurement"],
                     self.evidence_scope.get(bid))
                    for bid in sorted(self.bucket_feature_summaries)]
        self.initial_evidence_signature = hashlib.sha256(
            json.dumps(evidence, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()
        if self.mode == "rule_review":
            self._run_rule_review()
        self._write_live_trace()

    def _refresh_investigation(self, bucket_id: str) -> None:
        bucket = self.backend.buckets[bucket_id]
        summary = self.bucket_feature_summaries.get(bucket_id, {})
        risk = screen_bucket(bucket, summary, self.risk_config,
                             rr_ratios=self.backend.rr_ratio_by_order)
        if hasattr(self, "_leaf_rows_by_order"):
            self.evidence_scope[bucket_id] = summarize_bucket_scope(
                bucket, summary.get("measurement") or {}, self.backend,
                self._leaf_rows_by_order, risk)
        if bucket_id in self.investigations:
            self.investigations[bucket_id].risk = risk
        else:
            self.investigations[bucket_id] = Investigation(bucket_id, risk)

    def _af_extension_screen(self, orders: list[int]) -> dict:
        """Screen the actual contiguous time span, never splice distant RR pairs."""
        # A regular/early bucket omits interleaved beats. Treating consecutive
        # selected members as adjacent RR intervals creates artificial Lorenz
        # points, so include every intervening beat in the screened time span.
        span = range(min(orders), max(orders) + 1)
        rr = np.asarray([self._leaf_rows_by_order[order]["rr_prev_ms"]
                         for order in span if order in self._leaf_rows_by_order], dtype=float)
        stats = _rr2d_stats(rr)
        eligible = (stats["valid_rr_count"] >= 20
                    and stats["occupied_ratio"] > 0.042
                    and stats["max_bin_ratio"] < 0.26)
        return {"eligible": bool(eligible), "valid_rr_count": stats["valid_rr_count"],
                "occupied_ratio": stats["occupied_ratio"],
                "max_bin_ratio": stats["max_bin_ratio"],
                "scope": "contiguous_time_span", "selected_bucket_beats": len(orders),
                "meaning": "RR2D screening of the full time span only; mixed rhythms remain possible"}

    def _partition_af_context(self, result: dict, args: dict) -> dict:
        """Use a refined RR core as an AF candidate before FeatureDB review.

        A merged RR2D event can extend well past the real rhythm transition.
        The V4 change-point screen estimates a narrower core without labels.
        Only a sustained core with both boundaries refined changes the buckets;
        the Agent still decides whether its FeatureDB evidence supports Af.
        """
        if normalize_rhythm_label(self.focus.label) != AF_LIKE or not self.backend.af_events:
            return super()._partition_af_context(result, args)
        rr_path = self.store.root / "nodes" / self.node.node_id / "tools" / "rr2d_af_filter.json"
        if not rr_path.is_file():
            return super()._partition_af_context(result, args)
        rr_screen = json.loads(rr_path.read_text(encoding="utf-8"))
        windows = rr_screen.get("windows") or []
        episodes = sustained_af_episode_candidates(self.backend.leaf, windows,
                                                    rr_screen.get("events") or [])
        broad_episode = bool(episodes)
        cores = (episodes if broad_episode else
                 [item for item in af_core_candidates(self.backend.leaf, windows)
                  if item["boundary_refined"] and item["beat_count"] >= 20
                  and item["strong_window_count"] >= 2])
        if not cores:
            return super()._partition_af_context(result, args)
        bounds = [(pd.Timestamp(item["start_time"]), pd.Timestamp(item["end_time"]), item)
                  for item in cores]
        groups: dict[str, dict] = {}
        for _, row in self.backend.leaf.sort_values("r_timestamp").iterrows():
            order = int(row["beat_order"])
            timestamp = pd.Timestamp(row["r_timestamp"])
            boundary = next(((i, item, "start" if timestamp < start else "end")
                             for i, (start, end, item) in enumerate(bounds, 1)
                             if broad_episode and pd.Timestamp(item["event_start_time"]) <= timestamp
                             < pd.Timestamp(item["event_end_time"])
                             and not start <= timestamp < end), None)
            core_index = next((i for i, (start, end, _) in enumerate(bounds, 1)
                               if start <= timestamp < end), None)
            if core_index is not None:
                key = f"af_core_{core_index:02d}"
                group = "AF"
                role = "af_core_candidate"
                details = {"af_core_candidate": True, "af_core_boundary_refined": not broad_episode,
                           "af_core_start": str(bounds[core_index - 1][0]),
                           "af_core_end": str(bounds[core_index - 1][1]),
                           "af_core_rr_cv": cores[core_index - 1].get("rr_cv"),
                           "af_episode_screen": broad_episode,
                           "af_window_support_fraction": cores[core_index - 1].get("supporting_window_fraction"),
                           "af_event_index": core_index}
            elif boundary is not None:
                event_index, event, side = boundary
                # Keep uncertain window edges small and separate from the
                # interior. They must never be swallowed by a long Af bucket.
                anchor = (pd.Timestamp(event["event_start_time"]) if side == "start"
                          else bounds[event_index - 1][1])
                seconds = (timestamp - anchor).total_seconds()
                part = max(0, int(seconds // 10))
                key = f"af_boundary_{event_index:02d}_{side}_{part:02d}"
                group = "transition"
                role = "af_boundary"
                details = {"af_boundary_event_index": event_index, "af_boundary_side": side,
                           "af_boundary_guard_seconds": event["boundary_guard_seconds"]}
            else:
                region = sum(timestamp >= (pd.Timestamp(item["event_end_time"])
                                           if broad_episode else end)
                             for _, end, item in bounds)
                ratio = self.backend.rr_ratio_by_order.get(order)
                rr_class = self.backend.rr_class_raw_by_order.get(order)
                strong_early = (rr_class == "early" and ratio is not None
                                and np.isfinite(ratio) and float(ratio) <= 0.70)
                beat_role = "early_strong" if strong_early else "early_weak" if rr_class == "early" else "regular"
                key = f"outside_core_{region + 1:02d}_{beat_role}"
                group = f"outside_{beat_role}"
                role = "outside_core"
                details = {"af_core_candidate": False, "outside_core_region": region + 1}
            if key not in groups:
                groups[key] = {"candidate_group": group, "temporal_role": role,
                               "beat_orders": [], **details}
            groups[key]["beat_orders"].append(order)
        # Weak early beats can be far apart despite sharing one RR class. Keep
        # a bounded number of temporal runs so an isolated S is not forced to
        # share one label with a later regular sequence.
        separated: dict[str, dict] = {}
        for key, item in groups.items():
            orders = item["beat_orders"]
            if not key.endswith("_early_weak") or len(orders) < 2:
                separated[key] = item
                continue
            times = [pd.Timestamp(self._leaf_rows_by_order[order]["r_timestamp"])
                     for order in orders]
            gaps = [(times[i] - times[i - 1]).total_seconds() for i in range(1, len(times))]
            cuts = {i for i, gap in sorted(enumerate(gaps, 1), key=lambda pair: -pair[1])[:2]
                    if gap > 5.0}
            if not cuts:
                separated[key] = item
                continue
            starts = [0, *sorted(cuts), len(orders)]
            for part in range(len(starts) - 1):
                part_key = f"{key}_{part + 1:02d}"
                separated[part_key] = {**item,
                    "beat_orders": orders[starts[part]:starts[part + 1]],
                    "temporal_subgroup": part + 1}
        groups = separated
        if sum(len(item["beat_orders"]) for item in groups.values()) != len(self.orders):
            raise ValueError("AF core partition must cover each beat exactly once")
        self.backend.buckets.clear()
        for key, item in groups.items():
            orders = item["beat_orders"]
            timestamps = [pd.Timestamp(self._leaf_rows_by_order[order]["r_timestamp"])
                          for order in orders]
            features = {**self.backend._bucket_features(orders),
                        **{k: v for k, v in item.items() if k not in {"candidate_group", "beat_orders"}},
                        "bucket_method": "temporal_refined_af_core_review",
                        "review_required": True,
                        "first_timestamp": str(min(timestamps)),
                        "last_timestamp": str(max(timestamps)),
                        "rr_only_candidate_not_diagnosis": True}
            if item["temporal_role"] == "outside_core":
                features["af_extension_screen"] = (
                    {"eligible": False, "scope": "outside_sustained_episode",
                     "meaning": "A bucket outside a sustained RR event cannot extend Af by proximity or pooled RR alone"}
                    if broad_episode else self._af_extension_screen(orders))
            bucket = LeafBucket(bucket_id=f"{self.node.node_id}__temporal__{key}",
                                 candidate_group=item["candidate_group"],
                                 beat_orders=orders, features=features)
            self.backend.buckets[bucket.bucket_id] = bucket
            for order in orders:
                self.backend.candidate_group_by_order[order] = item["candidate_group"]
        result = dict(result)
        result["source_artifact_id"] = result.get("artifact_id")
        result["buckets"] = [self.backend._bucket_summary(bucket)
                             for bucket in self.backend.buckets.values()]
        result["created_bucket_count"] = len(self.backend.buckets)
        result["temporal_af_cores"] = cores
        result["af_partition_mode"] = "sustained_episode" if broad_episode else "refined_strong_cores"
        result["partition_is_disjoint"] = True
        artifact = self.store.write_json("temporal_leaf_tool_output", result,
            Path("nodes") / self.node.node_id / "temporal_leaf" / "af_core_partition.json",
            node_id=self.node.node_id)
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def state_view(self) -> dict:
        state = super().state_view()
        raw_buckets = (sorted(state["bucket_featuredb_preview"],
                              key=lambda item: -int(item.get("beat_count") or 0))[:3]
                       if self.ate_assessment["status"] == "untested"
                       else state["bucket_featuredb_preview"])
        focus = ""
        phase = "ate"
        allowed_actions = ["assess_ate"]
        if self.ate_assessment["status"] != "untested":
            def by_status(status: str) -> list[dict]:
                return [item for item in raw_buckets
                        if self.investigations[item["bucket_id"]].status == status]

            if by_status("awaiting_reassessment"):
                raw_buckets = by_status("awaiting_reassessment")[:1]
                focus = "Reassess only this bucket using its latest tool observation."
                phase, allowed_actions = "reassess", ["review_buckets"]
            elif by_status("ready_to_assign"):
                raw_buckets = by_status("ready_to_assign")
                focus = "Assign these ready buckets now; do not review them again."
                phase, allowed_actions = "assign", ["assign"]
            elif by_status("unresolvable"):
                raw_buckets = by_status("unresolvable")
                focus = "Assign U to these reviewed unresolvable buckets, citing their current evidence."
                phase, allowed_actions = "assign", ["assign"]
            elif by_status("needs_investigation"):
                pending_checks = by_status("needs_investigation")
                larger_unreviewed = sorted(by_status("unreviewed"),
                                          key=lambda item: -int(item.get("beat_count") or 0))
                largest_pending = max(int(item.get("beat_count") or 0) for item in pending_checks)
                if (larger_unreviewed and (self.review_unreviewed_before_deep_investigation
                        or int(larger_unreviewed[0].get("beat_count") or 0) > 2 * largest_pending)):
                    # A tiny boundary investigation must not hide a larger
                    # unresolved premature-beat or rhythm group.
                    raw_buckets = larger_unreviewed[:4]
                    focus = "Review unresolved buckets before returning to deeper investigations."
                    phase, allowed_actions = "review", ["review_buckets", "assign"]
                elif self._leaf_tools_exhausted():
                    raw_buckets = [*by_status("needs_investigation"), *by_status("unreviewed")][:12]
                    focus = ("No active tools remain. Close the visible buckets together from existing "
                             "evidence: ready_to_assign when supported, otherwise unresolvable. "
                             "A deterministic split remains available for a genuinely mixed bucket.")
                    phase, allowed_actions = "review", ["review_buckets", "split_bucket_by_evidence"]
                else:
                    raw_buckets = sorted(by_status("needs_investigation"),
                                         key=lambda item: (
                                             self.investigations[item["bucket_id"]].tool_calls,
                                             -int(item.get("beat_count") or 0),
                                             item["bucket_id"]))[:1]
                    focus = ("Fair worklist: investigate this least-checked bucket. After one useful check "
                             "and reassessment, another unresolved bucket may take priority; defer if awaiting context.")
                    phase, allowed_actions = "investigate", ["call_tool", "review_buckets", "split_bucket_by_evidence"]
            elif by_status("deferred") and not by_status("unreviewed"):
                raw_buckets = by_status("deferred")[:1]
                focus = "Revisit this deferred bucket using newly available context; choose a useful check or close unresolved members as U."
                phase, allowed_actions = "investigate", ["call_tool", "review_buckets", "split_bucket_by_evidence"]
            else:
                # One high-risk transition bucket can enter an investigation
                # loop and block every still-unreviewed bucket. Start with the
                # largest unresolved groups, including premature-beat groups,
                # before spending tokens on tiny boundary fragments.
                raw_buckets = sorted(raw_buckets,
                                     key=lambda item: (-int(item.get("beat_count") or 0),
                                                       item["bucket_id"]))[:4]
                focus = ("Review these largest unresolved buckets first. Assess a real conflict "
                         "before using a tool; sampling coverage alone is not a conflict.")
                phase, allowed_actions = "review", ["review_buckets", "assign"]
            if not raw_buckets:
                phase, allowed_actions = "finish", ["review_questions", "done"]
        visible = {item["bucket_id"] for item in raw_buckets}
        state["bucket_featuredb_preview"] = [self._compact_bucket(item) for item in raw_buckets]
        for item in state["bucket_featuredb_preview"]:
            bucket = self.backend.buckets[item["bucket_id"]]
            scope = getattr(self, "evidence_scope", {}).get(bucket.bucket_id)
            if scope:
                item["evidence_scope"] = scope
            if bucket.features.get("af_extension_screen"):
                item["af_extension_screen"] = bucket.features["af_extension_screen"]
            template_id = bucket.features.get("template_id")
            if template_id is None:
                continue
            item["template_id"] = template_id
            related = []
            for other_id, other in self.backend.buckets.items():
                if other_id == bucket.bucket_id or other.features.get("template_id") != template_id:
                    continue
                inv = self.investigations.get(other_id)
                if inv is not None and inv.status == "assigned" and inv.final_symbol:
                    related.append({"bucket_id": other_id, "symbol": inv.final_symbol,
                                    "beat_count": len(other.beat_orders),
                                    "observation_id": (self.bucket_feature_summaries.get(other_id) or {})
                                                      .get("observation_id")})
            if related:
                item["same_template_prior_assignments"] = related[:6]
        if self.ate_assessment["status"] != "untested":
            state["ate"] = {key: state["ate"].get(key) for key in
                              ("label", "description", "caution")}
            state.pop("unresolved_beat_orders_preview", None)
            state["completion"] = {key: state["completion"].get(key) for key in
                                   ("ready", "open_question_count", "ate_assessed")}
        else:
            state["ate"] = {key: state["ate"].get(key) for key in
                              ("label", "description", "caution", "inherited_hypothesis")}
        visible_refs = {_ref("bucket", bid) for bid in visible}
        visible_orders = {int(order) for bid in visible for order in self.backend.buckets[bid].beat_orders}
        state["targets_preview"] = [item for item in state["targets_preview"]
                                    if item.get("type") == "leaf"
                                    or (item.get("type") == "bucket" and item.get("id") in visible)
                                    or (item.get("type") == "beat" and str(item.get("id", "")).isdigit()
                                        and int(item["id"]) in visible_orders)]
        state["questions"] = [item for item in state["questions"]
                              if item["target_ref"] == _ref("leaf", self.node.node_id)
                              or item["target_ref"] in visible_refs]
        observations = [item for item in state["observations"]
                        if (item["discovery_epoch"] == self.discovery_epoch
                            or item["tool"] == "preprocessing_validity")
                        and (item["target_ref"] == _ref("leaf", self.node.node_id)
                             or item["target_ref"] in visible_refs
                             or (item["target_ref"].startswith("beat:")
                                 and item["target_ref"].partition(":")[2].isdigit()
                                 and int(item["target_ref"].partition(":")[2]) in visible_orders))]
        if phase == "ate":
            leaf_observations = [item for item in observations
                                 if item["target_ref"] == _ref("leaf", self.node.node_id)]
            state["observations"] = leaf_observations[-6:]
            state["questions"] = [item for item in state["questions"]
                                  if item["target_ref"] == _ref("leaf", self.node.node_id)]
            state["targets_preview"] = [item for item in state["targets_preview"]
                                        if item.get("type") == "leaf"]
        else:
            state["observations"] = observations[-16:]
        visible_investigations = [inv for bid, inv in self.investigations.items() if bid in visible]
        if self.ate_assessment["status"] == "untested":
            next_step = "Assess ATE once using a prepared observation."
        else:
            next_step = focus
            if "Identical active tool call already performed" in str(self.last_feedback.get("error") or ""):
                next_step += (" The last tool request duplicated a successful call. Its observation remains "
                              "visible below; use that evidence, choose a different targeted check, split, "
                              "or resolve the bucket.")
            if raw_buckets and visible_investigations[0].status in {"awaiting_reassessment", "needs_investigation", "deferred"}:
                inv = visible_investigations[0]
                remaining = self._tools_remaining(inv)
                next_step += (f" Focus bucket={inv.bucket_id}; additional tool calls remaining="
                              f"{remaining if remaining is not None else 'unlimited'}.")
                if remaining == 0:
                    next_step += " No more tools are allowed; decide ready_to_assign or unresolvable."
        state.update({
            "schema": "holter_reader_leaf_decision_v1", "mode": self.mode,
            "phase": phase, "allowed_actions": allowed_actions,
            "visible_bucket_ids": sorted(visible),
            "valid_channels": [self._primary_channel, *self._alternate_ecg_channels],
            "channel_note": "quality_flags such as single_channel_only are not channel names; omit channel to use the primary lead",
            "active_tool_budget_remaining": self._tools_remaining(),
            "per_bucket_tool_budget": self.per_bucket_tool_budget,
            "investigations": [self._compact_investigation(inv) for inv in visible_investigations],
            "recent_tool_calls": [{"bucket_id": item.get("bucket_id"), "tool": item.get("tool"),
                                    "target_ref": item.get("target_ref"), "arguments": item.get("arguments"),
                                    "ok": item.get("ok"), "observation_id": item.get("observation_id"),
                                    "measurement_availability": (item.get("new_evidence") or {})
                                        .get("measurement_availability"),
                                    "error": item.get("error")}
                                   for item in self.tool_calls[-4:]],
            "next_step": next_step,
        })
        if phase != "ate":
            # Keep recent successful evidence for the focused bucket through
            # investigation as well as reassessment. Dropping its result body
            # led the Agent to request the same cached measurement repeatedly.
            latest_ids = {call.get("observation_id") for inv in visible_investigations
                          for call in inv.tool_history[-3:]}
            state["observations"] = [item for item in state["observations"]
                                     if item.get("id") in latest_ids] if phase in {"reassess", "investigate"} else []
            if phase in {"reassess", "investigate"}:
                # A generic observation preview keeps only four list items. For
                # a small bucket that hides which members were actually checked
                # and makes an explicit follow-up inspection impossible.
                for item in state["observations"]:
                    if item.get("tool") != "inspect_bucket_members":
                        continue
                    result = (self.observations.get(item.get("id")) or {}).get("result") or {}
                    bid = result.get("bucket_id")
                    bucket = self.backend.buckets.get(bid)
                    if bucket is None:
                        continue
                    item["result_preview"] = {
                        "ok": result.get("ok"), "bucket_id": bid,
                        "channel": result.get("channel"),
                        "new_measurement_count": result.get("new_measurement_count"),
                        "members": [{
                            "beat_order": member.get("beat_order"),
                            "rr_ratio": member.get("rr_ratio"),
                            "boundary_status": (member.get("boundary_quality") or {}).get("status"),
                            "p_exists": (member.get("P") or {}).get("exist"),
                            "p_direction": (member.get("P") or {}).get("direction"),
                            "pr_ms": (member.get("PR") or {}).get("interval"),
                            "qrs_ms": (member.get("QRS") or {}).get("QRSDuration"),
                            "qrs_principle": (member.get("QRS") or {}).get("QRSPrinciple"),
                        } for member in result.get("members") or []],
                    }
                if visible_investigations:
                    bid = visible_investigations[0].bucket_id
                    bucket = self.backend.buckets[bid]
                    ledger = []
                    for call in visible_investigations[0].tool_history:
                        obs_id = call.get("observation_id")
                        result = (self.observations.get(obs_id) or {}).get("result") or {}
                        entry = {"observation_id": obs_id, "tool": call.get("tool"),
                                 "arguments": call.get("arguments") or {},
                                 "ok": bool(call.get("ok"))}
                        if call.get("tool") == "inspect_bucket_members":
                            entry["measured_beat_orders"] = [member.get("beat_order")
                                for member in result.get("members") or []]
                            entry["new_measurement_count"] = result.get("new_measurement_count")
                        elif call.get("tool") == "compare_bucket_to_normal_reference":
                            entry["comparison_status"] = result.get("comparison_status")
                            entry["reference_status"] = result.get("reference_status")
                            entry["candidate_lead_qrs"] = [
                                {"channel": lead.get("channel"), "qrs_ms": lead.get("template_qrs_ms")}
                                for lead in result.get("candidate_lead_qrs") or []]
                            entry["normal_reference_lead_qrs"] = [
                                {"channel": lead.get("channel"), "qrs_ms": lead.get("template_qrs_ms")}
                                for lead in result.get("normal_reference_lead_qrs") or []]
                        elif call.get("tool") == "get_bucket_rr_trend":
                            entry["rr_quantiles_ms"] = result.get("rr_quantiles_ms")
                            entry["gaps_at_least_30_ms"] = result.get("gaps_at_least_30_ms")
                        ledger.append(entry)
                    state["focused_evidence_ledger"] = ledger
                    if len(bucket.beat_orders) <= 12:
                        channel = self._primary_channel
                        orders = sorted(map(int, bucket.beat_orders))
                        checked = {int(item["beat_order"]) for item in
                                   (self.bucket_feature_summaries.get(bid, {})
                                    .get("measurement", {}).get("member_checks") or [])
                                   if item.get("beat_order") is not None}
                        checked.update(order for order in orders
                                       if (order, channel) in self._member_cache)
                        state["focused_member_coverage"] = {
                            "bucket_id": bid, "channel": channel,
                            "all_beat_orders": orders,
                            "measured_beat_orders": sorted(checked.intersection(orders)),
                            "unmeasured_beat_orders": sorted(set(orders) - checked),
                            "note": "Observation remaining_items counts hidden preview rows, not unmeasured bucket beats.",
                        }
            if phase != "finish":
                state["questions"] = []
            state["targets_preview"] = []
            state["ate_assessment"] = {"status": self.ate_assessment["status"]}
            state["last_feedback"] = {key: self.last_feedback.get(key)
                                      for key in ("ok", "error", "no_progress", "rejected_reviews")
                                      if key in self.last_feedback}
            for key in ("target_count", "bucket_featuredb_count", "question_count",
                        "open_question_count", "pending_bucket_count", "interval"):
                state.pop(key, None)
        return state

    @staticmethod
    def _compact_bucket(item: dict) -> dict:
        template = item.get("template_measurement") or {}
        members = []
        for member in item.get("member_checks") or []:
            m = member.get("measurement") or {}
            p = m.get("P") or {}
            members.append({"beat_order": member.get("beat_order"),
                            "boundary_status": (m.get("boundary_quality") or {}).get("status"),
                            "qrs_ms": (m.get("QRS") or {}).get("QRSDuration"),
                            "p_exists": p.get("exist"), "p_direction": p.get("direction"),
                            "p_form": p.get("form"), "p_amplitude": p.get("amplitude"),
                            "pr_ms": (m.get("PR") or {}).get("interval")})
        leads = [{"channel": lead.get("channel"), "qrs_ms": lead.get("template_qrs_ms"),
                  "boundary_status": (lead.get("template_boundary_quality") or {}).get("status"),
                  "member_summary": lead.get("member_summary")}
                 for lead in item.get("lead_checks") or []]
        return {key: item.get(key) for key in (
            "bucket_id", "candidate_group", "beat_count", "rr_class_counts", "rr_median_ms",
            "rr_ratio_range", "rr_ratio_median", "temporal_role", "time_range", "af_event_index",
            "observation_id", "featuredb_status", "selected_beat_count", "refinement",
            "template_morphology_correlation_median", "template_morphology_correlation_min",
            "relative_evidence", "member_summary", "member_variability", "quality_flags")
            if item.get(key) is not None} | {
                "template": {"boundary_status": (template.get("boundary_quality") or {}).get("status"),
                             "qrs_ms": (template.get("QRS") or {}).get("QRSDuration"),
                             "p": template.get("P"), "pr": template.get("PR")},
                "lead_checks": leads, "member_checks": members,
            }

    def _compact_investigation(self, inv: Investigation) -> dict:
        return {"bucket_id": inv.bucket_id,
                "question_id": self._question_keys.get(f"candidate:bucket:{inv.bucket_id}"),
                "risk_level": inv.risk["risk_level"], "risk_flags": inv.risk["flags"],
                "status": inv.status, "hypotheses": inv.hypotheses,
                "tool_budget_remaining": self._tools_remaining(inv),
                "conflicts": inv.conflicts, "missing_evidence": inv.missing_evidence,
                "question": inv.question, "expected_information": inv.expected_information,
                "evidence_refs": inv.evidence_refs, "tool_calls": inv.tool_calls,
                "latest_tool_observation_id": inv.tool_history[-1].get("observation_id") if inv.tool_history else None,
                "latest_tool_ok": inv.tool_history[-1].get("ok") if inv.tool_history else None,
                "latest_reassessment": inv.reassessments[-1]["judgment"] if inv.reassessments else None}

    def _write_live_trace(self) -> None:
        # Called by base preparation before Temporal fields have been initialized.
        if not hasattr(self, "investigations"):
            return
        path = self.store.root / "nodes" / self.node.node_id / "temporal_leaf" / "live_trace.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": "holter_reader_leaf_decision_v1", "node_id": self.node.node_id,
                 "mode": self.mode, "preparation": self.preparation_history,
                 "actions": self.action_history, "questions": list(self.questions.values()),
                 "evidence_scope": getattr(self, "evidence_scope", {}),
                 "investigations": [item.view() for item in self.investigations.values()],
                   "tool_calls": self.tool_calls, "ate_assessment": self.ate_assessment,
                   "assigned_count": len(self.backend.assignments), "beat_count": len(self.orders),
                   "last_feedback": _preview(self.last_feedback)}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def apply_action(self, action: dict) -> dict:
        if "action" not in action and len(action) == 1:
            key, payload = next(iter(action.items()))
            if key in {"review_buckets", "assign", "call_tool", "assess_ate",
                       "split_bucket_by_evidence", "review_questions", "done"} and isinstance(payload, dict):
                action = {"action": key, **payload}
        name = str(action.get("action") or "")
        if name == "assess_ate" and action.get("status") in {"needs_investigation", "needs_leaf_review"}:
            # These are unambiguous variants of the accepted ATE status.
            action = {**action, "status": "uncertain"}
        if name == "budget_stop":
            return {"ok": True, "done": True, "budget_exhausted": True}
        if self.mode == "agent" and self._prepared:
            state = self.state_view()
            if name not in state["allowed_actions"]:
                return {"ok": False, "no_progress": True,
                        "error": f"Current phase={state['phase']}; allowed actions={state['allowed_actions']}; visible buckets={state['visible_bucket_ids']}"}
        if name == "review_buckets":
            return self._review_buckets(action)
        if name == "split_bucket_by_evidence":
            return self._split_bucket(action)
        if name == "call_tool" or name == "inspect_bucket_members":
            if self.mode != "agent":
                return {"ok": False, "error": f"Active tools are disabled in {self.mode} mode"}
            if name == "inspect_bucket_members":
                action = {**action, "action": "call_tool", "tool": name}
            return self._call_tool(action)
        return super().apply_action(action)

    def _review_buckets(self, action: dict) -> dict:
        reviews = action.get("reviews")
        if not isinstance(reviews, list) or not reviews or len(reviews) > 12:
            return {"ok": False, "error": "reviews must be 1–12 objects"}
        # A diagnostic timing veto must not leave the other reviews in the
        # same LLM batch committed. Otherwise the rejected bucket disappears
        # behind a newly opened investigation and the Agent cannot correct it.
        timing_rejections = []
        for review in reviews:
            if not isinstance(review, dict) or review.get("status") != "ready_to_assign":
                continue
            bid = str(review.get("bucket_id") or "")
            if bid in self.backend.buckets and (issue := self._ectopy_timing_issue(
                    bid, str(review.get("symbol") or ""))):
                timing_rejections.append({"bucket_id": bid, "error": issue})
        if timing_rejections:
            return {"ok": False, "no_progress": True, "reviewed_buckets": [],
                    "assigned_buckets": [], "rejected_reviews": timing_rejections,
                    "error": f"{len(timing_rejections)} review(s) rejected"}
        applied, rejected, committed = [], [], []
        for review in reviews:
            if not isinstance(review, dict):
                rejected.append({"error": "Review must be an object"}); continue
            bid = str(review.get("bucket_id") or "")
            inv = self.investigations.get(bid)
            status = str(review.get("status") or "")
            refs = self._resolve_evidence_refs(review.get("evidence_refs"))
            hypotheses = review.get("hypotheses")
            if inv is None or bid not in self.backend.buckets:
                rejected.append({"bucket_id": bid, "error": "Unknown current bucket"}); continue
            new_tool_since_review = (bool(inv.tool_history) and
                (not inv.reviews or len(inv.tool_history) > inv.reviews[-1].get("tool_count_at_review", 0)))
            if inv.status in {"ready_to_assign", "needs_investigation", "unresolvable", "deferred"} and not new_tool_since_review:
                closing_investigation = (inv.status in {"needs_investigation", "deferred"}
                    and status in ({"ready_to_assign", "unresolvable", "deferred"}
                                   if inv.status == "needs_investigation" else
                                   {"ready_to_assign", "unresolvable"})
                    and str(review.get("why_no_further_check") or "").strip()
                    and (status in {"unresolvable", "deferred"} or str(review.get("judgment") or "").strip())
                    and isinstance(refs, list)
                    and (not inv.tool_history or inv.tool_history[-1].get("observation_id") in refs))
                if not closing_investigation:
                    rejected.append({"bucket_id": bid,
                        "error": "No new tool evidence since last review; call a targeted tool or assign ready buckets"})
                    continue
            if status not in {"ready_to_assign", "needs_investigation", "unresolvable", "deferred"}:
                rejected.append({"bucket_id": bid, "error": "Invalid review status"}); continue
            if (self.mode == "agent" and status == "ready_to_assign"
                    and review.get("symbol") not in {"U", None}
                    and (scope_issue := self._whole_bucket_scope_issue(bid))):
                self.scope_guard_rejections = getattr(self, "scope_guard_rejections", 0) + 1
                rejected.append({"bucket_id": bid, "error": scope_issue})
                continue
            if (status == "ready_to_assign" and review.get("symbol") == "Af"
                    and self.backend.buckets[bid].features.get("temporal_role") == "af_boundary"):
                rejected.append({"bucket_id": bid, "error": (
                    "This ten-second AF boundary bucket is deliberately held out. "
                    "Its episode-level RR evidence cannot establish Af here; use local evidence or U.")})
                continue
            if status == "ready_to_assign" and (timing_issue := self._ectopy_timing_issue(
                    bid, str(review.get("symbol") or ""))):
                rejected.append({"bucket_id": bid, "error": timing_issue})
                continue
            if (status == "ready_to_assign" and review.get("symbol") == "Af"
                    and self.backend.buckets[bid].features.get("temporal_role") == "outside_core"
                    and not (self.backend.buckets[bid].features.get("af_extension_screen") or {}).get("eligible")):
                rejected.append({"bucket_id": bid, "error": (
                    "Outside the refined AF core, temporal proximity and automatic P/PR variation "
                    "cannot establish Af. This bucket lacks independent sustained RR2D support; "
                    "choose N/S/V/U from its own evidence or split a mixed bucket.")})
                continue
            if not isinstance(hypotheses, list) or not hypotheses or not all(isinstance(h, str) and h for h in hypotheses):
                rejected.append({"bucket_id": bid, "error": "State plausible hypotheses"}); continue
            if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
                rejected.append({"bucket_id": bid, "error": "Evidence refs must be observation IDs"}); continue
            if not self._evidence_applies(refs, _ref("bucket", bid)):
                detail = self._evidence_feedback(refs, _ref("bucket", bid))
                rejected.append({"bucket_id": bid, "error": detail}); continue
            question = str(review.get("question") or inv.question or "").strip()
            expected = str(review.get("expected_information") or "").strip()
            reassessment = str(review.get("reassessment") or "").strip()
            judgment = str(review.get("judgment") or "").strip()
            if ((inv.status == "awaiting_reassessment" or new_tool_since_review)
                    and not reassessment and judgment and inv.tool_history
                    and inv.tool_history[-1].get("observation_id") in refs):
                # The model sometimes places its explicit post-tool comparison
                # in judgment instead of the dedicated reassessment field.
                reassessment = judgment
            no_further = str(review.get("why_no_further_check") or "").strip()
            if status == "needs_investigation" and (not question or not expected):
                rejected.append({"bucket_id": bid, "error": "Investigation needs a question and expected information"}); continue
            if status == "deferred" and not no_further:
                rejected.append({"bucket_id": bid, "error": "Deferral needs a reason and an expected missing dependency"}); continue
            if status == "needs_investigation" and (self._bucket_tools_exhausted(inv)
                    or self._leaf_tools_exhausted()):
                rejected.append({"bucket_id": bid, "error": "Tool budget exhausted; resolve as ready_to_assign or unresolvable"}); continue
            if self.mode == "agent" and inv.risk["risk_level"] == "high":
                if status == "ready_to_assign" and not judgment:
                    rejected.append({"bucket_id": bid, "error": "High-risk ready review needs a specific evidence judgment"}); continue
                if status == "unresolvable" and not no_further:
                    rejected.append({"bucket_id": bid, "error": "Explain why further checks cannot resolve the uncertainty"}); continue
            if (inv.status == "awaiting_reassessment" or new_tool_since_review) and not reassessment:
                rejected.append({"bucket_id": bid, "error": "Explain how the tool result changes or fails to change the hypotheses"}); continue
            if inv.status == "awaiting_reassessment" and inv.tool_history:
                latest = inv.tool_history[-1].get("observation_id")
                if latest and latest not in refs:
                    rejected.append({"bucket_id": bid, "error": "Reassessment must cite the latest tool observation"}); continue
            inv.status = status
            inv.hypotheses = hypotheses
            inv.conflicts = _review_text_list(review.get("conflicts"))
            inv.missing_evidence = _review_text_list(review.get("missing_evidence"))
            inv.question = question
            inv.expected_information = expected
            inv.evidence_refs = list(refs)
            inv.reviews.append({"status": status, "hypotheses": list(hypotheses),
                                "conflicts": list(inv.conflicts), "missing_evidence": list(inv.missing_evidence),
                                "question": question, "expected_information": expected,
                                "judgment": judgment, "why_no_further_check": no_further,
                                "reassessment": reassessment, "evidence_refs": list(refs),
                                "submitted_evidence_refs": review.get("evidence_refs"),
                                "tool_count_at_review": len(inv.tool_history)})
            if reassessment:
                inv.reassessments.append({"after_tool": inv.tool_history[-1] if inv.tool_history else None,
                                          "judgment": reassessment, "status": status,
                                          "hypotheses": hypotheses, "evidence_refs": refs})
            applied.append(bid)
            symbol = str(review.get("symbol") or "")
            if status == "ready_to_assign" and symbol:
                assigned = self._assign({"action": "assign", "assignments": [{
                    "target_ref": _ref("bucket", bid), "symbol": symbol,
                    "reason": judgment or question or "Evidence review completed",
                    "evidence_refs": refs}]})
                if assigned.get("ok") and _ref("bucket", bid) in assigned.get("applied_targets", []):
                    committed.append({"bucket_id": bid, "symbol": symbol})
                else:
                    rejected.append({"bucket_id": bid, "error": f"Ready review accepted but assignment failed: {assigned.get('error') or assigned.get('rejected_assignments')}"})
        return {"ok": not rejected, "no_progress": not applied,
                "reviewed_buckets": applied, "assigned_buckets": committed, "rejected_reviews": rejected,
                **({"error": f"{len(rejected)} review(s) rejected"} if rejected else {})}

    def _resolve_evidence_refs(self, refs):
        """Resolve existing bucket IDs to their current FeatureDB observation IDs.

        This accepts only a real, current bucket. Unknown IDs remain invalid;
        the raw model citation is retained in the action and investigation log.
        """
        if not isinstance(refs, list):
            return refs
        resolved = []
        for ref in refs:
            if not isinstance(ref, str):
                resolved.append(ref)
                continue
            bid = ref.partition(":")[2] if ref.startswith("bucket:") else ref
            observation_id = ((self.bucket_feature_summaries.get(bid) or {}).get("observation_id")
                              if bid in self.backend.buckets else None)
            resolved.append(observation_id if ref not in self.observations and observation_id else ref)
        return list(dict.fromkeys(ref for ref in resolved if isinstance(ref, str))) + [
            ref for ref in resolved if not isinstance(ref, str)]

    def _whole_bucket_scope_issue(self, bid: str) -> str:
        """Reject diagnostic member conflict, not automatic P/PR noise alone."""
        scope = getattr(self, "evidence_scope", {}).get(bid) or {}
        bucket = self.backend.buckets[bid]
        inv = self.investigations[bid]
        if (not scope.get("partial_member_disagreement") or inv.tool_calls
                or bucket.candidate_group == "AF"
                or bucket.features.get("temporal_role") == "af_core_candidate"):
            return ""
        disagreement = set((scope.get("member_featuredb") or {}).get("disagreement_codes") or [])
        automatic_p_pr = {"member_p_direction_disagreement", "member_p_heterogeneity",
                          "member_pr_heterogeneity"}
        rhythm = scope.get("all_member_rhythm") or {}
        rr_counts = rhythm.get("rr_class_counts") or {}
        regular_runs = ((rhythm.get("consecutive_order_runs_by_rr_class") or {}).get("N") or {})
        # The three checked P/PR values are automatic and may disagree even
        # during a coherent regular rhythm. They do not, by themselves,
        # contradict a decision supported by all-member RR and morphology.
        # This only removes a veto; it never assigns a diagnostic label.
        if (disagreement and disagreement <= automatic_p_pr
                and int(rr_counts.get("N") or 0) >= .8 * len(bucket.beat_orders)
                and int(rr_counts.get("early") or 0) == 0
                and int(regular_runs.get("longest_run") or 0) >= 20):
            return ""
        checked = scope["member_featuredb"]["checked_count"]
        count = scope["member_featuredb"]["bucket_count"]
        return (f"Whole-bucket label is unsupported while sampled member measurements disagree "
                f"({checked}/{count} checked). Review the competing explanations and obtain "
                "targeted evidence or split the bucket; a minority member finding cannot "
                "establish a label for every member.")

    def _ectopy_timing_issue(self, bid: str, symbol: str) -> str:
        """Do not equate an early bucket against a remote baseline with local ectopy."""
        if symbol not in {"S", "V"}:
            return ""
        bucket = self.backend.buckets[bid]
        scope = getattr(self, "evidence_scope", {}).get(bid) or {}
        rhythm = scope.get("all_member_rhythm") or {}
        counts = rhythm.get("rr_class_counts") or {}
        fraction = rhythm.get("local_short_long_fraction")
        inv = self.investigations.get(bid)
        if (len(bucket.beat_orders) >= 3
                and int(counts.get("early") or 0) >= .8 * len(bucket.beat_orders)
                and isinstance(fraction, (int, float)) and fraction < .25
                and inv is not None and inv.tool_calls == 0):
            return ("The early RR class uses a wider baseline, while fewer than 25% of members "
                    "show a local short-long RR pattern. An S/V whole-bucket label needs "
                    "independent ectopic evidence or a targeted check; narrow QRS and an "
                    "automatic P wave alone do not establish premature origin.")
        return ""

    def _assign(self, action: dict) -> dict:
        items = action.get("assignments")
        if not isinstance(items, list) or not items:
            return {"ok": False, "error": "assignments must be nonempty"}
        normalized_items = []
        for item in items:
            if not isinstance(item, dict):
                return {"ok": False, "error": "Assignment must be an object"}
            ref = str(item.get("target_ref") or "")
            if isinstance(item.get("evidence_refs"), list):
                item = {**item, "evidence_refs": self._resolve_evidence_refs(item["evidence_refs"])}
            normalized_items.append(item)
            affected = ([ref.partition(":")[2]] if ref.startswith("bucket:") else
                        [bid for bid, bucket in self.backend.buckets.items()
                         if ref.startswith("beat:") and ref.partition(":")[2].isdigit()
                         and int(ref.partition(":")[2]) in bucket.beat_orders])
            for bid in affected:
                bucket = self.backend.buckets[bid]
                if (self.mode == "agent" and ref.startswith("bucket:")
                        and item.get("symbol") != "U"
                        and (scope_issue := self._whole_bucket_scope_issue(bid))):
                    self.scope_guard_rejections = getattr(self, "scope_guard_rejections", 0) + 1
                    return {"ok": False, "error": scope_issue}
                if (self.mode == "agent" and ref.startswith("bucket:")
                        and (timing_issue := self._ectopy_timing_issue(bid, str(item.get("symbol") or "")))):
                    return {"ok": False, "error": timing_issue}
                if (item.get("symbol") == "Af" and bucket.features.get("temporal_role") == "outside_core"
                        and not (bucket.features.get("af_extension_screen") or {}).get("eligible")):
                    return {"ok": False, "error": (
                        "Outside the refined AF core, Af requires independent sustained RR2D "
                        "support from this bucket; proximity to the core is insufficient.")}
                if item.get("symbol") == "Af" and bucket.features.get("temporal_role") == "af_boundary":
                    return {"ok": False, "error": (
                        "An AF boundary bucket cannot inherit the episode label; "
                        "use local evidence for another label or U.")}
                if bid not in self.investigations or self.mode != "agent":
                    continue
                inv = self.investigations[bid]
                if inv.risk["risk_level"] == "high" and inv.status == "unreviewed":
                    return {"ok": False, "error": f"High-risk bucket {bid} requires evidence review"}
                if inv.status in {"needs_investigation", "awaiting_reassessment", "deferred"}:
                    return {"ok": False, "error": f"Bucket {bid} needs investigation/reassessment before assignment"}
                if inv.status == "unresolvable" and item.get("symbol") != "U":
                    return {"ok": False, "error": f"Unresolvable bucket {bid} can only be U"}
        result = super()._assign({**action, "assignments": normalized_items})
        if result.get("ok"):
            for item in items:
                ref = str(item.get("target_ref") or "")
                if ref in result.get("applied_targets", []) and ref.startswith("bucket:"):
                    inv = self.investigations.get(ref.partition(":")[2])
                    if inv:
                        inv.final_symbol = str(item.get("symbol"))
                        inv.final_reason = str(item.get("reason"))
                        inv.status = "assigned"
        return result

    def _evidence_applies(self, refs: list[str], target_ref: str) -> bool:
        return (super()._evidence_applies(refs, target_ref)
                and any((self.observations[ref]["result"] or {}).get("ok", True) is not False
                        for ref in refs))

    def _call_tool(self, action: dict) -> dict:
        if not self._prepared or self._rule_active:
            if self._rule_active:
                return self._active_call(action, source="rule")
            return super()._call_tool(action)
        return self._active_call(action, source="agent")

    def _active_call(self, action: dict, *, source: str) -> dict:
        tool = str(action.get("tool") or "")
        bucket_ref = str(action.get("bucket_ref") or action.get("target_ref") or "")
        if bucket_ref in self.backend.buckets:
            bucket_ref = _ref("bucket", bucket_ref)
            action = {**action, "bucket_ref": bucket_ref}
        if not bucket_ref.startswith("bucket:"):
            return self._log_rejection(action, source, "An active tool must identify bucket_ref")
        bid = bucket_ref.partition(":")[2]
        inv = self.investigations.get(bid)
        if inv is None or bid not in self.backend.buckets:
            return self._log_rejection(action, source, "Unknown active bucket")
        expected_qid = self._question_keys.get(f"candidate:bucket:{bid}")
        if not expected_qid or str(action.get("question_id") or "") != expected_qid:
            return self._log_rejection(action, source, "Use this bucket's registered question_id")
        args = action.get("arguments") or {}
        if not isinstance(args, dict):
            return self._log_rejection(action, source, "Tool arguments must be an object")
        target = str(action.get("target_ref") or "")
        if target == bid:
            target = bucket_ref
            action = {**action, "target_ref": target}
        if target.startswith("bucket:") and target != bucket_ref:
            return self._log_rejection(action, source, "Target bucket and bucket_ref differ")
        if target.startswith("beat:"):
            order_text = target.partition(":")[2]
            if not order_text.isdigit() or int(order_text) not in self.backend.buckets[bid].beat_orders:
                return self._log_rejection(action, source, "Beat target is not a member of the reviewed bucket")
        if tool == "get_target_context" and target.startswith(("template:", "interval:")):
            if target not in self.targets:
                return self._log_rejection(action, source, "Use a discovered template or interval target")
            if not set(self._orders_for_target(target)).intersection(self.backend.buckets[bid].beat_orders):
                return self._log_rejection(action, source, "Target has no beats in the reviewed bucket")
        elif not target.startswith(("bucket:", "beat:")):
            return self._log_rejection(action, source, "Use a bucket, member beat, or related template/interval context target")
        if tool == "get_target_context" and target == bucket_ref:
            # The two context tools answer the same question at different
            # target scopes. Resolve an unambiguous bucket request locally so
            # a naming slip does not waste an LLM round or an investigation.
            tool = "get_bucket_context"
            args = {**args, "bucket_id": bid}
            action = {**action, "tool": tool, "arguments": args}
        member_selection_override = False
        if tool == "inspect_bucket_members" and "beat_orders" in args:
            selected = args["beat_orders"]
            members = set(map(int, self.backend.buckets[bid].beat_orders))
            if (not isinstance(selected, list) or not 1 <= len(selected) <= 12
                    or any(not isinstance(order, int) or order not in members for order in selected)
                    or len(set(selected)) != len(selected)):
                # Bucket members are intentionally not sent in each compact LLM state.
                # Preserve the requested tool while letting its deterministic sampler
                # select valid representative beats.
                args = {key: value for key, value in args.items() if key != "beat_orders"}
                action = {**action, "arguments": args}
                member_selection_override = True
        signature = json.dumps([tool, target, args], ensure_ascii=False, sort_keys=True)
        if signature in self._agent_signatures:
            return self._log_rejection(action, source, "Identical active tool call already performed", duplicate=True)
        if source == "agent" and (inv.status not in {"needs_investigation", "deferred"} or not inv.question):
            return self._log_rejection(action, source, "Review the bucket and state a discriminating question first")
        if self._bucket_tools_exhausted(inv) or self._leaf_tools_exhausted():
            return self._log_rejection(action, source, "Tool budget exhausted")
        if tool in {"render_bucket_waveform", "render_target_waveform"} and not self.allow_image_upload:
            return self._log_rejection(action, source, "Waveform images are disabled by default")
        if tool not in {"inspect_bucket_members", "get_bucket_context", "get_target_context",
                        "compare_bucket_to_normal_reference",
                        "extract_physiological_features", "render_bucket_waveform", "render_target_waveform"}:
            return self._log_rejection(action, source, f"Active tool unavailable: {tool}")
        valid_channels = {self._primary_channel, *self._alternate_ecg_channels}
        if args.get("channel") is not None and args["channel"] not in valid_channels:
            return self._log_rejection(action, source,
                f"Invalid channel {args['channel']!r}; valid channels are {sorted(valid_channels)}; omit channel for {self._primary_channel}")
        if tool == "extract_physiological_features":
            order = target.partition(":")[2]
            if not target.startswith("beat:") or not order.isdigit() or args.get("beat_order") != int(order):
                return self._log_rejection(action, source, "Feature extraction requires a member beat target and matching arguments.beat_order")
        if tool == "get_bucket_context" and args.get("bucket_id") != bid:
            return self._log_rejection(action, source, "get_bucket_context requires arguments.bucket_id matching bucket_ref")
        if tool == "compare_bucket_to_normal_reference" and target != bucket_ref:
            return self._log_rejection(action, source, "Normal-reference comparison requires the current bucket target")
        if source == "agent":
            if not str(action.get("expected_information") or "").strip():
                return self._log_rejection(action, source, "State expected_information")
            if not str(action.get("why_this_action") or "").strip():
                return self._log_rejection(action, source, "Explain why this tool can change the judgment")
            if not isinstance(action.get("hypotheses"), list) or not action["hypotheses"]:
                return self._log_rejection(action, source, "State diagnostic hypotheses")
            # The registered question_id and bucket_ref already bind this call to the
            # reviewed question. A free-text paraphrase is not a reliable equality key.
            action = {**action, "current_question": inv.question}
        self._agent_signatures.add(signature)
        try:
            if tool == "inspect_bucket_members":
                result = self._inspect_bucket_members(bid, args)
            elif tool == "compare_bucket_to_normal_reference":
                result = self._compare_bucket_to_normal_reference(bid, args)
            else:
                result = super()._call_tool(action)
        except (TypeError, ValueError, KeyError) as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if result.get("ok") and tool == "get_target_context" and target.startswith("template:"):
            template_id = target.partition(":")[2]
            prior = [{"bucket_id": other_id, "symbol": other_inv.final_symbol,
                      "beat_count": len(self.backend.buckets[other_id].beat_orders),
                      "observation_id": (self.bucket_feature_summaries.get(other_id) or {}).get("observation_id")}
                     for other_id, other_inv in self.investigations.items()
                     if other_id != bid and other_id in self.backend.buckets
                     and other_inv.status == "assigned" and other_inv.final_symbol
                     and str(self.backend.buckets[other_id].features.get("template_id")) == template_id]
            result["same_template_prior_assignments"] = prior
            result["measurement_scope"] = ("RR context for this template only; for QRS width and "
                "patient N-reference morphology use compare_bucket_to_normal_reference on the current bucket")
            observation_id = result.get("observation_id")
            if observation_id in self.observations:
                self.observations[observation_id]["result"]["same_template_prior_assignments"] = prior
                self.observations[observation_id]["result"]["measurement_scope"] = result["measurement_scope"]
        entry = {"source": source, "bucket_id": bid, "question": action.get("current_question"),
                 "hypotheses_before": action.get("hypotheses") or inv.hypotheses,
                 "tool": tool, "target_ref": target, "arguments": args,
                 "member_selection_override": member_selection_override,
                 "why": action.get("why_this_action"),
                 "expected_information": action.get("expected_information") or inv.expected_information,
                 "ok": bool(result.get("ok")), "observation_id": result.get("observation_id"),
                 "new_evidence": _preview(result, limit=8), "error": result.get("error")}
        self.tool_calls.append(entry)
        if result.get("ok"):
            self._active_tool_calls += 1
            inv.tool_calls += 1
            inv.tool_history.append(entry)
            if source == "agent":
                inv.status = "awaiting_reassessment"
        return result

    def _log_rejection(self, action: dict, source: str, error: str, *, duplicate: bool = False) -> dict:
        self.tool_calls.append({"source": source, "bucket_id": str(action.get("bucket_ref") or ""),
                                "tool": action.get("tool"), "target_ref": action.get("target_ref"),
                                "arguments": action.get("arguments"),
                                "ok": False, "rejected": True, "duplicate": duplicate,
                                "observation_id": None, "error": error})
        return {"ok": False, "error": error}

    def _compare_bucket_to_normal_reference(self, bid: str, args: dict) -> dict:
        """Return measured candidate/N evidence; never infer a diagnostic class."""
        requested = args.get("reference_bucket_id")
        confirmed = [other_id for other_id, inv in self.investigations.items()
                      if other_id != bid and other_id in self.backend.buckets
                      and inv.status == "assigned" and inv.final_symbol == "N"
                      and len(self.backend.buckets[other_id].beat_orders) >= 8]
        # The N-majority morphology bucket is a usable within-patient waveform
        # reference before its diagnostic assignment. It may contain minority
        # ectopy, so the comparison reports its provisional status explicitly.
        provisional = [other_id for other_id, bucket in self.backend.buckets.items()
                       if other_id != bid and other_id not in confirmed
                       and len(bucket.beat_orders) >= 8
                       and bucket.candidate_group == "N"
                       and not any(order in self.backend.assignments
                                   for order in bucket.beat_orders)]
        candidates = confirmed or provisional
        if requested is not None:
            candidates = [other_id for other_id in candidates if other_id == requested]
        candidates.sort(key=lambda other_id: (
            (self.backend.buckets[other_id].features.get("refinement") or {}).get("role") != "long",
            -len(self.backend.buckets[other_id].beat_orders)))
        if not candidates:
            payload = {"ok": True, "tool": "compare_bucket_to_normal_reference", "bucket_id": bid,
                       "comparison_status": "unavailable",
                       "reason": "No confirmed N or provisional N-majority morphology bucket with at least 8 beats",
                       "interpretation_limit": "Unavailable is missing evidence, not evidence for V or S."}
        else:
            reference_id = candidates[0]
            reference_status = ("confirmed_N" if reference_id in confirmed else
                "provisional_long_RR_background" if
                (self.backend.buckets[reference_id].features.get("refinement") or {}).get("role") == "long"
                else "provisional_N_majority_template")
            reference = self.backend.buckets[reference_id]
            candidate = self.backend.buckets[bid]

            def measured_widths(bucket_id: str) -> dict:
                bucket = self.backend.buckets[bucket_id]
                measurement = (self.bucket_feature_summaries.get(bucket_id) or {}).get("measurement") or {}
                template = measurement.get("template_measurement") or {}
                channel = str(measurement.get("channel") or self._primary_channel)
                checked = {int(item["beat_order"]): item.get("measurement") or {}
                           for item in measurement.get("member_checks") or [] if item.get("beat_order") is not None}
                for order in bucket.beat_orders:
                    cached = self._member_cache.get((int(order), channel))
                    if cached:
                        checked[int(order)] = cached.get("measurement") or {}
                widths = []
                for item in checked.values():
                    if (item.get("boundary_quality") or {}).get("status") != "usable":
                        continue
                    features = item.get("features") or item
                    width = (features.get("QRS") or {}).get("QRSDuration")
                    if isinstance(width, (int, float)) and math.isfinite(float(width)):
                        widths.append(float(width))
                return {"bucket_id": bucket_id, "beat_count": len(bucket.beat_orders),
                        "template_id": bucket.features.get("template_id"),
                        "channel": channel, "template_qrs_ms": (template.get("QRS") or {}).get("QRSDuration"),
                        "template_boundary_quality": (template.get("boundary_quality") or {}).get("status"),
                        "template_selected_beat_count": measurement.get("selected_beat_count"),
                        "checked_member_count": len(checked), "usable_member_qrs_count": len(widths),
                        "member_qrs_min_median_max_ms": [round(min(widths), 1),
                            round(float(np.median(widths)), 1), round(max(widths), 1)] if widths else None}

            rows = self.backend.leaf[self.backend.leaf["beat_order"].isin(candidate.beat_orders)]
            try:
                morphology = RelativeEvidence(self.backend, reference_buckets=[reference]).summarize(candidate, rows)
            except Exception as exc:
                morphology = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}
            candidate_widths = measured_widths(bid)
            reference_widths = measured_widths(reference_id)
            lead_cache = getattr(self, "_normal_comparison_lead_cache", None)
            if lead_cache is None:
                lead_cache = self._normal_comparison_lead_cache = {}

            def additional_leads(bucket_id: str, main: dict) -> list[dict]:
                profiles = [main]
                for channel in self._alternate_ecg_channels:
                    if channel == main["channel"]:
                        continue
                    key = (bucket_id, channel)
                    if key not in lead_cache:
                        lead_rows = self.backend.leaf[self.backend.leaf["beat_order"].isin(
                            self.backend.buckets[bucket_id].beat_orders)]
                        try:
                            lead_cache[key] = extract_bucket_template(
                                self.edf_path, lead_rows, channel=channel,
                                max_template_beats=16, max_member_checks=3)
                        except Exception as exc:
                            lead_cache[key] = {"status": "unavailable",
                                               "reason": f"{type(exc).__name__}: {exc}"}
                    measured = lead_cache[key]
                    template = measured.get("template_measurement") or {}
                    member_widths = [float(width) for item in measured.get("member_checks") or []
                        if (((item.get("measurement") or {}).get("boundary_quality") or {}).get("status") == "usable")
                        and isinstance(width := ((item.get("measurement") or {}).get("QRS") or {})
                                       .get("QRSDuration"), (int, float)) and math.isfinite(float(width))]
                    profiles.append({"bucket_id": bucket_id, "channel": channel,
                        "status": measured.get("status"), "reason": measured.get("reason"),
                        "template_qrs_ms": (template.get("QRS") or {}).get("QRSDuration"),
                        "template_boundary_quality": (template.get("boundary_quality") or {}).get("status"),
                        "template_selected_beat_count": measured.get("selected_beat_count"),
                        "usable_member_qrs_count": len(member_widths),
                        "member_qrs_min_median_max_ms": [round(min(member_widths), 1),
                            round(float(np.median(member_widths)), 1), round(max(member_widths), 1)]
                            if member_widths else None})
                return profiles

            candidate_leads = additional_leads(bid, candidate_widths)
            reference_leads = additional_leads(reference_id, reference_widths)
            complete = (morphology.get("status") == "ok"
                        and candidate_widths["template_qrs_ms"] is not None
                        and reference_widths["template_qrs_ms"] is not None
                        and all(item.get("template_qrs_ms") is not None
                                for item in [*candidate_leads, *reference_leads]))
            payload = {"ok": True, "tool": "compare_bucket_to_normal_reference", "bucket_id": bid,
                       "comparison_status": "ok" if complete else "partial",
                       "reference_status": reference_status,
                       "reference_rr_votes": reference.features.get("template_rr_votes") or {},
                       "candidate": candidate_widths, "normal_reference": reference_widths,
                       "candidate_lead_qrs": candidate_leads,
                       "normal_reference_lead_qrs": reference_leads,
                       "morphology_comparison": morphology,
                       "interpretation_limit": ("Template QRS width is not every member's width; "
                           "width and morphology differences do not alone distinguish V from aberrant S. "
                           "A provisional reference is not a confirmed N diagnosis. "
                           "Check atrial timing, measurement quality and mixed members.")}
        scope = {_ref("bucket", bid)}
        if candidates:
            scope.add(_ref("bucket", candidates[0]))
        obs = self._record_observation("compare_bucket_to_normal_reference", _ref("bucket", bid),
                                       payload, scope=scope)
        return {**payload, "observation_id": obs}

    def _question_covers_target(self, question_ref: str, target_ref: str, tool: str) -> bool:
        if super()._question_covers_target(question_ref, target_ref, tool):
            return True
        if (tool != "get_target_context" or not question_ref.startswith("bucket:")
                or not target_ref.startswith(("template:", "interval:"))
                or target_ref not in self.targets):
            return False
        bucket = self.backend.buckets.get(question_ref.partition(":")[2])
        return bucket is not None and bool(
            set(self._orders_for_target(target_ref)).intersection(bucket.beat_orders))

    def _inspect_bucket_members(self, bid: str, args: dict) -> dict:
        bucket = self.backend.buckets[bid]
        orders = list(map(int, bucket.beat_orders))
        explicit = args.get("beat_orders")
        morphology_scores = {}
        if explicit is not None:
            if not isinstance(explicit, list) or not explicit or len(explicit) > 12:
                return {"ok": False, "error": "beat_orders must contain 1–12 members"}
            selected = [int(order) for order in explicit]
            if len(set(selected)) != len(selected) or not set(selected) <= set(orders):
                return {"ok": False, "error": "Selected members must be distinct members of this bucket"}
        else:
            ratios = self.backend.rr_ratio_by_order
            by_ratio = sorted(orders, key=lambda order: float(ratios.get(order, 1.0)))
            checked = (self.bucket_feature_summaries.get(bid, {}).get("measurement", {})
                       .get("member_checks") or [])
            suspect = [int(item["beat_order"]) for item in checked if
                       ((item.get("measurement") or {}).get("boundary_quality") or {}).get("status") == "suspect"]
            measured_qrs = []
            for item in checked:
                measurement = item.get("measurement") or {}
                value = (measurement.get("QRS") or {}).get("QRSDuration")
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    measured_qrs.append((float(value), int(item["beat_order"])))
            measured_qrs.sort()
            qrs_extremes = [measured_qrs[0][1], measured_qrs[-1][1]] if measured_qrs else []
            morphology_outliers = []
            if hasattr(self.backend, "_extract_morphology_vectors") and len(orders) >= 4:
                sampled = [orders[int(round(i))] for i in np.linspace(0, len(orders) - 1, min(64, len(orders)))]
                try:
                    vectors = self.backend._extract_morphology_vectors(sampled)
                    if len(vectors) >= 4:
                        matrix = {int(order): np.asarray(vector, dtype=float) for order, vector in vectors.items()}
                        centroid = np.median(np.stack(list(matrix.values())), axis=0)
                        norm = float(np.linalg.norm(centroid))
                        if norm > 0:
                            for order, vector in matrix.items():
                                denominator = float(np.linalg.norm(vector)) * norm
                                if denominator > 0:
                                    morphology_scores[order] = round(float(np.dot(vector, centroid) / denominator), 4)
                            morphology_outliers = [order for order, _ in sorted(morphology_scores.items(), key=lambda kv: kv[1])[:2]]
                except Exception:
                    morphology_outliers = []
            selected = list(dict.fromkeys([
                *suspect[:2], *morphology_outliers, *qrs_extremes,
                by_ratio[0], by_ratio[-1],
                orders[0], orders[len(orders)//4], orders[len(orders)//2],
                orders[3*len(orders)//4], orders[-1],
            ]))[:12]
        channel = str(args.get("channel") or self._primary_channel)
        if channel not in {self._primary_channel, *self._alternate_ecg_channels}:
            return {"ok": False, "error": f"Unavailable ECG channel: {channel}"}
        members = []
        new_count = 0
        for order in selected:
            key = (order, channel)
            if key not in self._member_cache:
                response = self._featuredb(order, channel)
                self._member_cache[key] = response
                new_count += 1
            else:
                response = self._member_cache[key]
            measurement = response.get("measurement") or {}
            features = measurement.get("features") or measurement
            quality = measurement.get("boundary_quality") or {}
            members.append({"beat_order": order, "rr_ratio": self.backend.rr_ratio_by_order.get(order),
                            "template_id": self.backend.template_id_by_order.get(order),
                            "morphology_similarity_to_sample_median": morphology_scores.get(order),
                            "status": measurement.get("status"), "boundary_quality": quality,
                            "P": features.get("P") if quality.get("status") == "usable" else None,
                            "PR": features.get("PR") if quality.get("status") == "usable" else None,
                            "QRS": features.get("QRS") if quality.get("status") == "usable" else None,
                            "error": response.get("error")})
        available = {field: sum(member[field] is not None for member in members)
                     for field in ("P", "PR", "QRS")}
        available["boundary_duration"] = sum(isinstance(
            (member.get("boundary_quality") or {}).get("duration_ms"), (int, float))
            for member in members)
        payload = {"ok": bool(members), "tool": "inspect_bucket_members", "bucket_id": bid,
                   "channel": channel, "members": members, "new_measurement_count": new_count,
                   "measurement_availability": available,
                   "unresolved_measurement_fields": [field for field in ("P", "PR", "QRS")
                                                     if not available[field]],
                   "selection": "RR/QRS extremes, morphology outliers, temporal positions, suspect checked members" if explicit is None else "explicit bucket members"}
        obs = self._record_observation("inspect_bucket_members", _ref("bucket", bid), payload,
                                       scope={_ref("bucket", bid), *(_ref("beat", order) for order in selected)})
        return {**payload, "observation_id": obs}

    def _run_rule_review(self) -> None:
        self._rule_active = True
        try:
            ranked = sorted(self.investigations.values(),
                            key=lambda inv: (inv.risk["risk_level"] != "high", -len(inv.risk["flags"])))
            for inv in ranked:
                if inv.risk["risk_level"] != "high" or self._leaf_tools_exhausted():
                    break
                bid = inv.bucket_id
                qid = self._question_keys.get(f"candidate:bucket:{bid}")
                if not qid:
                    continue
                codes = {flag["code"] for flag in inv.risk["flags"]}
                if "af_temporal_boundary" in codes and "cross_lead_qrs_disagreement" not in codes:
                    tool, args = "get_bucket_context", {"bucket_id": bid}
                else:
                    tool, args = "inspect_bucket_members", (
                        {"channel": self._alternate_ecg_channels[0]}
                        if "cross_lead_qrs_disagreement" in codes and self._alternate_ecg_channels else {})
                result = self._call_tool({"action": "call_tool", "tool": tool,
                    "target_ref": _ref("bucket", bid), "bucket_ref": _ref("bucket", bid),
                    "question_id": qid, "current_question": self.questions[qid]["question"],
                    "why_this_action": f"Fixed rule for {sorted(codes)}", "arguments": args})
                if result.get("ok"):
                    inv.status = "ready_to_assign"
                    inv.evidence_refs.append(result["observation_id"])
        finally:
            self._rule_active = False

    def _split_bucket(self, action: dict) -> dict:
        if self.mode == "direct":
            return {"ok": False, "error": "Splitting is disabled in direct mode"}
        bid = str(action.get("bucket_id") or "")
        bucket = self.backend.buckets.get(bid)
        inv = self.investigations.get(bid)
        if bucket is None or inv is None:
            return {"ok": False, "error": "Unknown bucket"}
        if bucket.candidate_group == "AF" or bucket.features.get("af_event_index") is not None:
            return {"ok": False, "error": "AF event background is protected from this split"}
        if self.mode == "agent" and inv.status not in {"needs_investigation", "ready_to_assign", "unresolvable"}:
            return {"ok": False, "error": "Review current evidence before splitting"}
        reason = str(action.get("reason") or "").strip()
        refs = action.get("evidence_refs")
        if not reason or not isinstance(refs, list) or not self._evidence_applies(refs, _ref("bucket", bid)):
            return {"ok": False, "error": "Split needs a reason and applicable current evidence"}
        criterion = action.get("criterion") or {}
        orders = list(map(int, bucket.beat_orders))
        if len(orders) < 2:
            return {"ok": False, "error": "Cannot split a one-beat bucket"}
        kind = criterion.get("type")
        if kind == "rr_ratio_threshold":
            try:
                threshold = float(criterion["threshold"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "Finite RR-ratio threshold required"}
            if not math.isfinite(threshold):
                return {"ok": False, "error": "Finite RR-ratio threshold required"}
            values = self.backend.rr_ratio_by_order
            if any(order not in values or not math.isfinite(float(values[order])) for order in orders):
                return {"ok": False, "error": "Every member needs a finite RR ratio"}
            left = [order for order in orders if float(values[order]) <= threshold]
            right = [order for order in orders if float(values[order]) > threshold]
        elif kind == "template_id":
            selected_id = criterion.get("template_id")
            left = [order for order in orders if self.backend.template_id_by_order.get(order) == selected_id]
            right = [order for order in orders if order not in set(left)]
        elif kind == "measured_qrs_threshold":
            try:
                threshold = float(criterion["threshold_ms"])
            except (KeyError, TypeError, ValueError):
                return {"ok": False, "error": "Finite measured QRS threshold required"}
            if not math.isfinite(threshold):
                return {"ok": False, "error": "Finite measured QRS threshold required"}
            channel = str(criterion.get("channel") or self._primary_channel)
            left = []
            for order in orders:
                measurement = (self._member_cache.get((order, channel)) or {}).get("measurement") or {}
                features = measurement.get("features") or measurement
                quality = measurement.get("boundary_quality") or {}
                width = (features.get("QRS") or {}).get("QRSDuration")
                if quality.get("status") == "usable" and isinstance(width, (int, float)) and float(width) >= threshold:
                    left.append(order)
            right = [order for order in orders if order not in set(left)]
        else:
            return {"ok": False, "error": "Supported criteria: rr_ratio_threshold, template_id, measured_qrs_threshold"}
        if not left or not right or set(left) & set(right) or set(left) | set(right) != set(orders):
            return {"ok": False, "error": "Split must produce two nonempty, disjoint, exhaustive children"}
        if any(order in self.backend.assignments for order in orders):
            return {"ok": False, "error": "Split before assigning the parent bucket"}
        before = {order for item in self.backend.buckets.values() for order in item.beat_orders}
        child_ids = [f"{bid}__temporal_a", f"{bid}__temporal_b"]
        if any(cid in self.backend.buckets for cid in child_ids):
            return {"ok": False, "error": "Child ID already exists"}
        del self.backend.buckets[bid]
        self.targets.pop(_ref("bucket", bid), None)
        self.bucket_feature_summaries.pop(bid, None)
        self._bucket_feature_signatures.pop(bid, None)
        getattr(self, "evidence_scope", {}).pop(bid, None)
        for cid, child_orders in zip(child_ids, [left, right]):
            features = {**self.backend._bucket_features(child_orders), "template_id": bucket.features.get("template_id"),
                        "refinement": {"parent_bucket_id": bid, "criterion": criterion, "reason": reason},
                        "review_required": True}
            self.backend.buckets[cid] = LeafBucket(bucket_id=cid, candidate_group=bucket.candidate_group,
                                                    beat_orders=child_orders, features=features)
        after = {order for item in self.backend.buckets.values() for order in item.beat_orders}
        if before != after or sum(map(lambda item: len(item.beat_orders), self.backend.buckets.values())) != len(before):
            raise RuntimeError("Partition invariant failed after split")
        parent_qid = self._question_keys.get(f"candidate:bucket:{bid}")
        if parent_qid:
            self.questions[parent_qid]["status"] = "superseded"
        inv.status = "split"
        measurements = self._measure_bucket_profiles()
        for cid in child_ids:
            ref = _ref("bucket", cid)
            self.targets[ref] = {"type": "bucket", "id": cid, "source": "temporal_evidence_split",
                                 "candidate_group": bucket.candidate_group,
                                 "beat_count": len(self.backend.buckets[cid].beat_orders)}
            self._add_question(f"Review evidence after splitting {bid}: {cid}", ref,
                               source="temporal_split", key=f"candidate:{ref}")
            self._refresh_investigation(cid)
        result = {"ok": True, "parent_bucket_id": bid, "child_bucket_ids": child_ids,
                  "child_counts": [len(left), len(right)], "partition_is_disjoint": True,
                  "new_featuredb_observations": [item.get("observation_id") for item in measurements
                                                  if item.get("bucket_id") in child_ids]}
        result["observation_id"] = self._record_observation("split_bucket_by_evidence", _ref("leaf", self.node.node_id),
                                                        result, scope={_ref("leaf", self.node.node_id)})
        return result

    def finalize(self, *, termination: str) -> dict:
        if self.last_feedback.get("budget_exhausted"):
            termination = "interaction_limit"
        decision = super().finalize(termination=termination)
        for bid, inv in self.investigations.items():
            bucket = self.backend.buckets.get(bid)
            if bucket is None:
                continue
            exported = {self.backend.assignments[order]["symbol"] for order in bucket.beat_orders
                        if order in self.backend.assignments}
            inv.exported_symbol = next(iter(exported)) if len(exported) == 1 else "mixed"
            inv.postprocess_override = bool(inv.final_symbol and inv.exported_symbol != inv.final_symbol)
            if termination != "resolved" and not inv.final_symbol:
                inv.status = f"unresolved_at_{termination}"
                inv.final_symbol = inv.exported_symbol
                inv.final_reason = f"Temporal stopped at {termination}; remaining members received the default fallback"
        self.node.memory.regional_summary["leaf_version"] = 6
        self.node.memory.provenance["last_updated_by"] = "temporal_leaf"
        counts = Counter(str((item.get("action") or {}).get("action")) for item in self.action_history)
        outcomes = Counter("rejected" if item.get("rejected") else "success" if item.get("ok") else "failed"
                           for item in self.tool_calls)
        summary = decision["summary"]
        usage_log = list(getattr(self.provider, "usage_log", []))
        token_totals = {key: sum(int(row.get(key) or 0) for row in usage_log)
                        for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        metrics = {"schema": "holter_reader_leaf_agent_metrics_v1", "mode": self.mode,
                   "initial_bucket_signature": self.initial_bucket_signature,
                   "initial_evidence_signature": self.initial_evidence_signature,
                   "automatic_preparation_calls": len(self.preparation_history),
                   "automatic_preparation_successes": sum(bool(item.get("ok")) for item in self.preparation_history),
                   "automatic_preparation_failures": sum(not bool(item.get("ok")) for item in self.preparation_history),
                   "active_tool_attempts": len(self.tool_calls),
                   "active_tool_executions": self._active_tool_calls,
                   "agent_tool_executions": sum(item.get("source") == "agent" and not item.get("rejected") for item in self.tool_calls),
                   "rule_tool_executions": sum(item.get("source") == "rule" and not item.get("rejected") for item in self.tool_calls),
                   "tool_outcomes": dict(outcomes),
                   "duplicate_attempts": sum(bool(item.get("duplicate")) for item in self.tool_calls),
                   "new_member_measurements": sum(int((item.get("new_evidence") or {}).get("new_measurement_count") or 0)
                                                  for item in self.tool_calls),
                   "reassessment_count": sum(len(inv.reassessments) for inv in self.investigations.values()),
                   "hypothesis_revision_count": sum(sum(a["hypotheses"] != b["hypotheses"]
                        for a, b in zip(inv.reviews, inv.reviews[1:])) for inv in self.investigations.values()),
                   "postprocess_override_bucket_count": sum(inv.postprocess_override for inv in self.investigations.values()),
                   "scope_guard_rejections": getattr(self, "scope_guard_rejections", 0),
                   "question_status_counts": dict(Counter(q["status"] for q in self.questions.values())),
                   "final_U_count": (summary.get("symbol_counts") or {}).get("U", 0),
                   "llm_rounds": len(self.action_history), "action_counts": dict(counts),
                   "llm_token_totals": token_totals, "token_usage_by_request": usage_log,
                   "replayed_decision_count": int(getattr(self.provider, "replayed_decision_count", 0)),
                   "monetary_cost": None,
                   "termination": termination}
        base = self.store.root / "nodes" / self.node.node_id / "temporal_leaf"
        base.mkdir(parents=True, exist_ok=True)
        for name, value in (("investigations.json", [inv.view() for inv in self.investigations.values()]),
                            ("evidence_scope.json", getattr(self, "evidence_scope", {})),
                            ("tool_calls.json", self.tool_calls), ("agent_metrics.json", metrics)):
            (base / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        summary["schema"] = "holter_reader_leaf_summary_v1"
        summary["budget_exhausted"] = bool(self.last_feedback.get("budget_exhausted"))
        summary["agent_metrics"] = metrics
        summary_path = Path(summary["outputs"]["leaf_summary_json"])
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        state = {"schema": "holter_reader_leaf_decision_v1", "node_id": self.node.node_id,
                 "mode": self.mode, "preparation": self.preparation_history,
                 "actions": self.action_history, "questions": list(self.questions.values()),
                 "evidence_scope": getattr(self, "evidence_scope", {}),
                 "bucket_featuredb": list(self.bucket_feature_summaries.values()),
                 "observations": {key: {**value, "scope": sorted(value["scope"])}
                                  for key, value in self.observations.items()},
                 "investigations": [inv.view() for inv in self.investigations.values()],
                 "tool_calls": self.tool_calls, "agent_metrics": metrics,
                 "ate_assessment": self.ate_assessment, "termination": termination,
                 "summary": summary}
        state_path = base / "state.json"
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        decision["schema"] = "holter_reader_leaf_decision_v1"
        decision["state_path"] = str(state_path)
        decision["metrics_path"] = str(base / "agent_metrics.json")
        return decision


def run_temporal_leaf(node, frame, store, provider, *, edf_path: Path, max_rounds: int = 50,
                auto_prepare: bool = True, mode: str = "agent", risk_config: RiskConfig | None = None,
                per_bucket_tool_budget: int = 2, leaf_tool_budget: int = 20,
                allow_image_upload: bool = False) -> dict:
    install_cached_template_similarity()
    engine = TemporalEngine(node, frame, store, provider, edf_path=edf_path,
                          max_rounds=max_rounds, auto_prepare=auto_prepare, mode=mode,
                          risk_config=risk_config, per_bucket_tool_budget=per_bucket_tool_budget,
                          leaf_tool_budget=leaf_tool_budget, allow_image_upload=allow_image_upload)
    return engine.run()
