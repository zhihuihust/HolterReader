"""LocalRR: morphology-first buckets, Agent-selected local RR evidence and exact splits."""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.rhythm import AF_LIKE, normalize_rhythm_label

from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.leaf_resolution.base_engine import _ref, _preview
from holter_reader.leaf_resolution.fast_similarity import install_cached_template_similarity
from holter_reader.leaf_resolution.temporal_engine import TemporalEngine
from holter_reader.leaf_resolution.risk_screening import RiskConfig

from holter_reader.leaf_resolution.rr_evidence import exact_rr_partition, rr_evidence, time_window


class LocalRREngine(TemporalEngine):
    review_unreviewed_before_deep_investigation = True
    # LocalRR actions can be rejected by layered RR/scope guards. Give the Agent
    # room to recover from an invalid or repeated review without increasing
    # tool budgets or permitting the same failing action indefinitely.
    no_progress_streak_limit = 4

    def instructions(self) -> str:
        base = super().instructions()
        return base.replace("Preparation already made disjoint buckets and FeatureDB summaries.",
            "Preparation made morphology-first disjoint buckets and FeatureDB summaries. "
            "For non-AF leaves, initial buckets follow morphology templates. The template-level RR "
            "majority is visible as a routing candidate, as in the earlier Leaf path, but does not split or "
            "diagnose their individual members. Inspect a local RR chart when timing is mixed.") + (
            "\nLocalRR local RR path: When a morphology bucket may mix regular and premature beats, "
            "review it as needs_investigation, then call get_bucket_rr_trend on bucket:ID. "
            "Arguments are optional start_time/end_time inside its time span. The tool returns a "
            "time-vs-previous-RR image, all-member numeric quantiles, real gaps and time drift. "
            "This RR tool does not measure QRS/RR correlation, P-QRS linkage, or S/V origin; "
            "absence of an RR split cannot rule out supraventricular aberrancy. "
            "An image is qualitative; use a returned gap_id to select a numeric gap, "
            "or place threshold_ms strictly between its low_ms and high_ms. "
            "A horizontal line selects RR BELOW the line, not beats before a time point. "
            "A rr_low_tail_gap risk flag is a request to inspect the RR trend before assigning "
            "the whole bucket; it is not an early diagnosis or a proposed threshold. "
            "If the local RR baseline drifts, shorten the time window; if bands overlap, do not "
            "force a millisecond split. To split, use split_bucket_by_evidence with criterion "
            '{"type":"rr_prev_ms_threshold","gap_id":"rr_gap_01","start_time":"...","end_time":"..."}'
            " and cite that bucket's get_bucket_rr_trend observation. Choose the gap_id "
            "from that observation, not this example. Explain the post-chart decision in reason; "
            "a separate reassessment field is optional. "
            "After inspecting RR evidence, choose the next executable action: split a supported "
            "gap, request a different targeted tool if evidence is insufficient, or resolve the bucket. "
            "A review may explain uncertainty but should not substitute for its chosen operation. "
            "The times must exactly match "
            "the inspected window. The runtime requires a numeric gap and creates short-RR, "
            "long-RR, and (if needed) outside-window buckets. All child buckets require new review; "
            "short-RR means premature TIMING CANDIDATE only, never automatic S/V. "
            "If a verified low-RR tail remains in a morphology bucket, split it for separate "
            "review before assigning a label to the large bucket; rarity and template similarity "
            "alone cannot establish the minority beats' class. If several gaps lie in the "
            "short-RR tail, prefer its outer boundary so the short candidates can be "
            "reviewed together without serial one-beat splits. For a short-RR child, use "
            "local_rr_context: same QRS shape and P polarity do not exclude S. Compare "
            "coupling with its local baseline, neighboring RR intervals, and P timing; "
            "short RR alone does not establish S either. Resolve all short children before "
            "spending optional tools on minor automatic P/PR variation in a coherent long-RR bucket. "
            "A long child with all-member regular timing and only automatic P/PR disagreement "
            "can be judged from current evidence when no other conflict remains. "
            "For a bucket of at most 8 beats that remains N/S/V-ambiguous, inspect its members "
            "once with inspect_bucket_members before leaving it U; pass all visible member beat_orders "
            "so the inspection covers the whole small bucket. Use local_rr_context and the returned "
            "member measurements to resolve each coherent child; if they show mixed evidence, "
            "split by a supported criterion or use beat-level evidence for the specific outlier. "
            "After any rejected action, read last_feedback and make a different valid move. "
            "Never repeat an identical review or tool call: use the named target tool, split on "
            "a measurable distinction, close the reviewed bucket with a supported label/U, or "
            "move on to the next unresolved bucket. Do not end the leaf while visible unresolved "
            "buckets remain merely because one review failed. "
            "For a short-RR group, QRS width variation alone is not a reason to split by width "
            "or call a member V: compare the timing and P/PR evidence across all members first, "
            "including the possibility of supraventricular beats with aberrant conduction. "
            "Do not claim a compensatory pause, retrograde P, or AV dissociation unless the "
            "provided measurements actually support it. An automatic P detection is fallible, "
            "so use it as evidence to compare hypotheses rather than absolute proof. "
            "The RR chart image is permitted; ECG waveform image tools remain disabled unless explicitly enabled.\n"
        )

    def _partition_template_rr_candidates(self, result: dict) -> dict:
        # Preserve Temporal's rhythm-level AF handling. Otherwise do not partition
        # by the legacy early/regular RR class during local preparation.
        if normalize_rhythm_label(self.focus.label) == AF_LIKE:
            return super()._partition_template_rr_candidates(result)
        grouped: dict[str, list[int]] = defaultdict(list)
        for order in sorted(self.orders):
            template_id = self.backend.template_id_by_order.get(order)
            grouped[str(template_id) if template_id is not None else "untemplated"].append(order)
        if sum(len(orders) for orders in grouped.values()) != len(self.orders):
            raise ValueError("LocalRR morphology partition lost beats")
        self.backend.buckets.clear()
        for index, (template_id, orders) in enumerate(sorted(grouped.items()), 1):
            profile = (getattr(self.backend, "template_profiles", {}).get(int(template_id), {})
                       if template_id.isdigit() else {})
            routing_votes = {str(self.backend.candidate_group_by_order.get(order) or "timing_unresolved")
                             for order in orders}
            routing_candidate = next(iter(routing_votes)) if len(routing_votes) == 1 else "timing_unresolved"
            bid = f"{self.node.node_id}__local_rr__morph_{index:03d}"
            self.backend.buckets[bid] = LeafBucket(
                bucket_id=bid, candidate_group=routing_candidate,
                beat_orders=orders,
                features={**self.backend._bucket_features(orders),
                          "bucket_method": "local_rr_morphology_first",
                          "template_id": template_id,
                          "template_rr_routing_candidate": routing_candidate,
                          "template_rr_votes": profile.get("rr_votes") or {},
                          "first_timestamp": str(pd.Timestamp(self._leaf_rows_by_order[orders[0]]["r_timestamp"])),
                          "last_timestamp": str(pd.Timestamp(self._leaf_rows_by_order[orders[-1]]["r_timestamp"])),
                          "review_required": True,
                          "rr_only_candidate_not_diagnosis": True},
            )
            for order in orders:
                self.backend.candidate_group_by_order[order] = routing_candidate
        result = dict(result)
        result["source_artifact_id"] = result.get("artifact_id")
        result["buckets"] = [self.backend._bucket_summary(bucket)
                             for bucket in self.backend.buckets.values()]
        result["created_bucket_count"] = len(self.backend.buckets)
        result["partition_is_disjoint"] = True
        result["partition_policy"] = "morphology_template_with_rr_vote_routing_no_member_timing_split"
        artifact = self.store.write_json("resolution_tool_output", result,
            Path("nodes") / self.node.node_id / "resolution" / "morphology_partition.json",
            node_id=self.node.node_id)
        result["artifact_id"] = artifact["artifact_id"]
        return result

    def _refine_early_rr_buckets(self, result: dict) -> dict:
        return result

    def _refresh_investigation(self, bucket_id: str) -> None:
        super()._refresh_investigation(bucket_id)
        if normalize_rhythm_label(self.focus.label) == AF_LIKE:
            return
        bucket = self.backend.buckets[bucket_id]
        # The template-aware RR ratio can mark regular long-RR background
        # members as escape/U when its local baseline is unavailable. After a
        # chart-supported split, use the actual all-member timing pattern to
        # rate this engineering flag; do not turn a weak ratio screen into a
        # high-risk clinical conflict.
        if bucket.candidate_group == "N" and (bucket.features.get("refinement") or {}).get("role") == "long":
            rhythm = (self.evidence_scope.get(bucket_id) or {}).get("all_member_rhythm") or {}
            fraction = rhythm.get("local_short_long_fraction")
            if isinstance(fraction, (int, float)) and fraction <= 0.05:
                risk = self.investigations[bucket_id].risk
                for flag in risk["flags"]:
                    if flag["code"] == "rr_heterogeneity":
                        flag["severity"] = "medium"
                        flag["detail"] += "; local short-long timing is coherent after RR split"
                risk["risk_level"] = ("high" if any(flag["severity"] == "high" for flag in risk["flags"])
                                       else "medium" if risk["flags"] else "low")
        if len(bucket.beat_orders) < 5:
            return
        values = sorted(float(v) for order in bucket.beat_orders
                        if (row := self._leaf_rows_by_order.get(int(order))) is not None
                        and (v := row.get("rr_prev_ms")) is not None
                        and pd.notna(v) and math.isfinite(float(v)) and float(v) > 0)
        if len(values) < 5:
            return
        median = float(np.median(values))
        low_limit = max(1, min(len(values) // 10, 24))
        gap = max(((values[i] - values[i - 1], i) for i in range(1, low_limit + 1)
                   if values[i - 1] < .8 * median), default=(0.0, 0))
        if gap[0] < 80.0:
            return
        risk = self.investigations[bucket_id].risk
        if not any(flag["code"] == "rr_low_tail_gap" for flag in risk["flags"]):
            obs = (self.bucket_feature_summaries.get(bucket_id) or {}).get("observation_id")
            risk["flags"].append({"code": "rr_low_tail_gap", "severity": "high",
                "detail": "A small low-RR tail is numerically separated; inspect its time context before whole-bucket assignment",
                "evidence_refs": [obs] if obs else []})
            risk["risk_level"] = "high"

    def _review_buckets(self, action: dict) -> dict:
        for review in action.get("reviews") or []:
            if not isinstance(review, dict) or review.get("status") != "ready_to_assign":
                continue
            bid = str(review.get("bucket_id") or "")
            inv = self.investigations.get(bid)
            if (inv is not None and self.mode == "agent" and
                    any(flag["code"] == "rr_low_tail_gap" for flag in inv.risk["flags"]) and
                    not any(item.get("tool") == "get_bucket_rr_trend" and item.get("ok")
                            for item in inv.tool_history) and
                    not self._bucket_tools_exhausted(inv) and
                    not self._leaf_tools_exhausted()):
                return {"ok": False, "error": f"Bucket {bid} has a separated low-RR tail. Review its RR trend before whole-bucket assignment."}
            if self._unresolved_low_tail(bid, str(review.get("symbol") or "")):
                return {"ok": False, "error": (
                    f"Bucket {bid} still mixes a separated low-RR tail with its main band. "
                    "Split at a verified RR gap and review both children before whole-bucket assignment; "
                    "a small minority or common template does not establish its beat class.")}
        return super()._review_buckets(action)

    def _unresolved_low_tail(self, bucket_id: str, symbol: str) -> bool:
        inv = getattr(self, "investigations", {}).get(bucket_id)
        return bool(self.mode == "agent" and symbol != "U" and inv is not None
                    and any(flag["code"] == "rr_low_tail_gap" for flag in inv.risk["flags"])
                    and any(item.get("tool") == "get_bucket_rr_trend" and item.get("ok")
                            for item in inv.tool_history))

    def _whole_bucket_scope_issue(self, bid: str) -> str:
        issue = super()._whole_bucket_scope_issue(bid)
        if not issue:
            return ""
        bucket = self.backend.buckets[bid]
        if ((bucket.features.get("refinement") or {}).get("role") != "long"
                or bucket.candidate_group != "N"):
            return issue
        scope = self.evidence_scope.get(bid) or {}
        codes = set((scope.get("member_featuredb") or {}).get("disagreement_codes") or [])
        rhythm = scope.get("all_member_rhythm") or {}
        auto_p_pr = {"member_p_direction_disagreement", "member_p_heterogeneity",
                     "member_pr_heterogeneity"}
        fraction = rhythm.get("local_short_long_fraction")
        if (codes and codes <= auto_p_pr and not self._unresolved_low_tail(bid, "N")
                and isinstance(fraction, (int, float)) and fraction <= .05
                and int(rhythm.get("local_rr_pair_count") or 0) >= 20
                and len(rhythm.get("template_id_counts") or {}) == 1):
            # The Agent still has to justify N. This only removes a sampling
            # veto for automatic P/PR variability after the RR tail was split.
            return ""
        return issue

    def _assign(self, action: dict) -> dict:
        for item in action.get("assignments") or []:
            ref = str(item.get("target_ref") or "")
            if ref.startswith("bucket:") and self._unresolved_low_tail(
                    ref.partition(":")[2], str(item.get("symbol") or "")):
                return {"ok": False, "error": (
                    f"Bucket {ref} has an unresolved separated low-RR tail. "
                    "Split and review the timing candidates before assigning the whole bucket.")}
        return super()._assign(action)

    def state_view(self) -> dict:
        state = super().state_view()
        state["schema"] = "holter_reader_leaf_decision_v1"
        state["rr_timing_policy"] = "Template RR votes route review only; inspect the target RR trend before a local millisecond split"
        if state.get("phase") == "reassess":
            visible = state.get("visible_bucket_ids") or []
            if visible and self.investigations[visible[0]].tool_history and \
                    self.investigations[visible[0]].tool_history[-1].get("tool") == "get_bucket_rr_trend":
                state["allowed_actions"] = ["review_buckets", "split_bucket_by_evidence"]
                state["next_step"] = "Use the inspected RR numbers and image: split at a real local gap, or reassess without splitting."
        if normalize_rhythm_label(self.focus.label) != AF_LIKE:
            # Expose the template-level routing conclusion. The raw ratio
            # classes often include U for missing baseline and are unreliable
            # on a separated long-RR background; they are not diagnoses.
            for item in state.get("bucket_featuredb_preview") or []:
                for key in ("rr_class_counts", "rr_ratio_range", "rr_ratio_median"):
                    item.pop(key, None)
                bid = item.get("bucket_id")
                bucket = self.backend.buckets.get(bid)
                if bucket is not None:
                    item["template_rr_routing_candidate"] = bucket.features.get("template_rr_routing_candidate")
                rhythm = ((item.get("evidence_scope") or {}).get("all_member_rhythm") or {})
                for key in ("rr_class_counts", "consecutive_order_runs_by_rr_class"):
                    rhythm.pop(key, None)
            for item in state.get("bucket_featuredb_preview") or []:
                bid = item.get("bucket_id")
                bucket = self.backend.buckets.get(bid)
                if bucket is not None and len(bucket.beat_orders) <= 8:
                    item["local_rr_context"] = self._small_bucket_rr_context(bucket.beat_orders)
        return state

    def _small_bucket_rr_context(self, beat_orders: list[int]) -> list[dict]:
        all_orders = sorted(self._leaf_rows_by_order)

        def rr_value(order: int, key: str) -> float | None:
            row = self._leaf_rows_by_order.get(order)
            if row is None:
                return None
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                return None
            return round(value, 1) if math.isfinite(value) and value > 0 else None

        result = []
        for order in sorted(map(int, beat_orders)):
            index = bisect_left(all_orders, order)
            nearby = all_orders[max(0, index - 2):min(len(all_orders), index + 3)]
            previous = rr_value(order, "rr_prev_ms")
            following = rr_value(order, "rr_next_ms")
            baseline = rr_value(order, "rr_base_ms")
            result.append({"beat_order": order, "rr_prev_ms": previous,
                           "rr_next_ms": following,
                           "local_baseline_rr_ms": baseline,
                           "prematurity_ratio": round(previous / baseline, 3)
                           if previous is not None and baseline is not None else None,
                           "rr_pair_to_two_baselines_ratio": round(
                               (previous + following) / (2 * baseline), 3)
                           if previous is not None and baseline is not None and following is not None
                           else None,
                           "neighbor_rr_prev_ms": [{"beat_order": near,
                                                    "rr_prev_ms": rr_value(near, "rr_prev_ms")}
                                                   for near in nearby]})
        return result

    def _active_call(self, action: dict, *, source: str) -> dict:
        if action.get("tool") != "get_bucket_rr_trend":
            return super()._active_call(action, source=source)
        if source != "agent" or self.mode != "agent":
            return self._log_rejection(action, source, "RR chart requires Agent mode")
        bucket_ref = str(action.get("bucket_ref") or "")
        target_ref = str(action.get("target_ref") or "")
        if not bucket_ref.startswith("bucket:") or target_ref != bucket_ref:
            return self._log_rejection(action, source, "RR chart requires matching bucket_ref and target_ref")
        bid = bucket_ref.partition(":")[2]
        bucket = self.backend.buckets.get(bid)
        inv = self.investigations.get(bid)
        if bucket is None or inv is None or inv.status not in {"needs_investigation", "deferred"} or not inv.question:
            return self._log_rejection(action, source, "Review an active bucket and state an RR question first")
        if self._question_keys.get(f"candidate:bucket:{bid}") != action.get("question_id"):
            return self._log_rejection(action, source, "Use this bucket's registered question_id")
        if self._bucket_tools_exhausted(inv) or self._leaf_tools_exhausted():
            return self._log_rejection(action, source, "Tool budget exhausted")
        if not all((isinstance(action.get(key), str) and action[key].strip()) for key in
                   ("expected_information", "why_this_action")) or not action.get("hypotheses"):
            return self._log_rejection(action, source, "State hypotheses, expected_information and why_this_action")
        args = action.get("arguments") or {}
        if not isinstance(args, dict):
            return self._log_rejection(action, source, "Tool arguments must be an object")
        signature = json.dumps(["get_bucket_rr_trend", bid, args], sort_keys=True, default=str)
        if signature in self._agent_signatures:
            return self._log_rejection(action, source, "Identical active RR chart already requested", duplicate=True)
        try:
            start, end = time_window(self.backend.leaf, list(bucket.beat_orders), args)
            fingerprint = hashlib.sha256(f"{bid}|{start}|{end}".encode()).hexdigest()[:12]
            path = self.store.root / "nodes" / self.node.node_id / "resolution" / "figures" / f"rr_{fingerprint}.png"
            result = rr_evidence(self.backend.leaf, list(bucket.beat_orders), start, end, path)
            result["bucket_id"] = bid
            result["measurement_scope"] = {
                "measured": ["previous-RR distribution", "RR time trend", "numeric RR gaps"],
                "not_measured": ["QRS-width versus RR association", "P-QRS linkage", "S versus V origin"],
                "interpretation_limit": "No RR gap does not distinguish ventricular origin from supraventricular beats with aberrant conduction.",
            }
            result["bucket_membership_hash"] = hashlib.sha256(
                json.dumps(sorted(map(int, bucket.beat_orders))).encode()).hexdigest()
            obs = self._record_observation("get_bucket_rr_trend", bucket_ref, result, scope={bucket_ref})
            result["observation_id"] = obs
            self.last_image = str(path)
            self._agent_signatures.add(signature)
            entry = {"source": source, "bucket_id": bid, "question": inv.question,
                     "hypotheses_before": action.get("hypotheses"), "tool": "get_bucket_rr_trend",
                     "target_ref": target_ref, "arguments": args, "why": action["why_this_action"],
                     "expected_information": action["expected_information"], "ok": True,
                     "observation_id": obs, "new_evidence": _preview(result, limit=8)}
            self.tool_calls.append(entry)
            inv.tool_history.append(entry)
            inv.tool_calls += 1
            self._active_tool_calls += 1
            inv.status = "awaiting_reassessment"
            return result
        except (ValueError, KeyError, TypeError) as exc:
            return self._log_rejection(action, source, str(exc))

    def _split_bucket(self, action: dict) -> dict:
        criterion = action.get("criterion") or {}
        if criterion.get("type") != "rr_prev_ms_threshold":
            return super()._split_bucket(action)
        if self.mode != "agent":
            return {"ok": False, "error": "Local RR splits require Agent mode"}
        bid = str(action.get("bucket_id") or "")
        bucket = self.backend.buckets.get(bid)
        inv = self.investigations.get(bid)
        if bucket is None or inv is None or inv.status not in {"needs_investigation", "ready_to_assign", "awaiting_reassessment"}:
            return {"ok": False, "error": "Review the current bucket before splitting"}
        if bucket.candidate_group == "AF" or bucket.features.get("af_event_index") is not None:
            return {"ok": False, "error": "AF event buckets cannot be split by RR threshold"}
        reason = str(action.get("reason") or "").strip()
        refs = action.get("evidence_refs")
        if not reason or not isinstance(refs, list) or not self._evidence_applies(refs, _ref("bucket", bid)):
            return {"ok": False, "error": "Split needs a reason and current bucket evidence refs"}
        evidence = [self.observations[ref]["result"] for ref in refs
                    if ref in self.observations and self.observations[ref]["tool"] == "get_bucket_rr_trend"
                    and self.observations[ref]["target_ref"] == _ref("bucket", bid)]
        if not evidence:
            return {"ok": False, "error": "Cite a get_bucket_rr_trend observation for this bucket"}
        if inv.status == "awaiting_reassessment" and (
                not inv.tool_history or inv.tool_history[-1].get("observation_id") not in refs):
            return {"ok": False, "error": "Cite the latest RR observation before splitting"}
        try:
            start = pd.Timestamp(criterion["start_time"])
            end = pd.Timestamp(criterion["end_time"])
        except (KeyError, TypeError, ValueError) as exc:
            return {"ok": False, "error": f"Inspected start/end times required: {exc}"}
        membership_hash = hashlib.sha256(json.dumps(sorted(map(int, bucket.beat_orders))).encode()).hexdigest()
        matching = [item for item in evidence
                    if pd.Timestamp(item["start_time"]) == start and pd.Timestamp(item["end_time"]) == end
                    and item.get("bucket_membership_hash") == membership_hash]
        if not matching:
            return {"ok": False, "error": "Split must use the exact inspected RR window and unchanged bucket membership"}
        if criterion.get("gap_id"):
            selected = next((gap for gap in matching[-1].get("gaps_at_least_30_ms", [])
                             if gap.get("gap_id") == criterion["gap_id"]), None)
            if selected is None:
                return {"ok": False, "error": "gap_id must identify a numeric gap in the cited RR observation"}
            threshold = (float(selected["low_ms"]) + float(selected["high_ms"])) / 2
        else:
            try:
                threshold = float(criterion["threshold_ms"])
            except (KeyError, TypeError, ValueError) as exc:
                return {"ok": False, "error": f"A gap_id or numeric threshold_ms is required: {exc}"}
        if any(order in self.backend.assignments for order in bucket.beat_orders):
            return {"ok": False, "error": "Split before assigning the parent bucket"}
        try:
            partition = exact_rr_partition(self.backend.leaf, list(map(int, bucket.beat_orders)),
                                           start, end, threshold)
        except (ValueError, KeyError) as exc:
            return {"ok": False, "error": str(exc)}
        groups = [("short", partition["short"]), ("long", partition["long"])]
        if partition["other"]:
            groups.append(("outside", partition["other"]))
        original = {order for b in self.backend.buckets.values() for order in b.beat_orders}
        child_ids = [f"{bid}__local_rr_{name}" for name, _ in groups]
        if any(cid in self.backend.buckets for cid in child_ids):
            return {"ok": False, "error": "Child ID already exists"}
        del self.backend.buckets[bid]
        self.targets.pop(_ref("bucket", bid), None)
        self.bucket_feature_summaries.pop(bid, None)
        self._bucket_feature_signatures.pop(bid, None)
        self.evidence_scope.pop(bid, None)
        for (name, orders), cid in zip(groups, child_ids):
            candidate = "early" if name == "short" else "N" if name == "long" else "timing_unresolved"
            features = {**self.backend._bucket_features(orders),
                        "template_id": bucket.features.get("template_id"),
                        "first_timestamp": str(min(pd.Timestamp(self._leaf_rows_by_order[order]["r_timestamp"]) for order in orders)),
                        "last_timestamp": str(max(pd.Timestamp(self._leaf_rows_by_order[order]["r_timestamp"]) for order in orders)),
                        "review_required": True,
                        "refinement": {"parent_bucket_id": bid, "role": name,
                                       "criterion": criterion, "reason": reason,
                                       "rr_gap_ms": partition["actual_gap_ms"]},
                        "rr_only_candidate_not_diagnosis": True}
            self.backend.buckets[cid] = LeafBucket(bucket_id=cid, candidate_group=candidate,
                                                    beat_orders=orders, features=features)
        after = {order for b in self.backend.buckets.values() for order in b.beat_orders}
        if after != original or sum(len(b.beat_orders) for b in self.backend.buckets.values()) != len(original):
            raise RuntimeError("LocalRR split partition invariant failed")
        parent_qid = self._question_keys.get(f"candidate:bucket:{bid}")
        if parent_qid:
            self.questions[parent_qid]["status"] = "superseded"
        inv.status = "split"
        if inv.tool_history and inv.tool_history[-1].get("observation_id") in refs:
            inv.reassessments.append({"after_tool": inv.tool_history[-1],
                                      "judgment": str(action.get("reassessment") or reason),
                                      "status": "split", "evidence_refs": list(refs)})
        measurements = self._measure_bucket_profiles()
        for cid in child_ids:
            self.targets[_ref("bucket", cid)] = {"type": "bucket", "id": cid,
                                                  "source": "local_rr_split",
                                                  "candidate_group": self.backend.buckets[cid].candidate_group,
                                                  "beat_count": len(self.backend.buckets[cid].beat_orders)}
            self._add_question(f"Review {cid} after local RR split", _ref("bucket", cid),
                               source="local_rr_split", key=f"candidate:bucket:{cid}")
            self._refresh_investigation(cid)
        result = {"ok": True, "parent_bucket_id": bid, "child_bucket_ids": child_ids,
                  "child_counts": [len(orders) for _, orders in groups],
                  "short_group_is_timing_candidate_only": True,
                  "actual_gap_ms": partition["actual_gap_ms"],
                  "threshold_ms": threshold,
                  "max_short_rr_ms": partition["max_short_rr_ms"],
                  "min_long_rr_ms": partition["min_long_rr_ms"],
                  "partition_is_disjoint": True,
                  "new_featuredb_observations": [item.get("observation_id") for item in measurements
                                                if item.get("bucket_id") in child_ids]}
        result["observation_id"] = self._record_observation("split_bucket_by_evidence",
            _ref("leaf", self.node.node_id), result, scope={_ref("leaf", self.node.node_id)})
        return result

    def _write_live_trace(self) -> None:
        super()._write_live_trace()
        if not hasattr(self, "investigations"):
            return
        source = self.store.root / "nodes" / self.node.node_id / "temporal_leaf" / "live_trace.json"
        target = self.store.root / "nodes" / self.node.node_id / "resolution" / "live_trace.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload["schema"] = "holter_reader_leaf_decision_v1"
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def finalize(self, *, termination: str) -> dict:
        decision = super().finalize(termination=termination)
        self.node.memory.regional_summary["leaf_version"] = 7
        self.node.memory.provenance["last_updated_by"] = "resolution"
        summary = decision.get("summary") or {}
        summary["schema"] = "holter_reader_leaf_summary_v1"
        if isinstance(summary.get("agent_metrics"), dict):
            summary["agent_metrics"]["schema"] = "holter_reader_leaf_agent_metrics_v1"
        summary_path = Path((summary.get("outputs") or {}).get("leaf_summary_json") or "")
        if summary_path.is_file():
            summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        base = self.store.root / "nodes" / self.node.node_id / "resolution"
        base.mkdir(parents=True, exist_ok=True)
        old_base = self.store.root / "nodes" / self.node.node_id / "temporal_leaf"
        for name in ("investigations.json", "evidence_scope.json", "tool_calls.json", "agent_metrics.json", "state.json"):
            payload = json.loads((old_base / name).read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "schema" in payload:
                payload["schema"] = str(payload["schema"]).replace("temporal", "local_rr")
            if name == "state.json" and isinstance(payload, dict):
                (payload.get("summary") or {})["schema"] = "holter_reader_leaf_summary_v1"
                if isinstance(payload.get("agent_metrics"), dict):
                    payload["agent_metrics"]["schema"] = "holter_reader_leaf_agent_metrics_v1"
                embedded = (payload.get("summary") or {}).get("agent_metrics")
                if isinstance(embedded, dict):
                    embedded["schema"] = "holter_reader_leaf_agent_metrics_v1"
            (base / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        decision["schema"] = "holter_reader_leaf_decision_v1"
        decision["state_path"] = str(base / "state.json")
        decision["metrics_path"] = str(base / "agent_metrics.json")
        return decision


def run_local_rr_leaf(node, frame, store, provider, *, edf_path: Path, max_rounds: int = 50,
                auto_prepare: bool = True, mode: str = "agent", risk_config: RiskConfig | None = None,
                per_bucket_tool_budget: int | None = None, leaf_tool_budget: int | None = None,
                allow_image_upload: bool = False) -> dict:
    install_cached_template_similarity()
    engine = LocalRREngine(node, frame, store, provider, edf_path=edf_path,
        max_rounds=max_rounds, auto_prepare=auto_prepare, mode=mode,
        risk_config=risk_config, per_bucket_tool_budget=per_bucket_tool_budget,
        leaf_tool_budget=leaf_tool_budget, allow_image_upload=allow_image_upload)
    return engine.run()
