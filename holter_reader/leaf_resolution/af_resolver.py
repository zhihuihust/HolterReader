"""Protected AF screening for LocalRR's compact leaf path.

RR2D finds a temporal candidate. Template RR voting may describe beats outside
that candidate but must never turn the candidate into an automatic N bucket.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from holter_reader.rhythm import normalize_rhythm_label

from holter_reader.leaf_resolution.apply_decision import _apply_leaf_decision
from holter_reader.leaf_resolution.validation import validate_leaf_decision
from holter_reader.leaf_resolution.leaf_models import LEAF_DONE, LEAF_SCHEMA
from holter_reader.leaf_resolution.beat_tools import LeafTools
from holter_reader.workspace.het import HETNode
from holter_reader.workspace.repository import DataRepository
from holter_reader.leaf_resolution.resolver import _normalize_action, _record_rejection, _screened_af_cores, _validate_assignments
from holter_reader.leaf_resolution.event_state import LeafResolutionState


class AFProtectedLeafTools(LeafTools):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.protected_af_orders: set[int] = set()
        self.protected_af_intervals: list[dict] = []
        self.af_featuredb_reviewed: set[str] = set()

    def _run_rr2d_af_filter(self) -> dict:
        result = super()._run_rr2d_af_filter()
        cores, self.protected_af_orders = _screened_af_cores(self, result)
        self.protected_af_intervals = cores
        self.candidate_group_by_order = {order: "AF" for order in self.protected_af_orders}
        result.update({"protected_af_candidate_beat_count": len(self.protected_af_orders),
                       "protected_af_intervals": cores,
                       "screening_note": "RR event is a candidate; check P/PR and rhythm context before Af assignment"})
        artifact = self.store.write_json("leaf_tool_output", result,
            self._tool_path("local_rr_af_protected_screen.json"), node_id=self.node.node_id)
        result["protected_artifact_id"] = artifact["artifact_id"]
        return result

    def _get_bucket_featuredb(self, bucket_id: str, selected_orders: list[int] | None) -> dict:
        result = super()._get_bucket_featuredb(bucket_id, selected_orders)
        if result.get("ok"):
            self.af_featuredb_reviewed.add(bucket_id)
        return result

    def _assign_bucket_labels(self, args: dict) -> dict:
        assignments = args.get("assignments") or []
        if not isinstance(assignments, list):
            raise ValueError("assignments must be a list")
        unreviewed = [str(item.get("bucket_id")) for item in assignments if isinstance(item, dict)
                      and str(item.get("bucket_id")) in self.buckets
                      and self.buckets[str(item.get("bucket_id"))].candidate_group == "AF"
                      and str(item.get("symbol")) != "U"
                      and str(item.get("bucket_id")) not in self.af_featuredb_reviewed]
        if unreviewed:
            raise ValueError("Review AF candidate P/PR/QRS with get_bucket_featuredb before assigning: "
                             + ", ".join(unreviewed))
        return super()._assign_bucket_labels(args)


AF_PROMPT_SUFFIX = """
LocalRR rules for AF-like nodes. run_rr2d_af_filter identifies candidate AF intervals only.
Subsequent template clustering can characterize morphology, but a template RR majority vote must
never move protected intervals into N_auto. cluster_leaf_buckets creates candidate AF_core buckets
and disjoint buckets outside these intervals. First call get_bucket_featuredb on AF_core and inspect
P waves, PR intervals, QRS complexes and signal quality in multiple members. Weigh these findings
against sustained irregularly irregular RR intervals and episode boundaries to assign Af/N/U.
Automated P-wave detection alone cannot exclude Af. An isolated missing P wave cannot establish Af.
Adjudicate each candidate. Assess outside buckets separately without extending AF_core conclusions
beyond the boundaries. Call finalize only after assigning every bucket.
"""


def _compact_af_featuredb(result: dict) -> dict:
    """Preserve P/PR and width evidence without resending every measurement field."""
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error")}
    summary = {}
    for alias in (result.get("members") or [{}])[0].get("leads", {}):
        leads = [item.get("leads", {}).get(alias, {}) for item in result.get("members", [])]
        p_counts = {}
        pr_values = []
        for lead in leads:
            p = str((lead.get("P") or {}).get("exist"))
            p_counts[p] = p_counts.get(p, 0) + 1
            pr = (lead.get("PR") or {}).get("interval")
            if isinstance(pr, (int, float)) and np.isfinite(pr):
                pr_values.append(float(pr))
        summary[alias] = {"p_exist_counts": p_counts,
                          "pr_median_ms": round(float(np.median(pr_values)), 1) if pr_values else None}
    return {"ok": True, "bucket_id": result["bucket_id"],
            "bucket_beat_count": result["bucket_beat_count"],
            "measured_member_count": result["measured_member_count"],
            "member_selection": result["member_selection"],
            "member_p_pr_by_lead": summary,
            "member_width_summary": result["member_width_summary"],
            "normal_reference_status": result["normal_reference_status"],
            "normal_reference_width_summary": result["normal_reference_width_summary"],
            "interpretation_limit": result["interpretation_limit"]}


def _action_targets(action):
    """Even a malformed action may identify the single bucket that stalled."""
    targets = [action.get("bucket_id")]
    ids = action.get("bucket_ids")
    if isinstance(ids, list):
        targets.extend(ids)
    elif isinstance(ids, str):
        targets.append(ids)
    rows = action.get("assignments")
    if isinstance(rows, dict):
        rows = [rows]
    if isinstance(rows, list):
        targets.extend(row.get("bucket_id") for row in rows if isinstance(row, dict))
    return {bid for bid in targets if isinstance(bid, str) and bid.strip()}


def resolve_af_leaf(node: HETNode, frame: pd.DataFrame, store: DataRepository,
                 provider, *, edf_path: Path, max_rounds: int = 50, adaptive: bool = False) -> dict:
    """Compact AF episode review; an AF screen never becomes an automatic N vote."""
    tools = AFProtectedLeafTools(frame, store, node, edf_path=edf_path)
    trace: list[dict] = []
    live_path = store.root / "nodes" / node.node_id / "resolution" / "af_live_trace.json"
    live_path.parent.mkdir(parents=True, exist_ok=True)

    def save_trace() -> None:
        live_path.write_text(json.dumps({"schema": "holter_reader_leaf_af_trace_v1",
            "node_id": node.node_id, "trace": trace,
            "usage_log": getattr(provider, "usage_log", [])}, ensure_ascii=False, indent=2,
            default=str), encoding="utf-8")

    for name in ("get_leaf_beats", "run_rr2d_af_filter", "build_morphology_templates",
                 "classify_template_rr", "cluster_leaf_buckets"):
        result = tools.handle(name, {})
        if name == "run_rr2d_af_filter":
            rr2d_screened_count = int(result.get("af_candidate_beat_count") or 0)
        trace.append({"source": "local_preparation", "tool": name,
                      "ok": result.get("ok"), "artifact_id": result.get("artifact_id")})
        save_trace()
        if not result.get("ok"):
            raise RuntimeError(f"AF preparation failed at {name}: {result.get('error')}")
    af_intervals = list(tools.protected_af_intervals)
    resolution = LeafResolutionState(node, candidates=af_intervals)
    resolution.observe("run_rr2d_af_filter", next((row.get("artifact_id") for row in trace
        if row.get("tool") == "run_rr2d_af_filter"), None))
    featuredb: dict[str, dict] = {}
    seen_requests = tools.af_featuredb_reviewed
    failed_request_counts = Counter()

    def measure(bid, source):
        result = tools.handle("get_bucket_featuredb", {"bucket_id": bid})
        ok = bool(result.get("ok"))
        trace.append({"source": source, "tool": "get_bucket_featuredb", "bucket_id": bid,
                      "ok": ok, "artifact_id": result.get("artifact_id"), "error": result.get("error")})
        resolution.observe("get_bucket_featuredb", result.get("artifact_id"), ok=ok)
        featuredb[bid] = _compact_af_featuredb(result)
        if ok:
            seen_requests.add(bid)
        else:
            failed_request_counts[bid] += 1
        return ok

    def assignment_error(bucket, symbol):
        if bucket.candidate_group == "AF" and symbol != "U" and bucket.bucket_id not in seen_requests:
            return (f"{bucket.bucket_id}: Call more_evidence with bucket_ids containing all "
                    "unmeasured AF candidates before assigning Af.")
        return None

    # Required evidence and Agent-selected requests share the initial try plus two retries.
    max_attempts = 3
    if not adaptive:
        for bid, bucket in tools.buckets.items():
            if bucket.candidate_group != "AF" and bucket.features.get("bucket_method") != "template_auto_N":
                continue
            while failed_request_counts[bid] < max_attempts:
                if measure(bid, "required_evidence"):
                    break
            save_trace()

    rounds = 0
    feedback = ""
    proposals: dict[str, dict] = {}
    stagnation_counts = {}
    stagnant_rounds = 0
    stop_reason = "round_budget"
    while rounds < max_rounds and len(proposals) < len(tools.buckets):
        state = {"phase": "af_classification", "node_id": node.node_id,
                 "regional_rhythm_label": normalize_rhythm_label(node.memory.regional_summary.get("regional_rhythm_label")),
                 "af_rr_intervals": af_intervals,
                 "rr2d_screened_candidate_count": rr2d_screened_count,
                 "protected_af_core_beat_count": len(tools.protected_af_orders),
                 "buckets": [{"bucket_id": bucket.bucket_id,
                              "candidate_group": bucket.candidate_group,
                              "beat_count": len(bucket.beat_orders),
                              "features": {key: value for key, value in bucket.features.items()
                                           if key not in {"beat_orders"}}}
                             for bucket in tools.buckets.values()],
                 "featuredb_evidence": featuredb.copy(),
                 "pending_bucket_ids": [bid for bid in tools.buckets if bid not in proposals],
                 "resolved_assignments": [{"bucket_id": bid, "symbol": item["symbol"]}
                                          for bid, item in proposals.items()],
                 "resolution": resolution.context(),
                 "last_feedback": feedback,
                 "allowed_outputs": [
                     {"action": "more_evidence", "bucket_ids": ["selected current bucket IDs"]},
                     {"action": "assign", "assignments": [
                         {"bucket_id": "one or more pending bucket IDs", "symbol": "N|S|V|Af|Se|Ve|U",
                          "reason": "RR episode plus P/PR/QRS and morphology evidence"}]}]}
        raw_action = provider.decide(instructions=(
            "You are reviewing an AF-like Holter leaf. The RR2D event and refined temporal core are "
            "screening candidates, not final labels. Compare P/PR/QRS and RR evidence separately "
            "for protected AF core and outside buckets. "
            "Every pending bucket with candidate_group='AF' requires FeatureDB review before assigning Af; "
            "pass ALL unmeasured AF bucket_ids together in a single more_evidence call rather than only "
            "sampling a subset. For non-AF outside buckets, request more_evidence only when P/QRS review is needed. "
            "Automated P detection in one member or channel does not exclude AF, and absent P alone "
            "does not prove AF. A morphology template's normal RR majority must not override a "
            "sustained AF episode. Keep the temporal core and outside buckets separate. "
            "Use Af for supported AF background, N/S/V/U for independently reviewed exceptions. "
            "S/V are premature, Se/Ve are escape beats. "
            "Assign resolved pending buckets now and leave others pending. The runtime broadcasts labels "
            "to members and finalizes. You may include regional_summary and event_updates "
            "(event_id, kind, start_time, end_time, status, reason, evidence_refs) with the same action. "
            "RR2D intervals begin as candidates; confirm only after corroborating evidence."), state=state)
        action, _ = _normalize_action(raw_action)
        rounds += 1
        entry = {"source": "llm", "round": rounds, "action": action}
        trace.append(entry)
        if not isinstance(action, dict):
            action = {}
        name = action.get("action")
        if name == "budget_stop":
            stop_reason = "token_budget"
            break

        pending = {bid: bucket for bid, bucket in tools.buckets.items() if bid not in proposals}
        targets = _action_targets(action)
        rejected = {}
        messages = []
        if name == "more_evidence" and isinstance(action.get("bucket_ids"), list) and action["bucket_ids"]:
            new_count = 0
            requested = dict.fromkeys(bid for bid in action["bucket_ids"] if isinstance(bid, str))
            for bid in requested:
                if bid not in tools.buckets:
                    messages.append(f"{bid}: unknown bucket")
                elif bid in seen_requests:
                    rejected[bid] = f"{bid}: FeatureDB already measured. Use the existing evidence."
                elif failed_request_counts[bid] >= max_attempts:
                    rejected[bid] = f"{bid}: FeatureDB retries exhausted. Assign U if evidence is insufficient."
                elif measure(bid, "tool"):
                    new_count += 1
                    stagnation_counts.pop(bid, None)
                elif failed_request_counts[bid] < max_attempts:
                    messages.append(f"{bid}: FeatureDB failed. Retry more_evidence.")
                else:
                    messages.append(f"{bid}: FeatureDB retries exhausted. Assign U if evidence is insufficient.")
            if new_count:
                resolution.update(action)
                messages.insert(0, f"Measured {new_count} new buckets. Review evidence and assign.")
            elif not requested:
                messages.append("Request one or more bucket_ids for FeatureDB.")
        elif name == "assign" and isinstance(action.get("assignments"), list) and action["assignments"]:
            accepted, rejected = _validate_assignments(action["assignments"], pending, assignment_error)
            proposals.update({item["bucket_id"]: item for item in accepted})
            entry["accepted"] = accepted
            if accepted and not rejected:
                resolution.update(action)
            if accepted:
                messages.append(f"Accepted {len(accepted)} assignments. {len(tools.buckets)-len(proposals)} remain pending.")
        else:
            reason = "Return assign with a nonempty assignments list or more_evidence with bucket_ids."
            rejected = {bid: f"{bid}: {reason}" for bid in targets if bid in pending}
            if not rejected:
                messages.append(reason)

        for bid, reason in rejected.items():
            messages.append(reason)
            if bid not in pending:
                continue
            count = _record_rejection(stagnation_counts, bid, name, reason)
            if count == 2:
                messages.append(f"Warning: another identical rejection will isolate {bid} as U.")
            elif count == 3:
                proposals[bid] = {"bucket_id": bid, "symbol": "U", "reason": f"Unresolved: {reason}"}
                trace.append({"source": "local_resolution", "phase": "af_classification",
                              "reason": "stalled_bucket", "unresolved_bucket_ids": [bid]})
                messages.append(f"{bid} isolated as U. Continue with the remaining buckets.")
        feedback = " ".join(messages)
        entry["feedback"] = feedback
        save_trace()
        stagnant_rounds = 0 if targets else stagnant_rounds + 1
        if stagnant_rounds >= 3:
            stop_reason = "no_progress"
            break

    unresolved = [bid for bid in tools.buckets if bid not in proposals]
    if unresolved:
        proposals.update({bid: {"bucket_id": bid, "symbol": "U",
            "reason": f"U: AF review stopped at {stop_reason}"} for bid in unresolved})
        trace.append({"source": "local_resolution", "phase": "af_classification",
                      "reason": stop_reason, "unresolved_bucket_ids": unresolved})
    final_assignments = list(proposals.values())
    save_trace()
    assigned = tools.handle("assign_bucket_labels", {"assignments": final_assignments})
    if not assigned.get("ok"):
        raise RuntimeError(f"AF assignment failed: {assigned.get('error')}")
    finalized = tools.handle("finalize_leaf_labels", {})
    if not finalized.get("ok"):
        raise RuntimeError(f"AF finalization failed: {finalized.get('error')}")
    trace.extend([{"source": "local_execution", "tool": "assign_bucket_labels", "result": assigned},
                  {"source": "local_execution", "tool": "finalize_leaf_labels", "result": finalized}])
    save_trace()
    summary = tools.summary_from_outputs()
    event_state = resolution.finalize(summary["outputs"]["leaf_beats_csv"])
    state_artifact = store.write_json("leaf_resolution_state", event_state,
        Path("nodes") / node.node_id / "leaf_resolution" / "resolution_state.json", node_id=node.node_id)
    local_resolutions = [item for item in trace if item.get("source") == "local_resolution"]
    termination = "resolved_with_unresolved_evidence" if local_resolutions and not adaptive else "resolved"
    raw = {"schema": LEAF_SCHEMA, "node_id": node.node_id, "decision": LEAF_DONE,
           "leaf_strategy": "protected RR2D AF core; selected FeatureDB; batched temporal buckets",
           "supporting_evidence": ["local_rr_af_protected_screen", "AF core FeatureDB and Agent review"],
           "unresolved_questions": [str(item.get("reason") or "unresolved")
                                    for item in local_resolutions],
           "confidence": "low" if local_resolutions else "medium",
           "outputs": summary.get("outputs", {})}
    decision = validate_leaf_decision(raw, node, summary)
    raw_artifact = store.write_json("leaf_llm_raw_response", {"final": raw, "trace": trace},
        Path("nodes") / node.node_id / "leaf_resolution" / "local_rr_af_llm_raw_response.json", node_id=node.node_id)
    artifact = store.write_json("leaf_decision", decision,
        Path("nodes") / node.node_id / "leaf_resolution" / "local_rr_af_resolver_decision.json", node_id=node.node_id)
    _apply_leaf_decision(node, decision, raw_artifact["artifact_id"], artifact["artifact_id"])
    node.memory.regional_summary["rhythm_description"] = event_state["regional_summary"]
    node.memory.provenance["leaf_resolution_state"] = state_artifact["path"]
    node.memory.clinical_evidence.setdefault("events", []).extend(
        {**row, "artifact_id": state_artifact["artifact_id"]}
        for row in event_state["event_candidates"] if row["status"] == "confirmed")
    state_path = live_path.with_name("af_state.json")
    state_path.write_text(json.dumps({"schema": "holter_reader_leaf_af_state_v1",
        "node_id": node.node_id, "termination": termination, "actions": trace,
        "outputs": decision["outputs"]}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    usage = list(getattr(provider, "usage_log", []))
    metrics_path = state_path.with_name("af_metrics.json")
    metrics_path.write_text(json.dumps({"llm_rounds": rounds,
        "active_tool_attempts": len(tools.executed_tools),
        "llm_token_totals": {"total_tokens": sum(int(item.get("total_tokens") or 0)
                                               for item in usage)}}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**decision, "state_path": str(state_path), "metrics_path": str(metrics_path),
            "summary": {**decision.get("summary", {}), "termination": termination,
                        "completion": (local_resolutions[-1]["reason"] if local_resolutions
                                       else "all_buckets_resolved")}}
