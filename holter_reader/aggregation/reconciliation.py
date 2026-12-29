from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from holter_reader.rhythm import normalize_het_fields
from holter_reader.workspace.het import HETNode
from holter_reader.workspace.repository import DataRepository
from holter_reader.aggregation.aggregation_llm import AggregationLLMProvider, build_aggregation_prompt, validate_aggregation_decision
from holter_reader.aggregation.models import aggregation_error_decision
from holter_reader.aggregation.regional_evidence import build_aggregation_context
from holter_reader.aggregation.apply_decision import _apply_aggregation_decision
from holter_reader.aggregation.evidence_tools import EvidenceTools


def run_aggregation_node(
    node: HETNode,
    nodes: dict[str, HETNode],
    store: DataRepository,
    provider: AggregationLLMProvider,
    tools: EvidenceTools,
) -> dict:
    try:
        _ensure_children_ready(node, nodes)
        child_summaries = normalize_het_fields(tools.child_summaries())
        leaf_beats, leaf_source_paths = tools.descendant_leaf_beats()
        leaf_beats_artifact = tools.write_node_leaf_beats(leaf_beats)
        review_candidates = _child_boundary_candidates(node, tools.evidence)
        review_results = []
        if review_candidates:
            review_prompt = json.dumps({
                "task": "Select child evidence needing cross-region reconciliation before parent statistics are constructed.",
                "node_id": node.node_id, "direct_children": child_summaries,
                "boundary_candidates": review_candidates[:24],
                "actions": [{"action": "review_event", "operation": "merge|deduplicate|inspect_boundary",
                             "candidate_id": "listed candidate id"},
                            {"action": "reconcile_done"}],
                "rule": "Inspect uncertain boundaries. A review is a proposal; final counts come from the validated event tool."},
                ensure_ascii=False, default=str)
            for _ in range(3):
                action = provider.run_aggregation_node(prompt=review_prompt + "\nReviews completed:\n"
                    + json.dumps(review_results, ensure_ascii=False, default=str))
                if action.get("action") != "review_event":
                    break
                result = _review_child_boundary(action, review_candidates, leaf_beats)
                review_results.append(result)
                if result.get("status") == "invalid_request":
                    break
        event_summary, event_paths, event_summary_artifact = tools.run_event_stats(
            leaf_beats, boundary_reviews=review_results)
        context = build_aggregation_context(
            node,
            child_summaries,
            event_summary,
            event_paths,
            leaf_beats_artifact,
            event_summary_artifact,
            leaf_source_paths,
        )
        context["event_sources_json"] = tools.evidence[node.node_id].get("sources_json")
        context_artifact = tools.write_context(context)
        context["context_artifact_id"] = context_artifact["artifact_id"]
        context["context_artifact_path"] = context_artifact["path"]
        if event_summary_artifact is not None:
            context.setdefault("event_paths", {})["summary"] = event_summary_artifact["path"]

        prompt = build_aggregation_prompt(node, context)
        if review_results:
            prompt += "\n\nPrevious child boundary reviews and tool results:\n" + json.dumps(
                review_results, ensure_ascii=False, default=str)
        prompt_path = store.node_path(node.node_id, "aggregation/aggregation_prompt.md")
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(prompt, encoding="utf-8")
        store.register("prompt", prompt_path, node_id=node.node_id, metadata={"mode": "aggregation"})

        raw_response = provider.run_aggregation_node(prompt=prompt)
        decision = validate_aggregation_decision(raw_response, node, context)
        if review_results:
            review = store.write_json("aggregation_boundary_review", {"reviews": review_results},
                Path("nodes") / node.node_id / "aggregation" / "boundary_review.json", node_id=node.node_id)
            decision["outputs"]["boundary_review_json"] = review["path"]
        raw_artifact = store.write_json(
            "aggregation_llm_raw_response",
            raw_response,
            Path("nodes") / node.node_id / "aggregation" / "llm_raw_response.json",
            node_id=node.node_id,
        )
        if isinstance(raw_response, dict) and raw_response.get("_llm_execution_trace"):
            store.write_json(
                "aggregation_llm_trace",
                raw_response["_llm_execution_trace"],
                Path("nodes") / node.node_id / "aggregation" / "llm_trace.json",
                node_id=node.node_id,
            )
        decision_artifact = store.write_json(
            "aggregation_decision",
            decision,
            Path("nodes") / node.node_id / "aggregation" / "aggregation_decision.json",
            node_id=node.node_id,
        )
        _apply_aggregation_decision(
            node,
            decision,
            context_artifact_id=context_artifact["artifact_id"],
            raw_artifact_id=raw_artifact["artifact_id"],
            decision_artifact_id=decision_artifact["artifact_id"],
            event_summary_artifact_id="" if event_summary_artifact is None else event_summary_artifact["artifact_id"],
            leaf_beats_artifact_id="" if leaf_beats_artifact is None else leaf_beats_artifact["artifact_id"],
            child_ids=[child.node_id for child in (nodes[child_id] for child_id in node.children)],
        )
        error_path = store.node_path(node.node_id, "aggregation/node_error.json")
        if error_path.exists():
            error_path.unlink()
        return decision
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        error_payload = {
            "node_id": node.node_id,
            "mode": "aggregation",
            "error": error,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        store.write_json(
            "aggregation_error",
            error_payload,
            Path("nodes") / node.node_id / "aggregation" / "node_error.json",
            node_id=node.node_id,
        )
        node.memory.regional_summary["aggregation_status"] = "error"
        node.memory.unresolved_questions.append({"type": "aggregation_error", "description": error})
        node.memory.provenance["last_updated_by"] = "aggregation"
        node.memory.provenance["dirty"] = True
        return aggregation_error_decision(node.node_id, error)


def _ensure_children_ready(node: HETNode, nodes: dict[str, HETNode]) -> None:
    not_ready: list[str] = []
    for child_id in node.children:
        child = nodes[child_id]
        if child.mode in {"quality_limited", "budget_limited"}:
            continue
        if child.node_type == "leaf":
            if child.memory.regional_summary.get("leaf_status") != "done":
                not_ready.append(child_id)
        elif child.memory.regional_summary.get("aggregation_status") != "done":
            not_ready.append(child_id)
    if not_ready:
        raise ValueError(f"children are not ready for aggregation: {', '.join(not_ready)}")


def _child_boundary_candidates(node: HETNode, evidence: dict) -> list[dict]:
    """Use finalized child events, before any parent event table exists."""
    result = []
    for left_id, right_id in zip(node.children, node.children[1:]):
        left_path = evidence.get(left_id, {}).get("sources_json")
        right_path = evidence.get(right_id, {}).get("sources_json")
        if not left_path or not right_path:
            continue
        left = json.loads(Path(left_path).read_text(encoding="utf-8"))["events"]
        right = json.loads(Path(right_path).read_text(encoding="utf-8"))["events"]
        for kind in sorted({row["kind"] for row in left} & {row["kind"] for row in right}):
            a = max((row for row in left if row["kind"] == kind),
                    key=lambda row: row["end_time"])
            b = min((row for row in right if row["kind"] == kind),
                    key=lambda row: row["start_time"])
            gap = pd.Timestamp(b["start_time"]) - pd.Timestamp(a["end_time"])
            if gap < pd.Timedelta(0) or gap > pd.Timedelta(minutes=5):
                continue
            result.append({"candidate_id": f"{left_id}:{kind}:{a['event_id']}|{right_id}:{kind}:{b['event_id']}",
                           "kind": kind, "left_child": left_id, "right_child": right_id,
                           "left_event": a, "right_event": b,
                           "gap_seconds": gap.total_seconds()})
    return result


def _review_child_boundary(action: dict, candidates: list[dict], beats: pd.DataFrame) -> dict:
    candidate = next((row for row in candidates
                      if row["candidate_id"] == action.get("candidate_id")), None)
    operation = action.get("operation")
    if candidate is None or operation not in {"merge", "deduplicate", "inspect_boundary"}:
        return {"status": "invalid_request", "action": action}
    result = {"candidate_id": candidate["candidate_id"], "kind": candidate["kind"],
              "operation": operation, "status": "reviewed",
              "child_event_refs": [{"node_id": candidate["left_child"],
                                    "event_id": candidate["left_event"]["event_id"]},
                                   {"node_id": candidate["right_child"],
                                    "event_id": candidate["right_event"]["event_id"]}]}
    time = "r_timestamp" if "r_timestamp" in beats else "timestamp"
    if time not in beats or "final_symbol" not in beats:
        return {**result, "status": "insufficient_beat_evidence"}
    frame = beats[[time, "final_symbol"]].copy()
    frame[time] = pd.to_datetime(frame[time], format="mixed")
    a = pd.Timestamp(candidate["left_event"]["end_time"])
    b = pd.Timestamp(candidate["right_event"]["start_time"])
    nearby = frame[frame[time].between(a - pd.Timedelta(seconds=10),
                                        b + pd.Timedelta(seconds=10))]
    if operation == "inspect_boundary":
        result["boundary_beats"] = [{"timestamp": row[time].isoformat(),
                                      "final_symbol": row["final_symbol"]}
                                     for _, row in nearby.head(30).iterrows()]
        return result
    labels = {"af_afl": {"Af", "AFL"}, "atrial_runs": {"S", "Se"},
              "ventricular_runs": {"V", "Ve"}}
    between = frame[frame[time].between(a, b)]
    allowed = labels.get(candidate["kind"])
    if allowed is not None and between["final_symbol"].isin(allowed).all():
        result["status"] = "validated_for_parent_reconstruction"
    else:
        result["status"] = "needs_parent_event_tool_verification"
    return result


