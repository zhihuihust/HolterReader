from __future__ import annotations


from holter_reader.rhythm import normalize_confidence
from holter_reader.leaf_resolution.leaf_models import LEAF_DONE, LEAF_SCHEMA
from holter_reader.workspace.het import HETNode


def validate_leaf_decision(raw_response: dict, node: HETNode, finalized_summary: dict) -> dict:
    payload = dict(raw_response or {})
    payload.pop("_llm_execution_trace", None)
    if payload.get("schema") != LEAF_SCHEMA:
        raise ValueError(f"leaf decision schema must be {LEAF_SCHEMA}")
    if str(payload.get("node_id") or "") != node.node_id:
        raise ValueError("leaf node_id does not match current node")
    if str(payload.get("decision") or "") != LEAF_DONE:
        raise ValueError("leaf decision must be LEAF_DONE")
    if not finalized_summary:
        raise ValueError("leaf decision requires finalize_leaf_labels output")
    summary = {
        "beat_count": finalized_summary.get("beat_count", 0),
        "bucket_count": finalized_summary.get("bucket_count", 0),
        "symbol_counts": finalized_summary.get("symbol_counts", {}),
        "dominant_symbol": finalized_summary.get("dominant_symbol", "U"),
    }
    payload["outputs"] = finalized_summary.get("outputs", payload.get("outputs", {}))
    return {
        "schema": LEAF_SCHEMA,
        "node_id": node.node_id,
        "decision": LEAF_DONE,
        "leaf_strategy": str(payload.get("leaf_strategy") or ""),
        "summary": summary,
        "supporting_evidence": payload.get("supporting_evidence") if isinstance(payload.get("supporting_evidence"), list) else [],
        "unresolved_questions": payload.get("unresolved_questions") if isinstance(payload.get("unresolved_questions"), list) else [],
        "confidence": normalize_confidence(payload.get("confidence")),
        "outputs": payload.get("outputs") if isinstance(payload.get("outputs"), dict) else {},
    }
