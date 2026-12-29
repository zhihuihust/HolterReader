from __future__ import annotations

from holter_reader.workspace.het import HETNode


def _apply_leaf_decision(node: HETNode, decision: dict, raw_artifact_id: str, decision_artifact_id: str) -> None:
    summary = decision.get("summary") or {}
    outputs = decision.get("outputs") or {}
    symbol_counts = summary.get("symbol_counts") or {}
    node.state = "verified"
    node.memory.regional_summary["leaf_status"] = "done"
    node.memory.regional_summary["dominant_leaf_symbol"] = summary.get("dominant_symbol", "")
    node.memory.regional_summary["leaf_strategy"] = decision.get("leaf_strategy", "")
    node.memory.supporting_evidence.extend(decision.get("supporting_evidence") or [])
    node.memory.unresolved_questions.extend(decision.get("unresolved_questions") or [])
    node.memory.clinical_evidence.setdefault("classifications", []).append(
        {
            "type": "classification_summary",
            "source": "leaf_agent",
            "beat_count": summary.get("beat_count", 0),
            "bucket_count": summary.get("bucket_count", 0),
            "symbol_counts": symbol_counts,
            "dominant_symbol": summary.get("dominant_symbol", ""),
            "artifact_ids": [decision_artifact_id],
        }
    )
    node.memory.clinical_evidence.setdefault("events", []).append(
        {
            "type": "reportable_event_count",
            "source": "leaf_agent",
            "af_count": int(symbol_counts.get("Af", 0) or 0),
            "ve_count": int(symbol_counts.get("V", 0) or 0) + int(symbol_counts.get("Ve", 0) or 0),
            "sve_count": int(symbol_counts.get("S", 0) or 0) + int(symbol_counts.get("Se", 0) or 0),
            "unknown_count": int(symbol_counts.get("U", 0) or 0),
            "artifact_ids": [decision_artifact_id],
        }
    )
    node.memory.provenance["version"] = int(node.memory.provenance.get("version", 0)) + 1
    node.memory.provenance["last_updated_by"] = "leaf_resolution"
    node.memory.provenance["dirty"] = False
    node.memory.provenance["leaf_outputs"] = outputs
    node.memory.provenance["depends_on"] = list(dict.fromkeys([*(node.memory.provenance.get("depends_on") or []), raw_artifact_id, decision_artifact_id]))
