from __future__ import annotations

from datetime import datetime


from holter_reader.workspace.het import HETNode


def _apply_aggregation_decision(
    node: HETNode,
    decision: dict,
    *,
    context_artifact_id: str,
    raw_artifact_id: str,
    decision_artifact_id: str,
    event_summary_artifact_id: str,
    leaf_beats_artifact_id: str,
    child_ids: list[str],
) -> None:
    node.mode = "aggregation"
    node.state = "verified"
    node.memory.regional_summary["aggregation_status"] = "done"
    node.memory.regional_summary["aggregation_rhythm_description"] = decision.get("rhythm_description", "")
    node.memory.regional_summary["aggregation_confidence"] = decision.get("confidence", "")
    node.memory.observations.append(
        {
            "type": "aggregation_summary",
            "artifact_ids": [item for item in (context_artifact_id, event_summary_artifact_id, decision_artifact_id) if item],
            "child_ids": child_ids,
        }
    )
    node.memory.supporting_evidence.extend(decision.get("supporting_evidence") or [])
    for proposal in decision.get("boundary_revision_proposals") or []:
        node.memory.unresolved_questions.append({"type": "boundary_revision_proposal", "proposal": proposal})
    node.memory.unresolved_questions.extend(decision.get("unresolved_questions") or [])
    node.memory.artifact_refs.append(
        {
            "tool_name": "aggregation_node",
            "mode": "aggregation",
            "parameters": {"child_ids": child_ids},
            "output_id": decision_artifact_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
    )
    node.memory.provenance["version"] = int(node.memory.provenance.get("version", 0)) + 1
    node.memory.provenance["last_updated_by"] = "aggregation"
    node.memory.provenance["dirty"] = False
    node.memory.provenance["aggregation_depends_on_children"] = child_ids
    node.memory.provenance["aggregation_artifact_ids"] = [
        item
        for item in (
            context_artifact_id,
            raw_artifact_id,
            decision_artifact_id,
            event_summary_artifact_id,
            leaf_beats_artifact_id,
        )
        if item
    ]
    node.memory.clinical_evidence.setdefault("events", []).append(
        {
            "type": "aggregation_reportable_events",
            "source": "aggregation_agent",
            "reportable_events_summary": decision.get("reportable_events_summary") or [],
            "artifact_ids": [item for item in (decision_artifact_id, event_summary_artifact_id) if item],
        }
    )
