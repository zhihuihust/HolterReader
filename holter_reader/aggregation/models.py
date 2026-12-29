from __future__ import annotations


AGGREGATION_SCHEMA = "holter_reader_aggregation_node_decision_v1"
AGGREGATION_DONE = "AGGREGATION_DONE"


def aggregation_error_decision(node_id: str, error: str) -> dict:
    return {
        "schema": AGGREGATION_SCHEMA,
        "node_id": node_id,
        "decision": "AGGREGATION_ERROR",
        "error": error,
    }
