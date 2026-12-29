from __future__ import annotations

from typing import Protocol

from holter_reader.rhythm import normalize_confidence, normalize_het_fields

from holter_reader.exploration.ate_llm import _json_from_text, _maybe_add_thinking_extra, _message_from_stream, _sanitize, _thinking_extra_body
from holter_reader.workspace.het import HETNode, format_ts
from holter_reader.aggregation.models import AGGREGATION_DONE, AGGREGATION_SCHEMA
from holter_reader.aggregation.regional_evidence import compact_context_for_prompt


class AggregationLLMProvider(Protocol):
    def run_aggregation_node(self, *, prompt: str) -> dict:
        ...


def build_aggregation_prompt(node: HETNode, context: dict) -> str:
    return f"""Perform HolterReader aggregation. All direct children have completed ATE and leaf resolution or lower-level aggregation. Synthesize their evidence into a parent rhythm description and a summary of reportable events.

Constraints:
- Never output SPLIT, CONFIRM_LEAF or beat-level labels.
- Preserve node.start_time, node.end_time and the temporal coverage of all children.
- Record any suspect ATE boundaries only in boundary_revision_proposals. Never edit the tree.
- Ground the rhythm description in direct_children, leaf classification summaries and event_summary.
- Use the rule-based event statistics in event_summary/event_paths without recomputing them.

Current node:
{{
  "schema": "{AGGREGATION_SCHEMA}",
  "node_id": "{node.node_id}",
  "review_start": "{format_ts(node.start_time)}",
  "review_end": "{format_ts(node.end_time)}"
}}

Available evidence:
{compact_context_for_prompt(normalize_het_fields(context))}

Return only this JSON object:
{{
  "schema": "{AGGREGATION_SCHEMA}",
  "node_id": "{node.node_id}",
  "decision": "{AGGREGATION_DONE}",
  "rhythm_description": "",
  "rhythm_composition": [],
  "reportable_events_summary": [],
  "boundary_revision_proposals": [],
  "supporting_evidence": [],
  "unresolved_questions": [],
  "confidence": "high | medium | low"
}}"""


def validate_aggregation_decision(raw_response: dict, node: HETNode, context: dict) -> dict:
    payload = dict(raw_response or {})
    payload.pop("_llm_execution_trace", None)
    if payload.get("schema") != AGGREGATION_SCHEMA:
        raise ValueError(f"aggregation decision schema must be {AGGREGATION_SCHEMA}")
    if str(payload.get("node_id") or "") != node.node_id:
        raise ValueError("node_id does not match current aggregation node")
    if payload.get("decision") != AGGREGATION_DONE:
        raise ValueError(f"decision must be {AGGREGATION_DONE}")
    return {
        "schema": AGGREGATION_SCHEMA,
        "node_id": node.node_id,
        "decision": AGGREGATION_DONE,
        "review_start": format_ts(node.start_time),
        "review_end": format_ts(node.end_time),
        "rhythm_description": str(payload.get("rhythm_description") or ""),
        "rhythm_composition": _list(payload.get("rhythm_composition")),
        "reportable_events_summary": _list(payload.get("reportable_events_summary")),
        "boundary_revision_proposals": _list(payload.get("boundary_revision_proposals")),
        "supporting_evidence": _list(payload.get("supporting_evidence")),
        "unresolved_questions": _list(payload.get("unresolved_questions")),
        "confidence": normalize_confidence(payload.get("confidence")) or "medium",
        "outputs": {
            "aggregation_summary_json": context.get("context_artifact_path", ""),
            "event_summary_json": (context.get("event_paths") or {}).get("summary", ""),
            "event_paths": context.get("event_paths") or {},
        },
    }


class OpenAICompatibleAggregationProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        timeout_seconds: float = 240.0,
        thinking: str = "disabled",
    ) -> None:
        from holter_reader.config import resolve_base_url, resolve_model

        model = resolve_model(model)
        base_url = resolve_base_url(base_url)
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.thinking = thinking

    def run_aggregation_node(self, *, prompt: str) -> dict:
        messages = [
            {
                "role": "system",
                "content": (
                    "Perform HolterReader aggregation in English. "
                    "Only synthesize evidence from children, refine rhythm descriptions and summarize reportable events. Never change tree boundaries."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        trace = [
            {
                "event": "aggregation_initial_request",
                "model": self.model,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": True,
                "extra_body": _thinking_extra_body(self.thinking, self.base_url),
                "user_prompt": prompt,
            }
        ]
        request = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "max_tokens": 8192,
            "stream": True,
        }
        _maybe_add_thinking_extra(request, self.thinking, self.base_url)
        stream = self.client.chat.completions.create(**request)
        message = _message_from_stream(stream)
        dumped = message.model_dump(exclude_none=True)
        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content:
            dumped["reasoning_content"] = reasoning_content
        trace.append({"event": "aggregation_assistant_message", "message": _sanitize(dumped)})
        parsed = _json_from_text(message.content or "{}")
        parsed["_llm_execution_trace"] = trace
        return parsed


def _list(value: object) -> list:
    return list(value) if isinstance(value, list) else []
