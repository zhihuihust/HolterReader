from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from holter_reader.rhythm import normalize_confidence, normalize_het_fields


Decision = Literal["SPLIT", "CONFIRM_LEAF", "TERMINATE"]
Mode = Literal["ate", "leaf_resolution", "aggregation", "quality_limited", "budget_limited"]
NodeType = Literal["root", "region", "leaf"]
NodeState = Literal["open", "verified", "uncertain", "archived"]


def format_ts(value: pd.Timestamp) -> str:
    text = pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S.%f")
    return text.rstrip("0").rstrip(".")


def parse_ts(value: object, field: str) -> pd.Timestamp:
    if value is None or str(value).strip() == "":
        raise ValueError(f"{field} is required")
    parsed = pd.Timestamp(value)
    if pd.isna(parsed):
        raise ValueError(f"{field} is not a valid timestamp: {value}")
    return parsed


@dataclass(slots=True)
class NodeMemory:
    interval: dict = field(default_factory=dict)
    observations: list[dict] = field(default_factory=list)
    regional_summary: dict = field(default_factory=dict)
    supporting_evidence: list[dict] = field(default_factory=list)
    artifact_refs: list[dict] = field(default_factory=list)
    unresolved_questions: list[dict] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    context_log: list[dict] = field(default_factory=list)
    clinical_evidence: dict = field(default_factory=lambda: {"classifications": [], "events": []})

    @classmethod
    def empty(cls) -> "NodeMemory":
        return cls(
            regional_summary={
                "dominant_rhythm": None,
                "candidate_findings": [],
                "primary_hypothesis": "",
                "hypothesis_confidence": None,
                "rhythm_description": "",
                "hypothesis_version": 0,
            },
            provenance={
                "version": 0,
                "created_by": "ate",
                "last_updated_by": "ate",
                "dirty": False,
                "depends_on": [],
                "revision_history": [],
            },
            clinical_evidence={"classifications": [], "events": []},
        )

    def to_dict(self) -> dict:
        return {
            "interval": self.interval,
            "observations": self.observations,
            "regional_summary": self.regional_summary,
            "supporting_evidence": self.supporting_evidence,
            "artifact_refs": self.artifact_refs,
            "unresolved_questions": self.unresolved_questions,
            "provenance": self.provenance,
            "context_log": self.context_log,
            "clinical_evidence": self.clinical_evidence,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "NodeMemory":
        aliases = {"I_v": "interval", "O_v": "observations", "B_v": "regional_summary",
                   "E_v": "supporting_evidence", "A_v": "artifact_refs", "P_v": "provenance",
                   "Q_v": "unresolved_questions", "L_v": "context_log",
                   "micro_evidence": "clinical_evidence"}
        memory = cls(**{name: raw.get(name, raw.get(old))
                        for old, name in aliases.items() if name in raw or old in raw})
        for entry, mapping in (
            (memory.regional_summary, {"macro_rhythm_label": "regional_rhythm_label",
                                       "micro_status": "leaf_status"}),
            (memory.clinical_evidence, {"C_v": "classifications", "R_v": "events"}),
        ):
            converted = dict(entry)
            for old, name in mapping.items():
                if old in converted:
                    converted.setdefault(name, converted.pop(old))
            if entry is memory.regional_summary:
                memory.regional_summary = normalize_het_fields(converted)
            else:
                memory.clinical_evidence = converted
        memory.context_log = normalize_het_fields(memory.context_log)
        memory.observations = normalize_het_fields(memory.observations)
        memory.supporting_evidence = normalize_het_fields(memory.supporting_evidence)
        return memory


@dataclass(slots=True)
class HETNode:
    node_id: str
    parent_id: str | None
    children: list[str]
    depth: int
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    start_ms: int
    end_ms: int
    mode: Mode
    node_type: NodeType
    state: NodeState
    memory: NodeMemory
    revision_history: list[dict] = field(default_factory=list)
    decision: Decision | None = None
    confidence: str | float | None = None
    decision_reason: str = ""
    node_dir: Path | None = None
    prev_sibling_id: str | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "HETNode":
        mode = raw.get("mode", "ate")
        status = raw.get("state", "open")
        memory = raw.get("memory") or (status if isinstance(status, dict) else {})
        return cls(
            node_id=str(raw["node_id"]), parent_id=raw.get("parent_id"),
            children=list(raw.get("children") or []), depth=int(raw.get("depth", 0)),
            start_time=parse_ts(raw["start_time"], "start_time"),
            end_time=parse_ts(raw["end_time"], "end_time"),
            start_ms=int(raw["start_ms"]), end_ms=int(raw["end_ms"]),
            mode={"macro": "ate", "micro": "leaf_resolution", "synthesis": "aggregation"}.get(mode, mode),
            node_type=raw["node_type"], state=status if isinstance(status, str) else "open",
            memory=NodeMemory.from_dict(memory), prev_sibling_id=raw.get("prev_sibling_id"),
            revision_history=list(raw.get("revision_history") or []),
            decision="CONFIRM_LEAF" if raw.get("decision") == "TO_MICRO" else raw.get("decision"),
            confidence=normalize_confidence(raw.get("confidence")), decision_reason=str(raw.get("decision_reason") or ""),
        )

    def refresh_interval_memory(self) -> None:
        self.memory.interval = {
            "start_time": format_ts(self.start_time),
            "end_time": format_ts(self.end_time),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.end_ms - self.start_ms,
            "depth": self.depth,
        }

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "prev_sibling_id": self.prev_sibling_id,
            "children": self.children,
            "depth": self.depth,
            "start_time": format_ts(self.start_time),
            "end_time": format_ts(self.end_time),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "mode": self.mode,
            "node_type": self.node_type,
            "state": self.state,
            "decision": self.decision,
            "confidence": self.confidence,
            "decision_reason": self.decision_reason,
            "memory": self.memory.to_dict(),
            "revision_history": self.revision_history,
        }


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    row_count: int
    valid_rr_count: int
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    duration_minutes: float
    rr_min_ms: float | None
    rr_max_ms: float | None
    rr_mean_ms: float | None

    def to_dict(self) -> dict:
        return {
            "row_count": self.row_count,
            "valid_rr_count": self.valid_rr_count,
            "start_time": format_ts(self.start_time),
            "end_time": format_ts(self.end_time),
            "duration_minutes": round(self.duration_minutes, 2),
            "rr_min_ms": round(self.rr_min_ms, 2) if self.rr_min_ms is not None else None,
            "rr_max_ms": round(self.rr_max_ms, 2) if self.rr_max_ms is not None else None,
            "rr_mean_ms": round(self.rr_mean_ms, 2) if self.rr_mean_ms is not None else None,
        }
