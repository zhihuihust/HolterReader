"""Persistent per-bucket evidence-review state."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class Investigation:
    bucket_id: str
    risk: dict
    status: str = "unreviewed"
    hypotheses: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    missing_evidence: list[str] = field(default_factory=list)
    question: str = ""
    expected_information: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    reviews: list[dict] = field(default_factory=list)
    tool_calls: int = 0
    tool_history: list[dict] = field(default_factory=list)
    reassessments: list[dict] = field(default_factory=list)
    final_symbol: str = ""
    final_reason: str = ""
    exported_symbol: str = ""
    postprocess_override: bool = False

    def view(self) -> dict:
        return asdict(self)
