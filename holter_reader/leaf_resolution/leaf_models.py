from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


LEAF_SCHEMA = "holter_reader_leaf_decision_v1"
LEAF_DONE = "LEAF_DONE"
LEAF_SYMBOLS = ("N", "S", "V", "Af", "Se", "Ve", "U")
LeafSymbol = Literal["N", "S", "V", "Af", "Se", "Ve", "U"]


@dataclass(slots=True)
class LeafBucket:
    bucket_id: str
    candidate_group: str
    beat_orders: list[int]
    symbol: str = "U"
    label_reason: str = ""
    image_path: str = ""
    features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "bucket_id": self.bucket_id,
            "candidate_group": self.candidate_group,
            "beat_orders": self.beat_orders,
            "beat_count": len(self.beat_orders),
            "symbol": self.symbol,
            "label_reason": self.label_reason,
            "image_path": self.image_path,
            "features": self.features,
        }
