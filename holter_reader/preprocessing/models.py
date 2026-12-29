from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class RPeak:
    time_ms: float
    sample_index: int


@dataclass(slots=True)
class BeatSegment:
    beat_order: int
    r_ms: float
    r_sample_index: int
    timestamp: str
    rr_prev_ms: int
    rr_next_ms: int
    centers_ms: dict[str, float]
    center_samples: dict[str, int]
    valid: bool
    note: str = ""


@dataclass(slots=True)
class PreprocessResult:
    beats_csv: Path
    summary_json: Path
    beat_count: int
    valid_beat_count: int
