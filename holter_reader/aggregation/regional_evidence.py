from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from holter_reader.tools.event_stats import analyze_beats, write_results
from holter_reader.workspace.het import HETNode, format_ts
from holter_reader.workspace.repository import DataRepository


def collect_descendant_leaf_ids(node: HETNode, nodes: dict[str, HETNode]) -> list[str]:
    result: list[str] = []
    stack = list(node.children)
    while stack:
        child_id = stack.pop(0)
        child = nodes[child_id]
        if child.node_type == "leaf" and child.mode == "leaf_resolution":
            result.append(child_id)
        else:
            stack[0:0] = list(child.children)
    return result


class AggregationTools:
    def __init__(
        self,
        node: HETNode,
        nodes: dict[str, HETNode],
        store: DataRepository,
    ) -> None:
        self.node = node
        self.nodes = nodes
        self.store = store
        self.aggregation_dir = store.root / "nodes" / node.node_id / "aggregation"
        self.aggregation_dir.mkdir(parents=True, exist_ok=True)

    def child_summaries(self) -> list[dict]:
        rows: list[dict] = []
        for child_id in self.node.children:
            child = self.nodes[child_id]
            rows.append(
                {
                    "node_id": child.node_id,
                    "start_time": format_ts(child.start_time),
                    "end_time": format_ts(child.end_time),
                    "node_type": child.node_type,
                    "mode": child.mode,
                    "state": child.state,
                    "regional_rhythm_label": child.memory.regional_summary.get("regional_rhythm_label", ""),
                    "rhythm_description": child.memory.regional_summary.get("rhythm_description", ""),
                    "aggregation_rhythm_description": child.memory.regional_summary.get("aggregation_rhythm_description", ""),
                    "leaf_status": child.memory.regional_summary.get("leaf_status", ""),
                    "dominant_leaf_symbol": child.memory.regional_summary.get("dominant_leaf_symbol", ""),
                    "classification_evidence": child.memory.clinical_evidence.get("classifications", []),
                    "reportable_event_evidence": child.memory.clinical_evidence.get("events", []),
                }
            )
        return rows

    def descendant_leaf_beats(self) -> tuple[pd.DataFrame, list[str]]:
        frames: list[pd.DataFrame] = []
        source_paths: list[str] = []
        for leaf_id in collect_descendant_leaf_ids(self.node, self.nodes):
            path = self.store.root / "nodes" / leaf_id / "leaf_resolution" / "leaf_beats.csv"
            if not path.exists():
                continue
            frame = pd.read_csv(path, encoding="utf-8-sig")
            frame.insert(0, "leaf_node_id", leaf_id)
            frames.append(frame)
            source_paths.append(str(path))
        if not frames:
            return pd.DataFrame(), source_paths
        combined = pd.concat(frames, ignore_index=True)
        if "r_timestamp" in combined.columns:
            combined["r_timestamp"] = pd.to_datetime(combined["r_timestamp"], errors="coerce", format="mixed")
            combined = combined[
                (combined["r_timestamp"] >= self.node.start_time)
                & (combined["r_timestamp"] <= self.node.end_time)
            ].copy()
        sort_columns = [column for column in ("r_peak_ms", "beat_order") if column in combined.columns]
        for column in sort_columns:
            combined[column] = pd.to_numeric(combined[column], errors="coerce")
        if sort_columns:
            combined = combined.sort_values(sort_columns, kind="stable")
        return combined.reset_index(drop=True), source_paths

    def write_node_leaf_beats(self, frame: pd.DataFrame) -> dict | None:
        if frame.empty:
            return None
        path = self.aggregation_dir / "aggregation_leaf_beats.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return self.store.register(
            "aggregation_input",
            path,
            node_id=self.node.node_id,
            metadata={"purpose": "aggregation_leaf_beats", "beat_count": int(len(frame))},
        )

    def run_event_stats(self, frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, str], dict | None]:
        if frame.empty:
            return _empty_event_summary(), {}, None
        beats = _normalize_leaf_beats_for_stats(frame)
        if len(beats) < 2:
            return _empty_event_summary(), {}, None
        summary, events = analyze_beats(
            beats,
            source_path=self.store.beats_csv,
            edf_path=self.store.edf_path,
            recording_start=self.node.start_time,
            edf_duration_seconds=(self.node.end_time - self.node.start_time).total_seconds(),
        )
        write_results(summary, events, self.aggregation_dir / "event_stats")
        event_summary_path = self.aggregation_dir / "event_stats" / "summary.json"
        event_paths = {
            name: str(self.aggregation_dir / "event_stats" / "events" / f"{name}.csv")
            for name in events
        }
        artifact = self.store.register(
            "aggregation_event_summary",
            event_summary_path,
            node_id=self.node.node_id,
            metadata={"purpose": "event_stats_summary"},
        )
        for name, path in event_paths.items():
            self.store.register(
                "aggregation_event_table",
                path,
                node_id=self.node.node_id,
                metadata={"event_table": name},
            )
        return summary, event_paths, artifact

    def write_context(self, context: dict) -> dict:
        return self.store.write_json(
            "aggregation_context",
            context,
            Path("nodes") / self.node.node_id / "aggregation" / "aggregation_summary.json",
            node_id=self.node.node_id,
        )


def build_aggregation_context(
    node: HETNode,
    child_summaries: list[dict],
    event_summary: dict,
    event_paths: dict[str, str],
    leaf_beats_artifact: dict | None,
    event_summary_artifact: dict | None,
    leaf_source_paths: list[str],
) -> dict:
    return {
        "schema": "holter_reader_aggregation_context_v1",
        "node_id": node.node_id,
        "review_start": format_ts(node.start_time),
        "review_end": format_ts(node.end_time),
        "direct_children": child_summaries,
        "event_summary": event_summary,
        "event_paths": event_paths,
        "input_artifacts": {
            "leaf_beats_artifact_id": "" if leaf_beats_artifact is None else leaf_beats_artifact["artifact_id"],
            "event_summary_artifact_id": "" if event_summary_artifact is None else event_summary_artifact["artifact_id"],
            "leaf_source_paths": leaf_source_paths,
        },
    }


def _normalize_leaf_beats_for_stats(frame: pd.DataFrame) -> pd.DataFrame:
    timestamp_column = "r_timestamp" if "r_timestamp" in frame.columns else "timestamp"
    if timestamp_column not in frame.columns:
        raise ValueError("leaf beats must contain r_timestamp or timestamp")
    if "final_symbol" not in frame.columns:
        raise ValueError("leaf beats must contain final_symbol")
    beats = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(frame[timestamp_column], errors="coerce", format="mixed"),
            "final_symbol": frame["final_symbol"].astype("string").str.strip(),
        }
    )
    beats = beats.dropna(subset=["timestamp", "final_symbol"]).copy()
    beats = beats.drop_duplicates(subset=["timestamp"], keep="first").sort_values("timestamp").reset_index(drop=True)
    beats["rr_seconds"] = beats["timestamp"].diff().dt.total_seconds()
    return beats


def _empty_event_summary() -> dict:
    return {
        "input": {},
        "recording": {"total_beat_count": 0},
        "heart_rate": {},
        "heart_rate_abnormality": {},
        "af_afl": {"event_count": 0, "total_beat_count": 0, "total_duration_seconds": 0.0, "burden_percent": 0.0},
        "atrial": {"total_beat_count": 0, "single_count": 0, "pair_count": 0, "run_count": 0},
        "ventricular": {"total_beat_count": 0, "single_count": 0, "pair_count": 0, "run_count": 0},
    }


def compact_context_for_prompt(context: dict) -> str:
    return json.dumps(context, ensure_ascii=False, indent=2)
