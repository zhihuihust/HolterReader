"""Build node event evidence from finalized beats and link it across the tree."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from holter_reader.aggregation.regional_evidence import AggregationTools, _empty_event_summary
from holter_reader.preprocessing.beat_stats import (
    analyze_beats, read_edf_duration_seconds, read_edf_ecg_channel_count,
    read_edf_start_time, write_results,
)


class EvidenceTools(AggregationTools):
    def __init__(self, node, nodes, store, evidence: dict, combined_path: Path):
        super().__init__(node, nodes, store)
        self.evidence = evidence
        self.combined_path = combined_path

    def child_summaries(self) -> list[dict]:
        rows = super().child_summaries()
        for row in rows:
            child = self.evidence[row["node_id"]]
            row["event_evidence"] = {
                "status": child["status"], "summary_json": child.get("summary_json"),
                "event_counts": child.get("event_counts", {}),
                "limitations": child.get("limitations", []),
            }
        return rows

    def run_event_stats(self, frame: pd.DataFrame, *, boundary_reviews: list[dict] | None = None) -> tuple[dict, dict, dict | None]:
        node = self.node
        is_root = node.parent_id is None
        leaf_ids = [node.node_id] if not node.children else [
            leaf for child_id in node.children for leaf in self.evidence[child_id]["leaf_ids"]
        ]
        entry = {"status": "insufficient_beats", "leaf_ids": leaf_ids,
                 "beat_count": len(frame),
                 "limitations": [item for child_id in node.children
                                 for item in self.evidence[child_id].get("limitations", [])]}
        self.evidence[node.node_id] = entry
        if frame.empty or frame["final_symbol"].ne("X").sum() < 2:
            if is_root:
                raise ValueError("Root statistics require at least two usable beats")
            return _empty_event_summary(), {}, None
        timestamp = "timestamp" if "timestamp" in frame else "r_timestamp"
        beats = frame[[timestamp, "final_symbol"]].rename(columns={timestamp: "timestamp"}).copy()
        beats["timestamp"] = pd.to_datetime(beats["timestamp"], errors="raise", format="mixed")
        beats = beats.sort_values("timestamp").reset_index(drop=True)
        beats["final_symbol"] = beats["final_symbol"].astype("string").str.strip()
        beats["rr_seconds"] = beats["timestamp"].diff().dt.total_seconds()
        edf = self.store.edf_path
        if is_root and edf is not None:
            recording = {"recording_start": read_edf_start_time(edf),
                         "edf_duration_seconds": read_edf_duration_seconds(edf),
                         "ecg_channel_count": read_edf_ecg_channel_count(edf)}
        else:
            recording = {"recording_start": node.start_time,
                         "edf_duration_seconds": (node.end_time - node.start_time).total_seconds()}
        gaps = [(pd.Timestamp(item["start_time"]), pd.Timestamp(item["end_time"]))
                for item in entry["limitations"]]
        summary, events = analyze_beats(beats, source_path=self.combined_path, edf_path=edf,
                                        quality_gaps=gaps, **recording)
        directory = self.aggregation_dir / "event_stats"
        write_results(summary, events, directory)
        summary_path = directory / "summary.json"
        event_paths = {kind: str(directory / "events" / f"{kind}.csv") for kind in events}
        artifact = self.store.register("aggregation_event_summary", summary_path, node_id=node.node_id)
        for kind, path in event_paths.items():
            self.store.register("aggregation_event_table", path, node_id=node.node_id,
                                metadata={"event_table": kind})
        sources = self._event_sources(events, frame, timestamp)
        for review in boundary_reviews or []:
            refs = {(row["node_id"], row["event_id"])
                    for row in review.get("child_event_refs", [])}
            if not refs:
                continue
            matched = next((row for row in sources
                if row["kind"] == review.get("kind") and refs <= {
                    (item["node_id"], item["event_id"]) for item in row["child_events"]}), None)
            review["parent_event_id"] = matched["event_id"] if matched else None
            review["applied_to_parent_evidence"] = matched is not None
            if matched is not None:
                matched.setdefault("controller_reconciliation", []).append({
                    "operation": review["operation"], "candidate_id": review["candidate_id"],
                    "status": review["status"]})
        for source in sources:
            source["confirmed_leaf_candidates"] = [
                {"node_id": leaf_id, "event_id": candidate["event_id"]}
                for leaf_id in source["source_leaf_ids"]
                for candidate in self.nodes[leaf_id].memory.clinical_evidence.get("events", [])
                if candidate.get("status") == "confirmed" and candidate.get("kind") == source["kind"]
                and pd.Timestamp(candidate["start_time"]) <= pd.Timestamp(source["end_time"])
                and pd.Timestamp(candidate["end_time"]) >= pd.Timestamp(source["start_time"])]
        source_artifact = self.store.write_json(
            "aggregation_event_sources", {"node_id": node.node_id, "events": sources},
            self.aggregation_dir.relative_to(self.store.root) / "event_sources.json",
            node_id=node.node_id,
        )
        entry.update(status="complete", summary_json=str(summary_path), tables=event_paths,
                     event_counts={kind: len(table) for kind, table in events.items()},
                     sources_json=source_artifact["path"], summary_artifact_id=artifact["artifact_id"])
        return summary, event_paths, artifact

    def _event_sources(self, events: dict, frame: pd.DataFrame, timestamp: str) -> list[dict]:
        node = self.node
        labels = "leaf_node_id" if "leaf_node_id" in frame.columns else "node_id"
        leaf_times = {}
        if labels in frame:
            for leaf_id, group in frame.groupby(labels, sort=False):
                leaf_times[str(leaf_id)] = pd.DatetimeIndex(
                    pd.to_datetime(group[timestamp], format="mixed")).sort_values()
        else:
            leaf_times[node.node_id] = pd.DatetimeIndex(
                pd.to_datetime(frame[timestamp], format="mixed")).sort_values()
        child_events = {}
        child_by_leaf = {}
        for child_id in node.children:
            child_by_leaf.update((leaf_id, child_id) for leaf_id in self.evidence[child_id]["leaf_ids"])
            path = self.evidence[child_id].get("sources_json")
            if path:
                for row in json.loads(Path(path).read_text(encoding="utf-8"))["events"]:
                    child_events.setdefault(row["kind"], []).append((child_id, row))
        result = []
        for kind, table in events.items():
            by_child = {}
            for child_id, row in child_events.get(kind, []):
                by_child.setdefault(child_id, []).append(row)
            child_windows = {}
            for child_id, rows in by_child.items():
                rows.sort(key=lambda row: row["start_time"])
                child_windows[child_id] = (
                    pd.DatetimeIndex([row["start_time"] for row in rows]), rows)
            for event in table.itertuples(index=False):
                start, end = pd.Timestamp(event.start_time), pd.Timestamp(event.end_time)
                contributing = []
                for leaf_id, times in leaf_times.items():
                    if times.searchsorted(start) < times.searchsorted(end, side="right"):
                        contributing.append(leaf_id)
                references = [
                    {"node_id": child_id, "event_id": row["event_id"]}
                    for child_id, (starts, rows) in child_windows.items()
                    if self.nodes[child_id].start_time <= end and self.nodes[child_id].end_time >= start
                    for row in rows[:starts.searchsorted(end, side="right")]
                    if pd.Timestamp(row["end_time"]) >= start
                ]
                result.append({"kind": kind, "event_id": int(event.event_id),
                               "start_time": start.isoformat(), "end_time": end.isoformat(),
                               "source_leaf_ids": contributing, "child_events": references,
                               "crosses_leaf_boundary": len(contributing) > 1,
                               "crosses_child_boundary": len({
                                   child_by_leaf[leaf] for leaf in contributing if leaf in child_by_leaf
                               }) > 1})
        return result
