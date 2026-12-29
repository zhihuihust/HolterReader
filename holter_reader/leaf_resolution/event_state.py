"""Persist the regional summary and tentative local events during Leaf review."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from holter_reader.leaf_resolution.recording_time import recording_timestamp


LABELS = {"af_afl": {"Af", "AFL"}, "atrial": {"S", "Se"},
          "ventricular": {"V", "Ve"}}


class LeafResolutionState:
    def __init__(self, node, *, candidates=()):
        self.node = node
        self.regional_summary = str(node.memory.regional_summary.get("rhythm_description") or "")
        self.candidates: dict[str, dict] = {}
        self.observations: list[dict] = []
        for index, row in enumerate(candidates, 1):
            start = row.get("start_time") or row.get("start")
            end = row.get("end_time") or row.get("end")
            if start and end:
                self.update({"event_updates": [{"event_id": f"screen_{index}",
                    "kind": "af_afl", "start_time": start, "end_time": end,
                    "status": "candidate", "reason": "RR2D screening candidate"}]})

    def observe(self, tool: str, artifact_id: str | None, *, ok: bool = True) -> None:
        self.observations.append({"tool": tool, "artifact_id": artifact_id, "ok": ok})

    def update(self, action: dict) -> None:
        summary = action.get("regional_summary")
        if isinstance(summary, str) and summary.strip():
            self.regional_summary = summary.strip()
        updates = action.get("event_updates")
        if not isinstance(updates, list):
            return
        for row in updates:
            if not isinstance(row, dict):
                continue
            event_id = str(row.get("event_id") or "").strip()
            previous = self.candidates.get(event_id, {})
            kind = str(row.get("kind") or previous.get("kind") or "")
            status = str(row.get("status") or previous.get("status") or "candidate")
            if not event_id or kind not in LABELS or status not in {"candidate", "confirmed", "rejected"}:
                continue
            try:
                start = recording_timestamp(row.get("start_time") or previous.get("start_time"),
                                            self.node.start_time)
                end = recording_timestamp(row.get("end_time") or previous.get("end_time"),
                                          self.node.start_time)
                if not self.node.start_time <= start <= end <= self.node.end_time:
                    continue
            except (ValueError, TypeError, OverflowError):
                continue
            refs = row.get("evidence_refs", previous.get("evidence_refs", []))
            refs = [str(value) for value in refs] if isinstance(refs, list) else []
            self.candidates[event_id] = {"event_id": event_id, "kind": kind,
                "start_time": start.isoformat(), "end_time": end.isoformat(),
                "status": status, "reason": str(row.get("reason") or previous.get("reason") or ""),
                "evidence_refs": refs}

    def context(self) -> dict:
        return {"regional_summary": self.regional_summary,
                "event_candidates": list(self.candidates.values()),
                "recent_observations": self.observations[-8:]}

    def finalize(self, beats_path: str | Path) -> dict:
        beats = pd.read_csv(beats_path, usecols=["timestamp", "final_symbol"])
        beats["timestamp"] = beats["timestamp"].map(
            lambda value: recording_timestamp(value, self.node.start_time))
        known = {row["artifact_id"] for row in self.observations if row.get("ok") and row.get("artifact_id")}
        for event in self.candidates.values():
            if event["status"] != "confirmed":
                continue
            window = beats["timestamp"].between(pd.Timestamp(event["start_time"]),
                                                   pd.Timestamp(event["end_time"]))
            label_support = beats.loc[window, "final_symbol"].isin(LABELS[event["kind"]]).any()
            if not label_support or not set(event["evidence_refs"]) & known:
                event["status"] = "candidate"
                event["reason"] += "; final label or observed artifact did not confirm this event"
        # A successful observation may still contain a speculative interpretation.
        # Publish only facts reproducible from final labels and validated events.
        counts = beats["final_symbol"].value_counts()
        committed = {label: int(counts.get(label, 0))
                     for label in ("N", "S", "V", "Af", "AFL", "Se", "Ve", "U")}
        labels = ", ".join(f"{label}={count}" for label, count in committed.items() if count)
        self.regional_summary = f"Committed beats ({len(beats)}): {labels or 'none'}."
        confirmed = [event["kind"] for event in self.candidates.values() if event["status"] == "confirmed"]
        if confirmed:
            events = ", ".join(f"{kind}={confirmed.count(kind)}" for kind in LABELS if kind in confirmed)
            self.regional_summary += f" Confirmed events: {events}."
        return {**self.context(), "committed_label_counts": committed}
