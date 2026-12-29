from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from holter_reader.workspace.data import slice_by_time
from holter_reader.tools.evidence import (
    compute_event_density,
    compute_sqi_summary,
    compute_hr_summary,
    compute_rr_summary,
)
from holter_reader.workspace.het import HETNode, format_ts, parse_ts
from holter_reader.exploration.plots import plot_lorenz, plot_rr_trend
from holter_reader.workspace.repository import DataRepository


def _interval_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "start_time": {"type": "string", "description": "Interval start timestamp."},
            "end_time": {"type": "string", "description": "Interval end timestamp."},
            "reason": {"type": "string", "description": "Why this tool is needed."},
        },
        "required": ["start_time", "end_time"],
    }


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_signal_quality",
        "description": "Count valid and invalid beats and usable RR intervals in the requested interval.",
        "parameters": _interval_schema(),
    }},
    {
        "type": "function",
        "function": {
            "name": "get_rr_trend",
            "description": "Generate and return an RR trend figure for a time interval.",
            "parameters": _interval_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lorenz_plot",
            "description": "Generate and return a Lorenz RRn/RRn+1 figure for a time interval.",
            "parameters": _interval_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_rr_summary",
            "description": "Return RR distribution summary for a time interval.",
            "parameters": _interval_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hr_summary",
            "description": "Return HR trend summary derived from RR intervals for a time interval.",
            "parameters": _interval_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_event_density",
            "description": "Return short/long RR and abrupt RR change density for a time interval.",
            "parameters": _interval_schema(),
        },
    },
]


ToolHandler = Callable[[str, dict], dict]


class RegionalTools:
    TOOL_SCHEMAS = TOOL_SCHEMAS

    def __init__(self, df: pd.DataFrame, store: DataRepository, node: HETNode):
        self.df = df
        self.store = store
        self.node = node

    def handle(self, tool_name: str, args: dict) -> dict:
        try:
            start, end = self._interval(args)
            if tool_name == "get_signal_quality":
                return self._json_tool(tool_name, start, end, compute_sqi_summary(slice_by_time(self.df, start, end)))
            if tool_name == "get_rr_trend":
                return self._figure_tool(tool_name, start, end, "rr_trend.png", plot_rr_trend)
            if tool_name == "get_lorenz_plot":
                return self._figure_tool(tool_name, start, end, "lorenz.png", plot_lorenz)
            if tool_name == "get_rr_summary":
                return self._json_tool(tool_name, start, end, compute_rr_summary(self.df, start, end))
            if tool_name == "get_hr_summary":
                return self._json_tool(tool_name, start, end, compute_hr_summary(self.df, start, end))
            if tool_name == "get_event_density":
                return self._json_tool(tool_name, start, end, compute_event_density(self.df, start, end))
            return {"ok": False, "error": f"unknown tool: {tool_name}"}
        except Exception as exc:
            return {"ok": False, "tool": tool_name, "error": f"{type(exc).__name__}: {exc}"}

    def _figure_tool(self, tool_name: str, start: pd.Timestamp, end: pd.Timestamp, suffix: str, plotter: Callable) -> dict:
        path = self.store.figure_path(
            self.node.node_id,
            f"{tool_name}_{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}_{suffix}",
        )
        if tool_name == "get_rr_trend":
            figure_path = plotter(self.df, start, end, path, title=f"{self.node.node_id} RR trend")
        else:
            figure_path = plotter(self.df, start, end, path)
        artifact = self.store.register("figure", figure_path, node_id=self.node.node_id, metadata={"tool": tool_name, "start": format_ts(start), "end": format_ts(end)})
        result = {
            "ok": True,
            "tool": tool_name,
            "start": format_ts(start),
            "end": format_ts(end),
            "artifact_id": artifact["artifact_id"],
            "figure": str(figure_path),
            "image_path": str(figure_path),
            "rr_count": int(len(slice_by_time(self.df, start, end))),
        }
        self.node.memory.observations.append(result)
        self._record_action(tool_name, start, end, {}, artifact["artifact_id"], "LLM requested interval figure")
        return result

    def _json_tool(self, tool_name: str, start: pd.Timestamp, end: pd.Timestamp, payload: dict) -> dict:
        artifact = self.store.write_json(
            "tool_output",
            payload,
            Path("nodes") / self.node.node_id / "tools" / f"{tool_name}_{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}.json",
            node_id=self.node.node_id,
        )
        result = {
            "ok": True,
            "tool": tool_name,
            "start": format_ts(start),
            "end": format_ts(end),
            "artifact_id": artifact["artifact_id"],
            "output": payload,
        }
        self.node.memory.observations.append(result)
        self._record_action(tool_name, start, end, {}, artifact["artifact_id"], "LLM requested interval summary")
        return result

    def _record_action(self, tool_name: str, start: pd.Timestamp, end: pd.Timestamp, parameters: dict, output_id: str, reason: str) -> None:
        self.node.memory.artifact_refs.append(
            {
                "tool_name": tool_name,
                "input_interval": [format_ts(start), format_ts(end)],
                "parameters": parameters,
                "output_id": output_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "reason_for_call": reason,
            }
        )

    def _interval(self, args: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = self._tool_timestamp(args.get("start_time") or args.get("start") or self.node.start_time, "start_time")
        end = self._tool_timestamp(args.get("end_time") or args.get("end") or self.node.end_time, "end_time")
        start, end = self._align_tool_interval_to_node(start, end)
        if start < self.node.start_time:
            start = self.node.start_time
        if end > self.node.end_time:
            end = self.node.end_time
        if end <= start:
            raise ValueError("tool interval is empty or reversed")
        return start, end

    def _tool_timestamp(self, value: object, field: str) -> pd.Timestamp:
        parsed = parse_ts(value, field)
        if parsed.tzinfo is not None:
            parsed = parsed.tz_localize(None)
        return parsed

    def _align_tool_interval_to_node(self, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        if _intervals_overlap(start, end, self.node.start_time, self.node.end_time):
            return start, end

        shifted_start, shifted_end = _shift_interval_year(start, end, self.node.start_time.year - start.year)
        if _intervals_overlap(shifted_start, shifted_end, self.node.start_time, self.node.end_time):
            return shifted_start, shifted_end

        for anchor in (self.node.start_time, self.node.end_time):
            candidate_start = _replace_date_keep_time(start, anchor)
            day_delta = (end.normalize() - start.normalize()).days
            candidate_end = _replace_date_keep_time(end, anchor + pd.Timedelta(days=day_delta))
            if _intervals_overlap(candidate_start, candidate_end, self.node.start_time, self.node.end_time):
                return candidate_start, candidate_end
        return start, end


def _intervals_overlap(start: pd.Timestamp, end: pd.Timestamp, node_start: pd.Timestamp, node_end: pd.Timestamp) -> bool:
    return end > node_start and start < node_end


def _shift_interval_year(start: pd.Timestamp, end: pd.Timestamp, years: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    if years == 0:
        return start, end
    try:
        return start.replace(year=start.year + years), end.replace(year=end.year + years)
    except ValueError:
        delta = pd.DateOffset(years=years)
        return start + delta, end + delta


def _replace_date_keep_time(value: pd.Timestamp, date_source: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(
        year=date_source.year,
        month=date_source.month,
        day=date_source.day,
        hour=value.hour,
        minute=value.minute,
        second=value.second,
        microsecond=value.microsecond,
    )
