from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from holter_reader.preprocessing.constants import DEFAULT_LEAD_MAP, LEAD_ALIASES
from holter_reader.preprocessing.recording_reader import center_names, infer_lead_map, open_recording, recording_path
from holter_reader.preprocessing.processing import _bandpass

from holter_reader.workspace.data import slice_by_time, valid_rr_frame
from holter_reader.leaf_resolution.leaf_models import LEAF_SYMBOLS, LeafBucket
from holter_reader.workspace.het import HETNode, format_ts
from holter_reader.workspace.repository import DataRepository


ToolHandler = Callable[[str, dict], dict]
MAX_RETURNED_EVENTS = 20
LOCAL_RR_CONTEXT_N = 15
LOCAL_RR_MIN_COUNT = 3
EARLY_RR_RATIO = 0.85
ESCAPE_RR_RATIO = 1.15
DEFAULT_MORPH_BUCKETS_PER_GROUP = 12
MORPH_CLUSTER_GROUPS = {"early", "escape", "U"}
MORPH_CORR_THRESHOLD = 0.85
MORPH_BATCH_BEATS = 192
MORPH_PRE_MS = 160
MORPH_POST_MS = 240
MORPH_VECTOR_SAMPLES = 96


def _object_schema(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


def _format_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return ""
    numeric = float(value)
    return "" if not np.isfinite(numeric) else f"{numeric:.{digits}f}"


LEAF_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_leaf_beats",
            "description": "Return current leaf beat count, time range, ate label, and symbol assignment status.",
            "parameters": _object_schema({}),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_rr2d_af_filter",
            "description": "Run RRn/RRn+1 2D AF screening on current leaf and mark AF-context candidate beats.",
            "parameters": _object_schema({}),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_early_escape",
            "description": "Legacy RR-first detector. Detect early, escape, N, and U RR-context candidate groups in current leaf.",
            "parameters": _object_schema({}),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_morphology_templates",
            "description": "Template-first Leaf step. Cluster all current leaf beats into morphology templates before RR early/escape decisions.",
            "parameters": _object_schema({}),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_template_rr",
            "description": "Template-first Leaf step. Classify each morphology template as N, early, escape, or U using template-aware local RR base.",
            "parameters": _object_schema({}),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cluster_leaf_buckets",
            "description": "Create bucket ids for bucket-level review and assignment. In template-first mode, N templates become one N_auto bucket and early/escape templates become review buckets.",
            "parameters": _object_schema(
                {
                    "candidate_groups": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset such as ['AF','early','escape','N','U']. Empty means all groups.",
                    },
                    "max_buckets_per_group": {"type": "integer", "description": "Optional split limit per group. Omit it to use morphology-aware defaults."},
                }
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_bucket_waveform",
            "description": "Render a representative ECG waveform image for one bucket.",
            "parameters": _object_schema({"bucket_id": {"type": "string"}}, required=["bucket_id"]),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_bucket_context",
            "description": "Return RR, ate, and assignment context for a bucket.",
            "parameters": _object_schema({"bucket_id": {"type": "string"}}, required=["bucket_id"]),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_bucket_featuredb",
            "description": "On-demand per-beat FeatureDB measurements across three ECG leads for a review bucket, with a same-patient N reference. Measurements are fallible evidence, not a diagnosis.",
            "parameters": _object_schema(
                {"bucket_id": {"type": "string"},
                 "beat_orders": {"type": "array", "items": {"type": "integer"},
                                 "description": "Optional exact member orders, at most 16; omitted samples up to 8 spread through the bucket."}},
                required=["bucket_id"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assign_bucket_labels",
            "description": "Assign final Leaf symbols to one or more buckets and broadcast them to contained beats.",
            "parameters": _object_schema(
                {
                    "assignments": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "bucket_id": {"type": "string"},
                                "symbol": {"type": "string", "enum": list(LEAF_SYMBOLS)},
                                "reason": {"type": "string"},
                            },
                            "required": ["bucket_id", "symbol"],
                        },
                    }
                },
                required=["assignments"],
            ),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_leaf_labels",
            "description": "Write leaf_beats.csv, leaf_buckets.json, and leaf_summary.json for the current leaf.",
            "parameters": _object_schema({}),
        },
    },
]


class LeafTools:
    def __init__(
        self,
        df: pd.DataFrame,
        store: DataRepository,
        node: HETNode,
        *,
        edf_path: Path | None,
        lead_map: dict[str, str] | None = None,
    ) -> None:
        self.df = df
        self.store = store
        self.node = node
        self.edf_path = recording_path(edf_path) if edf_path is not None else None
        if lead_map is None:
            # In-memory morphology callers may supply only a workspace directory.
            lead_map = (infer_lead_map(self.edf_path)
                        if self.edf_path is not None and not self.edf_path.is_dir()
                        else dict(DEFAULT_LEAD_MAP))
        self.lead_map = lead_map
        self.leaf = slice_by_time(df, node.start_time, node.end_time).copy().reset_index(drop=True)
        self.leaf["beat_order"] = pd.to_numeric(self.leaf.get("beat_order", pd.Series(range(1, len(self.leaf) + 1))), errors="coerce").fillna(0).astype(int)
        self.leaf["rr_prev_ms"] = pd.to_numeric(self.leaf["rr_prev_ms"], errors="coerce")
        self.leaf["rr_next_ms"] = pd.to_numeric(self.leaf.get("rr_next_ms", 0), errors="coerce")
        self.assignments: dict[int, dict[str, str]] = {}
        self.candidate_group_by_order: dict[int, str] = {}
        self.rr_class_raw_by_order: dict[int, str] = {}
        self.rr_class_by_order: dict[int, str] = {}
        self.rr_base_by_order: dict[int, float] = {}
        self.rr_ratio_by_order: dict[int, float] = {}
        self.rr_base_source_by_order: dict[int, str] = {}
        self.template_id_by_order: dict[int, int] = {}
        self.template_profiles: dict[int, dict[str, Any]] = {}
        self.sinus_template_ids: set[int] = set()
        self.buckets: dict[str, LeafBucket] = {}
        self.af_events: list[dict] = []
        self._finalized = False
        self.executed_tools: list[str] = []

    def handle(self, tool_name: str, args: dict) -> dict:
        try:
            if tool_name == "get_leaf_beats":
                return self._get_leaf_beats()
            if tool_name == "run_rr2d_af_filter":
                return self._run_rr2d_af_filter()
            if tool_name == "detect_early_escape":
                return self._detect_early_escape()
            if tool_name == "build_morphology_templates":
                return self._build_morphology_templates()
            if tool_name == "classify_template_rr":
                return self._classify_template_rr()
            if tool_name == "cluster_leaf_buckets":
                return self._cluster_leaf_buckets(args)
            if tool_name == "render_bucket_waveform":
                return self._render_bucket_waveform(str(args.get("bucket_id") or ""))
            if tool_name == "get_bucket_context":
                return self._get_bucket_context(str(args.get("bucket_id") or ""))
            if tool_name == "get_bucket_featuredb":
                return self._get_bucket_featuredb(str(args.get("bucket_id") or ""), args.get("beat_orders"))
            if tool_name == "assign_bucket_labels":
                return self._assign_bucket_labels(args)
            if tool_name == "finalize_leaf_labels":
                return self._finalize_leaf_labels()
            return {"ok": False, "tool": tool_name, "error": f"unknown leaf tool: {tool_name}"}
        except Exception as exc:
            return {"ok": False, "tool": tool_name, "error": f"{type(exc).__name__}: {exc}"}

    def _get_leaf_beats(self) -> dict:
        valid = valid_rr_frame(self.leaf)
        payload = {
            "ok": True,
            "tool": "get_leaf_beats",
            "node_id": self.node.node_id,
            "start": format_ts(self.node.start_time),
            "end": format_ts(self.node.end_time),
            "ate_label": self.node.memory.regional_summary.get("regional_rhythm_label", ""),
            "beat_count": int(len(self.leaf)),
            "valid_rr_count": int(len(valid)),
            "assigned_count": int(len(self.assignments)),
            "bucket_count": int(len(self.buckets)),
            "symbol_counts": dict(sorted(Counter(item["symbol"] for item in self.assignments.values()).items())),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("get_leaf_beats.json"), node_id=self.node.node_id)
        self._record_action("get_leaf_beats", artifact["artifact_id"])
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def _run_rr2d_af_filter(self) -> dict:
        rows = _classify_rr2d_windows(self.leaf, self.node.start_time)
        events = _merge_af_windows(rows)
        self.af_events = events
        for event in events:
            start = pd.Timestamp(event["start_time"])
            end = pd.Timestamp(event["end_time"])
            mask = (self.leaf["r_timestamp"] >= start) & (self.leaf["r_timestamp"] < end)
            for order in self.leaf.loc[mask, "beat_order"].astype(int):
                self.candidate_group_by_order[int(order)] = "AF"
        payload = {
            "ok": True,
            "tool": "run_rr2d_af_filter",
            "window_count": len(rows),
            "af_event_count": len(events),
            "af_candidate_beat_count": sum(1 for value in self.candidate_group_by_order.values() if value == "AF"),
            "events": events,
            "windows": rows,
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("rr2d_af_filter.json"), node_id=self.node.node_id)
        self._record_action("run_rr2d_af_filter", artifact["artifact_id"])
        return {
            "ok": True,
            "tool": "run_rr2d_af_filter",
            "window_count": len(rows),
            "af_event_count": len(events),
            "af_candidate_beat_count": payload["af_candidate_beat_count"],
            "events_preview": events[:MAX_RETURNED_EVENTS],
            "events_truncated": len(events) > MAX_RETURNED_EVENTS,
            "artifact_id": artifact["artifact_id"],
        }

    def _build_morphology_templates(self) -> dict:
        orders = self._valid_beat_orders()
        vectors = self._extract_morphology_vectors(orders) if self.edf_path is not None and self.edf_path.exists() else {}
        raw_templates: list[dict[str, Any]] = []
        lead_count = len(self.lead_map)
        # EDF vectors have a fixed width. Keep the scalar path for irregular inputs.
        widths = {vector.size for vector in vectors.values() if vector is not None}
        width = widths.pop() if len(widths) == 1 else 0
        capacity = 16
        lead_mats = None
        if width and width % lead_count == 0:
            lead_mats = np.empty((lead_count, capacity, width // lead_count), dtype=np.float32)
        for order in orders:
            vector = vectors.get(order)
            if vector is None:
                continue
            k = len(raw_templates)
            b_leads = _normalize_lead_matrix(vector, lead_count) if lead_mats is not None else None
            best_similarity = -np.inf
            if k:
                if lead_mats is None:
                    similarities = [_template_similarity(vector, t["template"], lead_count) for t in raw_templates]
                else:
                    per_lead = np.asarray([lead_mats[i, :k] @ b_leads[i] for i in range(lead_count)])
                    valid = np.isfinite(per_lead)
                    if not valid.all():
                        per_lead[~valid] = -np.inf
                        per_lead[:, ~valid.any(axis=0)] = 0.0
                    similarities = np.maximum.reduce(per_lead)
                best_index = int(np.argmax(similarities))
                best_similarity = float(similarities[best_index])
            if best_similarity < MORPH_CORR_THRESHOLD:
                if lead_mats is not None:
                    if k == capacity:
                        capacity *= 2
                        expanded = np.empty((lead_count, capacity, width // lead_count), dtype=np.float32)
                        expanded[:, :k] = lead_mats
                        lead_mats = expanded
                    lead_mats[:, k] = b_leads
                raw_templates.append({"orders": [order], "template": vector.copy(), "sims": [1.0]})
                continue
            template = raw_templates[best_index]
            template["orders"].append(order)
            template["sims"].append(best_similarity)
            template["template"] = _normalize_vector(
                (template["template"] * (len(template["orders"]) - 1) + vector) / float(len(template["orders"]))
            )
            if lead_mats is not None:
                lead_mats[:, best_index] = _normalize_lead_matrix(template["template"], lead_count)

        assigned = {int(order) for template in raw_templates for order in template["orders"]}
        missing = [int(order) for order in orders if int(order) not in assigned]
        if missing:
            raw_templates.append({"orders": missing, "template": np.zeros(MORPH_VECTOR_SAMPLES * len(self.lead_map), dtype=np.float32), "sims": [None] * len(missing), "missing_vectors": True})
        if not raw_templates and orders:
            raw_templates.append({"orders": orders, "template": np.zeros(MORPH_VECTOR_SAMPLES * len(self.lead_map), dtype=np.float32), "sims": [None] * len(orders), "missing_vectors": True})

        raw_templates.sort(key=lambda item: (-len(item["orders"]), min(int(order) for order in item["orders"])))
        self.template_id_by_order.clear()
        self.template_profiles.clear()
        for template_index, template in enumerate(raw_templates, 1):
            template_id = int(template_index)
            template_orders = sorted(int(order) for order in template["orders"])
            sims = [float(item) for item in template.get("sims", []) if item is not None and np.isfinite(item)]
            missing_count = len([order for order in template_orders if order not in vectors])
            profile = {
                "template_id": template_id,
                "beat_orders": template_orders,
                "beat_count": len(template_orders),
                "first_beat_order": template_orders[0] if template_orders else None,
                "last_beat_order": template_orders[-1] if template_orders else None,
                "morphology_corr_threshold": MORPH_CORR_THRESHOLD,
                "morphology_similarity_median": None if not sims else round(float(np.median(sims)), 4),
                "morphology_similarity_min": None if not sims else round(float(np.min(sims)), 4),
                "morphology_vector_count": len(template_orders) - missing_count,
                "morphology_missing_vector_count": missing_count,
                "template_method": "morphology_template_cluster" if vectors else "no_morphology_vectors_fallback",
            }
            self.template_profiles[template_id] = profile
            for order in template_orders:
                self.template_id_by_order[int(order)] = template_id

        payload = {
            "ok": True,
            "tool": "build_morphology_templates",
            "template_count": len(self.template_profiles),
            "beat_count": len(orders),
            "morphology_vector_count": len(vectors),
            "morphology_corr_threshold": MORPH_CORR_THRESHOLD,
            "templates": list(self.template_profiles.values()),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("morphology_templates.json"), node_id=self.node.node_id)
        self._record_action("build_morphology_templates", artifact["artifact_id"])
        return {
            "ok": True,
            "tool": "build_morphology_templates",
            "template_count": payload["template_count"],
            "beat_count": payload["beat_count"],
            "morphology_vector_count": payload["morphology_vector_count"],
            "top_templates": [
                {key: value for key, value in profile.items() if key != "beat_orders"}
                for profile in list(self.template_profiles.values())[:MAX_RETURNED_EVENTS]
            ],
            "templates_truncated": len(self.template_profiles) > MAX_RETURNED_EVENTS,
            "artifact_id": artifact["artifact_id"],
        }

    def _classify_template_rr(self) -> dict:
        if not self.template_profiles:
            self._build_morphology_templates()
        protected_af_orders = set(getattr(self, "protected_af_orders", ()))
        self.candidate_group_by_order.clear()
        self.rr_class_raw_by_order.clear()
        self.rr_class_by_order.clear()
        self.rr_base_by_order.clear()
        self.rr_ratio_by_order.clear()
        self.rr_base_source_by_order.clear()
        self.sinus_template_ids.clear()
        class_counts: Counter[str] = Counter()
        raw_class_counts: Counter[str] = Counter()
        template_rhythm_counts: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        raw_by_order: dict[int, str] = {}
        source_counts_by_template: dict[int, Counter[str]] = {}
        for template_id, profile in sorted(self.template_profiles.items(), key=lambda item: (-int(item[1]["beat_count"]), int(item[0]))):
            per_template_sources: Counter[str] = Counter()
            for order in profile["beat_orders"]:
                row_index = self._row_index_for_order(int(order))
                row = self.leaf.iloc[row_index]
                rr = float(row["rr_prev_ms"]) if pd.notna(row["rr_prev_ms"]) else 0.0
                rr_base, source = self._template_rr_base(row_index)
                per_template_sources[source] += 1
                source_counts[source] += 1
                if rr <= 0 or rr_base <= 0:
                    rr_class_raw = "U"
                else:
                    ratio = rr / rr_base
                    self.rr_base_by_order[int(order)] = rr_base
                    self.rr_ratio_by_order[int(order)] = ratio
                    if ratio <= EARLY_RR_RATIO:
                        rr_class_raw = "early"
                    elif ratio >= ESCAPE_RR_RATIO:
                        rr_class_raw = "escape"
                    else:
                        rr_class_raw = "N"
                raw_by_order[int(order)] = rr_class_raw
                self.rr_class_raw_by_order[int(order)] = rr_class_raw
                self.rr_base_source_by_order[int(order)] = source
                raw_class_counts[rr_class_raw] += 1
            source_counts_by_template[int(template_id)] = per_template_sources
        previous_class = ""
        for _, row in self.leaf.iterrows():
            order = int(row["beat_order"])
            rr_class_raw = raw_by_order.get(order, "U")
            rr_class = rr_class_raw
            if rr_class_raw == "escape" and previous_class == "early":
                rr_class = "N"
                self.rr_base_source_by_order[order] = f"{self.rr_base_source_by_order.get(order, 'unavailable')};post_early_pause_to_N"
            self.rr_class_by_order[order] = rr_class
            class_counts[rr_class] += 1
            previous_class = rr_class
        for template_id, profile in sorted(self.template_profiles.items(), key=lambda item: (-int(item[1]["beat_count"]), int(item[0]))):
            vote_counts = Counter(self.rr_class_by_order.get(int(order), "U") for order in profile["beat_orders"])
            rhythm_class = _dominant_rr_class(vote_counts)
            if rhythm_class == "N":
                self.sinus_template_ids.add(int(template_id))
            template_rhythm_counts[rhythm_class] += 1
            for order in profile["beat_orders"]:
                self.candidate_group_by_order[int(order)] = (
                    "AF" if int(order) in protected_af_orders else rhythm_class)
            profile["rr_votes"] = dict(sorted(vote_counts.items()))
            profile["rr_raw_votes"] = dict(sorted(Counter(raw_by_order.get(int(order), "U") for order in profile["beat_orders"]).items()))
            profile["rr_base_source_counts"] = dict(sorted(source_counts_by_template.get(int(template_id), Counter()).items()))
            profile["template_rhythm_class"] = rhythm_class
            profile["candidate_group"] = rhythm_class

        payload = {
            "ok": True,
            "tool": "classify_template_rr",
            "rr_base_method": "template_aware_local_p68",
            "rr_context_n": LOCAL_RR_CONTEXT_N,
            "early_ratio": EARLY_RR_RATIO,
            "escape_ratio": ESCAPE_RR_RATIO,
            "template_count": len(self.template_profiles),
            "sinus_template_count": len(self.sinus_template_ids),
            "rr_raw_class_counts": dict(sorted(raw_class_counts.items())),
            "rr_class_counts": dict(sorted(class_counts.items())),
            "template_rhythm_counts": dict(sorted(template_rhythm_counts.items())),
            "candidate_group_counts": dict(sorted(Counter(self.candidate_group_by_order.values()).items())),
            "rr_base_source_counts": dict(sorted(source_counts.items())),
            "templates": list(self.template_profiles.values()),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("template_rr_profiles.json"), node_id=self.node.node_id)
        self._record_action("classify_template_rr", artifact["artifact_id"])
        return {
            "ok": True,
            "tool": "classify_template_rr",
            "template_count": payload["template_count"],
            "sinus_template_count": payload["sinus_template_count"],
            "rr_class_counts": payload["rr_class_counts"],
            "rr_raw_class_counts": payload["rr_raw_class_counts"],
            "template_rhythm_counts": payload["template_rhythm_counts"],
            "candidate_group_counts": payload["candidate_group_counts"],
            "rr_base_source_counts": payload["rr_base_source_counts"],
            "top_templates": [
                {key: value for key, value in profile.items() if key != "beat_orders"}
                for profile in list(self.template_profiles.values())[:MAX_RETURNED_EVENTS]
            ],
            "templates_truncated": len(self.template_profiles) > MAX_RETURNED_EVENTS,
            "artifact_id": artifact["artifact_id"],
        }

    def _detect_early_escape(self) -> dict:
        valid = valid_rr_frame(self.leaf)
        rr_values = valid["rr_prev_ms"].astype(float)
        global_baseline = float(rr_values.median()) if not rr_values.empty else 0.0
        counts: Counter[str] = Counter()
        rr_class_counts: Counter[str] = Counter()
        sources: Counter[str] = Counter()
        previous_rr_class = ""
        for row_index, row in self.leaf.iterrows():
            order = int(row["beat_order"])
            if order in self.candidate_group_by_order and self.candidate_group_by_order[order] == "AF":
                self.rr_class_by_order[order] = "AF"
                rr_class_counts["AF"] += 1
                counts["AF"] += 1
                previous_rr_class = "AF"
                continue
            rr = float(row["rr_prev_ms"]) if pd.notna(row["rr_prev_ms"]) else 0.0
            rr_base, source = self._local_rr_base(row_index, global_baseline)
            sources[source] += 1
            if rr <= 0 or rr_base <= 0:
                rr_class = "U"
            else:
                ratio = rr / rr_base
                self.rr_base_by_order[order] = rr_base
                self.rr_ratio_by_order[order] = ratio
                self.rr_base_source_by_order[order] = source
                if ratio <= EARLY_RR_RATIO:
                    rr_class = "early"
                elif ratio >= ESCAPE_RR_RATIO:
                    rr_class = "escape"
                else:
                    rr_class = "N"
            group = rr_class
            if rr_class == "escape" and previous_rr_class == "early":
                group = "N"
                self.rr_base_source_by_order[order] = f"{self.rr_base_source_by_order.get(order, source)};post_early_pause_to_N"
            self.rr_class_by_order[order] = rr_class
            self.candidate_group_by_order[order] = group
            rr_class_counts[rr_class] += 1
            counts[group] += 1
            previous_rr_class = rr_class
        payload = {
            "ok": True,
            "tool": "detect_early_escape",
            "rr_base_method": "previous_n_median",
            "rr_context_n": LOCAL_RR_CONTEXT_N,
            "rr_min_count": LOCAL_RR_MIN_COUNT,
            "fallback_global_baseline_rr_ms": round(global_baseline, 3) if global_baseline else None,
            "early_ratio": EARLY_RR_RATIO,
            "escape_ratio": ESCAPE_RR_RATIO,
            "rr_class_counts": dict(sorted(rr_class_counts.items())),
            "candidate_group_counts": dict(sorted(counts.items())),
            "rr_base_source_counts": dict(sorted(sources.items())),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("early_escape_candidates.json"), node_id=self.node.node_id)
        self._record_action("detect_early_escape", artifact["artifact_id"])
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def _local_rr_base(self, row_index: int, global_baseline: float) -> tuple[float, str]:
        start = max(0, row_index - LOCAL_RR_CONTEXT_N)
        previous_n: list[float] = []
        previous_non_af: list[float] = []
        for _, local_row in self.leaf.iloc[start:row_index].iloc[::-1].iterrows():
            order = int(local_row["beat_order"])
            if self.candidate_group_by_order.get(order) == "AF":
                continue
            rr = float(local_row["rr_prev_ms"]) if pd.notna(local_row["rr_prev_ms"]) else 0.0
            if rr <= 0 or not np.isfinite(rr):
                continue
            previous_non_af.append(rr)
            if self.rr_class_by_order.get(order) == "N":
                previous_n.append(rr)
            if len(previous_n) >= LOCAL_RR_CONTEXT_N and len(previous_non_af) >= LOCAL_RR_CONTEXT_N:
                break
        if len(previous_n) >= LOCAL_RR_MIN_COUNT:
            return (
                float(np.median(np.asarray(previous_n[:LOCAL_RR_CONTEXT_N], dtype=np.float32))),
                "previous_N:median",
            )
        if len(previous_non_af) >= LOCAL_RR_MIN_COUNT:
            return (
                float(np.median(np.asarray(previous_non_af[:LOCAL_RR_CONTEXT_N], dtype=np.float32))),
                "previous_non_af:median",
            )
        if global_baseline > 0:
            return global_baseline, "global_fallback:median"
        return 0.0, "unavailable"

    def _template_rr_base(self, row_index: int) -> tuple[float, str]:
        sinus_values = self._adjacent_rr_values_for_templates(row_index, self.sinus_template_ids)
        if sinus_values:
            return float(np.percentile(np.asarray(sinus_values, dtype=float), 68)), "nearby_sinus_templates:p68"
        dominant_template_id = self._local_dominant_template_id(row_index)
        if dominant_template_id is not None:
            dominant_values = self._adjacent_rr_values_for_templates(row_index, {dominant_template_id})
            if dominant_values:
                return float(np.percentile(np.asarray(dominant_values, dtype=float), 68)), "nearby_dominant_template:p68"
        return 0.0, "unavailable"

    def _adjacent_rr_values_for_templates(self, row_index: int, template_ids: set[int]) -> list[float]:
        if not template_ids:
            return []
        start = max(1, row_index - LOCAL_RR_CONTEXT_N)
        end = min(len(self.leaf) - 1, row_index + LOCAL_RR_CONTEXT_N)
        values: list[float] = []
        for local_index in range(start, end + 1):
            order = int(self.leaf.iloc[local_index]["beat_order"])
            previous_order = int(self.leaf.iloc[local_index - 1]["beat_order"])
            if self.template_id_by_order.get(order) not in template_ids:
                continue
            if self.template_id_by_order.get(previous_order) not in template_ids:
                continue
            rr = float(self.leaf.iloc[local_index]["rr_prev_ms"]) if pd.notna(self.leaf.iloc[local_index]["rr_prev_ms"]) else 0.0
            if rr > 0 and np.isfinite(rr):
                values.append(rr)
        return values

    def _local_dominant_template_id(self, row_index: int) -> int | None:
        start = max(0, row_index - LOCAL_RR_CONTEXT_N)
        end = min(len(self.leaf), row_index + LOCAL_RR_CONTEXT_N + 1)
        counts: Counter[int] = Counter()
        for _, row in self.leaf.iloc[start:end].iterrows():
            template_id = self.template_id_by_order.get(int(row["beat_order"]))
            if template_id is not None:
                counts[int(template_id)] += 1
        if not counts:
            return None
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]

    def _row_index_for_order(self, order: int) -> int:
        matches = self.leaf.index[self.leaf["beat_order"].astype(int) == int(order)].tolist()
        if not matches:
            raise ValueError(f"unknown beat_order: {order}")
        return int(matches[0])

    def _valid_beat_orders(self) -> list[int]:
        frame = self.leaf
        if "valid" in frame.columns:
            valid_mask = frame["valid"].astype(str).str.lower().isin({"true", "1", "yes"})
            frame = frame[valid_mask]
        return [int(order) for order in frame["beat_order"].astype(int).tolist()]

    def _cluster_leaf_buckets(self, args: dict) -> dict:
        if self.template_profiles:
            return self._cluster_template_leaf_buckets(args)
        if not self.candidate_group_by_order:
            self._detect_early_escape()
        requested = [str(item) for item in args.get("candidate_groups") or [] if str(item)]
        groups = requested or sorted(set(self.candidate_group_by_order.values()))
        explicit_max = args.get("max_buckets_per_group")
        max_per_group = int(explicit_max) if explicit_max is not None else DEFAULT_MORPH_BUCKETS_PER_GROUP
        max_per_group = max(1, min(12, max_per_group))
        created: list[dict] = []
        for group in groups:
            orders = sorted(order for order, candidate in self.candidate_group_by_order.items() if candidate == group)
            if not orders:
                continue
            bucket_specs = self._cluster_orders_for_group(group, orders, max_per_group, explicit_max is not None)
            for chunk_index, (chunk_orders, extra_features) in enumerate(bucket_specs, 1):
                bucket_id = f"{self.node.node_id}__{group}__{chunk_index:02d}"
                features = self._bucket_features(chunk_orders)
                features.update(extra_features)
                bucket = LeafBucket(
                    bucket_id=bucket_id,
                    candidate_group=group,
                    beat_orders=chunk_orders,
                    features=features,
                )
                self.buckets[bucket_id] = bucket
                created.append(bucket.to_dict())
        payload = {"ok": True, "tool": "cluster_leaf_buckets", "created_bucket_count": len(created), "buckets": created}
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("leaf_buckets_draft.json"), node_id=self.node.node_id)
        self._record_action("cluster_leaf_buckets", artifact["artifact_id"])
        return {
            "ok": True,
            "tool": "cluster_leaf_buckets",
            "created_bucket_count": len(created),
            "buckets": [self._bucket_summary(self.buckets[item["bucket_id"]]) for item in created],
            "artifact_id": artifact["artifact_id"],
        }

    def _cluster_template_leaf_buckets(self, args: dict) -> dict:
        if not self.candidate_group_by_order or any(
                "template_rhythm_class" not in profile for profile in self.template_profiles.values()):
            self._classify_template_rr()
        protected_af_orders = set(getattr(self, "protected_af_orders", ()))
        requested = [str(item) for item in args.get("candidate_groups") or [] if str(item)]
        groups = requested or ["N", "early", "escape", "U"]
        explicit_max = args.get("max_buckets_per_group")
        max_per_group = int(explicit_max) if explicit_max is not None else DEFAULT_MORPH_BUCKETS_PER_GROUP
        max_per_group = max(1, min(12, max_per_group))
        created: list[dict] = []

        if protected_af_orders:
            intervals = list(getattr(self, "protected_af_intervals", ()))
            for index, interval in enumerate(intervals, 1):
                start, end = pd.Timestamp(interval["start_time"]), pd.Timestamp(interval["end_time"])
                mask = ((self.leaf["r_timestamp"] >= start)
                        & (self.leaf["r_timestamp"] < end)
                        & self.leaf["beat_order"].isin(protected_af_orders))
                orders = sorted(self.leaf.loc[mask, "beat_order"].astype(int).tolist())
                if not orders:
                    continue
                bucket = LeafBucket(
                    bucket_id=f"{self.node.node_id}__AF_core__{index:02d}",
                    candidate_group="AF", beat_orders=orders,
                    features={**self._bucket_features(orders),
                              "bucket_method": "protected_rr2d_af_core",
                              "review_required": True,
                              "af_interval": interval})
                self.buckets[bucket.bucket_id] = bucket
                created.append(bucket.to_dict())
            covered_af = {order for item in self.buckets.values()
                          if item.candidate_group == "AF" for order in item.beat_orders}
            if covered_af != protected_af_orders:
                raise ValueError("Protected AF candidate partition lost beats")

        if "N" in groups:
            n_orders = sorted(order for order, group in self.candidate_group_by_order.items() if group == "N")
            if n_orders:
                features = self._bucket_features(n_orders)
                n_templates = [profile for profile in self.template_profiles.values() if profile.get("template_rhythm_class") == "N"]
                features.update(
                    {
                        "bucket_method": "template_auto_N",
                        "review_required": False,
                        "template_count": len(n_templates),
                        "template_ids": [int(profile["template_id"]) for profile in n_templates],
                        "reason": "morphology templates with dominant N RR vote are assigned as normal context by default",
                    }
                )
                bucket = LeafBucket(
                    bucket_id=f"{self.node.node_id}__N_auto",
                    candidate_group="N",
                    beat_orders=n_orders,
                    features=features,
                )
                self.buckets[bucket.bucket_id] = bucket
                created.append(bucket.to_dict())

        for group in ("early", "escape", "U"):
            if group not in groups:
                continue
            profiles = [
                profile
                for profile in self.template_profiles.values()
                if profile.get("template_rhythm_class") == group and profile.get("beat_orders")
            ]
            profiles.sort(key=lambda item: (-int(item["beat_count"]), int(item["template_id"])))
            kept = profiles[:max_per_group]
            overflow = profiles[max_per_group:]
            for profile in kept:
                orders = [int(order) for order in profile["beat_orders"]
                          if self.candidate_group_by_order.get(int(order)) == group]
                if not orders:
                    continue
                features = self._bucket_features(orders)
                features.update(
                    {
                        "bucket_method": "template_rr_review",
                        "review_required": group in {"early", "escape"},
                        "template_id": int(profile["template_id"]),
                        "template_rhythm_class": group,
                        "template_rr_votes": profile.get("rr_votes", {}),
                        "template_rr_base_source_counts": profile.get("rr_base_source_counts", {}),
                        "template_similarity_median": profile.get("morphology_similarity_median"),
                        "template_similarity_min": profile.get("morphology_similarity_min"),
                        "morphology_corr_threshold": profile.get("morphology_corr_threshold"),
                    }
                )
                bucket = LeafBucket(
                    bucket_id=f"{self.node.node_id}__tmpl_{int(profile['template_id']):04d}__{group}",
                    candidate_group=group,
                    beat_orders=orders,
                    features=features,
                )
                self.buckets[bucket.bucket_id] = bucket
                created.append(bucket.to_dict())
            if overflow:
                orders = sorted(int(order) for profile in overflow for order in profile["beat_orders"]
                                if self.candidate_group_by_order.get(int(order)) == group)
                if not orders:
                    continue
                features = self._bucket_features(orders)
                features.update(
                    {
                        "bucket_method": f"template_{group}_overflow",
                        "review_required": False,
                        "template_rhythm_class": group,
                        "template_count": len(overflow),
                        "template_ids": [int(profile["template_id"]) for profile in overflow],
                        "overflow_reason": "templates_beyond_top_n_by_beat_count",
                    }
                )
                bucket = LeafBucket(
                    bucket_id=f"{self.node.node_id}__{group}_template_overflow",
                    candidate_group=group,
                    beat_orders=orders,
                    features=features,
                )
                self.buckets[bucket.bucket_id] = bucket
                created.append(bucket.to_dict())

        payload = {"ok": True, "tool": "cluster_leaf_buckets", "created_bucket_count": len(created), "buckets": created}
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("leaf_buckets_draft.json"), node_id=self.node.node_id)
        self._record_action("cluster_leaf_buckets", artifact["artifact_id"])
        return {
            "ok": True,
            "tool": "cluster_leaf_buckets",
            "created_bucket_count": len(created),
            "buckets": [self._bucket_summary(self.buckets[item["bucket_id"]]) for item in created],
            "artifact_id": artifact["artifact_id"],
        }

    def _cluster_orders_for_group(
        self,
        group: str,
        orders: list[int],
        max_per_group: int,
        explicit_max: bool,
    ) -> list[tuple[list[int], dict]]:
        if (
            group in MORPH_CLUSTER_GROUPS
            and max_per_group > 1
            and self.edf_path is not None
            and self.edf_path.exists()
        ):
            try:
                clustered = self._morphology_cluster_orders(group, orders, max_per_group)
                if clustered:
                    return clustered
            except Exception as exc:
                return self._time_chunk_orders(
                    orders,
                    1 if not explicit_max and group == "N" else max_per_group,
                    {
                        "bucket_method": "time_chunk_fallback",
                        "morphology_error": f"{type(exc).__name__}: {exc}",
                    },
                )
        chunk_count = 1 if not explicit_max and group in {"N", "AF"} else max_per_group
        return self._time_chunk_orders(orders, chunk_count, {"bucket_method": "time_chunk"})

    def _time_chunk_orders(self, orders: list[int], chunk_count: int, features: dict | None = None) -> list[tuple[list[int], dict]]:
        chunks = np.array_split(np.asarray(orders, dtype=int), max(1, min(chunk_count, len(orders))))
        return [([int(item) for item in chunk.tolist()], dict(features or {})) for chunk in chunks if len(chunk)]

    def _morphology_cluster_orders(self, group: str, orders: list[int], max_per_group: int) -> list[tuple[list[int], dict]]:
        vectors = self._extract_morphology_vectors(orders)
        vector_orders = [order for order in orders if order in vectors]
        if len(vector_orders) < 2:
            return self._time_chunk_orders(
                orders,
                min(max_per_group, len(orders)),
                {"bucket_method": "time_chunk_no_morphology_vectors"},
            )

        templates: list[dict[str, Any]] = []
        for order in vector_orders:
            vector = vectors[order]
            if not templates:
                templates.append({"orders": [order], "template": vector.copy(), "sims": [1.0]})
                continue
            similarities = [_cosine_similarity(vector, template["template"]) for template in templates]
            best_index = int(np.argmax(similarities))
            best_similarity = float(similarities[best_index])
            if best_similarity < MORPH_CORR_THRESHOLD:
                templates.append({"orders": [order], "template": vector.copy(), "sims": [1.0]})
                continue
            template = templates[best_index]
            template["orders"].append(order)
            template["sims"].append(best_similarity)
            template["template"] = _normalize_vector(
                (template["template"] * (len(template["orders"]) - 1) + vector) / float(len(template["orders"]))
            )

        assigned = {order for template in templates for order in template["orders"]}
        missing = [order for order in orders if order not in assigned]
        if missing:
            templates.append({"orders": missing, "template": np.zeros(MORPH_VECTOR_SAMPLES * len(self.lead_map), dtype=np.float32), "sims": [None] * len(missing)})

        templates.sort(key=lambda item: (-len(item["orders"]), min(item["orders"])))
        kept_templates = templates[:max_per_group]
        overflow_templates = templates[max_per_group:]
        result: list[tuple[list[int], dict]] = []
        for index, template in enumerate(kept_templates, 1):
            sims = [float(item) for item in template["sims"] if item is not None and np.isfinite(item)]
            features = {
                "bucket_method": "morphology_template_cluster",
                "morphology_group": group,
                "morphology_cluster_index": index,
                "morphology_total_template_count": len(templates),
                "morphology_kept_template_count": len(kept_templates),
                "morphology_corr_threshold": MORPH_CORR_THRESHOLD,
                "morphology_vector_count": len([order for order in template["orders"] if order in vectors]),
                "morphology_missing_vector_count": len([order for order in template["orders"] if order not in vectors]),
                "template_similarity_median": None if not sims else round(float(np.median(sims)), 4),
                "template_similarity_min": None if not sims else round(float(np.min(sims)), 4),
            }
            result.append((sorted(int(order) for order in template["orders"]), features))
        if overflow_templates:
            overflow_orders = [int(order) for template in overflow_templates for order in template["orders"]]
            overflow_sims = [item for template in overflow_templates for item in template["sims"]]
            sims = [float(item) for item in overflow_sims if item is not None and np.isfinite(item)]
            features = {
                "bucket_method": "morphology_rare_template_overflow",
                "morphology_group": group,
                "morphology_total_template_count": len(templates),
                "morphology_kept_template_count": len(kept_templates),
                "morphology_overflow_template_count": len(overflow_templates),
                "morphology_corr_threshold": MORPH_CORR_THRESHOLD,
                "morphology_vector_count": len([order for order in overflow_orders if order in vectors]),
                "morphology_missing_vector_count": len([order for order in overflow_orders if order not in vectors]),
                "template_similarity_median": None if not sims else round(float(np.median(sims)), 4),
                "template_similarity_min": None if not sims else round(float(np.min(sims)), 4),
                "overflow_reason": "templates_beyond_top_n_by_beat_count",
            }
            result.append((sorted(int(order) for order in overflow_orders), features))
        return result

    def _extract_morphology_vectors(self, orders: list[int]) -> dict[int, np.ndarray]:
        if self.edf_path is None:
            return {}
        reader = open_recording(self.edf_path)
        sub = self.leaf.loc[self.leaf["beat_order"].isin(orders)]
        row_by_order = {int(order): i for i, order in enumerate(sub["beat_order"].to_numpy())}
        center_columns = {
            lead: sub.get(f"{prefix}_center_ms", sub["r_peak_ms"]).to_numpy()
            for lead, prefix in center_names(self.lead_map).items()
        }
        vectors: dict[int, np.ndarray] = {}
        sorted_orders = sorted(order for order in orders if order in row_by_order)
        for batch_start in range(0, len(sorted_orders), MORPH_BATCH_BEATS):
            batch_orders = sorted_orders[batch_start : batch_start + MORPH_BATCH_BEATS]
            per_order: dict[int, list[np.ndarray | None]] = {order: [] for order in batch_orders}
            for lead in self.lead_map:
                column = center_columns.get(lead)
                centers: list[tuple[int, float]] = []
                for order in batch_orders:
                    value = column[row_by_order[order]] if column is not None else None
                    if pd.notna(value):
                        center = float(value)
                        if np.isfinite(center):
                            centers.append((order, center))
                if not centers:
                    for order in batch_orders:
                        per_order[order].append(None)
                    continue
                start_ms = int(max(0, min(center for _, center in centers) - MORPH_PRE_MS))
                end_ms = int(max(center for _, center in centers) + MORPH_POST_MS)
                window = reader.read_window(start_ms, end_ms, labels=[self.lead_map[lead]])[0]
                signal = _bandpass(window.values, window.fs_hz) if window.values.size else window.values
                pre_samples = int(round(MORPH_PRE_MS * window.fs_hz / 1000.0))
                post_samples = int(round(MORPH_POST_MS * window.fs_hz / 1000.0))
                center_by_order = dict(centers)
                for order in batch_orders:
                    center = center_by_order.get(order)
                    if center is None or signal.size == 0:
                        per_order[order].append(None)
                        continue
                    local_center = int(round((center - start_ms) * window.fs_hz / 1000.0))
                    strip_start = local_center - pre_samples
                    strip_end = local_center + post_samples
                    if strip_start < 0 or strip_end > signal.size or strip_end <= strip_start:
                        per_order[order].append(None)
                        continue
                    strip = np.asarray(signal[strip_start:strip_end], dtype=float)
                    per_order[order].append(_resample_normalized_strip(strip, MORPH_VECTOR_SAMPLES))
            for order, lead_vectors in per_order.items():
                valid = [vector for vector in lead_vectors if vector is not None]
                if not valid:
                    continue
                filled = [vector if vector is not None else np.zeros(MORPH_VECTOR_SAMPLES, dtype=np.float32) for vector in lead_vectors]
                vector = _normalize_vector(np.concatenate(filled).astype(np.float32))
                if float(np.linalg.norm(vector)) > 1e-6:
                    vectors[order] = vector
        return vectors

    def _render_bucket_waveform(self, bucket_id: str) -> dict:
        bucket = self._bucket(bucket_id)
        if self.edf_path is None:
            return {"ok": False, "tool": "render_bucket_waveform", "error": "edf_path is required for waveform rendering"}
        image_path = self.store.figure_path(self.node.node_id, f"leaf_bucket_{_safe_name(bucket_id)}.png")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        _render_waveform_image(self.edf_path, self.lead_map, self.leaf, bucket.beat_orders, image_path)
        bucket.image_path = str(image_path)
        artifact = self.store.register("figure", image_path, node_id=self.node.node_id, metadata={"tool": "render_bucket_waveform", "bucket_id": bucket_id})
        self._record_action("render_bucket_waveform", artifact["artifact_id"], parameters={"bucket_id": bucket_id})
        return {"ok": True, "tool": "render_bucket_waveform", "bucket_id": bucket_id, "image_path": str(image_path), "artifact_id": artifact["artifact_id"]}

    def _get_bucket_context(self, bucket_id: str) -> dict:
        bucket = self._bucket(bucket_id)
        payload = {
            "ok": True,
            "tool": "get_bucket_context",
            "bucket": bucket.to_dict(),
            "ate_label": self.node.memory.regional_summary.get("regional_rhythm_label", ""),
            "af_event_count": len(self.af_events),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path(f"bucket_context_{_safe_name(bucket_id)}.json"), node_id=self.node.node_id)
        self._record_action("get_bucket_context", artifact["artifact_id"], parameters={"bucket_id": bucket_id})
        return {
            "ok": True,
            "tool": "get_bucket_context",
            "bucket": self._bucket_summary(bucket),
            "ate_label": payload["ate_label"],
            "af_event_count": len(self.af_events),
            "artifact_id": artifact["artifact_id"],
        }

    def _get_bucket_featuredb(self, bucket_id: str, selected_orders: list[int] | None) -> dict:
        if self.edf_path is None:
            raise ValueError("edf_path is required for FeatureDB")
        # Import only on demand. The original  workflow remains runnable
        # without the delineation package when this tool is not requested.
        from holter_reader.tools.feature_extractor import extract_representative_beat, _compact_measurement, _evenly_spaced_indices

        bucket = self._bucket(bucket_id)
        orders = sorted(map(int, bucket.beat_orders))
        if selected_orders is None:
            selected = [orders[i] for i in _evenly_spaced_indices(len(orders), 8)]
        else:
            if not isinstance(selected_orders, list) or not selected_orders or len(selected_orders) > 16:
                raise ValueError("beat_orders must select 1–16 bucket members")
            selected = list(dict.fromkeys(map(int, selected_orders)))
            if not set(selected) <= set(orders):
                raise ValueError("beat_orders must belong to this bucket")
        normal = next((item for item in self.buckets.values()
                       if item.symbol == "N" and item.bucket_id != bucket_id), None)
        if normal is None:
            normal = next((item for item in self.buckets.values()
                           if item.candidate_group == "N" and item.bucket_id != bucket_id), None)
        if normal is None:
            # Morphology-only clustering has no N candidate before chart review. The
            # dominant template can serve as a provisional comparison only.
            normal = max((item for item in self.buckets.values()
                          if item.bucket_id != bucket_id and item.candidate_group.startswith("morphology")),
                         key=lambda item: len(item.beat_orders), default=None)
        reference = ([] if normal is None else
                     [normal.beat_orders[i] for i in _evenly_spaced_indices(len(normal.beat_orders), 3)])
        rows = self.leaf.set_index("beat_order", drop=False)
        cache: dict[tuple[int, str], dict] = getattr(self, "_featuredb_cache", {})
        self._featuredb_cache = cache

        def measure(order: int) -> dict:
            row = rows.loc[order]
            leads = {}
            for alias, channel in self.lead_map.items():
                key = (order, channel)
                if key not in cache:
                    cache[key] = extract_representative_beat(
                        self.edf_path, r_peak_ms=float(row["r_peak_ms"]),
                        preceding_rr_ms=float(row["rr_prev_ms"]), channel=channel)
                leads[alias] = _compact_measurement(cache[key])
            return {"beat_order": order, "rr_prev_ms": float(row["rr_prev_ms"]), "leads": leads}

        def width_summary(measured: list[dict]) -> dict:
            by_lead: dict[str, list[float]] = {alias: [] for alias in self.lead_map}
            any_wide = 0
            for item in measured:
                beat_wide = False
                for alias, lead in item["leads"].items():
                    value = (lead.get("QRS") or {}).get("QRSDuration")
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        by_lead[alias].append(float(value))
                        beat_wide |= float(value) >= 120.0
                any_wide += int(beat_wide)
            return {"per_lead": {alias: {"count": len(values),
                                        "median_ms": round(float(np.median(values)), 1) if values else None,
                                        "min_ms": round(min(values), 1) if values else None,
                                        "max_ms": round(max(values), 1) if values else None}
                                 for alias, values in by_lead.items()},
                    "any_lead_at_least_120_ms_count": any_wide,
                    "uniformly_narrow_in_measured_members": any_wide == 0 and bool(measured)}

        members = [measure(order) for order in selected]
        normal_members = [measure(int(order)) for order in reference]

        payload = {"ok": True, "tool": "get_bucket_featuredb", "bucket_id": bucket_id,
                   "bucket_beat_count": len(orders), "measured_member_count": len(selected),
                   "member_selection": "all" if len(selected) == len(orders) else "explicit" if selected_orders is not None else "evenly_spaced",
                   "members": members, "member_width_summary": width_summary(members),
                   "normal_reference_status": (
                       "confirmed_N_bucket" if normal is not None and normal.symbol == "N" else
                       "provisional_N_template" if normal is not None and normal.candidate_group == "N" else
                       "provisional_dominant_morphology" if reference else "unavailable"),
                   "normal_reference": normal_members,
                   "normal_reference_width_summary": width_summary(normal_members),
                   "interpretation_limit": "Automatic P/QRS boundaries may be wrong; QRS width alone cannot establish ventricular origin; sampled members do not prove whole-bucket homogeneity."}
        artifact = self.store.write_json("leaf_tool_output", payload,
            self._tool_path(f"featuredb_{_safe_name(bucket_id)}.json"), node_id=self.node.node_id)
        self._record_action("get_bucket_featuredb", artifact["artifact_id"],
                            parameters={"bucket_id": bucket_id, "beat_orders": selected})
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def _assign_bucket_labels(self, args: dict) -> dict:
        assignments = args.get("assignments")
        if not isinstance(assignments, list):
            raise ValueError("assignments must be a list")
        applied: list[dict] = []
        for item in assignments:
            if not isinstance(item, dict):
                raise ValueError("each assignment must be an object")
            bucket = self._bucket(str(item.get("bucket_id") or ""))
            symbol = str(item.get("symbol") or "")
            if symbol not in LEAF_SYMBOLS:
                raise ValueError(f"invalid leaf symbol: {symbol}")
            reason = str(item.get("reason") or "")
            bucket.symbol = symbol
            bucket.label_reason = reason
            for order in bucket.beat_orders:
                self.assignments[int(order)] = {
                    "symbol": symbol,
                    "bucket_id": bucket.bucket_id,
                    "reason": reason,
                }
            applied.append({"bucket_id": bucket.bucket_id, "candidate_group": bucket.candidate_group, "symbol": symbol, "beat_count": len(bucket.beat_orders)})
        payload = {
            "ok": True,
            "tool": "assign_bucket_labels",
            "assigned_count": len(self.assignments),
            "applied": applied,
            "symbol_counts": dict(sorted(Counter(item["symbol"] for item in self.assignments.values()).items())),
        }
        artifact = self.store.write_json("leaf_tool_output", payload, self._tool_path("assign_bucket_labels.json"), node_id=self.node.node_id)
        self._record_action("assign_bucket_labels", artifact["artifact_id"])
        return {**payload, "artifact_id": artifact["artifact_id"]}

    def _finalize_leaf_labels(self) -> dict:
        for _, row in self.leaf.iterrows():
            order = int(row["beat_order"])
            if order not in self.assignments:
                group = self.candidate_group_by_order.get(order, "U")
                fallback = "N" if group == "N" else "U"
                self.assignments[order] = {"symbol": fallback, "bucket_id": "", "reason": "finalize_default_unassigned"}
        leaf_dir = self.store.root / "nodes" / self.node.node_id / "leaf_resolution"
        leaf_dir.mkdir(parents=True, exist_ok=True)
        beats_path = leaf_dir / "leaf_beats.csv"
        buckets_path = leaf_dir / "leaf_buckets.json"
        summary_path = leaf_dir / "leaf_summary.json"
        self._write_leaf_beats(beats_path)
        buckets = [bucket.to_dict() for bucket in sorted(self.buckets.values(), key=lambda item: item.bucket_id)]
        buckets_path.write_text(json.dumps(buckets, ensure_ascii=False, indent=2), encoding="utf-8")
        symbol_counts = dict(sorted(Counter(item["symbol"] for item in self.assignments.values()).items()))
        summary = {
            "schema": "holter_reader_leaf_summary_v1",
            "node_id": self.node.node_id,
            "beat_count": int(len(self.leaf)),
            "bucket_count": len(self.buckets),
            "template_count": len(self.template_profiles),
            "sinus_template_count": len(self.sinus_template_ids),
            "review_bucket_count": len([bucket for bucket in self.buckets.values() if bucket.features.get("review_required")]),
            "symbol_counts": symbol_counts,
            "dominant_symbol": _dominant_symbol(symbol_counts),
            "af_event_count": len(self.af_events),
            "outputs": {
                "leaf_beats_csv": str(beats_path),
                "leaf_buckets_json": str(buckets_path),
                "leaf_summary_json": str(summary_path),
            },
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        beats_artifact = self.store.register("leaf_output", beats_path, node_id=self.node.node_id, metadata={"purpose": "leaf_beats"})
        buckets_artifact = self.store.register("leaf_output", buckets_path, node_id=self.node.node_id, metadata={"purpose": "leaf_buckets"})
        summary_artifact = self.store.register("leaf_output", summary_path, node_id=self.node.node_id, metadata={"purpose": "leaf_summary"})
        self._record_action("finalize_leaf_labels", summary_artifact["artifact_id"])
        self._finalized = True
        return {
            "ok": True,
            "tool": "finalize_leaf_labels",
            "node_id": summary["node_id"],
            "beat_count": summary["beat_count"],
            "bucket_count": summary["bucket_count"],
            "symbol_counts": summary["symbol_counts"],
            "dominant_symbol": summary["dominant_symbol"],
            "af_event_count": summary["af_event_count"],
            "outputs": summary["outputs"],
            "artifact_ids": [beats_artifact["artifact_id"], buckets_artifact["artifact_id"], summary_artifact["artifact_id"]],
        }

    def finalized(self) -> bool:
        return self._finalized

    def executed_tool_names(self) -> list[str]:
        return list(self.executed_tools)

    def assignment_count(self) -> int:
        return len(self.assignments)

    def bucket_count(self) -> int:
        return len(self.buckets)

    def summary_from_outputs(self) -> dict:
        path = self.store.root / "nodes" / self.node.node_id / "leaf_resolution" / "leaf_summary.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_leaf_beats(self, path: Path) -> None:
        fields = [
            "beat_order",
            "timestamp",
            "r_peak_ms",
            "rr_prev_ms",
            "rr_next_ms",
            "rr_base_ms",
            "rr_ratio",
            "rr_class_raw",
            "rr_class",
            "rr_base_source",
            "candidate_group",
            "bucket_id",
            "final_symbol",
            "label_reason",
            "template_id",
            "template_rhythm_class",
            "template_rr_votes",
            "template_bucket_method",
        ]
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for _, row in self.leaf.iterrows():
                order = int(row["beat_order"])
                assignment = self.assignments.get(order, {"symbol": "U", "bucket_id": "", "reason": ""})
                template_id = self.template_id_by_order.get(order)
                template_profile = self.template_profiles.get(int(template_id), {}) if template_id is not None else {}
                bucket = self.buckets.get(str(assignment.get("bucket_id") or ""))
                writer.writerow(
                    {
                        "beat_order": order,
                        "timestamp": row.get("r_timestamp", ""),
                        "r_peak_ms": row.get("r_peak_ms", ""),
                        "rr_prev_ms": row.get("rr_prev_ms", ""),
                        "rr_next_ms": row.get("rr_next_ms", ""),
                        "rr_base_ms": _format_float(self.rr_base_by_order.get(order), digits=1),
                        "rr_ratio": _format_float(self.rr_ratio_by_order.get(order), digits=4),
                        "rr_class_raw": self.rr_class_raw_by_order.get(order, self.rr_class_by_order.get(order, "")),
                        "rr_class": self.rr_class_by_order.get(order, ""),
                        "rr_base_source": self.rr_base_source_by_order.get(order, ""),
                        "candidate_group": self.candidate_group_by_order.get(order, "U"),
                        "bucket_id": assignment.get("bucket_id", ""),
                        "final_symbol": assignment.get("symbol", "U"),
                        "label_reason": assignment.get("reason", ""),
                        "template_id": "" if template_id is None else int(template_id),
                        "template_rhythm_class": template_profile.get("template_rhythm_class", ""),
                        "template_rr_votes": json.dumps(template_profile.get("rr_votes", {}), ensure_ascii=False, sort_keys=True),
                        "template_bucket_method": "" if bucket is None else bucket.features.get("bucket_method", ""),
                    }
                )

    def _bucket_features(self, beat_orders: list[int]) -> dict:
        sub = self.leaf[self.leaf["beat_order"].isin(beat_orders)]
        rr = pd.to_numeric(sub["rr_prev_ms"], errors="coerce").dropna().astype(float)
        return {
            "beat_count": int(len(sub)),
            "rr_median_ms": None if rr.empty else round(float(rr.median()), 3),
            "rr_min_ms": None if rr.empty else round(float(rr.min()), 3),
            "rr_max_ms": None if rr.empty else round(float(rr.max()), 3),
        }

    def _bucket_summary(self, bucket: LeafBucket) -> dict:
        first_order = int(bucket.beat_orders[0]) if bucket.beat_orders else None
        last_order = int(bucket.beat_orders[-1]) if bucket.beat_orders else None
        return {
            "bucket_id": bucket.bucket_id,
            "candidate_group": bucket.candidate_group,
            "beat_count": len(bucket.beat_orders),
            "first_beat_order": first_order,
            "last_beat_order": last_order,
            "symbol": bucket.symbol,
            "label_reason": bucket.label_reason,
            "image_path": bucket.image_path,
            "features": bucket.features,
        }

    def _bucket(self, bucket_id: str) -> LeafBucket:
        if bucket_id not in self.buckets:
            raise ValueError(f"unknown bucket_id: {bucket_id}")
        return self.buckets[bucket_id]

    def _tool_path(self, name: str) -> Path:
        return Path("nodes") / self.node.node_id / "tools" / name

    def _record_action(self, tool_name: str, output_id: str, parameters: dict | None = None) -> None:
        self.executed_tools.append(tool_name)
        self.node.memory.artifact_refs.append(
            {
                "tool_name": tool_name,
                "mode": "leaf_resolution",
                "parameters": parameters or {},
                "output_id": output_id,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        )


def _classify_rr2d_windows(df: pd.DataFrame, node_start: pd.Timestamp) -> list[dict]:
    valid = valid_rr_frame(df)
    if valid.empty:
        return []
    start_ms = 0
    end_ms = int(round((pd.Timestamp(valid["r_timestamp"].max()) - node_start).total_seconds() * 1000.0))
    rows: list[dict] = []
    window_ms = 30_000
    step_ms = 5_000
    for window_start in range(start_ms, max(end_ms - window_ms, 0) + 1, step_ms):
        window_end = window_start + window_ms
        start_ts = node_start + pd.Timedelta(milliseconds=window_start)
        end_ts = node_start + pd.Timedelta(milliseconds=window_end)
        rr = valid[(valid["r_timestamp"] >= start_ts) & (valid["r_timestamp"] < end_ts)]["rr_prev_ms"].astype(float).to_numpy()
        stats = _rr2d_stats(rr)
        label = "non_af"
        if stats["occupied_ratio"] > 0.06 and stats["max_bin_ratio"] < 0.20:
            label = "strong_af"
        elif stats["occupied_ratio"] > 0.042 and stats["max_bin_ratio"] < 0.26:
            label = "possible_af"
        rows.append(
            {
                "start_time": format_ts(start_ts),
                "end_time": format_ts(end_ts),
                "label": label,
                **stats,
            }
        )
    return rows


def _rr2d_stats(rr_ms: np.ndarray) -> dict:
    values = np.asarray(rr_ms, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    result = {"valid_rr_count": int(values.size), "occupied_ratio": 0.0, "max_bin_ratio": 0.0}
    if values.size < 20:
        return result
    median = float(np.median(values))
    if not np.isfinite(median) or median <= 0:
        return result
    points = np.column_stack((values[:-1] / median, values[1:] / median))
    inside = points[(points[:, 0] >= 0.5) & (points[:, 0] <= 1.8) & (points[:, 1] >= 0.5) & (points[:, 1] <= 1.8)]
    bins = int(round((1.8 - 0.5) / 0.05))
    counts = np.zeros((bins, bins), dtype=np.int32)
    if inside.size:
        x = np.clip(np.floor((inside[:, 0] - 0.5) / 0.05).astype(int), 0, bins - 1)
        y = np.clip(np.floor((inside[:, 1] - 0.5) / 0.05).astype(int), 0, bins - 1)
        np.add.at(counts, (x, y), 1)
    occupied = int(np.count_nonzero(counts))
    max_bin = int(counts.max()) if occupied else 0
    result["occupied_ratio"] = round(occupied / float(bins * bins), 6)
    result["max_bin_ratio"] = round(max_bin / float(max(points.shape[0], 1)), 6)
    return result


def _merge_af_windows(rows: list[dict]) -> list[dict]:
    candidates = [row for row in rows if row["label"] in {"strong_af", "possible_af"}]
    if not candidates:
        return []
    events: list[dict] = []
    current: dict | None = None
    for row in candidates:
        start = pd.Timestamp(row["start_time"])
        end = pd.Timestamp(row["end_time"])
        if current is None or (start - pd.Timestamp(current["end_time"])).total_seconds() * 1000 > 30_000:
            if current is not None:
                events.append(current)
            current = {"start_time": format_ts(start), "end_time": format_ts(end), "window_count": 1, "strong_windows": 1 if row["label"] == "strong_af" else 0}
        else:
            current["end_time"] = format_ts(max(pd.Timestamp(current["end_time"]), end))
            current["window_count"] = int(current["window_count"]) + 1
            current["strong_windows"] = int(current["strong_windows"]) + (1 if row["label"] == "strong_af" else 0)
    if current is not None:
        events.append(current)
    return [
        event
        for event in events
        if (pd.Timestamp(event["end_time"]) - pd.Timestamp(event["start_time"])).total_seconds() >= 30
        and int(event["strong_windows"]) >= 1
    ]


def _resample_normalized_strip(strip: np.ndarray, target_samples: int) -> np.ndarray:
    values = np.asarray(strip, dtype=float)
    if values.size < 3 or not np.isfinite(values).any():
        return np.zeros(target_samples, dtype=np.float32)
    values = values - float(np.nanmedian(values))
    scale = float(np.nanpercentile(np.abs(values), 90))
    if not np.isfinite(scale) or scale <= 1e-9:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale <= 1e-9:
        return np.zeros(target_samples, dtype=np.float32)
    values = values / scale
    x_old = np.linspace(0.0, 1.0, num=values.size)
    x_new = np.linspace(0.0, 1.0, num=target_samples)
    return np.interp(x_new, x_old, values).astype(np.float32)


def _normalize_lead_matrix(vector: np.ndarray, lead_count: int) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(lead_count, -1)
    # The common finite case avoids nanmean's mask allocation.
    mean = np.mean if np.isfinite(values).all() else np.nanmean
    centered = values - mean(values, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 1e-9)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=valid)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32)
    values = values - float(np.nanmean(values))
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm <= 1e-9:
        return np.zeros_like(values, dtype=np.float32)
    return (values / norm).astype(np.float32)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.size == 0 or right.size == 0:
        return 0.0
    value = float(np.dot(left, right))
    if not np.isfinite(value):
        return 0.0
    return value


def _template_similarity(left: np.ndarray, right: np.ndarray, lead_count: int = len(LEAD_ALIASES)) -> float:
    if left.size != right.size or left.size == 0:
        return 0.0
    if left.size % lead_count:
        return _cosine_similarity(left, right)
    samples = left.size // lead_count
    values = [
        _cosine_similarity(
            _normalize_vector(left[index * samples : (index + 1) * samples]),
            _normalize_vector(right[index * samples : (index + 1) * samples]),
        )
        for index in range(lead_count)
    ]
    finite = [value for value in values if np.isfinite(value)]
    return float(max(finite)) if finite else 0.0


def _dominant_rr_class(counts: Counter[str]) -> str:
    ranked = [(key, value) for key, value in counts.items() if key != "U" and value > 0]
    if ranked:
        return sorted(ranked, key=lambda item: (-item[1], item[0]))[0][0]
    return "U"


def _render_waveform_image(edf_path: Path, lead_map: dict[str, str], leaf: pd.DataFrame, beat_orders: list[int], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    reader = open_recording(edf_path)
    selected = leaf[leaf["beat_order"].isin(beat_orders)].head(16)
    if selected.empty:
        raise ValueError("bucket contains no beats")
    pre_ms = 320
    post_ms = 480
    rows = len(lead_map)
    fig, axes = plt.subplots(rows, 1, figsize=(8.5, 2.5 * rows), squeeze=False)
    for row_index, (lead, prefix) in enumerate(center_names(lead_map).items()):
        column = selected.get(f"{prefix}_center_ms", selected["r_peak_ms"])
        centers = pd.to_numeric(column, errors="coerce").dropna().astype(float).tolist()
        if not centers:
            continue
        start_ms = int(max(0, min(centers) - pre_ms))
        end_ms = int(max(centers) + post_ms)
        window = reader.read_window(start_ms, end_ms, labels=[lead_map[lead]])[0]
        signal = _bandpass(window.values, window.fs_hz) if window.values.size else window.values
        strips: list[np.ndarray] = []
        pre_samples = int(round(pre_ms * window.fs_hz / 1000.0))
        post_samples = int(round(post_ms * window.fs_hz / 1000.0))
        for center in centers:
            local_center = int(round((center - start_ms) * window.fs_hz / 1000.0))
            strip_start = local_center - pre_samples
            strip_end = local_center + post_samples
            if strip_start < 0 or strip_end > signal.size or strip_end <= strip_start:
                continue
            strip = np.asarray(signal[strip_start:strip_end], dtype=float)
            strip = strip - float(np.nanmedian(strip))
            strips.append(strip)
        ax = axes[row_index][0]
        ax.axvline(0, color="#1f77b4", linewidth=1)
        ax.axvspan(-240, -80, color="#fde68a", alpha=0.25, linewidth=0)
        ax.axvspan(-40, 80, color="#fecaca", alpha=0.25, linewidth=0)
        if strips:
            matrix = np.stack(strips, axis=0)
            x = (np.arange(matrix.shape[1]) - pre_samples) * 1000.0 / float(window.fs_hz)
            for strip in matrix[:8]:
                ax.plot(x, strip, color="#9ca3af", linewidth=0.7, alpha=0.55)
            ax.plot(x, np.nanmedian(matrix, axis=0), color="#111827", linewidth=1.4)
        ax.set_title(f"{lead} n={len(strips)}")
        ax.set_xlim(-pre_ms, post_ms)
        ax.grid(True, linewidth=0.35, alpha=0.35)
    fig.suptitle(f"Leaf bucket waveform | {len(beat_orders)} beats")
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def _dominant_symbol(counts: dict[str, int]) -> str:
    if not counts:
        return "U"
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)
