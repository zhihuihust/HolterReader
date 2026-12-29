from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from holter_reader.leaf_resolution.event_state import LeafResolutionState
from holter_reader.leaf_resolution.rr_evidence import time_window
from holter_reader.exploration.ate_agent import _apply_decision, validate_node_decision
from holter_reader.exploration.ate_llm import OpenAICompatibleATEProvider
from holter_reader.workspace.het import NodeMemory
from holter_reader.exploration.ate_agent import ContextualATEProvider, mark_quality_limited_branches
from holter_reader.aggregation.reconciliation import _child_boundary_candidates, _review_child_boundary


class HolterReaderWorkflowTests(unittest.TestCase):
    def test_ate_budget_terminates_with_one_total_interaction(self):
        node = SimpleNamespace(node_id="root", start_time=pd.Timestamp("2025-01-01"),
                               end_time=pd.Timestamp("2025-01-01 00:05:00"))
        class Handler:
            def __init__(self, node):
                self.node = node
            def handle(self, *_):
                return {"ok": True}
        handler = Handler(node)
        provider = OpenAICompatibleATEProvider.__new__(OpenAICompatibleATEProvider)
        provider.max_interaction_rounds = 1
        provider.model, provider.temperature, provider.top_p = "test", 0.6, 0.95
        provider.base_url, provider.thinking = "", "disabled"
        calls = []
        provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kwargs: calls.append(kwargs) or object())))
        message = SimpleNamespace(tool_calls=[], content="{}", model_dump=lambda **_: {"content": "{}"})
        with patch("holter_reader.exploration.ate_llm._message_from_stream", return_value=message), \
             patch("holter_reader.exploration.ate_llm._image_data_url", return_value="data:image/png;base64,AA=="):
            response = provider.run_ate_node(image_path=Path("unused.png"), prompt="",
                                               tool_handler=handler.handle)
        self.assertEqual(len(calls), 1)
        self.assertEqual(response["decision"], "TERMINATE")
        normalized = validate_node_decision(response, node, None)
        node.memory = NodeMemory.empty()
        _apply_decision(node, normalized)
        self.assertEqual(node.mode, "budget_limited")
        self.assertEqual(node.memory.regional_summary["regional_rhythm_label"], "")

    def test_zero_rr_terminates_and_preserves_limitation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nodes").mkdir()
            node = SimpleNamespace(node_id="root", start_time=pd.Timestamp("2025-01-01"),
                end_time=pd.Timestamp("2025-01-01 00:05:00"), memory=NodeMemory.empty())
            node.memory.observations.append({"rr_summary": {"rr_count": 0},
                                     "sqi_summary": {"valid_beat_count": 0}})
            store = SimpleNamespace(root=root, node_path=lambda *parts: root / "context.json",
                                    register=lambda *_args, **_kwargs: {})
            class Handler:
                def __init__(self, node, store):
                    self.node, self.store = node, store
                def handle(self, *_):
                    return {}
            handler = Handler(node, store)
            response = ContextualATEProvider(SimpleNamespace()).run_ate_node(
                image_path=root / "unused.png", prompt="", tool_handler=handler.handle)
            self.assertEqual(response["decision"], "TERMINATE")
            tree = {"dataset_summary": {"end_time": str(node.end_time)},
                    "nodes": [{"node_id": "root", "node_type": "leaf", "mode": "quality_limited",
                               "state": "uncertain", "decision": "TERMINATE",
                               "decision_reason": response["decision_reason"],
                               "start_time": str(node.start_time), "end_time": str(node.end_time),
                               "memory": node.memory.to_dict()}]}
            limitations = mark_quality_limited_branches(tree, pd.DatetimeIndex([]))
            self.assertEqual(len(limitations), 1)
            self.assertEqual(limitations[0]["observation_count"], 1)

    def test_leaf_candidate_requires_final_label_and_artifact(self):
        node = SimpleNamespace(start_time=pd.Timestamp("2025-01-01"),
            end_time=pd.Timestamp("2025-01-01 00:05:00"), memory=NodeMemory.empty())
        ledger = LeafResolutionState(node)
        ledger.observe("get_bucket_featuredb", "artifact-1")
        ledger.update({"regional_summary": "局部房颤候选", "event_updates": [{
            "event_id": "af-1", "kind": "af_afl", "start_time": "2025-01-01 00:01:00",
            "end_time": "2025-01-01 00:02:00", "status": "confirmed",
            "evidence_refs": ["artifact-1"], "reason": "RR 与形态均支持"}]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "beats.csv"
            pd.DataFrame({"timestamp": ["2025-01-01 00:01:30"],
                          "final_symbol": ["Af"]}).to_csv(path, index=False)
            self.assertEqual(ledger.finalize(path)["event_candidates"][0]["status"], "confirmed")
            pd.DataFrame({"timestamp": ["2025-01-01 00:01:30"],
                          "final_symbol": ["N"]}).to_csv(path, index=False)
            other = LeafResolutionState(node)
            other.observe("get_bucket_featuredb", "artifact-1")
            other.update({"event_updates": [ledger.candidates["af-1"]]})
            self.assertEqual(other.finalize(path)["event_candidates"][0]["status"], "candidate")

    def test_model_time_suffixes_preserve_naive_chart_times_and_evidence(self):
        node = SimpleNamespace(start_time=pd.Timestamp("2025-01-03 03:28:00"),
            end_time=pd.Timestamp("2025-01-03 03:45:00"), memory=NodeMemory.empty())
        ledger = LeafResolutionState(node)
        ledger.observe("get_bucket_featuredb", "feature")
        event = {"event_id": "one", "kind": "atrial", "status": "confirmed",
                 "start_time": "2025-01-03T03:29:00.123+08:00",
                 "end_time": "2025-01-03T03:30:00Z", "evidence_refs": ["feature"]}
        ledger.update({"event_updates": [event]})
        for invalid in ["not-a-date", "NaT", "2025-01-03T03:46:00Z", "2025-01-03T03:28:00Z"]:
            ledger.update({"event_updates": [{"event_id": "one", "end_time": invalid}]})
        self.assertEqual(ledger.candidates["one"]["start_time"], "2025-01-03T03:29:00.123000")
        self.assertEqual(ledger.candidates["one"]["end_time"], "2025-01-03T03:30:00")
        rows = pd.DataFrame({"beat_order": [1, 2], "r_timestamp": [node.start_time, node.end_time]})
        self.assertEqual(time_window(rows, [1, 2], event),
                         (pd.Timestamp("2025-01-03 03:29:00.123"), pd.Timestamp("2025-01-03 03:30:00")))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "beats.csv"
            pd.DataFrame({"timestamp": ["2025-01-03 03:29:00.122", "2025-01-03 03:29:00.123+08:00"],
                          "final_symbol": ["N", "S"]}).to_csv(path, index=False)
            self.assertEqual(ledger.finalize(path)["event_candidates"][0]["status"], "confirmed")

    def test_aware_node_converts_utc_and_accepts_local_end_time(self):
        node = SimpleNamespace(start_time=pd.Timestamp("2025-01-03 03:28:00+08:00"),
            end_time=pd.Timestamp("2025-01-03 03:45:00+08:00"), memory=NodeMemory.empty())
        ledger = LeafResolutionState(node)
        ledger.update({"event_updates": [{"event_id": "one", "kind": "atrial",
            "start_time": "2025-01-02T19:29:00Z", "end_time": "2025-01-03 03:30:00"}]})
        self.assertEqual(ledger.candidates["one"]["start_time"], "2025-01-03T03:29:00+08:00")
        self.assertEqual(ledger.candidates["one"]["end_time"], "2025-01-03T03:30:00+08:00")

    def test_aggregation_selects_child_events_before_parent_event_exists(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = {}
            for name, start, end in (("left", "2025-01-01 00:00:00", "2025-01-01 00:05:00"),
                                     ("right", "2025-01-01 00:05:01", "2025-01-01 00:10:00")):
                path = root / f"{name}.json"
                path.write_text(json.dumps({"events": [{"kind": "af_afl", "event_id": 1,
                    "start_time": start, "end_time": end}]}), encoding="utf-8")
                evidence[name] = {"sources_json": str(path)}
            candidates = _child_boundary_candidates(SimpleNamespace(children=["left", "right"]), evidence)
            self.assertEqual(len(candidates), 1)
            beats = pd.DataFrame({"timestamp": ["2025-01-01 00:05:00", "2025-01-01 00:05:01"],
                                  "final_symbol": ["Af", "Af"]})
            review = _review_child_boundary({"candidate_id": candidates[0]["candidate_id"],
                                             "operation": "merge"}, candidates, beats)
            self.assertEqual(review["status"], "validated_for_parent_reconstruction")


if __name__ == "__main__":
    unittest.main()
