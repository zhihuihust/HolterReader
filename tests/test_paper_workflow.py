from __future__ import annotations

import unittest

import pandas as pd

from holter_reader.preprocessing.beat_stats import analyze_beats
from holter_reader.exploration.ate_agent import mark_quality_limited_branches
from holter_reader.reporting.structured_report import generate_structured_report


class PaperWorkflowTests(unittest.TestCase):
    def test_gap_keeps_coverage_in_tree_and_does_not_become_a_pause(self):
        base = pd.Timestamp("2025-01-01")
        gap_start, gap_end = base + pd.Timedelta(seconds=2), base + pd.Timedelta(seconds=10)
        times = pd.DatetimeIndex([base, base + pd.Timedelta(seconds=1),
                                 gap_end, gap_end + pd.Timedelta(seconds=1)])
        tree = {"dataset_summary": {"end_time": str(times[-1])}, "nodes": [
            {"node_id": "gap", "node_type": "leaf", "mode": "leaf_resolution", "state": "open",
             "start_time": str(gap_start), "end_time": str(gap_end), "memory": {"regional_summary": {}}},
        ]}
        limitations = mark_quality_limited_branches(tree, times)
        self.assertEqual(tree["nodes"][0]["mode"], "quality_limited")
        self.assertEqual(limitations[0]["node_id"], "gap")
        beats = pd.DataFrame({"timestamp": times, "final_symbol": ["Af"] * 4})
        beats["rr_seconds"] = beats["timestamp"].diff().dt.total_seconds()
        _, events = analyze_beats(beats, quality_gaps=[(gap_start, gap_end)])
        self.assertTrue(events["pauses"].empty)
        self.assertEqual(len(events["af_afl"]), 2)

    def test_af_finding_survives_failed_offset_and_keeps_root_event_references(self):
        finding_id = "atrial_fibrillation"
        candidates = {"candidates": [{"id": finding_id, "name": "房颤"}], "label_distribution": {"Af": 30}}
        verification = {"verifications": {finding_id: {"status": "failed", "checked_items": [
            {"check_id": "af_onset", "passed": True, "strip_ids": ["strip_af_onset_001"]},
            {"check_id": "af_offset", "passed": False, "strip_ids": ["strip_af_offset_001"]},
        ]}}}
        calls = []

        def model(context, *_):
            calls.append(context)
            return {"findings": [{"finding_id": finding_id, "conclusion": "房颤", "text": "房颤共1阵。",
                "evidence_refs": ["statistics:root:atrial_fibrillation", "event:root:af_afl:1"]}]}

        report = generate_structured_report(candidates, {"af_afl": {"event_count": 1}}, verification,
            root_id="root", root_summary="", sources=[{"kind": "af_afl", "event_id": 1,
                "start_time": "2025-01-01 01:00:00", "end_time": "2025-01-01 01:01:00"}],
            limitations=[], model="test", base_url="", api_key_env="", llm_callable=model)
        self.assertEqual(len(calls), 1)
        self.assertTrue(report["findings"][0]["needs_human_review"])
        self.assertEqual(report["display_strips"][finding_id], ["strip_af_onset_001"])
        self.assertEqual(len(report["findings"][0]["temporal_evidence"]), 1)


if __name__ == "__main__":
    unittest.main()
