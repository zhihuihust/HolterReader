"""No API or EDF: LocalRR RR partition and provenance checks."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import numpy as np


from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.leaf_resolution.beat_tools import LeafTools
from holter_reader.leaf_resolution.investigation import Investigation
from holter_reader.leaf_resolution.temporal_engine import TemporalEngine
from holter_reader.leaf_resolution.engine import LocalRREngine
from holter_reader.leaf_resolution.rr_evidence import exact_rr_partition, rr_evidence, time_window
from holter_reader.leaf_resolution.leaf_tools import (ReplayTrendProvider, assignment_evidence_gaps,
    compact_classification_evidence, escape_on_early_assignments, featuredb_quality_summary, gap_partition_context,
    low_tail_gaps_from_rr, missing_assignment_evidence, overview_consistency_flags,
    partition_overflow_templates, regular_timing_issues, stalled_bucket_id,
    review_large_overflow, TrendLeafTools)
from holter_reader.leaf_resolution.leaf_tools import chart_supports_rr_line, overview_supports_rr_line
from holter_reader.leaf_resolution.leaf_tools import resolve_trend_leaf
from holter_reader.leaf_resolution.leaf_tools import reconcile_peak_integrity_assignments
from holter_reader.leaf_resolution.leaf_tools import completion_status
from holter_reader.leaf_resolution.leaf_tools import screen_overflow_peak_quality
from holter_reader.leaf_resolution.peak_integrity import review_peak_integrity


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "beat_order": [1, 2, 3, 4, 5, 6],
        "r_timestamp": pd.date_range("2025-01-01 00:00:00", periods=6, freq="s"),
        "rr_prev_ms": [500, 520, 900, 920, 700, 710],
    })


class LocalRRTests(unittest.TestCase):
    def test_small_reviewed_u_does_not_block_case_but_stalled_large_bucket_does(self):
        buckets = {"large": LeafBucket("large", "timing_other", list(range(1, 901))),
                   "small": LeafBucket("small", "timing_unresolved", list(range(901, 1001)))}
        self.assertEqual(completion_status(
            [{"source": "local_resolution", "reason": "suspected_extra_r",
              "bucket_id": "small"}], buckets, 1000, 10), "resolved")
        self.assertEqual(completion_status(
            [{"source": "local_resolution", "reason": "no_progress",
              "bucket_id": "large"}], buckets, 1000, 0),
            "resolved_with_unresolved_evidence")
        self.assertEqual(completion_status([], buckets, 1000, 100),
                         "resolved_with_unresolved_evidence")

    def test_threshold_requires_inspection_and_full_chart_covers_all_members(self):
        rows = pd.DataFrame({
            "beat_order": list(range(1, 7)),
            "r_timestamp": pd.date_range("2025-01-01", periods=6, freq="min"),
            "rr_prev_ms": [400, 700, 410, 720, 420, 730],
        })
        tool = TrendLeafTools.__new__(TrendLeafTools)
        tool.leaf = rows
        tool.node = SimpleNamespace(node_id="leaf")
        tool.buckets = {"mixed": LeafBucket("mixed", "morphology_unreviewed", list(range(1, 7)))}
        tool.chart_by_bucket = {}
        tool.assignments = {}
        tool.candidate_group_by_order = {}
        tool.trend_splits = []
        tool._bucket_features = lambda orders: {"beat_count": len(orders)}
        tool._tool_path = lambda name: Path(name)
        tool._record_action = lambda *args, **kwargs: None
        tool.store = SimpleNamespace(write_json=lambda *args, **kwargs: {"artifact_id": "test"})
        args = {"bucket_id": "mixed", "threshold_ms": 550, "reason": "reviewed RR bands"}
        with self.assertRaisesRegex(ValueError, "inspect_rr"):
            tool._split_bucket_by_rr_evidence(args)
        tool.chart_by_bucket["mixed"] = {"start": rows.r_timestamp.iloc[0],
            "end": rows.r_timestamp.iloc[-1], "signature": "full",
            "payload": {"bucket_beat_count_in_window": 6, "peak_integrity": {}}}
        result = tool._split_bucket_by_rr_evidence(args)
        self.assertEqual(sorted(result["child_counts"].values()), [3, 3])
        self.assertEqual(sorted(order for bucket in tool.buckets.values()
                                for order in bucket.beat_orders), list(range(1, 7)))

    def test_rounded_chart_window_is_clipped_to_bucket_span(self):
        rows = pd.DataFrame({"beat_order": [1, 2],
                             "r_timestamp": pd.to_datetime([
                                 "2025-01-01 09:15:14", "2025-01-01 09:19:00"])})
        start, end = time_window(rows, [1, 2], {
            "start_time": "2025-01-01 09:15:00", "end_time": "2025-01-01 09:20:00"})
        self.assertEqual(start, rows.r_timestamp.iloc[0])
        self.assertEqual(end, rows.r_timestamp.iloc[-1])

    def test_local_exact_selection_can_keep_shorter_beats_elsewhere_in_large_bucket(self):
        rows = pd.DataFrame({
            "beat_order": list(range(1, 31)),
            "r_timestamp": pd.date_range("2025-01-01", periods=30, freq="min"),
            "rr_prev_ms": [420] * 15 + [800] * 14 + [480],
        })
        tool = TrendLeafTools.__new__(TrendLeafTools)
        tool.leaf = rows
        tool.buckets = {"mixed": LeafBucket("mixed", "morphology_unreviewed", list(range(1, 31)))}
        tool.node = SimpleNamespace(node_id="leaf")
        tool.chart_by_bucket = {"mixed": {
            "start": rows.r_timestamp.iloc[28], "end": rows.r_timestamp.iloc[-1],
            "signature": "local", "payload": {"bucket_beat_count_in_window": 2},
        }}
        tool.assignments = {}
        tool.candidate_group_by_order = {}
        tool.trend_splits = []
        tool._bucket_features = lambda orders: {"beat_count": len(orders)}
        tool._tool_path = lambda name: Path(name)
        tool._record_action = lambda *args, **kwargs: None
        tool.store = SimpleNamespace(write_json=lambda *args, **kwargs: {"artifact_id": "test"})
        args = {"bucket_id": "mixed", "reason": "point below the local shared track"}
        with self.assertRaisesRegex(ValueError, "visible"):
            tool._split_bucket_by_rr_evidence({**args, "early_beat_orders": [1, 30]})
        result = tool._split_bucket_by_rr_evidence({**args, "early_beat_orders": [30]})
        early_id, remainder_id = result["child_bucket_ids"]
        self.assertEqual(tool.buckets[early_id].beat_orders, [30])
        self.assertEqual(tool.buckets[remainder_id].beat_orders, list(range(1, 30)))
        self.assertEqual(result["remaining_at_or_below_selected_max_rr_count"], 15)

    def test_overflow_quality_screen_removes_only_flagged_members(self):
        class FakeTools:
            def __init__(self):
                self.buckets = {
                    "normal": LeafBucket("normal", "N", [1, 2, 3]),
                    "rare": LeafBucket("rare", "morphology_overflow", [4, 5, 6])}
                self.buckets["normal"].symbol = "N"
                self.assignments = {order: {"symbol": "N"} for order in (1, 2, 3)}
                self.leaf = pd.DataFrame({"beat_order": list(range(1, 7))})
                self.edf_path = Path("unused.edf")
                self.lead_map = {"V1": "V1", "V5": "V5"}
                self.candidate_group_by_order = {}
            def _bucket_features(self, orders):
                return {"beat_count": len(orders)}
            def handle(self, name, args):
                self.assignments.update({order: {"symbol": "U"}
                                         for item in args["assignments"]
                                         for order in self.buckets[item["bucket_id"]].beat_orders})
                return {"ok": True, "artifact_id": "quality"}
        tools = FakeTools()
        trace = []
        with patch("holter_reader.leaf_resolution.leaf_tools.review_peak_integrity", return_value={
                "status": "screened", "assessed_count": 3,
                "suspected_extra_r_orders": [5]}):
            pending = screen_overflow_peak_quality(tools, ["rare"], trace, lambda: None)
        self.assertEqual(pending, ["rare"])
        self.assertEqual(tools.buckets["rare"].beat_orders, [4, 6])
        self.assertEqual(tools.buckets["rare__quality_u"].beat_orders, [5])
        self.assertEqual(tools.assignments[5]["symbol"], "U")
        self.assertEqual(sorted(order for bucket in tools.buckets.values()
                                for order in bucket.beat_orders), list(range(1, 7)))

    def test_featuredb_bucket_positions_fall_back_to_representative_sample(self):
        tools = object.__new__(TrendLeafTools)
        tools.buckets = {"early": LeafBucket("early", "early_timing_candidate", [101, 205, 309])}
        tools.featuredb_by_request = {
            json.dumps(["early", None], sort_keys=True): {"ok": True, "bucket_id": "early"}}
        with patch.object(LeafTools, "handle", side_effect=AssertionError("unexpected measurement")):
            result = tools.handle("get_bucket_featuredb", {"bucket_id": "early",
                                                          "beat_orders": [1, 2, 3]})
        self.assertTrue(result["ok"])
        self.assertTrue(result["reused"])
        self.assertEqual(result["selection_fallback"]["method"], "representative_sample")

    def test_peak_integrity_converts_only_suspect_bucket_to_u(self):
        buckets = {"suspect": LeafBucket("suspect", "early_timing_candidate", list(range(10))),
                   "good": LeafBucket("good", "early_timing_candidate", [10, 11])}
        charts = {"suspect": {"payload": {"peak_integrity":
            {"suspected_extra_r_orders": list(range(8))}}}}
        result, changed = reconcile_peak_integrity_assignments([
            {"bucket_id": "suspect", "symbol": "S", "reason": "short RR"},
            {"bucket_id": "good", "symbol": "V", "reason": "validated QRS"}],
            buckets, charts)
        self.assertEqual(changed, ["suspect"])
        self.assertEqual([(item["bucket_id"], item["symbol"]) for item in result],
                         [("suspect", "U"), ("good", "V")])

    def test_overflow_can_assign_good_bucket_then_close_rejected_peak_bucket(self):
        class FakeTools:
            def __init__(self):
                self.node = SimpleNamespace(node_id="leaf")
                self.leaf = pd.DataFrame({"beat_order": [1, 2], "rr_prev_ms": [1000, 600]})
                self.buckets = {bid: LeafBucket(bid, "morphology_unreviewed", [order])
                                for bid, order in (("good", 1), ("suspect", 2))}
                self.chart_by_bucket = {}
                self.assignments = {}
                self.trend_splits = []
            def expand_overflow_templates(self, parent_id):
                return {"child_bucket_ids": ["good", "suspect"]}
            def handle(self, name, args):
                if name == "get_bucket_rr_trend":
                    self.chart_by_bucket["suspect"] = {"signature": "chart",
                        "payload": {"gaps_at_least_30_ms": [], "gap_partition_context": [],
                                    "peak_integrity": {"status": "screened",
                                                       "suspected_extra_r_orders": [2]}}}
                    return {"ok": True, "image_path": "chart.png"}
                if name == "split_bucket_by_rr_evidence":
                    return {"ok": False, "error_code": "suspected_extra_r",
                            "error": "possible extra R"}
                if name == "assign_bucket_labels":
                    for item in args["assignments"]:
                        bid = item["bucket_id"]
                        self.buckets[bid].symbol = item["symbol"]
                        self.assignments[self.buckets[bid].beat_orders[0]] = item
                    return {"ok": True, "artifact_id": "assigned"}
                raise AssertionError(name)
        class Provider:
            def __init__(self):
                self.calls = 0
            def decide(self, **kwargs):
                self.calls += 1
                return [
                    {"action": "assign", "assignments": [
                        {"bucket_id": "good", "symbol": "N", "reason": "normal reference"}]},
                    {"action": "inspect_rr", "bucket_id": "suspect"},
                    {"action": "refine_bucket", "bucket_id": "suspect",
                     "threshold_ms": 985, "reason": "observed RR gap"},
                ][self.calls - 1]
        tools = FakeTools()
        provider = Provider()
        trace = []
        rounds = review_large_overflow(tools, provider, trace, lambda: None,
            rounds=0, max_rounds=10, parent_ids=["parent"])
        self.assertEqual((rounds, provider.calls), (3, 3))
        self.assertEqual(tools.buckets["good"].symbol, "N")
        self.assertEqual(tools.buckets["suspect"].symbol, "U")

    def test_peak_integrity_flags_a_weak_extra_detection_between_normal_beats(self):
        rows = pd.DataFrame({"beat_order": list(range(1, 42)),
            "r_peak_ms": [float(i * 1000) for i in range(41)],
            "rr_prev_ms": [1000.] * 41, "rr_next_ms": [1000.] * 41})
        rows.loc[20, ["r_peak_ms", "rr_prev_ms", "rr_next_ms"]] = [19600., 600., 400.]
        rows.loc[21, "rr_prev_ms"] = 400.
        class FakeReader:
            def __init__(self, path):
                pass
            def read_window(self, start_ms, end_ms, labels):
                signal = np.zeros(end_ms - start_ms + 1, dtype=float)
                for center, strength in ((19000, 10.), (19600, 1.), (20000, 10.)):
                    signal[center - start_ms] = strength
                return [SimpleNamespace(values=signal, fs_hz=1000.)]
        with patch("holter_reader.leaf_resolution.peak_integrity.EdfReader", FakeReader), \
             patch("holter_reader.leaf_resolution.peak_integrity._bandpass", lambda values, fs: values):
            result = review_peak_integrity(rows, [21],
                [int(x) for x in rows.beat_order if x != 21], Path("unused.edf"),
                {"V5": "a", "V1": "b", "aVR": "c"})
        self.assertEqual(result["suspected_extra_r_orders"], [21])

    def test_timing_commits_each_bucket_and_opens_chart_for_proposed_early_band(self):
        class EndAfterTiming(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            short_id, normal_id = "short", "normal"
            summaries = [
                {"bucket_id": normal_id, "beat_count": 100,
                 "rr_quantiles_ms": {"10": 900, "50": 1000, "90": 1100},
                 "low_rr_members": [], "low_tail_gaps_ms": [],
                 "max_consecutive_same_bucket_beats": 10,
                 "adjacent_to_dominant_template_fraction": 1.0},
                {"bucket_id": short_id, "beat_count": 10,
                 "rr_quantiles_ms": {"10": 500, "50": 550, "90": 600},
                 "low_rr_members": [], "low_tail_gaps_ms": [],
                 "context_reference_gap_ms": {"low_ms": 600, "high_ms": 900},
                 "max_consecutive_same_bucket_beats": 1,
                 "adjacent_to_dominant_template_fraction": 1.0},
            ]
            class FakeTools:
                def __init__(self):
                    self.leaf = frame().iloc[:2].copy()
                    self.buckets = {
                        normal_id: LeafBucket(normal_id, "timing_unresolved", [1]),
                        short_id: LeafBucket(short_id, "timing_unresolved", [2])}
                    self.chart_by_bucket = {}
                    self.candidate_group_by_order = {}
                    self.chart_calls = 0
                    self.trend_splits = []
                def agent_state(self):
                    return {"total_beats": 2}
                def handle(self, name, args):
                    if name == "get_leaf_rr_overview":
                        return {"ok": True, "buckets": summaries,
                                "image_path": str(root / "overview.png")}
                    if name == "get_bucket_rr_trend":
                        self.chart_calls += 1
                        self.chart_by_bucket[short_id] = {"start": pd.Timestamp("2025-01-01"),
                            "end": pd.Timestamp("2025-01-01 00:00:01"),
                            "payload": {"context_reference_gap_ms":
                                {"low_ms": 600, "high_ms": 900}, "low_rr_members": []}}
                        return {"ok": True, "image_path": str(root / "short.png")}
                    return {"ok": True}
            fake_tools = FakeTools()
            class Provider:
                usage_log = []
                def __init__(self):
                    self.seen = []
                    self.feedback = []
                def decide(self, *, state, **kwargs):
                    if state["phase"] == "classification":
                        raise EndAfterTiming()
                    bid = state["current_bucket"]["bucket_id"]
                    self.seen.append(bid)
                    self.feedback.append(state["last_feedback"])
                    return {"action": "timing_plan", "decisions": [{"bucket_id": bid,
                        "timing": "regular" if bid == normal_id else "early",
                        "rr_pattern": ("shared_track" if self.seen.count(short_id) == 2
                                       else "separate_short_points"),
                        "reason": "separated interleaved band"}]}
            provider = Provider()
            store = SimpleNamespace(root=root, node_path=lambda *args: root / "prompt.md")
            node = SimpleNamespace(node_id="leaf", start_time=pd.Timestamp("2025-01-01"),
                                   end_time=pd.Timestamp("2025-01-01 00:00:01"),
                                   memory=SimpleNamespace(regional_summary={}))
            with patch("holter_reader.leaf_resolution.leaf_tools.TrendLeafTools", return_value=fake_tools):
                with self.assertRaises(EndAfterTiming):
                    resolve_trend_leaf(node, frame(), store, provider,
                                    edf_path=root / "unused.edf", max_rounds=8)
            self.assertEqual(provider.seen, [normal_id, short_id, short_id, short_id])
            self.assertIn("If the target follows the shared track, use regular.", provider.feedback[-1])
            self.assertEqual(fake_tools.chart_calls, 1)
            self.assertEqual(fake_tools.buckets[short_id].candidate_group, "early_timing_candidate")

    def test_visual_shared_track_can_override_template_rr_gap(self):
        flags = [{"kind": "short_interleaved_band"}]
        chart = {"payload": {"context_reference_gap_ms": {"low_ms": 500, "high_ms": 800}}}
        self.assertTrue(regular_timing_issues(flags, chart))
        self.assertTrue(regular_timing_issues(flags, None, shared_track=True))
        self.assertEqual(regular_timing_issues(flags, chart, shared_track=True), [])

    def test_overflow_expansion_keeps_each_source_beat_once(self):
        profiles = [{"template_id": 13, "beat_orders": [1, 2, 3, 4]},
                    {"template_id": 14, "beat_orders": [5, 6, 7]},
                    {"template_id": 15, "beat_orders": [8, 9]},
                    {"template_id": 16, "beat_orders": [10]}]
        exposed, remainder = partition_overflow_templates(profiles, list(range(1, 11)),
                                                          max_remainder_beats=3)
        self.assertEqual([(tid, len(orders)) for tid, orders in exposed], [(13, 4), (14, 3)])
        self.assertEqual(remainder, [8, 9, 10])
        all_exposed, no_remainder = partition_overflow_templates(
            profiles, list(range(1, 11)), max_remainder_beats=0)
        self.assertEqual(len(all_exposed), 4)
        self.assertEqual(no_remainder, [])
        with self.assertRaisesRegex(ValueError, "cover every parent beat"):
            partition_overflow_templates(profiles[:-1], list(range(1, 11)),
                                         max_remainder_beats=3)

    def test_large_overflow_reviews_children_in_small_batches(self):
        tool = TrendLeafTools.__new__(TrendLeafTools)
        tool.node = SimpleNamespace(node_id="leaf")
        tool.leaf = pd.DataFrame({"beat_order": list(range(1, 11)),
                                  "rr_prev_ms": [900] * 10})
        tool.template_profiles = {
            tid: {"template_id": tid, "beat_orders": orders}
            for tid, orders in [(13, [1, 2, 3, 4]), (14, [5, 6, 7]),
                                (15, [8, 9]), (16, [10])]}
        tool.buckets = {"leaf__local_rr_morph_overflow": LeafBucket(
            "leaf__local_rr_morph_overflow", "timing_unresolved", list(range(1, 11)))}
        tool.candidate_group_by_order = {}
        tool.assignments = {}
        tool.chart_by_bucket = {}
        tool.trend_splits = []
        tool.overview_seen = True
        tool._bucket_features = lambda orders: {"beat_count": len(orders)}
        tool._tool_path = lambda name: Path(name)
        tool._record_action = lambda *args, **kwargs: None
        tool.store = SimpleNamespace(write_json=lambda *args, **kwargs: {"artifact_id": "test"})
        # Use the same overflow branch with a small engineering remainder limit.
        original_expand = tool.expand_overflow_templates
        tool.expand_overflow_templates = lambda bid: original_expand(bid, max_remainder_beats=3)
        class Provider:
            def __init__(self):
                self.batch_sizes = []
            def decide(self, *, state, **kwargs):
                ids = [item["bucket_id"] for item in state["current_batch"]]
                self.batch_sizes.append(len(ids))
                return {"action": "assign", "assignments": [
                    {"bucket_id": bid, "symbol": "N", "reason": "test evidence"} for bid in ids]}
        provider = Provider()
        rounds = review_large_overflow(tool, provider, [], lambda: None,
            rounds=0, max_rounds=8, parent_ids=["leaf__local_rr_morph_overflow"], batch_size=2)
        self.assertEqual((rounds, provider.batch_sizes), (2, [2, 1]))
        self.assertEqual(len(tool.assignments), 10)
        self.assertEqual(len({order for bucket in tool.buckets.values()
                              for order in bucket.beat_orders}), 10)

    def test_repeated_featuredb_calls_keep_latest_bucket_evidence(self):
        compact = compact_classification_evidence({
            "first": {"ok": True, "bucket_id": "b", "measured_member_count": 8},
            "failed": {"ok": False, "bucket_id": "b", "error": "sample failed"},
            "second": {"ok": True, "bucket_id": "b", "measured_member_count": 15},
        })
        self.assertEqual(compact["b"]["measured_member_count"], 15)

    def test_overview_gap_supports_rr_line_without_extra_bucket_chart(self):
        overview = {"low_tail_gaps_ms": [{"low_ms": 545, "high_ms": 670}]}
        self.assertTrue(overview_supports_rr_line(overview, 607.5))
        self.assertFalse(overview_supports_rr_line(overview, 700))

    def test_bucket_chart_rejects_line_through_continuous_acceleration(self):
        chart = {"payload": {"rr_quantiles_ms": {"50": 790},
            "gaps_at_least_30_ms": [{"low_ms": 945, "high_ms": 1270},
                                     {"low_ms": 320, "high_ms": 575}]}}
        self.assertFalse(chart_supports_rr_line(chart, 600))
        self.assertTrue(chart_supports_rr_line(chart, 447.5))

    def test_overflow_gap_above_median_splits_eight_early_and_two_late(self):
        values = [565, 580, 590, 620, 625, 660, 745, 820, 1150, 1455]
        rows = pd.DataFrame({"beat_order": list(range(1, 11)),
                             "r_timestamp": pd.date_range("2025-01-01", periods=10, freq="s"),
                             "rr_prev_ms": values})
        with tempfile.TemporaryDirectory() as directory:
            chart_payload = rr_evidence(rows, list(range(1, 11)),
                rows["r_timestamp"].iloc[0], rows["r_timestamp"].iloc[-1],
                Path(directory) / "template16.png")
            self.assertEqual(chart_payload["rr_quantiles_ms"]["50"], 642.5)
            self.assertTrue(chart_supports_rr_line({"payload": chart_payload}, 985))
            tool = TrendLeafTools.__new__(TrendLeafTools)
            tool.leaf = rows
            tool.node = SimpleNamespace(node_id="leaf")
            tool.buckets = {"template16": LeafBucket("template16", "timing_unresolved",
                                                      list(range(1, 11)))}
            tool.chart_by_bucket = {"template16": {"start": rows["r_timestamp"].iloc[0],
                "end": rows["r_timestamp"].iloc[-1], "signature": "chart16",
                "payload": chart_payload}}
            tool.assignments = {}
            tool.candidate_group_by_order = {}
            tool.trend_splits = []
            tool._bucket_features = lambda orders: {"beat_count": len(orders)}
            tool._tool_path = lambda name: Path(name)
            tool._record_action = lambda *args, **kwargs: None
            tool.store = SimpleNamespace(write_json=lambda *args, **kwargs: {"artifact_id": "test"})
            chart_payload["peak_integrity"] = {"suspected_extra_r_orders": list(range(1, 9))}
            rejected = tool.handle("split_bucket_by_rr_evidence", {"bucket_id": "template16",
                "threshold_ms": 985, "reason": "numeric RR gap alone"})
            self.assertEqual(rejected.get("error_code"), "suspected_extra_r")
            self.assertEqual(len(tool.buckets), 1)
            chart_payload.pop("peak_integrity")
            split = tool._split_bucket_by_rr_evidence({"bucket_id": "template16",
                "threshold_ms": 985, "reason": "observed 820–1150 ms gap"})
            self.assertEqual(sorted(split["child_counts"].values()), [2, 8])
            self.assertEqual(sorted(order for bucket in tool.buckets.values()
                                    for order in bucket.beat_orders), list(range(1, 11)))

    def test_all_beat_chart_supports_target_reference_boundary_without_internal_gap(self):
        # The target has no empty internal RR interval >= 30 ms. Its central
        # band still lies below the contemporaneous dominant template.
        target = list(range(500, 1001, 10))
        reference = [1100] * 60
        values = [v for pair in zip(target, reference) for v in pair] + reference[len(target):]
        rows = pd.DataFrame({"beat_order": list(range(1, len(values) + 1)),
                             "r_timestamp": pd.date_range("2025-01-01", periods=len(values), freq="s"),
                             "rr_prev_ms": values})
        target_orders = list(range(1, 103, 2))
        reference_orders = [order for order in rows["beat_order"] if order not in target_orders]
        with tempfile.TemporaryDirectory() as directory:
            result = rr_evidence(rows, target_orders, rows["r_timestamp"].iloc[0],
                                 rows["r_timestamp"].iloc[-1], Path(directory) / "all.png",
                                 reference_orders=reference_orders)
        self.assertEqual(result["plotted_beat_count"], len(rows))
        self.assertEqual(result["reference_beat_count_in_window"], 60)
        self.assertFalse(result["gaps_at_least_30_ms"])
        self.assertTrue(chart_supports_rr_line({"payload": result}, 1000))
        self.assertFalse(chart_supports_rr_line({"payload": result}, 900))
        self.assertEqual(result["context_reference_gap_ms"]["low_ms"], 950)

    def test_overlapping_reference_bands_do_not_support_context_line(self):
        rows = pd.DataFrame({"beat_order": list(range(1, 27)),
                             "r_timestamp": pd.date_range("2025-01-01", periods=26, freq="s"),
                             "rr_prev_ms": [900, 920] * 13})
        with tempfile.TemporaryDirectory() as directory:
            result = rr_evidence(rows, list(range(1, 14)),
                                 rows["r_timestamp"].iloc[0], rows["r_timestamp"].iloc[-1],
                                 Path(directory) / "overlap.png", reference_orders=list(range(14, 27)))
        self.assertIsNone(result["context_reference_gap_ms"])
        self.assertFalse(chart_supports_rr_line({"payload": result}, 910))

    def test_isolated_short_template_is_flagged_even_if_other_templates_intervene(self):
        flags = overview_consistency_flags([
            {"bucket_id": "dominant", "beat_count": 3146,
             "rr_quantiles_ms": {"10": 800, "90": 950}, "low_rr_members": []},
            {"bucket_id": "isolated", "beat_count": 174,
             "rr_quantiles_ms": {"10": 470, "90": 490},
             "max_consecutive_same_bucket_beats": 1,
             "adjacent_to_dominant_template_fraction": .529,
             "low_rr_members": []},
        ])
        self.assertTrue(any(item["kind"] == "short_interleaved_template"
                            and item["bucket_id"] == "isolated" for item in flags))

    def test_suspect_wide_qrs_is_not_usable_width_evidence(self):
        members = [{"beat_order": 9, "leads": {
            "V5": {"QRS": {"QRSDuration": 224}, "boundary_quality": {"status": "suspect"}},
            "V1": {"QRS": {"QRSDuration": 58}, "boundary_quality": {"status": "usable"}}}}]
        summary = featuredb_quality_summary(members)
        self.assertEqual(summary["usable_wide_lead_measurements"], 0)
        self.assertEqual(summary["suspect_wide_lead_measurements"], 1)
        self.assertEqual(summary["members_with_suspect_wide_measurements"], [9])

    def test_large_u_requires_rr_and_featuredb_review(self):
        buckets = {"large": LeafBucket("large", "timing_unresolved", list(range(30)))}
        assignments = [{"bucket_id": "large", "symbol": "U"}]
        self.assertEqual(len(assignment_evidence_gaps(assignments, buckets, {}, {})), 1)
        self.assertEqual(assignment_evidence_gaps(assignments, buckets,
            {"one": {"ok": True, "bucket_id": "large"}}, {"large": {}}), [])

    def test_missing_u_evidence_does_not_block_other_bucket_assignments(self):
        buckets = {"normal": LeafBucket("normal", "N", list(range(100))),
                   "uncertain": LeafBucket("uncertain", "timing_unresolved", list(range(100, 130)))}
        assignments = [{"bucket_id": "normal", "symbol": "N"},
                       {"bucket_id": "uncertain", "symbol": "U"}]
        self.assertEqual(missing_assignment_evidence(assignments, buckets, {}, {}),
                         {"uncertain": ["RR chart", "FeatureDB"]})

    def test_no_progress_is_confined_to_one_attempted_bucket(self):
        buckets = {"large": LeafBucket("large", "N", list(range(4000))),
                   "small": LeafBucket("small", "timing_unresolved", list(range(4000, 4010)))}
        self.assertEqual(stalled_bucket_id(["large", "small"], buckets,
                                           {"action": "inspect_rr", "bucket_id": "small"}),
                         "small")
        self.assertEqual(stalled_bucket_id(["large", "small"], buckets, None), "small")

    def test_minor_low_rr_tail_is_logged_but_does_not_veto_regular_majority(self):
        summaries = [
            {"bucket_id": "reference", "beat_count": 5000,
             "rr_quantiles_ms": {"10": 800, "50": 900}, "low_rr_members": [],
             "low_tail_gaps_ms": []},
            {"bucket_id": "large", "beat_count": 3953,
             "rr_quantiles_ms": {"10": 696, "50": 790}, "low_rr_members": [],
             "low_tail_gaps_ms": [{"low_ms": 535, "high_ms": 585,
                                   "gap_ms": 50, "count_below": 8}]},
            {"bucket_id": "small", "beat_count": 100,
             "rr_quantiles_ms": {"10": 696, "50": 790}, "low_rr_members": [],
             "low_tail_gaps_ms": [{"low_ms": 535, "high_ms": 585,
                                   "gap_ms": 50, "count_below": 8}]},
        ]
        flags = overview_consistency_flags(summaries)
        large = [flag for flag in flags if flag["bucket_id"] == "large"]
        small = [flag for flag in flags if flag["bucket_id"] == "small"]
        self.assertEqual(large[0]["affected_count"], 8)
        self.assertTrue(large[0]["minor_tail"])
        self.assertEqual(regular_timing_issues(large, None), [])
        self.assertFalse(small[0]["minor_tail"])
        self.assertTrue(regular_timing_issues(small, None))

    def test_short_band_overlap_uses_all_bucket_members_before_veto(self):
        summaries = [
            {"bucket_id": "reference", "beat_count": 5000,
             "rr_quantiles_ms": {"10": 800, "50": 900}, "low_rr_members": [],
             "low_tail_gaps_ms": []},
            {"bucket_id": "isolated", "beat_count": 100,
             "rr_quantiles_ms": {"10": 400, "90": 450}, "low_rr_members": [],
             "low_tail_gaps_ms": [], "max_consecutive_same_bucket_beats": 1,
             "adjacent_to_dominant_template_fraction": .5},
            {"bucket_id": "large", "beat_count": 4000,
             "rr_quantiles_ms": {"10": 700, "50": 800},
             "low_rr_members": [{"beat_order": 1, "rr_prev_ms": 420},
                                {"beat_order": 2, "rr_prev_ms": 420}],
             "low_tail_gaps_ms": []},
        ]
        rows = pd.DataFrame({"beat_order": list(range(1, 4001)),
                             "rr_prev_ms": [420] * 8 + [800] * 3992})
        flags = overview_consistency_flags(summaries, rows,
                                            {"large": list(range(1, 4001))})
        large = [flag for flag in flags if flag["bucket_id"] == "large"]
        self.assertEqual(large[0]["affected_count"], 8)
        self.assertTrue(large[0]["minor_overlap"])
        self.assertEqual(regular_timing_issues(large, None), [])

    def test_low_tail_reports_inner_and_outer_gaps(self):
        values = [480] * 6 + [500] * 7 + [565] * 8 + [610] * 8 + [665] * 8 + [890] * 400
        gaps = low_tail_gaps_from_rr(values)
        self.assertTrue(any(g["low_ms"] == 500 and g["high_ms"] == 565 for g in gaps))
        self.assertTrue(any(g["low_ms"] == 610 and g["high_ms"] == 665 for g in gaps))

    def test_low_tail_detects_bimodal_valley_with_sparse_bridge_beats(self):
        # 15% premature sub-band with sparse bridge beats in the 540-620ms valley
        values = [490] * 60 + [510] * 90 + [555, 575, 595, 615] + [850] * 800
        gaps = low_tail_gaps_from_rr(values)
        self.assertTrue(any(530 <= g["midpoint_ms"] <= 600 and g["count_below"] >= 140 for g in gaps))

    def test_gap_context_preserves_short_rr_couplet(self):
        rows = pd.DataFrame({"beat_order": [1, 2, 3, 4, 5],
                             "rr_prev_ms": [900, 490, 580, 910, 920]})
        inner, outer = gap_partition_context(rows, [1, 2, 3, 4, 5], [
            {"midpoint_ms": 535}, {"midpoint_ms": 650}])
        self.assertEqual((inner["selected_count"], inner["multi_beat_run_count"]), (1, 0))
        self.assertEqual((outer["selected_count"], outer["multi_beat_run_count"]), (2, 1))
        self.assertEqual(outer["example_runs"][0]["beat_orders"], [2, 3])

    def test_staged_replay_checks_node_count_and_phase(self):
        live = SimpleNamespace(usage_log=[], decide=lambda **kwargs: {"action": "assign"})
        trace = {"schema": "holter_reader_trend_trace_v1", "node_id": "leaf",
                 "bucket_state": {"total_beats": 2},
                 "trace": [{"source": "llm", "phase": "timing", "action": {"action": "timing_plan"}},
                           {"source": "llm", "phase": "classification", "action": {"action": "budget_stop"}}]}
        replay = ReplayTrendProvider(live, trace, node_id="leaf", beat_count=2)
        self.assertEqual(replay.decide(instructions="", state={"node_id": "leaf", "phase": "timing"}),
                         {"action": "timing_plan"})
        self.assertEqual(replay.replayed_decision_count, 1)
        self.assertEqual(replay.decide(instructions="", state={"node_id": "leaf", "phase": "classification"}),
                         {"action": "assign"})
        with self.assertRaises(ValueError):
            ReplayTrendProvider(live, trace, node_id="leaf", beat_count=3)

    def test_replay_rejects_a_different_timing_bucket(self):
        live = SimpleNamespace(usage_log=[], decide=lambda **kwargs: {})
        trace = {"schema": "holter_reader_trend_trace_v1", "node_id": "leaf",
                 "bucket_state": {"total_beats": 2},
                 "trace": [{"source": "llm", "phase": "timing", "bucket_id": "old",
                            "action": {"action": "inspect", "bucket_id": "old"}}]}
        replay = ReplayTrendProvider(live, trace, node_id="leaf", beat_count=2)
        with self.assertRaisesRegex(RuntimeError, "timing bucket differs"):
            replay.decide(instructions="", state={"phase": "timing", "node_id": "leaf",
                                                   "current_bucket": {"bucket_id": "new"}})

    def test_escape_symbols_are_rejected_for_early_timing_buckets(self):
        buckets = {
            "early": LeafBucket("early", "early_timing_candidate", [1]),
            "late": LeafBucket("late", "timing_unresolved", [2]),
        }
        self.assertEqual(escape_on_early_assignments([
            {"bucket_id": "early", "symbol": "Se"},
            {"bucket_id": "late", "symbol": "Ve"}], buckets), ["early"])
        self.assertEqual(escape_on_early_assignments([
            {"bucket_id": "early", "symbol": "S"}], buckets), [])

    def test_chart_conflicts_are_reported_together_without_assigning_early(self):
        buckets = [
            {"bucket_id": "main", "beat_count": 187,
             "rr_quantiles_ms": {"10": 700, "90": 900},
             "low_rr_members": [{"beat_order": 4, "rr_prev_ms": 470},
                                {"beat_order": 8, "rr_prev_ms": 475}]},
            {"bucket_id": "short", "beat_count": 98,
             "rr_quantiles_ms": {"10": 465, "90": 480},
             "max_consecutive_same_bucket_beats": 1,
             "adjacent_to_dominant_template_fraction": 1.0,
             "low_rr_members": []},
        ]
        flags = overview_consistency_flags(buckets)
        self.assertEqual({(f["kind"], f["bucket_id"]) for f in flags}, {
            ("short_interleaved_template", "short"),
            ("low_rr_members_overlap_interleaved_band", "main"),
        })
        self.assertEqual(flags[1]["overlap_beat_orders"], [4, 8])

    def test_evidence_uses_full_membership_and_draws_chart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rr.png"
            result = rr_evidence(frame(), [1, 2, 3, 4], pd.Timestamp("2025-01-01 00:00:00"),
                                 pd.Timestamp("2025-01-01 00:00:03"), path)
            self.assertTrue(path.is_file())
            self.assertEqual(result["bucket_beat_count_in_window"], 4)
            self.assertTrue(any(item["low_ms"] == 520 and item["high_ms"] == 900
                                for item in result["gaps_at_least_30_ms"]))
            self.assertTrue(any(item["suggested_threshold_ms"] == 710
                                and item["gap_id"] == "rr_gap_01"
                                for item in result["gaps_at_least_30_ms"]))

    def test_rr_tail_outer_boundary_is_presented_first(self):
        frame_ = pd.DataFrame({
            "beat_order": list(range(1, 33)),
            "r_timestamp": pd.date_range("2025-01-01", periods=32, freq="s"),
            "rr_prev_ms": [445, 610, 695, 700] + [840] * 28,
        })
        with tempfile.TemporaryDirectory() as directory:
            result = rr_evidence(frame_, list(range(1, 33)),
                                 frame_["r_timestamp"].iloc[0],
                                 frame_["r_timestamp"].iloc[-1],
                                 Path(directory) / "rr.png")
        first = result["gaps_at_least_30_ms"][0]
        self.assertEqual((first["low_ms"], first["high_ms"]), (610, 695))
        self.assertEqual(result["preferred_low_tail_gap_id"], first["gap_id"])

    def test_exact_local_split_keeps_outside_members(self):
        split = exact_rr_partition(frame(), [1, 2, 3, 4, 5, 6],
                                   pd.Timestamp("2025-01-01 00:00:00"),
                                   pd.Timestamp("2025-01-01 00:00:03"), 700)
        self.assertEqual(split["short"], [1, 2])
        self.assertEqual(split["long"], [3, 4])
        self.assertEqual(split["other"], [5, 6])
        with self.assertRaisesRegex(ValueError, "gap"):
            exact_rr_partition(frame(), [1, 2, 3, 4],
                               pd.Timestamp("2025-01-01 00:00:00"),
                               pd.Timestamp("2025-01-01 00:00:03"), 510)
        real_tail = frame().iloc[:4].copy()
        real_tail["rr_prev_ms"] = [445, 610, 695, 700]
        with self.assertRaisesRegex(ValueError, "gap 5.0 ms"):
            exact_rr_partition(real_tail, [1, 2, 3, 4],
                               pd.Timestamp("2025-01-01 00:00:00"),
                               pd.Timestamp("2025-01-01 00:00:03"), 700)
        self.assertEqual(exact_rr_partition(real_tail, [1, 2, 3, 4],
                         pd.Timestamp("2025-01-01 00:00:00"),
                         pd.Timestamp("2025-01-01 00:00:03"), 652.5)["short"], [1, 2])

    def test_initial_partition_ignores_legacy_early_classes(self):
        e = LocalRREngine.__new__(LocalRREngine)
        e.focus = SimpleNamespace(label="窦性主导节律")
        e.orders = {1, 2, 3, 4}
        e.node = SimpleNamespace(node_id="leaf")
        e._leaf_rows_by_order = {int(row.beat_order): row._asdict()
                                  for row in frame().iloc[:4].itertuples(index=False)}
        e.backend = SimpleNamespace(
            template_id_by_order={1: 10, 2: 10, 3: 10, 4: 20},
            rr_class_raw_by_order={1: "early", 2: "early", 3: "N", 4: "N"},
            candidate_group_by_order={}, buckets={},
            _bucket_features=lambda orders: {"beat_count": len(orders)},
            _bucket_summary=lambda bucket: bucket.to_dict(),
        )
        e.store = SimpleNamespace(write_json=lambda *a, **k: {"artifact_id": "artifact"})
        result = e._partition_template_rr_candidates({"ok": True})
        self.assertTrue(result["partition_is_disjoint"])
        self.assertEqual(sorted(len(b.beat_orders) for b in e.backend.buckets.values()), [1, 3])
        self.assertTrue(all(b.candidate_group == "timing_unresolved" for b in e.backend.buckets.values()))

    def test_initial_partition_retains_template_rr_vote_as_routing_only(self):
        e = LocalRREngine.__new__(LocalRREngine)
        e.focus = SimpleNamespace(label="窦性主导节律")
        e.orders = {1, 2, 3, 4}
        e.node = SimpleNamespace(node_id="leaf")
        e._leaf_rows_by_order = {int(row.beat_order): row._asdict()
                                 for row in frame().iloc[:4].itertuples(index=False)}
        e.backend = SimpleNamespace(
            template_id_by_order={1: 10, 2: 10, 3: 10, 4: 20},
            template_profiles={10: {"rr_votes": {"N": 2, "early": 1}},
                               20: {"rr_votes": {"early": 1}}},
            candidate_group_by_order={1: "N", 2: "N", 3: "N", 4: "early"},
            buckets={}, _bucket_features=lambda orders: {"beat_count": len(orders)},
            _bucket_summary=lambda bucket: bucket.to_dict())
        e.store = SimpleNamespace(write_json=lambda *a, **k: {"artifact_id": "artifact"})
        result = e._partition_template_rr_candidates({"ok": True})
        self.assertTrue(result["partition_is_disjoint"])
        by_template = {b.features["template_id"]: b for b in e.backend.buckets.values()}
        self.assertEqual(by_template["10"].candidate_group, "N")
        self.assertEqual(by_template["10"].features["template_rr_votes"], {"N": 2, "early": 1})
        self.assertEqual(by_template["10"].beat_orders, [1, 2, 3])
        self.assertEqual(by_template["20"].candidate_group, "early")

    def test_split_requires_matching_chart_evidence(self):
        e = LocalRREngine.__new__(LocalRREngine)
        e.mode = "agent"
        e.node = SimpleNamespace(node_id="leaf")
        e.backend = SimpleNamespace(
            leaf=frame(), buckets={"b": LeafBucket("b", "timing_unresolved", [1, 2, 3, 4, 5, 6],
                                                   {"template_id": "10"})},
            assignments={}, _bucket_features=lambda orders: {"beat_count": len(orders)},
        )
        inv = Investigation("b", {"risk_level": "high", "flags": []})
        inv.status = "awaiting_reassessment"
        inv.tool_history = [{"observation_id": "obs_rr", "tool": "get_bucket_rr_trend"}]
        e.investigations = {"b": inv}
        e._evidence_applies = lambda refs, target: True
        e._record_observation = lambda *a, **k: "obs_split"
        e._measure_bucket_profiles = lambda: []
        e._refresh_investigation = lambda bid: None
        e._add_question = lambda *a, **k: None
        e.targets = {"bucket:b": {"id": "b"}}
        e.bucket_feature_summaries = {"b": {}}
        e._bucket_feature_signatures = {"b": ()}
        e.evidence_scope = {"b": {}}
        e._question_keys = {"candidate:bucket:b": "q1"}
        e.questions = {"q1": {"status": "open"}}
        e._leaf_rows_by_order = {int(row.beat_order): row._asdict()
                                  for row in frame().itertuples(index=False)}
        start, end = "2025-01-01 00:00:00", "2025-01-01 00:00:03"
        e.observations = {"obs_rr": {"tool": "get_bucket_rr_trend", "target_ref": "bucket:b",
            "result": {"start_time": start, "end_time": end,
                       "bucket_membership_hash": hashlib.sha256(json.dumps([1, 2, 3, 4, 5, 6]).encode()).hexdigest(),
                       "gaps_at_least_30_ms": [{"gap_id": "rr_gap_01", "low_ms": 520,
                                                  "high_ms": 900}]}}}
        action = {"bucket_id": "b", "criterion": {"type": "rr_prev_ms_threshold",
            "gap_id": "rr_gap_01", "start_time": start, "end_time": end},
            "reason": "Numerical RR gap and stable local context",
            "evidence_refs": ["obs_rr"]}
        bad = {**action, "criterion": {**action["criterion"], "end_time": "2025-01-01 00:00:04"}}
        self.assertFalse(e._split_bucket(bad)["ok"])
        result = e._split_bucket(action)
        self.assertTrue(result["ok"])
        self.assertEqual(result["threshold_ms"], 710)
        self.assertEqual(result["child_counts"], [2, 2, 2])
        self.assertEqual(inv.reassessments[-1]["judgment"], action["reason"])
        self.assertEqual({b.candidate_group for b in e.backend.buckets.values()},
                         {"early", "N", "timing_unresolved"})
        self.assertTrue(all(b.features.get("refinement", {}).get("role")
                            for b in e.backend.buckets.values()))

    def test_low_tail_cannot_be_closed_by_majority_label(self):
        e = LocalRREngine.__new__(LocalRREngine)
        e.mode = "agent"
        inv = Investigation("b", {"risk_level": "high", "flags": [{"code": "rr_low_tail_gap"}]})
        inv.tool_history = [{"tool": "get_bucket_rr_trend", "ok": True}]
        e.investigations = {"b": inv}
        self.assertTrue(e._unresolved_low_tail("b", "N"))
        self.assertTrue(e._unresolved_low_tail("b", "S"))
        self.assertFalse(e._unresolved_low_tail("b", "U"))
        self.assertFalse(e._unresolved_low_tail("missing", "N"))

    def test_small_bucket_context_accepts_dataframe_rows(self):
        e = LocalRREngine.__new__(LocalRREngine)
        source = frame().assign(rr_next_ms=[520, 900, 920, 700, 710, 800],
                                rr_base_ms=[800] * 6)
        e._leaf_rows_by_order = {int(row.beat_order): row
                                 for _, row in source.iterrows()}
        context = e._small_bucket_rr_context([2])
        self.assertEqual(context[0]["prematurity_ratio"], 0.65)
        self.assertEqual(context[0]["rr_next_ms"], 900)
        self.assertAlmostEqual(context[0]["rr_pair_to_two_baselines_ratio"], 0.887, places=3)
        self.assertEqual([item["beat_order"] for item in context[0]["neighbor_rr_prev_ms"]],
                         [1, 2, 3, 4])

    def test_long_child_auto_pr_noise_does_not_force_another_tool(self):
        e = LocalRREngine.__new__(LocalRREngine)
        e.mode = "agent"
        e.backend = SimpleNamespace(buckets={"b": LeafBucket("b", "N", list(range(30)),
            features={"refinement": {"role": "long"}})})
        e.investigations = {"b": Investigation("b", {"flags": []})}
        e.evidence_scope = {"b": {"member_featuredb": {
            "disagreement_codes": ["member_pr_heterogeneity"]},
            "all_member_rhythm": {"local_short_long_fraction": 0.0,
                                  "local_rr_pair_count": 30,
                                  "template_id_counts": {"1": 30}}}}
        with patch.object(TemporalEngine, "_whole_bucket_scope_issue", return_value="blocked"):
            self.assertEqual(e._whole_bucket_scope_issue("b"), "")
            e.evidence_scope["b"]["member_featuredb"]["disagreement_codes"] = ["member_qrs_heterogeneity"]
            self.assertEqual(e._whole_bucket_scope_issue("b"), "blocked")


if __name__ == "__main__":
    unittest.main()
