"""Scripted adaptive review with synthetic beats, real RR tools and file outputs."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from holter_reader.leaf_resolution import resolver as leaf
from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.workspace.het import NodeMemory
from holter_reader.workspace.repository import DataRepository


def assign(**labels):
    return {"action": "assign", "assignments": [
        {"bucket_id": bid, "symbol": symbol, "reason": "reviewed evidence"}
        for bid, symbol in labels.items()]}


def inspect(bid, **window):
    return {"action": "inspect_rr", "bucket_id": bid, **window}


def measure(bid):
    return {"action": "measure", "bucket_id": bid}


def early(bid, **selection):
    return {"action": "split_early" if selection else "confirm_early", "bucket_id": bid,
            "rr_pattern": "separate_short_points", "reason": "points below the local track", **selection}


def run_leaf(root, groups, actions, *, origin="V"):
    """Only template extraction, FeatureDB and the Agent require stand-ins."""
    values = [rr for group in groups.values() for rr in group]
    times = pd.date_range("2025-01-01", periods=len(values), freq="s")
    frame = pd.DataFrame({"beat_order": range(len(values)), "r_timestamp": times,
                          "rr_prev_ms": values, "valid": True})
    node = SimpleNamespace(node_id="leaf", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    store = DataRepository(root, root / "unused.csv")
    states, images = [], []

    class OfflineTools(leaf.AdaptiveLeafTools):
        def _build_morphology_templates(self):
            return {"ok": True}

        def _build_morphology_buckets(self):
            start = 0
            for bid, beats in groups.items():
                orders = list(range(start, start + len(beats)))
                method = {"overflow": "local_rr_morphology_overflow", "pool": "overflow"}.get(bid, "local_rr_morphology_only")
                self.buckets[bid] = LeafBucket(bid, "morphology_unreviewed", orders,
                                                features={"bucket_method": method})
                start += len(beats)
            return {"ok": True}

        def handle(self, tool_name, args):
            if tool_name == "get_bucket_featuredb":
                return {"ok": True, "artifact_id": "features", "origin_resolution_if_early": origin,
                        "member_width_summary": {"per_lead": {"V5": {"median_ms": 101}}},
                        "normal_morphology_similarity": {"status": "measured",
                            "members": [{"min_lead_correlation": 0.97}]},
                        "interpretation_limit": "limited template support"}
            return super().handle(tool_name, args)

        def expand_overflow_templates(self, bucket_id):
            if bucket_id == "pool":
                self.template_profiles = {i: {"template_id": i, "beat_orders": [i]} for i in (0, 1)}
                return super().expand_overflow_templates(bucket_id)
            return {"ok": True, "child_bucket_ids": []}

    def decide(*, instructions, state, image_path):
        states.append(state)
        images.append(image_path)
        assert not {b["id"] for b in state["pending"]} & {b["id"] for b in state["resolved"]}
        return actions[len(states) - 1]

    with patch.object(leaf, "AdaptiveLeafTools", OfflineTools):
        result = leaf.resolve_leaf(node, frame, store, SimpleNamespace(decide=decide),
                                          edf_path=None, max_rounds=len(actions))
    trace = json.loads(Path(result["state_path"]).read_text())["trace"]
    return SimpleNamespace(node=node, states=states, images=images, result=result,
        rounds=[entry for entry in trace if entry["source"] == "llm"],
        metrics=json.loads(Path(result["metrics_path"]).read_text()),
        ledger=json.loads(Path(node.memory.provenance["leaf_resolution_state"]).read_text()),
        beats=pd.read_csv(result["outputs"]["leaf_beats_csv"]))


def test_split_early_limits_size_and_tracks_depth_on_both_children(tmp_path):
    small = "mixed__early_1"
    rest = "mixed__remaining_1"
    tail = rest + "__remaining_2"
    run = run_leaf(tmp_path, {"mixed": [450] * 3 + [600] + [800] * 4}, [
        inspect("mixed"), early("mixed", threshold_ms=500),
        inspect(small), early(small, threshold_ms=400),
        inspect(rest), early(rest, threshold_ms=700),
        inspect(tail), early(tail, threshold_ms=750),
        assign(**{small: "U", rest + "__early_2": "U", tail: "N"})])

    for index, bid, depth, allowed in [(1, "mixed", 0, True), (3, small, 1, False),
                                       (5, rest, 0, True), (7, tail, 0, True)]:
        item = next(row for row in run.states[index]["pending"] if row["id"] == bid)
        assert item["features"]["split_depth"] == depth
        assert ("split_early" in item["status"]["next_actions"]) == allowed
        if not allowed:
            assert "split_early depth/size limit" in run.rounds[index]["error"]
            assert "measure or assign" in run.rounds[index]["error"]
    assert {row["id"]: row["features"]["split_depth"] for row in run.states[6]["pending"]} == {
        small: 1, rest + "__early_2": 1, tail: 0}


def test_overview_precedes_assignment_and_gates_material_groups(tmp_path):
    groups = {"mixed": [410] * 5 + [660] * 3 + [800] * 92, "overflow": [800] * 20}
    run = run_leaf(tmp_path, groups, [
        assign(mixed="N", overflow="U"), assign(mixed="U", overflow="N"),
        inspect("mixed"), {"action": "expand", "bucket_id": "overflow"},
        assign(mixed="N", overflow="U")])
    first = run.states[0]
    assert first["resolved"] == []
    assert Path(run.images[0]).is_file() and "overview" in run.images[0]
    mixed, overflow = first["pending"]
    assert mixed["rr_overview"]["rr_quantiles_ms"]["50"] == 800
    assert mixed["rr_overview"]["low_rr_members_truncated"]
    assert mixed["status"]["timing_flags"] == ["within_bucket_low_tail_gap"]
    assert mixed["status"]["next_actions"] == ["inspect_rr"]
    assert overflow["status"]["needs_expand"] and overflow["status"]["next_actions"] == ["expand"]
    for entry in run.rounds[:2]:
        assert not entry["accepted"] and len(entry["rejected"]) == 2
        assert "inspect_rr required" in entry["feedback"]
        assert "expand(bucket_id='overflow')" in entry["feedback"]
    assert not run.states[-1]["pending"][1]["status"]["needs_expand"]
    assert run.metrics["completion"] == "all_buckets_resolved"


def test_expansion_replaces_overflow_and_budget_stop_records_remaining_child(tmp_path):
    run = run_leaf(tmp_path, {"pool": [800, 800]}, [
        assign(pool="N"), {"action": "expand", "bucket_id": "pool"},
        assign(pool__template_0000="N"), {"action": "budget_stop"}])
    assert "expand" in run.rounds[0]["feedback"]
    assert [b["id"] for b in run.states[2]["pending"]] == ["pool__template_0000", "pool__template_0001"]
    assert run.metrics["completion"] == "token_limit" and run.metrics["stalled_bucket_count"] == 0
    assert run.result["unresolved_questions"] == ["pool__template_0001: token_limit"]


def test_rejected_claim_stays_in_trace_even_for_partial_success(tmp_path):
    claim = {"regional_summary": "888 PVCs", "event_updates": [{
        "event_id": "bad", "kind": "ventricular", "status": "confirmed",
        "start_time": "2025-01-01", "end_time": "2025-01-01 00:00:01"}]}
    run = run_leaf(tmp_path, {"a": [800] * 5, "b": [800] * 5}, [
        {**assign(a="V", b="N"), **claim}, {}, {**assign(a="N"), "regional_summary": "confirmed V"}])
    assert run.rounds[0]["action"]["regional_summary"] == "888 PVCs"
    assert run.rounds[0]["accepted"] == assign(b="N")["assignments"]
    assert run.states[1]["resolved"] == [{"id": "b", "label": "N"}]
    assert run.states[1]["resolution"]["regional_summary"] == ""
    assert run.rounds[1]["rejected"] and "Missing action" in run.states[2]["feedback"]
    assert run.ledger["event_candidates"] == []
    assert run.ledger["committed_label_counts"] == {
        "N": 10, "S": 0, "V": 0, "Af": 0, "AFL": 0, "Se": 0, "Ve": 0, "U": 0}
    summary = run.node.memory.regional_summary["rhythm_description"]
    assert summary == run.ledger["regional_summary"] and "N=10" in summary
    assert "888 PVCs" not in json.dumps(run.ledger) and "confirmed V" not in summary


@pytest.mark.parametrize("scope", ["full", "inspected_window", "narrower_window"])
def test_line_split_uses_only_the_visible_region_on_large_buckets(tmp_path, scope):
    window = {"start_time": "2025-01-01 00:00:20", "end_time": "2025-01-01 00:01:18"}
    chart_window = window if scope == "inspected_window" else {}
    split_window = window if scope == "narrower_window" else {}
    run = run_leaf(tmp_path, {"mixed": [450, 800] * 60}, [
        inspect("mixed", **chart_window), measure("mixed"),
        early("mixed", threshold_ms=600, **split_window), measure("mixed__early_1"),
        assign(mixed__early_1="V", mixed__remaining_1="N")])
    chart = run.states[1]["pending"][0]["chart"]
    assert chart["bucket_beat_count_in_window"] > 48 and chart["visible_members"] == []
    assert len(chart["low_rr_members"]) == 24
    assert chart["time_segments"] and chart["gaps_at_least_30_ms"]
    assert {"start_time", "end_time", "reference_rr_quantiles_ms", "context_reference_gap_ms",
            "rr_quantiles_ms", "low_tail_gaps_ms", "peak_integrity"} <= chart.keys()
    candidate, remainder = run.states[3]["pending"]
    assert candidate["status"]["has_early_timing"] and "measure" in candidate["status"]["next_actions"]
    assert not remainder["status"]["has_early_timing"]
    for child in (candidate, remainder):
        assert child["chart"] is None and child["featuredb"] is None
    expected = range(0, 120, 2) if scope == "full" else range(20, 79, 2)
    assert run.beats.loc[run.beats.final_symbol == "V", "beat_order"].tolist() == list(expected)
    assert (run.beats.final_symbol == "N").sum() == 120 - len(expected)
    assert run.result["summary"]["completion"] == "all_buckets_resolved"


@pytest.mark.parametrize("origin,choice", [
    ("U", "U"),
    ({"symbol": "U", "reason": "suspect fused boundaries"}, "S"),
    ("S", "S"),
])
def test_nonventricular_featuredb_blocks_v_but_permits_agent_choice(tmp_path, origin, choice):
    run = run_leaf(tmp_path, {"a": [480] * 6}, [
        inspect("a"), early("a"), assign(a="S"), measure("a"), assign(a="V"), assign(a=choice)],
        origin=origin)
    assert "call measure(bucket_id='a')" in run.rounds[2]["feedback"]
    item = run.states[4]["pending"][0]
    symbol = origin["symbol"] if isinstance(origin, dict) else origin
    assert item["status"]["featuredb_origin"] == symbol
    assert "assign(N|S|U)" in item["status"]["next_actions"]
    assert item["featuredb"]["origin_resolution_if_early"] == origin
    assert item["featuredb"]["member_width_summary"]["per_lead"]["V5"]["median_ms"] == 101
    assert item["featuredb"]["normal_morphology_similarity"]["status"] == "measured"
    conflict = run.rounds[4]["feedback"]
    assert f"FeatureDB origin_resolution_if_early is {symbol}" in conflict
    assert ("suspect fused boundaries" if isinstance(origin, dict) else "limited template support") in conflict
    assert "assign U" in conflict and run.ledger["committed_label_counts"]["V"] == 0
    assert run.ledger["committed_label_counts"][choice] == 6
    assert run.metrics["completion"] == "all_buckets_resolved"


def test_ventricular_featuredb_blocks_s(tmp_path):
    run = run_leaf(tmp_path, {"a": [480] * 6}, [
        inspect("a"), early("a"), measure("a"), assign(a="S"), assign(a="V")],
        origin={"symbol": "V", "reason": "consistent wide morphology"})
    assert "assign(N|V|U)" in run.states[3]["pending"][0]["status"]["next_actions"]
    assert "FeatureDB origin_resolution_if_early is V" in run.rounds[3]["error"]
    assert run.ledger["committed_label_counts"]["V"] == 6


def test_reused_full_chart_is_rejected_and_only_stalls_its_bucket(tmp_path):
    repeat = {**inspect("a"), "regional_summary": "no new evidence"}
    run = run_leaf(tmp_path, {"a": [800] * 6, "b": [800] * 5}, [
        inspect("a"), repeat, repeat, repeat, assign(b="N")])
    actions = run.states[1]["pending"][0]["status"]["next_actions"]
    assert "inspect_rr" not in actions
    assert {"confirm_early", "split_early", "measure", "assign(N|U)"} <= set(actions)
    for entry in run.rounds[1:4]:
        assert entry["rejected"] and "this exact RR chart was already inspected" in entry["error"]
    assert run.states[1]["resolution"] == run.states[3]["resolution"]
    assert "Warning" in run.states[3]["feedback"]
    assert run.result["unresolved_questions"] == ["a: stalled_bucket"]
    assert run.beats.final_symbol.tolist() == ["U"] * 6 + ["N"] * 5


def test_narrower_chart_is_fresh_evidence_and_can_be_widened(tmp_path):
    local = inspect("a", end_time="2025-01-01 00:00:03")
    run = run_leaf(tmp_path, {"a": [800] * 6}, [
        inspect("a"), inspect("a"), inspect("a"), local, local, assign(a="N")])
    assert not run.rounds[3]["rejected"]
    item = run.states[4]["pending"][0]
    assert item["chart"]["bucket_beat_count_in_window"] == 4
    assert "inspect_rr" in item["status"]["next_actions"]
    assert "confirm_early" not in item["status"]["next_actions"]
    assert run.rounds[4]["rejected"] and "Warning" not in run.rounds[4]["feedback"]
    assert run.metrics["completion"] == "all_buckets_resolved"


def test_compact_pending_keeps_focus_and_batch_validates_all_buckets(tmp_path):
    groups = {f"b{i}": [800] * i for i in range(1, 17)}
    groups.update({f"small{i}": [800] for i in range(103)})
    batch = assign(**{bid: "N" for bid in groups})
    run = run_leaf(tmp_path, groups, [inspect("b2"), measure("b3"), assign(b1="S"), batch])
    for state in run.states:
        assert len(state["pending"]) == 30
        assert state["pending_total_count"] == len(groups)
        assert state["pending_hidden_count"] == len(groups) - 30
        assert sum("rr_overview" in item for item in state["pending"]) == 12
    first = run.states[0]["pending"]
    assert {item["beats"] for item in first if "features" in item} == set(range(5, 17))
    items = {item["id"]: item for item in run.states[-1]["pending"]}
    assert items["b2"]["status"]["has_chart"] and items["b3"]["status"]["has_featuredb"]
    compact = [item for item in run.states[-1]["pending"] if "rr_overview" not in item]
    assert len(compact) == 18 and compact[0]["rr_q50_ms"] == 800
    assert compact[0]["status"] == {"next_actions": ["inspect_rr", "assign(N|U)"]}
    assert "call inspect_rr" in run.rounds[2]["error"]
    assert run.rounds[3]["accepted"] == batch["assignments"]
    assert run.metrics["completion"] == "all_buckets_resolved"
    assert run.beats.final_symbol.eq("N").all()


def test_three_rejections_isolate_only_the_stalled_bucket(tmp_path):
    run = run_leaf(tmp_path, {"a": [800] * 4, "b": [800] * 5}, [
        assign(a="V"), assign(a="V"), assign(a="V"), assign(b="N")])
    assert "Warning" in run.states[2]["feedback"] and "call inspect_rr" in run.states[2]["feedback"]
    assert run.states[3]["resolved"] == [{"id": "a", "label": "U"}]
    assert [item["id"] for item in run.states[3]["pending"]] == ["b"]
    assert run.result["unresolved_questions"] == ["a: stalled_bucket"]
    assert run.beats.final_symbol.tolist() == ["U"] * 4 + ["N"] * 5
    assert run.beats.label_reason.iloc[0] == "Unresolved: repeated rejected action without new evidence"
    for outcome in (run.metrics, run.result["summary"]):
        assert outcome["termination"] == "resolved" and outcome["completion"] == "stalled_bucket"
        assert outcome["stalled_bucket_count"] == 1


def test_new_evidence_resets_rejections_and_escape_needs_chart_and_measurement(tmp_path):
    run = run_leaf(tmp_path, {"a": [900] * 4}, [
        assign(a="V"), assign(a="V"), inspect("a"), assign(a="V"),
        assign(a="Se"), measure("a"), assign(a="Se")])
    assert "Warning" not in run.rounds[3]["feedback"]
    assert "measure" in run.rounds[4]["feedback"]
    assert run.ledger["committed_label_counts"]["Se"] == 4
    assert run.metrics["completion"] == "all_buckets_resolved"
