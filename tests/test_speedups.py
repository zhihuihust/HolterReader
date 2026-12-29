"""Offline checks for prefix reuse, ordered Leaf batches and ATE first-turn evidence."""
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest


from holter_reader.leaf_resolution import resolver as leaf, af_resolver as af
from holter_reader.leaf_resolution.provider import LeafDecisionProvider, LeafTokenBudgetProvider
from holter_reader.exploration import ate_agent as agent, ate_llm as llm
from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.workspace.het import NodeMemory
from holter_reader.workspace.repository import DataRepository


def _chat(monkeypatch, replies, *, images=True):
    requests = []
    responses = iter(replies)

    def create(**kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        choice = NS(message=NS(content=next(responses)), finish_reason="stop")
        return NS(choices=[choice], usage=NS(prompt_tokens=100, completion_tokens=10, total_tokens=110,
                                             prompt_tokens_details=NS(cached_tokens=80)))

    client = NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kwargs: client))
    provider = LeafDecisionProvider(api_key="offline", model="offline", base_url="https://offline.invalid/v1", allow_image_upload=images,
                                   accept_first_json_action=True)
    return provider, requests


def test_provider_multiturn_prefix_cache_and_reflection(tmp_path, monkeypatch):
    first = '{"actions":[{"action":"inspect_rr","bucket_id":"x"}]}'
    second = '{"action":"assign"}'
    provider, calls = _chat(monkeypatch, [first, '{"actions":[', second, '{"action":"confirm_finalize"}'])
    paths = [tmp_path / f"{name}.png" for name in ("overview", "a", "b", "reflection")]
    for path in paths:
        path.write_bytes(path.name.encode())
    overview, a, b, reflection = map(str, paths)
    full = {"pending": ["x", "y"], "ate_rhythm": "窦性心律"}
    delta = {"phase": "adaptive", "round": 2}
    assert provider.decide(instructions="review", state=full, image_path=overview) == json.loads(first)
    prefix = json.dumps(provider._conversation)
    provider.decide(instructions="review", state=full, delta_state=delta, image_path=overview,
                    image_paths=[a, "", a, b])
    prefix2 = json.dumps(provider._conversation)
    provider.decide(instructions="reflect", state=full, delta_state={"phase": "reflection"},
                    image_paths=[reflection])
    initial, invalid, retry, final = calls
    assert [len(messages) for messages in calls] == [2, 4, 5, 6]
    assert initial[0] == {"role": "system", "content": "review"}
    assert json.loads(initial[1]["content"][0]["text"]) == full
    assert initial[1]["content"][1]["image_url"]["url"] == llm._image_data_url(paths[0])
    assert json.dumps(initial + [{"role": "assistant", "content": first}]) == prefix
    assert json.dumps(invalid[:3]) == prefix
    assert retry[:-1] == invalid and retry[-1]["role"] == "system"
    assert json.loads(invalid[-1]["content"][0]["text"]) == delta
    assert [part["image_url"]["url"] for part in invalid[-1]["content"][1:]] == [
        llm._image_data_url(p) for p in paths[1:3]]
    assert json.dumps(final[:5]) == prefix2
    assert final[:4] == invalid and final[4] == {"role": "assistant", "content": second}
    assert final[-1]["content"][0]["text"] == '[Phase Instructions]\nreflect\n\n{"phase": "reflection"}'
    assert final[-1]["content"][1]["image_url"]["url"] == llm._image_data_url(paths[-1])
    assert len(provider._conversation) == 7 and provider._system_prompt == "review"
    assert [row["conversation_turns"] for row in provider.usage_log] == [1, 1, 2, 3]
    assert all(row["cached_tokens"] == 80 for row in provider.usage_log)


def test_provider_reset_no_images_and_failed_exchange(monkeypatch):
    batch = '{"actions":[{"action":"overview"}]}'
    provider, calls = _chat(monkeypatch, [batch + " {}", "", "[]", "bad", batch], images=False)
    result = provider.decide(instructions="old", state={}, image_paths=["missing.png"])
    assert result == json.loads(batch)
    committed = deepcopy(provider._conversation)
    with pytest.raises(ValueError, match="3 attempts"):
        provider.decide(instructions="old", state={}, delta_state={"round": 2})
    assert provider._conversation == committed
    provider.decide(instructions="new", state={"full": True}, delta_state={}, reset_session=True,
                    image_path="missing.png")
    assert len(calls[-1]) == 2 and len(provider._conversation) == 3
    assert calls[-1][0]["content"].startswith("new\nWaveform uploads are disabled")
    assert json.loads(calls[-1][1]["content"]) == {"full": True}


def test_budget_provider_forwards_multiturn_kwargs():
    calls, usage = [], []

    def decide(**kwargs):
        calls.append(kwargs)
        usage.append({"prompt_tokens": 100, "total_tokens": 110})
        return {"action": "overview"}

    guard = LeafTokenBudgetProvider(NS(decide=decide, usage_log=usage), max_tokens=300, response_reserve=10)
    guard.decide(instructions="test", state={"full": "x" * 200}, image_paths=["a"], reset_session=True)
    delta = {"round": 2}
    guard.decide(instructions="test", state={"full": "x" * 10000}, image_paths=["b", "c"], delta_state=delta)
    assert calls[0]["reset_session"] and calls[1]["delta_state"] == delta
    assert calls[1]["image_paths"] == ["b", "c"]
    # A tiny new turn still has to pay for the previous 100 prompt tokens.
    assert guard.decide(instructions="test", state={}, delta_state={})["action"] == "budget_stop"
    assert len(calls) == 2
    # A reset should fit the remaining budget and replace the old prompt estimate.
    assert guard.decide(instructions="test", state={}, reset_session=True)["action"] == "overview"
    assert len(calls) == 3

    def legacy(*, instructions, state, image_path):
        return {"action": "overview", "image": image_path}

    replay = NS(decide=legacy, usage_log=[], actions=[{}], next_replay=0)
    guard = LeafTokenBudgetProvider(replay, max_tokens=1)
    assert guard.decide(instructions="test", state={}, image_paths=["b", "c"])["image"] == "c"


def _assign(**labels):
    return {"action": "assign", "assignments": [
        {"bucket_id": bid, "symbol": label, "reason": "reviewed"} for bid, label in labels.items()]}


def _act(name, bid, **kwargs):
    return {"action": name, "bucket_id": bid, **kwargs}


def _early(bid, **kwargs):
    return _act("split_early" if kwargs else "confirm_early", bid, rr_pattern="separate_short_points",
                reason="separate band below continuing track", **kwargs)


def _leaf(tmp_path, monkeypatch, groups, actions, *, prompt_tokens=()):
    """Exercise real chart rendering, membership changes, evidence gates and finalization."""
    values = [rr for group in groups.values() for rr in group]
    times = pd.date_range("2025-01-01", periods=len(values), freq="s")
    frame = pd.DataFrame({"beat_order": range(len(values)), "r_timestamp": times,
                          "rr_prev_ms": values, "valid": True})
    node = NS(node_id="leaf", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    store = DataRepository(tmp_path, tmp_path / "unused.csv")
    turns = []
    usage = []

    class OfflineTools(leaf.AdaptiveLeafTools):
        def _build_morphology_templates(self):
            self.template_profiles = {i: {"template_id": i, "beat_orders": [i]} for i in (0, 1)}
            return {"ok": True}

        def _build_morphology_buckets(self):
            start = 0
            for bid, group in groups.items():
                method = "overflow" if bid == "pool" else "local_rr_morphology_only"
                orders = list(range(start, start + len(group)))
                self.buckets[bid] = LeafBucket(bid, "morphology_unreviewed", orders,
                                                features={"bucket_method": method})
                start += len(group)
            return {"ok": True}

        def handle(self, name, args):
            if name == "get_bucket_featuredb":
                return {"ok": True, "artifact_id": "features", "origin_resolution_if_early": "V"}
            if name == "run_rr2d_af_filter":
                return {"ok": True, "windows": [], "events": []}
            return super().handle(name, args)

    def decide(**kwargs):
        turns.append(deepcopy(kwargs))
        if prompt_tokens:
            usage.append({"prompt_tokens": prompt_tokens[len(turns) - 1]})
        return actions[len(turns) - 1]

    monkeypatch.setattr(leaf, "AdaptiveLeafTools", OfflineTools)
    provider = NS(decide=decide, usage_log=usage)
    result = leaf.resolve_leaf(node, frame, store, provider, edf_path=None,
                                      max_rounds=len(actions))
    trace = json.loads(Path(result["state_path"]).read_text())["trace"]
    beats = pd.read_csv(result["outputs"]["leaf_beats_csv"])
    return NS(turns=turns, trace=trace, beats=beats, summary=result["summary"],
              rounds=[row for row in trace if row["source"] == "llm"])


@pytest.mark.parametrize("valid", [[True, False, True, False], [False] * 4])
def test_build_morphology_buckets_handles_invalid_beats(tmp_path, valid):
    times = pd.date_range("2025-01-01", periods=len(valid), freq="s")
    frame = pd.DataFrame({"beat_order": range(len(valid)), "r_timestamp": times,
                          "rr_prev_ms": 800, "valid": valid})
    node = NS(node_id="root_05_02_03_02_02", start_time=times[0], end_time=times[-1],
              memory=NodeMemory.empty())
    store = DataRepository(tmp_path, tmp_path / "unused.csv")
    tools = leaf.AdaptiveLeafTools(frame, store, node, edf_path=None)
    tools._build_morphology_templates()
    assert tools._build_morphology_buckets()["ok"]
    owned = [order for bucket in tools.buckets.values() for order in bucket.beat_orders]
    assert sorted(owned) == list(range(len(valid)))
    invalid = tools.buckets[f"{node.node_id}__local_rr_invalid_beats"]
    assert invalid.beat_orders == [i for i, passed in enumerate(valid) if not passed]
    assert invalid.candidate_group == "invalid_preprocess_beats"
    assert invalid.features["bucket_method"] == "invalid_preprocess_beats"
    assert invalid.features["review_required"] is False
    assert all(tools.candidate_group_by_order[i] == invalid.candidate_group for i in invalid.beat_orders)


@pytest.mark.parametrize("first_prompt", [45_000, 115_000])
def test_resolver_compacts_session_above_prompt_threshold(tmp_path, monkeypatch, first_prompt):
    run = _leaf(tmp_path, monkeypatch, {"a": [800] * 6, "b": [800] * 6}, [
        _act("inspect_rr", "a"), _assign(a="N"), _assign(b="N"),
    ], prompt_tokens=[first_prompt, 100, 100])
    first, second, third = run.turns
    assert second["reset_session"] is True and second["delta_state"] is None
    assert second["state"]["round"] == 2 and second["state"]["pending"]
    overview, chart = second["image_paths"]
    assert overview == first["image_path"] == second["image_path"]
    assert chart != overview
    assert not third["reset_session"] and third["delta_state"]["round"] == 3


def test_remaining_bucket_keeps_early_split_depth_and_caps_at_six(tmp_path, monkeypatch):
    groups = {"mixed": [400] * 5 + [500] * 5 + [600] * 5 + [740] * 5 + [800] * 90}
    for branch, threshold in (("remaining", 700), ("early", 450)):
        child = f"mixed__{branch}_1"
        grandchild = f"{child}__{branch}_2"
        run = _leaf(tmp_path / branch, monkeypatch, groups, [
            _act("inspect_rr", "mixed"), _early("mixed", threshold_ms=550),
            _act("inspect_rr", child), _early(child, threshold_ms=threshold),
            _act("inspect_rr", grandchild), _early(grandchild, threshold_ms=760),
        ])
        pending = {row["id"]: row for row in run.turns[-1]["state"]["pending"]}
        item = pending[grandchild]
        features = item["features"]
        assert features["split_depth"] == (0 if branch == "remaining" else 2)
        assert features["remaining_split_count"] == (2 if branch == "remaining" else 0)
        assert ("split_early" in item["status"]["next_actions"]) == (branch == "remaining")
        if branch == "early":
            assert "split_early depth/size limit" in run.rounds[-1]["error"]
        else:
            assert run.rounds[-1]["error"] is None
            early = pending[child + "__early_2"]["features"]
            assert (early["split_depth"], early["remaining_split_count"]) == (1, 1)
    assert leaf._can_split_early(100, 0, 5)
    assert not leaf._can_split_early(100, 0, 6)


def test_compact_reset_evicts_unreattached_pending_charts(tmp_path, monkeypatch):
    groups = {"a": [410] * 5 + [660] * 3 + [800] * 92, **{bid: [800] * 6 for bid in "bcde"}}
    run = _leaf(tmp_path, monkeypatch, groups, [
        _act("inspect_rr", "a"),
        {"actions": [_act("inspect_rr", bid) for bid in "bcde"]},
        _assign(a="N", b="N", c="N", d="N", e="N"),
        _act("inspect_rr", "a"), _assign(a="N"),
    ], prompt_tokens=[44_999, 45_000, 100, 100, 100])
    first, second, reset, _, last = run.turns
    assert not second["reset_session"]
    assert reset["reset_session"] and reset["delta_state"] is None
    assert reset["image_paths"][0] == first["image_path"]
    assert second["image_paths"][0] not in reset["image_paths"]
    assert len(set(reset["image_paths"])) == 5
    pending = {row["id"]: row for row in reset["state"]["pending"]}
    assert all(pending[bid]["status"]["has_chart"] for bid in "bcde")
    assert pending["a"]["status"]["has_chart"] is False and pending["a"]["chart"] is None
    assert pending["a"]["status"]["next_actions"] == ["inspect_rr"]
    assert "inspect_rr required" in run.rounds[2]["error"]
    assert last["image_paths"] == second["image_paths"]
    assert run.summary["completion"] == "all_buckets_resolved"


def test_af_resolver_instruction_allows_batching_all_af_cores(tmp_path, monkeypatch):
    ids = [f"AF_core_{i}" for i in range(7)]
    times = pd.date_range("2025-01-01", periods=14, freq="s")
    frame = pd.DataFrame({"beat_order": range(14), "r_timestamp": times,
                          "rr_prev_ms": 800, "valid": True})
    node = NS(node_id="leaf", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    store = DataRepository(tmp_path, tmp_path / "unused.csv")
    measured = []

    class OfflineAF(af.AFProtectedLeafTools):
        def _run_rr2d_af_filter(self):
            self.protected_af_orders = set(self.leaf.beat_order)
            return {"ok": True, "af_candidate_beat_count": len(self.leaf)}

        def _build_morphology_templates(self):
            return {"ok": True}

        def _classify_template_rr(self):
            return {"ok": True}

        def _cluster_leaf_buckets(self, args):
            for i, bid in enumerate(ids):
                orders = [2 * i, 2 * i + 1]
                self.buckets[bid] = LeafBucket(bid, "AF", orders, features={"bucket_method": "AF_core"})
                self.candidate_group_by_order.update(dict.fromkeys(orders, "AF"))
            return {"ok": True}

    def measure(self, bid, orders):
        measured.append(bid)
        return {"ok": True, "bucket_id": bid, "bucket_beat_count": 2, "measured_member_count": 2,
                "member_selection": "all", "members": [], "member_width_summary": {},
                "normal_reference_status": "unavailable", "normal_reference_width_summary": {},
                "interpretation_limit": ""}

    def decide(*, instructions, state):
        assert "ALL unmeasured AF bucket_ids" in instructions
        assert "single more_evidence call" in instructions
        assert state["pending_bucket_ids"] == ids
        if not state["featuredb_evidence"]:
            return {"action": "more_evidence", "bucket_ids": ids}
        assert set(state["featuredb_evidence"]) == set(ids)
        return _assign(**dict.fromkeys(ids, "Af"))

    monkeypatch.setattr(af, "AFProtectedLeafTools", OfflineAF)
    monkeypatch.setattr(af.LeafTools, "_get_bucket_featuredb", measure)
    decision = af.resolve_af_leaf(node, frame, store, NS(decide=decide), edf_path=None,
                               max_rounds=2, adaptive=True)
    assert measured == ids
    assert json.loads(Path(decision["metrics_path"]).read_text())["llm_rounds"] == 2
    assert decision["summary"]["completion"] == "all_buckets_resolved"
    assert pd.read_csv(decision["outputs"]["leaf_beats_csv"]).final_symbol.tolist() == ["Af"] * 14


@pytest.mark.parametrize("af_state", [False, True])
def test_comparison_aggregates_time_from_time_offset_ms(tmp_path, af_state):
    edf = tmp_path / "test.edf"
    edf.write_bytes(b" " * 168 + b"01.01.2523.59.59" + b" " * 72)
    truth = tmp_path / "truth.csv"
    truth.write_text("ID,Time Offset(ms),Beat Symbol\n001,125,N\n002,1234,Af\n", encoding="utf-8-sig")
    beats = tmp_path / "leaf_beats.csv"
    beats.write_text("beat_order,timestamp,final_symbol,bucket_id\n"
                     "1,2025-01-01 23:59:59.125,N,a\n2,2025-01-02 00:00:00.234,Af,b\n")
    state = tmp_path / ("af_state.json" if af_state else "live_trace.json")
    original = ({"schema": "holter_reader_leaf_af_state_v1", "actions": [{}, {}]} if af_state else
                {"schema": "holter_reader_leaf_trace_v1", "trace": [{}, {}]})
    state.write_text(json.dumps(original))
    trial = {"strategy": "resolver", "edf_path": str(edf),
             "updated_node": {"node_id": "leaf", "start_time": "2025-01-01 23:59:59",
                              "end_time": "2025-01-02 00:00:01"},
             "decision": {"state_path": str(state), "outputs": {"leaf_beats_csv": str(beats)}}}
    from holter_reader.evaluation.evaluate_leaf import evaluate
    (tmp_path / "trial_result.json").write_text(json.dumps(trial))
    result = evaluate(tmp_path, truth)
    assert result["round_count"] == result["correct_n"] == 2
    comparison = pd.read_csv(tmp_path / "truth_comparison.csv", dtype=str)
    assert comparison.truth_order.tolist() == ["001", "002"]
    assert comparison.time_diff_ms.astype(float).eq(0).all()
    assert json.loads(state.read_text()) == original
    assert "Time" not in pd.read_csv(truth).columns
    assert not (tmp_path / "truth_with_time.csv").exists()


def test_wide_qrs_non_n_like_u_origin_blocks_s_assignment():
    rule = {"symbol": "U", "fused_template_wide_leads": ["V5", "aVR"],
            "normal_reference_wide": False, "wide_template_contradicted": False,
            "width_counts": {"wide": 6, "narrow": 0}, "n_like_count": 0}
    item = {"id": "early", "status": {"has_early_timing": True, "has_featuredb": True,
                                      "featuredb_origin": "U"},
            "featuredb": {"origin_resolution_if_early": rule}}
    assert "whole-bucket S" in leaf._assignment_error(item, "S")
    for wide, narrow in ((3, 3), (1, 5)):
        rule["width_counts"] = {"wide": wide, "narrow": narrow}
        assert leaf._assignment_error(item, "S") is None


def test_resolver_batch_actions(tmp_path, monkeypatch):
    groups = {"pool": [800, 800], **{bid: [500] * 6 for bid in "abcde"}, "stable": [800] * 15}
    run = _leaf(tmp_path, monkeypatch, groups, [
        {"actions": [_act("expand", "pool"), *[_act("inspect_rr", bid) for bid in "abcde"],
                     _assign(stable="N")]},
        {"actions": [_act("inspect_rr", "e"), _early("e"), _early("e", threshold_ms=600),
                     _assign(e="N"), _assign(e="N"), _assign(e="N")]},
        {"actions": [_early("e"), _act("measure", "e"), _assign(e="V"),
                     _early("a"), _act("measure", "a"), _assign(b="N", c="N")]},
        _assign(a="V", d="N", stable="N", pool__template_0000="N", pool__template_0001="N"),
    ])
    first, second, third, last = run.turns
    assert first["delta_state"] is None and first["reset_session"]
    assert len(second["image_paths"]) == len(set(second["image_paths"])) == 5
    assert second["image_path"] == second["image_paths"][0]
    assert "overview" in second["image_paths"][-1]
    assert len([row for row in run.trace if row.get("tool") == "get_leaf_rr_overview"]) == 2
    delta = second["delta_state"]
    assert len(delta["action_results"]) == 6 and delta["action_results"][-1]["status"] == "skipped"
    assert "Dropped 1" in delta["feedback"] and "4 inspect_rr" in delta["feedback"]
    assert delta["pending_total_count"] == 8 and delta["pending_hidden_count"] == 0
    assert len(delta["pending_summary"]) == 8 and "pending" not in delta
    assert {item["id"] for item in delta["updated_details"]} == {
        "a", "b", "c", "d", "pool__template_0000", "pool__template_0001"}
    assert len(third["image_paths"]) == 1
    assert "View the newly generated RR chart in the next turn" in third["delta_state"]["feedback"]
    assert [r["status"] for r in run.rounds[1]["action_results"]] == ["ok"] + ["skipped"] * 5
    assert not run.rounds[1]["rejected"] and not run.rounds[1].get("isolated")
    assert third["delta_state"]["updated_details"][0]["chart"]["bucket_beat_count_in_window"] == 6
    assert all(r["status"] == "ok" for r in run.rounds[2]["action_results"])
    assert last["delta_state"]["newly_resolved"] == [
        {"id": "e", "label": "V"}, {"id": "b", "label": "N"}, {"id": "c", "label": "N"}]
    detail, = last["delta_state"]["updated_details"]
    assert detail["id"] == "a" and detail["featuredb"]["origin_resolution_if_early"] == "V"
    assert not last["image_paths"] and run.summary["completion"] == "all_buckets_resolved"
    assert run.beats.final_symbol.value_counts().to_dict() == {"N": 35, "V": 12}


def test_widening_chart_cannot_authorize_unseen_members(tmp_path, monkeypatch):
    run = _leaf(tmp_path, monkeypatch, {"a": [500] * 6}, [
        _act("inspect_rr", "a", end_time="2025-01-01 00:00:02"),
        {"actions": [_act("inspect_rr", "a"), _early("a")]},
        {"actions": [_early("a"), _act("measure", "a"), _assign(a="S")]},
        _assign(a="V"),
    ])
    assert "full bucket" in run.rounds[1]["error"]
    detail, = run.turns[2]["delta_state"]["updated_details"]
    assert detail["chart"]["bucket_beat_count_in_window"] == 6
    assert not detail["status"]["has_early_timing"]
    assert "FeatureDB origin_resolution_if_early is V" in run.rounds[2]["error"]
    assert run.beats.final_symbol.eq("V").all()


def test_single_refresh_and_reopened_delta(tmp_path, monkeypatch):
    run = _leaf(tmp_path, monkeypatch, {"pool": [800, 800], "a": [800] * 12}, [
        {"actions": [_act("expand", "pool"), _act("measure", "pool"), {"action": "screen_af"},
                     {"action": "overview"}, _assign(pool="N", pool__template_0000="N")]},
        _assign(a="U", pool__template_0001="N"),
        {"action": "reopen", "bucket_ids": ["a"], "reason": "review"},
        _assign(a="N"),
    ])
    assert len([r for r in run.trace if r.get("tool") == "get_leaf_rr_overview"]) == 2
    delta, reflection, reopened = [turn["delta_state"] for turn in run.turns[1:]]
    assert delta["action_results"][1]["status"] == "skipped"
    assert delta["af_screen"]["candidate_beat_count"] == 0
    assert delta["newly_resolved"] == [{"id": "pool__template_0000", "label": "N"}]
    assert reflection["phase"] == "reflection" and "af_screen" not in reflection
    assert reflection["trigger_reasons"] == ["high_u_fraction"]
    assert "reflection" in run.turns[2]["image_path"] and not run.turns[3]["image_paths"]
    assert reopened["action_results"][0]["reopened"] == ["a"]
    assert [item["id"] for item in reopened["updated_details"]] == ["a"]
    assert run.beats.final_symbol.eq("N").all()


def test_ate_prompt_includes_node_statistics(tmp_path):
    start = pd.Timestamp("2025-01-01")
    node = agent._new_node(node_id="root", parent_id=None, depth=0, start=start,
                           end=start + pd.Timedelta(minutes=20), dataset_start=start, node_type="root")
    stats = {"rr_summary": {"iqr_ms": 28}, "hr_summary": {"hr_mean_bpm": 75},
             "event_density_summary": {"short_rr_count": 0}, "lorenz_features": {"sd1_ms": 9, "sd2_ms": 22}}
    config = agent.ATEConfig(tmp_path / "beats.csv", tmp_path)
    prompt = agent._build_prompt(node, {}, [], {**stats, "evidence_windows": ["omit"]}, config)
    metadata, _ = json.JSONDecoder().raw_decode(prompt[prompt.index("{"):])
    assert metadata["node_statistics"] == stats and "evidence_windows" not in metadata
    for instructions in (prompt, llm.single_session_system_prompt()):
        assert "over the entire [review_start, review_end]" in instructions
        assert all(tool in instructions for tool in ("get_rr_summary", "get_hr_summary", "get_event_density"))
        assert "return CONFIRM_LEAF on the first turn" in instructions and "in the same turn" in instructions
