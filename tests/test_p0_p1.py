"""Offline regression coverage for AF handoff, reflection and ECG window review."""
import base64
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from holter_reader.leaf_resolution import resolver as adaptive, af_resolver as af
from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.workspace.het import NodeMemory
from holter_reader.workspace.repository import DataRepository
from holter_reader.reporting import finalize as report


def assign(**labels):
    return {"action": "assign", "assignments": [
        {"bucket_id": bid, "symbol": symbol, "reason": "reviewed rhythm and morphology"}
        for bid, symbol in labels.items()]}


def run_leaf(tmp_path, monkeypatch, groups, actions, *, protected=False, failures=0):
    """Script the provider and morphology inputs, retaining real output and chart tools."""
    rr = [value for values in groups.values() for value in values]
    times = pd.date_range("2025-01-01", periods=len(rr), freq="s")
    frame = pd.DataFrame({"r_timestamp": times, "beat_order": range(len(rr)),
                          "rr_prev_ms": rr, "valid": True})
    node = SimpleNamespace(node_id="leaf", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    store = DataRepository(tmp_path, tmp_path / "unused.csv")
    states, images, measured = [], [], []

    def decide(*, state, image_path=None, **kwargs):
        states.append(deepcopy(state))
        images.append(image_path)
        return actions[len(states) - 1]

    def buckets(self, *args):
        start = 0
        for bid, values in groups.items():
            orders = list(range(start, start + len(values)))
            group = "AF" if protected and bid == "core" else "morphology_unreviewed"
            self.buckets[bid] = LeafBucket(bid, group, orders)
            self.candidate_group_by_order.update(dict.fromkeys(orders, group))
            start += len(values)
        return {"ok": True}

    def measure(self, bid, orders):
        measured.append(bid)
        if len(measured) <= failures:
            return {"ok": False, "error": "transient"}
        return {"ok": True, "artifact_id": "measurement", "bucket_id": bid, "members": [],
                "bucket_beat_count": len(self.buckets[bid].beat_orders), "measured_member_count": 1,
                "member_selection": "sample", "member_width_summary": {}, "normal_reference_status": "",
                "normal_reference_width_summary": {}, "interpretation_limit": ""}

    cls = af.AFProtectedLeafTools if protected else adaptive.AdaptiveLeafTools
    monkeypatch.setattr(cls, "_build_morphology_templates", lambda self: {"ok": True})
    if protected:
        monkeypatch.setattr(cls, "_run_rr2d_af_filter", lambda self: {"ok": True})
        monkeypatch.setattr(cls, "_classify_template_rr", lambda self: {"ok": True})
        monkeypatch.setattr(cls, "_cluster_leaf_buckets", buckets)
        monkeypatch.setattr(af.LeafTools, "_get_bucket_featuredb", measure)
        result = af.resolve_af_leaf(node, frame, store, SimpleNamespace(decide=decide),
                                 edf_path=None, adaptive=True)
    else:
        monkeypatch.setattr(cls, "_build_morphology_buckets", buckets)
        handle = cls.handle

        def offline_handle(self, name, args):
            if name == "get_bucket_featuredb":
                return measure(self, args["bucket_id"], None)
            return handle(self, name, args)

        monkeypatch.setattr(cls, "handle", offline_handle)
        result = adaptive.resolve_leaf(node, frame, store, SimpleNamespace(decide=decide), edf_path=None)
    return SimpleNamespace(states=states, images=images, measured=measured, store=store,
        metrics=json.loads(Path(result["metrics_path"]).read_text()),
        ledger=json.loads(Path(node.memory.provenance["leaf_resolution_state"]).read_text()),
        trace=json.loads(Path(result["state_path"]).read_text()),
        beats=pd.read_csv(result["outputs"]["leaf_beats_csv"]))


def test_protected_rejection_and_transient_failure_are_not_committed(tmp_path, monkeypatch):
    claim = {"regional_summary": "unverified claim", "event_updates": [
        {"event_id": "bad", "kind": "af_afl", "status": "confirmed",
         "start_time": "2025-01-01", "end_time": "2025-01-01 00:00:01"}]}
    request = {"action": "more_evidence", "bucket_ids": ["core"]}
    run = run_leaf(tmp_path, monkeypatch, {"core": [800] * 4, "other": [800] * 4}, [
        {"actions": [assign(core="Af", other="N")], **claim},
        {**request, **claim}, {"action": request, "regional_summary": "measured"},
        {"action": assign(core="Af")}], protected=True, failures=1)
    assert run.measured == ["core", "core"]
    assert run.states[1]["pending_bucket_ids"] == ["core"]
    assert run.states[2]["resolution"]["regional_summary"] == ""
    assert run.states[3]["resolution"]["regional_summary"] == "measured"
    assert run.ledger["event_candidates"] == []
    assert run.beats.final_symbol.tolist() == ["Af"] * 4 + ["N"] * 4
    assert run.trace["schema"] == "holter_reader_leaf_af_state_v1"
    assert json.loads((tmp_path / "nodes/leaf/resolution/af_live_trace.json").read_text())[
        "schema"] == "holter_reader_leaf_af_trace_v1"


@pytest.mark.parametrize("action", [assign(core="Af"), assign(core="invalid"),
                                    {"action": "assign", "bucket_id": "core"}])
def test_protected_stagnation_is_local(tmp_path, monkeypatch, action):
    run = run_leaf(tmp_path, monkeypatch, {"core": [800] * 4, "other": [800] * 4},
                   [action] * 3 + [assign(other="N")], protected=True)
    assert run.states[3]["pending_bucket_ids"] == ["other"]
    assert run.states[3]["resolved_assignments"] == [{"bucket_id": "core", "symbol": "U"}]
    assert run.beats.final_symbol.tolist() == ["U"] * 4 + ["N"] * 4


def test_protected_evidence_retry_limit_and_untargeted_fallback(tmp_path, monkeypatch):
    request = {"action": "more_evidence", "bucket_ids": ["core"]}
    run = run_leaf(tmp_path, monkeypatch, {"core": [800] * 4, "other": [800] * 4},
                   [request] * 4 + [assign(other="N")] + [{}] * 3, protected=True, failures=10)
    assert run.measured == ["core"] * 3
    assert run.beats.final_symbol.tolist() == ["U"] * 4 + ["N"] * 4
    assert any(row.get("reason") == "no_progress" for row in run.trace["actions"])


def test_screen_af_splits_half_open_core_and_requires_new_measurement(tmp_path, monkeypatch):
    def rr2d(self):
        # Emulate the filter's broad marks. The shared temporal helper trims both guards.
        self.candidate_group_by_order.update(dict.fromkeys(range(600), "AF"))
        times = pd.date_range("2025-01-01", periods=21, freq="30s")
        return {"ok": True, "windows": [{"start_time": str(t), "label": "strong_af"} for t in times[:-1]],
                "events": [{"start_time": str(times[0]), "end_time": str(times[-1]), "strong_windows": 20}]}

    monkeypatch.setattr(adaptive.AdaptiveLeafTools, "_run_rr2d_af_filter", rr2d)
    screen = {"action": "screen_af", "reason": "irregular scatter"}
    run = run_leaf(tmp_path, monkeypatch, {"mixed": [800] * 600}, [
        {"action": "measure", "bucket_id": "mixed"}, screen, screen,
        assign(mixed__af_cand="Af", mixed__non_af="Af"),
        {"action": "measure", "bucket_id": "mixed__af_cand"},
        assign(mixed__af_cand="Af", mixed__non_af="N")])
    state = run.states[2]
    assert state["af_screen"]["candidate_beat_count"] == 540
    assert state["af_screen"]["af_candidate_buckets"] == ["mixed__af_cand"]
    assert Path(run.images[2]).is_file() and run.images[2] != run.images[0]
    candidate, other = state["pending"]
    assert [candidate["id"], other["id"]] == ["mixed__af_cand", "mixed__non_af"]
    assert candidate["status"]["next_actions"][0] == "measure"
    assert all("Af" not in str(b["status"]["next_actions"]) for b in state["pending"])
    assert "already run" in run.states[3]["feedback"]
    assert "requires measure" in run.states[4]["feedback"]
    assert "requires screen_af" in run.states[4]["feedback"]
    assert "assign(N|Af|U)" in run.states[5]["pending"][0]["status"]["next_actions"]
    assert run.beats.final_symbol.tolist() == ["N"] * 30 + ["Af"] * 540 + ["N"] * 30
    assert set(run.beats.candidate_group) == {"af_candidate", "morphology_unreviewed"}


def test_file_screen_preserves_resolved_and_excludes_unrefined_cores(tmp_path, monkeypatch):
    def rr2d(self):
        path = self.store.root / self._tool_path("rr2d_af_filter.json")
        path.write_text(json.dumps({"windows": [], "events": []}))
        self.candidate_group_by_order.update(dict.fromkeys(range(30), "AF"))
        return {"ok": True}

    def fallback(frame, windows):
        return [{"start_time": str(frame.r_timestamp.iloc[start]),
                 "end_time": str(frame.r_timestamp.iloc[-1] + pd.Timedelta(seconds=1)),
                 "boundary_refined": refined, "beat_count": len(frame) - start, "strong_window_count": 2}
                for start, refined in [(0, False), (5, True)]]

    monkeypatch.setattr(adaptive.AdaptiveLeafTools, "_run_rr2d_af_filter", rr2d)
    monkeypatch.setattr(adaptive, "af_core_candidates", fallback)
    run = run_leaf(tmp_path, monkeypatch, {"outside": [800] * 5, "inside": [800] * 20, "done": [800] * 5}, [
        assign(done="N"), {"action": "screen_af"}, {"action": "measure", "bucket_id": "inside"},
        assign(inside="Af", outside="N")])
    assert run.states[2]["af_screen"]["af_candidate_buckets"] == ["inside"]
    assert run.beats.candidate_group.tolist() == (
        ["morphology_unreviewed"] * 5 + ["af_candidate"] * 20 + ["morphology_unreviewed"] * 5)


def test_clean_leaf_skips_reflection(tmp_path, monkeypatch):
    run = run_leaf(tmp_path, monkeypatch, {"a": [800] * 50}, [assign(a="N")])
    assert run.metrics["llm_rounds"] == 1 and not run.metrics["reflection_triggered"]
    assert not list(tmp_path.rglob("reflection_rr.png"))


def test_reflection_reopens_only_stalled_bucket_once(tmp_path, monkeypatch):
    run = run_leaf(tmp_path, monkeypatch, {"a": [800] * 10, "b": [800] * 20},
        [assign(a="V")] * 3 + [assign(b="N"),
         {"actions": [{"action": "reopen", "bucket_ids": ["a", "a", "missing"]}]},
         assign(a="V"), assign(a="U")])
    reflection = run.states[4]
    assert reflection["phase"] == "reflection"
    assert reflection["trigger_reasons"] == ["stalled_buckets", "high_u_fraction"]
    assert reflection["label_counts"] == {"U": 10, "N": 20}
    assert reflection["buckets"][0]["was_stalled"]
    assert reflection["buckets"][0]["rr_quantiles_ms"] == {"10": 800, "50": 800, "90": 800}
    assert Path(run.images[4]).read_bytes().startswith(b"\x89PNG")
    assert any(a["path"] == run.images[4] for a in run.store.artifacts)
    assert run.states[5]["resolved"] == [{"id": "b", "label": "N"}]
    assert [b["id"] for b in run.states[5]["pending"]] == ["a"]
    assert "call inspect_rr" in run.states[6]["feedback"] and "Warning" not in run.states[6]["feedback"]
    assert run.metrics["reflection_reopened"] == ["a"] and run.metrics["stalled_bucket_count"] == 0
    assert sum(row.get("phase") == "reflection" for row in run.trace["trace"]) == 1
    assert run.beats.final_symbol.tolist() == ["U"] * 10 + ["N"] * 20


def test_flagged_large_n_can_confirm(tmp_path, monkeypatch):
    run = run_leaf(tmp_path, monkeypatch, {"a": [410] * 5 + [660] * 3 + [800] * 92}, [
        {"action": "inspect_rr", "bucket_id": "a"}, assign(a="N"), {"action": "confirm_finalize"}])
    assert run.states[-1]["trigger_reasons"] == ["flagged_large_n_bucket"]
    assert run.metrics["reflection_triggered"] and not run.metrics["reflection_reopened"]
    assert run.beats.final_symbol.eq("N").all()


SID = "strip_af_offset_001"
DISEASE = "atrial_fibrillation"
VERDICT = {"status": "passed", "approved_for_final_report": True, "display_strips": [SID],
           "checked_items": [{"check_id": "af_offset", "passed": True, "strip_ids": [SID],
                              "comment": "Regular P waves resume after an irregular RR sequence."}]}


def shift(delta):
    return {"action": "shift_window", "shifts": [
        {"strip_id": SID, "delta_seconds": delta, "reason": "check the transition"}]}


@pytest.mark.parametrize("moves", [[15], [90, -90, 15]])
def test_shift_reloads_blind_image_and_updates_manifest(tmp_path, monkeypatch, moves):
    start = pd.Timestamp("2025-01-01")
    signal = report.EdfSignal(0, "ECG", "mV", -1, 1, -32768, 32767, 100)
    header = report.EdfHeader(tmp_path / "test.edf", start, 0, 60, 1, [signal])
    header.path.write_bytes(bytes(header.record_bytes * header.record_count))
    monkeypatch.setattr(report, "read_edf_header", lambda path: header)
    req = report._time_window_request(SID, DISEASE, "af_offset", start + pd.Timedelta(seconds=13.75),
                                      3.75, "offset", [])
    monkeypatch.setattr(report, "plan_strip_requests", lambda *args: [req])
    sections, summary, beats = [tmp_path / name for name in ("sections.json", "summary.json", "beats.csv")]
    sections.write_text(json.dumps({"sections": {DISEASE: {}}}))
    summary.write_text("{}")
    beats.write_text("timestamp,final_symbol\n2025-01-01,Af\n")
    plots, contexts = [], []

    def plot(window, request, beats, image_path, *, show_annotations):
        plots.append((window["start_time"], show_annotations))
        image_path.write_text(f"{window['start_time']} {show_annotations}")

    def model(context, *_):
        contexts.append(context)
        messages = report._verification_messages(context)
        blind = messages[1]["content"][-1]["image_url"]["url"].split(",")[-1]
        current = context["strip_manifest"][0]
        assert base64.b64decode(blind).decode() == f"{current['start_time']} False"
        assert ("shift_window" in messages[0]["content"]) == context["can_shift"]
        if len(contexts) <= len(moves):
            return shift(moves[len(contexts) - 1])
        return VERDICT

    monkeypatch.setattr(report, "_plot_strip", plot)
    result = report.verify_conclusions(sections, summary, beats, tmp_path, header.path, tmp_path,
                                       model="offline", base_url="", api_key_env="", llm_callable=model)
    assert result["verifications"][DISEASE] == VERDICT
    manifest = json.loads((tmp_path / "strip_manifest.json").read_text())["strips"][0]
    history = manifest["shift_history"]
    assert history == contexts[-1]["strip_manifest"][0]["shift_history"]
    assert [row["delta_seconds"] for row in history] == moves[:2]
    expected_starts = [10, 25] if len(moves) == 1 else [10, 52.5, 0]
    expected = [start + pd.Timedelta(seconds=n) for n in expected_starts]
    assert plots == [(str(t), mode) for t in expected for mode in (True, False)]
    assert pd.Timestamp(manifest["start_time"]) == expected[-1]
    assert pd.Timestamp(manifest["end_time"]) == expected[-1] + pd.Timedelta(seconds=7.5)
    if len(moves) > 2:
        assert [c["can_shift"] for c in contexts] == [True, True, False, False]
        assert "validation_feedback" in contexts[-1]
    else:
        assert len(contexts) == 2


@pytest.mark.parametrize("delta", [0, 91, -91, True, "15", float("nan"), float("inf")])
def test_bad_shift_retries_without_rendering(delta):
    contexts = []

    def model(context, *_):
        contexts.append(context)
        return shift(delta) if len(contexts) == 1 else VERDICT

    result = report._verify_one_with_retries(DISEASE, {}, [{"strip_id": SID}], "", "", "", model,
                                              edf_header=SimpleNamespace())
    assert result == VERDICT
    assert "delta_seconds" in contexts[1]["validation_feedback"]["error"]


def test_legacy_verifier_retries_contradictory_or_empty_approvals():
    contexts = []
    replies = iter([{**VERDICT, "status": "failed"}, {**VERDICT, "checked_items": []}, VERDICT])

    def model(context, *_):
        contexts.append(context)
        return next(replies)

    assert report._verify_one_with_retries(DISEASE, {}, [{"strip_id": SID}], "", "", "", model) == VERDICT
    assert all(not c["can_shift"] for c in contexts)
    assert "failed" in contexts[1]["validation_feedback"]["error"]
    assert "checked_items" in contexts[2]["validation_feedback"]["error"]
