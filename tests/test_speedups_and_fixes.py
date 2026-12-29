"""Small offline regressions for the HolterReader leaf and report pipelines."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


import holter_reader.leaf_resolution.batch as batch
import holter_reader.aggregation.aggregator as aggregation
from holter_reader.leaf_resolution.provider import LeafDecisionProvider
from holter_reader.leaf_resolution import beat_tools as leaf
from holter_reader.workspace.het import NodeMemory
from holter_reader.workspace.repository import DataRepository
from holter_reader.reporting import finalize
from holter_reader.reporting.structured_report import validate_report


def _scalar_clusters(vectors):
    groups = []
    for order, vector in vectors.items():
        scores = [leaf._template_similarity(vector, group["template"]) for group in groups]
        if not scores or max(scores) < leaf.MORPH_CORR_THRESHOLD:
            groups.append({"orders": [order], "template": vector.copy(), "scores": [1.0]})
            continue
        group = groups[int(np.argmax(scores))]
        n = len(group["orders"])
        group["orders"].append(order)
        group["scores"].append(max(scores))
        group["template"] = leaf._normalize_vector((group["template"] * n + vector) / float(n + 1))
    return sorted(groups, key=lambda g: (-len(g["orders"]), g["orders"][0]))


@pytest.mark.parametrize("samples", [32, None])
def test_template_clusters_match_scalar_reference(tmp_path, monkeypatch, samples):
    rng = np.random.default_rng(53)
    leads = len(leaf.LEAD_ALIASES)
    width = leads * samples if samples else leads * 10 + 1
    bases = rng.normal(size=(18, width))  # exercise capacity growth
    vectors = {}
    for repeat in range(3):
        for base in bases:
            beat = base + rng.normal(scale=0.12, size=width)
            if samples and repeat == 1:
                # Only one good lead matches. A whole-vector cosine would split it.
                beat[samples:2 * samples] *= -1
                beat[2 * samples:] = 0
            vectors[len(vectors)] = leaf._normalize_vector(beat)
    expected = _scalar_clusters(vectors)
    times = pd.date_range("2025-01-01", periods=len(vectors) + 1, freq="s")
    node = SimpleNamespace(node_id="test", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    frame = pd.DataFrame({"beat_order": range(len(times)), "r_timestamp": times, "rr_prev_ms": 1000})
    tools = leaf.LeafTools(frame, DataRepository(tmp_path, tmp_path / "unused.csv"), node, edf_path=tmp_path)
    monkeypatch.setattr(tools, "_extract_morphology_vectors", lambda orders: vectors)
    if samples:
        monkeypatch.setattr(leaf, "_template_similarity", lambda *_: pytest.fail("unexpected scalar comparison"))
    tools._build_morphology_templates()
    profiles = list(tools.template_profiles.values())
    assert [p["beat_orders"] for p in profiles] == [g["orders"] for g in expected] + [[len(vectors)]]
    for profile, group in zip(profiles, expected):
        assert profile["morphology_similarity_min"] == pytest.approx(min(group["scores"]), abs=5.1e-5)
        assert profile["morphology_similarity_median"] == pytest.approx(np.median(group["scores"]), abs=5.1e-5)
    assert profiles[-1]["morphology_missing_vector_count"] == 1


def test_parallel_verification_resumes_shifted_checkpoint(tmp_path, monkeypatch):
    sinus, af = "dominant_rhythm", "atrial_fibrillation"
    start = pd.Timestamp("2025-01-01")
    header = SimpleNamespace(start_time=start, duration_seconds=120)
    monkeypatch.setattr(finalize, "read_edf_header", lambda _: header)
    sections, summary, beats = (tmp_path / name for name in ("sections.json", "summary.json", "beats.csv"))
    sections.write_text(json.dumps({"sections": {af: {}, sinus: {}}}))
    summary.write_text("{}")
    beats.write_text("timestamp,final_symbol\n2025-01-01,N\n")
    requests = [finalize._time_window_request(f"strip_{check}_001", disease, check,
                start + pd.Timedelta(seconds=15), 3.75, check, [])
                for disease, check in [(af, "af_offset"), (sinus, "dominant_sinus")]]
    monkeypatch.setattr(finalize, "plan_strip_requests", lambda *_: requests)

    def render(req, *_args, **_kwargs):
        image = tmp_path / (req["strip_id"] + ".png")
        image.write_text(req["start_time"])
        return {**req, "image_path": str(image), "verification_image_path": str(image)}

    monkeypatch.setattr(finalize, "render_strip", render)
    inputs = (sections, summary, beats, tmp_path, tmp_path / "test.edf", tmp_path)
    options = dict(model="offline", base_url="", api_key_env="", max_workers=2)
    barrier = threading.Barrier(2, timeout=5)
    calls = []

    def model(context, *_):
        disease = context["disease_id"]
        strip = context["strip_manifest"][0]
        sid = strip["strip_id"]
        calls.append(disease)
        if not strip.get("shift_history") and len(calls) <= 2:
            barrier.wait()
        if disease == af and not strip.get("shift_history"):
            return {"action": "shift_window", "shifts": [{"strip_id": sid, "delta_seconds": 10}]}
        return {"status": "passed", "approved_for_final_report": True, "display_strips": [sid],
                "checked_items": [{"check_id": strip["check_id"], "passed": True,
                                   "strip_ids": [sid], "comment": "P waves resume."}]}

    first = finalize.verify_conclusions(*inputs, **options, llm_callable=model)
    checkpoints = tmp_path / "verification_checkpoints"
    assert sorted(p.stem for p in checkpoints.glob("*.json")) == [af, sinus]
    assert list(first["verifications"]) == [sinus, af]
    manifest = json.loads((tmp_path / "strip_manifest.json").read_text())["strips"]
    assert [row["disease_id"] for row in manifest] == [af, sinus]
    assert manifest[0]["shift_history"][0]["delta_seconds"] == 10
    (checkpoints / f"{sinus}.json").unlink()
    resumed = finalize.verify_conclusions(*inputs, **options, llm_callable=model)
    assert resumed == first and calls.count(af) == 2 and calls.count(sinus) == 2
    assert json.loads((tmp_path / "strip_manifest.json").read_text())["strips"] == manifest
    assert Path(manifest[0]["image_path"]).read_text() == manifest[0]["start_time"]
    assert "af_offset" in finalize._verification_system_prompt(False)
    assert finalize.BOUNDARY_INSTRUCTIONS in finalize._verification_context(af, {}, [])["instructions"]


def test_window_count_is_not_a_sinus_beat_count():
    evidence = {"dominant_rhythm": {"statistics": {"recording": {"total_beat_count": 50000},
                "heart_rate": {"sinus": {"window_count": 46054}}}, "events": [],
                "statistic_reference": "stats", "needs_review": False, "boundary_verification": {}}}
    row = {"finding_id": "dominant_rhythm", "conclusion": "窦性心律", "text": "窦性心搏46054次",
           "evidence_refs": ["stats"]}
    with pytest.raises(ValueError, match=r"46054 is sinus\.window_count"):
        validate_report({"findings": [row]}, evidence, {})
    row["text"] = "窦性心率有效计算窗口共46054个"
    validate_report({"findings": [row]}, evidence, {})


def test_aggregation_resume_uses_stable_leaf_inputs(tmp_path, monkeypatch):
    ate, leaf_dir, out = tmp_path / "ate.json", tmp_path / "leaf_resolution", tmp_path / "aggregation"
    leaf = leaf_dir / "root"
    leaf.mkdir(parents=True)
    node = dict(node_id="root", node_type="leaf", mode="leaf_resolution", depth=0, state="verified",
                start_ms=0, end_ms=3000, start_time="2025-01-01", end_time="2025-01-01 00:00:03")
    beats = leaf / "leaf_beats.csv"
    beats.write_text("beat_order,final_symbol\n1,N\n2,N\n")
    ate.write_text(json.dumps({"nodes": [node], "beats_csv": str(beats), "edf_path": str(beats)}))
    (leaf / "trial_result.json").write_text(json.dumps({"updated_node": node, "decision": {
        "summary": {"termination": "resolved"}, "outputs": {"leaf_beats_csv": str(beats)}}}))
    (leaf_dir / "combined_leaf_beats.csv").write_text("node_id,beat_order,final_symbol\nroot,1,N\nroot,2,N\n")
    manifest = {"het_tree": str(ate), "model": "offline", "strategy": "resolver",
                "nodes": {"root": {"status": "complete", "source": "new", "completion": "all_buckets_resolved"}}}
    path = leaf_dir / "manifest.json"
    path.write_text(json.dumps(manifest))
    provider = SimpleNamespace(model="offline")

    def stats(self, _beats):
        self.evidence["root"] = {"summary_json": "offline.json"}

    monkeypatch.setattr(aggregation.EvidenceTools, "run_event_stats", stats)
    tree = aggregation.run_aggregation(ate, leaf_dir, out, provider=provider)
    manifest["nodes"]["root"]["source"] = "resumed_completed"
    manifest["previous_attempts"] = {"root": [{"tokens": 10}]}
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(aggregation.EvidenceTools, "run_event_stats", lambda *_: pytest.fail("cache missed"))
    assert aggregation.run_aggregation(ate, leaf_dir, out, provider=provider) == tree
    beats.write_text("beat_order,final_symbol\n1,N\n2,V\n")
    with pytest.raises(ValueError, match="different inputs"):
        aggregation.run_aggregation(ate, leaf_dir, out, provider=provider)


def test_provider_logs_every_call_and_recovers_after_length():
    provider = LeafDecisionProvider.__new__(LeafDecisionProvider)
    provider.model, provider.base_url, provider.thinking = "offline", "", "disabled"
    provider.temperature, provider.top_p = 0.6, 0.95
    provider.allow_image_upload = provider.accept_first_json_action = True
    provider.usage_log = []
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        raw, reason = ('{"action":', "length") if len(calls) == 1 else ('{"action":"done"}', "stop")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw), finish_reason=reason)],
                               usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25,
                                                     prompt_tokens_details=SimpleNamespace(cached_tokens=12)))

    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert provider.decide(instructions="test", state={}) == {"action": "done"}
    assert len(calls) == 2 and "at most 25 buckets per batch" in calls[1]["messages"][-1]["content"]
    assert [row["finish_reason"] for row in provider.usage_log] == ["length", "stop"]
    for row in provider.usage_log:
        assert row["elapsed_seconds"] >= 0 and row["cached_tokens"] == 12 and row["total_tokens"] == 25


def test_leaf_limit_budget_and_order_across_resume(tmp_path, monkeypatch):
    ate, truth, out = tmp_path / "tree.json", tmp_path / "truth.csv", tmp_path / "leaf_resolution"
    ids = ["b", "a", "c"]
    ate.write_text(json.dumps({"nodes": [{"node_id": nid, "node_type": "leaf", "mode": "leaf_resolution"}
                                           for nid in ids]}))
    truth.write_text("ID,Time,Beat Symbol\n1,2025-01-01 00:00:01,N\n")
    monkeypatch.setenv("HOLTER_AGENT_LLM_API_KEY", "offline")
    monkeypatch.setattr(batch, "LeafDecisionProvider", lambda **_: SimpleNamespace(usage_log=[]))
    workers = {}
    barrier = threading.Barrier(2, timeout=5)

    def prepare(*, het_tree, node_id):
        node = SimpleNamespace(node_id=node_id, memory=NodeMemory.empty(), to_dict=lambda: {
            "node_id": node_id, "start_time": "2025-01-01", "end_time": "2025-01-02"})
        return dict(node=node, leaf=[1], frame=None, beats_csv=truth, edf_path=het_tree)

    def run(node, frame, store, provider, **_kwargs):
        workers[node.node_id] = (store, provider.provider)
        if node.node_id != "c":
            barrier.wait()
        beats, metrics, state = (store.root / name for name in ("leaf_beats.csv", "metrics.json", "state.json"))
        beats.write_text("beat_order,timestamp,final_symbol,bucket_id\n"
                         f"{3 - ids.index(node.node_id)},2025-01-01 00:00:01,N,B\n")
        metrics.write_text(json.dumps({"llm_rounds": 1, "active_tool_attempts": 0,
                                       "llm_token_totals": {"total_tokens": 10}}))
        state.write_text(json.dumps({"schema": "holter_reader_leaf_trace_v1", "trace": [{}]}))
        return {"decision": "done", "metrics_path": str(metrics), "state_path": str(state),
                "summary": {"termination": "resolved"}, "outputs": {"leaf_beats_csv": str(beats)}}

    monkeypatch.setattr(batch, "prepare_trial", prepare)
    monkeypatch.setattr(batch, "resolve_leaf", run)
    args = ["batch", "--het-tree", str(ate), "--out", str(out),
            "--max-leaf-tokens", "10"]
    monkeypatch.setattr(sys, "argv", args + ["--max-workers", "2", "--max-new-leaves", "2"])
    assert batch.main() == 2
    assert set(workers) == {"a", "b"}
    assert all(a is not b for a, b in zip(workers["a"], workers["b"]))
    monkeypatch.setattr(sys, "argv", args + ["--max-case-tokens", "20"])
    assert batch.main() == 2
    assert json.loads((out / "manifest.json").read_text())["stop_reason"] == "case_token_budget"
    assert "c" not in workers
    monkeypatch.setattr(sys, "argv", args + ["--max-workers", "1"])
    assert batch.main() == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert list(manifest["nodes"]) == manifest["node_order"] == ids
    assert manifest["nodes"]["b"]["llm_rounds"] == 1
    assert pd.read_csv(out / "combined_leaf_beats.csv")["node_id"].tolist() == ids
