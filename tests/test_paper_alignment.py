"""Offline contracts for the paper's workspace, controller and ablations."""
from __future__ import annotations

import ast
from importlib.util import resolve_name
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import run_aggregation
import run_ate
import run_holter_reader
import run_leaf_resolution
import run_report
from holter_reader.aggregation import aggregator, evidence_tools
from holter_reader.config import resolve_api_key
from holter_reader.exploration import ate_agent as ate
from holter_reader.reporting.pipeline import root_statistics_directory
from holter_reader.tools.regional_tools import RegionalTools
from holter_reader.workspace import DataRepository, HETNode, format_ts
from holter_reader.workspace.data import load_beats_csv

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [*(ROOT / "holter_reader").rglob("*.py"), *ROOT.glob("run_*.py")]
START = pd.Timestamp("2025-01-01 00:00:00")


def test_imports_are_standalone():
    dependencies = {"numpy", "pandas", "scipy", "matplotlib", "neurokit2", "wfdb",
                    "openai", "reportlab", "PIL", "jinja2"}
    for path in SOURCES:
        package = ".".join(path.parent.relative_to(ROOT).parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [resolve_name("." * node.level + (node.module or ""), package)]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top == "holter_reader":
                    target = ROOT.joinpath(*module.split("."))
                    assert target.with_suffix(".py").is_file() or (target / "__init__.py").is_file(), (path, module)
                    if "evaluation" not in path.parts:
                        assert not module.startswith("holter_reader.evaluation")
                else:
                    assert top in sys.stdlib_module_names | dependencies, (path, module)


def test_no_provider_specific_defaults():
    for path in ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8").lower()
        assert "kimi-" + "k2.6" not in source
        assert "api." + "moonshot.cn" not in source
        assert "sys.path." + "insert" not in source


def test_controller_and_cli_defaults(tmp_path, monkeypatch):
    for env in ("HOLTER_READER_MODEL", "HOLTER_READER_BASE_URL"):
        monkeypatch.delenv(env, raising=False)
    config = ate.ATEConfig(tmp_path / "beats.csv", tmp_path)
    assert (config.max_interaction_rounds, config.min_node_minutes, config.max_depth,
            config.ate_workers, config.leaf_max_rounds) == (20, 5.0, 5, 1, 50)
    for entry in (run_ate, run_holter_reader, run_leaf_resolution, run_aggregation, run_report):
        parser = entry.build_parser()
        assert parser.get_default("model") == ""
        assert parser.get_default("base_url") == ""
        assert parser.get_default("api_key_env") == "HOLTER_READER_API_KEY"
        if entry in (run_ate, run_holter_reader):
            assert parser.get_default("ate_max_rounds") == 20
            assert parser.get_default("ate_workers") == 1
            assert parser.get_default("min_node_minutes") == 5.0
            assert parser.get_default("max_depth") == 5
        if entry in (run_leaf_resolution, run_holter_reader):
            assert parser.get_default("leaf_max_rounds") == 50
    args = run_holter_reader.build_parser().parse_args(
        ["--out", "out", "--no-ate", "--no-tcp", "--no-bea", "--no-consolidate-leaves"])
    assert args.no_ate and args.no_tcp and args.no_bea and not args.consolidate_leaves
    for key in ("HOLTER_AGENT_LLM_API_KEY", "OPENAI_API_KEY", "HOLTER_READER_API_KEY", "CUSTOM"):
        monkeypatch.setenv(key, key.lower() + "_fixture")
    for key in ("CUSTOM", "HOLTER_READER_API_KEY", "OPENAI_API_KEY", "HOLTER_AGENT_LLM_API_KEY"):
        assert resolve_api_key("CUSTOM") == key.lower() + "_fixture"
        monkeypatch.delenv(key)
    with pytest.raises(ValueError):
        resolve_api_key()


def region():
    return ate._new_node(node_id="root", parent_id=None, depth=0, start=START,
                         end=START + pd.Timedelta(minutes=16), dataset_start=START, node_type="root")


def test_regional_tools_and_csv_aliases(tmp_path):
    path = tmp_path / "beats.csv"
    times = pd.date_range(START, periods=4, freq="s")
    pd.DataFrame({"v5_r_timestamp": times, "v5_r_ms": [100, 1100, 2100, 3100],
                  "valid": [True, False, True, True], "rr_prev_ms": [0, 1000, 1000, 1000]}).to_csv(path, index=False)
    frame = load_beats_csv(path)
    assert frame.r_peak_ms.iloc[0] == 100
    tools = RegionalTools(frame, DataRepository(tmp_path / "data_repository", path), region())
    assert {s["function"]["name"] for s in tools.TOOL_SCHEMAS} == {
        "get_signal_quality", "get_rr_trend", "get_lorenz_plot", "get_rr_summary",
        "get_hr_summary", "get_event_density"}
    result = tools.handle("get_signal_quality", {"start_time": str(times[1]), "end_time": str(times[2])})
    assert result["ok"]
    quality = result["output"]
    assert quality["valid_beat_count"] == quality["invalid_beat_count"] == quality["rr_count"] == 1
    assert quality["valid_ratio"] == 0.5 and quality["source"]


def response(node, action):
    return {"node_id": node.node_id, "schema": ate.REVIEW_SCHEMA,
            "review_start": format_ts(node.start_time), "review_end": format_ts(node.end_time),
            "decision": action, "rhythm_hypothesis": {"regional_rhythm_label": ate.REGIONAL_RHYTHM_LABELS[0]}}


@pytest.mark.parametrize("action", ["CONFIRM_LEAF", "TO_MICRO"])
def test_leaf_action(action):
    node = region()
    ate._apply_decision(node, ate.validate_node_decision(response(node, action), node, None))
    assert (node.decision, node.mode) == ("CONFIRM_LEAF", "leaf_resolution")


def test_het_state_round_trip_and_legacy_input():
    raw = region().to_dict()
    assert {"observations", "regional_summary", "clinical_evidence", "artifact_refs",
            "unresolved_questions", "context_log"} <= raw["memory"].keys()
    assert HETNode.from_dict(raw).to_dict() == raw
    raw.update(memory={"B_v": {"text": "summary"}, "Q_v": ["why"], "O_v": [1],
                       "P_v": {"version": 2}, "L_v": [2], "A_v": [{"id": 3}],
                       "micro_evidence": {"C_v": [4], "R_v": [5]}}, decision="TO_MICRO", mode="micro")
    converted = HETNode.from_dict(raw).to_dict()
    assert converted["decision"] == "CONFIRM_LEAF" and converted["mode"] == "leaf_resolution"
    memory = converted["memory"]
    assert memory["clinical_evidence"] == {"classifications": [4], "events": [5]}
    assert memory["regional_summary"]["text"] == "summary" and memory["observations"] == [1]
    assert memory["unresolved_questions"] == ["why"] and memory["context_log"] == [2]
    assert not set(raw["memory"]).intersection(memory)


@pytest.fixture
def recording(tmp_path, monkeypatch):
    path = tmp_path / "recording.csv"
    pd.DataFrame({"r_timestamp": pd.date_range(START, periods=961, freq="s"),
                  "valid": True, "rr_prev_ms": 1000}).to_csv(path, index=False)
    monkeypatch.setattr(ate, "plot_rr_trend", lambda *a, **kw: a[3])
    monkeypatch.setattr(ate, "plot_het_tree_rr_trend", lambda *a, **kw: a[3])
    return path


def test_no_ate_fixed_bisection(recording, tmp_path, monkeypatch):
    provider = Mock()
    monkeypatch.setattr(ate, "_build_provider", lambda *_: pytest.fail("built a controller"))
    config = ate.ATEConfig(recording, tmp_path / "fixed", no_ate=True, max_depth=1)
    tree = ate.run_ate(config, provider)
    assert tree["schema"] == "holter_reader_het_v1"
    assert not provider.method_calls
    leaves = tree["leaf_nodes"]
    assert [(n["start_ms"], n["end_ms"]) for n in leaves] == [
        (i * 240000, (i + 1) * 240000) for i in range(4)]
    assert all(n["decision"] == "CONFIRM_LEAF" and n["mode"] == "leaf_resolution" for n in leaves)
    assert leaves[1]["prev_sibling_id"] == leaves[0]["node_id"]
    assert (config.out_dir / "het_leaves.json").is_file()


@pytest.mark.parametrize("workers", [1, 2])
def test_no_tcp_prompt_and_node_state(recording, tmp_path, workers):
    calls = []

    def respond(*, image_path, prompt, tool_handler):
        node = tool_handler.__self__.node
        calls.append(node.node_id)
        assert all(key not in prompt for key in ("parent_summary", "preceding_summary", "parent_context",
                   "prev_context", "planned_siblings", "node_creation_context", "parent-only"))
        assert not node.memory.context_log
        if node.parent_id:
            return response(node, "CONFIRM_LEAF")
        mid = START + pd.Timedelta(minutes=8)
        return {**response(node, "SPLIT"), "children": [
            {"start": str(a), "end": str(b), "split_reason": "parent-only",
             "regional_rhythm_label": ate.REGIONAL_RHYTHM_LABELS[i]}
            for i, (a, b) in enumerate(((START, mid), (mid, node.end_time)))]}

    config = ate.ATEConfig(recording, tmp_path / "independent", no_tcp=True,
                           ate_workers=workers, consolidate_leaves=False)
    tree = ate.run_ate(config, SimpleNamespace(run_ate_node=respond))
    assert len(calls) == 3 and len(tree["leaf_nodes"]) == 2
    assert all(not n["memory"]["context_log"] for n in tree["nodes"])


def test_no_bea_root_stats_are_reportable(recording, tmp_path, monkeypatch):
    source = tmp_path / "fixed"
    tree = ate.run_ate(ate.ATEConfig(recording, source, no_ate=True, edf_path=recording))
    tree_path = source / "het_tree.json"
    leaf_dir = tmp_path / "leaves"
    manifest = {"het_tree": str(tree_path), "nodes": {}}
    frames = []
    for i, node in enumerate(tree["leaf_nodes"]):
        nid = node["node_id"]
        folder = leaf_dir / nid
        folder.mkdir(parents=True)
        frame = pd.DataFrame({"beat_order": range(i * 60, i * 60 + 60), "node_id": nid,
                              "timestamp": pd.date_range(node["start_time"], periods=60, freq="4s"),
                              "final_symbol": "N"})
        beats_path = folder / "leaf_beats.csv"
        frame.to_csv(beats_path, index=False)
        frames.append(frame)
        trial = {"updated_node": node, "decision": {"summary": {"termination": "resolved"},
                                                      "outputs": {"leaf_beats_csv": str(beats_path)}}}
        (folder / "trial_result.json").write_text(json.dumps(trial))
        manifest["nodes"][nid] = {"status": "complete"}
    (leaf_dir / "manifest.json").write_text(json.dumps(manifest))
    combined = leaf_dir / "combined_leaf_beats.csv"
    pd.concat(frames).to_csv(combined, index=False)
    monkeypatch.setattr(evidence_tools, "read_edf_start_time", lambda _: START)
    monkeypatch.setattr(evidence_tools, "read_edf_duration_seconds", lambda _: 960)
    monkeypatch.setattr(evidence_tools, "read_edf_ecg_channel_count", lambda _: 3)
    monkeypatch.setattr(aggregator, "run_aggregation_node", lambda *_: pytest.fail("hierarchical call"))
    result = aggregator.run_aggregation(tree_path, leaf_dir, tmp_path / "flat", no_bea=True)
    output = json.loads(result.read_text())
    assert output["aggregation_mode"] == "flat_no_bea" and list(output["decisions"]) == ["root"]
    assert output["event_evidence"]["root"]["beat_count"] == 240
    assert output["event_evidence"]["root"]["leaf_ids"] == list(manifest["nodes"])
    assert output["nodes"][0]["memory"]["regional_summary"] == tree["nodes"][0]["memory"]["regional_summary"]
    assert (root_statistics_directory(result, combined, tree_path, recording) / "summary.json").is_file()
