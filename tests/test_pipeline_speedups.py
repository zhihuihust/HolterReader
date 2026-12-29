"""Offline checks for the HolterReader traversal, model protocol and overflow partition."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import patch

import pandas as pd
import pytest
from PIL import Image


from holter_reader.exploration import ate_agent as agent, ate_llm as llm, plots
from holter_reader.leaf_resolution.leaf_models import LeafBucket
from holter_reader.workspace.het import NodeMemory, format_ts
from holter_reader.workspace.repository import DataRepository
from holter_reader.aggregation.models import AGGREGATION_SCHEMA
from holter_reader.leaf_resolution.resolver import AdaptiveLeafTools, OVERFLOW_METHODS
from holter_reader.leaf_resolution.leaf_tools import TrendLeafTools
from holter_reader.exploration.ate_agent import ContextualATEProvider
from holter_reader.aggregation.aggregator import run_aggregation
import holter_reader.aggregation.evidence_tools as evidence


START = pd.Timestamp("2025-01-01 12:00:00")


def decision(node, split):
    start, end = node.start_time, node.end_time
    hypothesis_label = agent.REGIONAL_RHYTHM_LABELS[0]
    if node.depth:
        hypothesis_label = node.memory.context_log[-1]["parent_provisional_regional_rhythm_label"]
    mid = start + (end - start) / 2
    children = [{"start": format_ts(a), "end": format_ts(b), "regional_rhythm_label": label}
                for a, b, label in [(start, mid, agent.REGIONAL_RHYTHM_LABELS[0]),
                                    (mid, end, agent.REGIONAL_RHYTHM_LABELS[2])]]
    return {"visual_observation": "主带连续，局部可见短长序列，复核弱边界。",
            "schema": agent.REVIEW_SCHEMA, "node_id": node.node_id,
            "review_start": format_ts(start), "review_end": format_ts(end),
            "decision": "SPLIT" if split else "CONFIRM_LEAF",
            "rhythm_hypothesis": {"regional_rhythm_label": hypothesis_label},
            "children": children if split else []}


def stream(content=None, tool=None):
    calls = [NS(index=0, id="zoom", type="function",
                function=NS(name=tool, arguments="{}"))] if tool else []
    yield NS(choices=[NS(delta=NS(content=content, tool_calls=calls))])
    yield NS(choices=[], usage=NS(total_tokens=42))


@pytest.mark.parametrize("mode,split", [("single_session", True), ("single_session", False),
                                         ("two_stage", False)])
def test_ate_conversations(tmp_path, mode, split):
    config = agent.ATEConfig(tmp_path / "beats.csv", tmp_path, ate_mode=mode)
    node = agent._new_node(node_id="root", parent_id=None, depth=0, start=START,
                           end=START + pd.Timedelta(minutes=11), dataset_start=START, node_type="root")
    prompt = agent._build_prompt(node, {}, [], {}, config)
    image, zoom = tmp_path / "rr_node.png", tmp_path / "zoom.png"
    image.write_bytes(b"full")
    zoom.write_bytes(b"zoom")
    expected = decision(node, split)
    calls, tools = [], []

    class Handler:
        def __init__(self):
            self.node = node

        def handle(self, name, args):
            tools.append(name)
            return {"ok": True, "image_path": str(zoom)}

    if mode == "single_session":
        # Reject an out-of-order decision within this session, without restarting.
        invalid = {"decision": expected["decision"], **expected}
        first = (stream(tool="get_rr_trend") if split else
                 stream(json.dumps({"tool_calls": [{"name": "get_lorenz_plot", "arguments": {}}]})))
        replies = [first, stream(json.dumps(invalid)), stream(json.dumps(expected))]
    else:
        expected.pop("visual_observation")
        replies = [stream("全图同质"), stream(json.dumps(expected))]

    def create(**request):
        calls.append(deepcopy(request))
        return replies.pop(0)

    client = NS(chat=NS(completions=NS(create=create)))
    with patch.dict(sys.modules, {"openai": NS(OpenAI=lambda **_: client)}):
        provider = llm.OpenAICompatibleATEProvider(api_key="offline", model="offline", base_url="https://offline.invalid/v1",
                                                     ate_mode=mode, max_interaction_rounds=3)
    with patch.object(provider, "_run_visual_observation", wraps=provider._run_visual_observation) as visual:
        result = provider.run_ate_node(image_path=image, prompt=prompt, tool_handler=Handler().handle)
    assert not replies
    assert agent.validate_node_decision(result, node, config)["decision"] == expected["decision"]
    trace = result["_llm_execution_trace"]
    if mode == "two_stage":
        visual.assert_called_once()
        assert "response_format" not in calls[0] and len(calls[1]["messages"]) == 2
        assert result["_visual_observation"] == "全图同质"
        assert "全图同质" in calls[1]["messages"][1]["content"][0]["text"]
        assert trace[0]["trace"][-1]["usage"]["total_tokens"] == 42
        return
    visual.assert_not_called()
    assert tools == (["get_rr_trend"] if split else ["get_lorenz_plot"])
    assert result["_visual_observation"] == expected["visual_observation"]
    schema = json.loads(prompt.rsplit("with this structure:", 1)[1])
    assert next(iter(schema)) == "visual_observation"
    assert len(calls[0]["messages"]) == 2
    assert all("response_format" not in req for req in calls[:-1])
    assert calls[-1]["response_format"] == {"type": "json_object"}
    assert all(req["tools"] == llm.TOOL_SCHEMAS and req["tool_choice"] == "auto" for req in calls[:-1])
    assert "tools" not in calls[-1] and "tool_choice" not in calls[-1]
    history = calls[-1]["messages"]
    assert history[:2] == calls[0]["messages"]
    urls = [part["image_url"]["url"] for message in history if isinstance(message.get("content"), list)
            for part in message["content"] if part["type"] == "image_url"]
    assert urls == [llm._image_data_url(image), llm._image_data_url(zoom)]
    events = [row for row in trace if row["event"] == "assistant_message"]
    assert len(events) == 3 and any(row["event"] == "invalid_decision" for row in trace)
    assert all(row["elapsed_seconds"] >= 0 and row["usage"]["total_tokens"] == 42 for row in events)


@pytest.fixture
def ate_csv(tmp_path):
    csv = tmp_path / "beats.csv"
    pd.DataFrame({"r_timestamp": pd.date_range(START, periods=241, freq="s"),
                  "rr_prev_ms": 1000, "valid": True}).to_csv(csv, index=False)
    return csv


def test_ate_waves_and_dfs(tmp_path, monkeypatch, ate_csv):
    barriers = {1: threading.Barrier(2), 2: threading.Barrier(4)}
    order = []
    figure = plots.plt.figure

    def checked_figure(*args, **kwargs):
        assert plots.PLOT_LOCK.locked()
        return figure(*args, **kwargs)

    monkeypatch.setattr(plots.plt, "figure", checked_figure)

    class Script:
        def run_ate_node(self, *, image_path, prompt, tool_handler):
            node = tool_handler.__self__.node
            order.append(node.node_id)
            if workers > 1:
                with Image.open(image_path) as png:
                    assert png.size == (1540, 550)
                if node.depth:
                    assert "planned_siblings" in prompt
                    barriers[node.depth].wait(timeout=10)
                assert tool_handler("get_rr_summary", {})["ok"]
                if node.depth == 1:
                    lorenz = tool_handler("get_lorenz_plot", {})
                    with Image.open(lorenz["image_path"]) as png:
                        assert png.size == (1540, 550)
            else:
                assert "planned_siblings" not in prompt
            return decision(node, node.depth < 2)

    ids = ["root", "root_01", "root_02", "root_01_01", "root_01_02", "root_02_01", "root_02_02"]
    for workers in (4, 1):
        order.clear()
        out = tmp_path / str(workers)
        config = agent.ATEConfig(ate_csv, out, min_node_minutes=0, ate_workers=workers)
        tree = agent.run_ate(config, provider=ContextualATEProvider(Script()))
        assert [row["node_id"] for row in tree["nodes"]] == ids
        assert [row["children"] for row in tree["nodes"][:3]] == [ids[1:3], ids[3:5], ids[5:]]
        index = json.loads(Path(tree["outputs"]["data_repository_index"]).read_text())["artifacts"]
        assert [int(row["artifact_id"].split("_")[-1]) for row in index] == list(range(1, len(index) + 1))
        assert all(Path(row["path"]).is_file() for row in index)
        contexts = [json.loads(Path(row["memory"]["regional_summary"]["ate_context"]).read_text())
                    for row in tree["nodes"]]
        if workers == 4:
            assert set(order[1:3]) == set(ids[1:3])
            assert contexts[1]["planned_siblings"]["following"]["start"] == tree["nodes"][2]["start_time"]
            assert contexts[2]["planned_siblings"]["preceding"]["regional_rhythm_label"] == agent.REGIONAL_RHYTHM_LABELS[0]
            with Image.open(tree["segmented_figure"]) as png:
                assert png.size == (2080, 780)
        else:
            assert order == [ids[i] for i in (0, 1, 3, 4, 2, 5, 6)]
            assert contexts[4]["preceding_region"]["node_id"] == "root_01_01"


def test_ate_dynamic_queue_starts_children_before_slow_sibling(tmp_path, ate_csv):
    slow_started = threading.Event()
    child_started = threading.Event()

    def respond(*, image_path, prompt, tool_handler):
        node = tool_handler.__self__.node
        if node.node_id == "root_01":
            slow_started.set()
            assert child_started.wait(timeout=10), "fast subtree waited for the slow sibling"
        elif node.node_id == "root_02":
            assert slow_started.wait(timeout=10)
        elif node.node_id == "root_02_01":
            assert "planned_siblings" in prompt
            child_started.set()
        return decision(node, node.depth < 2)

    config = agent.ATEConfig(ate_csv, tmp_path / "queue", min_node_minutes=0, ate_workers=2)
    result = agent.run_ate(config, provider=NS(run_ate_node=respond))
    assert child_started.is_set()
    assert result["nodes"][0]["children"] == ["root_01", "root_02"]
    assert result["node_count"] == 7


def test_ate_max_depth_auto_leaf_skips_llm(tmp_path, ate_csv):
    calls = []

    def respond(*, image_path, prompt, tool_handler):
        node = tool_handler.__self__.node
        calls.append(node.node_id)
        assert node.depth < 2
        return decision(node, True)

    out = tmp_path / "depth"
    config = agent.ATEConfig(ate_csv, out, max_depth=2, min_node_minutes=0)
    tree = agent.run_ate(config, provider=NS(run_ate_node=respond))
    assert sorted(calls) == ["root", "root_01", "root_02"]
    assert len(tree["leaf_nodes"]) == 4
    expected = [agent.REGIONAL_RHYTHM_LABELS[0], agent.REGIONAL_RHYTHM_LABELS[2]] * 2
    for leaf, label in zip(tree["leaf_nodes"], expected):
        assert leaf["depth"] == 2 and leaf["decision"] == "CONFIRM_LEAF"
        assert leaf["state"] == "open" and leaf["confidence"] == "medium"
        hypothesis = leaf["memory"]["regional_summary"]
        assert hypothesis["regional_rhythm_label"] == hypothesis["dominant_rhythm"] == label
        assert hypothesis["hypothesis_version"] == 1
        folder = out / "data_repository" / "nodes" / leaf["node_id"]
        log = json.loads((folder / "node_auto_leaf.json").read_text())
        assert log["depth"] == log["max_depth"] == 2
        assert "max_depth (2)" in log["reason"]
        assert not (folder / "node_decision.json").exists()


def test_consolidate_adjacent_same_label_leaves():
    nodes = {}

    def add(node_id, start, end, label=None):
        parent_id = node_id.rpartition("_")[0] or None
        node = agent._new_node(
            node_id=node_id, parent_id=parent_id, depth=node_id.count("_"),
            start=START + pd.Timedelta(minutes=start), end=START + pd.Timedelta(minutes=end),
            dataset_start=START, node_type="region" if parent_id else "root",
        )
        nodes[node_id] = node
        if parent_id:
            nodes[parent_id].children.append(node_id)
        if label is not None:
            agent._apply_decision(node, {
                "decision": "CONFIRM_LEAF",
                "rhythm_hypothesis": {"regional_rhythm_label": label},
            })

    a, b, c = agent.REGIONAL_RHYTHM_LABELS[:3]
    add("root", 0, 16)
    add("root_01", 0, 14)
    add("root_01_01", 0, 1, a)
    add("root_01_02", 1, 14)
    add("root_01_02_01", 1, 3, a)
    add("root_01_02_02", 3, 5, b)
    add("root_01_02_03", 5, 7, c)
    add("root_01_02_04", 7, 14)
    add("root_01_02_04_01", 7, 11)
    add("root_01_02_04_01_01", 7, 9, c)
    add("root_01_02_04_01_02", 9, 11, a)
    add("root_01_02_04_02", 11, 14, b)
    add("root_02", 14, 16, c)

    merges = agent.consolidate_adjacent_same_label_leaves(nodes, START)
    assert [m["absorbed_node_id"] for m in merges] == ["root_01_01", "root_01_02_04_01_01"]
    assert nodes["root"].children == ["root_01_02", "root_02"]
    assert nodes["root_01_02_04"].children == ["root_01_02_04_01_02", "root_01_02_04_02"]
    for survivor, entry in zip(("root_01_02_01", "root_01_02_03"), merges):
        assert entry["survivor_node_id"] == survivor
        assert nodes[survivor].revision_history == [entry]
        assert nodes[survivor].memory.provenance["merged_adjacent_leaves"] == [entry]

    visited = []

    def check(node, depth):
        visited.append(node.node_id)
        assert node.depth == node.memory.interval["depth"] == depth
        for edge in ("start", "end"):
            timestamp = getattr(node, f"{edge}_time")
            assert node.memory.interval[f"{edge}_time"] == format_ts(timestamp)
            expected_ms = (timestamp - START).total_seconds() * 1000
            assert node.memory.interval[f"{edge}_ms"] == getattr(node, f"{edge}_ms") == expected_ms
        if node.node_type == "leaf":
            assert not node.children
            return [node.memory.regional_summary["regional_rhythm_label"]]
        assert len(node.children) >= 2
        cursor = node.start_time
        labels = []
        for child_id in node.children:
            child = nodes[child_id]
            assert child.parent_id == node.node_id and child.start_time == cursor
            labels.extend(check(child, depth + 1))
            cursor = child.end_time
        assert cursor == node.end_time
        return labels

    assert check(nodes["root"], 0) == [a, b, c, a, b, c]
    assert sorted(visited) == sorted(nodes)
    assert agent.consolidate_adjacent_same_label_leaves(nodes, START) == []


@pytest.mark.parametrize("uniform", [False, True])
def test_ate_consolidation_and_resume(tmp_path, ate_csv, uniform):
    def respond(*, image_path, prompt, tool_handler):
        node = tool_handler.__self__.node
        response = decision(node, node.depth < 2)
        if uniform or node.node_id == "root_02_01":
            response["rhythm_hypothesis"]["regional_rhythm_label"] = agent.REGIONAL_RHYTHM_LABELS[2]
        elif node.node_id == "root_02_02":
            response["rhythm_hypothesis"]["regional_rhythm_label"] = agent.REGIONAL_RHYTHM_LABELS[0]
        return response

    out = tmp_path / "merge"
    config = agent.ATEConfig(ate_csv, out, min_node_minutes=0)
    tree = agent.run_ate(config, provider=NS(run_ate_node=respond))
    leaves = tree["leaf_nodes"]
    assert tree["node_count"] == len(tree["nodes"])
    if uniform:
        assert tree["node_count"] == 1 and tree["merged_leaf_count"] == 3
        assert tree["nodes"] == leaves
        root = leaves[0]
        assert root["node_id"] == "root" and root["children"] == []
        assert root["decision"] == "CONFIRM_LEAF" and root["mode"] == "leaf_resolution"
        assert root["memory"]["regional_summary"]["regional_rhythm_label"] == agent.REGIONAL_RHYTHM_LABELS[2]
        assert len(root["revision_history"]) == 3
        assert root["revision_history"] == root["memory"]["provenance"]["merged_adjacent_leaves"]
    else:
        assert tree["node_count"] == 5 and tree["merged_leaf_count"] == 1
        assert [leaf["node_id"] for leaf in leaves] == ["root_01_01", "root_01_02", "root_02_02"]
        assert tree["nodes"][0]["children"] == ["root_01", "root_02_02"]
        assert tree["nodes"][1]["end_ms"] == leaves[1]["end_ms"] == leaves[2]["start_ms"] == 180000

    checkpoints = {p: p.stat().st_mtime_ns for p in (out / "data_repository" / "nodes").glob("*/node_decision.json")}
    assert len(checkpoints) == 7
    resume = agent.ATEConfig(ate_csv, out, min_node_minutes=0, ate_workers=1, resume=True)
    replay = agent.run_ate(resume, provider=NS(run_ate_node=pytest.fail))
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in checkpoints.items())
    fields = ("node_id", "children", "depth", "start_ms", "end_ms", "revision_history")
    assert [[row[key] for key in fields] for row in replay["nodes"]] == [
        [row[key] for key in fields] for row in tree["nodes"]
    ]


def test_ate_resume_reuses_completed_nodes(tmp_path, ate_csv):
    out = tmp_path / "ate"
    nodes = out / "data_repository" / "nodes"
    ids = ["root", "root_01", "root_02", "root_01_01", "root_01_02", "root_02_01", "root_02_02"]

    class Script:
        def __init__(self, fail_on=None):
            self.fail_on = fail_on
            self.calls = []

        def run_ate_node(self, *, image_path, prompt, tool_handler):
            node = tool_handler.__self__.node
            self.calls.append(node.node_id)
            if node.node_id == self.fail_on:
                raise RuntimeError("429 quota")
            response = decision(node, node.depth < 2)
            summary = tool_handler("get_rr_summary", {})
            assert summary["ok"]
            response["_llm_execution_trace"] = [{"event": "tool_call", "result": summary}]
            if node.depth:
                response["_visual_observation"] = response.pop("visual_observation")
            return response

    config = agent.ATEConfig(ate_csv, out, min_node_minutes=0, ate_workers=4)
    with pytest.raises(RuntimeError, match="429 quota"):
        agent.run_ate(config, provider=ContextualATEProvider(Script("root_01_02")))
    completed = {path.parent.name for path in nodes.glob("*/node_decision.json")}
    assert set(ids[:3]) <= completed
    assert "root_01_02" not in completed
    protected = {path: path.stat().st_mtime_ns for name in completed
                 for path in (nodes / name).rglob("*") if path.is_file() and path.name != "ate_observation.json"}

    resume = agent.ATEConfig(ate_csv, out, min_node_minutes=0, ate_workers=4, resume=True)
    script = Script()
    result = agent.run_ate(resume, provider=ContextualATEProvider(script, resume=True))
    assert sorted(script.calls) == sorted(set(ids) - completed)
    assert all(path.stat().st_mtime_ns == stamp for path, stamp in protected.items())
    tree = json.loads((out / "het_tree.json").read_text())
    assert tree["config"]["resume"] is True
    assert tree["node_count"] == result["node_count"]
    assert tree["node_count"] == 7
    assert [row["node_id"] for row in tree["nodes"]] == ids
    index = json.loads((out / "data_repository_index.json").read_text())["artifacts"]
    artifacts = {row["artifact_id"]: row for row in index}
    assert len(artifacts) == len(index)
    assert all(Path(row["path"]).is_file() for row in index)
    for row in tree["nodes"]:
        memory = row["memory"]
        assert "rr_summary" in memory["observations"][0]
        assert any(obs.get("type") == "llm_visual_observation" for obs in memory["observations"])
        assert Path(memory["regional_summary"]["ate_context"]).is_file()
        assert [action["tool_name"] for action in memory["artifact_refs"]] == ["node_rr_trend", "get_rr_summary"]
        assert all(artifacts[action["output_id"]]["node_id"] == row["node_id"] for action in memory["artifact_refs"])
        deps = [artifacts[key] for key in memory["provenance"]["depends_on"]]
        assert [dep["kind"] for dep in deps] == ["figure", "tool_output", "llm_raw_response"]
        assert all(dep["node_id"] == row["node_id"] for dep in deps)
        kinds = {item["kind"] for item in index if item["node_id"] == row["node_id"]}
        assert {"llm_normalized_decision", "prompt", "ate_context", "llm_trace"} <= kinds

    stale = nodes / "root_01" / "node_decision.json"
    payload = json.loads(stale.read_text())
    payload["review_end"] = format_ts(START)
    stale.write_text(json.dumps(payload))
    (nodes / "root_02" / "llm_raw_response.json").unlink()
    script = Script()
    dfs = agent.ATEConfig(ate_csv, out, min_node_minutes=0, ate_workers=1, resume=True)
    repaired = agent.run_ate(dfs, provider=ContextualATEProvider(script, resume=True))
    assert script.calls == ["root_01"]
    assert json.loads(stale.read_text())["review_end"] == tree["nodes"][1]["end_time"]
    assert repaired["node_count"] == 7
    artifacts = json.loads((out / "data_repository_index.json").read_text())["artifacts"]
    fallback = repaired["nodes"][2]["memory"]["provenance"]["depends_on"][-1]
    assert next(row["kind"] for row in artifacts if row["artifact_id"] == fallback) == "llm_normalized_decision"


@pytest.mark.parametrize("sizes,keep", [
    ([1, 2, 3, 4, 5] * 22 + list(range(10, 25)), 12),
    ([1] * 110 + [9, 10, 11], 2),
    ([1, 2, 3] * 40, 12),
])
def test_overflow_conservation(tmp_path, sizes, keep):
    times = pd.date_range(START, periods=sum(sizes), freq="s")
    orders = list(range(len(times)))
    frame = pd.DataFrame({"beat_order": orders, "r_timestamp": times, "rr_prev_ms": 900})
    node = NS(node_id="leaf", start_time=times[0], end_time=times[-1], memory=NodeMemory.empty())
    bid = "leaf__local_rr_morph_overflow"

    def prepare(cls):
        tools = cls(frame, DataRepository(tmp_path, tmp_path / "unused"), node, edf_path=None)
        tools.buckets[bid] = LeafBucket(bid, "morphology_overflow", orders,
                                          features={"bucket_method": "local_rr_morphology_overflow"})
        offset = 0
        for i, size in enumerate(sizes):
            tools.template_profiles[i] = {"template_id": i, "beat_orders": orders[offset:offset + size]}
            offset += size
        return tools

    tools = prepare(TrendLeafTools)
    result = tools.expand_overflow_templates(bid, max_expanded_templates=12, min_template_beats=10)
    assert result["exposed_template_count"] == keep
    assert len(result["child_bucket_ids"]) == keep + 1 <= 13
    assert list(result["child_counts"].values())[:-1] == sorted(sizes, reverse=True)[:keep]
    assert sorted(order for b in tools.buckets.values() for order in b.beat_orders) == orders
    tail = tools.buckets[bid + "__tail"]
    assert tail.features["bucket_method"] == "overflow_tail"
    assert tail.features["bucket_method"] not in OVERFLOW_METHODS
    with pytest.raises(ValueError, match="overflow"):
        tools.expand_overflow_templates(tail.bucket_id)
    assert prepare(AdaptiveLeafTools).expand_overflow_templates(bid)["child_counts"] == result["child_counts"]
    assert prepare(TrendLeafTools).expand_overflow_templates(bid)["exposed_template_count"] == len(sizes)


def test_bottom_up_aggregation(tmp_path, monkeypatch):
    ate, leaf = tmp_path / "tree.json", tmp_path / "leaf_resolution"
    leaf.mkdir()
    combined = leaf / "combined_leaf_beats.csv"
    manifest = {"het_tree": str(ate), "nodes": {}}
    rows, nodes = [], []
    children = {"root": ["root_01", "root_02"], "root_01": ["a", "b"], "root_02": ["c", "d"]}

    def build(node_id, parent_id, depth, start, end):
        kids = children.get(node_id, [])
        node = dict(node_id=node_id, parent_id=parent_id, depth=depth, children=kids,
                    node_type="region" if kids else "leaf", mode="ate" if kids else "leaf_resolution",
                    state="open", start_ms=start * 1000, end_ms=end * 1000,
                    start_time=str(START + pd.Timedelta(seconds=start)),
                    end_time=str(START + pd.Timedelta(seconds=end)))
        nodes.append(node)
        if kids:
            mid = (start + end) // 2
            build(kids[0], node_id, depth + 1, start, mid)
            build(kids[1], node_id, depth + 1, mid, end)
            return
        folder = leaf / node_id
        folder.mkdir()
        beats = folder / "beats.csv"
        local_beats = [dict(node_id=node_id, beat_order=i, timestamp=str(START + pd.Timedelta(seconds=i)),
                     final_symbol="V" if i in (39, 40, 41) else "N") for i in range(start, end)]
        pd.DataFrame(local_beats).to_csv(beats, index=False)
        rows.extend(local_beats)
        manifest["nodes"][node_id] = {"status": "complete"}
        (folder / "trial_result.json").write_text(json.dumps({"updated_node": node, "decision": {
            "summary": {"termination": "resolved"}, "outputs": {"leaf_beats_csv": str(beats)}}}))

    build("root", None, 0, 0, 80)
    pd.DataFrame(rows).to_csv(combined, index=False)
    ate.write_text(json.dumps({"nodes": nodes[::-1], "beats_csv": str(combined), "edf_path": str(combined)}))
    (leaf / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(evidence, "read_edf_start_time", lambda _: START)
    monkeypatch.setattr(evidence, "read_edf_duration_seconds", lambda _: 80)
    monkeypatch.setattr(evidence, "read_edf_ecg_channel_count", lambda _: 1)
    barrier = threading.Barrier(2)

    def respond(*, prompt):
        if "boundary_candidates" in prompt:
            return {"action": "reconcile_done"}
        node_id = json.JSONDecoder().raw_decode(prompt.split("Current node:\n")[1])[0]["node_id"]
        if node_id == "root":
            assert set(finished) == {"root_01", "root_02"}
        elif workers > 1:
            barrier.wait(timeout=10)
        finished.append(node_id)
        return {"node_id": node_id, "schema": AGGREGATION_SCHEMA, "decision": "AGGREGATION_DONE"}

    roots = []
    for workers in (1, 4):
        finished = []
        path = run_aggregation(ate, leaf, tmp_path / str(workers), max_workers=workers,
                             provider=NS(model="offline", run_aggregation_node=respond))
        tree = json.loads(path.read_text())
        assert list(tree["decisions"]) == ["root_01", "root_02", "root"]
        assert list(tree["event_evidence"])[-3:] == list(tree["decisions"])
        root = tree["event_evidence"]["root"]
        assert root["leaf_ids"] == ["a", "b", "c", "d"] and root["beat_count"] == 80
        roots.append((root["event_counts"], json.loads(Path(root["sources_json"]).read_text()),
                      json.loads(Path(root["summary_json"]).read_text())))
    assert roots[0] == roots[1]
    assert roots[0][0]["ventricular_runs"] == 1
    assert any(row["crosses_child_boundary"] for row in roots[0][1]["events"])
