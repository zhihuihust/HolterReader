#!/usr/bin/env python3
"""Build HolterReader event evidence and aggregate the completed leaves."""
from __future__ import annotations

import argparse
from holter_reader.config import add_controller_options, resolve_api_key, resolve_base_url, resolve_model
import hashlib
import json
from dataclasses import replace
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from holter_reader.preprocessing.recording_reader import recording_path
from holter_reader.workspace.het import HETNode
from holter_reader.workspace.repository import DataRepository
from holter_reader.aggregation.aggregation_llm import OpenAICompatibleAggregationProvider
from holter_reader.aggregation.reconciliation import run_aggregation_node
from holter_reader.aggregation.evidence_tools import EvidenceTools


def _source(value: str, tree_path: Path, *, recording: bool = False) -> Path:
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        tree_path.parent / path, Path.cwd() / path]
    for candidate in candidates:
        if recording:
            candidate = recording_path(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"ATE source not found: {value}")


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _leaf_fingerprint(leaf_dir: Path, manifest: dict) -> str:
    """Bind to leaf results, excluding attempt history and resume bookkeeping."""
    nodes = []
    for node_id, record in sorted(manifest["nodes"].items()):
        trial_path = leaf_dir / node_id / "trial_result.json"
        trial = json.loads(trial_path.read_text(encoding="utf-8"))
        beats_path = Path(trial["decision"]["outputs"]["leaf_beats_csv"])
        nodes.append((node_id, record.get("status"), record.get("completion"), _fingerprint(beats_path)))
    stable = {"nodes": nodes, "model": manifest.get("model"), "strategy": manifest.get("strategy")}
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode("utf-8")).hexdigest()


_node = HETNode.from_dict


def run_aggregation(het_tree: Path, leaf_dir: Path, out: Path, *, provider=None, max_workers: int = 4,
                    no_bea: bool = False, controller: argparse.Namespace | None = None) -> Path:
    """Finalize leaf evidence, then reconstruct and summarize parent events."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")
    het_tree, leaf_dir, out = (path.expanduser().resolve() for path in
                                  (het_tree, leaf_dir, out))
    tree = json.loads(het_tree.read_text(encoding="utf-8"))
    leaf_manifest_path = leaf_dir / "manifest.json"
    manifest = json.loads(leaf_manifest_path.read_text(encoding="utf-8"))
    combined_path = leaf_dir / "combined_leaf_beats.csv"
    if not combined_path.is_file():
        raise ValueError("All HolterReader leaves must complete before Aggregation")
    if Path(manifest["het_tree"]).resolve() != het_tree:
        raise ValueError("HolterReader Leaf manifest belongs to another ATE tree")
    nodes = {raw["node_id"]: _node(raw) for raw in tree["nodes"]}
    leaves = [node for node in nodes.values() if node.node_type == "leaf" and node.mode == "leaf_resolution"]
    if not leaves or any(manifest.get("nodes", {}).get(node.node_id, {}).get("status") != "complete"
                         for node in leaves):
        raise ValueError("HolterReader Leaf manifest does not mark every ATE leaf complete")
    aggregation_mode = "flat_no_bea" if no_bea else "hierarchical"
    signature = {"aggregation_mode": aggregation_mode, "het_tree_sha256": _fingerprint(het_tree),
                 "leaf_manifest_sha256": _leaf_fingerprint(leaf_dir, manifest),
                 "combined_leaf_beats_sha256": _fingerprint(combined_path),
                 "model": getattr(provider, "model", None) if controller is None or no_bea else controller.model}
    manifest_path = out / "aggregation_manifest.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("inputs") != signature:
            raise ValueError("Existing Aggregation output belongs to different inputs")
        if previous.get("status") == "complete" and Path(previous.get("tree", "")).is_file():
            return Path(previous["tree"])
    out.mkdir(parents=True, exist_ok=True)
    beats = pd.read_csv(combined_path, encoding="utf-8-sig", low_memory=False)
    if not {"node_id", "beat_order", "final_symbol"} <= set(beats.columns):
        raise ValueError("Combined Leaf CSV lacks node_id, beat_order or final_symbol")
    if beats["beat_order"].duplicated().any() or beats["final_symbol"].isna().any():
        raise ValueError("Combined Leaf CSV contains duplicate beats or missing labels")
    if set(beats["node_id"].astype(str)) != {node.node_id for node in leaves}:
        raise ValueError("Combined Leaf CSV does not cover exactly the ATE leaves")
    store = DataRepository(out / "data_repository", _source(tree["beats_csv"], het_tree),
                         edf_path=_source(tree["edf_path"], het_tree, recording=True))
    limitations = list(tree.get("analysis_limitations", []))
    unresolved_leaves = []
    evidence: dict = {
        node.node_id: {"status": node.mode, "beat_count": 0, "leaf_ids": [],
                       "limitations": [item for item in limitations if item["node_id"] == node.node_id]}
        for node in nodes.values() if node.mode in {"quality_limited", "budget_limited"}
    }
    roots = [node for node in nodes.values() if node.parent_id is None]
    if len(roots) != 1:
        raise ValueError("HET must have exactly one root")
    for node in leaves:
        trial = json.loads((leaf_dir / node.node_id / "trial_result.json").read_text(encoding="utf-8"))
        if trial["decision"]["summary"].get("termination") != "resolved":
            raise ValueError(f"Unresolved leaf: {node.node_id}")
        updated = _node(trial["updated_node"])
        if updated.node_id != node.node_id:
            raise ValueError(f"Trial node ID mismatch: {node.node_id}")
        nodes[node.node_id] = updated
        leaf_summary = trial["decision"]["summary"]
        completion = leaf_summary.get("completion")
        if completion and completion != "all_buckets_resolved" and leaf_summary.get("symbol_counts", {}).get("U"):
            unresolved_leaves.append({"node_id": node.node_id, "start_time": trial["updated_node"]["start_time"],
                "end_time": trial["updated_node"]["end_time"], "reason": "leaf resolution stopped early with unclassified beats remaining",
                "unknown_beat_count": leaf_summary["symbol_counts"]["U"]})
        updated.memory.regional_summary["leaf_status"] = "done"
        if no_bea:
            evidence[updated.node_id] = {"status": "finalized", "leaf_ids": [updated.node_id],
                                         "limitations": [], "trial": str(leaf_dir / updated.node_id / "trial_result.json")}
            continue
        leaf_beats = beats.loc[beats["node_id"].astype(str) == node.node_id].drop(columns="node_id")
        target = store.root / "nodes" / node.node_id / "leaf_resolution" / "leaf_beats.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        leaf_beats.to_csv(target, index=False)
        store.register("leaf_beats", target, node_id=node.node_id,
                       metadata={"source": str(combined_path)})
        EvidenceTools(updated, nodes, store, evidence, combined_path).run_event_stats(leaf_beats)
    levels = defaultdict(list)
    for node in nodes.values():
        if not node.children:
            continue
        if any(child_id not in nodes for child_id in node.children):
            raise ValueError(f"Missing child of {node.node_id}")
        if any(nodes[child_id].depth <= node.depth for child_id in node.children):
            raise ValueError(f"Invalid child depth for {node.node_id}")
        levels[node.depth].append(node)

    if levels and not no_bea and provider is None and controller is not None:
        provider = OpenAICompatibleAggregationProvider(
            model=resolve_model(controller.model), base_url=resolve_base_url(controller.base_url),
            api_key=resolve_api_key(controller.api_key_env))

    def aggregate(node):
        # Child entries are finalized. Each worker publishes only its own new entry.
        tools = EvidenceTools(node, nodes, store, evidence.copy(), combined_path)
        decision = run_aggregation_node(node, nodes, store, provider, tools)
        return node.node_id, decision, tools.evidence.get(node.node_id)

    decisions = {}
    if no_bea:
        # Give the statistics tool a flat view. Preserve the original HET edges and h_i.
        root = nodes[roots[0].node_id]
        terminal = sorted((n for n in nodes.values() if not n.children), key=lambda n: n.start_time)
        flat = replace(root, children=[n.node_id for n in terminal if n is not root])
        tools = EvidenceTools(flat, nodes, store, evidence, combined_path)
        tools.run_event_stats(beats.sort_values("beat_order"))
        levels.clear()
        decisions[root.node_id] = {
            "decision": "AGGREGATION_DONE", "aggregation_mode": aggregation_mode,
            "rhythm_description": root.memory.regional_summary.get("rhythm_description", ""),
            "supporting_evidence": root.memory.supporting_evidence,
            "outputs": {"event_summary_json": evidence[root.node_id]["summary_json"]},
        }

    for depth in sorted(levels, reverse=True):
        level_nodes = sorted(levels[depth], key=lambda node: node.node_id)
        if max_workers > 1 and len(level_nodes) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(level_nodes))) as executor:
                results = list(executor.map(aggregate, level_nodes))
        else:
            results = [aggregate(node) for node in level_nodes]
        # map preserves input order even when the last sibling finishes first.
        for node_id, decision, entry in results:
            decisions[node_id] = decision
            if entry is not None:
                evidence[node_id] = entry
        for node_id, decision, entry in results:
            if decision.get("decision") != "AGGREGATION_DONE" or entry is None:
                manifest_path.write_text(json.dumps({"schema": "holter_reader_aggregation_v1",
                    "status": "failed", "inputs": signature, "decisions": decisions},
                    ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                error = decision.get("error") or "missing event evidence"
                raise RuntimeError(f"HolterReader Aggregation failed at {node_id}: {error}")
    roots = [node for node in nodes.values() if node.parent_id is None]
    if len(roots) != 1 or (len(nodes) > 1 and roots[0].node_id not in decisions):
        raise ValueError("ATE tree has no unique aggregated root")
    if not decisions:
        # A one-leaf tree has no parent on which aggregation can run.
        root = roots[0]
        decisions[root.node_id] = {"decision": "AGGREGATION_DONE", "passthrough": True,
            "rhythm_description": root.memory.regional_summary.get("rhythm_description", ""),
            "supporting_evidence": root.memory.supporting_evidence,
            "outputs": {"event_summary_json": evidence[root.node_id]["summary_json"]}}
    for node_id, entry in evidence.items():
        if entry.get("summary_json"):
            memory = nodes[node_id].memory
            memory.clinical_evidence["event_statistics"] = entry
            memory.artifact_refs.append({"tool_name": "event_stats",
                                         "summary_json": entry["summary_json"],
                                         "sources_json": entry.get("sources_json")})
    tree_path = out / "aggregated_het.json"
    tree_path.write_text(json.dumps({"schema": "holter_reader_aggregation_v1",
        "aggregation_mode": aggregation_mode, "source_het_tree": str(het_tree), "root_id": roots[0].node_id,
        "inputs": signature, "edf_path": str(store.edf_path),
        "nodes": [node.to_dict() for node in nodes.values()], "decisions": decisions,
        "event_evidence": evidence, "analysis_limitations": [*limitations, *unresolved_leaves]},
        ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    store.write_index(out / "data_repository_index.json")
    manifest_path.write_text(json.dumps({"schema": "holter_reader_aggregation_v1",
        "status": "complete", "inputs": signature, "tree": str(tree_path),
        "aggregated_nodes": list(decisions)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return tree_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--het-tree", required=True, type=Path)
    parser.add_argument("--leaf-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    add_controller_options(parser)
    parser.add_argument("--no-bea", action="store_true", help="Compute event evidence directly at the root")
    parser.add_argument("--max-workers", type=int, default=4)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    try:
        path = run_aggregation(args.het_tree, args.leaf_dir, args.out, controller=args,
                               max_workers=args.max_workers, no_bea=args.no_bea)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"HolterReader Aggregation tree ready: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
