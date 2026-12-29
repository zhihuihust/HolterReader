#!/usr/bin/env python3
"""Resolve the confirmed leaves of a saved HET with resumable token accounting."""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from holter_reader.config import add_controller_options, resolve_api_key
from holter_reader.rhythm import AF_LIKE, normalize_rhythm_label

from holter_reader.leaf_resolution.prepare import prepare_trial
from holter_reader.workspace.repository import DataRepository
from holter_reader.leaf_resolution.risk_screening import RiskConfig
from holter_reader.leaf_resolution.engine import run_local_rr_leaf
from holter_reader.leaf_resolution.resolver import resolve_leaf
from holter_reader.leaf_resolution.leaf_tools import resolve_trend_leaf
from holter_reader.leaf_resolution.af_resolver import resolve_af_leaf
from holter_reader.leaf_resolution.provider import LeafDecisionProvider, LeafTokenBudgetProvider



def _archive_attempt(trial_dir: Path, termination: str | None, record: dict) -> dict:
    out, node_id = trial_dir.parent, trial_dir.name
    archive_root = out / "previous_attempts"
    archive_root.mkdir(parents=True, exist_ok=True)
    attempt_number = 1
    while (archive_root / f"{node_id}_attempt_{attempt_number:03d}").exists():
        attempt_number += 1
    archive = archive_root / f"{node_id}_attempt_{attempt_number:03d}"
    trial_dir.rename(archive)
    for artifact in archive.rglob("*.json"):
        content = artifact.read_text(encoding="utf-8")
        if str(trial_dir) in content:
            artifact.write_text(content.replace(str(trial_dir), str(archive)), encoding="utf-8")
    tokens = int(record.get("tokens") or 0)
    if not tokens:
        for trace_name in ("live_trace.json", "af_live_trace.json"):
            path = archive / "data_repository" / "nodes" / node_id / "resolution" / trace_name
            if path.is_file():
                trace = json.loads(path.read_text(encoding="utf-8"))
                tokens = sum(int(row.get("total_tokens") or 0) for row in trace.get("usage_log", []))
                break
    return {"trial_dir": str(archive), "termination": termination, "tokens": tokens}


def _leaf_record(trial_dir: Path, trial: dict, source: str, beat_count: int) -> dict:
    record = {"trial_dir": str(trial_dir), "source": source, "beat_count": beat_count}
    try:
        decision = trial["decision"]
        metrics = json.loads(Path(decision["metrics_path"]).read_text(encoding="utf-8"))
        termination = decision["summary"].get("termination")
        record.update(status="complete" if termination == "resolved" else "unresolved",
                      decision=decision["decision"], termination=termination,
                      completion=decision["summary"].get("completion"),
                      llm_rounds=metrics["llm_rounds"], tool_attempts=metrics["active_tool_attempts"],
                      tokens=metrics["llm_token_totals"]["total_tokens"])
    except Exception as exc:
        record.update(status="invalid_trial", error=f"{type(exc).__name__}: {exc}")
    return record


def _uses_af_resolver(strategy: str, label: str | None) -> bool:
    return strategy != "local_rr" and normalize_rhythm_label(label) == AF_LIKE


def _run_new_leaf(args, data: dict, trial_dir: Path, key: str, budget: int) -> dict:
    node = data["node"]
    provider = None
    try:
        trial_dir.mkdir(parents=True, exist_ok=True)
        store = DataRepository(trial_dir / "data_repository", data["beats_csv"], edf_path=data["edf_path"])
        is_af = _uses_af_resolver(args.strategy, node.memory.regional_summary.get("regional_rhythm_label"))
        provider = LeafDecisionProvider(
            api_key=key, model=args.model, base_url=args.base_url, temperature=0.6, top_p=0.95,
            timeout_seconds=240, thinking="disabled", allow_image_upload=not is_af,
            accept_first_json_action=True)
        provider = LeafTokenBudgetProvider(provider, max_tokens=budget)
        inputs = (node, data["frame"], store, provider)
        options = {"edf_path": data["edf_path"], "max_rounds": args.leaf_max_rounds}
        if is_af:
            decision = resolve_af_leaf(*inputs, **options, adaptive=args.strategy == "resolver")
        elif args.strategy == "local_rr":
            decision = run_local_rr_leaf(*inputs, **options, mode="agent", risk_config=RiskConfig(),
                                    per_bucket_tool_budget=args.per_bucket_tool_budget or None,
                                    leaf_tool_budget=args.leaf_tool_budget or None,
                                    allow_image_upload=False)
        else:
            run_leaf = resolve_leaf if args.strategy == "resolver" else resolve_trend_leaf
            decision = run_leaf(*inputs, **options)
        trial = {"schema": "holter_reader_leaf_single_trial_v1", "mode": "agent", "strategy": args.strategy,
                 "source_het_tree": str(args.het_tree.expanduser().resolve()),
                 "beats_csv": str(data["beats_csv"]), "edf_path": str(data["edf_path"]),
                 "model": args.model, "decision": decision, "updated_node": node.to_dict()}
        store.write_index(trial_dir / "data_repository_index.json")
        (trial_dir / "trial_result.json").write_text(
            json.dumps(trial, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        return {"status": "failed", "beat_count": len(data["leaf"]), "trial_dir": str(trial_dir),
                "tokens": sum(int(row.get("total_tokens") or 0) for row in getattr(provider, "usage_log", [])),
                "error": f"{type(exc).__name__}: {exc}"}
    return _leaf_record(trial_dir, trial, "new", len(data["leaf"]))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--het-tree", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    add_controller_options(parser)
    parser.add_argument("--leaf-max-rounds", "--max-rounds", type=int, default=50)
    parser.add_argument("--strategy", choices=["resolver", "trend", "local_rr"], default="resolver")
    parser.add_argument("--per-bucket-tool-budget", type=int, default=0,
                        help="0 means no fixed per-bucket tool limit")
    parser.add_argument("--leaf-tool-budget", type=int, default=0,
                        help="0 means no fixed per-leaf tool limit")
    parser.add_argument("--max-leaf-tokens", type=int, default=500000,
                        help="Conservative per-leaf LLM token guard")
    parser.add_argument("--max-case-tokens", type=int, default=3000000,
                        help="Stop before starting another leaf when case usage reaches this cap")
    parser.add_argument("--max-workers", type=int, default=8,
                        help="Concurrent leaves (1 runs sequentially)")
    parser.add_argument("--max-new-leaves", type=int, default=0,
                        help="Stop after this many new leaves; 0 runs all remaining leaves")
    parser.add_argument("--retry-unresolved", action="store_true",
                        help="Archive failed, incomplete, or unresolved leaf output and retry it")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.leaf_max_rounds < 1 or args.max_case_tokens < 1:
        parser.error("Round and case token budgets must be positive")
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    if args.max_new_leaves < 0 or args.max_leaf_tokens < 1:
        parser.error("--max-new-leaves must be nonnegative and --max-leaf-tokens must be positive")
    root = Path.cwd()
    het_tree = args.het_tree.expanduser().resolve()
    out = args.out if args.out.is_absolute() else root / args.out
    tree = json.loads(het_tree.read_text(encoding="utf-8"))
    node_ids = [str(item["node_id"]) for item in tree.get("nodes") or []
                if item.get("node_type") == "leaf" and item.get("mode") in {"leaf_resolution", "micro"}]
    if not node_ids:
        parser.error("ATE tree has no leaves")
    prepared = {node_id: prepare_trial(het_tree=het_tree, node_id=node_id) for node_id in node_ids}
    node_ids.sort(key=lambda node_id: len(prepared[node_id]["leaf"]))
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "schema": "holter_reader_leaf_patient_batch_v1", "het_tree": str(het_tree),
        "model": args.model, "strategy": args.strategy,
        "node_count": len(node_ids),
        "node_order": node_ids, "nodes": {},
    }
    if (manifest["het_tree"] != str(het_tree)
            or manifest.get("model", args.model) != args.model
            or manifest.get("strategy", "local_rr") != args.strategy):
        parser.error("Existing manifest belongs to a different case")
    lock = threading.Lock()
    budget_changed = threading.Condition(lock)
    reserved = 0

    def save_locked() -> None:
        # Keep on-disk order independent of worker completion order.
        records = manifest["nodes"]
        manifest["nodes"] = {nid: records[nid] for nid in node_ids if nid in records}
        unresolved = [nid for nid, row in manifest["nodes"].items() if row["status"] == "unresolved"]
        if unresolved:
            manifest["unresolved_leaves"] = unresolved
        else:
            manifest.pop("unresolved_leaves", None)
        temp = manifest_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(manifest_path)

    # Account for every resumed leaf before admitting any new work. Archive only
    # attempts selected for retry, so a limited run leaves later trials intact.
    pending = []
    retries = {}
    for index, node_id in enumerate(node_ids, 1):
        trial_dir = out / node_id
        trial_path = trial_dir / "trial_result.json"
        trial = json.loads(trial_path.read_text(encoding="utf-8")) if trial_path.is_file() else None
        termination = ((trial or {}).get("decision", {}).get("summary") or {}).get("termination")
        if args.retry_unresolved and termination != "resolved" and trial_dir.exists() and any(trial_dir.iterdir()):
            retries[node_id] = termination
        elif trial is not None:
            record = _leaf_record(trial_dir, trial, "resumed_completed", len(prepared[node_id]["leaf"]))
            with lock:
                manifest["nodes"][node_id] = record
            continue
        elif trial_dir.exists() and any(trial_dir.iterdir()):
            with lock:
                manifest["nodes"].setdefault(node_id, {}).update(
                    status="incomplete_existing_output", trial_dir=str(trial_dir))
            print(f"[{index}/{len(node_ids)}] {node_id}: incomplete output; inspect before resuming", flush=True)
            continue
        pending.append((index, node_id))
    if args.max_new_leaves:
        pending = pending[:args.max_new_leaves]
    if pending:
        try:
            key = resolve_api_key(args.api_key_env)
        except ValueError as exc:
            parser.error(str(exc))
    with lock:
        manifest["node_order"] = node_ids
        manifest.pop("stop_reason", None)
        for _, node_id in pending:
            if node_id in retries:
                previous = _archive_attempt(out / node_id, retries[node_id], manifest["nodes"].pop(node_id, {}))
                manifest.setdefault("previous_attempts", {}).setdefault(node_id, []).append(previous)
        save_locked()

    def run_pending(entry: tuple[int, str]) -> None:
        nonlocal reserved
        index, node_id = entry
        # Reserve each in-flight leaf's allowance. Wait for unused tokens to be
        # returned instead of prematurely stopping a leaf on a partial budget.
        with budget_changed:
            while True:
                spent = sum(int(row.get("tokens") or 0) for row in manifest["nodes"].values())
                spent += sum(int(row.get("tokens") or 0)
                             for attempts in manifest.get("previous_attempts", {}).values() for row in attempts)
                remaining = args.max_case_tokens - spent - reserved
                if not reserved or remaining >= args.max_leaf_tokens:
                    break
                budget_changed.wait()
            if remaining <= 0:
                manifest["stop_reason"] = "case_token_budget"
                save_locked()
                return
            budget = min(args.max_leaf_tokens, remaining)
            reserved += budget
        record = None
        try:
            print(f"[{index}/{len(node_ids)}] {node_id}: {len(prepared[node_id]['leaf'])} beats", flush=True)
            record = _run_new_leaf(args, prepared[node_id], out / node_id, key, budget)
        finally:
            with budget_changed:
                reserved -= budget
                budget_changed.notify_all()
                if record is not None:
                    manifest["nodes"][node_id] = record
                    save_locked()
        print(f"  {node_id}: {record['status']} tokens={record.get('tokens')} {record.get('error', '')}", flush=True)

    if args.max_workers > 1 and len(pending) > 1:
        # Longest-processing-time-first avoids stranding the largest leaf on one worker at the end.
        dispatch = sorted(pending, key=lambda entry: (-len(prepared[entry[1]]["leaf"]), entry[0]))
        with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
            list(pool.map(run_pending, dispatch))
    else:
        for entry in pending:
            run_pending(entry)

    complete = all(manifest["nodes"].get(node_id, {}).get("status") == "complete" for node_id in node_ids)
    if complete:
        frames = []
        for node_id in node_ids:
            trial = json.loads((out / node_id / "trial_result.json").read_text(encoding="utf-8"))
            frame = pd.read_csv(trial["decision"]["outputs"]["leaf_beats_csv"])
            frame.insert(0, "node_id", node_id)
            frames.append(frame)
        combined = pd.concat(frames, ignore_index=True)
        if combined.beat_order.duplicated().any():
            raise ValueError("leaves contain overlapping beat orders")
        combined.to_csv(out / "combined_leaf_beats.csv", index=False)
        with lock:
            manifest.pop("stop_reason", None)
            manifest["combined_leaf_beats_csv"] = str(out / "combined_leaf_beats.csv")
            save_locked()
        print(f"ALL COMPLETE: {len(combined)} beats", flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
