from __future__ import annotations

import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

from holter_reader.config import (DEFAULT_KEY_ENV, default_base_url, default_model, resolve_api_key,
                                  resolve_base_url, resolve_model, validate_api_key)
from holter_reader.rhythm import (REGIONAL_RHYTHM_LABELS, SINUS_ECTOPY, normalize_het_fields,
                                  normalize_rhythm_label)
from holter_reader.preprocessing.recording_reader import recording_path
from holter_reader.workspace.data import load_beats_csv, summarize_dataset, valid_rr_frame
from holter_reader.tools.evidence import EvidenceConfig, discover_evidence
from holter_reader.exploration.ate_llm import NODE_STATISTICS_GUIDANCE, ATELLMProvider, OpenAICompatibleATEProvider, render_prompt_markdown
from holter_reader.workspace.het import NodeMemory, HETNode, format_ts, parse_ts
from holter_reader.exploration.plots import plot_het_tree_rr_trend, plot_rr_trend
from holter_reader.exploration.summary_report import write_report
from holter_reader.workspace.repository import DataRepository
from holter_reader.tools.regional_tools import RegionalTools


REVIEW_SCHEMA = "holter_reader_ate_decision_v1"
FINAL_SCHEMA = "holter_reader_het_v1"
DECISIONS = {"SPLIT", "CONFIRM_LEAF", "TERMINATE"}


@dataclass(frozen=True, slots=True)
class ATEConfig:
    beats_csv: Path
    out_dir: Path
    edf_path: Path | None = None
    model: str = field(default_factory=default_model)
    base_url: str = field(default_factory=default_base_url)
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str = DEFAULT_KEY_ENV
    temperature: float = 0.6
    top_p: float = 0.95
    request_timeout: float = 240.0
    max_interaction_rounds: int = 20
    max_depth: int = 5
    min_node_minutes: float = 5.0
    thinking: str = "disabled"
    leaf_max_rounds: int = 50
    evidence_config: EvidenceConfig = field(default_factory=EvidenceConfig)
    ate_mode: str = "single_session"
    ate_workers: int = 1
    no_ate: bool = False
    no_tcp: bool = False
    consolidate_leaves: bool = True
    resume: bool = False
    plot_language: str = "en"

    def __post_init__(self) -> None:
        if self.max_interaction_rounds < 1 or self.leaf_max_rounds < 1 or self.max_depth < 0:
            raise ValueError("Rounds must be positive and depth must be nonnegative")
        if self.min_node_minutes < 0 or (self.no_ate and self.min_node_minutes < 1 / 60000):
            raise ValueError("Fixed bisection requires a positive interval of at least 1 ms")
        if self.ate_mode not in {"single_session", "two_stage"}:
            raise ValueError("ate_mode must be single_session or two_stage")
        if self.plot_language not in {"en", "zh"}:
            raise ValueError("plot_language must be en or zh")
        if self.ate_workers < 1:
            raise ValueError("ate_workers must be at least 1")


def run_ate(
    config: ATEConfig,
    provider: ATELLMProvider | None = None,
) -> dict:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_beats_csv(config.beats_csv)
    dataset_summary = summarize_dataset(df, full_interval=config.no_ate)
    store = DataRepository(
        root=config.out_dir / "data_repository",
        beats_csv=config.beats_csv,
        edf_path=config.edf_path,
    )
    if not config.no_ate and dataset_summary.valid_rr_count:
        if not isinstance(provider, ContextualATEProvider):
            provider = ContextualATEProvider(provider, use_context=not config.no_tcp, resume=config.resume, config=config)
        elif config.no_tcp:
            provider = ContextualATEProvider(provider.provider, use_context=False, resume=config.resume, config=config)

    nodes: dict[str, HETNode] = {}
    root = _new_node(
        node_id="root",
        parent_id=None,
        depth=0,
        start=dataset_summary.start_time,
        end=dataset_summary.end_time,
        dataset_start=dataset_summary.start_time,
        node_type="root",
    )
    parallel = config.ate_workers > 1 and not config.no_ate
    summary = dataset_summary.to_dict()
    use_context = not config.no_tcp and not config.no_ate and getattr(provider, "use_context", True)

    def register_node(node: HETNode) -> None:
        # Only the coordinator registers nodes, in each parent's split order.
        nodes[node.node_id] = node
        if node.parent_id is not None:
            nodes[node.parent_id].children.append(node.node_id)

    def bisect(node: HETNode) -> list[dict]:
        # Fixed windows have no inherited rhythm hypothesis and no adaptive depth cap.
        width = node.end_time - node.start_time
        if width > pd.Timedelta(minutes=config.min_node_minutes):
            # Convert to integer microseconds before halving, even for second-resolution input.
            midpoint = node.start_time + pd.Timedelta(microseconds=width.value // 2000)
            _apply_decision(node, {"decision": "SPLIT", "decision_reason": "Fixed bisection"})
            return [{"start": format_ts(a), "end": format_ts(b)}
                    for a, b in ((node.start_time, midpoint), (midpoint, node.end_time))]
        observation = discover_evidence(df, node.start_time, node.end_time, config.evidence_config)
        node.memory.observations.append(observation)
        if not observation["rr_summary"]["rr_count"]:
            _apply_decision(node, {"decision": "TERMINATE", "decision_reason": "quality_limited: no usable RR",
                                   "unresolved_questions": ["No usable RR intervals"]})
        else:
            _apply_decision(node, {"decision": "CONFIRM_LEAF", "decision_reason": "Fixed analysis interval"})
        return []

    def analyze(item):
        node, parent_context = item
        if not dataset_summary.valid_rr_count and not config.no_ate:
            node.memory.observations.append(discover_evidence(df, node.start_time, node.end_time, config.evidence_config))
            _apply_decision(node, {"decision": "TERMINATE", "decision_reason": "quality_limited: no usable RR",
                                   "unresolved_questions": ["No usable RR intervals"]})
            return []
        if config.no_ate:
            return bisect(node)
        return _analyze_node(node, df, summary, store, provider, config, parent_context)

    def children(item, specs):
        parent, parent_context = item
        for index, spec in enumerate(specs, 1):
            child, context = _make_child(parent, index, spec, root.start_time)
            child.prev_sibling_id = parent.children[-1] if parent.children else None
            if not use_context:
                child.memory.context_log.clear()
            elif parallel:
                child.memory.context_log[-1]["planned_siblings"] = {
                    "preceding": specs[index - 2] if index > 1 else None,
                    "following": specs[index] if index < len(specs) else None,
                }
            elif index > 1:
                # The DFS generator resumes only after the preceding subtree is complete.
                previous = nodes[parent.children[-1]]
                if previous.decision != "TERMINATE":
                    child.memory.context_log[-1]["prev_context"] = {
                        "node_id": previous.node_id,
                        "start": format_ts(previous.start_time),
                        "end": format_ts(previous.end_time),
                        "decision": previous.decision,
                        "regional_rhythm_label": previous.memory.regional_summary.get("regional_rhythm_label"),
                        "rhythm_description": previous.memory.regional_summary.get("rhythm_description"),
                    }
            register_node(child)
            yield child, [*parent_context, context] if use_context else []

    def visit(item):
        for child in children(item, analyze(item)):
            visit(child)

    register_node(root)
    if parallel:
        with ThreadPoolExecutor(max_workers=config.ate_workers) as executor:
            initial = (root, [])
            pending = {executor.submit(analyze, initial): initial}
            try:
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        item = pending.pop(future)
                        specs = future.result()
                        for child in children(item, specs):
                            pending[executor.submit(analyze, child)] = child
            finally:
                for future in pending:
                    future.cancel()
    else:
        visit((root, []))

    merges = []
    if config.consolidate_leaves and not config.no_ate:
        merges = consolidate_adjacent_same_label_leaves(nodes, dataset_summary.start_time)
    for parent in nodes.values():
        previous_id = None
        for child_id in parent.children:
            nodes[child_id].prev_sibling_id = previous_id
            previous_id = child_id
    all_nodes = [node.to_dict() for node in sorted(nodes.values(), key=lambda item: (item.depth, item.start_time, item.node_id))]
    chronological = sorted(nodes.values(), key=lambda node: (node.start_time, node.node_id))
    leaf_nodes = [node.to_dict() for node in chronological if node.node_type == "leaf" and node.mode == "leaf_resolution"]
    uncertain_nodes = [node.to_dict() for node in chronological if node.state == "uncertain"]
    segmented_figure = ""
    if leaf_nodes and dataset_summary.valid_rr_count:
        path = config.out_dir / "het_rr_trend.png"
        segmented_figure = str(plot_het_tree_rr_trend(df[df["valid"]], all_nodes, leaf_nodes, path, language=config.plot_language))
        store.register("figure", segmented_figure, metadata={"purpose": "ate_leaf_overview"})
    result = {
        "schema": FINAL_SCHEMA,
        "beats_csv": str(config.beats_csv.resolve()),
        "edf_path": str(recording_path(config.edf_path).resolve()) if config.edf_path else "",
        "dataset_summary": dataset_summary.to_dict(),
        "config": {
            "ate_mode": config.ate_mode,
            "plot_language": config.plot_language,
            "ate_workers": config.ate_workers,
            "resume": config.resume,
            "max_depth": config.max_depth,
            "min_node_minutes": config.min_node_minutes,
            "no_ate": config.no_ate, "no_tcp": config.no_tcp,
            "max_interaction_rounds": config.max_interaction_rounds,
            "consolidate_leaves": config.consolidate_leaves and not config.no_ate,
            "leaf_max_rounds": config.leaf_max_rounds,
            "evidence_config": config.evidence_config.to_dict(),
        },
        "node_count": len(nodes),
        "merged_leaf_count": len(merges),
        "nodes": all_nodes,
        "leaf_nodes": leaf_nodes,
        "uncertain_nodes": uncertain_nodes,
        "segmented_figure": segmented_figure,
        "outputs": {
            "het_tree": str(config.out_dir / "het_tree.json"),
            "het_leaves": str(config.out_dir / "het_leaves.json"),
            "het_uncertain_nodes": str(config.out_dir / "het_uncertain_nodes.json"),
            "data_repository_index": str(config.out_dir / "data_repository_index.json"),
            "report": str(config.out_dir / "report.md"),
        },
    }
    times = pd.DatetimeIndex(valid_rr_frame(df)["r_timestamp"])
    mark_quality_limited_branches(result, times)
    _write_json(config.out_dir / "het_tree.json", result)
    _write_json(config.out_dir / "het_leaves.json", result["leaf_nodes"])
    _write_json(config.out_dir / "het_uncertain_nodes.json", result["uncertain_nodes"])
    store.write_index(config.out_dir / "data_repository_index.json")
    write_report(config.out_dir / "report.md", result)
    return result


def consolidate_adjacent_same_label_leaves(
    nodes: dict[str, HETNode], dataset_start: pd.Timestamp
) -> list[dict]:
    """Merge touching leaves in memory, keeping original ATE checkpoints replayable."""
    leaves = sorted(
        (node for node in nodes.values() if node.node_type == "leaf" and node.mode == "leaf_resolution"),
        key=lambda node: (node.start_time, node.node_id),
    )
    merges = []
    # Only the survivor can match the next interval. Its expanded duration
    # determines which ID survives the next comparison in a run of equal labels.
    left = None
    left_label = ""
    for right in leaves:
        label = str(right.memory.regional_summary.get("regional_rhythm_label") or "").strip()
        label = normalize_rhythm_label(label) or label
        if left is None or left.end_time != right.start_time or not label or label != left_label:
            left = right
            left_label = label
            continue

        survivor, absorbed = left, right
        if right.end_time - right.start_time > left.end_time - left.start_time:
            survivor, absorbed = right, left
        entry = {
            "type": "merge_adjacent_same_label_leaf",
            "survivor_node_id": survivor.node_id,
            "absorbed_node_id": absorbed.node_id,
            "absorbed_interval": [format_ts(absorbed.start_time), format_ts(absorbed.end_time)],
            "regional_rhythm_label": label,
        }
        merges.append(entry)
        # A longer right leaf can absorb an already consolidated prefix.
        history = absorbed.memory.provenance.get("merged_adjacent_leaves", []) + [entry]
        survivor.memory.observations = left.memory.observations + right.memory.observations
        survivor.memory.artifact_refs = left.memory.artifact_refs + right.memory.artifact_refs
        survivor.revision_history.extend(history)
        survivor.memory.provenance.setdefault("merged_adjacent_leaves", []).extend(history)
        survivor.start_time, survivor.end_time = left.start_time, right.end_time
        nodes[absorbed.parent_id].children.remove(absorbed.node_id)
        del nodes[absorbed.node_id]
        left = survivor

    if not merges:
        return []

    def compact(node: HETNode) -> HETNode | None:
        """Prune empty regions and return the replacement for each unary region."""
        if node.node_type == "leaf":
            return node
        children = []
        for child_id in node.children:
            child = compact(nodes[child_id])
            if child is not None:
                children.append(child)
        if not children:
            del nodes[node.node_id]
            return None
        if len(children) == 1:
            sole = children[0]
            if node.parent_id is not None:
                del nodes[node.node_id]
                return sole
            # Preserve the root ID even if the entire recording becomes one leaf.
            del nodes[sole.node_id]
            node.children = sole.children
            node.start_time, node.end_time = sole.start_time, sole.end_time
            if sole.node_type == "leaf":
                node.node_type = "leaf"
                node.mode = sole.mode
                node.state = sole.state
                node.decision = sole.decision
                node.confidence = sole.confidence
                node.decision_reason = sole.decision_reason
                node.memory.regional_summary = sole.memory.regional_summary.copy()
                node.memory.observations.extend(sole.memory.observations)
                node.memory.artifact_refs.extend(sole.memory.artifact_refs)
                node.revision_history.extend(sole.revision_history)
                history = sole.memory.provenance.get("merged_adjacent_leaves", [])
                node.memory.provenance["merged_adjacent_leaves"] = history.copy()
            return node
        children.sort(key=lambda child: (child.start_time, child.node_id))
        node.children = [child.node_id for child in children]
        node.start_time = children[0].start_time
        node.end_time = children[-1].end_time
        return node

    def refresh(node: HETNode, parent: HETNode | None) -> None:
        node.parent_id = parent.node_id if parent else None
        node.depth = parent.depth + 1 if parent else 0
        node.start_ms = int(round((node.start_time - dataset_start).total_seconds() * 1000))
        node.end_ms = int(round((node.end_time - dataset_start).total_seconds() * 1000))
        node.refresh_interval_memory()
        for child_id in node.children:
            refresh(nodes[child_id], node)

    root = nodes["root"]
    compact(root)
    refresh(root, None)
    return merges


def _analyze_node(
    node: HETNode,
    df: pd.DataFrame,
    dataset_summary: dict,
    store: DataRepository,
    provider: ATELLMProvider,
    config: ATEConfig,
    parent_context: list[dict],
) -> list[dict]:
    """Analyze one interval and return validated, time-ordered child specifications."""
    node_dir = store.root / "nodes" / node.node_id
    node_dir.mkdir(parents=True, exist_ok=True)
    node.node_dir = node_dir
    duration_minutes = (node.end_time - node.start_time).total_seconds() / 60.0
    too_short = duration_minutes <= config.min_node_minutes
    if node.depth > 0 and (too_short or node.depth >= config.max_depth):
        node.memory.observations.append(discover_evidence(df, node.start_time, node.end_time, config.evidence_config))
        if too_short:
            reason = (
                f"Node duration {duration_minutes:.2f} min is at or below min_node_minutes; "
                "stop ATE recursion and hand off to Leaf."
            )
            description = "Short interval. Stop ATE recursion and defer beat-level verification to leaf resolution."
        else:
            reason = (
                f"Node reached max_depth ({config.max_depth}); "
                "stop ATE recursion and hand off to Leaf at the depth limit."
            )
            description = "Maximum ATE depth reached. Proceed to beat-level verification in leaf resolution."
        label = "" if config.no_tcp or not node.parent_id else _node_fallback_label(node)
        _apply_decision(node, {
            "decision": "CONFIRM_LEAF",
            "confidence": "medium",
            "decision_reason": reason,
            "rhythm_hypothesis": {
                "regional_rhythm_label": label,
                "dominant_rhythm": label,
                "rhythm_description": description,
            },
        })
        store.write_json(
            "node_auto_leaf",
            {
                "node_id": node.node_id,
                "decision": node.decision,
                "reason": node.decision_reason,
                "duration_minutes": round(duration_minutes, 4),
                "min_node_minutes": config.min_node_minutes,
                "max_depth": config.max_depth,
                "depth": node.depth,
            },
            Path("nodes") / node.node_id / "node_auto_leaf.json",
            node_id=node.node_id,
        )
        return []
    rr_path = store.figure_path(node.node_id, "rr_node.png")
    if not config.resume or not rr_path.is_file():
        plot_rr_trend(df[df["valid"]], node.start_time, node.end_time, rr_path, title=f"{node.node_id} RR trend")
    rr_artifact = store.register("figure", rr_path, node_id=node.node_id, metadata={"tool": "node_rr_trend", "start": format_ts(node.start_time), "end": format_ts(node.end_time)})
    node.memory.artifact_refs.append(
        {
            "tool_name": "node_rr_trend",
            "input_interval": [format_ts(node.start_time), format_ts(node.end_time)],
            "parameters": {},
            "output_id": rr_artifact["artifact_id"],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "reason_for_call": "Mandatory ATE node RR trend figure",
        }
    )

    observation = discover_evidence(df, node.start_time, node.end_time, config.evidence_config)
    observation["figure_ids"] = [rr_artifact["artifact_id"]]
    node.memory.observations.append(observation)
    tool_payload = {"node_id": node.node_id, "observation": observation}
    obs_artifact = store.write_json("tool_output", tool_payload, Path("nodes") / node.node_id / "ate_observation.json", node_id=node.node_id)
    observation["raw_tool_output_ids"].append(obs_artifact["artifact_id"])

    tools = RegionalTools(df, store, node)
    checkpoint = _restore_checkpoint(tools, config) if config.resume else None
    if checkpoint is None:
        prompt = _build_prompt(node, dataset_summary, parent_context, observation, config)
        decision, raw_response, dependency = _request_decision(tools, provider, config, rr_path, prompt)
    else:
        decision, raw_response, dependency = checkpoint

    _apply_decision(node, decision)
    visual_observation = raw_response.get("_visual_observation") or raw_response.get("visual_observation")
    if config.ate_mode == "single_session" and visual_observation:
        node.memory.observations.append({"type": "llm_visual_observation",
                                "visual_observation": visual_observation})
    node.memory.provenance["version"] = int(node.memory.provenance.get("version", 0)) + 1
    node.memory.provenance["depends_on"] = [rr_artifact["artifact_id"], obs_artifact["artifact_id"], dependency["artifact_id"]]

    if decision["decision"] != "SPLIT":
        return []

    if node.depth >= config.max_depth or too_short:
        _truncate_split_at_max_depth(node, decision, config)
        return []

    return decision["children"]


def _read_checkpoint_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _restore_tool_actions(tools: RegionalTools, trace: list) -> None:
    # Trace paths can refer to an earlier location. Resolve outputs inside this node only.
    node_id = tools.node.node_id
    for event in trace:
        if not isinstance(event, dict):
            continue
        if event.get("event") == "visual_observation":
            _restore_tool_actions(tools, _list(event.get("trace")))
            continue
        result = _dict(event.get("result"))
        name = result.get("tool")
        if not result.get("ok") or not isinstance(name, str) or not name.isidentifier():
            continue
        try:
            start = parse_ts(result.get("start"), "start")
            end = parse_ts(result.get("end"), "end")
        except (ValueError, TypeError, OverflowError):
            continue
        if result.get("figure"):
            path = tools.store.figure_path(node_id, Path(str(result["figure"])).name)
            if not path.is_file():
                continue
            metadata = {"tool": name, "start": format_ts(start), "end": format_ts(end)}
            artifact = tools.store.register("figure", path, node_id=node_id, metadata=metadata)
            reason = "LLM requested interval figure"
        else:
            filename = f"{name}_{start:%Y%m%d_%H%M%S}_{end:%Y%m%d_%H%M%S}.json"
            path = tools.store.node_path(node_id, "tools") / filename
            if not path.is_file():
                continue
            artifact = tools.store.register("tool_output", path, node_id=node_id)
            reason = "LLM requested interval summary"
        tools.node.memory.observations.append({**result, "artifact_id": artifact["artifact_id"]})
        tools._record_action(name, start, end, {}, artifact["artifact_id"], reason)


def _restore_checkpoint(tools: RegionalTools, config: ATEConfig) -> tuple[dict, dict, dict] | None:
    node, store = tools.node, tools.store
    decision_path = store.node_path(node.node_id, "node_decision.json")
    if not decision_path.is_file():
        return None
    cached = _dict(_read_checkpoint_json(decision_path))
    if cached.get("no_tcp", False) != config.no_tcp:
        return None
    try:
        decision = validate_node_decision(cached, node, config)
    except (ValueError, TypeError, OverflowError):
        return None

    # Each worker owns its node directory. Allocate new IDs in this run's locked store.
    prompt_path = store.node_path(node.node_id, "prompt.md")
    if prompt_path.is_file():
        store.register("prompt", prompt_path, node_id=node.node_id)
    context_path = store.node_path(node.node_id, "ate_context.json")
    if context_path.is_file() and not config.no_tcp:
        store.register("ate_context", context_path, node_id=node.node_id)
        node.memory.regional_summary["ate_context"] = str(context_path)

    if cached.get("validation_retry"):
        invalid_path = store.node_path(node.node_id, "llm_invalid_response_1.json")
        retry_path = store.node_path(node.node_id, "prompt_validation_retry.md")
        metadata = {"purpose": "validation_retry"}
        if invalid_path.is_file():
            invalid = store.register("llm_invalid_response", invalid_path, node_id=node.node_id)
            metadata["invalid_artifact_id"] = invalid["artifact_id"]
        if retry_path.is_file():
            store.register("prompt", retry_path, node_id=node.node_id, metadata=metadata)

    trace_path = store.node_path(node.node_id, "llm_trace.json")
    has_trace = trace_path.is_file()
    if has_trace:
        _restore_tool_actions(tools, _list(_read_checkpoint_json(trace_path)))
    raw_response = {}
    raw_artifact = None
    raw_path = store.node_path(node.node_id, "llm_raw_response.json")
    if raw_path.is_file():
        raw_artifact = store.register("llm_raw_response", raw_path, node_id=node.node_id)
        if config.ate_mode == "single_session":
            raw_response = _dict(_read_checkpoint_json(raw_path))
    if has_trace:
        store.register("llm_trace", trace_path, node_id=node.node_id)
    decision_artifact = store.register("llm_normalized_decision", decision_path, node_id=node.node_id)
    return decision, raw_response, raw_artifact or decision_artifact


def _request_decision(
    tools: RegionalTools,
    provider: ATELLMProvider,
    config: ATEConfig,
    rr_path: Path,
    prompt: str,
) -> tuple[dict, dict, dict]:
    node, store = tools.node, tools.store
    prompt_path = store.node_path(node.node_id, "prompt.md")
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(render_prompt_markdown(prompt, ate_mode=config.ate_mode), encoding="utf-8")
    store.register("prompt", prompt_path, node_id=node.node_id)

    try:
        raw_response = provider.run_ate_node(image_path=rr_path, prompt=prompt, tool_handler=tools.handle)
        if isinstance(raw_response, dict) and raw_response.get("_visual_observation"):
            prompt_path.write_text(render_prompt_markdown(prompt, ate_mode=config.ate_mode, visual_observation=str(raw_response["_visual_observation"])), encoding="utf-8")
        try:
            decision = validate_node_decision(raw_response, node, config)
        except ValueError as validation_error:
            invalid_artifact = store.write_json(
                "llm_invalid_response",
                raw_response,
                Path("nodes") / node.node_id / "llm_invalid_response_1.json",
                node_id=node.node_id,
            )
            retry_prompt = _build_validation_retry_prompt(prompt, raw_response, validation_error, node)
            retry_prompt_path = store.node_path(node.node_id, "prompt_validation_retry.md")
            retry_prompt_path.write_text(render_prompt_markdown(retry_prompt, ate_mode=config.ate_mode), encoding="utf-8")
            store.register("prompt", retry_prompt_path, node_id=node.node_id, metadata={"purpose": "validation_retry", "invalid_artifact_id": invalid_artifact["artifact_id"]})
            raw_response = provider.run_ate_node(image_path=rr_path, prompt=retry_prompt, tool_handler=tools.handle)
            if isinstance(raw_response, dict) and raw_response.get("_visual_observation"):
                retry_prompt_path.write_text(render_prompt_markdown(retry_prompt, ate_mode=config.ate_mode, visual_observation=str(raw_response["_visual_observation"])), encoding="utf-8")
            try:
                decision = validate_node_decision(raw_response, node, config)
            except ValueError:
                store.write_json(
                    "llm_invalid_response",
                    raw_response,
                    Path("nodes") / node.node_id / "llm_invalid_response_2.json",
                    node_id=node.node_id,
                )
                raise
            decision["validation_retry"] = {
                "attempts": 1,
                "first_error": f"{type(validation_error).__name__}: {validation_error}",
                "invalid_artifact_id": invalid_artifact["artifact_id"],
            }
        raw_artifact = store.write_json("llm_raw_response", raw_response, Path("nodes") / node.node_id / "llm_raw_response.json", node_id=node.node_id)
        if isinstance(raw_response, dict) and raw_response.get("_llm_execution_trace"):
            store.write_json("llm_trace", raw_response["_llm_execution_trace"], Path("nodes") / node.node_id / "llm_trace.json", node_id=node.node_id)
        elif config.resume:
            store.node_path(node.node_id, "llm_trace.json").unlink(missing_ok=True)
        store.write_json("llm_normalized_decision", {**decision, "no_tcp": config.no_tcp}, Path("nodes") / node.node_id / "node_decision.json", node_id=node.node_id)
        error_path = store.node_path(node.node_id, "node_error.json")
        if error_path.exists():
            error_path.unlink()
    except Exception as exc:
        error_payload = {
            "node_id": node.node_id,
            "error": f"{type(exc).__name__}: {exc}",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        store.write_json("node_error", error_payload, Path("nodes") / node.node_id / "node_error.json", node_id=node.node_id)
        raise

    return decision, raw_response, raw_artifact


def _make_child(node: HETNode, index: int, child_spec: dict,
                dataset_start: pd.Timestamp) -> tuple[HETNode, dict]:
    child_id = f"{node.node_id}_{index:02d}"
    child = _new_node(
        node_id=child_id,
        parent_id=node.node_id,
        depth=node.depth + 1,
        start=pd.Timestamp(child_spec["start"]),
        end=pd.Timestamp(child_spec["end"]),
        dataset_start=dataset_start,
        node_type="region",
    )
    child.memory.context_log.append(
        {
            "type": "parent_split",
            "parent_id": node.node_id,
            "context_policy": (
                "Parent split context is a provisional visual hypothesis only. "
                "Do not inherit the parent label; re-evaluate this interval from the current node RR figure."
            ),
            "parent_provisional_split_reason": child_spec.get("split_reason", ""),
            "parent_provisional_regional_rhythm_label": child_spec.get("regional_rhythm_label", ""),
        }
    )
    context = {
        "node_id": node.node_id,
        "decision": node.decision,
        "start": format_ts(node.start_time),
        "end": format_ts(node.end_time),
        "context_policy": (
            "This parent context is provisional and may be wrong. "
            "Use it only to understand why the child was created; current-node image evidence overrides it. "
            "For SPLIT parents, the child-specific label below is the relevant provisional label, "
            "not the parent's heterogeneous-node hypothesis label."
        ),
        "provisional_parent_label": child_spec.get("regional_rhythm_label"),
        "provisional_child_label_from_parent_split": child_spec.get("regional_rhythm_label"),
        "parent_heterogeneous_node_label": node.memory.regional_summary.get("regional_rhythm_label"),
        "parent_split_reason_for_this_child": child_spec.get("split_reason", ""),
        "provisional_parent_summary": node.memory.regional_summary.get("rhythm_description", ""),
    }
    return child, context


def validate_node_decision(raw_response: dict, node: HETNode, config: ATEConfig) -> dict:
    payload = dict(raw_response or {})
    payload.pop("_llm_execution_trace", None)
    if isinstance(payload.get("review"), dict):
        payload = dict(payload["review"])
    if payload.get("schema") != REVIEW_SCHEMA:
        raise ValueError(f"ate node decision schema must be {REVIEW_SCHEMA}")
    if str(payload.get("node_id") or "") != node.node_id:
        raise ValueError("node_id does not match current node")
    review_start = parse_ts(payload.get("review_start"), "review_start")
    review_end = parse_ts(payload.get("review_end"), "review_end")
    if review_start != node.start_time or review_end != node.end_time:
        raise ValueError("review_start/review_end do not match current node")
    decision = str(payload.get("decision") or "").strip()
    if decision == "TO_MICRO":
        decision = "CONFIRM_LEAF"
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of: {', '.join(sorted(DECISIONS))}")
    rhythm_hypothesis = ({} if decision == "TERMINATE" else
                         _normalize_rhythm_hypothesis(payload.get("rhythm_hypothesis")))
    if decision == "TERMINATE":
        reason = str(payload.get("decision_reason") or payload.get("reason") or "").strip()
        if not reason or not any(token in reason.lower() for token in
                                 ("round_limit", "quality", "signal", "质量")):
            raise ValueError("TERMINATE requires a quality or round-limit reason")
        if not _list(payload.get("unresolved_questions")):
            raise ValueError("TERMINATE requires unresolved questions")
    normalized = {
        "schema": REVIEW_SCHEMA,
        "node_id": node.node_id,
        "review_start": format_ts(review_start),
        "review_end": format_ts(review_end),
        "decision": decision,
        "rhythm_hypothesis": rhythm_hypothesis,
        "visual_regimes": _list(payload.get("visual_regimes")),
        "supporting_evidence": _list(payload.get("supporting_evidence")),
        "unresolved_questions": _list(payload.get("unresolved_questions")),
        "confidence": payload.get("confidence"),
        "decision_reason": str(payload.get("decision_reason") or payload.get("reason") or ""),
        "children": [],
    }
    if decision == "SPLIT":
        children = payload.get("children")
        if not isinstance(children, list) or len(children) < 2:
            raise ValueError("SPLIT decision requires at least two children")
        merged_children: list[dict] = []
        previous_end: pd.Timestamp | None = None
        for index, item in enumerate(children):
            if not isinstance(item, dict):
                raise ValueError(f"children[{index}] must be an object")
            start = parse_ts(item.get("start"), f"children[{index}].start")
            end = parse_ts(item.get("end"), f"children[{index}].end")
            raw_label = str(item.get("regional_rhythm_label") or item.get("rhythm_label") or "").strip()
            label = _normalize_regional_rhythm_label(raw_label)
            if label is None:
                raise ValueError(f"children[{index}].regional_rhythm_label must be one of allowed_regional_rhythm_labels")
            if index == 0 and start != node.start_time:
                raise ValueError("first child must start at node start")
            if index == len(children) - 1 and end != node.end_time:
                raise ValueError("last child must end at node end")
            if end <= start:
                raise ValueError(f"children[{index}] end must be after start")
            if previous_end is not None and start != previous_end:
                raise ValueError(f"children[{index}] must start at previous child end")
            child = {
                "start": format_ts(start),
                "end": format_ts(end),
                "regional_rhythm_label": label,
                "split_reason": str(item.get("split_reason") or ""),
            }
            if getattr(config, "consolidate_leaves", True) and merged_children and merged_children[-1]["regional_rhythm_label"] == label:
                merged_children[-1]["end"] = child["end"]
                merged_children[-1]["split_reason"] = (
                    f"{merged_children[-1]['split_reason']}. Merged adjacent interval with the same label. {child['split_reason']}"
                ).strip(". ")
            else:
                merged_children.append(child)
            previous_end = end
        if len(merged_children) < 2:
            normalized["decision"] = "CONFIRM_LEAF"
            normalized["children"] = []
            normalized["decision_reason"] = (
                normalized["decision_reason"]
                + " Adjacent children shared one ATE label and were merged. No label change remains."
            ).strip()
        else:
            normalized["children"] = merged_children
    return normalize_het_fields(normalized)


def _apply_decision(node: HETNode, decision: dict) -> None:
    node.decision = decision["decision"]
    node.confidence = decision.get("confidence")
    node.decision_reason = decision.get("decision_reason", "")
    hypothesis = decision.get("rhythm_hypothesis") or {}
    node.memory.regional_summary.update(hypothesis)
    node.memory.regional_summary["hypothesis_version"] = int(node.memory.regional_summary.get("hypothesis_version", 0)) + 1
    node.memory.supporting_evidence.extend(decision.get("supporting_evidence") or [])
    node.memory.unresolved_questions.extend(decision.get("unresolved_questions") or [])
    if decision.get("visual_regimes"):
        node.memory.observations.append({"type": "llm_visual_regimes", "visual_regimes": decision["visual_regimes"]})
    if decision["decision"] == "SPLIT":
        node.node_type = "region"
        node.mode = "ate"
        node.state = "open"
    elif decision["decision"] == "CONFIRM_LEAF":
        node.node_type = "leaf"
        node.mode = "leaf_resolution"
        node.state = "open"
    else:
        node.node_type = "leaf"
        quality = any(term in node.decision_reason.lower() for term in ("quality", "质量"))
        node.mode = "quality_limited" if quality else "budget_limited"
        node.state = "uncertain"
        node.memory.regional_summary.update(regional_rhythm_label="", dominant_rhythm="",
                               rhythm_description=node.decision_reason)


def _truncate_split_at_max_depth(node: HETNode, decision: dict, config: ATEConfig) -> None:
    fallback_label = node.memory.regional_summary.get("regional_rhythm_label") or ("" if config.no_tcp else _node_fallback_label(node))
    node.node_type = "leaf"
    node.mode = "leaf_resolution"
    node.state = "open"
    node.decision = "CONFIRM_LEAF"
    node.decision_reason = (
        "ATE scale or depth limit reached while controller proposed SPLIT; "
        "hand off this truncated interval to Leaf."
    )
    node.memory.regional_summary["regional_rhythm_label"] = fallback_label
    node.memory.regional_summary["dominant_rhythm"] = fallback_label
    node.memory.regional_summary["rhythm_description"] = (
        "ATE recursion stopped at the configured limit. "
        "Proposed child splits are retained in memory for Leaf context."
    )
    node.memory.provenance["max_depth_truncated"] = True
    node.memory.provenance["max_depth"] = config.max_depth
    node.memory.provenance["truncated_decision_reason"] = decision.get("decision_reason", "")
    node.memory.provenance["truncated_children"] = list(decision.get("children") or [])


def _new_node(
    *,
    node_id: str,
    parent_id: str | None,
    depth: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    dataset_start: pd.Timestamp,
    node_type: str,
) -> HETNode:
    memory = NodeMemory.empty()
    node = HETNode(
        node_id=node_id,
        parent_id=parent_id,
        children=[],
        depth=depth,
        start_time=pd.Timestamp(start),
        end_time=pd.Timestamp(end),
        start_ms=int(round((pd.Timestamp(start) - pd.Timestamp(dataset_start)).total_seconds() * 1000.0)),
        end_ms=int(round((pd.Timestamp(end) - pd.Timestamp(dataset_start)).total_seconds() * 1000.0)),
        mode="ate",
        node_type=node_type,  # type: ignore[arg-type]
        state="open",
        memory=memory,
    )
    node.refresh_interval_memory()
    return node


def _build_prompt(node: HETNode, dataset_summary: dict, parent_context: list[dict], observation: dict, config: ATEConfig) -> str:
    metadata = {
        "schema": REVIEW_SCHEMA,
        "node_id": node.node_id,
        "depth": node.depth,
        "review_start": format_ts(node.start_time),
        "review_end": format_ts(node.end_time),
        "duration_minutes": round((node.end_time - node.start_time).total_seconds() / 60.0, 2),
        "max_depth": config.max_depth,
        "min_node_minutes": config.min_node_minutes,
        "regional_summary": node.memory.regional_summary,
        "signal_quality": observation.get("sqi_summary"),
        "node_statistics": {
            "rr_summary": observation.get("rr_summary"),
            "hr_summary": observation.get("hr_summary"),
            "event_density_summary": observation.get("event_density_summary"),
            "lorenz_features": observation.get("lorenz_features"),
        },
        "allowed_regional_rhythm_labels": REGIONAL_RHYTHM_LABELS,
        "available_tools": [
            {"name": "get_signal_quality", "purpose": "Check the fraction of valid beats and counts of invalid beats and usable RR intervals."},
            {
                "name": "get_rr_trend",
                "purpose": "Zoom into an interval for suspected rhythm changes, unclear areas or closer inspection of the full RR trend.",
            },
            {
                "name": "get_lorenz_plot",
                "purpose": "Distinguish AF-like irregularity, frequent ectopic outliers, artifact and mixed rhythms when the RR trend is ambiguous.",
            },
            {
                "name": "get_rr_summary",
                "purpose": "Check RR distribution, IQR and outlier fraction in the candidate interval.",
            },
            {
                "name": "get_hr_summary",
                "purpose": "Check heart rate and changes in its trend in the candidate interval.",
            },
            {
                "name": "get_event_density",
                "purpose": "Check the density of long and short RR intervals, invalid beats and other events in the candidate interval.",
            },
        ],
    }
    context_guidance = ""
    if not config.no_tcp:
        metadata["parent_summary"] = parent_context[-1] if parent_context else None
        metadata["parent_context"] = parent_context
        metadata["node_creation_context"] = node.memory.context_log
        metadata["preceding_summary"] = next(
            (item["prev_context"] for item in reversed(node.memory.context_log) if "prev_context" in item), None)
        context_guidance = """- Parent child labels and split_reason in parent_context and node_creation_context are coarse first-pass hypotheses only—never treat a parent label as proof of internal homogeneity, especially for multi-hour children (> 4 hours).
- Reassess independently from this node's full RR trend and zoomed subintervals. Even if the parent proposed 'Sinus + ectopy', actively check for internal transitions between clean Stable sinus, sparse Sinus + ectopy, and clustered Frequent ectopy.
- If the image contradicts the provisional label, correct it explicitly in decision_reason. State that the parent proposed X for this child, the current trend shows Y, and the revised label is Z. Never substitute the SPLIT parent's overall rhythm_hypothesis for its provisional child label.
"""
    visual_field = (
        '  "visual_observation": "1. Dominant pattern, temporal coverage and boundaries. 2. Mechanism and tool images. 3. Boundary strength and rationale for splitting.",\n'
        if config.ate_mode == "single_session" else ""
    )
    return f"""Perform Holter ECG ATE. Decide only whether clinically relevant temporal heterogeneity requires further splitting. Write in English.

Input metadata:
{json.dumps(normalize_het_fields(metadata), ensure_ascii=False, indent=2)}

Decision rules:
- {NODE_STATISTICS_GUIDANCE}
{context_guidance}- Before assigning any regional_rhythm_label, describe in rhythm_description or visual_regimes.rr_pattern, in order, the dominant pattern and temporal coverage, the mechanism of RR irregularity and how Lorenz or statistical evidence checks it. Derive labels from the predominant pattern over time. Brief regular islands or a single dense area cannot represent the whole node.
- If the full trend is inconclusive, inspect suspect intervals with tools. Use Lorenz and statistics to check the mechanism. A disorganized cloud or fan supports irregularly irregular RR intervals. Separated clusters, short-long arms or fixed coupling tracks favor ectopy. Never change a label based on Lorenz alone without considering temporal coverage.
- Review the supplied full RR trend in light of the node duration. Identify sustained changes in rhythm or ectopic burden so each leaf represents a relatively uniform state.
- First establish whether a main band exists, remains continuous or truly breaks down. Use Lorenz and statistics only to corroborate the pattern seen on the trend. A stable continuous sinus band and completely diffuse AF-like irregularity are mutually exclusive. A clear, traceable band precludes complete dispersion. Scattered points around it alone cannot establish AF. A distinct diagonal Lorenz cluster with peripheral outliers generally favors structured ectopy.
- Choose decision="SPLIT" for a second sustained, interpretable pattern that changes the regional rhythm label, ectopic burden category or focus of leaf review.
- Choose decision="CONFIRM_LEAF" if one regional description explains the node without sustained transitions. The system creates a leaf with mode="leaf_resolution" for subsequent review.
- Assess overall homogeneity. Never subdivide a single state for brief rate changes, smooth circadian baseline drift or local curvature.
- Prioritize boundaries as follows.
  1. Strong boundaries take highest priority. Split between AF-like irregularly irregular RR intervals and non-AF states. Separate even a 1-5 minute AF-like interval with definite loss of the main band.
  2. In non-AF nodes—especially multi-hour intervals (>= 4 hours)—you MUST SPLIT when the node mixes (a) quiet Stable sinus or very sparse isolated ectopy with (b) any sustained >= 10-15 minute interval (or active multi-burst window) of recurrent short-long sequences, dual lower RR bands, or clustered ectopy. Do NOT absorb localized ectopy clusters into a giant 10-16 hour Sinus + ectopy leaf, as mixing tens of thousands of quiet beats with localized ectopy degrades downstream leaf resolution.
- Explain the Lorenz mechanism and quantify its coverage on the RR timeline. If continuous diffuse irregularity predominates in a long node, record brief regular islands locally without reclassifying the background as sinus. Fixed coupling or short-long sequences must predominate over time to support an ectopic or sinus-dominant explanation of that irregularity.
- Never use insufficient evidence as a regional_rhythm_label. Resolve uncertainty with tools when evidence is usable. If signal quality precludes reliable judgment, use TERMINATE. Explicitly document signal quality evidence in decision_reason and outstanding issues in unresolved_questions. Leave rhythm_hypothesis empty if appropriate. Never guess the rhythm. A few invalid beats alone do not justify termination.
- Use only allowed_regional_rhythm_labels. Do not invent labels or make a final clinical diagnosis.
- Stable sinus: one continuous, smooth, tight sinus band with virtually no short-long ectopic outliers, at most very rare isolated points. Often a steady track during rest or sleep.
- AF/AFL-like: sustained irregularly irregular beat-to-beat RR intervals forming a broad continuous random cloud or fan without a repeating cycle or traceable sinus band. A stable continuous single band favors sinus predominance, structured ectopy or a transition. Require genuine band loss and continuous irregular dispersion over time.
- Sinus + ectopy: a relatively stable continuous underlying RR band predominates. Early or late points are sparse additions, isolated or in occasional short clusters, without recurrent extensive involvement.
- Frequent ectopy: repeated premature beats and compensatory pauses on a background rhythm. Look for clustered short-long sequences, dense vertical sprays of outliers, dual bands from fixed or nearly fixed coupling, bigeminy or trigeminy patterns, or runs of ectopic beats. A preserved upper sinus main band is expected during Frequent ectopy—never keep a clustered ectopy window labeled Sinus + ectopy merely because the upper sinus band remains continuous.
- Avoid excessive splitting for rare isolated ectopy or a few minutes of rate fluctuation. Split for AF-like onset or offset, sustained transitions between clean sinus rhythm and active ectopy, or pronounced sustained clustering of ectopic beats.
- Use actual RR transitions. Never round to whole minutes or :00 for convenience. If the change is closest to 21:15:30, use 21:15:30 instead of 21:15:00 or 21:16:00.
- Children must cover review_start to review_end continuously without gaps or overlap. List them chronologically. Each start must equal the previous end. Never duplicate an interval.
- Every SPLIT child requires a regional_rhythm_label from allowed_regional_rhythm_labels. Explain in split_reason why it differs from adjacent labels. If the only basis is equal time division, use CONFIRM_LEAF.
- Do not verify individual beats, create Beat Layer Nodes or perform Revision or Aggregation here.

Return only one valid JSON object with this structure:
{{
{visual_field}  "schema": "{REVIEW_SCHEMA}",
  "node_id": "{node.node_id}",
  "review_start": "{format_ts(node.start_time)}",
  "review_end": "{format_ts(node.end_time)}",
  "decision": "SPLIT | CONFIRM_LEAF | TERMINATE",
  "rhythm_hypothesis": {{
    "regional_rhythm_label": "{REGIONAL_RHYTHM_LABELS[0]}",
    "dominant_rhythm": "{REGIONAL_RHYTHM_LABELS[0]}",
    "candidate_findings": [],
    "primary_hypothesis": "",
    "hypothesis_confidence": 0.0,
    "rhythm_description": ""
  }},
  "supporting_evidence": [
    {{
      "finding": "",
      "evidence_type": "",
      "time_range": ["{format_ts(node.start_time)}", "{format_ts(node.end_time)}"],
      "source_tool": "",
      "description": "",
      "confidence": 0.0
    }}
  ],
  "visual_regimes": [
    {{
      "start": "{format_ts(node.start_time)}",
      "end": "{format_ts(node.end_time)}",
      "regional_rhythm_label": "{REGIONAL_RHYTHM_LABELS[0]}",
      "rr_pattern": "",
      "label_reason": "",
      "boundary_confidence": "high | medium | low"
    }}
  ],
  "unresolved_questions": [],
  "confidence": "high | medium | low",
  "decision_reason": "",
  "children": [
    {{
      "start": "{format_ts(node.start_time)}",
      "end": "{format_ts(node.end_time)}",
      "regional_rhythm_label": "{REGIONAL_RHYTHM_LABELS[0]}",
      "split_reason": ""
    }}
  ]
}}"""


def _build_validation_retry_prompt(prompt: str, raw_response: dict, validation_error: Exception, node: HETNode) -> str:
    return (
        f"{prompt}\n\n"
        "The previous JSON failed structural validation. For this same node, return one complete, valid final "
        "JSON object without commentary.\n\nValidation error:\n"
        f"{type(validation_error).__name__}: {validation_error}\n\n"
        "Use these exact node boundaries:\n"
        f"- review_start: {format_ts(node.start_time)}\n"
        f"- review_end: {format_ts(node.end_time)}\n\n"
        "For decision=SPLIT, children must satisfy all of the following:\n"
        f"- The first child.start must equal {format_ts(node.start_time)}\n"
        f"- The last child.end must equal {format_ts(node.end_time)}\n"
        "- Each subsequent start must equal the previous end.\n"
        "- No gaps, overlaps or omission of the final minutes.\n"
        "- If continuous coverage is impossible, change to decision=CONFIRM_LEAF.\n\n"
        "Review the previous invalid JSON below. Do not copy incorrect boundaries.\n"
        f"{json.dumps(normalize_het_fields(_strip_runtime_fields(raw_response)), ensure_ascii=False, indent=2)}"
    )


def _strip_runtime_fields(payload: dict) -> dict:
    stripped = dict(payload or {})
    stripped.pop("_llm_execution_trace", None)
    stripped.pop("_visual_observation", None)
    return stripped


def _build_provider(config: ATEConfig) -> ATELLMProvider:
    model = resolve_model(config.model)
    base_url = resolve_base_url(config.base_url)
    api_key = validate_api_key(config.api_key) if config.api_key else resolve_api_key(config.api_key_env)
    return OpenAICompatibleATEProvider(
        ate_mode=config.ate_mode,
        api_key=api_key,
        model=model,
        base_url=base_url,
        temperature=config.temperature,
        top_p=config.top_p,
        timeout_seconds=config.request_timeout,
        max_interaction_rounds=config.max_interaction_rounds,
        thinking=config.thinking,
    )


def _dict(value: Any) -> dict:
    return dict(value) if isinstance(value, dict) else {}


def _normalize_rhythm_hypothesis(value: Any) -> dict:
    hypothesis = _dict(value)
    legacy_label = hypothesis.pop("macro_rhythm_label", None)
    raw_label = str(hypothesis.get("regional_rhythm_label") or legacy_label or hypothesis.get("dominant_rhythm") or "").strip()
    label = _normalize_regional_rhythm_label(raw_label)
    if label is None:
        raise ValueError("rhythm_hypothesis.regional_rhythm_label must be one of allowed_regional_rhythm_labels")
    hypothesis["regional_rhythm_label"] = label
    hypothesis["dominant_rhythm"] = label
    return hypothesis


_normalize_regional_rhythm_label = normalize_rhythm_label


def _node_fallback_label(node: HETNode) -> str:
    for context in reversed(node.memory.context_log):
        label = _normalize_regional_rhythm_label(str(context.get("parent_provisional_regional_rhythm_label") or ""))
        if label is not None:
            return label
    return SINUS_ECTOPY


def _list(value: Any) -> list:
    return list(value) if isinstance(value, list) else []


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class ContextualATEProvider:
    def __init__(self, provider, *, use_context: bool = True, resume: bool = False, config: ATEConfig | None = None):
        self.config = config
        self._provider_lock = Lock()
        self.provider = provider
        self.use_context = use_context
        self.resume = resume

    def run_ate_node(self, *, image_path: Path, prompt: str, tool_handler) -> dict:
        tools = tool_handler.__self__
        node = tools.node
        planned = next((row["planned_siblings"] for row in reversed(node.memory.context_log)
                        if "planned_siblings" in row), None)
        # DFS can read completed decisions. Wave workers must never read a sibling's live file.
        prev_context = None
        if self.use_context and planned is None and node.node_id != "root":
            paths = (Path(row["path"]) for row in tools.store.to_dict()["artifacts"]
                     if row["kind"] == "llm_normalized_decision")
            prev_context = normalize_het_fields(self._preceding_region(node, paths))
            if prev_context:
                if node.memory.context_log:
                    node.memory.context_log[-1]["preceding_summary"] = prev_context
                else:
                    node.memory.context_log.append({"preceding_summary": prev_context})
        observation = next((row for row in reversed(node.memory.observations) if "sqi_summary" in row), {})
        quality = observation.get("sqi_summary", {})
        review = {"preceding_region": prev_context, "preprocessing_quality": quality}
        if planned is not None:
            review["planned_siblings"] = planned
        if quality.get("valid_beat_count") == 0:
            flag = {"type": "signal_quality_review", "source": quality.get("source"),
                    "description": "Preprocessing identified no usable beats. Review signal quality in this interval."}
            if flag not in node.memory.unresolved_questions:
                node.memory.unresolved_questions.append(flag)
        if self.use_context:
            path = tools.store.node_path(node.node_id, "ate_context.json")
            path.write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
            tools.store.register("ate_context", path, node_id=node.node_id)
            node.memory.regional_summary["ate_context"] = str(path)
        if observation.get("rr_summary", {}).get("rr_count") == 0:
            return {"schema": "holter_reader_ate_decision_v1", "node_id": node.node_id,
                    "review_start": format_ts(node.start_time), "review_end": format_ts(node.end_time),
                    "decision": "TERMINATE", "confidence": "low",
                    "rhythm_hypothesis": {}, "unresolved_questions": ["No usable RR intervals for reliable analysis of this region."],
                    "decision_reason": "quality_limited: no usable RR intervals", "children": []}
        # The base prompt already includes planned siblings in node_creation_context.
        extra = ("\n\nAdditional HolterReader context. Give priority to evidence from this node.\n"
                 + json.dumps({k: v for k, v in review.items() if k != "planned_siblings"},
                              ensure_ascii=False, indent=2)
                 + ("\nPlanned adjacent intervals are provisional parent hypotheses only. Use them to check rhythm continuity across boundaries."
                    if planned is not None else "\nUse the preceding interval to assess rhythm continuity.")) if self.use_context else ""
        # Fully cached or quality-limited runs never need a live client.
        if self.provider is None:
            with self._provider_lock:
                if self.provider is None:
                    if self.config is None:
                        raise ValueError("A live ATE provider requires controller configuration")
                    self.provider = _build_provider(self.config)
        return self.provider.run_ate_node(image_path=image_path, tool_handler=tool_handler,
            prompt=prompt + extra
            + "\nIf signal quality precludes reliable analysis, use TERMINATE and state specific observations, tool evidence and unresolved questions."
            + "\nThe preprocessing valid flag is a rough indicator. A few invalid beats alone cannot justify termination."
            + "\nSplit only for sustained, discernible changes in rhythm or ectopic burden, including transitions between prolonged clean sinus rhythm, sparse ectopy, frequent ectopy and AF-like intervals. Transient rate changes or isolated outliers alone do not justify a split.")

    @staticmethod
    def _preceding_region(node, paths) -> dict | None:
        matches = []
        for path in paths:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["node_id"] == node.node_id or row.get("decision") == "TERMINATE":
                continue
            if parse_ts(row["review_end"], "review_end") == node.start_time:
                matches.append(row)
        if not matches:
            return None
        nearest = max(matches, key=lambda row: parse_ts(row["review_start"], "review_start"))
        return {key: nearest.get(key) for key in (
            "node_id", "review_start", "review_end", "rhythm_hypothesis", "confidence")}


def mark_quality_limited_branches(tree: dict, valid_times: pd.DatetimeIndex) -> list[dict]:
    """Keep every interval in the tree, with only eligible leaves scheduled for Leaf."""
    limitations = []
    recording_end = pd.Timestamp(tree["dataset_summary"]["end_time"])
    for node in tree["nodes"]:
        if node.get("decision") == "TERMINATE":
            limitations.append({"node_id": node["node_id"], "start_time": node["start_time"],
                                "end_time": node["end_time"], "reason": node.get("decision_reason", ""),
                                "observation_count": len(node.get("memory", {}).get("observations", [])),
                                "unresolved_questions": node.get("memory", {}).get("unresolved_questions", [])})
            continue
        if node["node_type"] != "leaf" or node["mode"] != "leaf_resolution":
            continue
        start, end = (pd.Timestamp(node[key]) for key in ("start_time", "end_time"))
        if valid_times.searchsorted(start) < valid_times.searchsorted(
                end, side="right" if end == recording_end else "left"):
            continue
        node.update(mode="quality_limited", state="uncertain", decision="TERMINATE",
                    decision_reason="No usable RR intervals. Analysis stopped for this region.")
        summary = node["memory"]["regional_summary"]
        summary.update(regional_rhythm_label="", dominant_rhythm="",
                       rhythm_description=node["decision_reason"])
        limitations.append({"node_id": node["node_id"], "start_time": node["start_time"],
                            "end_time": node["end_time"], "reason": node["decision_reason"]})
    tree["analysis_limitations"] = limitations
    chronological = sorted(tree["nodes"], key=lambda row: pd.Timestamp(row["start_time"]))
    tree["leaf_nodes"] = [row for row in chronological
                          if row["node_type"] == "leaf" and row["mode"] == "leaf_resolution"]
    tree["uncertain_nodes"] = [row for row in chronological if row["state"] == "uncertain"]
    return limitations


