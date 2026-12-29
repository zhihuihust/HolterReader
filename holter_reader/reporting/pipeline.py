#!/usr/bin/env python3
"""Generate an evidence-grounded Holter report from finalized beats and root evidence."""
from __future__ import annotations

import argparse
from holter_reader.config import add_controller_options
from holter_reader.rhythm import normalize_rhythm_label
import hashlib
import json
import os
from pathlib import Path

from holter_reader.preprocessing.recording_reader import recording_path

import pandas as pd

from holter_reader.preprocessing.beat_stats import (
    analyze_beats, load_beats, read_edf_duration_seconds,
    read_edf_ecg_channel_count, read_edf_start_time, write_results,
)
from holter_reader.reporting.candidates import generate_disease_candidates
from holter_reader.reporting.evidence import generate_evidence_packets
from holter_reader.reporting.sections import SECTIONS_SCHEMA_VERSION, generate_disease_report_section
from holter_reader.reporting.finalize import assemble_final_report, finalize_report, verify_conclusions
from holter_reader.reporting.structured_report import generate_structured_report, verification_sections
from holter_reader.reporting.report_export import PATIENT_REQUIRED_FIELDS, export_report


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _fingerprint(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_packet_evidence(packets: dict, rr_report_path: Path,
                           final_beats_path: Path) -> bool:
    """Expose final beat labels directly; ATE leaf context can be too broad."""
    labels = {"atrial_premature_beats": {"S", "Se"},
              "ventricular_premature_beats": {"V", "Ve"},
              "atrial_fibrillation": {"Af", "AFL"},
              "atrial_escape": {"Se"}, "ventricular_escape": {"Ve"}}
    packet_items = list(packets.get("packets", {}).items())
    if not packet_items:
        return False
    rr_segments = {str(item["segment_id"]): item for item in
                   json.loads(rr_report_path.read_text(encoding="utf-8")).get("segments", [])}
    beats = pd.read_csv(final_beats_path,
                        usecols=["segment_id", "final_symbol", "rr_prev_ms", "timestamp"])
    changed = False
    for disease_id, packet in packet_items:
        disease_labels = labels.get(disease_id)
        if disease_labels:
            relevant_beats = beats.loc[beats["final_symbol"].isin(disease_labels)]
            group_id = f"final_beats_{disease_id}"
            if not relevant_beats.empty and not any(
                item.get("group") == group_id for item in packet.get("tool_evidence", [])
                if isinstance(item, dict)
            ):
                counts = {str(k): int(v) for k, v in
                          relevant_beats["final_symbol"].value_counts().items()}
                location = {str(k): int(v) for k, v in
                            relevant_beats["segment_id"].value_counts().items()}
                packet.setdefault("tool_evidence", []).append({
                    "group": group_id,
                    "type": "final_beat_labels",
                    "description": (f"Final beat labels in final_beats.csv: {counts} across nodes {location}. "
                                    "These document the source of the reported labels and counts. "
                                    "They do not independently confirm ECG morphology."),
                    "symbol_counts": counts,
                    "node_counts": location,
                    "source": "final_beats.final_symbol",
                })
                changed = True
        if packet.get("segments") or packet.get("tool_evidence"):
            continue
        for segment_id, group in beats.groupby("segment_id", sort=False):
            counts = {str(k): int(v) for k, v in group["final_symbol"].value_counts().items()}
            if disease_id == "dominant_rhythm":
                relevant = len(group)
            elif disease_id == "long_rr_or_pause":
                relevant = int((pd.to_numeric(group["rr_prev_ms"], errors="coerce") >= 2000).sum())
            else:
                relevant = sum(counts.get(label, 0) for label in labels.get(disease_id, set()))
            if not relevant:
                continue
            source = rr_segments.get(str(segment_id), {})
            packet["segments"].append({
                "segment_id": str(segment_id),
                "time_range": source.get("time_range"),
                "scatter_pattern": source.get("scatter_pattern"),
                "description": "Beat labels in this segment come from final_beats.final_symbol. "
                               + str(source.get("diagnosis_conclusion") or ""),
                "segment_summary": {"beat_count": int(len(group)),
                                    "symbol_counts": counts,
                                    "symbol_counts_source": "final_beats.final_symbol"},
                "rr_pattern": {},
            })
            changed = True
        if not packet["segments"]:
            raise ValueError(f"Report candidate {disease_id} has no selectable segment evidence")
    return changed


def _aggregation_root(aggregated_het_path: Path) -> tuple[dict, dict]:
    tree = json.loads(aggregated_het_path.read_text(encoding="utf-8"))
    if tree.get("schema") != "holter_reader_aggregation_v1":
        raise ValueError("Expected a completed HolterReader aggregation tree")
    root_id = tree["root_id"]
    decision = tree.get("decisions", {}).get(root_id)
    if not decision or decision.get("decision") != "AGGREGATION_DONE":
        raise ValueError("HolterReader Aggregation root is incomplete")
    return tree, decision


def root_statistics_directory(aggregated_het_path: Path, leaf_beats: Path,
                              het_tree: Path | None, edf: Path | None) -> Path:
    tree, _ = _aggregation_root(aggregated_het_path)
    inputs = tree.get("inputs", {})
    if inputs.get("combined_leaf_beats_sha256") != _fingerprint(leaf_beats):
        raise ValueError("Root evidence belongs to different Leaf beat labels")
    if het_tree and inputs.get("het_tree_sha256") != _fingerprint(het_tree):
        raise ValueError("Root evidence belongs to a different ATE tree")
    if edf and recording_path(tree["edf_path"]).resolve() != recording_path(edf).resolve():
        raise ValueError("Root evidence belongs to a different recording")
    evidence = tree.get("event_evidence", {}).get(tree["root_id"], {})
    if evidence.get("status") != "complete":
        raise ValueError("Root event statistics are incomplete")
    summary_path = Path(evidence["summary_json"])
    if not summary_path.is_file() or not all(
        Path(path).is_file() for path in (*evidence["tables"].values(), evidence["sources_json"])
    ):
        raise ValueError("Root event artifacts are missing")
    return summary_path.parent


def attach_aggregation_evidence(packets: dict, aggregated_het_path: Path) -> bool:
    """Link report sections to the root summary and its event sources."""
    tree, decision = _aggregation_root(aggregated_het_path)
    root_id = tree["root_id"]
    root_evidence = tree.get("event_evidence", {}).get(root_id, {})
    changed = False
    for packet in packets.get("packets", {}).values():
        evidence = packet.setdefault("tool_evidence", [])
        if any(item.get("group") == "aggregation_root" for item in evidence
               if isinstance(item, dict)):
            continue
        evidence.append({
            "group": "aggregation_root",
            "type": "flat_no_bea" if tree.get("aggregation_mode") == "flat_no_bea" else "hierarchical_aggregation",
            "description": "Root rhythm synthesis and recording-wide event statistics. Use the same root statistics for report values.",
            "root_node_id": root_id,
            "rhythm_description": decision.get("rhythm_description", ""),
            "supporting_evidence": decision.get("supporting_evidence", []),
            "unresolved_questions": decision.get("unresolved_questions", []),
            "source": str(aggregated_het_path),
            "event_summary_source": (decision.get("outputs") or {}).get("event_summary_json", ""),
            "event_provenance_source": root_evidence.get("sources_json", ""),
        })
        changed = True
    return changed


def _source_path(value: str, tree_path: Path) -> Path:
    source = Path(value).expanduser()
    candidates = ([source] if source.is_absolute() else
                  [tree_path.parent / source, Path.cwd() / source])
    for candidate in candidates:
        candidate = recording_path(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"ATE source not found: {value}")


def _edf_patient_fields(edf: Path | None) -> dict[str, str]:
    if edf is None or edf.suffix.lower() != ".edf":
        return {}
    raw = edf.open("rb").read(88)[8:88].decode("utf-8", errors="replace").strip()
    parts = raw.split()
    result = {}
    if parts and parts[0].isdigit():
        result["patient_id"] = parts[0]
    if len(parts) >= 4 and any("\u4e00" <= char <= "\u9fff" for char in parts[-1]):
        result["name"] = parts[-1]
    if len(parts) >= 2:
        result["sex"] = {"M": "Male", "F": "Female"}.get(parts[1].upper(), "")
    return result


def prepare_inputs(leaf_beats: Path, het_tree: Path | None, edf: Path | None,
                   patient_info: Path | None, rr_report: Path | None,
                   segment_dir: Path | None, out: Path) -> dict[str, Path | None]:
    """Prepare reporting inputs while preserving final beat labels."""
    tree = json.loads(het_tree.read_text(encoding="utf-8")) if het_tree else None
    if tree and edf is None:
        edf = _source_path(str(tree["edf_path"]), het_tree)
    if edf is not None:
        edf = recording_path(edf)
    if edf is not None and not edf.is_file():
        raise FileNotFoundError(edf)
    frame = pd.read_csv(leaf_beats, encoding="utf-8-sig", low_memory=False)
    if "timestamp" not in frame and "r_timestamp" in frame:
        frame["timestamp"] = frame["r_timestamp"]
    required = {"timestamp", "final_symbol"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Leaf CSV is missing {sorted(required - set(frame.columns))}")
    if frame["final_symbol"].isna().any() or frame["final_symbol"].astype(str).str.strip().eq("").any():
        raise ValueError("Leaf CSV contains missing final_symbol values")
    if "beat_order" in frame.columns:
        if frame["beat_order"].duplicated().any():
            raise ValueError("Leaf CSV contains duplicate beat_order values")
        frame = frame.sort_values("beat_order").reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise", format="mixed")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame["timestamp"].duplicated().any():
        raise ValueError("Leaf CSV contains duplicate timestamps")
    if "rr_prev_ms" in frame.columns:
        frame["rr_prev_ms_leaf"] = frame["rr_prev_ms"]
    # Event statistics use chronological timestamps. Make its evidence
    # packets use the same RR series, including intervals crossing leaf borders.
    frame["rr_prev_ms"] = frame["timestamp"].diff().dt.total_seconds() * 1000
    if tree:
        previous = frame["timestamp"].shift()
        for limitation in tree.get("analysis_limitations", []):
            end = pd.Timestamp(limitation["end_time"])
            frame.loc[previous.lt(end) & frame["timestamp"].ge(end), "rr_prev_ms"] = float("nan")
    if "segment_id" not in frame.columns and "node_id" in frame.columns:
        frame["segment_id"] = frame["node_id"].astype(str)
    if tree:
        leaves = {str(node["node_id"]): node for node in tree.get("nodes", [])
                  if node.get("node_type") == "leaf" and node.get("mode") == "leaf_resolution"}
        if "segment_id" not in frame:
            if len(leaves) != 1:
                raise ValueError("Multi-leaf ATE tree requires node_id in Leaf CSV")
            frame["segment_id"] = next(iter(leaves))
        unknown = set(frame["segment_id"].dropna().astype(str)) - set(leaves)
        if unknown:
            raise ValueError(f"Leaf CSV contains node IDs absent from ATE tree: {sorted(unknown)}")
        missing = set(leaves) - set(frame["segment_id"].dropna().astype(str))
        if missing:
            raise ValueError(f"Leaf CSV is missing ATE leaves: {sorted(missing)}")
        summary_meta = tree.get("dataset_summary") or {}
        valid_expected = summary_meta.get("valid_rr_count")
        row_expected = summary_meta.get("row_count")
        if valid_expected is not None:
            lo = int(valid_expected)
            hi = int(row_expected) if row_expected is not None else lo
            if not (lo <= len(frame) <= hi):
                raise ValueError(f"Leaf CSV has {len(frame)} beats; ATE tree expects {lo}..{hi}")
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    final_beats = inputs / "final_beats.csv"
    frame.to_csv(final_beats, index=False)
    # The evidence code accepts the RR report and segment directory as separate inputs.
    # When no segment run exists, each real ATE leaf is the available segment.
    if rr_report is None:
        if tree is None:
            raise ValueError("Provide --het-tree or an existing --rr-report")
        segments = []
        for node_id, node in leaves.items():
            memory = node.get("memory") or {}
            bv = memory.get("regional_summary") or {}
            observation = (bv.get("regional_rhythm_label") or bv.get("dominant_rhythm") or "")
            observation = normalize_rhythm_label(observation) or observation
            detail = str(bv.get("rhythm_description") or "")[:350]
            if detail:
                observation = f"{observation}. {detail}" if observation else detail
            segments.append({
                "segment_id": node_id,
                "time_range": f"{node.get('start_time') or '?'} to {node.get('end_time') or '?'}",
                "scatter_pattern": None,
                "diagnosis_conclusion": f"ATE rhythm observation: {observation}" if observation else "",
            })
        rr_report = inputs / "rr_report.json"
        _write_json(rr_report, {"schema": "holter_reader_rr_segments_v1", "segments": segments})
    if segment_dir is None:
        segment_dir = inputs / "segments"
        segment_dir.mkdir(exist_ok=True)
        if "segment_id" in frame:
            summaries = {}
            for node_id, group in frame.groupby("segment_id"):
                summaries[str(node_id)] = {
                    "beat_count": int(len(group)),
                    "symbol_counts": {str(k): int(v) for k, v in group["final_symbol"].value_counts().items()},
                }
            _write_json(segment_dir / "segment_summary.json", summaries)
    if patient_info is None:
        patient_info = inputs / "patient_info.json"
        case_id = str(tree.get("dataset_summary", {}).get("patient_id") or "") if tree else ""
        if not case_id and tree:
            case_id = Path(str(tree.get("edf_path") or "")).stem.split("_")[0]
        patient_fields = _edf_patient_fields(edf)
        if not patient_info.exists():
            _write_json(patient_info, {
                field: (patient_fields.get("patient_id", case_id) if field == "patient_id"
                        else patient_fields.get(field, "Not provided"))
                for field in PATIENT_REQUIRED_FIELDS
            })
    for source in (rr_report, segment_dir, patient_info):
        if not source.exists():
            raise FileNotFoundError(source)
    return {"final_beats": final_beats, "rr_report": rr_report,
            "segment_dir": segment_dir, "patient_info": patient_info, "edf": edf}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf-beats", required=True, type=Path,
                        help="Combined leaf predictions from resolution")
    parser.add_argument("--het-tree", type=Path)
    parser.add_argument("--aggregated-het", type=Path,
                        help="Completed HolterReader tree and root event evidence from run_aggregation.py")
    parser.add_argument("--recording", "--edf", dest="edf", type=recording_path)
    parser.add_argument("--report-language", choices=("en", "zh"), default="en")
    parser.add_argument("--patient-info", type=Path)
    parser.add_argument("--rr-report", type=Path)
    parser.add_argument("--segment-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    add_controller_options(parser)
    parser.add_argument("--llm-timeout", type=float, default=600,
                        help="Seconds to wait for each report LLM response (default: 600)")
    parser.add_argument("--stats-only", action="store_true",
                        help="Stop after statistics and disease candidates; no LLM calls")
    parser.add_argument("--single-evidence-call", action="store_true",
                        help="Request evidence for all sections in a single call")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.llm_timeout <= 0:
        parser.error("--llm-timeout must be positive")
    os.environ["HOLTER_REPORT_LLM_TIMEOUT_SECONDS"] = str(args.llm_timeout)
    leaf_beats = args.leaf_beats.expanduser().resolve()
    het_tree = args.het_tree.expanduser().resolve() if args.het_tree else None
    aggregated_het = args.aggregated_het.expanduser().resolve() if args.aggregated_het else None
    out = args.out.expanduser().resolve()
    if not leaf_beats.is_file():
        parser.error(f"Leaf CSV not found: {leaf_beats}")
    if het_tree and not het_tree.is_file():
        parser.error(f"ATE tree not found: {het_tree}")
    if aggregated_het and not aggregated_het.is_file():
        parser.error(f"Aggregation tree not found: {aggregated_het}")
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "report_pipeline_manifest.json"
    signature = {"leaf_beats": str(leaf_beats), "leaf_beats_sha256": _fingerprint(leaf_beats),
                 "het_tree": str(het_tree) if het_tree else None,
                 "het_tree_sha256": _fingerprint(het_tree),
                 "aggregated_het": str(aggregated_het) if aggregated_het else None,
                 "aggregated_het_sha256": _fingerprint(aggregated_het),
                 "edf": str(args.edf.resolve()) if args.edf else None,
                 "patient_info": str(args.patient_info.resolve()) if args.patient_info else None,
                 "patient_info_sha256": _fingerprint(args.patient_info),
                 "rr_report": str(args.rr_report.resolve()) if args.rr_report else None,
                 "rr_report_sha256": _fingerprint(args.rr_report),
                 "segment_dir": str(args.segment_dir.resolve()) if args.segment_dir else None,
                 "model": args.model, "base_url": args.base_url}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("inputs") != signature:
            parser.error("Existing report output belongs to different inputs; choose a new --out")
    def save(status: str) -> None:
        _write_json(manifest_path, {"schema": "holter_reader_report_pipeline_v1", "status": status,
                                    "inputs": signature, "model": args.model})
    save("preparing")
    paths = prepare_inputs(leaf_beats, het_tree, args.edf.expanduser().resolve() if args.edf else None,
                           args.patient_info.expanduser().resolve() if args.patient_info else None,
                           args.rr_report.expanduser().resolve() if args.rr_report else None,
                           args.segment_dir.expanduser().resolve() if args.segment_dir else None, out)
    edf = paths["edf"]
    if aggregated_het:
        stats_dir = root_statistics_directory(aggregated_het, leaf_beats, het_tree, edf)
    else:
        # Standalone compatibility when only the beat table is supplied.
        summary, events = analyze_beats(
            load_beats(paths["final_beats"]), source_path=paths["final_beats"], edf_path=edf,
            edf_duration_seconds=read_edf_duration_seconds(edf) if edf else None,
            recording_start=read_edf_start_time(edf) if edf else None,
            ecg_channel_count=read_edf_ecg_channel_count(edf) if edf else None,
        )
        stats_dir = out / "pre_stats"
        write_results(summary, events, stats_dir)
    candidates = generate_disease_candidates(stats_dir / "summary.json", paths["final_beats"],
                                             paths["patient_info"])
    candidates_path = out / "candidates.json"
    _write_json(candidates_path, candidates)
    save("candidates_complete")
    print(f"Statistics ready: {len(candidates['candidates'])} report candidates from {stats_dir}", flush=True)
    if args.stats_only:
        return 0
    if edf is None:
        parser.error("Full strip verification requires --recording or an ATE tree with edf_path")
    if aggregated_het:
        final_dir = out / "finalize"
        verification_path = final_dir / "conclusion_verification.json"
        strip_manifest_path = final_dir / "strip_manifest.json"
        if not (verification_path.is_file() and strip_manifest_path.is_file()):
            plan = out / "verification_candidates.json"
            _write_json(plan, {"sections": verification_sections(candidates)})
            verify_conclusions(plan, stats_dir / "summary.json", paths["final_beats"],
                               stats_dir / "events", edf, final_dir,
                               model=args.model, base_url=args.base_url, api_key_env=args.api_key_env)
        save("verification_complete")
        final_path = final_dir / "final_report.json"
        if not final_path.is_file():
            tree, decision = _aggregation_root(aggregated_het)
            root_id = tree["root_id"]
            evidence = tree["event_evidence"][root_id]
            report = generate_structured_report(
                candidates, json.loads((stats_dir / "summary.json").read_text(encoding="utf-8")),
                json.loads(verification_path.read_text(encoding="utf-8")),
                root_id=root_id, root_summary=decision.get("rhythm_description", ""),
                sources=json.loads(Path(evidence["sources_json"]).read_text(encoding="utf-8"))["events"],
                limitations=tree.get("analysis_limitations", []),
                model=args.model, base_url=args.base_url, api_key_env=args.api_key_env)
            report["root_evidence"] = {"aggregated_het": str(aggregated_het),
                                       "statistics_json": evidence["summary_json"],
                                       "event_sources_json": evidence["sources_json"]}
            _write_json(final_path, report)
        export = export_report(final_path, verification_path, strip_manifest_path,
                               stats_dir / "summary.json", paths["final_beats"],
                               paths["patient_info"], out / "export", language=args.report_language)
        save("complete")
        print(f"Report ready: {export['html']} and {export['pdf']}", flush=True)
        return 0
    packets_path = out / "evidence_packets.json"
    if not packets_path.is_file():
        packets = generate_evidence_packets(
            candidates_path, stats_dir / "summary.json", paths["final_beats"],
            paths["rr_report"], paths["segment_dir"],
            model=args.model, base_url=args.base_url, api_key_env=args.api_key_env,
            single_llm_call=args.single_evidence_call)
        _write_json(packets_path, packets)
    packets = json.loads(packets_path.read_text(encoding="utf-8"))
    changed = ensure_packet_evidence(packets, paths["rr_report"], paths["final_beats"])
    if aggregated_het:
        changed |= attach_aggregation_evidence(packets, aggregated_het)
    if changed:
        _write_json(packets_path, packets)
    save("evidence_complete")
    sections_path = out / "report_sections.json"
    if not sections_path.is_file():
        section_dir = out / "sections"
        section_dir.mkdir(exist_ok=True)
        sections = {}
        for candidate in candidates["candidates"]:
            disease_id = candidate["id"]
            checkpoint = section_dir / f"{disease_id}.json"
            if checkpoint.is_file():
                section = json.loads(checkpoint.read_text(encoding="utf-8"))
            else:
                print(f"Report section: {disease_id}", flush=True)
                try:
                    section = generate_disease_report_section(
                        disease_id, packets_path, model=args.model, base_url=args.base_url,
                        api_key_env=args.api_key_env, segment_dir=paths["segment_dir"])
                except Exception as exc:
                    _write_json(manifest_path, {"schema": "holter_reader_report_pipeline_v1",
                        "status": "sections_failed", "disease_id": disease_id,
                        "error": f"{type(exc).__name__}: {exc}",
                        "inputs": signature, "model": args.model})
                    raise
                _write_json(checkpoint, section)
            sections[disease_id] = section
        _write_json(sections_path, {"schema_version": SECTIONS_SCHEMA_VERSION,
                                    "sections": sections})
    save("sections_complete")
    final_dir = out / "finalize"
    verification_path = final_dir / "conclusion_verification.json"
    strip_manifest_path = final_dir / "strip_manifest.json"
    if verification_path.is_file() and strip_manifest_path.is_file():
        sections = json.loads(sections_path.read_text(encoding="utf-8"))["sections"]
        verification = json.loads(verification_path.read_text(encoding="utf-8"))
        _write_json(final_dir / "final_report.json", assemble_final_report(
            sections, verification, preverification_summary=json.loads(
                (stats_dir / "summary.json").read_text(encoding="utf-8"))))
    else:
        finalize_report(sections_path, stats_dir / "summary.json", paths["final_beats"],
                        stats_dir / "events", edf, final_dir,
                        model=args.model, base_url=args.base_url, api_key_env=args.api_key_env)
    save("verification_complete")
    export = export_report(final_dir / "final_report.json", verification_path,
                           strip_manifest_path, stats_dir / "summary.json",
                           paths["final_beats"], paths["patient_info"], out / "export", language=args.report_language)
    save("complete")
    print(f"Report ready: {export['html']} and {export['pdf']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
