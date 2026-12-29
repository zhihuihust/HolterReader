from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .knowledge import get_disease_knowledge
from holter_reader.config import resolve_api_key, resolve_base_url, resolve_model
from .llm_options import report_options


PACKET_SCHEMA_VERSION = "holter_reader_evidence_packet_v1"
PACKETS_SCHEMA_VERSION = "holter_reader_evidence_packets_v1"
RR_THRESHOLD_SECONDS = 2.0
LLMCallable = Callable[[dict[str, Any], str, str, str], dict[str, Any]]
LLM_PACKET_KEYS = {"disease_name", "statistics", "segments", "tool_evidence", "constraints"}


def generate_disease_evidence_packet(
    disease_id: str,
    candidates_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    rr_report_path: str | Path,
    segment_dir: str | Path,
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    llm_callable: LLMCallable | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    inputs = _load_inputs(candidates_path, summary_path, final_beats_path, rr_report_path, segment_dir)
    candidate = _find_candidate(inputs["candidates"], disease_id)
    context = _build_evidence_context(disease_id, candidate, inputs, compact=compact)
    packet = (llm_callable or _call_llm)(context, model, base_url, api_key_env)
    return _validate_packet(packet, disease_id)


def generate_evidence_packets(
    candidates_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    rr_report_path: str | Path,
    segment_dir: str | Path,
    *,
    disease_ids: list[str] | None = None,
    max_workers: int = 3,
    model: str,
    base_url: str,
    api_key_env: str,
    llm_callable: LLMCallable | None = None,
    single_llm_call: bool = False,
    compact: bool = False,
) -> dict[str, Any]:
    candidates_payload = _read_json(Path(candidates_path), "candidates")
    all_ids = [item["id"] for item in candidates_payload.get("candidates", [])]
    selected = disease_ids or all_ids
    if not selected:
        raise ValueError("No disease candidates are available.")
    if single_llm_call:
        inputs = _load_inputs(candidates_path, summary_path, final_beats_path, rr_report_path, segment_dir)
        context = _build_all_diseases_evidence_context(selected, inputs, compact=compact)
        result = (llm_callable or _call_llm_all)(context, model, base_url, api_key_env)
        return _validate_packets_result(result, selected)

    packets: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        future_by_id = {
            executor.submit(
                generate_disease_evidence_packet,
                disease_id,
                candidates_path,
                summary_path,
                final_beats_path,
                rr_report_path,
                segment_dir,
                model=model,
                base_url=base_url,
                api_key_env=api_key_env,
                llm_callable=llm_callable,
                compact=compact,
            ): disease_id
            for disease_id in selected
        }
        for future in as_completed(future_by_id):
            disease_id = future_by_id[future]
            packets[disease_id] = future.result()
    return {"schema_version": PACKETS_SCHEMA_VERSION, "packets": packets}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HolterReader disease evidence packets.")
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--final-beats", required=True)
    parser.add_argument("--rr-report", required=True)
    parser.add_argument("--segment-dir", required=True)
    parser.add_argument("--disease-id", default=None)
    parser.add_argument("--out", required=True)
    from holter_reader.config import add_controller_options
    add_controller_options(parser)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument(
        "--single-llm-call",
        action="store_true",
        help="Send one shared evidence_context to LLM and ask it to output packets for all selected diseases.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Use grouped compact evidence context without dropping important tool evidence.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.disease_id:
        result = generate_disease_evidence_packet(
            args.disease_id,
            args.candidates,
            args.summary,
            args.final_beats,
            args.rr_report,
            args.segment_dir,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            compact=args.compact,
        )
    else:
        result = generate_evidence_packets(
            args.candidates,
            args.summary,
            args.final_beats,
            args.rr_report,
            args.segment_dir,
            max_workers=args.max_workers,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            single_llm_call=args.single_llm_call,
            compact=args.compact,
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


def _load_inputs(
    candidates_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    rr_report_path: str | Path,
    segment_dir: str | Path,
) -> dict[str, Any]:
    candidates_path = Path(candidates_path)
    summary_path = Path(summary_path)
    final_beats_path = Path(final_beats_path)
    rr_report_path = Path(rr_report_path)
    segment_dir = Path(segment_dir)
    for path in [candidates_path, summary_path, final_beats_path, rr_report_path, segment_dir]:
        if not path.exists():
            raise FileNotFoundError(str(path))
    beats = pd.read_csv(final_beats_path, encoding="utf-8-sig")
    if "final_symbol" not in beats.columns:
        raise ValueError("final_beats.csv must contain 'final_symbol'.")
    beats["final_symbol"] = beats["final_symbol"].astype("string").str.strip()
    return {
        "candidates": _read_json(candidates_path, "candidates"),
        "summary": _read_json(summary_path, "summary"),
        "beats": beats,
        "rr_report": _read_json(rr_report_path, "rr_report"),
        "segment_dir": segment_dir,
        "paths": {
            "candidates": str(candidates_path),
            "summary": str(summary_path),
            "final_beats": str(final_beats_path),
            "rr_report": str(rr_report_path),
            "segment_dir": str(segment_dir),
        },
    }


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must contain a JSON object: {path}")
    return payload


def _find_candidate(candidates_payload: dict[str, Any], disease_id: str) -> dict[str, Any]:
    for candidate in candidates_payload.get("candidates", []):
        if candidate.get("id") == disease_id:
            return candidate
    raise ValueError(f"disease_id not found in candidates: {disease_id}")


def _build_evidence_context(
    disease_id: str,
    candidate: dict[str, Any],
    inputs: dict[str, Any],
    *,
    compact: bool = False,
) -> dict[str, Any]:
    knowledge = get_disease_knowledge(disease_id)
    summary = inputs["summary"]
    beats = inputs["beats"]
    segment_dir = inputs["segment_dir"]
    constraints = [
        f"Select evidence relevant to {knowledge['name']} from evidence_context and build one packet.",
        "Restrict statistics to this finding, segments to relevant intervals and tool_evidence to relevant plots, waveforms or final beat labels.",
        "Do not cite evidence for other conditions.",
        "Use numbers only from available_statistics.",
        "If diagnosis_status is suspected, do not state a definitive diagnosis.",
        "Cite evidence for each diagnostic statement.",
        *knowledge["constraints"],
    ]
    return {
        "schema_version": "holter_reader_evidence_context_v1",
        "disease_id": disease_id,
        "disease_name": knowledge["name"],
        "diagnosis_status": "suspected",
        "available_statistics": _available_statistics(summary, beats, compact=compact),
        "available_segments": _available_segments(inputs["rr_report"], segment_dir, beats, compact=compact),
        "available_tool_evidence": _available_tool_evidence(segment_dir, compact=compact),
        "rag_basis": knowledge["basis"],
        "constraints": constraints,
        "output_contract": {
            "required_top_level_keys": sorted(LLM_PACKET_KEYS),
            "description": "Select relevant evidence from available_* and return only disease_name, statistics, segments, tool_evidence and constraints.",
        },
        "input_paths": inputs["paths"],
    }


def _build_all_diseases_evidence_context(
    disease_ids: list[str],
    inputs: dict[str, Any],
    *,
    compact: bool = False,
) -> dict[str, Any]:
    candidates = [_find_candidate(inputs["candidates"], disease_id) for disease_id in disease_ids]
    disease_specs = []
    constraints_by_disease = {}
    rag_basis_by_disease = {}
    for disease_id, candidate in zip(disease_ids, candidates):
        knowledge = get_disease_knowledge(disease_id)
        constraints = [
            f"Select evidence for {knowledge['name']} from the shared evidence_context and build a separate packet.",
            "Limit statistics, segments and tool_evidence to relevant measurements, intervals, plots, waveforms and final beat labels.",
            "Keep evidence for other conditions out of this packet.",
            "Use numbers only from available_statistics.",
            "Cite evidence for each diagnostic statement.",
            *knowledge["constraints"],
        ]
        disease_specs.append(
            {
                "disease_id": disease_id,
                "disease_name": knowledge["name"],
                "diagnosis_status": "suspected",
                "required_packet_keys": sorted(LLM_PACKET_KEYS),
            }
        )
        constraints_by_disease[disease_id] = constraints
        rag_basis_by_disease[disease_id] = knowledge["basis"]

    beats = inputs["beats"]
    return {
        "schema_version": "holter_reader_all_diseases_evidence_context_v1",
        "diseases": disease_specs,
        "available_statistics": _available_statistics(inputs["summary"], beats, compact=compact),
        "available_segments": _available_segments(inputs["rr_report"], inputs["segment_dir"], beats, compact=compact),
        "available_tool_evidence": _available_tool_evidence(inputs["segment_dir"], compact=compact),
        "rag_basis_by_disease": rag_basis_by_disease,
        "constraints_by_disease": constraints_by_disease,
        "output_contract": {
            "top_level_keys": ["packets"],
            "packet_keys": sorted(LLM_PACKET_KEYS),
            "description": "Return only packets, indexed by disease_id. Each packet must contain exactly disease_name, statistics, segments, tool_evidence and constraints.",
        },
        "input_paths": inputs["paths"],
    }


def _available_statistics(summary: dict[str, Any], beats: pd.DataFrame, *, compact: bool = False) -> dict[str, Any]:
    statistics = {
        "dominant_rhythm": _statistics_for_disease("dominant_rhythm", summary, beats),
        "atrial_fibrillation": _statistics_for_disease("atrial_fibrillation", summary, beats),
        "atrial_premature_beats": _statistics_for_disease("atrial_premature_beats", summary, beats),
        "ventricular_premature_beats": _statistics_for_disease("ventricular_premature_beats", summary, beats),
        "long_rr_or_pause": _statistics_for_disease("long_rr_or_pause", summary, beats),
        "atrial_escape": _statistics_for_disease("atrial_escape", summary, beats),
        "ventricular_escape": _statistics_for_disease("ventricular_escape", summary, beats),
    }
    if not compact:
        return statistics
    return {key: _compact_statistics(value) for key, value in statistics.items()}


def _available_segments(
    rr_report: dict[str, Any],
    segment_dir: Path,
    beats: pd.DataFrame,
    *,
    compact: bool = False,
) -> list[dict[str, Any]]:
    segments = rr_report.get("segments", [])
    if not isinstance(segments, list):
        return []
    matched = []
    segment_summary = _load_segment_json(segment_dir, "segment_summary.json")
    final_symbol_counts = _segment_symbol_counts_from_final_beats(beats)
    rr_pattern = _load_segment_json(segment_dir, "rr_pattern_summary.json")
    for segment in segments:
        segment_id = str(segment.get("segment_id", ""))
        item = {
            "segment_id": segment_id,
            "time_range": segment.get("time_range"),
            "scatter_pattern": segment.get("scatter_pattern"),
            "description": segment.get("diagnosis_conclusion"),
            "segment_summary": _compact_segment_summary(
                segment_summary.get(segment_id, {}),
                final_symbol_counts.get(segment_id),
            ),
            "rr_pattern": rr_pattern.get(segment_id, {}),
        }
        if compact:
            item = _compact_segment(item)
        matched.append(item)
    return matched


def _available_tool_evidence(segment_dir: Path, *, compact: bool = False) -> list[dict[str, Any]]:
    evidence = []
    for figure in sorted((segment_dir / "rr_figures").glob("*.png")):
            item = {
                "type": "RR trend plot",
                "figure_id": figure.stem,
                "image_path": str(figure),
                "description": "Select this RR trend if relevant to the finding.",
            }
            evidence.append(_compact_tool_item(item) if compact else item)
    template_images = _load_segment_json(segment_dir, "template_images.json")
    for items in template_images.values():
        if not isinstance(items, list):
            continue
        for item in items:
            image_path = _rewrite_image_path(item.get("image_path"), segment_dir)
            tool_item = {
                "type": "waveform template",
                "figure_id": Path(image_path).stem if image_path else None,
                "image_path": image_path,
                "segment_id": item.get("segment_id"),
                "candidate_pool": item.get("candidate_pool"),
                "template_id": item.get("template_id"),
                "description": item.get("reason") or "Select this waveform template if relevant to the finding.",
                "symbol_counts": item.get("symbol_counts"),
                "rr_class_counts": item.get("rr_class_counts"),
                "rr_prev_median": item.get("rr_prev_median"),
                "rr_next_median": item.get("rr_next_median"),
            }
            evidence.append(_compact_tool_item(tool_item) if compact else tool_item)
    if compact:
        return _group_tool_evidence(evidence)
    return evidence


def _statistics_for_disease(disease_id: str, summary: dict[str, Any], beats: pd.DataFrame) -> dict[str, Any]:
    labels = _label_counts(beats)
    if disease_id == "dominant_rhythm":
        return {
            "recording": summary.get("recording", {}),
            "heart_rate": summary.get("heart_rate", {}),
            "heart_rate_abnormality": summary.get("heart_rate_abnormality", {}),
            "label_distribution": labels,
            "rr": _rr_summary(beats),
        }
    if disease_id == "atrial_fibrillation":
        af_labels = {"Af", "AFL"}
        return {
            "af_afl": summary.get("af_afl", {}),
            "label_distribution": _select_counts(labels, af_labels),
            "af_rr": _rr_summary(beats[beats["final_symbol"].isin(af_labels)]),
        }
    if disease_id == "atrial_premature_beats":
        atrial_labels = {"S", "Se"}
        return {
            "atrial": summary.get("atrial", {}),
            "label_distribution": _select_counts(labels, atrial_labels),
        }
    if disease_id == "ventricular_premature_beats":
        ventricular_labels = {"V", "Ve"}
        return {
            "ventricular": summary.get("ventricular", {}),
            "label_distribution": _select_counts(labels, ventricular_labels),
        }
    if disease_id == "long_rr_or_pause":
        long_rr = _long_rr_events(beats, RR_THRESHOLD_SECONDS)
        return {
            "pauses": summary.get("heart_rate_abnormality", {}).get("pauses", {}),
            "RR_Th": RR_THRESHOLD_SECONDS,
            "RR_N": len(long_rr),
            "RR_Max": long_rr[0]["rr_seconds"] if long_rr else None,
            "RR_Max_Time": long_rr[0]["timestamp"] if long_rr else None,
            "long_rr_events": long_rr[:20],
        }
    if disease_id in {"atrial_escape", "ventricular_escape"}:
        return {"label_distribution": labels, "rr": _rr_summary(beats)}
    raise ValueError(f"Unsupported disease_id: {disease_id}")


def _segments_for_disease(
    disease_id: str,
    rr_report: dict[str, Any],
    segment_dir: Path,
    beats: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    segments = rr_report.get("segments", [])
    if not isinstance(segments, list):
        return []
    keywords = _segment_keywords(disease_id)
    matched = []
    segment_summary = _load_segment_json(segment_dir, "segment_summary.json")
    final_symbol_counts = _segment_symbol_counts_from_final_beats(beats) if beats is not None else {}
    rr_pattern = _load_segment_json(segment_dir, "rr_pattern_summary.json")
    for segment in segments:
        text = json.dumps(segment, ensure_ascii=False)
        if disease_id != "dominant_rhythm" and not any(re.search(pattern, text, re.I) for pattern in keywords):
            continue
        segment_id = str(segment.get("segment_id", ""))
        matched.append(
            {
                "segment_id": segment_id,
                "time_range": segment.get("time_range"),
                "scatter_pattern": segment.get("scatter_pattern"),
                "description": segment.get("diagnosis_conclusion"),
                "segment_summary": _compact_segment_summary(
                    segment_summary.get(segment_id, {}),
                    final_symbol_counts.get(segment_id),
                ),
                "rr_pattern": rr_pattern.get(segment_id, {}),
            }
        )
    return matched


def _tool_evidence_for_disease(disease_id: str, segment_dir: Path) -> list[dict[str, Any]]:
    evidence = []
    if disease_id in {"dominant_rhythm", "atrial_fibrillation", "long_rr_or_pause"}:
        for figure in sorted((segment_dir / "rr_figures").glob("*.png")):
            evidence.append(
                {
                    "type": "RR trend plot",
                    "figure_id": figure.stem,
                    "image_path": str(figure),
                    "description": "RR trend supporting interval patterns relevant to this finding.",
                }
            )
    template_images = _load_segment_json(segment_dir, "template_images.json")
    pools = _template_pool_keywords(disease_id)
    for items in template_images.values():
        if not isinstance(items, list):
            continue
        for item in items:
            pool = str(item.get("candidate_pool", ""))
            if not any(keyword in pool.lower() for keyword in pools):
                continue
            image_path = _rewrite_image_path(item.get("image_path"), segment_dir)
            evidence.append(
                {
                    "type": "waveform template",
                    "figure_id": Path(image_path).stem if image_path else None,
                    "image_path": image_path,
                    "segment_id": item.get("segment_id"),
                    "candidate_pool": pool,
                    "template_id": item.get("template_id"),
                    "description": item.get("reason") or "Waveform template supporting morphology relevant to this finding.",
                    "symbol_counts": item.get("symbol_counts"),
                    "rr_class_counts": item.get("rr_class_counts"),
                    "rr_prev_median": item.get("rr_prev_median"),
                    "rr_next_median": item.get("rr_next_median"),
                }
            )
    return evidence


def _call_llm(context: dict[str, Any], model: str, base_url: str, api_key_env: str) -> dict[str, Any]:
    model = resolve_model(model)
    base_url = resolve_base_url(base_url)
    api_key = resolve_api_key(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url,
                    timeout=float(os.environ.get("HOLTER_REPORT_LLM_TIMEOUT_SECONDS", "600")))
    response = client.chat.completions.create(
        model=model,
        **report_options(model, base_url),
        messages=[
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, indent=2)},
        ],
    )
    content = response.choices[0].message.content
    packet = _parse_llm_json(content)
    if not isinstance(packet, dict):
        raise ValueError("LLM evidence packet must be a JSON object.")
    return packet


def _call_llm_all(context: dict[str, Any], model: str, base_url: str, api_key_env: str) -> dict[str, Any]:
    model = resolve_model(model)
    base_url = resolve_base_url(base_url)
    api_key = resolve_api_key(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url,
                    timeout=float(os.environ.get("HOLTER_REPORT_LLM_TIMEOUT_SECONDS", "600")))
    response = client.chat.completions.create(
        model=model,
        **report_options(model, base_url),
        messages=[
            {"role": "system", "content": _system_prompt_all()},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, indent=2)},
        ],
    )
    content = response.choices[0].message.content
    payload = _parse_llm_json(content)
    if not isinstance(payload, dict):
        raise ValueError("LLM evidence packets result must be a JSON object.")
    return payload


def _system_prompt() -> str:
    return (
        "Build one Holter evidence packet in English. Return only valid JSON starting with { and ending with }. "
        "Select evidence directly relevant to this condition from available_statistics, available_segments and available_tool_evidence in evidence_context. "
        "Exclude unrelated findings. All numbers must come from available_statistics. Never present a suspected diagnosis as confirmed. "
        "Do not write the final report. Include exactly five top-level fields, all required: disease_name, statistics, segments, tool_evidence, constraints. "
        "Do not add schema_version, disease_id, diagnosis_status, rag_basis, llm_audit or other fields."
    )


def _system_prompt_all() -> str:
    return (
        "Build Holter evidence packets in English. Return only valid JSON starting with { and ending with }. "
        "Use the shared evidence_context to build one packet for every entry in diseases. Select directly relevant evidence from "
        "available_statistics, available_segments and available_tool_evidence separately for each condition. Never transfer evidence across conditions. "
        "Use numbers only from available_statistics. Return a single top-level field packets, an object keyed by disease_id. "
        "Each packet must contain exactly disease_name, statistics, segments, tool_evidence and constraints. "
        "Group evidence of the same type for the same condition in one object. Avoid lengthy descriptions of individual figures or templates. "
        "In segments keep only segment_id, time_range, a concise description and key counts. "
        "Do not add schema_version, diagnosis_status, rag_basis, llm_audit or other fields. Do not write the final report."
    )


def _parse_llm_json(content: str | None) -> dict[str, Any]:
    if not content:
        raise ValueError("LLM returned empty content for disease evidence packet.")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM returned invalid JSON for disease evidence packet.")
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid JSON for disease evidence packet.") from exc
    if not isinstance(payload, dict):
        raise ValueError("LLM evidence packet must be a JSON object.")
    return payload


def _validate_packet(packet: dict[str, Any], disease_id: str) -> dict[str, Any]:
    keys = set(packet)
    missing = sorted(LLM_PACKET_KEYS - keys)
    extra = sorted(keys - LLM_PACKET_KEYS)
    if missing:
        raise ValueError(f"LLM packet missing required fields for {disease_id}: {missing}")
    if extra:
        raise ValueError(f"LLM packet contains unsupported fields for {disease_id}: {extra}")
    if not isinstance(packet["disease_name"], str) or not packet["disease_name"].strip():
        raise ValueError("LLM packet field disease_name must be a non-empty string.")
    for key in ["statistics", "segments", "tool_evidence", "constraints"]:
        if not isinstance(packet[key], (dict, list)):
            raise ValueError(f"LLM packet field {key} must be a JSON object or array.")
    return packet


def _validate_packets_result(result: dict[str, Any], disease_ids: list[str]) -> dict[str, Any]:
    keys = set(result)
    if keys != {"packets"}:
        raise ValueError(f"LLM all-disease result must only contain top-level field 'packets', got: {sorted(keys)}")
    packets = result.get("packets")
    if not isinstance(packets, dict):
        raise ValueError("LLM all-disease result field packets must be a JSON object.")
    missing = sorted(set(disease_ids) - set(packets))
    extra = sorted(set(packets) - set(disease_ids))
    if missing:
        raise ValueError(f"LLM all-disease result missing disease packets: {missing}")
    if extra:
        raise ValueError(f"LLM all-disease result contains unsupported disease packets: {extra}")
    return {
        "schema_version": PACKETS_SCHEMA_VERSION,
        "packets": {
            disease_id: _validate_packet(packets[disease_id], disease_id)
            for disease_id in disease_ids
        },
    }


def _load_segment_json(segment_dir: Path, name: str) -> dict[str, Any]:
    path = segment_dir / name
    if not path.exists():
        return {}
    return _read_json(path, name)


def _compact_statistics(value: Any) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key in {"input", "corr_stats", "similarity_stats", "long_rr_events"}:
                continue
            if key == "label_distribution":
                result[key] = {k: v for k, v in child.items() if v}
            else:
                result[key] = _compact_statistics(child)
        return result
    if isinstance(value, list):
        return [_compact_statistics(item) for item in value[:5]]
    return value


def _compact_segment(segment: dict[str, Any]) -> dict[str, Any]:
    summary = segment.get("segment_summary") or {}
    rr_pattern = segment.get("rr_pattern") or {}
    return {
        "segment_id": segment.get("segment_id"),
        "time_range": segment.get("time_range"),
        "description": segment.get("description"),
        "symbol_counts": summary.get("symbol_counts"),
        "rr_interpretation": rr_pattern.get("interpretation"),
        "af_irregularity_score": rr_pattern.get("af_irregularity_score"),
    }


def _compact_tool_item(item: dict[str, Any]) -> dict[str, Any]:
    compact = {
        "type": item.get("type"),
        "figure_id": item.get("figure_id"),
    }
    for key in ["segment_id", "candidate_pool", "template_id", "symbol_counts", "rr_prev_median", "rr_next_median"]:
        if item.get(key) is not None:
            compact[key] = item.get(key)
    description = item.get("description")
    if description:
        compact["description"] = str(description)[:80]
    return compact


def _group_tool_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in evidence:
        group_type = str(item.get("type") or "tool")
        group_key = "rr_trend" if group_type == "RR trend plot" else str(item.get("candidate_pool") or "template")
        groups.setdefault((group_type, group_key), []).append(item)

    grouped = []
    for (group_type, group_key), items in groups.items():
        figure_ids = [item.get("figure_id") for item in items if item.get("figure_id")]
        segment_ids = _sorted_unique(item.get("segment_id") for item in items if item.get("segment_id"))
        template_ids = _sorted_unique(item.get("template_id") for item in items if item.get("template_id") is not None)
        symbol_counts = _merge_counts(item.get("symbol_counts") for item in items)
        rr_prev = [item.get("rr_prev_median") for item in items if item.get("rr_prev_median") is not None]
        rr_next = [item.get("rr_next_median") for item in items if item.get("rr_next_median") is not None]
        grouped.append(
            {
                "type": group_type,
                "group": group_key,
                "count": len(items),
                "figure_ids": figure_ids,
                "segment_ids": segment_ids,
                "template_ids": template_ids,
                "symbol_counts": symbol_counts or None,
                "rr_prev_median_range": _number_range(rr_prev),
                "rr_next_median_range": _number_range(rr_next),
                "description": _group_description(group_type, group_key, len(items)),
            }
        )
    return grouped


def _sorted_unique(values: Any) -> list[Any]:
    return sorted(set(values), key=lambda value: str(value))


def _merge_counts(items: Any) -> dict[str, int]:
    merged: dict[str, int] = {}
    for counts in items:
        if not isinstance(counts, dict):
            continue
        for key, value in counts.items():
            try:
                merged[str(key)] = merged.get(str(key), 0) + int(value)
            except (TypeError, ValueError):
                continue
    return merged


def _number_range(values: list[Any]) -> dict[str, float] | None:
    numbers = []
    for value in values:
        try:
            numbers.append(float(value))
        except (TypeError, ValueError):
            pass
    if not numbers:
        return None
    return {"min": min(numbers), "max": max(numbers)}


def _group_description(group_type: str, group_key: str, count: int) -> str:
    if group_type == "RR trend plot":
        return f"{count} RR trend plots. Select intervals relevant to this finding."
    return f"{count} waveform template groups from candidate_pool={group_key}."


def _label_counts(beats: pd.DataFrame) -> dict[str, int]:
    return {str(k): int(v) for k, v in beats["final_symbol"].value_counts().items()}


def _select_counts(counts: dict[str, int], labels: set[str]) -> dict[str, int]:
    return {label: counts[label] for label in sorted(labels) if label in counts}


def _rr_summary(beats: pd.DataFrame) -> dict[str, Any]:
    if "rr_prev_ms" not in beats.columns or beats.empty:
        return {"count": int(len(beats)), "max_rr_seconds": None, "max_rr_time": None}
    rr = pd.to_numeric(beats["rr_prev_ms"], errors="coerce")
    if rr.dropna().empty:
        return {"count": int(len(beats)), "max_rr_seconds": None, "max_rr_time": None}
    idx = rr.idxmax()
    return {
        "count": int(len(beats)),
        "max_rr_seconds": round(float(rr.loc[idx]) / 1000.0, 3),
        "max_rr_time": _timestamp_at(beats, idx),
    }


def _long_rr_events(beats: pd.DataFrame, threshold_seconds: float) -> list[dict[str, Any]]:
    if "rr_prev_ms" not in beats.columns:
        return []
    rr = pd.to_numeric(beats["rr_prev_ms"], errors="coerce")
    selected = beats.loc[rr >= threshold_seconds * 1000].copy()
    selected["_rr_seconds"] = rr.loc[selected.index] / 1000.0
    selected = selected.sort_values("_rr_seconds", ascending=False)
    return [
        {
            "timestamp": _timestamp_at(selected, idx),
            "rr_seconds": round(float(row["_rr_seconds"]), 3),
            "final_symbol": str(row["final_symbol"]),
        }
        for idx, row in selected.iterrows()
    ]


def _timestamp_at(beats: pd.DataFrame, idx: Any) -> str | None:
    for column in ["timestamp", "r_timestamp"]:
        if column in beats.columns and pd.notna(beats.at[idx, column]):
            return str(beats.at[idx, column])
    return None


def _segment_symbol_counts_from_final_beats(beats: pd.DataFrame) -> dict[str, dict[str, int]]:
    if "segment_id" not in beats.columns:
        return {}
    counts: dict[str, dict[str, int]] = {}
    for segment_id, group in beats.groupby(beats["segment_id"].astype(str), dropna=False):
        counts[str(segment_id)] = {str(k): int(v) for k, v in group["final_symbol"].value_counts().items()}
    return counts


def _compact_segment_summary(
    summary: dict[str, Any],
    final_symbol_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    compact = {
        key: summary.get(key)
        for key in ["beat_count", "symbol_counts", "rr_class_counts", "rr_prev_stats", "segment_prior_type", "segment_diagnosis"]
        if key in summary
    }
    if final_symbol_counts is not None:
        compact["symbol_counts"] = final_symbol_counts
        compact["symbol_counts_source"] = "final_beats.final_symbol"
        compact["beat_count"] = sum(final_symbol_counts.values())
    return compact


def _segment_keywords(disease_id: str) -> list[str]:
    return {
        "dominant_rhythm": [],
        "atrial_fibrillation": [r"房颤|房扑|心房[颤扑]动|\b(?:af|afib|afl|a[- ]?fib|atrial (?:fibrillation|flutter))\b"],
        "atrial_premature_beats": [r"房早|房性|房速|\b(?:sves?|pacs?|apcs?|premature atrial|atrial (?:ectopy|premature|tachycardia|runs?))\b"],
        "ventricular_premature_beats": [r"室早|室性|室速|\b(?:pvcs?|v|ves?|vt|premature ventricular|ventricular (?:ectopy|premature|tachycardia|runs?))\b"],
        "long_rr_or_pause": [r"长R-?R|停搏|\b(?:long|prolonged)\s+R[- ]?R\b|\bpauses?\b"],
        "atrial_escape": [r"房性逸搏|逸搏|\batrial escape\b"],
        "ventricular_escape": [r"室性逸搏|逸搏|\bventricular escape\b"],
    }.get(disease_id, [])


def _template_pool_keywords(disease_id: str) -> list[str]:
    return {
        "atrial_fibrillation": ["af_"],
        "atrial_premature_beats": ["_s_", "to_s", "suspicious_s", "missed_s"],
        "ventricular_premature_beats": ["_v_", "missed_v", "v_overcall", "s_to_v"],
        "long_rr_or_pause": ["escape"],
        "atrial_escape": ["escape"],
        "ventricular_escape": ["escape"],
    }.get(disease_id, [])


def _rewrite_image_path(image_path: Any, segment_dir: Path) -> str | None:
    if not image_path:
        return None
    original = Path(str(image_path))
    local = segment_dir / "template_images" / original.name
    if local.exists():
        return str(local)
    if original.exists():
        return str(original)
    return str(local)


if __name__ == "__main__":
    main()
