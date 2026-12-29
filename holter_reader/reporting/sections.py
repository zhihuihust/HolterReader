from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

from .knowledge import get_disease_knowledge
from .report_checks import validate_af_subtypes, validate_window_counts
from holter_reader.config import resolve_api_key, resolve_base_url, resolve_model
from .llm_options import report_options


SECTIONS_SCHEMA_VERSION = "holter_reader_report_sections_v1"
SECTION_KEYS = {
    "conclusion",
    "quantitative_report",
    "evidence",
    "needs_human_review",
}
LLMCallable = Callable[[dict[str, Any], str, str, str], dict[str, Any]]


REPORT_TEMPLATES: dict[str, str] = {
    "dominant_rhythm": (
        "Recording from (Rec_SD) (Rec_ST) to (Rec_ED) (Rec_ET). Sinus rhythm. "
        "Overall ventricular rate (HR_Min)-(HR_Max) bpm, mean (HR_Avg) bpm. "
        "Sinus rate (Sin_MinHR)-(Sin_MaxHR) bpm, mean (Sin_AvgHR) bpm. "
        "Sinus beats accounted for (Sin_Pct)% of all beats. Longest RR interval (RR_Max) seconds at (RR_Max_Time)."
    ),
    "atrial_fibrillation": (
        "Name atrial fibrillation or atrial flutter according to beat labels. Report (AF_N) episodes, "
        "mean ventricular rate (AF_AvgHR) bpm, total duration (AF_Dur) and burden (AF_Burden). "
        "The longest episode lasted (AF_LDur), starting at (AF_LT)."
    ),
    "atrial_premature_beats": (
        "Occasional or frequent PACs. (SVE_N) PACs accounted for (SVE_Pct)% of all beats. "
        "Isolated PACs (SVE_S), (SVE_Bi) episodes of bigeminy, (SVE_Tri) episodes of trigeminy, "
        "(SVE_Pair) PAC couplets and (SVE_Run) short runs of atrial tachycardia. "
        "Only if SVE_Run > 0, include the longest and fastest runs. "
        "Longest run (SVE_RunLB) consecutive atrial beats, mean atrial rate (SVE_RunLHR) bpm at (SVE_RunLT). "
        "Fastest atrial run (SVE_RunFHR) bpm for (SVE_RunFB) atrial beats at (SVE_RunFT)."
    ),
    "ventricular_premature_beats": (
        "Occasional or frequent unifocal PVCs. (VE_N) PVCs accounted for (VE_Pct)% of all beats. "
        "Isolated PVCs (VE_S), (VE_Bi) episodes of bigeminy, (VE_Tri) episodes of trigeminy, "
        "(VE_Pair) PVC couplets and (VE_Run) short runs of ventricular tachycardia. "
        "Only if VE_Run > 0, include the longest and fastest runs. "
        "Longest run (VE_RunLB) beats, mean heart rate (VE_RunLHR) bpm at (VE_RunLT). "
        "Fastest ventricular run (VE_RunFHR) bpm for (VE_RunFB) beats at (VE_RunFT)."
    ),
    "long_rr_or_pause": "(RR_N) long RR intervals or pauses. Longest RR interval (RR_Max) seconds at (RR_Max_Time).",
    "atrial_escape": "(SEB_N) atrial escape beats, (SEB_Pct)% of all beats.",
    "ventricular_escape": "(VEB_N) ventricular escape beats, (VEB_Pct)% of all beats.",
}


def generate_disease_report_section(
    disease_id: str,
    evidence_packets_path: str | Path,
    *,
    model: str,
    base_url: str,
    api_key_env: str,
    segment_dir: str | Path | None = None,
    llm_callable: LLMCallable | None = None,
) -> dict[str, Any]:
    evidence_packets_path = Path(evidence_packets_path)
    payload = _load_evidence_packets(evidence_packets_path)
    packet = _get_packet(payload, disease_id)
    resolved_segment_dir = _resolve_segment_dir(evidence_packets_path, segment_dir)
    llm = llm_callable or _call_llm
    last_error: ValueError | None = None
    for attempt in range(3):
        base_context = _build_section_context(disease_id, packet)
        selection_context = _build_evidence_selection_context(disease_id, base_context)
        selection = llm(selection_context, model, base_url, api_key_env)
        used_label_fallback = False
        if selection == {"evidence": []}:
            direct_id = f"tool:final_beats_{disease_id}"
            if direct_id in _allowed_evidence_ids(packet):
                print(f"[reporting.sections] using direct beat-label evidence for {disease_id}",
                      file=sys.stderr, flush=True)
                selection = {"evidence": [direct_id]}
                used_label_fallback = True
        inspected_ids = _validate_selected_evidence(selection, packet)
        context = _build_visual_section_context(
            base_context,
            inspected_ids,
            resolved_segment_dir,
        )
        if last_error is not None:
            context["validation_feedback"] = {
                "attempt": attempt,
                "error": str(last_error),
                "required_fix": (
                    "Return complete JSON with only conclusion, quantitative_report, evidence and needs_human_review. "
                    "Use only ID strings from inspected_evidence_ids in the evidence array."
                ),
            }
        try:
            section = llm(context, model, base_url, api_key_env)
            if used_label_fallback:
                section["needs_human_review"] = True
            return _validate_section(section, disease_id, context["evidence_packet"], set(inspected_ids))
        except ValueError as exc:
            last_error = exc
            if attempt == 2:
                raise
            print(
                f"[reporting.sections] retry {disease_id}: {exc}",
                file=sys.stderr,
                flush=True,
            )
    raise AssertionError("unreachable")


def generate_report_sections(
    evidence_packets_path: str | Path,
    *,
    disease_ids: list[str] | None = None,
    model: str,
    base_url: str,
    api_key_env: str,
    segment_dir: str | Path | None = None,
    llm_callable: LLMCallable | None = None,
) -> dict[str, Any]:
    evidence_packets_path = Path(evidence_packets_path)
    payload = _load_evidence_packets(evidence_packets_path)
    packet_ids = list(payload.get("packets", {}).keys())
    selected = disease_ids or packet_ids
    if not selected:
        raise ValueError("No evidence packets are available.")
    sections = {}
    for disease_id in selected:
        print(f"[reporting.sections] generating {disease_id}", file=sys.stderr, flush=True)
        sections[disease_id] = generate_disease_report_section(
            disease_id,
            evidence_packets_path,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            segment_dir=segment_dir,
            llm_callable=llm_callable,
        )
        print(f"[reporting.sections] done {disease_id}", file=sys.stderr, flush=True)
    return {"schema_version": SECTIONS_SCHEMA_VERSION, "sections": sections}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate HolterReader disease report sections.")
    parser.add_argument("--evidence-packets", required=True)
    parser.add_argument("--disease-id", default=None)
    parser.add_argument("--out", required=True)
    from holter_reader.config import add_controller_options
    add_controller_options(parser)
    parser.add_argument("--segment-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.disease_id:
        result = generate_disease_report_section(
            args.disease_id,
            args.evidence_packets,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            segment_dir=args.segment_dir,
        )
    else:
        result = generate_report_sections(
            args.evidence_packets,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            segment_dir=args.segment_dir,
        )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)


def _load_evidence_packets(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    try:
        payload = _read_json(path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"evidence packets must be valid JSON: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("packets"), dict):
        raise ValueError("evidence packets JSON must contain object field: packets")
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON file must be valid: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return payload


def _get_packet(payload: dict[str, Any], disease_id: str) -> dict[str, Any]:
    packets = payload.get("packets", {})
    if disease_id not in packets:
        raise ValueError(f"evidence packet not found for disease_id: {disease_id}")
    packet = packets[disease_id]
    if not isinstance(packet, dict):
        raise ValueError(f"evidence packet must be an object for disease_id: {disease_id}")
    if not isinstance(packet.get("statistics"), dict) or not packet["statistics"]:
        raise ValueError(f"evidence packet statistics are missing for disease_id: {disease_id}")
    return packet


def _build_section_context(disease_id: str, packet: dict[str, Any]) -> dict[str, Any]:
    knowledge = get_disease_knowledge(disease_id)
    packet_for_llm = _enrich_packet_for_section(packet)
    packet_for_llm["disease_name"] = knowledge["name"]
    return {
        "task": "report_section_generation",
        "schema_version": "holter_reader_report_section_context_v1",
        "disease_id": disease_id,
        "evidence_packet": packet_for_llm,
        "report_template": REPORT_TEMPLATES.get(disease_id, ""),
        "rag_basis": knowledge["basis"],
        "output_contract": {
            "required_keys": sorted(SECTION_KEYS),
            "evidence_type": "list[str]",
            "evidence_id_formats": ["segment:<segment_id>", "tool:<group>", "figure:<figure_id>"],
        },
        "instructions": [
            "Use only this evidence_packet. Write quantitative_report in clinical English using report_template.",
            "All numbers must come from evidence_packet.statistics. Precomputed statistics.derived values are allowed.",
            "Use symbol_counts, count and time_range in segments and tool_evidence only to select evidence. Do not report these numbers.",
            "Return evidence as an array of ID strings without descriptions. Cite only segment_id, tool group or figure_id present in this packet.",
            "Set needs_human_review according to evidence sufficiency.",
            "Do not add fields outside the schema.",
        ] + (["Af denotes atrial fibrillation and AFL denotes atrial flutter. Select the name using symbol_counts in "
              "final_beats_atrial_fibrillation. If the subtype or paroxysmal versus persistent pattern is uncertain, "
              "retain supported findings and flag for human review."]
             if disease_id == "atrial_fibrillation" else []),
    }


def _build_evidence_selection_context(disease_id: str, base_context: dict[str, Any]) -> dict[str, Any]:
    packet = base_context["evidence_packet"]
    return {
        "task": "evidence_selection",
        "schema_version": "holter_reader_evidence_selection_context_v1",
        "disease_id": disease_id,
        "disease_name": packet.get("disease_name"),
        "statistics": packet.get("statistics", {}),
        "report_template": base_context.get("report_template", ""),
        "rag_basis": base_context.get("rag_basis", []),
        "available_evidence": _evidence_manifest(packet),
        "output_contract": {
            "required_keys": ["evidence"],
            "evidence_type": "list[str]",
        },
        "instructions": [
            "Identify what needs verification for this section. Select only necessary evidence.",
            "Select a specific figure:<figure_id> for visual review. A tool:<group> alone cannot load an image.",
            "segment:<segment_id> and tool:<group> provide text only. Selected figures are loaded for the next model step.",
            'Return only JSON of the form {"evidence": ["segment:...", "figure:..."]}.',
        ],
    }


def _evidence_manifest(packet: dict[str, Any]) -> dict[str, Any]:
    segments = []
    for segment in packet.get("segments", []):
        if isinstance(segment, dict) and segment.get("segment_id"):
            segments.append(
                {
                    "evidence_id": f"segment:{segment['segment_id']}",
                    "description": segment.get("description"),
                    "time_range": segment.get("time_range"),
                }
            )
    tools = []
    figures = []
    for tool in packet.get("tool_evidence", []):
        if not isinstance(tool, dict):
            continue
        group = tool.get("group")
        figure_ids = [item for item in tool.get("figure_ids") or [] if item]
        if group:
            tools.append(
                {
                    "evidence_id": f"tool:{group}",
                    "type": tool.get("type"),
                    "description": tool.get("description"),
                    "figure_ids": [f"figure:{figure_id}" for figure_id in figure_ids],
                }
            )
        for figure_id in figure_ids:
            figures.append(
                {
                    "evidence_id": f"figure:{figure_id}",
                    "tool_group": f"tool:{group}" if group else None,
                    "type": tool.get("type"),
                    "description": tool.get("description"),
                }
            )
        if tool.get("figure_id"):
            figures.append(
                {
                    "evidence_id": f"figure:{tool['figure_id']}",
                    "tool_group": f"tool:{group}" if group else None,
                    "type": tool.get("type"),
                    "description": tool.get("description"),
                }
            )
    return {"segments": segments, "tools": tools, "figures": figures}


def _validate_selected_evidence(selection: dict[str, Any], packet: dict[str, Any]) -> list[str]:
    if set(selection) != {"evidence"}:
        raise ValueError(f"evidence selection must only contain field evidence, got: {sorted(selection)}")
    evidence = selection.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError("evidence selection field evidence must be a list.")
    allowed = _allowed_evidence_ids(packet)
    selected = []
    for item in evidence:
        if not isinstance(item, str):
            raise ValueError(f"selected evidence item must be a string, got {type(item).__name__}: {item}")
        if item not in allowed:
            raise ValueError(f"selected evidence_id is not present in evidence packet: {item}")
        if item not in selected:
            selected.append(item)
    if not selected:
        raise ValueError("evidence selection must include at least one evidence id.")
    return selected


def _build_visual_section_context(
    base_context: dict[str, Any],
    inspected_ids: list[str],
    segment_dir: Path | None,
) -> dict[str, Any]:
    context = copy.deepcopy(base_context)
    context["inspected_evidence_ids"] = inspected_ids
    context["instructions"] = list(context.get("instructions", [])) + [
        "Cite only IDs from inspected_evidence_ids.",
        "For selected figures, image_inputs contains the actual images for review.",
        "Final evidence must be a subset of inspected_evidence_ids.",
    ]
    context["inspected_text_evidence"] = _selected_text_evidence(context["evidence_packet"], inspected_ids)
    context["image_inputs"] = _selected_image_inputs(inspected_ids, segment_dir)
    return context


def _selected_text_evidence(packet: dict[str, Any], inspected_ids: list[str]) -> list[dict[str, Any]]:
    manifest = _evidence_manifest(packet)
    selected = []
    for group in ["segments", "tools"]:
        for item in manifest[group]:
            if item["evidence_id"] in inspected_ids:
                selected.append(item)
    return selected


def _selected_image_inputs(inspected_ids: list[str], segment_dir: Path | None) -> list[dict[str, Any]]:
    if segment_dir is None:
        return []
    images = []
    for evidence_id in inspected_ids:
        if not evidence_id.startswith("figure:"):
            continue
        figure_id = evidence_id.split(":", 1)[1]
        path = _resolve_figure_path(segment_dir, figure_id)
        images.append(
            {
                "evidence_id": evidence_id,
                "figure_id": figure_id,
                "path": str(path),
                "data_url": _image_data_url(path),
            }
        )
    return images


def _resolve_segment_dir(evidence_packets_path: Path, segment_dir: str | Path | None) -> Path | None:
    if segment_dir is not None:
        path = Path(segment_dir)
        if not path.exists():
            raise FileNotFoundError(f"segment_dir not found: {path}")
        return path
    context_path = evidence_packets_path.with_name("evidence_context_all_grouped.json")
    if context_path.exists():
        try:
            payload = _read_json(context_path)
        except ValueError:
            payload = {}
        inferred = payload.get("input_paths", {}).get("segment_dir") if isinstance(payload, dict) else None
        if inferred:
            path = Path(str(inferred))
            if path.exists():
                return path
    return None


def _resolve_figure_path(segment_dir: Path, figure_id: str) -> Path:
    candidates = [
        segment_dir / "rr_figures" / f"{figure_id}.png",
        segment_dir / "template_images" / f"{figure_id}.png",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"figure image not found for figure_id={figure_id} under {segment_dir}")


def _image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


def _enrich_packet_for_section(packet: dict[str, Any]) -> dict[str, Any]:
    enriched = copy.deepcopy(packet)
    statistics = enriched.setdefault("statistics", {})
    recording = statistics.get("recording") if isinstance(statistics.get("recording"), dict) else {}
    total = recording.get("total_beat_count")
    labels = statistics.get("label_distribution") if isinstance(statistics.get("label_distribution"), dict) else {}
    if not isinstance(total, (int, float)) or total <= 0 or not labels:
        return enriched
    label_percentages = {}
    for label, count in labels.items():
        if isinstance(count, (int, float)):
            label_percentages[label] = round(count * 100.0 / total, 1)
    derived = statistics.setdefault("derived", {})
    if label_percentages:
        derived["label_percentages"] = label_percentages
    if "N" in label_percentages:
        derived["sinus_beat_percentage"] = label_percentages["N"]
    return enriched


def _call_llm(context: dict[str, Any], model: str, base_url: str, api_key_env: str) -> dict[str, Any]:
    model = resolve_model(model)
    base_url = resolve_base_url(base_url)
    api_key = resolve_api_key(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url,
                    timeout=float(os.environ.get("HOLTER_REPORT_LLM_TIMEOUT_SECONDS", "600")))
    messages = _build_llm_messages(context)
    response = client.chat.completions.create(
        model=model,
        **report_options(model, base_url),
        messages=messages,
    )
    return _parse_llm_json(response.choices[0].message.content)


def _build_llm_messages(context: dict[str, Any]) -> list[dict[str, Any]]:
    system = _selection_system_prompt() if context.get("task") == "evidence_selection" else _system_prompt()
    image_inputs = context.get("image_inputs") or []
    text_context = copy.deepcopy(context)
    text_context.pop("image_inputs", None)
    if not image_inputs:
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(text_context, ensure_ascii=False, indent=2)},
        ]
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": json.dumps(text_context, ensure_ascii=False, indent=2),
        }
    ]
    for image in image_inputs:
        content.append(
            {
                "type": "text",
                "text": f"Inspect image {image['evidence_id']}. Cite its ID only if needed.",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image["data_url"]},
            }
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def _system_prompt() -> str:
    return (
        "Write one Holter report section in clinical English. Return only valid JSON starting with { and ending with }. "
        "Address a single condition using only the supplied evidence_packet. Include exactly conclusion, quantitative_report, evidence and needs_human_review. "
        "Return evidence as an array of ID strings without descriptions, restricted to inspected_evidence_ids reviewed this turn. "
        "Use only segment:<segment_id>, tool:<group> or figure:<figure_id>. "
        "The AF conclusion must address paroxysmal versus persistent AF. If uncertain, state that distinction is unresolved and flag for review. "
        "For PACs or PVCs the conclusion must specify occasional or frequent. "
        "Use only numbers from statistics, including precomputed statistics.derived. Numbers in segments and tool_evidence serve only for selection. "
        "Do not generate the complete report."
    )


def _selection_system_prompt() -> str:
    return (
        "Select evidence for one Holter report section. Return only valid JSON starting with { and ending with }. "
        "Use the condition, statistics, template and retrieved clinical guidance to select only necessary items from available_evidence. "
        "Return a single field evidence containing an array of strings. Do not write report text or explanations. "
        "For image review select figure:<figure_id> explicitly. A tool:<group> does not provide the image. Avoid selecting everything."
    )


def _parse_llm_json(content: str | None) -> dict[str, Any]:
    if not content:
        raise ValueError("LLM returned empty content for report section.")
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
            raise ValueError("LLM returned invalid JSON for report section.")
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("LLM returned invalid JSON for report section.") from exc
    if not isinstance(payload, dict):
        raise ValueError("LLM report section must be a JSON object.")
    return payload


def _validate_section(
    section: dict[str, Any],
    disease_id: str,
    packet: dict[str, Any],
    inspected_ids: set[str] | None = None,
) -> dict[str, Any]:
    keys = set(section)
    missing = sorted(SECTION_KEYS - keys)
    extra = sorted(keys - SECTION_KEYS)
    if missing:
        raise ValueError(f"report section missing required fields for {disease_id}: {missing}")
    if extra:
        raise ValueError(f"report section contains unsupported fields for {disease_id}: {extra}")
    if not isinstance(section["evidence"], list):
        raise ValueError("report section evidence must be a list.")
    if not isinstance(section["needs_human_review"], bool):
        raise ValueError("report section needs_human_review must be boolean.")
    _validate_required_words(disease_id, section)
    if disease_id == "atrial_fibrillation":
        counts = next((item.get("symbol_counts") for item in packet.get("tool_evidence", [])
                       if item.get("group") == "final_beats_atrial_fibrillation"), None)
        if counts:
            validate_af_subtypes(f"{section['conclusion']}\n{section['quantitative_report']}", counts)
    elif disease_id == "dominant_rhythm":
        validate_window_counts(f"{section['conclusion']}\n{section['quantitative_report']}", packet["statistics"])
    _validate_evidence_ids(section["evidence"], packet, inspected_ids)
    _validate_numeric_sources(section, packet)
    _validate_required_statistics_values(section, disease_id, packet)
    return section


def _validate_required_words(disease_id: str, section: dict[str, Any]) -> None:
    conclusion = str(section.get("conclusion", ""))
    if disease_id in {"atrial_premature_beats", "ventricular_premature_beats"} and not re.search(
        r"\b(?:occasional|frequent)\b|偶见|偶发|频发", conclusion, re.I
    ):
        raise ValueError(f"{disease_id} conclusion must contain occasional or frequent.")


def _validate_evidence_ids(evidence: list[Any], packet: dict[str, Any], inspected_ids: set[str] | None = None) -> None:
    allowed = _allowed_evidence_ids(packet)
    for item in evidence:
        if not isinstance(item, str):
            raise ValueError(f"evidence item must be a string, got {type(item).__name__}: {item}")
        if item not in allowed:
            raise ValueError(f"evidence_id is not present in evidence packet: {item}")
        if inspected_ids is not None and item not in inspected_ids:
            raise ValueError(f"evidence_id was not inspected by LLM before final output: {item}")


def _allowed_evidence_ids(packet: dict[str, Any]) -> set[str]:
    allowed = set()
    for segment in packet.get("segments", []):
        if isinstance(segment, dict) and segment.get("segment_id"):
            allowed.add(f"segment:{segment['segment_id']}")
    for tool in packet.get("tool_evidence", []):
        if not isinstance(tool, dict):
            continue
        if tool.get("group"):
            allowed.add(f"tool:{tool['group']}")
        for figure_id in tool.get("figure_ids") or []:
            allowed.add(f"figure:{figure_id}")
        if tool.get("figure_id"):
            allowed.add(f"figure:{tool['figure_id']}")
    return allowed


def _validate_numeric_sources(section: dict[str, Any], packet: dict[str, Any]) -> None:
    allowed = _numeric_tokens(packet.get("statistics", {}))
    # Preserve the literal 1 in legacy longest/fastest episode wording.
    allowed.add("1")
    fields = [
        ("conclusion", section.get("conclusion", "")),
        ("quantitative_report", section.get("quantitative_report", "")),
    ]
    for field, text in fields:
        for token in _numeric_tokens(str(text)):
            if token not in allowed:
                raise ValueError(f"numeric token in {field} is not present in statistics: {token}")


def _validate_required_statistics_values(section: dict[str, Any], disease_id: str, packet: dict[str, Any]) -> None:
    report = str(section.get("quantitative_report", ""))
    required = []
    statistics = packet.get("statistics", {})
    if disease_id == "dominant_rhythm":
        return
    elif disease_id == "atrial_fibrillation":
        af = statistics.get("af_afl", {}) if isinstance(statistics.get("af_afl"), dict) else {}
        longest = af.get("longest_event", {}) if isinstance(af.get("longest_event"), dict) else {}
        for value in [
            af.get("event_count"),
            af.get("average_hr_bpm"),
            af.get("total_duration_hms"),
            af.get("burden_percent"),
            longest.get("duration_hms"),
            longest.get("start_time"),
        ]:
            if value is not None:
                required.append(str(value))
    elif disease_id == "atrial_premature_beats":
        atrial = statistics.get("atrial", {}) if isinstance(statistics.get("atrial"), dict) else {}
        longest = atrial.get("longest_run", {}) if isinstance(atrial.get("longest_run"), dict) else {}
        fastest = atrial.get("fastest_run", {}) if isinstance(atrial.get("fastest_run"), dict) else {}
        for value in [
            atrial.get("total_beat_count"),
            atrial.get("beat_percentage"),
            atrial.get("single_count"),
            atrial.get("bigeminy_event_count"),
            atrial.get("trigeminy_event_count"),
            atrial.get("pair_count"),
            atrial.get("run_count"),
        ]:
            if value is not None:
                required.append(str(value))
        if atrial.get("run_count", 0) and longest:
            for value in [longest.get("beat_count"), longest.get("average_hr_bpm"), longest.get("start_time")]:
                if value is not None:
                    required.append(str(value))
        if atrial.get("run_count", 0) and fastest:
            for value in [fastest.get("average_hr_bpm"), fastest.get("beat_count"), fastest.get("start_time")]:
                if value is not None:
                    required.append(str(value))
    elif disease_id == "ventricular_premature_beats":
        ventricular = statistics.get("ventricular", {}) if isinstance(statistics.get("ventricular"), dict) else {}
        longest = ventricular.get("longest_run", {}) if isinstance(ventricular.get("longest_run"), dict) else {}
        fastest = ventricular.get("fastest_run", {}) if isinstance(ventricular.get("fastest_run"), dict) else {}
        for value in [
            ventricular.get("total_beat_count"),
            ventricular.get("beat_percentage"),
            ventricular.get("single_count"),
            ventricular.get("bigeminy_event_count"),
            ventricular.get("trigeminy_event_count"),
            ventricular.get("pair_count"),
            ventricular.get("run_count"),
        ]:
            if value is not None:
                required.append(str(value))
        if ventricular.get("run_count", 0) and longest:
            for value in [longest.get("beat_count"), longest.get("average_hr_bpm"), longest.get("start_time")]:
                if value is not None:
                    required.append(str(value))
        if ventricular.get("run_count", 0) and fastest:
            for value in [fastest.get("average_hr_bpm"), fastest.get("beat_count"), fastest.get("start_time")]:
                if value is not None:
                    required.append(str(value))
    report_tokens = _numeric_tokens(report)
    for value in required:
        missing = sorted(_numeric_tokens(value) - report_tokens)
        if missing:
            raise ValueError(
                f"{disease_id} quantitative_report is missing numeric tokens from statistics value {value}: {missing}"
            )


def _numeric_tokens(value: Any) -> set[str]:
    tokens: set[str] = set()
    if isinstance(value, dict):
        for item in value.values():
            tokens.update(_numeric_tokens(item))
        return tokens
    if isinstance(value, list):
        for item in value:
            tokens.update(_numeric_tokens(item))
        return tokens
    if isinstance(value, int):
        tokens.add(str(value))
        return tokens
    if isinstance(value, float):
        tokens.add(str(value))
        tokens.add(f"{value:.1f}")
        tokens.add(f"{value:.2f}")
        return tokens
    if isinstance(value, str):
        tokens.update(re.findall(r"\d+(?:\.\d+)?", value))
    return tokens


if __name__ == "__main__":
    main()
