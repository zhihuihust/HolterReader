"""Generate one evidence-grounded report after waveform verification."""
from __future__ import annotations

import json
import os

from .finalize import assemble_final_report
from .knowledge import get_disease_knowledge
from holter_reader.config import resolve_api_key, resolve_base_url, resolve_model
from .llm_options import report_options
from .report_checks import (AF_REPORT_STRIPS, CHECK_STRIPS, ECTOPY, include_section,
                            partial_review, passed_strips, verified_summary, validate_af_subtypes,
                            validate_window_counts)
from .sections import REPORT_TEMPLATES, _numeric_tokens, _parse_llm_json


STATISTICS = {
    "dominant_rhythm": ("recording", "heart_rate"),
    "atrial_fibrillation": ("af_afl",),
    "atrial_premature_beats": ("atrial",),
    "ventricular_premature_beats": ("ventricular",),
    "long_rr_or_pause": ("heart_rate_abnormality", "pauses"),
    "atrial_escape": (),
    "ventricular_escape": (),
}


def verification_sections(candidates: dict) -> dict:
    sections = {}
    for row in candidates["candidates"]:
        name = get_disease_knowledge(row["id"])["name"]
        sections[row["id"]] = {"conclusion": name, "quantitative_report": name,
                               "evidence": [], "needs_human_review": False}
    return sections


def generate_structured_report(candidates: dict, summary: dict, verification: dict, *,
                               root_id: str, root_summary: str, sources: list,
                               limitations: list, model: str, base_url: str,
                               api_key_env: str, llm_callable=None) -> dict:
    verifications = verification.get("verifications", {})
    filtered = verified_summary(summary, verification)
    available = {}
    labels = candidates.get("label_distribution", {})
    for disease_id, section in verification_sections(candidates).items():
        check = verifications.get(disease_id, {})
        if not include_section(disease_id, check):
            continue
        passed = passed_strips(disease_id, check)
        partial = partial_review(disease_id, check)
        keys = STATISTICS[disease_id]
        if disease_id == "long_rr_or_pause":
            stats = summary.get(keys[0], {}).get(keys[1], {})
        elif disease_id in {"atrial_escape", "ventricular_escape"}:
            stats = {"beat_count": labels.get("Se" if disease_id == "atrial_escape" else "Ve", 0)}
        else:
            stats = {key: filtered[key] for key in keys if key in filtered}
            partial |= any(filtered.get(key) != summary.get(key) for key in keys)
        af_without_event = disease_id == "atrial_fibrillation" and not stats.get("af_afl", {}).get("event_count")
        if af_without_event:
            stats = {"af_beat_count": labels.get("Af", 0), "afl_beat_count": labels.get("AFL", 0)}
        kinds = {"atrial_fibrillation": ("af_afl",), "long_rr_or_pause": ("pauses",),
                 "atrial_premature_beats": ("atrial_runs", "atrial_bigeminy", "atrial_trigeminy"),
                 "ventricular_premature_beats": ("ventricular_runs", "ventricular_bigeminy", "ventricular_trigeminy")}
        allowed_kinds = kinds.get(disease_id, ())
        wording = REPORT_TEMPLATES.get(disease_id, "")
        if partial and disease_id in ECTOPY:
            kind, prefix = ECTOPY[disease_id]
            allowed_kinds = tuple(k for k in allowed_kinds if
                ("run_count" in stats[kind] if k.endswith("_runs") else f"{prefix}_representative" in passed))
            wording = "Describe only verified ectopy or runs. Without run statistics, do not infer episode counts or diagnose tachycardia."
        elif partial and disease_id == "dominant_rhythm":
            wording = "Report only recording details and supplied rates. Mention sinus rhythm only if dominant_sinus passed. Omit missing extremes."
        elif disease_id == "long_rr_or_pause":
            wording = "(event_count) long RR intervals or pauses. Longest RR interval (rr_hms) from (start_time) to (end_time). Copy timestamps and rr_hms verbatim. Do not convert units or add threshold values."
        event_refs = [{"id": f"event:{root_id}:{row['kind']}:{row['event_id']}", **row}
                      for row in sources if row["kind"] in allowed_kinds][:12]
        available[disease_id] = {"name": section["conclusion"], "statistics": stats,
            "statistic_reference": f"statistics:{root_id}:{disease_id}", "events": event_refs,
            "verified_checks": list(passed) if disease_id in CHECK_STRIPS else
                [row["check_id"] for row in check.get("checked_items", []) if row.get("passed")],
            "wording": wording if not af_without_event else
                "Retain beat-level AF or AFL findings. Leave episode counts, durations and boundaries for review.",
            "boundary_verification": ({key: key in passed for key in AF_REPORT_STRIPS}
                                      if disease_id == "atrial_fibrillation" else {}),
            "needs_review": (partial or af_without_event or check.get("status") != "passed" or
                             (disease_id == "atrial_fibrillation" and len(passed) < len(AF_REPORT_STRIPS)))}
    # A free-text summary may repeat an unverified extreme or run.
    if filtered != summary:
        root_summary = ""
    context = {"schema": "holter_reader_report_context_v1", "root_id": root_id,
               "root_analysis_summary": root_summary, "findings": available,
               "analysis_limitations": limitations,
               "af_labels": {key: bool(labels.get(key)) for key in ("Af", "AFL")}}
    generator = llm_callable or _call_report_llm
    sections, findings = {}, []
    if available:
        for attempt in range(3):
            response = generator(context, model, base_url, api_key_env)
            try:
                sections, findings = validate_report(response, available, labels)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                context["validation_feedback"] = str(exc)
    report = assemble_final_report(sections, verification)
    report.update(schema_version="holter_reader_report_v1", root_id=root_id,
                  findings=findings, analysis_limitations=limitations)
    if limitations:
        report["needs_human_review"] = True
        intervals = ". ".join(f"{item['start_time']} to {item['end_time']} ({item['reason']})"
                             for item in limitations)
        report["report_text"] += f"\n\nIntervals with limited analysis (review required): {intervals}."
    return report


def validate_report(response: dict, available: dict, labels: dict) -> tuple[dict, list]:
    rows = response.get("findings")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("findings must be an array of objects")
    ids = [row.get("finding_id") for row in rows]
    if any(not isinstance(key, str) for key in ids) or len(ids) != len(available) or set(ids) != set(available):
        raise ValueError("Include each supplied finding exactly once.")
    sections, structured = {}, []
    for row in rows:
        key = row["finding_id"]
        evidence = available[key]
        conclusion, text, refs = (row.get(field) for field in ("conclusion", "text", "evidence_refs"))
        if not isinstance(conclusion, str) or not conclusion.strip() or not isinstance(text, str) or not text.strip():
            raise ValueError(f"{key}: provide conclusion and text")
        allowed = {evidence["statistic_reference"], *(event["id"] for event in evidence["events"])}
        if (not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in allowed for ref in refs)
                or evidence["statistic_reference"] not in refs):
            raise ValueError(f"{key}: cite the supplied statistics and only known event IDs.")
        events = [source for source in evidence["events"] if source["id"] in refs]
        if key == "dominant_rhythm":
            validate_window_counts(conclusion + "\n" + text, evidence["statistics"])
        supported_numbers = _numeric_tokens(evidence["statistics"])
        for event in events:
            supported_numbers |= _numeric_tokens([event["start_time"], event["end_time"]])
        extra_numbers = sorted(_numeric_tokens(conclusion + "\n" + text) - supported_numbers)
        if extra_numbers:
            raise ValueError(
                f"{key}: only use numbers and times from cited evidence "
                f"(unsupported tokens: {', '.join(extra_numbers)})."
            )
        if key == "atrial_fibrillation":
            validate_af_subtypes(conclusion + "\n" + text, labels)
        sections[key] = {"conclusion": conclusion, "quantitative_report": text,
                         "needs_human_review": evidence["needs_review"], "evidence": refs}
        structured.append({"finding_id": key, "conclusion": conclusion,
                           "quantitative_evidence": evidence["statistics"],
                           "temporal_evidence": [{"start_time": event["start_time"], "end_time": event["end_time"]}
                                                 for event in events],
                           "evidence_references": refs, "needs_human_review": evidence["needs_review"],
                           "boundary_verification": evidence["boundary_verification"]})
    return sections, structured


def _call_report_llm(context, model, base_url, api_key_env):
    model = resolve_model(model)
    base_url = resolve_base_url(base_url)
    from openai import OpenAI

    client = OpenAI(api_key=resolve_api_key(api_key_env), base_url=base_url,
                    timeout=float(os.environ.get("HOLTER_REPORT_LLM_TIMEOUT_SECONDS", "600")))
    response = client.chat.completions.create(model=model, **report_options(model, base_url, default_temperature=0.6),
        response_format={"type": "json_object"}, messages=[
            {"role": "system", "content": (
                "Write the complete Holter conclusions in concise clinical English from verified root evidence in one response. "
                'Return only JSON of the form {"findings":[{"finding_id":"","conclusion":"","text":"","evidence_refs":[]}]}. '
                "Include every supplied finding exactly once with key statistics in text. Cite its statistic_reference and only supplied events. "
                "For partially verified sections report only retained items. Never infer missing extremes, runs or episode counts or record them as zero. "
                "Copy numbers and times verbatim from statistics. Never calculate differences, percentages such as the sinus beat fraction, or other derived values. "
                "sinus.window_count and global.window_count count valid heart rate windows. Never report either as a sinus or total beat count. "
                "Omit missing fields. Use af_labels to distinguish atrial fibrillation (Af) from atrial flutter (AFL). "
                "Without recorded AF/AFL events, retain only beat-level findings and flag episode details for review. "
                "Never infer rhythm during signal limitations or recompute recording-wide statistics.")},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ])
    return _parse_llm_json(response.choices[0].message.content)
