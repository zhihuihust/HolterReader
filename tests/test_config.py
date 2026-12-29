"""Offline controller, prompt language and bilingual evidence contracts."""
import inspect
import json
import re
from argparse import ArgumentParser

import pandas as pd
import pytest

from holter_reader import config
from holter_reader.aggregation import aggregation_llm, reconciliation
from holter_reader.exploration import ate_agent, ate_llm, plots
from holter_reader.leaf_resolution import af_resolver, batch, leaf_tools, prompts, resolver, strategy
from holter_reader.leaf_resolution.base_provider import OpenAICompatibleLeafProvider
from holter_reader.leaf_resolution.provider import LeafDecisionProvider
from holter_reader.reporting import evidence, finalize, knowledge, report_checks, sections, structured_report
from holter_reader.reporting.report_language import clinical_text_en, clinical_text_zh
from holter_reader.workspace.het import HETNode


def test_live_configuration(monkeypatch):
    for key in ("HOLTER_READER_MODEL", "HOLTER_READER_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    parser = ArgumentParser()
    config.add_controller_options(parser)
    assert config.default_model() == config.default_base_url() == ""
    for provider in (ate_llm.OpenAICompatibleATEProvider, LeafDecisionProvider,
                     aggregation_llm.OpenAICompatibleAggregationProvider):
        with pytest.raises(ValueError, match="HOLTER_READER_MODEL or pass --model"):
            provider(api_key="offline")
        with pytest.raises(ValueError, match="HOLTER_READER_BASE_URL or pass --base-url"):
            provider(api_key="offline", model="offline")
    monkeypatch.setenv("HOLTER_READER_MODEL", " env-model ")
    monkeypatch.setenv("HOLTER_READER_BASE_URL", " https://env.invalid/v1 ")
    assert (config.resolve_model(), config.resolve_base_url()) == ("env-model", "https://env.invalid/v1")
    args = parser.parse_args(["--model", " cli ", "--base-url", " https://cli.invalid/v1 "])
    assert (config.resolve_model(args.model), config.resolve_base_url(args.base_url)) == ("cli", "https://cli.invalid/v1")


@pytest.mark.parametrize("label,legacy", [
    ("Stable sinus", "窦性心律"), ("Sinus + ectopy", "窦性心律主导候选，伴散在早搏样离群点"),
    ("Frequent ectopy", "频发早搏样表现"), ("AF/AFL-like", "房颤样 RR 绝对不齐表现"),
])
def test_bilingual_hypotheses(label, legacy):
    summary = {"regional_rhythm_label": legacy}
    node = HETNode.from_dict(dict(node_id="x", node_type="leaf", start_time="2025-01-01",
        end_time="2025-01-02", start_ms=0, end_ms=86400000, confidence="中", memory={"B_v": summary}))
    assert node.memory.regional_summary["regional_rhythm_label"] == label
    assert node.confidence == "medium"
    assert ate_agent._normalize_regional_rhythm_label(label.upper()) == label
    assert strategy.focus_for(label) == strategy.focus_for(legacy)
    assert plots._rhythm_color(label) == plots._rhythm_color(legacy)
    for lang in ("en", "zh"):
        assert plots._short_rhythm(label, lang) == plots._short_rhythm(legacy, lang)
    for value in (label, legacy):
        assert batch._uses_af_resolver("resolver", value) == (label == "AF/AFL-like")
        assert not batch._uses_af_resolver("local_rr", value)
    assert label in leaf_tools.trend_prompt(node)
    assert label in reconciliation.build_aggregation_prompt(node, {"direct_children": [summary]})
    assert label in clinical_text_en(label)
    assert re.search(r"[一-鿿]", clinical_text_zh(label))


def test_controller_prompts_are_english(tmp_path):
    start = pd.Timestamp("2025-01-01")
    node = ate_agent._new_node(node_id="root", parent_id=None, depth=0, start=start,
        end=start + pd.Timedelta(minutes=30), dataset_start=start, node_type="root")
    parts = [ate_llm.TOOL_SCHEMAS, af_resolver.AF_PROMPT_SUFFIX, leaf_tools.trend_prompt(node),
             resolver.INSTRUCTIONS, resolver.REFLECTION_INSTRUCTIONS, strategy.FOCI,
             prompts.instructions("agent", per_bucket_budget=1, leaf_budget=2),
             aggregation_llm.build_aggregation_prompt(node, {}), knowledge.DISEASE_KNOWLEDGE,
             evidence._system_prompt(), evidence._system_prompt_all(), sections.REPORT_TEMPLATES,
             sections._selection_system_prompt(), sections._system_prompt(),
             finalize._verification_system_prompt(True), finalize._verification_context("atrial_fibrillation", {}, [])]
    for mode in ("single_session", "two_stage"):
        cfg = ate_agent.ATEConfig(tmp_path / "beats.csv", tmp_path, ate_mode=mode)
        prompt = ate_agent._build_prompt(node, {}, [], {}, cfg)
        parts.append(ate_llm.render_prompt_markdown(prompt, ate_mode=mode))
    for func in (ate_agent._build_validation_retry_prompt, ate_agent.ContextualATEProvider.run_ate_node,
                 ate_llm.OpenAICompatibleATEProvider.run_ate_node, ate_llm.OpenAICompatibleATEProvider._run_visual_observation,
                 OpenAICompatibleLeafProvider.decide, LeafDecisionProvider.decide, af_resolver.resolve_af_leaf,
                 reconciliation.run_aggregation_node, aggregation_llm.OpenAICompatibleAggregationProvider.run_aggregation_node,
                 evidence._build_evidence_context, evidence._build_all_diseases_evidence_context,
                 sections._build_section_context, sections._build_evidence_selection_context,
                 finalize._verification_messages, finalize._checklist_for_disease, structured_report._call_report_llm,
                 structured_report.generate_structured_report):
        parts.append(inspect.getsource(func))
    assert not re.search(r"[\u3400-\u9fff]", json.dumps(parts, ensure_ascii=False, default=str))


def test_english_report_guards():
    for term in ("AF", "atrial fibrillation", "AFib", "房颤"):
        with pytest.raises(ValueError):
            report_checks.validate_af_subtypes(term, {"AFL": 1})
    report_checks.validate_af_subtypes("Atrial flutter (AFL)", {"AFL": 1})
    stats = {"heart_rate": {"sinus": {"window_count": 4321}}}
    for text in ("4321 sinus beats", "Sinus beat count: 4321"):
        with pytest.raises(ValueError, match="window_count"):
            report_checks.validate_window_counts(text, stats)
    report_checks.validate_window_counts("4321 valid sinus rate windows", stats)
    with pytest.raises(ValueError):
        finalize._reject_label_dependent_comment("Automatic labels indicate PVCs.")
    for key, text in (("atrial_premature_beats", "Occasional PACs"), ("ventricular_premature_beats", "Frequent PVCs")):
        sections._validate_required_words(key, {"conclusion": text})
    text = "1. Sinus rhythm. Mean heart rate 72 bpm.\n2. Occasional PACs. No pauses."
    assert clinical_text_en(text) == text
    assert "平均心率72次/分" in clinical_text_zh(text) and "未见停搏" in clinical_text_zh(text)
    assert "Cannot exclude" in clinical_text_zh("Cannot exclude atrial flutter.")
