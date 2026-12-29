"""Report-stage regression tests. No network or case data required."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from holter_reader.reporting import finalize
from holter_reader.reporting.finalize import _call_verification_llm, assemble_final_report
from holter_reader.reporting.report_checks import CHECK_STRIPS, include_section, verified_summary
from holter_reader.reporting.report_export import _summary_cards
from holter_reader.reporting.structured_report import _call_report_llm, generate_structured_report


def check(disease, **answers):
    strips = CHECK_STRIPS[disease]
    return {"status": "passed_with_review", "approved_for_final_report": False,
            "checked_items": [{"check_id": k, "strip_ids": [strips[k]], "passed": v}
                              for k, v in answers.items()],
            "display_strips": list(strips.values())}


class ReportChecksTests(unittest.TestCase):
    def test_atrial_verification_retries_with_manifest_check_id(self):
        disease = "atrial_premature_beats"
        check_id = "sve_representative"
        sid = "strip_sve_representative_001"
        strips = [{"disease_id": disease, "check_id": check_id, "strip_id": sid}]
        row = {"check_id": check_id, "passed": True, "strip_ids": [sid],
               "comment": "提前出现的异形P波后见窄QRS。"}
        valid = {"status": "passed", "approved_for_final_report": True,
                 "checked_items": [row], "display_strips": [sid]}
        invalid = {**valid, "checked_items": [{**row, "check_id": "确认房早形态"}]}
        with self.assertRaisesRegex(ValueError, check_id):
            finalize._validate_verification_item(invalid, strips)

        contexts = []

        def model(context, *_):
            contexts.append(context)
            return invalid if len(contexts) == 1 else valid

        item = finalize._verify_one_with_retries(disease, {}, strips, "offline", "", "", model)
        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[0]["output_contract"]["required_check_ids"], [check_id])
        self.assertIn(check_id, contexts[1]["validation_feedback"]["error"])
        self.assertEqual(item, valid)
        self.assertTrue(include_section(disease, item))

    def test_verification_requires_each_check_on_its_own_strip(self):
        disease = "atrial_fibrillation"
        strips = [{"disease_id": disease, "check_id": key, "strip_id": sid}
                  for key, sid in CHECK_STRIPS[disease].items()]
        item = check(disease, af_onset=False, af_episode=True, af_offset=False)
        for row in item["checked_items"]:
            row["comment"] = "RR间期不规则。"
        self.assertEqual(finalize._validate_verification_item(item, strips), item)
        item["checked_items"][0]["strip_ids"] = [CHECK_STRIPS[disease]["af_episode"]]
        with self.assertRaisesRegex(ValueError, "af_onset"):
            finalize._validate_verification_item(item, strips)
        failed = finalize._failed_verification("offline", strips)
        self.assertEqual(finalize._validate_verification_item(failed, strips), failed)

    def test_kimi_options_on_both_requests(self):
        with patch.dict(os.environ, {"TEST_REPORT_KEY": "offline"}), patch("openai.OpenAI") as sdk:
            create = sdk.return_value.chat.completions.create
            create.return_value = SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="{}"))])
            for call in (_call_verification_llm, _call_report_llm):
                call({}, "kimi-test", "https://moonshot.example/v1", "TEST_REPORT_KEY")
                self.assertEqual(create.call_args.kwargs["temperature"], 0.6)
                self.assertEqual(create.call_args.kwargs["extra_body"], {"thinking": {"type": "disabled"}})
            _call_report_llm({}, "other", "https://example.org/v1", "TEST_REPORT_KEY")
            self.assertNotIn("extra_body", create.call_args.kwargs)

    def test_partial_sections_survive_cached_veto_without_failed_stats_or_images(self):
        hr, sve = "dominant_rhythm", "atrial_premature_beats"
        verification = {"verifications": {
            hr: check(hr, dominant_sinus=True, hr_slowest=True, hr_fastest=False),
            sve: check(sve, sve_representative=True, sve_longest_run=False, sve_fastest_run=False),
        }, "excluded_sections": {hr: {}, sve: {}}}
        summary = {"heart_rate": {"global": {"average_hr_bpm": 75, "slowest": {"hr_bpm": 50},
                                              "fastest": {"hr_bpm": 161}}},
                   "atrial": {"total_beat_count": 61, "run_count": 2, "short_run_count": 2,
                              "longest_run": {"beat_count": 3}, "fastest_run": {"beat_count": 3}}}
        def model(context, *_):
            self.assertNotIn("161", str(context))
            findings = context["findings"]
            self.assertEqual(set(findings), {hr, sve})
            self.assertEqual(findings[sve]["statistics"]["atrial"], {"total_beat_count": 61})
            self.assertEqual(findings[sve]["events"], [])
            return {"findings": [{"finding_id": k, "conclusion": text, "text": text,
                                   "evidence_refs": [findings[k]["statistic_reference"]]}
                                  for k, text in [(hr, "窦性心律，最慢50次/分。"), (sve, "房早61次。")]]}
        report = generate_structured_report(
            {"candidates": [{"id": hr, "name": "主导心律"}, {"id": sve, "name": "房早"}]},
            summary, verification, root_id="root", root_summary="最快161次/分",
            sources=[{"event_id": 1, "kind": "atrial_runs"}], limitations=[],
            model="offline", base_url="", api_key_env="", llm_callable=model)
        self.assertEqual(report["included_sections"], [hr, sve])
        self.assertEqual(report["excluded_sections"], {})
        self.assertTrue(report["needs_human_review"])
        self.assertEqual(report["display_strips"][hr], ["strip_dominant_sinus_001", "strip_hr_slowest_001"])
        self.assertEqual(report["display_strips"][sve], ["strip_sve_representative_001"])
        self.assertEqual(summary["atrial"]["run_count"], 2)
        cards = _summary_cards(verified_summary(summary, verification))
        self.assertEqual(cards["heart_rate"]["fastest"], "--")
        self.assertEqual(cards["atrial"]["run_count"], "--")
        self.assertEqual(cards["atrial"]["total"], "61")
        old = assemble_final_report({hr: {"quantitative_report": "最快161次/分"},
                                     sve: {"quantitative_report": "短阵房速2阵"}},
                                    verification, preverification_summary=summary)
        self.assertNotIn("161", old["report_text"])
        self.assertNotIn("房速", old["report_text"])
        self.assertIn("61", old["report_text"])

    def test_independent_run_and_all_failed_section(self):
        ve, hr = "ventricular_premature_beats", "dominant_rhythm"
        verification = {"verifications": {
            ve: check(ve, ve_representative=True, ve_longest_run=True, ve_fastest_run=False),
            hr: check(hr, dominant_sinus=False, hr_fastest=False)}}
        stats = verified_summary({"ventricular": {"total_beat_count": 20, "run_count": 2,
            "fastest_run": {"beat_count": 3}, "longest_run": {"beat_count": 6}}}, verification)
        self.assertEqual(stats["ventricular"], {"total_beat_count": 20, "longest_run": {"beat_count": 6}})
        result = assemble_final_report({ve: {"quantitative_report": "室性早搏"},
                                        hr: {"quantitative_report": "未核验"}}, verification)
        self.assertEqual(result["included_sections"], [ve])
        self.assertEqual(result["display_strips"][ve], ["strip_ve_representative_001", "strip_ve_longest_run_001"])

    def test_long_rr_checks_share_one_strip(self):
        key = "long_rr_or_pause"
        for approved in (False, True):
            item = {"status": "passed_with_review" if approved else "failed",
                    "approved_for_final_report": approved, "checked_items": [
                {"check_id": "排除漏检", "strip_ids": ["strip_long_rr_001"], "passed": True},
                {"check_id": "排除导联脱落", "strip_ids": ["strip_long_rr_001"], "passed": False}]}
            result = assemble_final_report({key: {"quantitative_report": "长RR"}}, {"verifications": {key: item}})
            self.assertEqual(result["included_sections"], [])

    def test_long_rr_validation_feedback_lists_unsupported_tokens(self):
        key = "long_rr_or_pause"
        verification = {"verifications": {key: {"status": "passed", "approved_for_final_report": True,
            "checked_items": [{"check_id": "确认长RR", "strip_ids": ["strip_long_rr_001"], "passed": True}],
            "display_strips": ["strip_long_rr_001"]}}}
        summary = {"heart_rate_abnormality": {"pauses": {
            "event_count": 7, "longest_pause": {"rr_hms": "00:00:03",
                "start_time": "2025-01-02T11:44:19", "end_time": "2025-01-02T11:44:23"}}}}
        seen = []
        def model(context, *_):
            seen.append(dict(context))
            ref = context["findings"][key]["statistic_reference"]
            if len(seen) == 1:
                self.assertIn("rr_hms", context["findings"][key]["wording"])
                return {"findings": [{"finding_id": key, "conclusion": "长R-R间期",
                                      "text": "长R-R间期7次，最长3秒。", "evidence_refs": [ref]}]}
            self.assertIn("3", context["validation_feedback"])
            return {"findings": [{"finding_id": key, "conclusion": "长R-R间期",
                                  "text": "长R-R间期7次，最长00:00:03（2025-01-02T11:44:19至2025-01-02T11:44:23）。",
                                  "evidence_refs": [ref]}]}
        report = generate_structured_report(
            {"candidates": [{"id": key, "name": "长R-R间期"}]}, summary, verification,
            root_id="root", root_summary="", sources=[], limitations=[],
            model="offline", base_url="", api_key_env="", llm_callable=model)
        self.assertEqual(len(seen), 2)
        self.assertEqual(report["included_sections"], [key])
