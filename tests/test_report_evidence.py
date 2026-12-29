from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from holter_reader.reporting.pipeline import ensure_packet_evidence
from holter_reader.reporting.finalize import assemble_final_report
from holter_reader.reporting.sections import generate_disease_report_section


class ReportEvidenceTests(unittest.TestCase):
    def test_af_section_survives_missing_or_failed_strip_verification(self) -> None:
        disease = "atrial_fibrillation"
        text = "阵发性心房颤动共1阵，持续03:43:10。"
        sections = {disease: {"quantitative_report": text}}
        prefix = "strip_af_"
        verification = {"verifications": {disease: {
            "status": "failed", "approved_for_final_report": False, "display_strips": [],
            "checked_items": [
                {"check_id": "af_onset", "passed": True, "strip_ids": [prefix + "onset_001"]},
                {"check_id": "af_episode", "passed": True, "strip_ids": [prefix + "episode_001"]},
                {"check_id": "af_offset", "passed": False, "strip_ids": [prefix + "offset_001"]},
            ],
        }}, "excluded_sections": {disease: {"reason": "Offset unavailable"}}}
        report = assemble_final_report(sections, verification)
        self.assertIn(text, report["report_text"])
        self.assertNotIn(disease, report["excluded_sections"])
        self.assertEqual(report["display_strips"][disease],
                         [prefix + "onset_001", prefix + "episode_001"])
        self.assertTrue(report["needs_human_review"])

        report_without_verification = assemble_final_report(sections, {})
        self.assertIn(text, report_without_verification["report_text"])
        self.assertNotIn(disease, report_without_verification["display_strips"])
        self.assertTrue(report_without_verification["needs_human_review"])

    def test_mixed_af_leaf_exposes_direct_s_evidence_and_resumes_empty_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            beats = root / "final_beats.csv"
            beats.write_text(
                "segment_id,final_symbol,rr_prev_ms,timestamp\n"
                "root_02,Af,700,2025-01-01 00:00:00\n"
                "root_02,S,430,2025-01-01 00:00:01\n"
                "root_02,Se,610,2025-01-01 00:00:02\n", encoding="utf-8")
            rr_report = root / "rr_report.json"
            rr_report.write_text(json.dumps({"segments": [{"segment_id": "root_02"}]}), encoding="utf-8")
            packet = {
                "disease_name": "房性早搏", "statistics": {"placeholder": "ok"},
                "segments": [{"segment_id": "root_02", "description": "房颤样 ATE 节律"}],
                "tool_evidence": [], "constraints": [],
            }
            packets = {"packets": {"atrial_premature_beats": packet}}
            self.assertTrue(ensure_packet_evidence(packets, rr_report, beats))
            self.assertFalse(ensure_packet_evidence(packets, rr_report, beats))
            self.assertEqual(len(packet["tool_evidence"]), 1)
            self.assertEqual(packet["tool_evidence"][0]["symbol_counts"], {"S": 1, "Se": 1})
            packets_path = root / "evidence_packets.json"
            packets_path.write_text(json.dumps(packets, ensure_ascii=False), encoding="utf-8")
            seen = []

            def llm(context: dict, *_: str) -> dict:
                seen.append(context)
                if context["task"] == "evidence_selection":
                    return {"evidence": []}
                return {
                    "conclusion": "偶见房性早搏", "quantitative_report": "偶见房性早搏。",
                    "evidence": ["tool:final_beats_atrial_premature_beats"],
                    "needs_human_review": False,
                }

            section = generate_disease_report_section(
                "atrial_premature_beats", packets_path, model="m", base_url="u",
                api_key_env="k", llm_callable=llm)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[1]["inspected_evidence_ids"],
                             ["tool:final_beats_atrial_premature_beats"])
            self.assertTrue(section["needs_human_review"])


if __name__ == "__main__":
    unittest.main()
