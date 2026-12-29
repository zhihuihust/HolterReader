from __future__ import annotations

import unittest

from holter_reader.leaf_resolution.origin_rules import member_qrs_status, member_width_profile, resolve_bucket_origin
from holter_reader.leaf_resolution.leaf_tools import (audit_early_origin,
    prepare_provisional_n_reference)
from holter_reader.leaf_resolution.leaf_models import LeafBucket


def member(order: int, widths: dict[str, tuple[int, str]]) -> dict:
    return {"beat_order": order, "leads": {
        lead: {"QRS": {"QRSDuration": width}, "boundary_quality": {"status": quality}}
        for lead, (width, quality) in widths.items()}}


def fused(widths: dict[str, tuple[int, str]], *, atrial: bool = False) -> dict:
    return {"leads": {alias: {"status": "ok", "qrs_ms": width,
            "boundary_quality_status": quality,
            "eligible_beat_count": 100, "aligned_beat_count": 100,
            "p": {"exist": atrial},
            "pr": {"computable": atrial, "interval": 250 if atrial else None}}
            for alias, (width, quality) in widths.items()}}


class OriginRuleTests(unittest.TestCase):
    def test_same_round_n_proposal_becomes_reference_before_origin_check(self):
        class Tools:
            buckets = {"normal": LeafBucket("normal", "timing_other", [1, 2, 3]),
                       "early": LeafBucket("early", "early_timing_candidate", [4])}
            candidate_group_by_order = {1: "timing_other", 2: "timing_other", 3: "timing_other"}
            featuredb_by_request = {"old": {"normal_reference_status": "unavailable"}}

        tools = Tools()
        trace = []
        reference = prepare_provisional_n_reference(tools,
            [{"bucket_id": "normal", "symbol": "N"},
             {"bucket_id": "early", "symbol": "S"}], trace)
        self.assertEqual(reference, "normal")
        self.assertEqual(tools.buckets["normal"].candidate_group, "N")
        self.assertEqual(tools.candidate_group_by_order[2], "N")
        self.assertFalse(tools.featuredb_by_request)

    def test_agent_inspected_template_can_keep_explained_origin_label(self):
        class Tools:
            buckets = {"early": LeafBucket("early", "early_timing_candidate", [1, 2])}
            def handle(self, name, args):
                return {"ok": True, "origin_resolution_if_early": {
                    "symbol": "U", "reason": "width and atrial evidence conflict"}}

        trace = []
        result = audit_early_origin(Tools(),
            [{"bucket_id": "early", "symbol": "S", "reason": "Agent inspected the template"}],
            trace, "classification", {"early"})
        self.assertEqual(result[0]["symbol"], "S")
        self.assertEqual(trace[0]["rule_symbol"], "U")
        self.assertEqual(trace[0]["source"], "origin_audit")
        self.assertTrue(trace[0]["template_reviewed"])

    def test_member_width_profile_filters_suspect_boundaries(self):
        measurement = {"member_checks": [
            {"measurement": {"QRS": {"QRSDuration": width},
                             "boundary_quality": {"status": quality}}}
            for width, quality in [(100, "usable"), (110, "usable"),
                                   (170, "suspect"), (130, "usable")]]}
        result = member_width_profile(measurement)
        self.assertEqual(result["usable_count"], 3)
        self.assertEqual(result["median_qrs_ms"], 110)
        self.assertEqual(result["wide_count"], 1)

    def test_wide_template_conflicting_with_same_lead_members_can_be_s(self):
        distribution = {"leads": {
            "V5": {"usable_count": 123, "median_qrs_ms": 106, "wide_fraction": 42/123},
            "V1": {"usable_count": 114, "median_qrs_ms": 102, "wide_fraction": 30/114},
            "aVR": {"usable_count": 127, "median_qrs_ms": 48, "wide_fraction": 4/127}}}
        timing = {"status": "measured", "reference_rr_median_ms": 750,
                  "rr_prev_median_ms": 415, "rr_next_median_ms": 720}
        result = resolve_bucket_origin([], None,
            fused_template=fused({"V5": (132, "usable"), "V1": (140, "usable"),
                                  "aVR": (42, "usable")}, atrial=True),
            member_distribution=distribution, timing_context=timing)
        self.assertEqual(result["symbol"], "S")
        self.assertTrue(result["wide_template_contradicted"])

    def test_one_narrow_lead_does_not_overrule_wide_template(self):
        distribution = {"leads": {
            "V5": {"usable_count": 94, "median_qrs_ms": 128, "wide_fraction": 68/94},
            "V1": {"usable_count": 55, "median_qrs_ms": 138, "wide_fraction": 43/55},
            "aVR": {"usable_count": 119, "median_qrs_ms": 48, "wide_fraction": 7/119}}}
        timing = {"status": "measured", "reference_rr_median_ms": 750,
                  "rr_prev_median_ms": 355, "rr_next_median_ms": 680}
        result = resolve_bucket_origin([], None,
            fused_template=fused({"V5": (134, "usable"), "V1": (224, "suspect"),
                                  "aVR": (80, "usable")}, atrial=True),
            member_distribution=distribution, timing_context=timing)
        self.assertEqual(result["symbol"], "U")
        self.assertFalse(result["wide_template_contradicted"])

    def test_supported_wide_template_lead_is_not_overruled_by_narrow_other_leads(self):
        distribution = {"leads": {
            "V5": {"usable_count": 100, "median_qrs_ms": 90, "wide_fraction": .1},
            "V1": {"usable_count": 100, "median_qrs_ms": 95, "wide_fraction": .1},
            "aVR": {"usable_count": 100, "median_qrs_ms": 145, "wide_fraction": .8}}}
        timing = {"status": "measured", "reference_rr_median_ms": 750,
                  "rr_prev_median_ms": 400, "rr_next_median_ms": 700}
        result = resolve_bucket_origin([], None,
            fused_template=fused({"V5": (90, "usable"), "V1": (95, "usable"),
                                  "aVR": (150, "usable")}),
            member_distribution=distribution, timing_context=timing)
        self.assertEqual(result["symbol"], "V")
        self.assertFalse(result["wide_template_contradicted"])

    def test_missing_rr_reference_does_not_auto_promote_s(self):
        distribution = {"leads": {
            "V5": {"usable_count": 123, "median_qrs_ms": 106, "wide_fraction": .34},
            "V1": {"usable_count": 114, "median_qrs_ms": 102, "wide_fraction": .26}}}
        result = resolve_bucket_origin([], None,
            fused_template=fused({"V5": (132, "usable"), "V1": (140, "usable")},
                                 atrial=True), member_distribution=distribution)
        self.assertEqual(result["symbol"], "U")

    def test_one_usable_wide_lead_overrides_other_narrow_leads(self):
        result = member_qrs_status(member(7, {"V5": (56, "usable"),
            "V1": (150, "usable"), "aVR": (74, "usable")}))
        self.assertEqual(result["status"], "wide")
        self.assertEqual([item["lead"] for item in result["wide_leads"]], ["V1"])

    def test_suspect_wide_does_not_establish_v(self):
        result = member_qrs_status(member(8, {"V5": (58, "usable"),
            "V1": (170, "suspect"), "aVR": (74, "usable")}))
        self.assertEqual(result["status"], "uncertain")

    def test_wide_fused_template_can_support_v(self):
        votes = [member_qrs_status(member(i, {"V5": (150 if i < 5 else 55, "usable"),
            "V1": (60, "usable"), "aVR": (70, "usable")})) for i in range(8)]
        similarity = {"members": [{"beat_order": i, "min_lead_correlation": .7}
                                  for i in range(8)]}
        result = resolve_bucket_origin(votes, similarity,
            fused_template=fused({"V5": (150, "usable"), "V1": (60, "usable"), "aVR": (70, "usable")}))
        self.assertEqual(result["symbol"], "V")
        self.assertEqual(result["width_counts"]["wide"], 5)

    def test_one_wide_sample_cannot_make_a_narrow_template_v(self):
        votes = [member_qrs_status(member(i, {"V5": (150 if i < 3 else 55, "usable"),
            "V1": (60, "usable"), "aVR": (70, "usable")})) for i in range(8)]
        similarity = {"members": [{"beat_order": i, "min_lead_correlation": .7}
                                  for i in range(8)]}
        result = resolve_bucket_origin(votes, similarity,
            fused_template=fused({"V5": (80, "usable"), "V1": (60, "usable"), "aVR": (70, "usable")}))
        self.assertNotEqual(result["symbol"], "V")
        self.assertEqual(result["width_counts"]["wide"], 3)

    def test_preceding_t_wave_false_p_does_not_block_wide_qrs_v(self):
        template = fused({"V5": (150, "usable"), "V1": (112, "usable"),
                          "aVR": (152, "usable")}, atrial=True)
        for alias, interval, duration in (("V5", 304, 182), ("V1", 342, 152), ("aVR", 270, 96)):
            template["leads"][alias]["pr"]["interval"] = interval
            template["leads"][alias]["p"]["duration"] = duration
        votes = [member_qrs_status(member(i, {"V5": (150, "usable")})) for i in range(6)]
        result = resolve_bucket_origin(votes, None, fused_template=template)
        self.assertEqual(result["width_counts"]["wide"], 6)
        self.assertEqual(result["width_counts"]["narrow"], 0)
        self.assertEqual(result["n_like_count"], 0)
        self.assertEqual(result["symbol"], "V")
        self.assertEqual(result["fused_template_atrial_leads"], [])

    def test_discordant_cross_lead_pr_does_not_block_wide_qrs_v(self):
        template = fused({"V5": (178, "usable"), "V1": (108, "usable"),
                          "aVR": (160, "usable")}, atrial=True)
        for alias, interval, duration in (("V5", 266, 102), ("V1", 120, 62), ("aVR", 246, 74)):
            template["leads"][alias]["pr"]["interval"] = interval
            template["leads"][alias]["p"]["duration"] = duration
        votes = [member_qrs_status(member(i, {"V5": (178 if i < 7 else 96, "usable"),
                                              "V1": (108, "usable")})) for i in range(8)]
        result = resolve_bucket_origin(votes, None, fused_template=template)
        self.assertEqual(result["width_counts"], {"wide": 7, "narrow": 1, "uncertain": 0})
        self.assertEqual(result["n_like_count"], 0)
        self.assertEqual(result["fused_template_atrial_leads"], ["V1", "aVR"])
        self.assertIs(result["fused_template_atrial_concordant"], False)
        self.assertEqual(result["symbol"], "V")

    def test_concordant_cross_lead_pr_keeps_wide_qrs_unresolved(self):
        template = fused({"V5": (132, "usable"), "V1": (140, "usable")}, atrial=True)
        template["leads"]["V5"]["pr"]["interval"] = 180
        for interval, expected in ((210, "U"), (240, "U"), (241, "V")):
            with self.subTest(interval=interval):
                template["leads"]["V1"]["pr"]["interval"] = interval
                result = resolve_bucket_origin([], None, fused_template=template)
                self.assertIs(result["fused_template_atrial_concordant"], expected == "U")
                self.assertEqual(result["symbol"], expected)

    def test_atrial_evidence_pr_and_p_duration_limits(self):
        template = fused({"V5": (150, "usable"), "V1": (112, "usable")}, atrial=True)
        for interval, duration, expected in ((80, 140, "U"), (260, None, "U"),
                                             (79, 96, "V"), (250, 141, "V"), (float("nan"), 96, "V")):
            with self.subTest(interval=interval, duration=duration):
                for lead in template["leads"].values():
                    lead["pr"]["interval"] = interval
                    lead["p"]["duration"] = duration
                result = resolve_bucket_origin([], None, fused_template=template)
                self.assertEqual(result["symbol"], expected)

    def test_wide_template_with_atrial_evidence_stays_unresolved(self):
        votes = [member_qrs_status(member(i, {"V5": (150, "usable"),
            "V1": (60, "usable"), "aVR": (70, "usable")})) for i in range(8)]
        result = resolve_bucket_origin(votes, None, fused_template=fused(
            {"V5": (132, "usable"), "V1": (140, "usable"), "aVR": (42, "usable")},
            atrial=True))
        self.assertEqual(result["symbol"], "U")
        self.assertEqual(set(result["fused_template_wide_leads"]), {"V5", "V1"})

    def test_poor_template_alignment_cannot_support_whole_bucket_v(self):
        template = fused({"V5": (150, "usable"), "V1": (70, "usable")})
        for lead in template["leads"].values():
            lead["aligned_beat_count"] = 1
        result = resolve_bucket_origin([], None, fused_template=template)
        self.assertEqual(result["symbol"], "U")

    def test_n_like_beat_is_s_when_patient_n_is_also_wide(self):
        votes = [member_qrs_status(member(i, {"V5": (166, "usable"),
            "V1": (70, "usable"), "aVR": (75, "usable")})) for i in range(4)]
        similarity = {"status": "measured", "members": [{"beat_order": i, "min_lead_correlation": .97}
                                  for i in range(4)]}
        reference = [member_qrs_status(member(20 + i, {"V5": (170, "usable"),
            "V1": (80, "usable"), "aVR": (78, "usable")})) for i in range(3)]
        self.assertEqual(resolve_bucket_origin(votes, similarity,
                                               fused_template=fused({"V5": (166, "usable"),
                                                   "V1": (70, "usable"), "aVR": (75, "usable")}),
                                               normal_reference_members=reference)["symbol"], "S")

    def test_missing_origin_evidence_does_not_default_to_s(self):
        vote = [member_qrs_status(member(1, {"V5": (60, "usable"),
            "V1": (62, "usable"), "aVR": (70, "usable")}))]
        self.assertEqual(resolve_bucket_origin(vote, None, fused_template=None)["symbol"], "U")

    def test_early_s_assignment_is_measured_but_not_overridden_at_commit(self):
        class Tools:
            buckets = {"early": LeafBucket("early", "early_timing_candidate", [1, 2])}
            calls: list[str] = []

            def handle(self, name, arguments):
                self.calls.append(name)
                return {"ok": True, "origin_resolution_if_early": {
                    "symbol": "V", "reason": "usable wide QRS and different from N"}}

        tools = Tools()
        trace = []
        result = audit_early_origin(tools,
            [{"bucket_id": "early", "symbol": "S", "reason": "Agent proposal"}],
            trace, "classification")
        self.assertEqual(result[0]["symbol"], "S")
        self.assertEqual(tools.calls, ["get_bucket_featuredb"])
        self.assertEqual(trace[0]["agent_symbol"], "S")
        self.assertEqual(trace[0]["rule_symbol"], "V")
        self.assertEqual(result[0]["reason"], "Agent proposal")

    def test_large_early_u_remains_the_agent_choice_without_program_review(self):
        class Tools:
            buckets = {"early": LeafBucket("early", "early_timing_candidate", list(range(100)))}

            def handle(self, name, arguments):
                return {"ok": True, "origin_resolution_if_early": {
                    "symbol": "S", "reason": "wide template contradicted by members",
                    "wide_template_contradicted": True}}

        result = audit_early_origin(Tools(),
            [{"bucket_id": "early", "symbol": "U", "reason": "Agent uncertainty"}],
            [], "classification")
        self.assertEqual(result[0]["symbol"], "U")

    def test_large_early_u_does_not_become_v_solely_from_template_width(self):
        class Tools:
            buckets = {"early": LeafBucket("early", "early_timing_candidate", list(range(100)))}

            def handle(self, name, arguments):
                return {"ok": True, "origin_resolution_if_early": {
                    "symbol": "V", "reason": "wide template",
                    "wide_template_contradicted": False}}

        result = audit_early_origin(Tools(),
            [{"bucket_id": "early", "symbol": "U", "reason": "Agent uncertainty"}],
            [], "classification")
        self.assertEqual(result[0]["symbol"], "U")


if __name__ == "__main__":
    unittest.main()
