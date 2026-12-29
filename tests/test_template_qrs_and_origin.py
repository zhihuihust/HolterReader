"""Synthetic checks for envelope recovery, reference selection and origin evidence."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from holter_reader.tools import template_qrs as qrs
from holter_reader.leaf_resolution import leaf_tools
from holter_reader.leaf_resolution.resolver import _assignment_error
from holter_reader.leaf_resolution.origin_rules import resolve_bucket_origin
from holter_reader.leaf_resolution.leaf_tools import TrendLeafTools
from holter_reader.leaf_resolution.leaf_models import LeafBucket


EDF = Path("synthetic.edf")
TIME = np.arange(-400, 800, 2)
SUSPECT = {
    "aligned_beat_count": 32, "template_morphology_correlation_median": 0.96,
    "boundary_quality_status": "suspect", "qrs_ms": 310.0,
}
NOTCHED = {**SUSPECT, "boundary_quality_status": "usable",
           "qrs_ms": 94.0, "onset_relative_r_ms": -28.0}


def waveform(kind):
    if kind == "narrow":
        return np.interp(TIME, [-42, -16, 0, 26, 46], [0, -0.2, 1, -0.3, 0])
    if kind == "notched":
        return np.interp(TIME, [-88, -60, -36, 0, 40, 76], [0, 0.35, 0.14, 1, -0.5, 0])
    wide = np.interp(TIME, [-80, -36, 0, 46, 82], [0, -0.35, 1, -0.4, 0])
    if kind == "preceding_t":
        wide += np.interp(TIME, [-356, -270, -180], [0, 1.2, 0])
    return wide


def test_envelope_width_and_local_baseline():
    narrow = qrs.measure_envelope_qrs(waveform("narrow"))
    assert 70 <= narrow["qrs_ms"] < 120
    wide = qrs.measure_envelope_qrs(waveform("wide"))
    assert 140 <= wide["qrs_ms"] <= 180
    assert qrs.measure_envelope_qrs(waveform("preceding_t")) == wide
    assert qrs.measure_envelope_qrs(3.0 - 2 * waveform("wide")) == wide
    assert qrs.measure_envelope_qrs(waveform("notched"))["onset_relative_r_ms"] <= -65
    for invalid in (np.zeros(600), np.full(600, np.nan), np.ones(280), np.ones((600, 1))):
        assert qrs.measure_envelope_qrs(invalid) is None
    assert qrs.measure_envelope_qrs(waveform("wide"), r_idx=79) is None


def test_edf_alignment_and_filtering(monkeypatch):
    # At 250 Hz a fractional R timestamp falls between source samples.
    reader = Mock()
    reader.header.duration_s = 12
    reader.header.duration_per_record_s = 1
    reader.header.signal.return_value.samples_per_record = 250
    starts = []

    def read(start, end, labels):
        assert labels == ["ECG"]
        starts.append(start)
        values = np.arange(start // 4, end // 4, dtype=float) * 4
        if 3000 < start < 4000:
            values[:] = np.nan
        if 5000 < start < 6000:
            values[:] = 1
        return [SimpleNamespace(values=values, fs_hz=250)]

    reader.read_window.side_effect = read
    monkeypatch.setattr(qrs, "EdfReader", lambda path: reader)
    rows = pd.DataFrame({"beat_order": list(reversed(range(10))),
                         "r_peak_ms": [11900, 8000, 6000, 4000, 2000.5, 100, 5000, 7000, np.nan, 9000],
                         "rr_prev_ms": [800] * 6 + [0, np.inf, 800, 800],
                         "valid": [True] * 9 + [False]})
    median, strips = qrs.extract_aligned_lead_strips(EDF, rows, channel="ECG")
    assert starts == [1594, 3594, 5594, 7594]
    assert len(strips) == 2
    np.testing.assert_allclose(median, TIME + 351)
    starts.clear()
    qrs.extract_aligned_lead_strips(EDF, rows, channel="ECG", max_beats=2)
    assert starts == []  # The two selected endpoints are recording edges.


@pytest.mark.parametrize("lead,kind,reason", [
    (SUSPECT, "preceding_t", "dwt_suspect_wide_recovery"),
    ({**SUSPECT, "qrs_ms": 175, "boundary_quality_flags": ["onset_far_before_supplied_r_peak"]},
     "wide", "dwt_suspect_wide_recovery"),
    (NOTCHED, "notched", "dwt_notched_upstroke_recovery"),
])
def test_recovery_triggers(monkeypatch, lead, kind, reason):
    strip = waveform(kind)
    extract = Mock(return_value=(strip, [strip] * 10))
    monkeypatch.setattr(qrs, "extract_aligned_lead_strips", extract)
    result = qrs.recover_lead_qrs_if_needed(EDF, pd.DataFrame(), channel="ECG", dwt_lead_info=lead)
    assert result["recovered"] and result["reason"] == reason
    assert result["single_beat_profile"] == {
        "checked_count": 10, "usable_count": 10, "wide_count": 10, "wide_fraction": 1.0,
        "median_qrs_ms": result["qrs_ms"], "method": "envelope_recovery",
    }


@pytest.mark.parametrize("lead", [
    {**SUSPECT, "aligned_beat_count": 9},
    {**SUSPECT, "template_morphology_correlation_median": 0.899},
    {**SUSPECT, "qrs_ms": 180},
    {**NOTCHED, "onset_relative_r_ms": -35},
    {**NOTCHED, "qrs_ms": 120},
    {**NOTCHED, "qrs_ms": 150},
])
def test_ineligible_lead_skips_edf(monkeypatch, lead):
    reader = Mock()
    monkeypatch.setattr(qrs, "EdfReader", reader)
    rows = pd.DataFrame({"beat_order": [1], "r_peak_ms": [2000], "rr_prev_ms": [800]})
    assert qrs.recover_lead_qrs_if_needed(
        EDF, rows, channel="ECG", dwt_lead_info=lead) == {"recovered": False}
    reader.assert_not_called()


@pytest.mark.parametrize("wide,narrow,flat,accepted", [
    (0, 10, 0, False), (5, 5, 0, False), (6, 4, 0, True),
    (7, 0, 3, False), (8, 0, 4, False), (9, 0, 0, False),
])
def test_wide_median_requires_single_beat_support(monkeypatch, wide, narrow, flat, accepted):
    strips = [waveform("wide")] * wide + [waveform("narrow")] * narrow + [np.zeros(600)] * flat
    monkeypatch.setattr(qrs, "extract_aligned_lead_strips", Mock(return_value=(waveform("wide"), strips)))
    result = qrs.recover_lead_qrs_if_needed(EDF, pd.DataFrame(), channel="ECG", dwt_lead_info=SUSPECT)
    assert result["recovered"] is accepted


def test_notched_trigger_requires_early_envelope_onset(monkeypatch):
    late = np.roll(waveform("wide"), 16)
    assert qrs.measure_envelope_qrs(late)["qrs_ms"] >= 120
    monkeypatch.setattr(qrs, "extract_aligned_lead_strips", Mock(return_value=(late, [late] * 12)))
    assert not qrs.recover_lead_qrs_if_needed(
        EDF, pd.DataFrame(), channel="ECG", dwt_lead_info=NOTCHED)["recovered"]


def test_recovered_lead_preserves_atrial_evidence_and_reuses_profile(monkeypatch):
    tools = TrendLeafTools.__new__(TrendLeafTools)
    tools.edf_path = EDF
    tools.lead_map = {"V5": "ECG"}
    tools._fused_template_by_bucket = {}
    tools._member_distribution_by_bucket = {}
    rows = pd.DataFrame({"beat_order": range(100)})
    template = {"QRS": {"QRSDuration": 310}, "P": {"exist": True, "duration": 180},
                "PR": {"computable": True, "interval": 320},
                "boundary_quality": {"status": "suspect", "flags": ["duration_outside_review_range"],
                                     "onset_relative_r_ms": -240}}
    extract = Mock(return_value={"status": "ok", "template_measurement": template,
                                 "aligned_beat_count": 100, "eligible_beat_count": 100,
                                 "template_morphology_correlation_median": 0.98})
    monkeypatch.setattr(leaf_tools, "extract_bucket_template", extract)
    strip = waveform("preceding_t")
    monkeypatch.setattr(qrs, "extract_aligned_lead_strips", Mock(return_value=(strip, [strip] * 32)))
    fused = tools._fused_bucket_featuredb("target", rows)
    lead = fused["leads"]["V5"]
    assert lead["dwt_qrs_ms"] == 310 and lead["dwt_boundary_quality_status"] == "suspect"
    assert lead["boundary_quality_status"] == "usable" and 120 <= lead["qrs_ms"] <= 220
    assert lead["p"] == template["P"] and lead["pr"] == template["PR"]
    distribution = tools._member_distribution_featuredb("target", rows)
    extract.assert_called_once()
    profile = distribution["leads"]["V5"]
    assert profile["method"] == "envelope_recovery" and profile["usable_count"] == 32
    rule = resolve_bucket_origin([], None, fused_template=fused, member_distribution=distribution)
    assert rule["symbol"] == "V" and rule["fused_template_atrial_leads"] == []


def test_normal_reference_before_and_after_assignment():
    tools = TrendLeafTools.__new__(TrendLeafTools)
    tools.edf_path = EDF
    tools.leaf = pd.DataFrame({"beat_order": range(300)})
    tools.buckets = {
        "target": LeafBucket("target", "timing_other", list(range(90))),
        "early": LeafBucket("early", "early_timing_candidate", list(range(90, 190))),
        "main": LeafBucket("main", "timing_other", list(range(190, 270))),
        "other": LeafBucket("other", "timing_other", list(range(270, 300))),
    }
    tools._origin_waveform = lambda order: {"V5": np.array([1.0, 0.0])}
    members = [{"beat_order": 88}]
    similarity = tools._normal_morphology_similarity(members, target_bucket_id="target")
    assert similarity["reference_source"] == "dominant_template_candidate"
    assert similarity["members"][0]["normal_beat_order"] == 190
    assert similarity["members"][0]["min_lead_correlation"] == 1
    fused = {"leads": {"V5": {"status": "ok", "boundary_quality_status": "usable",
                              "qrs_ms": 130, "aligned_beat_count": 90, "eligible_beat_count": 90}}}
    rule = resolve_bucket_origin([{"beat_order": 88, "status": "wide"}], similarity, fused_template=fused)
    assert rule["symbol"] == "U" and rule["n_like_count"] == 1
    tools.buckets["main"].symbol = "V"
    assert tools._normal_morphology_similarity(members, target_bucket_id="target")["status"] == "unavailable"
    tools.buckets["other"].symbol = "N"
    assigned = tools._normal_morphology_similarity(members, target_bucket_id="target")
    assert assigned["reference_source"] == "assigned_N"
    assert assigned["members"][0]["normal_beat_order"] == 270


@pytest.mark.parametrize("width", [120, 310])
def test_suspect_wide_guard_and_exceptions(width):
    rule = {"symbol": "U", "width_counts": {"narrow": 0, "uncertain": 4}, "n_like_count": 0,
            "fused_template_wide_leads": []}
    lead = {"qrs_ms": width, "boundary_quality_status": "suspect"}
    item = {"id": "early", "status": {"has_early_timing": True, "has_featuredb": True,
                                      "featuredb_origin": "U"},
            "featuredb": {"origin_resolution_if_early": rule, "fused_template": {"leads": {"V5": lead}}}}
    assert "whole-bucket S" in _assignment_error(item, "S")
    for evidence in ({"normal_reference_wide": True}, {"wide_template_contradicted": True},
                     {"n_like_count": 1}, {"width_counts": {"narrow": 1}}):
        item["featuredb"]["origin_resolution_if_early"] = {**rule, **evidence}
        assert _assignment_error(item, "S") is None
    item["featuredb"]["origin_resolution_if_early"] = rule
    lead["qrs_ms"] = 119
    assert _assignment_error(item, "S") is None
    lead["qrs_ms"] = width
    item["status"]["featuredb_origin"] = "S"
    assert _assignment_error(item, "S") is None
