"""Small, local recording and bilingual display regressions. No model calls."""
from datetime import date, datetime, time
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import wfdb
from matplotlib.figure import Figure

import run_holter_reader
from holter_reader.exploration import cli as run_ate
from holter_reader.preprocessing import cli as preprocess_cli
from holter_reader.reporting import pipeline as run_report
from holter_reader.exploration.plots import plot_het_rr_trend
from holter_reader.leaf_resolution.beat_tools import LeafTools, MORPH_VECTOR_SAMPLES
from holter_reader.leaf_resolution.origin_rules import member_qrs_status, resolve_bucket_origin
from holter_reader.leaf_resolution.resolver import MAX_SESSION_PROMPT_TOKENS
from holter_reader.preprocessing.beat_stats import (
    read_edf_duration_seconds, read_edf_ecg_channel_count, read_edf_start_time,
)
from holter_reader.preprocessing.constants import DEFAULT_LEAD_MAP
from holter_reader.preprocessing.edf_reader import EdfReader
from holter_reader.preprocessing.processing import run_preprocess
from holter_reader.preprocessing.recording_reader import WfdbReader, infer_lead_map, open_recording
from holter_reader.reporting import report_export
from holter_reader.reporting.finalize import read_edf_header, read_edf_window
from holter_reader.reporting.report_language import clinical_text_en
from holter_reader.tools.feature_extractor import extract_bucket_template
from holter_reader.tools.template_qrs import extract_aligned_lead_strips
from holter_reader.workspace import DataRepository
from holter_reader.workspace.data import load_beats_csv


def signal(fs, count):
    x = np.arange(16 * fs) / fs
    peak = np.exp(-((x % 1 - .5) / .018) ** 2)
    peak += .12 * np.exp(-((x % 1 - .32) / .03) ** 2)
    peak += .24 * np.exp(-((x % 1 - .76) / .06) ** 2)
    return np.column_stack([(1 + i / 2) * peak for i in range(count)])


def wfdb_file(folder, fs, names):
    # wrsamp enforces unique names. Restore the duplicate LTAFDB labels on disk.
    labels = [f"temp{i}" for i in range(len(names))]
    wfdb.wrsamp("test", fs, ["mV"] * len(names), labels, p_signal=signal(fs, len(names)),
                fmt=["16"] * len(names), write_dir=str(folder),
                **({"base_date": date(2024, 3, 4), "base_time": time(5, 6, 7)} if fs == 128 else {}))
    path = folder / "test.hea"
    text = path.read_text()
    for label, name in zip(labels, names):
        text = text.replace(label, name)
    path.write_text(text)
    return path


def edf_file(folder, names):
    count = len(names)
    path = folder / "test.edf"
    header = (f"{'0':8}{'':160}01.01.2500.00.00{256 * (1 + count):<8}{'':44}{16:<8}{1:<8}{count:<4}")
    header += "".join(f"{label:16}" for label in names)
    for width, value in [(80, ""), (8, "uV"), (8, -32768), (8, 32767), (8, -32768),
                         (8, 32767), (80, ""), (8, 200), (32, "")]:
        header += f"{value:<{width}}" * count
    values = (signal(200, count) * 900).astype("<i2").reshape(16, 200, count)
    path.write_bytes(header.encode() + values.transpose(0, 2, 1).tobytes())
    return path


@pytest.mark.parametrize("fs,names,labels", [
    (250, ["ecg"], ["ecg"]), (128, ["ECG", "ECG"], ["ECG_1", "ECG_2"]),
    (200, ["I", "II", "III"], ["I", "II", "III"]),
])
def test_wfdb_header_and_window(tmp_path, fs, names, labels):
    path = wfdb_file(tmp_path, fs, names)
    reader = open_recording(path.with_suffix(""))
    assert isinstance(reader, WfdbReader) and reader.header.path == path
    assert [s.label for s in reader.header.signals] == labels
    assert reader.header.signal(labels[0]).samples_per_record == fs
    assert reader.header.duration_per_record_s == 1.0
    assert read_edf_duration_seconds(path) == 16
    assert read_edf_start_time(path) == (datetime(2024, 3, 4, 5, 6, 7) if fs == 128 else datetime(2025, 1, 1))
    assert read_edf_ecg_channel_count(path) == len(names)
    assert list(infer_lead_map(path, primary_lead=labels[-1]))[0] == labels[-1]
    windows = reader.read_window(-200, 1000, labels=labels[::-1])
    assert [w.label for w in windows] == labels[::-1]
    for i, window in enumerate(windows):
        assert (window.start_ms, window.end_ms, window.fs_hz) == (0, 1000, fs)
        np.testing.assert_allclose(window.values, signal(fs, len(names))[:fs, -1 - i], atol=.0001)
    assert len(reader.read_window(15000, 17000)[0].values) == fs
    assert not reader.read_window(18000, 19000)[0].values.size
    assert not reader.read_window(501, 501)[0].values.size
    header = read_edf_header(path)
    strip = read_edf_window(header, header.start_time, header.start_time + pd.Timedelta(seconds=2))
    assert list(strip["signals"]) == labels
    assert strip["signals"][labels[0]].max() == pytest.approx(1000, abs=.1)


@pytest.mark.parametrize("fmt,fs,names", [
    ("wfdb", 250, ["ecg"]), ("wfdb", 128, ["ECG", "ECG"]), ("wfdb", 200, ["I", "II", "III"]),
    ("edf", 200, ["I"]), ("edf", 200, ["I", "II"]),
    ("edf", 200, ["ECG_CH1", "ECG_CH2", "ECG_CH3"]),
])
def test_preprocess_and_morphology(tmp_path, fmt, fs, names):
    path = wfdb_file(tmp_path, fs, names) if fmt == "wfdb" else edf_file(tmp_path, names)
    mapping = infer_lead_map(path)
    if fmt == "edf":
        reader = open_recording(path)
        assert isinstance(reader, EdfReader)
        assert reader.read_window(0, 1000)[0].values.max() == pytest.approx(900)
    if len(names) == 3 and fmt == "edf":
        assert list(mapping.items()) == list(DEFAULT_LEAD_MAP.items())
    result = run_preprocess(path, out_dir=str(tmp_path / "out"))
    summary = json.loads(result.summary_json.read_text())
    assert summary["channel_count"] == len(names)
    assert summary["lead_map"] == summary["input"]["lead_map"] == mapping
    assert summary["parameters"]["min_valid_leads_per_beat"] == min(2, len(names))
    assert list(summary["rpeak_counts"]) == list(mapping)
    assert result.valid_beat_count >= 14
    frame = load_beats_csv(result.beats_csv)
    assert frame.valid.all() and frame.rr_prev_ms.iloc[1:].median() == pytest.approx(1000, abs=10)
    assert {"beat_order", "r_peak_ms", "r_timestamp", "rr_prev_ms", "rr_next_ms",
            "valid", "note", "primary_center_ms"}.issubset(frame.columns)
    if mapping == DEFAULT_LEAD_MAP:
        assert {"v1_center_ms", "avr_center_ms", "v1_center_sample", "avr_center_sample"} <= set(frame)
    node = SimpleNamespace(node_id="root", start_time=frame.r_timestamp.min(), end_time=frame.r_timestamp.max())
    tools = LeafTools(frame, DataRepository(tmp_path / "store", result.beats_csv), node, edf_path=path)
    vectors = tools._extract_morphology_vectors([3, 4])
    assert tools.lead_map == mapping and vectors[3].size == MORPH_VECTOR_SAMPLES * len(names)
    template, strips = extract_aligned_lead_strips(path, frame, channel=next(iter(mapping.values())))
    assert template.shape == (600,) and len(strips) > 10
    if fmt == "wfdb":
        # Use interior beats with the full 400 ms pre-R and 800 ms post-R window.
        features = extract_bucket_template(path, frame.iloc[1:-1], max_template_beats=4, max_member_checks=0)
        assert features["channel"] == next(iter(mapping.values()))
        assert features["aligned_beat_count"] == 4


def test_wfdb_missing_samples_and_label_collisions(tmp_path):
    path = wfdb_file(tmp_path, 250, ["ECG", "ECG", "ECG_1"])
    # WFDB stores a missing format-16 sample as the smallest signed value.
    with path.with_suffix(".dat").open("r+b") as data:
        data.write(np.array([-32768], dtype="<i2").tobytes())
    reader = open_recording(path)
    assert [s.label for s in reader.header.signals] == ["ECG_2", "ECG_3", "ECG_1"]
    assert reader.read_window(0, 8)[0].values[0] == 0.0


def test_primary_overrides_and_limit(tmp_path):
    path = wfdb_file(tmp_path, 250, ["I", "II", "III", "V4"])
    assert list(infer_lead_map(path)) == ["I", "II", "III"]
    assert list(infer_lead_map(path, primary_lead="V4")) == ["V4", "I", "II"]
    assert infer_lead_map(path, primary_lead="II", v1_lead="III", avr_lead="I") == {
        "V5": "II", "V1": "III", "aVR": "I"}
    with pytest.raises(ValueError, match="Unknown primary"):
        infer_lead_map(path, primary_lead="missing")


@pytest.mark.parametrize("flag", ["--recording", "--edf"])
def test_recording_cli_and_language_options(tmp_path, flag):
    path = wfdb_file(tmp_path, 250, ["ecg"])
    source = [flag, str(path.with_suffix(""))]
    common = [*source, "--out", str(tmp_path)]
    assert preprocess_cli.parse_args(source).edf == str(path.with_suffix(""))
    ate = run_ate.build_parser().parse_args([*common, "--beats-csv", "beats.csv"])
    report = run_report.build_parser().parse_args([*common, "--leaf-beats", "leaves.csv"])
    assert ate.edf == report.edf == path
    assert ate.plot_language == report.report_language == "en"
    options = run_holter_reader.build_parser().parse_args(
        [*common, "--plot-language", "zh", "--report-language", "zh"])
    assert options.edf == path and options.plot_language == options.report_language == "zh"


@pytest.mark.parametrize("count", [1, 2, 3])
def test_origin_minimum_leads(count):
    leads = {str(i): {"QRS": {"QRSDuration": 90}, "boundary_quality": {"status": "usable"}}
             for i in range(count)}
    status = member_qrs_status({"beat_order": 7, "leads": leads})
    assert status["status"] == "narrow"
    similar = {"status": "measured", "members": [{"beat_order": 7, "min_lead_correlation": .96}]}
    fused = {"leads": {key: {"status": "ok", "boundary_quality_status": "usable", "qrs_ms": 90,
                              "aligned_beat_count": 12, "eligible_beat_count": 12} for key in leads}}
    assert resolve_bucket_origin([status], similar, fused_template=fused)["symbol"] == "S"
    for key in list(leads)[1:]:
        fused["leads"][key]["boundary_quality_status"] = "suspect"
    if count > 1:
        assert resolve_bucket_origin([status], similar, fused_template=fused)["symbol"] == "U"
    fused["leads"]["0"]["qrs_ms"] = 145
    assert resolve_bucket_origin([status], None, fused_template=fused)["symbol"] == "V"
    result = resolve_bucket_origin([status], None, fused_template=fused,
        member_distribution={"leads": {"0": {"usable_count": 50, "median_qrs_ms": 98, "wide_fraction": .1}}},
        timing_context={"status": "measured", "reference_rr_median_ms": 900,
                        "rr_prev_median_ms": 580, "rr_next_median_ms": 890})
    assert result["symbol"] == ("S" if count == 1 else "U")
    assert resolve_bucket_origin([status], similar, fused_template=None)["symbol"] == "U"


@pytest.mark.parametrize("language", ["en", "zh"])
def test_het_language(tmp_path, language, monkeypatch):
    times = pd.date_range("2025-01-01", periods=121, freq="min")
    df = pd.DataFrame({"r_timestamp": times, "rr_prev_ms": 880})
    labels = ["窦性心律", "窦性心律主导候选，伴散在早搏样离群点", "频发早搏样表现", "房颤样 RR 绝对不齐表现"]
    nodes = [{"node_id": str(i), "start_time": times[i * 30], "end_time": times[(i + 1) * 30],
              "node_type": "leaf", "mode": "leaf_resolution",
              "memory": {"regional_summary": {"regional_rhythm_label": label}}}
             for i, label in enumerate(labels)]
    observed = []
    save = Figure.savefig

    def capture(fig, *args, **kwargs):
        observed.extend(t.get_text() for t in fig.axes[1].get_legend().get_texts())
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    path = plot_het_rr_trend(df, nodes, nodes, tmp_path / "het.png", language=language)
    assert path.stat().st_size > 1000
    assert observed == (["Stable sinus", "Sinus + ectopy", "Freq. ectopy", "AF/AFL-like"]
                        if language == "en" else ["窦性心律", "窦性主导+散在早搏样", "频发早搏样表现", "房颤样RR绝对不齐"])


def test_bilingual_report(tmp_path, monkeypatch):
    def write(name, payload):
        path = tmp_path / name
        path.write_text(json.dumps(payload))
        return path

    beats = tmp_path / "beats.csv"
    beats.write_text("timestamp,final_symbol,rr_prev_ms\n2025-01-01,N,800\n")
    patient = dict.fromkeys(report_export.PATIENT_REQUIRED_FIELDS, "未提供")
    patient.update(patient_id="A01", sex="女", age="55岁", analysis_channels="2导联")
    summary = {"recording": {"duration_hms": "00:30:00", "ecg_channel_count": 2, "total_beat_count": 1800},
               "heart_rate": {"global": {"slowest": {"hr_bpm": 52, "time": "2025-01-01T00:10:30"}}},
               "af_afl": {"event_count": 1, "total_duration_hms": "00:02:00"}}
    report = "1、窦性心律，平均心率72次/分。\n2、偶见房性早搏共12次，占总心搏的0.6%。"
    args = (write("final.json", {"report_text": report}), write("verified.json", {}),
            write("strips.json", {"strips": []}), write("summary.json", summary),
            beats, write("patient.json", patient), tmp_path / "out")
    pdf_available = find_spec("reportlab") or os.getenv("HOLTER_REPORT_PDF_PYTHON")
    if not pdf_available:
        # Exercise HTML even when this interpreter has no ReportLab installation.
        monkeypatch.setattr(report_export, "render_pdf", lambda *args: 2)
    for language, name in [("en", "report"), ("zh", "report_zh")]:
        manifest = report_export.export_report(*args, language=language)
        assert Path(manifest["html"]).name == name + ".html"
        assert manifest["page_count"] == 2
        if pdf_available:
            assert Path(manifest["pdf"]).read_bytes().startswith(b"%PDF")
    en = (args[-1] / "report.html").read_text()
    zh = (args[-1] / "report_zh.html").read_text()
    assert not re.search(r"[\u3400-\u9fff]", en)
    assert all(term in en for term in ("Patient ID", "Clinical Conclusions", "Hourly Statistics",
                                       "Sinus rhythm", "72 bpm", "PACs", "Female", "52 bpm"))
    assert report in zh and "病人信息" in zh and "小时统计" in zh
    assert clinical_text_en("The ST segment is unchanged.") == "The ST segment is unchanged."


def test_clinical_templates_preserve_numbers_and_unknown_qualifiers():
    source = ("1、窦性心律（全程心室率范围50-120次/分，平均75次/分），最长R-R间期未提供。"
              "2、按逐拍标签写心房颤动，共1阵，平均心室率82次/分，总持续时间03:45:58，节律负荷17.65%。"
              "3、频发单源性室性早搏共123次，占总心搏的1.2%。其中单发室早121次，呈二联律0阵。")
    result = clinical_text_en(source)
    assert not re.search(r"[\u3400-\u9fff]", result)
    assert "atrial fibrillation" in result and "unifocal PVCs" in result
    assert re.findall(r"\d+", source) == re.findall(r"\d+", result)
    assert "不能排除房颤" in clinical_text_en("不能排除房颤。")


def test_compaction_threshold():
    assert MAX_SESSION_PROMPT_TOKENS == 45_000
