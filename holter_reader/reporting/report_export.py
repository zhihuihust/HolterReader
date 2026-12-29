from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Template
from PIL import Image, ImageDraw, ImageFont

from .report_checks import verified_summary
from .report_language import (clinical_text_en, clinical_text_zh, patient_en, patient_zh,
                              report_labels, strip_title_en, strip_title_zh)


REPORT_EXPORT_SCHEMA_VERSION = "holter_reader_report_export_v1"
PATIENT_REQUIRED_FIELDS = ["name", "sex", "age", "patient_id", "bed_no", "analysis_channels", "import_time"]
PAGE_WIDTH = 1240
PAGE_HEIGHT = 1754
MARGIN = 58
PDF_SCALE = 2


def export_report(
    final_report_path: str | Path,
    verification_path: str | Path,
    strip_manifest_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    patient_info_path: str | Path,
    out_dir: str | Path,
    language: str = "en",
) -> dict[str, Any]:
    if language not in {"en", "zh"}:
        raise ValueError("language must be en or zh")
    suffix = "_zh" if language == "zh" else ""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets" / f"strips{suffix}"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for stale_png in assets_dir.glob("*.png"):
        stale_png.unlink()

    view_model = build_report_view_model(
        final_report_path,
        verification_path,
        strip_manifest_path,
        summary_path,
        final_beats_path,
        patient_info_path,
        assets_dir=assets_dir, language=language,
    )
    html_text = render_html(view_model)
    html_path = out_dir / f"report{suffix}.html"
    pdf_path = out_dir / f"report{suffix}.pdf"
    html_path.write_text(html_text, encoding="utf-8")
    pages = render_pdf(view_model, pdf_path)
    manifest = {
        "schema_version": REPORT_EXPORT_SCHEMA_VERSION,
        "language": language,
        "html": str(html_path),
        "pdf": str(pdf_path),
        "page_count": pages,
        "strip_count": len(view_model["strip_items"]),
    }
    (out_dir / f"export_manifest{suffix}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_report_view_model(
    final_report_path: str | Path,
    verification_path: str | Path,
    strip_manifest_path: str | Path,
    summary_path: str | Path,
    final_beats_path: str | Path,
    patient_info_path: str | Path,
    *,
    assets_dir: Path,
    language: str = "en",
) -> dict[str, Any]:
    labels = report_labels(language)
    final_report_path = Path(final_report_path)
    verification_path = Path(verification_path)
    strip_manifest_path = Path(strip_manifest_path)
    summary_path = Path(summary_path)
    final_beats_path = Path(final_beats_path)
    patient_info_path = Path(patient_info_path)
    for path in [final_report_path, verification_path, strip_manifest_path, summary_path, final_beats_path, patient_info_path]:
        if not path.exists():
            raise FileNotFoundError(f"required report export input does not exist: {path}")

    final_report = _read_json(final_report_path)
    verification = _read_json(verification_path)
    strip_manifest = _read_json(strip_manifest_path)
    summary = _read_json(summary_path)
    patient = _read_patient(patient_info_path)
    beats = _read_beats(final_beats_path)

    strip_items = _copy_display_strips(final_report, strip_manifest, strip_manifest_path.parent, assets_dir, language)
    diagnosis = str(final_report.get("report_text", ""))
    diagnosis = re.sub(r"(?<=\d{4}-\d{2}-\d{2})T(?=\d{2}:)", " ", diagnosis)
    if language == "en":
        patient = patient_en(patient)
        diagnosis = clinical_text_en(diagnosis)
    else:
        patient = patient_zh(patient)
        diagnosis = clinical_text_zh(diagnosis)
    return {
        "language": language, "labels": labels,
        "schema_version": REPORT_EXPORT_SCHEMA_VERSION,
        "patient": patient,
        "summary": _summary_cards(verified_summary(summary, verification), language),
        "diagnosis_text": diagnosis,
        "needs_human_review": bool(final_report.get("needs_human_review", False)),
        "verification": _verification_summary(verification, labels),
        "hourly_rows": _hourly_rows(beats),
        "strip_items": strip_items,
    }


def render_html(view_model: dict[str, Any]) -> str:
    template = Template(_HTML_TEMPLATE, autoescape=True)
    return template.render(**view_model, t=view_model["labels"].__getitem__)


def render_pdf(view_model: dict[str, Any], pdf_path: str | Path) -> int:
    """Render selectable vector text; ECG strips remain raster source images."""
    pdf_python = os.environ.get("HOLTER_REPORT_PDF_PYTHON")
    if pdf_python:
        with tempfile.TemporaryDirectory(prefix="holter_report_pdf_") as temp:
            payload = Path(temp) / "view_model.json"
            payload.write_text(json.dumps(view_model, ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [pdf_python, str(Path(__file__).with_name("vector_pdf.py")), str(payload), str(pdf_path)],
                check=True, stdout=subprocess.PIPE, text=True,
            )
            return int(result.stdout.strip())
    try:
        from .vector_pdf import render
    except ImportError as exc:
        raise RuntimeError(
            "Vector PDF export requires reportlab (`pip install reportlab`) "
            "or setting HOLTER_REPORT_PDF_PYTHON."
        ) from exc
    return render(view_model, Path(pdf_path), language=view_model["language"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export HolterReader final report to HTML and PDF.")
    parser.add_argument("--report-language", choices=("en", "zh"), default="en")
    parser.add_argument("--final-report", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--strip-manifest", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--final-beats", required=True)
    parser.add_argument("--patient-info", required=True)
    parser.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest = export_report(
        args.final_report,
        args.verification,
        args.strip_manifest,
        args.summary,
        args.final_beats,
        args.patient_info,
        args.out, language=args.report_language,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


def _read_patient(path: Path) -> dict[str, str]:
    payload = _read_json(path)
    missing = [field for field in PATIENT_REQUIRED_FIELDS if field not in payload]
    if missing:
        raise ValueError(f"patient_info is missing required fields: {missing}")
    return {field: str(payload.get(field, "")) for field in PATIENT_REQUIRED_FIELDS}


def _read_beats(path: Path) -> pd.DataFrame:
    beats = pd.read_csv(path)
    if "final_symbol" not in beats.columns:
        raise ValueError("final_beats.csv must contain final_symbol column.")
    if "timestamp" not in beats.columns and "r_timestamp" in beats.columns:
        beats["timestamp"] = beats["r_timestamp"]
    if "timestamp" not in beats.columns:
        raise ValueError("final_beats.csv must contain timestamp or r_timestamp column.")
    return beats


def _summary_cards(summary: dict[str, Any], language: str = "zh") -> dict[str, Any]:
    recording = summary.get("recording", {}) if isinstance(summary.get("recording"), dict) else {}
    heart_rate = summary.get("heart_rate", {}) if isinstance(summary.get("heart_rate"), dict) else {}
    global_hr = heart_rate.get("global", {}) if isinstance(heart_rate.get("global"), dict) else {}
    sinus_hr = heart_rate.get("sinus", {}) if isinstance(heart_rate.get("sinus"), dict) else {}
    hr_abn = summary.get("heart_rate_abnormality", {}) if isinstance(summary.get("heart_rate_abnormality"), dict) else {}
    af = summary.get("af_afl", {}) if isinstance(summary.get("af_afl"), dict) else {}
    atrial = summary.get("atrial", {}) if isinstance(summary.get("atrial"), dict) else {}
    ventricular = summary.get("ventricular", {}) if isinstance(summary.get("ventricular"), dict) else {}
    english = language == "en"
    duration = _duration_en if english else _format_hms
    short_duration = _duration_en if english else _format_duration_short
    heart_rate_event = _event_en if english else _hr_event
    event = _event_en if english else _event_summary
    return {
        "recording": {
            "start_time": _fmt_dt(recording.get("start_time")),
            "end_time": _fmt_dt(recording.get("end_time")),
            "start_time_short": _fmt_dt(recording.get("start_time"), short=True),
            "end_time_short": _fmt_dt(recording.get("end_time"), short=True),
            "duration": duration(recording.get("duration_hms")),
            "duration_short": short_duration(recording.get("duration_hms")),
            "total_beat_count": _fmt_int(recording.get("total_beat_count")),
            "channel_count": recording.get("ecg_channel_count", ""),
        },
        "heart_rate": {
            "slowest": heart_rate_event(global_hr.get("slowest")),
            "fastest": heart_rate_event(global_hr.get("fastest")),
            "average": _fmt_int(global_hr.get("average_hr_bpm")),
            "sinus_slowest": heart_rate_event(sinus_hr.get("slowest")),
            "sinus_fastest": heart_rate_event(sinus_hr.get("fastest")),
            "sinus_average": _fmt_int(sinus_hr.get("average_hr_bpm")),
        },
        "abnormality": {
            "brady_duration": duration(_nested(hr_abn, "bradycardia", "total_duration_hms")),
            "tachy_duration": duration(_nested(hr_abn, "tachycardia", "total_duration_hms")),
            "brady_longest": event(_nested(hr_abn, "bradycardia", "longest_event")),
            "tachy_longest": event(_nested(hr_abn, "tachycardia", "longest_event")),
        },
        "af": {
            "event_count": _fmt_int(af.get("event_count")),
            "total_beat_count": _fmt_int(af.get("total_beat_count")),
            "average_hr": _fmt_int(af.get("average_hr_bpm")),
            "duration": duration(af.get("total_duration_hms")),
            "burden": _fmt_percent(af.get("burden_percent")),
            "longest": event(af.get("longest_event")),
            "total_line": _af_total_line_en(af) if english else _af_total_line(af),
            "longest_line": event(af.get("longest_event")) if english else _af_longest_line(af.get("longest_event")),
        },
        "atrial": _ectopy_summary(atrial, english=english),
        "ventricular": _ectopy_summary(ventricular, english=english),
        "pause": {"total": _fmt_int(_nested(hr_abn, "pauses", "event_count"))},
    }


def _duration_en(value: Any) -> str:
    return str(value or "--")


def _af_total_line_en(af: dict[str, Any]) -> str:
    count = _fmt_int(af.get("event_count"))
    fields = []
    if count != "--":
        fields.append(f"{count} episode" + ("" if count == "1" else "s"))
    if af.get("total_beat_count") is not None:
        fields.append(f"{_fmt_int(af['total_beat_count'])} beats")
    if af.get("average_hr_bpm") is not None:
        fields.append(f"mean ventricular rate {_fmt_int(af['average_hr_bpm'])} bpm")
    if af.get("total_duration_hms"):
        fields.append(f"duration {af['total_duration_hms']}")
    return ", ".join(fields) or "--"


def _event_en(event: Any) -> str:
    if not isinstance(event, dict):
        return "--"
    fields = []
    if event.get("beat_count") is not None:
        fields.append(f"{_fmt_int(event['beat_count'])} beats")
    if event.get("hr_bpm") is not None:
        fields.append(f"{_fmt_int(event.get('hr_bpm'))} bpm")
    elif event.get("average_hr_bpm") is not None:
        fields.append(f"mean {_fmt_int(event['average_hr_bpm'])} bpm")
    if event.get("duration_hms"):
        fields.append(str(event["duration_hms"]))
    when = event.get("time") or event.get("start_time")
    description = ", ".join(fields)
    if when:
        description += " at " + _fmt_dt(when)
    return description.strip() or "--"


def _hourly_rows(beats: pd.DataFrame) -> list[dict[str, Any]]:
    frame = beats.copy()
    frame["_timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    frame = frame.dropna(subset=["_timestamp"])
    if frame.empty:
        return []
    rr = pd.to_numeric(frame.get("rr_prev_ms", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    frame["_hr"] = 60000.0 / rr.where(rr > 0)
    frame["_hour"] = frame["_timestamp"].dt.floor("h")
    rows = []
    for hour, group in frame.groupby("_hour", sort=True):
        symbols = group["final_symbol"].astype(str)
        hr = group["_hr"].dropna()
        rows.append(
            {
                "hour": pd.Timestamp(hour).strftime("%m-%d %H:00"),
                "total": int(len(group)),
                "min_hr": _round_or_blank(hr.min() if not hr.empty else None),
                "avg_hr": _round_or_blank(hr.mean() if not hr.empty else None),
                "max_hr": _round_or_blank(hr.max() if not hr.empty else None),
                "n": int(symbols.isin(["N"]).sum()),
                "af": int(symbols.isin(["Af", "AFL", "Afl"]).sum()),
                "s": int(symbols.isin(["S", "Se"]).sum()),
                "v": int(symbols.isin(["V", "Ve"]).sum()),
                "u": int(symbols.isin(["U"]).sum()),
            }
        )
    return rows


def _copy_display_strips(final_report: dict[str, Any], strip_manifest: dict[str, Any], manifest_dir: Path, assets_dir: Path, language: str) -> list[dict[str, Any]]:
    strips = strip_manifest.get("strips")
    if not isinstance(strips, list):
        raise ValueError("strip_manifest.json must contain list field: strips")
    by_id = {str(item.get("strip_id")): item for item in strips if isinstance(item, dict) and item.get("strip_id")}
    display = final_report.get("display_strips", {})
    if not isinstance(display, dict):
        raise ValueError("final_report.json must contain object field: display_strips")
    items = []
    for disease_id in final_report.get("included_sections", []):
        for strip_id in display.get(disease_id, []):
            if strip_id not in by_id:
                raise ValueError(f"display_strips references unknown strip_id: {strip_id}")
            manifest_item = by_id[strip_id]
            image = manifest_item.get("image_path_en") if language == "en" else None
            source = _resolve_path(image or manifest_item.get("image_path"), manifest_dir)
            if not source.exists():
                raise FileNotFoundError(f"display strip image does not exist: {source}")
            target = assets_dir / source.name
            shutil.copy2(source, target)
            items.append(
                {
                    "strip_id": strip_id,
                    "disease_id": disease_id,
                    "check_id": manifest_item.get("check_id", ""),
                    "reason": strip_title_en(manifest_item) if language == "en" else strip_title_zh(manifest_item),
                    "start_time": _fmt_dt(manifest_item.get("start_time")),
                    "end_time": _fmt_dt(manifest_item.get("end_time")),
                    "image_rel_path": f"assets/{assets_dir.name}/{target.name}",
                    "image_path": str(target),
                }
            )
    return items


def _resolve_path(value: Any, base_dir: Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return base_dir / path


def _verification_summary(verification: dict[str, Any], labels: dict[str, str]) -> list[dict[str, str]]:
    result = []
    for disease_id, item in (verification.get("verifications") or {}).items():
        if not isinstance(item, dict):
            continue
        result.append(
            {
                "disease_id": str(disease_id),
                "status": str(item.get("status", "")),
                "approved": labels["是" if item.get("approved_for_final_report") else "否"],
                "strip_count": str(len(item.get("display_strips") or [])),
            }
        )
    return result


def _render_summary_page(view_model: dict[str, Any]) -> Image.Image:
    page, draw = _new_page()
    fonts = _fonts()
    patient = view_model["patient"]
    summary = view_model["summary"]
    _draw_home_page(draw, fonts, patient, summary, view_model["diagnosis_text"])
    return page


def _render_hourly_page(view_model: dict[str, Any]) -> Image.Image:
    page, draw = _new_page()
    fonts = _fonts()
    patient = view_model["patient"]
    _draw_header(draw, fonts, patient, page_no=2)
    y = 150
    _draw_text(draw, (MARGIN, y), "小时统计", fonts["section"])
    y += 45
    columns = [("时间", 118), ("总心搏", 110), ("最慢", 82), ("平均", 82), ("最快", 82), ("N", 110), ("Af", 110), ("S", 110), ("V", 92), ("U", 80)]
    _draw_table(draw, fonts, MARGIN, y, columns, view_model["hourly_rows"], row_height=42, max_rows=31)
    _draw_footer(draw, fonts, patient, page_no=2)
    return page


def _render_strip_page(view_model: dict[str, Any], strips: list[dict[str, Any]], *, page_no: int) -> Image.Image:
    page, draw = _new_page()
    fonts = _fonts()
    patient = view_model["patient"]
    _draw_header(draw, fonts, patient, page_no=page_no)
    y = 145
    for item in strips:
        _draw_text(draw, (MARGIN, y), f"{item['reason']}  {item['start_time']}", fonts["body"])
        y += 26
        image = Image.open(item["image_path"]).convert("RGB")
        max_w = PAGE_WIDTH - MARGIN * 2
        max_h = 610
        image.thumbnail((max_w * PDF_SCALE, max_h * PDF_SCALE), Image.Resampling.LANCZOS)
        display_height = image.height / PDF_SCALE
        draw.rectangle([MARGIN, y, MARGIN + max_w, y + display_height + 8], outline="black", width=1)
        page.paste(image, (MARGIN * PDF_SCALE, round((y + 4) * PDF_SCALE)))
        y += display_height + 54
    _draw_footer(draw, fonts, patient, page_no=page_no)
    return page


class _ScaledDraw:
    """Keep layout coordinates stable while rendering PDF pages at 300 DPI."""

    def __init__(self, page: Image.Image) -> None:
        self.draw = ImageDraw.Draw(page)
        self.font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _font(self, font: ImageFont.FreeTypeFont) -> ImageFont.FreeTypeFont:
        key = (font.path, font.size)
        if key not in self.font_cache:
            self.font_cache[key] = ImageFont.truetype(font.path, font.size * PDF_SCALE)
        return self.font_cache[key]

    def textlength(self, text: str, *, font: ImageFont.FreeTypeFont) -> float:
        return self.draw.textlength(text, font=self._font(font)) / PDF_SCALE

    def text(self, xy: tuple[float, float], text: str, *, fill: str,
             font: ImageFont.FreeTypeFont) -> None:
        self.draw.text((xy[0] * PDF_SCALE, xy[1] * PDF_SCALE), text,
                       fill=fill, font=self._font(font))

    def rectangle(self, xy: list[float], *, outline: str, width: int) -> None:
        self.draw.rectangle([round(value * PDF_SCALE) for value in xy],
                            outline=outline, width=width * PDF_SCALE)

    def line(self, xy: list[float], *, fill: str, width: int) -> None:
        self.draw.line([round(value * PDF_SCALE) for value in xy],
                       fill=fill, width=width * PDF_SCALE)


def _new_page() -> tuple[Image.Image, _ScaledDraw]:
    page = Image.new("RGB", (PAGE_WIDTH * PDF_SCALE, PAGE_HEIGHT * PDF_SCALE), "white")
    return page, _ScaledDraw(page)


def _fonts() -> dict[str, ImageFont.FreeTypeFont]:
    font_path = _font_path()
    return {
        "title": ImageFont.truetype(font_path, 34),
        "section": ImageFont.truetype(font_path, 26),
        "body": ImageFont.truetype(font_path, 22),
        "small": ImageFont.truetype(font_path, 18),
        "tiny": ImageFont.truetype(font_path, 15),
    }


def _font_path() -> str:
    for path in ["/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"]:
        if Path(path).exists():
            return path
    return "/System/Library/Fonts/Supplemental/Arial.ttf"


def _draw_header(draw: ImageDraw.ImageDraw, fonts: dict[str, ImageFont.FreeTypeFont], patient: dict[str, str], *, page_no: int) -> None:
    _draw_text(draw, (MARGIN, 40), "动态心电图报告", fonts["title"])
    y = 92
    fields = [
        f"姓名: {patient['name']}",
        f"性别: {patient['sex']}",
        f"年龄: {patient['age']}",
        f"病人编号: {patient['patient_id']}",
        f"病床号: {patient['bed_no']}",
        f"分析通道: {patient['analysis_channels']}",
        f"导入时间: {patient['import_time']}",
    ]
    _draw_wrapped_text(draw, "    ".join(fields), MARGIN, y, PAGE_WIDTH - MARGIN * 2, fonts["small"], line_spacing=4)
    draw.line([MARGIN, 138, PAGE_WIDTH - MARGIN, 138], fill="black", width=1)


def _draw_footer(draw: ImageDraw.ImageDraw, fonts: dict[str, ImageFont.FreeTypeFont], patient: dict[str, str], *, page_no: int) -> None:
    draw.line([MARGIN, PAGE_HEIGHT - 70, PAGE_WIDTH - MARGIN, PAGE_HEIGHT - 70], fill="black", width=1)
    _draw_text(draw, (MARGIN, PAGE_HEIGHT - 48), f"姓名:{patient['name']}  病人编号:{patient['patient_id']}", fonts["small"])
    _draw_text(draw, (PAGE_WIDTH - MARGIN - 70, PAGE_HEIGHT - 48), f"第{page_no}页", fonts["small"])


def _draw_home_page(
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    patient: dict[str, str],
    summary: dict[str, Any],
    diagnosis_text: str,
) -> None:
    left = MARGIN
    right = PAGE_WIDTH - MARGIN
    width = right - left
    _draw_centered(draw, "病人信息", PAGE_WIDTH // 2, 34, fonts["section"])
    info_top = 58
    info_bottom = 192
    draw.rectangle([left, info_top, right, info_bottom], outline="black", width=2)
    x1 = left + 28
    x2 = left + width * 0.67
    y = info_top + 18
    line = 30
    for label, value in [("姓名", patient["name"]), ("性别", patient["sex"]), ("年龄", patient["age"]), ("病人编号", patient["patient_id"])]:
        _draw_text(draw, (x1, y), label, fonts["body"])
        _draw_text(draw, (x1 + 100, y), value, fonts["body"])
        y += line
    y = info_top + 18
    for label, value in [
        ("病床号", patient["bed_no"]),
        ("分析通道", patient["analysis_channels"]),
        ("记录时间", summary["recording"]["start_time"]),
        ("导入时间", patient["import_time"]),
    ]:
        _draw_text(draw, (x2, y), label, fonts["body"])
        _draw_text(draw, (x2 + 110, y), value, fonts["body"])
        y += line

    _draw_centered(draw, "统计报告", PAGE_WIDTH // 2, 210, fonts["section"])
    box_top = 238
    box_bottom = PAGE_HEIGHT - 96
    draw.rectangle([left, box_top, right, box_bottom], outline="black", width=2)
    y = box_top + 22
    _draw_text(draw, (left + 28, y), f"总心搏数： {summary['recording']['total_beat_count']}", fonts["body"])
    _draw_text(draw, (left + 500, y), f"记录时长： {summary['recording']['duration_short']}", fonts["body"])
    _draw_text(draw, (left + 930, y), f"通道数： {summary['recording']['channel_count']}", fonts["body"])
    y += 38
    _draw_text(draw, (left + 28, y), "心率", fonts["body"])
    _draw_text(draw, (left + 615, y), "心动过速 / 过缓事件", fonts["body"])
    y += 32
    for offset, (label, value) in enumerate([
        ("最慢", summary["heart_rate"]["slowest"]),
        ("最快", summary["heart_rate"]["fastest"]),
        ("平均", f"{summary['heart_rate']['average']}次/分"),
    ]):
        _draw_text(draw, (left + 28, y + offset * 31), f"{label}        {value}", fonts["body"])
    right_x = left + 615
    right_width = right - right_x - 24
    right_y = y
    for label, key in [
        ("心动过缓总持续时间", "brady_duration"),
        ("心动过速总持续时间", "tachy_duration"),
        ("最长心动过缓心搏数", "brady_longest"),
        ("最长心动过速心搏数", "tachy_longest"),
    ]:
        right_y = _draw_wrapped_text(
            draw, f"{label}： {summary['abnormality'][key]}", right_x, right_y,
            right_width, fonts["body"], line_spacing=3) + 5
    y = max(y + 3 * 31, right_y) + 18
    _draw_text(draw, (left + 28, y), "房颤/房扑事件", fonts["body"])
    y += 31
    y = _draw_wrapped_text(draw, f"总计  {summary['af']['total_line']}", left + 28,
                           y, width - 56, fonts["body"], line_spacing=4) + 12
    y = _draw_wrapped_text(draw, f"最长  {summary['af']['longest_line']}", left + 28,
                           y, width - 56, fonts["body"], line_spacing=4) + 18
    _draw_text(draw, (left + 28, y), "停搏（长RR间期）", fonts["body"])
    y += 30
    _draw_text(draw, (left + 28, y), f"总计        {summary['pause']['total']}次", fonts["body"])
    y += 40
    draw.line([left, y, right, y], fill="#777777", width=1)
    section_top = y
    y += 22
    mid = left + width // 2
    _draw_text(draw, (left + 28, y), "室性早搏", fonts["body"])
    _draw_text(draw, (mid + 28, y), "房性早搏", fonts["body"])
    y += 31
    for label, key in [("单发", "single"), ("成对", "pair"), ("室速", "run_count")]:
        _draw_text(draw, (left + 28, y), label, fonts["body"])
        _draw_text(draw, (left + 190, y), summary["ventricular"][key], fonts["body"])
        y += 31
    y += 8
    for label, key in [("二联律", "bigeminy"), ("三联律", "trigeminy"), ("总计", "total")]:
        _draw_text(draw, (left + 28, y), label, fonts["body"])
        value = summary["ventricular"][key]
        if key == "total":
            value = f"{value} ({summary['ventricular']['percentage']})"
        _draw_text(draw, (left + 190, y), value, fonts["body"])
        y += 31
    y2 = section_top + 53
    for label, key in [("单发", "single"), ("成对", "pair"), ("房速", "run_count"), ("最长", "longest_run"), ("最快", "fastest_run"), ("二联律", "bigeminy"), ("三联律", "trigeminy"), ("总计", "total")]:
        _draw_text(draw, (mid + 28, y2), label, fonts["body"])
        value = summary["atrial"].get(key, "--")
        if key == "total":
            value = f"{value} ({summary['atrial']['percentage']})"
        end_y = _draw_wrapped_text(draw, str(value), mid + 190, y2,
                                   right - (mid + 210), fonts["body"], line_spacing=2)
        y2 = max(y2 + 31, end_y + 3)
    y = max(y, y2) + 12
    draw.line([left, y, right, y], fill="#777777", width=1)
    y += 22
    _draw_text(draw, (left + 28, y), "结论", fonts["body"])
    y += 34
    diagnosis_end = _draw_wrapped_text(draw, diagnosis_text.replace("T", " "),
                                       left + 28, y, width - 56, fonts["small"], line_spacing=5)
    if diagnosis_end > PAGE_HEIGHT - 145:
        raise ValueError("Report conclusion exceeds the first page; shorten or paginate it")
    _draw_text(draw, (left + 500, PAGE_HEIGHT - 128), "签名", fonts["body"])
    draw.line([left + 565, PAGE_HEIGHT - 118, left + 760, PAGE_HEIGHT - 118], fill="black", width=1)
    _draw_text(draw, (left + 870, PAGE_HEIGHT - 128), "日期", fonts["body"])
    draw.line([left + 935, PAGE_HEIGHT - 118, left + 1110, PAGE_HEIGHT - 118], fill="black", width=1)
    _draw_centered(draw, "第1页", PAGE_WIDTH // 2, PAGE_HEIGHT - 52, fonts["small"])


def _draw_centered(draw: ImageDraw.ImageDraw, text: str, x: int, y: int, font: ImageFont.FreeTypeFont) -> None:
    width = draw.textlength(text, font=font)
    draw.text((x - width / 2, y), text, fill="black", font=font)


def _draw_metric_blocks(draw: ImageDraw.ImageDraw, fonts: dict[str, ImageFont.FreeTypeFont], summary: dict[str, Any], y: int) -> int:
    hr = summary["heart_rate"]
    abn = summary["abnormality"]
    af = summary["af"]
    atrial = summary["atrial"]
    ventricular = summary["ventricular"]
    rows = [
        ("最慢", hr["slowest"], "最快", hr["fastest"], "平均", f"{hr['average']}次/分"),
        ("心动过缓总持续时间", abn["brady_duration"], "心动过速总持续时间", abn["tachy_duration"], "最长心动过速", abn["tachy_longest"]),
        ("房颤/房扑", f"{af['event_count']}阵，{af['duration']}，负荷{af['burden']}", "最长房颤", af["longest"], "平均心室率", f"{af['average_hr']}次/分"),
        ("房性早搏", f"总计{atrial['total']}次，单发{atrial['single']}，成对{atrial['pair']}", "房速", f"{atrial['run_count']}阵", "二/三联律", f"{atrial['bigeminy']}/{atrial['trigeminy']}阵"),
        ("室性早搏", f"总计{ventricular['total']}次，单发{ventricular['single']}，成对{ventricular['pair']}", "室速", f"{ventricular['run_count']}阵", "二/三联律", f"{ventricular['bigeminy']}/{ventricular['trigeminy']}阵"),
    ]
    x = MARGIN
    col_w = (PAGE_WIDTH - MARGIN * 2) // 3
    row_h = 64
    for row in rows:
        for i in range(3):
            label = row[i * 2]
            value = row[i * 2 + 1]
            left = x + i * col_w
            draw.rectangle([left, y, left + col_w, y + row_h], outline="black", width=1)
            _draw_text(draw, (left + 8, y + 7), str(label), fonts["small"])
            _draw_wrapped_text(draw, str(value), left + 8, y + 30, col_w - 16, fonts["tiny"], line_spacing=2, max_lines=2)
        y += row_h
    return y


def _draw_table(
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    x: int,
    y: int,
    columns: list[tuple[str, int]],
    rows: list[dict[str, Any]],
    *,
    row_height: int,
    max_rows: int,
) -> None:
    keys = ["hour", "total", "min_hr", "avg_hr", "max_hr", "n", "af", "s", "v", "u"]
    cx = x
    for title, width in columns:
        draw.rectangle([cx, y, cx + width, y + row_height], outline="black", width=1)
        _draw_text(draw, (cx + 5, y + 9), title, fonts["small"])
        cx += width
    y += row_height
    for row in rows[:max_rows]:
        cx = x
        for key, (_, width) in zip(keys, columns):
            draw.rectangle([cx, y, cx + width, y + row_height], outline="black", width=1)
            _draw_text(draw, (cx + 5, y + 9), str(row.get(key, "")), fonts["tiny"])
            cx += width
        y += row_height


def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.FreeTypeFont) -> None:
    draw.text(xy, text, fill="black", font=font)


def _draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
    font: ImageFont.FreeTypeFont,
    *,
    line_spacing: int,
    max_lines: int | None = None,
) -> int:
    line_height = int(font.size * 1.35)
    lines = []
    for paragraph in str(text).splitlines() or [""]:
        current = ""
        for char in paragraph:
            trial = current + char
            if draw.textlength(trial, font=font) <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = char
        lines.append(current)
    if max_lines is not None:
        lines = lines[:max_lines]
    for line in lines:
        draw.text((x, y), line, fill="black", font=font)
        y += line_height + line_spacing
    return y


def _fmt_dt(value: Any, *, short: bool = False) -> str:
    if value in (None, ""):
        return ""
    try:
        fmt = "%m-%d %H:%M:%S" if short else "%Y-%m-%d %H:%M:%S"
        return pd.Timestamp(value).strftime(fmt)
    except Exception:
        return str(value).replace("T", " ")


def _format_hms(value: Any) -> str:
    if value in (None, ""):
        return "--"
    text = str(value)
    parts = text.split(":")
    if len(parts) == 3:
        return f"{int(float(parts[0])):02d}时{int(float(parts[1])):02d}分{int(float(parts[2])):02d}秒"
    return text


def _format_duration_short(value: Any) -> str:
    if value in (None, ""):
        return "--"
    parts = str(value).split(":")
    if len(parts) == 3:
        hours = int(float(parts[0]))
        minutes = int(float(parts[1]))
        return f"{hours}小时{minutes}分钟"
    return str(value)


def _fmt_int(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "--"
        return str(int(round(float(value))))
    except Exception:
        return "--"


def _fmt_percent(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "--"
        return f"{float(value):.2f}%"
    except Exception:
        return "--"


def _hr_event(value: Any) -> str:
    if not isinstance(value, dict):
        return "--"
    return f"{_fmt_int(value.get('hr_bpm'))}次/分 发生于{_fmt_dt(value.get('time'))}"


def _event_summary(value: Any) -> str:
    if not isinstance(value, dict):
        return "--"
    pieces = []
    if value.get("beat_count") is not None:
        pieces.append(f"{_fmt_int(value.get('beat_count'))}次心搏")
    if value.get("average_hr_bpm") is not None:
        pieces.append(f"平均{_fmt_int(value.get('average_hr_bpm'))}次/分")
    if value.get("duration_hms") is not None:
        pieces.append(f"持续{_format_hms(value.get('duration_hms'))}")
    if value.get("start_time") is not None:
        pieces.append(f"发生于{_fmt_dt(value.get('start_time'))}")
    return "，".join(pieces) or "--"


def _ectopy_summary(value: Any, *, english: bool = False) -> dict[str, str]:
    item = value if isinstance(value, dict) else {}
    return {
        "total": _fmt_int(item.get("total_beat_count")),
        "single": _fmt_int(item.get("single_count")),
        "pair": _fmt_int(item.get("pair_count")),
        "run_count": _fmt_int(item.get("run_count")),
        "longest_run": _event_en(item.get("longest_run")) if english else _run_line(item.get("longest_run")),
        "fastest_run": _event_en(item.get("fastest_run")) if english else _run_line(item.get("fastest_run"), fastest=True),
        "bigeminy": _fmt_int(item.get("bigeminy_event_count")),
        "trigeminy": _fmt_int(item.get("trigeminy_event_count")),
        "percentage": _fmt_percent(item.get("beat_percentage")),
    }


def _af_total_line(af: dict[str, Any]) -> str:
    return (
        f"{_fmt_int(af.get('event_count'))}阵事件，共{_fmt_int(af.get('total_beat_count'))}次心搏，"
        f"平均心室率{_fmt_int(af.get('average_hr_bpm'))}次/分，总持续时间{_format_hms(af.get('total_duration_hms'))}"
    )


def _af_longest_line(value: Any) -> str:
    if not isinstance(value, dict):
        return "--"
    return (
        f"{_fmt_int(value.get('beat_count'))}次心搏，平均心室率{_fmt_int(value.get('average_hr_bpm'))}次/分，"
        f"持续时间{_format_hms(value.get('duration_hms'))}，发生于{_fmt_dt(value.get('start_time'), short=True)}"
    )


def _run_line(value: Any, *, fastest: bool = False) -> str:
    if not isinstance(value, dict):
        return "--"
    if fastest:
        return f"{_fmt_int(value.get('average_hr_bpm'))}次/分，发生于{_fmt_dt(value.get('start_time'), short=True)}"
    return f"{_fmt_int(value.get('beat_count'))}次心搏，发生于{_fmt_dt(value.get('start_time'), short=True)}"


def _nested(mapping: dict[str, Any], *keys: str) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _round_or_blank(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return ""
        return str(int(round(float(value))))
    except Exception:
        return ""


_HTML_TEMPLATE = r"""
<!doctype html>
<html lang="{{ 'en' if language == 'en' else 'zh-CN' }}">
<head>
<meta charset="utf-8">
<title>{{ t("动态心电图报告") }}</title>
<style>
body { margin: 0; background: #eee; font-family: "Arial Unicode MS", "PingFang SC", sans-serif; color: #111; }
.page { width: 210mm; min-height: 297mm; margin: 12px auto; background: white; padding: 14mm; box-sizing: border-box; page-break-after: always; }
.title { font-size: 26px; font-weight: 700; margin-bottom: 10px; }
.center-title { text-align: center; font-size: 18px; font-weight: 700; margin: 0 0 4px; }
.box { border: 2px solid #777; padding: 8px 14px; margin-bottom: 8px; }
.label { margin-right: 0.7em; }
.patient-grid .label { display: inline-block; min-width: 9em; }
.patient-grid { display: grid; grid-template-columns: 1fr 1fr; font-size: 13px; line-height: 1.65; }
.stat-title { text-align: center; font-size: 18px; font-weight: 700; margin: 8px 0 4px; }
.stat-box { border: 2px solid #777; font-size: 13px; line-height: 1.65; }
.stat-row { display: grid; grid-template-columns: 1fr 1fr 1fr; padding: 8px 14px; }
.stat-two { display: grid; grid-template-columns: 1fr 1fr; border-top: 1px solid #999; padding: 8px 14px; gap: 28px; }
.stat-one { border-top: 1px solid #999; padding: 8px 14px; }
.conclusion-box { min-height: 76mm; }
.sign-row { display: flex; justify-content: center; gap: 70px; margin-top: 20mm; }
.line { display: inline-block; border-bottom: 1px solid #111; width: 160px; }
.meta { font-size: 13px; line-height: 1.7; border-bottom: 1px solid #111; padding-bottom: 8px; }
.summary-line { margin: 14px 0; font-size: 14px; }
.grid { display: grid; grid-template-columns: repeat(3, 1fr); border: 1px solid #111; border-right: 0; border-bottom: 0; margin: 10px 0 18px; }
.cell { min-height: 44px; border-right: 1px solid #111; border-bottom: 1px solid #111; padding: 6px; font-size: 12px; }
.cell b { display: block; font-size: 12px; }
.section { font-weight: 700; font-size: 18px; margin: 16px 0 8px; }
.diagnosis { white-space: pre-wrap; font-size: 14px; line-height: 1.75; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { border: 1px solid #111; padding: 5px 6px; text-align: left; }
.strip { margin: 12px 0 24px; }
.strip img { width: 100%; border: 1px solid #111; display: block; }
.strip-title { font-size: 13px; margin-bottom: 6px; }
.footer { margin-top: 14px; padding-top: 8px; border-top: 1px solid #111; display: flex; justify-content: space-between; font-size: 12px; }
@media print { body { background: white; } .page { margin: 0; } }
</style>
</head>
<body>
<section class="page">
  {% if language == 'en' %}<div class="title">{{ t("动态心电图报告") }}</div>{% endif %}
  <div class="center-title">{{ t("病人信息") }}</div>
  <div class="box patient-grid">
    <div>
      <span class="label">{{ t("姓名") }}</span>{{ patient.name }}<br>
      <span class="label">{{ t("性别") }}</span>{{ patient.sex }}<br>
      <span class="label">{{ t("年龄") }}</span>{{ patient.age }}<br>
      <span class="label">{{ t("病人编号") }}</span>{{ patient.patient_id }}
    </div>
    <div>
      <span class="label">{{ t("病床号") }}</span>{{ patient.bed_no }}<br>
      <span class="label">{{ t("分析通道") }}</span>{{ patient.analysis_channels }}<br>
      <span class="label">{{ t("记录时间") }}</span>{{ summary.recording.start_time }}<br>
      <span class="label">{{ t("导入时间") }}</span>{{ patient.import_time }}
    </div>
  </div>
  <div class="stat-title">{{ t("统计报告") }}</div>
  <div class="stat-box">
    <div class="stat-row"><div>{{ t("总心搏数") }}{{ t("：") }}{{ summary.recording.total_beat_count }}</div><div>{{ t("记录时长") }}{{ t("：") }}{{ summary.recording.duration_short }}</div><div>{{ t("通道数") }}{{ t("：") }}{{ summary.recording.channel_count }}</div></div>
    <div class="stat-two">
      <div>
        <b>{{ t("心率") }}</b><br>
        <span class="label">{{ t("最慢") }}</span>{{ summary.heart_rate.slowest }}<br>
        <span class="label">{{ t("最快") }}</span>{{ summary.heart_rate.fastest }}<br>
        <span class="label">{{ t("平均") }}</span>{{ summary.heart_rate.average }}{{ t("次/分") }}
      </div>
      <div>
        <b>{{ t("心动过速 / 过缓事件") }}</b><br>
        {{ t("心动过缓总持续时间") }}{{ t("：") }}{{ summary.abnormality.brady_duration }}<br>
        {{ t("心动过速总持续时间") }}{{ t("：") }}{{ summary.abnormality.tachy_duration }}<br>
        {{ t("最长心动过缓心搏数") }}{{ t("：") }}{{ summary.abnormality.brady_longest }}<br>
        {{ t("最长心动过速心搏数") }}{{ t("：") }}{{ summary.abnormality.tachy_longest }}
      </div>
    </div>
    <div class="stat-one">
      <b>{{ t("房颤/房扑事件") }}</b><br>
      <span class="label">{{ t("总计") }}</span>{{ summary.af.total_line }}<br>
      <span class="label">{{ t("最长") }}</span>{{ summary.af.longest_line }}<br>
      <b>{{ t("停搏（长RR间期）") }}</b><br>
      <span class="label">{{ t("总计") }}</span>{{ summary.pause.total }}{{ t("次") }}
    </div>
    <div class="stat-two">
      <div>
        <b>{{ t("室性早搏") }}</b><br>
        <span class="label">{{ t("单发") }}</span>{{ summary.ventricular.single }}<br>
        <span class="label">{{ t("成对") }}</span>{{ summary.ventricular.pair }}<br>
        <span class="label">{{ t("室速") }}</span>{{ summary.ventricular.run_count }}<br><br>
        <span class="label">{{ t("二联律") }}</span>{{ summary.ventricular.bigeminy }}<br>
        <span class="label">{{ t("三联律") }}</span>{{ summary.ventricular.trigeminy }}<br>
        <span class="label">{{ t("总计") }}</span>{{ summary.ventricular.total }}{{ t("（") }}{{ summary.ventricular.percentage }}{{ t("）") }}
      </div>
      <div>
        <b>{{ t("房性早搏") }}</b><br>
        <span class="label">{{ t("单发") }}</span>{{ summary.atrial.single }}<br>
        <span class="label">{{ t("成对") }}</span>{{ summary.atrial.pair }}<br>
        <span class="label">{{ t("房速") }}</span>{{ summary.atrial.run_count }}<br>
        <span class="label">{{ t("最长") }}</span>{{ summary.atrial.longest_run }}<br>
        <span class="label">{{ t("最快") }}</span>{{ summary.atrial.fastest_run }}<br>
        <span class="label">{{ t("二联律") }}</span>{{ summary.atrial.bigeminy }}<br>
        <span class="label">{{ t("三联律") }}</span>{{ summary.atrial.trigeminy }}<br>
        <span class="label">{{ t("总计") }}</span>{{ summary.atrial.total }}{{ t("（") }}{{ summary.atrial.percentage }}{{ t("）") }}
      </div>
    </div>
    <div class="stat-one conclusion-box">
      <b>{{ t("结论") }}</b><br>
      <div class="diagnosis">{{ diagnosis_text }}</div>
      <div class="sign-row"><span>{{ t("签名") }} <span class="line"></span></span><span>{{ t("日期") }} <span class="line"></span></span></div>
    </div>
  </div>
  <div style="text-align:center;font-size:12px;margin-top:8px;">{{ t("第") }}1{{ t("页") }}</div>
</section>

<section class="page">
  <div class="title">{{ t("小时统计") }}</div>
  <table>
    <thead><tr><th>{{ t("时间") }}</th><th>{{ t("总心搏") }}</th><th>{{ t("最慢") }}</th><th>{{ t("平均") }}</th><th>{{ t("最快") }}</th><th>N</th><th>Af</th><th>S</th><th>V</th><th>U</th></tr></thead>
    <tbody>
    {% for row in hourly_rows %}
      <tr><td>{{ row.hour }}</td><td>{{ row.total }}</td><td>{{ row.min_hr }}</td><td>{{ row.avg_hr }}</td><td>{{ row.max_hr }}</td><td>{{ row.n }}</td><td>{{ row.af }}</td><td>{{ row.s }}</td><td>{{ row.v }}</td><td>{{ row.u }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  <div class="footer"><span>{{ t("姓名") }}:{{ patient.name }} {{ t("病人编号") }}:{{ patient.patient_id }}</span><span>{{ t("第") }}2{{ t("页") }}</span></div>
</section>

{% for chunk in strip_items|batch(2, fill_with=None) %}
<section class="page">
  <div class="title">ECG Strip</div>
  {% for strip in chunk if strip %}
  <div class="strip">
    <div class="strip-title">{{ strip.reason }}　{{ strip.start_time }}</div>
    <img src="{{ strip.image_rel_path }}" alt="{{ strip.strip_id }}">
  </div>
  {% endfor %}
  <div class="footer"><span>{{ t("姓名") }}:{{ patient.name }} {{ t("病人编号") }}:{{ patient.patient_id }}</span><span>strip</span></div>
</section>
{% endfor %}
</body>
</html>
"""


if __name__ == "__main__":
    main()
