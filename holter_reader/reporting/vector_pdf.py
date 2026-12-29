"""Vector A4 report, styled after the supplied Holter PDF."""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


W, H = 595.32, 841.92
LEFT, RIGHT = 24, 571
FONT = "HolterChinese"


@lru_cache(maxsize=1)
def _register_font() -> str:
    songti = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
    if songti.is_file():
        pdfmetrics.registerFont(TTFont(FONT, str(songti), subfontIndex=6))
        return FONT
    for path in ("/Library/Fonts/Arial Unicode.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"):
        if Path(path).is_file():
            pdfmetrics.registerFont(TTFont(FONT, path))
            return FONT
    # Standard CID font for hosts without a local CJK TrueType installation.
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    pdfmetrics.registerFontFamily("HolterChinese", normal="STSong-Light")
    return "STSong-Light"


def _font(value: object) -> str:
    if str(value).isascii():
        return "Helvetica"
    return _register_font()


def _text(c: canvas.Canvas, x: float, y: float, value: object, size: float = 9.2) -> None:
    c.setFont(_font(value), size)
    c.drawString(x, y, str(value))


def _center(c: canvas.Canvas, y: float, value: str, size: float = 12) -> None:
    c.setFont(_font(value), size)
    c.drawCentredString(W / 2, y, value)


def _wrap(value: object, max_width: float, size: float) -> list[str]:
    lines: list[str] = []
    for paragraph in str(value).splitlines() or [""]:
        line = ""
        font = _font(paragraph)
        for word in re.findall(r"[!-~]+|.", paragraph):
            if line and pdfmetrics.stringWidth(line + word, font, size) > max_width:
                lines.append(line.rstrip())
                line = ""
            if not line and word.isspace():
                continue
            for char in word:
                if line and pdfmetrics.stringWidth(line + char, font, size) > max_width:
                    lines.append(line)
                    line = ""
                line += char
        lines.append(line.rstrip())
    return lines


def _wrapped(c: canvas.Canvas, x: float, y: float, value: object,
             max_width: float, size: float = 9.2, leading: float = 13) -> float:
    for line in _wrap(value, max_width, size):
        _text(c, x, y, line, size)
        y -= leading
    return y


def _rule(c: canvas.Canvas, y: float) -> None:
    c.setLineWidth(0.55)
    c.setStrokeColorRGB(0.48, 0.48, 0.48)
    c.line(LEFT, y, RIGHT, y)
    c.setStrokeColorRGB(0, 0, 0)


def _footer(c: canvas.Canvas, vm: dict, page_no: int) -> None:
    t = vm["labels"]
    _center(c, 17, f"{t['第']}{page_no}{t['页']}", 8.7)


def _summary(c: canvas.Canvas, vm: dict) -> None:
    p, s, t = vm["patient"], vm["summary"], vm["labels"]
    if vm.get("language") == "en":
        _center(c, 802, t["动态心电图报告"], 16)
    _center(c, 774, t["病人信息"], 12)
    c.setLineWidth(0.85)
    c.setStrokeColorRGB(0.48, 0.48, 0.48)
    c.rect(LEFT, 696, RIGHT - LEFT, 71)
    c.setStrokeColorRGB(0, 0, 0)
    for i, (label, key) in enumerate(((t["姓名"], "name"), (t["性别"], "sex"),
                                      (t["年龄"], "age"), (t["病人编号"], "patient_id"))):
        y = 750 - i * 16
        _text(c, 38, y, label)
        _text(c, 105, y, p.get(key, ""))
    for i, (label, value) in enumerate((
        (t["病床号"], p.get("bed_no", "")),
        (t["分析通道"], p.get("analysis_channels", "")),
        (t["记录时间"], s["recording"]["start_time"]),
        (t["导入时间"], p.get("import_time", "")),
    )):
        y = 750 - i * 16
        _text(c, 310, y, label)
        _text(c, 410, y, value, 8.5)
    _center(c, 682, t["统计报告"], 12)
    box_top = 672
    y = 655
    _text(c, 38, y, f"{t['总心搏数']}{t['：']}{s['recording']['total_beat_count']}")
    _text(c, 250, y, f"{t['记录时长']}{t['：']}{s['recording']['duration_short']}")
    _text(c, 465, y, f"{t['通道数']}{t['：']}{s['recording']['channel_count']}")
    y -= 19
    _text(c, 38, y, t["心率"], 9.7)
    _text(c, 322, y, t["心动过速 / 过缓事件"], 9.7)
    y -= 15
    for i, (label, key) in enumerate(((t["最慢"], "slowest"), (t["最快"], "fastest"),
                                      (t["平均"], "average"))):
        value = s["heart_rate"][key]
        if key == "average":
            value = f"{value}{t['次/分']}"
        _text(c, 38, y - i * 16, f"{label}    {value}")
    ry = y
    for label, key in ((t["心动过缓总持续时间"], "brady_duration"),
                       (t["心动过速总持续时间"], "tachy_duration"),
                       (t["最长心动过缓心搏数"], "brady_longest"),
                       (t["最长心动过速心搏数"], "tachy_longest")):
        ry = _wrapped(c, 322, ry, f"{label}{t['：']}{s['abnormality'][key]}", 239, 9, 12) - 3
    y = min(y - 50, ry) - 8
    _text(c, 38, y, t["房颤/房扑事件"], 9.7)
    y -= 16
    y = _wrapped(c, 38, y, f"{t['总计']}  {s['af']['total_line']}", 517, 9, 12) - 3
    y = _wrapped(c, 38, y, f"{t['最长']}  {s['af']['longest_line']}", 517, 9, 12) - 5
    _text(c, 38, y, t["停搏（长RR间期）"], 9.7)
    y -= 15
    _text(c, 38, y, f"{t['总计']}  {s['pause']['total']}{t['次']}")
    y -= 13
    _rule(c, y)
    y -= 17
    _text(c, 38, y, t["室性早搏"], 9.7)
    _text(c, 322, y, t["房性早搏"], 9.7)
    y -= 15
    left_y = y
    right_y = y
    for label, key in ((t["单发"], "single"), (t["成对"], "pair"), (t["室速"], "run_count"),
                       (t["二联律"], "bigeminy"), (t["三联律"], "trigeminy"), (t["总计"], "total")):
        value = s["ventricular"][key]
        if key == "total":
            value = f"{value} ({s['ventricular']['percentage']})"
        _text(c, 38, left_y, label)
        _text(c, 105, left_y, value)
        left_y -= 15
    for label, key in ((t["单发"], "single"), (t["成对"], "pair"), (t["房速"], "run_count"),
                       (t["最长"], "longest_run"), (t["最快"], "fastest_run"),
                       (t["二联律"], "bigeminy"), (t["三联律"], "trigeminy"), (t["总计"], "total")):
        value = s["atrial"].get(key, "--")
        if key == "total":
            value = f"{value} ({s['atrial']['percentage']})"
        _text(c, 322, right_y, label)
        right_y = _wrapped(c, 389, right_y, value, 171, 8.8, 11)
        right_y -= 3
    y = min(left_y, right_y) - 3
    _rule(c, y)
    y -= 17
    _text(c, 38, y, t["结论"], 9.7)
    y -= 16
    lines = _wrap(vm["diagnosis_text"], 519, 8.7)
    capacity = max(0, int((y - 65) / 12))
    for line in lines[:capacity]:
        _text(c, 38, y, line, 8.7)
        y -= 12
    c.setStrokeColorRGB(0.48, 0.48, 0.48)
    c.rect(LEFT, 31, RIGHT - LEFT, box_top - 31)
    c.setStrokeColorRGB(0, 0, 0)
    _footer(c, vm, 1)
    for index, line in enumerate(lines[capacity:]):
        if index % 54 == 0:
            c.showPage()
            _header(c, vm, c.getPageNumber())
            _text(c, LEFT, 752, t["结论"], 12)
            y = 729
        _text(c, 38, y, line, 8.7)
        y -= 12
    _text(c, 230, 48, t["签名"], 9.5)
    c.line(283, 47, 365, 47)
    _text(c, 417, 48, t["日期"], 9.5)
    c.line(450, 47, 541, 47)
    c.showPage()


def _header(c: canvas.Canvas, vm: dict, page_no: int) -> None:
    patient, t = vm["patient"], vm["labels"]
    _text(c, LEFT, 798, t["动态心电图报告"], 16)
    meta = f"{t['姓名']}: {patient['name']}    {t['性别']}: {patient['sex']}    {t['年龄']}: {patient['age']}    {t['病人编号']}: {patient['patient_id']}"
    _text(c, LEFT, 779, meta, 8.5)
    _rule(c, 771)
    _rule(c, 38)
    _text(c, LEFT, 24, f"{t['姓名']}:{patient['name']}  {t['病人编号']}:{patient['patient_id']}", 8)
    _footer(c, vm, page_no)


def _hourly(c: canvas.Canvas, vm: dict) -> None:
    t = vm["labels"]
    _header(c, vm, c.getPageNumber())
    _text(c, LEFT, 752, t["小时统计"], 12)
    widths = [62, 49, 42, 42, 42, 55, 55, 55, 55, 55]
    headings = [t["时间"], t["总心搏"], t["最慢"], t["平均"], t["最快"], "N", "Af", "S", "V", "U"]
    keys = ["hour", "total", "min_hr", "avg_hr", "max_hr", "n", "af", "s", "v", "u"]
    y = 738
    for row in [dict(zip(keys, headings)), *vm["hourly_rows"]]:
        x = LEFT
        for key, width in zip(keys, widths):
            c.setLineWidth(0.35)
            c.rect(x, y - 18, width, 18)
            _text(c, x + 3, y - 12, row.get(key, ""), 7.5)
            x += width
        y -= 18
    c.showPage()


def _strips(c: canvas.Canvas, vm: dict) -> None:
    items = vm["strip_items"]
    for index in range(0, len(items), 2):
        page_no = c.getPageNumber()
        _header(c, vm, page_no)
        y = 751
        for item in items[index:index + 2]:
            _text(c, LEFT, y, f"{item['reason']}  {item['start_time']}", 9)
            y -= 8
            image = ImageReader(item["image_path"])
            iw, ih = image.getSize()
            scale = min((RIGHT - LEFT) / iw, 295 / ih)
            width, height = iw * scale, ih * scale
            c.setLineWidth(0.4)
            c.rect(LEFT, y - height - 5, RIGHT - LEFT, height + 8)
            c.drawImage(image, LEFT, y - height, width=width, height=height,
                        preserveAspectRatio=True, mask="auto")
            y -= height + 38
        c.showPage()


def render(view_model: dict, path: Path, language: str = "en") -> int:
    if "labels" not in view_model:
        from .report_language import report_labels
        view_model = dict(view_model, labels=report_labels(language))
    t = view_model["labels"]
    c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
    c.setTitle(t["动态心电图报告"])
    _summary(c, view_model)
    _hourly(c, view_model)
    _strips(c, view_model)
    pages = c.getPageNumber() - 1
    c.save()
    return pages


if __name__ == "__main__":
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(render(payload, Path(sys.argv[2]), language=payload.get("language", "en")))
