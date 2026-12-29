"""Display-only localization. Never change verification, labels or source findings."""
from __future__ import annotations

import re


_EN = {
    "动态心电图报告": "Holter ECG Report", "病人信息": "Patient Information",
    "姓名": "Name", "性别": "Sex", "年龄": "Age", "病人编号": "Patient ID",
    "病床号": "Bed", "分析通道": "Analysis Channels", "记录时间": "Recording Time",
    "导入时间": "Import Time", "统计报告": "Recording Summary",
    "总心搏数": "Total Beats", "记录时长": "Duration", "通道数": "Channels",
    "心率": "Heart Rate", "最慢": "Minimum", "最快": "Maximum", "平均": "Mean",
    "次/分": " bpm", "次": "", "心动过速 / 过缓事件": "Tachycardia / Bradycardia",
    "心动过缓总持续时间": "Total bradycardia duration",
    "心动过速总持续时间": "Total tachycardia duration",
    "最长心动过缓心搏数": "Longest bradycardia episode",
    "最长心动过速心搏数": "Longest tachycardia episode",
    "房颤/房扑事件": "AF/AFL Episodes", "停搏（长RR间期）": "Pauses (Long RR Intervals)",
    "总计": "Total", "最长": "Longest", "单发": "Isolated", "成对": "Couplets",
    "室性早搏": "Premature Ventricular Contractions (PVC)",
    "房性早搏": "Premature Atrial Contractions (PAC)",
    "室速": "VT runs", "房速": "AT runs", "二联律": "Bigeminy", "三联律": "Trigeminy",
    "结论": "Clinical Conclusions", "签名": "Signature", "日期": "Date",
    "小时统计": "Hourly Statistics", "时间": "Time", "总心搏": "Beats",
    "是": "Yes", "否": "No", "：": ": ", "（": " (", "）": ")",
    "第": "Page ", "页": "",
}


def report_labels(language: str) -> dict[str, str]:
    if language not in {"en", "zh"}:
        raise ValueError("language must be en or zh")
    return dict(_EN) if language == "en" else {key: key for key in _EN}


def patient_en(patient: dict[str, str]) -> dict[str, str]:
    values = {"未提供": "Not provided", "未知": "Unknown", "不详": "Unknown", "无": "None"}
    result = {k: values.get(v, v) for k, v in patient.items()}
    result["sex"] = {"男": "Male", "女": "Female"}.get(result["sex"], result["sex"])
    result["age"] = result["age"].removesuffix("岁")
    result["analysis_channels"] = re.sub(r"(\d+)\s*(?:个?通道|导联)", r"\1", result["analysis_channels"])
    return result


def patient_zh(patient: dict[str, str]) -> dict[str, str]:
    missing = {"Not provided": "未提供", "Unknown": "未知", "None": "无"}
    result = {k: missing.get(v, v) for k, v in patient.items()}
    result["sex"] = {"Male": "男", "Female": "女", "M": "男", "F": "女"}.get(result["sex"], result["sex"])
    return result


def strip_title_zh(item: dict) -> str:
    titles = {
        "dominant_sinus": "代表性窦性心律", "dominant_abnormal_rhythm": "代表性异常节律",
        "hr_slowest": "全程最慢心率", "hr_fastest": "全程最快心率",
        "af_onset": "房颤/房扑起始", "af_offset": "房颤/房扑终止", "af_episode": "房颤/房扑发作中段",
        "sve_representative": "代表性房性早搏", "ve_representative": "代表性室性早搏",
        "sve_longest_run": "最长房性连发", "sve_fastest_run": "最快房性连发",
        "ve_longest_run": "最长室性连发", "ve_fastest_run": "最快室性连发",
        "long_rr_or_pause": "长RR间期/停搏",
    }
    return titles.get(item.get("check_id"), str(item.get("reason") or "心电图片段"))


def strip_title_en(item: dict) -> str:
    titles = {
        "dominant_sinus": "Representative sinus rhythm",
        "dominant_abnormal_rhythm": "Representative abnormal rhythm",
        "hr_slowest": "Minimum heart rate", "hr_fastest": "Maximum heart rate",
        "af_onset": "AF/AFL onset", "af_offset": "AF/AFL termination",
        "af_episode": "AF/AFL episode", "sve_representative": "Representative PACs",
        "ve_representative": "Representative PVCs", "long_rr_or_pause": "Long RR interval / pause",
        "sve_longest_run": "Longest atrial run", "sve_fastest_run": "Fastest atrial run",
        "ve_longest_run": "Longest ventricular run", "ve_fastest_run": "Fastest ventricular run",
    }
    reason = str(item.get("reason") or "ECG strip")
    return titles.get(item.get("check_id"), "ECG strip" if _HAN.search(reason) else reason)


_HAN = re.compile(r"[\u3400-\u9fff]")
# Phrases from REPORT_TEMPLATES and partial_section_text. Match longest first
# so an unrecognized modifier or negation never becomes a positive finding.
_PHRASES = {
    "窦性心律主导候选，伴散在早搏样离群点": "Sinus + ectopy", "频发早搏样表现": "Frequent ectopy",
    "房颤样 RR 绝对不齐表现": "AF/AFL-like",
    "分析受限区间（待复核）": "Intervals with limited analysis (review required)",
    "代表性条带见窦性心律": "Sinus rhythm on the representative strip",
    "另见异常节律条带": "An additional strip shows abnormal rhythm",
    "总心搏": "Total beats", "未提供": "not reported", "记录时间": "Recording time",
    "按逐拍标签写": "Beat labels indicate", "按逐拍标签": "Beat labels indicate",
    "根据逐拍标签": "Beat labels indicate", "窦性心律为主": "Predominantly sinus rhythm",
    "主要心律": "Predominant rhythm", "全程": "Throughout the recording",
    "窦性心率范围": "sinus rate", "平均心搏率": "mean heart rate",
    "未见明显房性早搏": "No significant atrial ectopy observed",
    "未见明显室性早搏": "No significant ventricular ectopy observed",
    "未见明显长RR间期": "No significant RR prolongation observed",
    "未见心房颤动": "No atrial fibrillation observed", "未见心房扑动": "No atrial flutter observed",
    "未见房性早搏": "No PACs observed", "未见室性早搏": "No PVCs observed",
    "未见明显停搏": "No significant pauses observed", "未见停搏": "No pauses observed",
    "发作阵数、时长和边界留待复核": "Episode counts, duration and boundaries require review",
    "发作边界待复核": "Episode boundaries require review",
    "逐拍标签提示": "Beat-level labels indicate",
    "分析受限区间（待复核）": "Analysis-limited interval (review required)",
    "叶节点提前结束，仍有未分类心搏": "leaf resolution stopped early with unclassified beats remaining",
    "房颤/房扑": "AF/AFL", "心房颤动/心房扑动": "AF/AFL", "逐拍发现": "on beat review",
    "心率": "heart rate", "早搏": "ectopy", "阵发性房颤": "Paroxysmal atrial fibrillation",
    "阵发性房扑": "Paroxysmal atrial flutter", "心动过速": "tachycardia", "心动过缓": "bradycardia",
    "最长R-R间期未提供": "longest RR interval not reported",
    "记录开始时间": "Recording start", "记录结束时间": "Recording end",
    "记录时间为": "Recording time", "总心搏数为": "Total beats",
    "总心搏数共": "Total beats", "心率最快": "Maximum heart rate", "心率最慢": "Minimum heart rate",
    "记录时长": "Duration", "总心搏数": "Total beats",
    "主要为窦性心律": "Predominantly sinus rhythm", "以窦性心律为主": "Predominantly sinus rhythm",
    "窦性心律": "Sinus rhythm", "窦性心搏": "Sinus beats", "窦律": "Sinus rhythm",
    "窦性心动过缓": "Sinus bradycardia", "窦性心动过速": "Sinus tachycardia",
    "全程心室率范围": "overall ventricular rate", "其中窦性的心率范围": "sinus rate",
    "心率范围": "Heart rate range", "平均心率": "Mean heart rate",
    "平均心室率": "Mean ventricular rate", "最慢心率": "Minimum heart rate",
    "最快心率": "Maximum heart rate", "最低心率": "Minimum heart rate",
    "最高心率": "Maximum heart rate", "平均": "mean", "最慢": "minimum", "最快": "maximum",
    "占总心搏的": "of all beats", "占总心搏": "of all beats",
    "最长R-R间期": "Longest RR interval", "最长RR间期": "Longest RR interval",
    "长R-R间期/停搏": "Long RR intervals / pauses", "长RR间期/停搏": "Long RR intervals / pauses",
    "未见明显异常": "No significant abnormalities observed",
    "未见明显心律失常": "No significant arrhythmia observed",
    "未见房颤/房扑": "No AF/AFL observed", "未见房颤": "No AF observed",
    "心房颤动": "atrial fibrillation", "心房扑动": "atrial flutter",
    "房颤": "AF", "房扑": "AFL", "阵发性": "Paroxysmal", "持续性": "Persistent",
    "总持续时间": "Total duration", "节律负荷": "burden", "负荷": "burden",
    "最长一次持续": "Longest episode lasted", "起始于": "starting at",
    "房性逸搏": "Atrial escape beats", "室性逸搏": "Ventricular escape beats",
    "偶见": "Occasional", "偶发": "Occasional", "频发": "Frequent", "单源性": "unifocal",
    "房性早搏": "PACs", "室性早搏": "PVCs", "房早": "PACs", "室早": "PVCs",
    "其中单发": "Isolated", "单发": "Isolated", "成对房早": "PAC couplets",
    "成对室早": "PVC couplets", "呈二联律": "Bigeminy", "呈三联律": "Trigeminy",
    "二联律": "Bigeminy", "三联律": "Trigeminy", "短阵": "Short runs of",
    "房性心动过速": "atrial tachycardia", "室性心动过速": "ventricular tachycardia",
    "房速": "atrial tachycardia", "室速": "ventricular tachycardia",
    "最长一阵连续": "Longest run", "最长一阵持续": "Longest run",
    "最快一阵房速的心房频率": "Fastest atrial run", "最快一阵室速频率": "Fastest ventricular run",
    "最长房性连发": "Longest atrial run", "最长室性连发": "Longest ventricular run",
    "最快房性连发": "Fastest atrial run", "最快室性连发": "Fastest ventricular run",
    "心房频率平均": "Mean atrial rate", "发生于": "at", "持续": "lasting",
    "个心搏": "beats", "个房波": "atrial beats", "个心房波": "atrial beats",
    "次心搏": "beats", "次/分": "bpm", "次": "", "阵": "episodes", "共": "",
    "小时": "h", "分钟": "min", "时": "h", "分": "min", "秒": "s",
    "到": "to", "至": "to", "伴": "with", "需复核": "Review required",
    "，": ", ", "；": ". ", "：": ": ", "（": " (", "）": ")", "、": ". ",
}
_TERMS = re.compile("|".join(map(re.escape, sorted(_PHRASES, key=len, reverse=True))))


def clinical_text_en(text: str) -> str:
    """Translate recognized sentences only. Preserve unfamiliar free text verbatim."""
    if not _HAN.search(text):
        return text
    output = []
    for part in re.split(r"(。|\n)", text):
        if part == "。":
            output.append(". ")
        elif not _HAN.search(part):
            output.append(part)
        else:
            translated = _TERMS.sub(lambda m: " " + _PHRASES[m[0]] + " ", part)
            if _HAN.search(translated):
                output.append("Original wording (translation requires review) - " + part)
                continue
            translated = re.sub(r"\s+", " ", translated).strip()
            translated = re.sub(r"\s+([.,:)])", r"\1", translated).replace("( ", "(")
            translated = re.sub(r"of all beats (\d+(?:\.\d+)?%)", r"\1 of all beats", translated)
            translated = re.sub(r"\b1 episodes\b", "1 episode", translated)
            translated = re.sub(r"\b(PACs|PVCs|PAC couplets|PVC couplets|Bigeminy|Trigeminy|"
                                r"Longest run|Fastest atrial run|Fastest ventricular run|Total beats|"
                                r"Short runs of (?:atrial|ventricular) tachycardia) (\d+)",
                                r"\1: \2", translated)
            translated = re.sub(r", (Mean|Minimum|Maximum|Longest|Total|Bigeminy|Trigeminy)\b",
                                lambda m: m[0].lower(), translated)
            translated = re.sub(r"(^|\. )([a-z])", lambda m: m[0].upper(), translated)
            output.append(translated)
    return "".join(output).replace(". \n", ".\n").strip()


# Translate complete, recognized template sentences only. Never discard an
# unfamiliar qualifier, a negation or an interval when localizing free text.
_ZH = {
    "stable sinus": "窦性心律", "sinus + ectopy": "窦性心律伴散在早搏样离群点",
    "frequent ectopy": "频发早搏样表现", "af/afl-like": "房颤/房扑样表现",
    "recording from": "记录时间", "recording period": "记录时间", "recorded": "记录到", "recording time": "记录时间", "recording duration": "记录时长",
    "total beats": "总心搏数", "total heartbeats": "总心搏数",
    "predominant rhythm": "主导节律", "predominantly": "主要为", "predominant": "主导",
    "sinus rhythm on the representative strip": "代表性条带见窦性心律",
    "an additional strip shows abnormal rhythm": "另见异常节律条带",
    "sinus rhythm": "窦性心律", "sinus beats": "窦性心搏", "sinus rate": "窦性心率",
    "sinus heart rate": "窦性心率", "heart rate": "心率", "ventricular rate": "心室率",
    "atrial rate": "心房率", "rate": "频率", "range": "范围", "overall": "全程",
    "minimum": "最低", "maximum": "最高", "mean": "平均", "average": "平均",
    "accounted for": "占", "accounting for": "占", "of all beats": "（占总心搏）",
    "atrial fibrillation or flutter": "心房颤动或心房扑动",
    "atrial fibrillation": "心房颤动", "atrial flutter": "心房扑动", "af": "房颤", "afl": "房扑",
    "paroxysmal": "阵发性", "persistent": "持续性", "suspected": "疑似",
    "beat-level labels indicate": "逐拍标签提示", "beat labels indicate": "逐拍标签提示",
    "episode counts, duration and boundaries require review": "发作阵数、时长和边界待复核",
    "episode boundaries require review": "发作边界待复核",
    "total duration": "总持续时间", "duration": "持续时间", "burden": "负荷",
    "longest episode": "最长一次", "episodes": "阵", "episode": "阵",
    "starting at": "起始于", "started at": "起始于", "lasting": "持续", "lasted": "持续",
    "premature atrial complexes": "房性早搏", "premature ventricular complexes": "室性早搏",
    "premature atrial contractions": "房性早搏", "premature ventricular contractions": "室性早搏",
    "premature atrial beats": "房性早搏", "premature ventricular beats": "室性早搏",
    "atrial ectopy": "房性早搏", "ventricular ectopy": "室性早搏",
    "pacs": "房性早搏", "pac": "房性早搏", "pvcs": "室性早搏", "pvc": "室性早搏",
    "atrial escape beats": "房性逸搏", "ventricular escape beats": "室性逸搏",
    "occasional": "偶见", "frequent": "频发", "unifocal": "单源性", "isolated": "单发",
    "pac couplets": "成对房早", "pvc couplets": "成对室早", "couplets": "成对",
    "bigeminy": "二联律", "trigeminy": "三联律", "short runs of": "短阵",
    "atrial tachycardia": "房性心动过速", "ventricular tachycardia": "室性心动过速",
    "longest": "最长", "fastest": "最快", "atrial run": "房性连发", "ventricular run": "室性连发",
    "run": "连发", "consecutive": "连续", "atrial beats": "个房波", "beats": "个心搏",
    "long rr intervals or pauses": "长RR间期或停搏", "long rr intervals": "长RR间期",
    "long rr interval": "长RR间期", "rr interval": "RR间期", "pause": "停搏", "pauses": "停搏",
    "intervals with limited analysis (review required)": "分析受限区间（待复核）",
    "leaf resolution stopped early with unclassified beats remaining": "叶节点提前结束，仍有未分类心搏",
    "no significant": "未见明显", "no evidence of": "未见", "no": "未见", "review required": "需复核", "with": "伴", "and": "及", "or": "或",
    "at": "于", "to": "至", "from": "从", "for": "持续", "was": "为", "were": "为",
    "a total of": "共", "in total": "共", "in": "在", "total": "总计",
    "the": "", "of": "的", "bpm": "次/分", "seconds": "秒", "second": "秒",
    "hours": "小时", "minutes": "分钟", "ms": "毫秒",
}
_ZH_TERMS = re.compile(r"(?<![a-z])(?:" + "|".join(map(re.escape, sorted(_ZH, key=len, reverse=True)))
                       + r")(?![a-z])", re.I)


def clinical_text_zh(text: str) -> str:
    """Localize supported English report templates without another controller call."""
    output = []
    for line in text.split("\n"):
        if _HAN.search(line) or not line.strip():
            output.append(line)
            continue
        line = re.sub(r"^(\d+)\.\s+", r"\1、", line)
        parts = []
        for sentence in re.split(r"(?<=\.)\s+", line):
            translated = _ZH_TERMS.sub(lambda m: _ZH[m[0].lower()], sentence)
            if re.search("[a-z]", translated.replace("RR", ""), re.I):
                parts.append("原文待复核（" + sentence + "）")
                continue
            translated = re.sub(r"(?<!\d)\s+|\s+(?!\d)", "", translated)
            translated = re.sub(r"(?<!\d),|,(?!\d)", "，", translated)
            translated = re.sub(r"占([\d.]+%)（占总心搏）", r"占总心搏的\1", translated)
            translated = re.sub(r"\.$", "。", translated)
            translated = re.sub(r"(房性早搏|室性早搏|心房颤动|心房扑动)\(\1\)", r"\1", translated)
            translated = re.sub(r"(\d+)(房性早搏|室性早搏|房性逸搏|室性逸搏|长RR间期或停搏|停搏)", r"\1次\2", translated)
            translated = re.sub(r"([\d.]+%)（占总心搏）", r"占总心搏的\1", translated)
            parts.append(translated.replace(";", "；"))
        output.append("".join(parts))
    return "\n".join(output)
