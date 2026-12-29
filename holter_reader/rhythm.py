"""Regional hypotheses shared by ATE, HET readers and downstream tools."""
from __future__ import annotations

import re

STABLE_SINUS = "Stable sinus"
SINUS_ECTOPY = "Sinus + ectopy"
FREQUENT_ECTOPY = "Frequent ectopy"
AF_LIKE = "AF/AFL-like"
REGIONAL_RHYTHM_LABELS = [STABLE_SINUS, SINUS_ECTOPY, FREQUENT_ECTOPY, AF_LIKE]


def _key(label: str) -> str:
    return re.sub(r"[\s._,，‐‑–-]", "", label.casefold())


_ALIASES = {
    _key(alias): canonical
    for canonical, aliases in (
        (STABLE_SINUS, ("窦性心律", "Stable sinus rhythm", "Sinus rhythm")),
        (SINUS_ECTOPY, ("窦性心律主导候选，伴散在早搏样离群点", "窦性主导+散在早搏样",
                        "Sinus with ectopy", "Sinus rhythm with ectopy", "Sinus rhythm + ectopy",
                        "Sinus plus ectopy", "Sinus with occasional ectopy")),
        (FREQUENT_ECTOPY, ("频发早搏样表现", "Freq. ectopy", "Frequent ectopic beats")),
        (AF_LIKE, ("房颤样 RR 绝对不齐表现", "房颤样RR绝对不齐", "AF-like", "AF/AFL like rhythm", "AF or AFL-like")),
    )
    for alias in (canonical, *aliases)
}


def normalize_rhythm_label(value: str | None) -> str | None:
    """Return None for unrecognized labels so ATE can reject them."""
    return _ALIASES.get(_key(str(value or "")))


def normalize_confidence(value):
    if isinstance(value, str):
        key = value.strip().lower()
        return {"高": "high", "中": "medium", "低": "low"}.get(key, key)
    return value


def normalize_het_fields(data):
    """Normalize only structured fields. Keep free text and numeric scores intact."""
    if isinstance(data, list):
        return [normalize_het_fields(item) for item in data]
    if not isinstance(data, dict):
        return data
    result = {}
    for key, value in data.items():
        if not isinstance(key, str):
            result[key] = normalize_het_fields(value)
            continue
        if isinstance(value, str) and (key.endswith("rhythm_label") or key in {
                "dominant_rhythm", "provisional_parent_label", "provisional_child_label_from_parent_split",
                "parent_heterogeneous_node_label", "ate_label", "ate_rhythm"}):
            value = normalize_rhythm_label(value) or value
        elif key == "confidence" or key.endswith("_confidence"):
            value = normalize_confidence(value)
        else:
            value = normalize_het_fields(value)
        result[key] = value
    return result
