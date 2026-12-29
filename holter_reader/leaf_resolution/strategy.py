"""ATE labels set investigation priorities, never a mandatory tool order."""

from dataclasses import dataclass

from holter_reader.rhythm import AF_LIKE, FREQUENT_ECTOPY, SINUS_ECTOPY, STABLE_SINUS, normalize_rhythm_label


@dataclass(frozen=True)
class Focus:
    label: str
    priority: str
    inherited_hypothesis: str
    watch_for: str


FOCI = {
    "": Focus("", "Review the local RR and ECG evidence.", "", "No prior rhythm label."),
    STABLE_SINUS: Focus(
        STABLE_SINUS,
        "Check stability of the dominant RR pattern and morphology. Explain each deviation identified by tools.",
        "Can a stable dominant rhythm explain this region?",
        "Do not presume ectopy or assign N to unexamined beats.",
    ),
    SINUS_ECTOPY: Focus(
        SINUS_ECTOPY,
        "Relate the few outliers identified by tools to the dominant background rhythm.",
        "Are these isolated events superimposed on the dominant rhythm?",
        "Outliers need not be S or V. No outlier groups have been defined yet.",
    ),
    FREQUENT_ECTOPY: Focus(
        FREQUENT_ECTOPY,
        "Check for recurrent early or late beats, short-long sequences and morphological differences.",
        "Does ectopy explain the main source of irregularity in this region?",
        "A short RR interval alone cannot classify a beat. Revise the regional hypothesis if evidence conflicts.",
    ),
    AF_LIKE: Focus(
        AF_LIKE,
        "Identify the mechanism of RR irregularity and any beats it fails to explain.",
        "Does local evidence support the regional AF-like pattern?",
        "RR2D identifies candidates only. Never label the entire leaf Af by default.",
    ),
}


def focus_for(label: str) -> Focus:
    try:
        return FOCI[normalize_rhythm_label(label) or label]
    except KeyError as exc:
        raise ValueError(f"Unknown ATE rhythm label: {label!r}") from exc
