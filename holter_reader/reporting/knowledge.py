from __future__ import annotations

from typing import Any


DISEASE_KNOWLEDGE: dict[str, dict[str, Any]] = {
    "dominant_rhythm": {
        "name": "Predominant rhythm",
        "basis": [
            "Describe the predominant rhythm using recording start and end times, overall heart rate range and mean, sinus rate range and beat-label distribution.",
            "Use only packet statistics for the longest RR interval, sinus bradycardia and sinus tachycardia.",
        ],
        "constraints": [
            "Build the packet solely from statistics relevant to the predominant rhythm.",
            "Do not base the predominant rhythm on evidence specific to AF, PACs or PVCs.",
        ],
    },
    "atrial_fibrillation": {
        "name": "Atrial fibrillation or flutter",
        "basis": [
            "AF/AFL evidence includes episode count, cumulative duration, burden, mean ventricular rate, the longest episode and segments with irregular RR intervals.",
            "RR trends or scatter plots may support marked RR irregularity.",
        ],
        "constraints": [
            "Use only AF/AFL evidence.",
            "Exclude PAC, PVC and other unrelated evidence.",
            "If diagnosis_status is suspected, do not report definite AF.",
        ],
    },
    "atrial_premature_beats": {
        "name": "Premature atrial contractions",
        "basis": [
            "Review S/Se beat counts and percentages, isolated beats, couplets, bigeminy, trigeminy and short runs of atrial tachycardia.",
            "Use templates only to support morphology relevant to PACs or atrial arrhythmia.",
        ],
        "constraints": [
            "Use only PAC-related evidence.",
            "Exclude evidence specific to AF or PVCs.",
        ],
    },
    "ventricular_premature_beats": {
        "name": "Premature ventricular contractions",
        "basis": [
            "Review V/Ve beat counts and percentages, isolated beats, couplets, bigeminy, trigeminy and short runs of ventricular tachycardia.",
            "Use templates only to support morphology relevant to PVCs or ventricular arrhythmia.",
        ],
        "constraints": [
            "Use only PVC-related evidence.",
            "Exclude evidence specific to AF or PACs.",
        ],
    },
    "long_rr_or_pause": {
        "name": "Long RR intervals or pauses",
        "basis": [
            "Review the pause count, longest RR interval, time of occurrence and number of RR intervals exceeding the threshold.",
            "The default RR threshold is 2.0 seconds.",
        ],
        "constraints": [
            "Use only evidence of long RR intervals or pauses.",
            "Do not infer RR prolongation from ectopic beats or AF burden.",
        ],
    },
    "atrial_escape": {
        "name": "Atrial escape beats",
        "basis": [
            "Generate evidence only when the configured atrial escape label is explicitly present.",
        ],
        "constraints": [
            "Never assume U denotes an atrial escape beat.",
        ],
    },
    "ventricular_escape": {
        "name": "Ventricular escape beats",
        "basis": [
            "Generate evidence only when the configured ventricular escape label is explicitly present.",
        ],
        "constraints": [
            "Never assume U denotes a ventricular escape beat.",
        ],
    },
}


def get_disease_knowledge(disease_id: str) -> dict[str, Any]:
    if disease_id not in DISEASE_KNOWLEDGE:
        raise ValueError(f"Unsupported disease_id: {disease_id}")
    return DISEASE_KNOWLEDGE[disease_id]
