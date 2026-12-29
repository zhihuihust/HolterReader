"""Align model timestamps with the ECG recording's time axis."""
from __future__ import annotations

import pandas as pd


def recording_timestamp(value: object, reference: pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        return pd.NaT
    if reference.tzinfo is None:
        # Match ATE's _tool_timestamp: the chart shows local wall-clock
        # times. A model-supplied suffix does not define the recording zone.
        return stamp.tz_localize(None) if stamp.tzinfo is not None else stamp
    if stamp.tzinfo is None:
        return stamp.tz_localize(reference.tzinfo, ambiguous="NaT", nonexistent="NaT")
    return stamp.tz_convert(reference.tzinfo)
