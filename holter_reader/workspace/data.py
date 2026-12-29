from __future__ import annotations

from pathlib import Path

import pandas as pd

from holter_reader.workspace.het import DatasetSummary


REQUIRED_COLUMNS = {"r_timestamp", "rr_prev_ms", "valid"}


def load_beats_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"beats CSV file not found: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(col).strip().lstrip("\ufeff") for col in df.columns]
    for old, new in (("v5_r_timestamp", "r_timestamp"), ("v5_r_ms", "r_peak_ms"),
                     ("v5_center_ms", "primary_center_ms"), ("v5_center_sample", "primary_center_sample")):
        if old in df and new not in df:
            df.rename(columns={old: new}, inplace=True)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"beats CSV is missing required columns: {', '.join(sorted(missing))}")

    normalized = df.copy()
    normalized["r_timestamp"] = pd.to_datetime(normalized["r_timestamp"], errors="coerce", format="mixed")
    normalized["rr_prev_ms"] = pd.to_numeric(normalized["rr_prev_ms"], errors="coerce")
    normalized["valid"] = normalized["valid"].map(_coerce_bool)
    if "r_peak_ms" in normalized.columns:
        normalized["r_peak_ms"] = pd.to_numeric(normalized["r_peak_ms"], errors="coerce")

    normalized = normalized.sort_values("r_timestamp").reset_index(drop=True)
    if normalized["r_timestamp"].dropna().empty:
        raise ValueError("beats CSV contains no valid timestamps")

    start = pd.Timestamp(normalized["r_timestamp"].dropna().min())
    if "r_peak_ms" not in normalized.columns or normalized["r_peak_ms"].isna().all():
        normalized["r_peak_ms"] = (
            normalized["r_timestamp"] - start
        ).dt.total_seconds() * 1000.0
    if "beat_order" not in normalized:
        normalized["beat_order"] = range(1, len(normalized) + 1)
    return normalized


def valid_rr_frame(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df[
        df["valid"]
        & df["r_timestamp"].notna()
        & df["rr_prev_ms"].notna()
        & (df["rr_prev_ms"] > 0)
    ].copy()
    return filtered.sort_values("r_timestamp").reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame, *, full_interval: bool = False) -> DatasetSummary:
    valid = valid_rr_frame(df)
    interval = df if full_interval or valid.empty else valid
    rr = valid["rr_prev_ms"].astype(float)
    start = pd.Timestamp(interval["r_timestamp"].min())
    end = pd.Timestamp(interval["r_timestamp"].max())
    return DatasetSummary(
        row_count=len(df),
        valid_rr_count=int(rr.count()),
        start_time=start,
        end_time=end,
        duration_minutes=(end - start).total_seconds() / 60.0,
        rr_min_ms=float(rr.min()) if len(rr) else None,
        rr_max_ms=float(rr.max()) if len(rr) else None,
        rr_mean_ms=float(rr.mean()) if len(rr) else None,
    )


def slice_by_time(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, *, include_end: bool = True) -> pd.DataFrame:
    if include_end:
        mask = (df["r_timestamp"] >= start) & (df["r_timestamp"] <= end)
    else:
        mask = (df["r_timestamp"] >= start) & (df["r_timestamp"] < end)
    return df.loc[mask].copy()


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}
