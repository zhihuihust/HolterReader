"""Local EDF and WFDB recordings with a common physical-signal interface."""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import numpy as np

from .constants import DEFAULT_LEAD_MAP
from .edf_reader import EdfHeader, EdfReader, SignalSpec, SignalWindow, unique_labels


def recording_path(path: str | Path) -> Path:
    """Resolve a WFDB stem before CLI file checks and serialization to a HET."""
    path = Path(path).expanduser()
    if path.suffix.lower() not in {".edf", ".hea"}:
        for header in (Path(f"{path}.hea"), path.with_suffix(".hea")):
            if header.is_file():
                return header
    return path


class WfdbReader:
    def __init__(self, path: str | Path):
        import wfdb

        self.path = recording_path(path)
        if self.path.suffix.lower() != ".hea":
            raise FileNotFoundError(f"WFDB header not found for {path}")
        self.stem = self.path.with_suffix("")
        record = wfdb.rdheader(str(self.stem))
        self.fs = float(record.fs)
        self.sig_len = int(record.sig_len)
        if self.fs <= 0 or self.sig_len < 0:
            raise ValueError("Invalid WFDB sampling rate or signal length")
        labels = unique_labels(record.sig_name or [""] * record.n_sig)
        self._channels = {name: i for i, name in enumerate(labels)}
        signals = []
        for i, name in enumerate(labels):
            bits = (record.adc_res or [None] * record.n_sig)[i] or 16
            gain = (record.adc_gain or [None] * record.n_sig)[i] or 1
            baseline = (record.baseline or [None] * record.n_sig)[i] or 0
            low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            signals.append(SignalSpec(
                label=name, phys_dimension=(record.units or [""] * record.n_sig)[i] or "",
                phys_min=(low - baseline) / gain, phys_max=(high - baseline) / gain,
                dig_min=low, dig_max=high, samples_per_record=round(self.fs),
                prefilter="", transducer="", record_offset_samples=i * round(self.fs),
            ))
        duration = self.sig_len / self.fs
        self.header = EdfHeader(
            path=self.path, start_time=record.base_datetime or datetime(2025, 1, 1),
            duration_s=duration, duration_per_record_s=1.0, header_bytes=0,
            num_data_records=math.ceil(duration), signals=signals,
        )

    def read_window(self, start_ms: int, end_ms: int, *,
                    labels: list[str] | None = None) -> list[SignalWindow]:
        import wfdb

        labels = list(self._channels) if labels is None else labels
        if not labels:
            return []
        channels = [self._channels[label] for label in labels]
        duration_ms = math.ceil(self.header.duration_s * 1000)
        start_ms = min(duration_ms, max(0, start_ms))
        end_ms = min(duration_ms, max(start_ms, end_ms))
        first = min(self.sig_len, math.floor(start_ms * self.fs / 1000))
        last = min(self.sig_len, math.ceil(end_ms * self.fs / 1000))
        if end_ms <= start_ms or last <= first:
            values = np.empty((0, len(labels)), dtype=np.float32)
        else:
            record = wfdb.rdrecord(str(self.stem), sampfrom=first, sampto=last,
                                   channels=channels, physical=True)
            values = np.asarray(record.p_signal, dtype=np.float32)
            np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return [SignalWindow(label, self.fs, start_ms, end_ms, values[:, i])
                for i, label in enumerate(labels)]


RecordingReader = EdfReader | WfdbReader


def open_recording(path: str | Path, *, edf_reader=EdfReader) -> RecordingReader:
    path = recording_path(path)
    if path.suffix.lower() == ".edf":
        return edf_reader(path)
    if path.suffix.lower() == ".hea":
        return WfdbReader(path)
    raise ValueError(f"Expected an EDF file or WFDB header/record stem: {path}")


def infer_lead_map(path: str | Path, *, primary_lead: str | None = None,
                   v1_lead: str | None = None, avr_lead: str | None = None) -> dict[str, str]:
    return lead_map_from_header(open_recording(path).header, primary_lead=primary_lead,
                                v1_lead=v1_lead, avr_lead=avr_lead)


def lead_map_from_header(header: EdfHeader, *, primary_lead: str | None = None,
                         v1_lead: str | None = None, avr_lead: str | None = None) -> dict[str, str]:
    available = [s.label for s in header.signals if s.label.lower() != "edf annotations"]
    overrides = (primary_lead, v1_lead, avr_lead)
    if set(DEFAULT_LEAD_MAP.values()).issubset(available) or all(overrides):
        return {alias: override or channel
                for (alias, channel), override in zip(DEFAULT_LEAD_MAP.items(), overrides)}
    if not available:
        raise ValueError(f"No signal channels in {header.path}")
    if primary_lead:
        if primary_lead not in available:
            raise ValueError(f"Unknown primary channel {primary_lead!r} in {available}")
        available.remove(primary_lead)
        available.insert(0, primary_lead)
    return {channel or f"CH{i}": channel for i, channel in enumerate(available[:3], 1)}


def center_names(lead_map: dict[str, str]) -> dict[str, str]:
    """CSV prefixes in lead order, preserving the clinical EDF schema."""
    names = {}
    for i, alias in enumerate(lead_map):
        prefix = "primary" if i == 0 else alias.lower()
        while prefix in names.values():
            prefix += f"_{i + 1}"
        names[alias] = prefix
    return names
