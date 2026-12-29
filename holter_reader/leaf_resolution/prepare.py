#!/usr/bin/env python3
"""Load a confirmed HET leaf and its preprocessed beats."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from holter_reader.preprocessing.recording_reader import recording_path
from holter_reader.workspace.data import load_beats_csv, slice_by_time
from holter_reader.workspace.het import HETNode


def _configured_path(value: str | Path, *, root: Path | None = None) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else (root or Path.cwd()) / path).resolve()


def _source_path(value: str | Path | None, *, ate_origin: Path,
                 override: str | Path | None = None, recording: bool = False) -> Path:
    if override:
        path = _configured_path(override)
        if recording:
            path = recording_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    if not value:
        raise ValueError("ATE tree does not name a source file; provide an override")
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        ate_origin / path, Path.cwd() / path,
    ]
    for candidate in candidates:
        if recording:
            candidate = recording_path(candidate)
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Source file not found: {value}")


@lru_cache(maxsize=1)
def _recording(path: Path, modified_ns: int):
    # All leaf slices are copies. Keep a single read-only source frame per process.
    return load_beats_csv(path)


def prepare_trial(*, het_tree: Path, node_id: str,
                  beats_override: str | Path | None = None,
                  edf_override: str | Path | None = None) -> dict:
    """Resolve one real leaf and its data without creating output or using an API key."""
    het_tree = _configured_path(het_tree)
    tree = json.loads(het_tree.read_text(encoding="utf-8"))
    matches = [item for item in tree.get("nodes") or [] if str(item.get("node_id")) == node_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one node_id={node_id!r}; found {len(matches)}")
    node = HETNode.from_dict(matches[0])
    if node.node_type != "leaf" or node.mode != "leaf_resolution":
        raise ValueError(f"Node {node_id} is not a confirmed leaf")

    beats_csv = _source_path(tree.get("beats_csv"), ate_origin=het_tree.parent,
                             override=beats_override)
    edf_path = _source_path(tree.get("edf_path"), ate_origin=het_tree.parent,
                            override=edf_override, recording=True)
    frame = _recording(beats_csv, beats_csv.stat().st_mtime_ns)
    # Consume each shared boundary once, including the final recording endpoint.
    end = pd.Timestamp(tree["dataset_summary"]["end_time"])
    leaf = slice_by_time(frame, node.start_time, node.end_time, include_end=node.end_time == end)
    if leaf.empty:
        raise ValueError(f"Node {node_id} contains no preprocessed beats")
    orders = leaf["beat_order"].astype(int)
    if orders.duplicated().any():
        raise ValueError("beat_order is not unique within selected leaf")
    return {"het_tree": het_tree, "node": node, "frame": leaf,
            "leaf": leaf, "beats_csv": beats_csv, "edf_path": edf_path}


