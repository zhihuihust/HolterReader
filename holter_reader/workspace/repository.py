from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class DataRepository:
    root: Path
    beats_csv: Path
    edf_path: Path | None = None
    artifacts: list[dict] = field(default_factory=list)
    sources: dict = field(default_factory=dict)
    _counter: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("figures", "tools", "llm", "nodes"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.sources = {
            "beats_csv": str(self.beats_csv),
            "edf_path": str(self.edf_path) if self.edf_path else "",
        }

    def next_id(self, prefix: str) -> str:
        with self._lock:
            return self._next_id(prefix)

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:05d}"

    def write_json(self, kind: str, value: Any, relative_path: str | Path, *, node_id: str | None = None) -> dict:
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(value, ensure_ascii=False, indent=2)
        with self._lock:
            path.write_text(content, encoding="utf-8")
            return self._register(kind, path, node_id, None)

    def register(self, kind: str, path: str | Path, *, node_id: str | None = None, metadata: dict | None = None) -> dict:
        with self._lock:
            return self._register(kind, path, node_id, metadata)

    def _register(self, kind: str, path: str | Path, node_id: str | None, metadata: dict | None) -> dict:
        artifact = {
            "artifact_id": self._next_id(kind),
            "kind": kind,
            "path": str(Path(path)),
            "node_id": node_id or "",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "metadata": metadata or {},
        }
        self.artifacts.append(artifact)
        return artifact

    def figure_path(self, node_id: str, name: str) -> Path:
        return self.root / "nodes" / node_id / "figures" / name

    def node_path(self, node_id: str, name: str) -> Path:
        return self.root / "nodes" / node_id / name

    def to_dict(self) -> dict:
        with self._lock:
            artifacts = self.artifacts.copy()
        return {
            "schema": "holter_reader_data_repository_index_v1",
            "sources": self.sources,
            "root": str(self.root),
            "artifacts": artifacts,
        }

    def write_index(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
