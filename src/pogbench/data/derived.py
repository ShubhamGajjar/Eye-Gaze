"""Everything ``pogbench annotate`` wrote for one session, loaded together (read-only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Derived:
    root: Path
    labels: pd.DataFrame
    landmarks: np.ndarray | None = None
    normalizing_rotation: np.ndarray | None = None
    sync: dict[str, Any] = field(default_factory=dict)
    annotate: dict[str, Any] = field(default_factory=dict)

    @property
    def labels_path(self) -> Path:
        return self.root / "labels.parquet"


def load_derived(derived_root: Path, session_id: str) -> Derived | None:
    """None when the session has not been annotated yet (``pogbench annotate`` not run)."""
    root = Path(derived_root) / session_id
    if not (root / "labels.parquet").is_file() or not (root / "annotate.json").is_file():
        return None

    def npy(name: str) -> np.ndarray | None:
        p = root / name
        return np.load(p) if p.is_file() else None

    def js(name: str) -> dict[str, Any]:
        p = root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    labels = pd.read_parquet(root / "labels.parquet").sort_values("t_ms").reset_index(drop=True)
    return Derived(root=root, labels=labels, landmarks=npy("landmarks.npy"),
                   normalizing_rotation=npy("normalizing_rotation.npy"),
                   sync=js("sync.json"), annotate=js("annotate.json"))
