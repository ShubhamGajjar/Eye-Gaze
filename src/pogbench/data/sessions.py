"""Read a recorded session folder (the data contract) into pandas tables."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from pogbench.contracts import SessionMeta

_DTYPES = {
    "events": {"event": "str", "aoi": "str", "condition": "str", "data": "str"},
    "stimulus": {"phase": "str", "probe": "str", "info": "str"},
}


def _read(root: Path, table: str) -> pd.DataFrame:
    path = root / f"{table}.csv"
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=_DTYPES.get(table))
    for col in ("aoi", "condition", "probe", "info", "data"):
        if col in df:
            df[col] = df[col].fillna("")
    return df


@dataclass
class Session:
    root: Path
    meta: SessionMeta
    schedule: dict[str, Any]
    frames: pd.DataFrame
    events: pd.DataFrame
    stimulus: pd.DataFrame
    live_qc: pd.DataFrame

    @property
    def session_id(self) -> str:
        return self.meta.session_id

    @property
    def participant_id(self) -> str:
        return self.meta.participant.participant_id

    @cached_property
    def event_data(self) -> pd.Series:
        """The ``data`` column parsed from JSON."""
        return self.events["data"].map(lambda s: json.loads(s) if s else {})

    def frame_path(self, frame_idx: int) -> Path:
        return self.root / "frames" / f"{int(frame_idx):06d}.jpg"

    def read_frame(self, frame_idx: int, rgb: bool = True) -> np.ndarray:
        img = cv2.imread(str(self.frame_path(frame_idx)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.frame_path(frame_idx))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if rgb else img


def load_session(root: str | Path) -> Session:
    root = Path(root)
    meta = SessionMeta.model_validate_json((root / "meta.json").read_text(encoding="utf-8"))
    schedule = json.loads((root / "schedule.json").read_text(encoding="utf-8"))
    frames = _read(root, "frames").sort_values("frame_idx").reset_index(drop=True)
    return Session(
        root=root,
        meta=meta,
        schedule=schedule,
        frames=frames,
        events=_read(root, "events").sort_values("t_ms", kind="mergesort").reset_index(drop=True),
        stimulus=_read(root, "stimulus").sort_values("t_ms", kind="mergesort").reset_index(drop=True),
        live_qc=_read(root, "live_qc"),
    )
