"""Writes one session folder exactly as described in docs/data_contract.md.

Crash safety: CSV rows are appended and flushed as they arrive, and ``meta.json`` is
replaced atomically, so a browser crash or a killed server still leaves a usable,
``pogbench recover``-able folder.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import numpy as np
import pandas as pd

from pogbench import __version__
from pogbench.contracts import SessionMeta, SessionStats
from pogbench.contracts.tables import TABLES
from pogbench.manifest import git_commit, write_json_atomic

MAX_FRAME_BYTES = 25 * 1024 * 1024
JPEG_MAGIC = b"\xff\xd8"


def app_info() -> dict[str, Any]:
    return {
        "pogbench_version": __version__,
        "git_commit": git_commit(),
        "server_os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
    }


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, dict | list):
        return json.dumps(value, separators=(",", ":"))
    return value


class SessionWriter:
    """Append-only writer for one recording. Safe to call from several threads."""

    def __init__(self, root: Path, meta: SessionMeta, schedule: dict[str, Any]) -> None:
        self.root = root
        self.meta = meta
        self._lock = threading.Lock()
        (root / "frames").mkdir(parents=True, exist_ok=False)
        write_json_atomic(root / "schedule.json", schedule)
        self.save_meta()
        self._files: dict[str, TextIO] = {}
        self._writers: dict[str, csv.writer] = {}
        for table, cols in TABLES.items():
            f = open(root / f"{table}.csv", "w", newline="", encoding="utf-8")  # noqa: SIM115
            w = csv.writer(f)
            w.writerow(cols)
            self._files[table], self._writers[table] = f, w
        self.n_frames = 0
        self.n_bytes = 0
        self.closed = False

    # -- writing -------------------------------------------------------------------------

    def save_meta(self) -> None:
        write_json_atomic(self.root / "meta.json", self.meta.model_dump(mode="json"))

    def add_frame(self, header: dict[str, Any], jpeg: bytes) -> None:
        if len(jpeg) > MAX_FRAME_BYTES or not jpeg.startswith(JPEG_MAGIC):
            raise ValueError("frame payload is not a JPEG image (or is too large)")
        idx = int(header["i"])
        if idx < 0:
            raise ValueError("negative frame index")
        rel = f"frames/{idx:06d}.jpg"
        out: BinaryIO
        with open(self.root / rel, "wb") as out:
            out.write(jpeg)
        row = {
            "frame_idx": idx,
            "t_ms": header.get("t"),
            "t_source": header.get("ts", ""),
            "t_callback_ms": header.get("cb"),
            "media_time_s": header.get("mt"),
            "presented_frames": header.get("pf"),
            "width": header.get("w"),
            "height": header.get("h"),
            "file": rel,
        }
        with self._lock:
            self._write("frames", row)
            self.n_frames += 1
            self.n_bytes += len(jpeg)

    def add_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        if table not in TABLES or table == "frames":
            raise ValueError(f"unknown table {table!r}")
        cols = TABLES[table]
        with self._lock:
            for row in rows:
                row = dict(row)
                if table == "events":
                    extra = {k: row.pop(k) for k in list(row) if k not in cols}
                    if extra:
                        data = row.get("data") or {}
                        row["data"] = {**data, **extra} if isinstance(data, dict) else data
                self._write(table, row)
            self._files[table].flush()

    def _write(self, table: str, row: dict[str, Any]) -> None:
        self._writers[table].writerow([_cell(row.get(c)) for c in TABLES[table]])

    def flush(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.flush()

    def close(self) -> None:
        with self._lock:
            if not self.closed:
                for f in self._files.values():
                    f.close()
                self.closed = True


# --------------------------------------------------------------------------------------
# Finalising (also used by `pogbench recover` on folders left behind by a crash)


def frame_stats(frames: pd.DataFrame) -> dict[str, Any]:
    if len(frames) < 2:
        return {"n_frames": int(len(frames)), "duration_ms": 0.0, "effective_fps": 0.0,
                "median_frame_interval_ms": None, "dropped_frames_est": 0}
    t = np.sort(frames["t_ms"].to_numpy(dtype=np.float64))
    dt = np.diff(t)
    med = float(np.median(dt))
    dropped = int(np.sum(np.maximum(np.round(dt / med) - 1, 0))) if med > 0 else 0
    dur = float(t[-1] - t[0])
    return {
        "n_frames": int(len(frames)),
        "duration_ms": round(dur, 1),
        "effective_fps": round((len(t) - 1) / (dur / 1000), 2) if dur > 0 else 0.0,
        "median_frame_interval_ms": round(med, 2),
        "dropped_frames_est": dropped,
    }


def _event_stats(events: pd.DataFrame) -> dict[str, int]:
    if events.empty:
        return {}
    ev = events["event"]
    correct = 0
    if (ev == "probe_response").any():
        data = events.loc[ev == "probe_response", "data"].fillna("{}").map(json.loads)
        correct = int(sum(bool(d.get("correct")) for d in data))
    return {
        "probes_total": int((ev == "probe_on").sum()),
        "probes_correct": correct,
        "requeued_trials": int((ev == "requeue").sum()),
        "pauses": int((ev == "pause").sum()),
    }


def write_aois(root: Path, events: pd.DataFrame) -> None:
    """``aois.json``: one entry per AOI trial with its object layout (from aoi_layout events)."""
    if events.empty:
        return
    rows = events[events["event"] == "aoi_layout"]
    trials = []
    for _, r in rows.iterrows():
        data = json.loads(r["data"]) if isinstance(r["data"], str) and r["data"] else {}
        trials.append({"block": int(r["block"]), "trial": int(r["trial"]), "t_ms": float(r["t_ms"]),
                       "condition": r.get("condition") or None, "aois": data.get("aois", [])})
    write_json_atomic(root / "aois.json", {"trials": trials})


_DTYPES: dict[str, dict[str, str]] = {
    "events": {"event": "str", "block": "Int64", "trial": "Int64", "aoi": "str",
               "condition": "str", "data": "str"},
    "stimulus": {"block": "Int64", "trial": "Int64", "segment": "Int64", "phase": "str",
                 "visible": "Int64", "probe": "str", "info": "str"},
}


def _sort_table(root: Path, table: str) -> pd.DataFrame:
    """Stable-sort a log table by time. Draw-time (rAF) and wall-time (performance.now)
    stamps interleave within one display frame, so arrival order can be a few ms off."""
    path = root / f"{table}.csv"
    if not path.exists():
        return pd.DataFrame(columns=TABLES[table])
    df = pd.read_csv(path, dtype=_DTYPES[table])
    if len(df) and not df["t_ms"].is_monotonic_increasing:
        df = df.sort_values("t_ms", kind="mergesort")
        tmp = path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(path)
    return df


def finalize_session(root: Path, status: str = "complete") -> SessionMeta:
    """Compute stats from what is on disk and mark the session finished."""
    meta = SessionMeta.model_validate_json((root / "meta.json").read_text(encoding="utf-8"))
    frames = pd.read_csv(root / "frames.csv") if (root / "frames.csv").exists() else pd.DataFrame()
    events = _sort_table(root, "events")
    _sort_table(root, "stimulus")
    stats = {**frame_stats(frames), **_event_stats(events)} if len(frames) else _event_stats(events)
    meta.stats = SessionStats(**{**meta.stats.model_dump(), **stats})
    if len(frames) and "t_source" in frames:
        meta.capture.timestamp_source = str(frames["t_source"].mode().iat[0])
    meta.status = status  # type: ignore[assignment]
    meta.ended_at = datetime.now(UTC)
    write_aois(root, events)
    write_json_atomic(root / "meta.json", meta.model_dump(mode="json"))
    return meta
