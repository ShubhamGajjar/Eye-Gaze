"""Gaze-trace contract: the seam between the expensive front half and the metric back half.

A trace is a table (Parquet or CSV), one row per sample, from *one* source (never pooled):

=============  ========  ==========================================================
column         type      meaning
=============  ========  ==========================================================
t_ms           float64   sample time on the session clock (same clock as frames.csv)
x_px, y_px     float64   point of gaze in CSS px of the stimulus area (NaN unless ``ok``)
status         str       ``ok`` | ``blink`` | ``no_face`` | ``low_quality`` | ``uncertain``
                         | ``error`` | ``no_data`` — everything but ``ok`` is unknown time
valid          bool      ``status == "ok"`` (kept for older readers)
confidence     float64   0–1 with the meaning stated in the sidecar; NaN when not given
label          str       optional AOI id or ``away`` for category traces (hand coding,
                         left/right/away models, instructed AOIs); empty otherwise
source         str       ``target`` | ``hand_coded`` | ``tracker:<name>`` | ``model:<name>``
                         | ``synthetic``
=============  ========  ==========================================================

A sidecar ``<trace>.json`` (:class:`TraceInfo`) says what the trace is: for references the
reference type and the claim it supports, for predictions the model, its version, its weights
hash and the participants it was trained or calibrated on.

Owner: workstream C (pipeline). The dataset workstream's ``labels.parquet`` becomes a
``source="target"`` reference via :func:`target_trace`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

STATUS = ("ok", "blink", "no_face", "low_quality", "uncertain", "error", "no_data")
TRACE_COLUMNS = ["t_ms", "x_px", "y_px", "status", "valid", "confidence", "label", "source"]
REQUIRED_COLUMNS = ["t_ms", "source"]

ReferenceType = Literal["displayed_target", "human_coding", "reference_tracker", "synthetic"]

CLAIMS: dict[str, str] = {
    "displayed_target": "agreement with intended looking (assumes the participant looked where "
    "they were asked; says nothing about when the eyes moved)",
    "human_coding": "agreement with observed looking (human coding, frame resolution)",
    "reference_tracker": "agreement with observed looking (reference eye tracker)",
    "synthetic": "software check against exact synthetic answers (not a model validation)",
}


class TraceInfo(BaseModel):
    """Sidecar describing one trace file."""

    model_config = ConfigDict(extra="forbid")

    source: str
    kind: Literal["reference", "prediction"]
    reference_type: ReferenceType | None = None
    claim: str | None = None
    session_id: str | None = None
    participant_id: str | None = None
    variant: str = "raw"
    model: dict[str, Any] = Field(default_factory=dict)
    trained_on: list[str] = Field(
        default_factory=list, description="Participants whose data trained the model; never evaluated on"
    )
    calibrated_on: list[str] = Field(
        default_factory=list,
        description="Participants whose own calibration block fitted a personal calibration (allowed: "
                    "calibration-block frames are never scored)",
    )
    calibration: dict[str, Any] = Field(default_factory=dict)
    confidence_meaning: str | None = None
    nominal_period_ms: float | None = None
    notes: list[str] = Field(default_factory=list)


def reference_type_of(source: str) -> ReferenceType | None:
    """The reference type a ``source`` value stands for; None for model predictions."""
    if source == "target":
        return "displayed_target"
    if source == "hand_coded":
        return "human_coding"
    if source.startswith("tracker:"):
        return "reference_tracker"
    if source == "synthetic":
        return "synthetic"
    return None


def normalize_trace(df: pd.DataFrame) -> pd.DataFrame:
    """Fill optional columns so older traces (``valid`` only) and minimal ones validate."""
    out = df.copy()
    if "status" not in out:
        if "valid" not in out:
            raise ValueError("gaze trace needs a 'status' (or legacy 'valid') column")
        out["status"] = np.where(out["valid"].fillna(False).astype(bool), "ok", "error")
    out["status"] = out["status"].fillna("no_data").astype(str)
    out["valid"] = out["status"] == "ok"
    for col in ("x_px", "y_px", "confidence"):
        out[col] = pd.to_numeric(out[col], errors="coerce") if col in out else np.nan
    out["label"] = out["label"].fillna("").astype(str) if "label" in out else ""
    out["t_ms"] = pd.to_numeric(out["t_ms"], errors="coerce")
    return out[TRACE_COLUMNS + [c for c in out.columns if c not in TRACE_COLUMNS]]


def validate_trace(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"gaze trace is missing columns: {missing}")
    if df["source"].nunique() > 1:
        raise ValueError("a gaze trace must come from exactly one source")
    t = pd.to_numeric(df["t_ms"], errors="coerce")
    if t.isna().any():
        raise ValueError(f"gaze trace has {int(t.isna().sum())} missing or non-numeric t_ms values")
    if not t.is_monotonic_increasing or t.duplicated().any():
        bad = int(np.argmax(np.diff(t.to_numpy()) <= 0)) + 1 if len(t) > 1 else 0
        raise ValueError(f"gaze trace t_ms must be strictly increasing (first problem at row {bad})")
    if "status" in df:
        unknown = sorted(set(df["status"].astype(str)) - set(STATUS))
        if unknown:
            raise ValueError(f"gaze trace has unknown status codes {unknown}; allowed: {list(STATUS)}")
        ok = df["status"] == "ok"
        has_xy = {"x_px", "y_px"} <= set(df.columns)
        has_xy_ok = pd.Series(False, index=df.index)
        if has_xy:
            has_xy_ok = df["x_px"].notna() & df["y_px"].notna()
        has_label = df["label"].fillna("").astype(str) != "" if "label" in df else pd.Series(False, index=df.index)
        empty = ok & ~has_xy_ok & ~has_label
        if empty.any():
            raise ValueError(f"{int(empty.sum())} 'ok' samples have neither coordinates nor a label "
                             f"(first at t_ms={float(df.loc[empty, 't_ms'].iloc[0])})")


def usable_label_mask(labels: pd.DataFrame) -> np.ndarray:
    """The one definition of a usable target label: settled, face found, no blink
    (``label_valid_face``). Contract 1.0 sessions also drop trials whose L/R attention probe
    failed (``attention_ok == False``); 1.1 removed the probe, so the column is absent."""
    valid = labels.get("label_valid_face", labels.get("label_valid", pd.Series(False, index=labels.index)))
    valid = valid.fillna(False).to_numpy(bool)
    return valid & ~_attention_failed(labels)


def _attention_failed(labels: pd.DataFrame) -> np.ndarray:
    """True where the trial's attention probe was answered wrongly (NA = no probe = fine)."""
    if "attention_ok" not in labels:
        return np.zeros(len(labels), bool)
    return ~labels["attention_ok"].astype("boolean").fillna(True).to_numpy(bool)


def target_trace(labels: pd.DataFrame) -> pd.DataFrame:
    """Reference trace of *intended* looking from the on-screen target (``source="target"``).

    Point targets count only in settled windows with a face and no blink (and, in contract 1.0
    sessions, a passed attention probe). In AOI trials the instructed AOI (``aoi_instructed``) becomes the sample's
    ``label``. Everything else is unknown time, with the reason in ``status``.
    """
    n = len(labels)
    point_ok = usable_label_mask(labels)
    face = labels.get("face_found", pd.Series(True, index=labels.index)).fillna(False).to_numpy(bool)
    blink = labels.get("blink", pd.Series(False, index=labels.index)).fillna(False).to_numpy(bool)
    attention_failed = _attention_failed(labels)
    aoi =labels.get("aoi_instructed", pd.Series("", index=labels.index)).fillna("").astype(str).to_numpy()
    aoi_ok = (aoi != "") & face & ~blink & ~attention_failed

    status = np.full(n, "no_data", dtype=object)
    in_window = labels.get("label_valid", pd.Series(False, index=labels.index)).fillna(False).to_numpy(bool) | (aoi != "")
    status[in_window & ~face] = "no_face"
    status[in_window & face & blink] = "blink"
    status[point_ok | aoi_ok] = "ok"

    x = labels["target_x_px"].to_numpy(np.float64).copy()
    y = labels["target_y_px"].to_numpy(np.float64).copy()
    x[~point_ok] = np.nan
    y[~point_ok] = np.nan
    out = pd.DataFrame(
        {
            "t_ms": labels["t_ms"].astype("float64").to_numpy(),
            "x_px": x,
            "y_px": y,
            "status": status.astype(str),
            "valid": status == "ok",
            "confidence": np.nan,
            "label": np.where(aoi_ok, aoi, ""),
            "source": "target",
        }
    )
    validate_trace(out)
    return out


def write_trace(path: Path, df: pd.DataFrame, info: TraceInfo) -> Path:
    """Write a trace (``.parquet`` or ``.csv``) plus its ``.json`` sidecar, atomically."""
    path = Path(path)
    df = normalize_trace(df)
    validate_trace(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".csv":
        df.to_csv(tmp, index=False, lineterminator="\n")
    else:
        df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    side = path.with_suffix(".json")
    side_tmp = side.with_name(side.name + ".tmp")
    side_tmp.write_text(json.dumps(info.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(side_tmp, side)
    return path


def read_trace(path: Path) -> tuple[pd.DataFrame, TraceInfo]:
    """Read a trace and its sidecar. A trace without a sidecar is rejected: nobody could tell
    what it claims."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    side = path.with_suffix(".json")
    if not side.is_file():
        raise ValueError(f"{path.name} has no sidecar {side.name} saying what the trace is")
    df = pd.read_csv(path, dtype={"label": "str", "status": "str", "source": "str"}) if path.suffix == ".csv" \
        else pd.read_parquet(path)
    df = normalize_trace(df)
    validate_trace(df)
    info = TraceInfo.model_validate_json(side.read_text(encoding="utf-8"))
    return df, info
