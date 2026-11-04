"""Gaze-trace contract: the seam between the expensive front half and the metric back half.

A trace is a Parquet table, one row per sample, from *one* source (never pooled):

=============  ========  ==========================================================
column         type      meaning
=============  ========  ==========================================================
t_ms           float64   sample time on the session clock (same clock as frames.csv)
x_px, y_px     float64   point of gaze in CSS px of the stimulus area (NaN if lost)
valid          bool      False for lost tracking, blinks, model failure
confidence     float32   0–1, model- or coder-provided; 1.0 if unknown
source         str       ``target`` | ``hand_coded`` | ``tracker:<name>`` | ``model:<name>``
=============  ========  ==========================================================

Owner: workstream C (pipeline). The dataset workstream produces ``source="target"`` traces
from ``labels.parquet`` via :func:`target_trace`.
"""

from __future__ import annotations

import pandas as pd

TRACE_COLUMNS = ["t_ms", "x_px", "y_px", "valid", "confidence", "source"]


def validate_trace(df: pd.DataFrame) -> None:
    missing = [c for c in TRACE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"gaze trace is missing columns: {missing}")
    if df["source"].nunique() > 1:
        raise ValueError("a gaze trace must come from exactly one source")
    if not df["t_ms"].is_monotonic_increasing:
        raise ValueError("gaze trace t_ms must be increasing")


def target_trace(labels: pd.DataFrame) -> pd.DataFrame:
    """Ground-truth trace from the on-screen target, valid only in settled windows."""
    out = pd.DataFrame(
        {
            "t_ms": labels["t_ms"].astype("float64"),
            "x_px": labels["target_x_px"].astype("float64"),
            "y_px": labels["target_y_px"].astype("float64"),
            "valid": labels["label_valid"].astype(bool),
            "confidence": 1.0,
            "source": "target",
        }
    )
    validate_trace(out)
    return out
