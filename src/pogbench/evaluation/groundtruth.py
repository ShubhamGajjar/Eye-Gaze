"""Reference traces (stage 7): displayed targets, hand coding, a reference tracker or exact
synthetic answers. Each is tagged with its reference type and the claim it supports, and
different sources are never pooled into one reference.

Hand coding (proposed addition to the data contract) lives in ``annotations.csv`` next to the
session, one row per coded interval::

    t_start_ms, t_end_ms, code, coder_id

``code`` is an AOI id, ``away`` (looking off screen) or ``uncertain`` (coder could not tell).
Uncertain and uncoded time stay unknown; they are never guessed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pogbench.contracts.trace import CLAIMS, TraceInfo, read_trace, target_trace, validate_trace

ANNOTATION_COLUMNS = ["t_start_ms", "t_end_ms", "code", "coder_id"]


def from_labels(labels: pd.DataFrame, session_id: str, participant_id: str) -> tuple[pd.DataFrame, TraceInfo]:
    """Displayed targets from ``labels.parquet``: a reference for *intended* looking only."""
    period = float(np.median(np.diff(labels["t_ms"]))) if len(labels) > 1 else None
    info = TraceInfo(
        source="target", kind="reference", reference_type="displayed_target",
        claim=CLAIMS["displayed_target"], session_id=session_id, participant_id=participant_id,
        nominal_period_ms=period,
        notes=["usable = settled window, face found, no blink (1.0 sessions: attention probe not failed)"],
    )
    return target_trace(labels), info


def read_annotations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"code": "str", "coder_id": "str"})
    missing = [c for c in ANNOTATION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name} is missing columns {missing}")
    bad = df["t_end_ms"] <= df["t_start_ms"]
    if bad.any():
        raise ValueError(f"{Path(path).name}: {int(bad.sum())} intervals end before they start "
                         f"(first at row {int(np.argmax(bad.to_numpy()))})")
    return df


def from_annotations(
    annotations: pd.DataFrame,
    sample_t_ms: np.ndarray,
    session_id: str,
    participant_id: str,
    coder: str | None = None,
) -> tuple[pd.DataFrame, TraceInfo]:
    """Hand coding sampled at the camera frame times. One coder per reference trace.

    A file whose ``coder_id`` is blank everywhere is one unnamed coder; a file that names some
    coders and leaves other rows blank is refused (those rows could belong to anyone)."""
    ids = annotations["coder_id"].astype("string").str.strip()
    blank = (ids.isna() | (ids == "")).to_numpy(bool)
    if blank.all():
        ids = pd.Series("unnamed", index=annotations.index, dtype="string")
    elif blank.any():
        raise ValueError(f"{int(blank.sum())} annotation row(s) have no coder_id while others do; "
                         "give every row its coder")
    coders = sorted(set(ids))
    if coder is None:
        if len(coders) > 1:
            raise ValueError(f"annotations have several coders {coders}; pick one (never pooled)")
        coder = coders[0] if coders else "unnamed"
    elif coder not in coders:
        raise ValueError(f"no annotations by coder {coder!r} (coders in the file: {coders})")
    rows = annotations[(ids == coder).to_numpy(bool)].sort_values("t_start_ms")
    starts, ends = rows["t_start_ms"].to_numpy(np.float64), rows["t_end_ms"].to_numpy(np.float64)
    if len(starts) > 1 and (starts[1:] < ends[:-1]).any():
        raise ValueError(f"coder {coder!r} has overlapping intervals")
    codes = rows["code"].fillna("uncertain").astype(str).to_numpy()

    t = np.asarray(sample_t_ms, dtype=np.float64)
    j = np.searchsorted(starts, t, side="right") - 1
    inside = (j >= 0) & (t < ends[np.clip(j, 0, max(len(ends) - 1, 0))]) if len(ends) else np.zeros(len(t), bool)
    code = np.where(inside, codes[np.clip(j, 0, max(len(codes) - 1, 0))] if len(codes) else "", "")
    status = np.where(~inside, "no_data", np.where(code == "uncertain", "uncertain", "ok"))
    df = pd.DataFrame({
        "t_ms": t, "x_px": np.nan, "y_px": np.nan, "status": status, "valid": status == "ok",
        "confidence": np.nan, "label": np.where(status == "ok", code, ""), "source": "hand_coded",
    })
    validate_trace(df)
    period = float(np.median(np.diff(t))) if len(t) > 1 else None
    info = TraceInfo(
        source="hand_coded", kind="reference", reference_type="human_coding",
        claim=CLAIMS["human_coding"], session_id=session_id, participant_id=participant_id,
        nominal_period_ms=period, notes=[f"coder {coder}", "uncertain and uncoded time kept unknown"],
    )
    return df, info


def from_trace_file(path: Path) -> tuple[pd.DataFrame, TraceInfo]:
    """A reference saved as a trace file (synthetic answers, a reference tracker)."""
    df, info = read_trace(path)
    if info.kind != "reference" or info.reference_type is None:
        raise ValueError(f"{Path(path).name} is not a reference trace (kind={info.kind!r})")
    if info.claim is None:
        info = info.model_copy(update={"claim": CLAIMS[info.reference_type]})
    return df, info
