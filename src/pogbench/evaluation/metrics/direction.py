"""Directional agreement (stage 8): does the gaze land in the right part of the screen?

Every frame gets a direction class — the ``left``, ``centre`` or ``right`` third of the stimulus
area, or ``off-screen`` — once for the reference and once for the prediction. ``grid="tiles"``
also cuts the screen into thirds by height, giving nine tiles (``top-left`` … ``bottom-right``):
the same measures, with the tile that holds the dot's centre as the reference class. Predictions have
one more class, ``no prediction`` (model failure, blink, lost face, dropped frame), so failures
are counted, never dropped. This is the coarse code psychologists hand-code from video (left /
right / away), and agreement is reported the way inter-coder reliability is: a frame-by-frame
confusion matrix, accuracy and Cohen's κ. A demonstration definition until workstream B
finalises it (docs/metric_spec.md).

Scope: usable reference frames, outside the calibration block when block roles are known —
the same frames the spatial errors use.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pogbench.evaluation.events import Trial
from pogbench.evaluation.metrics.cv import nearest_index

LEFT, CENTRE, RIGHT, OFFSCREEN, NO_PREDICTION = "left", "centre", "right", "off-screen", "no prediction"
COLUMNS = (LEFT, CENTRE, RIGHT)
ROWS = ("top", "middle", "bottom")
TILES = tuple(f"{r}-{c}" for r in ROWS for c in COLUMNS)  # row by row, top-left first
GRIDS = {"thirds": COLUMNS, "tiles": TILES}


def reference_classes(grid: str = "thirds") -> tuple[str, ...]:
    if grid not in GRIDS:
        raise ValueError(f"grid must be one of {tuple(GRIDS)}, got {grid!r}")
    return (*GRIDS[grid], OFFSCREEN)


def predicted_classes(grid: str = "thirds") -> tuple[str, ...]:
    return (*reference_classes(grid), NO_PREDICTION)


REFERENCE_CLASSES = reference_classes("thirds")
PREDICTED_CLASSES = predicted_classes("thirds")


def direction_class(x: np.ndarray, y: np.ndarray, width: float, height: float, grid: str = "thirds") -> np.ndarray:
    """Screen thirds by x (``thirds``), or by x and y (``tiles``); off-screen outside
    [0, width) × [0, height). A point on a line belongs to the third right of / below it.
    NaN → off-screen too, so callers decide first whether a sample has a position at all."""
    names = np.array(reference_classes(grid)[:-1], dtype=object)
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    on = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    column = (x >= width / 3).astype(int) + (x >= 2 * width / 3)
    row = (y >= height / 3).astype(int) + (y >= 2 * height / 3) if grid == "tiles" else np.zeros(len(x), int)
    out = np.full(len(x), OFFSCREEN, dtype=object)
    out[on] = names[3 * row[on] + column[on]]
    return out


def near_boundary(x: np.ndarray, y: np.ndarray, width: float, height: float, margin: float,
                  grid: str = "thirds") -> np.ndarray:
    """Points closer than ``margin`` (fraction of the width, or of the height for the lines
    across) to a line between classes, where one pixel of error flips the class. NaN → False."""
    xn = np.asarray(x, np.float64) / width
    near = (np.abs(xn - 1 / 3) < margin) | (np.abs(xn - 2 / 3) < margin)
    if grid == "tiles":
        yn = np.asarray(y, np.float64) / height
        near |= (np.abs(yn - 1 / 3) < margin) | (np.abs(yn - 2 / 3) < margin)
    return near


def classify_trace(trace: pd.DataFrame, trials: Sequence[Trial], width: float, height: float,
                   grid: str = "thirds") -> np.ndarray:
    """One class per sample, or None where the sample says nothing about direction (not ``ok``,
    or a label that names no AOI of the trial it falls in)."""
    n = len(trace)
    out = np.full(n, None, dtype=object)
    status = trace["status"].astype(str).to_numpy()
    label = trace["label"].fillna("").astype(str).to_numpy() if "label" in trace else np.full(n, "")
    x = trace["x_px"].to_numpy(np.float64) if "x_px" in trace else np.full(n, np.nan)
    y = trace["y_px"].to_numpy(np.float64) if "y_px" in trace else np.full(n, np.nan)
    ok = status == "ok"
    labelled = ok & (label != "")
    out[labelled & (label == "away")] = OFFSCREEN
    named = np.where(labelled & (label != "away"))[0]
    if len(named):
        t = trace["t_ms"].to_numpy(np.float64)
        for i in named:  # AOI label → the class of that AOI's centre in the trial it falls in
            trial = next((tr for tr in trials if tr.t_start_ms <= t[i] < tr.t_end_ms), None)
            aoi = next((a for a in trial.aois if a.aoi_id == label[i]), None) if trial else None
            if aoi is not None:
                out[i] = direction_class([(aoi.x0 + aoi.x1) / 2], [(aoi.y0 + aoi.y1) / 2], width, height, grid)[0]
    positioned = ok & ~labelled & np.isfinite(x) & np.isfinite(y)
    out[positioned] = direction_class(x[positioned], y[positioned], width, height, grid)
    return out


def stats_from_counts(matrix: dict[str, dict[str, int]], grid: str = "thirds") -> dict[str, Any]:
    """Accuracy, κ, recall and precision from a confusion matrix (reference → predicted → count)."""
    classes = reference_classes(grid)
    n = sum(sum(row.values()) for row in matrix.values())
    correct = sum(matrix[c].get(c, 0) for c in classes if c in matrix)
    lost = sum(row.get(NO_PREDICTION, 0) for row in matrix.values())
    predicted = n - lost
    row_tot = {c: sum(v for p, v in matrix.get(c, {}).items() if p != NO_PREDICTION) for c in classes}
    col_tot = {c: sum(matrix.get(r, {}).get(c, 0) for r in classes) for c in classes}
    kappa = None
    if predicted >= 2:
        po = correct / predicted
        pe = sum(row_tot[c] * col_tot[c] for c in classes) / predicted**2
        kappa = 1.0 if pe == 1.0 else (po - pe) / (1 - pe)
    return {
        "frames": int(n),
        "accuracy": correct / n if n else None,  # no prediction counts as wrong
        "accuracy_predicted": correct / predicted if predicted else None,
        "no_prediction_rate": lost / n if n else None,
        "kappa": kappa,
        "recall": {c: (matrix[c][c] / sum(matrix[c].values())) if c in matrix and sum(matrix[c].values()) else None
                   for c in classes},
        "precision": {c: (matrix.get(c, {}).get(c, 0) / col_tot[c]) if col_tot[c] else None for c in classes},
    }


def add_counts(a: dict[str, dict[str, int]], b: dict[str, dict[str, int]],
               grid: str = "thirds") -> dict[str, dict[str, int]]:
    return {r: {p: a.get(r, {}).get(p, 0) + b.get(r, {}).get(p, 0) for p in predicted_classes(grid)}
            for r in reference_classes(grid)}


def direction_measures(
    reference: pd.DataFrame,
    prediction: pd.DataFrame,
    labels: pd.DataFrame | None,
    trials: Sequence[Trial],
    width: float,
    height: float,
    max_pair_dt_ms: float,
    boundary_margin: float = 0.0,
    grid: str = "thirds",
) -> dict[str, Any]:
    """Confusion matrix and statistics for one prediction against one reference."""
    ref = reference.sort_values("t_ms").reset_index(drop=True)
    ref_cls = classify_trace(ref, trials, width, height, grid)
    keep = ref_cls != None  # noqa: E711  (object array: None = the reference says nothing here)
    notes = []
    if labels is not None and "block_role" in labels:
        # the block role of the camera frame nearest each reference sample (not an exact-time
        # join, which would score the calibration block of a reference on its own clock)
        lab = labels.sort_values("t_ms")
        j = nearest_index(ref["t_ms"].to_numpy(np.float64), lab["t_ms"].to_numpy(np.float64), max_pair_dt_ms)
        role = lab["block_role"].fillna("").to_numpy(object)[np.clip(j, 0, None)] if len(lab) else np.full(len(ref), "")
        unmatched = (j < 0) & keep
        if unmatched.any():
            notes.append(f"{int(unmatched.sum())} reference frames have no camera frame within "
                         f"{max_pair_dt_ms:g} ms (block role unknown): not scored")
        keep &= (j >= 0) & (role != "calibration")
    else:
        notes.append("no block roles available: every reference frame is scored")
    if boundary_margin > 0:
        keep &= ~near_boundary(ref["x_px"].to_numpy(np.float64), ref["y_px"].to_numpy(np.float64),
                               width, height, boundary_margin, grid)
    scored = ref[keep]
    if scored.empty:
        return {"frames": 0, "outcome": "unavailable", "reason": "the reference has no usable frames with a direction"}

    pred = prediction.sort_values("t_ms").reset_index(drop=True)
    pred_cls = classify_trace(pred, trials, width, height, grid)
    j = nearest_index(scored["t_ms"].to_numpy(np.float64), pred["t_ms"].to_numpy(np.float64), max_pair_dt_ms)
    got = np.full(len(scored), NO_PREDICTION, dtype=object)
    hit = j >= 0
    got[hit] = pred_cls[j[hit]]
    got[pd.isna(got)] = NO_PREDICTION  # matched a sample that says nothing (blink, lost face, error)
    want = ref_cls[keep]
    matrix = {r: {p: int(np.sum((want == r) & (got == p))) for p in predicted_classes(grid)}
              for r in reference_classes(grid)}
    return {"outcome": "ok", "reason": "", "grid": grid, "matrix": matrix, "notes": notes,
            **stats_from_counts(matrix, grid)}
