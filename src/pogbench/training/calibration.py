"""Per-person calibration (stage 7): a separate, declared step that turns a raw prediction into
a calibrated variant. It is fitted only on the participant's calibration block
(``block_role == "calibration"``, usable labels, fixation phases) and those frames are never
scored. The raw trace is kept; the calibrated one gets its own variant name.

Kinds: ``offset`` (shift, 2 parameters), ``affine`` (6), ``quadratic`` (12, needs ≥ 6 points).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pogbench.contracts.trace import usable_label_mask
from pogbench.evaluation.metrics.cv import nearest_index
from pogbench.viewer.quickgaze import FIX_PHASES

KINDS = ("offset", "affine", "quadratic")


def _design(xy: np.ndarray, kind: str) -> np.ndarray:
    x, y = xy[:, 0], xy[:, 1]
    one = np.ones(len(xy))
    if kind == "affine":
        return np.column_stack([one, x, y])
    if kind == "quadratic":
        return np.column_stack([one, x, y, x * y, x**2, y**2])
    raise ValueError(f"unknown calibration kind {kind!r}; choose from {KINDS}")


def fit_calibration(pred_xy: np.ndarray, target_xy: np.ndarray, kind: str, ridge: float = 1e-6) -> dict[str, Any]:
    pred_xy, target_xy = np.asarray(pred_xy, np.float64), np.asarray(target_xy, np.float64)
    if kind == "offset":
        return {"kind": kind, "offset": (target_xy - pred_xy).mean(axis=0).tolist()}
    # fit in screen-normalised units so the ridge term means the same at any resolution
    scale = np.maximum(np.abs(np.concatenate([pred_xy, target_xy])).max(axis=0), 1.0)
    A = _design(pred_xy / scale, kind)
    reg = ridge * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    coef = np.linalg.solve(A.T @ A + reg, A.T @ (target_xy / scale))
    return {"kind": kind, "scale": scale.tolist(), "coef": coef.tolist()}


def apply_calibration(pred_xy: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    pred_xy = np.asarray(pred_xy, np.float64)
    if params["kind"] == "offset":
        return pred_xy + np.asarray(params["offset"])
    scale = np.asarray(params["scale"])
    return _design(pred_xy / scale, params["kind"]) @ np.asarray(params["coef"]) * scale


def calibrate(prediction: pd.DataFrame, labels: pd.DataFrame, kind: str = "affine",
              min_frames: int = 25, max_dt_ms: float = 20.0) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """(calibrated trace, details); trace is None with a ``reason`` when it cannot be fitted."""
    usable = usable_label_mask(labels)
    role = labels.get("block_role", pd.Series("", index=labels.index)).fillna("").to_numpy(object)
    phase = labels["phase"].fillna("").to_numpy(object)
    calib = labels.loc[usable & (role == "calibration") & np.isin(phase, FIX_PHASES), ["t_ms", "target_x_px", "target_y_px"]]
    ok = prediction[prediction["status"] == "ok"].sort_values("t_ms")
    # each calibration frame takes the nearest prediction sample within max_dt_ms (a saved
    # trace on its own clock still calibrates; an exact-time join would find nothing)
    calib = calib.sort_values("t_ms")
    j = nearest_index(calib["t_ms"].to_numpy(np.float64), ok["t_ms"].to_numpy(np.float64), max_dt_ms)
    hit = j >= 0
    both = calib[hit].assign(x_px=ok["x_px"].to_numpy(np.float64)[j[hit]], y_px=ok["y_px"].to_numpy(np.float64)[j[hit]])
    both = both[np.isfinite(both["x_px"]) & np.isfinite(both["y_px"])]
    points = len(both[["target_x_px", "target_y_px"]].drop_duplicates())
    need_points = {"offset": 1, "affine": 3, "quadratic": 6}[kind]
    if len(both) < min_frames or points < need_points:
        return None, {"kind": kind, "reason": f"{len(both)} calibration frames on {points} points "
                                              f"(need {min_frames} frames on {need_points} points)"}
    params = fit_calibration(both[["x_px", "y_px"]].to_numpy(), both[["target_x_px", "target_y_px"]].to_numpy(), kind)
    out = prediction.copy()
    good = out["status"] == "ok"
    out.loc[good, ["x_px", "y_px"]] = apply_calibration(out.loc[good, ["x_px", "y_px"]].to_numpy(), params)
    return out, {**params, "fit_on": "this participant's calibration block", "frames": int(len(both)), "points": points}
