"""A deliberately simple per-session gaze estimate, for *checking* recordings — not a model.

Features: where each iris sits between its eye corners (along and across the corner axis)
and head yaw/pitch. A ridge regression maps them to the target position, fitted on the
calibration block and scored on frames it was not fitted on (the validation block, else
the other fixation blocks).

Deliberately left out: the face's position in the image and squared iris terms. During a
calibration block the head barely moves, so face position varies by a few pixels; after
standardising, a small posture shift later in the session became a many-SD jump and moved
every estimate ~80 mm (seen in a real session). Squared terms extrapolate badly beyond the
nine calibration points. If the estimate follows the target, the frames, timestamps and labels of the session
agree with each other; if it does not, something is off (participant not looking, label
lag, a bad block).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# (outer corner, inner corner, iris centre) — "r" is the participant's own right eye.
EYES = {"r": (33, 133, 468), "l": (263, 362, 473)}
FIX_PHASES = ("fixation", "saccade_center", "saccade_target", "head_motion")


def iris_offsets(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """(N, 478, 3) normalized landmarks → (N, 4) [u_r, v_r, u_l, v_l].

    u: iris centre position along the outer→inner corner axis (0 = outer, 1 = inner).
    v: offset perpendicular to that axis, in eye widths (positive = down in the image).
    """
    p = landmarks[..., :2].astype(np.float64) * [width, height]
    cols = []
    for outer, inner, centre in EYES.values():
        o, i, c = p[:, outer], p[:, inner], p[:, centre]
        axis = i - o
        length = np.linalg.norm(axis, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            ex = axis / length
            ey = np.stack([-ex[:, 1], ex[:, 0]], axis=1)
            ey *= np.where(ey[:, 1:2] < 0, -1.0, 1.0)  # make "across" point down for both eyes
            u = np.sum((c - o) * ex, axis=1) / length[:, 0]
            v = np.sum((c - (o + i) / 2) * ey, axis=1) / length[:, 0]
        cols += [u, v]
    return np.stack(cols, axis=1)


def _features(df: pd.DataFrame, landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """[u_r, v_r, u_l, v_l, head_yaw_deg, head_pitch_deg] per frame."""
    iris = iris_offsets(landmarks, width, height)
    head = np.column_stack([
        df.get("head_yaw_deg", pd.Series(np.nan, index=df.index)).to_numpy(np.float64),
        df.get("head_pitch_deg", pd.Series(np.nan, index=df.index)).to_numpy(np.float64),
    ])
    return np.column_stack([iris, head])


def fit_quick_gaze(
    df: pd.DataFrame, landmarks: np.ndarray, width: int, height: int,
    screen_mm: tuple[float, float], ridge: float = 1.0,
) -> dict[str, Any] | None:
    """Returns {"est_x_norm", "est_y_norm" (arrays, NaN without a face), "fit": summary}."""
    if len(df) != len(landmarks) or "face_found" not in df:
        return None
    X = _features(df, landmarks, width, height)
    face = df["face_found"].fillna(False).to_numpy(bool)
    blink = df.get("blink", pd.Series(False, index=df.index)).fillna(False).to_numpy(bool)
    ok = face & ~blink & np.isfinite(X).all(axis=1)
    valid = ok & df["label_valid"].fillna(False).to_numpy(bool)
    phase = df["phase"].fillna("").to_numpy(object)
    role = df.get("block_role", pd.Series(None, index=df.index)).fillna("").to_numpy(object)

    train = valid & np.isin(phase, FIX_PHASES) & (role == "calibration")
    scope = "calibration block"
    if train.sum() < 25:
        train, scope = valid & np.isin(phase, FIX_PHASES), "all fixations (no calibration block)"
    if train.sum() < 15:
        return None

    mu = X[train].mean(axis=0)
    sd = X[train].std(axis=0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    Y = df[["target_x_norm", "target_y_norm"]].to_numpy(np.float64)
    A = Z[train]
    reg = ridge * np.eye(A.shape[1])
    reg[0, 0] = 0.0  # never shrink the intercept
    beta = np.linalg.solve(A.T @ A + reg, A.T @ Y[train])

    pred = np.full((len(X), 2), np.nan)
    pred[ok] = np.clip(Z[ok] @ beta, -0.25, 1.25)

    test = valid & (role == "validation")
    test_scope = "validation block"
    if test.sum() < 10:
        test = valid & np.isin(phase, FIX_PHASES) & ~train
        test_scope = "other fixation blocks (no validation block)"
    if test.sum() < 10:
        test, test_scope = train, "training frames (in-sample, optimistic)"
    err_mm = np.hypot((pred[test, 0] - Y[test, 0]) * screen_mm[0], (pred[test, 1] - Y[test, 1]) * screen_mm[1])
    dist = df.get("distance_mm", pd.Series(np.nan, index=df.index)).to_numpy(np.float64)[test]
    err_deg = np.degrees(np.arctan2(err_mm, dist))
    return {
        "est_x_norm": pred[:, 0],
        "est_y_norm": pred[:, 1],
        "fit": {
            "method": "ridge regression on iris position + head yaw/pitch",
            "trained_on": scope,
            "train_frames": int(train.sum()),
            "scored_on": test_scope,
            "test_frames": int(test.sum()),
            "median_error_mm": float(np.nanmedian(err_mm)) if len(err_mm) else None,
            "median_error_deg": float(np.nanmedian(err_deg)) if np.isfinite(err_deg).any() else None,
        },
    }
