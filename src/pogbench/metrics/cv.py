"""Spatial (CV) metrics of a prediction against a point-target reference (stage 8).

Scored only on *usable* reference samples (settled target, face, no blink, attention probe
not failed) and never on the calibration block a personal calibration was fitted on; that
block is reported separately as an in-sample fit. Errors are in CSS px, screen mm and degrees
of visual angle (from the per-frame iris distance). Following Holmqvist et al. (2012), error
is split into accuracy (mean offset), precision (RMS sample-to-sample during fixations),
data loss and, on pursuit, lag. Angular errors use the screen geometry; they inherit any
error in the camera intrinsics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pogbench.analysis.alignment import estimate_lag_ms
from pogbench.metrics.psycho import OK, UNAVAILABLE
from pogbench.metrics.settings import SpatialSettings

FIXATION_PHASES = ("fixation", "saccade_target", "saccade_center", "head_motion")


def nearest_index(t_ref: np.ndarray, t_pred: np.ndarray, max_dt_ms: float) -> np.ndarray:
    """For each reference time, the index of the nearest prediction sample (both sorted), or -1
    when none lies within ``max_dt_ms``."""
    tr, tp = np.asarray(t_ref, np.float64), np.asarray(t_pred, np.float64)
    if len(tp) == 0:
        return np.full(len(tr), -1)
    after = np.searchsorted(tp, tr)
    lo, hi = np.clip(after - 1, 0, len(tp) - 1), np.clip(after, 0, len(tp) - 1)
    j = np.where(np.abs(tp[lo] - tr) <= np.abs(tp[hi] - tr), lo, hi)
    return np.where(np.abs(tp[j] - tr) <= max_dt_ms, j, -1)


def pair_samples(reference: pd.DataFrame, prediction: pd.DataFrame, max_dt_ms: float) -> pd.DataFrame:
    """For every reference sample, the nearest prediction sample within ``max_dt_ms``."""
    ref = reference.sort_values("t_ms").reset_index(drop=True)
    pred = prediction.sort_values("t_ms").reset_index(drop=True)
    tr = ref["t_ms"].to_numpy(np.float64)
    out = pd.DataFrame({"t_ms": tr, "ref_x": ref["x_px"].to_numpy(), "ref_y": ref["y_px"].to_numpy()})
    j = nearest_index(tr, pred["t_ms"].to_numpy(np.float64), max_dt_ms)
    near, jj = j >= 0, np.clip(j, 0, None)
    if len(pred) == 0:
        out["pred_x"] = out["pred_y"] = np.nan
        out["pred_status"] = "no_data"
        return out
    out["pred_x"] = np.where(near, pred["x_px"].to_numpy(np.float64)[jj], np.nan)
    out["pred_y"] = np.where(near, pred["y_px"].to_numpy(np.float64)[jj], np.nan)
    out["pred_status"] = np.where(near, pred["status"].astype(str).to_numpy()[jj], "no_data")
    return out


def _row(scope: str, metric: str, value: float | None, unit: str, n: int,
         outcome: str = OK, reason: str = "") -> dict[str, Any]:
    return {"scope": scope, "metric": metric, "value": value, "unit": unit, "n": n,
            "outcome": outcome, "reason": reason}


def _scope_rows(scope: str, df: pd.DataFrame, px_per_mm: float, settings: SpatialSettings) -> list[dict[str, Any]]:
    n = len(df)
    if n < settings.min_frames:
        return [_row(scope, "error_deg_median", None, "deg", n, UNAVAILABLE,
                     f"only {n} usable reference frames (need {settings.min_frames})")]
    ok = (df["pred_status"] == "ok") & df["pred_x"].notna() & df["pred_y"].notna()
    rows = [_row(scope, "frames", float(n), "count", n),
            _row(scope, "data_loss", float(1 - ok.mean()), "fraction", n)]
    d = df[ok]
    if len(d) < settings.min_frames:
        rows.append(_row(scope, "error_deg_median", None, "deg", len(d), UNAVAILABLE,
                         f"the model produced only {len(d)} usable predictions here"))
        return rows
    dx, dy = (d["pred_x"] - d["ref_x"]).to_numpy(), (d["pred_y"] - d["ref_y"]).to_numpy()
    err_px = np.hypot(dx, dy)
    err_mm = err_px / px_per_mm
    dist = d["distance_mm"].to_numpy(np.float64)
    err_deg = np.degrees(np.arctan2(err_mm, dist))
    m = len(d)
    rows += [
        _row(scope, "error_px_median", float(np.median(err_px)), "px", m),
        _row(scope, "error_px_mean", float(np.mean(err_px)), "px", m),
        _row(scope, "error_mm_median", float(np.median(err_mm)), "mm", m),
        _row(scope, "error_deg_median", float(np.nanmedian(err_deg)), "deg", m),
        _row(scope, "accuracy_deg", float(np.nanmean(err_deg)), "deg", m),
        _row(scope, "bias_x_px", float(np.mean(dx)), "px", m),
        _row(scope, "bias_y_px", float(np.mean(dy)), "px", m),
    ]
    fix = d[d["phase"].isin(FIXATION_PHASES)]
    s2s = []
    for _, seg in fix.groupby(["block", "trial", "segment"], dropna=False):
        if len(seg) < 3:
            continue
        step_mm = np.hypot(np.diff(seg["pred_x"].to_numpy()), np.diff(seg["pred_y"].to_numpy())) / px_per_mm
        s2s.append(np.degrees(np.arctan2(step_mm, seg["distance_mm"].to_numpy(np.float64)[1:])))
    if s2s:
        allv = np.concatenate(s2s)
        rows.append(_row(scope, "precision_rms_s2s_deg", float(np.sqrt(np.nanmean(allv**2))), "deg", len(allv)))
    return rows


def spatial_measures(
    reference: pd.DataFrame,
    prediction: pd.DataFrame,
    labels: pd.DataFrame,
    px_per_mm: float,
    fallback_distance_mm: float,
    settings: SpatialSettings,
) -> list[dict[str, Any]]:
    """Rows of (scope, metric, value, unit, n, outcome, reason) for one prediction trace."""
    ref = reference[(reference["status"] == "ok") & reference["x_px"].notna() & reference["y_px"].notna()]
    if ref.empty:
        return [_row("evaluation", "error_deg_median", None, "deg", 0, UNAVAILABLE,
                     "the reference has no usable point-target samples")]
    cols = ["t_ms", "block", "trial", "segment", "phase", "block_role", "block_name", "distance_mm"]
    lab = labels[[c for c in cols if c in labels.columns]].copy()
    if "distance_mm" not in lab:
        lab["distance_mm"] = np.nan
    lab["distance_mm"] = lab["distance_mm"].fillna(fallback_distance_mm)
    pairs = pair_samples(ref, prediction, settings.max_pair_dt_ms).merge(lab, on="t_ms", how="left")
    pairs["block_role"] = pairs["block_role"].fillna("")
    calib = pairs["block_role"] == "calibration"

    rows = _scope_rows("evaluation", pairs[~calib], px_per_mm, settings)
    for name, part in pairs[~calib].groupby("block_name", dropna=True):
        rows += _scope_rows(f"block:{name}", part, px_per_mm, settings)
    if calib.any():
        rows += _scope_rows("calibration (in-sample fit)", pairs[calib], px_per_mm, settings)

    pursuit = pairs[~calib & (pairs["phase"] == "pursuit")]
    if len(pursuit) >= settings.min_frames:
        pred_ok = prediction[prediction["status"] == "ok"]
        lag = estimate_lag_ms(pursuit["t_ms"].to_numpy(), pursuit[["ref_x", "ref_y"]].to_numpy(),
                              pred_ok["t_ms"].to_numpy(), pred_ok[["x_px", "y_px"]].to_numpy(),
                              max_lag_ms=settings.pursuit_lag_max_ms)
        if lag is None:
            rows.append(_row("pursuit", "lag_ms", None, "ms", len(pursuit), UNAVAILABLE,
                             "pursuit too short or too gappy to estimate a lag"))
        else:
            rows.append(_row("pursuit", "lag_ms", lag["lag_ms"], "ms", lag["n"]))
            rows.append(_row("pursuit", "lag_peak_r", lag["r"], "r", lag["n"]))
    rows += onset_lag_rows(labels, prediction, settings)
    return rows


def onset_lag_rows(labels: pd.DataFrame, prediction: pd.DataFrame, settings: SpatialSettings) -> list[dict[str, Any]]:
    """Lag from the dot onsets (contract 1.1 has static dots only, no pursuit).

    The displayed-dot trajectory — every frame with a dot on screen outside the calibration
    block, settled or not, so the jumps are included — is cross-correlated with the prediction.
    The lag is how long after each jump the prediction arrives: the person's own saccade
    latency plus display, camera and model delays. A descriptive measure: displayed dots say
    when a dot appeared, not when the eyes moved.
    """
    need = {"t_ms", "target_x_px", "target_y_px", "phase"}
    if not need <= set(labels.columns):
        return []
    role = labels["block_role"].fillna("") if "block_role" in labels else pd.Series("", index=labels.index)
    shown = labels[labels["target_x_px"].notna() & labels["target_y_px"].notna()
                   & labels["phase"].isin(FIXATION_PHASES) & (role != "calibration")]
    if len(shown) < settings.min_frames or len(shown[["target_x_px", "target_y_px"]].drop_duplicates()) < 2:
        return []
    pred_ok = prediction[prediction["status"] == "ok"]
    lag = estimate_lag_ms(shown["t_ms"].to_numpy(), shown[["target_x_px", "target_y_px"]].to_numpy(),
                          pred_ok["t_ms"].to_numpy(), pred_ok[["x_px", "y_px"]].to_numpy(),
                          max_lag_ms=settings.pursuit_lag_max_ms)
    if lag is None:
        return [_row("dot onsets", "onset_lag_ms", None, "ms", len(shown), UNAVAILABLE,
                     "too few dot jumps with predictions to estimate a lag")]
    return [_row("dot onsets", "onset_lag_ms", lag["lag_ms"], "ms", lag["n"]),
            _row("dot onsets", "onset_lag_peak_r", lag["r"], "r", lag["n"])]
