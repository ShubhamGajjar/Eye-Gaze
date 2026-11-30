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

from pogbench.evaluation.analysis.alignment import estimate_lag_ms
from pogbench.evaluation.metrics.psycho import OK, UNAVAILABLE
from pogbench.evaluation.metrics.settings import SpatialSettings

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
    keys = [c for c in ("block", "trial", "segment") if c in fix]  # labels.parquet has all three
    for _, seg in (fix.groupby(keys, dropna=False) if keys else [(None, fix)]):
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
    # Block roles, phases and distance come from the camera frame nearest each reference
    # sample (never an exact-time join: a reference on its own clock, such as an external
    # tracker, would otherwise lose its scopes and have its calibration block scored).
    lab = lab.sort_values("t_ms").assign(_frame=True)
    pairs = pd.merge_asof(pair_samples(ref, prediction, settings.max_pair_dt_ms), lab, on="t_ms",
                          direction="nearest", tolerance=settings.max_pair_dt_ms)
    matched = pairs["_frame"].eq(True).to_numpy()
    unmatched = int((~matched).sum())
    pairs = pairs[matched].drop(columns="_frame")
    pairs["block_role"] = pairs["block_role"].fillna("") if "block_role" in pairs else ""
    calib = pairs["block_role"] == "calibration"

    rows = _scope_rows("evaluation", pairs[~calib], px_per_mm, settings)
    if unmatched:
        rows.append(_row("evaluation", "unscored_samples", float(unmatched), "count", unmatched, OK,
                         f"reference samples with no camera frame within {settings.max_pair_dt_ms:g} ms: their block "
                         "role is unknown, so they are not scored"))
    for name, part in (pairs[~calib].groupby("block_name", dropna=True) if "block_name" in pairs else []):
        rows += _scope_rows(f"block:{name}", part, px_per_mm, settings)
    if calib.any():
        rows += _scope_rows("calibration (in-sample fit)", pairs[calib], px_per_mm, settings)

    pursuit = pairs[~calib & (pairs["phase"] == "pursuit")]
    if len(pursuit) >= settings.min_frames:
        pred_ok = prediction[prediction["status"] == "ok"]
        lag = estimate_lag_ms(pursuit["t_ms"].to_numpy(), pursuit[["ref_x", "ref_y"]].to_numpy(),
                              pred_ok["t_ms"].to_numpy(), pred_ok[["x_px", "y_px"]].to_numpy(),
                              max_lag_ms=settings.pursuit_lag_max_ms, min_r=settings.lag_min_r)
        if lag is None:
            rows.append(_row("pursuit", "lag_ms", None, "ms", len(pursuit), UNAVAILABLE,
                             "pursuit too short or too gappy to estimate a lag"))
        elif lag["problem"] or _implausible_lag(lag["lag_ms"], settings):
            rows.append(_row("pursuit", "lag_ms", None, "ms", lag["n"], UNAVAILABLE,
                             lag["problem"] or _implausible_lag(lag["lag_ms"], settings)))
        else:
            rows.append(_row("pursuit", "lag_ms", lag["lag_ms"], "ms", lag["n"]))
            rows.append(_row("pursuit", "lag_peak_r", lag["r"], "r", lag["n"]))
    rows += onset_lag_rows(labels, prediction, settings)
    return rows


ONSET_MAX_GAP_MS = 100.0  # a crossing between samples further apart than this cannot be timed


def _implausible_lag(lag_ms: float, settings: SpatialSettings) -> str:
    """Why a lag cannot be a timing measure (empty = plausible). Eyes cannot lead a dot: a
    prediction far ahead of the target means the spatial fit is distorted, not that it is fast."""
    if lag_ms < settings.lag_min_plausible_ms:
        return (f"the prediction runs {-lag_ms:.0f} ms ahead of the target, which eyes cannot do: this reflects a "
                f"distorted spatial fit, not timing (limit {settings.lag_min_plausible_ms:g} ms, a demonstration choice)")
    return ""


def onset_lag_rows(labels: pd.DataFrame, prediction: pd.DataFrame, settings: SpatialSettings) -> list[dict[str, Any]]:
    """Dot-onset lag (contract 1.1 has static dots only, no pursuit): how long after each new
    dot the prediction arrives.

    Every frame with a dot on screen outside the calibration block counts, settled or not. A
    jump happens between the last frame showing the old dot and the first showing the new one
    (half a frame before the latter). For each jump the prediction is projected onto the line
    from the old dot to the new one; the arrival is where it crosses halfway and then stays past
    it for ``onset_stable_samples`` samples, interpolated between the two samples around the
    crossing. The session value is the median over jumps. A jump is left out — never guessed —
    when the crossing falls in a gap, the prediction was already past halfway at the jump, or
    the dot is not reached before the next jump or ``onset_lag_max_ms``. The lag includes the
    person's own saccade latency: displayed dots say when a dot appeared, not when eyes moved.
    """
    need = {"t_ms", "target_x_px", "target_y_px", "phase"}
    if not need <= set(labels.columns):
        return []
    role = labels["block_role"].fillna("") if "block_role" in labels else pd.Series("", index=labels.index)
    shown = labels[labels["target_x_px"].notna() & labels["target_y_px"].notna()
                   & labels["phase"].isin(FIXATION_PHASES) & (role != "calibration")].sort_values("t_ms")
    if len(shown) < settings.min_frames or len(shown[["target_x_px", "target_y_px"]].drop_duplicates()) < 2:
        return []
    t = shown["t_ms"].to_numpy(np.float64)
    xy = shown[["target_x_px", "target_y_px"]].to_numpy(np.float64)
    period = float(np.median(np.diff(t)))
    moved = np.where(np.hypot(*(xy[1:] - xy[:-1]).T) > 1.0)[0] + 1
    jumps = [(t[k] - min(t[k] - t[k - 1], period) / 2, xy[k - 1], xy[k]) for k in moved]
    ok = (prediction["status"] == "ok") & prediction["x_px"].notna() & prediction["y_px"].notna()
    pred = prediction[ok].sort_values("t_ms")
    tp, pp = pred["t_ms"].to_numpy(np.float64), pred[["x_px", "y_px"]].to_numpy(np.float64)

    lags: list[float] = []
    gap = missed = already = 0
    k_need = max(1, int(settings.onset_stable_samples))
    for n, (jump_t, old, new) in enumerate(jumps):
        stop = min(jump_t + settings.onset_lag_max_ms, jumps[n + 1][0] if n + 1 < len(jumps) else np.inf)
        m = (tp >= jump_t - period) & (tp < stop)
        ts, ps = tp[m], pp[m]
        d = new - old
        s = (ps - old) @ d / float(d @ d)  # 0 at the old dot, 1 at the new one
        arrival = None
        for i in range(len(ts) - k_need + 1):
            run_t = ts[i:i + k_need]
            if (s[i:i + k_need] >= 0.5).all() and not (np.diff(run_t) > ONSET_MAX_GAP_MS).any():
                arrival = i
                break
        if arrival is None:
            missed += 1
        elif arrival == 0:  # the first sample is already past halfway: before the jump, or after a gap
            if ts[0] <= jump_t:
                already += 1
            else:
                gap += 1
        elif s[arrival - 1] >= 0.5 or ts[arrival] - ts[arrival - 1] > ONSET_MAX_GAP_MS:
            gap += 1  # the crossing itself is hidden by a gap
        else:
            i0, i1 = arrival - 1, arrival
            cross = ts[i0] + (0.5 - s[i0]) / (s[i1] - s[i0]) * (ts[i1] - ts[i0])
            lags.append(float(cross - jump_t))
    total = len(jumps)
    left_out = (f"{gap} with a gap in the prediction at the crossing, {missed} not reached in time, "
                f"{already} already past halfway at the jump")
    if len(lags) < settings.onset_min_jumps:
        return [_row("dot onsets", "onset_lag_ms", None, "ms", total, UNAVAILABLE,
                     f"only {len(lags)} of {total} dot jumps could be timed (need {settings.onset_min_jumps}): {left_out}")]
    arr = np.asarray(lags)
    implausible = _implausible_lag(float(np.median(arr)), settings)
    if implausible:
        return [_row("dot onsets", "onset_lag_ms", None, "ms", len(arr), UNAVAILABLE, implausible)]
    q75, q25 = np.percentile(arr, [75, 25])
    note = f"median over {len(arr)} of {total} dot jumps" + (f"; left out: {left_out}" if len(arr) < total else "")
    return [_row("dot onsets", "onset_lag_ms", float(np.median(arr)), "ms", len(arr), OK, note),
            _row("dot onsets", "onset_lag_iqr_ms", float(q75 - q25), "ms", len(arr)),
            _row("dot onsets", "onset_jumps_timed", float(len(arr)), "count", total)]
