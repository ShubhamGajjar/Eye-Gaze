"""Time-shift alignment between a reference and a predicted gaze trace (lag estimation).

Both traces are resampled onto a common grid (no interpolation across gaps) and the lag that
maximises their correlation is returned. A positive lag means the prediction runs *behind*
the reference. It needs a moving target (pursuit); on static fixations the lag is undefined.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _resample(t: np.ndarray, v: np.ndarray, grid: np.ndarray, max_gap_ms: float) -> np.ndarray:
    """Linear interpolation of ``v`` at ``grid``; NaN where the nearest samples are too far."""
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    out = np.full(len(grid), np.nan)
    if len(t) < 2:
        return out
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    left, right = t[j - 1], t[j]
    inside = (grid >= t[0]) & (grid <= t[-1]) & (right - left <= max_gap_ms)
    out[inside] = np.interp(grid[inside], t, v)
    return out


def estimate_lag_ms(
    t_ref: np.ndarray, xy_ref: np.ndarray, t_pred: np.ndarray, xy_pred: np.ndarray,
    max_lag_ms: float = 500.0, step_ms: float = 5.0, max_gap_ms: float = 100.0, min_points: int = 20,
    min_r: float = 0.0, flat_tol: float = 1e-4, max_flat_ms: float = 50.0,
) -> dict[str, Any] | None:
    """Lag (ms) maximising the correlation of x and y between reference and prediction.

    The answer also carries ``problem`` (empty = usable) so a confident-looking wrong lag is
    never reported: the correlation is flat around its peak (gaps hide where the lag is), the
    peak sits at the edge of the search (the true lag may lie outside it), or r < ``min_r``.
    ``lag_lo_ms`` / ``lag_hi_ms`` bound the lags whose r is within ``flat_tol`` of the peak.
    """
    t_ref, t_pred = np.asarray(t_ref, np.float64), np.asarray(t_pred, np.float64)
    xy_ref, xy_pred = np.asarray(xy_ref, np.float64), np.asarray(xy_pred, np.float64)
    if len(t_ref) < 2 or len(t_pred) < 2:
        return None
    lo, hi = max(t_ref.min(), t_pred.min()), min(t_ref.max(), t_pred.max())
    if hi - lo < 2 * max_lag_ms:
        return None
    grid = np.arange(lo, hi, step_ms)
    ref = np.stack([_resample(t_ref, xy_ref[:, k], grid, max_gap_ms) for k in range(2)], axis=1)
    lags = np.arange(-max_lag_ms, max_lag_ms + step_ms / 2, step_ms)
    rs, ns = np.full(len(lags), np.nan), np.zeros(len(lags), int)
    for i, lag in enumerate(lags):
        pred = np.stack([_resample(t_pred, xy_pred[:, k], grid + lag, max_gap_ms) for k in range(2)], axis=1)
        ok = np.isfinite(ref).all(axis=1) & np.isfinite(pred).all(axis=1)
        if ok.sum() < min_points:
            continue
        a = ref[ok] - ref[ok].mean(axis=0)
        b = pred[ok] - pred[ok].mean(axis=0)
        denom = np.sqrt((a**2).sum() * (b**2).sum())
        if denom > 0:
            rs[i], ns[i] = float((a * b).sum() / denom), int(ok.sum())
    if not np.isfinite(rs).any():
        return None
    i = int(np.nanargmax(rs))
    r = float(rs[i])
    a, b = i, i
    while a > 0 and np.isfinite(rs[a - 1]) and rs[a - 1] >= r - flat_tol:
        a -= 1
    while b < len(rs) - 1 and np.isfinite(rs[b + 1]) and rs[b + 1] >= r - flat_tol:
        b += 1
    out: dict[str, Any] = {"lag_ms": float(lags[i]), "r": r, "n": int(ns[i]),
                           "lag_lo_ms": float(lags[a]), "lag_hi_ms": float(lags[b]), "problem": ""}
    if lags[b] - lags[a] > max_flat_ms:
        out["problem"] = (f"the lag cannot be told apart: the correlation stays within {flat_tol:g} of its peak "
                          f"(r = {r:.3f}) from {lags[a]:g} to {lags[b]:g} ms, so gaps hide where it is")
    elif abs(lags[i]) >= max_lag_ms - step_ms / 2:
        out["problem"] = (f"the correlation peaks at the edge of the ±{max_lag_ms:g} ms search (r = {r:.2f}); "
                          "the true lag may lie outside it")
    elif r < min_r:
        out["problem"] = f"weak correlation at the best lag (r = {r:.2f} < {min_r:g})"
    return out
