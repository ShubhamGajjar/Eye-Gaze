"""Trace filters (stage 7): zero-phase smoothing, each producing a separately named variant.

Windows are centred on each sample (zero phase), so smoothing never shifts gaze in time —
causal filters add lag that would bias latency. Filters only use ``ok`` samples and never fill
gaps: unknown time stays unknown. Gap filling, AOI snapping, lag correction and the brief's
"time-dilation" come later, once their exact definitions are agreed.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from pogbench.registry import Registry

FILTERS = Registry("filter")


def _centred(trace: pd.DataFrame, window_ms: float, stat: Callable[[np.ndarray], float]) -> pd.DataFrame:
    if window_ms <= 0:
        raise ValueError("window_ms must be positive")
    out = trace.copy()
    ok = (out["status"] == "ok").to_numpy() & out["x_px"].notna().to_numpy() & out["y_px"].notna().to_numpy()
    t = out["t_ms"].to_numpy(np.float64)
    tk, xk, yk = t[ok], out["x_px"].to_numpy(np.float64)[ok], out["y_px"].to_numpy(np.float64)[ok]
    lo = np.searchsorted(tk, tk - window_ms / 2, side="left")
    hi = np.searchsorted(tk, tk + window_ms / 2, side="right")
    out.loc[ok, "x_px"] = [stat(xk[a:b]) for a, b in zip(lo, hi, strict=True)]
    out.loc[ok, "y_px"] = [stat(yk[a:b]) for a, b in zip(lo, hi, strict=True)]
    return out


@FILTERS.register("median")
def median(trace: pd.DataFrame, window_ms: float = 100.0) -> pd.DataFrame:
    return _centred(trace, window_ms, np.median)


@FILTERS.register("mean")
def mean(trace: pd.DataFrame, window_ms: float = 100.0) -> pd.DataFrame:
    return _centred(trace, window_ms, np.mean)


def apply_filter(trace: pd.DataFrame, name: str, **params: float) -> pd.DataFrame:
    return FILTERS.get(name)(trace, **params)
