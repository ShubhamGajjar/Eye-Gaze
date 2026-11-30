"""Per-person aggregation and bootstrap confidence intervals over participants.

Frames and trials of one person are not independent, so uncertainty comes from resampling
*participants*: each person is averaged first and carries equal weight.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def participant_means(df: pd.DataFrame, value: str, by: Sequence[str] = ("participant",)) -> pd.Series:
    """Mean of ``value`` per participant (rows with NaN are ignored)."""
    return df.dropna(subset=[value]).groupby(list(by))[value].mean()


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> tuple[float, float]:
    """Percentile CI of ``stat`` from resampling ``values`` (one per participant) with replacement.
    Deterministic for a given seed."""
    v = np.asarray(values, np.float64)
    if len(v) < 2:
        raise ValueError("a bootstrap needs at least 2 participants")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.apply_along_axis(stat, 1, v[idx])
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
