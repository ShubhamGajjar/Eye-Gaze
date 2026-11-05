"""Agreement statistics: ICC (Shrout & Fleiss 1979), Lin's CCC, Bland–Altman, Spearman ρ,
Pearson r and Cohen's κ. Pure numpy; tested against published example values.

Correlation alone does not establish agreement (a model can correlate perfectly and still be
off by a constant), so reports pair ρ with bias, limits of agreement and ICC(2,1)/CCC.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def icc(ratings: np.ndarray) -> dict[str, float]:
    """ICC(1,1), ICC(2,1) and ICC(3,1) for an (n targets × k raters) matrix without gaps.

    ICC(2,1) — two-way random, absolute agreement, single measure — is the one to report when
    a model stands in for the reference.
    """
    x = np.asarray(ratings, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("ICC needs a complete matrix with at least 2 targets and 2 raters")
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    msw = (ss_total - ss_rows) / (n * (k - 1))
    return {
        "icc1_1": float((msr - msw) / (msr + (k - 1) * msw)),
        "icc2_1": float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)),
        "icc3_1": float((msr - mse) / (msr + (k - 1) * mse)),
    }


def lin_ccc(x: Sequence[float], y: Sequence[float]) -> float:
    a, b = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(a) < 2:
        raise ValueError("CCC needs at least 2 pairs")
    cov = np.mean((a - a.mean()) * (b - b.mean()))
    return float(2 * cov / (a.var() + b.var() + (a.mean() - b.mean()) ** 2))


def bland_altman(reference: Sequence[float], prediction: Sequence[float]) -> dict[str, float]:
    """Bias (prediction − reference) and 95% limits of agreement."""
    d = np.asarray(prediction, np.float64) - np.asarray(reference, np.float64)
    if len(d) < 2:
        raise ValueError("Bland–Altman needs at least 2 pairs")
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd, "n": int(len(d))}


def _ranks(v: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank)."""
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    for value in np.unique(v):
        tie = v == value
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """NaN when either side is constant (correlation is undefined, not zero)."""
    a, b = np.asarray(x, np.float64), np.asarray(y, np.float64)
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(_ranks(np.asarray(x, np.float64)), _ranks(np.asarray(y, np.float64)))


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Chance-corrected agreement of two categorical codings of the same samples."""
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("kappa needs two equally long, non-empty codings")
    cats = sorted(set(a) | set(b), key=str)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)
