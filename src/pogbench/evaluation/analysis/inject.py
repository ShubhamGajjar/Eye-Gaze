"""Error injector: a known offset, delay, jitter or dropout added to a reference trace.

Used by the ``noisy_oracle`` model and the tests to see how each type of CV error moves each
measure. Sanity rules: zero injection returns the reference unchanged, and an injected delay is
recovered by :func:`pogbench.evaluation.analysis.alignment.estimate_lag_ms`. A behavioural error need
not grow steadily with every injected error (a small offset inside a large AOI changes nothing).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from pogbench.contracts.trace import normalize_trace


def inject(
    trace: pd.DataFrame,
    *,
    offset_px: tuple[float, float] = (0.0, 0.0),
    delay_ms: float = 0.0,
    jitter_px: float = 0.0,
    dropout_spans_ms: Sequence[tuple[float, float]] = (),
    dropout_rate: float = 0.0,
    seed: int = 0,
    source: str = "model:noisy_oracle",
    max_gap_ms: float = 100.0,
) -> pd.DataFrame:
    """A prediction made from ``trace`` with the declared errors, on the same sample times.

    A delayed sample whose source time falls in a gap of the reference (more than
    ``max_gap_ms`` after its last sample) is unknown, never interpolated across the gap.
    Offset and jitter move coordinates only: label-only samples keep their label (the
    ``noisy_oracle`` first places instructed AOIs at their centre so they can move)."""
    ref = normalize_trace(trace).sort_values("t_ms").reset_index(drop=True)
    t = ref["t_ms"].to_numpy(np.float64)
    out = ref.copy()
    if delay_ms:
        # The value at t is the reference at t - delay: status and label from the last sample at
        # or before that time, coordinates interpolated between it and the next sample so the
        # delay is exact rather than rounded down to a whole frame.
        src = t - delay_ms
        j = np.searchsorted(t, src, side="right") - 1
        before = j < 0
        jj = np.clip(j, 0, len(t) - 1)
        nxt = np.clip(jj + 1, 0, len(t) - 1)
        for col in ("status", "label", "confidence"):
            out[col] = ref[col].to_numpy()[jj]
        ok = (ref["status"] == "ok").to_numpy()
        span = t[nxt] - t[jj]
        frac = np.where((nxt > jj) & ok[jj] & ok[nxt] & (span > 0) & (span <= max_gap_ms),
                        (src - t[jj]) / np.where(span > 0, span, 1), 0.0)
        for col in ("x_px", "y_px"):
            v = ref[col].to_numpy(np.float64)
            out[col] = np.where(frac > 0, v[jj] + frac * (v[nxt] - v[jj]), v[jj])
        unknown = before | ((src - t[jj]) > max_gap_ms)  # before the trace, or inside one of its gaps
        out.loc[unknown, ["x_px", "y_px"]] = np.nan
        out.loc[unknown, "status"] = "no_data"
        out.loc[unknown, "label"] = ""
    rng = np.random.default_rng(seed)
    out["x_px"] = out["x_px"] + offset_px[0]
    out["y_px"] = out["y_px"] + offset_px[1]
    if jitter_px:
        out["x_px"] = out["x_px"] + rng.normal(0.0, jitter_px, len(out))
        out["y_px"] = out["y_px"] + rng.normal(0.0, jitter_px, len(out))
    drop = np.zeros(len(out), bool)
    for a, b in dropout_spans_ms:
        drop |= (t >= a) & (t < b)
    if dropout_rate:
        drop |= rng.random(len(out)) < dropout_rate
    out.loc[drop, ["x_px", "y_px"]] = np.nan
    out.loc[drop, "status"] = "no_face"
    out.loc[drop, "label"] = ""
    out["valid"] = out["status"] == "ok"
    out["source"] = source
    return out
