import numpy as np
import pandas as pd
import pytest

from pogbench.analysis.alignment import estimate_lag_ms
from pogbench.analysis.inject import inject


def moving_trace(n=300, step=33.3):
    t = np.arange(n) * step
    return pd.DataFrame({"t_ms": t, "x_px": 500 + 300 * np.sin(t / 700), "y_px": 300 + 200 * np.cos(t / 900),
                         "status": "ok", "label": "", "source": "target"})


def test_zero_injection_returns_the_reference():
    ref = moving_trace()
    out = inject(ref)
    pd.testing.assert_frame_equal(out.drop(columns="source"), inject(ref, source="target").drop(columns="source"))
    assert np.allclose(out["x_px"], ref["x_px"]) and (out["status"] == "ok").all()


@pytest.mark.parametrize("delay", [50.0, 100.0, 180.0])
def test_injected_delay_is_recovered(delay):
    ref = moving_trace()
    pred = inject(ref, delay_ms=delay)
    lag = estimate_lag_ms(ref["t_ms"], ref[["x_px", "y_px"]].to_numpy(), pred["t_ms"],
                          pred[["x_px", "y_px"]].to_numpy(), max_lag_ms=400, step_ms=5)
    assert lag is not None and abs(lag["lag_ms"] - delay) <= 5


def test_offset_jitter_and_dropout():
    ref = moving_trace()
    out = inject(ref, offset_px=(10, -5), jitter_px=0.0, dropout_spans_ms=[(1000, 2000)])
    ok = out["status"] == "ok"
    assert np.allclose(out.loc[ok, "x_px"] - ref.loc[ok, "x_px"], 10)
    dropped = (ref["t_ms"] >= 1000) & (ref["t_ms"] < 2000)
    assert (out.loc[dropped, "status"] == "no_face").all() and out.loc[dropped, "x_px"].isna().all()
    noisy = inject(ref, jitter_px=20, seed=4)
    assert np.std(noisy["x_px"] - ref["x_px"]) == pytest.approx(20, rel=0.2)
