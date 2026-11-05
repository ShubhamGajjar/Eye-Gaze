import numpy as np
import pandas as pd
import pytest

from pogbench.analysis.alignment import estimate_lag_ms
from pogbench.analysis.inject import inject
from pogbench.metrics.cv import onset_lag_rows
from pogbench.metrics.settings import SpatialSettings


def test_onset_lag_from_static_dot_jumps():
    """Contract 1.1 has no pursuit: the lag comes from the dot jumps. Gaze that lands 250 ms
    after each new dot must give a 250 ms onset lag; calibration frames are never used."""
    t = np.arange(0, 12000, 33.3)
    pos = np.array([[200, 200], [1200, 300], [600, 800], [1300, 700], [300, 600], [900, 200]])
    shown = (t // 2000).astype(int) % len(pos)
    landed = (np.maximum(t - 250, 0) // 2000).astype(int) % len(pos)
    labels = pd.DataFrame({"t_ms": t, "target_x_px": pos[shown, 0], "target_y_px": pos[shown, 1],
                           "phase": "fixation", "block_role": "train"})
    pred = pd.DataFrame({"t_ms": t, "x_px": pos[landed, 0], "y_px": pos[landed, 1], "status": "ok"})
    rows = {r["metric"]: r for r in onset_lag_rows(labels, pred, SpatialSettings())}
    assert abs(rows["onset_lag_ms"]["value"] - 250) <= 20 and rows["onset_lag_peak_r"]["value"] > 0.9
    assert onset_lag_rows(labels.assign(block_role="calibration"), pred, SpatialSettings()) == []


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
