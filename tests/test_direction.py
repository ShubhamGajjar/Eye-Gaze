"""The "directionally correct" metric: screen thirds + off-screen, frame-by-frame confusion."""

import numpy as np
import pandas as pd
import pytest

from pogbench.analysis.agreement import cohen_kappa
from pogbench.events import AOI, Trial
from pogbench.metrics.direction import (
    CENTRE,
    LEFT,
    NO_PREDICTION,
    OFFSCREEN,
    PREDICTED_CLASSES,
    REFERENCE_CLASSES,
    RIGHT,
    classify_trace,
    direction_class,
    direction_measures,
    stats_from_counts,
)

W, H = 1200.0, 600.0


def trace(rows):
    return pd.DataFrame(rows, columns=["t_ms", "x_px", "y_px", "status", "label"]).assign(source="model:test")


def test_thirds_and_off_screen_boundaries():
    x = np.array([0, 399.9, 400, 799.9, 800, 1199.9, 1200, -1, 600])
    y = np.array([300, 300, 300, 300, 300, 300, 300, 300, -5])
    assert direction_class(x, y, W, H).tolist() == [LEFT, LEFT, CENTRE, CENTRE, RIGHT, RIGHT, OFFSCREEN, OFFSCREEN, OFFSCREEN]


def test_labels_map_through_the_trial_layout_and_unknown_says_nothing():
    trial = Trial(session_id="S", participant_id="P", block=0, trial=0, condition="", t_start_ms=0, t_end_ms=1000,
                  aois=(AOI("ball", 100, 100, 300, 300), AOI("star", 900, 100, 1100, 300)), target="star",
                  anchor_event="cue", anchor_ms=100)
    tr = trace([(0, np.nan, np.nan, "ok", "star"), (100, np.nan, np.nan, "ok", "away"), (200, 500, 300, "ok", ""),
                (300, np.nan, np.nan, "no_face", ""), (2000, np.nan, np.nan, "ok", "star")])
    assert classify_trace(tr, [trial], W, H).tolist() == [RIGHT, OFFSCREEN, CENTRE, None, None]


def _ref(n=6, x=100.0):
    return trace([(t * 100.0, x, 300.0, "ok", "") for t in range(n)])


def _pred():
    return trace([(0, 100, 300, "ok", ""), (100, 1000, 300, "ok", ""), (200, np.nan, np.nan, "no_face", ""),
                  (400, 120, 310, "ok", ""), (500, 90, 280, "ok", "")])  # t = 300 dropped: no sample at all


def test_failures_are_counted_and_calibration_frames_skipped():
    everything = direction_measures(_ref(), _pred(), None, [], W, H, max_pair_dt_ms=20)
    assert everything["matrix"][LEFT] == {LEFT: 3, CENTRE: 0, RIGHT: 1, OFFSCREEN: 0, NO_PREDICTION: 2}
    assert everything["accuracy"] == 0.5 and everything["accuracy_predicted"] == 0.75
    assert everything["no_prediction_rate"] == pytest.approx(2 / 6) and everything["notes"]

    labels = pd.DataFrame({"t_ms": np.arange(6) * 100.0, "block_role": ["calibration"] * 2 + ["validation"] * 4})
    scored = direction_measures(_ref(), _pred(), labels, [], W, H, max_pair_dt_ms=20)
    assert scored["frames"] == 4 and scored["matrix"][LEFT] == {LEFT: 2, CENTRE: 0, RIGHT: 0, OFFSCREEN: 0, NO_PREDICTION: 2}
    assert scored["accuracy"] == 0.5 and scored["accuracy_predicted"] == 1.0


def test_kappa_from_counts_matches_cohen_kappa():
    rng = np.random.default_rng(0)
    a = rng.choice([LEFT, CENTRE, RIGHT], size=300)
    b = np.where(rng.random(300) < 0.7, a, rng.choice([LEFT, CENTRE, RIGHT, OFFSCREEN], size=300))
    matrix = {r: {p: int(np.sum((a == r) & (b == p))) for p in PREDICTED_CLASSES} for r in REFERENCE_CLASSES}
    assert stats_from_counts(matrix)["kappa"] == pytest.approx(cohen_kappa(a, b))


def test_boundary_margin_drops_ambiguous_reference_frames():
    ref = trace([(0, 100, 300, "ok", ""), (100, 395, 300, "ok", "")])  # 395 px is 5 px from the 400 px boundary
    pred = trace([(0, 100, 300, "ok", ""), (100, 405, 300, "ok", "")])
    assert direction_measures(ref, pred, None, [], W, H, 20)["frames"] == 2
    assert direction_measures(ref, pred, None, [], W, H, 20, boundary_margin=0.01)["frames"] == 1


def test_no_usable_reference_is_unavailable():
    ref = trace([(0, np.nan, np.nan, "no_data", "")])
    out = direction_measures(ref, _pred(), None, [], W, H, 20)
    assert out["outcome"] == "unavailable" and out["frames"] == 0
