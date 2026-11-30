"""The "directionally correct" metric: screen thirds (or 3 × 3 tiles) + off-screen, frame-by-frame confusion."""

import numpy as np
import pandas as pd
import pytest

from pogbench.evaluation.analysis.agreement import cohen_kappa
from pogbench.evaluation.events import AOI, Trial
from pogbench.evaluation.metrics.direction import (
    CENTRE,
    LEFT,
    NO_PREDICTION,
    OFFSCREEN,
    PREDICTED_CLASSES,
    REFERENCE_CLASSES,
    RIGHT,
    TILES,
    classify_trace,
    direction_class,
    direction_measures,
    predicted_classes,
    reference_classes,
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


# -- 3 × 3 tiles -------------------------------------------------------------------------------

def test_tiles_cut_the_screen_by_height_too():
    assert TILES[0] == "top-left" and TILES[4] == "middle-centre" and TILES[8] == "bottom-right"
    x = np.array([100, 600, 1100, 100, 100, 100, 1199.9, 600, 600])
    y = np.array([100, 100, 100, 199.9, 200, 400, 599.9, 600, -1])
    assert direction_class(x, y, W, H, "tiles").tolist() == [
        "top-left", "top-centre", "top-right", "top-left", "middle-left", "bottom-left", "bottom-right",
        OFFSCREEN, OFFSCREEN]
    # the tile's column is always the third the "thirds" grid gives
    rng = np.random.default_rng(1)
    px, py = rng.uniform(0, W, 200), rng.uniform(0, H, 200)
    cols = [t.split("-")[1] for t in direction_class(px, py, W, H, "tiles")]
    assert cols == direction_class(px, py, W, H).tolist()
    with pytest.raises(ValueError):
        direction_class(px, py, W, H, "quarters")


def test_tiles_score_the_row_as_well_as_the_column():
    ref = trace([(0, 100, 100, "ok", ""), (100, 100, 100, "ok", ""), (200, 1100, 500, "ok", ""), (300, 600, 300, "ok", "")])
    pred = trace([(0, 120, 90, "ok", ""), (100, 120, 300, "ok", ""), (200, 1100, 500, "ok", ""),
                  (300, np.nan, np.nan, "blink", "")])
    thirds = direction_measures(ref, pred, None, [], W, H, 20)
    tiles = direction_measures(ref, pred, None, [], W, H, 20, grid="tiles")
    assert thirds["accuracy"] == 0.75  # right column every time it has an estimate
    assert tiles["grid"] == "tiles" and set(tiles["matrix"]) == set(reference_classes("tiles"))
    assert tiles["matrix"]["top-left"] == {**dict.fromkeys(predicted_classes("tiles"), 0), "top-left": 1, "middle-left": 1}
    assert tiles["matrix"]["middle-centre"][NO_PREDICTION] == 1
    assert tiles["accuracy"] == 0.5 and tiles["accuracy_predicted"] == pytest.approx(2 / 3)
    assert tiles["recall"]["top-left"] == 0.5 and tiles["recall"]["bottom-right"] == 1.0 and tiles["recall"]["top-centre"] is None


def test_tile_boundary_margin_also_drops_frames_near_the_lines_across():
    ref = trace([(0, 100, 100, "ok", ""), (100, 100, 195, "ok", "")])  # 195 px is 5 px above the 200 px line
    pred = trace([(0, 100, 100, "ok", ""), (100, 100, 205, "ok", "")])
    assert direction_measures(ref, pred, None, [], W, H, 20, boundary_margin=0.01)["frames"] == 2  # thirds: no line across
    assert direction_measures(ref, pred, None, [], W, H, 20, boundary_margin=0.01, grid="tiles")["frames"] == 1


def test_tile_kappa_matches_cohen_kappa():
    rng = np.random.default_rng(2)
    a = rng.choice(TILES, size=400)
    b = np.where(rng.random(400) < 0.6, a, rng.choice([*TILES, OFFSCREEN], size=400))
    matrix = {r: {p: int(np.sum((a == r) & (b == p))) for p in predicted_classes("tiles")} for r in reference_classes("tiles")}
    assert stats_from_counts(matrix, "tiles")["kappa"] == pytest.approx(cohen_kappa(a, b))
