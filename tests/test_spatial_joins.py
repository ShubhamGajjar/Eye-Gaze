"""Scopes, calibration exclusion and calibration fitting must not depend on a reference or a
prediction sharing the camera's exact timestamps (an external tracker runs on its own clock)."""

import numpy as np
import pandas as pd

from pogbench.contracts.trace import target_trace
from pogbench.evaluation.metrics.cv import spatial_measures
from pogbench.evaluation.metrics.direction import direction_measures
from pogbench.evaluation.metrics.settings import SpatialSettings
from pogbench.training.calibration import calibrate


def labels() -> pd.DataFrame:
    """6 s at 30 fps: a calibration block, then evaluation dots, two positions alternating."""
    t = np.arange(0, 6000, 33.3)
    calib = t < 3000
    x = np.where((t // 500).astype(int) % 2 == 0, 300.0, 1500.0)
    return pd.DataFrame({
        "t_ms": t, "block": np.where(calib, 0, 1), "trial": 0, "segment": (t // 500).astype(int),
        "phase": "fixation", "block_role": np.where(calib, "calibration", "train"),
        "block_name": np.where(calib, "calibration", "dots"), "target_x_px": x, "target_y_px": 500.0,
        "target_x_norm": x / 1920, "target_y_norm": 500 / 1080, "label_valid": True, "label_valid_face": True,
        "face_found": True, "blink": False, "distance_mm": 600.0,
    })


def rows(ref, pred, lab):
    return {(r["scope"], r["metric"]): r for r in spatial_measures(ref, pred, lab, 3.78, 600.0, SpatialSettings())}


def test_scopes_come_from_the_nearest_frame_not_an_exact_time():
    lab = labels()
    ref = target_trace(lab)
    pred = ref.assign(x_px=ref["x_px"] + 10, source="model:test")
    exact = rows(ref, pred, lab)
    shifted = rows(ref.assign(t_ms=ref["t_ms"] + 1.0), pred, lab)  # a reference on its own clock
    n_eval = int((lab["block_role"] == "train").sum())
    assert exact[("evaluation", "frames")]["value"] == shifted[("evaluation", "frames")]["value"] == n_eval
    assert ("calibration (in-sample fit)", "frames") in shifted  # the calibration block is not scored
    assert np.isfinite(shifted[("evaluation", "error_deg_median")]["value"])
    # samples with no camera frame nearby (here: after the last frame) are counted, never scored
    extra = ref[ref["status"] == "ok"].tail(5).assign(t_ms=lambda d: d["t_ms"] + 2000.0)
    out = rows(pd.concat([ref, extra], ignore_index=True), pred, lab)
    assert out[("evaluation", "unscored_samples")]["value"] == 5
    assert out[("evaluation", "frames")]["value"] == n_eval


def test_direction_never_scores_the_calibration_block_of_a_shifted_reference():
    lab = labels()
    ref = target_trace(lab)
    exact = direction_measures(ref, ref, lab, [], 1920, 1080, 20.0)
    shifted = direction_measures(ref.assign(t_ms=ref["t_ms"] + 1.0), ref, lab, [], 1920, 1080, 20.0)
    assert exact["frames"] == shifted["frames"] == int((lab["block_role"] == "train").sum())


def test_calibration_pairs_each_frame_with_the_nearest_prediction():
    lab = labels()
    ref = target_trace(lab)
    pred = ref.assign(x_px=ref["x_px"] + 40, t_ms=ref["t_ms"] + 1.0, source="model:test")
    out, details = calibrate(pred, lab, "offset")
    assert out is not None and details["frames"] == int((lab["block_role"] == "calibration").sum())
    assert abs(details["offset"][0] + 40) < 1e-9 and abs(details["offset"][1]) < 1e-9
