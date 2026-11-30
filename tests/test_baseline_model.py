"""The landmark baseline, the image-model screen mapping and the training branch."""

import json

import numpy as np
import pandas as pd
import pytest

from pogbench.data.derived import Derived
from pogbench.data.sessions import load_session
from pogbench.geometry.angles import pitchyaw_to_vector, vector_to_pitchyaw
from pogbench.geometry.screen import screen_mm_to_camera
from pogbench.models.adapters.landmark_ridge import LandmarkRidge, fit_ridge
from pogbench.models.base import SessionInputs
from pogbench.models.image_runner import gaze_to_screen_px
from pogbench.training.calibration import apply_calibration, calibrate, fit_calibration
from pogbench.training.train import load_artifact, save_artifact, train_landmark_ridge


def fake_derived(session, n=240, seed=0, calib_frames=120):
    """Labels + landmarks whose iris position moves linearly with the target, so the baseline
    can learn it. The first ``calib_frames`` frames are the calibration block."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.15, 0.85, size=(n // 20, 2)).repeat(20, axis=0)[:n]
    lm = np.zeros((n, 478, 3), np.float32)
    for (o, i, c), sign in (((33, 133, 468), 1), ((263, 362, 473), -1)):
        lm[:, o, :2] = [0.4 + 0.1 * (sign < 0), 0.5]
        lm[:, i, :2] = [0.45 + 0.1 * (sign < 0), 0.5]
        lm[:, c, 0] = lm[:, o, 0] + (0.2 + 0.6 * pts[:, 0]) * 0.05
        lm[:, c, 1] = 0.5 + (pts[:, 1] - 0.5) * 0.01
    W, H = session.meta.screen.width_css, session.meta.screen.height_css
    labels = pd.DataFrame({
        "frame_idx": np.arange(n), "t_ms": np.arange(n) * 33.0, "phase": "fixation",
        "block_role": ["calibration"] * calib_frames + ["validation"] * (n - calib_frames),
        "block_name": "b", "block": 0, "trial": np.arange(n) // 20, "segment": 0,
        "target_x_norm": pts[:, 0], "target_y_norm": pts[:, 1], "target_x_px": pts[:, 0] * W, "target_y_px": pts[:, 1] * H,
        "label_valid": True, "label_valid_face": True, "face_found": True, "blink": False,
        "head_yaw_deg": 0.0, "head_pitch_deg": 0.0, "distance_mm": 550.0,
    })
    return Derived(root=session.root, labels=labels, landmarks=lm)


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 4))
    B = rng.normal(size=(4, 2))
    rm = fit_ridge(X, X @ B + 0.3, ridge=1e-6)
    assert np.allclose(rm.predict(X), X @ B + 0.3, atol=1e-4)


def test_baseline_fits_only_on_the_calibration_block(sim_root):
    s = load_session(sim_root)
    d = fake_derived(s)
    pred = LandmarkRidge(ridge=1e-3).predict_session(SessionInputs(session=s, derived=d))
    # a personal fit is a calibration on this person's calibration block, not training data
    assert not pred.unavailable and pred.info.calibrated_on == [s.participant_id] and pred.info.trained_on == []
    assert pred.info.calibration["frames"] == 120
    held_out = d.labels["block_role"] == "validation"
    err = np.hypot(pred.trace.loc[held_out, "x_px"] - d.labels.loc[held_out, "target_x_px"],
                   pred.trace.loc[held_out, "y_px"] - d.labels.loc[held_out, "target_y_px"])
    assert err.median() < 25  # px, on frames it never saw


def test_baseline_refuses_without_calibration_frames(sim_root):
    s = load_session(sim_root)
    pred = LandmarkRidge().predict_session(SessionInputs(session=s, derived=fake_derived(s, calib_frames=10)))
    assert pred.trace is None and "never fits on evaluation frames" in pred.unavailable
    assert "annotate" in LandmarkRidge().predict_session(SessionInputs(session=s)).unavailable


def test_training_records_participants_and_evaluation_refuses_them(sim_root, tmp_path):
    s = load_session(sim_root)
    inputs = [SessionInputs(session=s, derived=fake_derived(s))]
    art = train_landmark_ridge(inputs, [s.participant_id])
    assert art["trained_on"] == [s.participant_id] and art["frames"] == 240
    path = save_artifact(tmp_path / "m.json", art)
    model = LandmarkRidge(population=load_artifact(path)["params"]["population"], trained_on=art["trained_on"])
    assert "training data" in model.predict_session(inputs[0]).unavailable
    tampered = load_artifact(path)
    tampered["params"]["ridge"] = 99.0
    (tmp_path / "bad.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="hash"):
        load_artifact(tmp_path / "bad.json")


def test_calibration_recovers_a_known_affine_map():
    rng = np.random.default_rng(2)
    target = rng.uniform(0, 1500, size=(50, 2))
    A = np.array([[1.1, 0.05], [-0.03, 0.9]])
    pred = (target - [40, -25]) @ np.linalg.inv(A)
    params = fit_calibration(pred, target, "affine")
    assert np.allclose(apply_calibration(pred, params), target, atol=1e-3)


def test_calibrate_uses_calibration_frames_only(sim_root):
    s = load_session(sim_root)
    lab = fake_derived(s).labels
    trace = pd.DataFrame({"t_ms": lab["t_ms"], "x_px": lab["target_x_px"] + 30, "y_px": lab["target_y_px"] - 10,
                          "status": "ok", "label": "", "source": "model:x"})
    out, details = calibrate(trace, lab, "offset")
    assert details["frames"] == 120 and np.allclose(out["x_px"], lab["target_x_px"])
    none, why = calibrate(trace, lab.assign(block_role="validation"), "affine")
    assert none is None and "calibration frames" in why["reason"]


def test_gaze_to_screen_round_trip():
    """A head at a known position looking at a known screen point maps back to that point."""
    offset, ppm = (150.0, -6.0), 5.0
    target_px = np.array([[300.0, 200.0], [1200.0, 700.0], [756.0, 474.0]])
    target_cam = screen_mm_to_camera(target_px / ppm, offset)
    origin = np.array([[30.0, -20.0, 550.0], [-40.0, 10.0, 600.0], [0.0, 0.0, 500.0]])
    g_cam = target_cam - origin
    g_cam /= np.linalg.norm(g_cam, axis=1, keepdims=True)
    angles = np.radians([[10, 20, 0], [-5, 0, 15], [0, -10, 5]])
    R = np.stack([_rot(a) for a in angles])
    g_norm = np.einsum("nij,nj->ni", R, g_cam)  # normalize_vector: v @ R.T
    assert np.allclose(gaze_to_screen_px(g_norm, R, origin, offset, ppm), target_px, atol=1e-6)
    assert np.allclose(pitchyaw_to_vector(vector_to_pitchyaw(g_norm)), g_norm)


def _rot(a):
    cx, sx, cy, sy, cz, sz = np.cos(a[0]), np.sin(a[0]), np.cos(a[1]), np.sin(a[1]), np.cos(a[2]), np.sin(a[2])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
