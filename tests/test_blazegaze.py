"""BlazeGaze: weights reader, the authors' preprocessing, calibration and the model adapter.

The network check compares against numbers produced by TensorFlow.js (the runtime the published
weights were made for) on a fixed input; it needs torch and the downloaded weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pogbench.collect.assets import blazegaze_model_path
from pogbench.collect.simulate import simulate_session
from pogbench.config import get_paths
from pogbench.data.derived import Derived
from pogbench.data.sessions import load_session
from pogbench.models.adapters.blazegaze import BlazeGaze
from pogbench.models.base import SessionInputs
from pogbench.models.blazegaze import geometry as g
from pogbench.models.blazegaze.features import FEATURES_FILE, weights_sha256
from pogbench.models.blazegaze.head import GazeHead, apply_affine, fit_affine
from pogbench.models.blazegaze.weights import load_tfjs
from pogbench.preprocess.labels import frame_labels

REAL_WEIGHTS = blazegaze_model_path(get_paths().cache, download=False)


def _write_head_model(folder: Path, shift: float = 5.0) -> Path:
    """A TF.js layers-model with only a gaze head, wired so that output = embedding[:, :2]."""
    folder.mkdir(parents=True, exist_ok=True)
    k1 = np.zeros((518, 16), np.float32)
    k1[0, 0] = k1[1, 1] = 1.0
    b1 = np.full(16, shift, np.float32)  # keeps the relu linear for inputs above -shift
    k2, b2 = np.eye(16, dtype=np.float32), np.zeros(16, np.float32)
    k3 = np.zeros((16, 2), np.float32)
    k3[0, 0] = k3[1, 1] = 1.0
    b3 = np.full(2, -shift, np.float32)
    dense = [("dense", k1, b1, "relu"), ("dense_1", k2, b2, "relu"), ("gaze_output", k3, b3, "linear")]
    layers = [{"class_name": "Dense", "config": {"name": n, "units": k.shape[1], "activation": a}} for n, k, _, a in dense]
    topology = {"model_config": {"class_name": "Functional", "config": {"name": "m", "layers": [
        {"class_name": "Functional", "config": {"name": "gaze_mlp", "layers": layers}}]}}}
    specs, blobs = [], []
    for n, k, b, _ in dense:
        specs += [{"name": f"{n}/kernel", "shape": list(k.shape), "dtype": "float32"},
                  {"name": f"{n}/bias", "shape": list(b.shape), "dtype": "float32"}]
        blobs += [k.tobytes(), b.tobytes()]
    (folder / "w.bin").write_bytes(b"".join(blobs))
    (folder / "model.json").write_text(json.dumps({
        "format": "layers-model", "modelTopology": topology,
        "weightsManifest": [{"paths": ["w.bin"], "weights": specs}]}), encoding="utf-8")
    return folder / "model.json"


def _session_with_labels(tmp_path: Path):
    root = simulate_session(tmp_path / "raw", "quick_check", seed=2, participant_id="BG01")
    s = load_session(root)
    lab = frame_labels(s).sort_values("t_ms").reset_index(drop=True)
    lab = lab.assign(face_found=True, blink=False, distance_mm=550.0)
    lab["label_valid_face"] = lab["label_valid"]
    return s, lab


def _write_features(derived: Path, lab: pd.DataFrame, sha: str, distort) -> None:
    tx = lab["target_x_norm"].fillna(0.5).to_numpy()
    ty = lab["target_y_norm"].fillna(0.5).to_numpy()
    x, y = distort(tx, ty)
    emb = np.zeros((len(lab), 512), np.float32)
    emb[:, 0], emb[:, 1] = x - 0.5, y - 0.5  # the head outputs (embedding[:2]); +0.5 → screen 0..1
    derived.mkdir(parents=True, exist_ok=True)
    ok = np.ones(len(lab), bool)
    ok[5] = False  # one frame where the eye strip could not be built
    np.savez_compressed(derived / FEATURES_FILE, frame_idx=lab["frame_idx"].to_numpy(), t_ms=lab["t_ms"].to_numpy(),
                        ok=ok, embedding=emb, head_vector=np.zeros((len(lab), 3)), face_origin_cm=np.zeros((len(lab), 3)),
                        manifest=np.array(json.dumps({"weights_sha256": sha})))


# -- weights and head ----------------------------------------------------------------------

def test_weights_reader_and_head_known_answer(tmp_path):
    model = load_tfjs(_write_head_model(tmp_path))
    assert model.weights["dense/kernel"].shape == (518, 16)
    head = GazeHead.from_model(model)
    emb = np.zeros((2, 512))
    emb[:, :2] = [[0.1, -0.2], [-0.3, 0.4]]
    out = head.predict(emb, np.zeros((2, 3)), np.zeros((2, 3)))
    assert np.allclose(out, [[0.1, -0.2], [-0.3, 0.4]])


def test_affine_calibration_undoes_an_affine_distortion():
    rng = np.random.default_rng(0)
    truth = rng.uniform(0, 1, (40, 2))
    A = np.array([[0.8, 0.1, 0.05], [-0.05, 1.2, -0.1]])
    raw = np.linalg.solve(A[:, :2], (truth - A[:, 2]).T).T  # A @ [raw, 1] = truth
    assert np.allclose(apply_affine(fit_affine(raw, truth), raw), truth)
    with pytest.raises(ValueError):
        fit_affine(raw[:3], truth[:3])


# -- the authors' preprocessing ------------------------------------------------------------

def test_head_vector_points_forward_for_a_frontal_face():
    assert np.allclose(g.get_head_vector(np.eye(4)), [0.0, 0.0, -1.0])


def _convert_uv_to_xyz_original(P, u, v, z_relative):
    """WebEyeTrack utilities.convert_uv_to_xyz, transcribed (one point at a time)."""
    ndc = np.array([2 * u - 1, 1 - 2 * v, -1.0, 1.0])
    w = np.linalg.inv(P) @ ndc
    return np.array([-(w[0] / w[3]), w[1] / w[3], z_relative])


def _refine_depth_original(proj, det, old_z):
    """WebEyeTrack utilities.refine_depth_by_radial_magnitude, transcribed (loop over points)."""
    center = det.mean(axis=0)
    total = 0.0
    for p1, p2 in zip(proj, det, strict=True):
        v = p2 - p1
        total += -np.linalg.norm(v) if np.dot(v, center - p1) < 0 else np.linalg.norm(v)
    delta = 1e-1 * total / len(proj)
    return old_z + max(-g.MAX_STEP_CM, min(g.MAX_STEP_CM, delta))


def test_vectorised_helpers_match_the_per_point_originals():
    rng = np.random.default_rng(3)
    P = g.create_perspective_matrix(16 / 9)
    uvz = np.column_stack([rng.uniform(0.2, 0.8, 50), rng.uniform(0.2, 0.8, 50), rng.normal(0, 0.05, 50)])
    ours = g.convert_uv_to_xyz(P, uvz)
    ref = np.array([_convert_uv_to_xyz_original(P, *row) for row in uvz])
    assert np.allclose(ours, ref)
    proj = rng.integers(400, 900, (478, 2)).astype(np.int32)
    det = proj + rng.normal(0, 6, (478, 2))
    for z in (40.0, 60.0, 90.0):
        assert g.refine_depth_by_radial_magnitude(proj, det, z) == pytest.approx(_refine_depth_original(proj, det, z))


# -- the model adapter -----------------------------------------------------------------------

def test_adapter_calibrates_on_the_calibration_block_only(tmp_path):
    s, lab = _session_with_labels(tmp_path)
    model_json = _write_head_model(tmp_path / "weights")
    derived = tmp_path / "derived" / s.session_id
    _write_features(derived, lab, weights_sha256(model_json), lambda x, y: (0.7 * x + 0.2, 0.9 * y - 0.05))
    inp = SessionInputs(session=s, derived=Derived(root=derived, labels=lab))
    W, H = s.meta.screen.width_css, s.meta.screen.height_css
    usable = lab["label_valid_face"].to_numpy(bool) & (lab["block_role"].fillna("") != "calibration").to_numpy()

    raw = BlazeGaze(calibration="none", model_json=str(model_json)).predict_session(inp)
    assert raw.info.calibrated_on == [] and raw.info.trained_on == []
    err_raw = np.hypot(raw.trace["x_px"] - lab["target_x_px"], raw.trace["y_px"] - lab["target_y_px"])[usable]
    assert np.nanmedian(err_raw) > 50  # the distortion is visible without calibration

    cal = BlazeGaze(model_json=str(model_json)).predict_session(inp)
    assert cal.info.calibrated_on == ["BG01"] and cal.info.calibration["points"] >= 4
    err = np.hypot(cal.trace["x_px"] - lab["target_x_px"], cal.trace["y_px"] - lab["target_y_px"])[usable]
    assert np.nanmax(err) < 1.0  # the affine fitted on calibration dots undoes it everywhere else
    assert cal.trace["status"].iloc[5] == "error" and np.isnan(cal.trace["x_px"].iloc[5])  # no inputs → no estimate
    xy = cal.trace[["x_px", "y_px"]].dropna().to_numpy()
    assert (xy >= -0.25 * np.array([W, H]) - 1e-6).all() and (xy <= 1.25 * np.array([W, H]) + 1e-6).all()  # clipped like the baseline


def test_adapter_explains_what_is_missing(tmp_path):
    s, lab = _session_with_labels(tmp_path)
    model_json = _write_head_model(tmp_path / "weights")
    derived = tmp_path / "derived" / s.session_id
    derived.mkdir(parents=True)
    inp = SessionInputs(session=s, derived=Derived(root=derived, labels=lab))
    assert "pogbench blazegaze" in BlazeGaze(model_json=str(model_json)).predict_session(inp).unavailable
    _write_features(derived, lab, "0" * 64, lambda x, y: (x, y))
    assert "different weights" in BlazeGaze(model_json=str(model_json)).predict_session(inp).unavailable
    assert "annotate" in BlazeGaze(model_json=str(model_json)).predict_session(SessionInputs(session=s)).unavailable


# -- the published network ---------------------------------------------------------------------

@pytest.mark.skipif(not REAL_WEIGHTS.is_file(), reason="run `pogbench fetch-assets`")
def test_encoder_matches_tensorflowjs_on_the_published_weights():
    torch = pytest.importorskip("torch")
    from pogbench.models.blazegaze.net import Encoder

    model = load_tfjs(REAL_WEIGHTS)
    h, w, c = np.meshgrid(np.arange(128), np.arange(512), np.arange(3), indexing="ij")
    img = np.stack([((h * 7 + w * 3 + c * 11) % 256) / 255.0,
                    0.5 + 0.5 * np.sin(h * 0.11 + w * 0.037 + c * 1.3)]).astype(np.float32)
    with torch.no_grad():
        emb = Encoder(model).eval()(torch.from_numpy(img).permute(0, 3, 1, 2).contiguous()).numpy()
    out = GazeHead.from_model(model).predict(emb, np.array([[0.1, -0.2, -0.97], [-0.3, 0.05, -0.95]]),
                                              np.array([[1.5, -2.0, 55.0], [-3.0, 1.0, 62.0]]))
    # TensorFlow.js 4.22 (CPU backend) on the same inputs and weights
    assert np.allclose(emb[0, :4], [0.000909, -0.10278, -0.054219, -0.135058], atol=2e-6)
    assert emb[0].sum() == pytest.approx(18.60187, abs=1e-3) and emb[1].sum() == pytest.approx(20.06707, abs=1e-3)
    assert np.allclose(out, [[0.10531401634216309, -0.2664341330528259], [0.08428516238927841, -0.2945387363433838]],
                       atol=1e-5)
