import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pogbench.collect.assets import face_model_path
from pogbench.collect.server import create_app
from pogbench.collect.simulate import simulate_session
from pogbench.config import get_paths
from pogbench.viewer.api import create_viewer_app
from pogbench.viewer.quickgaze import fit_quick_gaze, iris_offsets

MODEL = face_model_path(get_paths().cache, download=False)


@pytest.fixture
def viewer(paths):
    root = simulate_session(paths.raw, "quick_check", seed=4, participant_id="V01")
    return TestClient(create_viewer_app(paths)), root, paths


def test_lists_and_describes_sessions(viewer):
    client, root, _ = viewer
    rows = client.get("/api/view/sessions").json()
    assert [r["session_id"] for r in rows] == [root.name]
    assert {"valid", "warnings", "annotated", "duration_s"} <= set(rows[0])  # home page table
    info = client.get(f"/api/view/sessions/{root.name}").json()
    assert info["meta"]["participant"]["participant_id"] == "V01"
    assert info["blocks"] and not info["has_landmarks"]


def test_timeline_has_one_row_per_frame(viewer):
    client, root, _ = viewer
    t = client.get(f"/api/view/sessions/{root.name}/timeline").json()
    n_frames = len(pd.read_csv(root / "frames.csv"))
    assert t["n"] == n_frames and not t["annotated"]
    for c in ("t_ms", "frame_idx", "phase", "target_x_norm", "label_valid"):
        assert len(t["data"][c]) == n_frames
    assert any(v is None for v in t["data"]["target_x_norm"])  # NaN → null, valid JSON


def test_frames_events_and_errors(viewer):
    client, root, _ = viewer
    r = client.get(f"/api/view/sessions/{root.name}/frame/0")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/view/sessions/{root.name}/frame/999999").status_code == 404
    assert client.get(f"/api/view/sessions/{root.name}/crop/secret/0").status_code == 404
    assert client.get(f"/api/view/sessions/{root.name}/landmarks").status_code == 404
    assert client.get("/api/view/sessions/../../etc/frame/0").status_code == 404
    assert client.get("/api/view/sessions/nope/timeline").status_code == 404
    ev = client.get(f"/api/view/sessions/{root.name}/events").json()
    assert ev[0]["event"] == "session_start" and isinstance(ev[0]["data"], dict)


def test_viewer_page_served_by_both_apps(paths):
    assert TestClient(create_viewer_app(paths)).get("/viewer/").status_code == 200
    assert TestClient(create_app(paths)).get("/viewer/").status_code == 200


def _synthetic_session(n=400, n_cal=300, seed=0, iris_noise=0.0):
    """Landmarks whose iris position maps linearly to the target; a still head."""
    rng = np.random.default_rng(seed)
    tx, ty = rng.uniform(0.1, 0.9, n), rng.uniform(0.1, 0.9, n)
    lm = np.zeros((n, 478, 3))
    for outer, inner, centre, sign in ((33, 133, 468, 1), (263, 362, 473, -1)):
        base = 0.4 if sign == 1 else 0.6
        lm[:, outer, :2] = [base - sign * 0.04, 0.5]
        lm[:, inner, :2] = [base + sign * 0.04, 0.5]
        lm[:, centre, 0] = base + sign * 0.04 * (2 * (0.3 + 0.4 * tx) - 1) * (-1 if sign == -1 else 1)
        lm[:, centre, 1] = 0.5 + 0.01 * (ty - 0.5)
        lm[:, centre, :2] += rng.normal(0, iris_noise, (n, 2))  # landmark jitter
    df = pd.DataFrame({
        "face_found": True, "blink": False, "label_valid": True, "phase": "fixation",
        "block_role": np.where(np.arange(n) < n_cal, "calibration", "validation"),
        "target_x_norm": tx, "target_y_norm": ty,
        "head_yaw_deg": rng.normal(0, 0.3, n), "head_pitch_deg": rng.normal(0, 0.3, n),
        "distance_mm": 550.0,
    })
    return lm, df, tx


def test_quick_gaze_recovers_a_linear_iris_mapping():
    lm, df, tx = _synthetic_session()
    w, h = 640, 480
    off = iris_offsets(lm, w, h)
    assert np.allclose(off[:, 0], 0.3 + 0.4 * tx, atol=1e-6)
    res = fit_quick_gaze(df, lm, w, h, (300.0, 200.0))
    assert res["fit"]["scored_on"] == "validation block"
    assert res["fit"]["median_error_mm"] < 5


def test_quick_gaze_ignores_a_small_posture_shift_after_calibration():
    # Real-session bug: the head moved a few pixels after the calibration block and every
    # estimate jumped ~80 mm, because face position was a (standardised) feature.
    lm, df, tx = _synthetic_session(iris_noise=0.002)
    ty = df["target_y_norm"].to_numpy()
    rng = np.random.default_rng(1)
    # during calibration the head drifts a pixel or two toward each target, as people do ...
    drift = np.column_stack([0.002 * (tx - 0.5), 0.003 * (ty - 0.5)]) + rng.normal(0, 0.0005, (len(tx), 2))
    lm[:, :, :2] += drift[:, None, :]
    # ... then the participant settles ~4 px right and ~2 px lower for the rest of the session
    lm[300:, :, 0] += 0.006
    lm[300:, :, 1] += 0.004
    res = fit_quick_gaze(df, lm, 640, 480, (300.0, 200.0))
    assert res["fit"]["scored_on"] == "validation block"
    assert res["fit"]["median_error_mm"] < 25  # the bug gave ~80 mm


def test_quick_gaze_scores_on_held_out_blocks_without_validation():
    lm, df, _ = _synthetic_session()
    df["block_role"] = np.where(np.arange(len(df)) < 300, "calibration", "train")
    res = fit_quick_gaze(df, lm, 640, 480, (300.0, 200.0))
    assert res["fit"]["scored_on"] == "other fixation blocks (no validation block)"
    assert res["fit"]["test_frames"] == 100


@pytest.mark.needs_model
@pytest.mark.skipif(not MODEL.is_file(), reason="run `pogbench fetch-assets`")
def test_annotated_session_gets_landmarks_and_estimate(viewer):
    from pogbench.preprocess.annotate import annotate_session

    client, root, paths = viewer
    annotate_session(root, paths.derived, MODEL, crops=True)
    t = client.get(f"/api/view/sessions/{root.name}/timeline").json()
    assert t["annotated"] and "iris_u_r" in t["data"]
    lm = client.get(f"/api/view/sessions/{root.name}/landmarks?start=0&count=10").json()
    assert len(lm["points"]) == 10 and len(lm["index"]) == 18
    info = client.get(f"/api/view/sessions/{root.name}").json()
    assert info["has_landmarks"] and info["has_crops"]
    assert client.get(f"/api/view/sessions/{root.name}/crop/face/{t['data']['frame_idx'][0]}").status_code == 200
