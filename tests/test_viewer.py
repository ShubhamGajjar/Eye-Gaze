import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from eyegaze.collect.assets import face_model_path
from eyegaze.collect.server import create_app
from eyegaze.collect.simulate import simulate_session
from eyegaze.config import get_paths
from eyegaze.viewer.api import create_viewer_app
from eyegaze.viewer.quickgaze import fit_quick_gaze, iris_offsets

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


def test_both_apps_serve_the_shared_stylesheet_and_font(paths):
    # The viewer page links /static/css/app.css; the standalone `eyegaze view` must serve it too.
    for app in (create_viewer_app(paths), create_app(paths)):
        client = TestClient(app)
        assert "/static/css/app.css" in client.get("/viewer/").text
        assert client.get("/static/css/app.css").status_code == 200
        assert client.get("/static/fonts/nunito-latin.woff2").status_code == 200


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
@pytest.mark.skipif(not MODEL.is_file(), reason="run `eyegaze fetch-assets`")
def test_annotated_session_gets_landmarks_and_estimate(viewer):
    from eyegaze.preprocess.annotate import annotate_session

    client, root, paths = viewer
    annotate_session(root, paths.derived, MODEL, crops=True)
    t = client.get(f"/api/view/sessions/{root.name}/timeline").json()
    assert t["annotated"] and "iris_u_r" in t["data"]
    lm = client.get(f"/api/view/sessions/{root.name}/landmarks?start=0&count=10").json()
    assert len(lm["points"]) == 10 and len(lm["index"]) == 18
    info = client.get(f"/api/view/sessions/{root.name}").json()
    assert info["has_landmarks"] and info["has_crops"]
    assert client.get(f"/api/view/sessions/{root.name}/crop/face/{t['data']['frame_idx'][0]}").status_code == 200


def _annotate_synthetic(root, derived_root):
    """Write what `eyegaze annotate` would, for a simulated session: real stimulus labels, a
    face in every frame, and iris landmarks that follow the dot (so the baseline can learn them)."""
    import json

    from eyegaze.data.sessions import load_session
    from eyegaze.preprocess.labels import frame_labels

    s = load_session(root)
    lab = frame_labels(s).sort_values("t_ms").reset_index(drop=True)
    tx = lab["target_x_norm"].fillna(0.5).to_numpy()
    ty = lab["target_y_norm"].fillna(0.5).to_numpy()
    lm = np.zeros((len(lab), 478, 3), np.float32)
    for (o, i, c), sign in (((33, 133, 468), 1), ((263, 362, 473), -1)):
        lm[:, o, :2] = [0.4 + 0.1 * (sign < 0), 0.5]
        lm[:, i, :2] = [0.45 + 0.1 * (sign < 0), 0.5]
        lm[:, c, 0] = lm[:, o, 0] + (0.2 + 0.6 * tx) * 0.05
        lm[:, c, 1] = 0.5 + (ty - 0.5) * 0.01
    lab = lab.assign(face_found=True, blink=False, head_yaw_deg=0.0, head_pitch_deg=0.0, distance_mm=550.0)
    lab["label_valid_face"] = lab["label_valid"]
    out = derived_root / s.session_id
    out.mkdir(parents=True)
    lab.to_parquet(out / "labels.parquet", index=False)
    np.save(out / "landmarks.npy", lm)
    (out / "annotate.json").write_text(json.dumps({"session_id": s.session_id}), encoding="utf-8")


def test_recording_with_no_face_found_still_opens(viewer):
    # Annotating a recording where no frame has a face (camera covered, nobody seated) writes
    # labels without any head-pose columns; the viewer must still open it and say why there's no score.
    import json

    from eyegaze.data.sessions import load_session
    from eyegaze.preprocess.labels import frame_labels

    client, root, paths = viewer
    s = load_session(root)
    lab = frame_labels(s).sort_values("t_ms").reset_index(drop=True).assign(face_found=False, blink=False)
    lab["label_valid_face"] = False
    out = paths.derived / s.session_id
    out.mkdir(parents=True)
    lab.to_parquet(out / "labels.parquet", index=False)
    np.save(out / "landmarks.npy", np.full((len(lab), 478, 3), np.nan, np.float32))
    (out / "annotate.json").write_text(json.dumps({"session_id": s.session_id}), encoding="utf-8")
    r = client.get(f"/api/view/sessions/{root.name}/timeline")
    assert r.status_code == 200
    m = r.json()["metrics"]
    assert not m["available"] and "no face" in m["reason"]


def test_unannotated_session_says_how_to_get_metrics(viewer):
    client, root, _ = viewer
    m = client.get(f"/api/view/sessions/{root.name}/timeline").json()["metrics"]
    assert not m["available"] and "annotate" in m["reason"]


def test_viewer_metrics_are_the_pipelines_and_add_up_from_the_frames(viewer):
    from eyegaze.viewer.metrics import CALIBRATION_NOTE, SCORED

    client, root, paths = viewer
    _annotate_synthetic(root, paths.derived)
    t = client.get(f"/api/view/sessions/{root.name}/timeline").json()
    m, d = t["metrics"], t["data"]
    assert m["available"] and m["model"]["name"] == "landmark_ridge" and m["model"]["mode"] == "personal"
    assert m["settings_status"] == "demonstration"  # configs/metrics/demonstration.yaml, as in `evaluate`
    spatial = {(r["scope"], r["metric"]): r for r in m["spatial"]}
    assert spatial[("evaluation", "error_mm_median")]["value"] < 5  # the iris follows the dot exactly

    counted = np.array(d["score_counted"], bool)
    role = np.array([r or "" for r in d["block_role"]], object)
    note = np.array(d["score_note"], object)
    assert counted.any() and not (counted & (role == "calibration")).any()  # never scored on its own fit
    assert set(note[role == "calibration"]) - {CALIBRATION_NOTE, "eyes still moving to the new dot (settling)",
                                               "a dot that is never scored", "no dot on screen"} == set()
    assert (note[counted] == SCORED).all()
    # the session's numbers are the per-frame scores aggregated, frame for frame
    err = np.array([np.nan if v is None else v for v in d["score_error_px"]])
    assert np.nanmedian(err[counted]) == pytest.approx(spatial[("evaluation", "error_px_median")]["value"], abs=0.01)
    assert int(counted.sum()) == spatial[("evaluation", "frames")]["value"]
    match = [v for v in d["score_dir_match"] if v is not None]
    assert len(match) == m["direction"]["frames"]
    assert np.mean(match) == pytest.approx(m["direction"]["accuracy"])
    tiles = [v for v in d["score_tile_match"] if v is not None]  # the 3 × 3 version adds up the same way
    assert len(tiles) == m["tiles"]["frames"] == m["direction"]["frames"]
    assert np.mean(tiles) == pytest.approx(m["tiles"]["accuracy"]) and m["tiles"]["grid"] == "tiles"
    tile_cols = [t.split("-")[1] for t in d["score_tile_truth"] if t is not None and t != "off-screen"]
    assert tile_cols == [t for t in d["score_dir_truth"] if t is not None and t != "off-screen"]
    assert m["behavioural"] == [] and "No picture (AOI) trials" in m["trials_note"]  # quick_check has none
    # ... so the looking measures come per dot: every dot outside the calibration block, and the
    # session values are the per-dot values averaged over the dots that have one
    dots = m["dots"]
    calib = {b["index"] for b in json.loads((root / "schedule.json").read_text())["blocks"] if b["role"] == "calibration"}
    assert dots["dots"] == len(dots["trials"]) > 0 and not {t["block"] for t in dots["trials"]} & calib
    for metric, s in dots["summary"].items():
        vals = [t["measures"][metric]["value"] for t in dots["trials"] if t["measures"][metric]["outcome"] == "ok"]
        assert s["n"] == len(vals) and sum(s["outcomes"].values()) == dots["dots"]
        assert s["mean"] == (pytest.approx(np.mean(vals)) if vals else None)
    assert dots["summary"]["prop_target"]["mean"] > 0.5  # the estimate follows the dot


def test_viewer_defaults_to_blazegaze_when_features_exist(viewer):
    """With BlazeGaze features the default estimate is BlazeGaze + offset; others stay selectable."""
    import json

    from eyegaze.collect.assets import blazegaze_model_path
    from eyegaze.models.blazegaze.features import FEATURES_FILE, weights_sha256

    weights = blazegaze_model_path(get_paths().cache, download=False)
    if not weights.is_file():
        pytest.skip("run `eyegaze fetch-assets`")
    client, root, paths = viewer
    _annotate_synthetic(root, paths.derived)
    lab = pd.read_parquet(paths.derived / root.name / "labels.parquet")
    rng = np.random.default_rng(0)
    np.savez_compressed(paths.derived / root.name / FEATURES_FILE, frame_idx=lab["frame_idx"].to_numpy(),
                        t_ms=lab["t_ms"].to_numpy(), ok=np.ones(len(lab), bool),
                        embedding=rng.normal(0, 0.3, (len(lab), 512)).astype(np.float32),
                        head_vector=np.tile([0.0, 0.0, -1.0], (len(lab), 1)),
                        face_origin_cm=np.tile([0.0, 0.0, 60.0], (len(lab), 1)),
                        manifest=np.array(json.dumps({"weights_sha256": weights_sha256(weights)})))
    t = client.get(f"/api/view/sessions/{root.name}/timeline").json()
    assert t["estimator"] == "blazegaze_offset" and t["metrics"]["available"]
    assert t["metrics"]["model"]["variant"] == "blazegaze(calibration=none)+calibrated:offset"
    assert [e["id"] for e in t["estimators"]] == ["blazegaze_offset", "blazegaze_affine", "blazegaze_raw", "landmark_ridge"]
    base = client.get(f"/api/view/sessions/{root.name}/timeline?estimator=landmark_ridge").json()
    assert base["estimator"] == "landmark_ridge" and base["metrics"]["model"]["name"] == "landmark_ridge"
    assert client.get(f"/api/view/sessions/{root.name}/timeline?estimator=nope").status_code == 400


def test_results_page_compares_every_estimator_with_the_viewers_numbers(viewer, paths):
    """/api/view/compare: one row per session; each estimator's numbers are the viewer's own."""
    client, root, _ = viewer
    other = simulate_session(paths.raw, "quick_check", seed=5, participant_id="V02")  # never annotated
    _annotate_synthetic(root, paths.derived)
    c = client.get("/api/view/compare").json()
    assert {m["id"] for m in c["metrics"]} >= {"error_mm", "tile_accuracy", "direction_accuracy", "onset_lag_ms"}
    assert [e["id"] for e in c["estimators"]][-1] == "landmark_ridge" and all(e["short"] for e in c["estimators"])
    rows = {r["session_id"]: r for r in c["sessions"]}
    assert rows[other.name]["results"] is None and "annotate" in rows[other.name]["reason"]

    res = rows[root.name]["results"]
    base = res["landmark_ridge"]
    assert base["available"] and base["values"]["error_mm"] < 5  # the iris follows the dot exactly
    if not res["blazegaze_offset"]["available"]:  # no BlazeGaze features in this folder
        assert "eyegaze blazegaze" in res["blazegaze_offset"]["reason"]
    m = client.get(f"/api/view/sessions/{root.name}/timeline", params={"estimator": "landmark_ridge"}).json()["metrics"]
    spatial = {(r["scope"], r["metric"]): r["value"] for r in m["spatial"]}
    assert base["values"]["error_mm"] == pytest.approx(spatial[("evaluation", "error_mm_median")])
    assert base["values"]["tile_accuracy"] == pytest.approx(m["tiles"]["accuracy"])
    assert base["values"]["direction_kappa"] == pytest.approx(m["direction"]["kappa"])
    assert base["frames"] == spatial[("evaluation", "frames")]
    assert client.get("/api/view/compare").json() == c  # cached until a file changes

