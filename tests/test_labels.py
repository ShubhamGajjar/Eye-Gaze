import numpy as np
import pandas as pd

from pogbench.contracts.tables import TARGET_PHASES
from pogbench.data.sessions import load_session
from pogbench.preprocess.labels import frame_labels


def test_labels_cover_every_frame(sim_root):
    s = load_session(sim_root)
    lab = frame_labels(s)
    assert len(lab) == len(s.frames)
    assert lab["label_valid"].sum() > 0


def test_valid_labels_respect_settle_window(sim_root):
    lab = frame_labels(load_session(sim_root))
    v = lab[lab.label_valid]
    assert v["phase"].isin(TARGET_PHASES).all()
    fix = v[v.phase == "fixation"]
    assert (fix["t_since_onset_ms"] >= 500).all()
    assert v[["target_x_px", "target_y_px"]].notna().all().all()


def test_no_target_labels_during_cards_or_flashes(sim_root):
    lab = frame_labels(load_session(sim_root))
    assert not lab.loc[lab.phase.isin(["instructions", "flash", "blank"]), "label_valid"].any()
    assert lab.loc[lab.phase == "instructions", "target_x_px"].isna().all()


def test_pursuit_labels_are_interpolated(sim_root):
    lab = frame_labels(load_session(sim_root))
    p = lab[(lab.phase == "pursuit") & lab.label_valid]
    assert len(p) > 10
    # successive frames move along the path: positions change smoothly, never jump > 1/10 screen
    dx = np.abs(np.diff(p["target_x_norm"].to_numpy()))
    assert dx.max() < 0.1 and dx.mean() > 0


def test_attention_probe_outcomes(sim_root):
    lab = frame_labels(load_session(sim_root))
    probed = lab[lab.block_type == "fixation"]
    assert probed["attention_ok"].dropna().all()


def test_pause_invalidates_frames(sim_root):
    s = load_session(sim_root)
    t_mid = float(s.frames.t_ms.median())
    extra = pd.DataFrame([
        {"t_ms": t_mid - 400, "event": "pause", "aoi": "", "condition": "", "data": ""},
        {"t_ms": t_mid + 400, "event": "resume", "aoi": "", "condition": "", "data": ""},
    ])
    s.events = pd.concat([s.events, extra], ignore_index=True).sort_values("t_ms", kind="mergesort")
    s.events = s.events.reset_index(drop=True)
    lab = frame_labels(s)
    inside = (lab.t_ms > t_mid - 400) & (lab.t_ms < t_mid + 400)
    assert lab.loc[inside, "paused"].all() and not lab.loc[inside, "label_valid"].any()


def test_target_camera_coordinates(sim_root):
    s = load_session(sim_root)
    lab = frame_labels(s)
    v = lab[lab.label_valid]
    ppm = s.meta.screen.px_per_mm
    assert np.allclose(v["target_x_mm"], v["target_x_px"] / ppm)
    right = v[v.target_x_norm > 0.6]
    assert (right["target_cam_x_mm"] < 0).all()  # participant's right = camera −x
    assert (v["target_cam_z_mm"] == 0).all()
