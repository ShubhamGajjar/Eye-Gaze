"""Runs the real MediaPipe model; skipped until `pogbench fetch-assets` has cached it."""

import numpy as np
import pandas as pd
import pytest

from pogbench.collect.assets import face_model_path
from pogbench.config import get_paths
from pogbench.preprocess.annotate import annotate_session

MODEL = face_model_path(get_paths().cache, download=False)
pytestmark = [pytest.mark.needs_model, pytest.mark.skipif(not MODEL.is_file(), reason="run `pogbench fetch-assets`")]


def test_annotate_runs_end_to_end_on_simulated_session(sim_root, tmp_path):
    out = annotate_session(sim_root, tmp_path, MODEL, crops=True)
    df = pd.read_parquet(out / "labels.parquet")
    lm = np.load(out / "landmarks.npy")
    assert len(df) == lm.shape[0] and lm.shape[1:] == (478, 3)
    assert {"label_valid", "label_valid_face", "gaze_face_pitch_deg", "blink", "on_screen"} <= set(df.columns)
    # cartoon faces are not detected: everything face-derived must be missing, not wrong
    assert not df["label_valid_face"].any() or df["face_found"].any()
    sync = (out / "sync.json").read_text()
    assert "latency_ms" in sync
    # a second call is a no-op thanks to the done-marker
    mtime = (out / "annotate.json").stat().st_mtime
    annotate_session(sim_root, tmp_path, MODEL)
    assert (out / "annotate.json").stat().st_mtime == mtime


def test_flash_latency_recovered_from_simulated_frames(sim_root, tmp_path):
    import json

    out = annotate_session(sim_root, tmp_path, MODEL, crops=False)
    sync = json.loads((out / "sync.json").read_text())
    lat = [f["latency_ms"] for f in sync["flashes"] if f["latency_ms"] is not None]
    assert lat and all(40 <= x <= 100 for x in lat)  # simulator uses 60 ms (+ frame quantisation)
