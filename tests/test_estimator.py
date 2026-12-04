"""The Real-Time Estimator: page, status, frame format, calibration choice, the live dot test's
scores and the WebSocket.

No test opens a camera: the WebSocket test sends a plain grey JPEG (no face)."""

import json
import re
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from eyegaze.collect.assets import asset_file, blazegaze_model_path, face_model_path
from eyegaze.collect.estimator import BUSY, LiveTest, dot_test_plan, split_frame
from eyegaze.collect.server import create_app
from eyegaze.config import get_paths
from eyegaze.models.blazegaze.live import OneEuro, choose_calibration
from eyegaze.viewer.api import read_settings, settings_path
from eyegaze.viewer.metrics import COMPARE_METRICS

STATIC = Path(__file__).resolve().parents[1] / "src" / "eyegaze" / "collect" / "static"
FACE_MODEL = face_model_path(get_paths().cache, download=False)
WEIGHTS = blazegaze_model_path(get_paths().cache, download=False)
TARGETS = np.array([(x, y) for y in (0.06, 0.5, 0.94) for x in (0.06, 0.5, 0.94)])


def _samples(transform, n=5):
    """n samples per dot of a prediction that is transform(target), with the dot of each row."""
    target = np.repeat(TARGETS, n, axis=0)
    return transform(target), target, np.repeat(np.arange(len(TARGETS)), n)


def test_calibration_choice_has_known_answers():
    screen = (1000, 500)
    exact = choose_calibration(*_samples(lambda t: t.copy()), screen)
    assert exact["method"] == "none" and exact["params"] is None and exact["heldout_error_px"] == pytest.approx(0)

    shifted = choose_calibration(*_samples(lambda t: t + [0.05, -0.03]), screen)
    assert shifted["method"] == "offset" and shifted["heldout_error_px"] == pytest.approx(0, abs=1e-6)
    assert shifted["params"]["offset"] == pytest.approx([-0.05, 0.03])
    # without a correction every dot is 0.05 * 1000 px and 0.03 * 500 px away
    assert shifted["methods"]["none"] == pytest.approx(np.hypot(50, 15))

    def squash(t):  # scaled, sheared and shifted: only the affine fit undoes it
        return np.column_stack([0.6 * t[:, 0] + 0.1 * t[:, 1] + 0.2, 0.7 * t[:, 1] + 0.1])

    affine = choose_calibration(*_samples(squash), screen)
    assert affine["method"] == "affine" and affine["heldout_error_px"] < 1
    assert affine["methods"]["offset"] > 20 and len(affine["heldout_error_px_per_dot"]) == len(TARGETS)


def test_one_euro_holds_still_input_and_restarts():
    f = OneEuro()
    for i in range(10):
        out = f.step([3.0, 4.0], i / 30)
    assert out == pytest.approx([3.0, 4.0])
    f.reset()
    assert f.step([10.0, 0.0], 1.0) == pytest.approx([10.0, 0.0])  # no memory of the old point


def test_frame_message_format_round_trips():
    header = json.dumps({"t_ms": 12.5, "dot": 3}).encode()
    header_out, jpeg = split_frame(struct.pack("<I", len(header)) + header + b"JPEGDATA")
    assert header_out == {"t_ms": 12.5, "dot": 3} and jpeg == b"JPEGDATA"


def test_live_dot_test_scores_like_a_recording():
    # The dot test's numbers come from the pipeline's own metric functions, as on the Results page.
    # A known estimate: 10 mm right of every dot, reaching each new dot 150 ms after it appears.
    plan = dot_test_plan({"settle_ms": 500})
    W, H, ppm = 1500.0, 1000.0, 5.0  # a 300 × 200 mm screen
    test = LiveTest(plan["targets"], (W, H), (W / ppm, H / ppm), 600, read_settings(settings_path(get_paths())))
    t, prev = 0.0, None
    for dot in (4, 0, 8, 2, 6, 1, 7, 3, 5):
        start = t
        while t < start + plan["dwell_ms"]:
            x, y = plan["targets"][prev if prev is not None and t - start < 150 else dot]
            test.add(t, dot, t - start >= plan["settle_ms"], {"status": "ok", "gaze": [x + 10 * ppm / W, y]})
            t += 1000 / 30
        prev = dot
    v = test.score()["values"]
    assert set(v) == {m["id"] for m in COMPARE_METRICS}
    assert v["error_mm"] == pytest.approx(10.0) and v["error_deg"] == pytest.approx(np.degrees(np.arctan2(10, 600)))
    assert v["tile_accuracy"] == v["direction_accuracy"] == 1.0
    assert v["tile_kappa"] == pytest.approx(1.0) and v["direction_kappa"] == pytest.approx(1.0)
    assert v["precision_deg"] == pytest.approx(0.0, abs=1e-9) and v["data_loss"] == 0.0
    # halfway is crossed between the samples 133 and 167 ms after the jump, which is half a frame
    # before the first frame showing the new dot: about 150 + 17 ms
    assert 160 <= v["onset_lag_ms"] <= 172


def test_camera_and_face_check_markup_is_the_recorders():
    """Both pages run the same steps (js/precheck.js), so their markup must not drift apart."""
    def section(page, sid):
        html = (STATIC / page).read_text(encoding="utf-8")
        return re.search(rf'<section id="{sid}".*?\n    </section>', html, re.S).group(0)

    for sid in ("view-camera", "view-align"):
        assert section("estimator.html", sid) == section("record.html", sid), sid


def test_page_and_status(paths):
    from test_server import _body  # the recorder test's session body

    client = TestClient(create_app(paths))
    page = client.get("/estimator")
    assert page.status_code == 200 and "Real-Time Estimator" in page.text and "/static/js/estimator.js" in page.text
    assert 'href="/estimator"' in client.get("/").text
    s = client.get("/api/estimator").json()
    assert s["state"] in ("ready", "unavailable")  # unavailable only without torch
    plan = s["calibration"]
    # the adult protocol's calibration block, as the recorder plays it
    assert plan["block"] == "calibration_9pt" and len(plan["targets"]) == 9
    assert sorted(map(tuple, np.round(plan["targets"], 2).tolist())) == sorted(map(tuple, np.round(TARGETS, 2).tolist()))
    assert plan["dwell_ms"] == [1000] * 9 and plan["settle_ms"] == 500 and plan["shrink_ms"] == 400
    # the live dot test: one dot in the middle of each 3 × 3 tile, scored with the Results page's measures
    assert sorted(map(tuple, np.round(s["test"]["targets"], 3).tolist())) == sorted(
        (round(x / 6, 3), round(y / 6, 3)) for x in (1, 3, 5) for y in (1, 3, 5))
    assert [m["id"] for m in s["metrics"]] == [m["id"] for m in COMPARE_METRICS]
    if s["state"] == "ready":
        assert client.post("/api/sessions", json=_body()).status_code == 200  # a recording is now open
        busy = client.get("/api/estimator").json()
        assert busy["state"] == "busy" and busy["error"] == BUSY
        with client.websocket_connect("/api/estimator/stream") as ws:
            assert ws.receive_json() == {"type": "error", "error": BUSY}


def test_status_without_torch(paths, monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    s = TestClient(create_app(paths)).get("/api/estimator").json()
    assert s["state"] == "unavailable" and "uv sync --extra train" in s["error"]


@pytest.mark.needs_model
@pytest.mark.skipif(not (FACE_MODEL.is_file() and WEIGHTS.is_file()), reason="run `eyegaze fetch-assets`")
def test_stream_answers_every_frame(paths):
    pytest.importorskip("torch")
    shutil.copyfile(FACE_MODEL, _dst(asset_file(paths.cache, "models/face_landmarker.task")))
    for f in WEIGHTS.parent.iterdir():
        shutil.copyfile(f, _dst(paths.cache / "vendor" / "models" / "blazegaze" / f.name))
    grey = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
    client = TestClient(create_app(paths))
    with client.websocket_connect("/api/estimator/stream") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_text(json.dumps({"type": "screen", "px": [1512, 982], "mm": [302, 196]}))
        for i, dot in enumerate((None, 0, 0)):
            header = json.dumps({"t_ms": 1000 + 33.3 * i, "dot": dot}).encode()
            ws.send_bytes(struct.pack("<I", len(header)) + header + grey)
            out = ws.receive_json()
            assert out["type"] == "frame" and out["status"] == "no_face" and out["ready"] is False
        header = json.dumps({"t_ms": 1200, "dot": None}).encode()
        ws.send_bytes(struct.pack("<I", len(header)) + header + b"not a jpeg")
        assert ws.receive_json()["status"] == "error"
        # a dot test with no face in view: every number is unknown, none is guessed
        ws.send_text(json.dumps({"type": "start_test", "targets": [[0.5, 0.5]], "distance_mm": 600}))
        header = json.dumps({"t_ms": 1300, "dot": None, "test": [0, True]}).encode()
        ws.send_bytes(struct.pack("<I", len(header)) + header + grey)
        assert ws.receive_json()["status"] == "no_face"
        ws.send_text(json.dumps({"type": "test_score"}))
        r = ws.receive_json()
        assert r["type"] == "test_score" and r["frames"] == 0 and set(r["values"]) == {m["id"] for m in COMPARE_METRICS}
        assert all(v is None for v in r["values"].values())
        ws.send_text(json.dumps({"type": "calibrate", "targets": TARGETS.tolist()}))
        r = ws.receive_json()
        assert r["type"] == "calibration" and r["ok"] is False and "only 0 of the 9 dots" in r["error"]
        # a calibration kept by the browser from an earlier session: checked before it is used
        kept = choose_calibration(*_samples(lambda t: t + [0.05, -0.03]), (1000, 500))
        for method, params, ok in (("offset", kept["params"], True), ("none", None, True),
                                   ("affine", kept["params"], False), ("offset", {"kind": "offset", "offset": "x"}, False),
                                   ("quadratic", None, False)):
            ws.send_text(json.dumps({"type": "use_calibration", "method": method, "params": params}))
            r = ws.receive_json()
            assert r["type"] == "calibration_set" and r["ok"] is ok, (method, r)
            assert ok or "Calibrate again" in r["error"]


def _dst(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
