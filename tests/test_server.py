import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from eyegaze.collect.server import create_app, parse_frame_message


def _body(protocol="quick_check", **over):
    body = {
        "participant": {"participant_id": "T01", "age_group": "adult"},
        "consent": {"recording": True, "share": "private_kaggle", "obtained_by": "op"},
        "device_id": "test-laptop",
        "screen": {"width_css": 1512, "height_css": 982, "device_pixel_ratio": 2, "px_per_mm": 5.0,
                   "px_per_mm_source": "credit_card", "fullscreen": True},
        "camera": {"label": "cam", "width": 64, "height": 48, "frame_rate": 30, "offset_mm": [151.2, -6],
                   "effects_checklist_confirmed": True},
        "capture": {"jpeg_quality": 0.9, "timestamp_source": "pending", "time_origin_epoch_ms": 1.7e12,
                    "live_qc": False},
        "protocol_name": protocol,
        "seed": 5,
    }
    body.update(over)
    return body


def _frame(i, t):
    ok, jpg = cv2.imencode(".jpg", np.full((48, 64, 3), 100, np.uint8))
    header = json.dumps({"i": i, "t": t, "ts": "rvfc_captureTime", "cb": t + 3, "w": 64, "h": 48}).encode()
    return len(header).to_bytes(4, "little") + header + jpg.tobytes()


def test_frame_message_parsing():
    header, jpeg = parse_frame_message(_frame(3, 100.0))
    assert header["i"] == 3 and jpeg[:2] == b"\xff\xd8"


def test_protocols_and_info(paths):
    client = TestClient(create_app(paths))
    names = {p["name"] for p in client.get("/api/protocols").json()}
    assert {"adult_standard", "child_friendly", "quick_check"} <= names
    assert client.get("/api/info").json()["open_sessions"] == []
    home = client.get("/")
    assert home.status_code == 200 and 'href="/record"' in home.text and 'href="/viewer/"' in home.text
    assert 'href="/results"' in home.text
    record = client.get("/record")
    assert record.status_code == 200 and 'id="setup-form"' in record.text
    results = client.get("/results")
    assert results.status_code == 200 and "/static/js/results.js" in results.text
    assert 'href="/estimator"' in home.text  # the Real-Time Estimator, a page of this app
    assert 'id="recording-rows"' in client.get("/viewer/").text and "recording-rows" not in home.text  # the list is on the Viewer
    for asset in ("main.js", "home.js", "results.js"):
        assert client.get(f"/static/js/{asset}").status_code == 200


def test_device_profile_roundtrip_and_id_validation(paths):
    client = TestClient(create_app(paths))
    prof = client.get("/api/devices/my-laptop").json()
    prof.update(px_per_mm=5.04, camera_above_mm=5.5)
    saved = client.put("/api/devices/my-laptop", json=prof).json()
    assert saved["px_per_mm"] == 5.04 and saved["camera_above_mm"] == 5.5
    assert client.get("/api/devices/..%2Fetc").status_code in (404, 422)


def test_minor_without_guardian_consent_is_rejected(paths):
    client = TestClient(create_app(paths))
    body = _body(participant={"participant_id": "C01", "age_group": "child"})
    assert client.post("/api/sessions", json=body).status_code == 422


def test_full_recording_over_websocket(paths):
    client = TestClient(create_app(paths))
    created = client.post("/api/sessions", json=_body()).json()
    sid, sched = created["session_id"], created["schedule"]
    assert sched["protocol"]["seed"] == 5
    t0 = 1000.0
    with client.websocket_connect(f"/api/sessions/{sid}/stream") as ws:
        ws.send_text(json.dumps({"type": "events", "rows": [
            {"t_ms": t0, "event": "session_start"},
            {"t_ms": t0 + 1, "event": "block_start", "block": 0},
            {"t_ms": t0 + 2, "event": "sync_flash_on", "block": 0, "trial": 0},
        ]}))
        ws.send_text(json.dumps({"type": "stimulus", "rows": [
            {"t_ms": t0 + 2 + k * 16.7, "block": 1, "trial": 0, "segment": 0, "phase": "fixation", "visible": 1,
             "x_norm": 0.5, "y_norm": 0.5, "x_px": 756, "y_px": 491, "radius_px": 20, "info": ""}
            for k in range(60)
        ]}))
        for i in range(40):
            ws.send_bytes(_frame(i, t0 + i * 33.3))
        ws.send_text(json.dumps({"type": "events", "rows": [
            {"t_ms": t0 + 1200, "event": "block_end", "block": 0},
            {"t_ms": t0 + 1250, "event": "session_end", "extra_field": 7},
        ]}))
        ws.send_bytes(b"not a frame")
        assert ws.receive_json()["type"] in ("ack", "error")
        ws.send_text(json.dumps({"type": "finish", "status": "complete"}))
        msg = ws.receive_json()
        while msg["type"] != "finished":
            msg = ws.receive_json()
    assert msg["status"] == "complete"
    assert msg["stats"]["n_frames"] == 40
    root = paths.raw / sid
    assert len(list((root / "frames").glob("*.jpg"))) == 40
    events = (root / "events.csv").read_text()
    assert '"extra_field"' in events or "extra_field" in events  # unknown keys folded into data
    meta = json.loads((root / "meta.json").read_text())
    assert meta["status"] == "complete" and meta["capture"]["timestamp_source"] == "rvfc_captureTime"
    assert msg["validation"]["stats"]["frames"] == 40
    listed = client.get("/api/sessions").json()
    assert listed[0]["session_id"] == sid


def test_vendor_only_serves_whitelisted_assets(paths):
    client = TestClient(create_app(paths))
    assert client.get("/vendor/../../etc/passwd").status_code == 404
    assert client.get("/vendor/anything.js").status_code == 404


def test_cache_policy(paths):
    """Fonts are kept, pages and scripts re-checked (edits show at once), API answers never stored."""
    client = TestClient(create_app(paths))
    cc = lambda url: client.get(url).headers.get("cache-control")  # noqa: E731
    assert cc("/static/fonts/nunito-latin.woff2") == cc("/static/favicon.svg") == "public, max-age=604800"
    assert cc("/static/js/home.js") == cc("/static/css/app.css") == cc("/") == cc("/viewer/") == "no-cache"
    assert cc("/api/info") == cc("/api/protocols") == "no-store"
    js = client.get("/static/js/home.js")
    assert client.get("/static/js/home.js", headers={"if-none-match": js.headers["etag"]}).status_code == 304
