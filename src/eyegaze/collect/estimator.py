"""The Real-Time Estimator, part of the app: its status (``GET /api/estimator``) and the
WebSocket its page (``/estimator``) streams camera frames over (``/api/estimator/stream``).

The camera belongs to the browser, which turns it on only while the page uses it; this server
sees only the frames it is sent, runs BlazeGaze on them (``models/blazegaze/live.py``) and saves
nothing. Not during a recording: both would share the camera and the processor.

Frames are binary messages ``[uint32 little-endian header length][header JSON][JPEG]`` with the
header ``{"t_ms": capture time (browser clock), "dot": calibration dot index or null, "test":
[test dot index, settled] or null}``; each gets one JSON reply. Text messages are commands:
``{"type": "screen", "px": [w, h], "mm": [w, h]}``, ``{"type": "calibrate", "targets": [[x, y],
...]}``, ``{"type": "reset"}``, ``{"type": "use_calibration", "method": ..., "params": ...}`` (a
calibration the page kept from an earlier session, answered with ``{"type": "calibration_set",
"ok": ...}``), ``{"type": "start_test", "targets": [[x, y], ...], "distance_mm": ...}`` (a dot
test in the live estimate, ``LiveTest``) and ``{"type": "test_score"}`` (answered with
``{"type": "test_score", "frames": ..., "values": ...}``: the Results page's numbers so far).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import struct
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from eyegaze.collect import assets
from eyegaze.config import Paths
from eyegaze.contracts.trace import target_trace
from eyegaze.evaluation.metrics.cv import spatial_measures
from eyegaze.evaluation.metrics.direction import direction_measures
from eyegaze.evaluation.metrics.settings import MeasureSettings
from eyegaze.viewer.api import read_settings, settings_path
from eyegaze.viewer.metrics import COMPARE_METRICS, clean, headline_values

BUSY = "A recording is in progress: open the Real-Time Estimator after it finishes."
NO_TORCH = "Needs PyTorch, which BlazeGaze runs on: uv sync --extra train"
TEST_DWELL_MS = 2000  # each dot of the live dot test stays this long
FALLBACK_DISTANCE_MM = 600.0  # no face check (a kept calibration): degrees at 60 cm, as the viewer assumes


def calibration_plan(paths: Paths) -> dict[str, Any]:
    """The adult protocol's calibration block, so the dots look and time exactly as in Record."""
    from eyegaze.collect.protocol import REFERENCE_SCREEN, compile_protocol, list_protocols

    protocols = list_protocols(paths.user_protocols)
    protocol = protocols.get("adult_standard") or next(p for p in protocols.values() if p.profile == "adult")
    schedule = compile_protocol(protocol, REFERENCE_SCREEN, seed=0)
    block = next(b for b in schedule["blocks"] if b["role"] == "calibration")
    segments = [t["segments"][0] for t in block["trials"]]
    return {
        "protocol": protocol.name, "block": block["name"], "background": block["background"],
        "targets": [[s["x"], s["y"]] for s in segments],
        "dwell_ms": [s["duration_ms"] for s in segments],
        "shrink_ms": segments[0]["shrink_ms"],
        "settle_ms": block["trials"][0]["settle_ms"],
        "radius_mm": segments[0].get("radius_mm") or schedule["defaults"]["target_radius_mm"],
    }


def dot_test_plan(calibration: dict[str, Any]) -> dict[str, Any]:
    """The live dot test: one dot at the centre of each 3 × 3 tile (row by row, top-left first,
    as ``metrics/direction.py`` names them), settling as the calibration dots do."""
    return {"targets": [[(c + 0.5) / 3, (r + 0.5) / 3] for r in range(3) for c in range(3)],
            "dwell_ms": TEST_DWELL_MS, "settle_ms": calibration["settle_ms"]}


def no_score() -> dict[str, Any]:
    return {"frames": 0, "values": {m["id"]: None for m in COMPARE_METRICS}}


class LiveTest:
    """A dot test during the live estimate, scored as the Results page scores a recording: its
    frames become a labels table (where the dot was, settled or not, face and blink) and a
    prediction trace, and the pipeline's own ``spatial_measures`` and ``direction_measures`` run on
    them with the viewer's demonstration settings, read out by ``headline_values``. The estimate
    scored is the calibrated one before smoothing, as in a recording. Face and blink come from the
    same tracker as the estimate (a recording's come from annotate), so data loss is rarely above 0."""

    def __init__(self, targets: list[list[float]], screen_px: tuple[float, float], screen_mm: tuple[float, float],
                 distance_mm: float | None, settings: MeasureSettings) -> None:
        self.targets = [(float(x), float(y)) for x, y in targets]
        self.W, self.H = float(screen_px[0]), float(screen_px[1])
        self.px_per_mm = self.W / float(screen_mm[0])
        self.distance_mm = float(distance_mm) if distance_mm else FALLBACK_DISTANCE_MM
        self.settings = settings
        self.labels: list[dict[str, Any]] = []
        self.preds: list[dict[str, Any]] = []

    def add(self, t_ms: float, dot: int, settled: bool, out: dict[str, Any]) -> None:
        """One frame taken while test dot ``dot`` was on screen; ``out`` is ``LiveEstimator.process``'s answer."""
        if not 0 <= dot < len(self.targets):
            return
        x, y = self.targets[dot]
        status = str(out.get("status", "error"))
        face, blink = status in ("ok", "blink"), status == "blink"
        self.labels.append({
            "t_ms": t_ms, "block": 0, "trial": dot, "segment": 0, "phase": "fixation", "block_role": "",
            "block_name": "live_test", "target_x_px": x * self.W, "target_y_px": y * self.H,
            "label_valid": bool(settled), "face_found": face, "blink": blink,
            "label_valid_face": bool(settled) and face and not blink, "distance_mm": np.nan,
        })
        gaze = out.get("gaze") if status == "ok" else None
        self.preds.append({"t_ms": t_ms, "x_px": gaze[0] * self.W if gaze else np.nan,
                           "y_px": gaze[1] * self.H if gaze else np.nan, "status": status})

    def score(self) -> dict[str, Any]:
        """The Results page's numbers (``COMPARE_METRICS`` ids) over the test so far, JSON-safe."""
        if not self.labels:
            return no_score()
        labels, pred = pd.DataFrame(self.labels), pd.DataFrame(self.preds)
        ref = target_trace(labels)
        s = self.settings
        spatial = spatial_measures(ref, pred, labels, self.px_per_mm, self.distance_mm, s.spatial)
        thirds, tiles = (direction_measures(ref, pred, labels, [], self.W, self.H, s.spatial.max_pair_dt_ms,
                                            s.direction.boundary_margin, grid) for grid in ("thirds", "tiles"))
        frames = next((r["value"] for r in spatial if (r["scope"], r["metric"]) == ("evaluation", "frames")), 0)
        return clean({"frames": frames, "values": headline_values(spatial, thirds, tiles)})


def split_frame(message: bytes) -> tuple[dict[str, Any], bytes]:
    (n,) = struct.unpack_from("<I", message)
    return json.loads(message[4:4 + n].decode("utf-8")), message[4 + n:]


def mount_estimator(app: FastAPI, paths: Paths, recording: Callable[[], bool]) -> None:
    loaded: dict[str, Any] = {}
    load_lock = threading.Lock()

    def status() -> dict[str, Any]:
        if importlib.util.find_spec("torch") is None:
            return {"state": "unavailable", "error": NO_TORCH}
        if recording():
            return {"state": "busy", "error": BUSY}
        return {"state": "ready", "error": ""}

    def model():
        """The encoder and head, loaded on first use (a few seconds) and kept."""
        from eyegaze.models.blazegaze.live import LiveModel

        with load_lock:
            if "model" not in loaded:
                loaded["model"] = LiveModel(assets.blazegaze_model_path(paths.cache))
                loaded["face"] = assets.face_model_path(paths.cache)
            return loaded["model"], loaded["face"]

    @app.get("/api/estimator")
    def estimator_status() -> dict[str, Any]:
        plan = calibration_plan(paths)
        return {**status(), "calibration": plan, "test": dot_test_plan(plan), "metrics": COMPARE_METRICS}

    @app.websocket("/api/estimator/stream")
    async def estimator_stream(ws: WebSocket) -> None:
        from eyegaze.models.blazegaze.live import LiveEstimator

        await ws.accept()
        st = status()
        if st["state"] != "ready":
            await ws.send_json({"type": "error", "error": st["error"]})
            await ws.close()
            return
        try:
            mdl, face_model = await asyncio.to_thread(model)
            est = await asyncio.to_thread(LiveEstimator, mdl, face_model)
        except Exception as exc:  # noqa: BLE001 - the page shows why it cannot start
            await ws.send_json({"type": "error", "error": f"BlazeGaze could not start: {exc}"})
            await ws.close()
            return
        await ws.send_json({"type": "ready", "device": str(mdl.device)})
        test: LiveTest | None = None
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    header, jpeg = split_frame(msg["bytes"])
                    out = await asyncio.to_thread(est.process, jpeg, float(header["t_ms"]), header.get("dot"))
                    if test is not None and header.get("test"):
                        test.add(float(header["t_ms"]), int(header["test"][0]), bool(header["test"][1]), out)
                    await ws.send_json({"type": "frame", "t_ms": header["t_ms"], **out})
                elif msg.get("text"):
                    cmd = json.loads(msg["text"])
                    if cmd["type"] == "screen":
                        est.set_screen(cmd["px"], cmd["mm"])
                    elif cmd["type"] == "reset":
                        est.reset_calibration()
                        test = None
                    elif cmd["type"] == "calibrate":
                        result = await asyncio.to_thread(est.calibrate, cmd["targets"])
                        await ws.send_json({"type": "calibration", **result})
                    elif cmd["type"] == "use_calibration":
                        result = est.use_calibration(cmd.get("method"), cmd.get("params"))
                        await ws.send_json({"type": "calibration_set", **result})
                    elif cmd["type"] == "start_test":
                        test = LiveTest(cmd["targets"], est.screen_px, est.screen_mm, cmd.get("distance_mm"),
                                        read_settings(settings_path(paths)))
                    elif cmd["type"] == "test_score":
                        result = await asyncio.to_thread(test.score) if test else no_score()
                        await ws.send_json({"type": "test_score", **result})
        except WebSocketDisconnect:
            pass  # the page was closed or left: its camera is already off
        finally:
            est.close()
