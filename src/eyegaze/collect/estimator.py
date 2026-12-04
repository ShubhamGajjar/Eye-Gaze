"""The Real-Time Estimator, part of the app: its status (``GET /api/estimator``) and the
WebSocket its page (``/estimator``) streams camera frames over (``/api/estimator/stream``).

The camera belongs to the browser, which turns it on only while the page uses it; this server
sees only the frames it is sent, runs BlazeGaze on them (``models/blazegaze/live.py``) and saves
nothing. Not during a recording: both would share the camera and the processor.

Frames are binary messages ``[uint32 little-endian header length][header JSON][JPEG]`` with the
header ``{"t_ms": capture time (browser clock), "dot": calibration dot index or null}``; each
gets one JSON reply. Text messages are commands: ``{"type": "screen", "px": [w, h], "mm": [w,
h]}``, ``{"type": "calibrate", "targets": [[x, y], ...]}``, ``{"type": "reset"}`` and
``{"type": "use_calibration", "method": ..., "params": ...}`` (a calibration the page kept from an
earlier session, answered with ``{"type": "calibration_set", "ok": ...}``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import struct
import threading
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from eyegaze.collect import assets
from eyegaze.config import Paths

BUSY = "A recording is in progress: open the Real-Time Estimator after it finishes."
NO_TORCH = "Needs PyTorch, which BlazeGaze runs on: uv sync --extra train"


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
        return {**status(), "calibration": calibration_plan(paths)}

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
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    header, jpeg = split_frame(msg["bytes"])
                    out = await asyncio.to_thread(est.process, jpeg, float(header["t_ms"]), header.get("dot"))
                    await ws.send_json({"type": "frame", "t_ms": header["t_ms"], **out})
                elif msg.get("text"):
                    cmd = json.loads(msg["text"])
                    if cmd["type"] == "screen":
                        est.set_screen(cmd["px"], cmd["mm"])
                    elif cmd["type"] == "reset":
                        est.reset_calibration()
                    elif cmd["type"] == "calibrate":
                        result = await asyncio.to_thread(est.calibrate, cmd["targets"])
                        await ws.send_json({"type": "calibration", **result})
                    elif cmd["type"] == "use_calibration":
                        result = est.use_calibration(cmd.get("method"), cmd.get("params"))
                        await ws.send_json({"type": "calibration_set", **result})
        except WebSocketDisconnect:
            pass  # the page was closed or left: its camera is already off
        finally:
            est.close()
