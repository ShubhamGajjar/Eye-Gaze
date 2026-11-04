"""Simulated recordings that follow the data contract exactly.

Used by the tests, by ``pogbench make-example`` (``examples/session_example``), and by
teammates who need realistic session folders before real recordings exist. The simulator
goes through the same :class:`SessionWriter` as the recorder and mirrors the browser's
playback rules (``static/js/player.js``), so anything that passes on simulated data has
exercised the real file formats.

The synthetic camera image is a cartoon face whose irises follow the target with a
physiological lag; it is *not* detectable by MediaPipe and is not a gaze-training sample.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pogbench.collect.protocol import (
    ScreenGeom,
    compile_protocol,
    load_protocol,
    schedule_sha256,
    segment_position,
)
from pogbench.collect.writer import SessionWriter, app_info, finalize_session
from pogbench.contracts import (
    AppInfo,
    CameraInfo,
    CaptureInfo,
    Consent,
    Intrinsics,
    Participant,
    ProtocolRef,
    ScreenInfo,
    SessionMeta,
)


def _cartoon_frame(w: int, h: int, gaze: tuple[float, float] | None, flash: float, eyes_open: bool) -> bytes:
    img = np.full((h, w, 3), 70 + int(150 * flash), np.uint8)
    cx, cy, s = w // 2, int(h * 0.55), min(w, h) / 240
    cv2.ellipse(img, (cx, cy), (int(70 * s), int(92 * s)), 0, 0, 360, (150, 175, 205), -1)
    for side in (-1, 1):
        ex, ey = cx + int(side * 30 * s), cy - int(20 * s)
        cv2.ellipse(img, (ex, ey), (int(15 * s), int(9 * s if eyes_open else 1)), 0, 0, 360, (240, 240, 240), -1)
        if eyes_open and gaze is not None:
            # the raw camera image is not mirrored: looking to their right moves irises image-left
            dx = int(-(gaze[0] - 0.5) * 14 * s)
            dy = int((gaze[1] - 0.5) * 8 * s)
            cv2.circle(img, (ex + dx, ey + dy), int(6 * s), (60, 40, 30), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def simulate_session(
    out_dir: Path,
    protocol: str = "quick_check",
    *,
    seed: int = 0,
    participant_id: str = "SIM01",
    age_group: str = "adult",
    share: str = "private_kaggle",
    screen_css: tuple[float, float] = (1512.0, 982.0),
    px_per_mm: float = 5.0,
    camera_size: tuple[int, int] = (320, 240),
    fps: float = 30.0,
    refresh_hz: float = 60.0,
    probe_accuracy: float = 1.0,
    gaze_lag_ms: float = 250.0,
    flash_latency_ms: float = 60.0,
    session_id: str | None = None,
) -> Path:
    rng = np.random.default_rng(seed)
    proto = load_protocol(protocol)
    W, H = screen_css
    screen = ScreenGeom(width_css=W, height_css=H, px_per_mm=px_per_mm)
    schedule = compile_protocol(proto, screen, seed)
    cw, ch = camera_size
    minor = age_group != "adult"
    meta = SessionMeta(
        session_id=session_id or f"{participant_id}_sim{seed}",
        status="recording",
        participant=Participant(participant_id=participant_id, age_group=age_group,  # type: ignore[arg-type]
                                vision_correction="none"),
        consent=Consent(recording=True, share=share, guardian_consent=minor,  # type: ignore[arg-type]
                        child_assent=minor, obtained_by="simulator"),
        device_id="simulated-laptop",
        screen=ScreenInfo(width_css=W, height_css=H, screen_width_css=W, screen_height_css=H,
                          device_pixel_ratio=2.0, px_per_mm=px_per_mm, px_per_mm_source="manual",
                          refresh_hz=refresh_hz, color_depth=24, fullscreen=True),
        camera=CameraInfo(label="simulated camera", width=cw, height=ch, frame_rate=fps,
                          offset_mm=(W / px_per_mm / 2, -6.0), effects_checklist_confirmed=True,
                          intrinsics=Intrinsics(width=cw, height=ch, fx=cw * 0.7, fy=cw * 0.7,
                                                cx=cw / 2, cy=ch / 2, source="fov_prior")),
        capture=CaptureInfo(jpeg_quality=0.85, timestamp_source="rvfc_captureTime",
                            time_origin_epoch_ms=1.7e12, user_agent="pogbench-simulator", live_qc=False),
        protocol=ProtocolRef(name=proto.name, version=proto.version, profile=proto.profile, seed=seed,
                             schedule_sha256=schedule_sha256(schedule)),
        app=AppInfo(**app_info()),
    )
    root = Path(out_dir) / meta.session_id
    writer = SessionWriter(root, meta, schedule)

    events: list[dict[str, Any]] = []
    stim: list[dict[str, Any]] = []
    dt = 1000.0 / refresh_hz
    aspect = W / H
    t = 1000.0

    def ev(name: str, at: float, **f: Any) -> None:
        events.append({"t_ms": round(at, 3), "event": name, **f})

    def blank_row(at: float, phase: str, block: int | None) -> None:
        stim.append({"t_ms": round(at, 3), "block": block, "phase": phase, "visible": 0})

    ev("session_start", t)
    for block in schedule["blocks"]:
        b = block["index"]
        ev("block_start", t, block=b, data={"type": block["type"], "name": block["name"]})
        if block["type"] == "break":
            blank_row(t, "break", b)
            t += 2000
            ev("block_end", t, block=b)
            continue
        if block.get("instructions"):
            blank_row(t, "instructions", b)
            ev("instructions_on", t, block=b)
            t += 1200
            ev("instructions_off", t, block=b)
        for trial in block["trials"]:
            if trial.get("instructions"):
                blank_row(t, "instructions", b)
                t += 1000
            tr = trial["index"]
            ev("trial_start", t, block=b, trial=tr)
            t_trial = t
            for k, seg in enumerate(trial["segments"]):
                pos = segment_position(seg, 0.0, aspect)
                ev("segment_start", t, block=b, trial=tr,
                   x_norm=pos[0] if pos else None, y_norm=pos[1] if pos else None,
                   data={"segment": k, "kind": seg["kind"], "phase": seg["phase"]})
                if seg["kind"] == "flash":
                    ev("sync_flash_on", t, block=b, trial=tr)
                if seg["kind"] == "aoi":
                    ev("aoi_layout", t, block=b, trial=tr, condition=trial.get("condition", ""),
                       data={"aois": trial["aois"]})
                steps = max(1, math.ceil(seg["duration_ms"] / dt))
                for i in range(steps):
                    st_ms = i * dt
                    p = segment_position(seg, st_ms, aspect)
                    probe = trial.get("probe")
                    show_probe = bool(probe) and k == len(trial["segments"]) - 1 and (t + st_ms - t_trial) >= probe["at_ms"]
                    if show_probe and not any(e["event"] == "probe_on" and e.get("trial") == tr and e.get("block") == b for e in events[-50:]):
                        ev("probe_on", t + st_ms, block=b, trial=tr, data={"letter": probe["letter"]})
                    info = seg.get("direction", "") if seg["kind"] == "away" else ""
                    if seg["kind"] == "aoi" and st_ms >= seg["cue_at_ms"]:
                        info = trial["cue"]["aoi"]
                        if not any(e["event"] == "cue_on" and e.get("trial") == tr and e.get("block") == b for e in events[-20:]):
                            ev("cue_on", t + st_ms, block=b, trial=tr, aoi=info, data={"text": trial["cue"]["text"]})
                    stim.append({
                        "t_ms": round(t + st_ms, 3), "block": b, "trial": tr, "segment": k, "phase": seg["phase"],
                        "visible": int(p is not None), "x_norm": p[0] if p else None, "y_norm": p[1] if p else None,
                        "x_px": p[0] * W if p else None, "y_px": p[1] * H if p else None,
                        "radius_px": 20.0 if p else None, "probe": probe["letter"] if show_probe else "", "info": info,
                    })
                t += steps * dt
                if seg["kind"] == "flash":
                    ev("sync_flash_off", t, block=b, trial=tr)
            ev("trial_end", t, block=b, trial=tr, data={"aborted": False})
            if trial.get("probe"):
                on = next(e["t_ms"] for e in reversed(events) if e["event"] == "probe_on" and e.get("trial") == tr)
                correct = bool(rng.random() < probe_accuracy)
                letter = trial["probe"]["letter"]
                key = {"L": "ArrowLeft", "R": "ArrowRight"}[letter if correct else ("R" if letter == "L" else "L")]
                rt = float(rng.uniform(300, 550))
                ev("probe_response", on + rt, block=b, trial=tr,
                   data={"key": key, "letter": letter, "correct": correct, "rt_ms": round(rt)})
        ev("block_end", t, block=b)
    blank_row(t, "blank", None)
    ev("session_end", t)

    # Camera frames: 30 fps with a little jitter, gaze following the target after a lag.
    st_t = np.array([r["t_ms"] for r in stim])
    st_x = np.array([r.get("x_norm") if r.get("x_norm") is not None else np.nan for r in stim], dtype=float)
    st_y = np.array([r.get("y_norm") if r.get("y_norm") is not None else np.nan for r in stim], dtype=float)
    st_flash = np.array([r.get("phase") == "flash" for r in stim])
    frame_t = 900.0
    i = 0
    while frame_t < t + 300:
        j = int(np.searchsorted(st_t, frame_t - gaze_lag_ms, side="right") - 1)
        gaze = None if j < 0 or np.isnan(st_x[j]) else (st_x[j], st_y[j])
        jf = int(np.searchsorted(st_t, frame_t - flash_latency_ms, side="right") - 1)
        flash = 1.0 if jf >= 0 and st_flash[jf] else 0.0
        eyes_open = rng.random() > 0.03
        jpeg = _cartoon_frame(cw, ch, gaze, flash, eyes_open)
        writer.add_frame({"i": i, "t": round(frame_t, 3), "ts": "rvfc_captureTime", "cb": round(frame_t + 4, 3),
                          "mt": round(frame_t / 1000, 4), "pf": i + 1, "w": cw, "h": ch}, jpeg)
        i += 1
        frame_t += 1000.0 / fps + float(rng.normal(0, 0.8))

    events.sort(key=lambda e: e["t_ms"])
    writer.add_rows("events", events)
    writer.add_rows("stimulus", stim)
    writer.close()
    finalize_session(root, "complete")
    return root
