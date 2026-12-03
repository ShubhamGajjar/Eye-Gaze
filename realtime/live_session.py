"""The live demo session: the project's three parts, one after the other, on the person at the webcam.

1. **Data collection (Shubham, workstream A):** the eyegaze recorder's own protocol
   (``adult_standard``, about a minute of still dots) is played, and every camera frame is saved
   with eyegaze's ``SessionWriter`` into ``data/raw/<session>/``, labelled with where the dot was.
   It is an ordinary recording: the eyegaze app's Viewer and Results open it like any other.
2. **Model prediction (Bhavya, workstream B):** the recording is played back through BlazeGaze.
   The model is fitted to the person on the recording's calibration block only (level 1, as in
   eyegaze's ``training/calibration.py``), then predicts the gaze in every frame.
3. **Metrics (Samuel, workstream C):** eyegaze's own metric functions (``target_trace``,
   ``spatial_measures``, ``direction_measures``) score the predictions against the dots, every
   second during the playback and once more at the end.

Differences from a recording made in the eyegaze recorder, all written into the session's
notes: frames are captured by this server, so ``t_ms`` is this server's clock (one clock for
frames, dots and events); the dot timing comes from the schedule as played here, so the
display's own delay is not measured; and there is no head-position check between levels.
"""

from __future__ import annotations

import contextlib
import json
import queue
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from eyegaze.checks.validate import validate_session
from eyegaze.collect.protocol import ScreenGeom, compile_protocol, load_protocol, schedule_sha256
from eyegaze.collect.writer import SessionWriter, app_info, finalize_session
from eyegaze.contracts import (
    AppInfo,
    CameraInfo,
    CaptureInfo,
    Consent,
    Participant,
    ProtocolRef,
    ScreenInfo,
    SessionMeta,
)
from eyegaze.contracts.tables import TARGET_PHASES
from eyegaze.contracts.trace import target_trace
from eyegaze.evaluation.metrics.cv import spatial_measures
from eyegaze.evaluation.metrics.direction import direction_measures
from eyegaze.evaluation.metrics.settings import MeasureSettings, load_settings
from eyegaze.geometry.camera import IRIS_DIAMETER_MM, intrinsics_from_fov

from gazert import GazeSample, Screen

PROTOCOL = "adult_standard"
MODEL_SOURCE = "model:blazegaze_live"
JPEG_QUALITY = 0.9
METRICS_EVERY_S = 1.0
FALLBACK_DISTANCE_MM = 600.0  # as in the eyegaze viewer, when no iris distance is known
EYE_R_IRIS, EYE_L_IRIS = [468, 469, 470, 471, 472], [473, 474, 475, 476, 477]
NOTES = ("Live demo session (realtime/live_session.py): frames captured by the realtime server, "
         "so t_ms is that server's clock; dot times are the schedule as played there (display delay "
         "not measured); no head-position check between levels.")


@dataclass(frozen=True)
class Segment:
    start_ms: float
    end_ms: float
    block: int
    trial: int
    segment: int
    kind: str
    phase: str
    role: str
    block_name: str
    block_type: str
    settle_ms: float
    x: float | None  # target position as a screen fraction, or None
    y: float | None
    radius_mm: float | None
    shrink_ms: float
    text: str


def flatten(schedule: dict[str, Any]) -> list[Segment]:
    """The compiled protocol as one timeline of segments, back to back."""
    out, t = [], 0.0
    for block in schedule["blocks"]:
        for trial in block.get("trials", []):
            for k, seg in enumerate(trial["segments"]):
                dur = float(seg["duration_ms"])
                hold = seg["kind"] == "hold"
                out.append(Segment(
                    start_ms=t, end_ms=t + dur, block=block["index"], trial=trial["index"], segment=k,
                    kind=seg["kind"], phase=seg["phase"], role=block.get("role") or "",
                    block_name=block["name"], block_type=block["type"], settle_ms=float(trial.get("settle_ms", 500)),
                    x=seg["x"] if hold else None, y=seg["y"] if hold else None,
                    radius_mm=seg.get("radius_mm"), shrink_ms=float(seg.get("shrink_ms", 0) or 0),
                    text=seg.get("text", "") or "",
                ))
                t += dur
    return out


def first_card(schedule: dict[str, Any]) -> str:
    return next((b["instructions"] for b in schedule["blocks"] if b.get("instructions")), "")


def iris_distance_mm(landmarks: np.ndarray, w: int, h: int, fx: float) -> float | None:
    """Eye-to-camera distance from the iris size (11.7 mm), as eyegaze's annotate does."""
    p = landmarks[:, :2] * (w, h)

    def diameter(ids: list[int]) -> float:
        return float(2 * np.mean(np.linalg.norm(p[ids[1:]] - p[ids[0]], axis=1)))

    d_r, d_l = diameter(EYE_R_IRIS), diameter(EYE_L_IRIS)
    if min(d_r, d_l) <= 0:
        return None
    iris = max(d_r, d_l) if abs(d_r - d_l) / max(d_r, d_l) > 0.25 else (d_r + d_l) / 2
    return float(fx * IRIS_DIAMETER_MM / iris)


def read_settings(repo: Path) -> MeasureSettings:
    path = repo / "configs" / "metrics" / "demonstration.yaml"  # the viewer's settings
    return load_settings(path) if path.is_file() else MeasureSettings()


def summarize(spatial: list[dict], thirds: dict, tiles: dict) -> dict[str, Any]:
    """The headline numbers, read from the metric functions' own rows (never recomputed)."""
    sp = {(r["scope"], r["metric"]): r for r in spatial}

    def val(scope: str, metric: str):
        r = sp.get((scope, metric))
        return None if r is None or r.get("value") is None else float(r["value"])

    main = sp.get(("evaluation", "error_deg_median"))
    return {
        "frames_scored": val("evaluation", "frames"),
        "error_mm": val("evaluation", "error_mm_median"),
        "error_deg": val("evaluation", "error_deg_median"),
        "precision_deg": val("evaluation", "precision_rms_s2s_deg"),
        "data_loss": val("evaluation", "data_loss"),
        "onset_lag_ms": val("dot onsets", "onset_lag_ms"),
        "third_accuracy": thirds.get("accuracy"),
        "tile_accuracy": tiles.get("accuracy"),
        "calibration_fit_deg": val("calibration (in-sample fit)", "error_deg_median"),
        "unavailable_reason": main.get("reason", "") if main and main.get("value") is None else "",
    }


class LiveSession:
    def __init__(self, raw_dir: Path, repo: Path, screen: Screen, camera_size: tuple[int, int],
                 participant_id: str, model_note: str, protocol: str = PROTOCOL):
        self.screen, self.repo = screen, repo
        W, H = float(screen.width_px), float(screen.height_px)
        self.ppm = W / (screen.width_cm * 10)
        seed = secrets.randbelow(2**31)
        proto = load_protocol(protocol)
        self.schedule = compile_protocol(proto, ScreenGeom(width_css=W, height_css=H, px_per_mm=self.ppm), seed)
        self.timeline = flatten(self.schedule)
        self.duration_ms = self.timeline[-1].end_ms if self.timeline else 0.0
        self.card = first_card(self.schedule)
        self.settings = read_settings(repo)
        cw, ch = camera_size
        self.K = intrinsics_from_fov(cw, ch)
        now = datetime.now()
        session_id = f"{participant_id}_{now:%Y%m%d-%H%M%S}_{secrets.token_hex(2)}"
        self.meta = SessionMeta(
            session_id=session_id, status="recording",
            participant=Participant(participant_id=participant_id, age_group="adult", notes=model_note[:500]),
            consent=Consent(recording=True, share="team_only", obtained_by="live-demo"),
            device_id="live-demo",
            screen=ScreenInfo(width_css=W, height_css=H, screen_width_css=W, screen_height_css=H,
                              device_pixel_ratio=1.0, px_per_mm=self.ppm, px_per_mm_source="default",
                              refresh_hz=60.0, color_depth=24, fullscreen=True),
            camera=CameraInfo(label="webcam (realtime server)", width=cw, height=ch, frame_rate=30.0,
                              offset_mm=(screen.width_cm * 10 / 2, -6.0), effects_checklist_confirmed=False,
                              intrinsics=self.K),
            capture=CaptureInfo(jpeg_quality=JPEG_QUALITY, timestamp_source="server_capture",
                                time_origin_epoch_ms=time.time() * 1000, user_agent="realtime live demo",
                                live_qc=False),
            protocol=ProtocolRef(name=proto.name, version=proto.version, profile=proto.profile, seed=seed,
                                 schedule_sha256=schedule_sha256(self.schedule)),
            app=AppInfo(**app_info()),
        )
        self.root = Path(raw_dir) / session_id
        self.writer = SessionWriter(self.root, self.meta, self.schedule)
        self.t0: float | None = None
        self.n_frames = 0
        self.labels: list[dict[str, Any]] = []
        self.preds: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._frames: queue.Queue = queue.Queue(maxsize=120)
        self._encoder = threading.Thread(target=self._encode, daemon=True)
        self._encoder.start()
        self._last_metrics = 0.0
        self._scoring = False

    # -- per frame -------------------------------------------------------------------------
    def segment_at(self, t_ms: float) -> Segment | None:
        if self.t0 is None:
            return None
        rel = t_ms - self.t0
        for seg in self.timeline:  # ~60 segments: a scan is fine
            if seg.start_ms <= rel < seg.end_ms:
                return seg
        return None

    def on_frame(self, frame: np.ndarray, t_ms: float, sample: GazeSample) -> Segment | None:
        """Record and label one frame; returns the segment on screen, or None once finished."""
        if self.t0 is None:
            self.t0 = t_ms
        seg = self.segment_at(t_ms)
        if seg is None:
            return None
        i = self.n_frames
        self.n_frames += 1
        with contextlib.suppress(queue.Full):  # disk too slow: drop it from the recording
            self._frames.put_nowait((i, t_ms, frame))
        W, H = self.screen.width_px, self.screen.height_px
        face = sample.result is not None
        blink = sample.status == "blink"
        settled = (seg.x is not None and seg.phase in TARGET_PHASES
                   and (t_ms - self.t0 - seg.start_ms) >= seg.settle_ms)
        dist = None
        if face:
            fh, fw = frame.shape[:2]
            dist = iris_distance_mm(sample.result.facial_landmarks, fw, fh, self.K.fx * fw / self.K.width)
        self.labels.append({
            "frame_idx": i, "t_ms": t_ms, "block": seg.block, "trial": seg.trial, "segment": seg.segment,
            "phase": seg.phase, "block_role": seg.role, "block_name": seg.block_name,
            "target_x_px": seg.x * W if seg.x is not None else np.nan,
            "target_y_px": seg.y * H if seg.y is not None else np.nan,
            "label_valid": settled, "face_found": face, "blink": blink,
            "label_valid_face": settled and face and not blink,
            "distance_mm": dist if dist is not None else np.nan,
        })
        return seg

    def frame_path(self, i: int) -> Path:
        return self.root / f"frames/{i:06d}.jpg"

    # -- part 2: the model's predictions, frame by frame --------------------------------------
    def add_prediction(self, t_ms: float, status: str, norm, score: bool) -> None:
        """The prediction for the next recorded frame (in recording order); ``norm`` is the
        centred screen fraction or None. With ``score``, the metrics are refreshed about once a
        second in the background."""
        self.preds.append(self._pred_row(t_ms, status, norm))
        if score and time.perf_counter() - self._last_metrics > METRICS_EVERY_S and not self._scoring:
            self._last_metrics = time.perf_counter()
            self._scoring = True
            threading.Thread(target=self._score_async, args=(len(self.preds),), daemon=True).start()

    def set_prediction(self, i: int, norm) -> None:
        """Replace the prediction of frame ``i`` (the calibration block, once the fit is known)."""
        self.preds[i] = self._pred_row(self.preds[i]["t_ms"], "ok", norm)

    def _pred_row(self, t_ms: float, status: str, norm) -> dict[str, Any]:
        W, H = self.screen.width_px, self.screen.height_px
        ok = norm is not None
        return {"t_ms": t_ms, "x_px": (norm[0] + 0.5) * W if ok else np.nan,
                "y_px": (norm[1] + 0.5) * H if ok else np.nan,
                "status": status, "valid": ok, "confidence": np.nan, "source": MODEL_SOURCE}

    def _encode(self) -> None:
        q = int(JPEG_QUALITY * 100)
        while True:
            item = self._frames.get()
            if item is None:
                return
            i, t_ms, frame = item
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                h, w = frame.shape[:2]
                self.writer.add_frame({"i": i, "t": round(t_ms, 3), "ts": "server_capture", "cb": round(t_ms, 3),
                                       "mt": round(t_ms / 1000, 4), "pf": i + 1, "w": w, "h": h}, jpg.tobytes())

    # -- metrics (eyegaze's functions) -------------------------------------------------------
    def score(self, n: int | None = None) -> dict[str, Any]:
        n = len(self.preds) if n is None else n
        labels = pd.DataFrame(self.labels[:n])
        pred = pd.DataFrame(self.preds[:n])
        if labels.empty:
            return {}
        W, H = float(self.screen.width_px), float(self.screen.height_px)
        ref = target_trace(labels)
        spatial = spatial_measures(ref, pred, labels, self.ppm, FALLBACK_DISTANCE_MM, self.settings.spatial)
        thirds, tiles = (direction_measures(ref, pred, labels, [], W, H, self.settings.spatial.max_pair_dt_ms,
                                            self.settings.direction.boundary_margin, grid)
                         for grid in ("thirds", "tiles"))
        return {**summarize(spatial, thirds, tiles), "spatial": spatial}

    def _score_async(self, n: int) -> None:
        try:
            m = self.score(n)
            with self._lock:
                self.metrics = {k: v for k, v in m.items() if k != "spatial"}
        except Exception as exc:  # noqa: BLE001 - live numbers must never stop the session
            with self._lock:
                self.metrics = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            self._scoring = False

    def live_metrics(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.metrics)

    # -- end of each part ------------------------------------------------------------------
    def finish_recording(self, aborted: bool = False) -> dict[str, Any]:
        """Part 1 done: write the recorder's tables, close the session and run eyegaze's checks."""
        self._frames.put(None)
        self._encoder.join(timeout=30)
        stim, events = self._tables()
        self.writer.add_rows("events", events)
        self.writer.add_rows("stimulus", stim)
        self.writer.close()
        finalize_session(self.root, "aborted" if aborted else "complete")
        report = validate_session(self.root, write=True)
        labels = pd.DataFrame(self.labels)
        blocks, calib_dots = [], 0
        if not labels.empty:
            for name, b in labels.groupby("block_name", sort=False):
                dots = int(b.loc[b["target_x_px"].notna(), "trial"].nunique())
                blocks.append({"name": name, "frames": len(b), "dots": dots,
                               "seconds": round((b["t_ms"].iloc[-1] - b["t_ms"].iloc[0]) / 1000, 1)})
            usable = labels[(labels["block_role"] == "calibration") & labels["label_valid_face"]]
            calib_dots = int(usable["trial"].nunique())
        files = [{"name": p.name + ("/" if p.is_dir() else ""),
                  "what": f"{len(list(p.glob('*.jpg')))} JPEG images" if p.is_dir()
                  else f"{max(1, round(p.stat().st_size / 1024))} KB"}
                 for p in sorted(self.root.iterdir())]
        secs = (self.labels[-1]["t_ms"] - self.labels[0]["t_ms"]) / 1000 if len(self.labels) > 1 else 0.0
        return {"session_id": self.meta.session_id, "folder": str(self.root), "frames": self.n_frames,
                "seconds": round(secs, 1), "fps": round(self.n_frames / secs, 1) if secs else 0.0,
                "valid": report.ok, "validation_errors": report.errors[:5], "aborted": aborted,
                "blocks": blocks, "calibration_dots": calib_dots, "files": files}

    def finish_scoring(self, calibration: dict[str, Any]) -> dict[str, Any]:
        """Parts 2 and 3 done: the final scores, saved next to the recording."""
        final = self.score()
        spatial = final.pop("spatial", [])
        (self.root / "live_metrics.json").write_text(json.dumps(
            {"model": MODEL_SOURCE, "notes": NOTES, "calibration": calibration, "summary": final,
             "spatial": spatial}, indent=2, default=float), encoding="utf-8")
        pd.DataFrame(self.preds).to_csv(self.root / "live_gaze_trace.csv", index=False)
        ok = sum(bool(p["valid"]) for p in self.preds)
        return {"metrics": final, "frames_predicted": len(self.preds),
                "tracked_pct": round(100 * ok / len(self.preds), 1) if self.preds else 0.0,
                "files": ["live_gaze_trace.csv", "live_metrics.json"]}

    def _tables(self) -> tuple[list[dict], list[dict]]:
        """stimulus.csv (one row per 60 Hz refresh, as the recorder writes it) and events.csv,
        from the schedule as played. Stops at the last recorded frame if the session ended early."""
        W, H = self.screen.width_px, self.screen.height_px
        t0 = self.t0 or 0.0
        last = self.labels[-1]["t_ms"] if self.labels else t0
        stim, events = [], [{"t_ms": t0, "event": "session_start"}]
        block = None
        for seg in self.timeline:
            s, e = t0 + seg.start_ms, t0 + seg.end_ms
            if s > last:
                break
            if seg.block != block:
                if block is not None:
                    events.append({"t_ms": s, "event": "block_end", "block": block})
                block = seg.block
                events.append({"t_ms": s, "event": "block_start", "block": seg.block,
                               "data": {"type": seg.block_type, "name": seg.block_name}})
            if seg.segment == 0:
                events.append({"t_ms": s, "event": "trial_start", "block": seg.block, "trial": seg.trial})
            events.append({"t_ms": s, "event": "segment_start", "block": seg.block, "trial": seg.trial,
                           "x_norm": seg.x, "y_norm": seg.y,
                           "data": {"segment": seg.segment, "kind": seg.kind, "phase": seg.phase}})
            if seg.kind == "flash":
                events += [{"t_ms": s, "event": "sync_flash_on", "block": seg.block, "trial": seg.trial},
                           {"t_ms": e, "event": "sync_flash_off", "block": seg.block, "trial": seg.trial}]
            radius = seg.radius_mm * self.ppm if seg.radius_mm else None
            for t in np.arange(s, min(e, last + 1), 1000 / 60):
                stim.append({"t_ms": round(float(t), 3), "block": seg.block, "trial": seg.trial,
                             "segment": seg.segment, "phase": seg.phase, "visible": int(seg.x is not None),
                             "x_norm": seg.x, "y_norm": seg.y,
                             "x_px": seg.x * W if seg.x is not None else None,
                             "y_px": seg.y * H if seg.y is not None else None,
                             "radius_px": radius, "info": ""})
            next_seg_trial = seg.segment == len([x for x in self.timeline if x.block == seg.block
                                                 and x.trial == seg.trial]) - 1
            if next_seg_trial:
                events.append({"t_ms": min(e, last), "event": "trial_end", "block": seg.block, "trial": seg.trial,
                               "data": {"aborted": e > last}})
        if block is not None:
            events.append({"t_ms": min(last, t0 + self.duration_ms), "event": "block_end", "block": block})
        events.append({"t_ms": last, "event": "session_end"})
        events.sort(key=lambda r: r["t_ms"])
        return stim, events
