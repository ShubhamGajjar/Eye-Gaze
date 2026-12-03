"""The live demo's engine behind the browser UI: camera thread, face-check hints, and the
project's three parts in order (see live_session.py): record a session, play it back through
BlazeGaze, score it. Afterwards the fitted model can also run live on the webcam.

All state changes happen on the engine thread; the web server only sends commands and reads
snapshots, so there are no races on the tracker.
"""

from __future__ import annotations

import json
import platform
import queue
import secrets
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from webeyetrack.constants import (
    LEFT_EYELID_TOTAL_LANDMARKS,
    LEFT_IRIS_LANDMARKS,
    LEFTMOST_LANDMARK,
    RIGHT_EYELID_TOTAL_LANDMARKS,
    RIGHT_IRIS_LANDMARKS,
    RIGHTMOST_LANDMARK,
)

from gazert import MODEL_NAME, GazeCsvWriter, GazeSample, GazeTracker, Screen, Smoother, apply_map
from live_session import NOTES, LiveSession

MIN_CALIB_DOTS = 5  # calibration dots with the face found that part 2 needs

# Plain names for the live session's levels (eyegaze's adult_standard blocks).
LEVELS = {"sync_start": "Starting", "calibration_9pt": "Level 1 of 5 · big dots on a grid",
          "random_points": "Level 2 of 5 · dots anywhere", "saccades": "Level 3 of 5 · quick jumps",
          "small_edge_points": "Level 4 of 5 · small dots at the edges",
          "head_motion": "Level 5 of 5 · move your head, eyes on the dot",
          "validation_5pt": "Final check", "sync_end": "Finishing"}

# Face-check bounds: face width as a fraction of the image width. Loose on purpose; the
# camera's field of view is unknown, so these only catch "far too far / far too close".
FACE_MIN, FACE_MAX = 0.12, 0.45
GRAY_MS = 2000  # colourless video this long: shutter closed, camera switched off, or IR camera
NO_VIDEO_S = 3.0  # no frame at all this long: camera switched off or busy
CAMERA_OFF_HINT = ("The camera is not sending video. Open the privacy shutter or press the camera key "
                   "(F10 on many ASUS laptops), and close other apps that use the camera, such as Teams or Zoom.")


class Camera:
    """Webcam on a background thread; the engine always takes the newest frame."""

    REOPEN_S = 3.0  # reopen the device after this long without a frame

    def __init__(self, index: int = 0, size: tuple[int, int] = (1280, 720)):
        self.index, self.size = index, size
        self.cap = self._open()
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera {index}")
        self._last_ok = time.perf_counter()
        self._start()

    def _open(self) -> cv2.VideoCapture:
        backend = cv2.CAP_MSMF if platform.system() == "Windows" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _start(self) -> None:
        self.t0 = time.perf_counter()
        self._cond = threading.Condition()
        self._frame, self._t_ms, self.seq = None, 0.0, 0
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _read(self):
        ok, frame = self.cap.read()
        if ok:
            self._last_ok = time.perf_counter()
            return frame
        # A camera switched off with its key or shutter often stays dead until reopened, so
        # keep reopening it; the tracker then recovers when the camera comes back.
        if time.perf_counter() - self._last_ok > self.REOPEN_S:
            self.cap.release()
            self.cap = self._open()
            self._last_ok = time.perf_counter()
        return None

    def _run(self) -> None:
        while self._running:
            frame = self._read()
            if frame is None:
                time.sleep(0.005)
                continue
            with self._cond:
                self._frame, self._t_ms, self.seq = frame, self.now_ms(), self.seq + 1
                self._cond.notify_all()

    def next(self, after_seq: int, timeout: float = 1.0):
        """Newest frame with seq > after_seq: (seq, frame, t_ms), or None on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self.seq > after_seq, timeout):
                return None
            return self.seq, self._frame, self._t_ms

    def now_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        if hasattr(self, "cap"):
            self.cap.release()


class FolderCamera(Camera):
    """Plays a folder of .jpg frames (e.g. a eyegaze session) at 30 fps, looping, so the UI
    can be tried without a webcam. Read-only."""

    def __init__(self, folder: Path, fps: float = 30):
        self.files = sorted(Path(folder).glob("*.jpg"))
        if not self.files:
            raise SystemExit(f"No .jpg frames in {folder}")
        self._i, self._period, self._next_t = 0, 1 / fps, time.perf_counter()
        self._start()

    def _read(self):
        delay = self._next_t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._next_t = max(self._next_t + self._period, time.perf_counter() - self._period)
        frame = cv2.imread(str(self.files[self._i % len(self.files)]))
        self._i += 1
        return frame


def annotate(frame: np.ndarray, sample: GazeSample | None, width: int = 640) -> np.ndarray:
    """Mirrored preview with the tracked eye outlines and irises."""
    h = int(frame.shape[0] * width / frame.shape[1])
    view = cv2.flip(cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA), 1)
    if sample is not None and sample.result is not None:
        lm = sample.result.facial_landmarks[:, :2]
        pts = np.stack([(1 - lm[:, 0]) * width, lm[:, 1] * h], axis=1)  # mirror x like the view
        lid = (80, 220, 80) if sample.status == "ok" else (0, 200, 255)
        for ids in (LEFT_EYELID_TOTAL_LANDMARKS, RIGHT_EYELID_TOTAL_LANDMARKS):
            cv2.polylines(view, [pts[ids].astype(np.int32)], True, lid, 2, cv2.LINE_AA)
        for ids in (LEFT_IRIS_LANDMARKS, RIGHT_IRIS_LANDMARKS):
            c = pts[ids[0]]
            r = max(2.0, float(np.linalg.norm(pts[ids[1:]] - c, axis=1).mean()))
            cv2.circle(view, (int(c[0]), int(c[1])), int(round(r)), (40, 160, 255), 2, cv2.LINE_AA)
            cv2.circle(view, (int(c[0]), int(c[1])), 2, (40, 160, 255), -1)
    return view


class Engine:
    def __init__(self, camera: Camera, screen_cm: tuple[float, float], out_dir: Path,
                 raw_dir: Path | None = None, repo: Path | None = None):
        self.cam, self.out_dir = camera, Path(out_dir)
        self.raw_dir, self.repo = raw_dir, repo  # eyegaze's data/raw and repo root, for the recordings
        self.screen = Screen(1920, 1080, *screen_cm)  # px replaced by the browser's full-screen size
        self.tracker = GazeTracker(self.screen)
        self._cmds: queue.Queue[dict] = queue.Queue()
        self._cond = threading.Condition()
        self.seq, self.snapshot = 0, {}
        self.frame: np.ndarray | None = None
        self.sample: GazeSample | None = None

        # Part 1: check | record | saving | recorded. Parts 2 and 3: replay | fitting | scoring |
        # results. Then optionally the model live on the webcam: track | done.
        self.state = "check"
        self.calibrated = False
        self.calib_result: dict | None = None
        self.message: str | None = None
        self.summary: dict | None = None
        self.recording: dict | None = None  # part 1's result
        self.results: dict | None = None  # parts 2 and 3's result
        self._writer: GazeCsvWriter | None = None
        self._rec: dict = {}
        self._smoother = Smoother(self.screen)
        self._fps, self._last_t, self._gray_since = 0.0, None, None
        self._last_frame_wall = time.perf_counter()
        self._open_eyes: list[bool] = []
        self._live: LiveSession | None = None
        self._live_aborted = False
        self._replay: dict | None = None

        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- called from the web server ---------------------------------------------------
    def command(self, cmd: dict) -> None:
        self._cmds.put(cmd)

    def wait(self, after_seq: int, timeout: float = 1.0):
        """Newest (seq, snapshot, frame, sample) after after_seq, or None on timeout."""
        with self._cond:
            if not self._cond.wait_for(lambda: self.seq > after_seq, timeout):
                return None
            return self.seq, self.snapshot, self.frame, self.sample

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3)
        self._stop_recording()
        if self._live is not None and self.state in ("record", "saving"):  # quitting mid-recording: keep it
            self._live.finish_recording(aborted=True)
        self.cam.close()
        self.tracker.close()

    # -- engine thread ----------------------------------------------------------------
    def _loop(self) -> None:
        seq = 0
        while self._running:
            try:
                seq = self._step(seq)
            except Exception as e:  # noqa: BLE001 - keep the tracker alive and tell the page
                traceback.print_exc()
                error = f"{type(e).__name__}: {e}"
                if self.state == "record":  # save what was recorded so far
                    self._live_aborted, self.state = True, "saving"
                elif self.state == "saving":  # saving itself failed: give up on this recording
                    self._live, self.recording, self.state = None, {"error": error}, "recorded"
                elif self.state in ("replay", "fitting"):
                    self._replay, self.state = None, "recorded"
                elif self.state == "scoring":
                    self.results, self.state = {"error": error}, "results"
                self.message = f"Internal error: {error}"

    def _step(self, seq: int) -> int:
        self._handle_commands()
        if self.state == "saving":
            self._finish_recording()
        elif self.state == "fitting":
            self._fit()
        elif self.state == "scoring":
            self._finish_scoring()
        if self.state == "replay":  # part 2 reads the recording, not the camera
            self._replay_step()
            return seq
        got = self.cam.next(seq, timeout=0.5)
        if got is None:
            if time.perf_counter() - self._last_frame_wall > NO_VIDEO_S:
                self._publish_no_video()
            return seq
        self._last_frame_wall = time.perf_counter()
        new_seq, frame, t_ms = got
        dropped = new_seq - seq - 1 if seq else 0

        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        gray = bool((small[..., 0] == small[..., 1]).all() and (small[..., 1] == small[..., 2]).all())
        if not gray:
            self._gray_since = None
        elif self._gray_since is None:
            self._gray_since = t_ms

        t = time.perf_counter()
        sample = self.tracker.process(frame, t_ms)
        proc_ms = (time.perf_counter() - t) * 1000
        if self._last_t is not None:
            self._fps = 0.9 * self._fps + 0.1 * 1000 / max(t_ms - self._last_t, 1e-3)
        self._last_t = t_ms
        raw = sample.norm if sample.status == "ok" else None

        smooth = self._smoother.step(raw, t_ms / 1000)
        if self.state == "record" and self._live.on_frame(frame, t_ms, sample) is None:
            self.state = "saving"  # published first, so the page can say so; see _step
        if self.state == "track":
            self._writer.write(self._rec["frames"], t_ms, sample.status, raw, smoothed=False)
            self._writer.write(self._rec["frames"], t_ms, sample.status, smooth, smoothed=True)
            self._rec["frames"] += 1
            self._rec["last_t"] = t_ms
            self._rec["status"][sample.status] = self._rec["status"].get(sample.status, 0) + 1

        self._publish(frame, sample, self._snapshot(frame, sample, raw, smooth, proc_ms, dropped))
        return new_seq

    def _publish(self, frame, sample, snap: dict) -> None:
        with self._cond:
            self.frame, self.sample, self.snapshot = frame, sample, snap
            self.seq += 1
            self._cond.notify_all()

    def _republish(self) -> None:
        """A state change without a new frame (the fit, the final scores): tell the page first."""
        self._publish(self.frame, self.sample, {**self.snapshot, **self._parts(),
                                                "state": self.state, "message": self.message})

    def _set_screen(self, cmd: dict) -> None:
        if cmd.get("width_css") and cmd.get("height_css"):
            self.screen = Screen(int(cmd["width_css"]), int(cmd["height_css"]),
                                 self.screen.width_cm, self.screen.height_cm)

    def _handle_commands(self) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            action = cmd.get("action")
            self.message = None
            if action == "record" and self.state in ("check", "recorded", "results", "done"):
                self._start_record(cmd)
            elif action == "stop_record" and self.state == "record":
                self._live_aborted, self.state = True, "saving"
            elif action == "predict" and self.state in ("recorded", "results") and self._live is not None:
                self._start_replay()
            elif action == "stop_predict" and self.state == "replay":
                self._replay, self.state = None, "recorded"
            elif action == "track" and self.state in ("results", "done") and self.calibrated:
                self._set_screen(cmd)
                self._start_recording()
            elif action == "stop" and self.state == "track":
                self.summary = self._stop_recording()
                self.state = "done"
            elif action == "results" and self.state == "done" and self.results is not None:
                self.state = "results"
            elif action == "reset" and self.state in ("recorded", "results", "done"):
                self.state = "check"

    # -- part 1: data collection ---------------------------------------------------------
    def _start_record(self, cmd: dict) -> None:
        if self.raw_dir is None or self.repo is None:
            self.message = "Recording needs the eyegaze data folder (start the tracker with app.py)."
            return
        self._set_screen(cmd)
        size = (int(self.frame.shape[1]), int(self.frame.shape[0])) if self.frame is not None else (1280, 720)
        self._live = LiveSession(self.raw_dir, self.repo, self.screen, size,
                                 participant_id=f"DEMO-{secrets.token_hex(2).upper()}",
                                 model_note=f"{NOTES} Gaze model: BlazeGaze live.")
        self._live_aborted, self.recording, self.results, self._replay = False, None, None, None
        self.state = "record"

    def _finish_recording(self) -> None:
        self.recording = self._live.finish_recording(aborted=self._live_aborted)
        for b in self.recording["blocks"]:
            b["level"] = LEVELS.get(b["name"], b["name"].replace("_", " "))
        self.state = "recorded"

    # -- part 2: the model on the recording, part 3: its scores ----------------------------
    def _start_replay(self) -> None:
        live = self._live
        if not self.recording or self.recording.get("calibration_dots", 0) < MIN_CALIB_DOTS:
            self.message = "Your face wasn't found on enough of the first dots. Record again."
            return
        live.preds.clear()
        live.metrics = {}
        self.tracker.reset()
        self.calibrated, self.calib_result, self.results = False, None, None
        rows = live.labels
        calib_total = len({r["trial"] for r in rows if r["block_role"] == "calibration"
                           and not np.isnan(r["target_x_px"])})
        self._replay = {
            "i": 0, "n": len(rows), "t_first": rows[0]["t_ms"], "t_last": rows[-1]["t_ms"],
            "wall0": time.perf_counter(),
            # the landmarker follows the face over time, so its timestamps must keep increasing
            "offset": self.cam.now_ms() - rows[0]["t_ms"],
            "fitted": False, "dots": {}, "calib_frames": [], "calib_total": calib_total,
            "calib_used": 0, "proc_ms": 0.0,
        }
        self._smoother = Smoother(live.screen)
        self.state = "replay"

    def _replay_step(self) -> None:
        """Play the recording back through the model at the speed it was recorded."""
        r, live = self._replay, self._live
        if r["i"] >= r["n"]:
            self.state = "scoring"
            self._republish()
            return
        row = live.labels[r["i"]]
        delay = r["wall0"] + (row["t_ms"] - r["t_first"]) / 1000 - time.perf_counter()
        if delay > 0:
            time.sleep(min(delay, 0.05))  # short sleeps keep commands responsive
            return
        calib_block = row["block_role"] == "calibration"
        if not calib_block and not r["fitted"] and r["dots"]:
            self.state = "fitting"  # level 1 is over: fit, then predict this frame
            self._republish()
            return
        r["i"] += 1
        frame = cv2.imread(str(live.frame_path(row["frame_idx"])))
        if frame is None:  # dropped while recording (disk too slow)
            live.add_prediction(row["t_ms"], "no_frame", None, score=r["fitted"])
            return
        t = time.perf_counter()
        sample = self.tracker.process(frame, row["t_ms"] + r["offset"])
        proc_ms = (time.perf_counter() - t) * 1000
        r["proc_ms"] = 0.9 * r["proc_ms"] + 0.1 * proc_ms if r["proc_ms"] else proc_ms
        raw = sample.norm if sample.status == "ok" else None
        if calib_block and sample.status == "ok":
            r["calib_frames"].append((row["frame_idx"], sample.result))
            if row["label_valid_face"]:
                W, H = live.screen.width_px, live.screen.height_px
                target = np.array([row["target_x_px"] / W - 0.5, row["target_y_px"] / H - 0.5])
                r["dots"].setdefault(row["trial"], []).append((sample, target))
        live.add_prediction(row["t_ms"], sample.status, raw, score=r["fitted"])
        smooth = self._smoother.step(raw, row["t_ms"] / 1000)
        self._publish(frame, sample, self._snapshot(frame, sample, raw, smooth, proc_ms, 0))

    def _fit(self) -> None:
        """Fit the model to the person on level 1's dots, as eyegaze's own per-person calibration
        does: the adaptation gets one sample per dot, the one closest to that dot's mean
        prediction (as in the upstream demo), so a blink or a glance is not picked; the
        corrections get every second settled frame (neighbours are near duplicates)."""
        r, live = self._replay, self._live
        adapt, calib = ([], [], []), ([], [], [])
        for dot, items in r["dots"].items():
            for s, target in items[::2]:
                calib[0].append(s.result), calib[1].append(target), calib[2].append(dot)
            preds = np.array([s.norm for s, _ in items])
            best = int(np.argmin(np.linalg.norm(preds - preds.mean(axis=0), axis=1)))
            adapt[0].append(items[best][0].result), adapt[1].append(items[best][1]), adapt[2].append(dot)
        if len(r["dots"]) < MIN_CALIB_DOTS:
            self._replay, self.state = None, "recorded"
            self.message = (f"The model found your face on only {len(r['dots'])} of the first dots. "
                            "Record again with light in front of you.")
            return
        t = time.perf_counter()
        result = self.tracker.calibrate(adapt, calib)
        # Level 1 again with the fitted model, so its frames carry the fitted predictions too
        # (the metrics report them apart, as the in-sample fit).
        if r["calib_frames"]:
            idx = [i for i, _ in r["calib_frames"]]
            p = apply_map(self.tracker.correction,
                          self.tracker.head(self.tracker.features([res for _, res in r["calib_frames"]])))
            for i, norm in zip(idx, p, strict=True):
                live.set_prediction(i, norm)
        self.calib_result = {
            "model_name": MODEL_NAME, "screen": live.screen.__dict__, **result,
            "dots_used": len(r["dots"]), "dots_total": r["calib_total"],
            "samples_per_dot": [len(v) for v in r["dots"].values()],
            "fit_seconds": round(time.perf_counter() - t, 1),
            "fit_on": "the recording's calibration block (level 1) only",
            "note": ("heldout_error_cm: mean over the calibration dots of the median distance between "
                     "the dot and the estimate of a fit made without that dot; the method with the lowest "
                     "value was chosen and refitted on all dots"),
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.calibrated = True
        r.update(fitted=True, calib_used=len(r["dots"]), dots={}, calib_frames=[])
        row = live.labels[r["i"]]
        r["wall0"] = time.perf_counter() - (row["t_ms"] - r["t_first"]) / 1000  # carry on from here
        self._smoother = Smoother(live.screen)
        self.state = "replay"

    def _finish_scoring(self) -> None:
        self.results = {**self._live.finish_scoring(self.calib_result), "proc_ms": round(self._replay["proc_ms"], 1)}
        self._replay = None
        self.state = "results"

    # -- the model live on the webcam (after the results) -------------------------------
    def _start_recording(self) -> None:
        video_id = f"live_{datetime.now():%Y%m%d-%H%M%S}"
        run_dir = self.out_dir / video_id
        self._writer = GazeCsvWriter(run_dir / f"{video_id}.csv", video_id, self.screen)
        (run_dir / "calibration.json").write_text(json.dumps(self.calib_result, indent=2), encoding="utf-8")
        self._rec = {"video_id": video_id, "dir": run_dir, "frames": 0, "status": {},
                     "first_t": self.cam.now_ms(), "last_t": None}
        self._smoother = Smoother(self.screen)
        self.state = "track"

    def _stop_recording(self) -> dict | None:
        if self._writer is None:
            return None
        self._writer.close()
        self._writer = None
        r = self._rec
        secs = ((r["last_t"] or r["first_t"]) - r["first_t"]) / 1000
        n = r["frames"]
        return {
            "video_id": r["video_id"], "csv": str(r["dir"] / f"{r['video_id']}.csv"),
            "folder": str(r["dir"]), "frames": n, "seconds": round(secs, 1),
            "fps": round(n / secs, 1) if secs > 0 else 0.0,
            "tracked_pct": round(100 * r["status"].get("ok", 0) / n, 1) if n else 0.0,
            "status": r["status"],
            "screen": f"{self.screen.width_px} x {self.screen.height_px} px, "
                      f"{self.screen.width_cm:.1f} x {self.screen.height_cm:.1f} cm",
        }

    # -- what the page draws -----------------------------------------------------------
    def _publish_no_video(self) -> None:
        """Tell the page the camera sends nothing, instead of leaving it on "Starting"."""
        checks = {"face": False, "eyes_open": False, "size": None, "size_ok": False, "centred": False,
                  "fps_ok": False, "camera_gray": True}
        snap = {
            "state": self.state, "status": "no_face", "gaze": None, "gaze_smooth": None,
            "fps": 0.0, "proc_ms": 0.0, "dropped": 0, "timings": {}, "checks": checks,
            "hint": CAMERA_OFF_HINT, "ready": False, "camera": {"width": 0, "height": 0},
            "screen_cm": [round(self.screen.width_cm, 1), round(self.screen.height_cm, 1)],
            "message": self.message, "model": MODEL_NAME, **self._parts(),
        }
        self._publish(None, None, snap)

    def _snapshot(self, frame, sample: GazeSample, raw, smooth, proc_ms, dropped) -> dict:
        checks, hint = self._face_check(frame, sample)
        d = sample.durations_ms
        return {
            "state": self.state, "status": sample.status,
            "gaze": None if raw is None else [float(raw[0]), float(raw[1])],
            "gaze_smooth": None if smooth is None else [float(smooth[0]), float(smooth[1])],
            "fps": round(self._fps, 1), "proc_ms": round(proc_ms, 1), "dropped": dropped,
            "timings": {k: round(d.get(k, 0.0), 1) for k in ("landmark_detection", "prepare_input", "infer_pog")},
            "checks": checks, "hint": hint, "ready": checks["face"],
            "camera": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
            "screen_cm": [round(self.screen.width_cm, 1), round(self.screen.height_cm, 1)],
            "message": self.message, "model": MODEL_NAME, **self._parts(),
        }

    def _parts(self) -> dict:
        d = {"calibrated": self.calibrated, "calib_result": self.calib_result, "summary": self.summary,
             "recording": self.recording, "results": self.results}
        if self.state == "record" and self._live is not None:
            d["record"] = self._record_view(self._live)
        if self.state in ("replay", "fitting", "scoring") and self._replay is not None:
            d["replay"] = self._replay_view()
        if self.state == "track":
            r = self._rec
            d["rec"] = {"video_id": r["video_id"], "frames": r["frames"],
                        "seconds": round(((r["last_t"] or r["first_t"]) - r["first_t"]) / 1000, 1)}
        return d

    def _record_view(self, live: LiveSession) -> dict:
        """Part 1: the dot on screen now (as the recorder would draw it) and the recording's progress."""
        now = self.cam.now_ms()
        seg = live.segment_at(now)
        rel = now - live.t0 if live.t0 is not None else 0.0
        view = {"session_id": live.meta.session_id, "frames": live.n_frames, "seconds": round(rel / 1000, 1),
                "progress": min(1.0, rel / live.duration_ms) if live.duration_ms else 0.0}
        if seg is not None:
            view.update({"index": live.timeline.index(seg), "kind": seg.kind, "phase": seg.phase,
                         "level": LEVELS.get(seg.block_name, seg.block_name.replace("_", " ")),
                         "target": None if seg.x is None else [seg.x, seg.y],
                         "radius_px": (seg.radius_mm or 4.0) * live.ppm, "shrink_ms": seg.shrink_ms,
                         "elapsed_ms": round(rel - seg.start_ms, 1), "text": seg.text})
        return view

    def _replay_view(self) -> dict:
        """Parts 2 and 3: the recorded frame being predicted, where its dot was, and the scores."""
        r, live = self._replay, self._live
        row = live.labels[max(0, min(r["i"], r["n"]) - 1)]
        W, H = live.screen.width_px, live.screen.height_px
        has_target = not np.isnan(row["target_x_px"])
        phase = ("fitting" if self.state == "fitting" else "scoring" if self.state == "scoring"
                 else "predicting" if r["fitted"] else "learning")
        return {
            "frame": min(r["i"], r["n"]), "frames": r["n"], "phase": phase,
            "seconds": round((row["t_ms"] - r["t_first"]) / 1000, 1),
            "duration": round((r["t_last"] - r["t_first"]) / 1000, 1),
            "level": LEVELS.get(row["block_name"], row["block_name"].replace("_", " ")),
            "target": [row["target_x_px"] / W, row["target_y_px"] / H] if has_target else None,
            "target_px": [round(row["target_x_px"]), round(row["target_y_px"])] if has_target else None,
            "calib_dots": r["calib_used"] if r["fitted"] else len(r["dots"]), "calib_total": r["calib_total"],
            "proc_ms": round(r["proc_ms"], 1), "metrics": live.live_metrics(),
            "screen_px": [W, H],
        }

    def _face_check(self, frame, sample: GazeSample) -> tuple[dict, str]:
        face = sample.result is not None
        self._open_eyes = (self._open_eyes + [sample.status == "ok"])[-15:]
        eyes_open = face and sum(self._open_eyes) >= len(self._open_eyes) / 2
        size = centre = None
        if face:
            lm = sample.result.facial_landmarks
            size = float(abs(lm[LEFTMOST_LANDMARK, 0] - lm[RIGHTMOST_LANDMARK, 0]))
            centre = [float(lm[:, 0].mean()), float(lm[:, 1].mean())]
        size_ok = size is not None and FACE_MIN <= size <= FACE_MAX
        centred = centre is not None and 0.25 <= centre[0] <= 0.75 and 0.2 <= centre[1] <= 0.8
        fps_ok = self._fps >= 20
        checks = {"face": face, "eyes_open": bool(eyes_open), "size": size, "size_ok": size_ok,
                  "centred": centred, "fps_ok": fps_ok,
                  "camera_gray": self._gray_since is not None and self.cam.now_ms() - self._gray_since >= GRAY_MS}

        if checks["camera_gray"]:
            hint = CAMERA_OFF_HINT
        elif not face:
            hint = "No face found. Sit in front of the camera with your face in the picture."
        elif size < FACE_MIN:
            hint = "Move a little closer to the screen."
        elif size > FACE_MAX:
            hint = "Move back a little."
        elif not centred:
            hint = "Move so your face is in the middle of the picture."
        elif not eyes_open:
            hint = "Open your eyes, the tracker cannot see them."
        elif not fps_ok:
            hint = "The camera is slow. Add light in front of you or close other apps."
        else:
            hint = "Looks good. Click \"Start recording\" when you are ready."
        return checks, hint
