"""The live gaze engine behind the browser UI: camera thread, BlazeGaze on every frame,
face-check hints, the 9-point calibration, per-frame CSV logging, and the latest state.

All state changes happen on the engine thread; the web server only sends commands and reads
snapshots, so there are no races on the tracker.
"""

from __future__ import annotations

import json
import platform
import queue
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

from gazert import MODEL_NAME, GazeCsvWriter, GazeSample, GazeTracker, Screen, Smoother

# Same layout and timing as pogbench's adult protocol: the 9-point calibration grid, then the
# separate 5-point validation block, here used to measure accuracy and pick the method.
GRID = np.array([(x, y) for y in (0.06, 0.5, 0.94) for x in (0.06, 0.5, 0.94)])
CHECK = np.array([(0.5, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)])
SHRINK_MS, SETTLE_MS, DWELL_MS, CHECK_DWELL_MS = 400, 500, 1800, 1500
DOTS = [("calibrate", t, DWELL_MS) for t in GRID] + [("check", t, CHECK_DWELL_MS) for t in CHECK]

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
    """Plays a folder of .jpg frames (e.g. a pogbench session) at 30 fps, looping, so the UI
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
    def __init__(self, camera: Camera, screen_cm: tuple[float, float], out_dir: Path):
        self.cam, self.out_dir = camera, Path(out_dir)
        self.screen = Screen(1920, 1080, *screen_cm)  # px replaced by the browser's full-screen size
        self.tracker = GazeTracker(self.screen)
        self._cmds: queue.Queue[dict] = queue.Queue()
        self._cond = threading.Condition()
        self.seq, self.snapshot = 0, {}
        self.frame: np.ndarray | None = None
        self.sample: GazeSample | None = None

        self.state = "check"  # check | calib | calibrated | track | done
        self.calibrated = False
        self.calib_result: dict | None = None
        self.message: str | None = None
        self.summary: dict | None = None
        self._point_i, self._point_t0, self._per_point = 0, 0.0, []
        self._writer: GazeCsvWriter | None = None
        self._rec: dict = {}
        self._smoother = Smoother(self.screen)
        self._fps, self._last_t, self._gray_since = 0.0, None, None
        self._last_frame_wall = time.perf_counter()
        self._open_eyes: list[bool] = []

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
                if self.state in ("calib", "computing"):
                    self.state = "calibrated" if self.calibrated else "check"
                self.message = f"Internal error: {type(e).__name__}: {e}"

    def _step(self, seq: int) -> int:
        self._handle_commands()
        if self.state == "computing":
            self._complete_calibration()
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

        if self.state == "calib":
            self._calibration_step(sample)
        smooth = self._smoother.step(raw, t_ms / 1000)
        if self.state == "track":
            self._writer.write(self._rec["frames"], t_ms, sample.status, raw, smoothed=False)
            self._writer.write(self._rec["frames"], t_ms, sample.status, smooth, smoothed=True)
            self._rec["frames"] += 1
            self._rec["last_t"] = t_ms
            self._rec["status"][sample.status] = self._rec["status"].get(sample.status, 0) + 1

        snap = self._snapshot(frame, sample, raw, smooth, proc_ms, dropped)
        with self._cond:
            self.frame, self.sample, self.snapshot = frame, sample, snap
            self.seq += 1
            self._cond.notify_all()
        return new_seq

    def _handle_commands(self) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            action = cmd.get("action")
            self.message = None
            if action == "calibrate" and self.state in ("check", "calibrated", "done"):
                if cmd.get("width_css") and cmd.get("height_css"):
                    self.screen = Screen(int(cmd["width_css"]), int(cmd["height_css"]),
                                         self.screen.width_cm, self.screen.height_cm)
                self.state, self._point_i, self._point_t0 = "calib", 0, self.cam.now_ms()
                self._per_point = [[] for _ in DOTS]
            elif action == "cancel" and self.state == "calib":
                self.state = "calibrated" if self.calibrated else "check"
            elif action == "track" and self.state in ("calibrated", "done") and self.calibrated:
                if cmd.get("width_css") and cmd.get("height_css"):
                    self.screen = Screen(int(cmd["width_css"]), int(cmd["height_css"]),
                                         self.screen.width_cm, self.screen.height_cm)
                self._start_recording()
            elif action == "stop" and self.state == "track":
                self.summary = self._stop_recording()
                self.state = "done"
            elif action == "reset" and self.state != "track":
                self.state = "check"

    def _calibration_step(self, sample: GazeSample) -> None:
        phase, _, dwell = DOTS[self._point_i]
        e = self.cam.now_ms() - self._point_t0
        if e >= SETTLE_MS and sample.status == "ok":
            self._per_point[self._point_i].append(sample)
        if e < dwell:
            return
        self._point_i, self._point_t0 = self._point_i + 1, self.cam.now_ms()
        if self._point_i == len(DOTS):
            self.state = "computing"  # published first, so the page can say so; see _step

    def _complete_calibration(self) -> None:
        result = self._finish_calibration()
        if result is None:
            self.state = "calibrated" if self.calibrated else "check"
            self.message = ("Calibration failed: your face was not tracked on enough dots. "
                            "Check the lighting and try again.")
        else:
            self.calibrated, self.calib_result, self.state = True, result, "calibrated"
            self._smoother = Smoother(self.screen)

    def _finish_calibration(self) -> dict | None:
        counts = [len(s) for s in self._per_point]
        adapt, calib, check = ([], [], []), ([], [], []), ([], [], [])
        for i, ((phase, target, _), samples) in enumerate(zip(DOTS, self._per_point)):
            if not samples:
                continue
            t = target - 0.5  # [0, 1] screen fraction → centred norm
            dest = calib if phase == "calibrate" else check
            for s in samples[::2]:  # every second frame: neighbours are near duplicates, and it halves the wait
                dest[0].append(s.result), dest[1].append(t), dest[2].append(i)
            if phase == "calibrate":
                # The adaptation gets one sample per dot: the one closest to that dot's mean
                # prediction (as in the upstream demo), so a blink or a glance is not picked.
                preds = np.array([s.norm for s in samples])
                best = int(np.argmin(np.linalg.norm(preds - preds.mean(axis=0), axis=1)))
                adapt[0].append(samples[best].result), adapt[1].append(t), adapt[2].append(i)
        if len(set(calib[2])) < 3 or len(set(check[2])) < 3:
            return None
        result = self.tracker.calibrate(adapt, calib, check)
        return {
            "model_name": MODEL_NAME, "screen": self.screen.__dict__, **result,
            "samples_per_dot": counts,
            "dots": [{"phase": p, "target": t.tolist()} for p, t, _ in DOTS],
            "note": ("check_error_cm: mean over the check dots of the median distance between the dot "
                     "and the gaze estimate; the method with the lowest value was chosen"),
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
        }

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

    def _publish_no_video(self) -> None:
        """Tell the page the camera sends nothing, instead of leaving it on "Starting"."""
        checks = {"face": False, "eyes_open": False, "size": None, "size_ok": False, "centred": False,
                  "fps_ok": False, "camera_gray": True}
        snap = {
            "state": self.state, "status": "no_face", "gaze": None, "gaze_smooth": None,
            "fps": 0.0, "proc_ms": 0.0, "dropped": 0, "timings": {}, "checks": checks,
            "hint": CAMERA_OFF_HINT, "ready": False, "camera": {"width": 0, "height": 0},
            "screen_cm": [round(self.screen.width_cm, 1), round(self.screen.height_cm, 1)],
            "calibrated": self.calibrated, "calib_result": self.calib_result,
            "message": self.message, "summary": self.summary, "model": MODEL_NAME,
        }
        with self._cond:
            self.frame, self.sample, self.snapshot = None, None, snap
            self.seq += 1
            self._cond.notify_all()

    def _snapshot(self, frame, sample: GazeSample, raw, smooth, proc_ms, dropped) -> dict:
        checks, hint = self._face_check(frame, sample)
        d = sample.durations_ms
        snap = {
            "state": self.state, "status": sample.status,
            "gaze": None if raw is None else [float(raw[0]), float(raw[1])],
            "gaze_smooth": None if smooth is None else [float(smooth[0]), float(smooth[1])],
            "fps": round(self._fps, 1), "proc_ms": round(proc_ms, 1), "dropped": dropped,
            "timings": {k: round(d.get(k, 0.0), 1) for k in ("landmark_detection", "prepare_input", "infer_pog")},
            "checks": checks, "hint": hint, "ready": checks["face"],
            "camera": {"width": int(frame.shape[1]), "height": int(frame.shape[0])},
            "screen_cm": [round(self.screen.width_cm, 1), round(self.screen.height_cm, 1)],
            "calibrated": self.calibrated, "calib_result": self.calib_result,
            "message": self.message, "summary": self.summary, "model": MODEL_NAME,
        }
        if self.state == "calib":
            i = min(self._point_i, len(DOTS) - 1)
            phase, target, dwell = DOTS[i]
            first = 0 if phase == "calibrate" else len(GRID)
            snap["calib"] = {"index": i, "total": len(DOTS), "phase": phase,
                             "phase_index": i - first, "phase_total": len(GRID) if phase == "calibrate" else len(CHECK),
                             "target": target.tolist(), "elapsed_ms": round(self.cam.now_ms() - self._point_t0, 1),
                             "dwell_ms": dwell, "shrink_ms": SHRINK_MS}
        if self.state == "track":
            r = self._rec
            snap["rec"] = {"video_id": r["video_id"], "frames": r["frames"],
                           "seconds": round(((r["last_t"] or r["first_t"]) - r["first_t"]) / 1000, 1)}
        return snap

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
            hint = "Looks good. Click \"Next: calibrate\" when you are ready."
        return checks, hint
