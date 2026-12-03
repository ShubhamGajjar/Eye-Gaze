"""BlazeGaze (via WebEyeTrack) behind one call per frame, plus the screen geometry and the
per-frame CSV format handed to the metrics side.

Coordinates follow eyegaze: origin at the top-left of the screen, x right, y down. WebEyeTrack
predicts ``norm_pog`` in [-0.5, 0.5]^2 with the origin at the screen centre and +y down.
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402
from webeyetrack import WebEyeTrack, WebEyeTrackConfig  # noqa: E402
from webeyetrack.constants import FACE_LANDMARKER_PATH  # noqa: E402
from webeyetrack.data_protocols import GazeResult, TrackingStatus  # noqa: E402

MODEL_NAME = "blazegaze_mpiifacegaze"

CSV_COLUMNS = [
    "video_id", "frame_idx", "timestamp_ms", "gaze_x_px", "gaze_y_px",
    "gaze_x_cm", "gaze_y_cm", "tracking_status", "model_name", "smoothed",
]

def apply_map(m: np.ndarray | None, p: np.ndarray) -> np.ndarray:
    """Apply a 2x3 correction to (2,) or (N, 2) points; None = unchanged."""
    if m is None:
        return p
    p = np.asarray(p, dtype=float)
    return p @ m[:, :2].T + m[:, 2]


def fit_axis_linear(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """x' = a x + b and y' = c y + d, by least squares (4 parameters)."""
    m = np.zeros((2, 3))
    for k in range(2):
        a, b = np.polyfit(pred[:, k], target[:, k], 1)
        m[k, k], m[k, 2] = a, b
    return m


def fit_affine(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Full 2-D affine map by least squares (6 parameters)."""
    a, *_ = np.linalg.lstsq(np.hstack([pred, np.ones((len(pred), 1))]), target, rcond=None)
    return a.T


@dataclass(frozen=True)
class Screen:
    width_px: int
    height_px: int
    width_cm: float
    height_cm: float

    def norm_to_px(self, norm: np.ndarray) -> np.ndarray:
        return (np.asarray(norm) + 0.5) * (self.width_px, self.height_px)

    def norm_to_cm(self, norm: np.ndarray) -> np.ndarray:
        return (np.asarray(norm) + 0.5) * (self.width_cm, self.height_cm)


@dataclass
class GazeSample:
    status: str  # "ok" | "blink" | "no_face"
    norm: np.ndarray | None  # None unless status == "ok"
    result: GazeResult | None  # kept for calibration
    durations_ms: dict[str, float] = field(default_factory=dict)


class GazeTracker:
    """Raw BlazeGaze predictions; smoothing is a separate, optional stream."""

    def __init__(self, screen: Screen):
        cfg = WebEyeTrackConfig(
            screen_px_dimensions=(screen.width_px, screen.height_px),
            screen_cm_dimensions=(screen.width_cm, screen.height_cm),
        )
        cfg.kalman_config.enabled = False
        self.screen = screen
        self.wet = WebEyeTrack(cfg)
        self._pretrained = self.wet.blazegaze.gaze_mlp.get_weights()
        self.correction: np.ndarray | None = None  # 2x3 map applied after the model
        # Our own landmarker in VIDEO mode, which follows the face from frame to frame instead
        # of detecting it afresh every frame like WebEyeTrack's IMAGE mode. On the eyegaze
        # pilots it kept the face in 727/727 frames instead of 659/727 for one participant and
        # cut their gaze jitter in fixations 2.6x (0.81 vs 2.12 cm sample to sample).
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(FACE_LANDMARKER_PATH)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=False, output_facial_transformation_matrixes=True,
        ))
        self._t0, self._last_ts = time.perf_counter(), -1

    def process(self, frame_bgr: np.ndarray, t_ms: float | None = None) -> GazeSample:
        """One frame (with its capture time in ms, increasing) -> gaze sample."""
        if t_ms is None:
            t_ms = (time.perf_counter() - self._t0) * 1000
        self._last_ts = max(int(t_ms), self._last_ts + 1)  # VIDEO mode needs increasing timestamps
        t = time.perf_counter()
        # BGR like the upstream demo, which feeds cv2 frames straight in.
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_bgr))
        det = self._landmarker.detect_for_video(image, self._last_ts)
        landmark_ms = (time.perf_counter() - t) * 1000
        if not det.face_landmarks:
            return GazeSample("no_face", None, None, {"landmark_detection": landmark_ms})
        landmarks = np.array([[p.x, p.y, p.z, 0.0, 0.0] for p in det.face_landmarks[0]], dtype=np.float64)
        status, result = self.wet.step(frame_bgr, landmarks, np.asarray(det.facial_transformation_matrixes[0]))
        if status != TrackingStatus.SUCCESS or result is None:
            return GazeSample("no_face", None, None, {"landmark_detection": landmark_ms})
        durations = {"landmark_detection": landmark_ms, **{k: v * 1000 for k, v in result.durations.items()}}
        if result.gaze_state == "closed":
            return GazeSample("blink", None, result, durations)
        return GazeSample("ok", apply_map(self.correction, np.asarray(result.norm_pog, dtype=float)), result, durations)

    def features(self, results: list[GazeResult], batch: int = 64) -> list[np.ndarray]:
        """Inputs of the gaze head: frozen encoder features of the eye strips (computed in
        batches; this is the expensive part), head vectors and face origins."""
        enc = self.wet.blazegaze.encoder
        feats = [np.asarray(enc(np.stack([r.eye_patch for r in results[i:i + batch]]).astype(np.float32) / 255.0,
                                training=False)) for i in range(0, len(results), batch)]
        return [np.concatenate(feats),
                np.stack([r.head_vector for r in results]).astype(np.float32),
                np.stack([r.face_origin_3d for r in results]).astype(np.float32)]

    def head(self, inputs: list[np.ndarray]) -> np.ndarray:
        """Gaze head with the current weights on precomputed features (fast)."""
        return np.asarray(self.wet.blazegaze.gaze_mlp(inputs, training=False), dtype=float)

    def reset(self) -> None:
        """Back to the pretrained model with no correction.

        Upstream keeps adapting on top of earlier calibrations, and its pruning of old
        calibration samples crashes once they are 60 s old (it indexes a list with a
        timestamp), so its sample store is cleared too."""
        self.correction = None
        self.wet.affine_matrix = None
        for v in self.wet.calib_data.values():
            v.clear()
        self.wet.blazegaze.gaze_mlp.set_weights(self._pretrained)

    def _adapt(self, results, targets) -> list:
        """Few-shot adaptation of the gaze head from the pretrained weights (10 steps at lr 1e-4,
        as in the upstream demo); returns the adapted weights, which stay loaded."""
        self.reset()
        self.wet.adapt_from_gaze_results(list(results), np.asarray(targets, dtype=float),
                                         affine_transform=False, steps_inner=10, inner_lr=1e-4, pt_type="calib")
        return self.wet.blazegaze.gaze_mlp.get_weights()

    def calibrate(self, adapt_set, calib_set) -> dict:
        """Fit to one person from their calibration dots only, trying every method and keeping
        the one that predicts a dot best when that dot was left out of the fit.

        Each ``*_set`` is (results, targets_norm, dot_ids). ``adapt_set`` is one sample per
        calibration dot (for the adaptation); ``calib_set`` is every other settled sample of
        those dots (for the 2-D corrections and the comparison).

        Methods: {pretrained, adapted} model x {no correction, per-axis offset and scale,
        full affine}. On the eyegaze pilots the affine fit overfitted, but in a live session the
        error was mostly a vertical offset that adaptation alone did not remove, so which one
        helps depends on the session; measuring it is the fix. Leaving one dot out at a time
        (adaptation and correction both refitted without it) measures that on the calibration
        dots themselves, so the rest of a recording stays unseen for scoring, as in the
        project's own per-person calibration (eyegaze ``training/calibration.py``)."""
        corrections = {"none": None, "offset_scale": fit_axis_linear, "affine": fit_affine}
        # The adaptation only changes the gaze head, so the encoder runs once per sample.
        self.reset()
        f_cal = self.features(calib_set[0])
        cal_t, cal_ids = np.asarray(calib_set[1], dtype=float), np.asarray(calib_set[2])
        ad_r, ad_t, ad_ids = list(adapt_set[0]), np.asarray(adapt_set[1], dtype=float), np.asarray(adapt_set[2])
        p_pre = self.head(f_cal)
        held = {f"{m}+{c}": np.zeros_like(cal_t) for m in ("pretrained", "adapted") for c in corrections}
        for d in np.unique(cal_ids):
            keep, out = ad_ids != d, cal_ids == d
            self._adapt([r for r, k in zip(ad_r, keep, strict=True) if k], ad_t[keep])
            for model_name, p in (("pretrained", p_pre), ("adapted", self.head(f_cal))):
                for corr_name, fit in corrections.items():
                    m = None if fit is None else fit(p[~out], cal_t[~out])
                    held[f"{model_name}+{corr_name}"][out] = apply_map(m, p[out])
        errors = {k: self.error_cm(p, cal_t, cal_ids) for k, p in held.items()}
        best = min(errors, key=errors.get)
        model_name, corr_name = best.split("+")
        # The chosen method, refitted on every dot.
        if model_name == "adapted":
            self._adapt(ad_r, ad_t)
        else:
            self.reset()
        fit = corrections[corr_name]
        self.correction = None if fit is None else fit(self.head(f_cal), cal_t)
        return {
            "method": best,
            "heldout_error_cm": errors[best],
            "heldout_error_cm_per_dot": [self.error_cm(held[best][cal_ids == d], cal_t[cal_ids == d], None)
                                         for d in np.unique(cal_ids)],
            "methods": {k: {"heldout_error_cm": v} for k, v in errors.items()},
            "correction": None if self.correction is None else self.correction.tolist(),
        }

    def error_cm(self, pred: np.ndarray, target: np.ndarray, dot_ids: np.ndarray | None) -> float:
        """Mean over dots of the median error per dot, in cm (a glance away or a blink during a
        dot does not dominate)."""
        e = np.linalg.norm(self.screen.norm_to_cm(pred) - self.screen.norm_to_cm(target), axis=1)
        if dot_ids is None:
            return float(np.median(e))
        return float(np.mean([np.median(e[dot_ids == d]) for d in np.unique(dot_ids)]))

    def close(self) -> None:
        self._landmarker.close()
        self.wet.face_landmarker.close()


class Smoother:
    """One Euro filter (Casiez et al., 2012) on the gaze point in cm; resets after tracking loss.

    It smooths hard while the gaze is still and follows quickly when it moves. min_cutoff 0.3 Hz
    and beta 0.02 were picked on a live recording: against a zero-lag reference they lagged
    67 ms, against 133 ms for the upstream demo's Kalman settings, with slightly less jitter.
    """

    def __init__(self, screen: Screen, min_cutoff: float = 0.3, beta: float = 0.02, d_cutoff: float = 1.0):
        self.size = np.array([screen.width_cm, screen.height_cm])
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def step(self, norm: np.ndarray | None, t_s: float) -> np.ndarray | None:
        if norm is None:
            self._x = None
            return None
        x = (np.asarray(norm, dtype=float) + 0.5) * self.size
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros(2), t_s
        else:
            dt = max(t_s - self._t, 1e-3)
            self._t = t_s
            self._dx = self._dx + self._alpha(self.d_cutoff, dt) * ((x - self._x) / dt - self._dx)
            cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
            self._x = self._x + self._alpha(cutoff, dt) * (x - self._x)
        return self._x / self.size - 0.5


class GazeCsvWriter:
    """One CSV per video/session; raw and smoothed predictions as separate rows."""

    def __init__(self, path: Path, video_id: str, screen: Screen, model_name: str = MODEL_NAME):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(CSV_COLUMNS)
        self.video_id, self.screen, self.model_name = video_id, screen, model_name

    def write(self, frame_idx: int, timestamp_ms: float, status: str, norm: np.ndarray | None, smoothed: bool):
        if norm is None:
            px = cm = (float("nan"), float("nan"))
        else:
            px, cm = self.screen.norm_to_px(norm), self.screen.norm_to_cm(norm)
        self._w.writerow([
            self.video_id, frame_idx, f"{timestamp_ms:.1f}",
            f"{px[0]:.1f}", f"{px[1]:.1f}", f"{cm[0]:.3f}", f"{cm[1]:.3f}",
            status, self.model_name, int(smoothed),
        ])

    def close(self) -> None:
        self._f.close()
