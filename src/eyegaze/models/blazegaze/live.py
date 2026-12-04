"""The Real-Time Estimator's engine: BlazeGaze live on camera frames sent by the browser.

The website's Real-Time Estimator page streams camera frames over a WebSocket
(``collect/estimator.py``). Each frame goes through the same BlazeGaze code that
``eyegaze blazegaze`` runs on recordings (MediaPipe in VIDEO mode, the authors' preprocessing,
the encoder, the gaze head), so the live estimate is the one the Viewer and Results score.
Nothing is saved.

Calibration: the dots of the adult protocol's calibration block. Each pipeline calibration is
tried (none, i.e. the pretrained output, ``offset`` and ``affine`` from
``training/calibration.py``); the one that predicts each dot best when that dot is left out of
the fit is kept and refitted on all dots. This is the selection of workstream B's live tracker
(``realtime/gazert.py``) without its head fine-tuning, which the NumPy head here does not do.
Smoothing: One Euro filter with that tracker's settings.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from eyegaze.models.blazegaze.geometry import estimate_face_width, frame_inputs
from eyegaze.models.blazegaze.head import GazeHead
from eyegaze.models.blazegaze.weights import load_tfjs
from eyegaze.preprocess.annotate import BLINK_EAR, BLINK_SCORE
from eyegaze.preprocess.face import EYE_L, EYE_R, FaceAnnotator, eye_aspect_ratio
from eyegaze.training.calibration import apply_calibration, fit_calibration

CALIBRATIONS = ("none", "offset", "affine")  # simplest first: a tie keeps the simpler one
FACE_WIDTH_FRAMES = 30  # as features.py: face width = median over the first frames with a face
MAX_WIDTH = 1280  # frames are scaled down to this width before anything else
MIN_CALIBRATION_DOTS = 5
MIN_SAMPLES_PER_DOT = 3


class LiveModel:
    """The encoder and gaze head, loaded once per app and shared by every connection."""

    def __init__(self, model_json: Path, device: str | None = None) -> None:
        import torch

        from eyegaze.hardware import select_device
        from eyegaze.models.blazegaze.net import Encoder

        weights = load_tfjs(model_json)
        self.device = torch.device(device or select_device())
        self.encoder = Encoder(weights).eval().to(self.device)
        self.head = GazeHead.from_model(weights)
        self._lock = threading.Lock()
        self.embed(np.zeros((128, 512, 3), np.uint8))  # the first pass compiles kernels: do it now

    def embed(self, strip: np.ndarray) -> np.ndarray:
        """(128, 512, 3) uint8 RGB eye strip → (1, 512) embedding."""
        import torch

        x = torch.from_numpy(strip[None]).permute(0, 3, 1, 2).float().div_(255.0)
        with self._lock, torch.no_grad():
            return self.encoder(x.to(self.device)).cpu().numpy()


class OneEuro:
    """One Euro filter (Casiez et al., 2012) on the gaze point in cm; restarts after a gap.

    min_cutoff 0.3 Hz and beta 0.02 are the settings workstream B picked on a live recording
    (``realtime/gazert.py``: 67 ms lag against 133 ms for the upstream Kalman settings)."""

    def __init__(self, min_cutoff: float = 0.3, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x = self._dx = self._t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def step(self, x: np.ndarray, t_s: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t_s
            return x
        dt = max(t_s - self._t, 1e-3)
        self._t = t_s
        self._dx = self._dx + self._alpha(self.d_cutoff, dt) * ((x - self._x) / dt - self._dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        self._x = self._x + self._alpha(cutoff, dt) * (x - self._x)
        return self._x


def choose_calibration(pred: np.ndarray, target: np.ndarray, dots: np.ndarray,
                       screen_px: tuple[float, float]) -> dict[str, Any]:
    """Pick the calibration that predicts each dot best when that dot is left out of the fit.

    ``pred`` and ``target`` are (N, 2) in ``_norm`` screen units, ``dots`` the dot of each row.
    The error of a dot is the median distance (CSS px) over its samples; a calibration's error is
    the mean over the dots. Returns the chosen ``method``, its ``params`` refitted on every dot
    (None for ``none``), and the errors."""
    scale = np.asarray(screen_px, dtype=float)
    ids = np.unique(dots)

    def apply(params: dict[str, Any] | None, p: np.ndarray) -> np.ndarray:
        return p if params is None else apply_calibration(p, params)

    def fit(kind: str, p: np.ndarray, t: np.ndarray) -> dict[str, Any] | None:
        return None if kind == "none" else fit_calibration(p, t, kind)

    def per_dot(p: np.ndarray) -> list[float]:
        dist = np.linalg.norm((p - target) * scale, axis=1)
        return [float(np.median(dist[dots == d])) for d in ids]

    held: dict[str, np.ndarray] = {}
    for kind in CALIBRATIONS:
        out = np.empty_like(pred)
        for d in ids:
            leave = dots == d
            out[leave] = apply(fit(kind, pred[~leave], target[~leave]), pred[leave])
        held[kind] = out
    errors = {k: float(np.mean(per_dot(v))) for k, v in held.items()}
    best = min(CALIBRATIONS, key=lambda k: errors[k])
    return {
        "method": best,
        "params": fit(best, pred, target),
        "heldout_error_px": errors[best],
        "heldout_error_px_per_dot": per_dot(held[best]),
        "methods": errors,
    }


class LiveEstimator:
    """One browser connection: its own face tracker (VIDEO mode needs one stream of
    timestamps), calibration samples, calibration and smoothing."""

    def __init__(self, model: LiveModel, face_model: Path) -> None:
        self.model = model
        self.face = FaceAnnotator(face_model)
        self._widths: list[float] = []
        self.face_width_cm: float | None = None
        self.samples: dict[int, list[np.ndarray]] = {}
        self.calibration: dict[str, Any] | None = None
        self.screen_px: tuple[float, float] = (1920.0, 1080.0)
        self.screen_mm: tuple[float, float] = (340.0, 190.0)
        self.smoother = OneEuro()

    def set_screen(self, screen_px: tuple[float, float], screen_mm: tuple[float, float]) -> None:
        self.screen_px = (float(screen_px[0]), float(screen_px[1]))
        self.screen_mm = (float(screen_mm[0]), float(screen_mm[1]))

    @property
    def ready(self) -> bool:
        """Enough frames with a face to fix the face width (calibration may start)."""
        return len(self._widths) >= FACE_WIDTH_FRAMES

    def reset_calibration(self) -> None:
        self.samples.clear()
        self.calibration = None
        self.smoother.reset()

    def process(self, jpeg: bytes, t_ms: float, dot: int | None = None) -> dict[str, Any]:
        """One JPEG frame (taken at ``t_ms``, browser clock) → status and gaze in ``_norm``
        screen units. ``dot``: the calibration dot this frame belongs to (settled window)."""
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return {"status": "error", "error": "the frame is not a JPEG image", "ready": self.ready}
        if bgr.shape[1] > MAX_WIDTH:
            bgr = cv2.resize(bgr, (MAX_WIDTH, round(bgr.shape[0] * MAX_WIDTH / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ff = self.face.process(rgb, t_ms)
        if not ff.found or ff.transform is None:
            self.smoother.reset()
            return {"status": "no_face", "ready": self.ready}
        lm = ff.landmarks.astype(np.float64)
        if len(self._widths) < FACE_WIDTH_FRAMES:
            self._widths.append(estimate_face_width(lm[:, :2]))
            self.face_width_cm = float(np.median(self._widths))
        res = frame_inputs(rgb, lm, ff.transform, self.face_width_cm)
        if res is None:
            self.smoother.reset()
            return {"status": "no_face", "ready": self.ready}
        if self._blink(ff, lm, w, h):
            self.smoother.reset()
            return {"status": "blink", "ready": self.ready}
        strip, head_vector, face_origin = res
        raw = self.model.head.predict(self.model.embed(strip), head_vector[None], face_origin[None])[0] + 0.5
        if dot is not None:
            self.samples.setdefault(int(dot), []).append(raw)
        gaze = raw if self.calibration is None or self.calibration["params"] is None \
            else apply_calibration(raw[None], self.calibration["params"])[0]
        cm = np.asarray(self.screen_mm) / 10
        smooth = self.smoother.step(gaze * cm, t_ms / 1000) / cm
        return {"status": "ok", "ready": self.ready, "raw": raw.tolist(), "gaze": gaze.tolist(), "smooth": smooth.tolist()}

    def _blink(self, ff, lm: np.ndarray, w: int, h: int) -> bool:
        """The annotation's blink rule (``preprocess/annotate.py``): blendshape or eye aspect ratio."""
        names = self.face.blendshape_names or []
        if ff.blendshapes is not None:
            scores = [float(ff.blendshapes[names.index(n)]) for n in ("eyeBlinkLeft", "eyeBlinkRight") if n in names]
            if scores and max(scores) > BLINK_SCORE:
                return True
        px = lm * np.array([w, h, w])
        return min(eye_aspect_ratio(px, EYE_R), eye_aspect_ratio(px, EYE_L)) < BLINK_EAR

    def calibrate(self, targets: list[list[float]]) -> dict[str, Any]:
        """Fit the calibration on the samples of each dot (``targets[i]`` = dot i in ``_norm``)."""
        dots = [d for d in sorted(self.samples) if 0 <= d < len(targets) and len(self.samples[d]) >= MIN_SAMPLES_PER_DOT]
        counts = [len(self.samples.get(i, [])) for i in range(len(targets))]
        if len(dots) < MIN_CALIBRATION_DOTS:
            return {"ok": False, "samples_per_dot": counts,
                    "error": f"Your face and eyes were tracked on only {len(dots)} of the {len(targets)} dots "
                             f"(at least {MIN_CALIBRATION_DOTS} are needed). Check the lighting and try again."}
        pred = np.concatenate([np.asarray(self.samples[d]) for d in dots])
        target = np.concatenate([np.repeat([targets[d]], len(self.samples[d]), axis=0) for d in dots]).astype(float)
        ids = np.concatenate([np.full(len(self.samples[d]), d) for d in dots])
        result = choose_calibration(pred, target, ids, self.screen_px)
        self.calibration = {"method": result["method"], "params": result["params"]}
        self.smoother.reset()
        return {"ok": True, "dots_used": len(dots), "samples_per_dot": counts, **result}

    def use_calibration(self, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        """Reuse a calibration fitted earlier (the browser keeps the last one): checked, then applied."""
        try:
            if method not in CALIBRATIONS or (params is None) != (method == "none"):
                raise ValueError(f"unknown calibration {method!r}")
            if params is not None:
                if params.get("kind") != method:
                    raise ValueError(f"{method} with {params.get('kind')!r} parameters")
                point = apply_calibration(np.array([[0.5, 0.5]]), params)
                if point.shape != (1, 2) or not np.isfinite(point).all():
                    raise ValueError("it gives no point on the screen")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            return {"ok": False, "error": f"The saved calibration can't be used ({exc}). Calibrate again."}
        self.samples.clear()
        self.calibration = {"method": method, "params": params}
        self.smoother.reset()
        return {"ok": True}

    def close(self) -> None:
        self.face.close()
