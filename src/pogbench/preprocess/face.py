"""Offline face annotation with MediaPipe Face Landmarker (same model as the recorder).

Per frame: 478 landmarks (incl. 10 iris points), 52 blendshapes (blinks, squints, ...),
head rotation, and 3-D eye / face centres in the camera frame. Depth comes from the iris
diameter (see :mod:`pogbench.geometry.camera`), so it holds for children as well as adults.

Landmark indices: "right" means the participant's own right eye (image-left in the raw,
non-mirrored frame).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pogbench.geometry.angles import rotation_to_euler_deg
from pogbench.geometry.camera import IRIS_DIAMETER_MM

EYE_R = {"outer": 33, "inner": 133, "iris": [468, 469, 470, 471, 472], "ear": [33, 160, 158, 133, 153, 144]}
EYE_L = {"outer": 263, "inner": 362, "iris": [473, 474, 475, 476, 477], "ear": [362, 385, 387, 263, 373, 380]}
MOUTH = (61, 291)
FACE_CENTER_POINTS = [EYE_R["outer"], EYE_R["inner"], EYE_L["inner"], EYE_L["outer"], *MOUTH]
N_LANDMARKS = 478

# MediaPipe's facial transformation matrix uses OpenGL axes (y up, z toward the viewer);
# conjugating with F converts it to OpenCV axes (y down, z out of the lens).
_F = np.diag([1.0, -1.0, -1.0])


@dataclass
class FaceFrame:
    found: bool
    n_faces: int = 0
    landmarks: np.ndarray | None = None  # (478, 3): x, y normalized to image size; z ~x scale
    blendshapes: np.ndarray | None = None  # (52,)
    R_head: np.ndarray | None = None  # (3, 3), OpenCV camera frame
    transform: np.ndarray | None = None  # (4, 4) MediaPipe facial transformation matrix as given (OpenGL axes)


def gl_to_cv_rotation(R_gl: np.ndarray) -> np.ndarray:
    return _F @ R_gl @ _F


class FaceAnnotator:
    """Thin wrapper around the MediaPipe Tasks FaceLandmarker in VIDEO mode."""

    def __init__(self, model_path: Path, num_faces: int = 1) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self.blendshape_names: list[str] | None = None

    def __enter__(self) -> FaceAnnotator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._lm.close()

    def process(self, rgb: np.ndarray, t_ms: float) -> FaceFrame:
        import mediapipe as mp

        ts = max(int(round(t_ms)), self._last_ts + 1)  # VIDEO mode needs increasing stamps
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(image, ts)
        if not res.face_landmarks:
            return FaceFrame(found=False)
        lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
        bs = None
        if res.face_blendshapes:
            cats = res.face_blendshapes[0]
            if self.blendshape_names is None:
                self.blendshape_names = [c.category_name for c in cats]
            bs = np.array([c.score for c in cats], dtype=np.float32)
        R = M = None
        if res.facial_transformation_matrixes:
            M = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
            R = gl_to_cv_rotation(M[:3, :3])
        return FaceFrame(found=True, n_faces=len(res.face_landmarks), landmarks=lm, blendshapes=bs, R_head=R, transform=M)


def _px(lm: np.ndarray, w: int, h: int) -> np.ndarray:
    """(478, 3) normalized landmarks → pixel x, y and depth z in the same pixel scale."""
    return lm * np.array([w, h, w], dtype=np.float64)


def iris_diameter_px(lm_px: np.ndarray, eye: dict) -> float:
    c = lm_px[eye["iris"][0], :2]
    ring = lm_px[eye["iris"][1:], :2]
    return float(2 * np.mean(np.linalg.norm(ring - c, axis=1)))


def eye_aspect_ratio(lm_px: np.ndarray, eye: dict) -> float:
    p1, p2, p3, p4, p5, p6 = (lm_px[i, :2] for i in eye["ear"])
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * np.linalg.norm(p1 - p4) + 1e-9))


def face_geometry(ff: FaceFrame, w: int, h: int, K: np.ndarray) -> dict[str, float | np.ndarray]:
    """Head pose, iris depth and 3-D centres for one detected face."""
    assert ff.landmarks is not None
    p = _px(ff.landmarks, w, h)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    d_r, d_l = iris_diameter_px(p, EYE_R), iris_diameter_px(p, EYE_L)
    # A turned head foreshortens one iris; when they disagree, trust the larger one.
    iris = max(d_r, d_l) if abs(d_r - d_l) / max(d_r, d_l) > 0.25 else (d_r + d_l) / 2
    z_iris = fx * IRIS_DIAMETER_MM / iris
    z_ref = (p[EYE_R["iris"][0], 2] + p[EYE_L["iris"][0], 2]) / 2
    depth = z_iris + (p[:, 2] - z_ref) * z_iris / fx  # MediaPipe z is relative, ~x pixel scale

    def back(i: int) -> np.ndarray:
        return np.array([(p[i, 0] - cx) * depth[i] / fx, (p[i, 1] - cy) * depth[i] / fy, depth[i]])

    eye_r = (back(EYE_R["outer"]) + back(EYE_R["inner"])) / 2
    eye_l = (back(EYE_L["outer"]) + back(EYE_L["inner"])) / 2
    face_c = np.mean([back(i) for i in FACE_CENTER_POINTS], axis=0)
    out: dict[str, float | np.ndarray] = {
        "iris_r_px": d_r, "iris_l_px": d_l, "distance_mm": float(np.linalg.norm(face_c)),
        "eye_r_cam": eye_r, "eye_l_cam": eye_l, "face_cam": face_c,
        "ear_r": eye_aspect_ratio(p, EYE_R), "ear_l": eye_aspect_ratio(p, EYE_L),
        "bbox": np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]),
    }
    if ff.R_head is not None:
        yaw, pitch, roll = rotation_to_euler_deg(ff.R_head)
        out.update({"head_yaw_deg": yaw, "head_pitch_deg": pitch, "head_roll_deg": roll})
    return out
