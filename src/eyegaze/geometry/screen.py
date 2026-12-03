"""Screen ↔ camera geometry for a laptop whose webcam sits in the screen bezel.

The camera and the display lie (almost exactly) in the same plane, so a point on the screen
has camera coordinate z = 0. Screen mm coordinates have their origin at the top-left of the
stimulus area as the participant sees it, x right, y down. The camera's position in that
frame is ``offset_mm`` (e.g. ``(width_mm / 2, -6)`` for a centred camera 6 mm above the
picture).

Because the camera faces the participant, the participant's "right" on the screen is the
camera's −x direction:

    X_cam = -(x_mm - cam_x_mm)
    Y_cam =   y_mm - cam_y_mm
    Z_cam = 0
"""

from __future__ import annotations

import numpy as np


def css_to_mm(xy_css: np.ndarray, px_per_mm: float) -> np.ndarray:
    return np.asarray(xy_css, dtype=np.float64) / px_per_mm


def mm_to_css(xy_mm: np.ndarray, px_per_mm: float) -> np.ndarray:
    return np.asarray(xy_mm, dtype=np.float64) * px_per_mm


def screen_mm_to_camera(xy_mm: np.ndarray, camera_offset_mm: tuple[float, float]) -> np.ndarray:
    """(..., 2) screen mm → (..., 3) camera-frame mm (OpenCV axes)."""
    xy = np.asarray(xy_mm, dtype=np.float64)
    cx, cy = camera_offset_mm
    return np.stack([-(xy[..., 0] - cx), xy[..., 1] - cy, np.zeros(xy.shape[:-1])], axis=-1)


def camera_to_screen_mm(p_cam: np.ndarray, camera_offset_mm: tuple[float, float]) -> np.ndarray:
    """Inverse of :func:`screen_mm_to_camera` for points on the screen plane (z ignored)."""
    p = np.asarray(p_cam, dtype=np.float64)
    cx, cy = camera_offset_mm
    return np.stack([cx - p[..., 0], p[..., 1] + cy], axis=-1)


def intersect_screen(origin: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Where gaze rays (camera frame) hit the screen plane z = 0. NaN for rays that never do."""
    o = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -o[..., 2] / d[..., 2]
    t = np.where(t > 0, t, np.nan)
    return o + t[..., None] * d


def visual_angle_deg(size_mm: float | np.ndarray, distance_mm: float | np.ndarray) -> np.ndarray:
    """Visual angle subtended by ``size_mm`` centred at ``distance_mm``."""
    return np.degrees(2 * np.arctan2(np.asarray(size_mm) / 2, np.asarray(distance_mm)))
