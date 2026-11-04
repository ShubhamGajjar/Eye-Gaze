"""Gaze direction ↔ pitch/yaw, and angular error.

Camera coordinates follow OpenCV: x to the camera's right, y down, z out of the lens toward
the participant. A person looking at the camera therefore has a gaze vector of (0, 0, -1).

Pitch/yaw follow the MPIIGaze / ETH-XGaze convention used by most public gaze models:

    x = -cos(pitch) * sin(yaw)
    y = -sin(pitch)
    z = -cos(pitch) * cos(yaw)

so pitch > 0 is looking up and yaw > 0 is looking toward the camera's −x side, which is the
participant's own right (the camera's +x is the participant's left, because they face it).
Every model adapter must state its convention. Angles are radians unless a name ends in
``_deg``.
"""

from __future__ import annotations

import numpy as np


def pitchyaw_to_vector(pitchyaw: np.ndarray) -> np.ndarray:
    """(..., 2) [pitch, yaw] in radians → (..., 3) unit gaze vectors."""
    py = np.asarray(pitchyaw, dtype=np.float64)
    pitch, yaw = py[..., 0], py[..., 1]
    return np.stack(
        [-np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)], axis=-1
    )


def vector_to_pitchyaw(vectors: np.ndarray) -> np.ndarray:
    """(..., 3) gaze vectors (any length) → (..., 2) [pitch, yaw] in radians."""
    v = np.asarray(vectors, dtype=np.float64)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    pitch = np.arcsin(np.clip(-v[..., 1], -1.0, 1.0))
    yaw = np.arctan2(-v[..., 0], -v[..., 2])
    return np.stack([pitch, yaw], axis=-1)


def angular_error_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between gaze vectors (computed from vectors, never by subtracting
    pitch/yaw, which is wrong away from the straight-ahead direction)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    cos = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def rotation_to_euler_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Head rotation (OpenCV camera frame, head model looking along −z toward the camera)
    → (yaw, pitch, roll) in degrees, for reporting and slicing only.

    yaw > 0: the face turns toward the camera's +x side (the participant's own left);
    pitch > 0: the face tilts up; roll > 0: clockwise in the image.
    """
    forward = -R[:, 2]  # direction the face points, toward the camera when frontal
    yaw = np.degrees(np.arctan2(forward[0], -forward[2]))
    pitch = np.degrees(np.arctan2(-forward[1], np.hypot(forward[0], forward[2])))
    x_axis = R[:, 0]
    roll = np.degrees(np.arctan2(x_axis[1], x_axis[0]))
    return float(yaw), float(pitch), float(roll)
