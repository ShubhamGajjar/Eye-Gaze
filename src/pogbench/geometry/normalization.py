"""Gaze data normalization (Zhang, Sugano & Bulling, "Revisiting data normalization for
appearance-based gaze estimation", ETRA 2018).

A virtual camera is rotated to look straight at the face (or eye) centre, with its x-axis
parallel to the head's x-axis, and moved to a fixed distance. Warping the image into that
camera removes head roll and distance, so every dataset — ours, MPIIFaceGaze, EVE — feeds
models the same kind of crop. Gaze vectors rotate with the camera (no scaling, per the 2018
revision).

Defaults match ETH-XGaze / MPIIFaceGaze face crops; use ``EYE`` for 60×36 eye patches.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class NormSpec:
    focal_px: float = 960.0
    distance_mm: float = 600.0
    width: int = 224
    height: int = 224


FACE = NormSpec()
EYE = NormSpec(focal_px=960.0, distance_mm=600.0, width=60, height=36)


def normalizing_rotation(center_cam: np.ndarray, R_head: np.ndarray) -> np.ndarray:
    """3×3 rotation from the real camera frame to the normalized camera frame."""
    forward = np.asarray(center_cam, dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    head_x = R_head[:, 0]
    down = np.cross(forward, head_x)
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    return np.stack([right, down, forward], axis=0)


def normalize_image(
    image: np.ndarray,
    center_cam: np.ndarray,
    R_head: np.ndarray,
    K: np.ndarray,
    spec: NormSpec = FACE,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp ``image`` into the normalized camera. Returns (crop, R_norm)."""
    center = np.asarray(center_cam, dtype=np.float64)
    R = normalizing_rotation(center, R_head)
    scale = spec.distance_mm / np.linalg.norm(center)
    S = np.diag([1.0, 1.0, scale])
    K_norm = np.array(
        [[spec.focal_px, 0, spec.width / 2], [0, spec.focal_px, spec.height / 2], [0, 0, 1]]
    )
    W = K_norm @ S @ R @ np.linalg.inv(K)
    crop = cv2.warpPerspective(image, W, (spec.width, spec.height), flags=cv2.INTER_LINEAR)
    return crop, R


def normalize_vector(v: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    """Gaze direction in the normalized frame (rotation only)."""
    return np.asarray(v, dtype=np.float64) @ R_norm.T


def denormalize_vector(v_norm: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    return np.asarray(v_norm, dtype=np.float64) @ R_norm


def normalize_head_rotation(R_head: np.ndarray, R_norm: np.ndarray) -> np.ndarray:
    return R_norm @ R_head
