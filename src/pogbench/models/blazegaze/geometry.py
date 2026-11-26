"""BlazeGaze inputs from one frame: eye strip, head vector and 3-D face origin.

Copied from WebEyeTrack (``python/webeyetrack/model_based.py``, ``utilities.py``, ``constants.py``
at the commit pinned in ``pogbench.collect.assets``) so the pretrained weights see exactly the
inputs they were trained on — including their own conventions (camera intrinsics guessed as
f = image width, MediaPipe's OpenGL-style axes, centimetres, integer-truncated projections).
Changes: debug drawing removed, per-point loops vectorised (same arithmetic), names kept.
Do not "fix" anything here without retraining: the weights depend on these exact numbers.

MIT License — Copyright (c) 2025 Eduardo Davalos, Yike Zhang, Amanda Goodwin, Gautam Biswas.
Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions: The above copyright notice
and this permission notice shall be included in all copies or substantial portions of the
Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import cv2
import numpy as np

# constants.py / utilities.py
LEFT_IRIS_LANDMARKS = [473, 475, 474, 477, 476]  # center, top, right, bottom, left
RIGHT_IRIS_LANDMARKS = [468, 470, 469, 472, 471]
LEFT_EYE_HORIZONTAL_LANDMARKS = [362, 263]
RIGHT_EYE_HORIZONTAL_LANDMARKS = [33, 133]
LEFTMOST_LANDMARK = 356
RIGHTMOST_LANDMARK = 127
AVERAGE_IRIS_SIZE_CM = 1.2
VERTICAL_FOV_DEGREES = 60
NEAR = 1.0
FAR = 10000
MAX_STEP_CM = 5
EYE_STRIP_SIZE = (512, 128)  # width, height


# -- utilities.py -----------------------------------------------------------------------

def rotation_matrix_to_euler_angles(R: np.ndarray, degrees: bool = True) -> tuple[float, float, float]:
    pitch = np.arcsin(-R[2, 0])
    yaw = np.arctan2(R[2, 1], R[2, 2])
    roll = np.arctan2(R[1, 0], R[0, 0])
    if degrees:
        pitch, yaw, roll = np.degrees(pitch), np.degrees(yaw), np.degrees(roll)
    return pitch, yaw, roll


def euler_angles_to_rotation_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    pitch, yaw, roll = np.radians(pitch), np.radians(yaw), np.radians(roll)
    R_x = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    R_y = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    R_z = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    return R_z @ (R_y @ R_x)


def pitch_yaw_roll_to_gaze_vector(pitch: float, yaw: float, roll: float) -> np.ndarray:
    p, y, r = np.radians(pitch), np.radians(yaw), np.radians(roll)
    v = np.array([np.cos(p) * np.sin(y), np.sin(p), -np.cos(p) * np.cos(y)])
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ v


def create_perspective_matrix(aspect_ratio: float) -> np.ndarray:
    m = np.zeros((4, 4), dtype=np.float32)
    f = 1.0 / np.tan(np.pi / 180.0 * VERTICAL_FOV_DEGREES / 2.0)
    denom = 1.0 / (NEAR - FAR)
    m[0, 0] = f / aspect_ratio
    m[1, 1] = f
    m[2, 2] = (NEAR + FAR) * denom
    m[2, 3] = -1.0
    m[3, 2] = 2.0 * FAR * NEAR * denom
    return m  # ORIGIN_POINT_LOCATION = 'BOTTOM_LEFT_CORNER': no y flip


def convert_uv_to_xyz(perspective_matrix: np.ndarray, uvz: np.ndarray) -> np.ndarray:
    """(N, 3) normalized u, v and MediaPipe's relative z → (N, 3), as their per-point version."""
    ndc = np.column_stack([2 * uvz[:, 0] - 1, 1 - 2 * uvz[:, 1], -np.ones(len(uvz)), np.ones(len(uvz))])
    world = ndc @ np.linalg.inv(perspective_matrix).T
    x, y = world[:, 0] / world[:, 3], world[:, 1] / world[:, 3]
    return np.column_stack([-x, y, uvz[:, 2]])


def estimate_camera_intrinsics(width: int, height: int) -> np.ndarray:
    """Their default: optical centre at the image centre, focal length = image width (px)."""
    return np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype=np.float64)


def refine_depth_by_radial_magnitude(final_projected_pts: np.ndarray, detected_2d: np.ndarray,
                                     old_z: float, alpha: float = 0.5) -> float:
    detected_center = detected_2d.mean(axis=0)
    v = detected_2d - final_projected_pts
    v_norm = np.linalg.norm(v, axis=1)
    toward = np.sum(v * (detected_center - final_projected_pts), axis=1) < 0
    total = float(np.sum(np.where(toward, -v_norm, v_norm)))
    delta = 1e-1 * total / len(final_projected_pts)
    return old_z + max(-MAX_STEP_CM, min(MAX_STEP_CM, delta))


def partial_procrustes_translation_2d(canonical_2d: np.ndarray, detected_2d: np.ndarray) -> np.ndarray:
    return detected_2d[4] - canonical_2d[4]  # nose tip


def image_shift_to_3d(shift_2d: np.ndarray, depth_z: float, K: np.ndarray) -> np.ndarray:
    return np.array([shift_2d[0] * (depth_z / K[0, 0]), shift_2d[1] * (depth_z / K[1, 1]), 0.0], dtype=np.float32)


def transform_3d_to_3d(pts_3d: np.ndarray, rt_matrix: np.ndarray) -> np.ndarray:
    h = np.hstack([pts_3d, np.ones((len(pts_3d), 1), dtype=np.float32)])
    return (rt_matrix @ h.T).T[:, :3]


def transform_3d_to_2d(camera_pts_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    cam = (K @ camera_pts_3d.T).T
    zs = np.where(np.abs(cam[:, 2]) < 1e-6, 1e-6, cam[:, 2])
    return np.column_stack([cam[:, 0] / zs, cam[:, 1] / zs]).astype(np.int32)


# -- model_based.py ----------------------------------------------------------------------

def obtain_eyepatch(frame: np.ndarray, face_landmarks_px: np.ndarray,
                    face_padding_coefs: tuple[float, float] = (0.4, 0.2), face_crop_size: int = 512,
                    dst_img_size: tuple[int, int] = EYE_STRIP_SIZE) -> np.ndarray | None:
    """Warp the face upright onto a 512×512 square, cut the band between landmarks 151 and 195
    (brow to nose bridge) and resize it to 512×128. ``None`` if the band is empty."""
    src = np.array([face_landmarks_px[103], face_landmarks_px[150], face_landmarks_px[379], face_landmarks_px[332]],
                   dtype=np.float32)
    center = face_landmarks_px[4]
    src = src + np.array(face_padding_coefs) * (src - center)
    dst = np.array([[0, 0], [0, face_crop_size], [face_crop_size, face_crop_size], [face_crop_size, 0]], dtype=np.float32)
    M, _ = cv2.findHomography(src, dst)
    if M is None:
        return None
    warped = cv2.warpPerspective(frame, M, (face_crop_size, face_crop_size))
    pts = M @ np.vstack((face_landmarks_px[:, :2].T, np.ones((1, len(face_landmarks_px)))))
    pts = (pts[:2, :] / pts[2, :]).T.astype(np.int32)
    band = warped[pts[151][1]:pts[195][1], :]
    if band.shape[0] < 2:
        return None
    return cv2.resize(band, dst_img_size)


def get_head_vector(rt: np.ndarray) -> np.ndarray:
    pitch, yaw, roll = rotation_matrix_to_euler_angles(rt[:3, :3])
    return pitch_yaw_roll_to_gaze_vector(-yaw, pitch, roll)


def estimate_face_width(landmarks_xy: np.ndarray) -> float:
    """Face width in cm from the iris (1.2 cm) — called with normalized x, y, as their pipeline does."""
    iris = [np.linalg.norm(landmarks_xy[ids[4], :2] - landmarks_xy[ids[2], :2])
            for ids in (LEFT_IRIS_LANDMARKS, RIGHT_IRIS_LANDMARKS)]
    face_width = np.linalg.norm(landmarks_xy[LEFTMOST_LANDMARK] - landmarks_xy[RIGHTMOST_LANDMARK])
    return AVERAGE_IRIS_SIZE_CM / (np.mean(iris) / face_width)


def face_reconstruction(perspective_matrix: np.ndarray, face_landmarks: np.ndarray, face_width_cm: float,
                        face_rt: np.ndarray, K: np.ndarray, frame_width: int, frame_height: int,
                        initial_z_guess: float = 60) -> tuple[np.ndarray, np.ndarray]:
    """Metric 3-D face (cm, their camera frame) from MediaPipe landmarks and transform."""
    mesh = convert_uv_to_xyz(perspective_matrix, face_landmarks[:, :3])
    mesh = (mesh - mesh[4]) * np.array([-1, -1, 1])
    mesh /= np.linalg.norm(mesh[LEFTMOST_LANDMARK] - mesh[RIGHTMOST_LANDMARK])
    canonical = mesh * face_width_cm

    face_r = face_rt[:3, :3].copy()
    pitch, yaw, roll = rotation_matrix_to_euler_angles(np.linalg.inv(face_r))
    face_r = euler_angles_to_rotation_matrix(-yaw, pitch, roll)
    canonical = canonical @ np.linalg.inv(face_r).T
    face_r /= np.linalg.norm(face_r, axis=0).mean()

    init = np.eye(4, dtype=np.float32)
    init[:3, :3] = face_r
    init[:3, 3] = np.array([0, 0, initial_z_guess], dtype=np.float32)
    proj = transform_3d_to_2d(transform_3d_to_3d(canonical, init), K).astype(np.float32)
    detected = face_landmarks[:, :2] * np.array([frame_width, frame_height])
    final = init.copy()
    final[:3, 3] += image_shift_to_3d(partial_procrustes_translation_2d(proj, detected), initial_z_guess, K)
    first = final.copy()
    for _ in range(10):
        projected = transform_3d_to_2d(transform_3d_to_3d(canonical, final), K)
        new_z = refine_depth_by_radial_magnitude(projected, detected, old_z=final[2, 3], alpha=0.5)
        if abs(new_z - final[2, 3]) < 0.25:
            break
        final[0, 3] = first[0, 3] * (new_z / initial_z_guess)
        final[1, 3] = first[1, 3] * (new_z / initial_z_guess)
        final[2, 3] = new_z
    return final, transform_3d_to_3d(canonical, final)


def estimate_face_origin_3d(face_landmarks_3d: np.ndarray) -> np.ndarray:
    """Midpoint of the two eye centres (each the mean of its two corners), cm."""
    left = face_landmarks_3d[LEFT_EYE_HORIZONTAL_LANDMARKS].mean(axis=0)
    right = face_landmarks_3d[RIGHT_EYE_HORIZONTAL_LANDMARKS].mean(axis=0)
    return (left + right) / 2


def frame_inputs(rgb: np.ndarray, landmarks: np.ndarray, transform: np.ndarray,
                 face_width_cm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(eye strip 128×512×3 uint8 RGB, head vector (3,), face origin cm (3,)) or None."""
    h, w = rgb.shape[:2]
    strip = obtain_eyepatch(rgb, landmarks[:, :2] * np.array([w, h]))
    if strip is None:
        return None
    K = estimate_camera_intrinsics(w, h)
    _, face3d = face_reconstruction(create_perspective_matrix(w / h), landmarks, face_width_cm, transform, K, w, h)
    return strip, get_head_vector(transform), estimate_face_origin_3d(face3d)
