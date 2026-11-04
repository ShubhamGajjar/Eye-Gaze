"""Camera intrinsics: priors, the iris-distance trick, and checkerboard calibration.

Three sources, best first, all stored as :class:`~pogbench.contracts.Intrinsics`:

1. ``checkerboard`` — :func:`calibrate_checkerboard` on photos taken with the recorder.
2. ``distance_calibration`` — the participant sits at a measured distance and the recorder
   solves the focal length from the iris size (:func:`focal_from_iris`).
3. ``fov_prior`` — an assumed horizontal field of view (:func:`intrinsics_from_fov`).

The visible iris diameter (HVID) is about 11.7 mm with little variation across adults,
ethnicities and eye colours, and it is close to adult size by age 2–3. That makes it a far
better ruler for children than face width or inter-pupil distance, which scale with age.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from pogbench.contracts import Intrinsics

IRIS_DIAMETER_MM = 11.7
DEFAULT_HFOV_DEG = 70.0


def intrinsics_from_fov(width: int, height: int, hfov_deg: float = DEFAULT_HFOV_DEG) -> Intrinsics:
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return Intrinsics(
        width=width, height=height, fx=f, fy=f, cx=width / 2, cy=height / 2, source="fov_prior"
    )


def focal_from_iris(iris_px: float, distance_mm: float) -> float:
    """Focal length (px) from an iris of ``iris_px`` seen at a measured distance."""
    return iris_px * distance_mm / IRIS_DIAMETER_MM


def distance_from_iris(iris_px: np.ndarray | float, focal_px: float) -> np.ndarray:
    """Depth (mm) of the iris plane from its apparent diameter."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return focal_px * IRIS_DIAMETER_MM / np.asarray(iris_px, dtype=np.float64)


def scale_intrinsics(k: Intrinsics, width: int, height: int) -> Intrinsics:
    """Same camera at another capture resolution (assumes the same field of view)."""
    sx, sy = width / k.width, height / k.height
    return k.model_copy(
        update={"width": width, "height": height, "fx": k.fx * sx, "fy": k.fy * sy,
                "cx": k.cx * sx, "cy": k.cy * sy}
    )


def camera_matrix(k: Intrinsics) -> np.ndarray:
    return np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], dtype=np.float64)


def calibrate_checkerboard(
    images: list[Path], pattern: tuple[int, int] = (9, 6), square_mm: float = 25.0
) -> tuple[Intrinsics, list[Path]]:
    """OpenCV calibration from photos of a checkerboard (``pattern`` = inner corners).

    Returns the intrinsics and the images in which the board was found. Needs at least 8
    usable views covering the frame at different tilts.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * square_mm
    obj_points, img_points, used = [], [], []
    size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for path in sorted(images):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            raise ValueError(f"{path.name}: all calibration photos must share one resolution")
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
        used.append(path)
    if size is None or len(used) < 8:
        raise ValueError(
            f"Checkerboard {pattern[0]}x{pattern[1]} found in {len(used)} photos; need at least 8."
        )
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    k = Intrinsics(
        width=size[0], height=size[1], fx=float(K[0, 0]), fy=float(K[1, 1]),
        cx=float(K[0, 2]), cy=float(K[1, 2]), dist=[float(d) for d in dist.ravel()],
        source="checkerboard", rms_px=float(rms),
    )
    return k, used
