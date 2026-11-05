"""Run an image model and map its gaze to the screen (stages 4–7 for workstream B's models).

The model sees the normalized face crops from ``pogbench annotate`` (Zhang et al. 2018, the
MPIIFaceGaze / ETH-XGaze convention) and returns gaze vectors in the *normalized* camera
frame. Mapping to the screen: de-normalize with the stored rotation, start the ray at the
face centre rebuilt from the stored landmarks exactly as ``annotate`` computed it, intersect
the screen plane (z = 0) and convert camera mm → screen mm → CSS px.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pogbench.contracts import Intrinsics
from pogbench.contracts.trace import TraceInfo
from pogbench.geometry.camera import camera_matrix
from pogbench.geometry.screen import camera_to_screen_mm, intersect_screen
from pogbench.models.base import GazeModel, Prediction, SessionInputs, unavailable
from pogbench.preprocess.face import FaceFrame, face_geometry


def face_centres(landmarks: np.ndarray, width: int, height: int, K: np.ndarray) -> np.ndarray:
    """(N, 478, 3) landmarks → (N, 3) face centres in camera mm (NaN without a face)."""
    out = np.full((len(landmarks), 3), np.nan)
    for i, lm in enumerate(landmarks):
        if np.isfinite(lm).all():
            out[i] = face_geometry(FaceFrame(found=True, n_faces=1, landmarks=lm), width, height, K)["face_cam"]
    return out


def gaze_to_screen_px(
    gaze_norm: np.ndarray, R_norm: np.ndarray, origin_cam: np.ndarray,
    camera_offset_mm: tuple[float, float], px_per_mm: float,
) -> np.ndarray:
    """(N, 3) normalized-frame gaze → (N, 2) CSS px where the rays meet the screen."""
    g = np.einsum("ni,nij->nj", np.asarray(gaze_norm, np.float64), np.asarray(R_norm, np.float64))
    hit = intersect_screen(origin_cam, g)
    return camera_to_screen_mm(hit, camera_offset_mm) * px_per_mm


def session_geometry(inputs: SessionInputs) -> tuple[np.ndarray, np.ndarray, str] | None:
    """(face centres, normalizing rotations, reason) for every labelled frame, or None."""
    d = inputs.derived
    if d is None or d.landmarks is None or d.normalizing_rotation is None:
        return None
    intr = d.annotate.get("intrinsics")
    if not intr:
        return None
    k = Intrinsics(**intr)
    origin = face_centres(d.landmarks, k.width, k.height, camera_matrix(k))
    return origin, d.normalizing_rotation.astype(np.float64), k.source


def run_image_model(model: GazeModel, inputs: SessionInputs, batch_size: int = 64) -> Prediction:
    """Feed the normalized face crops to ``model`` and return a screen-space trace."""
    if model.spec.input != "normalized_face" or model.spec.output != "gaze_vector":
        return unavailable(f"run_image_model handles normalized_face → gaze_vector models, not "
                           f"{model.spec.input} → {model.spec.output}")
    geo = session_geometry(inputs)
    if geo is None:
        return unavailable("needs `pogbench annotate` landmarks, rotations and intrinsics")
    origin, R, intr_source = geo
    d, meta = inputs.derived, inputs.session.meta
    assert d is not None
    lab = d.labels
    has = lab.get("has_crops", pd.Series(False, index=lab.index)).fillna(False).to_numpy(bool)
    if not has.any():
        return unavailable("no normalized face crops for this session (run `pogbench annotate` with crops on)")
    gaze = np.full((len(lab), 3), np.nan)
    idx = np.where(has)[0]
    unreadable = 0
    for start in range(0, len(idx), batch_size):
        imgs, rows = [], []
        for i in idx[start:start + batch_size]:
            img = cv2.imread(str(Path(d.root) / "crops" / "face" / f"{int(lab['frame_idx'].iloc[i]):06d}.jpg"))
            if img is None:  # missing or unreadable crop: that frame stays a model error
                unreadable += 1
                continue
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if model.spec.channel_order == "RGB" else img)
            rows.append(i)
        if imgs:
            gaze[rows] = model.predict(np.stack(imgs))["gaze"]
    xy = gaze_to_screen_px(gaze, R, origin, tuple(meta.camera.offset_mm), meta.screen.px_per_mm)
    notes = [f"camera intrinsics: {intr_source}"]
    if unreadable:
        notes.append(f"{unreadable} face crop(s) missing or unreadable (scored as model errors)")
    spec = model.spec
    return Prediction(
        trace=screen_trace(lab, xy, f"model:{spec.name}"),
        info=TraceInfo(source=f"model:{spec.name}", kind="prediction", session_id=inputs.session.session_id,
                       participant_id=inputs.session.participant_id,
                       model={"name": spec.name, "version": spec.version, "weights_sha256": spec.weights_sha256,
                              "input": spec.input},
                       trained_on=list(spec.trained_on), notes=notes),
    )


def screen_trace(lab: pd.DataFrame, xy: np.ndarray, source: str) -> pd.DataFrame:
    face = lab.get("face_found", pd.Series(True, index=lab.index)).fillna(False).to_numpy(bool)
    blink = lab.get("blink", pd.Series(False, index=lab.index)).fillna(False).to_numpy(bool)
    finite = np.isfinite(xy).all(axis=1)
    status = np.where(~face, "no_face", np.where(blink, "blink", np.where(finite, "ok", "error")))
    ok = status == "ok"
    return pd.DataFrame({
        "t_ms": lab["t_ms"].to_numpy(np.float64),
        "x_px": np.where(ok, xy[:, 0], np.nan), "y_px": np.where(ok, xy[:, 1], np.nan),
        "status": status, "valid": ok, "confidence": np.nan, "label": "", "source": source,
    })
