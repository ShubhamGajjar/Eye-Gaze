"""``eyegaze annotate``: turn a raw session into training-ready labels and crops.

Outputs in ``data/derived/<session_id>/``:

* ``labels.parquet`` — one row per frame: target labels (screen px / mm / camera mm),
  validity masks, face features (head pose, iris depth, blinks, eye openness), gaze
  direction from the face centre and from each eye (camera frame and normalized frame)
* ``landmarks.npy`` (N, 478, 3) float32 and ``blendshapes.npy`` (N, 52) — NaN without a face
* ``crops/face/*.jpg`` (224×224) and ``crops/eye_r|eye_l/*.jpg`` (60×36), normalized with
  Zhang et al. (2018) so they match MPIIFaceGaze / ETH-XGaze conventions
* ``sync.json`` — sync-flash latency; ``annotate.json`` — manifest and done-marker
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from eyegaze.checks.quality import (
    flash_latency,
    flash_onsets,
    luminance,
    region_stats,
    sharpness,
)
from eyegaze.data.sessions import Session, load_session
from eyegaze.geometry.angles import rotation_to_euler_deg, vector_to_pitchyaw
from eyegaze.geometry.camera import camera_matrix, intrinsics_from_fov, scale_intrinsics
from eyegaze.geometry.normalization import EYE, FACE, normalize_image, normalize_vector
from eyegaze.manifest import build_manifest, sha256_file, write_json_atomic
from eyegaze.preprocess.face import N_LANDMARKS, FaceAnnotator, face_geometry
from eyegaze.preprocess.labels import frame_labels

ANNOTATE_VERSION = 1
BLINK_SCORE = 0.5
BLINK_EAR = 0.15
EYE_REGION = [33, 133, 159, 145, 362, 263, 386, 374]  # corners + lid midpoints, both eyes


def _intrinsics(session: Session, w: int, h: int):
    k = session.meta.camera.intrinsics
    if k is None:
        return intrinsics_from_fov(w, h)
    return k if (k.width, k.height) == (w, h) else scale_intrinsics(k, w, h)


def _save(path: Path, rgb: np.ndarray, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])


def _pitchyaw_deg(vec: np.ndarray) -> np.ndarray:
    out = np.full((len(vec), 2), np.nan)
    ok = np.isfinite(vec).all(axis=1) & (np.linalg.norm(np.nan_to_num(vec), axis=1) > 0)
    out[ok] = np.degrees(vector_to_pitchyaw(vec[ok]))
    return out


def annotate_session(
    session_dir: Path,
    derived_root: Path,
    model_path: Path,
    *,
    crops: bool = True,
    force: bool = False,
    display_latency_ms: float | str = "auto",
    progress: Callable[[int, int], None] | None = None,
    progress_every: int = 200,
) -> Path:
    session = load_session(session_dir)
    out = Path(derived_root) / session.session_id
    done = out / "annotate.json"
    if done.is_file() and not force:
        return out
    out.mkdir(parents=True, exist_ok=True)

    frames = session.frames.sort_values("t_ms").reset_index(drop=True)
    n = len(frames)
    w, h = int(session.meta.camera.width), int(session.meta.camera.height)
    intr = _intrinsics(session, w, h)
    K = camera_matrix(intr)

    landmarks = np.full((n, N_LANDMARKS, 3), np.nan, np.float32)
    blend = np.full((n, 52), np.nan, np.float32)
    face_cam = np.full((n, 3), np.nan)
    eye_r = np.full((n, 3), np.nan)
    eye_l = np.full((n, 3), np.nan)
    r_norm = np.full((n, 3, 3), np.nan)
    lum = np.full(n, np.nan)
    rows: list[dict[str, Any]] = []
    names: list[str] | None = None

    with FaceAnnotator(model_path) as fa:
        for i, fr in enumerate(frames.itertuples(index=False)):
            img = session.read_frame(fr.frame_idx)
            lum[i] = luminance(img)
            ff = fa.process(img, float(fr.t_ms))
            row: dict[str, Any] = {"frame_idx": int(fr.frame_idx), "face_found": ff.found, "n_faces": ff.n_faces}
            if ff.found:
                g = face_geometry(ff, w, h, K)
                landmarks[i] = ff.landmarks
                if ff.blendshapes is not None and len(ff.blendshapes) == blend.shape[1]:
                    blend[i] = ff.blendshapes
                face_cam[i], eye_r[i], eye_l[i] = g["face_cam"], g["eye_r_cam"], g["eye_l_cam"]
                row.update({k: v for k, v in g.items() if np.isscalar(v)})
                row.update(region_stats(img, g["bbox"]))
                eye_pts = ff.landmarks[EYE_REGION, :2] * [w, h]
                (x0, y0), (x1, y1) = eye_pts.min(0), eye_pts.max(0)
                pad = max(4.0, (x1 - x0) / 6)
                x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
                x1, y1 = int(min(w, x1 + pad)), int(min(h, y1 + pad))
                if x1 - x0 > 8 and y1 - y0 > 4:
                    eyes = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
                    row["eye_sharpness"] = sharpness(cv2.resize(eyes, (128, 40)))
                if ff.R_head is not None:
                    face_crop, R = normalize_image(img, g["face_cam"], ff.R_head, K, FACE)
                    r_norm[i] = R
                    row["head_norm_yaw_deg"], row["head_norm_pitch_deg"], _ = rotation_to_euler_deg(R @ ff.R_head)
                    if crops:
                        stem = f"{int(fr.frame_idx):06d}.jpg"
                        _save(out / "crops" / "face" / stem, face_crop)
                        _save(out / "crops" / "eye_r" / stem, normalize_image(img, g["eye_r_cam"], ff.R_head, K, EYE)[0])
                        _save(out / "crops" / "eye_l" / stem, normalize_image(img, g["eye_l_cam"], ff.R_head, K, EYE)[0])
                        row["has_crops"] = True
            rows.append(row)
            if progress and (i % progress_every == 0 or i == n - 1):
                progress(i + 1, n)
        names = fa.blendshape_names

    # Sync flash → display latency used for the label lookup.
    flashes = flash_latency(frames["t_ms"].to_numpy(np.float64), lum, flash_onsets(session.events))
    measured = [f["latency_ms"] for f in flashes if f["latency_ms"] is not None]
    frame_dt = float(np.median(np.diff(frames["t_ms"]))) if n > 1 else 33.3
    if display_latency_ms == "auto":
        latency = max(0.0, float(np.median(measured)) - frame_dt / 2) if measured else 0.0
    else:
        latency = float(display_latency_ms)

    labels = frame_labels(session, display_latency_ms=latency).reset_index(drop=True)
    face_df = pd.DataFrame(rows)
    face_df["frame_luminance"] = lum
    df = labels.merge(face_df, on="frame_idx", how="left")
    for col in ("has_crops",):
        df[col] = df.get(col, pd.Series(False, index=df.index)).fillna(False).astype(bool)

    # Blinks: blendshape score or eye aspect ratio.
    if names:
        bl = blend[:, names.index("eyeBlinkLeft")] if "eyeBlinkLeft" in names else np.full(n, np.nan)
        br = blend[:, names.index("eyeBlinkRight")] if "eyeBlinkRight" in names else np.full(n, np.nan)
        df["blink_left"], df["blink_right"] = bl, br
    else:
        df["blink_left"] = df["blink_right"] = np.nan
    ear_min = df[["ear_r", "ear_l"]].min(axis=1) if "ear_r" in df else pd.Series(np.nan, index=df.index)
    df["blink"] = (df[["blink_left", "blink_right"]].max(axis=1) > BLINK_SCORE) | (ear_min < BLINK_EAR)
    df["face_found"] = df["face_found"].fillna(False).astype(bool)
    df["label_valid_face"] = df["label_valid"] & df["face_found"] & ~df["blink"]

    # Gaze direction (camera frame) from the face centre and from each eye.
    target = df[["target_cam_x_mm", "target_cam_y_mm", "target_cam_z_mm"]].to_numpy(np.float64)
    for name, origin in (("face", face_cam), ("eye_r", eye_r), ("eye_l", eye_l)):
        vec = target - origin
        py = _pitchyaw_deg(vec)
        df[f"gaze_{name}_pitch_deg"], df[f"gaze_{name}_yaw_deg"] = py[:, 0], py[:, 1]
        if name == "face":
            unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
            df["gaze_x"], df["gaze_y"], df["gaze_z"] = unit[:, 0], unit[:, 1], unit[:, 2]
    ok = np.isfinite(r_norm).all(axis=(1, 2)) & np.isfinite(df[["gaze_x", "gaze_y", "gaze_z"]].to_numpy()).all(axis=1)
    norm_vec = np.full((n, 3), np.nan)
    unit = df[["gaze_x", "gaze_y", "gaze_z"]].to_numpy()
    for i in np.where(ok)[0]:
        norm_vec[i] = normalize_vector(unit[i], r_norm[i])
    py = _pitchyaw_deg(norm_vec)
    df["gaze_norm_pitch_deg"], df["gaze_norm_yaw_deg"] = py[:, 0], py[:, 1]
    df["session_id"] = session.session_id
    df["participant_id"] = session.participant_id

    df.to_parquet(out / "labels.parquet", index=False)
    np.save(out / "landmarks.npy", landmarks)
    np.save(out / "blendshapes.npy", blend)
    np.save(out / "normalizing_rotation.npy", r_norm.astype(np.float32))
    write_json_atomic(out / "sync.json", {"flashes": flashes, "display_latency_ms_used": latency})
    write_json_atomic(out / "annotate.json", build_manifest(
        annotate_version=ANNOTATE_VERSION,
        session_id=session.session_id,
        frames=n,
        faces_found=int(df["face_found"].sum()),
        valid_labels=int(df["label_valid"].sum()),
        valid_labels_with_face=int(df["label_valid_face"].sum()),
        intrinsics=intr.model_dump(),
        display_latency_ms=latency,
        model_sha256=sha256_file(model_path),
        blendshape_names=names,
        normalization={"face": FACE.__dict__, "eye": EYE.__dict__},
        crops=crops,
    ))
    return out


def load_labels(derived_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(Path(derived_dir) / "labels.parquet")


def annotation_summary(derived_dir: Path) -> dict[str, Any]:
    return json.loads((Path(derived_dir) / "annotate.json").read_text(encoding="utf-8"))
