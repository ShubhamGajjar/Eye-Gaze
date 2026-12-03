"""``eyegaze blazegaze``: BlazeGaze inputs and eye embeddings for every frame of a session.

The expensive part of BlazeGaze (MediaPipe + eye strip + the CNN encoder) runs once per session
and is saved next to the annotation; the gaze head and the per-person calibration are cheap and
run whenever the session is scored (``models/adapters/blazegaze.py``), without torch.

Output ``data/derived/<session_id>/blazegaze.npz`` (one row per frame, ``frames.csv`` order by time):
``frame_idx``, ``t_ms``, ``ok`` (inputs could be built), ``embedding`` (N, 512) float32,
``head_vector`` (N, 3), ``face_origin_cm`` (N, 3), and ``manifest`` (JSON: versions, hashes,
face width, device).

Face landmarks come from MediaPipe in VIDEO mode (as ``eyegaze annotate``). The face width that
scales the 3-D face is estimated from the iris on the first frames with a face, as WebEyeTrack
does; we take the median of the first 30 instead of the very first frame, for stability.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from eyegaze.data.sessions import load_session
from eyegaze.models.blazegaze.geometry import estimate_face_width, frame_inputs
from eyegaze.models.blazegaze.weights import load_tfjs

FEATURES_VERSION = 1
FACE_WIDTH_FRAMES = 30
FEATURES_FILE = "blazegaze.npz"


def weights_sha256(model_json: Path) -> str:
    """One hash over model.json and its weight shards (changes whenever the weights do)."""
    model_json = Path(model_json)
    h = hashlib.sha256(model_json.read_bytes())
    for group in json.loads(model_json.read_text(encoding="utf-8"))["weightsManifest"]:
        for p in group["paths"]:
            h.update((model_json.parent / p).read_bytes())
    return h.hexdigest()


def load_features(derived_dir: Path) -> dict[str, np.ndarray] | None:
    path = Path(derived_dir) / FEATURES_FILE
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["manifest"] = json.loads(str(out["manifest"]))
    return out


def extract_session(
    session_dir: Path,
    derived_root: Path,
    model_json: Path,
    face_model: Path,
    *,
    device: str | None = None,
    force: bool = False,
    batch_size: int = 32,
    progress: Callable[[int, int], None] | None = None,
    progress_every: int = 200,
) -> Path:
    import torch

    from eyegaze.hardware import select_device
    from eyegaze.models.blazegaze.net import Encoder
    from eyegaze.preprocess.face import FaceAnnotator

    session = load_session(session_dir)
    out = Path(derived_root) / session.session_id / FEATURES_FILE
    if out.is_file() and not force:
        return out
    dev = torch.device(device) if device else select_device()
    encoder = Encoder(load_tfjs(model_json)).eval().to(dev)

    frames = session.frames.sort_values("t_ms").reset_index(drop=True)
    n = len(frames)
    landmarks = np.full((n, 478, 3), np.nan, np.float32)
    transforms = np.full((n, 4, 4), np.nan, np.float64)
    with FaceAnnotator(face_model) as fa:  # pass 1: landmarks and MediaPipe's face transform
        for i, fr in enumerate(frames.itertuples(index=False)):
            ff = fa.process(session.read_frame(fr.frame_idx), float(fr.t_ms))
            if ff.found and ff.transform is not None:
                landmarks[i], transforms[i] = ff.landmarks, ff.transform
            if progress and i % progress_every == 0:
                progress(i, 2 * n)
    found = np.where(np.isfinite(transforms).all(axis=(1, 2)))[0]
    if len(found) == 0:
        raise ValueError(f"{session.session_id}: no face found in any frame")
    widths = [estimate_face_width(landmarks[i, :, :2].astype(np.float64)) for i in found[:FACE_WIDTH_FRAMES]]
    face_width_cm = float(np.median(widths))

    embedding = np.full((n, 512), np.nan, np.float32)
    head = np.full((n, 3), np.nan)
    origin = np.full((n, 3), np.nan)
    ok = np.zeros(n, bool)
    pending: list[tuple[int, np.ndarray]] = []

    def flush() -> None:
        if not pending:
            return
        x = torch.from_numpy(np.stack([s for _, s in pending])).permute(0, 3, 1, 2).float().div_(255.0)
        with torch.no_grad():
            e = encoder(x.to(dev)).cpu().numpy()
        for (i, _), row in zip(pending, e, strict=True):
            embedding[i] = row
        pending.clear()

    for k, i in enumerate(found):  # pass 2: eye strip, head vector, face origin, embedding
        res = frame_inputs(session.read_frame(int(frames.at[i, "frame_idx"])), landmarks[i].astype(np.float64),
                           transforms[i], face_width_cm)
        if res is not None:
            strip, head[i], origin[i] = res
            ok[i] = True
            pending.append((i, strip))
            if len(pending) >= batch_size:
                flush()
        if progress and k % progress_every == 0:
            progress(n + int(k * n / max(len(found), 1)), 2 * n)
    flush()
    if progress:
        progress(2 * n, 2 * n)

    manifest = {
        "features_version": FEATURES_VERSION, "session_id": session.session_id,
        "model": "blazegaze", "weights_sha256": weights_sha256(model_json),
        "face_model_sha256": hashlib.sha256(Path(face_model).read_bytes()).hexdigest(),
        "face_width_cm": face_width_cm, "frames": n, "frames_ok": int(ok.sum()),
        "device": str(dev), "torch": torch.__version__,
        "notes": "WebEyeTrack preprocessing (eye strip 128x512 RGB, head vector, face origin in cm, "
                 "intrinsics f = image width); MediaPipe VIDEO mode",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, frame_idx=frames["frame_idx"].to_numpy(np.int64), t_ms=frames["t_ms"].to_numpy(np.float64),
                        ok=ok, embedding=embedding, head_vector=head, face_origin_cm=origin,
                        manifest=np.array(json.dumps(manifest)))
    tmp.replace(out)
    return out
