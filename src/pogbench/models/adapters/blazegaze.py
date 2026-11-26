"""BlazeGaze (WebEyeTrack, Davalos et al. 2025): a small CNN pretrained on other people's data.

The eye embeddings come from ``pogbench blazegaze`` (``data/derived/<id>/blazegaze.npz``, needs
torch); this adapter only runs the small gaze head on them and calibrates, so scoring needs no
torch. Calibration is WebEyeTrack's own: a least-squares affine map (6 numbers) from the
pretrained output to the true dot positions, fitted on this participant's calibration block only
(declared as ``calibrated_on``; those frames are never scored). ``calibration: none`` gives the
pretrained output as is — what the model knows without seeing this person at all.

The weights are the ones WebEyeTrack's browser demo ships (pinned in ``pogbench.collect.assets``);
they were trained on public datasets, so none of our participants is in ``trained_on``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pogbench.contracts.trace import TraceInfo, usable_label_mask
from pogbench.models import MODELS
from pogbench.models.base import Prediction, SessionInputs, unavailable
from pogbench.models.blazegaze.features import FEATURES_VERSION, load_features, weights_sha256
from pogbench.models.blazegaze.head import GazeHead, apply_affine, fit_affine
from pogbench.models.blazegaze.weights import load_tfjs
from pogbench.viewer.quickgaze import FIX_PHASES

CALIBRATIONS = ("affine", "none")


def default_model_json() -> Path:
    from pogbench.collect.assets import blazegaze_model_path
    from pogbench.config import get_paths

    return blazegaze_model_path(get_paths().cache, download=False)


@MODELS.register("blazegaze")
class BlazeGaze:
    name = "blazegaze"
    version = f"1.f{FEATURES_VERSION}"

    def __init__(self, calibration: str = "affine", min_calibration_frames: int = 25,
                 model_json: str | None = None, features_root: str | None = None) -> None:
        if calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, got {calibration!r}")
        self.calibration = calibration
        self.min_calibration_frames = int(min_calibration_frames)
        self.model_json = Path(model_json) if model_json else None
        self.features_root = Path(features_root) if features_root else None

    def predict_session(self, inputs: SessionInputs) -> Prediction:
        d = inputs.derived
        if d is None:
            return unavailable("needs `pogbench annotate` (labels and face detection)")
        sid = inputs.session.session_id
        feats = load_features(self.features_root / sid if self.features_root else d.root)
        if feats is None:
            return unavailable("no BlazeGaze features yet: run `uv run pogbench blazegaze data/raw` "
                               "(needs `uv sync --extra train`)")
        model_json = self.model_json or default_model_json()
        if not model_json.is_file():
            return unavailable("BlazeGaze weights not downloaded: run `uv run pogbench fetch-assets`")
        sha = weights_sha256(model_json)
        if feats["manifest"].get("weights_sha256") != sha:
            return unavailable("the BlazeGaze features were made with different weights: "
                               "run `uv run pogbench blazegaze --force`")
        head = GazeHead.from_model(load_tfjs(model_json))

        lab = d.labels
        f = pd.DataFrame({"frame_idx": feats["frame_idx"], "_row": np.arange(len(feats["frame_idx"]))})
        row = lab[["frame_idx"]].merge(f, on="frame_idx", how="left")["_row"].to_numpy()
        have = np.isfinite(row)
        r = np.where(have, row, 0).astype(int)
        ok = have & feats["ok"][r]
        pred = np.full((len(lab), 2), np.nan)
        if ok.any():
            pred[ok] = head.predict(feats["embedding"][r[ok]], feats["head_vector"][r[ok]], feats["face_origin_cm"][r[ok]]) + 0.5

        face = lab["face_found"].fillna(False).to_numpy(bool)
        blink = lab.get("blink", pd.Series(False, index=lab.index)).fillna(False).to_numpy(bool)
        role = lab.get("block_role", pd.Series("", index=lab.index)).fillna("").to_numpy(object)
        phase = lab["phase"].fillna("").to_numpy(object)
        calib = usable_label_mask(lab) & ok & face & ~blink & (role == "calibration") & np.isin(phase, FIX_PHASES)
        pid = inputs.session.participant_id
        calibration: dict[str, object] = {"fit_on": "none (pretrained output as is)"}
        calibrated_on: list[str] = []
        affine = None
        if self.calibration == "affine":
            n = int(calib.sum())
            if n < self.min_calibration_frames:
                return unavailable(f"only {n} usable calibration-block frames (need {self.min_calibration_frames}); "
                                   "the calibration never uses evaluation frames")
            target = lab.loc[calib, ["target_x_norm", "target_y_norm"]].to_numpy(np.float64)
            affine = fit_affine(pred[calib], target)
            pred[ok] = apply_affine(affine, pred[ok])
            points = lab.loc[calib, ["target_x_norm", "target_y_norm"]].drop_duplicates()
            calibration = {"fit_on": "this participant's calibration block (affine, 6 numbers)", "frames": n,
                           "points": int(len(points))}
            calibrated_on = [pid]

        good = ok & face & ~blink
        xy = np.clip(pred, -0.25, 1.25)
        status = np.where(~face, "no_face", np.where(blink, "blink", np.where(good, "ok", "error")))
        meta = inputs.session.meta
        trace = pd.DataFrame({
            "t_ms": lab["t_ms"].to_numpy(np.float64),
            "x_px": np.where(good, xy[:, 0] * meta.screen.width_css, np.nan),
            "y_px": np.where(good, xy[:, 1] * meta.screen.height_css, np.nan),
            "status": status, "valid": good, "confidence": np.nan, "label": "", "source": f"model:{self.name}",
        })
        info = TraceInfo(
            source=f"model:{self.name}", kind="prediction", session_id=sid, participant_id=pid,
            model={"name": self.name, "version": self.version, "calibration": self.calibration,
                   "mode": "personal" if affine is not None else "pretrained",
                   "weights_sha256": sha, "features_version": FEATURES_VERSION,
                   "affine": affine.tolist() if affine is not None else None},
            trained_on=[], calibrated_on=calibrated_on, calibration=calibration,
            nominal_period_ms=float(np.median(np.diff(trace["t_ms"]))) if len(trace) > 1 else None,
            notes=["WebEyeTrack's pretrained BlazeGaze (public datasets; none of our participants)"],
        )
        return Prediction(trace=trace, info=info)
