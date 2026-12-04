"""Baseline gaze model — **not** workstream B's model.

Ridge regression from where each iris sits between its eye corners and head yaw/pitch to the
screen point (the same features as the viewer's quick check, WebGazer-style).
In ``personal`` mode it is fitted only on the participant's own calibration block — a declared
personal calibration whose frames are never scored. With ``population`` parameters (from
``eyegaze train``) it uses a map fitted on *other* participants instead.

It exists so the pipeline runs end to end before B's models are wrapped, and it is a floor:
a real model should beat it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from eyegaze.contracts.trace import TraceInfo, usable_label_mask
from eyegaze.models import MODELS
from eyegaze.models.base import Prediction, SessionInputs, unavailable
from eyegaze.viewer.quickgaze import FIX_PHASES, iris_offsets

FEATURE_VERSION = 2


def features(labels: pd.DataFrame, landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """(N, 6): iris offsets [u_r, v_r, u_l, v_l] and head yaw/pitch, as in the viewer's quick check.

    Version 1 also used face position and squared iris terms. They were dropped (as in
    ``viewer/quickgaze.py``, 2026-11-05): the face barely moves during a calibration block, so
    after standardising a small posture shift became a many-SD jump, and squared terms
    extrapolate badly beyond the calibration points (seen as predictions pushed off screen).
    """
    iris = iris_offsets(landmarks, width, height)
    head = np.column_stack([labels["head_yaw_deg"].to_numpy(np.float64),
                            labels["head_pitch_deg"].to_numpy(np.float64)])
    return np.column_stack([iris, head])


@dataclass
class RidgeMap:
    """Standardised linear map features → normalized screen position. JSON-serialisable."""

    mean: list[float]
    sd: list[float]
    beta: list[list[float]]
    ridge: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([np.ones(len(X)), (X - np.asarray(self.mean)) / np.asarray(self.sd)])
        return Z @ np.asarray(self.beta)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_ridge(X: np.ndarray, Y: np.ndarray, ridge: float = 1.0) -> RidgeMap:
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    reg = ridge * np.eye(Z.shape[1])
    reg[0, 0] = 0.0  # never shrink the intercept
    beta = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y)
    return RidgeMap(mean=mu.tolist(), sd=sd.tolist(), beta=beta.tolist(), ridge=ridge)


def frame_masks(labels: pd.DataFrame, X: np.ndarray) -> dict[str, np.ndarray]:
    face = labels["face_found"].fillna(False).to_numpy(bool)
    blink = labels.get("blink", pd.Series(False, index=labels.index)).fillna(False).to_numpy(bool)
    finite = np.isfinite(X).all(axis=1)
    usable = usable_label_mask(labels) & face & ~blink & finite
    role = labels.get("block_role", pd.Series("", index=labels.index)).fillna("").to_numpy(object)
    phase = labels["phase"].fillna("").to_numpy(object)
    return {"face": face, "blink": blink, "finite": finite, "usable": usable,
            "calibration": usable & (role == "calibration") & np.isin(phase, FIX_PHASES)}


@MODELS.register("landmark_ridge")
class LandmarkRidge:
    name = "landmark_ridge"
    version = f"1.f{FEATURE_VERSION}"

    def __init__(self, ridge: float = 1.0, min_calibration_frames: int = 25,
                 population: dict[str, Any] | None = None, trained_on: list[str] | None = None) -> None:
        self.ridge = float(ridge)
        self.min_calibration_frames = int(min_calibration_frames)
        self.population = RidgeMap(**population) if population else None
        self.population_trained_on = list(trained_on or [])

    def predict_session(self, inputs: SessionInputs) -> Prediction:
        d = inputs.derived
        if d is None or d.landmarks is None:
            return unavailable("needs `eyegaze annotate` landmarks")
        lab = d.labels
        if "head_yaw_deg" not in lab or not lab["face_found"].any():  # annotate writes head pose only for faces
            return unavailable("no face found in any frame")
        meta = inputs.session.meta
        w, h = int(meta.camera.width), int(meta.camera.height)
        X = features(lab, d.landmarks, w, h)
        m = frame_masks(lab, X)
        pid = inputs.session.participant_id
        if self.population is not None:
            if pid in self.population_trained_on:
                return unavailable(f"participant {pid} was in this model's training data")
            ridge_map, trained_on, calibrated_on = self.population, self.population_trained_on, []
            calibration = {"fit_on": "none (population model; any personal calibration is a separate step)"}
        else:
            n = int(m["calibration"].sum())
            if n < self.min_calibration_frames:
                return unavailable(f"only {n} usable calibration-block frames (need {self.min_calibration_frames}); "
                                   "the baseline never fits on evaluation frames")
            Y = lab[["target_x_norm", "target_y_norm"]].to_numpy(np.float64)
            ridge_map = fit_ridge(X[m["calibration"]], Y[m["calibration"]], self.ridge)
            points = lab.loc[m["calibration"], ["target_x_norm", "target_y_norm"]].drop_duplicates()
            trained_on, calibrated_on = [], [pid]
            calibration = {"fit_on": "this participant's calibration block", "frames": n, "points": int(len(points))}

        ok = m["face"] & m["finite"]
        xy_norm = np.full((len(lab), 2), np.nan)
        xy_norm[ok] = np.clip(ridge_map.predict(X[ok]), -0.25, 1.25)
        status = np.where(~m["face"], "no_face", np.where(m["blink"], "blink", np.where(ok, "ok", "error")))
        good = status == "ok"
        trace = pd.DataFrame({
            "t_ms": lab["t_ms"].to_numpy(np.float64),
            "x_px": np.where(good, xy_norm[:, 0] * meta.screen.width_css, np.nan),
            "y_px": np.where(good, xy_norm[:, 1] * meta.screen.height_css, np.nan),
            "status": status, "valid": good, "confidence": np.nan, "label": "",
            "source": f"model:{self.name}",
        })
        info = TraceInfo(
            source=f"model:{self.name}", kind="prediction", session_id=inputs.session.session_id,
            participant_id=pid,
            model={"name": self.name, "version": self.version, "ridge": self.ridge,
                   "mode": "population" if self.population else "personal",
                   "map": ridge_map.to_dict()},
            trained_on=trained_on, calibrated_on=calibrated_on, calibration=calibration,
            nominal_period_ms=float(np.median(np.diff(trace["t_ms"]))) if len(trace) > 1 else None,
            notes=["baseline, not workstream B's model"],
        )
        return Prediction(trace=trace, info=info)
