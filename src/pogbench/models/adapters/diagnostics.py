"""Diagnostic "models" that read the reference on purpose. They are checks, never results.

* ``noisy_oracle`` — the reference plus a declared offset, delay, jitter or dropout
  (:func:`pogbench.evaluation.analysis.inject.inject`). Shows how one known type of CV error moves each
  measure; the injected delay must come back out of the lag estimate.
* ``geometry_check`` — replays the dataset's own normalized gaze labels through the image-model
  path (de-normalize, ray from the face centre, intersect the screen). It must land on the
  target (≈ 0 px). A large error means the landmarks, rotations, intrinsics or labels disagree.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import pandas as pd

from pogbench.contracts.trace import TraceInfo
from pogbench.evaluation.analysis.inject import inject
from pogbench.evaluation.events import Trial, trials_from_session
from pogbench.geometry.angles import pitchyaw_to_vector
from pogbench.models import MODELS
from pogbench.models.base import Prediction, SessionInputs, unavailable
from pogbench.models.image_runner import gaze_to_screen_px, screen_trace, session_geometry


@MODELS.register("noisy_oracle")
class NoisyOracle:
    name = "noisy_oracle"
    version = "1"

    def __init__(self, offset_px: tuple[float, float] = (0.0, 0.0), delay_ms: float = 0.0,
                 jitter_px: float = 0.0, dropout_rate: float = 0.0, seed: int = 0) -> None:
        self.params: dict[str, Any] = {"offset_px": list(offset_px), "delay_ms": float(delay_ms),
                                       "jitter_px": float(jitter_px), "dropout_rate": float(dropout_rate),
                                       "seed": int(seed)}

    def predict_session(self, inputs: SessionInputs) -> Prediction:
        if inputs.reference is None:
            return unavailable("needs a reference trace to perturb")
        p = self.params
        labels = inputs.derived.labels if inputs.derived is not None else None
        base = follow_displayed_dots(inputs.reference, inputs.reference_info, labels)
        if any(p["offset_px"]) or p["jitter_px"]:
            # instructed AOIs become points at their centre, so offset and jitter can move them
            # (no usable AOI layout: label-only samples keep their labels)
            with contextlib.suppress(ValueError, AttributeError, OSError):
                base = labels_to_aoi_centres(base, trials_from_session(inputs.session))
        trace = inject(base, offset_px=tuple(p["offset_px"]), delay_ms=p["delay_ms"],
                       jitter_px=p["jitter_px"], dropout_rate=p["dropout_rate"], seed=p["seed"],
                       source=f"model:{self.name}")
        notes = ["diagnostic: built from the reference with declared errors, not a model"]
        if base is not inputs.reference:
            notes.append("follows the displayed dot on every frame that shows one (not only settled frames), "
                         "so an injected delay shows in the dot-onset lag")
        info = TraceInfo(source=f"model:{self.name}", kind="prediction", session_id=inputs.session.session_id,
                         participant_id=inputs.session.participant_id,
                         model={"name": self.name, "version": self.version, **p}, notes=notes)
        return Prediction(trace=trace, info=info)


def labels_to_aoi_centres(trace: pd.DataFrame, trials: list[Trial]) -> pd.DataFrame:
    """Label-only samples (an instructed AOI, a hand code) as points at the centre of that AOI in
    the trial they fall in. A label for an AOI the trial does not have, or ``away``, stays a label."""
    out = trace.reset_index(drop=True).copy()
    label = out["label"].fillna("").astype(str).to_numpy() if "label" in out else np.full(len(out), "")
    t = out["t_ms"].to_numpy(np.float64)
    x, y = out["x_px"].to_numpy(np.float64).copy(), out["y_px"].to_numpy(np.float64).copy()
    moved = np.zeros(len(out), bool)
    for trial in trials:
        inside = (t >= trial.t_start_ms) & (t < trial.t_end_ms)
        for a in trial.aois:
            m = inside & (label == a.aoi_id) & ~np.isfinite(x)
            x[m], y[m] = (a.x0 + a.x1) / 2, (a.y0 + a.y1) / 2
            moved |= m
    out["x_px"], out["y_px"] = x, y
    if moved.any():
        out.loc[moved, "label"] = ""
    return out


def follow_displayed_dots(reference: pd.DataFrame, info: TraceInfo | None, labels: pd.DataFrame | None) -> pd.DataFrame:
    """A displayed-target reference has a point only where the label is usable (settled, face
    found), so every dot jump falls in a gap and an oracle built from it can never show its
    delay. The dot is on screen before it settles too: fill those frames with its position.
    Other references, and labels that do not line up with the reference, are left as they are."""
    if info is None or info.reference_type != "displayed_target" or labels is None or len(labels) != len(reference):
        return reference
    t_ref, t_lab = reference["t_ms"].to_numpy(np.float64), labels["t_ms"].to_numpy(np.float64)
    if not np.allclose(t_ref, t_lab):
        return reference
    tx, ty = labels["target_x_px"].to_numpy(np.float64), labels["target_y_px"].to_numpy(np.float64)
    fill = np.isfinite(tx) & np.isfinite(ty) & (reference["status"] != "ok").to_numpy()
    if not fill.any():
        return reference
    out = reference.reset_index(drop=True).copy()
    out.loc[fill, "x_px"], out.loc[fill, "y_px"] = tx[fill], ty[fill]
    out.loc[fill, "status"] = "ok"
    if "valid" in out:
        out.loc[fill, "valid"] = True
    if "label" in out:
        out.loc[fill, "label"] = ""
    return out


@MODELS.register("geometry_check")
class GeometryCheck:
    name = "geometry_check"
    version = "1"

    def predict_session(self, inputs: SessionInputs) -> Prediction:
        d = inputs.derived
        geo = session_geometry(inputs)
        if d is None or geo is None:
            return unavailable("needs `pogbench annotate` landmarks, rotations and intrinsics")
        lab = d.labels
        if not {"gaze_norm_pitch_deg", "gaze_norm_yaw_deg"} <= set(lab.columns):
            return unavailable("labels.parquet has no normalized gaze labels")
        origin, R, intr_source = geo
        g = pitchyaw_to_vector(np.radians(lab[["gaze_norm_pitch_deg", "gaze_norm_yaw_deg"]].to_numpy(np.float64)))
        meta = inputs.session.meta
        xy = gaze_to_screen_px(g, R, origin, tuple(meta.camera.offset_mm), meta.screen.px_per_mm)
        info = TraceInfo(source=f"model:{self.name}", kind="prediction", session_id=inputs.session.session_id,
                         participant_id=inputs.session.participant_id,
                         model={"name": self.name, "version": self.version, "point_targets_only": True},
                         notes=["diagnostic: replays the dataset's gaze labels through the screen mapping; "
                                "must score ≈ 0 px", f"camera intrinsics: {intr_source}"])
        return Prediction(trace=screen_trace(lab, xy, f"model:{self.name}"), info=info)
