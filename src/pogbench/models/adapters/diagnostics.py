"""Diagnostic "models" that read the reference on purpose. They are checks, never results.

* ``noisy_oracle`` — the reference plus a declared offset, delay, jitter or dropout
  (:func:`pogbench.analysis.inject.inject`). Shows how one known type of CV error moves each
  measure; the injected delay must come back out of the lag estimate.
* ``geometry_check`` — replays the dataset's own normalized gaze labels through the image-model
  path (de-normalize, ray from the face centre, intersect the screen). It must land on the
  target (≈ 0 px). A large error means the landmarks, rotations, intrinsics or labels disagree.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pogbench.analysis.inject import inject
from pogbench.contracts.trace import TraceInfo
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
        trace = inject(inputs.reference, offset_px=tuple(p["offset_px"]), delay_ms=p["delay_ms"],
                       jitter_px=p["jitter_px"], dropout_rate=p["dropout_rate"], seed=p["seed"],
                       source=f"model:{self.name}")
        info = TraceInfo(source=f"model:{self.name}", kind="prediction", session_id=inputs.session.session_id,
                         participant_id=inputs.session.participant_id,
                         model={"name": self.name, "version": self.version, **p},
                         notes=["diagnostic: built from the reference with declared errors, not a model"])
        return Prediction(trace=trace, info=info)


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
                         model={"name": self.name, "version": self.version},
                         notes=["diagnostic: replays the dataset's gaze labels through the screen mapping; "
                                "must score ≈ 0 px", f"camera intrinsics: {intr_source}"])
        return Prediction(trace=screen_trace(lab, xy, f"model:{self.name}"), info=info)
