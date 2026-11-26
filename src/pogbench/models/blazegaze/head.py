"""The BlazeGaze gaze head and per-person calibration, in NumPy (no torch needed).

Head: [512-number eye embedding, head vector (3), face origin in cm (3)] → Dense 16 relu →
Dense 16 relu → Dense 2 → point of gaze in [-0.5, 0.5]² of the screen, origin at its centre,
x right, y down (``+ 0.5`` gives our ``_norm`` screen coordinates).

Calibration follows WebEyeTrack's ``adapt``: with more than 3 calibration samples, a
least-squares affine map (6 numbers) from the head's predictions to the true positions. Their
single Adam step on the head at learning rate 1e-5 moves the weights by ~1e-5 and is left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pogbench.models.blazegaze.weights import TfjsModel


@dataclass
class GazeHead:
    layers: list[tuple[np.ndarray, np.ndarray, str]]  # (kernel [in, out], bias, activation)

    @classmethod
    def from_model(cls, model: TfjsModel) -> GazeHead:
        cfg = model.submodel("gaze_mlp")
        dense = [la["config"] for la in cfg["layers"] if la["class_name"] == "Dense"]
        return cls([(model.weights[f"{c['name']}/kernel"].astype(np.float64), model.weights[f"{c['name']}/bias"].astype(np.float64),
                     c["activation"]) for c in dense])

    def predict(self, embedding: np.ndarray, head_vector: np.ndarray, face_origin_cm: np.ndarray) -> np.ndarray:
        """(N, 512), (N, 3), (N, 3) → (N, 2) point of gaze in [-0.5, 0.5] (screen centre = 0)."""
        x = np.concatenate([embedding, head_vector, face_origin_cm], axis=1).astype(np.float64)
        for kernel, bias, act in self.layers:
            x = x @ kernel + bias
            if act == "relu":
                x = np.maximum(x, 0.0)
        return x


def fit_affine(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(2, 3) least-squares affine map with ``target ≈ A @ [pred, 1]`` (WebEyeTrack's calibration)."""
    if len(pred) < 4:
        raise ValueError(f"an affine calibration needs at least 4 samples, got {len(pred)}")
    src = np.column_stack([pred, np.ones(len(pred))])
    sol, *_ = np.linalg.lstsq(src, target, rcond=None)
    return sol.T


def apply_affine(a: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.column_stack([pred, np.ones(len(pred))]) @ a.T
