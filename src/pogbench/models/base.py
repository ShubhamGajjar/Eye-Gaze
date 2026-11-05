"""Model adapter contract (workstream B → pipeline). See docs/model_adapter.md.

Every model, however it was trained, is wrapped so the pipeline can call it the same way.

* :class:`GazeModel` — an *image* model (normalized face/eye crops or full frames in, gaze out).
  :func:`pogbench.models.image_runner.run_image_model` feeds it the crops from
  ``pogbench annotate`` and maps its gaze vectors to the screen.
* :class:`TraceModel` — anything that turns one session into a gaze trace directly (the
  landmark baseline, diagnostics, a wrapped image model).

The runner accepts both: a registered model with ``predict_session`` is called directly; one
with ``predict`` and a ``spec`` (an image model) goes through ``run_image_model``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from pogbench.contracts.trace import TraceInfo
from pogbench.data.derived import Derived
from pogbench.data.sessions import Session


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    input: Literal["normalized_face", "normalized_eyes", "full_frame"]
    input_size: tuple[int, int]
    channel_order: Literal["RGB", "BGR"] = "RGB"
    normalization: dict[str, Any] = field(default_factory=dict)  # mean/std, focal, distance
    output: Literal["gaze_vector", "screen_px", "aoi_class"] = "gaze_vector"
    pitchyaw_convention: str = "mpiigaze"  # see pogbench.geometry.angles
    trained_on: tuple[str, ...] = ()  # dataset/participant ids, for train/test overlap checks
    version: str = "0"  # bump when the model changes; part of the prediction cache key
    weights_sha256: str = ""  # hash of the weights file, so retrained weights never reuse old outputs


class GazeModel(Protocol):
    spec: AdapterSpec

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        """(N, H, W, 3) uint8 → {"gaze": (N, 3) unit vectors in the normalized camera frame,
        "uncertainty": (N,) optional}. Or {"screen_px": (N, 2)} / {"aoi": (N,)}."""
        ...

    def trainable_module(self) -> Any:
        """Optional: the torch.nn.Module to fine-tune (use pogbench.hardware.select_device())."""
        ...


@dataclass
class SessionInputs:
    """What a model may use for one session. ``reference`` is only for diagnostics (oracles);
    a real model must never read it."""

    session: Session
    derived: Derived | None = None
    reference: pd.DataFrame | None = None
    reference_info: TraceInfo | None = None


@dataclass
class Prediction:
    trace: pd.DataFrame | None
    info: TraceInfo | None
    unavailable: str = ""  # why the model could not run on this session (empty = it ran)


class TraceModel(Protocol):
    name: str
    version: str

    def predict_session(self, inputs: SessionInputs) -> Prediction:
        """A gaze trace (pogbench.contracts.trace) for the whole session, or a reason it can't."""
        ...


def unavailable(reason: str) -> Prediction:
    return Prediction(trace=None, info=None, unavailable=reason)
