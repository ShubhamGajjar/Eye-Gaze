"""Model adapter contract (workstream B → pipeline). See docs/model_adapter.md.

Every model, however it was trained, is wrapped so the pipeline can call it the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np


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


class GazeModel(Protocol):
    spec: AdapterSpec

    def predict(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        """(N, H, W, 3) uint8 → {"gaze": (N, 3) unit vectors in the normalized camera frame,
        "uncertainty": (N,) optional}. Or {"screen_px": (N, 2)} / {"aoi": (N,)}."""
        ...

    def trainable_module(self) -> Any:
        """Optional: the torch.nn.Module to fine-tune (use pogbench.hardware.select_device())."""
        ...
