"""Read a TF.js "layers-model" (``model.json`` + weight shards) into NumPy arrays.

The file holds the Keras topology and float32 weights. Nothing here needs TensorFlow or torch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TfjsModel:
    topology: dict[str, Any]
    weights: dict[str, np.ndarray]  # "layer_name/kernel" → array in Keras layout

    def submodel(self, name: str) -> dict[str, Any]:
        """Config of a nested functional model (``cnn_encoder``, ``gaze_mlp``)."""
        for layer in self.topology["model_config"]["config"]["layers"]:
            if layer["config"]["name"] == name:
                return layer["config"]
        raise KeyError(f"no submodel {name!r} in the model file")


def load_tfjs(model_json: Path) -> TfjsModel:
    model_json = Path(model_json)
    m = json.loads(model_json.read_text(encoding="utf-8"))
    if m.get("format") != "layers-model":
        raise ValueError(f"{model_json.name}: expected a TF.js layers-model, got {m.get('format')!r}")
    weights: dict[str, np.ndarray] = {}
    for group in m["weightsManifest"]:
        data = b"".join((model_json.parent / p).read_bytes() for p in group["paths"])
        offset = 0
        for w in group["weights"]:
            if w["dtype"] != "float32":
                raise ValueError(f"{w['name']}: unsupported dtype {w['dtype']}")
            n = int(np.prod(w["shape"])) if w["shape"] else 1
            weights[w["name"]] = np.frombuffer(data, np.float32, n, offset).reshape(w["shape"]).copy()
            offset += 4 * n
        if offset != len(data):
            raise ValueError(f"{model_json.name}: weight data has {len(data) - offset} unexpected trailing bytes")
    return TfjsModel(topology=m["modelTopology"], weights=weights)
