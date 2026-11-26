"""The BlazeGaze encoder in PyTorch, executed straight from the published Keras topology.

Every layer is run as the model file describes it (type, kernel, stride, activation, wiring),
so the network is exactly the published one rather than a hand-typed copy. Images are NCHW
float in [0, 1] (RGB). Keras "same" padding with stride 2 pads one more row/column at the
bottom/right than PyTorch's symmetric padding, so padding is applied explicitly; Flatten uses
Keras' channels-last order. Needs ``uv sync --extra train``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pogbench.models.blazegaze.weights import TfjsModel

SUPPORTED = {"InputLayer", "Conv2D", "DepthwiseConv2D", "MaxPooling2D", "Add", "Activation",
             "BatchNormalization", "Flatten", "Concatenate", "Dense"}


def _same_pad(x: torch.Tensor, kernel: list[int], stride: list[int]) -> torch.Tensor:
    def split(size: int, k: int, s: int) -> tuple[int, int]:
        out = -(-size // s)
        total = max((out - 1) * s + k - size, 0)
        return total // 2, total - total // 2

    top, bottom = split(x.shape[-2], kernel[0], stride[0])
    left, right = split(x.shape[-1], kernel[1], stride[1])
    return F.pad(x, (left, right, top, bottom))


def _act(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "relu":
        return F.relu(x)
    if name in ("linear", None):
        return x
    raise ValueError(f"unsupported activation {name!r}")


class KerasGraph(torch.nn.Module):
    """One Keras functional model (the layer types BlazeGaze uses), run in PyTorch."""

    def __init__(self, config: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.layers = config["layers"]
        unknown = {la["class_name"] for la in self.layers} - SUPPORTED
        if unknown:
            raise ValueError(f"unsupported Keras layers: {sorted(unknown)}")
        self.input_names = [n[0] for n in config["input_layers"]]
        self.output_name = config["output_layers"][0][0]
        self.params = torch.nn.ParameterDict()
        for layer in self.layers:
            cls, name = layer["class_name"], layer["config"]["name"]
            for key, arr in self._torch_layout(cls, name, weights).items():
                self.params[f"{name}__{key}"] = torch.nn.Parameter(torch.from_numpy(arr), requires_grad=False)

    @staticmethod
    def _torch_layout(cls: str, name: str, w: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if cls == "Conv2D":  # [kh, kw, in, out] → [out, in, kh, kw]
            return {"w": np.ascontiguousarray(w[f"{name}/kernel"].transpose(3, 2, 0, 1)), "b": w[f"{name}/bias"]}
        if cls == "DepthwiseConv2D":  # [kh, kw, in, 1] → [in, 1, kh, kw]
            return {"w": np.ascontiguousarray(w[f"{name}/depthwise_kernel"].transpose(2, 3, 0, 1)), "b": w[f"{name}/bias"]}
        if cls == "Dense":  # [in, out] → [out, in]
            return {"w": np.ascontiguousarray(w[f"{name}/kernel"].T), "b": w[f"{name}/bias"]}
        if cls == "BatchNormalization":
            return {k: w[f"{name}/{k}"] for k in ("gamma", "beta", "moving_mean", "moving_variance")}
        return {}

    def p(self, name: str, key: str) -> torch.Tensor:
        return self.params[f"{name}__{key}"]

    def forward(self, **inputs: torch.Tensor) -> torch.Tensor:
        vals: dict[str, torch.Tensor] = {}
        for layer in self.layers:
            cls, c = layer["class_name"], layer["config"]
            name = c["name"]
            if cls == "InputLayer":
                vals[name] = inputs[name]
                continue
            srcs = [vals[n[0]] for n in layer["inbound_nodes"][0]]
            x = srcs[0]
            if cls in ("Conv2D", "DepthwiseConv2D"):
                k, s = c["kernel_size"], c["strides"]
                if c["padding"] == "same":
                    x = _same_pad(x, k, s)
                groups = x.shape[1] if cls == "DepthwiseConv2D" else 1
                x = _act(F.conv2d(x, self.p(name, "w"), self.p(name, "b"), stride=tuple(s), groups=groups), c["activation"])
            elif cls == "MaxPooling2D":
                x = F.max_pool2d(x, tuple(c["pool_size"]), tuple(c["strides"]))
            elif cls == "Add":
                x = torch.stack(srcs).sum(0)
            elif cls == "Activation":
                x = _act(x, c["activation"])
            elif cls == "BatchNormalization":
                shape = (1, -1, 1, 1) if x.dim() == 4 else (1, -1)
                mean, var = self.p(name, "moving_mean").view(shape), self.p(name, "moving_variance").view(shape)
                x = (x - mean) / torch.sqrt(var + c["epsilon"]) * self.p(name, "gamma").view(shape) + self.p(name, "beta").view(shape)
            elif cls == "Flatten":
                x = (x.permute(0, 2, 3, 1) if x.dim() == 4 else x).reshape(x.shape[0], -1)
            elif cls == "Concatenate":
                x = torch.cat(srcs, dim=-1)
            elif cls == "Dense":
                x = _act(F.linear(x, self.p(name, "w"), self.p(name, "b")), c["activation"])
            vals[name] = x
        return vals[self.output_name]


class Encoder(torch.nn.Module):
    """Eye strip (N, 3, 128, 512) in [0, 1], RGB → 512-number embedding."""

    def __init__(self, model: TfjsModel) -> None:
        super().__init__()
        cfg = model.submodel("cnn_encoder")
        self.graph = KerasGraph(cfg, model.weights)
        self.input_name = self.graph.input_names[0]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.graph(**{self.input_name: image})
