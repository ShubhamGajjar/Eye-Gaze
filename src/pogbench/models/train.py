"""Optional training (stage 3): fit a model's trainable part on the *training* participants of
a participant split, and save a versioned artifact that records exactly who it saw.

Tier 1 (here, CPU, seconds): the ``landmark_ridge`` population map, fitted on every usable
frame of the training participants' sessions. Tier 2 (CNN fine-tuning on the NEU cluster,
``uv sync --extra train``, device via ``pogbench.hardware.select_device()``) produces the same
artifact contract. Evaluation refuses any participant listed in ``trained_on``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from pogbench.manifest import build_manifest, sha256_json, write_json_atomic
from pogbench.models.adapters.landmark_ridge import (
    FEATURE_VERSION,
    LandmarkRidge,
    features,
    fit_ridge,
    frame_masks,
)
from pogbench.models.base import SessionInputs


def train_landmark_ridge(inputs: Sequence[SessionInputs], train_participants: Sequence[str],
                         ridge: float = 1.0) -> dict[str, Any]:
    """Population ridge map from the training participants' usable frames (all blocks)."""
    keep = set(train_participants)
    Xs, Ys, sessions, people = [], [], [], set()
    for inp in inputs:
        pid = inp.session.participant_id
        if pid not in keep or inp.derived is None or inp.derived.landmarks is None:
            continue
        lab = inp.derived.labels
        meta = inp.session.meta
        X = features(lab, inp.derived.landmarks, int(meta.camera.width), int(meta.camera.height))
        use = frame_masks(lab, X)["usable"]
        if use.sum() == 0:
            continue
        Xs.append(X[use])
        Ys.append(lab.loc[use, ["target_x_norm", "target_y_norm"]].to_numpy(np.float64))
        sessions.append(inp.session.session_id)
        people.add(pid)
    if not Xs:
        raise ValueError("no usable training frames: annotate the training sessions first")
    ridge_map = fit_ridge(np.vstack(Xs), np.vstack(Ys), ridge)
    params = {"population": ridge_map.to_dict(), "ridge": ridge}
    return {
        "model": LandmarkRidge.name, "version": LandmarkRidge.version, "feature_version": FEATURE_VERSION,
        "params": params, "trained_on": sorted(people), "sessions": sorted(sessions),
        "frames": int(sum(len(x) for x in Xs)), "params_sha256": sha256_json(params),
        "created_at": datetime.now(UTC).isoformat(),
    }


def save_artifact(path: Path, artifact: dict[str, Any]) -> Path:
    write_json_atomic(Path(path), {**artifact, "manifest": build_manifest()})
    return Path(path)


def load_artifact(path: Path) -> dict[str, Any]:
    art = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256_json(art["params"]) != art["params_sha256"]:
        raise ValueError(f"{Path(path).name}: parameters do not match their recorded hash")
    return art


def artifact_problem(art: dict[str, Any]) -> str:
    """Why this code cannot use a saved artifact (empty = usable)."""
    if art.get("model") != LandmarkRidge.name:
        return f"no loader for trained model {art.get('model')!r}"
    if art.get("feature_version") != FEATURE_VERSION:
        return (f"built with feature version {art.get('feature_version')} but this code uses "
                f"{FEATURE_VERSION}; retrain it with `pogbench train`")
    return ""


def model_from_artifact(art: dict[str, Any]) -> LandmarkRidge:
    problem = artifact_problem(art)
    if problem:
        raise ValueError(problem)
    return LandmarkRidge(ridge=art["params"]["ridge"], population=art["params"]["population"],
                         trained_on=art["trained_on"])
