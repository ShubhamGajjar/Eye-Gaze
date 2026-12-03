"""Participant-disjoint splits. Generated once with a seed, saved, and read by every stage.

Never split by frame or by session: frames of one person are highly correlated, so a
person in both train and test inflates every accuracy number.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def participant_split(
    participants: Sequence[str], seed: int = 0, val_frac: float = 0.15, test_frac: float = 0.15
) -> dict[str, list[str]]:
    people = sorted(set(participants))
    rng = np.random.default_rng(seed)
    order = [people[i] for i in rng.permutation(len(people))]
    n = len(order)
    n_test = max(1, round(n * test_frac)) if n >= 3 else 0
    n_val = max(1, round(n * val_frac)) if n >= 3 else 0
    split = {
        "test": sorted(order[:n_test]),
        "val": sorted(order[n_test : n_test + n_val]),
        "train": sorted(order[n_test + n_val :]),
    }
    assert not (set(split["train"]) & set(split["test"])), "participant leak"
    return split


def lopo_folds(participants: Sequence[str]) -> list[dict[str, list[str] | str]]:
    """Leave-one-participant-out folds."""
    people = sorted(set(participants))
    return [{"test": p, "train": [q for q in people if q != p]} for p in people]


def save_splits(path: Path, participants: Sequence[str], seed: int = 0) -> dict:
    obj = {
        "seed": seed,
        "unit": "participant",
        "split": participant_split(participants, seed),
        "lopo": lopo_folds(participants),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return obj
