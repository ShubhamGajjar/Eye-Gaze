"""Subgroup slices: glasses, lighting, device, age group and consented demographics.

Results are summarised per group with the number of *participants*, and groups smaller than
``min_participants`` are flagged — a slice of one or two people says nothing about a trait.
"""

from __future__ import annotations

import pandas as pd


def slice_summary(df: pd.DataFrame, attribute: str, value: str, min_participants: int = 5) -> pd.DataFrame:
    """One row per value of ``attribute``: participants, sessions, mean and median of ``value``."""
    rows = []
    for level, part in df.dropna(subset=[value]).groupby(attribute, dropna=False):
        per_person = part.groupby("participant")[value].mean()  # each person counts once, however many sessions
        n_people = int(len(per_person))
        rows.append({
            "attribute": attribute,
            "group": "unknown" if pd.isna(level) else str(level),
            "participants": n_people,
            "sessions": int(part["session"].nunique()),
            "mean": float(per_person.mean()),
            "median": float(per_person.median()),
            "warning": "" if n_people >= min_participants else
                       f"only {n_people} participant(s): too few to say anything about this group",
        })
    return pd.DataFrame(rows)
