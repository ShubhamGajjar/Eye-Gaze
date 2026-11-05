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
        n_people = int(part["participant"].nunique())
        rows.append({
            "attribute": attribute,
            "group": "unknown" if pd.isna(level) else str(level),
            "participants": n_people,
            "sessions": int(part["session"].nunique()),
            "mean": float(part[value].mean()),
            "median": float(part[value].median()),
            "warning": "" if n_people >= min_participants else
                       f"only {n_people} participant(s): too few to say anything about this group",
        })
    return pd.DataFrame(rows)
