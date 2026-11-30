"""Compare a prediction's behavioural measures with the reference's (stage 9).

Error = prediction − reference, computed only when both sides are ``ok``. Latency also has
outcome categories: ``agree_no_response``, ``missed_response`` (the reference responded, the
prediction did not) and ``false_response`` (the other way round). Anything else is
``not_compared``, with the reason from whichever side failed.

Summaries weight each *participant* equally; participant-level uncertainty and agreement
statistics need ``statistics.min_participants`` people and are otherwise reported as
unavailable with that reason.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pogbench.evaluation.analysis.agreement import bland_altman, icc, lin_ccc, spearman
from pogbench.evaluation.analysis.stats import bootstrap_ci, participant_means
from pogbench.evaluation.metrics.psycho import NO_RESPONSE, OK, Measure
from pogbench.evaluation.metrics.settings import StatisticsSettings

COMPARISON_COLUMNS = [
    "participant", "session", "trial", "condition", "prediction", "metric", "unit",
    "reference_value", "prediction_value", "error", "abs_error", "outcome", "reason",
    "reference_outcome", "prediction_outcome", "claim",
]


def compare_measures(reference: list[Measure], prediction: list[Measure]) -> list[dict[str, Any]]:
    """Pair two lists of measures (same trial) metric by metric."""
    pred = {m.metric: m for m in prediction}
    rows = []
    for r in reference:
        p = pred.get(r.metric)
        if p is None:
            continue
        row: dict[str, Any] = {"metric": r.metric, "unit": r.unit, "reference_value": r.value,
                               "prediction_value": p.value, "error": None, "abs_error": None,
                               "reference_outcome": r.outcome, "prediction_outcome": p.outcome, "reason": ""}
        if r.outcome == OK and p.outcome == OK and r.value is not None and p.value is not None:
            err = float(p.value) - float(r.value)
            row.update(outcome="compared", error=err, abs_error=abs(err))
        elif r.metric == "latency_ms" and {r.outcome, p.outcome} <= {OK, NO_RESPONSE}:
            row["outcome"] = {(NO_RESPONSE, NO_RESPONSE): "agree_no_response",
                              (OK, NO_RESPONSE): "missed_response",
                              (NO_RESPONSE, OK): "false_response"}[(r.outcome, p.outcome)]
        else:
            row["outcome"] = "not_compared"
            parts = []
            if r.outcome != OK:
                parts.append(f"reference {r.outcome}: {r.reason}")
            if p.outcome != OK:
                parts.append(f"prediction {p.outcome}: {p.reason}")
            row["reason"] = "; ".join(parts)
        rows.append(row)
    return rows


def summarize(comparisons: pd.DataFrame, stats: StatisticsSettings) -> list[dict[str, Any]]:
    """One summary per (prediction variant, metric). ``bias`` and ``mae`` weight each participant
    equally (trials are averaged within a person first: per trial → per participant → across
    participants); ``trial_bias`` / ``trial_mae`` pool every compared trial instead."""
    out = []
    if comparisons.empty:
        return out
    for (variant, metric), part in comparisons.groupby(["prediction", "metric"], sort=True):
        done = part[part["outcome"] == "compared"]
        people = participant_means(done, "error") if len(done) else pd.Series(dtype=float)
        abs_people = participant_means(done, "abs_error") if len(done) else pd.Series(dtype=float)
        row: dict[str, Any] = {
            "prediction": variant, "metric": metric, "unit": part["unit"].iloc[0],
            "trials": int(len(part)), "compared": int(len(done)),
            "outcomes": {k: int(v) for k, v in part["outcome"].value_counts().sort_index().items()},
            "not_compared_reasons": {k: int(v) for k, v in
                                     part.loc[part["outcome"] == "not_compared", "reason"].value_counts().items()},
            "bias": float(people.mean()) if len(people) else None,
            "mae": float(abs_people.mean()) if len(abs_people) else None,
            "trial_bias": float(done["error"].mean()) if len(done) else None,
            "trial_mae": float(done["abs_error"].mean()) if len(done) else None,
            "claim": part["claim"].iloc[0],
        }
        row["participants"] = int(len(people))
        if len(people) >= stats.min_participants:
            lo, hi = bootstrap_ci(people.to_numpy(), stats.bootstrap, stats.seed)
            ref_p = participant_means(done, "reference_value")
            pred_p = participant_means(done, "prediction_value")
            row["participant_bias"] = float(people.mean())
            row["participant_bias_ci95"] = [lo, hi]
            row["bland_altman"] = bland_altman(ref_p.to_numpy(), pred_p.to_numpy())
            row["icc2_1"] = icc(np.column_stack([ref_p.to_numpy(), pred_p.to_numpy()]))["icc2_1"]
            row["ccc"] = lin_ccc(ref_p.to_numpy(), pred_p.to_numpy())
            row["spearman"] = spearman(ref_p.to_numpy(), pred_p.to_numpy())
        else:
            row["participant_statistics"] = (
                f"unavailable: {len(people)} participant(s) with compared trials; uncertainty and "
                f"agreement statistics need at least {stats.min_participants}")
        out.append(row)
    return out
