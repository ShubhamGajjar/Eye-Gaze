import pandas as pd

from pogbench.evaluation.analysis.compare import COMPARISON_COLUMNS, compare_measures, summarize
from pogbench.evaluation.metrics.psycho import Measure
from pogbench.evaluation.metrics.settings import StatisticsSettings


def m(value, outcome="ok", metric="latency_ms", reason=""):
    return Measure(metric, value, "ms", outcome, reason)


def outcome(ref, pred):
    return compare_measures([ref], [pred])[0]


def test_latency_outcome_categories():
    assert outcome(m(600), m(800))["error"] == 200
    assert outcome(m(None, "no_response"), m(None, "no_response"))["outcome"] == "agree_no_response"
    assert outcome(m(600), m(None, "no_response"))["outcome"] == "missed_response"
    assert outcome(m(None, "no_response"), m(700))["outcome"] == "false_response"
    row = outcome(m(600), m(None, "uncertain", reason="gap"))
    assert row["outcome"] == "not_compared" and row["reason"] == "prediction uncertain: gap"


def test_no_response_is_not_a_number_for_other_metrics():
    row = outcome(m(0.5, metric="prop_target"), m(None, "undefined", metric="prop_target", reason="denominator 0"))
    assert row["outcome"] == "not_compared" and row["error"] is None


def _rows(people, errors):
    rows = []
    for p, e in zip(people, errors, strict=True):
        rows.append({c: None for c in COMPARISON_COLUMNS} | {
            "participant": p, "session": p, "trial": "b0t0", "prediction": "model", "metric": "dwell_target_ms",
            "unit": "ms", "reference_value": 1000.0, "prediction_value": 1000.0 + e, "error": e, "abs_error": abs(e),
            "outcome": "compared", "claim": "c"})
    return pd.DataFrame(rows)


def test_summary_weights_participants_and_needs_enough_of_them():
    few = summarize(_rows(["A", "A", "B"], [10.0, 30.0, -20.0]), StatisticsSettings(min_participants=5))[0]
    # A averages +20 and B −20, so the per-person bias is 0; pooling the three trials gives 20/3
    assert few["bias"] == 0.0 and few["trial_bias"] == 20 / 3
    assert few["participants"] == 2 and "unavailable" in few["participant_statistics"]
    many = summarize(_rows(list("ABCDEF"), [10.0, -5.0, 0.0, 20.0, 5.0, -10.0]), StatisticsSettings(min_participants=5, bootstrap=500))[0]
    assert many["participants"] == 6 and many["participant_bias_ci95"][0] <= many["participant_bias"] <= many["participant_bias_ci95"][1]
    assert "bland_altman" in many and "icc2_1" in many


def test_bias_and_mae_weight_each_participant_equally():
    """Ten trials of one person at +100 and one of another at −100: the spec averages within a
    person first, so the bias is 0 (pooling trials would say 81.8)."""
    rows = ([{"prediction": "m", "metric": "latency_ms", "unit": "ms", "participant": "P1", "outcome": "compared",
              "error": 100.0, "abs_error": 100.0, "reference_value": 500.0, "prediction_value": 600.0,
              "reason": "", "claim": ""}] * 10
            + [{"prediction": "m", "metric": "latency_ms", "unit": "ms", "participant": "P2", "outcome": "compared",
                "error": -100.0, "abs_error": 100.0, "reference_value": 500.0, "prediction_value": 400.0,
                "reason": "", "claim": ""}])
    (s,) = summarize(pd.DataFrame(rows), StatisticsSettings())
    assert s["bias"] == 0.0 and s["mae"] == 100.0 and s["participants"] == 2
    assert abs(s["trial_bias"] - 81.818) < 1e-3
