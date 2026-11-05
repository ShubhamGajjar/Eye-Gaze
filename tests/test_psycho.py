"""Hand-calculated cases for the demonstration definitions (docs/metric_spec.md)."""

import numpy as np
import pandas as pd
import pytest

from pogbench.analysis.compare import compare_measures
from pogbench.events import AOI, Trial
from pogbench.metrics.psycho import measure_trial
from pogbench.metrics.settings import MeasureSettings

SETTINGS = MeasureSettings(window_ms=(0.0, 2000.0), min_coverage=0.5, min_look_ms=200.0, max_sample_gap_ms=100.0)
TRIAL = Trial(session_id="S", participant_id="P", block=0, trial=0, condition="", t_start_ms=0.0, t_end_ms=4000.0,
              aois=(AOI("D", 0, 0, 100, 100), AOI("T", 200, 0, 300, 100)), target="T",
              anchor_event="cue", anchor_ms=1000.0)


def trace(*segments: tuple[float, float, str], step: float = 100.0) -> pd.DataFrame:
    """Label trace from (start, end, state) relative to the cue; state = D, T, away, other,
    no_face or drop (no samples)."""
    rows = []
    for a, b, state in segments:
        if state == "drop":
            continue
        for t in np.arange(a, b, step):
            ok = state != "no_face"
            rows.append({"t_ms": 1000.0 + t, "x_px": np.nan, "y_px": np.nan, "status": "ok" if ok else "no_face",
                         "label": state if ok else "", "source": "model:test"})
    return pd.DataFrame(rows)


def measures(tr: pd.DataFrame, reference_type=None, trial=TRIAL) -> dict:
    return {m.metric: m for m in measure_trial(tr, trial, SETTINGS, reference_type, 1000, 500)}


def latency(*segments):
    return measures(trace((-1000, 0, "D"), *segments))["latency_ms"]


def test_simple_latency_dwell_and_proportion():
    m = measures(trace((-1000, 600, "D"), (600, 3000, "T")))
    assert m["latency_ms"].outcome == "ok" and m["latency_ms"].value == 600
    assert m["dwell_target_ms"].value == 1400 and m["dwell_distractor_ms"].value == 600
    assert m["prop_target"].value == pytest.approx(0.7) and m["coverage"].value == 1.0


def test_your_case_target_gap_target_is_uncertain():
    m = latency((0, 800, "D"), (800, 900, "T"), (900, 1000, "no_face"), (1000, 1100, "T"), (1100, 3000, "D"))
    assert m.outcome == "uncertain" and m.detail == {"earliest_ms": 800.0, "certain_ms": None}


def test_gap_after_a_clear_first_look_changes_nothing():
    m = latency((0, 600, "D"), (600, 1200, "T"), (1200, 1400, "no_face"), (1400, 3000, "T"))
    assert m.outcome == "ok" and m.value == 600


def test_short_gap_between_off_target_samples_cannot_hide_a_look():
    m = latency((0, 300, "D"), (300, 400, "no_face"), (400, 900, "D"), (900, 3000, "T"))
    assert m.outcome == "ok" and m.value == 900


def test_gap_just_before_a_look_gives_a_range():
    m = latency((0, 500, "D"), (500, 600, "no_face"), (600, 3000, "T"))
    assert m.outcome == "uncertain" and m.detail == {"earliest_ms": 500.0, "certain_ms": 600.0}


def test_unknown_state_at_the_cue_is_uncertain():
    m = measures(trace((-1000, 0, "D"), (0, 100, "no_face"), (100, 3000, "T")))["latency_ms"]
    assert m.outcome == "uncertain" and "anchor is unknown" in m.reason


def test_missing_data_at_the_window_end_is_not_no_response():
    m = latency((0, 1700, "D"), (1700, 2000, "drop"))
    assert m.outcome == "uncertain"


def test_no_response_needs_a_fully_observed_window():
    assert latency((0, 3000, "D")).outcome == "no_response"
    assert latency((0, 500, "D"), (500, 650, "T"), (650, 3000, "D")).outcome == "no_response"  # 150 ms < 200


def test_started_on_target_or_elsewhere_is_excluded():
    on_target = measures(trace((-1000, 3000, "T")))["latency_ms"]
    elsewhere = measures(trace((-1000, 300, "other"), (300, 3000, "T")))["latency_ms"]
    assert on_target.outcome == "excluded" and "started on the target" in on_target.reason
    assert elsewhere.outcome == "excluded" and "elsewhere" in elsewhere.reason


def test_low_coverage_excludes_everything_but_coverage():
    m = measures(trace((-1000, 0, "D"), (0, 300, "D"), (300, 1000, "no_face"), (1000, 1600, "drop"), (1600, 3000, "T")))
    assert m["coverage"].value == pytest.approx(0.35)
    for name in ("dwell_target_ms", "prop_target", "latency_ms"):
        assert m[name].outcome == "excluded" and "coverage 0.35 < 0.5" in m[name].reason


def test_per_metric_threshold_override():
    strict = MeasureSettings(window_ms=(0.0, 2000.0), max_sample_gap_ms=100.0, per_metric={"latency_ms": {"min_coverage": 0.95}})
    tr = trace((-1000, 0, "D"), (0, 600, "D"), (600, 800, "no_face"), (800, 3000, "T"))
    m = {x.metric: x for x in measure_trial(tr, TRIAL, strict, None, 1000, 500)}
    assert m["latency_ms"].outcome == "excluded" and m["dwell_target_ms"].outcome == "ok"


def test_zero_denominator_is_undefined():
    m = measures(trace((-1000, 3000, "other")))
    assert m["prop_target"].outcome == "undefined"


def test_identical_traces_give_zero_error_everywhere():
    tr = trace((-1000, 450, "D"), (450, 900, "T"), (900, 1000, "no_face"), (1000, 3000, "T"))
    rows = compare_measures(list(measures(tr).values()), list(measures(tr).values()))
    compared = [r for r in rows if r["outcome"] == "compared"]
    assert compared and all(r["error"] == 0 for r in compared)
    assert all(r["outcome"] in ("compared", "not_compared") for r in rows)


def test_displayed_targets_cannot_give_latency_or_coverage():
    m = measures(trace((-1000, 0, "D"), (0, 3000, "T")), reference_type="displayed_target")
    assert m["latency_ms"].outcome == "unavailable" and "not when the eyes moved" in m["latency_ms"].reason
    assert m["coverage"].outcome == "unavailable"
    assert m["dwell_target_ms"].outcome == "ok"


def test_missing_anchor_makes_every_metric_unavailable():
    trial = Trial(**{**TRIAL.__dict__, "anchor_ms": None})
    out = measure_trial(trace((0, 3000, "T")), trial, SETTINGS, None, 1000, 500)
    assert {m.outcome for m in out} == {"unavailable"} and "no 'cue' event logged" in out[0].reason
