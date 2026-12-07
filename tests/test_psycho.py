"""Hand-calculated cases for the demonstration definitions (docs/metric_spec.md)."""

import numpy as np
import pandas as pd
import pytest

from eyegaze.evaluation.analysis.compare import compare_measures
from eyegaze.evaluation.events import AOI, CircleAOI, Trial, known_time, trial_timeline
from eyegaze.evaluation.metrics.psycho import measure_trial
from eyegaze.evaluation.metrics.settings import MeasureSettings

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


def test_window_is_cut_at_the_trial_end():
    """The recorder ends an AOI trial 1800 ms after the cue, but the anchor (speech start) comes
    250 ms later. Time after the trial is not missing data: a fully observed trial that never
    reaches the target stays no_response, with full coverage."""
    trial = Trial(**{**TRIAL.__dict__, "anchor_ms": 1250.0, "t_end_ms": 2800.0})
    m = measures(trace((-1000, 1800, "D")), trial=trial)
    assert m["latency_ms"].outcome == "no_response" and m["coverage"].value == 1.0
    assert m["dwell_distractor_ms"].value == 1550  # the window [1250, 2800) is 1550 ms long


def test_prediction_is_scored_only_where_the_reference_is_known():
    """Displayed targets name the object only from 500 ms after the cue. A prediction that is
    right throughout must agree exactly: both sides are measured over the same 1500 ms."""
    ref = trace((500, 2000, "T"))
    pred = trace((-1000, 500, "D"), (500, 2000, "T"))
    ref_m = measures(ref, reference_type="displayed_target")
    known = known_time(trial_timeline(ref, TRIAL, 1000, 500, SETTINGS.max_sample_gap_ms))
    pred_m = {m.metric: m for m in measure_trial(pred, TRIAL, SETTINGS, None, 1000, 500, scored=known)}
    assert ref_m["dwell_target_ms"].value == pred_m["dwell_target_ms"].value == 1500
    assert pred_m["dwell_distractor_ms"].value == 0 and pred_m["coverage"].value == 1.0
    assert ref_m["prop_target"].value == pred_m["prop_target"].value == 1.0
    errors = [r["error"] for r in compare_measures(list(ref_m.values()), list(pred_m.values())) if r["outcome"] == "compared"]
    assert errors and all(e == 0 for e in errors)
    # without the rule the prediction would carry 500 ms of distractor time the reference cannot see
    assert measures(pred)["dwell_distractor_ms"].value == 500


def test_displayed_targets_need_enough_instructed_time():
    m = measures(trace((1400, 2000, "T")), reference_type="displayed_target")  # 600 of the 2000 ms
    assert m["dwell_target_ms"].outcome == "excluded" and "instruction covers only 0.30" in m["dwell_target_ms"].reason


def test_per_metric_window_override_is_applied():
    s = MeasureSettings(window_ms=(0.0, 2000.0), max_sample_gap_ms=100.0,
                        per_metric={"latency_ms": {"window_ms": [0.0, 1000.0]}})
    m = {x.metric: x for x in measure_trial(trace((-1000, 1200, "D"), (1200, 3000, "T")), TRIAL, s, None, 1000, 500)}
    assert m["latency_ms"].outcome == "no_response"  # the look at +1200 ms is outside latency's window
    assert m["dwell_target_ms"].value == 800  # dwell keeps the 2000 ms window


@pytest.mark.parametrize("text, message", [
    ("per_metric: {dwell_target_ms: {min_coverage: 0.9}}", "is not a metric"),
    ("per_metric: {latency_ms: {anchor_event: cue_on}}", "cannot differ per metric"),
    ("per_metric: {latency_ms: {min_coverge: 0.9}}", "unsupported settings"),
    ("latency_requires_start_on: target", "must be one of"),
    ("statistics: {min_participants: 1}", "at least 2"),
])
def test_settings_that_would_be_ignored_are_refused(tmp_path, text, message):
    from eyegaze.evaluation.metrics.settings import load_settings

    path = tmp_path / "s.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_settings(path)


# -- looks and shifts (hand-calculated; window = the 2000 ms after the cue, min look 200 ms) --------

def looks(*segments):
    m = measures(trace((-1000, 0, "D"), *segments))
    return {k: (m[k].value if m[k].outcome == "ok" else m[k].outcome)
            for k in ("look_count", "longest_look_ms", "mean_look_ms", "shift_count")}


def test_one_look_after_a_shift():
    assert looks((0, 600, "D"), (600, 3000, "T")) == {
        "look_count": 1, "longest_look_ms": 1400, "mean_look_ms": 1400, "shift_count": 1}


def test_a_glance_away_shorter_than_a_look_does_not_end_it():
    assert looks((0, 600, "D"), (600, 1000, "T"), (1000, 1100, "D"), (1100, 3000, "T")) == {
        "look_count": 1, "longest_look_ms": 1400, "mean_look_ms": 1400, "shift_count": 1}


def test_looking_away_for_a_whole_look_makes_two_looks_and_three_shifts():
    assert looks((0, 600, "D"), (600, 1000, "T"), (1000, 1400, "D"), (1400, 3000, "T")) == {
        "look_count": 2, "longest_look_ms": 600, "mean_look_ms": 500, "shift_count": 3}


def test_the_starting_place_counts_whatever_its_length_but_a_short_end_does_not():
    # starts on the target for 100 ms (not a look), leaves, comes back: 2 shifts, 1 look
    assert looks((0, 100, "T"), (100, 1000, "D"), (1000, 3000, "T")) == {
        "look_count": 1, "longest_look_ms": 1000, "mean_look_ms": 1000, "shift_count": 2}
    # leaves the target only 100 ms before the window ends: not yet a look away
    assert looks((0, 600, "D"), (600, 1900, "T"), (1900, 3000, "D"))["shift_count"] == 1


def test_no_look_is_zero_looks_and_no_longest():
    assert looks((0, 3000, "D")) == {
        "look_count": 0, "longest_look_ms": "no_response", "mean_look_ms": "no_response", "shift_count": 0}


def test_short_missing_data_inside_a_look_changes_nothing():
    assert looks((0, 600, "D"), (600, 1000, "T"), (1000, 1100, "no_face"), (1100, 3000, "T")) == {
        "look_count": 1, "longest_look_ms": 1400, "mean_look_ms": 1400, "shift_count": 1}


def test_missing_data_long_enough_to_be_a_look_away_is_uncertain():
    m = measures(trace((-1000, 600, "D"), (600, 1000, "T"), (1000, 1300, "no_face"), (1300, 3000, "T")))
    assert m["look_count"].outcome == "uncertain"
    assert m["look_count"].detail == {"if_missing_off_target": 2, "if_missing_on_target": 1}
    assert m["longest_look_ms"].detail == {"if_missing_off_target": 700, "if_missing_on_target": 1400}
    assert m["shift_count"].detail == {"if_missing_off_target": 3, "if_missing_on_target": 1}


def test_displayed_targets_cannot_give_looks_or_shifts():
    m = measures(trace((-1000, 0, "D"), (0, 3000, "T")), reference_type="displayed_target")
    assert m["look_count"].outcome == m["shift_count"].outcome == "unavailable"


# -- dot trials: one circular AOI, no distractor ------------------------------------------------

DOT = Trial(session_id="S", participant_id="P", block=2, trial=0, condition="saccades", t_start_ms=1000.0,
            t_end_ms=3000.0, aois=(CircleAOI("dot", 500.0, 250.0, 50.0),), target="dot", anchor_event="dot_onset",
            anchor_ms=1000.0, kind="dot", segment=1)


def gaze(*segments: tuple[float, float, float, float], step: float = 100.0) -> pd.DataFrame:
    """Estimate trace from (start, end, x, y) relative to the dot onset."""
    rows = [{"t_ms": 1000.0 + t, "x_px": x, "y_px": y, "status": "ok", "source": "model:test"}
            for a, b, x, y in segments for t in np.arange(a, b, step)]
    return pd.DataFrame(rows)


def dot_measures(tr):
    return {m.metric: m for m in measure_trial(tr, DOT, SETTINGS, None, 1000, 500)}


def test_dot_trial_measures_from_coordinates():
    # on the old dot (far away) for 300 ms, then 40 px from the new dot's centre (inside the 50 px circle)
    m = dot_measures(gaze((-500, 300, 100.0, 100.0), (300, 2000, 540.0, 250.0)))
    assert m["latency_ms"].outcome == "ok" and m["latency_ms"].value == 300
    assert m["dwell_target_ms"].value == 1700 and m["dwell_distractor_ms"].value == 0
    assert m["prop_target"].value == pytest.approx(0.85) and m["prop_target"].detail == {"denominator": "observed time"}
    assert m["look_count"].value == 1 and m["shift_count"].value == 1 and m["longest_look_ms"].value == 1700


def test_dot_trial_just_outside_the_circle_is_off_the_dot():
    m = dot_measures(gaze((-500, 2000, 551.0, 250.0)))  # 51 px from the centre, radius 50
    assert m["dwell_target_ms"].value == 0 and m["latency_ms"].outcome == "no_response"


def test_dot_trial_latency_needs_the_gaze_to_start_off_the_dot():
    m = dot_measures(gaze((-500, 2000, 500.0, 250.0)))
    assert m["latency_ms"].outcome == "excluded" and "did not start off the dot" in m["latency_ms"].reason
    assert m["prop_target"].value == 1.0 and m["shift_count"].value == 0 and m["look_count"].value == 1


def test_dot_aoi_radius_must_be_a_positive_angle(tmp_path):
    from eyegaze.evaluation.metrics.settings import load_settings

    path = tmp_path / "s.yaml"
    path.write_text("dot_aoi_radius_deg: 0", encoding="utf-8")
    with pytest.raises(ValueError, match="dot_aoi_radius_deg"):
        load_settings(path)


def test_short_gaps_while_looking_away_do_not_make_a_look():
    """Frequent short gaps (e.g. a camera that skips frames) inside a stretch off the target are
    too short to hold a look: counting them as on the target must not join them into one."""
    assert looks((0, 100, "D"), (100, 200, "no_face"), (200, 300, "D"), (300, 400, "no_face"), (400, 600, "D"),
                 (600, 3000, "T")) == {"look_count": 1, "longest_look_ms": 1400, "mean_look_ms": 1400, "shift_count": 1}
