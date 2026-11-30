"""Hand coding (annotations.csv) → a human-coding reference. This is the reference latency and
look durations will depend on, so its rules are pinned here."""

import numpy as np
import pandas as pd
import pytest

from pogbench.evaluation.events import AOI, Trial
from pogbench.evaluation.groundtruth import from_annotations, read_annotations
from pogbench.evaluation.metrics.psycho import measure_trial
from pogbench.evaluation.metrics.settings import MeasureSettings

T = np.arange(0.0, 3000.0, 33.3)


def coding(rows, coder="A"):
    return pd.DataFrame([{"t_start_ms": a, "t_end_ms": b, "code": c, "coder_id": coder} for a, b, c in rows])


def test_codes_become_labels_and_uncoded_or_uncertain_time_stays_unknown():
    ref, info = from_annotations(coding([(0, 1000, "ball"), (1000, 1200, "uncertain"), (1500, 3000, "star")]),
                                 T, "S", "P")
    at = ref.set_index("t_ms")
    assert info.reference_type == "human_coding" and "coder A" in info.notes
    assert at.loc[T[3], "label"] == "ball" and at.loc[T[3], "status"] == "ok"
    assert at.loc[T[32], "status"] == "uncertain"  # 1065.6 ms
    assert at.loc[T[40], "status"] == "no_data"  # 1332 ms: nobody coded it
    assert at.loc[T[60], "label"] == "star"


def test_one_coder_per_reference_and_blank_coder_ids():
    two = pd.concat([coding([(0, 3000, "ball")], "A"), coding([(0, 3000, "star")], "B")])
    with pytest.raises(ValueError, match="several coders"):
        from_annotations(two, T, "S", "P")
    ref_b, _ = from_annotations(two, T, "S", "P", coder="B")
    assert set(ref_b["label"]) == {"star"}
    with pytest.raises(ValueError, match="no annotations by coder 'C'"):
        from_annotations(two, T, "S", "P", coder="C")
    unnamed, info = from_annotations(coding([(0, 3000, "ball")], coder=None), T, "S", "P")
    assert (unnamed["status"] == "ok").all() and "coder unnamed" in info.notes  # was silently empty
    mixed = pd.concat([coding([(0, 1000, "ball")], "A"), coding([(1000, 3000, "star")], None)])
    with pytest.raises(ValueError, match="no coder_id"):
        from_annotations(mixed, T, "S", "P")


def test_overlapping_and_reversed_intervals_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="overlapping"):
        from_annotations(coding([(0, 1000, "ball"), (900, 2000, "star")]), T, "S", "P")
    path = tmp_path / "annotations.csv"
    coding([(0, 1000, "ball"), (2000, 1500, "star")]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="end before they start"):
        read_annotations(path)


def test_hand_coding_gives_latency_where_displayed_targets_cannot():
    """Coded looking at the distractor until 600 ms after the cue, then at the target: a
    human-coding reference supports latency (displayed targets never do)."""
    trial = Trial(session_id="S", participant_id="P", block=0, trial=0, condition="", t_start_ms=0.0,
                  t_end_ms=3000.0, aois=(AOI("ball", 0, 0, 100, 100), AOI("star", 200, 0, 300, 100)),
                  target="star", anchor_event="cue", anchor_ms=500.0)
    ref, info = from_annotations(coding([(0, 1100, "ball"), (1100, 3000, "star")]), T, "S", "P")
    settings = MeasureSettings(window_ms=(0.0, 2000.0), max_sample_gap_ms=50.0)
    m = {x.metric: x for x in measure_trial(ref, trial, settings, info.reference_type, 1000, 500, info.nominal_period_ms)}
    assert m["latency_ms"].outcome == "ok" and abs(m["latency_ms"].value - 600) <= 33.3
    assert m["coverage"].outcome == "ok" and m["coverage"].value == 1.0
