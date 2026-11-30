import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pogbench.collect.protocol import load_protocol
from pogbench.collect.simulate import simulate_session
from pogbench.data.sessions import load_session
from pogbench.evaluation.events import (
    AOI,
    NO_DATA,
    Span,
    clip,
    known_time,
    sample_states,
    time_in,
    timeline,
    trials_from_session,
    unknown_outside,
    within,
)
from pogbench.evaluation.worked_example import build_example


@pytest.fixture(scope="module")
def example_root(tmp_path_factory) -> Path:
    return build_example(tmp_path_factory.mktemp("example"))


def test_timeline_uses_timestamps_and_max_gap():
    spans = timeline(np.array([0.0, 100.0, 200.0, 600.0]), ["A", "A", "A", "B"], max_gap_ms=100, nominal_period_ms=100)
    assert [(s.start, s.end, s.state) for s in spans] == [(0, 300, "A"), (300, 600, NO_DATA), (600, 700, "B")]
    window = clip(spans, 250, 800)
    assert time_in(window, {"A"}) == 50 and time_in(window, {NO_DATA}) == 300 + 100


def test_sample_states_keep_distinctions():
    aois = [AOI("L", 0, 0, 100, 100), AOI("R", 200, 0, 300, 100)]
    tr = pd.DataFrame({
        "t_ms": np.arange(7.0),
        "x_px": [50, 250, 150, -10, np.nan, np.nan, np.nan], "y_px": [50, 50, 50, 50, np.nan, np.nan, np.nan],
        "status": ["ok", "ok", "ok", "ok", "blink", "no_face", "ok"],
        "label": ["", "", "", "", "", "", "away"],
    })
    assert sample_states(tr, aois, 1000, 500).tolist() == ["L", "R", "elsewhere", "offscreen", "blink", "track_fail", "offscreen"]


def test_aoi_edges_are_half_open():
    a = AOI("A", 0, 0, 100, 100)
    assert a.contains(np.array([0.0, 99.9, 100.0]), np.array([0.0, 50.0, 50.0])).tolist() == [True, True, False]


def test_trials_from_recorder_files(example_root):
    trials = trials_from_session(load_session(example_root))
    assert [t.key for t in trials] == ["b0t0", "b0t1", "b0t2", "b0t3"]
    assert [t.target for t in trials] == ["star", "ball", "star", "star"]
    assert [t.anchor_ms for t in trials] == [1500.0, 6000.0, 10500.0, 15000.0]
    ball = trials[0].aois[0]
    assert (ball.aoi_id, ball.x0, ball.x1, ball.y0, ball.y1) == ("ball", 180.0, 780.0, 270.0, 810.0)
    assert trials[1].distractors == ("star",)


def test_missing_anchor_is_unavailable_not_an_error(example_root):
    trials = trials_from_session(load_session(example_root), anchor_event="cue_noun_onset")
    assert all(t.anchor_ms is None for t in trials)
    assert "no 'cue_noun_onset' event logged" in trials[0].missing()[0]


def test_malformed_layouts_are_rejected(example_root, tmp_path):
    copy = tmp_path / example_root.name
    shutil.copytree(example_root, copy)
    layout = json.loads((copy / "aois.json").read_text())
    layout["trials"][0]["aois"][1]["x_norm"] = 0.3  # star moved onto the ball
    (copy / "aois.json").write_text(json.dumps(layout))
    with pytest.raises(ValueError, match="overlap"):
        trials_from_session(load_session(copy))


# The built-in sessions have no picture task any more (removed on request); custom protocols can.
AOI_PROTOCOL = """name: aoi_trials
version: 1
profile: adult
blocks:
  - {type: sync_flash, name: sync_start, flashes: 1, instructions: "Start."}
  - {type: fixation, name: calibration_5pt, role: calibration, layout: {grid: [3, 3]}, dwell_ms: 900}
  - {type: aoi, name: aoi_cued, n_trials: 3, n_objects: [2, 4], preview_ms: 600, look_ms: 1800}
  - {type: sync_flash, name: sync_end, flashes: 1}
"""


def test_simulated_aoi_session_without_cue_spoken(tmp_path):
    """The simulator logs cue_on but not cue_spoken: trials build, the default anchor is missing."""
    proto = tmp_path / "aoi_trials.yaml"
    proto.write_text(AOI_PROTOCOL, encoding="utf-8")
    root = simulate_session(tmp_path / "raw", str(proto), seed=3, camera_size=(64, 48), fps=4.0)
    s = load_session(root)
    trials = trials_from_session(s)
    expected = sum(b.n_trials for b in load_protocol(proto).blocks if b.type == "aoi")
    assert expected == 3
    assert len(trials) == expected and all(t.target in {a.aoi_id for a in t.aois} for t in trials)
    assert {t.condition for t in trials} == {"learning", "recall"}
    assert all(t.anchor_ms is None for t in trials)
    assert all(t.anchor_ms is not None for t in trials_from_session(s, anchor_event="cue_on"))


def test_known_time_within_and_unknown_outside():
    spans = [Span(0, 100, "A"), Span(100, 200, NO_DATA), Span(200, 400, "B")]
    assert known_time(spans) == [(0, 100), (200, 400)]
    assert within(spans, [(50, 250)]) == [Span(50, 100, "A"), Span(100, 200, NO_DATA), Span(200, 250, "B")]
    assert unknown_outside(spans, [(50, 250)]) == [
        Span(0, 50, NO_DATA), Span(50, 100, "A"), Span(100, 200, NO_DATA), Span(200, 250, "B"), Span(250, 400, NO_DATA)]
