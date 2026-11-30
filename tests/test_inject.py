import numpy as np
import pandas as pd
import pytest

from pogbench.contracts.trace import TraceInfo
from pogbench.evaluation.analysis.alignment import estimate_lag_ms
from pogbench.evaluation.analysis.inject import inject
from pogbench.evaluation.events import AOI, Trial, sample_states
from pogbench.evaluation.metrics.cv import onset_lag_rows
from pogbench.evaluation.metrics.settings import SpatialSettings
from pogbench.models.adapters.diagnostics import follow_displayed_dots, labels_to_aoi_centres


def test_onset_lag_from_static_dot_jumps():
    """Contract 1.1 has no pursuit: the lag comes from the dot jumps. Gaze that lands 250 ms
    after each new dot must give a 250 ms onset lag; calibration frames are never used."""
    t = np.arange(0, 12000, 33.3)
    pos = np.array([[200, 200], [1200, 300], [600, 800], [1300, 700], [300, 600], [900, 200]])
    shown = (t // 2000).astype(int) % len(pos)
    landed = (np.maximum(t - 250, 0) // 2000).astype(int) % len(pos)
    labels = pd.DataFrame({"t_ms": t, "target_x_px": pos[shown, 0], "target_y_px": pos[shown, 1],
                           "phase": "fixation", "block_role": "train"})
    pred = pd.DataFrame({"t_ms": t, "x_px": pos[landed, 0], "y_px": pos[landed, 1], "status": "ok"})
    rows = {r["metric"]: r for r in onset_lag_rows(labels, pred, SpatialSettings())}
    assert abs(rows["onset_lag_ms"]["value"] - 250) <= 20 and rows["onset_jumps_timed"]["value"] == 5
    assert onset_lag_rows(labels.assign(block_role="calibration"), pred, SpatialSettings()) == []


def dot_jumps(delay_ms: float, gap_after_jump_ms: float = 0.0):
    """Six dots, 2 s each, at 30 fps; the prediction lands ``delay_ms`` after each jump and has
    no samples for ``gap_after_jump_ms`` after every jump."""
    t = np.arange(0, 12000, 33.3)
    pos = np.array([[200, 200], [1200, 300], [600, 800], [1300, 700], [300, 600], [900, 200]])
    shown = (t // 2000).astype(int) % len(pos)
    landed = (np.maximum(t - delay_ms, 0) // 2000).astype(int) % len(pos)
    labels = pd.DataFrame({"t_ms": t, "target_x_px": pos[shown, 0], "target_y_px": pos[shown, 1],
                           "phase": "fixation", "block_role": "train"})
    status = np.where((t % 2000) < gap_after_jump_ms, "no_face", "ok")
    pred = pd.DataFrame({"t_ms": t, "x_px": pos[landed, 0], "y_px": pos[landed, 1], "status": status})
    return labels, pred


def test_onset_lag_is_never_guessed_inside_gaps():
    """If the prediction has no samples right after each jump, no jump can be timed: the lag is
    unavailable with the reason, not the edge of a flat correlation (135 ms for a 100 ms delay)."""
    labels, pred = dot_jumps(100.0, gap_after_jump_ms=300.0)
    (row,) = onset_lag_rows(labels, pred, SpatialSettings())
    assert row["outcome"] == "unavailable" and "gap in the prediction at the crossing" in row["reason"]


def test_onset_lag_handles_long_saccade_latencies():
    labels, pred = dot_jumps(650.0)  # e.g. a child's saccade latency plus system delay
    rows = {r["metric"]: r for r in onset_lag_rows(labels, pred, SpatialSettings())}
    assert abs(rows["onset_lag_ms"]["value"] - 650) <= 20


def test_pursuit_lag_refuses_edge_flat_and_weak_answers():
    ref = moving_trace(600)
    xy = ref[["x_px", "y_px"]].to_numpy()
    late = inject(ref, delay_ms=650.0)
    edge = estimate_lag_ms(ref["t_ms"], xy, late["t_ms"], late[["x_px", "y_px"]].to_numpy(), max_lag_ms=500)
    assert edge is not None and "edge" in edge["problem"]
    rng = np.random.default_rng(1)
    noise = rng.normal(500, 200, (len(ref), 2))
    weak = estimate_lag_ms(ref["t_ms"], xy, ref["t_ms"], noise, max_lag_ms=300, min_r=0.5)
    assert weak is not None and weak["problem"]
    good = estimate_lag_ms(ref["t_ms"], xy, ref["t_ms"], xy, max_lag_ms=300, min_r=0.5)
    assert good is not None and good["problem"] == "" and good["lag_ms"] == 0


def test_delay_oracle_on_displayed_targets_recovers_its_delay():
    """Displayed targets are usable only once the dot has settled; the oracle follows the dot on
    every frame that shows it, so its 100 ms delay comes back out of the dot-onset lag."""
    labels, _ = dot_jumps(0.0)
    settled = (labels["t_ms"] % 2000) >= 500
    ref = pd.DataFrame({"t_ms": labels["t_ms"], "x_px": np.where(settled, labels["target_x_px"], np.nan),
                        "y_px": np.where(settled, labels["target_y_px"], np.nan),
                        "status": np.where(settled, "ok", "no_data"), "valid": settled, "confidence": np.nan,
                        "label": "", "source": "target"})
    info = TraceInfo(source="target", kind="reference", reference_type="displayed_target")
    gappy = {r["metric"]: r for r in onset_lag_rows(labels, inject(ref, delay_ms=100.0), SpatialSettings())}
    assert gappy["onset_lag_ms"]["outcome"] == "unavailable"
    full = inject(follow_displayed_dots(ref, info, labels), delay_ms=100.0)
    rows = {r["metric"]: r for r in onset_lag_rows(labels, full, SpatialSettings())}
    assert abs(rows["onset_lag_ms"]["value"] - 100) <= 5 and rows["onset_jumps_timed"]["value"] == 5


def moving_trace(n=300, step=33.3):
    t = np.arange(n) * step
    return pd.DataFrame({"t_ms": t, "x_px": 500 + 300 * np.sin(t / 700), "y_px": 300 + 200 * np.cos(t / 900),
                         "status": "ok", "label": "", "source": "target"})


def test_zero_injection_returns_the_reference():
    ref = moving_trace()
    out = inject(ref)
    pd.testing.assert_frame_equal(out.drop(columns="source"), inject(ref, source="target").drop(columns="source"))
    assert np.allclose(out["x_px"], ref["x_px"]) and (out["status"] == "ok").all()


@pytest.mark.parametrize("delay", [50.0, 100.0, 180.0])
def test_injected_delay_is_recovered(delay):
    ref = moving_trace()
    pred = inject(ref, delay_ms=delay)
    lag = estimate_lag_ms(ref["t_ms"], ref[["x_px", "y_px"]].to_numpy(), pred["t_ms"],
                          pred[["x_px", "y_px"]].to_numpy(), max_lag_ms=400, step_ms=5)
    assert lag is not None and abs(lag["lag_ms"] - delay) <= 5


def test_offset_jitter_and_dropout():
    ref = moving_trace()
    out = inject(ref, offset_px=(10, -5), jitter_px=0.0, dropout_spans_ms=[(1000, 2000)])
    ok = out["status"] == "ok"
    assert np.allclose(out.loc[ok, "x_px"] - ref.loc[ok, "x_px"], 10)
    dropped = (ref["t_ms"] >= 1000) & (ref["t_ms"] < 2000)
    assert (out.loc[dropped, "status"] == "no_face").all() and out.loc[dropped, "x_px"].isna().all()
    noisy = inject(ref, jitter_px=20, seed=4)
    assert np.std(noisy["x_px"] - ref["x_px"]) == pytest.approx(20, rel=0.2)


def test_delay_never_interpolates_across_a_gap():
    ref = moving_trace()
    gappy = ref[(ref["t_ms"] < 3000) | (ref["t_ms"] >= 3300)].reset_index(drop=True)  # 300 ms without samples
    out = inject(gappy, delay_ms=50.0)
    t_last, t_next = gappy["t_ms"][gappy["t_ms"] < 3000].max(), gappy["t_ms"][gappy["t_ms"] >= 3300].min()
    src = out["t_ms"] - 50.0
    inside = (src > t_last + 100) & (src < t_next)
    assert inside.any() and (out.loc[inside, "status"] == "no_data").all() and out.loc[inside, "x_px"].isna().all()


def test_offset_moves_instructed_aoi_samples():
    """Label-only samples (displayed-target AOI frames, hand coding) carry no coordinates, so an
    offset could never change a behavioural measure; the oracle first puts them at the centre of
    their AOI. Here a 200 px shift to the left moves every target sample onto the distractor."""
    trial = Trial(session_id="S", participant_id="P", block=0, trial=0, condition="", t_start_ms=0.0,
                  t_end_ms=3000.0, aois=(AOI("D", 0, 0, 100, 100), AOI("T", 200, 0, 300, 100)), target="T",
                  anchor_event="cue", anchor_ms=1000.0)
    t = np.arange(0.0, 3000.0, 100.0)
    ref = pd.DataFrame({"t_ms": t, "x_px": np.nan, "y_px": np.nan, "status": "ok", "valid": True,
                        "confidence": np.nan, "label": "T", "source": "target"})
    assert set(sample_states(inject(ref, offset_px=(-200, 0)), trial.aois, 1000, 500)) == {"T"}  # labels win
    placed = labels_to_aoi_centres(ref, [trial])
    assert (placed["x_px"] == 250).all() and (placed["label"] == "").all()
    assert set(sample_states(inject(placed, offset_px=(-200, 0)), trial.aois, 1000, 500)) == {"D"}


def test_a_prediction_ahead_of_the_target_is_not_reported_as_a_lag():
    """A pursuit trace that leads the dot by 100 ms correlates well, but eyes cannot lead a
    moving dot: such a 'lag' is a distorted fit, so it is unavailable with the reason."""
    from pogbench.evaluation.metrics.cv import spatial_measures

    ref = moving_trace(600)
    lab = pd.DataFrame({"t_ms": ref["t_ms"], "block": 1, "trial": 0, "segment": 0, "phase": "pursuit",
                        "block_role": "train", "target_x_px": ref["x_px"], "target_y_px": ref["y_px"],
                        "distance_mm": 600.0})
    early = inject(ref, delay_ms=-100.0)
    rows = {(r["scope"], r["metric"]): r for r in spatial_measures(ref, early, lab, 3.78, 600.0, SpatialSettings())}
    row = rows[("pursuit", "lag_ms")]
    assert row["outcome"] == "unavailable" and "ahead of the target" in row["reason"]
    late = inject(ref, delay_ms=100.0)
    rows = {(r["scope"], r["metric"]): r for r in spatial_measures(ref, late, lab, 3.78, 600.0, SpatialSettings())}
    assert rows[("pursuit", "lag_ms")]["outcome"] == "ok" and abs(rows[("pursuit", "lag_ms")]["value"] - 100) <= 5
