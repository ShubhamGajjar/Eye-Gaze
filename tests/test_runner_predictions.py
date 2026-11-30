"""How the runner builds each prediction variant: names, image models, and the rule that a
model is never scored on a participant it was trained on (fresh, cached or saved)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import pogbench.evaluation.runner as runner
from pogbench.contracts.trace import TraceInfo, write_trace
from pogbench.evaluation.runner import build_prediction, check_variant_names, variant_name
from pogbench.models import MODELS
from pogbench.models.base import AdapterSpec, Prediction, SessionInputs


def _inputs(tmp_path, pid="P1"):
    session = SimpleNamespace(session_id=f"{pid}_s", participant_id=pid, root=tmp_path)
    return SessionInputs(session=session)


def _trace():
    t = np.arange(0, 1000, 33.3)
    return pd.DataFrame({"t_ms": t, "x_px": 500.0, "y_px": 300.0, "status": "ok", "valid": True,
                         "confidence": np.nan, "label": "", "source": "model:test"})


@MODELS.register("test_image_model")
class _ImageModel:
    spec = AdapterSpec(name="test_image_model", input="normalized_face", input_size=(224, 224),
                       trained_on=("P1",), version="2", weights_sha256="abc")

    def predict(self, batch):
        raise AssertionError("the runner must go through run_image_model")


def test_image_models_go_through_the_image_runner_and_are_refused_on_training_participants(tmp_path, monkeypatch):
    seen = []

    def fake_run_image_model(model, inp):
        seen.append(model.spec.name)
        return Prediction(trace=_trace(), info=TraceInfo(source="model:test_image_model", kind="prediction",
                                                          trained_on=list(model.spec.trained_on)))

    monkeypatch.setattr(runner, "run_image_model", fake_run_image_model)
    trace, info, reason, _ = build_prediction({"model": "test_image_model"}, _inputs(tmp_path, "P2"), None)
    assert seen == ["test_image_model"] and trace is not None and reason == ""
    trace, info, reason, _ = build_prediction({"model": "test_image_model"}, _inputs(tmp_path, "P1"), None)
    assert trace is None and "P1 was in this model's training data" in reason


def test_saved_traces_are_refused_on_training_participants_and_missing_ones_are_unavailable(tmp_path):
    write_trace(tmp_path / "pred.csv", _trace(), TraceInfo(source="model:x", kind="prediction", trained_on=["P1"]))
    trace, _, reason, _ = build_prediction({"trace": "pred.csv"}, _inputs(tmp_path, "P1"), None)
    assert trace is None and "training data" in reason
    trace, _, reason, _ = build_prediction({"trace": "pred.csv"}, _inputs(tmp_path, "P2"), None)
    assert trace is not None and reason == ""
    trace, _, reason, _ = build_prediction({"trace": "other.csv"}, _inputs(tmp_path, "P2"), None)
    assert trace is None and reason == "no other.csv in this session"  # one session's gap never stops the run


def test_variant_names_keep_artifacts_ridges_and_paths_apart():
    names = [variant_name(s) for s in (
        {"model": "landmark_ridge"}, {"model": "landmark_ridge", "artifact": "runs/models/pop.json"},
        {"model": "landmark_ridge", "mode": "population", "ridge": 0.01},
        {"model": "landmark_ridge", "mode": "population", "ridge": 1000},
        {"trace": "a/pred.csv"}, {"trace": "b/pred.csv"})]
    assert len(set(names)) == len(names)
    assert names[1] == "landmark_ridge[artifact:pop]" and names[2] == "landmark_ridge[population, ridge=0.01]"
    with pytest.raises(ValueError, match="both named"):
        check_variant_names([{"model": "landmark_ridge"}, {"model": "landmark_ridge"}])


@MODELS.register("test_trace_model")
class _TraceModel:
    name, version = "test_trace_model", "1"

    def __init__(self, population=None, trained_on=None):
        self.trained_on = list(trained_on or [])

    def predict_session(self, inp):
        return Prediction(trace=_trace(), info=TraceInfo(source="model:t", kind="prediction", trained_on=self.trained_on))


def test_cache_never_reuses_a_prediction_from_a_different_training_set(tmp_path):
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    cache, spec, inp = tmp_path / "cache", {"model": "test_trace_model", "mode": "population"}, _inputs(tmp_path, "P1")

    def pop(w, people):
        return {"params": {"population": {"w": w}}, "trained_on": people}

    first = build_prediction(spec, inp, cache, pop(1, ["P2"]))
    again = build_prediction(spec, inp, cache, pop(1, ["P2"]))
    grown = build_prediction(spec, inp, cache, pop(2, ["P2", "P3"]))  # a participant was added
    assert first[3]["hit"] is False and again[3]["hit"] is True and grown[3]["hit"] is False
    assert grown[1].trained_on == ["P2", "P3"]
    leaky = build_prediction(spec, inp, cache, pop(3, ["P1", "P2"]))
    assert leaky[0] is None and "P1 was in this model's training data" in leaky[2]


def test_point_target_diagnostics_are_scored_for_direction_on_point_targets_only():
    """geometry_check only has samples at point targets. Frames that carry just an AOI label
    (displayed-target AOI trials, hand coding) must not count against it as "no prediction"."""
    from pogbench.evaluation.runner import direction_reference

    geo = TraceInfo(source="model:geometry_check", kind="prediction",
                    model={"name": "geometry_check", "point_targets_only": True})
    model = TraceInfo(source="model:m", kind="prediction", model={"name": "m"})
    ref = pd.DataFrame({"t_ms": [0.0, 33.3, 66.6], "x_px": [100.0, np.nan, np.nan], "y_px": [200.0, np.nan, np.nan],
                        "status": "ok", "label": ["", "ball", "ball"]})
    points, why = direction_reference(ref, geo)
    assert why == "" and list(points["t_ms"]) == [0.0]
    every, why = direction_reference(ref, model)
    assert why == "" and len(every) == 3  # a real model is scored on every reference frame
    _, why = direction_reference(ref[ref["label"] != ""], geo)  # hand coding: labels only
    assert why.startswith("not applicable")
