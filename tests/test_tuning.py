"""Stage 5 tuning: candidates from a grid, chosen on dev participants only, never on the locked test."""

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from pogbench.cli import app
from pogbench.collect.simulate import simulate_session
from pogbench.config import Paths
from pogbench.evaluation.runner import Experiment, variant_name
from pogbench.tuning import tune as tuning
from pogbench.tuning.tune import candidates, read_tune_block, run_tuning
from test_viewer import _annotate_synthetic

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    """Two simulated, annotated participants: DEV01 to choose on, TEST01 as the locked test."""
    root = tmp_path_factory.mktemp("tune_data")
    for i, pid in enumerate(("DEV01", "TEST01")):
        s = simulate_session(root / "raw", "quick_check", seed=20 + i, participant_id=pid,
                             camera_size=(64, 48), fps=10.0)
        _annotate_synthetic(s, root / "derived")
    return root


def _exp(data: Path, **block) -> Experiment:
    tune = {"dev_participants": ["DEV01"], "objective": "error_deg_median",
            "base": {"model": "noisy_oracle", "params": {"jitter_px": 60}},
            "grid": {"filter": [None, {"name": "median", "window_ms": 300}]}, **block}
    return Experiment(name="t", sessions=[data / "raw"], settings=REPO / "configs" / "metrics" / "demonstration.yaml",
                      tune=tune)


def test_tuning_chooses_on_dev_only_and_writes_a_test_only_final_experiment(data, tmp_path):
    res = run_tuning(_exp(data), Paths(repo=REPO, data=data), tmp_path / "tune", use_cache=False)
    assert res["dev_participants"] == ["DEV01"] and res["test_participants"] == ["TEST01"]
    first, second = res["ranking"]
    assert first["rank"] == 1 and second["rank"] == 2 and first["value"] < second["value"]
    assert res["best"].endswith("+median300")  # smoothing the jitter lowers the error
    summary = json.loads((res["run"] / "summary.json").read_text(encoding="utf-8"))
    assert {s["participant"] for s in summary["sessions"]} == {"DEV01"}  # the test person is never evaluated
    final = yaml.safe_load(res["best_yaml"].read_text(encoding="utf-8"))
    assert len(final["sessions"]) == 1 and "TEST01" in final["sessions"][0]
    assert final["predictions"][0]["filter"] == {"name": "median", "window_ms": 300}
    assert final["predictions"][1] == {"model": "noisy_oracle", "params": {"jitter_px": 60}}  # untuned base
    assert (res["run"] / "tuning.csv").is_file() and (res["run"] / "report.md").is_file()
    assert json.loads((res["run"] / "tuning.json").read_text(encoding="utf-8"))["best"] == res["best"]


def test_split_refuses_no_test_people_unknown_ids_and_one_person_on_both_sides(data, tmp_path, monkeypatch):
    paths = Paths(repo=REPO, data=data)
    with pytest.raises(ValueError, match="locked test"):
        run_tuning(_exp(data, dev_participants=["DEV01", "TEST01"]), paths, tmp_path / "a", use_cache=False)
    with pytest.raises(ValueError, match="not found"):
        run_tuning(_exp(data, dev_participants=["NOBODY"]), paths, tmp_path / "b", use_cache=False)
    monkeypatch.setattr(tuning, "possible_duplicates",
                        lambda inputs: [("DEV01", "TEST01", "DEV01 and TEST01 may be the same person")])
    with pytest.raises(ValueError, match="may share a person"):
        run_tuning(_exp(data), paths, tmp_path / "c", use_cache=False)
    assert not (tmp_path / "c").exists()  # refused before anything was evaluated


@pytest.mark.parametrize(("block", "message"), [
    ({"grid": {"min_coverage": [0.5, 0.8]}}, "cannot be tuned"),  # a metric definition
    ({"grid": {"filter": []}}, "non-empty list"),
    ({"objective": "nicest"}, "not one of"),
    ({"dev_participants": []}, "dev_participants"),
    ({"base": {"params": {}}}, "tune.base"),
    ({"seed": 1}, "unknown keys"),
])
def test_bad_tune_blocks_are_refused(block, message):
    good = {"dev_participants": ["A"], "base": {"model": "noisy_oracle"}, "grid": {"filter": [None]}}
    with pytest.raises(ValueError, match=message):
        read_tune_block({**good, **block})


def test_grid_gives_every_combination_once_and_null_removes_a_setting():
    specs = candidates({"model": "m", "params": {"a": 1}, "name": "x"},
                       {"calibration": [None, "offset"], "params.a": [None, 1, 2]})
    assert len(specs) == 6 and len({variant_name(s) for s in specs}) == 6
    assert {"model": "m"} in specs and {"model": "m", "params": {"a": 2}, "calibration": "offset"} in specs
    assert all("name" not in s for s in specs)


def test_evaluate_refuses_a_tuning_experiment(tmp_path):
    exp = tmp_path / "t.yaml"
    exp.write_text("name: t\nsessions: [data/raw]\n"
                   "tune: {dev_participants: [A], base: {model: noisy_oracle}, grid: {filter: [null]}}\n",
                   encoding="utf-8")
    result = CliRunner().invoke(app, ["evaluate", str(exp)])
    assert result.exit_code == 2 and "pogbench tune" in result.output
