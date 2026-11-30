"""End to end: the worked example, a simulated recording, and (when present) the real data."""

import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml

from pogbench.config import Paths, find_repo_root
from pogbench.evaluation.runner import Experiment, load_experiment, run_experiment
from pogbench.evaluation.worked_example import build_example, check_run

REPO = find_repo_root(Path(__file__).resolve().parent)
EXAMPLE = REPO / "examples" / "metrics_example"


def _paths(tmp_path) -> Paths:
    return Paths(repo=REPO, data=tmp_path / "data").ensure()


def _example_experiment(tmp_path) -> Experiment:
    root = build_example(tmp_path / "ex")
    exp = load_experiment(EXAMPLE / "experiment.yaml", REPO)
    exp.sessions = [root]
    return exp


def test_worked_example_matches_hand_calculation(tmp_path):
    run = run_experiment(_example_experiment(tmp_path), _paths(tmp_path), tmp_path / "run", use_cache=False)
    assert check_run(run, EXAMPLE / "expected.json") == []
    report = (run / "report.md").read_text(encoding="utf-8")
    for needle in ("Demonstration choices", "uncertain: a qualifying look from 800 ms", "coverage 0.35 < 0.5",
                   "uncertainty and agreement statistics need at least 5"):
        assert needle in report


def test_worked_example_is_reproducible(tmp_path):
    exp, paths = _example_experiment(tmp_path), _paths(tmp_path)
    a = run_experiment(exp, paths, tmp_path / "a", use_cache=False)
    b = run_experiment(exp, paths, tmp_path / "b", use_cache=False)
    for name in ("measurements.csv", "comparisons.csv", "summary.json", "report.md", "plots/SYN01_example_behaviour.svg"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    ma, mb = (json.loads((r / "manifest.json").read_text()) for r in (a, b))
    ma.pop("created_at"), mb.pop("created_at")
    assert ma == mb and ma["platform"]["packages"] and ma["code"]["package_sha256"]
    # repo-relative POSIX paths, so manifests from different machines compare
    assert ma["experiment"]["file"] == "examples/metrics_example/experiment.yaml"
    assert ma["settings"]["file"] == "examples/metrics_example/settings.yaml"


def _text(path: Path) -> bytes:
    """File bytes with CRLF folded to LF: git may check text files out either way."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def test_committed_example_matches_its_generator(tmp_path):
    fresh = build_example(tmp_path)
    for f in sorted(p.name for p in fresh.iterdir()):
        assert _text(fresh / f) == _text(EXAMPLE / fresh.name / f), f


def test_simulated_recording_runs_and_explains_what_is_missing(sim_root, tmp_path):
    exp = Experiment(name="sim", sessions=[sim_root], settings=REPO / "configs" / "metrics" / "demonstration.yaml",
                     predictions=[{"model": "landmark_ridge"}, {"model": "geometry_check"}])
    run = run_experiment(exp, _paths(tmp_path), tmp_path / "run", use_cache=False)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["sessions"][0]["status"] == "accepted"
    notes = " ".join(summary["notes"][summary["sessions"][0]["session"]])
    # quick_check has no picture (AOI) task, and without annotation there is no reference either
    assert "not annotated" in notes and "reference unavailable" in notes and "no AOI trials" in notes
    assert all(not p["available"] and "annotate" in p["reason"] for p in summary["predictions"])


def test_broken_session_is_rejected_not_scored(sim_copy, tmp_path):
    (sim_copy / "frames.csv").write_text("frame_idx,t_ms\n", encoding="utf-8")
    run = run_experiment(Experiment(name="bad", sessions=[sim_copy]), _paths(tmp_path), tmp_path / "run", use_cache=False)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["sessions"][0]["status"] == "rejected" and summary["sessions"][0]["errors"]


@pytest.mark.skipif(not any((REPO / "data" / "derived").glob("*/labels.parquet")),
                    reason="needs annotated recordings in data/derived")
def test_recorded_sessions_end_to_end(tmp_path):
    cfg = yaml.safe_load((REPO / "configs" / "experiments" / "recorded_sessions.yaml").read_text())
    cfg["predictions"] = [{"model": "landmark_ridge"}, {"model": "geometry_check"}, {"model": "noisy_oracle", "params": {"delay_ms": 100}}]
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg))
    exp = load_experiment(path, REPO)
    run = run_experiment(exp, Paths(repo=REPO, data=REPO / "data"), tmp_path / "run", use_cache=False)
    summary = json.loads((run / "summary.json").read_text())
    geo = summary["spatial"]["geometry_check"]
    assert geo["error_px_median_median_over_sessions"] < 0.5  # the dataset's geometry round-trips
    direction = summary["direction"]["geometry_check"]
    assert direction["accuracy"] == 1.0 and direction["frames"] > 0  # and lands in the right third every frame
    assert set(direction["matrix"]) == {"left", "centre", "right", "off-screen"}
    # the injected 100 ms delay comes back: as pursuit lag in contract-1.0 sessions, as the
    # dot-onset lag in 1.1 sessions (static dots only)
    with open(run / "measurements.csv", encoding="utf-8") as fh:
        lags = [r for r in csv.DictReader(fh) if r["metric"] in ("lag_ms", "onset_lag_ms")
                and r["side"].startswith("noisy_oracle") and r["outcome"] == "ok"]
    assert lags and all(abs(float(r["value"]) - 100) <= 10 for r in lags)
    shutil.rmtree(run)
