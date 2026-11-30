import json

import pandas as pd

from pogbench.checks.validate import find_sessions, validate_session


def test_simulated_session_passes(sim_root):
    r = validate_session(sim_root)
    assert r.ok, r.format()
    assert r.stats["effective_fps"] > 25


def test_example_session_in_repo_passes():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "session_example"
    r = validate_session(example)
    assert r.ok, r.format()


def test_missing_timestamps_fail(sim_copy):
    f = pd.read_csv(sim_copy / "frames.csv")
    f.loc[5, "t_ms"] = None
    f.to_csv(sim_copy / "frames.csv", index=False)
    r = validate_session(sim_copy)
    assert not r.ok and any("no timestamp" in e for e in r.errors)


def test_non_monotonic_timestamps_fail(sim_copy):
    f = pd.read_csv(sim_copy / "frames.csv")
    f.loc[10, "t_ms"] = f.loc[9, "t_ms"] - 5
    f.to_csv(sim_copy / "frames.csv", index=False)
    r = validate_session(sim_copy)
    assert any("strictly increasing" in e for e in r.errors)


def test_target_off_screen_fails(sim_copy):
    s = pd.read_csv(sim_copy / "stimulus.csv")
    i = s.index[s.visible == 1][0]
    s.loc[i, "x_px"] = 99999
    s.to_csv(sim_copy / "stimulus.csv", index=False)
    r = validate_session(sim_copy)
    assert any("off the" in e for e in r.errors)


def test_event_after_video_ends_fails(sim_copy):
    e = pd.read_csv(sim_copy / "events.csv")
    e.loc[len(e)] = {"t_ms": e.t_ms.max() + 60_000, "event": "session_end", "data": "{}"}
    e.to_csv(sim_copy / "events.csv", index=False)
    r = validate_session(sim_copy)
    assert any("outside the recorded frames" in x for x in r.errors)


def test_missing_frame_images_fail(sim_copy):
    next((sim_copy / "frames").glob("*.jpg")).unlink()
    r = validate_session(sim_copy)
    assert any("missing" in e for e in r.errors)


def test_broken_meta_fails_readably(sim_copy):
    meta = json.loads((sim_copy / "meta.json").read_text())
    meta["consent"]["recording"] = False
    (sim_copy / "meta.json").write_text(json.dumps(meta))
    r = validate_session(sim_copy)
    assert not r.ok and "consent" in r.errors[0].lower()


def test_find_sessions_expands_folders(sim_root):
    assert find_sessions([sim_root.parent]) == [sim_root]
