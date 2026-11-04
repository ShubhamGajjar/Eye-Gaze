import json

import pandas as pd
import pytest

from pogbench.collect.simulate import simulate_session
from pogbench.export.kaggle import export_kaggle


@pytest.fixture(scope="module")
def mixed_sessions(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    return {
        "public_adult": simulate_session(raw, seed=1, participant_id="A01", share="public"),
        "private_adult": simulate_session(raw, seed=2, participant_id="A02", share="private_kaggle"),
        "team_only": simulate_session(raw, seed=3, participant_id="A03", share="team_only"),
        "private_child": simulate_session(raw, seed=4, participant_id="C01", age_group="child", share="private_kaggle"),
    }


def test_private_export_respects_consent(mixed_sessions, tmp_path):
    out = tmp_path / "kaggle"
    r = export_kaggle(list(mixed_sessions.values()), tmp_path / "derived", out, owner="me", slug="gaze-test",
                      include_frames=True)
    included = {s.split("_")[0] for s in r.included}
    assert included == {"A01", "A02", "C01"}
    assert "team_only" in r.skipped["A03_sim3"]
    labels = pd.read_csv(out / "labels.csv")
    assert set(labels.participant_id) == included
    assert labels["frame_path"].str.startswith("images/").all()
    assert (out / labels["frame_path"].iloc[0]).is_file()
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "me/gaze-test" and meta["licenses"]
    sess_meta = json.loads(next((out / "sessions").glob("*/meta.json")).read_text())
    assert "notes" not in sess_meta["participant"] and "obtained_by" not in sess_meta["consent"]
    split = json.loads((out / "splits" / "participants.json").read_text())
    assert not set(split["split"]["train"]) & set(split["split"]["test"])


def test_public_export_needs_confirmation_and_excludes_minors(mixed_sessions, tmp_path):
    with pytest.raises(ValueError, match="confirm_public"):
        export_kaggle(list(mixed_sessions.values()), tmp_path / "d", tmp_path / "o1", owner="me", slug="x-public",
                      visibility="public")
    r = export_kaggle(list(mixed_sessions.values()), tmp_path / "d", tmp_path / "o2", owner="me", slug="x-public",
                      visibility="public", confirm_public=True)
    assert [s.split("_")[0] for s in r.included] == ["A01"]
    assert "minor" in r.skipped["C01_sim4"]


def test_export_refuses_non_empty_folder(mixed_sessions, tmp_path):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "x").write_text("x")
    with pytest.raises(FileExistsError):
        export_kaggle(list(mixed_sessions.values()), tmp_path / "d", tmp_path / "o", owner="me", slug="s-x")
