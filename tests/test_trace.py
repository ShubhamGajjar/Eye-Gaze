import numpy as np
import pandas as pd
import pytest

from pogbench.contracts.trace import (
    TraceInfo,
    read_trace,
    reference_type_of,
    target_trace,
    usable_label_mask,
    validate_trace,
    write_trace,
)


def _labels(**cols):
    n = len(next(iter(cols.values())))
    base = {"t_ms": np.arange(n) * 33.0, "target_x_px": np.full(n, 100.0), "target_y_px": np.full(n, 50.0),
            "label_valid": np.ones(n, bool), "face_found": np.ones(n, bool), "blink": np.zeros(n, bool)}
    base.update(cols)
    df = pd.DataFrame(base)
    df["label_valid_face"] = df["label_valid"] & df["face_found"] & ~df["blink"]
    return df


def test_usable_labels_drop_failed_probes_blinks_and_lost_faces():
    lab = _labels(face_found=np.array([1, 1, 0, 1, 1], bool), blink=np.array([0, 1, 0, 0, 0], bool))
    lab["attention_ok"] = pd.array([True, True, True, False, None], dtype="boolean")
    assert usable_label_mask(lab).tolist() == [True, False, False, False, True]
    tr = target_trace(lab)
    assert tr["status"].tolist() == ["ok", "blink", "no_face", "no_data", "ok"]
    assert tr.loc[~tr.valid, ["x_px", "y_px"]].isna().all().all()


def test_target_trace_carries_instructed_aoi_labels():
    lab = _labels(label_valid=np.zeros(3, bool), target_x_px=np.full(3, np.nan), target_y_px=np.full(3, np.nan))
    lab["aoi_instructed"] = ["", "star", "star"]
    tr = target_trace(lab)
    assert tr["status"].tolist() == ["no_data", "ok", "ok"] and tr["label"].tolist() == ["", "star", "star"]


@pytest.mark.parametrize("change, message", [
    ({"status": ["ok", "sleepy"]}, "unknown status"),
    ({"t_ms": [10.0, 5.0]}, "strictly increasing"),
    ({"source": ["model:a", "model:b"]}, "exactly one source"),
    ({"x_px": [np.nan, 1.0]}, "neither coordinates nor a label"),
])
def test_validate_trace_rejects_malformed(change, message):
    df = pd.DataFrame({"t_ms": [0.0, 10.0], "x_px": [1.0, 1.0], "y_px": [1.0, 1.0], "status": ["ok", "ok"],
                       "label": ["", ""], "source": ["model:a", "model:a"]})
    for k, v in change.items():
        df[k] = v
    with pytest.raises(ValueError, match=message):
        validate_trace(df)


def test_write_read_round_trip_and_sidecar_required(tmp_path):
    df = pd.DataFrame({"t_ms": [0.0, 33.0], "x_px": [1.0, np.nan], "y_px": [2.0, np.nan],
                       "status": ["ok", "no_face"], "source": "model:x"})
    info = TraceInfo(source="model:x", kind="prediction", trained_on=["P1"])
    path = write_trace(tmp_path / "t.csv", df, info)
    back, info2 = read_trace(path)
    assert back["valid"].tolist() == [True, False] and np.isnan(back["confidence"]).all()
    assert info2.trained_on == ["P1"]
    path.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="sidecar"):
        read_trace(path)


def test_reference_types():
    assert reference_type_of("target") == "displayed_target"
    assert reference_type_of("hand_coded") == "human_coding"
    assert reference_type_of("tracker:tobii") == "reference_tracker"
    assert reference_type_of("synthetic") == "synthetic"
    assert reference_type_of("model:landmark_ridge") is None
