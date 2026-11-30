import numpy as np
import pandas as pd
import pytest

from pogbench.evaluation.analysis.agreement import (
    bland_altman,
    cohen_kappa,
    icc,
    lin_ccc,
    pearson,
    spearman,
)
from pogbench.evaluation.analysis.stats import bootstrap_ci

# Shrout & Fleiss (1979), Table 2: 6 targets rated by 4 judges.
SHROUT_FLEISS = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])


def test_icc_matches_shrout_fleiss():
    r = icc(SHROUT_FLEISS)
    assert r["icc1_1"] == pytest.approx(0.17, abs=0.005)
    assert r["icc2_1"] == pytest.approx(0.29, abs=0.005)
    assert r["icc3_1"] == pytest.approx(0.71, abs=0.005)


def test_ccc_and_bland_altman():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert lin_ccc(x, x) == pytest.approx(1.0)
    assert lin_ccc(x, x + 1) < 1.0 and pearson(x, x + 1) == pytest.approx(1.0)  # correlation hides the offset
    ba = bland_altman(x, x + np.array([1.0, 1.0, 1.0, 1.0]))
    assert ba["bias"] == 1.0 and ba["sd"] == 0.0 and ba["loa_low"] == ba["loa_high"] == 1.0


def test_spearman_with_ties():
    assert spearman([1, 2, 2, 3], [10, 20, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_cohen_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert cohen_kappa(list("TTDD"), list("TDDD")) == pytest.approx(0.5)


def test_bootstrap_is_deterministic():
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert bootstrap_ci(v, 500, seed=1) == bootstrap_ci(v, 500, seed=1)
    lo, hi = bootstrap_ci(v, 500, seed=1)
    assert lo < 3.0 < hi


def test_slices_count_each_person_once():
    from pogbench.evaluation.analysis.slices import slice_summary

    df = pd.DataFrame({"participant": ["P1", "P1", "P1", "P2"], "session": ["a", "b", "c", "d"],
                       "lighting": "dim", "error": [1.0, 1.0, 1.0, 3.0]})
    (row,) = slice_summary(df, "lighting", "error", min_participants=1).to_dict("records")
    assert row["mean"] == 2.0 and row["participants"] == 2 and row["sessions"] == 4
