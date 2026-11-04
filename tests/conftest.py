from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pogbench.collect.simulate import simulate_session
from pogbench.config import Paths


@pytest.fixture(scope="session")
def sim_root(tmp_path_factory) -> Path:
    """One simulated quick_check session, shared read-only across tests."""
    return simulate_session(tmp_path_factory.mktemp("sim"), "quick_check", seed=1)


@pytest.fixture
def sim_copy(sim_root, tmp_path) -> Path:
    """A private copy that a test may break."""
    dst = tmp_path / sim_root.name
    shutil.copytree(sim_root, dst)
    return dst


@pytest.fixture
def paths(tmp_path) -> Paths:
    return Paths(repo=Path(__file__).resolve().parents[1], data=tmp_path / "data").ensure()
