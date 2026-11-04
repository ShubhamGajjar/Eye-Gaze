import pytest

from pogbench.hardware import platform_info, select_device


def test_select_device_auto_returns_known_device():
    assert select_device("auto").split(":")[0] in ("cuda", "mps", "cpu")


def test_select_device_env_override(monkeypatch):
    monkeypatch.setenv("POGBENCH_DEVICE", "cpu")
    assert select_device() == "cpu"


def test_unknown_device_rejected():
    with pytest.raises((ValueError, RuntimeError)):
        select_device("tpu")


def test_platform_info_runs():
    info = platform_info().to_dict()
    assert info["os"] and info["python"]
