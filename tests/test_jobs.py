"""The viewer's Annotate button: POST /api/process/<id> runs annotate (+ BlazeGaze) in the
background and GET /api/process reports live progress (collect/jobs.py)."""

import shutil
import threading
import time

import pytest
from fastapi.testclient import TestClient

from eyegaze.collect import jobs
from eyegaze.collect.assets import asset_file, face_model_path
from eyegaze.collect.server import create_app
from eyegaze.collect.simulate import simulate_session
from eyegaze.config import get_paths

MODEL = face_model_path(get_paths().cache, download=False)


def _wait(client, until, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        job = client.get("/api/process").json()
        if until(job):
            return job
        time.sleep(0.01)
    raise AssertionError(f"timed out; last state {job}")


def test_job_reports_progress_runs_one_at_a_time_and_skips_blazegaze_without_torch(paths, monkeypatch):
    root = simulate_session(paths.raw, "quick_check", seed=3, participant_id="J01")
    release = threading.Event()

    def fake_annotate(self, session_root, progress):
        assert session_root == root
        for i in range(1, 11):
            progress(i, 10)
        release.wait(5)
        return "done", "face found in 10 of 10 frames"

    monkeypatch.setattr(jobs.JobRunner, "_annotate", fake_annotate)
    monkeypatch.setattr(jobs, "torch_available", lambda: False)
    client = TestClient(create_app(paths))
    assert client.get("/api/process").json() == {"state": "idle"}

    started = client.post(f"/api/process/{root.name}", json={"steps": ["blazegaze", "annotate"]})
    assert started.status_code == 200
    assert [s["name"] for s in started.json()["steps"]] == ["annotate", "blazegaze"]  # always annotate first
    mid = _wait(client, lambda j: j["steps"][0]["done"] == 10)
    assert mid["state"] == "running" and mid["steps"][0] == {**mid["steps"][0], "status": "running", "total": 10}
    assert mid["steps"][1]["status"] == "pending" and mid["session_id"] == root.name
    busy = client.post(f"/api/process/{root.name}", json={"steps": ["annotate"]})
    assert busy.status_code == 409 and "already processing" in busy.json()["detail"]

    release.set()
    job = _wait(client, lambda j: j["state"] != "running")
    assert job["state"] == "done" and job["error"] == "" and job["elapsed_s"] >= 0
    assert job["steps"][0]["status"] == "done" and job["steps"][0]["note"].startswith("face found")
    assert job["steps"][1]["status"] == "skipped" and "uv sync --extra train" in job["steps"][1]["note"]


def test_a_failed_step_is_reported_and_the_rest_not_run(paths, monkeypatch):
    root = simulate_session(paths.raw, "quick_check", seed=3, participant_id="J02")

    def broken(self, session_root, progress):
        raise RuntimeError("boom")

    monkeypatch.setattr(jobs.JobRunner, "_annotate", broken)
    client = TestClient(create_app(paths))
    client.post(f"/api/process/{root.name}", json={"steps": ["annotate", "blazegaze"]})
    job = _wait(client, lambda j: j["state"] != "running")
    assert job["state"] == "error" and job["error"] == "RuntimeError: boom"
    assert [s["status"] for s in job["steps"]] == ["error", "not run"]


def test_refused_during_a_recording_and_for_unknown_sessions_or_steps(paths):
    from test_server import _body  # the recorder test's session body

    root = simulate_session(paths.raw, "quick_check", seed=3, participant_id="J03")
    client = TestClient(create_app(paths))
    assert client.post("/api/process/NOPE_1", json={"steps": ["annotate"]}).status_code == 404
    assert client.post(f"/api/process/{root.name}", json={"steps": ["train"]}).status_code == 422
    assert client.post(f"/api/process/{root.name}", json={"steps": []}).status_code == 422
    assert client.post("/api/sessions", json=_body()).status_code == 200  # a recording is now open
    refused = client.post(f"/api/process/{root.name}", json={"steps": ["annotate"]})
    assert refused.status_code == 409 and "recording is in progress" in refused.json()["detail"]
    assert client.get("/api/process").json() == {"state": "idle"}


@pytest.mark.needs_model
@pytest.mark.skipif(not MODEL.is_file(), reason="run `eyegaze fetch-assets`")
def test_annotate_button_really_annotates(paths):
    """The real step: same outputs as `eyegaze annotate`, and the viewer sees the session as annotated."""
    dst = asset_file(paths.cache, "models/face_landmarker.task")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MODEL, dst)
    root = simulate_session(paths.raw, "quick_check", seed=3, participant_id="J04")
    client = TestClient(create_app(paths))
    assert not client.get(f"/api/view/sessions/{root.name}/timeline").json()["annotated"]
    client.post(f"/api/process/{root.name}", json={"steps": ["annotate"]})
    job = _wait(client, lambda j: j["state"] != "running", timeout=180)
    assert job["state"] == "done", job
    step = job["steps"][0]
    assert step["status"] == "done" and step["done"] == step["total"] > 0
    assert (paths.derived / root.name / "annotate.json").is_file()
    assert client.get(f"/api/view/sessions/{root.name}/timeline").json()["annotated"]
