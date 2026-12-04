"""Process one recording from the app, with live progress: the viewer's "Annotate" button.

``POST /api/process/<session_id>`` starts a job and ``GET /api/process`` reports it; the viewer
polls that while it runs. The steps are the same functions, with the same outputs, as
``eyegaze annotate`` and ``eyegaze blazegaze``. One job at a time, in a background thread of
the app's server; the server refuses to start one while a recording is open.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eyegaze.config import Paths

log = logging.getLogger(__name__)

STEPS = {  # name → what the viewer shows; always run in this order
    "annotate": "Find the face and eyes in every frame",
    "blazegaze": "Estimate where the person looked (BlazeGaze)",
}
PROGRESS_EVERY = 5  # frames between progress updates


class JobBusy(RuntimeError):
    """Another recording is being processed."""


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class JobRunner:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self._lock = threading.Lock()
        self._job: dict[str, Any] | None = None
        self._t0 = self._t1 = 0.0

    def state(self) -> dict[str, Any]:
        """The current or last job: ``state`` is idle, running, done or error."""
        with self._lock:
            if self._job is None:
                return {"state": "idle"}
            job = copy.deepcopy(self._job)
            end = self._t1 if job["state"] != "running" else time.monotonic()
            job["elapsed_s"] = round(end - self._t0, 1)
        return job

    def busy(self) -> bool:
        with self._lock:
            return self._job is not None and self._job["state"] == "running"

    def start(self, session_dir: Path, session_id: str, steps: Sequence[str]) -> dict[str, Any]:
        unknown = sorted(set(steps) - set(STEPS))
        if unknown or not steps:
            raise ValueError(f"steps must be some of {list(STEPS)}, got {list(steps)}")
        with self._lock:
            if self._job is not None and self._job["state"] == "running":
                raise JobBusy(f"already processing {self._job['session_id']}: wait for it to finish")
            job = {"state": "running", "session_id": session_id, "error": "",
                   "steps": [{"name": s, "label": STEPS[s], "status": "pending", "done": 0, "total": 0, "note": ""}
                             for s in STEPS if s in steps]}
            self._job, self._t0, self._t1 = job, time.monotonic(), 0.0
        threading.Thread(target=self._run, args=(job, Path(session_dir)), name=f"process-{session_id}", daemon=True).start()
        return self.state()

    # -- the worker thread -------------------------------------------------------------------

    def _update(self, job: dict[str, Any], k: int, **fields: Any) -> None:
        with self._lock:
            job["steps"][k].update(fields)

    def _run(self, job: dict[str, Any], root: Path) -> None:
        names = [s["name"] for s in job["steps"]]
        state, error = "done", ""
        for k, name in enumerate(names):
            self._update(job, k, status="running")
            try:
                status, note = getattr(self, f"_{name}")(root, lambda i, n, k=k: self._update(job, k, done=i, total=n))
                self._update(job, k, status=status, note=note)
            except Exception as exc:  # report it in the viewer; the server keeps running
                log.exception("processing %s: %s failed", root.name, name)
                state, error = "error", f"{type(exc).__name__}: {exc}"
                self._update(job, k, status="error", note=error)
                for j in range(k + 1, len(names)):
                    self._update(job, j, status="not run", note=f"not run: {name} failed")
                break
        with self._lock:
            job["state"], job["error"] = state, error
            self._t1 = time.monotonic()

    def _annotate(self, root: Path, progress: Callable[[int, int], None]) -> tuple[str, str]:
        from eyegaze.collect.assets import face_model_path
        from eyegaze.preprocess.annotate import annotate_session, annotation_summary

        out = annotate_session(root, self.paths.derived, face_model_path(self.paths.cache),
                               progress=progress, progress_every=PROGRESS_EVERY)
        s = annotation_summary(out)
        return "done", (f"face found in {s['faces_found']} of {s['frames']} frames, "
                        f"{s['valid_labels_with_face']} usable for scoring")

    def _blazegaze(self, root: Path, progress: Callable[[int, int], None]) -> tuple[str, str]:
        if not torch_available():
            return "skipped", "needs PyTorch: run `uv sync --extra train` once, then press the button again"
        from eyegaze.collect.assets import blazegaze_model_path, face_model_path
        from eyegaze.models.blazegaze.features import extract_session, load_features

        try:
            out = extract_session(root, self.paths.derived, blazegaze_model_path(self.paths.cache),
                                  face_model_path(self.paths.cache), progress=progress, progress_every=PROGRESS_EVERY)
        except ValueError as exc:  # no face in any frame
            return "skipped", str(exc).split(": ", 1)[-1]  # the message starts with the session id
        m = load_features(out.parent)["manifest"]
        return "done", f"estimate for {m['frames_ok']} of {m['frames']} frames"
