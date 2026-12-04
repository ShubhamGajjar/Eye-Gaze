"""Read-only API behind the session viewer (``eyegaze view``, also at ``/viewer`` in the
recorder). Sessions are looked up by id in a scanned index — never by a path from the URL.
"""

from __future__ import annotations

import gzip
import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from eyegaze.checks.validate import find_sessions
from eyegaze.config import Paths
from eyegaze.data.derived import load_derived
from eyegaze.data.sessions import load_session
from eyegaze.evaluation.metrics.settings import MeasureSettings, load_settings
from eyegaze.preprocess.labels import frame_labels
from eyegaze.viewer.metrics import (
    COMPARE_METRICS,
    ESTIMATORS,
    SHORT_LABELS,
    available_estimators,
    compare_session,
    session_metrics,
)
from eyegaze.viewer.quickgaze import fit_quick_gaze, iris_offsets

STATIC_DIR = Path(__file__).resolve().parent / "static"
CROP_KINDS = {"face", "eye_r", "eye_l"}
# Eye landmarks drawn on the frame: corners, lid midpoints, iris centre + ring, per eye.
EYE_POINTS = [33, 133, 159, 145, 468, 469, 470, 471, 472, 263, 362, 386, 374, 473, 474, 475, 476, 477]


def _json_value(v: Any) -> Any:
    if v is None or v is pd.NA:
        return None
    if isinstance(v, float | np.floating):
        return None if not math.isfinite(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def to_columns(df: pd.DataFrame) -> dict[str, list]:
    out: dict[str, list] = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s.dtype) or s.dtype == object or pd.api.types.is_string_dtype(s.dtype):
            out[col] = [_json_value(v) for v in s.astype(object).where(s.notna(), None).tolist()]
        elif pd.api.types.is_integer_dtype(s.dtype):
            out[col] = [None if v is pd.NA else int(v) for v in s.astype("Int64").tolist()]
        elif pd.api.types.is_numeric_dtype(s.dtype):
            a = np.round(s.to_numpy(np.float64, na_value=np.nan), 4)
            out[col] = [None if not math.isfinite(x) else x for x in a.tolist()]
        else:
            out[col] = [_json_value(v) for v in s.astype(object).tolist()]
    return out


class SessionIndex:
    """session_id → folder, rescanned on every listing."""

    def __init__(self, roots: list[Path]) -> None:
        self.roots = roots
        self._map: dict[str, Path] = {}
        self._lock = threading.Lock()

    def scan(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for folder in find_sessions([r for r in self.roots if r.exists()]):
            try:
                sid = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["session_id"]
            except (OSError, ValueError, KeyError):
                continue
            found.setdefault(sid, folder)
        with self._lock:
            self._map = found
        return found

    def get(self, sid: str) -> Path:
        if sid not in self._map:
            self.scan()
        if sid not in self._map:
            raise HTTPException(404, f"unknown session {sid!r}")
        return self._map[sid]


def _derived(paths: Paths, root: Path, sid: str) -> Path:
    return paths.derived / sid


def settings_path(paths: Paths) -> Path:
    """The pipeline's demonstration settings, so the viewer's metrics match ``eyegaze evaluate``."""
    return paths.repo / "configs" / "metrics" / "demonstration.yaml"


def read_settings(path: Path | None) -> MeasureSettings:
    return load_settings(path) if path is not None and path.is_file() else MeasureSettings()


def build_timeline(root: Path, derived: Path, settings: MeasureSettings | None = None,
                   estimator: str | None = None) -> dict[str, Any]:
    """Everything known about each frame, as columns, plus the estimated gaze and its metrics.

    The estimate is one of the pipeline's prediction variants (``viewer/metrics.ESTIMATORS``;
    default: the first available, BlazeGaze + offset when the session has BlazeGaze features),
    scored by the pipeline's own metric code. The per-session quick check (``quickgaze.py``) is
    only the fallback when that estimator cannot run.
    """
    session = load_session(root)
    annotated = (derived / "annotate.json").is_file() and (derived / "labels.parquet").is_file()
    df = pd.read_parquet(derived / "labels.parquet") if annotated else frame_labels(session)
    df = df.drop(columns=[c for c in ("session_id", "participant_id", "label_source") if c in df])

    qc = session.live_qc
    if len(qc) and "frame_idx" in qc:
        qc = qc.drop(columns=["t_ms"]).sort_values("frame_idx").add_prefix("qc_")
        qc = qc.rename(columns={"qc_frame_idx": "frame_idx"})
        order = df["frame_idx"].to_numpy()
        df = pd.merge_asof(df.sort_values("frame_idx"), qc, on="frame_idx", direction="nearest", tolerance=3)
        df = df.set_index("frame_idx").loc[order].reset_index()

    quick = None
    lm_path = derived / "landmarks.npy"
    if annotated and lm_path.is_file():
        lm = np.load(lm_path, mmap_mode="r")
        if len(lm) == len(df):
            meta = session.meta
            w, h = meta.camera.width, meta.camera.height
            off = iris_offsets(np.asarray(lm), w, h)
            for k, name in enumerate(("iris_u_r", "iris_v_r", "iris_u_l", "iris_v_l")):
                df[name] = off[:, k]
            res = fit_quick_gaze(df, np.asarray(lm), w, h, (meta.screen.width_mm, meta.screen.height_mm))
            if res:
                df["est_x_norm"], df["est_y_norm"] = res["est_x_norm"], res["est_y_norm"]
                quick = res["fit"]

    metrics: dict[str, Any] = {"available": False, "reason": "not annotated yet: run `uv run eyegaze annotate` first"}
    choices = available_estimators(derived) if annotated else []
    if estimator not in choices:
        estimator = choices[0] if choices else None
    if annotated and estimator:
        frames, metrics = session_metrics(session, load_derived(derived.parent, session.session_id),
                                          settings or MeasureSettings(), estimator)
        if frames is not None:
            df = df.drop(columns=[c for c in frames.columns if c != "frame_idx" and c in df])
            df = df.merge(frames, on="frame_idx", how="left")  # a left merge keeps the frame order
    return {"n": len(df), "annotated": annotated, "quick_gaze": quick, "metrics": metrics,
            "estimator": estimator, "estimators": [{"id": k, "label": ESTIMATORS[k][0]} for k in choices],
            "columns": list(df.columns), "data": to_columns(df)}


def make_router(paths: Paths, roots: list[Path]) -> tuple[APIRouter, Callable[[], dict[str, Any]]]:
    index = SessionIndex(roots)
    cache: dict[str, tuple[tuple, bytes]] = {}
    compare_cache: dict[str, tuple[tuple, dict[str, Any]]] = {}
    router = APIRouter(prefix="/api/view")

    settings_file = settings_path(paths)

    def stamp(root: Path, derived: Path) -> tuple:
        files = [root / "frames.csv", root / "meta.json", derived / "labels.parquet", derived / "annotate.json",
                 derived / "blazegaze.npz", settings_file]
        return tuple(f.stat().st_mtime if f.exists() else 0 for f in files)

    @router.get("/sessions")
    def sessions() -> list[dict[str, Any]]:
        rows = []
        for sid, folder in sorted(index.scan().items(), key=lambda kv: kv[1].stat().st_mtime, reverse=True):
            try:
                meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            vpath = folder / "validation.json"
            report = json.loads(vpath.read_text()) if vpath.is_file() else None
            rows.append({
                "session_id": sid, "participant": meta["participant"]["participant_id"],
                "protocol": meta["protocol"]["name"], "status": meta["status"],
                "frames": meta["stats"]["n_frames"], "duration_s": round(meta["stats"]["duration_ms"] / 1000, 1),
                "created_at": meta["created_at"],
                "valid": report["ok"] if report else None,
                "warnings": len(report.get("warnings", [])) if report else None,
                "annotated": (_derived(paths, folder, sid) / "annotate.json").is_file(),
                "folder": str(folder),
            })
        return rows

    compare_lock = threading.Lock()

    @router.get("/compare")
    def compare() -> dict[str, Any]:
        """Every annotated session scored with every estimator (the Results page)."""
        with compare_lock:  # one pass at a time: a visit during the start-up warm-up waits for it
            return _compare()

    def _compare() -> dict[str, Any]:
        settings = read_settings(settings_file)
        rows = []
        for sid, root in sorted(index.scan().items(), key=lambda kv: kv[1].stat().st_mtime, reverse=True):
            try:
                meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            derived = _derived(paths, root, sid)
            row: dict[str, Any] = {"session_id": sid, "participant": meta["participant"]["participant_id"],
                                   "protocol": meta["protocol"]["name"], "created_at": meta["created_at"],
                                   "status": meta["status"], "results": None, "reason": ""}
            if not (derived / "labels.parquet").is_file():
                row["reason"] = "not annotated yet"
            else:
                key = stamp(root, derived)
                if sid not in compare_cache or compare_cache[sid][0] != key:
                    try:
                        res = compare_session(load_session(root), load_derived(derived.parent, sid), settings)
                    except Exception as exc:  # one broken session must not hide the others
                        res = {"error": f"{type(exc).__name__}: {exc}"}
                    compare_cache[sid] = (key, res)
                res = compare_cache[sid][1]
                if "error" in res:
                    row["reason"] = f"could not be scored: {res['error']}"
                else:
                    row["results"] = res
            rows.append(row)
        return {"metrics": COMPARE_METRICS, "settings_status": settings.status,
                "estimators": [{"id": k, "label": v[0], "short": SHORT_LABELS.get(k, v[0]), "model": v[1]["model"]}
                               for k, v in ESTIMATORS.items()],
                "sessions": rows}

    @router.get("/sessions/{sid}")
    def session(sid: str) -> dict[str, Any]:
        root = index.get(sid)
        derived = _derived(paths, root, sid)

        def read(p: Path) -> Any:
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

        schedule = read(root / "schedule.json") or {}
        return {
            "session_id": sid,
            "folder": str(root),
            "meta": read(root / "meta.json"),
            "validation": read(root / "validation.json"),
            "aois": read(root / "aois.json"),
            "sync": read(derived / "sync.json"),
            "annotate": read(derived / "annotate.json"),
            "has_landmarks": (derived / "landmarks.npy").is_file(),
            "has_crops": (derived / "crops" / "face").is_dir(),
            "blocks": [{k: b.get(k) for k in ("index", "type", "name", "role", "background")} | {"trials": len(b.get("trials", []))}
                       for b in schedule.get("blocks", [])],
            "defaults": schedule.get("defaults"),
        }

    @router.get("/sessions/{sid}/timeline")
    def timeline(sid: str, request: Request, estimator: str | None = Query(None)) -> Response:
        root = index.get(sid)
        if estimator is not None and estimator not in ESTIMATORS:
            raise HTTPException(400, f"unknown estimator {estimator!r}; choose from {sorted(ESTIMATORS)}")
        derived = _derived(paths, root, sid)
        key = stamp(root, derived)
        slot = f"{sid}\n{estimator or ''}"
        if slot not in cache or cache[slot][0] != key:
            body = json.dumps(build_timeline(root, derived, read_settings(settings_file), estimator),
                              separators=(",", ":")).encode()
            cache[slot] = (key, gzip.compress(body, compresslevel=5))
        payload = cache[slot][1]
        if "gzip" in request.headers.get("accept-encoding", ""):
            return Response(payload, media_type="application/json", headers={"Content-Encoding": "gzip"})
        return Response(gzip.decompress(payload), media_type="application/json")

    @router.get("/sessions/{sid}/events")
    def events(sid: str) -> list[dict[str, Any]]:
        s = load_session(index.get(sid))
        out = []
        for row, data in zip(s.events.to_dict("records"), s.event_data, strict=True):
            out.append({k: _json_value(row.get(k)) for k in ("t_ms", "event", "block", "trial", "x_norm", "y_norm", "aoi", "condition")}
                       | {"data": data})
        return out

    @router.get("/sessions/{sid}/frame/{frame_idx}")
    def frame(sid: str, frame_idx: int) -> FileResponse:
        path = index.get(sid) / "frames" / f"{int(frame_idx):06d}.jpg"
        if frame_idx < 0 or not path.is_file():
            raise HTTPException(404, "no such frame")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400, immutable"})

    @router.get("/sessions/{sid}/crop/{kind}/{frame_idx}")
    def crop(sid: str, kind: str, frame_idx: int) -> FileResponse:
        if kind not in CROP_KINDS:
            raise HTTPException(404, "unknown crop kind")
        root = index.get(sid)
        path = _derived(paths, root, sid) / "crops" / kind / f"{int(frame_idx):06d}.jpg"
        if frame_idx < 0 or not path.is_file():
            raise HTTPException(404, "no crop for this frame")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400, immutable"})

    @router.get("/sessions/{sid}/landmarks")
    def landmarks(sid: str, start: int = Query(0, ge=0), count: int = Query(120, ge=1, le=600)) -> dict[str, Any]:
        root = index.get(sid)
        path = _derived(paths, root, sid) / "landmarks.npy"
        if not path.is_file():
            raise HTTPException(404, "session not annotated")
        lm = np.load(path, mmap_mode="r")
        chunk = np.asarray(lm[start : start + count][:, EYE_POINTS, :2], dtype=np.float64)
        points = [None if not np.isfinite(f).all() else np.round(f, 5).tolist() for f in chunk]
        return {"start": start, "index": EYE_POINTS, "points": points}

    return router, compare


def mount_viewer(app: FastAPI, paths: Paths, roots: list[Path] | None = None) -> Callable[[], Any]:
    """Adds the viewer's pages and API; returns the Results computation, so an app can run it once
    at start-up to fill its cache."""
    router, compare = make_router(paths, roots or [paths.raw])
    app.include_router(router)
    app.mount("/viewer/static", StaticFiles(directory=STATIC_DIR), name="viewer-static")

    @app.get("/viewer", include_in_schema=False)
    @app.get("/viewer/", include_in_schema=False)
    def viewer_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return compare


def cache_policy(app: FastAPI) -> None:
    """How long the browser keeps each answer. Fonts and the icon rarely change: a week. Pages,
    scripts and styles (no build step, so no hashed file names) are checked again on every load:
    an unchanged file comes back as a short "not modified" and the browser keeps its compiled copy,
    while an edit shows on the next reload. API answers are never stored, except /api/view's frames
    and the pinned /vendor files, which set their own."""

    @app.middleware("http")
    async def set_cache_control(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith(("/vendor/", "/api/view/")):
            return response
        if path.startswith("/static/fonts/") or path == "/static/favicon.svg":
            response.headers["Cache-Control"] = "public, max-age=604800"
        elif path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response


def create_viewer_app(paths: Paths, roots: list[Path] | None = None) -> FastAPI:
    app = FastAPI(title="eyegaze viewer")
    cache_policy(app)
    mount_viewer(app, paths, roots)
    # The app's shared stylesheet and fonts (the viewer page links /static/css/app.css).
    app.mount("/static", StaticFiles(directory=Path(__file__).parents[1] / "collect" / "static"), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/viewer/")

    return app


def serve_viewer(paths: Paths, roots: list[Path], host: str = "127.0.0.1", port: int = 8766,
                 open_browser: bool = True, session: str | None = None) -> None:
    import webbrowser

    import uvicorn

    url = f"http://localhost:{port}/viewer/" + (f"?session={session}" if session else "")
    if open_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    print(f"eyegaze viewer → {url}   (sessions from: {', '.join(str(r) for r in roots)})   Ctrl+C to stop")
    uvicorn.run(create_viewer_app(paths, roots), host=host, port=port, log_level="warning")
