"""The recorder's local web server (FastAPI). Start it with ``eyegaze``.

The browser does everything that must be on the participant's clock — camera frames,
stimulus drawing, key presses, face tracking — and streams it here; this process owns
randomisation, validation and writing to disk.

Wire protocol on ``/api/sessions/{id}/stream`` (one WebSocket per recording):

* binary message = one camera frame: ``uint32 little-endian header length`` + header JSON
  (``i, t, ts, cb, mt, pf, w, h``) + JPEG bytes
* text message = JSON ``{"type": "events" | "stimulus" | "live_qc", "rows": [...]}``,
  ``{"type": "ping"}``, or ``{"type": "finish", "status": "complete" | "aborted"}``.
  ``finish`` travels on the same ordered socket, so every earlier frame is already on disk.

The server only listens on 127.0.0.1 by default: browsers allow camera access on
``localhost`` without HTTPS, and nothing leaves the machine.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import threading
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from eyegaze import __version__
from eyegaze.checks.validate import validate_session
from eyegaze.collect import assets
from eyegaze.collect.devices import DeviceProfile, list_profiles, load_profile, save_profile
from eyegaze.collect.estimator import mount_estimator
from eyegaze.collect.jobs import JobBusy, JobRunner
from eyegaze.collect.protocol import (
    ScreenGeom,
    compile_protocol,
    list_protocols,
    load_protocol,
    schedule_sha256,
    summarize,
)
from eyegaze.collect.writer import SessionWriter, app_info, finalize_session
from eyegaze.config import Paths
from eyegaze.contracts import AppInfo, ProtocolRef, SessionCreate, SessionMeta
from eyegaze.viewer.api import SessionIndex, cache_policy, mount_viewer

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_HEADER_BYTES = 4096
ACK_EVERY = 15


def parse_frame_message(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 4:
        raise ValueError("frame message too short")
    hlen = int.from_bytes(data[:4], "little")
    if not 0 < hlen <= MAX_HEADER_BYTES or 4 + hlen >= len(data):
        raise ValueError("bad frame header length")
    header = json.loads(data[4 : 4 + hlen].decode("utf-8"))
    if not isinstance(header, dict) or "i" not in header:
        raise ValueError("frame header must be an object with an 'i' index")
    return header, data[4 + hlen :]


def make_session_id(participant_id: str) -> str:
    return f"{participant_id}_{datetime.now().strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(2)}"


class FinishRequest(BaseModel):
    status: str = Field("complete", pattern="^(complete|aborted)$")


class ProcessRequest(BaseModel):
    steps: list[Literal["annotate", "blazegaze"]] = Field(default=["annotate", "blazegaze"], min_length=1)


class CalibrateRequest(BaseModel):
    pattern: tuple[int, int] = (9, 6)
    square_mm: float = Field(25.0, gt=0)


def create_app(paths: Paths) -> FastAPI:
    paths.ensure()
    writers: dict[str, SessionWriter] = {}
    lock = threading.Lock()
    jobs = JobRunner(paths)
    index = SessionIndex([paths.raw])

    def finish(session_id: str, status: str) -> dict[str, Any]:
        with lock:
            writer = writers.pop(session_id, None)
        if writer is None:
            raise HTTPException(404, f"no open session {session_id}")
        writer.close()
        meta = finalize_session(writer.root, status)
        report = validate_session(writer.root, write=True)
        return {
            "session_id": session_id,
            "status": meta.status,
            "folder": str(writer.root),
            "stats": meta.stats.model_dump(),
            "validation": report.to_dict(),
        }

    def warm_results() -> None:
        with contextlib.suppress(Exception):  # only a head start: the first visit computes it anyway
            score_all()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Score every recording for Results now, in the background, so the first visit doesn't wait.
        threading.Thread(target=warm_results, daemon=True, name="warm-results").start()
        yield
        for sid in list(writers):  # server stopped mid-recording: keep what we have
            with contextlib.suppress(Exception):  # best effort on shutdown
                finish(sid, "aborted")

    app = FastAPI(title="eyegaze recorder", version=__version__, lifespan=lifespan)

    cache_policy(app)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    # One app: / = home page, /record = recorder, /viewer = session viewer, /results = comparison.
    score_all = mount_viewer(app, paths)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "home.html")

    @app.get("/record", include_in_schema=False)
    def record() -> FileResponse:
        return FileResponse(STATIC_DIR / "record.html")

    @app.get("/results", include_in_schema=False)
    def results() -> FileResponse:
        return FileResponse(STATIC_DIR / "results.html")

    @app.get("/estimator", include_in_schema=False)
    def estimator() -> FileResponse:
        return FileResponse(STATIC_DIR / "estimator.html")

    def recording() -> bool:
        with lock:
            return bool(writers)

    mount_estimator(app, paths, recording)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {"pogbench_version": __version__, "open_sessions": list(writers)}

    # -- processing a recording from the viewer's Annotate button (collect/jobs.py) -----------

    @app.get("/api/process")
    def process_state() -> dict[str, Any]:
        return jobs.state()

    @app.post("/api/process/{session_id}")
    def process_start(session_id: str, req: ProcessRequest) -> dict[str, Any]:
        with lock:
            recording = list(writers)
        if recording:
            raise HTTPException(409, f"a recording is in progress ({', '.join(recording)}): annotate after it finishes")
        root = index.get(session_id)  # by id from the scanned index, never a path from the URL
        try:
            return jobs.start(root, session_id, req.steps)
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/protocols")
    def protocols() -> list[dict[str, Any]]:
        return [summarize(p) for p in list_protocols(paths.user_protocols).values()]

    # -- devices ----------------------------------------------------------------------

    @app.get("/api/devices")
    def devices() -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in list_profiles(paths.devices)]

    @app.get("/api/devices/{device_id}")
    def get_device(device_id: str) -> dict[str, Any]:
        try:
            return load_profile(paths.devices, device_id).model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.put("/api/devices/{device_id}")
    def put_device(device_id: str, profile: DeviceProfile) -> dict[str, Any]:
        if profile.device_id != device_id:
            raise HTTPException(422, "device_id in the body and the URL differ")
        return save_profile(paths.devices, profile).model_dump(mode="json")

    @app.post("/api/devices/{device_id}/calibration-images")
    async def add_calibration_image(device_id: str, request: Request) -> dict[str, int]:
        load_profile(paths.devices, device_id)  # validates the id
        body = await request.body()
        if not body.startswith(b"\xff\xd8"):
            raise HTTPException(422, "expected a JPEG body")
        folder = paths.devices / device_id / "calibration"
        folder.mkdir(parents=True, exist_ok=True)
        n = len(list(folder.glob("*.jpg")))
        (folder / f"{n:03d}.jpg").write_bytes(body)
        return {"count": n + 1}

    @app.post("/api/devices/{device_id}/calibrate")
    def calibrate(device_id: str, req: CalibrateRequest) -> dict[str, Any]:
        from eyegaze.geometry.camera import calibrate_checkerboard

        profile = load_profile(paths.devices, device_id)
        images = sorted((paths.devices / device_id / "calibration").glob("*.jpg"))
        try:
            k, used = calibrate_checkerboard(images, req.pattern, req.square_mm)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        profile.intrinsics[f"{k.width}x{k.height}"] = k
        save_profile(paths.devices, profile)
        return {"intrinsics": k.model_dump(), "images_used": len(used), "images": len(images)}

    # -- sessions ---------------------------------------------------------------------

    @app.get("/api/sessions")
    def sessions(limit: int = 20) -> list[dict[str, Any]]:
        out = []
        folders = sorted(paths.raw.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for meta_path in folders[:limit]:
            try:
                meta = SessionMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            report_path = meta_path.parent / "validation.json"
            ok = json.loads(report_path.read_text())["ok"] if report_path.is_file() else None
            out.append({"session_id": meta.session_id, "status": meta.status,
                        "participant": meta.participant.participant_id,
                        "protocol": meta.protocol.name, "frames": meta.stats.n_frames,
                        "created_at": meta.created_at.isoformat(), "valid": ok})
        return out

    @app.post("/api/sessions")
    def create_session(body: SessionCreate) -> dict[str, Any]:
        try:
            protocol = load_protocol(body.protocol_name, paths.user_protocols)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        screen = ScreenGeom(width_css=body.screen.width_css, height_css=body.screen.height_css,
                            px_per_mm=body.screen.px_per_mm)
        schedule = compile_protocol(protocol, screen, body.seed)
        session_id = make_session_id(body.participant.participant_id)
        meta = SessionMeta(
            session_id=session_id,
            status="recording",
            participant=body.participant,
            consent=body.consent,
            device_id=body.device_id,
            screen=body.screen,
            camera=body.camera,
            capture=body.capture,
            protocol=ProtocolRef(name=protocol.name, version=protocol.version,
                                 profile=protocol.profile, seed=schedule["protocol"]["seed"],
                                 schedule_sha256=schedule_sha256(schedule)),
            precheck=body.precheck,
            environment=body.environment,
            app=AppInfo(**app_info()),
        )
        writer = SessionWriter(paths.raw / session_id, meta, schedule)
        with lock:
            writers[session_id] = writer
        return {"session_id": session_id, "schedule": schedule}

    @app.post("/api/sessions/{session_id}/finish")
    def finish_rest(session_id: str, req: FinishRequest) -> dict[str, Any]:
        """Fallback when the WebSocket died before it could send ``finish``."""
        return finish(session_id, req.status)

    @app.websocket("/api/sessions/{session_id}/stream")
    async def stream(ws: WebSocket, session_id: str) -> None:
        writer = writers.get(session_id)
        if writer is None or writer.closed:
            await ws.close(code=4404)
            return
        await ws.accept()
        since_ack = 0
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                try:
                    if msg.get("bytes") is not None:
                        header, jpeg = parse_frame_message(msg["bytes"])
                        await asyncio.to_thread(writer.add_frame, header, jpeg)
                        since_ack += 1
                        if since_ack >= ACK_EVERY:
                            await ws.send_json({"type": "ack", "frames": writer.n_frames})
                            since_ack = 0
                        continue
                    payload = json.loads(msg.get("text") or "{}")
                    kind = payload.get("type")
                    if kind in ("events", "stimulus", "live_qc"):
                        writer.add_rows(kind, payload.get("rows", []))
                    elif kind == "ping":
                        await ws.send_json({"type": "pong", "frames": writer.n_frames})
                    elif kind == "finish":
                        status = payload.get("status", "complete")
                        status = status if status in ("complete", "aborted") else "complete"
                        result = await asyncio.to_thread(finish, session_id, status)
                        await ws.send_json({"type": "finished", **result})
                        break
                    else:
                        raise ValueError(f"unknown message type {kind!r}")
                except (ValueError, KeyError, TypeError) as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            if session_id in writers:
                writer.flush()  # keep the writer open so the page can reconnect or finish

    # -- vendored assets --------------------------------------------------------------

    @app.get("/vendor/{name:path}", include_in_schema=False)
    async def vendor(name: str) -> FileResponse:
        if name not in assets.ASSETS:
            raise HTTPException(404, "unknown asset")
        try:
            path = await asyncio.to_thread(assets.ensure_asset, paths.cache, name)
        except OSError as exc:
            raise HTTPException(
                502, f"{name} is not cached and could not be downloaded ({exc}). "
                "Connect to the internet once, or run `eyegaze fetch-assets`."
            ) from exc
        media = assets.MEDIA_TYPES.get(Path(name).suffix, "application/octet-stream")
        return FileResponse(path, media_type=media,
                            headers={"Cache-Control": "public, max-age=86400"})

    return app


def serve(paths: Paths, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}/"
    if open_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    print(f"eyegaze → {url}   (home · record · view; data: {paths.data})   Ctrl+C to stop")
    uvicorn.run(create_app(paths), host=host, port=port, log_level="warning")
