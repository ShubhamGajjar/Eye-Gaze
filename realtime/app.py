"""The live gaze tracker in the browser: face check, 9-point calibration, live tracking.
Workstream B's standalone tracker; the eyegaze app's Real-Time Estimator does not use it.

    uv run python app.py                         # webcam 0, opens http://127.0.0.1:8770
    uv run python app.py --camera 1              # another camera
    uv run python app.py --screen-cm 34.5 19.4   # if the OS reports the wrong screen size
    uv run python app.py --frames ../Eye-Gaze/data/raw/<session>/frames   # demo without a webcam

The model runs here in Python on the CPU; the page is only the display. Each tracking run
writes runs/<video_id>/<video_id>.csv (raw and smoothed rows) and calibration.json.
Only the Python standard library serves the page, so no extra packages are needed.
"""

from __future__ import annotations

import argparse
import json
import platform
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from engine import Camera, Engine, FolderCamera, annotate

STATIC = Path(__file__).parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}


def mac_main_display_cm() -> tuple[float, float] | None:
    """Physical size of the main display (the one with the menu bar), from CoreGraphics."""
    import ctypes
    import ctypes.util

    class CGSize(ctypes.Structure):
        _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

    try:
        cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayScreenSize.argtypes = [ctypes.c_uint32]
        cg.CGDisplayScreenSize.restype = CGSize
        size = cg.CGDisplayScreenSize(cg.CGMainDisplayID())
    except (OSError, TypeError, AttributeError):
        return None
    return (size.width / 10, size.height / 10) if size.width > 0 and size.height > 0 else None


def screen_cm_from_os() -> tuple[float, float] | None:
    if platform.system() == "Windows":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    if platform.system() == "Darwin":  # screeninfo reports no physical size on macOS
        return mac_main_display_cm()
    try:
        from screeninfo import get_monitors

        monitors = get_monitors()
        m = next((m for m in monitors if m.is_primary), monitors[0])
        if m.width_mm and m.height_mm:
            return m.width_mm / 10, m.height_mm / 10
    except Exception:  # noqa: BLE001 - headless machines have no monitor
        pass
    return None


def make_handler(engine: Engine, quit_server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep the console quiet
            pass

        def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                return self._file(STATIC / path[len("/static/"):])
            if path == "/events":
                return self._events()
            if path == "/video.mjpg":
                return self._mjpeg(lambda frame, sample: annotate(frame, sample))
            if path == "/eye.mjpg":
                return self._mjpeg(lambda frame, sample: None if sample is None or sample.result is None
                                   else sample.result.eye_patch)
            if path == "/api/state":
                got = engine.wait(0, timeout=2)
                return self._send(json.dumps(got[1] if got else {}).encode(), "application/json")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/cmd":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                cmd = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(b'{"ok": false}', "application/json", 400)
            self._send(b'{"ok": true}', "application/json")
            if cmd.get("action") == "quit":  # turns the camera off and ends app.py
                threading.Thread(target=quit_server, daemon=True).start()
            else:
                engine.command(cmd)

        def _file(self, path: Path):
            path = path.resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._send(b"not found", "text/plain", 404)
            self._send(path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            seq = 0
            try:
                while True:
                    got = engine.wait(seq, timeout=1.0)
                    if got is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        seq, snap = got[0], got[1]
                        self.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _mjpeg(self, render):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    got = engine.wait(seq, timeout=1.0)
                    if got is None:
                        continue
                    seq, _, frame, sample = got
                    if frame is None:  # camera sends nothing
                        continue
                    img = render(frame, sample)
                    if img is None:
                        continue
                    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not ok:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg.tobytes() + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Browsers drop stream connections all the time (tab closed, page reloaded).
        import sys

        if not isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            super().handle_error(request, client_address)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="webcam index")
    src.add_argument("--frames", type=Path, help="play a folder of .jpg frames instead of a webcam")
    ap.add_argument("--size", default="1280x720", help="camera capture size")
    ap.add_argument("--screen-cm", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"))
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "runs")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    args = ap.parse_args()

    screen_cm = tuple(args.screen_cm) if args.screen_cm else screen_cm_from_os()
    if screen_cm is None:
        raise SystemExit("The OS does not report the screen size; pass --screen-cm WIDTH HEIGHT")
    camera = (FolderCamera(args.frames) if args.frames
              else Camera(args.camera, tuple(int(v) for v in args.size.lower().split("x"))))
    engine = Engine(camera, screen_cm, args.out)

    server = Server(("127.0.0.1", args.port), None)
    server.RequestHandlerClass = make_handler(engine, server.shutdown)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Gaze tracker running at {url}  (screen {screen_cm[0]:.1f} x {screen_cm[1]:.1f} cm). Ctrl+C to stop.")
    if not args.no_open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
        print("stopped")


if __name__ == "__main__":
    main()
