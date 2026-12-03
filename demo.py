"""Live demo: the whole project at once, live from the webcam, opened in the browser.

    python demo.py            # opens the live demo at http://127.0.0.1:8770
    python demo.py --camera 1 # another webcam

The live demo (realtime/app.py) records a session with the recorder's protocol and format,
tracks it with BlazeGaze and scores it with the project's metrics while it runs. The Eye-Gaze
app (http://127.0.0.1:8765) starts too, so the new recording opens in its Viewer and Results.
The two have separate environments (see README.md and realtime/README.md), so this script only
uses the standard library and runs each one with its own environment. Ctrl+C stops both.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REALTIME = ROOT / "realtime"
APP_URL, LIVE_URL = "http://127.0.0.1:8765/", "http://127.0.0.1:8770/"


def venv_exe(folder: Path, name: str) -> Path | None:
    """An executable of an already-synced .venv (Windows or macOS/Linux layout)."""
    for p in (folder / ".venv" / "Scripts" / f"{name}.exe", folder / ".venv" / "bin" / name):
        if p.is_file():
            return p
    return None


def command(folder: Path, name: str, args: list[str], uv_args: list[str]) -> list[str]:
    # Use the synced environment directly when there is one; otherwise let uv create it.
    exe = venv_exe(folder, name)
    if exe:
        return [str(exe), *args]
    if not shutil.which("uv"):
        sys.exit("uv is not installed: https://docs.astral.sh/uv/")
    return ["uv", "run", *uv_args, *args]


def wait_until_up(url: str, proc: subprocess.Popen, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(url, timeout=2).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-live", action="store_true", help="only the Eye-Gaze app, no live demo")
    ap.add_argument("--camera", type=int, default=0, help="webcam index for the live demo")
    args = ap.parse_args()

    procs: list[subprocess.Popen] = []
    app = subprocess.Popen(command(ROOT, "eyegaze", ["--no-open"], ["eyegaze"]), cwd=ROOT)
    procs.append(app)
    live_cmd = None
    if args.no_live:
        pass
    elif not (REALTIME / "third_party" / "WebEyeTrack").is_dir():
        print("The live demo is not set up yet, so only the Eye-Gaze app starts. "
              "Set it up once with the steps in realtime/README.md.")
    else:
        live_cmd = command(REALTIME, "python", ["app.py", "--no-open", "--camera", str(args.camera)], ["python"])

    try:
        if not wait_until_up(APP_URL + "api/info", app, 120):
            sys.exit("The Eye-Gaze app did not start; see the messages above.")
        live, live_up = None, False
        for attempt in range(3 if live_cmd else 0):
            # Windows Smart App Control sometimes blocks a TensorFlow file the first time it loads
            # after a restart, and allows it on the next try.
            live = subprocess.Popen(live_cmd, cwd=REALTIME)
            procs.append(live)
            if wait_until_up(LIVE_URL, live, 180):
                live_up = True
                break
            if live.poll() is None:
                break  # still starting: leave it running
            print(f"The live demo did not start (try {attempt + 1} of 3)"
                  + ("; trying again." if attempt < 2 else "; see the messages above."))
        print(f"\nLive demo: {LIVE_URL}   Eye-Gaze app (recordings, viewer, results): {APP_URL}"
              "   Ctrl+C stops everything.\n")
        webbrowser.open(LIVE_URL if live_up else APP_URL)
        # The live demo's Quit button stops only the live demo; this runs until the app stops.
        told = False
        while app.poll() is None:
            if not told and live is not None and live.poll() is not None:
                print("The live demo stopped (Quit). The Eye-Gaze app keeps running; Ctrl+C stops it.")
                told = True
            time.sleep(1)
        print("The Eye-Gaze app stopped.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        print("Demo stopped.")


if __name__ == "__main__":
    main()
