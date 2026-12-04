"""Drives the real recorder in Chrome with a fake camera: page → WebSocket → disk → validate.
Also checks when the Real-Time Estimator turns its camera off.

Opt-in:  uv sync --group e2e  then  uv run pytest -m browser
Uses the installed Google Chrome (no browser download). The fake camera shows a test
pattern, not a face, so the run uses ?auto=1 (face check skipped, cards auto-continue).
"""

from __future__ import annotations

import json
import shutil
import socket
import threading
import time

import pytest

from eyegaze.checks.validate import validate_session
from eyegaze.config import Paths
from eyegaze.hardware import find_chrome

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = [pytest.mark.browser, pytest.mark.skipif(find_chrome() is None, reason="Chrome not installed")]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    import uvicorn

    from eyegaze.collect.server import create_app
    from eyegaze.config import get_paths

    paths = Paths(repo=get_paths().repo, data=tmp_path / "data").ensure()
    real_cache = get_paths().cache
    if (real_cache / "vendor").is_dir():  # reuse downloaded MediaPipe assets
        try:
            (paths.cache / "vendor").symlink_to(real_cache / "vendor", target_is_directory=True)
        except OSError:  # Windows without symlink privilege
            shutil.copytree(real_cache / "vendor", paths.cache / "vendor")
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(paths), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", paths
    srv.should_exit = True
    thread.join(timeout=10)


def test_quick_check_records_a_valid_session(server):
    url, paths = server
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chrome", headless=True,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                  "--autoplay-policy=no-user-gesture-required"],
        )
        page = browser.new_page(viewport={"width": 1512, "height": 982})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{url}/record?auto=1&protocol=quick_check")
        page.wait_for_function("window.__eyegaze && window.__eyegaze.result", timeout=120_000)
        result = page.evaluate("JSON.stringify(window.__eyegaze.result)")
        browser.close()
    assert not errors, errors
    result = json.loads(result)
    assert result["validation"]["ok"], result["validation"]
    folder = paths.raw / result["session_id"]
    report = validate_session(folder)
    assert report.ok, report.format()
    assert report.stats["frames"] > 300


# Counts the camera tracks the page opened, and lets the test say whether the page is hidden.
_ESTIMATOR_INIT = """() => {
  const gum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  window.__tracks = [];
  navigator.mediaDevices.getUserMedia = async (c) => { const s = await gum(c); window.__tracks.push(...s.getTracks()); return s; };
  window.__hidden = false;
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => window.__hidden });
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => (window.__hidden ? 'hidden' : 'visible') });
  window.__setHidden = (h) => { window.__hidden = h; document.dispatchEvent(new Event('visibilitychange')); };
}"""
_LIVE_TRACKS = "() => window.__tracks.filter((t) => t.readyState === 'live').length"


def test_estimator_camera_survives_a_blink_of_hidden_but_not_leaving(server):
    # Going full screen on macOS hides the page for a few ms (recordings PHSLW1 and PT6CJH logged
    # hidden -> visible 8-9 ms apart). That must not count as leaving: it turned the camera off the
    # moment "Start calibrating" went full screen. Really leaving (hidden for good) still does.
    pytest.importorskip("torch")  # the estimator is only offered with torch installed
    url, _ = server
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True,
                                    args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"])
        page = browser.new_page(viewport={"width": 1512, "height": 982})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.add_init_script(f"({_ESTIMATOR_INIT})()")
        page.goto(f"{url}/estimator")
        page.wait_for_function(f"window.__eyegaze?.view === 'camera' && ({_LIVE_TRACKS})() > 0", timeout=20_000)

        page.evaluate("async () => { __setHidden(true); await new Promise((r) => setTimeout(r, 9)); __setHidden(false); }")
        page.wait_for_timeout(2500)
        after_blink = page.evaluate(f"() => [window.__eyegaze.view, ({_LIVE_TRACKS})()]")

        page.evaluate("() => __setHidden(true)")
        page.wait_for_function(f"window.__eyegaze.view === 'done' && ({_LIVE_TRACKS})() === 0", timeout=10_000)
        title = page.text_content("#done-title")
        browser.close()
    assert not errors, errors
    assert after_blink[0] == "camera" and after_blink[1] > 0, after_blink
    assert title == "The camera was turned off"
