"""Drives the real recorder in Chrome with a fake camera: page → WebSocket → disk → validate.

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

from pogbench.checks.validate import validate_session
from pogbench.config import Paths
from pogbench.hardware import find_chrome

playwright = pytest.importorskip("playwright.sync_api")
pytestmark = [pytest.mark.browser, pytest.mark.skipif(find_chrome() is None, reason="Chrome not installed")]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    import uvicorn

    from pogbench.collect.server import create_app
    from pogbench.config import get_paths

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
        page.wait_for_function("window.__pogbench && window.__pogbench.result", timeout=120_000)
        result = page.evaluate("JSON.stringify(window.__pogbench.result)")
        browser.close()
    assert not errors, errors
    result = json.loads(result)
    assert result["validation"]["ok"], result["validation"]
    folder = paths.raw / result["session_id"]
    report = validate_session(folder)
    assert report.ok, report.format()
    assert report.stats["frames"] > 300
