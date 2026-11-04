"""Pinned third-party assets: MediaPipe's browser bundle, its WASM, and the face model.

The recorder serves them from ``/vendor/...``. On first use they are downloaded into the
cache folder and then served locally, so recording works offline afterwards and every
laptop runs the same versions. ``pogbench fetch-assets`` pre-downloads everything.

Only the names listed here can be fetched (no open proxy).
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

MEDIAPIPE_JS_VERSION = "1.1.1"
_JS_BASE = f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_JS_VERSION}/"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
    "float16/1/face_landmarker.task"
)

ASSETS: dict[str, str] = {
    "mediapipe/vision_bundle.mjs": _JS_BASE + "vision_bundle.mjs",
    **{
        f"mediapipe/wasm/{name}": _JS_BASE + f"wasm/{name}"
        for name in (
            "vision_wasm_internal.js",
            "vision_wasm_internal.wasm",
            "vision_wasm_nosimd_internal.js",
            "vision_wasm_nosimd_internal.wasm",
            "vision_wasm_module_internal.js",
            "vision_wasm_module_internal.wasm",
        )
    },
    "models/face_landmarker.task": FACE_MODEL_URL,
}

MEDIA_TYPES = {
    ".mjs": "text/javascript",
    ".js": "text/javascript",
    ".wasm": "application/wasm",
    ".task": "application/octet-stream",
}


def vendor_dir(cache_dir: Path) -> Path:
    return cache_dir / "vendor" / f"tasks-vision-{MEDIAPIPE_JS_VERSION}"


def asset_file(cache_dir: Path, name: str) -> Path:
    if name not in ASSETS:
        raise KeyError(name)
    if name.startswith("models/"):
        return cache_dir / "vendor" / name
    return vendor_dir(cache_dir) / name


def ensure_asset(cache_dir: Path, name: str, timeout: float = 60.0) -> Path:
    """Local path of ``name``, downloading it first if needed."""
    path = asset_file(cache_dir, name)
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(ASSETS[name], headers={"User-Agent": "pogbench"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(path)
    return path


def fetch_all(cache_dir: Path) -> list[Path]:
    return [ensure_asset(cache_dir, name) for name in ASSETS]


def face_model_path(cache_dir: Path, download: bool = True) -> Path:
    name = "models/face_landmarker.task"
    return ensure_asset(cache_dir, name) if download else asset_file(cache_dir, name)


def missing_assets(cache_dir: Path) -> list[str]:
    return [n for n in ASSETS if not asset_file(cache_dir, n).is_file()]
