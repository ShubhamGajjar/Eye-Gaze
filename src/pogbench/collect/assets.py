"""Pinned third-party assets: MediaPipe's browser bundle, its WASM, the face model, and the
BlazeGaze gaze model.

The recorder serves the MediaPipe files from ``/vendor/...``. On first use they are downloaded
into the cache folder and then served locally, so recording works offline afterwards and every
laptop runs the same versions. ``pogbench fetch-assets`` pre-downloads everything.

Only the names listed here can be fetched (no open proxy). Model files for offline scoring
(``MODEL_ASSETS``) are never served by the recorder and are checked against a SHA-256.
"""

from __future__ import annotations

import hashlib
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

# BlazeGaze (WebEyeTrack, MIT licence): the TF.js weights its browser demo ships, pinned to one
# commit and checked by hash. Used offline by `pogbench blazegaze` and the `blazegaze` model.
WEBEYETRACK_COMMIT = "75fbd2f5f784f2eb3a39675a8dcbf1b01c697f1c"
_WET_BASE = f"https://raw.githubusercontent.com/RedForestAI/WebEyeTrack/{WEBEYETRACK_COMMIT}/js/examples/demo-app/public/web/"
MODEL_ASSETS: dict[str, tuple[str, str]] = {  # name → (url, sha256)
    "models/blazegaze/model.json": (
        _WET_BASE + "model.json", "a214f074ccd4724cf4ebf008814a05485e7eaa5faf5aaeb85e66b24a1af55688"),
    "models/blazegaze/group1-shard1of1.bin": (
        _WET_BASE + "group1-shard1of1.bin", "c030a762a2d21ac0f3c59700a723b2d8790f2003b3f8e72fbe31129fcb234e58"),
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


def ensure_model_asset(cache_dir: Path, name: str, timeout: float = 60.0) -> Path:
    """Local path of a pinned model file, downloading and hash-checking it first if needed."""
    url, sha = MODEL_ASSETS[name]
    path = cache_dir / "vendor" / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "pogbench"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise ValueError(f"{name}: downloaded file has SHA-256 {got}, expected {sha} (not saved)")
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def blazegaze_model_path(cache_dir: Path, download: bool = True) -> Path:
    """``model.json`` of the pinned BlazeGaze weights (its weight shard sits next to it)."""
    if download:
        for name in MODEL_ASSETS:
            ensure_model_asset(cache_dir, name)
    return cache_dir / "vendor" / "models" / "blazegaze" / "model.json"


def fetch_all(cache_dir: Path) -> list[Path]:
    return [ensure_asset(cache_dir, name) for name in ASSETS] + [ensure_model_asset(cache_dir, n) for n in MODEL_ASSETS]


def face_model_path(cache_dir: Path, download: bool = True) -> Path:
    name = "models/face_landmarker.task"
    return ensure_asset(cache_dir, name) if download else asset_file(cache_dir, name)


def missing_assets(cache_dir: Path) -> list[str]:
    return [n for n in ASSETS if not asset_file(cache_dir, n).is_file()]
