"""Where things live on disk.

Resolution order for the data directory (first hit wins):

1. ``EYEGAZE_DATA_DIR`` environment variable
2. ``data_dir`` in ``configs/paths.local.yaml`` (gitignored; copy ``configs/paths.example.yaml``)
3. ``<repo>/data``

Every path is a :class:`pathlib.Path`, so the same code runs on macOS, Windows and Linux.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent


def find_repo_root(start: Path | None = None) -> Path:
    """Nearest folder at or above ``start`` that holds this project's ``pyproject.toml``.

    Falls back to the source checkout that contains this package, then to the cwd, so the
    CLI also works from a sub-folder or a Kaggle/Colab notebook.
    """
    candidates = [start or Path.cwd(), PACKAGE_DIR]
    for begin in candidates:
        for folder in [begin, *begin.parents]:
            pyproject = folder / "pyproject.toml"
            if pyproject.is_file() and 'name = "eyegaze"' in pyproject.read_text(encoding="utf-8"):
                return folder
    return Path.cwd()


@dataclass(frozen=True)
class Paths:
    """All on-disk locations used by the recorder and the pipeline."""

    repo: Path
    data: Path

    @property
    def raw(self) -> Path:
        """Recorded sessions, exactly as the recorder wrote them (the data contract)."""
        return self.data / "raw"

    @property
    def derived(self) -> Path:
        """Per-session outputs of ``eyegaze annotate`` (landmarks, labels, crops)."""
        return self.data / "derived"

    @property
    def devices(self) -> Path:
        """Per-device profiles: screen px/mm, camera position, camera intrinsics."""
        return self.data / "devices"

    @property
    def exports(self) -> Path:
        """Kaggle-ready dataset folders."""
        return self.data / "exports"

    @property
    def cache(self) -> Path:
        """Downloaded third-party assets (MediaPipe JS/WASM and model)."""
        return self.data / "_cache"

    @property
    def user_protocols(self) -> Path:
        """Extra or overriding protocol YAML files (built-ins ship inside the package)."""
        return self.repo / "configs" / "protocols"

    def ensure(self) -> Paths:
        for p in (self.raw, self.derived, self.devices, self.exports, self.cache):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(data_dir: str | Path | None = None) -> Paths:
    repo = find_repo_root()
    if data_dir is None:
        data_dir = os.environ.get("EYEGAZE_DATA_DIR") or os.environ.get("POGBENCH_DATA_DIR")  # old name works too
    if data_dir is None:
        local = repo / "configs" / "paths.local.yaml"
        if local.is_file():
            cfg = yaml.safe_load(local.read_text(encoding="utf-8")) or {}
            data_dir = cfg.get("data_dir")
    data = Path(data_dir).expanduser() if data_dir else repo / "data"
    if not data.is_absolute():
        data = repo / data
    return Paths(repo=repo, data=data.resolve())
