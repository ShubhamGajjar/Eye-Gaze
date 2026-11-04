"""Provenance: which code, which environment, which inputs produced an output."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pogbench import __version__
from pogbench.config import find_repo_root
from pogbench.hardware import platform_info


def git_commit(repo: Path | None = None) -> str | None:
    """Current commit hash with a ``-dirty`` suffix when the tree has local changes."""
    repo = repo or find_repo_root()
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
        if not sha:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def build_manifest(**extra: Any) -> dict[str, Any]:
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "pogbench_version": __version__,
        "git_commit": git_commit(),
        "platform": platform_info().to_dict(),
        **extra,
    }


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write JSON via a temp file + ``os.replace`` so readers never see a half-written file."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
