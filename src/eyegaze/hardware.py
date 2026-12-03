"""Hardware and platform abstraction — the only module that should branch on the OS.

Use :func:`select_device` wherever a torch device is needed, so the same code trains on an
Apple-silicon laptop (MPS), an NVIDIA GPU (CUDA, laptop or the NEU cluster) or plain CPU::

    from eyegaze.hardware import select_device
    device = select_device()          # "cuda" > "mps" > "cpu", or $EYEGAZE_DEVICE

torch is an optional dependency (``uv sync --extra train``); nothing here imports it at
module load time.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

VALID_DEVICES = ("cuda", "mps", "cpu")


def select_device(prefer: str | None = None) -> str:
    """Best available torch device name.

    ``prefer`` (or the ``EYEGAZE_DEVICE`` env var) may be ``auto``, ``cuda``, ``cuda:1``,
    ``mps`` or ``cpu``. An explicit request for an unavailable device raises instead of
    silently falling back, so a cluster job never trains on CPU by accident.
    """
    env = os.environ.get("EYEGAZE_DEVICE") or os.environ.get("POGBENCH_DEVICE")  # the old name still works
    want = (prefer or env or "auto").lower()
    try:
        import torch
    except ImportError:
        if want in ("auto", "cpu"):
            return "cpu"
        raise RuntimeError(
            f"Device {want!r} requested but torch is not installed (uv sync --extra train)."
        ) from None

    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    if want == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if want.startswith("cuda"):
        if not cuda_ok:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return want
    if want == "mps":
        if not mps_ok:
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return "mps"
    if want == "cpu":
        return "cpu"
    raise ValueError(f"Unknown device {want!r}; use one of auto, {', '.join(VALID_DEVICES)}.")


def _cpu_name() -> str:
    system = platform.system()
    try:
        if system == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if out.stdout.strip():
                return out.stdout.strip()
        elif system == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9, 1)
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            return round(int(out.stdout) / 1e9, 1)
        if platform.system() == "Windows":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / 1e9, 1)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return None


def find_chrome() -> str | None:
    """Path to Google Chrome / Chromium / Edge, the browsers the recorder is tested on."""
    system = platform.system()
    if system == "Darwin":
        apps = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
        return next((a for a in apps if Path(a).exists()), None)
    if system == "Windows":
        roots = [os.environ.get(k, "") for k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        rels = [
            r"Google\Chrome\Application\chrome.exe",
            r"Microsoft\Edge\Application\msedge.exe",
        ]
        for root in filter(None, roots):
            for rel in rels:
                if (Path(root) / rel).exists():
                    return str(Path(root) / rel)
        return None
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if found := shutil.which(name):
            return found
    return None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


@dataclass
class PlatformInfo:
    os: str
    os_version: str
    arch: str
    cpu: str
    ram_gb: float | None
    python: str
    torch: str | None
    torch_device: str
    accelerators: list[str] = field(default_factory=list)
    chrome: str | None = None
    packages: dict[str, str | None] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def platform_info() -> PlatformInfo:
    accelerators: list[str] = []
    torch_version = _version("torch")
    device = "cpu"
    if torch_version:
        try:
            import torch

            if torch.cuda.is_available():
                accelerators += [
                    f"cuda:{i} {torch.cuda.get_device_name(i)}"
                    for i in range(torch.cuda.device_count())
                ]
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                accelerators.append("mps (Apple GPU)")
            device = select_device("auto")
        except Exception as exc:  # broken torch install should not crash `doctor`
            accelerators.append(f"torch import failed: {exc}")
    os_version = platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release()
    return PlatformInfo(
        os=platform.system(),
        os_version=os_version,
        arch=platform.machine(),
        cpu=_cpu_name(),
        ram_gb=_ram_gb(),
        python=sys.version.split()[0],
        torch=torch_version,
        torch_device=device,
        accelerators=accelerators,
        chrome=find_chrome(),
        packages={
            p: _version(p)
            for p in ("eyegaze", "numpy", "pandas", "opencv-contrib-python", "mediapipe",
                      "fastapi", "pydantic")
        },
    )
