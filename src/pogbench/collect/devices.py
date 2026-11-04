"""Per-device profiles: things measured once per laptop and reused by every session.

Stored as ``data/devices/<device_id>.json``. A snapshot is copied into each session's
``meta.json``, so sessions stay self-contained even if the profile changes later.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from pogbench.contracts import Intrinsics
from pogbench.contracts.session import ID_PATTERN
from pogbench.manifest import write_json_atomic


class DeviceProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    device_id: str = Field(pattern=ID_PATTERN)
    label: str = ""
    px_per_mm: float | None = Field(None, gt=0, description="CSS px per mm (credit-card check)")
    px_per_mm_source: str = "default"
    dpr_at_calibration: float | None = None
    camera_above_mm: float | None = Field(
        None, description="Lens centre above the top edge of the full-screen picture, mm"
    )
    camera_dx_mm: float = Field(
        0.0, description="Lens centre right of the screen centre (as the participant sees it), mm"
    )
    focal_px: dict[str, float] = Field(
        default_factory=dict, description='Distance-calibrated focal length per "WxH"'
    )
    intrinsics: dict[str, Intrinsics] = Field(
        default_factory=dict, description='Checkerboard intrinsics per "WxH"'
    )
    hfov_deg_prior: float = 70.0
    updated_at: datetime | None = None


def profile_path(devices_dir: Path, device_id: str) -> Path:
    DeviceProfile(device_id=device_id)  # validates the id (no path traversal)
    return devices_dir / f"{device_id}.json"


def load_profile(devices_dir: Path, device_id: str) -> DeviceProfile:
    path = profile_path(devices_dir, device_id)
    if path.is_file():
        return DeviceProfile.model_validate_json(path.read_text(encoding="utf-8"))
    return DeviceProfile(device_id=device_id)


def save_profile(devices_dir: Path, profile: DeviceProfile) -> DeviceProfile:
    profile = profile.model_copy(update={"updated_at": datetime.now(UTC)})
    write_json_atomic(profile_path(devices_dir, profile.device_id), profile.model_dump(mode="json"))
    return profile


def list_profiles(devices_dir: Path) -> list[DeviceProfile]:
    if not devices_dir.is_dir():
        return []
    out = []
    for p in sorted(devices_dir.glob("*.json")):
        try:
            out.append(DeviceProfile.model_validate_json(p.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return out
