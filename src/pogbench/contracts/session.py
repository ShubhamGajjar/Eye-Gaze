"""Session metadata — the ``meta.json`` part of the data contract (see docs/data_contract.md).

Conventions used everywhere in this package:

* Units are in field names: ``_ms`` milliseconds, ``_mm`` millimetres, ``_px`` pixels,
  ``_css`` CSS pixels, ``_deg`` degrees, ``_norm`` 0–1 fraction of the stimulus area.
* Screen coordinates: origin at the top-left of the stimulus area **as the participant sees
  it**, x to the right, y down. The stimulus area is the full-screen browser viewport.
* CSS px vs physical px: browsers lay out in CSS px; physical px = CSS px × device_pixel_ratio.
  ``px_per_mm`` is CSS px per millimetre (measured with the credit-card check).
* Stored frames are the raw camera image — never mirrored, even though the preview is.
* Times are milliseconds on the browser's ``performance.now()`` clock; ``time_origin_epoch_ms``
  converts them to wall-clock time.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

SCHEMA_VERSION = "1.1"

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$"

AgeGroup = Literal["adult", "teen", "child", "young_child"]
"""adult ≥18 · teen 13–17 · child 6–12 · young_child 2–5. Everything but adult is a minor."""

ShareLevel = Literal["team_only", "private_kaggle", "public"]
"""How far the participant agreed their recording may travel.

* ``team_only`` — stays on the recording laptop / team storage; never exported.
* ``private_kaggle`` — may go in a *private* Kaggle dataset shared with named collaborators.
* ``public`` — may go in a public dataset. Never allowed for minors.
"""

VisionCorrection = Literal["none", "glasses", "contacts", "unknown"]
EyeColor = Literal["brown", "dark_brown", "hazel", "amber", "green", "blue", "grey", "other"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        # Computed fields (width_mm, is_minor, ...) are written to meta.json for readers;
        # ignore them when the file is read back instead of rejecting them as extras.
        if isinstance(data, dict) and cls.model_computed_fields:
            return {k: v for k, v in data.items() if k not in cls.model_computed_fields}
        return data


class Participant(_Model):
    participant_id: str = Field(pattern=ID_PATTERN, description="Pseudonym, never a real name")
    age_group: AgeGroup
    age_years: int | None = Field(None, ge=1, le=120)
    vision_correction: VisionCorrection = "unknown"
    # Optional, self-reported, consented demographics — used only for fairness slices.
    eye_color: EyeColor | None = None
    skin_tone_mst: int | None = Field(
        None, ge=1, le=10, description="Monk Skin Tone scale 1–10, self-reported"
    )
    gender: str | None = Field(None, max_length=40)
    notes: str | None = Field(None, max_length=500, description="Operator notes; never exported")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_minor(self) -> bool:
        return self.age_group != "adult"


class Consent(_Model):
    recording: bool = Field(description="Agreed to be recorded. Must be true.")
    share: ShareLevel = "team_only"
    guardian_consent: bool = False
    child_assent: bool = False
    form_version: str = Field("v1", max_length=40)
    obtained_by: str = Field(pattern=ID_PATTERN, description="Operator pseudonym")


class Intrinsics(_Model):
    """Pinhole camera model for one resolution. ``dist`` follows OpenCV's order."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    dist: list[float] = Field(default_factory=list)
    source: Literal["checkerboard", "distance_calibration", "fov_prior"]
    rms_px: float | None = None


class ScreenInfo(_Model):
    width_css: float = Field(gt=0, description="Stimulus area (full-screen viewport) width")
    height_css: float = Field(gt=0)
    screen_width_css: float | None = None
    screen_height_css: float | None = None
    device_pixel_ratio: float = Field(gt=0)
    px_per_mm: float = Field(gt=0, description="CSS px per millimetre")
    px_per_mm_source: Literal["credit_card", "manual", "default"]
    refresh_hz: float | None = None
    color_depth: int | None = None
    fullscreen: bool

    @computed_field  # type: ignore[prop-decorator]
    @property
    def width_mm(self) -> float:
        return self.width_css / self.px_per_mm

    @computed_field  # type: ignore[prop-decorator]
    @property
    def height_mm(self) -> float:
        return self.height_css / self.px_per_mm


class CameraInfo(_Model):
    label: str = Field("", max_length=200)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    frame_rate: float | None = None
    offset_mm: tuple[float, float] = Field(
        description="Camera lens centre in screen-mm coordinates (x from the left edge, "
        "y from the top edge; negative y = above the stimulus area)."
    )
    mirrored_storage: Literal[False] = False
    intrinsics: Intrinsics | None = None
    effects_checklist_confirmed: bool = Field(
        False, description="Operator confirmed Center Stage / Portrait / Eye Contact etc. are off"
    )
    effects_reported: dict[str, str] = Field(
        default_factory=dict,
        description="Browser-exposed camera effects and what the recorder set them to",
    )


class CaptureInfo(_Model):
    jpeg_quality: float = Field(ge=0.5, le=1.0)
    timestamp_source: str = Field(description="rvfc_captureTime | rvfc_presentation | rvfc_now | raf_poll")
    time_origin_epoch_ms: float
    user_agent: str = Field("", max_length=400)
    live_qc: bool = Field(description="Browser face tracking ran during recording")


class ProtocolRef(_Model):
    name: str
    version: int
    profile: Literal["adult", "child"]
    seed: int
    schedule_sha256: str


class Precheck(_Model):
    """Face-alignment gate result, summarised over the last stable second."""

    passed: bool
    skipped: bool = False
    distance_mm: float | None = None
    iris_px: float | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    face_luminance: float | None = None
    side_light_ratio: float | None = None
    eye_sharpness: float | None = None
    warnings: list[str] = Field(default_factory=list)


class Environment(_Model):
    lighting: Literal["daylight", "indoor_bright", "indoor_dim", "mixed", "unknown"] = "unknown"
    location: Literal["home", "lab", "classroom", "other", "unknown"] = "unknown"
    notes: str | None = Field(None, max_length=500)


class SessionStats(_Model):
    n_frames: int = 0
    duration_ms: float = 0.0
    effective_fps: float = 0.0
    median_frame_interval_ms: float | None = None
    dropped_frames_est: int = 0
    requeued_trials: int = 0
    pauses: int = 0

    @model_validator(mode="before")
    @classmethod
    def _drop_legacy(cls, data: Any) -> Any:
        # Schema 1.0 counted L/R attention probes; the probe was removed in 1.1.
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in ("probes_total", "probes_correct")}
        return data


class AppInfo(_Model):
    pogbench_version: str
    git_commit: str | None = None
    server_os: str = ""
    python: str = ""


class SessionCreate(_Model):
    """Body of ``POST /api/sessions`` — everything the browser knows before recording."""

    participant: Participant
    consent: Consent
    device_id: str = Field(pattern=ID_PATTERN)
    screen: ScreenInfo
    camera: CameraInfo
    capture: CaptureInfo
    protocol_name: str = Field(pattern=ID_PATTERN)
    seed: int | None = None
    environment: Environment = Field(default_factory=Environment)
    precheck: Precheck | None = None

    @model_validator(mode="after")
    def _consent_rules(self) -> SessionCreate:
        check_consent(self.participant, self.consent)
        return self


class SessionMeta(_Model):
    schema_version: str = SCHEMA_VERSION
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,96}$")
    status: Literal["recording", "complete", "aborted"]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    participant: Participant
    consent: Consent
    device_id: str
    screen: ScreenInfo
    camera: CameraInfo
    capture: CaptureInfo
    protocol: ProtocolRef
    precheck: Precheck | None = None
    environment: Environment = Field(default_factory=Environment)
    stats: SessionStats = Field(default_factory=SessionStats)
    app: AppInfo

    @model_validator(mode="after")
    def _consent_rules(self) -> SessionMeta:
        check_consent(self.participant, self.consent)
        return self


def check_consent(participant: Participant, consent: Consent) -> None:
    """Hard rules; raising here stops a recording from starting at all."""
    if not consent.recording:
        raise ValueError("Recording consent is required before a session can start.")
    if participant.is_minor:
        if not consent.guardian_consent:
            raise ValueError("Minors need recorded parent/guardian consent.")
        if not consent.child_assent:
            raise ValueError("Minors must also give their own assent.")
        if consent.share == "public":
            raise ValueError("Recordings of minors can never be shared publicly.")
