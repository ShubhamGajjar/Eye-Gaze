"""Recording protocols: YAML → a concrete, seeded schedule the browser plays back.

Python owns all randomisation, so a schedule is reproducible from (protocol, screen, seed)
and is saved next to the recording as ``schedule.json``. The browser only interpolates
positions and logs what it actually drew.

Schedule layout::

    {"protocol": {...}, "screen": {...}, "defaults": {...}, "precheck": {...},
     "blocks": [{"index", "type", "name", "role", "background", "instructions",
                 "requeue", "trials": [{"index", "segments": [...], "probe", ...}]}]}

Segment kinds (positions are 0–1 fractions of the stimulus area):

* ``hold``  — static target at (x, y); ``shrink_ms`` = attention-grabbing shrink at onset
* ``path``  — target moves along ``points`` at constant speed over ``duration_ms``
* ``flash`` — full-screen white (sync); ``blank`` — background only
* ``away``  — target hidden, an arrow cues where to look off-screen (``direction``)
* ``aoi``   — objects from the trial's ``aois`` list; spoken cue at ``cue_at_ms``
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Role = Literal["calibration", "train", "validation", "test"]
Point = tuple[float, float]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Defaults(_M):
    background: str = "#404040"
    target_radius_mm: float = Field(4.0, gt=0)
    settle_ms: int = Field(500, ge=0)
    shrink_ms: int = Field(400, ge=0)
    margin: float = Field(0.06, ge=0, lt=0.4, description="Keep targets this far from edges")
    pursuit_settle_ms: int = Field(400, ge=0)


class PrecheckThresholds(_M):
    distance_mm: tuple[float, float] = (400.0, 750.0)
    max_yaw_deg: float = 12.0
    max_pitch_deg: float = 12.0
    max_roll_deg: float = 10.0
    max_center_offset: float = Field(0.3, description="Face centre offset, fraction of half-frame")
    min_iris_px: float = 14.0
    max_blink: float = 0.5
    stable_ms: int = 1500


CHILD_PRECHECK = PrecheckThresholds(
    distance_mm=(350.0, 800.0), max_yaw_deg=18.0, max_pitch_deg=18.0, max_roll_deg=15.0,
    max_center_offset=0.4, min_iris_px=12.0, max_blink=0.55, stable_ms=800,
)


class _Block(_M):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    instructions: str | None = Field(None, description="None = default text; '' = no card")
    background: str | None = None
    role: Role | None = None


class SyncFlashBlock(_Block):
    type: Literal["sync_flash"]
    flashes: int = Field(2, ge=1, le=5)
    flash_ms: int = Field(250, ge=50)
    gap_ms: int = Field(600, ge=100)


class BreakBlock(_Block):
    type: Literal["break"]


class GridLayout(_M):
    grid: tuple[int, int] = Field(description="[columns, rows]")


class RandomLayout(_M):
    random: int = Field(gt=0, description="Number of jittered-grid random points")


class PointsLayout(_M):
    points: list[Point]


class FixationBlock(_Block):
    type: Literal["fixation"]
    layout: GridLayout | RandomLayout | PointsLayout
    dwell_ms: int = Field(1500, ge=400)
    settle_ms: int | None = None
    probe: bool = True
    shuffle: bool = True
    requeue: bool = True


class PursuitBlock(_Block):
    type: Literal["pursuit"]
    path: Literal["perimeter", "lissajous", "raster", "spiral"]
    speed_mm_s: float | list[float] = 80.0
    laps: int = Field(1, ge=1, description="perimeter: laps (direction alternates)")
    duration_ms: int | None = Field(None, description="lissajous/spiral: path duration")
    rows: int = Field(4, ge=2, description="raster: number of horizontal sweeps")
    turns: float = Field(3.0, gt=0, description="spiral: number of turns")
    lead_in_ms: int = Field(1000, ge=0, description="static hold before the target moves")


class SaccadeBlock(_Block):
    type: Literal["saccade"]
    n_trials: int = Field(16, ge=1)
    center_ms: tuple[int, int] = (700, 1300)
    target_ms: int = Field(1100, ge=300)
    amplitude: tuple[float, float] = Field(
        (0.4, 0.9), description="Fraction of the distance from centre to the margin box"
    )


class HeadStep(_M):
    text: str
    duration_ms: int = Field(8000, ge=1000)


class HeadMotionBlock(_Block):
    type: Literal["head_motion"]
    steps: list[HeadStep]
    targets: list[Point] = [(0.5, 0.5)]


class LookAwayBlock(_Block):
    type: Literal["look_away"]
    n_trials: int = Field(4, ge=1)
    away_ms: int = Field(2500, ge=500)
    return_ms: int = Field(1500, ge=500)
    directions: list[Literal["left", "right", "down", "up"]] = ["left", "right", "down", "up"]


class AoiBlock(_Block):
    type: Literal["aoi"]
    n_trials: int = Field(8, ge=1)
    n_objects: list[Literal[2, 4]] = Field(
        [2, 4], description="First half of trials uses the first count, second half the second"
    )
    preview_ms: int = Field(1500, ge=0)
    look_ms: int = Field(3000, ge=500)
    object_mm: float = Field(55.0, gt=0)


Block = Annotated[
    SyncFlashBlock
    | BreakBlock
    | FixationBlock
    | PursuitBlock
    | SaccadeBlock
    | HeadMotionBlock
    | LookAwayBlock
    | AoiBlock,
    Field(discriminator="type"),
]


class Protocol(_M):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    version: int = 1
    profile: Literal["adult", "child"] = "adult"
    description: str = ""
    defaults: Defaults = Field(default_factory=Defaults)
    precheck: PrecheckThresholds | None = None
    blocks: list[Block]

    @model_validator(mode="after")
    def _unique_names(self) -> Protocol:
        names = [b.name for b in self.blocks]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"block names must be unique; repeated: {sorted(dupes)}")
        return self

    @property
    def effective_precheck(self) -> PrecheckThresholds:
        if self.precheck is not None:
            return self.precheck
        return CHILD_PRECHECK if self.profile == "child" else PrecheckThresholds()


class ScreenGeom(_M):
    width_css: float = Field(gt=0)
    height_css: float = Field(gt=0)
    px_per_mm: float = Field(gt=0)

    @property
    def width_mm(self) -> float:
        return self.width_css / self.px_per_mm

    @property
    def height_mm(self) -> float:
        return self.height_css / self.px_per_mm


# A typical 14" laptop (CSS 1512×982 at ~5 CSS px/mm) for duration estimates.
REFERENCE_SCREEN = ScreenGeom(width_css=1512, height_css=982, px_per_mm=5.0)

# --------------------------------------------------------------------------------------
# Loading

BUILTIN_DIR = "protocols"


def _builtin_files() -> dict[str, Any]:
    root = resources.files("pogbench.collect") / BUILTIN_DIR
    return {p.name.removesuffix(".yaml"): p for p in root.iterdir() if p.name.endswith(".yaml")}


def _user_files(user_dir: Path | None) -> dict[str, Path]:
    if not user_dir or not user_dir.is_dir():
        return {}
    return {p.stem: p for p in sorted(user_dir.glob("*.yaml"))}


def list_protocols(user_dir: Path | None = None) -> dict[str, Protocol]:
    """Built-in protocols, overridden or extended by YAML files in ``user_dir``."""
    files = {**_builtin_files(), **_user_files(user_dir)}
    return {name: parse_protocol(path.read_text(encoding="utf-8"), name) for name, path in sorted(files.items())}


def load_protocol(name_or_path: str | Path, user_dir: Path | None = None) -> Protocol:
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml") and path.is_file():
        return parse_protocol(path.read_text(encoding="utf-8"), path.stem)
    files = {**_builtin_files(), **_user_files(user_dir)}
    if str(name_or_path) not in files:
        raise KeyError(f"Unknown protocol {name_or_path!r}. Available: {', '.join(sorted(files))}")
    return parse_protocol(files[str(name_or_path)].read_text(encoding="utf-8"), str(name_or_path))


def parse_protocol(text: str, source: str = "<string>") -> Protocol:
    try:
        return Protocol.model_validate(yaml.safe_load(text))
    except ValidationError as exc:
        raise ValueError(f"Invalid protocol {source}:\n{exc}") from exc


# --------------------------------------------------------------------------------------
# Default instruction texts

INSTRUCTIONS: dict[str, dict[str, str]] = {
    "adult": {
        "sync_flash": "The screen will flash white twice. Just look at the screen.",
        "fixation": "Look at the centre of each dot as soon as it appears and keep your head "
        "still. When a letter appears inside the dot, press ← for L or → for R.",
        "fixation_noprobe": "Look at the centre of each dot as soon as it appears and keep "
        "your head still.",
        "pursuit": "Follow the dot with your eyes as it moves. Keep your head still.",
        "saccade": "Look at the dot. When it jumps, look at its new place as quickly as you can.",
        "head_motion": "Keep your eyes on the dot while you move your head as described. "
        "Move slowly.",
        "look_away": "When the dot disappears, an arrow shows where to look: away from the "
        "screen to the left, right, down at your keyboard, or up above the screen. Look back "
        "at the screen when you hear the beep.",
        "aoi": "You will see some pictures and hear a voice. Look at the picture the voice "
        "names, and keep looking at it.",
        "break": "Take a short break. Blink, stretch, then sit back in position.",
    },
    "child": {
        "sync_flash": "Watch the screen — it's going to flash!",
        "fixation": "Watch the star! Every time it jumps, look right at it.",
        "fixation_noprobe": "Watch the star! Every time it jumps, look right at it.",
        "pursuit": "Follow the star with your eyes — don't let it get away!",
        "saccade": "Look at the star. When it jumps, find it as fast as you can!",
        "head_motion": "Keep looking at the star while you move your head like this.",
        "look_away": "When the star hides, look where the arrow points. Look back when you "
        "hear the beep!",
        "aoi": "Listen to the voice and look at the picture it names!",
        "break": "Great job! Let's take a little break.",
    },
}

AOI_OBJECTS = [
    {"id": "star", "shape": "star", "color": "#f5c542", "word": "star"},
    {"id": "heart", "shape": "heart", "color": "#e5484d", "word": "heart"},
    {"id": "ball", "shape": "circle", "color": "#3e8ef7", "word": "ball"},
    {"id": "box", "shape": "square", "color": "#30a46c", "word": "box"},
    {"id": "tent", "shape": "triangle", "color": "#f76b15", "word": "tent"},
    {"id": "gem", "shape": "diamond", "color": "#8e4ec6", "word": "gem"},
]

# --------------------------------------------------------------------------------------
# Geometry helpers (all in normalized coordinates unless noted)


def _to_mm(points: np.ndarray, screen: ScreenGeom) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) * [screen.width_mm, screen.height_mm]


def polyline_length_mm(points: np.ndarray, screen: ScreenGeom) -> float:
    p = _to_mm(points, screen)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _truncate_polyline(points: np.ndarray, screen: ScreenGeom, length_mm: float) -> np.ndarray:
    p_mm = _to_mm(points, screen)
    seg = np.linalg.norm(np.diff(p_mm, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if length_mm >= cum[-1]:
        return points
    k = int(np.searchsorted(cum, length_mm))
    frac = (length_mm - cum[k - 1]) / max(seg[k - 1], 1e-9)
    end = points[k - 1] + frac * (points[k] - points[k - 1])
    return np.vstack([points[:k], end])


def jittered_points(n: int, margin: float, rng: np.random.Generator, aspect: float) -> np.ndarray:
    """``n`` points with even coverage: one uniform sample per cell of a near-square grid."""
    cols = max(1, round(math.sqrt(n * aspect)))
    rows = math.ceil(n / cols)
    while cols * rows < n:
        cols += 1
    cells = [(c, r) for r in range(rows) for c in range(cols)]
    rng.shuffle(cells)
    span = 1 - 2 * margin
    pts = [
        (margin + (c + rng.uniform(0.1, 0.9)) / cols * span,
         margin + (r + rng.uniform(0.1, 0.9)) / rows * span)
        for c, r in cells[:n]
    ]
    return np.array(pts)


def grid_points(cols: int, rows: int, margin: float) -> np.ndarray:
    xs = np.linspace(margin, 1 - margin, cols) if cols > 1 else np.array([0.5])
    ys = np.linspace(margin, 1 - margin, rows) if rows > 1 else np.array([0.5])
    return np.array([(x, y) for y in ys for x in xs])


def pursuit_path(block: PursuitBlock, m: float, screen: ScreenGeom) -> np.ndarray:
    if block.path == "perimeter":
        loop = np.array([(m, m), (1 - m, m), (1 - m, 1 - m), (m, 1 - m), (m, m)])
        laps = [loop if i % 2 == 0 else loop[::-1] for i in range(block.laps)]
        return np.vstack([laps[0]] + [lap[1:] for lap in laps[1:]])
    if block.path == "raster":
        ys = np.linspace(m, 1 - m, block.rows)
        pts: list[Point] = []
        for i, y in enumerate(ys):
            row = [(m, y), (1 - m, y)] if i % 2 == 0 else [(1 - m, y), (m, y)]
            pts.extend(row)
        return np.array(pts)
    if block.path == "lissajous":
        t = np.linspace(0, 2 * np.pi, 600)
        a = 0.5 - m
        one = np.stack([0.5 + a * np.sin(3 * t + np.pi / 2), 0.5 + a * np.sin(2 * t)], axis=1)
        return one
    # spiral, round in mm, from the centre outward
    r_max = min(screen.width_mm, screen.height_mm) / 2 - m * min(screen.width_mm, screen.height_mm)
    t = np.linspace(0, 1, 800)
    theta = 2 * np.pi * block.turns * t
    r = r_max * t
    x = 0.5 + r * np.cos(theta) / screen.width_mm
    y = 0.5 + r * np.sin(theta) / screen.height_mm
    return np.stack([x, y], axis=1)


def _ray_to_box(theta: float, m: float, screen: ScreenGeom) -> float:
    """Distance (mm) from the screen centre to the margin box along angle ``theta``."""
    hw = (0.5 - m) * screen.width_mm
    hh = (0.5 - m) * screen.height_mm
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    return min(hw / c if c > 1e-9 else math.inf, hh / s if s > 1e-9 else math.inf)


# --------------------------------------------------------------------------------------
# Compilation


def _hold(x: float, y: float, ms: int, shrink: int, phase: str = "fixation") -> dict:
    return {"kind": "hold", "phase": phase, "x": round(float(x), 5), "y": round(float(y), 5),
            "duration_ms": int(ms), "shrink_ms": int(shrink)}


def _instr(block: _Block, profile: str, key: str | None = None) -> str | None:
    if block.instructions is not None:
        return block.instructions or None
    return INSTRUCTIONS[profile].get(key or getattr(block, "type", ""))


def compile_protocol(
    protocol: Protocol, screen: ScreenGeom, seed: int | None = None
) -> dict[str, Any]:
    """Expand a protocol into a concrete schedule for one screen and seed."""
    seed = secrets.randbelow(2**31) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    d = protocol.defaults
    m = d.margin
    aspect = screen.width_css / screen.height_css
    blocks_out = []

    for bi, block in enumerate(protocol.blocks):
        trials: list[dict[str, Any]] = []
        out: dict[str, Any] = {
            "index": bi, "type": block.type, "name": block.name, "role": block.role,
            "background": block.background or d.background, "requeue": False,
        }

        if isinstance(block, SyncFlashBlock):
            segs = [{"kind": "blank", "phase": "blank", "duration_ms": 600}]
            for _ in range(block.flashes):
                segs.append({"kind": "flash", "phase": "flash", "duration_ms": block.flash_ms})
                segs.append({"kind": "blank", "phase": "blank", "duration_ms": block.gap_ms})
            trials.append({"segments": segs})
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, BreakBlock):
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, FixationBlock):
            lay = block.layout
            if isinstance(lay, GridLayout):
                pts = grid_points(lay.grid[0], lay.grid[1], m)
            elif isinstance(lay, RandomLayout):
                pts = jittered_points(lay.random, m, rng, aspect)
            else:
                pts = np.array(lay.points, dtype=np.float64)
                if (pts < 0).any() or (pts > 1).any():
                    raise ValueError(f"{block.name}: points must lie in [0, 1]")
            if block.shuffle:
                pts = pts[rng.permutation(len(pts))]
            settle = block.settle_ms if block.settle_ms is not None else d.settle_ms
            for x, y in pts:
                trial: dict[str, Any] = {
                    "segments": [_hold(x, y, block.dwell_ms, d.shrink_ms)],
                    "settle_ms": settle,
                }
                if block.probe and protocol.profile == "adult":
                    lo = settle + 150
                    hi = max(lo, block.dwell_ms - 550)
                    trial["probe"] = {
                        "letter": str(rng.choice(["L", "R"])),
                        "at_ms": int(rng.integers(lo, hi + 1)),
                    }
                trials.append(trial)
            out["requeue"] = block.requeue
            key = "fixation" if (block.probe and protocol.profile == "adult") else "fixation_noprobe"
            out["instructions"] = _instr(block, protocol.profile, key)

        elif isinstance(block, PursuitBlock):
            speeds = block.speed_mm_s if isinstance(block.speed_mm_s, list) else [block.speed_mm_s]
            base = pursuit_path(block, m, screen)
            for si, speed in enumerate(speeds):
                path = base if si % 2 == 0 else base[::-1]
                if block.path in ("lissajous", "spiral") and block.duration_ms:
                    want = speed * block.duration_ms / 1000
                    if block.path == "lissajous":
                        reps = math.ceil(want / polyline_length_mm(path, screen)) + 1
                        path = np.vstack([path] + [path[1:]] * (reps - 1))
                    path = _truncate_polyline(path, screen, want)
                length = polyline_length_mm(path, screen)
                dur = int(round(length / speed * 1000))
                trials.append({
                    "segments": [
                        _hold(path[0][0], path[0][1], block.lead_in_ms, d.shrink_ms),
                        {"kind": "path", "phase": "pursuit", "duration_ms": dur,
                         "speed_mm_s": speed, "length_mm": round(length, 1),
                         "points": np.round(path, 5).tolist()},
                    ],
                    # applies to the static lead-in; moving segments use pursuit_settle_ms
                    "settle_ms": d.settle_ms,
                })
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, SaccadeBlock):
            n_dir = 8
            angles = [2 * math.pi * k / n_dir for k in range(n_dir)]
            combos = [(a, i) for i in range(math.ceil(block.n_trials / n_dir)) for a in angles]
            combos = [combos[i] for i in rng.permutation(len(combos))][: block.n_trials]
            lo, hi = block.amplitude
            for theta, _ in combos:
                theta += rng.uniform(-0.25, 0.25)
                r_mm = rng.uniform(lo, hi) * _ray_to_box(theta, m, screen)
                x = 0.5 + r_mm * math.cos(theta) / screen.width_mm
                y = 0.5 + r_mm * math.sin(theta) / screen.height_mm
                c_ms = int(rng.integers(block.center_ms[0], block.center_ms[1] + 1))
                trials.append({
                    "segments": [
                        _hold(0.5, 0.5, c_ms, 0, "saccade_center"),
                        _hold(x, y, block.target_ms, 0, "saccade_target"),
                    ],
                    "settle_ms": d.settle_ms,
                })
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, HeadMotionBlock):
            for si, step in enumerate(block.steps):
                tx, ty = block.targets[si % len(block.targets)]
                trials.append({
                    "segments": [_hold(tx, ty, step.duration_ms, d.shrink_ms, "head_motion")],
                    "settle_ms": d.settle_ms,
                    "instructions": step.text,
                })
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, LookAwayBlock):
            dirs = [block.directions[i % len(block.directions)] for i in range(block.n_trials)]
            dirs = [dirs[i] for i in rng.permutation(len(dirs))]
            starts = jittered_points(block.n_trials * 2, m + 0.05, rng, aspect)
            for ti, direction in enumerate(dirs):
                a, b = starts[2 * ti], starts[2 * ti + 1]
                trials.append({
                    "segments": [
                        _hold(a[0], a[1], 1200, d.shrink_ms),
                        {"kind": "away", "phase": "look_away", "direction": direction,
                         "duration_ms": block.away_ms},
                        _hold(b[0], b[1], block.return_ms, d.shrink_ms),
                    ],
                    "settle_ms": d.settle_ms,
                })
            out["instructions"] = _instr(block, protocol.profile)

        elif isinstance(block, AoiBlock):
            half = math.ceil(block.n_trials / 2)
            w = min(0.4, block.object_mm / screen.width_mm)
            h = min(0.4, block.object_mm / screen.height_mm)
            layouts = {
                2: [(0.25, 0.5), (0.75, 0.5)],
                4: [(0.25, 0.28), (0.75, 0.28), (0.25, 0.72), (0.75, 0.72)],
            }
            counts = [block.n_objects[0 if t < half else -1] for t in range(block.n_trials)]
            cue_slots = {n: list(rng.permutation(n)) for n in (2, 4)}
            for count in counts:
                objs = [AOI_OBJECTS[i] for i in rng.choice(len(AOI_OBJECTS), count, replace=False)]
                if not cue_slots[count]:
                    cue_slots[count] = list(rng.permutation(count))
                cued = int(cue_slots[count].pop())  # counterbalances which position is cued
                aois = [
                    {**o, "x_norm": cx, "y_norm": cy, "w_norm": round(w, 4), "h_norm": round(h, 4)}
                    for o, (cx, cy) in zip(objs, layouts[count], strict=True)
                ]
                word = aois[cued]["word"]
                text = f"Look at the {word}!" if protocol.profile == "child" else f"Look at the {word}."
                trials.append({
                    "segments": [{"kind": "aoi", "phase": "aoi",
                                  "duration_ms": block.preview_ms + block.look_ms,
                                  "cue_at_ms": block.preview_ms}],
                    "aois": aois,
                    "cue": {"aoi": aois[cued]["id"], "text": text},
                    "condition": "learning" if count == block.n_objects[0] else "recall",
                    "settle_ms": d.settle_ms,
                })
            out["instructions"] = _instr(block, protocol.profile)

        for ti, trial in enumerate(trials):
            trial["index"] = ti
        out["trials"] = trials
        out["duration_ms"] = sum(s["duration_ms"] for t in trials for s in t["segments"])
        blocks_out.append(out)

    schedule = {
        "schema": "pogbench.schedule/1",
        "protocol": {"name": protocol.name, "version": protocol.version,
                     "profile": protocol.profile, "description": protocol.description,
                     "seed": seed},
        "screen": {"width_css": screen.width_css, "height_css": screen.height_css,
                   "px_per_mm": screen.px_per_mm,
                   "width_mm": round(screen.width_mm, 2), "height_mm": round(screen.height_mm, 2)},
        "defaults": d.model_dump(),
        "precheck": protocol.effective_precheck.model_dump(),
        "probe_keys": {"L": ["ArrowLeft", "KeyL"], "R": ["ArrowRight", "KeyR"]},
        "blocks": blocks_out,
    }
    schedule["estimated_duration_ms"] = estimate_duration_ms(schedule)
    return schedule


def estimate_duration_ms(schedule: dict[str, Any]) -> int:
    """Stimulus time plus rough allowances for instruction cards (5 s) and breaks (30 s)."""
    total = 0
    for b in schedule["blocks"]:
        total += b["duration_ms"]
        total += 30_000 if b["type"] == "break" else 5_000 if b.get("instructions") else 0
        total += sum(4_000 for t in b["trials"] if t.get("instructions"))
    return int(total)


def schedule_sha256(schedule: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()


def summarize(protocol: Protocol, screen: ScreenGeom = REFERENCE_SCREEN) -> dict[str, Any]:
    sched = compile_protocol(protocol, screen, seed=0)
    return {
        "name": protocol.name,
        "version": protocol.version,
        "profile": protocol.profile,
        "description": protocol.description.strip(),
        "estimated_minutes": round(sched["estimated_duration_ms"] / 60000, 1),
        "blocks": [f"{b['name']} ({b['type']}, {len(b['trials'])} trials)" for b in sched["blocks"]],
        "precheck": protocol.effective_precheck.model_dump(),
        "defaults": protocol.defaults.model_dump(),
    }


# --------------------------------------------------------------------------------------
# Reference playback (mirrors static/js/player.js; used by the simulator and tests)


def segment_position(seg: dict[str, Any], t_ms: float, aspect: float) -> tuple[float, float] | None:
    """Target position (normalized) ``t_ms`` into a segment, or None if no point target.

    ``aspect`` = stimulus width / height. Paths run at constant speed in screen space, so arc
    length is measured with x scaled by the aspect ratio — exactly what the browser does in px.
    """
    if seg["kind"] == "hold":
        return seg["x"], seg["y"]
    if seg["kind"] == "path":
        pts = np.asarray(seg["points"], dtype=np.float64)
        lengths = np.linalg.norm(np.diff(pts * [aspect, 1.0], axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(lengths)])
        s = min(max(t_ms / seg["duration_ms"], 0.0), 1.0) * cum[-1]
        k = int(min(max(np.searchsorted(cum, s), 1), len(pts) - 1))
        f = (s - cum[k - 1]) / max(lengths[k - 1], 1e-12)
        p = pts[k - 1] + f * (pts[k] - pts[k - 1])
        return float(p[0]), float(p[1])
    return None
