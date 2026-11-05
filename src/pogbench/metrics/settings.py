"""Measurement settings, read from YAML (``configs/metrics/*.yaml``).

Every threshold here is a *demonstration choice* until workstream B and the client agree on
the real values; the report prints them under that heading. Thresholds can differ per metric
(``per_metric: {latency_ms: {min_coverage: 0.75}}``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SpatialSettings:
    max_pair_dt_ms: float = 20.0  # pair prediction and reference samples at most this far apart
    min_frames: int = 10  # fewer usable frames in a scope → unavailable
    pursuit_lag_max_ms: float = 500.0


@dataclass(frozen=True)
class StatisticsSettings:
    min_participants: int = 5  # agreement statistics and confidence intervals need this many
    bootstrap: int = 2000
    seed: int = 0
    min_group_participants: int = 5  # subgroup slices smaller than this get a warning


@dataclass(frozen=True)
class DirectionSettings:
    # Leave out reference frames closer than this (fraction of the screen width) to the edge of a
    # third, where a pixel of error flips the class. 0 scores every frame.
    boundary_margin: float = 0.0


@dataclass(frozen=True)
class MeasureSettings:
    status: str = "demonstration"
    anchor_event: str = "cue_spoken"
    window_ms: tuple[float, float] = (0.0, 2000.0)
    min_coverage: float = 0.5
    min_look_ms: float = 200.0
    max_sample_gap_ms: float = 50.0
    latency_requires_start_on: str = "distractor"
    per_metric: dict[str, dict[str, Any]] = field(default_factory=dict)
    spatial: SpatialSettings = field(default_factory=SpatialSettings)
    direction: DirectionSettings = field(default_factory=DirectionSettings)
    statistics: StatisticsSettings = field(default_factory=StatisticsSettings)
    notes: dict[str, str] = field(default_factory=dict)
    source_file: str | None = None

    def for_metric(self, metric: str) -> MeasureSettings:
        """These settings with ``per_metric[metric]`` overrides applied."""
        over = self.per_metric.get(metric) or {}
        if not over:
            return self
        known = {f.name for f in fields(self)}
        unknown = set(over) - known
        if unknown:
            raise ValueError(f"per_metric.{metric} has unknown settings {sorted(unknown)}")
        if "window_ms" in over:
            over = {**over, "window_ms": tuple(float(v) for v in over["window_ms"])}
        return replace(self, **over)

    def describe(self) -> list[tuple[str, str]]:
        """(setting, value) rows for the report's demonstration-choices table."""
        rows = [
            ("anchor event", self.anchor_event),
            ("analysis window", f"[anchor + {self.window_ms[0]:g} ms, anchor + {self.window_ms[1]:g} ms)"),
            ("latency search", f"[anchor, anchor + {self.window_ms[1]:g} ms)"),
            ("minimum coverage for eligibility", f"{self.min_coverage:g}"),
            ("minimum look duration", f"{self.min_look_ms:g} ms of continuous target time"),
            ("maximum sample gap", f"{self.max_sample_gap_ms:g} ms"),
            ("latency trial rule", f"trial must start on the {self.latency_requires_start_on}"),
            ("direction classes", "left / centre / right third of the screen, or off-screen; boundary margin "
                                  f"{self.direction.boundary_margin:g} of the screen width"),
        ]
        for metric, over in sorted(self.per_metric.items()):
            rows.append((f"override for {metric}", ", ".join(f"{k}={v}" for k, v in over.items())))
        return rows


def load_settings(path: str | Path | None) -> MeasureSettings:
    if path is None:
        return MeasureSettings()
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = {f.name for f in fields(MeasureSettings)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{path.name}: unknown settings {sorted(unknown)}")
    kw: dict[str, Any] = dict(raw)
    if "window_ms" in kw:
        lo, hi = (float(v) for v in kw["window_ms"])
        if hi <= lo:
            raise ValueError(f"{path.name}: window_ms must be [start, end) with end > start")
        kw["window_ms"] = (lo, hi)
    if "spatial" in kw:
        kw["spatial"] = SpatialSettings(**(kw["spatial"] or {}))
    if "statistics" in kw:
        kw["statistics"] = StatisticsSettings(**(kw["statistics"] or {}))
    if "direction" in kw:
        kw["direction"] = DirectionSettings(**(kw["direction"] or {}))
        if not 0.0 <= kw["direction"].boundary_margin < 1 / 6:
            raise ValueError(f"{path.name}: direction.boundary_margin must be in [0, 1/6)")
    if not 0.0 <= float(kw.get("min_coverage", 0.5)) <= 1.0:
        raise ValueError(f"{path.name}: min_coverage must be between 0 and 1")
    return MeasureSettings(**kw, source_file=str(path))
