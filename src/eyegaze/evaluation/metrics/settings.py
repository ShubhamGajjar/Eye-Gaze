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
    pursuit_lag_max_ms: float = 500.0  # cross-correlation search (contract-1.0 pursuit)
    lag_min_r: float = 0.5  # pursuit lag with a weaker peak correlation → unavailable
    lag_min_plausible_ms: float = -50.0  # a prediction further ahead of the target than this → unavailable
    onset_lag_max_ms: float = 1000.0  # a dot not reached this long after its jump counts as not reached
    onset_stable_samples: int = 3  # the prediction must stay past halfway this many samples
    onset_min_jumps: int = 3  # fewer timed dot jumps → unavailable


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
    dot_aoi_radius_deg: float = 3.0  # dot trials: "on the dot" = within this visual angle of its centre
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
            ("analysis window", f"[anchor + {self.window_ms[0]:g} ms, anchor + {self.window_ms[1]:g} ms), cut at "
                                "the trial end; a prediction is scored only where the reference is known"),
            ("latency search", f"[anchor, anchor + {self.window_ms[1]:g} ms), cut at the trial end"),
            ("minimum coverage for eligibility", f"{self.min_coverage:g}"),
            ("minimum look duration", f"{self.min_look_ms:g} ms of continuous target time"),
            ("looks and shifts", f"a look starts with {self.min_look_ms:g} ms on the target and ends only when the "
                                 f"gaze is off it for {self.min_look_ms:g} ms; a shift is a change between on and "
                                 "off the target (the stretch the trial starts in counts whatever its length)"),
            ("dot trials", f"each dot outside the calibration block, from its onset to the next dot; on the dot "
                           f"= within {self.dot_aoi_radius_deg:g}° of its centre at the session's median viewing "
                           "distance; the trial must start off the dot for latency"),
            ("maximum sample gap", f"{self.max_sample_gap_ms:g} ms"),
            ("latency trial rule", f"trial must start on the {self.latency_requires_start_on}"),
            ("direction classes", "left / centre / right third of the screen, or off-screen; boundary margin "
                                  f"{self.direction.boundary_margin:g} of the screen width"),
            ("dot-onset lag", f"per dot jump, when the prediction crosses halfway to the new dot and stays past it "
                              f"for {self.spatial.onset_stable_samples} samples (within {self.spatial.onset_lag_max_ms:g} "
                              f"ms); median over at least {self.spatial.onset_min_jumps} jumps; a crossing inside a gap "
                              "is left out"),
            ("pursuit lag (contract 1.0)", f"cross-correlation within ±{self.spatial.pursuit_lag_max_ms:g} ms; refused "
                                           f"if flat, at the edge or r < {self.spatial.lag_min_r:g}"),
            ("implausible lag", f"either lag below {self.spatial.lag_min_plausible_ms:g} ms (the prediction ahead of "
                                "the target) is refused: eyes cannot lead the dot, so it reflects a distorted fit"),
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
    settings = MeasureSettings(**kw, source_file=str(path))
    check_settings(settings, path.name)
    return settings


LATENCY_START_RULES = ("distractor", "any")
PER_METRIC_KEYS = {"min_coverage", "min_look_ms", "window_ms", "max_sample_gap_ms", "latency_requires_start_on"}


def check_settings(s: MeasureSettings, where: str = "settings") -> None:
    """Refuse settings the code would silently ignore or misread (a typo must never pass as a
    demonstration choice printed in the report)."""
    import eyegaze.evaluation.metrics.psycho  # noqa: F401  (registers the behavioural metrics)
    from eyegaze.evaluation.metrics import METRICS

    if s.latency_requires_start_on not in LATENCY_START_RULES:
        raise ValueError(f"{where}: latency_requires_start_on must be one of {list(LATENCY_START_RULES)}")
    if not 0.0 < s.dot_aoi_radius_deg < 45.0:
        raise ValueError(f"{where}: dot_aoi_radius_deg must be between 0 and 45 degrees")
    if s.statistics.min_participants < 2:
        raise ValueError(f"{where}: statistics.min_participants must be at least 2")
    if s.spatial.onset_stable_samples < 1 or s.spatial.onset_min_jumps < 1 or not 0.0 <= s.spatial.lag_min_r <= 1.0:
        raise ValueError(f"{where}: spatial onset_stable_samples and onset_min_jumps must be ≥ 1, lag_min_r in [0, 1]")
    if s.spatial.lag_min_plausible_ms > 0:
        raise ValueError(f"{where}: spatial.lag_min_plausible_ms must be ≤ 0 (it bounds how far a prediction may lead)")
    names = set(METRICS.names())
    for metric, over in s.per_metric.items():
        if metric not in names:
            raise ValueError(f"{where}: per_metric.{metric} is not a metric; use one of {sorted(names)}")
        if "anchor_event" in (over or {}):
            raise ValueError(f"{where}: per_metric.{metric}.anchor_event — the anchor cannot differ per metric")
        bad = set(over or {}) - PER_METRIC_KEYS
        if bad:
            raise ValueError(f"{where}: per_metric.{metric} has unsupported settings {sorted(bad)}; "
                             f"allowed: {sorted(PER_METRIC_KEYS)}")
        if "window_ms" in over:
            lo, hi = (float(v) for v in over["window_ms"])
            if hi <= lo:
                raise ValueError(f"{where}: per_metric.{metric}.window_ms must be [start, end) with end > start")
        if over.get("latency_requires_start_on", "distractor") not in LATENCY_START_RULES:
            raise ValueError(f"{where}: per_metric.{metric}.latency_requires_start_on must be one of "
                             f"{list(LATENCY_START_RULES)}")
