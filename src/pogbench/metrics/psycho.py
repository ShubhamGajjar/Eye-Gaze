"""Behavioural measures per AOI trial (stage 8): coverage, dwell, proportion looking to target
and first-look latency. These are *demonstration definitions* until workstream B finalises
them in docs/metric_spec.md.

One registered function per metric runs **identically on the reference and on the
prediction**, so any difference comes from the data, never from the code. To add a metric,
write one function with ``@behavioural_metric(name, outputs)`` and a hand-calculated test.

Outcomes: ``ok`` (a value), ``no_response``, ``uncertain`` (with the possible range),
``undefined`` (zero denominator), ``excluded`` (fails an eligibility rule) and
``unavailable`` (the input cannot support the analysis). Every non-``ok`` outcome has a reason.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from pogbench.events import (
    ELSEWHERE,
    OFFSCREEN,
    UNKNOWN_STATES,
    Span,
    Trial,
    clip,
    state_at,
    time_in,
    trial_timeline,
)
from pogbench.metrics import METRICS
from pogbench.metrics.settings import MeasureSettings

OK, NO_RESPONSE, UNCERTAIN, UNDEFINED, EXCLUDED, UNAVAILABLE = (
    "ok", "no_response", "uncertain", "undefined", "excluded", "unavailable")


@dataclass
class Measure:
    metric: str
    value: float | None
    unit: str
    outcome: str
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrialContext:
    trial: Trial
    window: list[Span]  # [anchor + window start, anchor + window end)
    search: list[Span]  # [anchor, anchor + window end): where latency looks for the first look
    anchor_ms: float
    settings: MeasureSettings
    reference_type: str | None  # None for predictions
    coverage: float

    @property
    def intended_only(self) -> bool:
        """Displayed targets say where the participant was asked to look, not where they did."""
        return self.reference_type == "displayed_target"


def behavioural_metric(name: str, outputs: list[tuple[str, str]]) -> Callable:
    """Register a per-trial metric. ``outputs`` lists the (metric, unit) rows it returns."""
    def decorator(fn: Callable[[TrialContext], list[Measure]]) -> Callable:
        fn.outputs = outputs  # type: ignore[attr-defined]
        return METRICS.register(name)(fn)
    return decorator


def metric_outputs() -> list[tuple[str, str]]:
    return [o for name in METRICS.names() for o in METRICS.get(name).outputs]


def _all(outputs: Iterable[tuple[str, str]], outcome: str, reason: str) -> list[Measure]:
    return [Measure(m, None, u, outcome, reason) for m, u in outputs]


def _ineligible(ctx: TrialContext, metric: str) -> str | None:
    """Reason the trial fails the coverage rule for ``metric`` (None = eligible)."""
    if ctx.intended_only:
        return None
    threshold = ctx.settings.for_metric(metric).min_coverage
    if ctx.coverage < threshold:
        return f"coverage {ctx.coverage:.2f} < {threshold:g} (demonstration threshold)"
    return None


@behavioural_metric("coverage", [("coverage", "fraction")])
def coverage(ctx: TrialContext) -> list[Measure]:
    if ctx.intended_only:
        return [Measure("coverage", None, "fraction", UNAVAILABLE,
                        "a displayed-target log describes intended looking, not tracked gaze")]
    return [Measure("coverage", ctx.coverage, "fraction", OK)]


_DWELL = [("dwell_target_ms", "ms"), ("dwell_distractor_ms", "ms"), ("dwell_elsewhere_ms", "ms"),
          ("dwell_offscreen_ms", "ms")]


@behavioural_metric("dwell", _DWELL)
def dwell(ctx: TrialContext) -> list[Measure]:
    if ctx.intended_only and not ctx.trial.instructed:
        return _all(_DWELL, UNAVAILABLE, "displayed targets only describe instructed trials")
    reason = _ineligible(ctx, "dwell")
    if reason:
        return _all(_DWELL, EXCLUDED, reason)
    t = ctx.trial
    groups = [(t.target,), t.distractors, (ELSEWHERE,), (OFFSCREEN,)]
    return [Measure(m, time_in(ctx.window, g), u, OK) for (m, u), g in zip(_DWELL, groups, strict=True)]


@behavioural_metric("prop_target", [("prop_target", "fraction")])
def prop_target(ctx: TrialContext) -> list[Measure]:
    if ctx.intended_only and not ctx.trial.instructed:
        return _all([("prop_target", "fraction")], UNAVAILABLE, "displayed targets only describe instructed trials")
    reason = _ineligible(ctx, "prop_target")
    if reason:
        return [Measure("prop_target", None, "fraction", EXCLUDED, reason)]
    target = time_in(ctx.window, (ctx.trial.target,))
    distractor = time_in(ctx.window, ctx.trial.distractors)
    if target + distractor <= 0:
        return [Measure("prop_target", None, "fraction", UNDEFINED,
                        "no looking at the target or a distractor in the window (denominator 0)")]
    return [Measure("prop_target", target / (target + distractor), "fraction", OK,
                    detail={"denominator": "target + distractor"})]


def first_run_start(spans: Iterable[Span], keep: Callable[[str], bool], min_ms: float) -> float | None:
    """Start of the first run of spans satisfying ``keep`` that lasts at least ``min_ms``."""
    start, length = None, 0.0
    for s in spans:
        if keep(s.state):
            if start is None or length == 0.0:
                start = s.start
            length += s.duration
            if length >= min_ms - 1e-9:
                return start
        else:
            start, length = None, 0.0
    return None


@behavioural_metric("latency_ms", [("latency_ms", "ms")])
def latency(ctx: TrialContext) -> list[Measure]:
    """Time from the anchor to the start of the first target look lasting ``min_look_ms``.

    Unknown time is treated as unknown: the first qualifying look is found once assuming every
    unknown stretch was on the target (earliest possible) and once assuming it was not (first
    certain). Equal → a value; neither finds one → ``no_response``; otherwise ``uncertain``.
    """
    unit = "ms"
    if ctx.intended_only:
        return [Measure("latency_ms", None, unit, UNAVAILABLE,
                        "displayed targets say where to look, not when the eyes moved")]
    reason = _ineligible(ctx, "latency_ms")
    if reason:
        return [Measure("latency_ms", None, unit, EXCLUDED, reason)]
    s = ctx.settings.for_metric("latency_ms")
    t = ctx.trial
    first_state = state_at(ctx.search, ctx.anchor_ms)
    if first_state in UNKNOWN_STATES:
        return [Measure("latency_ms", None, unit, UNCERTAIN, "the looking state at the anchor is unknown")]
    start_ok = {"distractor": set(t.distractors), "any": None}.get(s.latency_requires_start_on, set(t.distractors))
    if start_ok is not None and first_state not in start_ok:
        where = "the target" if first_state == t.target else first_state
        return [Measure("latency_ms", None, unit, EXCLUDED, f"trial did not start on a distractor (it started on {where})")]

    def on_target(state: str) -> bool:
        return state == t.target

    def maybe_target(state: str) -> bool:
        return state == t.target or state in UNKNOWN_STATES

    certain = first_run_start(ctx.search, on_target, s.min_look_ms)
    earliest = first_run_start(ctx.search, maybe_target, s.min_look_ms)
    if certain is None and earliest is None:
        return [Measure("latency_ms", None, unit, NO_RESPONSE,
                        f"no target look of at least {s.min_look_ms:g} ms before the window end")]
    if certain is not None and earliest is not None and abs(certain - earliest) < 1e-9:
        return [Measure("latency_ms", certain - ctx.anchor_ms, unit, OK)]
    detail = {"earliest_ms": None if earliest is None else earliest - ctx.anchor_ms,
              "certain_ms": None if certain is None else certain - ctx.anchor_ms}
    if certain is None:
        why = (f"a qualifying look from {detail['earliest_ms']:g} ms is possible if the missing data "
               "were on the target; otherwise there was none")
    else:
        why = (f"the look started between {detail['earliest_ms']:g} and {detail['certain_ms']:g} ms "
               "(missing data just before it)")
    return [Measure("latency_ms", None, unit, UNCERTAIN, why, detail)]


def measure_trial(
    trace: pd.DataFrame,
    trial: Trial,
    settings: MeasureSettings,
    reference_type: str | None,
    width_css: float,
    height_css: float,
    nominal_period_ms: float | None = None,
) -> list[Measure]:
    """Every registered behavioural metric for one trace in one trial."""
    outputs = metric_outputs()
    missing = trial.missing()
    if missing:
        return _all(outputs, UNAVAILABLE, "; ".join(missing))
    if trial.aborted:
        return _all(outputs, EXCLUDED, "trial was interrupted by a pause")
    assert trial.anchor_ms is not None
    spans = trial_timeline(trace, trial, width_css, height_css, settings.max_sample_gap_ms, nominal_period_ms)
    w0, w1 = settings.window_ms
    a, b = trial.anchor_ms + w0, trial.anchor_ms + w1
    window = clip(spans, a, b)
    search = clip(spans, trial.anchor_ms, b)
    cov = 1.0 - time_in(window, UNKNOWN_STATES) / (b - a)
    ctx = TrialContext(trial, window, search, trial.anchor_ms, settings, reference_type, cov)
    out: list[Measure] = []
    for name in METRICS.names():
        out.extend(METRICS.get(name)(ctx))
    return out
