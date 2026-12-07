"""Behavioural measures per AOI trial (stage 8): coverage, dwell, proportion looking to target,
first-look latency, and looks (number, longest, mean length) and shifts. These are
*demonstration definitions* until workstream B finalises them in docs/metric_spec.md.

The same functions run on picture trials (a target and distractors) and on dot trials (one dot,
no distractor: off the dot is ``elsewhere``); the few differences are spelled out where they are.

One registered function per metric runs **identically on the reference and on the
prediction**, so any difference comes from the data, never from the code. To add a metric,
write one function with ``@behavioural_metric(name, outputs)`` and a hand-calculated test.

Outcomes: ``ok`` (a value), ``no_response``, ``uncertain`` (with the possible range),
``undefined`` (zero denominator), ``excluded`` (fails an eligibility rule) and
``unavailable`` (the input cannot support the analysis). Every non-``ok`` outcome has a reason.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eyegaze.evaluation.events import (
    ELSEWHERE,
    OFFSCREEN,
    UNKNOWN_STATES,
    Span,
    Trial,
    clip,
    state_at,
    time_in,
    trial_timeline,
    unknown_outside,
    within,
)
from eyegaze.evaluation.metrics import METRICS
from eyegaze.evaluation.metrics.settings import MeasureSettings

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
    window: list[Span]  # [anchor + window start, anchor + window end), cut at the trial end
    search: list[Span]  # [anchor, window end): where latency looks for the first look
    anchor_ms: float
    settings: MeasureSettings
    reference_type: str | None  # None for predictions
    coverage: float  # observed share of the (scored) window
    search_coverage: float = 1.0  # observed share of the (scored) latency search
    window_end_ms: float = float("inf")
    runs: list[Span] | None = None  # the window with its gaps kept (unscored time = unknown), for looks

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
    """Reason the trial fails the coverage rule for ``metric`` (None = eligible). Latency is
    judged on its own search span. For displayed targets the rule applies to the instructed
    span: the time the log names the object while the face is visible."""
    threshold = ctx.settings.for_metric(metric).min_coverage
    cov = ctx.search_coverage if metric == "latency_ms" else ctx.coverage
    if cov >= threshold:
        return None
    if ctx.intended_only:
        return (f"the instruction covers only {cov:.2f} of the window (no instructed object, no face or a "
                f"blink for the rest) < {threshold:g} (demonstration threshold)")
    return f"coverage {cov:.2f} < {threshold:g} (demonstration threshold)"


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
    if ctx.trial.kind == "dot":  # no distractor: the share of the observed time spent on the dot
        observed = sum(sp.duration for sp in ctx.window if sp.state not in UNKNOWN_STATES)
        if observed <= 0:
            return [Measure("prop_target", None, "fraction", UNDEFINED, "no observed time in the window (denominator 0)")]
        return [Measure("prop_target", target / observed, "fraction", OK, detail={"denominator": "observed time"})]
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
    away = {ELSEWHERE, OFFSCREEN} if t.kind == "dot" else set(t.distractors)  # a dot trial has no distractor
    start_ok = {"distractor": away, "any": None}.get(s.latency_requires_start_on, away)
    if start_ok is not None and first_state not in start_ok:
        where = "the target" if first_state == t.target else first_state
        rule = "off the dot" if t.kind == "dot" else "on a distractor"
        return [Measure("latency_ms", None, unit, EXCLUDED, f"trial did not start {rule} (it started on {where})")]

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


def episodes(spans: Iterable[Span], target: str, min_ms: float, unknown_on: bool) -> list[tuple[bool, float, float]]:
    """``(on, start, end)`` stretches on and off the target, alternating, for looks and shifts.

    Time off the target shorter than ``min_ms`` between two stretches on it does not end a look (a
    glance away); time on it that lasts less than ``min_ms`` is not a look (it counts as off). The
    first stretch is where the gaze was when the window began, whatever its length; a last stretch
    off the target shorter than ``min_ms`` is dropped (the gaze had not yet looked away). Unknown
    time shorter than ``min_ms`` between two stretches of the same kind takes that kind first: it
    is too short to hold a look or a look away of its own. Other unknown time counts as on the
    target if ``unknown_on``, else as off.
    """
    def merged(items: Iterable[tuple[Any, float, float]]) -> list[list[Any]]:
        out: list[list[Any]] = []
        for k, a, b in items:
            if out and out[-1][0] == k:
                out[-1][2] = b
            else:
                out.append([k, a, b])
        return out

    def short(r: list[Any]) -> bool:
        return r[2] - r[1] < min_ms - 1e-9

    def inside(runs: list[list[Any]], i: int, kind: Any) -> bool:  # a short run between two runs of ``kind``
        return 0 < i < len(runs) - 1 and short(runs[i]) and runs[i - 1][0] == runs[i + 1][0] == kind

    runs = merged(("?" if sp.state in UNKNOWN_STATES else sp.state == target, sp.start, sp.end) for sp in spans)
    runs = merged((runs[i - 1][0] if k == "?" and (inside(runs, i, True) or inside(runs, i, False)) else k, a, b)
                  for i, (k, a, b) in enumerate(runs))
    runs = merged((unknown_on if k == "?" else k, a, b) for k, a, b in runs)
    runs = merged((True if not k and inside(runs, i, True) else k, a, b) for i, (k, a, b) in enumerate(runs))
    runs = merged((False if k and i > 0 and short(runs[i]) else k, a, b) for i, (k, a, b) in enumerate(runs))
    if len(runs) > 1 and not runs[-1][0] and short(runs[-1]):
        runs.pop()
    return [(bool(k), float(a), float(b)) for k, a, b in runs]


_LOOKS = [("look_count", "count"), ("longest_look_ms", "ms"), ("mean_look_ms", "ms"), ("shift_count", "count")]


@behavioural_metric("looks", _LOOKS)
def looks(ctx: TrialContext) -> list[Measure]:
    """Looks at the target and shifts between on and off it, in the window (``episodes``).

    A look lasts at least ``min_look_ms``; a shorter time off the target does not end it. A shift
    is a change between a stretch on and a stretch off the target. Unknown time is unknown, as
    for latency: everything is counted once with the unknown time off the target and once on it;
    a value needs both to agree and, for the counts and the mean, no unknown stretch long enough
    (``min_look_ms``) to hide a look of its own. Otherwise ``uncertain`` with both values.
    """
    if ctx.intended_only:
        return _all(_LOOKS, UNAVAILABLE, "displayed targets say where to look, not when or how often the eyes moved")
    reason = _ineligible(ctx, "looks")
    if reason:
        return _all(_LOOKS, EXCLUDED, reason)
    min_ms = ctx.settings.for_metric("looks").min_look_ms
    target = ctx.trial.target
    runs = ctx.runs if ctx.runs is not None else ctx.window

    def count(unknown_on: bool) -> dict[str, float | None]:
        eps = episodes(runs, target, min_ms, unknown_on)
        lengths = [b - a for on, a, b in eps if on and b - a >= min_ms - 1e-9]
        return {"look_count": float(len(lengths)), "longest_look_ms": max(lengths, default=None),
                "mean_look_ms": sum(lengths) / len(lengths) if lengths else None,
                "shift_count": float(max(len(eps) - 1, 0))}

    off, on = count(False), count(True)
    hidden = max((sp.duration for sp in runs if sp.state in UNKNOWN_STATES), default=0.0) >= min_ms - 1e-9
    out = []
    for metric, unit in _LOOKS:
        a, b = off[metric], on[metric]
        if a == b and not (hidden and metric != "longest_look_ms"):
            out.append(Measure(metric, a, unit, OK) if a is not None else Measure(
                metric, None, unit, NO_RESPONSE, f"no target look of at least {min_ms:g} ms in the window"))
        else:
            why = (f"missing data of {min_ms:g} ms or more could hide a look" if a == b else
                   f"{_fmt(a)} if the missing data were off the target, {_fmt(b)} if on it")
            out.append(Measure(metric, None, unit, UNCERTAIN, why,
                               {"if_missing_off_target": a, "if_missing_on_target": b}))
    return out


def _fmt(v: float | None) -> str:
    return "none" if v is None else f"{v:g}"


def window_bounds(trial: Trial, window_ms: Sequence[float]) -> tuple[float, float]:
    """``[anchor + w0, anchor + w1)``, cut at the trial end: after it the trial is over, so that
    time is neither looking nor missing data."""
    assert trial.anchor_ms is not None
    a, b = trial.anchor_ms + float(window_ms[0]), trial.anchor_ms + float(window_ms[1])
    if np.isfinite(trial.t_end_ms):
        b = min(b, trial.t_end_ms)
    return a, b


def measure_trial(
    trace: pd.DataFrame,
    trial: Trial,
    settings: MeasureSettings,
    reference_type: str | None,
    width_css: float,
    height_css: float,
    nominal_period_ms: float | None = None,
    scored: Sequence[tuple[float, float]] | None = None,
) -> list[Measure]:
    """Every registered behavioural metric for one trace in one trial.

    ``scored`` is, for a prediction, the time its reference can speak to (``events.known_time``
    of the reference). Totals and coverage then use only that time, so both sides of a
    comparison describe the same stretch; for latency the rest counts as unknown. Windows and
    sample gaps can differ per metric (``per_metric``).
    """
    outputs = metric_outputs()
    missing = trial.missing()
    if missing:
        return _all(outputs, UNAVAILABLE, "; ".join(missing))
    if trial.aborted:
        return _all(outputs, EXCLUDED, "trial was interrupted by a pause")
    assert trial.anchor_ms is not None
    out: list[Measure] = []
    contexts: dict[tuple[Any, ...], TrialContext | str] = {}
    for name in METRICS.names():
        s = settings.for_metric(name)
        key = (tuple(s.window_ms), s.max_sample_gap_ms)
        if key not in contexts:
            contexts[key] = _context(trace, trial, settings, s, reference_type, width_css, height_css,
                                     nominal_period_ms, scored)
        ctx = contexts[key]
        fn = METRICS.get(name)
        out.extend(_all(fn.outputs, UNAVAILABLE, ctx) if isinstance(ctx, str) else fn(ctx))
    return out


def _context(trace: pd.DataFrame, trial: Trial, settings: MeasureSettings, s: MeasureSettings,
             reference_type: str | None, width_css: float, height_css: float,
             nominal_period_ms: float | None, scored: Sequence[tuple[float, float]] | None) -> TrialContext | str:
    """The trial context for one (window, sample gap) setting, or the reason there is none."""
    assert trial.anchor_ms is not None
    spans = trial_timeline(trace, trial, width_css, height_css, s.max_sample_gap_ms, nominal_period_ms)
    a, b = window_bounds(trial, s.window_ms)
    if b <= a:
        return (f"the analysis window would start {a - trial.t_end_ms:.0f} ms after the trial ended "
                f"(the {trial.anchor_event!r} anchor came too late)")
    window = clip(spans, a, b)
    runs = window
    search = clip(spans, trial.anchor_ms, b)
    search_scored = search
    if scored is not None:
        runs = unknown_outside(window, scored)
        window = within(window, scored)
        search_scored = within(search, scored)
        search = unknown_outside(search, scored)
    length = sum(sp.duration for sp in window)
    if length <= 0:
        return "the reference describes no part of this trial's window"
    cov = 1.0 - time_in(window, UNKNOWN_STATES) / length
    slen = sum(sp.duration for sp in search_scored)
    scov = 1.0 - time_in(search_scored, UNKNOWN_STATES) / slen if slen > 0 else 0.0
    return TrialContext(trial, window, search, trial.anchor_ms, settings, reference_type, cov, scov, b, runs)
