"""AOI trials and looking-state timelines (input to the behavioural measures, stage 8).

Trials come straight from the recorder's files: ``aois.json`` holds each AOI trial's object
layout (normalized centres and sizes), ``events.csv`` holds ``trial_start`` / ``trial_end``,
the ``cue_on`` event that names the target AOI, and the anchor event (``cue_spoken`` by
default). The target is the cued AOI; every other AOI in the layout is a distractor.

Dot trials (``dot_trials_from_session``) give the same measures on every recording: each dot
outside the calibration block is a trial from its onset (the anchor) until it is replaced or
hidden, with one circular AOI around it and no distractor; off the dot is ``elsewhere``.

A trace becomes a timeline of *states*: an AOI id, ``elsewhere`` (on screen, outside every
AOI), ``offscreen``, ``blink``, ``track_fail`` (no face, low quality, model error) or
``no_data``. The last three are unknown time. Each sample covers ``[t_i, t_i + d_i)`` with
``d_i = min(t_{i+1} - t_i, max_gap_ms)``; time no sample covers is ``no_data``. Timelines are
built from timestamps, never from frame counts.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

ELSEWHERE, OFFSCREEN, BLINK, TRACK_FAIL, NO_DATA = "elsewhere", "offscreen", "blink", "track_fail", "no_data"
UNKNOWN_STATES = frozenset({BLINK, TRACK_FAIL, NO_DATA})
_STATUS_TO_STATE = {"blink": BLINK, "no_face": TRACK_FAIL, "low_quality": TRACK_FAIL, "error": TRACK_FAIL,
                    "uncertain": NO_DATA, "no_data": NO_DATA}


@dataclass(frozen=True)
class AOI:
    """Axis-aligned AOI in CSS px of the stimulus area, half-open: [x0, x1) × [y0, y1)."""

    aoi_id: str
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x >= self.x0) & (x < self.x1) & (y >= self.y0) & (y < self.y1)

    def overlaps(self, other: AOI) -> bool:
        return self.x0 < other.x1 and other.x0 < self.x1 and self.y0 < other.y1 and other.y0 < self.y1


@dataclass(frozen=True)
class CircleAOI:
    """Circular AOI in CSS px of the stimulus area: points closer than ``r`` to (cx, cy)."""

    aoi_id: str
    cx: float
    cy: float
    r: float

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 < self.r**2


@dataclass(frozen=True)
class Trial:
    session_id: str
    participant_id: str
    block: int
    trial: int
    condition: str
    t_start_ms: float
    t_end_ms: float
    aois: tuple[AOI | CircleAOI, ...]
    target: str | None
    anchor_event: str
    anchor_ms: float | None
    instructed: bool = True
    aborted: bool = False
    retry_of: int | None = None
    kind: str = "aoi"  # "aoi": a picture trial with distractors; "dot": one dot, no distractor
    segment: int | None = None  # dot trials: the segment that showed the dot

    @property
    def key(self) -> str:
        return f"b{self.block}t{self.trial}" + (f"s{self.segment}" if self.segment is not None else "")

    @property
    def distractors(self) -> tuple[str, ...]:
        return tuple(a.aoi_id for a in self.aois if a.aoi_id != self.target)

    def missing(self) -> list[str]:
        """Reasons a window-based analysis is unavailable for this trial (empty = fine)."""
        out = []
        if self.anchor_ms is None:
            out.append(f"no {self.anchor_event!r} event logged for this trial")
        if self.target is None:
            out.append("no cue_on event names a target AOI")
        elif not self.distractors and self.kind != "dot":
            out.append("the layout has no distractor AOI")
        return out


@dataclass(frozen=True)
class Span:
    start: float
    end: float
    state: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def aoi_from_layout(item: dict[str, Any], width_css: float, height_css: float) -> AOI:
    """A recorder AOI (``x_norm``/``y_norm`` centre, ``w_norm``/``h_norm`` size) in CSS px."""
    cx, cy = float(item["x_norm"]) * width_css, float(item["y_norm"]) * height_css
    w, h = float(item["w_norm"]) * width_css, float(item["h_norm"]) * height_css
    return AOI(str(item["id"]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def trials_from_session(session: Any, anchor_event: str = "cue_spoken") -> list[Trial]:
    """AOI trials of a :class:`eyegaze.data.sessions.Session` (needs ``aois.json``).

    Raises ``ValueError`` for malformed layouts (overlapping AOIs, a cue naming an AOI that is
    not in the layout); returns trials with ``target`` / ``anchor_ms`` = None when the
    information is simply absent, so the analysis can report it as unavailable.
    """
    path = session.root / "aois.json"
    if not path.is_file():
        return []
    import json

    layout = json.loads(path.read_text(encoding="utf-8")).get("trials", [])
    if not layout:
        return []
    W, H = float(session.meta.screen.width_css), float(session.meta.screen.height_css)
    ev = session.events
    data = session.event_data

    def first(name: str, b: int, t: int) -> pd.Series | None:
        m = (ev["event"] == name) & (pd.to_numeric(ev["block"], errors="coerce") == b) & \
            (pd.to_numeric(ev["trial"], errors="coerce") == t)
        return ev[m].iloc[0] if m.any() else None

    trials = []
    for item in layout:
        b, t = int(item["block"]), int(item["trial"])
        aois = tuple(aoi_from_layout(a, W, H) for a in item.get("aois", []))
        for i, a in enumerate(aois):
            for other in aois[i + 1:]:
                if a.overlaps(other):
                    raise ValueError(f"{session.session_id} block {b} trial {t}: AOIs {a.aoi_id!r} and "
                                     f"{other.aoi_id!r} overlap")
        start, end = first("trial_start", b, t), first("trial_end", b, t)
        cue, anchor = first("cue_on", b, t), first(anchor_event, b, t)
        target = str(cue["aoi"]) if cue is not None and str(cue["aoi"]) else None
        if target is not None and target not in {a.aoi_id for a in aois}:
            raise ValueError(f"{session.session_id} block {b} trial {t}: cue names {target!r}, which is "
                             f"not in the layout {[a.aoi_id for a in aois]}")
        end_data = data.loc[end.name] if end is not None else {}
        trials.append(Trial(
            session_id=session.session_id, participant_id=session.participant_id, block=b, trial=t,
            condition=str(item.get("condition") or ""),
            t_start_ms=float(start["t_ms"]) if start is not None else float(item["t_ms"]),
            t_end_ms=float(end["t_ms"]) if end is not None else np.inf,
            aois=aois, target=target, anchor_event=anchor_event,
            anchor_ms=float(anchor["t_ms"]) if anchor is not None else None,
            aborted=bool(end_data.get("aborted", False)), retry_of=end_data.get("retry_of"),
        ))
    return trials


DOT_TARGET = "dot"


def dot_trials_from_session(session: Any, radius_deg: float, distance_mm: float,
                            display_latency_ms: float = 0.0) -> list[Trial]:
    """One trial per dot shown outside the calibration block (its frames fit the estimate).

    From the stimulus log: the anchor is the first frame that draws the dot, the trial ends at
    the frame that replaces or hides it (both ``+ display_latency_ms``, as in the labels). The
    only AOI (``DOT_TARGET``) is a circle of ``radius_deg`` of visual angle around the dot's
    centre at ``distance_mm`` from the screen; a dot interrupted by a pause is ``aborted``.
    """
    st = session.stimulus
    if st.empty:
        return []
    W, H = float(session.meta.screen.width_css), float(session.meta.screen.height_css)
    r_px = float(np.tan(np.radians(radius_deg)) * distance_mm * session.meta.screen.px_per_mm)
    blocks = {int(b["index"]): b for b in session.schedule.get("blocks", [])}
    from eyegaze.contracts.tables import TARGET_PHASES

    ev, data = session.events, session.event_data
    aborted = {(int(b), int(t)) for b, t, e, d in zip(pd.to_numeric(ev["block"], errors="coerce").fillna(-1),
                                                      pd.to_numeric(ev["trial"], errors="coerce").fillna(-1),
                                                      ev["event"], data, strict=True)
               if e == "trial_end" and d.get("aborted")} if len(ev) else set()

    t = st["t_ms"].to_numpy(np.float64) + display_latency_ms
    num = {c: pd.to_numeric(st[c], errors="coerce").to_numpy(np.float64) for c in ("block", "trial", "segment",
                                                                                 "visible", "x_px", "y_px")}
    phase = st["phase"].fillna("").astype(str).to_numpy()
    keys: list[tuple[int, int, int, float, float] | None] = []
    for i in range(len(st)):
        b, tr, g, x, y = (num[c][i] for c in ("block", "trial", "segment", "x_px", "y_px"))
        dot = (num["visible"][i] == 1 and phase[i] in TARGET_PHASES and np.isfinite([b, tr, g, x, y]).all()
               and 0 <= x < W and 0 <= y < H and blocks.get(int(b), {}).get("role") != "calibration")
        keys.append((int(b), int(tr), int(g), float(x), float(y)) if dot else None)

    trials = []
    i = 0
    while i < len(keys):
        k = keys[i]
        if k is None:
            i += 1
            continue
        j = i + 1
        while j < len(keys) and keys[j] == k:
            j += 1
        b, tr, g, x, y = k
        trials.append(Trial(
            session_id=session.session_id, participant_id=session.participant_id, block=b, trial=tr,
            condition=str(blocks.get(b, {}).get("name") or ""), t_start_ms=float(t[i]),
            t_end_ms=float(t[j]) if j < len(t) else np.inf, aois=(CircleAOI(DOT_TARGET, x, y, r_px),),
            target=DOT_TARGET, anchor_event="dot_onset", anchor_ms=float(t[i]),
            aborted=(b, tr) in aborted, kind="dot", segment=g))
        i = j
    return trials


def sample_states(trace: pd.DataFrame, aois: Sequence[AOI | CircleAOI], width_css: float, height_css: float) -> np.ndarray:
    """One state per trace sample. Labels (hand coding, instructed AOIs, category models) win
    over coordinates; ``away`` means off screen; a label for an AOI not in this trial counts as
    looking elsewhere."""
    status = trace["status"].astype(str).to_numpy()
    label = trace["label"].fillna("").astype(str).to_numpy() if "label" in trace else np.full(len(trace), "")
    x = trace["x_px"].to_numpy(np.float64) if "x_px" in trace else np.full(len(trace), np.nan)
    y = trace["y_px"].to_numpy(np.float64) if "y_px" in trace else np.full(len(trace), np.nan)
    states = np.array([_STATUS_TO_STATE.get(s, NO_DATA) for s in status], dtype=object)
    ok = status == "ok"
    ids = {a.aoi_id for a in aois}

    lab = ok & (label != "")
    states[lab & (label == "away")] = OFFSCREEN
    named = lab & (label != "away")
    states[named] = np.where(np.isin(label[named], list(ids)), label[named], ELSEWHERE)

    xy = ok & ~lab & np.isfinite(x) & np.isfinite(y)
    on_screen = xy & (x >= 0) & (x < width_css) & (y >= 0) & (y < height_css)
    states[xy] = OFFSCREEN
    states[on_screen] = ELSEWHERE
    for a in aois:
        states[on_screen & a.contains(x, y)] = a.aoi_id
    states[ok & ~lab & ~xy] = NO_DATA
    return states


def timeline(t_ms: np.ndarray, states: Sequence[str], max_gap_ms: float,
             nominal_period_ms: float | None = None) -> list[Span]:
    """Samples → merged spans; time beyond ``max_gap_ms`` after a sample is ``no_data``."""
    t = np.asarray(t_ms, dtype=np.float64)
    if len(t) == 0:
        return []
    period = nominal_period_ms if nominal_period_ms else (float(np.median(np.diff(t))) if len(t) > 1 else max_gap_ms)
    spans: list[Span] = []
    for i in range(len(t)):
        step = (t[i + 1] - t[i]) if i + 1 < len(t) else period
        end = t[i] + min(step, max_gap_ms)
        _append(spans, Span(float(t[i]), float(end), str(states[i])))
        if i + 1 < len(t) and t[i + 1] > end:
            _append(spans, Span(float(end), float(t[i + 1]), NO_DATA))
    return spans


def _append(spans: list[Span], s: Span) -> None:
    if s.end <= s.start:
        return
    if spans and spans[-1].state == s.state and abs(spans[-1].end - s.start) < 1e-9:
        spans[-1] = Span(spans[-1].start, s.end, s.state)
    else:
        spans.append(s)


def clip(spans: Iterable[Span], a: float, b: float) -> list[Span]:
    """Spans inside [a, b); any part of the window no span covers becomes ``no_data``."""
    out: list[Span] = []
    cursor = a
    for s in spans:
        if s.end <= a or s.start >= b:
            continue
        lo, hi = max(s.start, a), min(s.end, b)
        if lo > cursor:
            _append(out, Span(cursor, lo, NO_DATA))
        _append(out, Span(lo, hi, s.state))
        cursor = max(cursor, hi)
    if cursor < b:
        _append(out, Span(cursor, b, NO_DATA))
    return out


def known_time(spans: Iterable[Span]) -> list[tuple[float, float]]:
    """Merged ``(start, end)`` intervals where the state is known (not blink, track_fail, no_data)."""
    out: list[tuple[float, float]] = []
    for s in spans:
        if s.state in UNKNOWN_STATES or s.end <= s.start:
            continue
        if out and s.start <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], s.end))
        else:
            out.append((s.start, s.end))
    return out


def within(spans: Iterable[Span], intervals: Sequence[tuple[float, float]]) -> list[Span]:
    """The parts of ``spans`` inside ``intervals`` (sorted, disjoint); everything else is dropped.
    For totals (dwell, coverage) only: dropped gaps vanish, so runs can look continuous."""
    out: list[Span] = []
    for s in spans:
        for lo, hi in intervals:
            if hi <= s.start:
                continue
            if lo >= s.end:
                break
            _append(out, Span(max(s.start, lo), min(s.end, hi), s.state))
    return out


def unknown_outside(spans: Iterable[Span], intervals: Sequence[tuple[float, float]]) -> list[Span]:
    """``spans`` with every part outside ``intervals`` (sorted, disjoint) turned into ``no_data``."""
    out: list[Span] = []
    for s in spans:
        cursor = s.start
        for lo, hi in intervals:
            if hi <= cursor:
                continue
            if lo >= s.end:
                break
            if lo > cursor:
                _append(out, Span(cursor, lo, NO_DATA))
            _append(out, Span(max(cursor, lo), min(s.end, hi), s.state))
            cursor = min(s.end, hi)
        if cursor < s.end:
            _append(out, Span(cursor, s.end, NO_DATA))
    return out


def time_in(spans: Iterable[Span], states: Iterable[str]) -> float:
    wanted = set(states)
    return float(sum(s.duration for s in spans if s.state in wanted))


def state_at(spans: Iterable[Span], t: float) -> str:
    for s in spans:
        if s.start <= t < s.end:
            return s.state
    return NO_DATA


def trial_timeline(trace: pd.DataFrame, trial: Trial, width_css: float, height_css: float,
                   max_gap_ms: float, nominal_period_ms: float | None = None) -> list[Span]:
    """States of one trace during one trial (samples from just before the trial start on)."""
    t = trace["t_ms"].to_numpy(np.float64)
    end = trial.t_end_ms if np.isfinite(trial.t_end_ms) else t.max(initial=trial.t_start_ms) + max_gap_ms
    m = (t >= trial.t_start_ms - max_gap_ms) & (t < end)
    part = trace[m]
    states = sample_states(part, trial.aois, width_css, height_css)
    return timeline(part["t_ms"].to_numpy(np.float64), states, max_gap_ms, nominal_period_ms)
