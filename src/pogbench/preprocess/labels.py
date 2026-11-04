"""Per-frame labels from the stimulus log — no face model needed.

For every camera frame, find what was on screen at that frame's capture time (the last
display refresh drawn before it; linear interpolation inside pursuit segments) and decide
whether that target position is a trustworthy gaze label:

* only point-target phases (fixation, saccade, pursuit, head-motion),
* only after the eyes have had time to land: ``settle_ms`` after a static target appears,
  ``pursuit_settle_ms`` after a moving target starts,
* never inside trials interrupted by a pause, during a pause, or while the operator marked
  the participant as not looking.

Attention-probe failures are reported in ``attention_ok`` but do not invalidate a label;
consumers decide (the recommended training filter is ``label_valid & attention_ok != False``).
Blinks and face-tracking failures are added later by ``pogbench annotate``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pogbench.contracts.tables import TARGET_PHASES
from pogbench.data.sessions import Session
from pogbench.geometry.screen import screen_mm_to_camera

OFFSCREEN_SETTLE_MS = 600.0
AOI_SETTLE_MS = 500.0


def _f(s: pd.Series) -> np.ndarray:
    """Numeric column as float64 with NaN for missing (works for Int64 and object)."""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _key(*vals: float) -> tuple[int, ...] | None:
    return None if any(pd.isna(v) for v in vals) else tuple(int(v) for v in vals)


def _intervals(events: pd.DataFrame, start: str, stop: set[str], t_end: float) -> list[tuple[float, float]]:
    out, t_open = [], None
    for name, t in zip(events["event"], events["t_ms"], strict=True):
        if name == start and t_open is None:
            t_open = float(t)
        elif name in stop and t_open is not None:
            out.append((t_open, float(t)))
            t_open = None
    if t_open is not None:
        out.append((t_open, t_end))
    return out


def _in_intervals(t: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(len(t), dtype=bool)
    for a, b in intervals:
        mask |= (t >= a) & (t < b)
    return mask


def frame_labels(session: Session, display_latency_ms: float = 0.0) -> pd.DataFrame:
    """One row per frame. ``display_latency_ms`` shifts the lookup earlier to account for
    the delay between drawing a frame and it appearing on the panel."""
    fr = session.frames.sort_values("t_ms").reset_index(drop=True)
    st = session.stimulus.reset_index(drop=True)
    ev = session.events
    meta = session.meta
    sched = session.schedule
    defaults = sched["defaults"]
    blocks = {b["index"]: b for b in sched["blocks"]}
    n = len(fr)
    tf = fr["t_ms"].to_numpy(np.float64) - display_latency_ms
    out = pd.DataFrame({"frame_idx": fr["frame_idx"].astype(int), "t_ms": fr["t_ms"], "file": fr["file"]})
    if st.empty or n == 0:
        out["label_valid"] = False
        return out

    # -- what was on screen at each frame -----------------------------------------------
    ts = st["t_ms"].to_numpy(np.float64)
    idx = np.searchsorted(ts, tf, side="right") - 1
    has = idx >= 0
    ci = np.clip(idx, 0, len(st) - 1)
    ni = np.clip(ci + 1, 0, len(st) - 1)
    sb, stt, sg = _f(st["block"]), _f(st["trial"]), _f(st["segment"])
    svis = np.nan_to_num(_f(st["visible"])) == 1
    sphase = st["phase"].fillna("").to_numpy(object)
    sinfo = st["info"].fillna("").to_numpy(object)

    B = np.where(has, sb[ci], np.nan)
    T = np.where(has, stt[ci], np.nan)
    G = np.where(has, sg[ci], np.nan)
    visible = has & svis[ci]
    phase = np.where(has, sphase[ci], "none")
    info = np.where(has, sinfo[ci], "")

    same = (
        has & (ni != ci) & visible & (phase == "pursuit") & svis[ni]
        & (sb[ci] == sb[ni]) & (stt[ci] == stt[ni]) & (sg[ci] == sg[ni])
    )
    dt = ts[ni] - ts[ci]
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(same & (dt > 0), np.clip((tf - ts[ci]) / dt, 0.0, 1.0), 0.0)
    for c in ("x_norm", "y_norm", "x_px", "y_px"):
        col = _f(st[c])
        val = np.where(same, col[ci] + w * (col[ni] - col[ci]), col[ci])
        out[f"target_{c}"] = np.where(visible, val, np.nan)

    out["block"] = pd.Series(B).astype("Int64")
    out["trial"] = pd.Series(T).astype("Int64")
    out["segment"] = pd.Series(G).astype("Int64")
    out["phase"] = phase
    out["target_visible"] = visible
    out["block_type"] = [blocks[int(b)]["type"] if np.isfinite(b) else None for b in B]
    out["block_name"] = [blocks[int(b)]["name"] if np.isfinite(b) else None for b in B]
    out["block_role"] = [blocks[int(b)]["role"] if np.isfinite(b) else None for b in B]

    # -- time since the segment first appeared ----------------------------------------
    onsets: dict[tuple[int, ...], float] = {}
    for b, t, g, tm in zip(sb, stt, sg, ts, strict=True):
        k = _key(b, t, g)
        if k is not None and k not in onsets:
            onsets[k] = tm
    keys = [_key(b, t, g) for b, t, g in zip(B, T, G, strict=True)]
    onset = np.array([onsets.get(k, np.nan) if k else np.nan for k in keys])
    out["t_since_onset_ms"] = tf - onset

    def block_settle(b: float) -> float:
        if not np.isfinite(b):
            return np.inf
        trials = blocks[int(b)]["trials"]
        return float(trials[0].get("settle_ms", defaults["settle_ms"])) if trials else defaults["settle_ms"]

    pursuit_settle = float(defaults.get("pursuit_settle_ms", 400))
    settle = np.array([pursuit_settle if p == "pursuit" else block_settle(b) for p, b in zip(phase, B, strict=True)])

    # -- interruptions, probes ----------------------------------------------------------
    data = ev["data"].map(lambda s: json.loads(s) if s else {}) if len(ev) else pd.Series(dtype=object)
    eb, et = _f(ev["block"]) if len(ev) else np.array([]), _f(ev["trial"]) if len(ev) else np.array([])
    names = ev["event"].to_numpy(object) if len(ev) else np.array([], dtype=object)
    aborted, probe_ok = set(), {}
    for b, t, d, e in zip(eb, et, data, names, strict=True):
        k = _key(b, t)
        if k is None:
            continue
        if e == "trial_end" and d.get("aborted"):
            aborted.add(k)
        elif e == "probe_response":
            probe_ok[k] = bool(d.get("correct"))
        elif e == "probe_missed":
            probe_ok.setdefault(k, False)
    trial_keys = [_key(b, t) for b, t in zip(B, T, strict=True)]
    trial_aborted = np.array([k in aborted if k else False for k in trial_keys])
    t_end = float(max(tf.max(), ev["t_ms"].max() if len(ev) else 0.0)) + 1.0
    paused = _in_intervals(tf, _intervals(ev, "pause", {"resume", "session_end"}, t_end))
    marked = _in_intervals(tf, _intervals(ev, "operator_mark_on", {"operator_mark_off", "session_end"}, t_end))

    out["attention_ok"] = pd.array([probe_ok.get(k) if k else None for k in trial_keys], dtype="boolean")
    out["trial_aborted"] = trial_aborted
    out["paused"] = paused
    out["operator_flag"] = marked
    since = out["t_since_onset_ms"].to_numpy()
    valid = (
        visible & np.isin(phase, list(TARGET_PHASES)) & (since >= settle)
        & ~trial_aborted & ~paused & ~marked
    )
    out["label_valid"] = valid

    # -- off-screen looks and instructed AOIs -------------------------------------------
    away = (phase == "look_away") & (since >= OFFSCREEN_SETTLE_MS) & ~paused & ~trial_aborted
    on_screen = pd.array([pd.NA] * n, dtype="boolean")
    on_screen[valid] = True
    on_screen[away] = False
    out["on_screen"] = on_screen
    out["offscreen_direction"] = np.where(away, info, "")

    cue_onset: dict[tuple[int, ...], float] = {}
    for b, t, p, i, tm in zip(sb, stt, sphase, sinfo, ts, strict=True):
        k = _key(b, t)
        if k and p == "aoi" and i and k not in cue_onset:
            cue_onset[k] = tm
    cue_t = np.array([cue_onset.get(k, np.nan) if k else np.nan for k in trial_keys])
    aoi_ok = (phase == "aoi") & (tf - cue_t >= AOI_SETTLE_MS) & ~paused & ~marked & ~trial_aborted
    out["aoi_instructed"] = np.where(aoi_ok, info, "")

    # -- physical units and camera-frame coordinates ------------------------------------
    ppm = meta.screen.px_per_mm
    out["target_x_mm"] = out["target_x_px"] / ppm
    out["target_y_mm"] = out["target_y_px"] / ppm
    cam = screen_mm_to_camera(out[["target_x_mm", "target_y_mm"]].to_numpy(), meta.camera.offset_mm)
    out["target_cam_x_mm"] = cam[:, 0]
    out["target_cam_y_mm"] = cam[:, 1]
    out["target_cam_z_mm"] = cam[:, 2]
    out["label_source"] = "target"
    return out
