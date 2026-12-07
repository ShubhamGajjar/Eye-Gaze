"""Evaluation metrics for one session, shown in the viewer: the pipeline's own code, not a copy.

The viewer's estimated gaze is one of the pipeline's prediction variants (``ESTIMATORS``), built
with the runner's own ``build_prediction`` — by default BlazeGaze with an offset calibration when
the session has BlazeGaze features (``eyegaze blazegaze``), else the ``landmark_ridge`` baseline.
It is scored against the displayed dots with ``metrics/cv.py`` (error, bias, precision, data loss,
dot-onset lag), ``metrics/direction.py`` (left / centre / right agreement, Cohen's κ; and the same
on a 3 × 3 grid of tiles, ``tiles`` — viewer only for now, not yet a row in the report) and
``metrics/psycho.py`` (looking-time measures per picture trial, and per dot on every recording:
``dot_measures``), with the demonstration settings in
``configs/metrics/demonstration.yaml`` — the same numbers as that variant's rows in
``eyegaze evaluate`` (``configs/experiments/recorded_sessions.yaml`` lists the same specs).

Per-frame ``score_*`` columns show what each frame contributes, so a session number can be traced
back to the frames behind it. Statistics across people (ICC, Bland–Altman, confidence intervals)
need several participants and stay in the pipeline report.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eyegaze.contracts.tables import TARGET_PHASES
from eyegaze.data.derived import Derived
from eyegaze.data.sessions import Session
from eyegaze.evaluation.analysis.compare import compare_measures
from eyegaze.evaluation.events import (
    dot_trials_from_session,
    known_time,
    sample_states,
    trial_timeline,
    trials_from_session,
)
from eyegaze.evaluation.groundtruth import from_labels
from eyegaze.evaluation.metrics.cv import spatial_measures
from eyegaze.evaluation.metrics.direction import (
    NO_PREDICTION,
    classify_trace,
    direction_measures,
    near_boundary,
)
from eyegaze.evaluation.metrics.psycho import OK, measure_trial
from eyegaze.evaluation.metrics.settings import MeasureSettings
from eyegaze.evaluation.runner import build_prediction
from eyegaze.models.base import SessionInputs
from eyegaze.models.blazegaze.features import FEATURES_FILE

SCORED = "scored"
# id → (label, pipeline prediction spec). The first available one in this order is the default.
ESTIMATORS: dict[str, tuple[str, dict[str, Any]]] = {
    "blazegaze_offset": ("BlazeGaze + offset calibration",
                         {"model": "blazegaze", "params": {"calibration": "none"}, "calibration": "offset"}),
    "blazegaze_affine": ("BlazeGaze + affine calibration", {"model": "blazegaze"}),
    "blazegaze_raw": ("BlazeGaze, uncalibrated", {"model": "blazegaze", "params": {"calibration": "none"}}),
    "landmark_ridge": ("Landmark ridge (iris and head position)", {"model": "landmark_ridge"}),
}
SHORT_LABELS = {"blazegaze_offset": "BlazeGaze + offset", "blazegaze_affine": "BlazeGaze + affine",
                "blazegaze_raw": "BlazeGaze, uncalibrated", "landmark_ridge": "Landmark ridge"}


def available_estimators(derived_dir: Path) -> list[str]:
    """Estimators this session can show: BlazeGaze needs its features, everything needs annotate."""
    if not (Path(derived_dir) / "labels.parquet").is_file():
        return []
    has_bg = (Path(derived_dir) / FEATURES_FILE).is_file()
    return [k for k, (_, spec) in ESTIMATORS.items() if spec["model"] != "blazegaze" or has_bg]
CALIBRATION_NOTE = "calibration dot: used to fit the estimate, not scored"


def clean(v: Any) -> Any:
    """JSON-safe copy: numpy scalars → Python, NaN/inf → None."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [clean(x) for x in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, float | np.floating):
        return float(v) if math.isfinite(v) else None
    return v


def _col(df: pd.DataFrame, name: str, default: Any) -> pd.Series:
    return df[name] if name in df else pd.Series(default, index=df.index)


def frame_notes(labels: pd.DataFrame, ref_ok: np.ndarray, calibration: np.ndarray) -> np.ndarray:
    """Why each frame does or does not count toward the session's metrics, in plain words.
    Later rules win over earlier ones."""
    phase = _col(labels, "phase", "").fillna("").astype(str).to_numpy()
    flag = lambda name: _col(labels, name, False).astype("boolean").fillna(False).to_numpy(bool)  # noqa: E731
    visible, valid = flag("target_visible"), flag("label_valid")
    face, blink = flag("face_found"), flag("blink")
    aoi = _col(labels, "aoi_instructed", "").fillna("").astype(str).to_numpy()

    note = np.full(len(labels), "no dot on screen", dtype=object)
    note[visible] = "a dot that is never scored"
    note[visible & np.isin(phase, list(TARGET_PHASES)) & ~valid] = "eyes still moving to the new dot (settling)"
    note[phase == "head_check"] = "head-position check, never scored"
    note[(phase == "aoi") & (aoi == "")] = "picture trial, before the picture is named"
    note[flag("trial_aborted")] = "trial interrupted by a pause"
    note[flag("paused")] = "paused"
    note[flag("operator_flag")] = "operator marked: not looking"
    labelled = valid | (aoi != "")
    note[labelled & ~face] = "no face found"
    note[labelled & face & blink] = "blink"
    note[ref_ok & calibration] = CALIBRATION_NOTE
    note[ref_ok & ~calibration] = SCORED
    return note


DOT_METRICS = ("dwell_target_ms", "prop_target", "latency_ms", "longest_look_ms", "look_count", "mean_look_ms",
               "shift_count", "coverage")


def dot_measures(session: Session, derived: Derived, trace: pd.DataFrame, settings: MeasureSettings,
                 nominal_period_ms: float | None) -> dict[str, Any]:
    """The looking measures on each dot (``events.dot_trials_from_session``), measured on the
    estimate alone with the pipeline's ``measure_trial``, and their mean over the dots where the
    value is known (trials → one value per session, each dot weighted equally, as the pipeline
    averages trials within a person). A displayed dot says where to look, not where or when the
    eyes went, so there is no reference value to compare with: the numbers describe the estimate,
    read against what following the dots would give (one look and one shift per dot)."""
    meta = session.meta
    dist = pd.to_numeric(_col(derived.labels, "distance_mm", np.nan), errors="coerce")
    distance_mm = float(dist.median()) if dist.notna().any() else (
        meta.precheck.distance_mm if meta.precheck and meta.precheck.distance_mm else 600.0)
    latency = float(derived.sync.get("display_latency_ms_used") or 0.0)
    dots = dot_trials_from_session(session, settings.dot_aoi_radius_deg, distance_mm, latency)
    W, H = meta.screen.width_css, meta.screen.height_css
    rows = []
    for d in dots:
        ms = {m.metric: m for m in measure_trial(trace, d, settings, None, W, H, nominal_period_ms)}
        rows.append({"trial": d.key, "block": d.block, "block_name": d.condition, "t_start_ms": d.t_start_ms,
                     "t_end_ms": d.t_end_ms, "x_px": d.aois[0].cx, "y_px": d.aois[0].cy,
                     "measures": {k: {"value": ms[k].value, "outcome": ms[k].outcome, "reason": ms[k].reason,
                                      "detail": ms[k].detail}
                                  for k in DOT_METRICS if k in ms}})
    summary = {}
    for k in DOT_METRICS:
        vals = [r["measures"][k]["value"] for r in rows if r["measures"].get(k, {}).get("outcome") == OK]
        outcomes: dict[str, int] = {}
        for r in rows:
            o = r["measures"].get(k, {}).get("outcome", "missing")
            outcomes[o] = outcomes.get(o, 0) + 1
        summary[k] = {"mean": float(np.mean(vals)) if vals else None, "n": len(vals), "outcomes": outcomes}
    radius_mm = float(np.tan(np.radians(settings.dot_aoi_radius_deg)) * distance_mm)
    return {"dots": len(rows), "radius_deg": settings.dot_aoi_radius_deg, "radius_mm": radius_mm,
            "distance_mm": distance_mm, "min_look_ms": settings.min_look_ms, "summary": summary, "trials": rows}


def session_metrics(session: Session, derived: Derived | None, settings: MeasureSettings,
                    estimator: str = "landmark_ridge") -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """(per-frame columns keyed by ``frame_idx`` or None, JSON-safe session summary)."""
    if derived is None:
        return None, {"available": False, "reason": "not annotated yet: run `uv run eyegaze annotate` first"}
    label, spec = ESTIMATORS[estimator]
    trace, info, reason, _ = build_prediction(spec, SessionInputs(session=session, derived=derived), None,
                                              max_pair_dt_ms=settings.spatial.max_pair_dt_ms)
    if trace is None or info is None:
        return None, {"available": False, "reason": f"{label} could not run: {reason}"}

    labels = derived.labels.sort_values("t_ms").reset_index(drop=True)
    trace = trace.sort_values("t_ms").reset_index(drop=True)  # one row per labels row, same order
    meta = session.meta
    W, H, ppm = meta.screen.width_css, meta.screen.height_css, meta.screen.px_per_mm
    fallback_mm = meta.precheck.distance_mm if meta.precheck and meta.precheck.distance_mm else 600.0
    ref, ref_info = from_labels(labels, session.session_id, session.participant_id)
    try:
        trials, trials_note = trials_from_session(session, settings.anchor_event), ""
    except ValueError as exc:  # a malformed AOI layout
        trials, trials_note = [], f"looking-time measures unavailable: {exc}"
    if not trials and not trials_note:
        trials_note = (f"No picture (AOI) trials in this session (protocol {meta.protocol.name}); the "
                       "looking measures are given per dot instead.")

    # -- per frame -----------------------------------------------------------------------
    calibration = (_col(labels, "block_role", "").fillna("") == "calibration").to_numpy()
    ref_ok = (ref["status"] == "ok").to_numpy()
    pred_ok = ((trace["status"] == "ok") & trace["x_px"].notna() & trace["y_px"].notna()).to_numpy()
    tx, ty = labels["target_x_px"].to_numpy(np.float64), labels["target_y_px"].to_numpy(np.float64)
    px, py = trace["x_px"].to_numpy(np.float64), trace["y_px"].to_numpy(np.float64)
    both = pred_ok & np.isfinite(tx) & np.isfinite(ty)
    dx, dy = np.where(both, px - tx, np.nan), np.where(both, py - ty, np.nan)
    err_px = np.hypot(dx, dy)
    err_mm = err_px / ppm
    dist = _col(labels, "distance_mm", np.nan).astype(float).fillna(fallback_mm).to_numpy(np.float64)
    classes = {}  # grid → (truth, estimate, match): the dot's third / tile vs the estimate's
    for grid in ("thirds", "tiles"):
        ref_cls = classify_trace(ref, trials, W, H, grid)
        pred_cls = classify_trace(trace, trials, W, H, grid)
        pred_cls = np.where(pd.isna(pred_cls), NO_PREDICTION, pred_cls)
        truth_known = ~pd.isna(ref_cls)
        scored = truth_known & ~calibration
        if settings.direction.boundary_margin > 0:
            scored &= ~near_boundary(tx, ty, W, H, settings.direction.boundary_margin, grid)
        match = np.full(len(labels), None, dtype=object)
        match[scored] = ref_cls[scored] == pred_cls[scored]
        classes[grid] = (np.where(truth_known, ref_cls, None), pred_cls, match)

    frames = pd.DataFrame({
        "frame_idx": labels["frame_idx"].to_numpy(),
        "est_x_norm": px / W, "est_y_norm": py / H,
        "score_counted": ref_ok & ~calibration,
        "score_note": frame_notes(labels, ref_ok, calibration),
        "score_error_mm": err_mm,
        "score_error_deg": np.degrees(np.arctan2(err_mm, dist)),
        "score_error_px": err_px,
        "score_offset_x_px": dx,
        "score_offset_y_px": dy,
        "score_dir_truth": classes["thirds"][0],
        "score_dir_estimate": classes["thirds"][1],
        "score_dir_match": classes["thirds"][2],
        "score_tile_truth": classes["tiles"][0],
        "score_tile_estimate": classes["tiles"][1],
        "score_tile_match": classes["tiles"][2],
    })
    if trials:
        t = labels["t_ms"].to_numpy(np.float64)
        est = np.full(len(labels), None, dtype=object)
        for trial in trials:
            m = (t >= trial.t_start_ms) & (t < trial.t_end_ms)
            if m.any():
                est[m] = sample_states(trace[m], trial.aois, W, H)
        truth = _col(labels, "aoi_instructed", "").fillna("").astype(str).to_numpy()
        frames["score_aoi_truth"] = np.where(truth != "", truth, None)
        frames["score_aoi_estimate"] = est

    # -- session summary (the pipeline's functions) ------------------------------------------
    spatial = spatial_measures(ref, trace, labels, ppm, fallback_mm, settings.spatial)
    direction, tiles = (direction_measures(ref, trace, labels, trials, W, H, settings.spatial.max_pair_dt_ms,
                                           settings.direction.boundary_margin, grid) for grid in ("thirds", "tiles"))
    behavioural = []
    for trial in trials:
        ref_m = measure_trial(ref, trial, settings, "displayed_target", W, H, ref_info.nominal_period_ms)
        known = known_time(trial_timeline(ref, trial, W, H, settings.max_sample_gap_ms, ref_info.nominal_period_ms))
        pred_m = measure_trial(trace, trial, settings, None, W, H, info.nominal_period_ms, scored=known)
        behavioural.append({"trial": trial.key, "block": trial.block, "trial_index": trial.trial,
                            "condition": trial.condition, "target": trial.target,
                            "t_start_ms": trial.t_start_ms, "t_end_ms": trial.t_end_ms,
                            "rows": compare_measures(ref_m, pred_m)})
    dots = dot_measures(session, derived, trace, settings, info.nominal_period_ms)
    model = {k: v for k, v in info.model.items() if k not in ("map", "affine")}
    summary = {
        "available": True, "estimator": estimator,
        "model": {**model, "label": label, "variant": info.variant, "calibration": info.calibration,
                  "calibrated_on": info.calibrated_on, "notes": info.notes},
        "reference": "displayed dots", "claim": ref_info.claim,
        "settings_status": settings.status, "settings": [list(row) for row in settings.describe()],
        "spatial": spatial, "direction": direction, "tiles": tiles,
        "behavioural": behavioural, "trials_note": trials_note, "dots": dots,
    }
    return frames, clean(summary)


# The numbers the Results page puts side by side (all read from ``session_metrics``, never
# recomputed). ``better`` says which way is good; ``pct`` values are fractions shown as %;
# ``short`` heads the summary table's columns.
COMPARE_METRICS: list[dict[str, Any]] = [
    {"id": "error_mm", "short": "Error", "label": "Median error", "unit": "mm", "better": "lower", "digits": 1,
     "help": "Typical distance between the estimate and the dot on scored frames."},
    {"id": "error_deg", "short": "Error (°)", "label": "Median error (degrees)", "unit": "°", "better": "lower", "digits": 2,
     "help": "The same error as a visual angle at the participant's distance."},
    {"id": "tile_accuracy", "short": "Tile", "label": "Correct tile (3 × 3)", "unit": "%", "better": "higher", "digits": 0, "pct": True,
     "help": "Frames where the estimate is in the same ninth of the screen as the dot's centre."},
    {"id": "direction_accuracy", "short": "Third", "label": "Correct third (left · centre · right)", "unit": "%", "better": "higher",
     "digits": 0, "pct": True, "help": "Frames where the estimate is in the same third of the screen as the dot."},
    {"id": "tile_kappa", "short": "Tile κ", "label": "Tile agreement (Cohen's κ)", "unit": "", "better": "higher", "digits": 2,
     "help": "Tile agreement corrected for chance: 1 = perfect, 0 = guessing."},
    {"id": "direction_kappa", "short": "Third κ", "label": "Third agreement (Cohen's κ)", "unit": "", "better": "higher", "digits": 2,
     "help": "Left · centre · right agreement corrected for chance."},
    {"id": "precision_deg", "short": "Jitter", "label": "Precision (jitter)", "unit": "°", "better": "lower", "digits": 2,
     "help": "Frame-to-frame shake of the estimate while the eyes hold still (RMS sample-to-sample)."},
    {"id": "onset_lag_ms", "short": "Onset lag", "label": "Dot-onset lag", "unit": "ms", "better": "lower", "digits": 0,
     "help": "How long after a dot jumps the estimate gets halfway there (includes the person's reaction time)."},
    {"id": "data_loss", "short": "Data loss", "label": "Data loss", "unit": "%", "better": "lower", "digits": 0, "pct": True,
     "help": "Scored frames with no estimate (blink, lost face)."},
]


def headline_values(spatial: list[dict[str, Any]], direction: dict[str, Any], tiles: dict[str, Any]) -> dict[str, Any]:
    """``COMPARE_METRICS`` read from the metric functions' own output (``spatial_measures`` rows and
    ``direction_measures`` for thirds and for tiles), never recomputed. Also used by the Real-Time
    Estimator's dot test (``collect/estimator.py``), so live and Results give the same numbers."""
    sp = {(r["scope"], r["metric"]): r.get("value") for r in spatial}
    return {
        "error_mm": sp.get(("evaluation", "error_mm_median")),
        "error_deg": sp.get(("evaluation", "error_deg_median")),
        "tile_accuracy": tiles.get("accuracy"), "direction_accuracy": direction.get("accuracy"),
        "tile_kappa": tiles.get("kappa"), "direction_kappa": direction.get("kappa"),
        "precision_deg": sp.get(("evaluation", "precision_rms_s2s_deg")),
        "onset_lag_ms": sp.get(("dot onsets", "onset_lag_ms")),
        "data_loss": sp.get(("evaluation", "data_loss")),
    }


def compare_session(session: Session, derived: Derived | None, settings: MeasureSettings) -> dict[str, Any]:
    """Every estimator's headline numbers for one session (``COMPARE_METRICS``), JSON-safe."""
    out: dict[str, Any] = {}
    for est in ESTIMATORS:
        _, m = session_metrics(session, derived, settings, est)
        if not m["available"]:
            out[est] = {"available": False, "reason": m["reason"]}
            continue
        frames = next((r.get("value") for r in m["spatial"] if (r["scope"], r["metric"]) == ("evaluation", "frames")), None)
        out[est] = {"available": True, "variant": m["model"]["variant"], "frames": frames,
                    "values": headline_values(m["spatial"], m["direction"], m["tiles"])}
    return clean(out)

