"""Experiment runner: one command from session folders to a report (stages 1–10).

An experiment (``configs/experiments/*.yaml``) names the sessions, the measurement settings,
the reference and the prediction variants::

    name: recorded_sessions
    sessions: [data/raw]                      # folders of sessions, or session folders
    settings: configs/metrics/demonstration.yaml
    reference: {type: displayed_target}       # | {type: human_coding, file: annotations.csv}
                                              # | {type: file, file: reference_trace.csv}
    predictions:
      - {model: landmark_ridge}               # personal calibration on the calibration block
      - {model: landmark_ridge, filter: {name: median, window_ms: 100}}
      - {model: landmark_ridge, mode: population, calibration: offset}   # leave-one-person-out
      - {trace: prediction_trace.csv}         # a saved trace inside each session folder

Per session: validate (rejects malformed folders) → data checks → reference → predictions
(raw, then any filter or calibration as a separately named variant; model outputs are cached
per (session, variant spec, input hashes)) → spatial and behavioural measures → comparisons.
Everything lands in ``runs/<name>/`` with a manifest of code, inputs, settings and environment.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

import pogbench.models.adapters  # noqa: F401  (registers the model adapters)
from pogbench.analysis.compare import COMPARISON_COLUMNS, compare_measures, summarize
from pogbench.analysis.slices import slice_summary
from pogbench.analysis.stats import bootstrap_ci
from pogbench.calibration import calibrate
from pogbench.config import PACKAGE_DIR, Paths
from pogbench.contracts import SCHEMA_VERSION
from pogbench.contracts.results import MEASUREMENT_COLUMNS
from pogbench.contracts.trace import TraceInfo, read_trace, write_trace
from pogbench.data.derived import load_derived
from pogbench.data.sessions import load_session
from pogbench.data.splits import lopo_folds
from pogbench.events import trials_from_session
from pogbench.filters import apply_filter
from pogbench.groundtruth import from_annotations, from_labels, from_trace_file, read_annotations
from pogbench.manifest import sha256_file, sha256_json
from pogbench.metrics.cv import spatial_measures
from pogbench.metrics.direction import (
    PREDICTED_CLASSES,
    REFERENCE_CLASSES,
    add_counts,
    direction_measures,
    stats_from_counts,
)
from pogbench.metrics.psycho import OK, UNAVAILABLE, measure_trial
from pogbench.metrics.settings import MeasureSettings, load_settings
from pogbench.models import MODELS
from pogbench.models.base import SessionInputs
from pogbench.models.train import load_artifact, train_landmark_ridge
from pogbench.validate import find_sessions, validate_session

EXPERIMENT_KEYS = {"name", "description", "sessions", "settings", "reference", "predictions", "validate"}
CONFUSION_COLUMNS = ["participant", "session", "prediction", "reference_class", "predicted_class", "count"]
DIRECTION_METRICS = [("direction_accuracy", "accuracy", "fraction"),
                     ("direction_accuracy_predicted", "accuracy_predicted", "fraction"),
                     ("direction_kappa", "kappa", "kappa"),
                     ("direction_no_prediction", "no_prediction_rate", "fraction")]


@dataclass
class Experiment:
    name: str
    sessions: list[Path]
    settings: Path | None = None
    reference: dict[str, Any] = field(default_factory=lambda: {"type": "displayed_target"})
    predictions: list[dict[str, Any]] = field(default_factory=lambda: [{"model": "landmark_ridge"}])
    validate: bool = True
    description: str = ""
    source: Path | None = None


def load_experiment(path: Path, repo: Path) -> Experiment:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - EXPERIMENT_KEYS
    if unknown:
        raise ValueError(f"{Path(path).name}: unknown keys {sorted(unknown)}")
    if not raw.get("sessions"):
        raise ValueError(f"{Path(path).name}: list at least one session folder under 'sessions'")

    def resolve(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else repo / q

    predictions = raw.get("predictions") or [{"model": "landmark_ridge"}]
    for spec in predictions:
        if spec.get("artifact"):
            spec["artifact"] = str(resolve(spec["artifact"]))
    return Experiment(
        name=str(raw.get("name") or Path(path).stem),
        sessions=[resolve(s) for s in raw["sessions"]],
        settings=resolve(raw["settings"]) if raw.get("settings") else None,
        reference=raw.get("reference") or {"type": "displayed_target"},
        predictions=predictions,
        validate=bool(raw.get("validate", True)),
        description=str(raw.get("description") or ""),
        source=Path(path),
    )


def variant_name(spec: dict[str, Any]) -> str:
    if spec.get("name"):
        return str(spec["name"])
    base = f"trace:{Path(spec['trace']).stem}" if "trace" in spec else str(spec["model"])
    if spec.get("mode") == "population":
        base += "[population]"
    if spec.get("params"):
        base += "(" + ",".join(f"{k}={v}" for k, v in sorted(spec["params"].items())) + ")"
    if spec.get("filter"):
        f = dict(spec["filter"])
        base += f"+{f.pop('name')}" + "".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in f.values())
    if spec.get("calibration"):
        base += f"+calibrated:{spec['calibration']}"
    return base


# -- data checks ---------------------------------------------------------------------------


def data_checks(inp: SessionInputs, validator_warnings: list[str], needs_derived: bool = True) -> list[str]:
    """Warnings the pipeline adds on top of the validator's, each with what it limits."""
    s, d = inp.session, inp.derived
    out = [f"validator: {w}" for w in validator_warnings]
    if d is None:
        if needs_derived:
            out.append("not annotated (run `pogbench annotate`): no labels, landmarks or model predictions")
    else:
        flashes = d.sync.get("flashes", [])
        missed = [f for f in flashes if f.get("latency_ms") is None]
        if flashes and missed:
            contrast = ", ".join(f"{f['contrast']:.1f}" for f in missed if f.get("contrast") is not None)
            out.append(f"sync flash not detected in {len(missed)}/{len(flashes)} flashes (contrast {contrast}); "
                       "display latency assumed 0 ms, so timing claims carry an unknown display delay")
        intr = (d.annotate.get("intrinsics") or {}).get("source")
        if intr == "fov_prior":
            out.append("camera intrinsics are a field-of-view guess (fov_prior): angular errors and "
                       "normalized crops are approximate; screen-px errors are not affected")
    if s.meta.schema_version != SCHEMA_VERSION:
        out.append(f"recorded with contract {s.meta.schema_version} (current {SCHEMA_VERSION}): 1.0 sessions have "
                   "pursuit and L/R-probe trials that 1.1 replaced with static dots; re-record for results "
                   "comparable with new sessions")
    src = s.meta.capture.timestamp_source
    if src != "rvfc_captureTime":
        out.append(f"frame timestamps fell back to {src!r} (not camera capture times)")
    raw_order = pd.read_csv(s.root / "frames.csv", usecols=["frame_idx"])["frame_idx"] if (s.root / "frames.csv").is_file() else None
    if raw_order is not None and len(raw_order) > 1 and not raw_order.is_monotonic_increasing:
        out.append("frames.csv rows are not in frame order (loaders sort them; naive readers will not)")
    return out


def possible_duplicates(inputs: list[SessionInputs]) -> list[str]:
    """Different participant ids that look like one person (same device and operator, close in
    time, same distance and iris size) — a participant split would leak them."""
    out = []
    for i, a in enumerate(inputs):
        for b in inputs[i + 1:]:
            ma, mb = a.session.meta, b.session.meta
            if ma.participant.participant_id == mb.participant.participant_id:
                continue
            if ma.device_id != mb.device_id or ma.consent.obtained_by != mb.consent.obtained_by:
                continue
            if abs((ma.created_at - mb.created_at).total_seconds()) > 2 * 3600:
                continue
            pa, pb = ma.precheck, mb.precheck
            if not (pa and pb and pa.distance_mm and pb.distance_mm and pa.iris_px and pb.iris_px):
                continue
            close = abs(pa.distance_mm - pb.distance_mm) / max(pa.distance_mm, pb.distance_mm) < 0.05 and \
                abs(pa.iris_px - pb.iris_px) / max(pa.iris_px, pb.iris_px) < 0.05
            if close:
                out.append(f"{ma.participant.participant_id} and {mb.participant.participant_id} may be the same "
                           f"person (same device and operator, {abs((ma.created_at - mb.created_at).total_seconds()) / 60:.0f} "
                           f"min apart, distance {pa.distance_mm:.0f} vs {pb.distance_mm:.0f} mm, iris "
                           f"{pa.iris_px:.1f} vs {pb.iris_px:.1f} px); a participant split would leak them")
    return out


# -- reference and predictions --------------------------------------------------------------


def build_reference(spec: dict[str, Any], inp: SessionInputs) -> str:
    """Fill ``inp.reference``; returns the reason it is unavailable (empty = built)."""
    kind = spec.get("type", "displayed_target")
    s, d = inp.session, inp.derived
    if kind == "displayed_target":
        if d is None:
            return "displayed-target reference needs labels.parquet (run `pogbench annotate`)"
        inp.reference, inp.reference_info = from_labels(d.labels, s.session_id, s.participant_id)
    elif kind == "human_coding":
        path = s.root / spec.get("file", "annotations.csv")
        if not path.is_file():
            return f"no hand coding for this session ({path.name} not found)"
        times = d.labels["t_ms"].to_numpy() if d is not None else s.frames["t_ms"].to_numpy()
        inp.reference, inp.reference_info = from_annotations(read_annotations(path), times, s.session_id,
                                                             s.participant_id, spec.get("coder"))
    elif kind == "file":
        inp.reference, inp.reference_info = from_trace_file(s.root / spec["file"])
    else:
        raise ValueError(f"unknown reference type {kind!r}")
    return ""


@lru_cache(maxsize=1)
def code_sha256() -> str:
    """One hash of every source file in the package: any code change invalidates cached outputs."""
    h = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        h.update(path.relative_to(PACKAGE_DIR).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def _cache_key(spec: dict[str, Any], inp: SessionInputs, model: Any) -> str:
    parts: dict[str, Any] = {"session": inp.session.session_id, "spec": spec, "code": code_sha256(),
                             "model": getattr(model, "name", ""), "version": getattr(model, "version", "")}
    if inp.derived is not None:
        parts["labels"] = sha256_file(inp.derived.labels_path)
    if spec.get("model") in {"noisy_oracle"} and inp.reference is not None:
        parts["reference"] = hashlib.sha256(pd.util.hash_pandas_object(inp.reference, index=False).values.tobytes()).hexdigest()
    return sha256_json(parts)[:16]


def build_prediction(spec: dict[str, Any], inp: SessionInputs, cache: Path | None,
                     population: dict[str, Any] | None = None) -> tuple[pd.DataFrame | None, TraceInfo | None, str]:
    """(trace, info, reason). Raw model output first, then filter, then calibration."""
    s = inp.session
    if "trace" in spec:
        trace, info = read_trace(s.root / spec["trace"])
        if info.kind != "prediction":
            raise ValueError(f"{spec['trace']} is a {info.kind} trace, not a prediction")
    else:
        params = dict(spec.get("params") or {})
        if spec.get("artifact"):
            art = load_artifact(Path(spec["artifact"]))
            params.update(population=art["params"]["population"], trained_on=art["trained_on"])
        elif spec.get("mode") == "population":
            if population is None:
                return None, None, "no population model for this participant (needs ≥ 2 participants)"
            params.update(population=population["params"]["population"], trained_on=population["trained_on"])
        model = MODELS.get(spec["model"])(**params)
        key = _cache_key(spec, inp, model) if cache is not None else ""
        hit = cache / s.session_id / f"{key}.parquet" if cache is not None else None
        if hit is not None and hit.is_file() and (hit.with_name(f"{key}.done")).is_file():
            trace, info = read_trace(hit)
        else:
            pred = model.predict_session(inp)
            if pred.unavailable:
                return None, None, pred.unavailable
            trace, info = pred.trace, pred.info
            assert trace is not None and info is not None
            if hit is not None:
                write_trace(hit, trace, info)
                hit.with_name(f"{key}.done").write_text("ok\n", encoding="utf-8")
    if spec.get("filter"):
        f = dict(spec["filter"])
        trace = apply_filter(trace, f.pop("name"), **f)
    if spec.get("calibration"):
        if inp.derived is None:
            return None, None, "calibration needs labels.parquet (run `pogbench annotate`)"
        trace, details = calibrate(trace, inp.derived.labels, spec["calibration"])
        if trace is None:
            return None, None, f"calibration not possible: {details['reason']}"
        info = info.model_copy(update={"calibration": details, "trained_on": sorted(set(info.trained_on) | {s.participant_id})})
    info = info.model_copy(update={"variant": variant_name(spec)})
    return trace, info, ""


# -- the run --------------------------------------------------------------------------------


def run_experiment(exp: Experiment, paths: Paths, out: Path | None = None, use_cache: bool = True) -> Path:
    from pogbench.report.build import write_run

    settings: MeasureSettings = load_settings(exp.settings)
    runs = paths.repo / "runs"
    run_dir = Path(out) if out else runs / exp.name
    cache = runs / "_cache" if use_cache else None
    tmp_dir = run_dir.with_name(run_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    session_dirs = find_sessions(exp.sessions)
    if not session_dirs:
        raise ValueError(f"no session folders found in {[str(p) for p in exp.sessions]}")

    sessions_rows: list[dict[str, Any]] = []
    inputs: list[SessionInputs] = []
    notes: dict[str, list[str]] = {}
    for root in session_dirs:
        report = validate_session(root, write=False) if exp.validate else None
        if report is not None and not report.ok:
            sessions_rows.append({"session": root.name, "status": "rejected", "errors": report.errors})
            continue
        session = load_session(root)
        inp = SessionInputs(session=session, derived=load_derived(paths.derived, session.session_id))
        needs = (exp.reference.get("type", "displayed_target") == "displayed_target"
                 or any("model" in p for p in exp.predictions))
        notes[session.session_id] = data_checks(inp, report.warnings if report else [], needs)
        if not exp.validate:
            notes[session.session_id].insert(0, "recording validation skipped (trace-level example, no frames)")
        ref_reason = build_reference(exp.reference, inp)
        if ref_reason:
            notes[session.session_id].append(f"reference unavailable: {ref_reason}")
        inputs.append(inp)
        m = session.meta
        sessions_rows.append({
            "session": session.session_id, "participant": session.participant_id, "status": "accepted",
            "protocol": m.protocol.name, "frames": m.stats.n_frames, "effective_fps": m.stats.effective_fps,
            "timestamp_source": m.capture.timestamp_source, "device": m.device_id,
            "vision_correction": m.participant.vision_correction, "lighting": m.environment.lighting,
            "annotated": inp.derived is not None,
            "reference": inp.reference_info.reference_type if inp.reference_info else None,
        })
    run_warnings = possible_duplicates(inputs)

    # population models: leave-one-participant-out over the accepted sessions
    population: dict[str, dict[str, Any]] = {}
    for spec in exp.predictions:
        if spec.get("mode") == "population":
            people = sorted({i.session.participant_id for i in inputs})
            for fold in lopo_folds(people) if len(people) >= 2 else []:
                try:
                    population[fold["test"]] = train_landmark_ridge(inputs, fold["train"], float(spec.get("ridge", 1.0)))
                except ValueError as exc:
                    run_warnings.append(f"population model for held-out {fold['test']}: {exc}")
            break

    measurements: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    confusions: list[dict[str, Any]] = []
    directions: dict[str, list[dict[str, Any]]] = {}
    predictions_meta: list[dict[str, Any]] = []
    plot_data: dict[str, Any] = {}
    for inp in inputs:
        s = inp.session
        base = {"participant": s.participant_id, "session": s.session_id}
        ref, ref_info = inp.reference, inp.reference_info
        W, H = s.meta.screen.width_css, s.meta.screen.height_css
        trials = trials_from_session(s, settings.anchor_event)
        if not trials:
            notes[s.session_id].append(f"behavioural measures unavailable: no AOI trials in this session "
                                       f"(protocol {s.meta.protocol.name})")
        over = [t.anchor_ms + settings.window_ms[1] - t.t_end_ms for t in trials
                if t.anchor_ms is not None and np.isfinite(t.t_end_ms)]
        if over and max(over) > 50:
            notes[s.session_id].append(
                f"the analysis window (anchor + {settings.window_ms[1]:g} ms) runs up to {max(over):.0f} ms past the "
                f"end of {sum(o > 50 for o in over)}/{len(over)} AOI trials; that time counts as missing data")
        variants: dict[str, tuple[pd.DataFrame, TraceInfo]] = {}
        for spec in exp.predictions:
            name = variant_name(spec)
            pop = population.get(s.participant_id) if spec.get("mode") == "population" else None
            trace, info, reason = build_prediction(spec, inp, cache, pop)
            predictions_meta.append({**base, "prediction": name, "available": trace is not None, "reason": reason,
                                     "info": info.model_dump(mode="json") if info else None})
            if trace is None:
                measurements.append({**base, "family": "prediction", "side": name, "trial": "", "metric": "*",
                                     "value": None, "unit": "", "outcome": UNAVAILABLE, "reason": reason, "n": None})
                continue
            variants[name] = (trace, info)
            write_trace(tmp_dir / "predictions" / s.session_id / f"{_safe(name)}.parquet", trace, info)

        # spatial: needs a point-target reference and per-frame labels for scopes and distance
        if ref is not None and inp.derived is not None and ref["x_px"].notna().any():
            dist = (s.meta.precheck.distance_mm if s.meta.precheck and s.meta.precheck.distance_mm else 600.0)
            for name, (trace, _info) in variants.items():
                for r in spatial_measures(ref, trace, inp.derived.labels, s.meta.screen.px_per_mm, dist, settings.spatial):
                    measurements.append({**base, "family": "spatial", "side": name, "trial": r["scope"],
                                         "metric": r["metric"], "value": r["value"], "unit": r["unit"],
                                         "outcome": r["outcome"], "reason": r["reason"], "n": r["n"]})
        # direction: frame-by-frame left / centre / right / off-screen agreement
        if ref is not None:
            labels = inp.derived.labels if inp.derived is not None else None
            for name, (trace, _info) in variants.items():
                d = direction_measures(ref, trace, labels, trials, W, H, settings.spatial.max_pair_dt_ms,
                                       settings.direction.boundary_margin)
                row = {**base, "family": "direction", "side": name, "trial": "evaluation", "n": d["frames"]}
                if d["outcome"] != OK:
                    measurements.append({**row, "metric": "direction_accuracy", "value": None, "unit": "fraction",
                                         "outcome": UNAVAILABLE, "reason": d["reason"]})
                    continue
                for metric, key, unit in DIRECTION_METRICS:
                    v = d[key]
                    measurements.append({**row, "metric": metric, "value": v, "unit": unit,
                                         "outcome": OK if v is not None else UNAVAILABLE,
                                         "reason": "" if v is not None else "too few frames with a prediction"})
                confusions += [{**base, "prediction": name, "reference_class": r, "predicted_class": p, "count": c}
                               for r, cells in d["matrix"].items() for p, c in cells.items()]
                directions.setdefault(name, []).append({**base, "matrix": d["matrix"],
                                                        "claim": ref_info.claim if ref_info else ""})

        plot_data[s.session_id] = {"reference": ref, "labels": inp.derived.labels if inp.derived is not None else None,
                                   "variants": variants, "trials": trials, "screen": (W, H)}

        # behavioural: per AOI trial, the same functions on the reference and on each prediction
        if ref is None or not trials:
            continue
        ref_period = ref_info.nominal_period_ms if ref_info else None
        for trial in trials:
            ref_m = measure_trial(ref, trial, settings, ref_info.reference_type if ref_info else None, W, H, ref_period)
            tb = {**base, "trial": trial.key, "condition": trial.condition}
            measurements += [{**tb, "family": "behavioural", "side": "reference", "metric": m.metric, "value": m.value,
                              "unit": m.unit, "outcome": m.outcome, "reason": m.reason, "n": None} for m in ref_m]
            for name, (trace, info) in variants.items():
                pred_m = measure_trial(trace, trial, settings, None, W, H, info.nominal_period_ms)
                measurements += [{**tb, "family": "behavioural", "side": name, "metric": m.metric, "value": m.value,
                                  "unit": m.unit, "outcome": m.outcome, "reason": m.reason, "n": None} for m in pred_m]
                for row in compare_measures(ref_m, pred_m):
                    comparisons.append({**tb, "prediction": name, "claim": ref_info.claim if ref_info else "", **row})

    comp_df = pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS)
    meas_df = pd.DataFrame(measurements, columns=MEASUREMENT_COLUMNS)
    conf_df = pd.DataFrame(confusions, columns=CONFUSION_COLUMNS)
    summary = {
        "experiment": exp.name, "description": exp.description, "settings": settings.describe(),
        "settings_status": settings.status, "sessions": sessions_rows, "notes": notes, "warnings": run_warnings,
        "predictions": predictions_meta, "behavioural": summarize(comp_df, settings.statistics),
        "spatial": _spatial_summary(meas_df, sessions_rows, settings),
        "direction": _direction_summary(directions, settings),
    }
    return write_run(tmp_dir, run_dir, exp, settings, summary, meas_df, comp_df, conf_df, plot_data, inputs)


def _direction_summary(per_session: dict[str, list[dict[str, Any]]], settings: MeasureSettings) -> dict[str, Any]:
    """Pooled confusion matrix per prediction variant (frames), plus accuracy per participant
    (each person weighted equally) and, with enough people, a bootstrap CI."""
    out: dict[str, Any] = {}
    keep = ("frames", "accuracy", "accuracy_predicted", "kappa", "no_prediction_rate")
    for name, rows in per_session.items():
        pooled: dict[str, dict[str, int]] = {}
        people: dict[str, dict[str, dict[str, int]]] = {}
        for r in rows:
            pooled = add_counts(pooled, r["matrix"])
            people[r["participant"]] = add_counts(people.get(r["participant"], {}), r["matrix"])
        per_person = [a for a in (stats_from_counts(m)["accuracy"] for m in people.values()) if a is not None]
        entry: dict[str, Any] = {
            "classes": {"reference": list(REFERENCE_CLASSES), "predicted": list(PREDICTED_CLASSES)},
            "matrix": pooled, **stats_from_counts(pooled),
            "sessions": [{"session": r["session"], "participant": r["participant"],
                          **{k: v for k, v in stats_from_counts(r["matrix"]).items() if k in keep}} for r in rows],
            "participants": len(people),
            "participant_mean_accuracy": float(np.mean(per_person)) if per_person else None,
            "claims": sorted({r["claim"] for r in rows if r["claim"]}),
        }
        st = settings.statistics
        if len(per_person) >= st.min_participants:
            entry["participant_accuracy_ci95"] = list(bootstrap_ci(per_person, st.bootstrap, st.seed))
        else:
            entry["participant_statistics"] = (f"unavailable: {len(per_person)} participant(s); confidence "
                                               f"intervals need at least {st.min_participants}")
        out[name] = entry
    return out


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_.+[]()=," else "_" for c in name)


def _spatial_summary(meas: pd.DataFrame, sessions: list[dict[str, Any]], settings: MeasureSettings) -> dict[str, Any]:
    if meas.empty or "family" not in meas:
        return {}
    sp = meas[(meas["family"] == "spatial") & (meas["trial"] == "evaluation") & (meas["outcome"] == "ok")]
    out: dict[str, Any] = {}
    attrs = pd.DataFrame([r for r in sessions if r.get("status") == "accepted"])
    for name, part in sp.groupby("side"):
        per = part.pivot_table(index=["participant", "session"], columns="metric", values="value", aggfunc="first")
        entry: dict[str, Any] = {"sessions": int(len(per)), "participants": int(per.index.get_level_values(0).nunique())}
        for metric in ("error_px_median", "error_deg_median", "accuracy_deg", "precision_rms_s2s_deg", "data_loss"):
            if metric in per:
                entry[f"{metric}_median_over_sessions"] = float(np.nanmedian(per[metric]))
        if entry["participants"] < settings.statistics.min_participants:
            entry["participant_statistics"] = (f"unavailable: {entry['participants']} participant(s); confidence "
                                               f"intervals need at least {settings.statistics.min_participants}")
        if "error_deg_median" in per and not attrs.empty:
            flat = per.reset_index().merge(attrs, on=["participant", "session"], how="left")
            entry["slices"] = [r for attr in ("vision_correction", "lighting", "device")
                               for r in slice_summary(flat, attr, "error_deg_median",
                                                      settings.statistics.min_group_participants).to_dict("records")]
        out[name] = entry
    return out
