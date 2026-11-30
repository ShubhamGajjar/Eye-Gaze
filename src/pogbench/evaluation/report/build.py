"""Writes ``runs/<id>/``: tables, ``summary.json``, ``report.md``, SVG plots and ``manifest.json``.

Every headline result names its definition and units, the prediction variant, the reference
and the claim it supports, the counts and coverage, exclusions and unavailable analyses with
reasons, and the versions needed to repeat it. Every configuration in the experiment is
listed, not just the best one.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pogbench.config import PACKAGE_DIR
from pogbench.contracts.trace import CLAIMS
from pogbench.evaluation.events import UNKNOWN_STATES, clip, trial_timeline
from pogbench.evaluation.metrics.settings import MeasureSettings
from pogbench.evaluation.report import svg
from pogbench.manifest import build_manifest, sha256_file, write_json_atomic

LIMITS = ("These checks validate the measurement calculator and the pipeline's handling of the "
          "data. Measures against displayed targets show agreement with *intended* looking only; "
          "they are not validated accuracy of a model's estimate of where people actually looked.")


def _clean(obj: Any) -> Any:
    """JSON-safe: NaN/inf → None, numpy scalars → Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.{digits}g}" if abs(float(v)) < 1 else f"{float(v):.{digits + 1}g}"
    return str(v)


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(_fmt(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def _rel(p: Path) -> str:
    """Path relative to the repo when possible, so manifests compare across machines."""
    try:
        return str(Path(p).resolve().relative_to(PACKAGE_DIR.parents[1])).replace("\\", "/")
    except ValueError:
        return str(p)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


# -- plots ----------------------------------------------------------------------------------


def _category(state: str, trial: Any) -> str:
    if state == trial.target:
        return "target"
    if state in trial.distractors:
        return "distractor"
    return "unknown" if state in UNKNOWN_STATES else "other"


def behaviour_svg(session_id: str, data: dict[str, Any], settings: MeasureSettings) -> str | None:
    trials = [t for t in data["trials"] if t.anchor_ms is not None and t.target is not None]
    if not trials or data["reference"] is None:
        return None
    rows = [("reference", data["reference"], None)] + [(n, tr, info.nominal_period_ms) for n, (tr, info) in
                                                        list(data["variants"].items())[:3]]
    W, H = data["screen"]
    w0, w1 = settings.window_ms
    left, width, row_h = 170, 500, 16
    body, y = [], 34
    body += svg.legend(left, 18, [("target", svg.STATE_COLORS["target"]), ("distractor", svg.STATE_COLORS["distractor"]),
                                  ("elsewhere / off screen", svg.STATE_COLORS["other"]), ("unknown", svg.STATE_COLORS["unknown"])])
    for trial in trials:
        a = trial.anchor_ms - 500
        b = trial.anchor_ms + w1 + 500
        scale = width / (b - a)
        body.append(svg.text(10, y + 12, f"{trial.key} ({trial.condition or 'trial'})", color="#5F5E5A"))
        y += 16
        for name, trace, period in rows:
            spans = clip(trial_timeline(trace, trial, W, H, settings.max_sample_gap_ms, period), a, b)
            body.append(svg.text(10, y + 12, name[:24]))
            for s in spans:
                body.append(svg.rect(left + (s.start - a) * scale, y, (s.end - s.start) * scale, row_h - 3,
                                     svg.STATE_COLORS[_category(s.state, trial)], "#888780"))
            y += row_h
        x_anchor = left + 500 * scale
        body.append(svg.line(x_anchor, y - row_h * len(rows) - 2, x_anchor, y, "#2C2C2A"))
        body.append(svg.rect(left + (trial.anchor_ms + w0 - a) * scale, y - row_h * len(rows) - 2,
                             (w1 - w0) * scale, row_h * len(rows) + 2, "none", "#2C2C2A"))
        y += 10
    body.append(svg.text(left, y + 12, "black line = anchor (cue); box = analysis window; 500 ms either side",
                         color="#5F5E5A"))
    return svg.document(700, int(y + 24), body, f"Looking states per trial — {session_id}")


def spatial_svg(session_id: str, data: dict[str, Any]) -> str | None:
    ref, labels = data["reference"], data["labels"]
    if ref is None or labels is None or not data["variants"]:
        return None
    usable = ref[(ref["status"] == "ok") & ref["x_px"].notna()]
    if usable.empty:
        return None
    t0, t1 = float(ref["t_ms"].min()), float(ref["t_ms"].max())
    W, H = data["screen"]
    left, width, panel = 60, 610, 150
    body: list[str] = []
    items = [("target (usable frames)", "#2C2C2A")] + [(n[:28], svg.SERIES[i % len(svg.SERIES)])
                                                       for i, n in enumerate(list(data["variants"])[:3])]
    body += svg.legend(left, 18, items)
    for k, (col, span, label) in enumerate([("x_px", W, "x (CSS px)"), ("y_px", H, "y (CSS px)")]):
        top = 34 + k * (panel + 30)
        body.append(svg.rect(left, top, width, panel, "none", "#B4B2A9"))
        body.append(svg.text(left - 6, top + 10, f"{span:.0f}", anchor="end", color="#5F5E5A"))
        body.append(svg.text(left - 6, top + panel, "0", anchor="end", color="#5F5E5A"))
        body.append(svg.text(left + 4, top + 14, label, color="#5F5E5A"))

        def xy(t: np.ndarray, v: np.ndarray, top: float = top, span: float = span) -> tuple[np.ndarray, np.ndarray]:
            return left + (t - t0) / max(t1 - t0, 1) * width, top + panel - np.clip(v / span, -0.1, 1.1) * panel

        for i, (_name, (trace, _info)) in enumerate(list(data["variants"].items())[:3]):
            ok = trace["status"] == "ok"
            px, py = xy(trace["t_ms"].to_numpy(np.float64), np.where(ok, trace[col], np.nan))
            body += svg.polylines(px, py, svg.SERIES[i % len(svg.SERIES)], 15)
        px, py = xy(usable["t_ms"].to_numpy(np.float64), usable[col].to_numpy(np.float64))
        body += svg.polylines(px, py, "#2C2C2A", 15)
    body.append(svg.text(left, 34 + 2 * (panel + 30), f"session time {t0 / 1000:.1f}–{t1 / 1000:.1f} s; target "
                         "shown only where it is a usable label", color="#5F5E5A"))
    return svg.document(700, 34 + 2 * (panel + 30) + 16, body, f"Target vs prediction — {session_id}")


# -- report -----------------------------------------------------------------------------------


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("_")


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def _direction_section(direction: dict[str, Any], settings: MeasureSettings) -> list[str]:
    if not direction:
        return []
    L = ["## Direction agreement (left / centre / right / off-screen)", "",
         "Every scored frame is classed by which third of the screen the gaze falls in, or off-screen, once for "
         "the reference and once for the prediction. Rows are the reference, columns the prediction; "
         "*no prediction* counts frames the model failed on (blink, lost face, dropped frame), so they are never "
         "silently dropped. Accuracy counts them as wrong; κ is computed on frames with a prediction. "
         f"Boundary margin: {settings.direction.boundary_margin:g} of the screen width (a demonstration choice).", ""]
    for name, d in direction.items():
        refs, preds = d["classes"]["reference"], d["classes"]["predicted"]
        rows = []
        for r in refs:
            cells = d["matrix"].get(r, {})
            rows.append([r, *[cells.get(p, 0) for p in preds], sum(cells.values())])
        totals = [sum(d["matrix"].get(r, {}).get(p, 0) for r in refs) for p in preds]
        rows.append(["**total**", *totals, sum(totals)])
        L += [f"### `{name}`", ""] + _table(["reference ↓ / predicted →", *preds, "total"], rows) + [""]
        recall = ", ".join(f"{c} {_pct(v)}" for c, v in d["recall"].items() if v is not None)
        precision = ", ".join(f"{c} {_pct(v)}" for c, v in d["precision"].items() if v is not None)
        L.append(f"- {d['frames']} frames: directionally correct **{_pct(d['accuracy'])}** "
                 f"({_pct(d['accuracy_predicted'])} of frames with a prediction), no prediction "
                 f"{_pct(d['no_prediction_rate'])}, Cohen's κ {_fmt(d['kappa'])}")
        L.append(f"- recall (per reference class): {recall or '—'}; precision (per predicted class): {precision or '—'}")
        per = "; ".join(f"`{x['session']}` {_pct(x['accuracy'])}" for x in d["sessions"])
        L.append(f"- per session: {per}")
        L.append(f"- {d['participants']} participant(s), mean accuracy {_pct(d['participant_mean_accuracy'])}"
                 + (f" (95% CI {_pct(d['participant_accuracy_ci95'][0])}–{_pct(d['participant_accuracy_ci95'][1])})"
                    if d.get("participant_accuracy_ci95") else f"; {d.get('participant_statistics', '')}"))
        for claim in d.get("claims", []):
            L.append(f"- reference claim: {claim}")
        L.append("")
    return L


def _report(exp: Any, settings: MeasureSettings, summary: dict[str, Any], meas: pd.DataFrame,
            comp: pd.DataFrame, plots: list[str]) -> str:
    L: list[str] = [f"# Pipeline report: {exp.name}", ""]
    if exp.description:
        L += [exp.description.strip(), ""]
    L += ["## Read this first", "", f"- {LIMITS}"]
    claims = sorted({r["reference"] for r in summary["sessions"] if r.get("reference")})
    for c in claims:
        L.append(f"- Reference type `{c}`: {CLAIMS[c]}.")
    L += [f"- Settings status: **{settings.status}** — every threshold below is adjustable, not a project requirement.", ""]

    L += ["## Demonstration choices", ""] + _table(["setting", "value"], [list(r) for r in settings.describe()]) + [""]

    L += ["## Sessions", ""]
    rows = []
    for r in summary["sessions"]:
        if r["status"] == "rejected":
            rows.append([r["session"], "—", "rejected", "—", "—", "—", "; ".join(r["errors"])[:120]])
        else:
            rows.append([r["session"], r["participant"], r["protocol"], r["frames"], r["effective_fps"],
                         r["timestamp_source"], "annotated" if r["annotated"] else "not annotated"])
    L += _table(["session", "participant", "protocol", "frames", "fps", "timestamps", "derived"], rows) + [""]

    L += ["## Data checks", ""]
    for w in summary["warnings"]:
        L.append(f"- **run:** {w}")
    for sid, notes in summary["notes"].items():
        for n in notes:
            L.append(f"- `{sid}`: {n}")
    L.append("")

    L += ["## Prediction variants", ""]
    first: dict[str, dict[str, Any]] = {}
    for p in summary["predictions"]:  # describe each variant from a session where it ran
        if p["prediction"] not in first or (p["available"] and not first[p["prediction"]]["available"]):
            first[p["prediction"]] = p
    for name, p in first.items():
        info = p.get("info") or {}
        spec = p.get("spec") or {}
        model = info.get("model") or {}
        what = model.get("name") or (f"saved trace `{spec['trace']}`" if "trace" in spec else spec.get("model", "?"))
        desc = ", ".join(f"{k}={v}" for k, v in model.items() if k not in ("map", "name"))
        fit = ""
        if spec.get("artifact"):
            fit = (f"; fixed model from `{Path(spec['artifact']).name}`, trained on "
                   f"{', '.join(info.get('trained_on') or []) or 'unknown participants'}")
        elif model.get("mode") == "population":
            fit = "; leave-one-participant-out: each session's map was fitted on the *other* participants"
        elif (info.get("calibration") or {}).get("fit_on"):
            fit = f"; fitted on {info['calibration']['fit_on']}"
        notes = f"; {'; '.join(info.get('notes', []))}" if info.get("notes") else ""
        if not p["available"]:
            notes = "; unavailable in every session (reasons below)"
        L.append(f"- `{name}` — {what} ({desc or 'no parameters'}){fit}{notes}")
    for p in summary["predictions"]:
        if not p["available"]:
            L.append(f"  - unavailable for `{p['session']}`: {p['reason']}")
    L.append("")

    sp = meas[meas["family"] == "spatial"] if not meas.empty and "family" in meas else pd.DataFrame()
    if not sp.empty:
        kinds = sorted({r.get("reference") for r in summary["sessions"] if r.get("reference")})
        against = ("displayed targets in settled windows" if kinds == ["displayed_target"]
                   else ", ".join(k.replace("_", " ") for k in kinds) or "the reference")
        L += [f"## Spatial accuracy (against {against})", "",
              "Scored on usable target frames outside the calibration block. *Calibration fit* is the in-sample "
              "error on the frames a personal calibration was fitted on — it is not a test. Precision is RMS "
              "sample-to-sample during fixations. Lag > 0 means the prediction runs behind the target: *pursuit "
              "lag* exists only for contract 1.0 sessions with a moving dot; *dot-onset lag* is how long after each "
              "dot jump the prediction arrives (it includes the person's own saccade latency).", ""]
        rows = []
        for (session, side), part in sp.groupby(["session", "side"], sort=True):
            by = {scope: dict(zip(g["metric"], g["value"], strict=False)) for scope, g in part.groupby("trial")}
            ev, cal = by.get("evaluation", {}), by.get("calibration (in-sample fit)", {})
            pur, ons = by.get("pursuit", {}), by.get("dot onsets", {})
            bad = part[(part["trial"] == "evaluation") & (part["outcome"] != "ok")]
            if bad.shape[0] and not ev.get("frames"):
                rows.append([session, side, *["—"] * 8, "; ".join(bad["reason"].unique())])
                continue
            rows.append([session, side, ev.get("frames"), ev.get("data_loss"), ev.get("error_px_median"),
                         ev.get("error_deg_median"), ev.get("precision_rms_s2s_deg"),
                         pur.get("lag_ms"), ons.get("onset_lag_ms"), cal.get("error_deg_median"), ""])
            blocks = [k for k in by if k.startswith("block:")]
            if len(blocks) > 1:
                for b in sorted(blocks):
                    v = by[b]
                    rows.append([session, f"  {b}", v.get("frames"), v.get("data_loss"), v.get("error_px_median"),
                                 v.get("error_deg_median"), v.get("precision_rms_s2s_deg"), "", "", "", ""])
        L += _table(["session", "prediction", "frames", "data loss", "median px", "median deg", "precision deg",
                     "pursuit lag ms", "dot-onset lag ms", "calibration fit deg", "note"], rows) + [""]
        for name, s in summary["spatial"].items():
            line = (f"- `{name}`: median over sessions {_fmt(s.get('error_deg_median_median_over_sessions'))}° "
                    f"({_fmt(s.get('error_px_median_median_over_sessions'))} px), data loss "
                    f"{_fmt(s.get('data_loss_median_over_sessions'))}, {s['participants']} participant(s)")
            if name.startswith("geometry_check"):
                worst, loss = s.get("error_px_median_max_over_sessions"), s.get("data_loss_max_over_sessions")
                annotated = sum(1 for r in summary["sessions"] if r.get("status") == "accepted" and r.get("annotated"))
                ok = (worst is not None and worst < 0.5 and loss is not None and loss < 0.01
                      and s.get("sessions", 0) >= annotated)
                line += (" — **pass** in every session: landmarks, rotations, gaze labels and screen mapping agree"
                         if ok else f" — **fail** (worst session {_fmt(worst)} px, data loss {_fmt(loss)}): the "
                         "dataset's geometry does not round-trip; check intrinsics, rotations and labels")
            L.append(line)
        notes = sorted({s.get("participant_statistics", "") for s in summary["spatial"].values()} - {""})
        L += [f"- {n}" for n in notes]
        slices = next((s.get("slices") for s in summary["spatial"].values() if s.get("slices")), [])
        if slices:
            small = [sl for sl in slices if sl["warning"]]
            groups = ", ".join(sorted({sl["attribute"] for sl in slices}))
            if len(small) == len(slices):
                L.append(f"- Subgroup slices ({groups}): every group has fewer than "
                         f"{settings.statistics.min_group_participants} participants, so no subgroup comparison is possible yet.")
            else:
                for sl in slices:
                    L.append(f"  - {sl['attribute']}={sl['group']}: {sl['participants']} participant(s), mean "
                             f"{_fmt(sl['mean'])}°" + (f" — {sl['warning']}" if sl["warning"] else ""))
        L.append("")

    L += _direction_section(summary.get("direction", {}), settings)

    L += ["## Behavioural measures (AOI trials)", ""]
    beh = meas[meas["family"] == "behavioural"] if not meas.empty and "family" in meas else pd.DataFrame()
    if beh.empty:
        L += ["No AOI trials were measured in this run; see the data checks for the reason per session.", ""]
    else:
        for (session, trial), part in beh.groupby(["session", "trial"], sort=True):
            L += [f"### `{session}` {trial}", ""]
            sides = list(dict.fromkeys(part["side"]))
            rows = []
            for metric in dict.fromkeys(part["metric"]):
                row = [metric]
                for side in sides:
                    m = part[(part["side"] == side) & (part["metric"] == metric)].iloc[0]
                    row.append(_fmt(m["value"]) if m["outcome"] == "ok" else f"{m['outcome']}: {m['reason']}")
                rows.append(row)
            L += _table(["metric", *sides], rows) + [""]
    if not comp.empty:
        L += ["### Comparison summary", "",
              "Error = prediction − reference, on trials where both sides are `ok`. Bias and MAE weight each "
              "participant equally: trials are averaged within a person first.", ""]
        rows = []
        for s in summary["behavioural"]:
            outcomes = ", ".join(f"{k} {v}" for k, v in s["outcomes"].items())
            rows.append([s["prediction"], s["metric"], s["compared"], s["trials"], s.get("participants", ""),
                         _fmt(s["bias"]), _fmt(s["mae"]), outcomes])
        L += _table(["prediction", "metric", "compared", "trials", "participants", "bias", "MAE", "outcomes"], rows) + [""]
        stats_notes = {s["prediction"]: s["participant_statistics"] for s in summary["behavioural"]
                       if s.get("participant_statistics")}
        L += [f"- `{p}`: {n}" for p, n in sorted(stats_notes.items())] + [""]

    if plots:
        L += ["## Plots", ""] + [f"![{p}](plots/{p})" for p in plots] + [""]
    L += ["## Files", "", "- `measurements.csv` — every measure, both sides, with outcome and reason",
          "- `comparisons.csv` — paired behavioural measures",
          "- `confusion.csv` — direction confusion counts per session and prediction",
          "- `summary.json` — this report as data",
          "- `predictions/` — every prediction trace with its sidecar", "- `manifest.json` — code, inputs, settings, environment", ""]
    return "\n".join(L)


def write_run(tmp: Path, final: Path, exp: Any, settings: MeasureSettings, summary: dict[str, Any],
              meas: pd.DataFrame, comp: pd.DataFrame, conf: pd.DataFrame, plot_data: dict[str, Any],
              inputs: list[Any]) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "plots").mkdir(exist_ok=True)
    _write_csv(tmp / "measurements.csv", meas)
    _write_csv(tmp / "comparisons.csv", comp)
    _write_csv(tmp / "confusion.csv", conf)
    write_json_atomic(tmp / "summary.json", _clean(summary))
    plots = []
    for name, d in summary.get("direction", {}).items():
        file = f"direction_{_slug(name)}.svg"
        (tmp / "plots" / file).write_text(svg.confusion(d["matrix"], d["classes"]["reference"], d["classes"]["predicted"],
                                                        f"Direction agreement — {name}"), encoding="utf-8")
        plots.append(file)
    for sid, data in plot_data.items():
        for kind, doc in (("behaviour", behaviour_svg(sid, data, settings)), ("spatial", spatial_svg(sid, data))):
            if doc:
                name = f"{sid}_{kind}.svg"
                (tmp / "plots" / name).write_text(doc, encoding="utf-8")
                plots.append(name)
    (tmp / "report.md").write_text(_report(exp, settings, summary, meas, comp, plots), encoding="utf-8")

    from pogbench.evaluation.runner import code_sha256

    code_files = len(list(PACKAGE_DIR.rglob("*.py")))
    input_files = []
    for inp in inputs:
        for name in ("meta.json", "schedule.json", "events.csv", "stimulus.csv", "aois.json", "frames.csv",
                     "annotations.csv"):
            p = inp.session.root / name
            if p.is_file():
                input_files.append(p)
        if inp.derived is not None:  # everything a model or a data check reads from `annotate`
            for name in ("labels.parquet", "landmarks.npy", "normalizing_rotation.npy", "annotate.json", "sync.json"):
                if (inp.derived.root / name).is_file():
                    input_files.append(inp.derived.root / name)
        for spec in exp.predictions + [exp.reference]:
            for key in ("trace", "file"):
                if key in spec and (inp.session.root / spec[key]).is_file():
                    input_files.append(inp.session.root / spec[key])
    for spec in exp.predictions:  # trained model artifacts
        if spec.get("artifact") and Path(spec["artifact"]).is_file():
            input_files.append(Path(spec["artifact"]))
    outputs = sorted(p for p in tmp.rglob("*") if p.is_file())
    manifest = build_manifest(
        # repo-relative POSIX paths (as for the inputs), so manifests compare across machines
        experiment={"name": exp.name, "file": _rel(exp.source) if exp.source else None,
                    "sha256": sha256_file(exp.source) if exp.source and exp.source.is_file() else None},
        settings={"file": _rel(Path(settings.source_file)) if settings.source_file else None,
                  "sha256": sha256_file(Path(settings.source_file)) if settings.source_file else None},
        code={"package_sha256": code_sha256(), "files": code_files},
        inputs={_rel(p): sha256_file(p) for p in dict.fromkeys(input_files)},
        outputs={str(p.relative_to(tmp)).replace("\\", "/"): sha256_file(p) for p in outputs},
    )
    write_json_atomic(tmp / "manifest.json", _clean(manifest))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    return final
