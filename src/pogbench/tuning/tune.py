"""Stage 5, tuning: try prediction settings on development participants, keep the best by one
metric, and write an experiment that scores the winner once on the locked test participants.

An experiment YAML with a ``tune:`` block (``pogbench tune EXPERIMENT``)::

    tune:
      dev_participants: [P001, PFCRUH]     # used to choose; everyone else is the locked test
      objective: error_deg_median          # one of OBJECTIVES
      base: {model: blazegaze, params: {calibration: none}}
      grid:                                # every combination becomes one candidate
        calibration: [null, offset, affine]
        filter: [null, {name: median, window_ms: 100}]

Rules (docs/PLAN.md: hyperparameters are tuned on dev participants only; the locked test is
scored once):

* Only prediction settings are tuned (``calibration``, ``filter``, ``ridge``, ``mode``,
  ``params.<name>``). The metric definitions in the settings YAML never are: tuning them would
  make the numbers look better without the model getting better.
* The test participants' sessions are never evaluated here, and tuning refuses to run when a dev
  id and a test id may be one person (:func:`pogbench.checks.audits.possible_duplicates`).
* All candidates are prediction variants of one evaluation run on the dev sessions, so the tuning
  folder holds the usual report next to ``tuning.csv``, ``tuning.json`` and ``best.yaml`` (the
  winner, plus the untuned base, on the test sessions only).
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any

import yaml

from pogbench.checks.audits import possible_duplicates
from pogbench.checks.validate import find_sessions
from pogbench.config import Paths
from pogbench.data.sessions import load_session
from pogbench.evaluation.runner import Experiment, check_variant_names, run_experiment, variant_name
from pogbench.models.base import SessionInputs

# objective -> (summary.json section, key, higher is better)
OBJECTIVES: dict[str, tuple[str, str, bool]] = {
    "error_deg_median": ("spatial", "error_deg_median_median_over_sessions", False),
    "error_px_median": ("spatial", "error_px_median_median_over_sessions", False),
    "precision_rms_s2s_deg": ("spatial", "precision_rms_s2s_deg_median_over_sessions", False),
    "data_loss": ("spatial", "data_loss_median_over_sessions", False),
    "direction_kappa": ("direction", "kappa", True),
    "direction_accuracy": ("direction", "participant_mean_accuracy", True),
}
GRID_KEYS = ("calibration", "filter", "ridge", "mode")
TUNE_KEYS = {"dev_participants", "objective", "base", "grid"}


def read_tune_block(tune: dict[str, Any]) -> dict[str, Any]:
    """Check an experiment's ``tune:`` block; returns dev ids, objective, base spec and grid."""
    unknown = set(tune) - TUNE_KEYS
    if unknown:
        raise ValueError(f"tune: unknown keys {sorted(unknown)} (allowed: {sorted(TUNE_KEYS)})")
    dev = [str(p) for p in tune.get("dev_participants") or []]
    if not dev:
        raise ValueError("tune.dev_participants: list the participants used to choose the settings")
    objective = str(tune.get("objective", "error_deg_median"))
    if objective not in OBJECTIVES:
        raise ValueError(f"tune.objective: {objective!r} is not one of {sorted(OBJECTIVES)}")
    base = tune.get("base")
    if not isinstance(base, dict) or not ("model" in base or "trace" in base):
        raise ValueError("tune.base: give the prediction to tune, e.g. {model: blazegaze}")
    grid = tune.get("grid") or {}
    if not isinstance(grid, dict) or not grid:
        raise ValueError("tune.grid: give at least one setting with a list of values to try")
    for key, values in grid.items():
        if key not in GRID_KEYS and not key.startswith("params."):
            raise ValueError(f"tune.grid: {key!r} cannot be tuned. Only prediction settings can "
                             f"({', '.join(GRID_KEYS)} or params.<name>); metric definitions never are")
        if not isinstance(values, list) or not values:
            raise ValueError(f"tune.grid.{key}: give a non-empty list of values")
    return {"dev": dev, "objective": objective, "base": base, "grid": grid}


def candidates(base: dict[str, Any], grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination of the grid applied to ``base`` (``null`` removes a setting), each
    distinct candidate once. Names come from the settings, so a base ``name`` is dropped."""
    keys = list(grid)
    out: dict[str, dict[str, Any]] = {}
    for values in itertools.product(*(grid[k] for k in keys)):
        spec = copy.deepcopy(base)
        spec.pop("name", None)
        for key, value in zip(keys, values, strict=True):
            if key.startswith("params."):
                params = dict(spec.get("params") or {})
                name = key.split(".", 1)[1]
                if value is None:
                    params.pop(name, None)
                else:
                    params[name] = copy.deepcopy(value)
                if params:
                    spec["params"] = params
                else:
                    spec.pop("params", None)
            elif value is None:
                spec.pop(key, None)
            else:
                spec[key] = copy.deepcopy(value)
        out.setdefault(variant_name(spec), spec)
    return list(out.values())


def split_sessions(exp: Experiment, dev: list[str]) -> tuple[list[Path], list[Path], list[str], list[str]]:
    """(dev session folders, test session folders, dev ids, test ids); refuses a split that leaks."""
    roots = find_sessions(exp.sessions)
    if not roots:
        raise ValueError(f"no session folders found in {[str(p) for p in exp.sessions]}")
    sessions = [load_session(r) for r in roots]
    ids = sorted({s.participant_id for s in sessions})
    unknown = sorted(set(dev) - set(ids))
    if unknown:
        raise ValueError(f"tune.dev_participants: {', '.join(unknown)} not found (participants: {', '.join(ids)})")
    test_ids = [p for p in ids if p not in dev]
    if not test_ids:
        raise ValueError("every participant is in tune.dev_participants: keep at least one person out as "
                         "the locked test")
    crossing = [w for a, b, w in possible_duplicates([SessionInputs(session=s) for s in sessions])
                if (a in dev) != (b in dev)]
    if crossing:
        raise ValueError("dev and test may share a person, which would leak: " + "; ".join(crossing)
                         + ". Put both ids on the same side.")
    dev_roots = [r for r, s in zip(roots, sessions, strict=True) if s.participant_id in dev]
    test_roots = [r for r, s in zip(roots, sessions, strict=True) if s.participant_id not in dev]
    return dev_roots, test_roots, sorted(set(dev)), test_ids


def rank(summary: dict[str, Any], specs: list[dict[str, Any]], objective: str) -> list[dict[str, Any]]:
    """Candidates best first by the objective from a run's summary.json; those without a value
    come last, unranked, with the reason."""
    section, key, higher = OBJECTIVES[objective]
    rows = []
    for spec in specs:
        name = variant_name(spec)
        entry = summary.get(section, {}).get(name) or {}
        value = entry.get(key)
        reason = ""
        if value is None:
            why = sorted({p["reason"] for p in summary.get("predictions", [])
                          if p["prediction"] == name and not p["available"] and p["reason"]})
            reason = "; ".join(why) or f"no {objective} for this candidate on the dev sessions"
        sessions = entry.get("sessions")
        rows.append({"candidate": name, "value": value, "reason": reason,
                     "sessions": len(sessions) if isinstance(sessions, list) else sessions,
                     "participants": entry.get("participants"), "spec": spec})
    scored = sorted((r for r in rows if r["value"] is not None), key=lambda r: -r["value"] if higher else r["value"])
    return [{**r, "rank": i} for i, r in enumerate(scored, 1)] + [{**r, "rank": None} for r in rows if r["value"] is None]


def _rel(path: Path, repo: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(repo.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def run_tuning(exp: Experiment, paths: Paths, out: Path | None = None, use_cache: bool = True) -> dict[str, Any]:
    """Evaluate every candidate on the dev sessions, rank them, and write tuning.csv, tuning.json
    and best.yaml into the tuning folder (``runs/<name>-tuning`` by default)."""
    cfg = read_tune_block(exp.tune)
    specs = candidates(cfg["base"], cfg["grid"])
    check_variant_names(specs)
    dev_roots, test_roots, dev_ids, test_ids = split_sessions(exp, cfg["dev"])

    dev_exp = dataclasses.replace(
        exp, name=f"{exp.name}-tuning", sessions=dev_roots, predictions=specs, tune={},
        description=f"Tuning on {', '.join(dev_ids)}: {len(specs)} candidates ranked by {cfg['objective']}.")
    run = run_experiment(dev_exp, paths, Path(out) if out else paths.repo / "runs" / dev_exp.name, use_cache=use_cache)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ranking = rank(summary, specs, cfg["objective"])
    best = ranking[0] if ranking and ranking[0]["value"] is not None else None

    best_yaml = None
    if best is not None:
        base = {k: v for k, v in cfg["base"].items() if k != "name"}
        final: dict[str, Any] = {
            "name": f"{exp.name}-test",
            "description": (f"Locked test ({', '.join(test_ids)}), scored once with the setting chosen on "
                            f"{', '.join(dev_ids)} by {cfg['objective']} (pogbench tune)."),
            "sessions": [_rel(r, paths.repo) for r in test_roots],
            "reference": exp.reference,
            "predictions": [best["spec"]] + ([base] if variant_name(base) != best["candidate"] else []),
        }
        if exp.settings:
            final["settings"] = _rel(exp.settings, paths.repo)
        if not exp.validate:
            final["validate"] = False
        best_yaml = run / "best.yaml"
        best_yaml.write_text(yaml.safe_dump(final, sort_keys=False, allow_unicode=True), encoding="utf-8")

    with (run / "tuning.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "candidate", "objective", "value", "sessions", "participants", "settings", "reason"])
        for r in ranking:
            w.writerow([r["rank"] or "", r["candidate"], cfg["objective"], "" if r["value"] is None else r["value"],
                        r["sessions"] or "", r["participants"] or "", json.dumps(r["spec"], sort_keys=True), r["reason"]])
    record = {
        "experiment": exp.name, "objective": cfg["objective"], "higher_is_better": OBJECTIVES[cfg["objective"]][2],
        "dev_participants": dev_ids, "test_participants": test_ids,
        "dev_sessions": [r.name for r in dev_roots], "test_sessions": [r.name for r in test_roots],
        "base": cfg["base"], "grid": cfg["grid"], "ranking": ranking,
        "best": best["candidate"] if best else None, "best_yaml": _rel(best_yaml, paths.repo) if best_yaml else None,
    }
    (run / "tuning.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return {**record, "run": run, "best_yaml": best_yaml}
