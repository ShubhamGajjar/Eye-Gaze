"""The worked example: four AOI trials with hand-calculated answers (``examples/metrics_example``).

The session folder uses the recorder's own formats (``meta.json``, ``events.csv`` with
``aoi_layout`` / ``cue_on`` / ``cue_spoken``, ``aois.json``) but has no video: the reference and
the prediction are synthetic 100 ms traces, so every answer can be checked by hand
(docs/metric_spec.md walks through them). Times are on the session clock; each trial lasts
4.5 s with the spoken cue 1.5 s in, as in the recorder's AOI block.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pogbench.collect.protocol import schedule_sha256
from pogbench.contracts import (
    AppInfo,
    CameraInfo,
    CaptureInfo,
    Consent,
    Participant,
    ProtocolRef,
    ScreenInfo,
    SessionMeta,
)
from pogbench.contracts.tables import EVENTS_COLUMNS, FRAMES_COLUMNS, STIMULUS_COLUMNS
from pogbench.contracts.trace import CLAIMS, TraceInfo, write_trace

SESSION_ID = "SYN01_example"
W, H = 1920.0, 1080.0
AOIS = [
    {"id": "ball", "shape": "circle", "color": "#3e8ef7", "word": "ball", "x_norm": 0.25, "y_norm": 0.5,
     "w_norm": 0.3125, "h_norm": 0.5},
    {"id": "star", "shape": "star", "color": "#f5c542", "word": "star", "x_norm": 0.75, "y_norm": 0.5,
     "w_norm": 0.3125, "h_norm": 0.5},
]
POINT = {"ball": (480.0, 540.0), "star": (1440.0, 540.0), "elsewhere": (960.0, 540.0)}
STEP_MS = 100.0

# (trial start, target, reference segments, prediction segments); segments are (start, end, what)
# with what = an AOI id, "elsewhere", "no_face" or "drop" (dropped frames: no samples at all).
TRIALS: list[tuple[float, str, list[tuple[float, float, str]], list[tuple[float, float, str]]]] = [
    (0.0, "star",
     [(0, 2100, "ball"), (2100, 4500, "star")],
     [(0, 2300, "ball"), (2300, 2900, "star"), (2900, 3100, "no_face"), (3100, 4500, "star")]),
    (4500.0, "ball",
     [(4500, 9000, "star")],
     [(4500, 6500, "star"), (6500, 6600, "ball"), (6600, 7200, "star"), (7200, 7300, "elsewhere"), (7300, 9000, "star")]),
    (9000.0, "star",
     [(9000, 11000, "ball"), (11000, 13500, "star")],
     [(9000, 10800, "ball"), (10800, 11500, "no_face"), (11500, 12100, "drop"), (12100, 13500, "star")]),
    (13500.0, "star",
     [(13500, 15800, "ball"), (15800, 18000, "star")],
     [(13500, 15800, "ball"), (15800, 15900, "star"), (15900, 16000, "no_face"), (16000, 16100, "star"),
      (16100, 18000, "ball")]),
]
CUE_AT_MS, TRIAL_MS = 1500.0, 4500.0


def _trace(segments: list[tuple[float, float, str]], source: str) -> pd.DataFrame:
    rows = []
    for start, end, what in segments:
        if what == "drop":
            continue
        for t in np.arange(start, end, STEP_MS):
            x, y = POINT.get(what, (np.nan, np.nan))
            ok = what != "no_face"
            rows.append({"t_ms": float(t), "x_px": x if ok else np.nan, "y_px": y if ok else np.nan,
                         "status": "ok" if ok else "no_face", "confidence": np.nan, "label": "", "source": source})
    return pd.DataFrame(rows)


def _event(t: float, event: str, **kw: Any) -> dict[str, Any]:
    row = {c: "" for c in EVENTS_COLUMNS}
    row.update(t_ms=t, event=event, **{k: v for k, v in kw.items() if k != "data"})
    row["data"] = json.dumps(kw.get("data", {}))
    return row


def build_example(folder: Path) -> Path:
    """(Re)write the example session folder and its two traces. Deterministic."""
    root = Path(folder) / SESSION_ID
    root.mkdir(parents=True, exist_ok=True)
    schedule = {"schema": "pogbench.schedule/1", "protocol": {"name": "metrics_example", "version": 1,
                "profile": "adult", "description": "Worked example: four 2-object AOI trials", "seed": 0},
                "blocks": [{"index": 0, "type": "aoi", "name": "aoi_cued", "trials": []}]}
    meta = SessionMeta(
        session_id=SESSION_ID, status="complete",
        created_at=datetime(2026, 11, 4, 12, 0, tzinfo=UTC), ended_at=datetime(2026, 11, 4, 12, 0, 18, tzinfo=UTC),
        participant=Participant(participant_id="SYN01", age_group="adult", vision_correction="none"),
        consent=Consent(recording=True, share="team_only", obtained_by="example"),
        device_id="example-screen",
        screen=ScreenInfo(width_css=W, height_css=H, device_pixel_ratio=1.0, px_per_mm=4.0,
                          px_per_mm_source="manual", refresh_hz=60.0, fullscreen=True),
        camera=CameraInfo(label="none (synthetic traces)", width=640, height=480, frame_rate=10.0,
                          offset_mm=(W / 4.0 / 2, -6.0), effects_checklist_confirmed=True),
        capture=CaptureInfo(jpeg_quality=0.9, timestamp_source="synthetic", time_origin_epoch_ms=0.0,
                            live_qc=False),
        protocol=ProtocolRef(name="metrics_example", version=1, profile="adult", seed=0,
                             schedule_sha256=schedule_sha256(schedule)),
        app=AppInfo(pogbench_version="0.1.0"),
    )
    (root / "meta.json").write_text(json.dumps(meta.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8",
                                    newline="\n")
    (root / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(columns=FRAMES_COLUMNS).to_csv(root / "frames.csv", index=False, lineterminator="\n")
    pd.DataFrame(columns=STIMULUS_COLUMNS).to_csv(root / "stimulus.csv", index=False, lineterminator="\n")

    events = [_event(0.0, "session_start"), _event(0.0, "block_start", block=0,
                                                   data={"type": "aoi", "name": "aoi_cued", "role": None})]
    layout = []
    for k, (start, target, _ref, _pred) in enumerate(TRIALS):
        cue = start + CUE_AT_MS
        f = {"block": 0, "trial": k}
        events += [
            _event(start, "trial_start", **f, data={"retry_of": None}),
            _event(start, "segment_start", **f, data={"segment": 0, "kind": "aoi", "phase": "aoi"}),
            _event(start, "aoi_layout", **f, condition="learning", data={"aois": AOIS}),
            _event(cue - 30.0, "cue_on", **f, aoi=target, condition="learning", data={"text": f"Look at the {target}."}),
            _event(cue, "cue_spoken", **f, aoi=target, condition="learning", data={"how": "speech"}),
            _event(start + TRIAL_MS, "trial_end", **f, data={"aborted": False, "retry_of": None}),
        ]
        layout.append({"block": 0, "trial": k, "t_ms": start, "condition": "learning", "aois": AOIS})
    end = TRIALS[-1][0] + TRIAL_MS
    events += [_event(end, "block_end", block=0, data={"type": "aoi", "name": "aoi_cued", "role": None}),
               _event(end, "session_end")]
    pd.DataFrame(events, columns=EVENTS_COLUMNS).to_csv(root / "events.csv", index=False, lineterminator="\n")
    (root / "aois.json").write_text(json.dumps({"trials": layout}, indent=2) + "\n", encoding="utf-8", newline="\n")

    ref = pd.concat([_trace(r, "synthetic") for _s, _t, r, _p in TRIALS], ignore_index=True)
    pred = pd.concat([_trace(p, "model:example") for _s, _t, _r, p in TRIALS], ignore_index=True)
    write_trace(root / "reference_trace.csv", ref, TraceInfo(
        source="synthetic", kind="reference", reference_type="synthetic", claim=CLAIMS["synthetic"],
        session_id=SESSION_ID, participant_id="SYN01", nominal_period_ms=STEP_MS,
        notes=["exact synthetic looking behaviour for the worked example"]))
    write_trace(root / "prediction_trace.csv", pred, TraceInfo(
        source="model:example", kind="prediction", session_id=SESSION_ID, participant_id="SYN01",
        nominal_period_ms=STEP_MS, model={"name": "example", "version": "hand-made"},
        notes=["hand-made imperfect prediction: 200 ms late, lost face, dropped frames, a 100 ms gap"]))
    return root


def check_run(run_dir: Path, expected_path: Path, tolerance: float = 1e-6) -> list[str]:
    """Differences between a run's comparisons and the hand-calculated answers (empty = pass)."""
    exp = json.loads(Path(expected_path).read_text(encoding="utf-8"))
    comp = pd.read_csv(Path(run_dir) / "comparisons.csv")
    failures = []
    for item in exp["trials"]:
        row = comp[(comp["trial"] == item["trial"]) & (comp["metric"] == item["metric"])]
        if len(row) != 1:
            failures.append(f"{item['trial']} {item['metric']}: {len(row)} comparison rows (expected 1)")
            continue
        r = row.iloc[0]
        if r["outcome"] != item["outcome"]:
            failures.append(f"{item['trial']} {item['metric']}: outcome {r['outcome']} (expected {item['outcome']})")
        for key in ("reference_value", "prediction_value", "error"):
            if key in item and not (pd.notna(r[key]) and abs(float(r[key]) - item[key]) <= tolerance):
                failures.append(f"{item['trial']} {item['metric']}: {key} {r[key]} (expected {item[key]})")
        if "reason_contains" in item and item["reason_contains"] not in str(r["reason"]):
            failures.append(f"{item['trial']} {item['metric']}: reason {r['reason']!r} lacks {item['reason_contains']!r}")
    summary = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
    got = {s["metric"]: s for s in summary["behavioural"]}
    for metric, want in exp["summary"].items():
        s = got.get(metric)
        if s is None:
            failures.append(f"summary {metric}: missing")
            continue
        for key, value in want.items():
            if isinstance(value, float):
                if s.get(key) is None or abs(s[key] - value) > 1e-4:
                    failures.append(f"summary {metric}: {key} {s.get(key)} (expected {value})")
            elif s.get(key) != value:
                failures.append(f"summary {metric}: {key} {s.get(key)} (expected {value})")
    if "direction" in exp:
        failures += _check_direction(summary.get("direction", {}), exp["direction"])
    return failures


def _check_direction(got_all: dict[str, Any], want: dict[str, Any]) -> list[str]:
    got = got_all.get(want["prediction"])
    if got is None:
        return [f"direction: no confusion matrix for {want['prediction']!r}"]
    failures = []
    for r, cells in want["matrix"].items():
        for c, n in cells.items():
            if got["matrix"].get(r, {}).get(c) != n:
                failures.append(f"direction matrix {r} -> {c}: {got['matrix'].get(r, {}).get(c)} (expected {n})")
    if got["frames"] != want["frames"]:
        failures.append(f"direction frames {got['frames']} (expected {want['frames']})")
    for key in ("accuracy", "accuracy_predicted", "no_prediction_rate", "kappa"):
        if got.get(key) is None or abs(got[key] - want[key]) > 1e-9:
            failures.append(f"direction {key} {got.get(key)} (expected {want[key]})")
    for key in ("recall", "precision"):
        for c, v in want[key].items():
            g = got[key].get(c)
            if g is None or abs(g - v) > 1e-9:
                failures.append(f"direction {key}[{c}] {g} (expected {v})")
    return failures
