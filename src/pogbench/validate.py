"""``pogbench validate``: check a session folder against the data contract.

Run it after every recording (the recorder does this automatically when a session ends).
Errors mean the folder breaks the contract and must not enter the dataset; warnings mean
the data is usable but something deserves a look (low fps, many blinks, failed probes).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from pydantic import ValidationError

from pogbench.collect.protocol import schedule_sha256
from pogbench.collect.writer import frame_stats
from pogbench.contracts import SessionMeta
from pogbench.contracts.tables import EVENT_TYPES, TABLES
from pogbench.manifest import write_json_atomic

REQUIRED_FILES = ["meta.json", "schedule.json", "frames.csv", "events.csv", "stimulus.csv"]
EDGE_TOLERANCE_PX = 0.5
EVENT_SLACK_MS = 1000.0


@dataclass
class Report:
    session: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ok": self.ok}

    def format(self) -> str:
        lines = [f"{'PASS' if self.ok else 'FAIL'}  {self.session}"]
        for k, v in self.stats.items():
            lines.append(f"    {k}: {v}")
        lines += [f"  ERROR   {e}" for e in self.errors]
        lines += [f"  warning {w}" for w in self.warnings]
        return "\n".join(lines)


def _read_table(root: Path, name: str, report: Report) -> pd.DataFrame | None:
    path = root / f"{name}.csv"
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path, keep_default_na=True)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        report.errors.append(f"{name}.csv cannot be parsed: {exc}")
        return None
    missing = [c for c in TABLES[name] if c not in df.columns]
    if missing:
        report.errors.append(f"{name}.csv is missing columns {missing}")
        return None
    return df


def validate_session(root: Path, write: bool = False) -> Report:
    root = Path(root)
    report = Report(session=root.name)
    if not root.is_dir():
        report.errors.append(f"{root} is not a folder")
        return report
    for name in REQUIRED_FILES:
        if not (root / name).is_file():
            report.errors.append(f"missing {name}")
    if not (root / "frames").is_dir():
        report.errors.append("missing frames/ folder")
    if report.errors:
        return report

    # -- meta -------------------------------------------------------------------------
    try:
        meta = SessionMeta.model_validate_json((root / "meta.json").read_text(encoding="utf-8"))
    except ValidationError as exc:
        report.errors.append(f"meta.json does not match the contract:\n{exc}")
        return report
    if meta.status == "recording":
        report.warnings.append("session was never finished (crash?) — run `pogbench recover`")
    elif meta.status == "aborted":
        report.warnings.append("session was ended early by the operator")
    if meta.session_id != root.name:
        report.warnings.append(f"folder name differs from session_id {meta.session_id!r}")
    if not meta.screen.fullscreen:
        report.warnings.append("stimulus was not full screen; screen-mm geometry is unreliable")
    if meta.screen.px_per_mm_source == "default":
        report.warnings.append("screen size not measured (credit-card check skipped); mm/deg "
                               "labels use a default px/mm")
    if not meta.camera.effects_checklist_confirmed:
        report.warnings.append("camera-effects checklist (Center Stage, Eye Contact, ...) not confirmed")

    schedule = json.loads((root / "schedule.json").read_text(encoding="utf-8"))
    if schedule_sha256(schedule) != meta.protocol.schedule_sha256:
        report.warnings.append("schedule.json does not match the hash recorded in meta.json")

    # -- frames -----------------------------------------------------------------------
    frames = _read_table(root, "frames", report)
    events = _read_table(root, "events", report)
    stimulus = _read_table(root, "stimulus", report)
    if frames is None or events is None or stimulus is None:
        return report
    if frames.empty:
        report.errors.append("frames.csv has no frames")
        return report

    frames = frames.sort_values("frame_idx")
    if frames["frame_idx"].duplicated().any():
        report.errors.append("frames.csv has duplicate frame_idx values")
    t = pd.to_numeric(frames["t_ms"], errors="coerce").to_numpy()
    if not np.isfinite(t).all():
        report.errors.append(f"{int((~np.isfinite(t)).sum())} frames have no timestamp")
    else:
        bad = np.where(np.diff(t) <= 0)[0]
        if len(bad):
            first = int(frames["frame_idx"].iloc[bad[0] + 1])
            report.errors.append(
                f"frame timestamps are not strictly increasing ({len(bad)} places, first at "
                f"frame {first})"
            )

    files = frames["file"].astype(str)
    missing = [f for f in files if not (root / f).is_file()]
    if missing:
        report.errors.append(f"{len(missing)} frame images listed in frames.csv are missing "
                             f"(e.g. {missing[0]})")
    on_disk = {p.relative_to(root).as_posix() for p in (root / "frames").glob("*.jpg")}
    orphans = on_disk - set(files)
    if orphans:
        report.warnings.append(f"{len(orphans)} images in frames/ are not listed in frames.csv")

    stats = frame_stats(frames)
    nominal = meta.camera.frame_rate
    fps = stats["effective_fps"]
    if fps and fps < 10:
        report.errors.append(f"effective frame rate {fps} fps is too low for timing metrics")
    elif nominal and fps < 0.8 * nominal:
        report.warnings.append(f"effective frame rate {fps} fps is below the camera's {nominal} fps "
                               "(dim light or a busy laptop?)")
    if len(frames) > 1:
        drop_frac = stats["dropped_frames_est"] / (len(frames) + stats["dropped_frames_est"])
        if drop_frac > 0.25:
            report.errors.append(f"~{drop_frac:.0%} of frames were dropped")
        elif drop_frac > 0.05:
            report.warnings.append(f"~{drop_frac:.0%} of frames were dropped")
        gaps = np.diff(np.sort(t[np.isfinite(t)]))
        long_gaps = int((gaps > 500).sum())
        if long_gaps:
            report.warnings.append(f"{long_gaps} gaps longer than 500 ms between frames")

    sample = files.iloc[[0, len(files) // 2, -1]].drop_duplicates()
    for rel in sample:
        if (root / rel).is_file():
            img = cv2.imread(str(root / rel), cv2.IMREAD_UNCHANGED)
            if img is None:
                report.errors.append(f"{rel} is not a readable image")
            elif (img.shape[1], img.shape[0]) != (meta.camera.width, meta.camera.height):
                report.errors.append(
                    f"{rel} is {img.shape[1]}x{img.shape[0]}, but meta.json says the camera "
                    f"delivered {meta.camera.width}x{meta.camera.height}"
                )

    t0, t1 = float(np.nanmin(t)), float(np.nanmax(t))

    # -- events -----------------------------------------------------------------------
    ev_t = pd.to_numeric(events["t_ms"], errors="coerce").to_numpy()
    if len(events) and (np.diff(ev_t) < -1.0).any():
        report.errors.append("events.csv timestamps go backwards")
    unknown = sorted(set(events["event"]) - EVENT_TYPES)
    if unknown:
        report.warnings.append(f"unknown event types {unknown}")
    present = set(events["event"])
    for req in ("session_start", "block_start", "block_end"):
        if req not in present:
            report.errors.append(f"no {req} event")
    if "session_end" not in present:
        msg = "no session_end event"
        (report.warnings if meta.status != "complete" else report.errors).append(msg)
    if "sync_flash_on" not in present:
        report.warnings.append("no sync flash — clock lag cannot be measured")
    outside = events[(ev_t < t0 - EVENT_SLACK_MS) | (ev_t > t1 + EVENT_SLACK_MS)]
    if len(outside):
        first = outside.iloc[0]
        when = "before the first" if float(first["t_ms"]) < t0 else "after the last"
        report.errors.append(
            f"{len(outside)} events fall outside the recorded frames (e.g. {first['event']} "
            f"at {float(first['t_ms']):.0f} ms, {when} frame)"
        )
    n_start = int((events["event"] == "block_start").sum())
    n_end = int((events["event"] == "block_end").sum())
    if meta.status == "complete" and n_start != len(schedule["blocks"]):
        report.warnings.append(f"{n_start} block_start events for {len(schedule['blocks'])} "
                               "scheduled blocks")
    if n_start != n_end and meta.status == "complete":
        report.warnings.append(f"{n_start} block_start vs {n_end} block_end events")

    # -- stimulus ---------------------------------------------------------------------
    if stimulus.empty:
        report.errors.append("stimulus.csv is empty")
    else:
        st_t = pd.to_numeric(stimulus["t_ms"], errors="coerce").to_numpy()
        if (np.diff(st_t) < -1.0).any():
            report.errors.append("stimulus.csv timestamps go backwards")
        vis = stimulus[stimulus["visible"].fillna(0).astype(int) == 1]
        w, h = meta.screen.width_css, meta.screen.height_css
        off = vis[
            (vis["x_px"] < -EDGE_TOLERANCE_PX) | (vis["x_px"] > w + EDGE_TOLERANCE_PX)
            | (vis["y_px"] < -EDGE_TOLERANCE_PX) | (vis["y_px"] > h + EDGE_TOLERANCE_PX)
        ]
        if len(off):
            r = off.iloc[0]
            report.errors.append(
                f"{len(off)} target positions are off the {w:.0f}x{h:.0f} screen (e.g. "
                f"({r['x_px']:.0f}, {r['y_px']:.0f}) at {r['t_ms']:.0f} ms)"
            )
        if len(vis) and (st_t.min() < t0 - EVENT_SLACK_MS or st_t.max() > t1 + EVENT_SLACK_MS):
            report.errors.append("stimulus samples fall outside the recorded frames")
        stats["stimulus_refresh_hz"] = (
            round(1000 / float(np.median(np.diff(st_t))), 1) if len(st_t) > 10 else None
        )

    # -- live QC (optional) ----------------------------------------------------------
    qc = _read_table(root, "live_qc", report) if (root / "live_qc.csv").is_file() else None
    if qc is not None and len(qc):
        face_ok = float(qc["face_ok"].fillna(0).astype(float).mean())
        stats["live_face_ok"] = round(face_ok, 3)
        if face_ok < 0.7:
            report.warnings.append(f"face tracking was OK in only {face_ok:.0%} of live checks")

    probes = int((events["event"] == "probe_on").sum())
    if probes:
        resp = events[events["event"] == "probe_response"]["data"].fillna("{}").map(json.loads)
        correct = sum(bool(d.get("correct")) for d in resp)
        stats["probe_accuracy"] = round(correct / probes, 3)
        if correct / probes < 0.8:
            report.warnings.append(f"only {correct}/{probes} attention probes answered correctly")

    size = sum(p.stat().st_size for p in (root / "frames").glob("*.jpg"))
    report.stats = {
        "participant": meta.participant.participant_id,
        "protocol": meta.protocol.name,
        "frames": stats["n_frames"],
        "duration_s": round(stats["duration_ms"] / 1000, 1),
        "effective_fps": stats["effective_fps"],
        "dropped_frames_est": stats["dropped_frames_est"],
        "resolution": f"{meta.camera.width}x{meta.camera.height}",
        "timestamp_source": meta.capture.timestamp_source,
        "size_mb": round(size / 1e6, 1),
        **{k: v for k, v in stats.items() if k in ("stimulus_refresh_hz", "live_face_ok",
                                                  "probe_accuracy")},
    }
    if write:
        write_json_atomic(root / "validation.json", report.to_dict())
    return report


def find_sessions(paths: list[Path]) -> list[Path]:
    """Expand arguments: a session folder, or a folder of session folders (e.g. data/raw)."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if (p / "meta.json").is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(c for c in p.iterdir() if (c / "meta.json").is_file()))
    return out
