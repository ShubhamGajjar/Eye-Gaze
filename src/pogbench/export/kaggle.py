"""``pogbench export kaggle``: build a Kaggle-ready dataset folder from recorded sessions.

Consent is enforced here, not left to the operator:

* ``team_only`` sessions are never exported;
* a ``private`` export takes ``private_kaggle`` and ``public`` sessions;
* a ``public`` export takes only ``public`` sessions, never a minor, and needs
  ``confirm_public=True`` (do this only with IRB / ethics approval for public release).

The folder is written locally; uploading is a separate, deliberate step with the Kaggle CLI
(``kaggle datasets create -p <folder> --dir-mode zip``), which creates a *private* dataset
unless ``--public`` is passed.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from pogbench import __version__
from pogbench.checks.validate import validate_session
from pogbench.data.sessions import load_session
from pogbench.data.splits import save_splits
from pogbench.preprocess.labels import frame_labels

Visibility = Literal["private", "public"]

# Columns that identify people beyond the pseudonym, or are operator-only.
_META_DROP = {
    ("participant", "notes"), ("participant", "age_years"), ("environment", "notes"),
    ("consent", "obtained_by"), ("capture", "user_agent"), ("camera", "label"),
}


@dataclass
class ExportReport:
    out: Path
    included: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    frames: int = 0
    valid_labels: int = 0
    participants: int = 0
    images: int = 0

    def format(self) -> str:
        lines = [f"Export folder: {self.out}",
                 f"  sessions included: {len(self.included)}  participants: {self.participants}",
                 f"  frames: {self.frames}  valid labels: {self.valid_labels}  images copied: {self.images}"]
        lines += [f"  skipped {sid}: {why}" for sid, why in self.skipped.items()]
        return "\n".join(lines)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _sanitized_meta(meta_json: dict) -> dict:
    out = json.loads(json.dumps(meta_json))
    for section, key in _META_DROP:
        out.get(section, {}).pop(key, None)
    return out


def _eligible(meta, visibility: Visibility) -> str | None:
    if meta.status != "complete":
        return f"status is {meta.status}"
    share = meta.consent.share
    if share == "team_only":
        return "consent is team_only"
    if visibility == "public":
        if meta.participant.is_minor:
            return "minor — never public"
        if share != "public":
            return f"consent is {share}, not public"
    return None


def export_kaggle(
    sessions: list[Path],
    derived_root: Path,
    out: Path,
    *,
    owner: str,
    slug: str,
    title: str = "Webcam Point-of-Gaze Dataset",
    visibility: Visibility = "private",
    include_frames: bool = False,
    include_crops: bool = True,
    confirm_public: bool = False,
    license_name: str = "CC-BY-NC-SA-4.0",
    seed: int = 0,
) -> ExportReport:
    if visibility == "public" and not confirm_public:
        raise ValueError("A public export needs confirm_public=True (and ethics/IRB approval).")
    if not 6 <= len(title) <= 50:
        raise ValueError("Kaggle titles must be 6–50 characters.")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new folder for each export version.")
    out.mkdir(parents=True, exist_ok=True)
    report = ExportReport(out=out)
    tables, participants, session_rows = [], {}, []

    for root in sessions:
        session = load_session(root)
        meta = session.meta
        sid = meta.session_id
        reason = _eligible(meta, visibility)
        if reason is None:
            v = validate_session(root)
            reason = None if v.ok else "fails validation: " + "; ".join(v.errors[:2])
        if reason:
            report.skipped[sid] = reason
            continue

        derived = Path(derived_root) / sid
        annotated = (derived / "annotate.json").is_file()
        labels = pd.read_parquet(derived / "labels.parquet") if annotated else frame_labels(session)
        labels["session_id"] = sid
        labels["participant_id"] = meta.participant.participant_id
        labels["annotated"] = annotated

        stem = labels["frame_idx"].map(lambda i: f"{int(i):06d}.jpg")
        for kind in ("face", "eye_r", "eye_l"):
            col = f"{kind}_path"
            labels[col] = ""
            if include_crops and annotated and "has_crops" in labels:
                has = labels["has_crops"].fillna(False).astype(bool)
                for i in labels.index[has]:
                    src = derived / "crops" / kind / stem[i]
                    if src.is_file():
                        rel = f"images/{sid}/{kind}/{stem[i]}"
                        _link_or_copy(src, out / rel)
                        labels.at[i, col] = rel
                        report.images += 1
        labels["frame_path"] = ""
        if include_frames:
            for i, rel_src in labels["file"].items():
                rel = f"images/{sid}/frames/{Path(rel_src).name}"
                _link_or_copy(root / rel_src, out / rel)
                labels.at[i, "frame_path"] = rel
                report.images += 1
        tables.append(labels.drop(columns=["file"]))

        sdir = out / "sessions" / sid
        sdir.mkdir(parents=True, exist_ok=True)
        meta_json = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        (sdir / "meta.json").write_text(json.dumps(_sanitized_meta(meta_json), indent=2), encoding="utf-8")
        for name in ("schedule.json", "events.csv", "stimulus.csv", "frames.csv", "aois.json"):
            if (root / name).is_file():
                shutil.copy2(root / name, sdir / name)

        p = meta.participant
        participants[p.participant_id] = {
            "participant_id": p.participant_id, "age_group": p.age_group,
            "vision_correction": p.vision_correction, "eye_color": p.eye_color,
            "skin_tone_mst": p.skin_tone_mst, "gender": p.gender,
        }
        session_rows.append({
            "session_id": sid, "participant_id": p.participant_id, "device_id": meta.device_id,
            "protocol": meta.protocol.name, "profile": meta.protocol.profile,
            "date": meta.created_at.date().isoformat(),
            "camera_width": meta.camera.width, "camera_height": meta.camera.height,
            "camera_fps": meta.camera.frame_rate, "effective_fps": meta.stats.effective_fps,
            "frames": meta.stats.n_frames, "duration_s": round(meta.stats.duration_ms / 1000, 1),
            "screen_width_css": meta.screen.width_css, "screen_height_css": meta.screen.height_css,
            "screen_width_mm": round(meta.screen.width_mm, 1), "screen_height_mm": round(meta.screen.height_mm, 1),
            "px_per_mm_source": meta.screen.px_per_mm_source, "device_pixel_ratio": meta.screen.device_pixel_ratio,
            "camera_offset_x_mm": meta.camera.offset_mm[0], "camera_offset_y_mm": meta.camera.offset_mm[1],
            "intrinsics_source": meta.camera.intrinsics.source if meta.camera.intrinsics else None,
            "timestamp_source": meta.capture.timestamp_source,
            "lighting": meta.environment.lighting, "location": meta.environment.location,
            "annotated": annotated,
        })
        report.included.append(sid)
        report.frames += len(labels)
        report.valid_labels += int(labels["label_valid"].sum())

    if not tables:
        raise ValueError("No session is eligible for this export:\n" + "\n".join(f"  {k}: {v}" for k, v in report.skipped.items()))

    all_labels = pd.concat(tables, ignore_index=True)
    lead = ["participant_id", "session_id", "frame_idx", "t_ms", "frame_path", "face_path", "eye_r_path", "eye_l_path"]
    all_labels = all_labels[lead + [c for c in all_labels.columns if c not in lead]]
    all_labels.to_parquet(out / "labels.parquet", index=False)
    all_labels.to_csv(out / "labels.csv", index=False)
    pd.DataFrame(participants.values()).to_csv(out / "participants.csv", index=False)
    pd.DataFrame(session_rows).to_csv(out / "sessions.csv", index=False)
    save_splits(out / "splits" / "participants.json", list(participants), seed=seed)
    report.participants = len(participants)

    subtitle = "Webcam frames with on-screen target labels for gaze estimation"
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": title, "id": f"{owner}/{slug}", "subtitle": subtitle,
        "description": f"See README.md. Built with pogbench {__version__} on {datetime.now(UTC).date()}.",
        "licenses": [{"name": license_name}],
    }, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(_datacard(title, report, visibility, license_name), encoding="utf-8")
    return report


def _datacard(title: str, r: ExportReport, visibility: Visibility, license_name: str) -> str:
    return f"""# {title}

Webcam recordings of people looking at known on-screen targets, collected for the CS5330
point-of-gaze project with the `pogbench` recorder. {r.participants} participants,
{len(r.included)} sessions, {r.frames:,} frames, {r.valid_labels:,} frames with a valid target label.

## Files

| Path | Contents |
|---|---|
| `labels.csv` / `labels.parquet` | One row per camera frame (columns below) |
| `participants.csv` | Pseudonymous participant codes and optional self-reported demographics |
| `sessions.csv` | Device, screen, camera and timing summary per session |
| `sessions/<id>/` | Raw timing logs: `events.csv`, `stimulus.csv`, `frames.csv`, `schedule.json`, `meta.json` |
| `images/<id>/face/` | 224×224 normalized face crops (Zhang et al. 2018; focal 960, 600 mm) |
| `images/<id>/eye_r/`, `eye_l/` | 60×36 normalized eye crops ("right" = participant's own right eye) |
| `images/<id>/frames/` | Full camera frames (only if exported with frames) |
| `splits/participants.json` | Participant-disjoint train/val/test split and leave-one-participant-out folds |

## Key label columns

- `target_x_px`, `target_y_px`: target centre in CSS px of the full-screen stimulus area
  (origin top-left as the participant sees it); `target_x_norm`/`_y_norm` in 0–1; `_mm` in millimetres.
- `target_cam_*_mm`: target in the camera frame (OpenCV axes: x right, y down, z toward the participant).
- `label_valid`: the target position is a trustworthy gaze label (point-target phase, eyes
  had time to settle, no pause). `label_valid_face` additionally requires a detected face and no blink.
- `on_screen` / `offscreen_direction`: instructed look-aways (left/right/down/up); empty for
  the built-in protocols, which have no look-away task.
- `aoi_instructed`: the object a spoken cue asked the participant to look at (AOI trials);
  empty for the built-in protocols, which have no picture task.
- `gaze_face_pitch_deg`, `gaze_face_yaw_deg`: gaze direction from the face centre (camera frame,
  MPIIGaze convention: pitch up positive, yaw toward the participant's right positive);
  `gaze_norm_*`: the same in the normalized frame that matches the face crops.
- `head_yaw_deg`, `head_pitch_deg`, `head_roll_deg`, `distance_mm` (from iris size), `blink`.

Recommended training filter: `label_valid_face`, and always split by `participant_id`
(use `splits/participants.json`).

## Collection

Laptop webcams at the camera's native frame rate (usually 30 fps), every frame stored with its
capture timestamp on the same clock as the stimulus. Targets are static dots that appear one
at a time. Each ~1-minute session runs in one go from easy to hard: calibration grid,
random dots, saccade jumps, small dots along the edges, head motion, spoken object cues,
closing validation. Screen size
measured with a credit-card check; distance from the iris diameter (≈11.7 mm). 3-D gaze
angles depend on camera intrinsics (`sessions.csv: intrinsics_source`); screen-pixel labels
do not.

## Consent and permitted use

Every participant gave written consent at the level this export requires ({visibility} release).
Licence: {license_name}. Do not attempt to identify participants, do not use the images for face
recognition or biometric identification, and do not redistribute outside the terms above.
"""
