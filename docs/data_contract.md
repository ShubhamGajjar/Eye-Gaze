# Data contract: the session folder

Every recording — from our recorder, the simulator, or a converted public dataset — is one
folder with exactly this layout. `pogbench validate <folder>` checks all of it. The pydantic
models in `src/pogbench/contracts/` are the source of truth; this page explains them.
Schema version: **1.0** (`meta.json: schema_version`).

```
data/raw/<session_id>/
  meta.json        who, which device, screen + camera geometry, consent, protocol, stats
  schedule.json    the compiled protocol actually played (seeded, reproducible)
  frames/          000000.jpg, 000001.jpg, ... raw camera frames (never mirrored)
  frames.csv       one row per saved frame, with its capture timestamp
  stimulus.csv     one row per display refresh: what target was drawn where
  events.csv       onsets, probes, key presses, cues, pauses, ...
  live_qc.csv      browser face tracking during recording (~10 Hz), optional
  aois.json        object layouts of the AOI trials
  validation.json  written by `pogbench validate`
```

`session_id` = `<participant>_<YYYYMMDD-HHMMSS>_<4 hex>`. Session folders never go in git.

## Clock and coordinates

- **One clock.** Every `t_ms` is milliseconds on the browser's `performance.now()` clock.
  Camera frames carry the capture time from `requestVideoFrameCallback`, stimulus rows carry
  the `requestAnimationFrame` time of the refresh that drew them. `meta.capture.time_origin_epoch_ms`
  converts to wall-clock time. **Build timelines from timestamps, never from frame numbers**:
  webcams drop frames and change rate in dim light.
- **Screen coordinates.** Origin at the top-left of the full-screen stimulus area as the
  participant sees it; x right, y down. `_px` columns are CSS pixels (physical pixels =
  CSS × `device_pixel_ratio`); `_norm` columns are 0–1 fractions; `_mm` use
  `meta.screen.px_per_mm` (measured with the credit-card check).
- **Camera coordinates** (OpenCV): x to the camera's right, y down, z out of the lens toward
  the participant. A laptop's screen lies in the plane z = 0. `meta.camera.offset_mm` is the
  lens position in screen-mm coordinates, so a screen point (x, y) mm is at
  `(-(x - cx), y - cy, 0)` in camera mm (`pogbench.geometry.screen`).
- **Gaze angles** follow MPIIGaze: `vector = (-cos p sin y, -sin p, -cos p cos y)`;
  pitch > 0 looks up, yaw > 0 looks toward the participant's right.
- **Left / right** always mean the participant's own left / right (e.g. `eye_r` is their
  right eye, which appears on the left of the raw image).

## meta.json

| Section | Key fields |
|---|---|
| `participant` | `participant_id` (pseudonym), `age_group` (adult / teen / child / young_child), `vision_correction`, optional self-reported `eye_color`, `skin_tone_mst` (Monk 1–10), `gender`; `notes` (never exported) |
| `consent` | `recording` (must be true), `share` (team_only / private_kaggle / public), `guardian_consent`, `child_assent`, `form_version`, `obtained_by`. Minors need guardian consent and assent and can never be `public` — enforced by the schema |
| `screen` | `width_css`, `height_css` (stimulus area), `device_pixel_ratio`, `px_per_mm` + `px_per_mm_source`, `refresh_hz`, `fullscreen`; computed `width_mm`, `height_mm` |
| `camera` | `width`, `height`, `frame_rate`, `offset_mm`, `intrinsics` (fx, fy, cx, cy, dist, `source` = checkerboard / distance_calibration / fov_prior), `effects_checklist_confirmed`, `effects_reported`, `mirrored_storage` (always false) |
| `capture` | `jpeg_quality`, `timestamp_source` (rvfc_captureTime best; raf_poll = fallback), `time_origin_epoch_ms`, `live_qc` |
| `protocol` | `name`, `version`, `profile` (adult / child), `seed`, `schedule_sha256` |
| `precheck` | face-alignment gate result: distance, iris px, head pose, lighting, warnings |
| `environment` | `lighting`, `location`, `notes` |
| `stats` | frames, duration, effective fps, estimated dropped frames, probes, re-queues, pauses |

## frames.csv

`frame_idx, t_ms, t_source, t_callback_ms, media_time_s, presented_frames, width, height, file`

`t_ms` is strictly increasing. A jump in `presented_frames` > 1 means the page missed camera
frames; the validator estimates drops from gaps in `t_ms`.

## stimulus.csv

`t_ms, block, trial, segment, phase, visible, x_norm, y_norm, x_px, y_px, radius_px, probe, info`

One row per display refresh during trials, plus a `visible = 0` row whenever an instruction
card, break or pause starts (so a target never "carries over" a card). `phase` is one of
`flash, blank, fixation, saccade_center, saccade_target, pursuit, head_motion, look_away, aoi,
instructions, break, pause`. `info` holds the look-away direction or the cued AOI id.

## events.csv

`t_ms, event, block, trial, x_norm, y_norm, x_px, y_px, aoi, condition, data`

`data` is a JSON object. Event types (`pogbench.contracts.tables.EVENT_TYPES`):
`session_start/end/abort`, `block_start/end`, `instructions_on/off`, `trial_start/end`
(`data.aborted` when a pause interrupted it; `data.retry_of` for repeated trials),
`segment_start` (x/y = target), `sync_flash_on/off`, `probe_on`, `probe_response`
(`data.correct`, `data.rt_ms`), `probe_missed`, `key`, `requeue`, `pause` (`data.reason`),
`resume`, `operator_mark_on/off` (child "not looking"), `aoi_layout`, `cue_on`,
`cue_spoken`, `sound`, `viewport_change`, `visibility_change`, `fullscreen_change`,
`qc_warning`, `capture_fallback`.

## What the validator checks

Errors (session must not enter the dataset): schema of `meta.json` (incl. consent rules),
missing files, missing or non-increasing frame timestamps, frame images missing or not the
recorded size, effective fps < 10, > 25 % frames dropped, events or stimulus samples outside
the recorded frames, targets off screen, missing session/block events.

Warnings: unfinished or aborted session, not full screen, screen size not measured, camera
effects not confirmed, fps < 80 % of nominal, > 5 % drops, gaps > 500 ms, no sync flash,
schedule hash mismatch, face OK in < 70 % of live checks, < 80 % probes correct.

## Derived outputs (`pogbench annotate`)

`data/derived/<session_id>/labels.parquet` adds per-frame face features and gaze labels; see
the module docstring of `pogbench.preprocess.annotate` and the column list in the Kaggle
datacard (`src/pogbench/export/kaggle.py`).

## Changing the contract

Adding a column or event type is backwards compatible. Renaming or removing anything bumps
`SCHEMA_VERSION`, needs the whole team's agreement, and updates this page, the validator and
the tests in the same change.
