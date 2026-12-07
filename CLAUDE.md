# CLAUDE.md — Eye-Gaze (CS5330 point-of-gaze project)

Guidance for Claude Code (and humans) working in this repo. Keep it current: when a
command, layout, or convention changes, update this file in the same change.

## What this project is

- CS5330 class project. Brief: test whether standard computer-vision gaze metrics line up
  with the gaze measures psychologists use (looking time, time-to-initiate, look durations,
  shifts). The client cares most about **which metrics we use and how we define them**.
- Full plan: `docs/PLAN.md` (it calls the package `pogbench`, renamed `eyegaze` on 2026-12-03); deviations are listed at its bottom.
- Team: Shubham Gajjar, Samuel Gnanam, Bhavya Sree Pyla.
- Workstreams: **A — dataset** (recorder, contracts, labels, Kaggle release),
  **B — models + metric definitions**, **C — pipeline** (train / test / report).
- **Current focus: workstream A (dataset).** Workstream C's evaluation pipeline is built (Layout,
  `docs/user_guide.md`); B's model adapters and final metric definitions are still to come —
  don't invent them unasked (`landmark_ridge` is a labelled baseline, not B's model).
  `blazegaze` (WebEyeTrack's pretrained BlazeGaze CNN) was added on request on 2026-11-26 as
  the first pretrained model; it is the viewer's default estimate when its features exist.
- Primary dev machine: MacBook Pro, Apple M5 Pro (macOS). Everything must also run on
  Windows and Linux; GPU training later (CUDA on the NEU cluster, MPS on Macs).

## Commands

```bash
uv sync                               # env (Python 3.12, .python-version); add --extra train for torch
uv run pytest                         # all tests (~1 min); MediaPipe tests need fetch-assets first
uv run ruff check src tests           # lint (ruff format is not enforced)
uv run eyegaze doctor                 # platform / accelerator / browser / disk check
uv run eyegaze fetch-assets           # cache pinned MediaPipe JS+WASM+model into data/_cache
uv run eyegaze                        # the app: home page at http://localhost:8765 → Record / Viewer / Results / Real-Time Estimator (--no-open, --port, --data-dir)
uv run eyegaze protocols [NAME]       # list protocols / show a compiled schedule
uv run eyegaze validate data/raw      # contract checks; exit 1 on errors
uv run eyegaze annotate data/raw      # → data/derived/<session>/labels.parquet, crops, ...
uv run eyegaze blazegaze data/raw     # BlazeGaze eye embeddings → data/derived/<session>/blazegaze.npz (needs --extra train)
uv run eyegaze view [FOLDERS]         # optional read-only viewer at :8766 for other folders (same viewer as View in the app)
uv run eyegaze export kaggle data/raw --out DIR --owner U --slug S    # local folder only
uv run eyegaze simulate DIR --participants 3                           # contract-valid fake sessions
uv run eyegaze make-example           # regenerate examples/session_example (committed)
uv run eyegaze recover data/raw/<id> # finalize a session left open by a crash
uv run eyegaze evaluate configs/experiments/recorded_sessions.yaml    # pipeline → runs/<name>/report.md
uv run eyegaze metrics-example        # worked example vs hand-calculated answers (expected.json)
uv run eyegaze train EXP --participants P1,P2    # optional: population baseline on training participants
uv run eyegaze tune configs/experiments/tune_blazegaze.yaml    # choose settings on dev participants → runs/<name>-tuning/best.yaml
```

`eyegaze --help` groups the commands by stage (0 Setup, 1 Data collection, 2 Checks and audits,
3 Training, 4 Testing and evaluation, 5 Tuning).

Browser end-to-end check (real recorder, fake camera): either `uv sync --group e2e` then
`uv run pytest -m browser`, or run `eyegaze --no-open --port 8799 --data-dir <tmp>`
and open `http://127.0.0.1:8799/record?auto=1&protocol=quick_check` in headless Chrome with
`--use-fake-device-for-media-stream=fps=30 --use-fake-ui-for-media-stream`; the session must
validate. `?auto=1` skips the face check and auto-continues cards; `?dev=1` shows escape hatches.

## Layout (details in README.md)

The package follows the pipeline order: **1 data collection → 2 checks and audits → 3 training →
4 testing and evaluation → 5 tuning**. New code goes in the folder of its stage.

- One app (`uv run eyegaze`): `/` home page (a few totals under the headline, the Record / Viewer /
  Results cards, a Real-Time Estimator band with its state from `/api/estimator`, and the project film,
  `static/media/eye-gaze.mp4` with its poster, the one video in git), `/record` recorder, `/viewer/` session
  viewer (with every recording listed at the bottom, `#recordings`, each with its checks and next
  step; `?annotate=1` on a viewer link starts annotating), `/results` every annotated recording scored with
  every estimator side by side (`results.html` + `results.js`, data from `/api/view/compare` →
  `viewer/metrics.compare_session`), `/estimator` the Real-Time Estimator (a page of this app, same
  port and nav, not a separate process). Keep it one server; `eyegaze view` is only a
  read-only copy of the viewer for other folders (no `/results`). Browser caching is set in one
  place, `viewer/api.py: cache_policy` (fonts a week; pages, JS and CSS re-checked on every load so
  edits show at once; API answers never stored). At start-up the app scores every recording for
  Results in a background thread, so the first visit doesn't wait.
- **1 Data collection:** `src/eyegaze/collect/` — recorder. `server.py` (FastAPI + one WebSocket per session),
  `writer.py` (session folder writer, `finalize_session`), `protocol.py` (YAML → seeded
  schedule), `protocols/*.yaml` (built-ins), `devices.py`, `assets.py` (pinned MediaPipe
  version), `simulate.py`, `jobs.py` (the viewer's Annotate button: `annotate` + BlazeGaze for one
  session in a background thread, `POST /api/process/<id>` / `GET /api/process`; one job at a time,
  refused during a recording), `estimator.py` (the Real-Time Estimator's `GET /api/estimator` status
  and calibration plan (the adult protocol's calibration block) and `WS /api/estimator/stream`: the
  page sends JPEG frames, the server runs `models/blazegaze/live.py` on them and saves nothing;
  `LiveTest` scores the live dot test with the pipeline's own `spatial_measures` /
  `direction_measures` and the Results page's settings, read out by `viewer/metrics.headline_values`
  (the one read-out of `COMPARE_METRICS`, shared with Results); refused during a recording; needs
  torch), `static/` (vanilla JS ES modules, **no build step**:
  `css/app.css` (the one design system for every page, viewer included; one colour per step:
  `step-record` / `step-viewer` / `step-results` on a page's `<body>` or on a button that leads to that step; `step-estimator`, navy, for the Real-Time Estimator), `fonts/` (Baloo 2 headings +
  Nunito text, OFL, self-hosted), `favicon.svg` (shared by every page), `home.html` + `home.js` home page (`eye.js`: the drawing's eye follows the cursor; `dots.js`: soft dots drift behind the page), `record.html` + `main.js` recorder flow, `precheck.js`
  (the Camera and Face check steps, shared by the recorder and the estimator; both pages carry the
  same markup for them, pinned by `tests/test_estimator.py`), `estimator.html` + `estimator.js`
  (camera and face check → 9 calibration dots → live dot over the 3 × 3 tiles, T runs the dot test
  and its 9 numbers fill the panel; the last calibration is kept in the
  browser's storage and, when made on the same screen, offered first to go straight to live; the
  browser owns the camera and stops it when the page finishes, is left, or stays hidden for 1.5 s —
  going full screen on macOS hides the page for a few ms, which must not count), `head.js`
  head-position guard (reference after the first card, re-check after each card/pause), `camera.js` capture, `face.js` gate/QC, `player.js` stimulus, `draw.js`,
  `audio.js`, `api.js`, `encoder.worker.js`).
  Also stage 1: `src/eyegaze/preprocess/` — `labels.py` (labels from stimulus log), `face.py`
  (MediaPipe Python), `annotate.py`; `src/eyegaze/export/kaggle.py` (dataset folder).
- **2 Checks and audits:** `src/eyegaze/checks/` — `validate.py` (data contract; `eyegaze
  validate`), `quality.py` (image quality, sync-flash latency; run by `annotate`), `audits.py`
  (the pipeline's warnings on top of the validator, and possibly one person under two ids).
- **3 Training:** `src/eyegaze/training/` — `train.py` (population baseline on training
  participants → artifact recording `trained_on`), `calibration.py` (per-person fit on the
  calibration dots, recorded as `calibrated_on`).
- **4 Testing and evaluation** (the evaluation module): `src/eyegaze/evaluation/` — `runner.py`
  (`run_experiment`: experiment YAML → `runs/<name>/`), `groundtruth.py`, `events.py` (AOI trials,
  dot trials, state timelines), `filters.py`, `metrics/` (`psycho.py` behavioural, `cv.py` spatial,
  `direction.py` left/centre/right confusion matrix, `settings.py`), `analysis/` (compare,
  agreement, stats, alignment, inject, slices), `report/`, `worked_example.py`.
- **5 Tuning:** `src/eyegaze/tuning/tune.py` (`eyegaze tune`: a grid of prediction settings →
  one evaluation run on the dev participants → `tuning.csv` ranking and `best.yaml`, which scores
  the winner once on the locked test participants; metric definitions are never tuned).
- Shared by the stages: `src/eyegaze/contracts/` — pydantic `SessionMeta` etc. and CSV column
  lists, the **source of truth** for the data contract (`docs/data_contract.md` explains it);
  `contracts/trace.py` (gaze traces + sidecars, `usable_label_mask`). `src/eyegaze/geometry/` —
  angles, screen↔camera, intrinsics, Zhang-2018 normalization. `src/eyegaze/models/` —
  `adapters/` (`landmark_ridge` baseline, `blazegaze` pretrained CNN, `geometry_check` /
  `noisy_oracle` diagnostics), `blazegaze/` (TF.js weights reader, the authors' preprocessing in
  `geometry.py`, PyTorch encoder `net.py`, NumPy head + calibration `head.py`, `features.py`,
  `live.py` (the Real-Time Estimator's engine: the same per-frame code on live frames, calibration
  chosen among none / offset / affine by leaving one dot out, One Euro smoothing)),
  `image_runner.py`. `data/` (session loader, splits), `hardware.py`, `config.py`, `registry.py`,
  `manifest.py`.
- `src/eyegaze/viewer/` — read-only session viewer: `api.py` (FastAPI router, mounted in
  both apps; `create_viewer_app` also serves `collect/static` at `/static` for `app.css` and the fonts), `metrics.py` (the estimate is one of the pipeline's prediction variants —
  BlazeGaze + offset by default, `landmark_ridge` without BlazeGaze features — scored with the
  pipeline's own `evaluation/metrics/` code and demonstration settings: per-frame `score_*`
  columns plus a session summary, incl. the 3 × 3 tile version of the direction metric and the
  looking measures per dot on every recording (`dot_measures`, docs/metric_spec.md); never
  re-implement a metric here), `quickgaze.py`
  (fallback per-session ridge check when the baseline can't run), `static/` (vanilla JS:
  `viewer.js`, `plots.js`, `names.js` (plain names for blocks, phases, per-frame columns and events;
  the raw names stay in tooltips and still match the filter); `viewer.css` is layout only on top of `app.css`; player, then tabs
  Scores / Plots / Frame details / Event log — plots and frame values render only while their tab is shown — then All
  recordings, whose Open / Annotate switch recordings in place).
- `realtime/` — workstream B's standalone live gaze tracker in its own environment (TensorFlow,
  patched WebEyeTrack; it doesn't import `eyegaze`). Camera check →
  9-dot calibration (six methods, the best by leaving one dot out at a time) → live tracking,
  with a per-frame CSV in `realtime/runs/`. It records nothing for the dataset (Record / Viewer /
  Results do that). Not part of the pipeline or the app (the app's Real-Time Estimator is its
  own code); run it from `realtime/` at http://127.0.0.1:8770/, see `realtime/README.md`.
- Docs: `docs/user_guide.md`, `docs/metric_spec.md`, `docs/model_adapter.md`,
  `docs/pipeline_needs_from_data.md`.
- `data/` (gitignored): `raw/<session>/`, `derived/<session>/`, `devices/`, `exports/`, `_cache/`. `runs/` (gitignored) holds pipeline runs and `runs/_cache/`.

## Conventions that must not drift

- **Units in names**: `_ms`, `_mm`, `_px` (CSS px), `_deg`, `_norm` (0–1 of stimulus area).
- **One clock**: all `t_ms` are browser `performance.now()`. Timelines come from timestamps,
  never frame indices. Frames carry `requestVideoFrameCallback` capture times.
- **Screen coords**: origin top-left of the full-screen stimulus area as the participant
  sees it, x right, y down. **Camera coords**: OpenCV (x right, y down, z toward participant);
  laptop screen is the plane z = 0; `screen_mm_to_camera` flips x.
- **Gaze angles**: MPIIGaze convention (`geometry/angles.py`); compute angular error from
  vectors. **Left/right** always = participant's own (`eye_r` appears image-left).
- Stored frames are **never mirrored** (only previews are).
- Head-pose signs (yaw + = participant's left, pitch + = up, roll + = clockwise in the raw
  image) are identical in `face.js` and `geometry/angles.py` — change both or neither.
- **Stimuli are static dots only**: no moving/pursuit target, and participants never press
  keys (the L/R letter probe was removed on purpose on 2026-11-04, contract 1.1). Only the
  operator uses keys (`Space`, `Esc`, `N`). Cover screen edges with dot grids, not motion.
- **Built-in sessions are short and run in one go** (adult ~1 min, child ~30 s, quick_check
  ~30 s; easy → hard, no breaks, only the first card waits for Space; later cards stay up
  for their reading time; no left/right look-away arrows and no named-picture (AOI) task —
  both removed on request, the block types stay for custom protocols). After each
  card, pause and head-motion block the head must be back at the position captured after
  the first card (`head.js`). `tests/test_protocol.py` pins the lengths — change both
  together.
- Labels are valid only in settled windows; consumers filter with `label_valid_face` and
  split **by participant** (`data/splits.py`).
- Pipeline outcomes: malformed input is rejected; input that can't support an analysis makes it
  `unavailable`; failing an eligibility rule is `excluded`; otherwise `ok` / `no_response` /
  `uncertain` / `undefined` — always with a reason. Thresholds are demonstration choices in
  `configs/metrics/*.yaml`. Displayed targets only support "agreement with intended looking".
  A model is never scored on anyone in its `trained_on`; a personal calibration is
  `calibrated_on`. Behavioural windows are cut at the trial end, and a prediction is measured
  only where its reference is known.
- Contract changes: adding columns/events is fine; renaming/removing bumps `SCHEMA_VERSION`
  and updates validator, docs and tests together. So the data files keep the project's old
  name: `app.pogbench_version`, the manifests' `pogbench_version`, schema `pogbench.schedule/1`.

## Rules

- **Git: never push.** Don't commit unless asked. Never commit recordings, frames, video,
  model files or `kaggle.json` (`.gitignore` covers `data/`, `*.mp4`, `*.task`, ...). The one
  exception is the home page's project film, `static/media/eye-gaze.mp4` (drawn faces, no
  participant footage), let in by name in `.gitignore`.
- **Consent is enforced in code** (`contracts/session.py: check_consent`, `export/kaggle.py`):
  recording consent required; minors need guardian consent + assent and are never public;
  `team_only` never exported. Don't weaken these. Never upload to Kaggle from code — the
  exporter only writes a local folder.
- **Cross-platform**: `pathlib` everywhere, `os.replace` for atomic writes, no shell-outs
  except in `hardware.py`/`manifest.py`. OS branching lives only in `hardware.py`. Torch
  device via `eyegaze.hardware.select_device()` (cuda > mps > cpu, `$EYEGAZE_DEVICE`).
- **Dependencies**: use `opencv-contrib-python` only (mediapipe needs it; a second OpenCV
  package breaks `cv2`). torch stays in the optional `train` extra (only `eyegaze blazegaze` and the
  Real-Time Estimator need it; scoring BlazeGaze runs in NumPy). BlazeGaze weights are pinned by commit + SHA-256 in
  `collect/assets.py` (`MODEL_ASSETS`) and live in `data/_cache`. `models/blazegaze/geometry.py`
  is the WebEyeTrack authors' preprocessing (MIT) — don't "fix" it: the weights depend on it. Browser JS loads MediaPipe
  only via `/vendor/...` (pinned in `collect/assets.py`), never straight from a CDN.
- **Recorder main thread**: during recording it only draws stimuli and grabs frames. Live QC
  uses a **CPU-delegate** FaceLandmarker (`prepareQcTracker` in `main.js`); the GPU tracker
  is for the face-check screen only — its synchronous GPU readback froze the whole page when
  the GPU process reset in testing. Warm up any new tracker before recording (first
  inference compiles shaders for seconds).
- **Fairness**: no absolute skin-brightness thresholds; distances from the iris (11.7 mm),
  not adult face size. Keep child profiles' wider thresholds.
- Plan guardrails: no Docker, databases, Hydra, DVC, MLflow, Lightning, dashboards, or
  plugin frameworks (a dict + decorator registry is enough).

## Working style

Adapted from the community `andrej-karpathy-skills` guidelines; the rules above win if they differ.

- **Say your assumptions.** If a request can be read two ways, name the reading you picked or
  ask; if a simpler approach would do, say so before building the bigger one.
- **Smallest change.** No features, options or abstractions nobody asked for; every changed
  line should trace back to the request (its docs and tests included).
- **Stay surgical.** Match the surrounding style; don't reformat, rename or refactor code next
  to your change. Mention unrelated dead code instead of deleting it.
- **Finish with a check.** A bug fix starts with a test that fails without it; say how you
  verified the change (`pytest`, `ruff`, the browser check).

## Testing expectations

- New logic gets a test with a known answer (geometry signs first — they take days to debug).
- Use `eyegaze.collect.simulate.simulate_session` for session fixtures; it goes through the
  real `SessionWriter`, so formats stay in sync.
- After touching `static/js/`, run the browser end-to-end check above.

## Open items (dataset workstream)

- Pilot one real `adult_standard` session on the M5 Pro and check: face-check hints point
  the right way, `timestamp_source` is `rvfc_captureTime`, effective fps ≈ 30, sync-flash
  latency in `data/derived/<id>/sync.json` is stable.
- Checkerboard-calibrate each recording laptop before recording others.
- Consent form + IRB question to Michael Wan before recording anyone outside the team.
