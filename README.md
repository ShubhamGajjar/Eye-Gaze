# Eye-Gaze

CS5330 class project: do the standard computer-vision gaze metrics agree with the gaze
measures psychologists use? Python package: `eyegaze` (see [docs/PLAN.md](docs/PLAN.md)).

Team Members:
1. Shubham Gajjar
2. Samuel Gnanam
3. Bhavya Sree Pyla

## Quick start (macOS, Windows or Linux)

Needs [uv](https://docs.astral.sh/uv/) and Google Chrome.

```bash
uv sync                          # creates .venv with Python 3.12 and all dependencies
uv run eyegaze doctor            # checks OS, hardware, browser, disk, assets
uv run eyegaze fetch-assets      # face tracker for offline use (once)
uv run eyegaze                   # opens the app at http://localhost:8765: Record, Viewer, Results or Real-Time Estimator
```

**Real-Time Estimator** (the gaze model live on whoever sits at the webcam): a page of the app,
with Record's camera and face check, then 9 dots to calibrate, then a dot follows your eyes over
the screen's 3 × 3 tiles. Press **T** for a dot test (a dot in each tile, about 18 s): it scores
the live estimate with the same 9 measures and settings as the Results page. It runs the same
BlazeGaze as the Viewer and Results, so it needs `uv sync --extra train` (PyTorch).
The camera is on only while that page uses it. No video is saved; the last calibration is kept in
the browser, so next time you can skip straight to the live estimate. Recordings come from **Record**.

Everything runs from that one home page: **Record** a session, open any recording in the **Viewer** frame by
frame with its metrics (per frame on the image, and for the whole session), compare the gaze
estimates side by side on every recording (**Results**). The Viewer also lists every recording with its checks. Record the 30-second `quick_check` protocol
first, then a real session (`adult_standard` ~1 min or `child_friendly` ~30 s, each in one
go). Read [the recording guide](docs/dataset/collection_guide.md) before recording anyone.

## After recording: the pipeline, in order

```bash
# 1 data collection: prepare what was recorded
uv run eyegaze annotate data/raw                  # landmarks, head pose, gaze labels, crops (or Annotate in the viewer)
uv run eyegaze blazegaze data/raw                 # BlazeGaze eye features (needs: uv sync --extra train)
# 2 checks and audits
uv run eyegaze validate data/raw                  # contract checks for every session
# 3 training (optional population baseline; per-person calibrations are fitted inside evaluate)
uv run eyegaze train configs/experiments/recorded_sessions.yaml --participants P001,PFVLJJ
# 4 testing and evaluation
uv run eyegaze evaluate configs/experiments/recorded_sessions.yaml    # metrics report → runs/
# 5 tuning: choose settings on dev participants, then score the winner once on the locked test
uv run eyegaze tune configs/experiments/tune_blazegaze.yaml           # → runs/<name>-tuning/best.yaml
```

Sharing the dataset (stage 1): `uv run eyegaze export kaggle data/raw --out data/exports/v1
--owner <kaggle-user> --slug webcam-gaze-cs5330` (consent-filtered, private by default, never
uploads). `uv run eyegaze --help` lists every command grouped by stage.

## Layout

The package folders follow the pipeline order.

```
src/eyegaze/
  1 data collection
    collect/      recorder: web UI (static/), server, protocols, writer, simulator      [A]
    preprocess/   labels from the stimulus log, MediaPipe face annotation, crops         [A]
    export/       Kaggle packaging (consent-filtered, local folder only)                 [A]
  2 checks and audits
    checks/       contract validator, image quality and sync flash, pipeline audits      [A/C]
  3 training
    training/     population baseline training, per-person calibration                   [C]
  4 testing and evaluation
    evaluation/   runner (the evaluation module), metrics/, analysis/, report/,           [B/C]
                  reference and trial timelines, filters
  5 tuning
    tuning/       try settings on dev participants, rank them, score the winner once     [C]
  shared
    models/       model adapters (baseline, BlazeGaze, diagnostics) and registry         [B]
    viewer/       session viewer and Results page                                        [A]
    contracts/    data contracts shared by everyone (session, tables, trace, results)
    geometry/     angles, screen↔camera, intrinsics, gaze normalization
    data/         session loader, participant splits, public dataset loaders            [A/C]
    hardware.py   OS / accelerator abstraction (cuda > mps > cpu)
realtime/       standalone live gaze tracker (TensorFlow, own env), not part of the app      [B]
configs/        protocols, metric spec, experiments (see configs/README.md)
docs/           plan, data contract, dataset guides, hardware notes
examples/       session_example — a tiny simulated session in the contract format
tests/          `uv run pytest`
```

Recordings (`data/`) never go in git.

## Docs

- [docs/PLAN.md](docs/PLAN.md) — project plan
- [docs/data_contract.md](docs/data_contract.md) — the session folder format
- [docs/dataset/collection_guide.md](docs/dataset/collection_guide.md) — operator checklist
- [docs/dataset/design_notes.md](docs/dataset/design_notes.md) — why 30 fps, timestamps, fairness
- [docs/dataset/kaggle_release.md](docs/dataset/kaggle_release.md) — consent, IRB, uploading
- [docs/hardware.md](docs/hardware.md) — macOS / Windows / Linux / GPU notes
