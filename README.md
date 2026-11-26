# Eye-Gaze

CS5330 class project: do the standard computer-vision gaze metrics agree with the gaze
measures psychologists use? Python package: `pogbench` (see [docs/PLAN.md](docs/PLAN.md)).

Team Members:
1. Shubham Gajjar
2. Samuel Gnanam
3. Bhavya Sree Pyla

## Quick start (macOS, Windows or Linux)

Needs [uv](https://docs.astral.sh/uv/) and Google Chrome.

```bash
uv sync                          # creates .venv with Python 3.12 and all dependencies
uv run pogbench doctor           # checks OS, hardware, browser, disk, assets
uv run pogbench fetch-assets     # face tracker for offline use (once)
uv run pogbench collect          # opens the app at http://localhost:8765: Record, View or Results
```

Everything runs from that one home page: **Record** a session, **View** any recording frame by
frame with its metrics (per frame on the image, and for the whole session), compare the gaze
estimates side by side on every recording (**Results**), and see every recording with its checks. Record the 30-second `quick_check` protocol
first, then a real session (`adult_standard` ~1 min or `child_friendly` ~30 s, each in one
go). Read [the recording guide](docs/dataset/collection_guide.md) before recording anyone.

## After recording

```bash
uv run pogbench validate data/raw                 # contract checks for every session
uv run pogbench annotate data/raw                 # landmarks, head pose, gaze labels, crops
uv run pogbench blazegaze data/raw                # BlazeGaze gaze model (needs: uv sync --extra train)
uv run pogbench evaluate configs/experiments/recorded_sessions.yaml   # metrics report → runs/
uv run pogbench export kaggle data/raw --out data/exports/v1 \
    --owner <kaggle-user> --slug webcam-gaze-cs5330   # consent-filtered, private by default
```

## Layout

```
src/pogbench/
  collect/      recorder: web UI (static/), server, protocols, writer, simulator   [A]
  viewer/       session viewer: frame player, overlays, timeline, metrics           [A]
  contracts/    data contracts shared by everyone (session, tables, trace, results)
  geometry/     angles, screen↔camera, intrinsics, gaze normalization
  preprocess/   labels from the stimulus log, MediaPipe face annotation, crops       [A]
  export/       Kaggle packaging                                                    [A]
  data/         session loader, participant splits, public dataset loaders         [A/C]
  models/       model adapter interface and registry                               [B]
  metrics/      CV metrics and psychometrics                                       [B/C]
  analysis/, report/, filters.py, events.py, calibration.py, runner.py             [C]
  hardware.py   OS / accelerator abstraction (cuda > mps > cpu)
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
