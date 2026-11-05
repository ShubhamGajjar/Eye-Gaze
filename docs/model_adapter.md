# Model adapter (workstream B → pipeline)

Every model is wrapped so the pipeline calls it the same way. Interfaces:
`src/pogbench/models/base.py`. Register an adapter in `src/pogbench/models/adapters/<name>.py`
with `@MODELS.register("<name>")` and import it in `models/adapters/__init__.py`; then name it
in an experiment (`predictions: [{model: <name>, params: {...}}]`).

## Two kinds of model

**Image model** (`GazeModel`): normalized face crops in, gaze out. Declare an `AdapterSpec`:

| Field | Meaning |
|---|---|
| `input`, `input_size`, `channel_order` | `normalized_face` 224×224 RGB matches our crops (Zhang 2018, focal 960 px, 600 mm — MPIIFaceGaze / ETH-XGaze convention) |
| `normalization` | mean/std and any other preprocessing the model expects |
| `output` | `gaze_vector` (unit vectors in the normalized camera frame), `screen_px`, or `aoi_class` (left/right/away models stay categorical — no invented coordinates) |
| `pitchyaw_convention` | `mpiigaze` (see `geometry/angles.py`); state it if different |
| `trained_on` | dataset and participant ids, so the model is never scored on data it saw |

`predict(batch)` takes `(N, H, W, 3)` uint8 and returns `{"gaze": (N, 3)}` (plus optional
`"uncertainty"`). `models/image_runner.run_image_model` feeds it the crops from
`pogbench annotate`, de-normalizes with the stored rotation, starts the ray at the face centre
rebuilt from the landmarks, and intersects the screen. The `geometry_check` diagnostic runs the
dataset's own labels through exactly this path and scores ≈ 0 px on our recordings.

**Trace model** (`TraceModel`): anything that turns a session into a gaze trace directly.
`predict_session(SessionInputs) -> Prediction(trace, info)`, or `unavailable(reason)`.

## What every prediction must say

The trace (`contracts/trace.py`): `t_ms` on the session clock, `x_px`/`y_px` in CSS px of the
stimulus area, `status` ∈ `ok | blink | no_face | low_quality | uncertain | error | no_data`
(failed frames stay in the trace as unknown time, never dropped), optional `label`, and
`confidence` only with a stated meaning (NaN otherwise). The sidecar (`TraceInfo`) records the
model name, version, weights hash, `trained_on`, any calibration and its frames.

## Fitting rules

- **Personal calibration** is a declared step fitted only on the participant's calibration
  block; those frames are never scored (`calibration.py`, or the baseline's `personal` mode).
- **Training** uses participant-disjoint data only: `pogbench train` (or `mode: population`,
  leave-one-participant-out) records `trained_on`, and evaluation refuses those participants.
  CNN fine-tuning (tier 2, NEU cluster, `uv sync --extra train`) produces the same artifact.
- Filters (`filters.py`) are zero-phase and produce separately named variants; raw traces stay.

## Built-in models

| Name | What it is |
|---|---|
| `landmark_ridge` | **Baseline, not B's model:** ridge regression from iris position between the eye corners, head pose and face position to the screen; personal calibration or a population map. A floor a real model should beat |
| `geometry_check` | Diagnostic: replays the dataset's gaze labels through the image-model path; must be ≈ 0 px |
| `noisy_oracle` | Diagnostic: the reference plus a declared offset, delay, jitter or dropout |

## Checklist for B

- [ ] Pick 2–3 models with distinct error profiles; for each, the weights source, licence,
      training data and its overlap with our participants.
- [ ] Wrap one runnable model as an adapter and run it on the pilot recording
      (`uv run pogbench evaluate configs/experiments/recorded_sessions.yaml` after adding it).
