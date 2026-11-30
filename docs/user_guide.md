# Running the evaluation pipeline

The pipeline runs in five stages, and the package folders follow them: `collect/` and
`preprocess/` (1 data collection), `checks/` (2 checks and audits), `training/` (3 training),
`evaluation/` (4 testing and evaluation) and `tuning/` (5 tuning).

```bash
# 1 data collection: prepare each recording once
uv run pogbench annotate data/raw                                    # labels, landmarks, crops
uv run pogbench blazegaze data/raw                                   # BlazeGaze features (--extra train)
# 2 checks and audits
uv run pogbench validate data/raw                                    # data contract (evaluate re-checks)
# 3 training (optional)
uv run pogbench train configs/experiments/recorded_sessions.yaml --participants P001,PFVLJJ
# 4 testing and evaluation
uv run pogbench evaluate configs/experiments/recorded_sessions.yaml  # → runs/recorded_sessions/
uv run pogbench evaluate data/raw/<session>                          # quick run with the defaults
uv run pogbench metrics-example                                      # worked example vs hand-calculated answers
# 5 tuning
uv run pogbench tune configs/experiments/tune_blazegaze.yaml         # → runs/tune_blazegaze-tuning/
```

## What a run does

1. **Validate** each session (`pogbench validate` rules). A malformed session is *rejected* and
   listed with its errors; it is never scored.
2. **Data checks** on top of the validator: sync flash detected, capture-time stamps, camera
   intrinsics source, `frames.csv` order, possible duplicate participants.
3. **Reference**: displayed targets (`labels.parquet`), hand coding (`annotations.csv`) or a
   saved trace. Each carries the claim it supports.
4. **Predictions**: every variant in the experiment — raw model output first, then any filter or
   calibration as its own named variant. A variant's name holds everything that changes its
   numbers (model, artifact, population ridge, parameters, filter, calibration); two variants
   with the same name are refused. Model outputs are cached in `runs/_cache/` keyed by the
   session and participant, the variant, the model's parameters (including any population map
   or artifact and who it was trained on), the session and `annotate` files, and the code, so a
   change to any of them recomputes. A model is never scored on a participant in its
   `trained_on` — fresh, cached, a saved trace or an image model alike; a personal calibration
   on the participant's own calibration block is recorded as `calibrated_on` instead. Population
   models (leave-one-participant-out) never train on an id flagged as possibly the same person
   as the one held out. Image models (`GazeModel`) go through `run_image_model` automatically.
5. **Measures**: spatial error against point targets; directional agreement (left / centre /
   right / off-screen per frame, with a confusion matrix, accuracy and Cohen's κ); behavioural
   measures per AOI trial (identical code on reference and prediction).
6. **Comparison and report**: `runs/<name>/report.md`, `measurements.csv`, `comparisons.csv`,
   `confusion.csv` (direction counts per session and prediction), `summary.json`, `plots/*.svg`
   (including `direction_<prediction>.svg` heatmaps), `predictions/` and `manifest.json` (code hash,
   git commit, hashes of every input — session files, `annotate` outputs, model artifacts — and
   output, settings, Python and package versions; `summary.json` says which predictions came
   from the cache). `--out` must be a new folder, an empty one or an earlier run: anything else
   is refused, never deleted.

One session's problem (a missing trace or hand-coding file, a malformed `annotations.csv` or AOI
layout) makes that session's reference or variant *unavailable* with the reason; the run goes on.

## Reading the report

- **Read this first** says what the reference can and cannot show. Displayed targets give
  agreement with *intended* looking only.
- **Demonstration choices** are the thresholds used; none is a project requirement.
- Anything not `ok` says why: *rejected* (malformed input), *unavailable* (the input cannot
  support it), *excluded* (an eligibility rule), `uncertain`, `no_response`, `undefined`.
- Participant-level uncertainty and agreement statistics need at least
  `statistics.min_participants` people; below that the report says so instead of a number.
- `geometry_check` must pass (< 0.5 px and no data loss in *every* session). It only has samples
  at point targets, so it is scored for direction on point-target frames only (it must reach
  100%), and its behavioural rows — and its direction against hand coding — say "not applicable". `noisy_oracle` rows are diagnostics,
  not models: an injected 100 ms delay must come back as ≈ 100 ms — pursuit lag in contract-1.0
  sessions, dot-onset lag in 1.1 (the oracle follows the displayed dot on every frame that shows
  one, not only settled frames). A lag that cannot be pinned down is *unavailable* with the
  reason, never a confident number.
- Bias and MAE weight each participant equally (trials are averaged within a person first).

## Tuning (stage 5)

`pogbench tune EXPERIMENT` tries prediction settings and keeps the best one by a single metric,
without ever evaluating the test participants:

1. The experiment's `tune:` block lists four things:
   - `dev_participants`: the people used to choose;
   - `objective`: the metric to rank by. The default is `error_deg_median`; the others are
     `error_px_median`, `precision_rms_s2s_deg`, `data_loss`, `direction_kappa` and
     `direction_accuracy`;
   - `base`: the prediction to tune;
   - `grid`: the settings to try (`calibration`, `filter`, `ridge`, `mode` or `params.<name>`).
     `null` leaves a setting out.
2. Every combination becomes a candidate. All candidates are scored in one evaluation run on the
   dev sessions only, saved in `runs/<name>-tuning/` with the usual report. The ranking goes into
   `tuning.csv` and `tuning.json`.
3. `best.yaml` is an experiment over the test sessions only, holding the winner and the untuned
   base. Run it once, at the end: `uv run pogbench evaluate runs/<name>-tuning/best.yaml`.

Metric definitions (the settings YAML) are never tuned. Tuning refuses to run in two cases:
when everyone is in `dev_participants`, and when a dev id and a test id may be the same person.
`pogbench evaluate` refuses an experiment that has a `tune:` block. For an example, see
`configs/experiments/tune_blazegaze.yaml`.

## Writing an experiment

See the docstring of `src/pogbench/evaluation/runner.py` and `configs/experiments/recorded_sessions.yaml`.
Settings live in `configs/metrics/`; copy `demonstration.yaml` to change a threshold.
