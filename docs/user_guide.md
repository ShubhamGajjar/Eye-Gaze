# Running the evaluation pipeline

```bash
uv run pogbench annotate data/raw                                    # stage 4 (once per session)
uv run pogbench evaluate configs/experiments/recorded_sessions.yaml  # stages 1–10 → runs/recorded_sessions/
uv run pogbench evaluate data/raw/<session>                          # quick run with the defaults
uv run pogbench metrics-example                                      # worked example vs hand-calculated answers
uv run pogbench train configs/experiments/recorded_sessions.yaml --participants P001,PFVLJJ   # optional stage 3
```

## What a run does

1. **Validate** each session (`pogbench validate` rules). A malformed session is *rejected* and
   listed with its errors; it is never scored.
2. **Data checks** on top of the validator: sync flash detected, capture-time stamps, camera
   intrinsics source, `frames.csv` order, possible duplicate participants.
3. **Reference**: displayed targets (`labels.parquet`), hand coding (`annotations.csv`) or a
   saved trace. Each carries the claim it supports.
4. **Predictions**: every variant in the experiment — raw model output first, then any filter or
   calibration as its own named variant. Model outputs are cached in `runs/_cache/` keyed by the
   session, the variant, the input hashes and the code, so a change to any of them recomputes.
5. **Measures**: spatial error against point targets; directional agreement (left / centre /
   right / off-screen per frame, with a confusion matrix, accuracy and Cohen's κ); behavioural
   measures per AOI trial (identical code on reference and prediction).
6. **Comparison and report**: `runs/<name>/report.md`, `measurements.csv`, `comparisons.csv`,
   `confusion.csv` (direction counts per session and prediction), `summary.json`, `plots/*.svg`
   (including `direction_<prediction>.svg` heatmaps), `predictions/` and `manifest.json` (code hash,
   git commit, input and output hashes, settings, Python and package versions).

## Reading the report

- **Read this first** says what the reference can and cannot show. Displayed targets give
  agreement with *intended* looking only.
- **Demonstration choices** are the thresholds used; none is a project requirement.
- Anything not `ok` says why: *rejected* (malformed input), *unavailable* (the input cannot
  support it), *excluded* (an eligibility rule), `uncertain`, `no_response`, `undefined`.
- Participant-level uncertainty and agreement statistics need at least
  `statistics.min_participants` people; below that the report says so instead of a number.
- `geometry_check` must pass (≈ 0 px). `noisy_oracle` rows are diagnostics, not models: an
  injected 100 ms delay must come back as ≈ 100 ms of pursuit lag (contract-1.0 sessions; 1.1 has
  static dots, so lag there is the dot-onset lag).

## Writing an experiment

See the docstring of `src/pogbench/runner.py` and `configs/experiments/recorded_sessions.yaml`.
Settings live in `configs/metrics/`; copy `demonstration.yaml` to change a threshold.
