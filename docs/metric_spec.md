# Metric spec (workstream B)

Everything here is a **demonstration definition** until B and the client agree on the real
ones. The code is `src/pogbench/metrics/psycho.py` (behavioural, per AOI trial) and
`src/pogbench/metrics/cv.py` (spatial); thresholds live in `configs/metrics/*.yaml` and are
printed in every report under "Demonstration choices".

## Anchor events in our recordings

`events.csv` offers `segment_start` (target onsets, saccade jumps), `cue_on` / `cue_spoken`
(spoken AOI cues) and `sync_flash_on`. Targets are static dots only (no smooth pursuit), so lag /
time-shift measures use dot onsets.

## How a metric is defined

Each metric needs all of these, written down before anyone looks at test results:

| Field | Example (latency) |
|---|---|
| Formula and units | time from the anchor to the start of the first qualifying target look, ms |
| Window and anchor event | search `[anchor, anchor + 1800 ms)` — the recorder's AOI look period (the worked example uses 2000 ms); anchor `cue_spoken` (→ `cue_noun_onset` when logged) |
| Denominator | — (for proportion: target ÷ (target + distractor)) |
| Missing-data rule | unknown time is unknown (two-scenario rule below) |
| No-response rule | `no_response` only if no qualifying look *could* have happened |
| Eligibility | coverage ≥ 0.5; trial starts on a distractor |
| Aggregation | per trial → per participant (equal weight) → across participants |
| Reference types it needs | synthetic, human coding, tracker — **not** displayed targets |
| Hand-calculated example | worked example, trials 1–4 |

To add a metric: one function with `@behavioural_metric("name", [(output, unit)])` in
`metrics/psycho.py` and a hand-calculated test in `tests/test_psycho.py`. The same function runs
on the reference and on every prediction, so differences come from the data, not the code.

## Shared rules

- **Time.** Each sample covers `[t_i, t_i + min(t_{i+1} − t_i, max_sample_gap_ms))`; time no
  sample covers is unknown. Timelines come from timestamps, never frame counts.
- **States** stay distinct: an AOI id, `elsewhere` (on screen, outside AOIs), `offscreen`, and the
  unknown states `blink`, `track_fail` (no face, low quality, model error) and `no_data`.
- **Coverage** = observed time ÷ window length (observed = AOIs + elsewhere + off screen).
- **Outcomes.** Data that is present but malformed is *rejected* (file, row, problem). Valid
  input that cannot support an analysis makes it *unavailable*, with the reason. A trial that
  fails an eligibility rule is *excluded*, with the reason. An analysis that ran is `ok`,
  `no_response`, `uncertain` (with the possible range) or `undefined` (zero denominator).
- **Claims.** Against displayed targets a comparison means "agreement with *intended* looking,
  assuming the participant complied" — never verified dwell time — and the reference has no
  coverage (a target log is not gaze tracking).

## The four demonstration metrics

| Metric | Definition | Special outcomes |
|---|---|---|
| `coverage` | observed time ÷ window | unavailable for displayed targets |
| `dwell_*_ms` (target, distractor, elsewhere, offscreen) | observed time in that state in the window | excluded below the coverage threshold |
| `prop_target` | target ÷ (target + distractor) | `undefined` when the denominator is 0 |
| `latency_ms` | first look with ≥ `min_look_ms` continuous target time, completed inside the search window, on trials that start on a distractor | `no_response`, `uncertain`, `excluded` (started on target or elsewhere), unavailable for displayed targets |

**Latency and missing data (two-scenario rule).** The first qualifying look is found twice: once
assuming every unknown stretch was on the target (earliest possible) and once assuming it was
not (first certain). Same answer → a value; neither finds a look → `no_response`; otherwise
`uncertain` with both possibilities. So 100 ms on target → 100 ms missing → 100 ms on target is
`uncertain` (one 300 ms look or two glances), while a gap *after* a clearly observed first look
changes nothing.

## Hand-calculated cases (the worked example)

`examples/metrics_example`, run with `uv run pogbench metrics-example`. Two AOIs (`ball` left,
`star` right), 100 ms samples, cue 1.5 s into each 4.5 s trial, window `[cue, cue + 2000)`.
Times below are relative to the cue.

| Trial | Reference | Prediction | Answers (reference → prediction, error) |
|---|---|---|---|
| 1 (target star) | ball until +600, then star | ball until +800, star until +1400, no face +1400…+1600, star | latency 600 → 800 (+200 ms, the built-in delay); target dwell 1400 → 1000 (−400 = −200 delay −200 lost face); distractor 600 → 800; prop 0.700 → 0.556; coverage 1.00 → 0.90 |
| 2 (target ball) | star throughout | star, one 100 ms ball sample at +500, one between the objects at +1200 | latency `agree_no_response` (100 ms < 200 ms); target dwell 0 → 100; elsewhere 0 → 100; prop 0 → 0.053 |
| 3 (target star) | ball until +500, then star | ball until +300, no face +300…+1000, dropped frames +1000…+1600, star | prediction coverage 0.35 < 0.5 → dwell, prop and latency `excluded` → `not_compared` |
| 4 (target star) | ball until +800, then star | ball until +800, star 100 → no face 100 → star 100, back to ball | latency `uncertain` (800 ms if the gap was on target, otherwise no look) → `not_compared`; target dwell 1200 → 200; prop 0.600 → 0.105; coverage 0.95 |

Summary: target dwell bias −433 ms, MAE 500 ms (3 trials); prop bias −0.196, MAE 0.231;
latency 1 numeric pair (+200), 1 agreed no-response, 2 not compared; coverage bias −0.20.
`expected.json` holds the exact numbers and `tests/test_pipeline.py` checks them.

## Directional agreement — "is the person looking the right way?" (`metrics/direction.py`)

Each scored frame gets a class for the reference and for the prediction: the **left**, **centre**
or **right** third of the stimulus area, or **off-screen** (outside it, or a sample labelled
`away`; AOI-labelled samples take their AOI's centre). The prediction can also be **no
prediction** (blink, lost face, model error, dropped frame), so failures stay in the matrix. This
is the coarse code psychologists hand-code from video (left / right / away), reported the way
inter-coder reliability is:

| Output | Definition |
|---|---|
| confusion matrix | reference class (rows) × predicted class (columns), frame counts; `confusion.csv`, report table, `plots/direction_*.svg` |
| directional accuracy | diagonal ÷ all scored frames (*no prediction* counts as wrong) |
| accuracy among predicted | diagonal ÷ frames with a prediction |
| no-prediction rate | *no prediction* ÷ all scored frames |
| Cohen's κ | chance-corrected agreement on frames with a prediction |
| recall / precision | per class: diagonal ÷ row total / diagonal ÷ column total |

Scope: usable reference frames outside the calibration block (as for spatial errors); each paired
with the nearest prediction within `spatial.max_pair_dt_ms`. Across sessions the matrix is pooled
in frames and accuracy is averaged per participant (CIs need ≥ 5 people). `direction.boundary_margin`
(demonstration choice, default 0) leaves out reference frames that close to a third's edge.

**Hand-calculated case (worked example, 180 frames at 100 ms):**

| reference ↓ / predicted → | left | centre | right | off-screen | no prediction |
|---|---|---|---|---|---|
| left (64) | 62 | 0 | 0 | 0 | 2 |
| right (116) | 22 | 1 | 79 | 0 | 14 |

Trial 1's late shift gives 2 right→left and its lost face 2 *no prediction*; trial 2's stray
samples give 1 right→left and 1 right→centre; trial 3 loses 7 frames to the face and 6 to dropped
frames; trial 4's return to the ball gives 19 right→left plus 1 lost frame. Accuracy 141/180 =
0.783 (0.860 of predicted frames), no prediction 16/180, κ = 9858/13630 = 0.723, recall left 0.969 /
right 0.681, precision left 0.738 / centre 0 / right 1.0 — all checked by `pogbench metrics-example`.

## Spatial metrics (`metrics/cv.py`)

Scored on usable target frames outside the calibration block (that block is reported as an
in-sample fit): frames, data loss, median/mean error in px, mm and degrees (from the per-frame
iris distance), accuracy (mean error), bias x/y, precision (RMS sample-to-sample during
fixations) and lag from cross-correlation (positive = prediction behind): `onset_lag_ms` from
the dot jumps (how long after each new dot the prediction arrives — it includes the person's own
saccade latency), and `lag_ms` on pursuit for contract-1.0 sessions that still have a moving dot.

## Checklist for B

- [ ] Choose the real thresholds (0.5 coverage may be too lenient; they can differ per metric:
      `per_metric: {latency_ms: {min_coverage: 0.75}}`).
- [ ] Confirm or change each rule above, especially the window, the denominator and the
      latency start rule; add the metrics the client needs (first look, shifts, longest look).
- [ ] Check every number in `examples/metrics_example/expected.json` by hand.
- [ ] Agree the anchor with A (`cue_noun_onset`).
