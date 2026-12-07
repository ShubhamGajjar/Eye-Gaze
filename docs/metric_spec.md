# Metric spec (workstream B)

Everything here is a **demonstration definition** until B and the client agree on the real
ones. The code is `src/eyegaze/evaluation/metrics/psycho.py` (behavioural, per AOI trial) and
`src/eyegaze/evaluation/metrics/cv.py` (spatial); thresholds live in `configs/metrics/*.yaml` and are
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
| Window and anchor event | search `[anchor, anchor + 1800 ms)` cut at the trial end — the recorder's AOI look period (the worked example uses 2000 ms); anchor `cue_spoken` (→ `cue_noun_onset` when logged) |
| Denominator | — (for proportion: target ÷ (target + distractor)) |
| Missing-data rule | unknown time is unknown (two-scenario rule below) |
| No-response rule | `no_response` only if no qualifying look *could* have happened |
| Eligibility | coverage ≥ 0.5; trial starts on a distractor |
| Aggregation | per trial → per participant (equal weight) → across participants |
| Reference types it needs | synthetic, human coding, tracker — **not** displayed targets |
| Hand-calculated example | worked example, trials 1–4 |

To add a metric: one function with `@behavioural_metric("name", [(output, unit)])` in
`evaluation/metrics/psycho.py` and a hand-calculated test in `tests/test_psycho.py`. The same function runs
on the reference and on every prediction, so differences come from the data, not the code.

## Shared rules

- **Time.** Each sample covers `[t_i, t_i + min(t_{i+1} − t_i, max_sample_gap_ms))`; time no
  sample covers is unknown. Timelines come from timestamps, never frame counts.
- **Window.** `[anchor + start, anchor + end)`, **cut at the trial end**: after it the trial is
  over, so that time is neither looking nor missing data. (The recorder ends an AOI trial
  1800 ms after `cue_on`; `cue_spoken` comes later, so an uncut window would always run past
  the trial and turn clean trials `uncertain`.) Windows and sample gaps can differ per metric
  (`per_metric: {latency_ms: {window_ms: [300, 1800]}}`); the anchor cannot.
- **Same time on both sides.** A prediction is measured only over the part of the window its
  reference is known, so a comparison never sets one side's dwell against a shorter stretch on
  the other. Against displayed targets that is the *instructed span* (the recorder names the
  object from 500 ms after the cue, and only while the face is visible); with hand coding it
  is the coded time. For latency the rest of the search counts as unknown.
- **States** stay distinct: an AOI id, `elsewhere` (on screen, outside AOIs), `offscreen`, and the
  unknown states `blink`, `track_fail` (no face, low quality, model error) and `no_data`.
- **Coverage** = observed time ÷ window length (observed = AOIs + elsewhere + off screen).
- **Outcomes.** Data that is present but malformed is *rejected* (file, row, problem). Valid
  input that cannot support an analysis makes it *unavailable*, with the reason. A trial that
  fails an eligibility rule is *excluded*, with the reason. An analysis that ran is `ok`,
  `no_response`, `uncertain` (with the possible range) or `undefined` (zero denominator).
- **Claims.** Against displayed targets a comparison means "agreement with *intended* looking,
  assuming the participant complied" — never verified dwell time — and the reference has no
  coverage measure (a target log is not gaze tracking). Its eligibility rule uses the
  instructed span instead: a trial whose instruction covers less than `min_coverage` of the
  window is excluded. Latency eligibility is judged on the latency search span.
- **Aggregation.** Trial → participant → across participants: the reported bias and MAE
  average each person's trials first, so everyone counts equally (`trial_bias` / `trial_mae`
  in `summary.json` pool the trials instead).

## The demonstration metrics

| Metric | Definition | Special outcomes |
|---|---|---|
| `coverage` | observed time ÷ window | unavailable for displayed targets |
| `dwell_*_ms` (target, distractor, elsewhere, offscreen) | observed time in that state in the window | excluded below the coverage threshold |
| `prop_target` | target ÷ (target + distractor); on dot trials target ÷ observed time | `undefined` when the denominator is 0 |
| `latency_ms` | first look with ≥ `min_look_ms` continuous target time, completed inside the search window, on trials that start on a distractor (dot trials: off the dot) | `no_response`, `uncertain`, `excluded` (started on target or elsewhere), unavailable for displayed targets |
| `look_count`, `longest_look_ms`, `mean_look_ms` | looks at the target in the window (below) | `no_response` (no look: longest and mean), `uncertain`, `excluded` below the coverage threshold, unavailable for displayed targets |
| `shift_count` | changes between on and off the target in the window (below) | as for looks |

**Looks and shifts.** The window is cut into stretches on and off the target. Time off the
target shorter than `min_look_ms` between two stretches on it does not end a look (a glance away,
or a dropped frame); time on it that lasts less than `min_look_ms` is not a look. A look's length
runs from its first to its last moment on the target. A shift is a change between a stretch on
and a stretch off the target: the stretch the window starts in counts whatever its length (it is
where the gaze was at the anchor), a last stretch off shorter than `min_look_ms` does not (the
gaze had not yet looked away). "Off" is every known state other than the target (distractor,
elsewhere, off screen). Missing data: everything is counted with the unknown time off the target
and again with it on; a value needs both to agree and, for the counts and the mean, no unknown
stretch of `min_look_ms` or more (it could hide a look of its own). Otherwise `uncertain` with
both values. Someone who looks from the old place to the target and stays gives 1 look, 1 shift.

## Dot trials — the looking measures on every recording (`events.dot_trials_from_session`)

The built-in protocols have no picture trials, so the viewer also gives the measures per dot:
each dot outside the calibration block (the estimate is fitted to those) is a trial from the
frame that draws it (the anchor) to the frame that replaces or hides it, from `stimulus.csv`
(+ the display latency `annotate` used). Its one AOI is a circle of `dot_aoi_radius_deg` (3°,
demonstration) of visual angle around the dot's centre at the session's median viewing distance;
off the circle is `elsewhere`, and there is no distractor. The window is `window_ms` from the
onset, cut at the dot's end. They are measured on the **estimate alone**: a displayed dot says
where to look, not where or when the eyes went, so there is no reference value to compare with.
Read them against compliance: someone following the dots gives a time to initiate of a few
hundred ms (their saccade latency plus the estimate's delay), one look and one shift per dot.
The viewer averages each measure over the dots where it is `ok` (each dot counts equally) and
lists every dot. Not yet in the `eyegaze evaluate` report.

**Latency and missing data (two-scenario rule).** The first qualifying look is found twice: once
assuming every unknown stretch was on the target (earliest possible) and once assuming it was
not (first certain). Same answer → a value; neither finds a look → `no_response`; otherwise
`uncertain` with both possibilities. So 100 ms on target → 100 ms missing → 100 ms on target is
`uncertain` (one 300 ms look or two glances), while a gap *after* a clearly observed first look
changes nothing.

## Hand-calculated cases (the worked example)

`examples/metrics_example`, run with `uv run eyegaze metrics-example`. Two AOIs (`ball` left,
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

## Directional agreement — "is the person looking the right way?" (`evaluation/metrics/direction.py`)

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

**3 × 3 tiles (`grid="tiles"`).** The same outputs with the screen also cut into thirds by height:
nine tiles (`top-left`, `top-centre`, … `bottom-right`) plus off-screen and no prediction. The
reference class is the tile holding the dot's centre, the prediction's is the tile holding the
estimate; a tile's column is always the third above. `boundary_margin` then also drops frames
that close (as a fraction of the height) to the two lines across. Shown in the viewer (per frame
and per session); not yet a row in the `eyegaze evaluate` report. Dots placed near a line (the
edge dots at 30 % / 70 % are ~3 % of the screen from it) flip tile with a few millimetres of error.

**Hand-calculated case (worked example, 180 frames at 100 ms):**

| reference ↓ / predicted → | left | centre | right | off-screen | no prediction |
|---|---|---|---|---|---|
| left (64) | 62 | 0 | 0 | 0 | 2 |
| right (116) | 22 | 1 | 79 | 0 | 14 |

Trial 1's late shift gives 2 right→left and its lost face 2 *no prediction*; trial 2's stray
samples give 1 right→left and 1 right→centre; trial 3 loses 7 frames to the face and 6 to dropped
frames; trial 4's return to the ball gives 19 right→left plus 1 lost frame. Accuracy 141/180 =
0.783 (0.860 of predicted frames), no prediction 16/180, κ = 9858/13630 = 0.723, recall left 0.969 /
right 0.681, precision left 0.738 / centre 0 / right 1.0 — all checked by `eyegaze metrics-example`.

## Spatial metrics (`evaluation/metrics/cv.py`)

Scored on usable target frames outside the calibration block (that block is reported as an
in-sample fit): frames, data loss, median/mean error in px, mm and degrees (from the per-frame
iris distance), accuracy (mean error), bias x/y and precision (RMS sample-to-sample during
fixations). Each reference sample takes its block role, phase and distance from the nearest
camera frame within `spatial.max_pair_dt_ms`, never from an exact timestamp match, so a
reference on its own clock (an external tracker) cannot have its calibration block scored;
samples with no frame nearby are counted as `unscored_samples`.

Lag (positive = prediction behind):

- `onset_lag_ms` (contract 1.1, static dots): for each dot jump, when the prediction crosses
  halfway from the old dot to the new one and stays past it for `onset_stable_samples` samples,
  interpolated between the samples around the crossing; the median over jumps, with
  `onset_lag_iqr_ms` and `onset_jumps_timed`. A jump whose crossing falls in a gap, that the
  prediction had already reached, or that is not reached within `onset_lag_max_ms`, is left out
  and counted — never guessed. It includes the person's own saccade latency.
- `lag_ms` (contract-1.0 pursuit): cross-correlation within ±`pursuit_lag_max_ms`. It is
  *unavailable* when the correlation is flat around its peak (gaps hide the lag), peaks at the
  edge of the search, or is weaker than `lag_min_r`.
- Either lag is *unavailable* below `lag_min_plausible_ms` (−50 ms, a demonstration choice): a
  prediction that runs ahead of the dot is not fast, it is spatially distorted (a weak
  population model gave −90 ms on our recordings), so the number would not be a timing measure.

## Checklist for B

- [ ] Choose the real thresholds (0.5 coverage may be too lenient; they can differ per metric:
      `per_metric: {latency_ms: {min_coverage: 0.75}}`).
- [ ] Confirm or change each rule above, especially the window, the denominator and the
      latency start rule; check the demonstration looks and shifts (first look, shifts,
      longest look) against what the client means by them.
- [ ] Check every number in `examples/metrics_example/expected.json` by hand.
- [ ] Agree the anchor with A (`cue_noun_onset`).
- [ ] Decide the window start: looking-while-listening work commonly scores 300–1800 ms after
      the noun, because earlier shifts are not responses to it; ours starts at 0.
- [ ] Decide a minimum latency (draft Peekbank guidance suggests about 400 ms).
- [ ] Decide how short a gap can be bridged: at 30 fps one dropped frame leaves 16.7 ms of
      unknown time, which makes about 13% of fully observed trials `uncertain` at 2% drops.
- [ ] Decide a minimum target + distractor time for `prop_target` (one frame on an object
      can give 1.0 today).
- [ ] Dot trials: choose the circle (`dot_aoi_radius_deg`, 3° today, vs the estimate's 1–4°
      median error) and whether latency should bridge gaps shorter than a look as looks do: at
      26 fps a third of frame gaps are ~60 ms > `max_sample_gap_ms` (50), and each leaves ~10 ms
      unknown, which makes latency `uncertain` on those recordings.
