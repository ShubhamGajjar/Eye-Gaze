# What the pipeline needs from the dataset (for workstream A)

Draft from workstream C after running the pipeline on the first three recordings (`P001`,
`PFCRUH`, `PFVLJJ`, all contract-1.0 `quick_check`) and merging contract 1.1 (2026-11-05). The
data contract is in good shape: the spatial half of the pipeline runs on it unchanged, and the
geometry check (replaying the dataset's own gaze labels through the screen mapping) lands on
the target to within 0.00002 px. The items below are what stands between the recordings and
**behavioural** results the client can trust.

Everything here is a proposal. Adding columns, events and files is backwards compatible;
the one rename is marked and needs the team's agreement (CLAUDE.md, "Contract changes").

## What contract 1.1 changed for the pipeline

| Change in 1.1 | Effect on the pipeline |
|---|---|
| L/R attention probe removed | `usable_label_mask` is now just `label_valid_face`; 1.0 sessions still drop failed-probe trials |
| Smooth pursuit removed (static dots only) | Pursuit lag exists only for 1.0 sessions; new **dot-onset lag** (`onset_lag_ms`) measures how long after each dot jump the prediction arrives |
| Head-position guard (`head_reference` / `head_check`) | Good for data quality; `head_check` frames are never labels, so nothing to change |
| Sessions ~1 min; AOI look period 1800 ms | Demonstration window is now `[cue, cue + 1800 ms)`; the report warns when a window runs past a trial's end |
| Named-picture (AOI) task removed from the built-ins (2026-11-26) | New built-in recordings have no AOI trials, so behavioural measures are *unavailable* on them (the report says why); earlier 1.1 recordings have 3 (`adult_standard`) or 1 (`quick_check`) |
| Look-away block removed from the built-ins | Off-screen detection can only be checked from custom protocols or hand coding |
| Quick-gaze features: face position and squared terms dropped | The `landmark_ridge` baseline uses the same features now (feature version 2) |
| 1.0 sessions still load and validate | The pipeline flags them as contract 1.0, so results are not mixed silently with 1.1 |

## Fix before recording anyone else (a re-run cannot repair these)

| # | Issue | Why it matters | Proposed change |
|---|---|---|---|
| 1 | No record of where people actually looked — only where they were asked to look | Latency and look durations are *unavailable* against displayed targets; dwell is only "agreement with intended looking" | Hand coding: `annotations.csv` (below) and a coding mode in the viewer; two coders on ~25 % of AOI and saccade trials |
| 2 | `cue_spoken` is when speech synthesis *starts*; the noun comes later, and machines without voices fall back to a tone | The anchor for latency and the analysis window is off by an unknown, voice-dependent amount | Pre-recorded audio clips with a measured noun onset, played with Web Audio; log `cue_noun_onset` with `t_uncertainty_ms` |
| 3 | Sync flash not detected in 6/6 flashes (contrast 0.5–4.2 < 5); `display_latency_ms_used = 0` | Display-to-camera delay is unknown, silently | Measure the flash on the face region (not the whole frame), lengthen or repeat it; `annotate` and `validate` warn when sync is unmeasured |
| 4 | Built-in sessions now have **no** AOI trials (picture task removed on request; earlier 1.1 `adult_standard` had 3) | No behavioural measures from new built-in recordings | A separate behavioural protocol (custom, 24–32 `aoi` trials) run after the 1-minute session, or EVE / hand coding |
| 5 | `P001` and `PFCRUH`: same device and operator, 6 min apart, distance 544 vs 553 mm, iris 29.5 vs 29.0 px | Looks like one person under two IDs; `splits.py` would put them on both sides (the pipeline warns) | A participant registry kept offline; the recorder picks an existing ID |
| 6 | Only contract-1.0 `quick_check` sessions so far | Nothing recorded with the 1.1 protocols yet | One full 1.1 `adult_standard` pilot after 1–5 |

## Fix in code (existing recordings can be re-run)

| # | Issue | Proposed change |
|---|---|---|
| 7 | "Usable label" was defined three ways (`target_trace` used `label_valid` only) | **Done in C's code:** `contracts.trace.usable_label_mask`, used by `target_trace`, the baseline and calibration. Suggest a `label_usable` column in `labels.parquet` with the same rule |
| 8 | Camera intrinsics are `fov_prior` in every session; `data/devices/mbp5/calibration` has 2 photos | 15–20 checkerboard views per laptop (`pogbench calibrate-camera`); angular errors and crops are approximate until then |
| 9 | `frames.csv` rows are not in frame order (row 0 is frame 1) | Sort on finalize in `writer.py`; loaders already sort |
| 10 | `PFVLJJ` fell back to `rvfc_presentation` timestamps without a validator warning | Warn when `timestamp_source != rvfc_captureTime` |
| 11 | `block_role: train` reads like a participant split | **Rename (needs agreement):** `task`; participants are split by `splits.py`, not by block |
| 12 | No per-event timing uncertainty | Add `t_uncertainty_ms` to `events.csv` (draw → photons for visual events, audio output latency for cues) |
| 13 | `stimulus.csv` logged ~70 rows/s on a 120 Hz screen (1.0 sessions) | Either the page drops animation frames while recording (worth knowing) or the docs should say "per drawn frame" |
| 14 | The simulator logs `cue_on` but not `cue_spoken` (the recorder logs both) | Emit `cue_spoken` in `simulate.py` so simulated sessions match real ones |
| 15 | 4.5–7.7 MB/s of JPEGs in the three sessions (~0.3–0.5 GB per 1-minute session) | Plan team storage (cluster / external drive); keep crops for sharing |

## Proposed file: `annotations.csv` (hand coding)

One row per coded interval, on the session clock, next to the session's other files:

```
t_start_ms,t_end_ms,code,coder_id
291120.4,291890.1,ball,coderA
291890.1,292010.3,uncertain,coderA
292010.3,293500.0,star,coderA
```

`code` is an AOI id, `away` (looking off screen) or `uncertain` (could not tell). Uncoded and
uncertain time stays unknown. One coder per reference; a second coder's file gives the human
ceiling (Cohen's κ, `analysis.agreement.cohen_kappa`). The pipeline already reads this format
(`groundtruth.from_annotations`, experiment `reference: {type: human_coding, coder: coderA}`).

## Proposed event: `cue_noun_onset`

`t_ms` = when the noun's first phoneme reaches the speakers (clip start + measured offset +
`AudioContext.outputLatency`), `aoi` = the named object, `data.t_uncertainty_ms`. Then set
`anchor_event: cue_noun_onset` in `configs/metrics/*.yaml`; nothing else changes.
