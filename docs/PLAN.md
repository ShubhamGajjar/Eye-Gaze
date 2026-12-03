# Plan: point-of-gaze evaluation pipeline (`pogbench`)

> Team plan, copied here so everyone works from the same document. Deviations decided while
> building are listed at the bottom under **Changes since this plan**.

## Context

- **Brief** (`Point-of-Gaze Project.pdf`): test whether the standard computer-vision gaze metrics line up with the gaze measures psychologists use. The client cares most about **which performance metrics we use and how we define them**, and less about the models.
- **Team split:** A records webcam video while targets appear on screen, and the target coordinates become the labels. B picks the models and defines the metrics. C builds the pipeline: input → training → testing → output, ready to run as soon as A's data and B's definitions exist.
- **Decided:** heavy inference and fine-tuning run on the NEU HPC cluster (Slurm). The pipeline includes fine-tuning with participant-disjoint (leave-one-person-out) splits.
- **Public data already prepared elsewhere:** normalized MPIIFaceGaze (15 people × 3000 face crops of 448×448, HDF5 `.mat` files; labels = gaze pitch/yaw, head pose, 6 landmarks) and `stage1_peek.py`.

## 1. Is the team plan good?

**Mostly yes.** Recording your own video is the right call. The public image sets can't measure fixation duration, time-to-initiate or time-shift alignment. The three-way split also lets everyone work in parallel. Eight changes would make the results valid and more useful to the client:

1. **A target position is not a gaze label.** Eyes reach a new target about 200–400 ms after it appears (children take longer), and blinks and lapses add error. Those are exactly the moments the timing metrics measure. A dot that only jumps also contains no natural fixations to recover.
   - Use target positions as labels only in settled windows (about 500 ms after onset until offset, with blinks masked).
   - Add an attention check: a letter inside the dot changes at a random moment, and the participant presses that key.
   - Get real ground truth for timing from one of:
     - **EVE**, a public dataset of webcam video synchronized with a Tobii eye tracker at 150 Hz (use its train/val participants);
     - **frame-by-frame hand-coding** of a subset of A's trials by two people, the developmental-lab standard. Their agreement with each other is the human ceiling for any model;
     - a QLAB eye tracker, if one is available.
2. **The definitions decide the results, so B pins them down.** That includes:
   - the denominator: target / (target + distractor) or target / all;
   - the analysis window (for example 300–1800 ms after the noun is spoken);
   - AOI shapes, and off-screen versus lost tracking;
   - the minimum look length, trials with no shift, and exclusion rules.

   At 30 fps, velocity-based fixation detection breaks and noise fragments fixations. So the default unit is the **look** (a run of frames on one AOI), and any fixation detector is first validated on EVE downsampled to 30 Hz.
3. **Match the client's conditions, not ideal ones.**
   - Record on laptop webcams with free head movement, varied lighting and glasses.
   - Add a "child-like" condition: leaning, turning, changing distance, and looking at marked spots off the screen.
   - Use QLAB-style layouts: 2 objects during learning and 4 during recall, with spoken cues.
   - The pipeline applies a degradation ladder: 360p, H.264 at video-call bitrates, 15 fps, dropped frames.
   - Score on-screen versus off-screen detection too.
   - Ask QLAB in week 1 for their layouts, timing, dependent variables and exclusion rules.
   - Treat adult results as an upper bound. For example, a generic adult face model overestimates a child's distance, which scales the on-screen error.
4. **Judge the metrics the way psychologists would.**
   - For each person, report agreement with ground truth: ICC and Spearman ρ.
   - Report Bland–Altman bias, including against head motion, distance and glasses. Error that tracks a trait creates fake group differences.
   - Check whether the same trials pass the exclusion rules, and plot the target-looking time course.
   - Check whether a known effect (target looking rises after naming) survives at a similar size.
5. **Break the CV error down, then inject it.** Mean angular error hides the type of error:
   - a constant offset hurts dwell time near AOI edges;
   - jitter fragments looks;
   - lag biases latency;
   - data loss shifts denominators.

   Report accuracy, precision (RMS sample-to-sample), lag and loss separately (Holmqvist et al., 2012). Then inject graded amounts of each into real ground truth (EVE) and synthetic ground truth, and measure every psychometric. With only 3–4 models, ranking correlations say little. **The injection experiment answers the research question whatever the models' quality.**
6. **Keep the public datasets.** The brief asks for them, and reproducing a published MPIIFaceGaze number shows the model and training code is correct.
   - The normalized copy only supports angular error. On-screen error needs the original MPIIFaceGaze, which includes each person's screen calibration.
   - GazeCapture needs registration and is large, so use only its test split.
7. **Agree the interfaces in week 1, and log timing and geometry.**
   - A gets a data contract plus `pogbench validate`, to run after every recording. B gets the model adapter and metric spec, and provides hand-computed test cases.
   - Frame captures and stimulus flips or audio onsets all go on one clock (`perf_counter_ns` or `performance.now()`).
   - Windows webcams drop to about 15 fps in dim light, and video writers stamp a nominal fps. So **timelines come from timestamps only, never from frame index.**
   - Show a white sync flash at the start and end of each session.
   - Record screen size in px and mm, camera position and viewing distance, plus a checkerboard camera calibration for each device.
8. **Participants are the sample, and consent comes first.**
   - Aim for at least 10–15 varied people, and expect wide confidence intervals with 8–12.
   - Run every statistic per person and keep the folds participant-disjoint.
   - Collect written consent, and ask Michael Wan whether recording anyone outside the team needs IRB approval.
   - Never commit video to git. Pilot one full session end to end in week 1.

What each ground-truth source can check:

| Metric family | Target positions | Hand-coded looks | Reference tracker (EVE / QLAB) |
|---|---|---|---|
| Spatial accuracy / precision (px, cm, deg) | yes, in settled windows | no | yes |
| AOI dwell / proportion looking | yes, instructed trials | yes | yes (virtual AOIs on EVE) |
| Latency / time-to-initiate | synthetic data only | yes (±1 frame) | yes |
| Look and fixation durations | synthetic data only | yes (looks) | yes |
| Time-shift alignment / lag | pursuit trials only | yes | yes |

## 2. Pipeline design

### Flow, mapped to input → training → testing → output

```
INPUT     A's sessions · MPIIFaceGaze · EVE · (GazeCapture test split) · synthetic sessions
          → validate → sync & QC → preprocess (landmarks, head pose, one shared normalization)   [cached]
TRAINING  per-person calibration on calibration windows · fine-tuning on participant-disjoint folds (Slurm)
TESTING   infer (model adapters) → gaze vectors → project to screen → predicted gaze trace
          ground truth → filters → AOI labels, looks, shifts → CV metrics + psychometrics → agreement & stats
OUTPUT    runs/<id>/: result tables · per-session QA pages · report.html · metric definition cards · manifest.json
```

The **gaze trace** is the seam between the expensive front half (run once, cached) and the back half, which reruns in seconds whenever B changes a definition. Traces from any tracker can enter the back half, so the client can run the metrics on their own data without sharing it.

### Contracts (published in week 1)

| Contract | From → to | Contents |
|---|---|---|
| Session folder | A → pipeline | `meta.json` (participant pseudonym, screen px + mm, camera position and intrinsics, viewing distance, mirrored flag, conditions, consent), `video.mp4`, `frames.csv` (frame, t_ms), `events.csv` (t_ms, event, trial, block, target x/y, AOI, condition), `aois.json`; optional `annotations.csv` (hand coding with coder id) and `reference_gaze.csv` |
| Recording blocks | A | sync flash · 9-point calibration · separate validation points · target-jump trials with attention checks · smooth pursuit · QLAB-style AOI trials with spoken cues and look-aways · child-like movement block · closing validation (drift) |
| Model adapter | B → pipeline | Declares its input (normalized face, eyes or full frame; size; RGB/BGR; normalization parameters), its training data (for overlap checks) and its output convention. Implements `predict(batch)` → unit gaze vectors in the camera frame plus uncertainty, or screen px, or an AOI class (left/right/away). Optional `trainable_module()` for fine-tuning |
| Metric spec | B → pipeline | One YAML entry per metric: definition, unit, input stream, anchor event, window, denominator, parameters, validity and exclusion rules, aggregation level. Comes with **hand-computed test cases** (tiny AOI sequences with expected values) that the code must pass. One registered function runs **identically on ground truth and on predictions** |
| Ground truth / gaze trace | internal and external | Parquet with `t_ms, x_px, y_px, valid, confidence, source` (target, hand-coded or tracker). Different sources are never pooled in one score |

### Stages

| # | Stage | What it does | Runs on |
|---|---|---|---|
| 1 | ingest + validate | Adapters for A's sessions, MPIIFaceGaze, EVE and GazeCapture, all writing the same session format. Checks schemas, monotonic timestamps, effective fps, dropped frames, events inside the video, AOIs on screen and counterbalancing | laptop |
| 2 | sync & QC | Clock offset and drift from the sync flash; % of frames with a face, blinks, head-pose range | laptop |
| 3 | preprocess | One normalization for every dataset: landmarks → PnP against MPII's 6-point face model → Zhang et al. (2018) normalization. Writes uint8 RGB crop memmaps and `norm.parquet` (rotation, gaze origin, face size, eye openness, confidence) | laptop / cluster |
| 4 | train | **Tier 1:** linear/MLP head on cached frozen features (minutes, runs on the laptop). **Tier 2:** full fine-tuning on the cluster, one job per fold. Protocols: MPIIFaceGaze leave-one-person-out, cross-dataset (public → EVE / own data), and own recordings leave-one-person-out. Augmentations: video-call degradations, horizontal flip with yaw negated. Each checkpoint becomes a new adapter variant | laptop / cluster |
| 5 | infer | Batched predictions. Cache key = model + weights SHA-256 + preprocessing version + session | cluster (one job per session) |
| 6 | calibrate & project | De-normalize → camera ray → screen intersection, giving PoG in px, cm and degrees. Per-person calibration with K = 0 / 5 / 9 points (ridge affine or quadratic), fit only on calibration windows. Accepts any (window, target) pairs, so QLAB's attention-getters could act as calibration | laptop |
| 7 | ground truth | Target positions (settled windows), hand coding, or a reference tracker, each tagged with its source | laptop |
| 8 | filters | Gap fill (≤ 100 ms), median, Savitzky–Golay, Kalman (RTS smoother), AOI snapping, lag correction, time-dilation (exact meaning to confirm with Michael Wan). **Zero-phase versions by default**, because causal filters add lag that biases latency | laptop |
| 9 | AOI labels & events | Labels each sample as an AOI, other, off-screen or lost, then extracts looks and shifts. I-DT / I2MC fixations are optional, validated on EVE at 30 Hz | laptop |
| 10 | metrics | **CV:** angular error (from vectors, not by subtracting angles), on-screen error, accuracy, precision, lag, data loss, error by screen region. **Psychometrics (B finalizes):** proportion looking to target, dwell per AOI, look count and duration, time-to-initiate, first look, shifts, longest look, time looking away, time-shift alignment. Output is a long table: participant, trial, metric, value, valid | laptop |
| 11 | analysis | Per-person aggregation; bootstrap CIs over people; trial-level bias and MAE; ICC(2,1), Spearman ρ, Lin's CCC, Bland–Altman (also against data-quality covariates); Cohen's κ for AOI codes; agreement on which trials are excluded; time-course curves; split-half reliability; effect-size survival; subgroup slices | laptop |
| 12 | report | `report.html` with every configuration tried (not just the best), a QA page per session (PoG vs ground truth over time with AOIs, detection rate, lag), metric definition cards generated from the registry, and the manifest | laptop |

**Synthetic generator and error injector** (`data/synthetic.py`, `evaluation/analysis/inject.py`). The generator builds QLAB-like 2- and 4-AOI sessions with exact ground truth: looks, saccades with realistic latencies, blinks, look-aways. The injector adds graded bias, jitter, lag, dropout and drift to any ground-truth trace: synthetic now, EVE later. It does two jobs:
- tests every back-half stage against known answers before any real data exists;
- produces the headline result: how each type of CV error moves each psychometric.

### What makes it unbiased, reliable, scalable and accurate

**Unbiased**
- Folds are split by person, generated once with a seed and saved to `splits/*.json`. Every stage reads the same file.
- Calibration windows are used only for fitting.
- Filter parameters and hyperparameters are tuned on dev participants only. Locked test participants are scored **once**, after the metric spec is frozen with a git tag.
- Each released model's training data is checked, and the model is never scored on data it trained on.
- Model failures count as data loss. Results are shown both on the frames every model handled and with failures included.
- Each person carries equal weight in the statistics, and ground-truth sources are never pooled.
- The report lists every configuration tried.
- Results are sliced by glasses, lighting, device, head pose, screen region and consented demographics, with warnings when a group is small.

**Reliable**
- pydantic schemas give readable errors.
- A uv lockfile gives the same environment on the laptop and the cluster (Python 3.12 for the widest wheel support). Seeds are fixed.
- Every run writes a manifest: git commit, config, data checksums, package versions and hardware.
- Each stage writes one output per (session, model, config hash) plus a done-marker, so reruns resume and nothing is silently overwritten.
- Tests:
  - known answers for every metric, geometry and statistics function, with ICC checked against the Shrout & Fleiss (1979) example values;
  - B's hand-computed metric cases;
  - an injection sanity test: zero injected error must give zero psychometric error;
  - an end-to-end test on synthetic sessions.

**Scalable**
- Datasets, models, filters and metrics each have a small registry (a dict plus a decorator): adding one means one file and one config. There is no plugin framework.
- Data is read lazily with h5py and video is decoded in chunks. One MPIIFaceGaze person is 1.4 GB and the full set is 21 GB.
- MPIIFaceGaze is converted once to 224×224 RGB uint8, about 0.45 GB per person.
- The same CLI runs locally and on the cluster, with Slurm job arrays per session or per fold.
- Frames per second are measured in week 1, and each experiment's grid is capped, because models × degradations × calibrations × filters multiplies fast.

**Accurate**
- Reproduce a published MPIIFaceGaze leave-one-person-out result before trusting anything else: about 4–5° for a ResNet baseline, and within about 0.5° of the published figure for B's released weights.
- **Fix the channel order.** The normalized MPIIFaceGaze faces are blue-tinted, and `save_to_h5.m` says the files were prepared for Caffe, which uses OpenCV's BGR order. The loader swaps to RGB, and a test checks red > blue on skin pixels.
- Geometry tests cover pitch/yaw ↔ vector, px ↔ mm ↔ degrees, and a round trip: a synthetic head looking at a known pixel must map back to that pixel.
- Calibration must recover a known affine transform. The sync flash measures clock lag.

### Scope guardrails (5 weeks)

- Three models with fully characterized error profiles are worth more than six half-working ones.
- No real-time processing, dashboards, Docker, databases, Hydra, DVC, MLflow or Lightning.
- A's app should get its timestamps right before any interface polish.
- Test geometry and sign conventions first, because debugging them takes days.

## 3. Build order

| Milestone | Scope | Depends on | Target |
|---|---|---|---|
| **M1** | Scaffold and env; contracts, plus docs for A and B; `pogbench validate`; geometry; synthetic generator + injector; back half end-to-end (ground truth → filters → AOI labels and looks → metrics → analysis → report); runner, caching and manifest; tests, including the harness for B's cases | nothing | ~Nov 10 |
| **M2** | MPIIFaceGaze loader (lazy, RGB, LOPO splits) and one-time 224×224 conversion; ResNet baseline with training tier 1 (laptop) and tier 2 (CPU smoke test, full LOPO on the cluster); inference + angular-error evaluation; Slurm templates | nothing | ~Nov 17 |
| M3 | Video reader; MediaPipe preprocessing + normalization; calibration/projection; end-to-end on a pilot recording; EVE ingest for ~10 participants + injection on EVE traces | A's pilot session; EVE access | ~Nov 24 |
| M4 | B's model adapters; metric spec v1; full experiment grid; fine-tuning on own recordings; client quickstart | B's choices, full recordings | ~Dec 1 |
| Final | Freeze the spec (git tag) → score the locked test participants once → report | all | ~Dec 8 (buffer to mid-Dec) |

**Outside the code, this week:** ask QLAB for layouts, timing, dependent variables and exclusion rules; check consent and IRB with Michael Wan; request EVE access; pilot one full session end to end.

## 4. Verification

1. `uv run pytest`: all unit tests pass.
2. `uv run pogbench run configs/experiments/synthetic_demo.yaml` produces `runs/<id>/report.html` (perfect model → ICC ≈ 1, bias ≈ 0; injected 100 ms lag recovered; psychometric error rises with injected error; "jittery" vs "biased" models with equal mean error differ in psychometric agreement).
3. `uv run pogbench validate examples/session_example` passes, and deliberately broken copies fail with clear messages.
4. MPIIFaceGaze: loader streams p00–p14 within RAM; preview shows natural skin colour; no person in both train and test; CPU smoke training lowers the loss.
5. Cluster: `sbatch --test-only` on both templates, then a full LOPO run in the published error range.

## Changes since this plan

Decided while building the dataset workstream (A):

- **Repo layout.** The package lives at the repo root (`pyproject.toml`, `src/pogbench/`), not in a
  `pipeline/` sub-folder, because this repo starts clean.
- **Frames, not `video.mp4`.** The recorder stores every camera frame as a JPEG next to
  `frames.csv`. Each image is exactly the frame its timestamp and label describe, with no
  inter-frame codec artefacts on the eyes, and Kaggle users get random access for training.
  `pogbench` can still render an mp4 for viewing, and the pipeline's degradation ladder
  (H.264, 15 fps, 360p) is applied offline from the frames.
- **Frame rate.** Record at the camera's native rate (30 fps, or 60 if the camera offers it), not
  24 fps. See `docs/dataset/design_notes.md`.
- **Static dots only, no keyboard task.** Every target is a still dot that appears at a new place;
  a dot grid covers the corners and edges instead of a moving (smooth-pursuit) target, and there
  is no L/R letter probe or other key press for participants. Consequences: the time-shift / lag
  metric ("pursuit trials only" above) has to use dot onsets and saccade jumps; attention is
  judged from face/blink QC, re-queued trials and, for children, the operator's "not looking"
  key. Data contract 1.1.
- **Short sessions in one go.** `adult_standard` is ~1 minute, `child_friendly` ~30 s and
  `quick_check` ~30 s, each a single run without breaks: one card to start, then levels from
  easy to hard (grid → random dots → jumps → small edge dots → head turns → validation;
  children skip the hardest). More, shorter sessions from more people instead of
  a few long ones; cards after the first continue by themselves.
- **No off-screen look-away task in the built-in sessions.** The left/right arrow cues made
  participants turn their neck; removed on request. Consequence: our recordings carry no
  instructed off-screen frames, so on/off-screen scoring (§1.3) needs another source (EVE,
  hand-coding, or a custom protocol — the `look_away` block type still exists).
- **No named-picture (AOI) task in the built-in sessions.** The star / heart / ball pictures with
  a spoken cue were removed on request (2026-11-26); the freed time went to more dots.
  Consequence: new built-in recordings have no AOI trials, so the behavioural measures (looking
  time to target, first-look latency, §1.2) are *unavailable* on them and the report says so.
  They still run on EVE, synthetic sessions, the worked example and custom protocols with an
  `aoi` block (e.g. a separate behavioural protocol with 24–32 trials).
- **Stimulus log.** Besides `events.csv`, the recorder writes `stimulus.csv` (target position on
  every display refresh) — this is what frame labels are interpolated from.
- **First pretrained model: BlazeGaze (WebEyeTrack, 2025).** Added on request (2026-11-26) before
  B's choices, because its trained weights are public (MIT) and it fits our setup: MediaPipe
  landmarks, an eye-strip image + head pose, a screen point out, and a 9-point calibration. The
  TF.js weights run in PyTorch (matches TensorFlow.js to 1e-6); the authors' preprocessing is
  copied unchanged. On the 9 annotated recordings (median over sessions, displayed dots):
  baseline ridge 4.4°, BlazeGaze uncalibrated 3.0°, with its affine calibration 2.5°, with an
  offset calibration 2.3° — it holds up on short sessions where the per-person ridge falls apart.
  It becomes the viewer's default estimate; the baseline stays as the floor. MPIIFaceGaze stays
  the dataset for reproducing a published number (BlazeGaze reports 4.56 cm on it).
- **The repo follows the pipeline stages, and tuning was added (2026-11-30).** `src/pogbench/` is
  grouped as 1 data collection (`collect/`, `preprocess/`, `export/`) → 2 checks and audits
  (`checks/`) → 3 training (`training/`) → 4 testing and evaluation (`evaluation/`) → 5 tuning
  (`tuning/`), and `pogbench --help` groups the commands the same way. `pogbench tune` applies
  the rule above: settings are chosen on dev participants only, and `best.yaml` scores the
  locked test participants once.
- **`pogbench` is renamed `eyegaze`, and `uv run eyegaze` opens the app (2026-12-03).** On
  request: the package is `src/eyegaze/`, the command is `eyegaze`, and running it with no
  command starts the app (the `collect` command is gone; `--port`, `--no-open`, `--data-dir`
  move to `eyegaze` itself). The env vars are `EYEGAZE_DATA_DIR` and `EYEGAZE_DEVICE`; the
  `POGBENCH_*` names still work. Names inside the data files keep the old spelling so every
  recording stays valid without a schema bump: `app.pogbench_version` in `meta.json`,
  `pogbench_version` in manifests and the schedule schema `pogbench.schedule/1`.
