# Live gaze tracker (BlazeGaze on CPU)

Workstream B's real-time point-of-gaze tracker. It shows where on the screen a person is looking,
live from an ordinary webcam, on a laptop CPU (no GPU). It calibrates to each person in about 20
seconds and saves every frame's estimate to a CSV. It records nothing for the dataset.

It is standalone: run it from this folder (Quick start below). The eyegaze app does not start or
link to it. The app's own **Real-Time Estimator** (`uv run eyegaze` → Real-Time Estimator) is a
page of the app that runs eyegaze's BlazeGaze (the TF.js weights, in PyTorch) on the browser's
camera; this folder runs the Keras weights in TensorFlow, with the extras listed below.

It lives in its own folder with its own environment. It doesn't import or change `eyegaze`,
and runs next to it:

- **`eyegaze blazegaze`** (in `src/eyegaze/models/blazegaze/`) scores **recorded** sessions
  offline. It uses the TF.js weights from WebEyeTrack's browser demo, run in PyTorch and NumPy.
- **`realtime/`** (this folder) runs the model **live** on the webcam. It uses the WebEyeTrack
  Python package's Keras weights (`blazegaze_mpiifacegaze.keras`) in TensorFlow. It also adds
  steadier face tracking, smoothing, a calibration that measures its own accuracy, and a
  browser UI.

## Quick start

```bash
cd realtime
git clone https://github.com/RedForestAI/WebEyeTrack third_party/WebEyeTrack
git -C third_party/WebEyeTrack checkout 75fbd2f5f784f2eb3a39675a8dcbf1b01c697f1c
git -C third_party/WebEyeTrack apply ../../patches/webeyetrack.patch
uv sync
uv run python app.py            # opens http://127.0.0.1:8770 in your browser
```

`third_party/` is gitignored. It is the same commit `eyegaze` pins in `collect/assets.py`,
with our patch applied (see below).

More ways to run it:

```bash
uv run python app.py --camera 1              # another webcam
uv run python app.py --screen-cm 34.5 19.4   # if the OS reports the wrong screen size
uv run python app.py --frames ../data/raw/<session>/frames   # replay a recording, no webcam needed
uv run python bench.py --frames ../data/raw/<session>/frames --resize 1280x720   # CPU speed
uv run python bench.py --camera 0 --seconds 15
```

The page walks through four steps:

1. **Check camera.** Your webcam with the tracked eyelids and irises drawn on it, the eye
   strip the model receives, a checklist with plain hints, and a live map of where the model
   thinks you are looking.
2. **Calibrate.** Full screen, 9 dots (about 20 s): eyegaze's adult calibration grid.
3. **Live tracking.** An orange dot follows your gaze, and the small white dot is the raw
   estimate before smoothing. Five rings turn green when the dot reaches them. Keys:
   - <kbd>S</kbd> toggles smoothing;
   - <kbd>H</kbd> hides the camera panel;
   - <kbd>C</kbd> recalibrates;
   - <kbd>Esc</kbd> stops and saves.
4. **Results.** Duration, frame rate, the share of frames tracked, the accuracy, and the CSV path.

**Quit** (top right) turns the camera off and closes the tracker.

## The model: BlazeGaze

From WebEyeTrack (Davalos et al., 2025, [arXiv 2508.19544](https://arxiv.org/abs/2508.19544),
MIT licence). It predicts a point on the screen directly from an image of both eyes plus the
head's pose.

### Inputs

All three are computed from MediaPipe Face Landmarker's 478 landmarks and its head
transformation matrix:

| Input | Shape | How it is made |
|---|---|---|
| Eye strip | 128 × 512 × 3 | The face is warped flat with a homography on 4 face landmarks (103, 150, 332, 379), so head tilt is removed. The band between landmarks 151 and 195, both eyes, is then cropped and resized |
| Head direction | 3 | Unit vector of where the face points, from MediaPipe's rotation matrix |
| Face position | 3 | 3-D position of the face in cm. A canonical face mesh is scaled to the estimated face width and its depth refined iteratively from 60 cm, with an assumed focal length equal to the image width |

### Network (156,018 weights)

```
eye strip 128×512×3
  └─ Encoder (147,408 weights, frozen after training)
       Conv 5×5/2 (24) → BlazeBlock ×2 (24) → BlazeBlock/2 (48) → BlazeBlock ×2 (48)
       → DoubleBlazeBlock/2 (24→96) → ×2 → DoubleBlazeBlock/2 (24→96) → ×2
       → Conv 3×3/2 (64) + BN → Conv 3×3/2 (32) + BN → flatten 2×8×32 = 512 features
  ┌─ concat [512 eye features, 3 head direction, 3 face position] = 518
  └─ Gaze head (8,610 weights, adapted per person)
       Dense 16 (ReLU) → Dense 16 (ReLU) → Dense 2 (linear)
output: (x, y) on the screen in [-0.5, 0.5], origin at the centre, +y down
```

BlazeBlocks are the cheap depthwise-separable 5×5 convolutions with residual connections from
Google's BlazeFace, which is why the model is small and fast.

### Training (from the paper, not redone here)

1. **Autoencoder.** The encoder and a decoder learn to compress the eye strip into 512 numbers
   and rebuild it. This needs no gaze labels.
2. **Meta-learning (first-order MAML).** The encoder is frozen and the gaze head is trained to
   adapt fast to a new person: 9 support samples, 100 query samples, 5 inner steps.

The paper reports 2.32 cm error on GazeCapture and 4.56 cm on MPIIFaceGaze. The Python weights
used here are named for MPIIFaceGaze (15 adults).

### Blink handling

If the eye aspect ratio of either eye is below 0.2, the frame is reported as a blink and gets
no gaze estimate.

## What we built on top

| Change | Why | Measured effect |
|---|---|---|
| **Face tracking in MediaPipe VIDEO mode.** Our own landmarker follows the face across frames; WebEyeTrack re-detects it every frame in IMAGE mode | Steadier landmarks give a steadier gaze and fewer lost faces | On a pilot participant wearing glasses, the face was found in 727 of 727 frames instead of 659, and jitter during fixations fell from 2.12 to 0.81 cm. Landmarks take 6.6 ms instead of 7.4 ms. Accuracy improved in 3 of 4 same-frame comparisons, but fast pursuit for that participant got worse (4.99 to 6.04 cm) |
| **One Euro smoothing** (min cutoff 0.3 Hz, beta 0.02) instead of the upstream demo's Kalman settings | It smooths hard while the eyes are still and follows quickly when they move | On a live recording: 67 ms lag instead of 133 ms, residual error 0.94 instead of 1.26 cm, slightly less jitter |
| **Calibration that checks itself.** 9 dots (eyegaze's adult grid). Six methods are tried: {pretrained, fine-tuned head} × {no correction, per-axis shift and scale, full affine}. Each is scored leaving one dot out at a time (fine-tuning and correction refitted without it); the best is refitted on all 9 dots | The best method differed: fine-tuning alone won on the pilot recordings, but a live session's vertical offset needed the affine fit | Live session (earlier version, picked on 5 separate check dots): 5.6 cm uncalibrated to 3.3 cm. The leave-one-out comparison takes about 6.5 s on the laptop below, 1.4 s on an Apple M5 Pro |
| **Every calibration restarts from the pretrained weights.** Upstream adapts on top of earlier calibrations | Old samples from another head position shouldn't leak in. Upstream's pruning of old samples also crashes once they are 60 s old (it indexes a list with a timestamp) | Recalibrating works at any time |
| **Faster calibration fit.** The frozen encoder runs once per sample, and only the small head runs for each method | The first version took about 10 s for one fit, with the screen frozen on the last dot | About 1.7 s for one fit (the leave-one-out comparison does 10), with a "working out your calibration" message |
| **Vectorized head-pose code.** Two per-landmark Python loops in WebEyeTrack's 3-D face reconstruction | 35 ms per frame on its own made 30 fps impossible | 2 ms per frame, identical results (within 2e-5 cm) |
| **Compatibility patch** (`patches/webeyetrack.patch`) | Upstream targets Python 3.10, TF 2.11 and MediaPipe 0.10 | Fixes dataclass defaults that fail on Python 3.11+, removes an unused `mediapipe.python` import, passes the model path as a string, and fills MediaPipe 1.x's `None` landmark fields. The vectorized code above is in the same patch |
| **Browser UI and CSV output** | A clear, step-by-step tool in the style of the eyegaze recorder | The page shows the camera with tracked eyes, the eye strip, hints, accuracy in plain words, and test rings. It warns when the camera sends no video and reconnects by itself |

## Output

Each tracking run writes `runs/<video_id>/<video_id>.csv`, one row per frame per stream:

```
video_id, frame_idx, timestamp_ms, gaze_x_px, gaze_y_px, gaze_x_cm, gaze_y_cm, tracking_status, model_name, smoothed
```

- **`smoothed`:** 0 for the raw estimate, 1 for the One Euro-smoothed one. Both rows share
  `frame_idx` and `timestamp_ms`.
- **Coordinates:** eyegaze's convention. Origin at the top-left of the screen, x right, y down,
  `_px` in CSS pixels. Values are not clipped, so off-screen gaze stays visible.
- **`tracking_status`:** `ok`, `blink` or `no_face`; gaze is empty for the last two.
- **`timestamp_ms`:** milliseconds since the app started, taken when the frame arrived from the
  camera driver. It is not the browser clock of eyegaze recordings.
- **`calibration.json`:** next to the CSV, holding the chosen method, its leave-one-dot-out
  error (overall and per dot), every method's error, the correction matrix and samples per dot.

## Measured so far

On an AMD Ryzen AI 9 HX 370 laptop CPU under Windows 11, with no GPU:

- **Speed.** About 16–21 ms per frame at 1280×720 across runs: landmarks about 6.4 ms,
  preprocessing about 1.6 ms, BlazeGaze about 7.3 ms. That is 47–62 fps of capacity, so the
  webcam's 30 fps is the limit. 1920×1080 is similar (16.7 ms).
- **Tracking.** The face and eyes were tracked in 98–99% of frames in three live sessions.
- **Accuracy.** In a live session with the earlier calibration, 3.3 cm on 5 separate check dots
  after calibration (5.6 cm before)
  on a 28.6 cm wide screen, roughly 3–4° at 55 cm. On the eyegaze pilot recordings (5-point
  calibration, pursuit frames as the test), 2.8 and 5.8 cm.

## Limits

- **Adults only so far.** Tested on two pilot recordings and one person live; no children yet.
- **Large areas only.** About 3 cm of error is enough for large areas of interest, not small
  ones.
- **Timing.** At 30 fps, timing is precise to about 33 ms.
- **Slightly optimistic accuracy.** The number shown is measured on the calibration dots, each
  left out of the fit in turn, and the method is picked by that same number.
- **Camera guesses.** The focal length is assumed (image width), so the face-distance estimate
  can be off.
- **Head position.** The calibration is tied to where the head was during it; recalibrate (C)
  after moving a lot.
- **Not yet measured live.** The newest version, with VIDEO-mode tracking and the One Euro
  filter, has no live accuracy session yet.

## Files

| File | What it does |
|---|---|
| `app.py` | Local web server, Python standard library only. Serves the page, a video stream with the tracked eyes, and an event stream with the gaze; receives commands |
| `engine.py` | Camera thread (reconnects if the camera drops), face-check hints, the 9-dot calibration, CSV logging, and the state the page shows |
| `gazert.py` | The tracker: VIDEO-mode landmarks, then BlazeGaze, then the per-person correction; the six calibration methods, compared leaving one dot out; One Euro smoothing; screen geometry; CSV writer |
| `bench.py` | CPU speed of the full pipeline on a frame folder or the webcam |
| `static/` | The page (plain HTML, CSS and JS) |
| `patches/webeyetrack.patch` | Our changes to WebEyeTrack at commit 75fbd2f |

## Troubleshooting

- **"An Application Control policy has blocked this file"** (Windows Smart App Control).
  - Use a Python from python.org rather than uv's own builds: `uv sync --python <path to python.exe>`.
  - A block on a single TensorFlow file was sometimes temporary; running again worked.
- **Downloads fail with "invalid peer certificate"** behind some networks: `uv sync --native-tls`.
- **The page says the camera sends no video.**
  - Open the privacy shutter or press the camera key (F10 on many ASUS laptops).
  - Close Teams, Zoom or other apps using the camera.
  - The tracker reconnects on its own.
