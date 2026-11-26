# Dataset design notes — why the recorder works the way it does

## Frame rate: native 30 fps, not 24

24 fps is a film convention chosen in the late 1920s as a cost/smoothness compromise for
sound film, not a limit of human vision. People see flicker up to roughly 60–90 Hz and notice
motion differences well above 60 fps. More importantly, what this dataset measures is how
fast the **eyes move**, not what they can see:

| Event | Typical duration | Frames at 24 fps | at 30 fps | at 60 fps |
|---|---|---|---|---|
| Saccade (on a laptop screen) | 20–80 ms | 0–2 | 0–2 | 1–5 |
| Saccade latency after a jump | 200–400 ms (children longer) | 5–10 | 6–12 | 12–24 |
| Fixation | 200–400 ms | 5–10 | 6–12 | 12–24 |
| Blink | 100–300 ms | 2–7 | 3–9 | 6–18 |

Webcams deliver 30 fps natively (some 60 fps at 720p). Asking for 24 makes the driver drop
or resample frames at irregular intervals, which is worse than either native rate. So the
recorder asks for the camera's native rate (30, or 60 if offered), stores every frame with its
own timestamp, and leaves lower rates (24, 15 fps) to offline downsampling — the pipeline's
degradation ladder does exactly that. Going down later is trivial; going up is impossible.

## One clock, per-frame timestamps

Frames, stimulus draws, key presses and spoken cues are all stamped with the browser's
`performance.now()`. Each camera frame is grabbed inside `requestVideoFrameCallback`, which
reports when the camera captured it (`captureTime` in Chrome). The bitmap is snapshotted in
the same callback, then JPEG-encoded in a worker, so each saved image is the frame its
timestamp describes. If that callback stalls, a watchdog falls back to polling and records
`t_source = raf_poll`. White sync flashes at the start and end let `pogbench annotate`
measure the end-to-end delay (display + camera) and correct the label lookup for it.

## Frames as JPEGs instead of a video file

Every image is exactly the frame its label refers to, with no inter-frame compression on the
eyes, and training code gets random access. The cost is disk space: 1080p at 30 fps is about
6–12 MB/s, roughly 0.4–0.7 GB for the 1-minute adult session. Kaggle exports carry the normalized 224×224
face and 60×36 eye crops (roughly 5–10 % of the raw size) and only optionally the full frames.

## Labels are not "where the dot was"

Targets are static dots: each one appears at a new place and stays still, and a grid of
dots covers every corner and edge (no moving target). The participant only looks; there is
no keyboard task.

People move their head while they read a card and hold it still while they watch dots. The
recorder captures the head position right after the first card and re-checks it after every
later card and pause; if it moved, the participant is guided back before the dots continue
(`static/js/head.js`, tolerances ≈ 2 cm, 8 % distance, 5° turn/nod for adults, wider for
children). This keeps head pose comparable across levels and makes level-to-level changes
in gaze error interpretable.

A target position becomes a gaze label only when the eyes have had time to land: 500 ms
after a dot appears (600 ms in the child protocol). Labels are never valid during
instruction cards, pauses, interrupted trials or operator-marked "not looking" periods.
Blinks and lost faces are masked once the face model has run. Trials that were really
missed (face lost for half the settled window, or eyes shut for three quarters of it) are
repeated at the end of the block, capped at 25% of the block; an ordinary blink never
repeats a dot. The face check before recording is blink-tolerant in the same way: a blink
pauses its "hold steady" timer instead of restarting it.

## Working for any age, skin tone and eye colour

- **Distance from the iris, not the face.** The visible iris is about 11.7 mm across for
  nearly everyone, and close to adult size by age 2–3. Face width and eye spacing scale with
  age, so a generic adult face model overestimates a child's distance. The recorder and
  `annotate` use the iris.
- **Lighting checks use ratios and clipping, never absolute brightness.** A rule like "face
  too dark below value X" would wrongly reject people with darker skin. The checks look for
  blown highlights, crushed shadows and strong side lighting instead.
- **Profile-specific thresholds.** The child profile accepts wider head poses and distances,
  settles longer, uses bigger animated targets, and has the operator answer for the child.
- **Optional self-reported demographics** (age group, Monk Skin Tone 1–10, eye colour,
  glasses) let the analysis check that errors do not track a trait — the plan's "slices".
- **MediaPipe Face Landmarker** runs on the GPU in the browser (live checks) and in Python
  (offline annotation), with the same model file for both.

## What each session yields beyond the target position

Head pose (yaw/pitch/roll), 3-D eye and face centres in camera coordinates, iris diameters,
per-frame distance, 52 blendshapes (blinks, squints, eye-look coefficients), eye aspect
ratio, face exposure and side-light ratio, eye-region sharpness, normalized face and eye
crops with normalized gaze angles (MPIIFaceGaze / ETH-XGaze compatible), on/off-screen labels
with direction (only from custom protocols with a look-away block; the built-ins have none),
instructed AOIs with spoken-cue onsets (QLAB-style; only from custom protocols with an `aoi`
block, the built-ins have none), saccade
and dot onsets for latency and lag measures, and the display-camera latency.

## Known limitations

- Screen-pixel labels are exact. 3-D gaze angles also depend on the camera intrinsics, so use
  the checkerboard calibration for any laptop whose data will be used for angular error.
- Adults recorded in a lab-like setting are an upper bound for children at home.
- Target labels say where the participant was asked to look. Real timing ground truth (EVE,
  hand coding) is still needed for latency and look-duration metrics — see docs/PLAN.md.
