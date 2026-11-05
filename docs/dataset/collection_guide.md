# Recording guide (operator checklist)

How to record one session with the `pogbench` recorder. First time on a laptop: run the
`quick_check` protocol and confirm the session is valid before recording anyone.

## One-time setup per laptop

```bash
uv sync                      # Python 3.12 env with everything the recorder needs
uv run pogbench doctor       # OS, hardware, Chrome, disk space, cached assets
uv run pogbench fetch-assets # MediaPipe face tracker for offline use (~44 MB)
```

Use **Google Chrome** (or Edge). Safari and Firefox mostly work but are not tested.

## Before each session

1. **Consent first.** A signed consent form for every participant; for anyone under 18, a
   parent/guardian form *and* the child's own agreement. Pick the sharing level the form
   allows (team only / private Kaggle / public). Use a pseudonym (`P007`), never a name.
2. **Camera effects off** (they crop, relight or even repaint the eyes):
   - macOS: Control Centre → Video Effects → Center Stage, Portrait, Studio Light,
     Reactions **off** (only visible while the camera is in use).
   - Windows: Settings → Bluetooth & devices → Cameras → your camera → Eye contact,
     Automatic framing, Background effects **off**; quit NVIDIA Broadcast / virtual cameras.
3. **Laptop**: plugged in, on the built-in screen, other camera apps closed, brightness
   high and fixed (turn off auto-brightness / True Tone if you can), notifications off
   (Focus / Do Not Disturb).
4. **Room**: light in front of the participant, not behind them; avoid a window in the
   camera view. Vary rooms and lighting *across* sessions — the dataset needs that variety.
5. **Seat**: eyes about an arm's length (45–65 cm) from the screen, screen tilted so the
   face is centred in the preview.

## Running it

```bash
uv run pogbench collect      # opens the home page at http://localhost:8765
```

The home page lists every recording with its checks and has two entry points: **Record**
(the steps below) and **View** (the viewer described under "Afterwards").

1. **Participant** — code, age group, consent level, protocol (`adult_standard` ~1 min,
   `child_friendly` ~30 s, `quick_check` ~30 s test), device code (one per laptop, e.g. `shubham-mbp-m5`).
2. **Screen** — hold a bank/ID card against the screen and match the outline (once per
   laptop, again if you change display scaling or browser zoom). Measure the camera's height
   above the picture.
3. **Camera** — choose 1920×1080 at 30 fps, tick the effects checklist. Optional:
   checkerboard photos for exact intrinsics (`Calibrate`).
4. **Face check** — the recorder waits until the face is visible, centred, at the right
   distance, facing the screen, eyes open and big enough in the image, steadily for 1.5 s.
   Blinking is fine (it pauses the timer, never restarts it). Hints say what to change. "Distance looks wrong?" lets you calibrate it once at 50 cm.
5. **Record** — full screen, in one go: press `Space` once on the first card, then it runs by
   itself with no breaks, easy to hard (big dots on a grid → dots anywhere → quick jumps →
   small dots along the edges → head turns → find the named picture →
   final check). Later cards stay up long enough to read, then disappear on their own. Every
   dot is still; the participant only looks. Operator keys: `Esc` pause, `N` toggle "not
   looking" (children), `Space` skips a card early.
   **Head position:** right after the first card a centre dot shows for ~1.5 s while the
   recorder notes where the head is. After every later card and every pause it checks again;
   if the participant moved (people shift while reading), a "Move back to where you were"
   screen with the camera preview and a dashed outline guides them back, and the dots
   continue once they hold that position (after 10 s `Space` continues anyway). The recorder pauses by itself if the face disappears for 2 s
   or the window loses focus, and repeats dots that were really missed (face gone or eyes
   shut for most of the dot; an ordinary blink never repeats anything).
6. **Done** — the summary shows frames, fps, dropped frames and any warnings. Errors mean
   the session must be re-recorded.

Afterwards:

```bash
uv run pogbench validate data/raw            # all sessions
uv run pogbench annotate data/raw            # landmarks, labels, crops → data/derived/
```

Then check the recording by eye: **View** on the home page (or *Open in viewer* on the
recorder's Done screen). Teammates who only browse data can run `uv run pogbench view
[FOLDERS]` instead, a read-only copy of the viewer that cannot record.

The viewer plays the frames at their real timestamps (`Space`, `←`/`→` one frame,
`[`/`]` jump between target onsets). Next to the camera frame it draws the target on a map of
the screen, and — once annotated — the eye landmarks, the expected gaze arrow, and an
**estimated gaze dot** from a quick per-session fit (calibration block → validation block).
If the orange estimate follows the white target, frames, timestamps and labels agree. All
per-frame metrics are listed on the right; the timeline shows phases, valid labels, face
detection, blinks and events, and every event in the list is clickable.

## Children

- Use `child_friendly`: about 30 seconds, bigger animated star, sounds, no breaks.
- The operator reads the first card aloud, presses `Space` when
  the child is ready, and toggles `N` when the child looks away or is distracted — those
  frames are excluded from labels automatically. There are no more cards after that.
- A parent may sit nearby, but out of the camera view if possible (the recorder tracks the
  largest face, and warns when it sees two).
- Stop whenever the child wants to stop: `Esc` → `E` ends and saves what was recorded.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Camera access was blocked" | macOS: System Settings → Privacy & Security → Camera → allow Chrome, reload |
| "Camera is busy" | Quit Zoom/Teams/FaceTime/Photo Booth |
| Face tracker does not load | Needs internet once, or run `pogbench fetch-assets` |
| Effective fps far below 30 | More light (webcams slow their shutter in dim rooms), plug in, close heavy apps |
| Distance reads wrong | Calibrate at 50 cm on the face-check page, or do the checkerboard |
| Browser crashed mid-session | `uv run pogbench recover data/raw/<session>` keeps everything up to the crash |
