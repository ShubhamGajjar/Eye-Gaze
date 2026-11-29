"""CPU speed of the full pipeline (face landmarks + preprocessing + BlazeGaze).

    uv run python bench.py --frames <session>/frames            # recorded frames (read-only)
    uv run python bench.py --frames <session>/frames --resize 1280x720
    uv run python bench.py --camera 0 --seconds 15              # live webcam

JPEG decoding is excluded for recorded frames, since a live camera delivers decoded frames.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gazert import GazeTracker, Screen

STAGES = ["landmark_detection", "prepare_input", "infer_pog", "affine_&_kalman"]


def frames_from_folder(folder: Path, n: int, resize: tuple[int, int] | None):
    files = sorted(folder.glob("*.jpg"))
    if not files:
        sys.exit(f"no .jpg frames in {folder}")
    step = max(1, len(files) // n)
    for f in files[::step][:n]:
        img = cv2.imread(str(f))
        yield cv2.resize(img, resize, interpolation=cv2.INTER_AREA) if resize else img


def frames_from_camera(index: int, seconds: float, size: tuple[int, int]):
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF if platform.system() == "Windows" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, 30)
    t_end = time.perf_counter() + seconds
    try:
        while time.perf_counter() < t_end:
            ok, img = cap.read()
            if ok:
                yield img
    finally:
        cap.release()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", type=Path, help="folder of .jpg frames (e.g. a pogbench session)")
    src.add_argument("--camera", type=int, help="webcam index")
    ap.add_argument("--n", type=int, default=300, help="frames to time (folder mode)")
    ap.add_argument("--seconds", type=float, default=15, help="duration (camera mode)")
    ap.add_argument("--resize", default=None, help="WxH, e.g. 1280x720 (folder mode)")
    ap.add_argument("--size", default="1280x720", help="camera capture size")
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    parse = lambda s: tuple(int(v) for v in s.lower().split("x"))  # noqa: E731
    frames = (
        frames_from_folder(args.frames, args.n + args.warmup, parse(args.resize) if args.resize else None)
        if args.frames else frames_from_camera(args.camera, args.seconds, parse(args.size))
    )

    tracker = GazeTracker(Screen(1920, 1080, 34.5, 19.4))  # screen size does not affect speed
    totals, stages, statuses, shape = [], {s: [] for s in STAGES}, {}, None
    for i, img in enumerate(frames):
        shape = img.shape
        t = time.perf_counter()
        sample = tracker.process(img)
        dt = (time.perf_counter() - t) * 1000
        if i < args.warmup:
            continue
        totals.append(dt)
        statuses[sample.status] = statuses.get(sample.status, 0) + 1
        for s in STAGES:
            if s in sample.durations_ms:
                stages[s].append(sample.durations_ms[s])
    tracker.close()

    if not totals:
        sys.exit("no frames were timed")
    tot = np.array(totals)
    print(f"machine   : {platform.processor() or platform.machine()} ({os.cpu_count()} logical CPUs), {platform.system()} {platform.release()}")
    print(f"frames    : {len(tot)} timed at {shape[1]}x{shape[0]}, status counts {statuses}")
    for s, v in stages.items():
        if v:
            print(f"  {s:<20} median {np.median(v):6.1f} ms   p95 {np.percentile(v, 95):6.1f} ms")
    print(f"  {'total per frame':<20} median {np.median(tot):6.1f} ms   p95 {np.percentile(tot, 95):6.1f} ms")
    print(f"throughput: {1000 / np.median(tot):.1f} fps at the median, {1000 / np.percentile(tot, 95):.1f} fps at p95 "
          f"(30 fps needs <= 33.3 ms)")


if __name__ == "__main__":
    main()
