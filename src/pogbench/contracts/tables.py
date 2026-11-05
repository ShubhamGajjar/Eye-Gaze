"""Column layouts of the CSV files in a session folder (see docs/data_contract.md).

The recorder writes these columns in this order; the validator and loaders read them by
name. Adding a column is backwards compatible; renaming or removing one bumps
``SCHEMA_VERSION`` in :mod:`pogbench.contracts.session`.
"""

from __future__ import annotations

FRAMES_COLUMNS = [
    "frame_idx",  # 0.. in capture order; gaps mean the browser never delivered that frame
    "t_ms",  # best estimate of when the camera captured the frame (performance.now clock)
    "t_source",  # rvfc_captureTime | rvfc_presentation | rvfc_now | raf_poll
    "t_callback_ms",  # when the page received the frame
    "media_time_s",  # video element mediaTime (diagnostic)
    "presented_frames",  # browser's running frame counter; jumps > 1 = frames the page missed
    "width",
    "height",
    "file",  # relative path, frames/000123.jpg
]

EVENTS_COLUMNS = [
    "t_ms",
    "event",  # one of EVENT_TYPES
    "block",
    "trial",
    "x_norm",
    "y_norm",
    "x_px",
    "y_px",
    "aoi",
    "condition",
    "data",  # JSON object with event-specific fields
]

STIMULUS_COLUMNS = [
    "t_ms",  # requestAnimationFrame time of the display refresh that drew this
    "block",
    "trial",
    "segment",
    "phase",  # one of PHASES
    "visible",  # 1 if a point target was on screen
    "x_norm",
    "y_norm",
    "x_px",  # CSS px in the stimulus area
    "y_px",
    "radius_px",
    "info",  # look_away direction, cued AOI id, ... else empty
]

LIVE_QC_COLUMNS = [
    "t_ms",
    "frame_idx",
    "n_faces",
    "face_ok",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "distance_mm",
    "iris_px",
    "blink_left",
    "blink_right",
]

TABLES = {
    "frames": FRAMES_COLUMNS,
    "events": EVENTS_COLUMNS,
    "stimulus": STIMULUS_COLUMNS,
    "live_qc": LIVE_QC_COLUMNS,
}

PHASES = {
    "flash",  # full-screen white sync flash
    "blank",  # background only
    "fixation",  # static target (calibration, random points, validation)
    "saccade_center",  # central fixation before a jump
    "saccade_target",  # target after a jump
    "head_motion",  # static target while the participant moves their head
    "look_away",  # target hidden; participant looks off-screen in the cued direction
    "aoi",  # QLAB-style objects with a spoken cue (no point target)
    "instructions",  # instruction card (no target)
    "head_check",  # centre dot while the head position is captured / re-checked (never a label)
    "break",
    "pause",
}

TARGET_PHASES = {"fixation", "saccade_center", "saccade_target", "head_motion"}

EVENT_TYPES = {
    "session_start",
    "session_end",
    "session_abort",
    "block_start",
    "block_end",
    "instructions_on",
    "instructions_off",
    "trial_start",
    "trial_end",  # data.aborted = true when a pause interrupted the trial
    "segment_start",  # x/y = target position; data.kind, data.phase
    "sync_flash_on",
    "sync_flash_off",
    "requeue",  # data.retry_of, data.reason
    "pause",  # data.reason
    "resume",
    "operator_mark_on",  # operator says the participant is not looking (child sessions)
    "operator_mark_off",
    "aoi_layout",  # data.aois = [{id, shape, x_norm, y_norm, w_norm, h_norm, ...}]
    "cue_on",  # aoi = cued object; data.text
    "cue_spoken",  # speech synthesis actually started
    "sound",
    "viewport_change",
    "visibility_change",
    "fullscreen_change",
    "qc_warning",
    "head_reference",  # head pose captured after the first card (data: x, y, dist, yaw, pitch, roll, box)
    "head_check",  # after a card or pause: data.ok, data.outcome (realigned / skipped), data.delta
    "capture_fallback",
}

# Written by schema 1.0 recorders (L/R attention probe, removed in 1.1); still accepted.
LEGACY_EVENT_TYPES = {"probe_on", "probe_response", "probe_missed", "key"}

REQUIRED_EVENTS = {"session_start", "session_end", "block_start", "block_end"}
