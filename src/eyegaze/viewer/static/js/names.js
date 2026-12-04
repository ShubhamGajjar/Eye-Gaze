// Plain names for what the data files call things: phases, blocks, per-frame values and events.
// The raw names stay one hover away (title attributes), so columns can still be found by name.

export const PHASE_NAMES = {
  fixation: 'dot', saccade_center: 'jump to centre', saccade_target: 'jump to dot', head_motion: 'head turn',
  look_away: 'look away', aoi: 'pictures', head_check: 'head check', flash: 'flash', blank: 'blank',
  instructions: 'instructions', break: 'break', pause: 'pause',
};
export const phaseName = (p) => (p ? PHASE_NAMES[p] || String(p).replaceAll('_', ' ') : '');
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

const BLOCKS = {
  random_points: 'Dots anywhere', saccades: 'Jumps from the centre', small_edge_points: 'Small dots along the edges',
  head_motion: 'Head turns', sync_start: 'Timing flash', sync_end: 'Timing flash at the end', look_away: 'Look away',
  aoi: 'Pictures',
};
const BLOCK_KINDS = { fixation: 'steady dots', saccades: 'jumps', head_motion: 'head turns', sync_flash: 'timing flash',
  look_away: 'look away', aoi: 'pictures' };
const ROLES = { calibration: 'calibration', validation: 'final check' };

/** "calibration_9pt" → "Calibration, 9 dots"; a custom block loses its underscores. */
export function blockTitle(name) {
  if (!name) return '';
  if (BLOCKS[name]) return BLOCKS[name];
  const m = /^(calibration|validation)_(\d+)pt$/.exec(name);
  if (m) return `${m[1] === 'calibration' ? 'Calibration' : 'Final check'}, ${m[2]} dots`;
  return cap(String(name).replaceAll('_', ' '));
}

const signed = (v, d, unit, plus, minus) => (Math.abs(v) < 0.5 * 10 ** -d ? `0${unit}`
  : `${Math.abs(v).toFixed(d)}${unit} ${v > 0 ? plus : minus}`);
const FORMATS = {
  int: (v) => String(Math.round(v)),
  n2: (v) => v.toFixed(2),
  n3: (v) => String(+v.toFixed(3)),
  pct: (v) => `${(100 * v).toFixed(0)} %`,
  deg: (v) => `${v.toFixed(1)}°`,
  deg2: (v) => `${v.toFixed(2)}°`,
  mm: (v) => `${v.toFixed(0)} mm`,
  mm1: (v) => `${v.toFixed(1)} mm`,
  px: (v) => `${v.toFixed(0)} px`,
  px1: (v) => `${v.toFixed(1)} px`,
  ms: (v) => `${v.toFixed(0)} ms`,
  // Head pose signs (geometry/angles.py, face.js): yaw + = the participant's left, pitch + = up, roll + = clockwise.
  turn: (v) => signed(v, 1, '°', 'to their left', 'to their right'),
  tilt: (v) => signed(v, 1, '°', 'up', 'down'),
  roll: (v) => signed(v, 1, '°', 'clockwise', 'anticlockwise'),
  offx: (v) => signed(v, 0, ' px', 'right', 'left'),
  offy: (v) => signed(v, 0, ' px', 'low', 'high'),
  phase: phaseName,
  block: blockTitle,
  kind: (v) => BLOCK_KINDS[v] || String(v).replaceAll('_', ' '),
  role: (v) => ROLES[v] || String(v).replaceAll('_', ' '),
};

// Per-frame columns (labels.parquet + the viewer's score_* columns): [label, format].
export const COLUMNS = {
  score_counted: ['Counts toward the scores'], score_note: ['Note'],
  score_error_mm: ['Error', 'mm1'], score_error_deg: ['Error in degrees', 'deg2'], score_error_px: ['Error on screen', 'px'],
  score_offset_x_px: ['Sideways offset', 'offx'], score_offset_y_px: ['Up/down offset', 'offy'],
  score_dir_truth: ["Dot's third"], score_dir_estimate: ["Estimate's third"], score_dir_match: ['Same third'],
  score_tile_truth: ["Dot's tile"], score_tile_estimate: ["Estimate's tile"], score_tile_match: ['Same tile'],

  frame_idx: ['Frame', 'int'], t_ms: ['Time'], file: ['Image file'], has_crops: ['Face and eye crops saved'],

  phase: ['On screen', 'phase'], block_name: ['Block', 'block'], block: ['Block number', 'int'],
  block_type: ['Kind of block', 'kind'], block_role: ['Block used for', 'role'], trial: ['Trial', 'int'],
  segment: ['Part of the trial', 'int'], target_visible: ['Dot shown'], t_since_onset_ms: ['Since the dot appeared', 'ms'],
  trial_aborted: ['Trial cut short by a pause'], paused: ['Paused'], operator_flag: ['Operator marked "not looking"'],
  label_valid: ['Eyes settled on the dot'], label_valid_face: ['Settled, with a face found'],
  on_screen: ['Asked to look at the screen'], offscreen_direction: ['Side to look away to'],
  aoi_instructed: ['Picture asked for'],
  target_x_norm: ['Dot across (0 to 1)', 'n2'], target_y_norm: ['Dot down (0 to 1)', 'n2'],
  target_x_px: ['Dot across', 'px'], target_y_px: ['Dot down', 'px'],
  target_x_mm: ['Dot across', 'mm1'], target_y_mm: ['Dot down', 'mm1'],
  target_cam_x_mm: ['Dot from the camera, x', 'mm'], target_cam_y_mm: ['Dot from the camera, y', 'mm'],
  target_cam_z_mm: ['Dot from the camera, z', 'mm'],

  est_x_norm: ['Estimate across (0 to 1)', 'n2'], est_y_norm: ['Estimate down (0 to 1)', 'n2'],
  iris_u_r: ['Right iris, across the eye', 'n3'], iris_v_r: ['Right iris, up or down in the eye', 'n3'],
  iris_u_l: ['Left iris, across the eye', 'n3'], iris_v_l: ['Left iris, up or down in the eye', 'n3'],

  face_found: ['Face found'], n_faces: ['Faces in view', 'int'], distance_mm: ['Distance to the screen', 'mm'],
  iris_r_px: ['Right iris width', 'px1'], iris_l_px: ['Left iris width', 'px1'],
  ear_r: ['Right eye openness', 'n2'], ear_l: ['Left eye openness', 'n2'],
  head_yaw_deg: ['Head turn', 'turn'], head_pitch_deg: ['Head tilt', 'tilt'], head_roll_deg: ['Head roll', 'roll'],
  head_norm_yaw_deg: ['Head turn, straightened view', 'deg'], head_norm_pitch_deg: ['Head tilt, straightened view', 'deg'],
  blink_left: ['Left eye blink score', 'n2'], blink_right: ['Right eye blink score', 'n2'], blink: ['Blink'],

  gaze_face_yaw_deg: ['From the face, sideways', 'deg'], gaze_face_pitch_deg: ['From the face, up or down', 'deg'],
  gaze_eye_r_yaw_deg: ['From the right eye, sideways', 'deg'], gaze_eye_r_pitch_deg: ['From the right eye, up or down', 'deg'],
  gaze_eye_l_yaw_deg: ['From the left eye, sideways', 'deg'], gaze_eye_l_pitch_deg: ['From the left eye, up or down', 'deg'],
  gaze_norm_yaw_deg: ['Straightened view, sideways', 'deg'], gaze_norm_pitch_deg: ['Straightened view, up or down', 'deg'],
  gaze_x: ['Direction, x', 'n3'], gaze_y: ['Direction, y', 'n3'], gaze_z: ['Direction, z', 'n3'],

  face_luminance: ['Face brightness (0 to 255)', 'int'], frame_luminance: ['Image brightness (0 to 255)', 'int'],
  face_clipped: ['Face too bright', 'pct'], face_crushed: ['Face too dark', 'pct'],
  side_light_ratio: ['Light from one side (ratio)', 'n2'], eye_sharpness: ['Eye sharpness', 'int'],

  qc_n_faces: ['Faces found', 'int'], qc_face_ok: ['Face OK'], qc_yaw_deg: ['Head turn', 'turn'],
  qc_pitch_deg: ['Head tilt', 'tilt'], qc_roll_deg: ['Head roll', 'roll'], qc_distance_mm: ['Distance to the screen', 'mm'],
  qc_iris_px: ['Iris width', 'px1'], qc_blink_left: ['Left eye blink score', 'n2'], qc_blink_right: ['Right eye blink score', 'n2'],
};

export const columnLabel = (name) => COLUMNS[name]?.[0] || cap(name.replaceAll('_', ' '));

/** Display text for one per-frame value (booleans and missing values are the caller's). */
export function columnValue(name, v) {
  const f = COLUMNS[name]?.[1];
  if (typeof v === 'number') {
    if (f && FORMATS[f]) return FORMATS[f](v);
    if (Number.isInteger(v)) return String(v);
    const unit = { _ms: 'ms', _mm: 'mm1', _px: 'px1', _deg: 'deg', _norm: 'n2' }[name.match(/_(ms|mm|px|deg|norm)$/)?.[0]];
    return FORMATS[unit || 'n3'](v);
  }
  return f && FORMATS[f] && v !== '' ? FORMATS[f](v) : String(v);
}

// -- events -----------------------------------------------------------------------------------

const EVENT_NAMES = {
  session_start: 'Recording started', session_end: 'Recording ended', session_abort: 'Recording ended early',
  block_start: 'Block starts', block_end: 'Block ends', instructions_on: 'Card shown', instructions_off: 'Card closed',
  trial_start: 'Trial starts', trial_end: 'Trial ends', segment_start: 'Screen changes', sync_flash_on: 'Timing flash',
  sync_flash_off: 'Timing flash ends', requeue: 'Trial repeated', pause: 'Paused', resume: 'Resumed',
  operator_mark_on: 'Operator: not looking', operator_mark_off: 'Operator: looking again', aoi_layout: 'Pictures placed',
  cue_on: 'Cue shown', cue_spoken: 'Cue spoken', sound: 'Sound', viewport_change: 'Window resized',
  visibility_change: 'Recorder hidden or shown', fullscreen_change: 'Full screen on or off', qc_warning: 'Warning',
  head_reference: 'Head position saved', head_check: 'Head position checked', capture_fallback: 'Camera timing fallback',
};
export const eventName = (type) => EVENT_NAMES[type] || cap(String(type).replaceAll('_', ' '));

const SEGMENTS = { fixation: 'Dot appears', saccade_center: 'Dot at the centre', saccade_target: 'Dot jumps',
  head_motion: 'Dot for the head turn', blank: 'Blank screen', flash: 'Flash', look_away: 'Look away',
  aoi: 'Pictures', head_check: 'Head check dot' };
const PAUSES = { face_lost: 'face lost', operator: 'by the operator', tab_hidden: 'recorder hidden',
  fullscreen_exit: 'full screen closed' };

/** [what happened, details] for one event, in plain words. */
export function eventText(e) {
  const d = e.data || {};
  const trial = e.trial != null ? `Trial ${e.trial + 1}` : 'Trial';
  const at = e.x_norm != null && e.y_norm != null ? `at (${(+e.x_norm).toFixed(2)}, ${(+e.y_norm).toFixed(2)})` : '';
  switch (e.event) {
    case 'session_start': return [eventName(e.event), d.protocol?.name || ''];
    case 'block_start': return [`${blockTitle(d.name || d.type) || 'Block'} starts`, ''];
    case 'block_end': return [`${blockTitle(d.name || d.type) || 'Block'} ends`, ''];
    case 'instructions_on': return [eventName(e.event), d.text ? `“${d.text.length > 70 ? `${d.text.slice(0, 70)}…` : d.text}”` : ''];
    case 'trial_start': return [`${trial} starts`, d.retry_of != null ? 'a repeat' : ''];
    case 'trial_end': return [`${trial} ends`, d.aborted ? 'cut short by a pause' : ''];
    case 'segment_start': return [SEGMENTS[d.phase] || cap(phaseName(d.phase || d.kind)) || eventName(e.event), at];
    case 'pause': return [eventName(e.event), PAUSES[d.reason] || (d.reason || '').replaceAll('_', ' ')];
    case 'requeue': return [eventName(e.event), (d.reason || '').replaceAll('_', ' ')];
    case 'head_check': return [eventName(e.event), d.outcome === 'skipped' ? 'skipped' : d.ok === false ? 'not back in place' : 'back in place'];
    case 'cue_on': return [eventName(e.event), d.text || e.aoi || ''];
    default: return [eventName(e.event), d.message || d.reason || ''];
  }
}
