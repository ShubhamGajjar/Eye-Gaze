// Face tracking (MediaPipe Face Landmarker, 478 landmarks incl. irises + blendshapes) and the
// measurements behind the face-alignment gate and live QC.
//
// Distance is estimated from the iris: its visible diameter is ~11.7 mm for nearly everyone
// over ~2 years old, regardless of ethnicity, eye colour or face size. That makes it a fair
// ruler for children too (face width and eye spacing scale with age; the iris barely does).
//
// Sign conventions (participant-centred, identical to eyegaze.geometry.angles):
//   yaw  > 0  face turned to the participant's own left
//   pitch > 0 face tilted up
//   roll > 0  clockwise in the raw (non-mirrored) camera image

import { deg, median } from './util.js';

const VENDOR = '/vendor/mediapipe';
export const IRIS_MM = 11.7;

// Landmark indices (MediaPipe face mesh; "right" = the participant's own right eye).
export const EYE_R = { outer: 33, inner: 133, top: 159, bottom: 145, iris: [468, 469, 470, 471, 472] };
export const EYE_L = { outer: 263, inner: 362, top: 386, bottom: 374, iris: [473, 474, 475, 476, 477] };
const FOREHEAD = 10;
const CHIN = 152;

export class FaceTracker {
  /**
   * delegate 'auto' tries the GPU first (smooth 30 Hz face check). 'CPU' never touches the
   * GPU: used during recording, where a synchronous GPU readback could freeze the page if
   * the GPU process resets.
   */
  static async create({ numFaces = 2, delegate = 'auto' } = {}) {
    const { FaceLandmarker, FilesetResolver } = await import(`${VENDOR}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${VENDOR}/wasm`);
    const options = (d) => ({
      baseOptions: { modelAssetPath: '/vendor/models/face_landmarker.task', delegate: d },
      runningMode: 'VIDEO',
      numFaces,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
    if (delegate === 'CPU') return new FaceTracker(await FaceLandmarker.createFromOptions(fileset, options('CPU')), 'CPU');
    try {
      return new FaceTracker(await FaceLandmarker.createFromOptions(fileset, options('GPU')), 'GPU');
    } catch (err) {
      console.warn('GPU delegate unavailable, using CPU', err);
      return new FaceTracker(await FaceLandmarker.createFromOptions(fileset, options('CPU')), 'CPU');
    }
  }

  constructor(landmarker, delegate) {
    this.landmarker = landmarker;
    this.delegate = delegate;
    this.lastTs = 0;
  }

  close() {
    try {
      this.landmarker.close();
    } catch {
      /* already closed */
    }
  }

  /** Detect on the video element's current frame; timestamps must strictly increase. */
  detect(video, tMs = performance.now()) {
    let ts = Math.round(tMs);
    if (ts <= this.lastTs) ts = this.lastTs + 1;
    this.lastTs = ts;
    return this.landmarker.detectForVideo(video, ts);
  }
}

/** Focal length (px) for the current resolution: checkerboard > distance calibration > FOV prior. */
export function focalFor(profile, width, height) {
  const key = `${width}x${height}`;
  if (profile?.intrinsics?.[key]) return { f: profile.intrinsics[key].fx, source: 'checkerboard' };
  if (profile?.focal_px?.[key]) return { f: profile.focal_px[key], source: 'distance_calibration' };
  const hfov = profile?.hfov_deg_prior || 70;
  return { f: width / 2 / Math.tan(((hfov / 2) * Math.PI) / 180), source: 'fov_prior' };
}

export function poseFromMatrix(m) {
  const d = m.data;
  // Translation z is large and negative (camera looks down -z). Use it to detect the layout.
  const colMajor = Math.abs(d[14]) >= Math.abs(d[11]);
  const R = (r, c) => (colMajor ? d[c * 4 + r] : d[r * 4 + c]);
  const fx = R(0, 2);
  const fy = R(1, 2);
  const fz = R(2, 2); // the face's forward axis in OpenGL camera coords (y up, z toward viewer)
  return {
    yaw: deg(Math.atan2(fx, fz)),
    pitch: deg(Math.atan2(fy, Math.hypot(fx, fz))),
    roll: deg(Math.atan2(-R(1, 0), R(0, 0))),
  };
}

function poseFromLandmarks(P) {
  const a = P(EYE_R.outer);
  const b = P(EYE_L.outer);
  const top = P(FOREHEAD);
  const chin = P(CHIN);
  return {
    yaw: deg(Math.atan2(b[2] - a[2], b[0] - a[0])),
    pitch: deg(Math.atan2(top[2] - chin[2], chin[1] - top[1])),
    roll: deg(Math.atan2(b[1] - a[1], b[0] - a[0])),
  };
}

/** Turn a FaceLandmarker result into the numbers the gate and QC need. */
export function analyze(result, W, H, focalPx) {
  const faces = result?.faceLandmarks || [];
  if (!faces.length) return { nFaces: 0 };
  let best = 0;
  let bestArea = -1;
  const boxes = faces.map((lm) => {
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (const p of lm) {
      if (p.x < x0) x0 = p.x;
      if (p.y < y0) y0 = p.y;
      if (p.x > x1) x1 = p.x;
      if (p.y > y1) y1 = p.y;
    }
    return { x: x0 * W, y: y0 * H, w: (x1 - x0) * W, h: (y1 - y0) * H };
  });
  boxes.forEach((b, i) => {
    if (b.w * b.h > bestArea) {
      bestArea = b.w * b.h;
      best = i;
    }
  });
  const lm = faces[best];
  const P = (i) => [lm[i].x * W, lm[i].y * H, lm[i].z * W];
  const irisDiameter = (ids) => {
    const c = P(ids[0]);
    let s = 0;
    for (let k = 1; k < ids.length; k++) {
      const p = P(ids[k]);
      s += Math.hypot(p[0] - c[0], p[1] - c[1]);
    }
    return (2 * s) / (ids.length - 1);
  };
  const irisR = irisDiameter(EYE_R.iris);
  const irisL = irisDiameter(EYE_L.iris);
  // A turned head foreshortens one iris; when they disagree, trust the larger one.
  const iris = Math.abs(irisR - irisL) / Math.max(irisR, irisL) > 0.25 ? Math.max(irisR, irisL) : (irisR + irisL) / 2;
  const eyeCenter = (e) => {
    const a = P(e.outer);
    const b = P(e.inner);
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  };
  const eR = eyeCenter(EYE_R);
  const eL = eyeCenter(EYE_L);
  const mid = [(eR[0] + eL[0]) / 2, (eR[1] + eL[1]) / 2];
  const matrix = result.facialTransformationMatrixes?.[best];
  const pose = matrix ? poseFromMatrix(matrix) : poseFromLandmarks(P);
  const cats = result.faceBlendshapes?.[best]?.categories || [];
  const score = (name) => cats.find((c) => c.categoryName === name)?.score ?? null;
  return {
    nFaces: faces.length,
    landmarks: lm,
    bbox: boxes[best],
    irisPx: iris,
    irisR,
    irisL,
    distanceMm: focalPx ? (focalPx * IRIS_MM) / iris : null,
    // Face centre offset in the RAW image, -1..1 (x>0: participant sits to their own left).
    offset: [(mid[0] - W / 2) / (W / 2), (mid[1] - H / 2) / (H / 2)],
    eyeR: eR,
    eyeL: eL,
    ...pose,
    blinkL: score('eyeBlinkLeft'),
    blinkR: score('eyeBlinkRight'),
  };
}

const lightCanvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(64, 64) : null;
const lightCtx = lightCanvas?.getContext('2d', { willReadFrequently: true });

/**
 * Lighting quality of the face region. Uses clipping and left/right ratios — never an
 * absolute "too dark" threshold on skin brightness, which would wrongly flag darker skin.
 */
export function measureLighting(video, bbox) {
  if (!lightCtx || !bbox || bbox.w < 8 || bbox.h < 8) return null;
  lightCtx.drawImage(video, bbox.x, bbox.y, bbox.w, bbox.h, 0, 0, 64, 64);
  const px = lightCtx.getImageData(0, 0, 64, 64).data;
  let sum = 0, clipped = 0, crushed = 0, left = 0, right = 0;
  for (let i = 0, k = 0; i < px.length; i += 4, k++) {
    const y = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2];
    sum += y;
    if (y > 250) clipped++;
    if (y < 12) crushed++;
    if (k % 64 < 32) left += y;
    else right += y;
  }
  const n = 64 * 64;
  const ratio = Math.max(left, right) / Math.max(1, Math.min(left, right));
  return { luminance: sum / n, clipped: clipped / n, crushed: crushed / n, sideRatio: ratio };
}

// People blink every few seconds and trackers wobble for a frame: neither should restart the
// face check. A blink pauses the "hold steady" timer; other problems must last a moment
// before it resets; once ready, the check stays ready through brief problems.
export const BLINK_GRACE_MS = 700;
export const BAD_GRACE_MS = 300;
export const READY_HOLD_MS = 1000;

/**
 * Advance the face-check timer by `dt` ms given this frame's checks. Mutates `g`
 * ({stableMs, blinkMs, badMs, ready}) and returns {ok, blinking, brief, failing}.
 */
export function gateStep(g, checks, dt, stableTarget) {
  const failing = checks.filter((c) => c.required && !c.ok);
  const ok = !failing.length;
  const blinking = !ok && failing.every((c) => c.id === 'eyes');
  if (ok) {
    g.stableMs += dt;
    g.blinkMs = 0;
    g.badMs = 0;
  } else if (blinking) {
    g.blinkMs += dt; // hold the timer through a blink
    if (g.blinkMs > BLINK_GRACE_MS) g.stableMs = 0;
  } else {
    g.badMs += dt;
    g.blinkMs = 0;
    if (g.badMs > BAD_GRACE_MS) g.stableMs = 0;
  }
  if (g.stableMs >= stableTarget) g.ready = true;
  else if (g.ready && (g.badMs > READY_HOLD_MS || g.blinkMs > READY_HOLD_MS)) g.ready = false;
  const brief = (blinking && g.blinkMs <= BLINK_GRACE_MS) || (!ok && !blinking && g.badMs <= BAD_GRACE_MS);
  return { ok, blinking, brief, failing };
}

/** Evaluate the gate's checks. Returns [{id, label, ok, required, value, hint}]. */
export function evaluate(m, light, th, profile) {
  const child = profile === 'child';
  const checks = [];
  const add = (id, label, ok, required, value, hint) => checks.push({ id, label, ok, required, value, hint });
  if (!m || m.nFaces === 0) {
    add('face', 'Face visible', false, true, '', 'No face in view. Sit in front of the camera.');
    return checks;
  }
  add('face', 'Face visible', true, true, '', '');
  add('single', 'Only one face', m.nFaces === 1, !child, m.nFaces > 1 ? `${m.nFaces} faces` : '',
    'Only the participant should be in view.');
  const [dMin, dMax] = th.distance_mm;
  const d = m.distanceMm;
  add('distance', `Distance ${Math.round(dMin / 10)}–${Math.round(dMax / 10)} cm`, d != null && d >= dMin && d <= dMax, true,
    d != null ? `≈ ${Math.round(d / 10)} cm` : '?', d != null && d < dMin ? 'Move back a little.' : 'Move a little closer.');
  const [ox, oy] = m.offset;
  const c = th.max_center_offset;
  let centreHint = '';
  if (ox > c) centreHint = 'Move a little to your right.';
  else if (ox < -c) centreHint = 'Move a little to your left.';
  else if (oy > c) centreHint = 'Sit up a little, or tilt the screen forward a little.';
  else if (oy < -c) centreHint = 'Lower your head a little, or tilt the screen back.';
  add('centre', 'Face centred', Math.abs(ox) <= c && Math.abs(oy) <= c, true, '', centreHint);
  let poseHint = '';
  if (m.yaw > th.max_yaw_deg) poseHint = 'Turn your head a little to your right.';
  else if (m.yaw < -th.max_yaw_deg) poseHint = 'Turn your head a little to your left.';
  else if (m.pitch > th.max_pitch_deg) poseHint = 'Lower your chin a little.';
  else if (m.pitch < -th.max_pitch_deg) poseHint = 'Lift your chin a little.';
  else if (Math.abs(m.roll) > th.max_roll_deg) poseHint = "Keep your head level (don't tilt it).";
  add('pose', 'Facing the screen', !poseHint, true,
    `turn ${Math.round(m.yaw)}°, tilt ${Math.round(m.pitch)}°, roll ${Math.round(m.roll)}°`, poseHint);
  const blink = Math.max(m.blinkL ?? 0, m.blinkR ?? 0);
  add('eyes', 'Eyes open', blink <= th.max_blink, true, '', 'Open your eyes and look at the screen.');
  add('iris', 'Eyes big enough in the picture', m.irisPx >= th.min_iris_px, true, `iris ${m.irisPx.toFixed(0)} px wide`,
    'Move closer, or choose a higher camera resolution.');
  if (light) {
    let hint = '';
    if (light.clipped > 0.08) hint = 'Too much light on the face, or a bright window. Dim it or turn a little.';
    else if (light.crushed > 0.35) hint = 'The face is in shadow. Add a light in front of you.';
    else if (light.sideRatio > 2.0) hint = 'Light comes from one side. Face the window or lamp.';
    add('light', 'Even lighting', !hint, false, `one side ${light.sideRatio.toFixed(1)}× brighter`, hint);
  }
  return checks;
}

/** Summary of the last stable window for meta.json (medians). */
export function summarize(samples, lights) {
  return {
    distance_mm: median(samples.map((s) => s.distanceMm)),
    iris_px: median(samples.map((s) => s.irisPx)),
    yaw_deg: median(samples.map((s) => s.yaw)),
    pitch_deg: median(samples.map((s) => s.pitch)),
    roll_deg: median(samples.map((s) => s.roll)),
    face_luminance: median(lights.map((l) => l?.luminance)),
    side_light_ratio: median(lights.map((l) => l?.sideRatio)),
  };
}

/** Draw eye corners, irises and the target oval on the (raw-orientation) overlay canvas. */
export function drawOverlay(ctx, m, W, H, allOk) {
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = Math.max(2, W / 400);
  ctx.strokeStyle = allOk ? 'rgba(48,164,108,0.9)' : 'rgba(255,255,255,0.65)';
  ctx.setLineDash([10, 8]);
  ctx.beginPath();
  ctx.ellipse(W / 2, H / 2, W * 0.15, H * 0.33, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  if (!m || !m.nFaces) return;
  const lm = m.landmarks;
  ctx.fillStyle = allOk ? '#30a46c' : '#f5c542';
  for (const e of [EYE_R, EYE_L]) {
    for (const i of [e.outer, e.inner, e.top, e.bottom]) {
      ctx.beginPath();
      ctx.arc(lm[i].x * W, lm[i].y * H, Math.max(2, W / 500), 0, Math.PI * 2);
      ctx.fill();
    }
    const c = lm[e.iris[0]];
    ctx.beginPath();
    ctx.arc(c.x * W, c.y * H, (e === EYE_R ? m.irisR : m.irisL) / 2, 0, Math.PI * 2);
    ctx.strokeStyle = '#3e8ef7';
    ctx.stroke();
  }
}
