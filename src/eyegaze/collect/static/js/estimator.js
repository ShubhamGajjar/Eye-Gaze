// Real-Time Estimator: the recorder's Camera and Face check steps (precheck.js), then the adult
// protocol's calibration dots on the recording's stage, then BlazeGaze's estimate live. Frames
// go to this same server over a WebSocket (collect/estimator.py), which runs BlazeGaze on them
// and saves nothing. The camera is on only from the Camera step until the session ends: Esc,
// leaving or hiding the page turns it off. The last calibration is kept in this browser; when it
// was made on this screen, the page first offers to reuse it and go straight to the live estimate.

import { api } from './api.js';
import { Sound } from './audio.js';
import { Camera } from './camera.js';
import { drawTarget, shrinkFactor } from './draw.js';
import { precheckSteps } from './precheck.js';
import { $, $$, el, round, store, waitFor } from './util.js';

const DEFAULT_PX_PER_MM = 96 / 25.4;
const SAVED_KEY = 'estimator-calibration'; // the last calibration, in this browser's storage
const SEND_WIDTH = 1280; // frames are sent at most this wide (the server would scale them down anyway)
const JPEG_QUALITY = 0.85;
const TEST_RINGS = [[0.1, 0.14], [0.9, 0.14], [0.5, 0.5], [0.1, 0.86], [0.9, 0.86]]; // screen fractions
const METHOD_NAMES = {
  none: 'the model as it comes, no adjustment',
  offset: 'the model shifted to your eyes (offset)',
  affine: 'the model with a full 2-D correction (affine)',
};

const video = $('#cam');
const camera = new Camera(video);
const sound = new Sound();
const S = {
  view: null, effectsOk: false, device: null, protocol: null, tracker: null, trackerError: null,
  plan: null, stage: null, latest: null, calibration: null, reused: false, smoothing: true, panel: true,
};
window.__eyegaze = S; // inspected by browser checks

// ---------------------------------------------------------------------------------------
// Views (as in the recorder)

const VIEWS = ['resume', 'camera', 'align', 'stage', 'done'];
const STEPS = ['camera', 'align', 'stage', 'done']; // the numbered steps; 'resume' comes before them
function show(name) {
  VIEWS.forEach((v) => $(`#view-${v}`).classList.toggle('hidden', v !== name));
  const idx = STEPS.indexOf(name);
  $$('#steps li').forEach((li, i) => {
    li.classList.toggle('active', i === idx);
    li.classList.toggle('done', i < idx);
  });
  S.view = name;
}

function placeVideo(slot) {
  $(slot).prepend(video);
  video.play().catch(() => {});
}

const overlay = {
  show({ title = '', text = '', extra = null, keyHtml = '' }) {
    $('#overlay-title').textContent = title;
    $('#overlay-text').textContent = text;
    $('#overlay-extra').replaceChildren(...(extra ? [extra] : []));
    $('#overlay-key').innerHTML = keyHtml;
    $('#overlay').classList.remove('hidden');
  },
  setKey(html) {
    $('#overlay-key').innerHTML = html;
  },
  hide() {
    $('#overlay').classList.add('hidden');
    $('#overlay-extra').replaceChildren();
  },
};

const pxPerMm = () => S.device?.px_per_mm || DEFAULT_PX_PER_MM;
const deviceId = () => store.get('device', '') || 'this-laptop';

async function saveDevice(update) {
  S.device = await api(`/api/devices/${encodeURIComponent(deviceId())}`, {
    method: 'PUT', body: { ...S.device, ...update, device_id: deviceId() },
  });
}

const pre = precheckSteps({
  S, video, camera, sound, show, placeVideo, saveDevice, deviceId,
  onCameraBack: () => { location.href = '/'; },
  onStart: () => openStage(),
  alignLead: 'Sit as you will while you watch the estimate. You can go on when every line is ticked.',
  startLabel: 'Start calibration',
  skipLabel: 'Go on without face check',
  readyHint: 'Ready! Press Start calibration (or Space).',
  keysHtml: 'Calibration opens full screen: 9 dots, then the live estimate. Your keys: <kbd>Space</kbd> continue, '
    + '<kbd>Esc</kbd> stop (the camera turns off).',
});

// ---------------------------------------------------------------------------------------
// The connection to the server (BlazeGaze runs there)

class Link {
  constructor() {
    this.ws = null;
    this.inFlight = false;
    this.waiters = [];
    this.onFrame = null;
  }

  open() {
    return new Promise((resolve, reject) => {
      const proto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${proto}://${location.host}/api/estimator/stream`);
      ws.binaryType = 'arraybuffer';
      ws.onmessage = (e) => {
        const m = JSON.parse(e.data);
        if (m.type === 'ready') {
          this.ws = ws;
          this.device = m.device;
          resolve(m);
        } else if (m.type === 'error') {
          reject(new Error(m.error));
        } else if (m.type === 'frame') {
          this.inFlight = false;
          this.onFrame?.(m);
        } else {
          const w = this.waiters.findIndex((x) => x.type === m.type);
          if (w >= 0) this.waiters.splice(w, 1)[0].resolve(m);
        }
      };
      ws.onerror = () => reject(new Error('Could not reach the Eye-Gaze server.'));
      ws.onclose = () => {
        if (this.ws === ws) this.ws = null;
        this.inFlight = false;
        this.waiters.splice(0).forEach((w) => w.resolve({ type: w.type, ok: false, error: 'The connection to the server closed.' }));
      };
    });
  }

  command(obj) {
    this.ws?.send(JSON.stringify(obj));
  }

  request(obj, type) {
    return new Promise((resolve) => {
      this.waiters.push({ type, resolve });
      this.command(obj);
    });
  }

  close() {
    const ws = this.ws;
    this.ws = null;
    ws?.close();
  }
}

const link = new Link();
const grab = new OffscreenCanvas(1, 1);
const grabCtx = grab.getContext('2d');
const calib = { running: false, i: -1, t0: 0 };
let pumping = false;
let lastSent = 0;

/** The calibration dot a frame taken at t belongs to: only inside its settled window. */
function dotAt(t) {
  if (!calib.running || calib.i < 0) return null;
  const e = t - calib.t0;
  return e >= S.plan.settle_ms && e < S.plan.dwell_ms[calib.i] ? calib.i : null;
}

async function sendFrame() {
  if (!link.ws || link.inFlight || !video.videoWidth) return;
  link.inFlight = true;
  lastSent = performance.now();
  const t = performance.now();
  const dot = dotAt(t);
  const scale = Math.min(1, SEND_WIDTH / video.videoWidth);
  const w = Math.round(video.videoWidth * scale);
  const h = Math.round(video.videoHeight * scale);
  if (grab.width !== w || grab.height !== h) {
    grab.width = w;
    grab.height = h;
  }
  grabCtx.drawImage(video, 0, 0, w, h); // the frame on screen now, never mirrored
  const jpeg = new Uint8Array(await (await grab.convertToBlob({ type: 'image/jpeg', quality: JPEG_QUALITY })).arrayBuffer());
  const header = new TextEncoder().encode(JSON.stringify({ t_ms: t, dot }));
  const msg = new Uint8Array(4 + header.length + jpeg.length);
  new DataView(msg.buffer).setUint32(0, header.length, true);
  msg.set(header, 4);
  msg.set(jpeg, 4 + header.length);
  if (link.ws) link.ws.send(msg);
  else link.inFlight = false;
}

function startPump() {
  if (pumping) return;
  pumping = true;
  const tick = () => {
    if (!pumping) return;
    sendFrame();
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(tick);
    else requestAnimationFrame(tick);
  };
  tick();
  // Browsers may throttle the frame callback of a covered video: keep frames coming anyway.
  S.watchdog = setInterval(() => {
    if (pumping && performance.now() - lastSent > 150) sendFrame();
  }, 50);
}

function stopPump() {
  pumping = false;
  clearInterval(S.watchdog);
}

// ---------------------------------------------------------------------------------------
// Live counts for the summary

const stats = { start: 0, frames: 0, ok: 0, blink: 0, no_face: 0 };

link.onFrame = (m) => {
  S.latest = m;
  if (S.stage === 'live') {
    stats.frames += 1;
    if (m.status in stats) stats[m.status] += 1;
    renderLive();
  } else if (S.stage === 'intro') {
    overlay.setKey(introKey());
  }
};

// ---------------------------------------------------------------------------------------
// 3. Full-screen stage: calibration dots, then the live estimate

async function enterFullscreen() {
  if (document.fullscreenElement) return;
  try {
    await document.documentElement.requestFullscreen({ navigationUI: 'hide' });
  } catch (err) {
    console.warn('full screen refused', err);
  }
  await waitFor(() => !!document.fullscreenElement, 2000);
}

function exitFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}

function stageParts({ banner = false, panel = false, keys = false }) {
  $('#est-banner').classList.toggle('hidden', !banner);
  $('#est-panel').classList.toggle('hidden', !panel);
  $('#est-keys').classList.toggle('hidden', !keys);
}

async function enterStage() {
  pre.gate.running = false;
  S.stage = 'starting';
  show('stage');
  placeVideo('#record-slot');
  stageParts({});
  await enterFullscreen();
}

/** Opens the connection (the model loads on first use) and tells it the screen size. */
async function connect() {
  if (!link.ws) {
    overlay.show({ title: 'Starting the gaze model…', text: 'A few seconds the first time.' });
    await link.open();
  }
  S.latest = null;
  link.command({ type: 'screen', px: [innerWidth, innerHeight], mm: [innerWidth / pxPerMm(), innerHeight / pxPerMm()] });
}

async function openStage() {
  if (S.view === 'stage') return;
  S.reused = false;
  await enterStage();
  try {
    await connect();
  } catch (err) {
    overlay.hide();
    exitFullscreen();
    await pre.openAlign();
    $('#align-error').textContent = err.message;
    return;
  }
  if (S.stage !== 'starting') return; // Esc while it was starting
  startPump();
  showIntro();
}

// -- the last calibration, kept in this browser ------------------------------------------

/** The kept calibration, if it was made on this screen (it is in screen fractions). */
function savedCalibration() {
  const c = store.get(SAVED_KEY);
  return c && c.method && c.screen?.[0] === screen.width && c.screen?.[1] === screen.height ? c : null;
}

function saveCalibration(r) {
  const { method, params, heldout_error_px, methods, dots_used } = r;
  store.set(SAVED_KEY, {
    method, params, heldout_error_px, methods, dots_used, screen: [screen.width, screen.height], saved_at: new Date().toISOString(),
  });
}

function showResume(saved) {
  const when = new Date(saved.saved_at);
  const cm = saved.heldout_error_px / pxPerMm() / 10;
  $('#resume-lead').textContent = `Calibrated on ${when.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })} at `
    + `${when.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}, about ${cm.toFixed(1)} cm off `
    + `(${METHOD_NAMES[saved.method] || saved.method}). It fits only the same person, sitting where they sat then.`;
  $('#resume-error').textContent = '';
  show('resume');
}

/** Straight to the live estimate with the kept calibration: camera on, no face check, no dots. */
async function resumeLive() {
  const saved = savedCalibration();
  if (!saved) return pre.openCamera();
  S.reused = true;
  await enterStage(); // full screen first, while the click still counts as a user action
  overlay.show({ title: 'Turning the camera on…', text: '' });
  const cam = store.get('camera', {});
  if (cam.res) $('#res-select').value = cam.res;
  if (cam.fps) $('#fps-select').value = cam.fps;
  await pre.startCamera(); // the camera chosen last time, as the Camera step would open it
  const fail = async (message, toCamera = false) => {
    S.stage = null;
    stopPump();
    overlay.hide();
    exitFullscreen();
    if (toCamera) await pre.openCamera();
    else {
      camera.stop();
      showResume(saved);
      $('#resume-error').textContent = message;
    }
  };
  if (!camera.stream) return fail('', true); // the Camera step shows why
  placeVideo('#record-slot');
  try {
    await connect();
  } catch (err) {
    return fail(err.message);
  }
  if (S.stage !== 'starting') return;
  const r = await link.request({ type: 'use_calibration', method: saved.method, params: saved.params }, 'calibration_set');
  if (!r.ok) return fail(r.error);
  if (S.stage !== 'starting') return;
  S.calibration = saved;
  startPump();
  startLive();
}

$('#resume-live').addEventListener('click', () => resumeLive());
$('#resume-new').addEventListener('click', () => pre.openCamera());

function introKey() {
  return S.latest?.ready
    ? 'Press <kbd>Space</kbd> to start · <kbd>Esc</kbd> back to the face check'
    : S.latest?.status === 'no_face' ? 'Waiting for your face… · <kbd>Esc</kbd> back to the face check'
      : 'Getting ready… · <kbd>Esc</kbd> back to the face check';
}

function showIntro() {
  S.stage = 'intro';
  stageParts({});
  const n = S.plan.targets.length;
  const secs = Math.round(S.plan.dwell_ms.reduce((a, b) => a + b, 0) / 1000);
  overlay.show({
    title: 'Calibration',
    text: 'A dot appears in one place after another. Look at the centre of each dot until it moves on, and keep your head still.',
    extra: el('p', { class: 'muted', text: `${n} dots, about ${secs} seconds: the same dots as the recording's first level.` }),
    keyHtml: introKey(),
  });
}

async function runDots() {
  S.stage = 'dots';
  overlay.hide();
  link.command({ type: 'reset' });
  calib.running = true;
  for (let i = 0; i < S.plan.targets.length; i++) {
    calib.i = i;
    calib.t0 = performance.now();
    await new Promise((r) => setTimeout(r, S.plan.dwell_ms[i]));
    if (S.stage !== 'dots') break; // cancelled
  }
  calib.running = false;
  calib.i = -1;
  if (S.stage !== 'dots') return;
  S.stage = 'fitting';
  overlay.show({ title: 'Working out your calibration…', text: '' });
  await waitFor(() => !link.inFlight, 3000); // the last frames of the last dot count too
  const r = await link.request({ type: 'calibrate', targets: S.plan.targets }, 'calibration');
  if (S.stage === 'fitting') showCalibrated(r);
}

function quality(px) {
  const pct = Math.round((100 * px) / innerWidth);
  const cm = px / pxPerMm() / 10;
  if (cm <= 2.5) return [`Good: about ${pct}% of the screen width.`, 'Good enough to tell which part of the screen you look at.'];
  if (cm <= 4.5) return [`Okay: about ${pct}% of the screen width.`, 'It can tell left from right and top from bottom, but not small objects.'];
  return [`Rough: about ${pct}% of the screen width.`, 'Try again with your face lit from the front, the laptop at eye level and your head still.'];
}

function showCalibrated(r) {
  if (!r.ok) {
    S.stage = 'failed';
    overlay.show({
      title: "Calibration didn't work", text: r.error || 'Something went wrong.',
      keyHtml: 'Press <kbd>Space</kbd> to try again · <kbd>Esc</kbd> back to the face check',
    });
    return;
  }
  S.stage = 'calibrated';
  S.calibration = r;
  saveCalibration(r);
  const cm = r.heldout_error_px / pxPerMm() / 10;
  const [verdict, advice] = quality(r.heldout_error_px);
  overlay.show({
    title: 'Calibration done',
    text: 'On each dot, with that dot left out of the calibration, the estimate was off by about',
    extra: el('div', {},
      el('p', { class: 'est-big', text: `${cm.toFixed(1)} cm` }),
      el('p', {}, el('strong', { text: verdict }), ` ${advice}`),
      el('p', { class: 'muted small', text: `Used: ${METHOD_NAMES[r.method] || r.method}, the best of ${Object.keys(r.methods).length} ways measured the same way. `
        + `Dots used: ${r.dots_used} of ${S.plan.targets.length}.` })),
    keyHtml: 'Press <kbd>Space</kbd> to watch it live · <kbd>C</kbd> calibrate again · <kbd>Esc</kbd> back to the face check',
  });
}

function startLive() {
  S.stage = 'live';
  overlay.hide();
  Object.assign(stats, { start: performance.now(), frames: 0, ok: 0, blink: 0, no_face: 0 });
  const preview = el('div', { class: 'preview mirrored' });
  const v = el('video', { playsinline: '', muted: '', autoplay: '' });
  v.muted = true;
  v.srcObject = camera.stream;
  preview.append(v);
  v.play().catch(() => {});
  $('#est-panel-video').replaceChildren(preview);
  stageParts({ banner: true, panel: S.panel, keys: true });
  renderLive();
}

function renderLive() {
  const m = S.latest || {};
  const off = m.gaze && (m.gaze[0] < -0.05 || m.gaze[0] > 1.05 || m.gaze[1] < -0.05 || m.gaze[1] > 1.05);
  const sub = $('#est-banner-sub');
  sub.classList.toggle('warn', Boolean(off) || m.status !== 'ok');
  sub.textContent = m.status === 'no_face' ? 'Your face is not visible to the camera.'
    : m.status === 'blink' ? 'Eyes closed.'
      : off ? 'The estimate is off the screen. If you are looking at the screen, press C to calibrate again.'
        : 'Test it: look at a ring. It turns green when the dot reaches it.';
  const status = $('#est-status');
  status.textContent = { ok: 'Tracking', blink: 'Blink', no_face: 'No face' }[m.status] || '…';
  status.className = `badge ${m.status === 'ok' ? 'ok' : 'bad'}`;
  const secs = (performance.now() - stats.start) / 1000;
  $('#est-speed').textContent = `${secs > 0 ? round(stats.frames / secs, 0) : 0} estimates a second · ${link.device || ''}`;
  $('#est-keys').innerHTML = `<kbd>S</kbd> smoothing ${S.smoothing ? 'on' : 'off'} · <kbd>H</kbd> ${S.panel ? 'hide' : 'show'} camera · `
    + '<kbd>C</kbd> calibrate again · <kbd>Esc</kbd> stop';
}

// -- drawing ------------------------------------------------------------------------------

const canvas = $('#stim');
const ctx = canvas.getContext('2d', { alpha: false });

function dot(x, y, r, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

function draw() {
  requestAnimationFrame(draw);
  if (S.view !== 'stage') return;
  const W = innerWidth;
  const H = innerHeight;
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = S.plan?.background || '#404040';
  ctx.fillRect(0, 0, W, H);
  const ppm = pxPerMm();
  if (S.stage === 'dots' && calib.i >= 0) {
    const [x, y] = S.plan.targets[calib.i];
    const e = performance.now() - calib.t0;
    const r = Math.max(4, S.plan.radius_mm * ppm) * shrinkFactor(e, S.plan.shrink_ms);
    drawTarget(ctx, x * W, y * H, r, { profile: 'adult', tMs: e }); // as the recorder draws it
  }
  if (S.stage === 'live') {
    const m = S.latest || {};
    const g = m.status === 'ok' ? (S.smoothing ? m.smooth : m.gaze) : null;
    const err = S.calibration ? S.calibration.heldout_error_px : 0;
    const hit = Math.max(25 * ppm, 0.8 * err); // within 2.5 cm or the measured accuracy
    for (const [rx, ry] of TEST_RINGS) {
      const on = g && Math.hypot(g[0] * W - rx * W, g[1] * H - ry * H) < hit;
      ctx.beginPath();
      ctx.arc(rx * W, ry * H, 12 * ppm, 0, 2 * Math.PI);
      ctx.fillStyle = on ? 'rgba(30,158,116,0.55)' : 'rgba(255,255,255,0.06)';
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = on ? '#3ddc97' : 'rgba(255,255,255,0.45)';
      ctx.stroke();
    }
    const clamp = (v, hi) => Math.min(hi, Math.max(0, v));
    if (g && S.smoothing && m.gaze) dot(clamp(m.gaze[0] * W, W), clamp(m.gaze[1] * H, H), 4, 'rgba(230,230,230,0.8)');
    if (g) dot(clamp(g[0] * W, W), clamp(g[1] * H, H), Math.max(10, 4.5 * ppm), '#ff9f1c', '#11233b');
  }
}
requestAnimationFrame(draw);

// -- keys ---------------------------------------------------------------------------------

function escape() {
  if (S.view !== 'stage') return;
  if (S.stage === 'live' || S.reused) finish('stopped'); // a reused calibration had no face check to go back to
  else backToAlign();
}

async function backToAlign() {
  S.stage = null;
  calib.running = false;
  stopPump();
  overlay.hide();
  exitFullscreen();
  await pre.openAlign();
}

window.addEventListener('keydown', (e) => {
  if (S.view !== 'stage') return;
  const k = e.key.toLowerCase();
  if (k === 'escape') {
    escape();
    return;
  }
  if (k === ' ') e.preventDefault();
  if (S.stage === 'intro' && k === ' ' && S.latest?.ready) runDots();
  else if (S.stage === 'failed' && k === ' ') showIntro();
  else if (S.stage === 'calibrated' && k === ' ') startLive();
  else if (['calibrated', 'live'].includes(S.stage) && k === 'c') { S.reused = false; showIntro(); }
  else if (S.stage === 'live' && k === 's') { S.smoothing = !S.smoothing; renderLive(); }
  else if (S.stage === 'live' && k === 'h') { S.panel = !S.panel; stageParts({ banner: true, panel: S.panel, keys: true }); renderLive(); }
});
// Esc usually leaves full screen before the page sees the key, so leaving full screen counts as Esc.
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) escape(); });

// ---------------------------------------------------------------------------------------
// 4. Done: the camera is off

function finish(reason) {
  const wasLive = S.stage === 'live';
  S.stage = null;
  calib.running = false;
  stopPump();
  link.close();
  camera.stop();
  overlay.hide();
  exitFullscreen();
  show('done');
  const secs = (performance.now() - stats.start) / 1000;
  const r = S.calibration;
  $('#done-title').textContent = reason === 'hidden' ? 'The camera was turned off' : 'Finished: the camera is off';
  $('#done-again').textContent = S.effectsOk ? 'Calibrate again' : 'Start again';
  const facts = wasLive ? [
    ['Watched', `${round(secs, 0)} s`],
    ['Estimates', `${stats.frames} (${secs > 0 ? round(stats.frames / secs, 0) : 0} a second)`],
    ['Face and eyes tracked', stats.frames ? `${Math.round((100 * stats.ok) / stats.frames)} %` : '–'],
    ['Accuracy', r ? `about ${(r.heldout_error_px / pxPerMm() / 10).toFixed(1)} cm` : '–'],
    ['Calibration', r ? `${r.method}${S.reused ? ' (kept from last time)' : ''}` : '–'],
    ['Model', `BlazeGaze on ${link.device || '?'}`],
  ] : [];
  $('#done-summary').replaceChildren(
    el('p', { class: 'muted', text: reason === 'hidden'
      ? 'You left the page, so the camera was turned off. Nothing was saved.'
      : 'No video or estimates were saved. Accuracy is measured on the calibration dots, each left out of the fit in turn.' }),
    ...(facts.length ? [el('dl', { class: 'done-facts' }, ...facts.map(([k, v]) => el('div', {}, el('dt', { text: k }), el('dd', { text: v }))))] : []),
  );
}

$('#done-again').addEventListener('click', async () => {
  if (!S.effectsOk) {
    await pre.openCamera();
    return;
  }
  await pre.startCamera();
  await pre.openAlign();
});

// Leaving or hiding the page turns the camera off.
document.addEventListener('visibilitychange', () => {
  if (document.hidden && camera.stream) finish('hidden');
});
window.addEventListener('pagehide', () => {
  link.close();
  camera.stop();
});

// ---------------------------------------------------------------------------------------
// Start

async function init() {
  let status;
  try {
    status = await api('/api/estimator');
    const protocols = await api('/api/protocols');
    S.protocol = protocols.find((p) => p.name === status.calibration.protocol) || protocols.find((p) => p.profile === 'adult');
    S.device = await api(`/api/devices/${encodeURIComponent(deviceId())}`);
  } catch (err) {
    $('#estimator-error').textContent = `Can't reach the Eye-Gaze server (${err.message}). Start it with: uv run eyegaze`;
    return;
  }
  if (status.state !== 'ready') {
    $('#estimator-error').textContent = status.error;
    return;
  }
  S.plan = status.calibration;
  const saved = savedCalibration();
  if (saved) showResume(saved);
  else await pre.openCamera();
}

init();
