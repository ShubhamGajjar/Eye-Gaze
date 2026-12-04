// Recorder app: participant form → screen size → camera → face check → recording → summary.

import { api, Logger, Stream } from './api.js';
import { Sound } from './audio.js';
import { Camera, FrameCapture } from './camera.js';
import { analyze, evaluate, FaceTracker, focalFor, summarize } from './face.js';
import { HeadGuard, medianPose, poseFrom } from './head.js';
import { Player } from './player.js';
import { precheckSteps } from './precheck.js';
import { $, $$, AUTO, el, measureRefreshHz, params, round, sleep, store, waitFor } from './util.js';

const CARD_W_MM = 85.6;
const CARD_H_MM = 53.98;
const DEFAULT_PX_PER_MM = 96 / 25.4;
const JPEG_QUALITY = Number(params.get('quality')) || 0.92;
// Monk Skin Tone scale (Google, CC BY 4.0) reference colours.
const MST = ['#f6ede4', '#f3e7db', '#f7ead0', '#eadaba', '#d7bd96', '#a07e56', '#825c43', '#604134', '#3a312a', '#292420'];

const video = $('#cam');
const camera = new Camera(video);
const sound = new Sound();
const S = {
  protocols: [], protocol: null, form: null, device: null, tracker: null,
  trackerError: null, precheck: null, effectsOk: false, recording: false,
  faceLostOverrides: 0, faceLostPauseOff: false, qcTracker: null, qcSlow: 0,
};
window.__eyegaze = S; // inspected by the browser end-to-end test

// ---------------------------------------------------------------------------------------
// Views

const VIEWS = ['setup', 'display', 'camera', 'align', 'record', 'done'];
function show(name) {
  VIEWS.forEach((v) => $(`#view-${v}`).classList.toggle('hidden', v !== name));
  const idx = VIEWS.indexOf(name);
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
  show({ title = '', text = '', extra = null, keyHtml = 'Press <kbd>Space</kbd> to continue' }) {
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

/** A second, mirrored <video> on the same stream (the capture element is never moved). */
function makePreview() {
  const wrap = el('div', { class: 'preview mirrored' });
  const v = el('video', { playsinline: '', muted: '', autoplay: '' });
  v.muted = true;
  v.srcObject = camera.stream;
  wrap.append(v);
  v.play().catch(() => {});
  return wrap;
}

// ---------------------------------------------------------------------------------------
// 1. Setup

async function init() {
  try {
    S.protocols = await api('/api/protocols');
  } catch (err) {
    $('#setup-error').textContent = `Can't reach the Eye-Gaze server (${err.message}). Start it with: uv run eyegaze`;
    return;
  }
  const sel = $('#protocol-select');
  const length = (m) => (m < 1 ? `${Math.round(m * 60)} s` : `${m} min`);
  sel.replaceChildren(...S.protocols.map((p) => el('option', { value: p.name, text: `${p.name} (about ${length(p.estimated_minutes)}, ${p.profile})` })));
  sel.value = params.get('protocol') || store.get('protocol', 'adult_standard');
  if (!sel.value) sel.selectedIndex = 0;
  sel.addEventListener('change', describeProtocol);
  describeProtocol();

  $('#mst-swatches').replaceChildren(...MST.map((c, i) => el('label', { title: `MST ${i + 1}` },
    el('input', { type: 'radio', name: 'mst', value: String(i + 1), 'aria-label': `Monk skin tone ${i + 1}` }),
    Object.assign(el('span'), { style: `background:${c}` }))));
  const form = $('#setup-form');
  form.elements.obtained_by.value = store.get('operator', '');
  form.elements.device_id.value = store.get('device', '');
  form.elements.age_group.addEventListener('change', onAgeGroup);
  $('#gen-id').addEventListener('click', () => {
    form.elements.participant_id.value = `P${Date.now().toString(36).slice(-5).toUpperCase()}`;
  });
  form.addEventListener('submit', onSetup);
  onAgeGroup();
  loadRecent();
  wireDisplay();
  wirePrecheck();
  $('#done-again').addEventListener('click', () => location.reload());
  document.addEventListener('visibilitychange', onVisibility);
  document.addEventListener('fullscreenchange', onFullscreen);
  if (AUTO) autoRun();
}

function describeProtocol() {
  const p = S.protocols.find((x) => x.name === $('#protocol-select').value);
  $('#protocol-desc').textContent = p ? p.description : '';
}

function onAgeGroup() {
  const form = $('#setup-form');
  const minor = form.elements.age_group.value !== 'adult';
  $('#minor-consent').classList.toggle('hidden', !minor);
  $('#share-public-row').classList.toggle('hidden', minor);
  if (minor && form.elements.share.value === 'public') form.elements.share.value = 'private_kaggle';
  const child = S.protocols.find((p) => p.profile === 'child');
  const current = S.protocols.find((p) => p.name === $('#protocol-select').value);
  if (child && ['child', 'young_child'].includes(form.elements.age_group.value) && current?.profile !== 'child') {
    $('#protocol-select').value = child.name;
    describeProtocol();
  }
}

async function loadRecent() {
  try {
    const rows = await api('/api/sessions?limit=8');
    $('#recent').replaceChildren(...(rows.length ? rows.map((r) => el('li', {},
      el('span', {}, el('strong', { text: r.participant }), el('span', { class: 'muted', text: ` ${r.protocol}` })),
      el('span', { class: `badge ${r.valid === true ? 'ok' : r.valid === false ? 'bad' : ''}`,
        text: r.valid === true ? 'Passed' : r.valid === false ? 'Problems' : r.status === 'recording' ? 'Recording' : 'Not checked' }),
    )) : [el('li', { class: 'muted', text: 'None yet.' })]));
  } catch {
    /* non-essential */
  }
}

function readForm() {
  const f = new FormData($('#setup-form'));
  const s = (k) => (f.get(k) || '').toString().trim();
  return {
    participant: {
      participant_id: s('participant_id'),
      age_group: s('age_group'),
      age_years: s('age_years') ? Number(s('age_years')) : null,
      vision_correction: s('vision_correction') || 'unknown',
      eye_color: s('eye_color') || null,
      skin_tone_mst: s('mst') ? Number(s('mst')) : null,
      gender: s('gender') || null,
    },
    consent: {
      recording: f.get('consent_recording') === 'on',
      share: s('share') || 'team_only',
      guardian_consent: f.get('guardian_consent') === 'on',
      child_assent: f.get('child_assent') === 'on',
      form_version: s('form_version') || 'v1',
      obtained_by: s('obtained_by'),
    },
    environment: { lighting: s('lighting') || 'unknown', location: s('location') || 'unknown', notes: s('notes') || null },
    protocol: s('protocol'),
    device_id: s('device_id'),
  };
}

function checkForm(v) {
  const id = /^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$/;
  if (!id.test(v.participant.participant_id)) return 'Participant code: letters, digits, _ or - (no spaces, no real names).';
  if (!id.test(v.consent.obtained_by)) return 'Operator code: letters, digits, _ or -.';
  if (!id.test(v.device_id)) return 'Laptop code: letters, digits, _ or - (e.g. shubham-mbp-m5).';
  if (!v.consent.recording) return 'Recording consent is required.';
  if (v.participant.age_group !== 'adult') {
    if (!v.consent.guardian_consent || !v.consent.child_assent) return 'Minors need guardian consent and their own assent.';
    if (v.consent.share === 'public') return 'Recordings of minors can never be public.';
  }
  return null;
}

async function onSetup(e) {
  e.preventDefault();
  const v = readForm();
  const problem = checkForm(v);
  $('#setup-error').textContent = problem || '';
  if (problem) return;
  S.form = v;
  S.protocol = S.protocols.find((p) => p.name === v.protocol);
  store.set('operator', v.consent.obtained_by);
  store.set('device', v.device_id);
  store.set('protocol', v.protocol);
  try {
    S.device = await api(`/api/devices/${encodeURIComponent(v.device_id)}`);
  } catch (err) {
    $('#setup-error').textContent = err.message;
    return;
  }
  openDisplay();
}

// ---------------------------------------------------------------------------------------
// 2. Screen size (credit card) and camera position

function wireDisplay() {
  const slider = $('#card-slider');
  slider.addEventListener('input', renderCard);
  window.addEventListener('keydown', (e) => {
    if (S.view !== 'display' || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    slider.value = Number(slider.value) + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 5 : 0.5);
    renderCard();
  });
  $('#display-back').addEventListener('click', () => show('setup'));
  $('#display-skip').addEventListener('click', async () => {
    await saveDevice({ camera_above_mm: Number($('#cam-above').value), camera_dx_mm: Number($('#cam-dx').value) });
    pre.openCamera();
  });
  $('#display-save').addEventListener('click', async () => {
    await saveDevice({
      px_per_mm: Number(slider.value) / CARD_W_MM,
      px_per_mm_source: 'credit_card',
      dpr_at_calibration: window.devicePixelRatio,
      camera_above_mm: Number($('#cam-above').value),
      camera_dx_mm: Number($('#cam-dx').value),
    });
    pre.openCamera();
  });
}

function openDisplay() {
  const d = S.device;
  $('#card-slider').value = (d.px_per_mm || DEFAULT_PX_PER_MM) * CARD_W_MM;
  $('#cam-above').value = d.camera_above_mm ?? 6;
  $('#cam-dx').value = d.camera_dx_mm ?? 0;
  renderCard();
  show('display');
}

function renderCard() {
  const w = Number($('#card-slider').value);
  const card = $('#card-outline');
  card.style.width = `${w}px`;
  card.style.height = `${(w * CARD_H_MM) / CARD_W_MM}px`;
  const ppm = w / CARD_W_MM;
  const sw = screen.width / ppm;
  const sh = screen.height / ppm;
  const diag = Math.hypot(sw, sh) / 25.4;
  let text = `Screen about ${sw.toFixed(0)} × ${sh.toFixed(0)} mm (${diag.toFixed(1)}″)`;
  const d = S.device;
  if (d?.dpr_at_calibration && Math.abs(d.dpr_at_calibration - window.devicePixelRatio) > 0.01) {
    text += '. Browser zoom or display scaling changed since last time: please measure again.';
  }
  $('#card-readout').textContent = text;
}

async function saveDevice(update) {
  S.device = await api(`/api/devices/${encodeURIComponent(S.form.device_id)}`, {
    method: 'PUT', body: { ...S.device, ...update, device_id: S.form.device_id },
  });
}

// ---------------------------------------------------------------------------------------
// 3–4. Camera and face check: precheck.js (shared with the Real-Time Estimator)

let pre = null;

function wirePrecheck() {
  pre = precheckSteps({
    S, video, camera, sound, show, placeVideo, saveDevice,
    deviceId: () => S.form.device_id,
    onCameraBack: () => openDisplay(),
    onStart: (skipped) => beginRecording(skipped),
    alignLead: 'The participant sits as they will during the recording. Recording can start when every line is ticked.',
    startLabel: 'Start recording',
    skipLabel: 'Record without face check',
    readyHint: 'Ready! Press Start recording (or Space).',
    keysHtml: 'Recording opens full screen. Your keys: <kbd>Space</kbd> continue, <kbd>Esc</kbd> pause, '
      + '<kbd>N</kbd> mark "not looking" (children).',
  });
}

// ---------------------------------------------------------------------------------------
// 5. Recording

class LiveQC {
  constructor() {
    this.samples = [];
    this.lastFaceT = performance.now();
  }
  add(t, faceOk, eyesOk, pose = null) {
    this.samples.push({ t, faceOk, ok: faceOk && eyesOk, pose });
    if (faceOk) this.lastFaceT = t;
    if (this.samples.length > 3000) this.samples.splice(0, 1000);
  }
  quality(t0, t1) {
    const s = this.samples.filter((x) => x.t >= t0 && x.t <= t1);
    const frac = (f) => (s.length ? s.filter(f).length / s.length : 1);
    return { n: s.length, faceFrac: frac((x) => x.faceOk), okFrac: frac((x) => x.ok) };
  }
  /** Median head pose of the samples in [t0, t1] (null if fewer than `min` faces). */
  poseBetween(t0, t1, min = 2) {
    return medianPose(this.samples.filter((x) => x.pose && x.t >= t0 && x.t <= t1).map((x) => x.pose), min);
  }
  faceOkFor(ms) {
    const t = performance.now();
    const recent = this.samples.filter((x) => x.t >= t - ms);
    return recent.length >= 3 && recent.every((x) => x.faceOk);
  }
}

function intrinsicsFor(device, W, H) {
  const key = `${W}x${H}`;
  if (device.intrinsics?.[key]) return device.intrinsics[key];
  const { f, source } = focalFor(device, W, H);
  return { width: W, height: H, fx: f, fy: f, cx: W / 2, cy: H / 2, dist: [], source, rms_px: null };
}

async function beginRecording(skipped) {
  if (S.recording) return;
  const { gate } = pre;
  gate.running = false;
  const advisory = gate.last ? evaluate(gate.last, gate.lastLight, S.protocol.precheck, S.protocol.profile).filter((c) => !c.required && !c.ok) : [];
  S.precheck = skipped
    ? { passed: false, skipped: true, warnings: ['face check skipped'] }
    : { passed: true, skipped: false, ...summarize(gate.samples, gate.lights), warnings: advisory.map((c) => c.hint) };
  await startRecording();
}

function onVisibility() {
  S.log?.event('visibility_change', { data: { hidden: document.hidden } });
  if (document.hidden) S.player?.requestPause('tab_hidden');
}

function onFullscreen() {
  if (!S.recording) return;
  S.log?.event('fullscreen_change', { data: { fullscreen: !!document.fullscreenElement } });
  if (!document.fullscreenElement && !AUTO) S.player?.requestPause('fullscreen_exit');
}

async function enterFullscreen() {
  if (AUTO || document.fullscreenElement) return;
  try {
    await document.documentElement.requestFullscreen({ navigationUI: 'hide' });
  } catch (err) {
    console.warn('full screen refused', err);
  }
  await waitFor(() => !!document.fullscreenElement, 2000);
  await sleep(400); // let the viewport settle
}

/**
 * Live QC during recording runs on a CPU (WASM) tracker. The GPU tracker reads results back
 * synchronously; if the GPU process resets mid-session that would freeze the page, so it is
 * only used on the face-check screen and released here.
 */
async function prepareQcTracker() {
  let qcTracker = null;
  if (!params.has('notracker')) {
    try {
      qcTracker = await FaceTracker.create({ numFaces: 2, delegate: 'CPU' });
      if (video.videoWidth) qcTracker.detect(video); // warm-up
    } catch (err) {
      console.warn('live QC unavailable', err);
    }
  }
  S.tracker?.close();
  S.tracker = null;
  S.trackerError = null;
  return qcTracker;
}

async function startRecording() {
  S.recording = true;
  sound.unlock();
  const proto = S.protocol;
  document.body.classList.toggle('child', proto.profile === 'child');
  show('record');
  placeVideo('#record-slot');
  await enterFullscreen();
  overlay.show({ title: 'Getting ready…', text: '', keyHtml: '' });
  S.qcTracker = await prepareQcTracker();
  overlay.hide();
  const W = window.innerWidth;
  const H = window.innerHeight;
  const refresh = await measureRefreshHz(30);
  const d = S.device;
  const pxPerMm = d.px_per_mm || DEFAULT_PX_PER_MM;
  const cam = camera.info();
  const body = {
    participant: S.form.participant,
    consent: S.form.consent,
    device_id: S.form.device_id,
    screen: {
      width_css: W, height_css: H, screen_width_css: screen.width, screen_height_css: screen.height,
      device_pixel_ratio: window.devicePixelRatio, px_per_mm: pxPerMm,
      px_per_mm_source: d.px_per_mm ? d.px_per_mm_source || 'credit_card' : 'default',
      refresh_hz: refresh, color_depth: screen.colorDepth, fullscreen: !!document.fullscreenElement,
    },
    camera: {
      label: cam.label.slice(0, 200), width: cam.width, height: cam.height, frame_rate: cam.frame_rate,
      offset_mm: [W / pxPerMm / 2 + (d.camera_dx_mm || 0), -(d.camera_above_mm ?? 6)],
      intrinsics: intrinsicsFor(d, cam.width, cam.height),
      effects_checklist_confirmed: S.effectsOk, effects_reported: cam.effects,
    },
    capture: {
      jpeg_quality: JPEG_QUALITY, timestamp_source: 'pending', time_origin_epoch_ms: performance.timeOrigin,
      user_agent: navigator.userAgent.slice(0, 400), live_qc: !!S.qcTracker,
    },
    protocol_name: proto.name,
    seed: params.get('seed') ? Number(params.get('seed')) : null,
    environment: S.form.environment,
    precheck: S.precheck,
  };

  let created;
  try {
    created = await api('/api/sessions', { method: 'POST', body });
  } catch (err) {
    S.recording = false;
    S.qcTracker?.close();
    S.qcTracker = null;
    if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
    await pre.openAlign(); // restarts the face check (its tracker was released above)
    $('#align-error').textContent = `Could not start the session:\n${err.message}`;
    return;
  }
  S.sessionId = created.session_id;
  const stream = new Stream(created.session_id);
  await stream.ready;
  const log = new Logger(stream);
  S.log = log;
  const qc = new LiveQC();
  const th = created.schedule.precheck;
  const qcEvery = 3;
  let player = null;
  const capture = new FrameCapture(video, {
    quality: JPEG_QUALITY,
    workers: 2,
    onFrame: (header, buf) => stream.sendFrame(header, buf),
    onFallback: (reason) => log.event('capture_fallback', { data: { reason } }),
    onTick: (h) => {
      if (!S.qcTracker || h.i % qcEvery) return;
      const { f } = focalFor(d, video.videoWidth, video.videoHeight);
      const t0 = performance.now();
      const res = S.qcTracker.detect(video, h.cb);
      if (performance.now() - t0 > 150 && ++S.qcSlow >= 3) {
        // Too slow for this laptop: stop live QC rather than disturb the stimulus timing.
        S.qcTracker = null;
        log.event('qc_warning', { data: { message: 'live face QC disabled: inference slower than 150 ms' } });
        return;
      }
      const m = analyze(res, video.videoWidth, video.videoHeight, f);
      const faceOk = m.nFaces > 0;
      const blink = faceOk ? Math.max(m.blinkL ?? 0, m.blinkR ?? 0) : null;
      qc.add(h.cb, faceOk, faceOk && blink <= th.max_blink,
        faceOk ? poseFrom(m, video.videoWidth, video.videoHeight) : null);
      log.qc({
        t_ms: h.t, frame_idx: h.i, n_faces: m.nFaces, face_ok: faceOk ? 1 : 0,
        yaw_deg: round(m.yaw, 2), pitch_deg: round(m.pitch, 2), roll_deg: round(m.roll, 2),
        distance_mm: round(m.distanceMm, 1), iris_px: round(m.irisPx, 2),
        blink_left: round(m.blinkL, 3), blink_right: round(m.blinkR, 3),
      });
      if (!AUTO && !S.faceLostPauseOff && player?.inTrial && h.cb - qc.lastFaceT > 2000) player.requestPause('face_lost');
    },
  });
  capture.start();
  if (!(await waitFor(() => stream.sentFrames >= 3, 6000))) {
    log.event('qc_warning', { data: { message: 'no camera frames after 6 s' } });
  }

  const guard = new HeadGuard({
    poseBetween: (t0, t1, min) => qc.poseBetween(t0, t1, min),
    enabled: () => !AUTO && !!S.qcTracker,
    frameSize: () => [video.videoWidth, video.videoHeight],
    log, overlay, makePreview, profile: proto.profile,
  });
  player = new Player({
    canvas: $('#stim'), schedule: created.schedule, log, sound, overlay, pxPerMm, qc,
    hooks: {
      onBreak: (text) => breakCard(text, qc),
      onPause: (reason) => pauseCard(reason, qc),
      afterCard: (kind) => guard.afterCard(kind, player),
    },
  });
  S.player = player;
  await player.run();
  await sleep(300); // a few frames after session_end, so every event lies inside the video
  await capture.stop();
  S.qcTracker?.close();
  S.qcTracker = null;
  log.stop();
  overlay.show({ title: 'Saving…', text: 'Finishing the upload and checking the recording.', keyHtml: '' });
  let result;
  try {
    result = await stream.finish(player.stopRequested ? 'aborted' : 'complete');
  } catch (err) {
    result = await api(`/api/sessions/${S.sessionId}/finish`, { method: 'POST', body: { status: 'aborted' } }).catch(() => null);
    if (!result) result = { error: err.message };
  }
  overlay.hide();
  if (document.fullscreenElement) await document.exitFullscreen().catch(() => {});
  S.recording = false;
  S.result = { ...result, capture: { frames: capture.framesCaptured, skipped: capture.skipped, encodeErrors: capture.encodeErrors, timestampSource: capture.timestampSource } };
  document.body.classList.remove('child');
  showDone(S.result);
}

async function breakCard(text, qc) {
  const preview = makePreview();
  const status = el('p', { class: 'small' });
  const box = el('div', {}, preview, status);
  overlay.show({ title: 'Break', text: text || 'Take a short break.', extra: box });
  const timer = setInterval(() => {
    status.textContent = qc.faceOkFor(800) ? 'Face found. Ready when you are.' : 'Sit back in front of the camera.';
  }, 200);
  if (AUTO) await sleep(150);
  else await new Promise((res) => {
    const onKey = (e) => {
      if (e.code !== 'Space') return;
      e.preventDefault();
      e.stopImmediatePropagation();
      window.removeEventListener('keydown', onKey, true);
      res();
    };
    window.addEventListener('keydown', onKey, true);
  });
  clearInterval(timer);
  overlay.hide();
}

const PAUSE_TEXT = {
  face_lost: "We can't see your face. Sit back in front of the camera and we'll continue automatically.",
  operator: 'Paused by the operator.',
  tab_hidden: 'The recorder was hidden (another window or tab).',
  fullscreen_exit: 'Full screen was closed.',
};

function pauseCard(reason, qc) {
  const preview = makePreview();
  overlay.show({
    title: 'Paused', text: PAUSE_TEXT[reason] || 'Paused.', extra: preview,
    keyHtml: '<kbd>Space</kbd> resume · <kbd>E</kbd> end and save',
  });
  return new Promise((resolve) => {
    let finished = false;
    const done = async (action) => {
      if (finished) return;
      finished = true;
      clearInterval(timer);
      window.removeEventListener('keydown', onKey, true);
      if (action === 'resume') await enterFullscreen();
      qc.lastFaceT = performance.now(); // fresh 2 s grace after every resume
      overlay.hide();
      resolve(action);
    };
    const onKey = (e) => {
      if (e.code === 'Space') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (reason === 'face_lost' && ++S.faceLostOverrides >= 2 && !S.faceLostPauseOff) {
          // The operator keeps overriding: the tracker struggles with this person. Stop auto-pausing.
          S.faceLostPauseOff = true;
          S.log?.event('qc_warning', { data: { message: 'face-lost auto-pause disabled after repeated operator overrides' } });
        }
        done('resume');
      } else if (e.code === 'KeyE') {
        e.stopImmediatePropagation();
        done('end');
      }
    };
    const timer = setInterval(() => {
      if (reason === 'face_lost' && qc.faceOkFor(1000) && document.fullscreenElement) done('resume');
    }, 100);
    window.addEventListener('keydown', onKey, true);
  });
}

// ---------------------------------------------------------------------------------------
// 6. Summary

function showDone(result) {
  camera.stop(); // nothing uses it after the recording: light off
  show('done');
  const box = $('#done-summary');
  if (result.error) {
    $('#done-title').textContent = 'The recording could not be saved';
    box.replaceChildren(el('p', { class: 'error', text: result.error }));
    $('#done-view').classList.add('hidden');
    return;
  }
  const v = result.validation;
  $('#done-title').textContent = !v.ok ? 'Recording saved, but it has problems'
    : v.warnings.length ? 'Recording saved, with warnings' : 'Recording saved';
  const st = v.stats;
  const facts = [
    ['Length', st.duration_s != null ? `${st.duration_s} s` : null],
    ['Frames', st.frames],
    ['Frame rate', st.effective_fps != null ? `${st.effective_fps} fps` : null],
    ['Dropped frames', st.dropped_frames_est],
    ['Camera', st.resolution ? String(st.resolution).replace('x', ' × ') : null],
    ['Face visible', st.live_face_ok != null ? `${Math.round(100 * st.live_face_ok)} %` : null],
    ['Size', st.size_mb != null ? `${st.size_mb} MB` : null],
  ].filter(([, value]) => value != null);
  const issues = [
    ...v.errors.map((e) => el('li', { class: 'error', text: e })),
    ...v.warnings.map((w) => el('li', { class: 'warn', text: w })),
  ];
  box.replaceChildren(
    el('p', { class: 'muted', text: 'Next, annotate it: this finds the face and eyes in every frame and estimates where the person looked. It takes under a minute.' }),
    el('dl', { class: 'done-facts' }, ...facts.map(([k, value]) => el('div', {}, el('dt', { text: k }), el('dd', { text: String(value) })))),
    ...(issues.length ? [el('h2', { text: v.errors.length ? 'Problems' : 'Warnings' }), el('ul', { class: 'issues' }, ...issues)] : []),
  );
  $('#done-view').href = `/viewer/?session=${encodeURIComponent(result.session_id)}&annotate=1`;
}

// ---------------------------------------------------------------------------------------
// Automated run (?auto=1) for the browser end-to-end test: no person, fake camera.

async function autoRun() {
  const form = $('#setup-form');
  form.elements.participant_id.value = 'AUTOTEST';
  form.elements.obtained_by.value = 'auto';
  form.elements.device_id.value = 'auto-device';
  form.elements.consent_recording.checked = true;
  $('#protocol-select').value = params.get('protocol') || 'quick_check';
  S.form = readForm();
  S.protocol = S.protocols.find((p) => p.name === S.form.protocol);
  S.device = await api('/api/devices/auto-device');
  S.effectsOk = true;
  placeVideo('#camera-slot');
  show('camera');
  await camera.start({ width: 640, height: 480, fps: 30 });
  if (!params.has('notracker')) await pre.ensureTracker();
  S.trackerLoaded = !!S.tracker;
  S.precheck = { passed: false, skipped: true, warnings: ['automated test run'] };
  await startRecording();
}

init();
