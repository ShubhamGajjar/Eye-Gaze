// The Camera and Face check steps, shared by the recorder (main.js) and the Real-Time Estimator
// (estimator.js). record.html and estimator.html carry the same markup for both steps
// (tests/test_estimator.py checks they stay identical); the wording that differs is passed in.

import { api } from './api.js';
import { listCameras } from './camera.js';
import { analyze, drawOverlay, evaluate, FaceTracker, focalFor, gateStep, IRIS_MM, measureLighting } from './face.js';
import { $, DEV, detectOS, el, median, round, sleep, store } from './util.js';

const EFFECTS_BY_OS = {
  mac: [
    'Control Centre → Video Effects (while the camera is on): turn off Center Stage, Portrait, Studio Light and Reactions.',
    "Record on the laptop's own screen and camera.",
    'Plug in the charger. Low Power Mode lowers the frame rate.',
  ],
  windows: [
    'Settings → Bluetooth & devices → Cameras → your camera: turn off Eye contact, Automatic framing and Background effects.',
    'Quit NVIDIA Broadcast, Teams or Zoom background effects, and any virtual camera.',
    'Plug in the charger and pick the Best performance power mode.',
  ],
  linux: [
    'No virtual-camera filter (OBS, v4l2loopback) in front of the real camera.',
    'Plug in the charger.',
  ],
  other: ['Turn off every camera effect: auto-framing, background blur, eye-contact correction, lighting correction.'],
};

/**
 * Wires both steps and returns { openCamera, startCamera, openAlign, ensureTracker, gate }.
 *
 * ctx: S (page state: effectsOk, device, protocol with precheck thresholds and profile, tracker,
 * trackerError, view), video (the capture element), camera, sound, show(view), placeVideo(slot),
 * deviceId(), saveDevice(update), onCameraBack(), onStart(skipped), and the words that differ:
 * alignLead, startLabel, skipLabel, readyHint, keysHtml.
 */
export function precheckSteps(ctx) {
  const { S, video, camera, sound } = ctx;
  const gate = { running: false, samples: [], lights: [], stableMs: 0, lastT: 0, frame: 0, last: null };

  // -- Camera -----------------------------------------------------------------------------

  async function openCamera() {
    $('#effects-list').replaceChildren(...EFFECTS_BY_OS[detectOS()].map((t) => el('li', { text: t })));
    $('#effects-ok').checked = S.effectsOk;
    ctx.placeVideo('#camera-slot');
    ctx.show('camera');
    const saved = store.get('camera', {});
    if (saved.res) $('#res-select').value = saved.res;
    if (saved.fps) $('#fps-select').value = saved.fps;
    await startCamera();
  }

  async function startCamera() {
    const [width, height] = $('#res-select').value.split('x').map(Number);
    const fps = Number($('#fps-select').value);
    const deviceId = $('#camera-select').value || store.get('camera', {}).deviceId || undefined;
    $('#camera-error').textContent = '';
    try {
      let info;
      try {
        info = await camera.start({ deviceId, width, height, fps });
      } catch (err) {
        if (!deviceId || !['OverconstrainedError', 'NotFoundError'].includes(err.name)) throw err;
        info = await camera.start({ width, height, fps }); // remembered camera is gone: use the default
      }
      store.set('camera', { deviceId: info.deviceId, res: $('#res-select').value, fps: String(fps) });
      const cams = await listCameras();
      const sel = $('#camera-select');
      sel.replaceChildren(...cams.map((c, i) => el('option', { value: c.deviceId, text: c.label || `Camera ${i + 1}` })));
      if (info.deviceId) sel.value = info.deviceId;
      const effects = Object.entries(info.effects).map(([k, v]) => `${k}: ${v}`).join(', ');
      let text = `${info.label}: ${info.width} × ${info.height} at ${info.frame_rate ? round(info.frame_rate, 1) : '?'} fps`;
      if (info.width !== width || info.height !== height) text += ` (this camera can't do ${width} × ${height})`;
      if (effects) text += `. Effects the browser reports: ${effects}`;
      $('#camera-readout').textContent = text;
    } catch (err) {
      const os = detectOS();
      const hint = err.name === 'NotAllowedError'
        ? os === 'mac'
          ? 'Camera access was blocked. System Settings → Privacy & Security → Camera → allow your browser, then reload.'
          : 'Camera access was blocked. Allow the camera for this page (address-bar icon) and reload.'
        : err.name === 'NotReadableError' ? 'The camera is busy. Close other apps that use it (Zoom, Teams, FaceTime, Photo Booth).' : '';
      $('#camera-error').textContent = `${err.name || 'Error'}: ${err.message}${hint ? `\n${hint}` : ''}`;
    }
    $('#camera-next').disabled = !(S.effectsOk && camera.stream);
  }

  // -- Face check -------------------------------------------------------------------------

  async function ensureTracker() {
    if (S.tracker || S.trackerError) return S.tracker;
    try {
      S.tracker = await FaceTracker.create({ numFaces: 2 });
      // The first inference compiles GPU shaders (seconds); do it now, never mid-recording.
      if (video.videoWidth) S.tracker.detect(video);
    } catch (err) {
      S.trackerError = err;
      console.error(err);
    }
    return S.tracker;
  }

  async function openAlign() {
    ctx.placeVideo('#align-slot');
    ctx.show('align');
    $('#align-error').textContent = '';
    $('#align-hint').textContent = 'Loading face tracker…';
    $('#align-skip').classList.toggle('hidden', !DEV);
    const tracker = await ensureTracker();
    if (!tracker) {
      $('#align-hint').textContent = 'Face tracker unavailable';
      $('#align-error').textContent = `Could not load MediaPipe (${S.trackerError?.message || 'unknown error'}). `
        + 'Check the internet connection once, or run `eyegaze fetch-assets`. You can still go on without the face check.';
      $('#align-skip').classList.remove('hidden');
      return;
    }
    Object.assign(gate, {
      running: true, samples: [], lights: [], stableMs: 0, lastT: performance.now(), frame: 0,
      blinkMs: 0, badMs: 0, ready: false,
    });
    const canvas = $('#align-overlay');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const c2d = canvas.getContext('2d');
    const th = S.protocol.precheck;
    const loop = () => {
      if (!gate.running || S.view !== 'align') return;
      const W = video.videoWidth;
      const H = video.videoHeight;
      const now = performance.now();
      const { f } = focalFor(S.device, W, H);
      const m = analyze(tracker.detect(video, now), W, H, f);
      const light = m.nFaces && gate.frame++ % 6 === 0 ? measureLighting(video, m.bbox) : gate.lastLight;
      gate.lastLight = light;
      gate.last = m;
      const checks = evaluate(m, light, th, S.protocol.profile);
      const { ok, brief, failing } = gateStep(gate, checks, now - gate.lastT, th.stable_ms);
      gate.lastT = now;
      if (ok) {
        gate.samples.push(m);
        gate.lights.push(light);
        if (gate.samples.length > 45) gate.samples.shift();
        if (gate.lights.length > 45) gate.lights.shift();
      }
      const ready = gate.ready;
      if (ready && $('#align-start').disabled) sound.unlock();
      $('#align-start').disabled = !ready;
      $('#align-bar').style.width = `${ready ? 100 : Math.min(100, (100 * gate.stableMs) / th.stable_ms)}%`;
      // a passing blink is not worth a hint; anything else gets one once it lasts a moment
      const firstBad = brief ? null : failing[0] || checks.find((c) => !c.ok);
      $('#align-hint').textContent = ready ? ctx.readyHint : firstBad?.hint || 'Good. Hold still…';
      $('#align-checks').replaceChildren(...checks.map((c) => el('li', { class: `${c.ok ? 'ok' : 'bad'} ${c.required ? '' : 'adv'}` },
        el('span', { text: c.label }), el('span', { class: 'v', text: c.value || '' }))));
      canvas.width = W;
      canvas.height = H;
      drawOverlay(c2d, m, W, H, ok || brief);
      if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(loop);
      else requestAnimationFrame(loop);
    };
    if ('requestVideoFrameCallback' in video) video.requestVideoFrameCallback(loop);
    else requestAnimationFrame(loop);
  }

  async function calibrateDistance() {
    const W = video.videoWidth;
    const H = video.videoHeight;
    const vals = [];
    $('#dist-result').textContent = 'Hold still…';
    const t0 = performance.now();
    while (performance.now() - t0 < 1500) {
      if (gate.last?.nFaces) vals.push(gate.last.irisPx);
      await sleep(50);
    }
    const iris = median(vals);
    if (!iris) {
      $('#dist-result').textContent = 'No face found. Try again.';
      return;
    }
    const f = (iris * 500) / IRIS_MM;
    await ctx.saveDevice({ focal_px: { ...(S.device.focal_px || {}), [`${W}x${H}`]: f } });
    $('#dist-result').textContent = `Saved: focal length ≈ ${f.toFixed(0)} px at ${W}×${H}.`;
  }

  // -- Wiring -----------------------------------------------------------------------------

  $('#view-align .step-lead').textContent = ctx.alignLead;
  $('#align-start').textContent = ctx.startLabel;
  $('#align-skip').textContent = ctx.skipLabel;
  $('#view-align .keys-line').innerHTML = ctx.keysHtml;

  $('#effects-ok').addEventListener('change', (e) => {
    S.effectsOk = e.target.checked;
    $('#camera-next').disabled = !(S.effectsOk && camera.stream);
  });
  for (const id of ['#camera-select', '#res-select', '#fps-select']) $(id).addEventListener('change', startCamera);
  $('#camera-back').addEventListener('click', () => ctx.onCameraBack());
  $('#camera-next').addEventListener('click', () => openAlign());
  $('#cb-capture').addEventListener('click', async () => {
    const blob = await camera.snapshot();
    const r = await api(`/api/devices/${encodeURIComponent(ctx.deviceId())}/calibration-images`, { method: 'POST', body: blob });
    $('#cb-count').textContent = r.count;
  });
  $('#cb-run').addEventListener('click', async () => {
    const [c, rws] = $('#cb-pattern').value.toLowerCase().split('x').map(Number);
    try {
      const r = await api(`/api/devices/${encodeURIComponent(ctx.deviceId())}/calibrate`, {
        method: 'POST', body: { pattern: [c, rws], square_mm: Number($('#cb-square').value) },
      });
      S.device = await api(`/api/devices/${encodeURIComponent(ctx.deviceId())}`);
      $('#cb-result').textContent = `fx = ${r.intrinsics.fx.toFixed(1)} px, reprojection error ${r.intrinsics.rms_px.toFixed(2)} px (${r.images_used}/${r.images} photos used).`;
    } catch (err) {
      $('#cb-result').textContent = err.message;
    }
  });

  $('#align-back').addEventListener('click', () => {
    gate.running = false;
    openCamera();
  });
  $('#align-start').addEventListener('click', () => ctx.onStart(false));
  $('#align-skip').addEventListener('click', () => ctx.onStart(true));
  $('#dist-calibrate').addEventListener('click', calibrateDistance);
  window.addEventListener('keydown', (e) => {
    if (S.view === 'align' && e.code === 'Space' && !$('#align-start').disabled) {
      e.preventDefault();
      ctx.onStart(false);
    }
  });

  return { openCamera, startCamera, openAlign, ensureTracker, gate };
}
