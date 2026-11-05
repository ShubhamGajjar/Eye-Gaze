// Session viewer: play a recording frame by frame at its real timestamps, with the target
// and an estimated gaze on a screen map, eye landmarks on the camera image, a seekable
// timeline, plots, all per-frame metrics and the event log.

import { drawPlot, legendHtml, SeekBar, upperIndex } from './plots.js';

const $ = (s) => document.querySelector(s);
const API = '/api/view';
const LM_CHUNK = 120;
// Indices into the 18 eye points returned by /landmarks (see viewer/api.py EYE_POINTS).
const EYE = {
  r: { outer: 0, inner: 1, top: 2, bottom: 3, iris: 4, ring: [5, 6, 7, 8] },
  l: { outer: 9, inner: 10, top: 11, bottom: 12, iris: 13, ring: [14, 15, 16, 17] },
};
const COLOURED = new Set(['label_valid', 'label_valid_face', 'face_found', 'target_visible', 'on_screen', 'qc_face_ok']);
const GROUPS = [
  ['Frame', /^(frame_idx|t_ms|file|has_crops)$/],
  ['Target & label', /^(phase|block|trial|segment|target_|t_since|label_|attention|trial_aborted|paused|operator|on_screen|offscreen|aoi_)/],
  ['Estimated gaze (viewer check)', /^(est_|iris_u|iris_v)/],
  ['Face & head', /^(face_found|n_faces|head_|distance|iris_|ear_|blink)/],
  ['Gaze label (geometry)', /^gaze_/],
  ['Image quality', /^(face_lum|face_clip|face_crush|side_light|eye_sharp|frame_lum)/],
  ['Live QC (during recording)', /^qc_/],
  ['Other', /.*/],
];

const S = {
  sid: null, info: null, T: null, events: [], i: 0,
  playing: false, speed: 1, wall0: 0, tPlay0: 0,
  imgs: new Map(), lastImg: null, lm: new Map(), lmPending: new Set(),
  mirror: true, eyes: true, gaze: true, trail: true, winS: 5, lastSlow: 0, urlTimer: null,
  metricCells: new Map(), eventEls: [],
};

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const col = (name) => S.T?.cols[name];
const val = (name, i = S.i) => S.T?.cols[name]?.[i] ?? null;
const fmtS = (ms) => `${(ms / 1000).toFixed(3)} s`;

// ---------------------------------------------------------------------------------------
// Loading

async function init() {
  // Inside `pogbench collect` there is a home page; the standalone `pogbench view` has none.
  fetch('/api/info').then((r) => { if (r.ok) $('#home-link').classList.remove('hidden'); }).catch(() => {});
  wireControls();
  $('#seek-legend').innerHTML = legendHtml();
  const sessions = await getJSON(`${API}/sessions`);
  const sel = $('#session-select');
  if (!sessions.length) {
    showBanner('No sessions found. Record one with <code>uv run pogbench collect</code>, or pass a folder: <code>uv run pogbench view examples</code>.');
    return;
  }
  sel.replaceChildren(...sessions.map((s) => {
    const o = document.createElement('option');
    o.value = s.session_id;
    const flag = s.valid === true ? '✓' : s.valid === false ? '✗' : '·';
    o.textContent = `${flag} ${s.participant} · ${s.protocol} · ${s.created_at.slice(0, 16).replace('T', ' ')} · ${s.frames} frames${s.annotated ? ' · annotated' : ''}`;
    return o;
  }));
  const params = new URLSearchParams(location.search);
  const want = params.get('session');
  sel.value = sessions.some((s) => s.session_id === want) ? want : sessions[0].session_id;
  sel.addEventListener('change', () => loadSession(sel.value));
  await loadSession(sel.value, Number(params.get('frame')));
  if (params.get('autoplay') === '1') play();
}

async function loadSession(sid, frame = NaN) {
  pause();
  S.sid = sid;
  S.imgs.clear();
  S.lm.clear();
  S.lmPending.clear();
  S.lastImg = null;
  showBanner('Loading…');
  const [info, T, events] = await Promise.all([
    getJSON(`${API}/sessions/${sid}`),
    getJSON(`${API}/sessions/${sid}/timeline`),
    getJSON(`${API}/sessions/${sid}/events`),
  ]);
  S.info = info;
  S.T = { n: T.n, cols: T.data, columns: T.columns, quick: T.quick_gaze, annotated: T.annotated };
  S.events = events;
  hideBanner();
  if (!T.annotated) {
    showBanner(`Not annotated yet — only stimulus labels and live QC are shown. For eye landmarks, head pose, blinks
      and the estimated gaze run <code>uv run pogbench annotate "${esc(info.folder)}"</code> and reload.`);
  } else if (!T.quick_gaze) {
    showBanner('Estimated gaze unavailable: too few frames with a detected face during fixations.');
  }
  renderChips();
  renderFitInfo();
  buildMetrics();
  buildEvents();
  buildBlockJump();
  $('#crops').classList.toggle('hidden', !info.has_crops);
  const blockNames = Object.fromEntries(info.blocks.map((b) => [b.index, b.name]));
  S.seek.setData(S.T, events, blockNames);
  let row = 0;
  if (Number.isFinite(frame)) row = rowForFrame(frame);
  setRow(row, { force: true });
}

function rowForFrame(frame) {
  const f = col('frame_idx');
  let best = 0;
  for (let i = 0; i < f.length; i++) if (f[i] <= frame) best = i;
  return best;
}

// ---------------------------------------------------------------------------------------
// Rendering

function setRow(j, { fromPlay = false, force = false } = {}) {
  if (!S.T) return;
  S.i = Math.max(0, Math.min(S.T.n - 1, j));
  renderFrame();
  renderScreen();
  renderPlots();
  S.seek.draw(val('t_ms'));
  renderClock();
  const now = performance.now();
  if (force || !fromPlay || now - S.lastSlow > 120) {
    S.lastSlow = now;
    renderMetrics();
    renderEventsCursor(!fromPlay);
    renderCrops();
    clearTimeout(S.urlTimer);
    S.urlTimer = setTimeout(() => history.replaceState(null, '', `?session=${encodeURIComponent(S.sid)}&frame=${val('frame_idx')}`), 300);
  }
  prefetch();
}

function frameImage(frameIdx) {
  let img = S.imgs.get(frameIdx);
  if (!img) {
    img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      if (val('frame_idx') === frameIdx) renderFrame();
    };
    img.src = `${API}/sessions/${encodeURIComponent(S.sid)}/frame/${frameIdx}`;
    S.imgs.set(frameIdx, img);
    if (S.imgs.size > 200) S.imgs.delete(S.imgs.keys().next().value);
  }
  return img;
}

function prefetch() {
  const f = col('frame_idx');
  const ahead = S.playing ? Math.ceil(12 * S.speed) : 3;
  for (let k = 1; k <= ahead && S.i + k < f.length; k++) frameImage(f[S.i + k]);
  if (S.T.annotated && S.info.has_landmarks) {
    const chunk = Math.floor(S.i / LM_CHUNK) * LM_CHUNK;
    if (S.i - chunk > LM_CHUNK * 0.6) loadLandmarks(chunk + LM_CHUNK);
  }
}

function landmarks(i) {
  if (!S.info?.has_landmarks) return null;
  const chunk = Math.floor(i / LM_CHUNK) * LM_CHUNK;
  const pts = S.lm.get(chunk);
  if (!pts) {
    loadLandmarks(chunk);
    return undefined; // loading
  }
  return pts[i - chunk];
}

async function loadLandmarks(chunk) {
  if (S.lm.has(chunk) || S.lmPending.has(chunk) || chunk >= S.T.n) return;
  S.lmPending.add(chunk);
  try {
    const r = await getJSON(`${API}/sessions/${encodeURIComponent(S.sid)}/landmarks?start=${chunk}&count=${LM_CHUNK}`);
    S.lm.set(chunk, r.points);
    if (Math.floor(S.i / LM_CHUNK) * LM_CHUNK === chunk) renderFrame();
  } finally {
    S.lmPending.delete(chunk);
  }
}

function renderFrame() {
  const cam = S.info.meta.camera;
  const W = cam.width;
  const H = cam.height;
  const c = $('#cam-canvas');
  if (c.width !== W || c.height !== H) {
    c.width = W;
    c.height = H;
  }
  const ctx = c.getContext('2d');
  const img = frameImage(val('frame_idx'));
  ctx.save();
  if (S.mirror) ctx.setTransform(-1, 0, 0, 1, W, 0);
  if (img.complete && img.naturalWidth) {
    ctx.drawImage(img, 0, 0, W, H);
    S.lastImg = img;
  } else if (S.lastImg) {
    ctx.drawImage(S.lastImg, 0, 0, W, H);
  } else {
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, W, H);
  }
  const pts = landmarks(S.i);
  const lw = Math.max(1, W / 640);
  if (pts && S.eyes) drawEyes(ctx, pts, W, H, lw);
  if (pts && S.gaze) drawGazeArrow(ctx, pts, W, H, lw);
  ctx.restore();
  updateHud(pts);
}

function drawEyes(ctx, pts, W, H, lw) {
  const P = (k) => [pts[k][0] * W, pts[k][1] * H];
  for (const e of Object.values(EYE)) {
    const [o, t, n, b] = [P(e.outer), P(e.top), P(e.inner), P(e.bottom)];
    ctx.strokeStyle = 'rgba(88,166,255,0.9)';
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(...o);
    ctx.quadraticCurveTo(t[0], t[1] - (b[1] - t[1]) * 0.6, ...n);
    ctx.quadraticCurveTo(b[0], b[1] + (b[1] - t[1]) * 0.6, ...o);
    ctx.stroke();
    const ci = P(e.iris);
    const r = e.ring.reduce((s, k) => s + Math.hypot(P(k)[0] - ci[0], P(k)[1] - ci[1]), 0) / e.ring.length;
    ctx.strokeStyle = '#ffd33d';
    ctx.lineWidth = lw * 1.2;
    ctx.beginPath();
    ctx.arc(ci[0], ci[1], r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#ffd33d';
    ctx.beginPath();
    ctx.arc(ci[0], ci[1], Math.max(1.5, lw * 1.5), 0, Math.PI * 2);
    ctx.fill();
  }
}

/** Expected gaze from the label geometry, drawn like MPIIGaze: arrow = (gx, gy) of the 3-D unit vector. */
function drawGazeArrow(ctx, pts, W, H, lw) {
  const gx = val('gaze_x');
  const gy = val('gaze_y');
  if (gx == null || gy == null) return;
  const mid = (e) => [((pts[e.outer][0] + pts[e.inner][0]) / 2) * W, ((pts[e.outer][1] + pts[e.inner][1]) / 2) * H];
  const a = mid(EYE.r);
  const b = mid(EYE.l);
  const start = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const len = Math.hypot(a[0] - b[0], a[1] - b[1]) * 2.2;
  const end = [start[0] + gx * len, start[1] + gy * len];
  ctx.strokeStyle = val('label_valid') ? '#3fb950' : 'rgba(200,200,200,0.6)';
  ctx.fillStyle = ctx.strokeStyle;
  ctx.lineWidth = lw * 2.5;
  ctx.beginPath();
  ctx.moveTo(...start);
  ctx.lineTo(...end);
  ctx.stroke();
  const ang = Math.atan2(end[1] - start[1], end[0] - start[0]);
  const hs = lw * 9;
  ctx.beginPath();
  ctx.moveTo(...end);
  ctx.lineTo(end[0] - hs * Math.cos(ang - 0.45), end[1] - hs * Math.sin(ang - 0.45));
  ctx.lineTo(end[0] - hs * Math.cos(ang + 0.45), end[1] - hs * Math.sin(ang + 0.45));
  ctx.fill();
}

function updateHud(pts) {
  const t = val('t_ms') - col('t_ms')[0];
  const line1 = `frame ${val('frame_idx')}  ·  ${fmtS(t)}  ·  ${val('phase') || ''}${S.mirror ? '  ·  mirrored' : ''}`;
  const line2 = `label ${val('label_valid') ? '✓ valid' : '✗ not valid'}`
    + (S.T.annotated ? `  ·  face ${val('face_found') ? '✓' : '✗'}  ·  blink ${val('blink') ? 'yes' : 'no'}` : '')
    + (pts === undefined ? '  ·  loading landmarks…' : '');
  $('#hud').textContent = `${line1}\n${line2}`;
}

function renderScreen() {
  const meta = S.info.meta;
  const sc = meta.screen;
  const c = $('#screen-canvas');
  const dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(200, c.parentElement.clientWidth);
  const margin = 22;
  const drawW = cssW - 2;
  const drawH = (drawW * sc.height_css) / sc.width_css;
  const cssH = drawH + margin + 22;
  c.style.width = `${cssW}px`;
  c.style.height = `${cssH}px`;
  if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
    c.width = Math.round(cssW * dpr);
    c.height = Math.round(cssH * dpr);
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);
  const x0 = 1;
  const y0 = margin;
  const k = drawW / sc.width_css; // canvas px per CSS px of the recorded screen
  const X = (xn) => x0 + xn * drawW;
  const Y = (yn) => y0 + yn * drawH;
  const block = val('block');
  const bInfo = S.info.blocks.find((b) => b.index === block);
  ctx.fillStyle = (val('phase') === 'flash' ? '#ffffff' : bInfo?.background) || S.info.defaults?.background || '#404040';
  ctx.fillRect(x0, y0, drawW, drawH);
  ctx.strokeStyle = '#59636e';
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, drawW - 1, drawH - 1);

  // camera position (above the picture for a laptop)
  const [ox, oy] = meta.camera.offset_mm;
  const camX = x0 + ox * sc.px_per_mm * k;
  const camY = Math.max(6, y0 + oy * sc.px_per_mm * k);
  ctx.fillStyle = '#8b95a5';
  ctx.beginPath();
  ctx.arc(camX, camY, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = '10px system-ui, sans-serif';
  ctx.fillText('camera', camX + 7, camY + 3);

  // AOI objects in AOI trials
  if (val('phase') === 'aoi' && S.info.aois) {
    const trial = S.info.aois.trials.find((t) => t.block === block && t.trial === val('trial'));
    const cued = val('aoi_instructed');
    for (const a of trial?.aois || []) {
      const w = a.w_norm * drawW;
      const h = a.h_norm * drawH;
      ctx.strokeStyle = a.color;
      ctx.lineWidth = a.id === cued ? 3 : 1.5;
      ctx.strokeRect(X(a.x_norm) - w / 2, Y(a.y_norm) - h / 2, w, h);
      ctx.fillStyle = a.color;
      ctx.fillText(`${a.word}${a.id === cued ? ' (cued)' : ''}`, X(a.x_norm) - w / 2 + 3, Y(a.y_norm) - h / 2 + 12);
    }
  }

  // trails
  const tx = col('target_x_norm');
  const ty = col('target_y_norm');
  const ex = col('est_x_norm');
  const ey = col('est_y_norm');
  if (S.trail) {
    for (let j = Math.max(0, S.i - 24); j < S.i; j++) {
      const a = (j - S.i + 25) / 25;
      if (tx[j] != null && col('trial')[j] === val('trial') && col('block')[j] === block) {
        ctx.fillStyle = `rgba(255,255,255,${0.35 * a})`;
        ctx.beginPath();
        ctx.arc(X(tx[j]), Y(ty[j]), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (ex && ex[j] != null) {
        ctx.fillStyle = `rgba(255,159,28,${0.45 * a})`;
        ctx.beginPath();
        ctx.arc(X(ex[j]), Y(ey[j]), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // target
  const t = [tx[S.i], ty[S.i]];
  if (t[0] != null) {
    const r = Math.max(4, (S.info.defaults?.target_radius_mm || 4) * sc.px_per_mm * k);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(X(t[0]), Y(t[1]), r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = val('label_valid') ? '#3fb950' : '#d29922';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(X(t[0]), Y(t[1]), r + 3, 0, Math.PI * 2);
    ctx.stroke();
  }

  // estimated gaze
  const e = ex ? [ex[S.i], ey[S.i]] : [null, null];
  if (e[0] != null) {
    if (t[0] != null) {
      ctx.strokeStyle = 'rgba(255,159,28,0.6)';
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(X(t[0]), Y(t[1]));
      ctx.lineTo(X(e[0]), Y(e[1]));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = '#ff9f1c';
    ctx.beginPath();
    ctx.arc(X(e[0]), Y(e[1]), 6, 0, Math.PI * 2);
    ctx.fill();
  }

  // look-away cue
  if (val('phase') === 'look_away') {
    const dir = val('offscreen_direction') || '';
    ctx.fillStyle = '#db61a2';
    ctx.font = '600 14px system-ui, sans-serif';
    const msg = dir ? `looking away: ${dir}` : 'look-away cue (settling)';
    ctx.fillText(msg, X(0.5) - ctx.measureText(msg).width / 2, Y(0.5));
  }

  // caption
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = '#8b95a5';
  let cap = t[0] != null ? `target (${val('target_x_px')?.toFixed(0)}, ${val('target_y_px')?.toFixed(0)}) px` : 'no target on screen';
  if (e[0] != null && t[0] != null) {
    const err = Math.hypot((e[0] - t[0]) * sc.width_mm, (e[1] - t[1]) * sc.height_mm);
    cap += `  ·  estimate off by ${err.toFixed(0)} mm`;
  }
  ctx.fillText(cap, 2, cssH - 6);
}

function renderPlots() {
  const times = col('t_ms');
  const cur = val('t_ms');
  const span = S.winS ? S.winS * 1000 : null;
  const t0 = span ? cur - span : times[0];
  const t1 = span ? cur + span : times[S.T.n - 1];
  const shade = col('label_valid');
  const est = !!col('est_x_norm');
  const base = { t0, t1, cur, shade };
  drawPlot($('#p-x'), times, { ...base, range: [-0.05, 1.05], series: [
    { values: col('target_x_norm'), color: '#ffffff' }, { values: col('est_x_norm'), color: '#ff9f1c' }],
    empty: est ? '' : 'target only (annotate for the estimate)' });
  drawPlot($('#p-y'), times, { ...base, range: [-0.05, 1.05], series: [
    { values: col('target_y_norm'), color: '#ffffff' }, { values: col('est_y_norm'), color: '#ff9f1c' }] });
  const yaw = col('head_yaw_deg') || col('qc_yaw_deg');
  drawPlot($('#p-head'), times, { ...base, series: [
    { values: yaw, color: '#39c5cf' },
    { values: col('head_pitch_deg') || col('qc_pitch_deg'), color: '#db61a2' },
    { values: col('head_roll_deg') || col('qc_roll_deg'), color: '#a5d6a7' }],
    empty: 'no head pose (annotate the session)' });
  drawPlot($('#p-iris'), times, { ...base, blink: col('blink'), series: [
    { values: col('iris_u_r'), color: '#39c5cf' }, { values: col('iris_u_l'), color: '#58a6ff' }],
    empty: 'no eye landmarks (annotate the session)' });
}

function renderClock() {
  const t = col('t_ms');
  const now = val('t_ms') - t[0];
  const total = t[S.T.n - 1] - t[0];
  $('#clock').textContent = `${fmtS(now)} / ${fmtS(total)}  ·  frame ${val('frame_idx')}  (${S.i + 1}/${S.T.n})`;
  if (document.activeElement !== $('#jump-frame')) $('#jump-frame').value = val('frame_idx');
}

function renderChips() {
  const m = S.info.meta;
  const v = S.info.validation;
  const q = S.T.quick;
  const chips = [
    [m.participant.participant_id, ''],
    [`${m.protocol.name} (${m.protocol.profile})`, ''],
    [`${m.camera.width}×${m.camera.height}`, ''],
    [`${m.stats.effective_fps} fps`, m.camera.frame_rate && m.stats.effective_fps < 0.8 * m.camera.frame_rate ? 'warn' : ''],
    [`${m.stats.n_frames} frames · ${(m.stats.duration_ms / 1000).toFixed(0)} s`, ''],
    [m.capture.timestamp_source, m.capture.timestamp_source === 'rvfc_captureTime' ? 'ok' : 'warn'],
    [m.status, m.status === 'complete' ? 'ok' : 'warn'],
    [v ? (v.ok ? `valid · ${v.warnings.length} warnings` : `${v.errors.length} errors`) : 'not validated', v ? (v.ok ? 'ok' : 'bad') : 'warn'],
    [S.T.annotated ? 'annotated' : 'not annotated', S.T.annotated ? 'ok' : 'warn'],
  ];
  if (q?.median_error_deg != null) chips.push([`estimate ≈ ${q.median_error_deg.toFixed(1)}° (${q.median_error_mm.toFixed(0)} mm)`, '']);
  const sync = S.info.sync?.display_latency_ms_used;
  if (sync != null) chips.push([`display latency ${sync.toFixed(0)} ms`, '']);
  $('#chips').replaceChildren(...chips.map(([text, cls]) => {
    const s = document.createElement('span');
    s.className = `chip ${cls}`;
    s.textContent = text;
    return s;
  }));
}

function renderFitInfo() {
  const q = S.T.quick;
  $('#fit-info').textContent = q
    ? `Estimated gaze = ${q.method}, trained on ${q.trained_on} (${q.train_frames} frames), scored on ${q.scored_on} `
      + `(${q.test_frames} frames): median error ${q.median_error_mm?.toFixed(0)} mm`
      + (q.median_error_deg != null ? ` ≈ ${q.median_error_deg.toFixed(1)}°` : '')
      + '. A rough per-session check, not a gaze model: if it follows the target, the recording is consistent.'
    : '';
}

// -- metrics table ----------------------------------------------------------------------

function buildMetrics() {
  const box = $('#metrics');
  box.replaceChildren();
  S.metricCells.clear();
  const used = new Set();
  for (const [title, re] of GROUPS) {
    const names = S.T.columns.filter((c) => !used.has(c) && re.test(c));
    if (!names.length) continue;
    names.forEach((n) => used.add(n));
    const h = document.createElement('h3');
    h.textContent = title;
    const dl = document.createElement('dl');
    for (const n of names) {
      const row = document.createElement('div');
      row.style.display = 'contents';
      row.dataset.name = n;
      const dt = document.createElement('dt');
      dt.textContent = n;
      dt.title = n;
      const dd = document.createElement('dd');
      row.append(dt, dd);
      dl.append(row);
      S.metricCells.set(n, { dd, row });
    }
    box.append(h, dl);
  }
  applyMetricFilter();
}

function fmtValue(name, v) {
  if (v == null) return ['—', 'na'];
  if (typeof v === 'boolean') return [v ? '✓ true' : '✗ false', COLOURED.has(name) ? (v ? 'yes' : 'no') : ''];
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return [String(v), ''];
    return [name.endsWith('_ms') ? v.toFixed(1) : String(+v.toFixed(4)), ''];
  }
  return [String(v), ''];
}

function renderMetrics() {
  for (const [name, { dd }] of S.metricCells) {
    const [text, cls] = fmtValue(name, val(name));
    if (dd.textContent !== text) dd.textContent = text;
    dd.className = cls;
  }
}

function applyMetricFilter() {
  const q = $('#metric-filter').value.trim().toLowerCase();
  for (const [name, { row }] of S.metricCells) row.style.display = !q || name.toLowerCase().includes(q) ? 'contents' : 'none';
}

// -- events -----------------------------------------------------------------------------

function eventSummary(e) {
  const d = e.data || {};
  const bits = [];
  if (e.block != null) bits.push(`b${e.block}${e.trial != null ? `/t${e.trial}` : ''}`);
  if (d.name) bits.push(d.name);
  if (d.phase && e.event === 'segment_start') bits.push(d.phase);
  if (d.letter) bits.push(`letter ${d.letter}`);
  if (d.correct != null) bits.push(d.correct ? 'correct' : 'wrong');
  if (d.rt_ms != null) bits.push(`${d.rt_ms} ms`);
  if (d.reason) bits.push(d.reason);
  if (e.aoi) bits.push(`aoi ${e.aoi}`);
  if (d.text) bits.push(`“${d.text.slice(0, 40)}”`);
  if (d.message) bits.push(d.message);
  return bits.join(' · ');
}

function buildEvents() {
  const t0 = col('t_ms')[0];
  const types = [...new Set(S.events.map((e) => e.event))].sort();
  const filt = $('#event-filter');
  filt.replaceChildren(new Option('all', ''), ...types.map((t) => new Option(t, t)));
  const list = $('#events');
  S.eventEls = S.events.map((e) => {
    const li = document.createElement('li');
    li.dataset.event = e.event;
    const t = document.createElement('span');
    t.className = 't';
    t.textContent = ((e.t_ms - t0) / 1000).toFixed(3);
    const body = document.createElement('span');
    body.innerHTML = '';
    body.append(document.createTextNode(`${e.event} `));
    const d = document.createElement('span');
    d.className = 'd';
    d.textContent = eventSummary(e);
    body.append(d);
    li.append(t, body);
    li.addEventListener('click', () => seekTime(e.t_ms));
    return li;
  });
  list.replaceChildren(...S.eventEls);
  applyEventFilter();
}

function applyEventFilter() {
  const f = $('#event-filter').value;
  S.eventEls.forEach((li) => li.classList.toggle('hidden', !!f && li.dataset.event !== f));
}

function renderEventsCursor(scroll) {
  const t = val('t_ms');
  let k = -1;
  for (let j = 0; j < S.events.length; j++) {
    if (S.events[j].t_ms <= t) k = j;
    else break;
  }
  S.eventEls.forEach((li, j) => li.classList.toggle('current', j === k));
  if (scroll && k >= 0) {
    // Scroll the list only (scrollIntoView would also scroll the page).
    const list = $('#events');
    const li = S.eventEls[k];
    if (li.offsetTop < list.scrollTop || li.offsetTop > list.scrollTop + list.clientHeight - li.offsetHeight) {
      list.scrollTop = li.offsetTop - list.clientHeight / 2;
    }
  }
}

function buildBlockJump() {
  const sel = $('#jump-block');
  const starts = S.events.filter((e) => e.event === 'block_start');
  sel.replaceChildren(new Option('—', ''), ...starts.map((e) => new Option(`${e.block}: ${e.data?.name || e.data?.type || ''}`, String(e.t_ms))));
}

function renderCrops() {
  if (!S.info.has_crops) return;
  const f = val('frame_idx');
  const ok = val('has_crops');
  for (const kind of ['face', 'eye_r', 'eye_l']) {
    const img = $(`#crop-${kind}`);
    if (ok) img.src = `${API}/sessions/${encodeURIComponent(S.sid)}/crop/${kind}/${f}`;
    else img.removeAttribute('src');
  }
}

// ---------------------------------------------------------------------------------------
// Playback and controls

function seekTime(t) {
  const j = upperIndex(col('t_ms'), t);
  if (S.playing) {
    S.wall0 = performance.now();
    S.tPlay0 = col('t_ms')[j];
  }
  setRow(j);
}

function play() {
  if (!S.T) return;
  if (S.i >= S.T.n - 1) S.i = 0;
  S.playing = true;
  S.wall0 = performance.now();
  S.tPlay0 = val('t_ms');
  $('#b-play').textContent = '❚❚ Pause';
}

function pause() {
  S.playing = false;
  $('#b-play').textContent = '▶ Play';
  if (S.T) setRow(S.i, { force: true });
}

function loop(now) {
  if (S.playing && S.T) {
    const t = S.tPlay0 + (now - S.wall0) * S.speed;
    const times = col('t_ms');
    const j = upperIndex(times, t);
    if (j >= S.T.n - 1) {
      setRow(S.T.n - 1);
      pause();
    } else if (j !== S.i) {
      setRow(j, { fromPlay: true });
    }
  }
  requestAnimationFrame(loop);
}

function step(n) {
  pause();
  setRow(S.i + n);
}

function jumpSegment(dir) {
  const t = val('t_ms');
  const starts = S.events.filter((e) => e.event === 'segment_start').map((e) => e.t_ms);
  const target = dir > 0 ? starts.find((s) => s > t + 1) : [...starts].reverse().find((s) => s < t - 1);
  if (target != null) {
    pause();
    seekTime(target);
  }
}

function wireControls() {
  S.seek = new SeekBar($('#seek'), $('#seek-tip'), { onSeek: seekTime });
  $('#b-play').addEventListener('click', () => (S.playing ? pause() : play()));
  $('#b-prev').addEventListener('click', () => step(-1));
  $('#b-next').addEventListener('click', () => step(1));
  $('#b-start').addEventListener('click', () => { pause(); setRow(0); });
  $('#b-end').addEventListener('click', () => { pause(); setRow(S.T.n - 1); });
  $('#speed').addEventListener('change', (e) => {
    S.speed = Number(e.target.value);
    if (S.playing) { S.wall0 = performance.now(); S.tPlay0 = val('t_ms'); }
  });
  $('#window').addEventListener('change', (e) => { S.winS = Number(e.target.value); renderPlots(); });
  $('#jump-frame').addEventListener('change', (e) => { pause(); setRow(rowForFrame(Number(e.target.value))); });
  $('#jump-block').addEventListener('change', (e) => { if (e.target.value) { pause(); seekTime(Number(e.target.value)); } });
  $('#metric-filter').addEventListener('input', applyMetricFilter);
  $('#event-filter').addEventListener('change', applyEventFilter);
  $('#help-btn').addEventListener('click', (e) => {
    const open = $('#help').classList.toggle('hidden');
    e.target.setAttribute('aria-expanded', String(!open));
  });
  for (const [id, key] of [['#tg-mirror', 'mirror'], ['#tg-eyes', 'eyes'], ['#tg-gaze', 'gaze'], ['#tg-trail', 'trail']]) {
    $(id).addEventListener('change', (e) => { S[key] = e.target.checked; if (S.T) setRow(S.i, { force: true }); });
  }
  const toggle = (id) => { const cb = $(id); cb.checked = !cb.checked; cb.dispatchEvent(new Event('change')); };
  for (const p of ['#p-x', '#p-y', '#p-head', '#p-iris']) {
    $(p).addEventListener('click', (e) => {
      const r = e.target.getBoundingClientRect();
      const times = col('t_ms');
      const cur = val('t_ms');
      const span = S.winS ? S.winS * 1000 : null;
      const t0 = span ? cur - span : times[0];
      const t1 = span ? cur + span : times[S.T.n - 1];
      seekTime(t0 + ((e.clientX - r.left) / r.width) * (t1 - t0));
    });
  }
  window.addEventListener('keydown', (e) => {
    if (!S.T || ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
    const fps = S.info.meta.stats.effective_fps || 30;
    switch (e.code) {
      case 'Space': e.preventDefault(); S.playing ? pause() : play(); break;
      case 'ArrowRight': e.preventDefault(); step(e.shiftKey ? Math.round(fps) : 1); break;
      case 'ArrowLeft': e.preventDefault(); step(e.shiftKey ? -Math.round(fps) : -1); break;
      case 'Home': pause(); setRow(0); break;
      case 'End': pause(); setRow(S.T.n - 1); break;
      case 'BracketRight': jumpSegment(1); break;
      case 'BracketLeft': jumpSegment(-1); break;
      case 'KeyM': toggle('#tg-mirror'); break;
      case 'KeyE': toggle('#tg-eyes'); break;
      case 'KeyG': toggle('#tg-gaze'); break;
      case 'KeyT': toggle('#tg-trail'); break;
      default:
    }
  });
  window.addEventListener('resize', () => S.T && setRow(S.i, { force: true }));
  requestAnimationFrame(loop);
}

function showBanner(html) {
  const b = $('#banner');
  b.innerHTML = html;
  b.classList.remove('hidden');
}

function hideBanner() {
  $('#banner').classList.add('hidden');
}

init().catch((err) => showBanner(`Could not load: ${esc(err.message)}`));
