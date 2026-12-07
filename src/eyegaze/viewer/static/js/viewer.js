// Session viewer: play a recording frame by frame at its real timestamps, with the target
// and an estimated gaze on a screen map, eye landmarks on the camera image, a seekable
// timeline, plots, all per-frame values, the evaluation metrics (per frame on the image and
// for the whole session) and the event log; below, every recording with its checks and next step.

import { blockTitle, columnLabel, columnValue, eventName, eventText } from './names.js';
import { CANVAS_FONT, drawPlot, legendHtml, SeekBar, upperIndex } from './plots.js';

const $ = (s) => document.querySelector(s);
const API = '/api/view';
const LM_CHUNK = 120;
// Indices into the 18 eye points returned by /landmarks (see viewer/api.py EYE_POINTS).
const EYE = {
  r: { outer: 0, inner: 1, top: 2, bottom: 3, iris: 4, ring: [5, 6, 7, 8] },
  l: { outer: 9, inner: 10, top: 11, bottom: 12, iris: 13, ring: [14, 15, 16, 17] },
};
const COLOURED = new Set(['label_valid', 'label_valid_face', 'face_found', 'target_visible', 'on_screen', 'qc_face_ok',
  'score_counted', 'score_dir_match', 'score_tile_match']);
const GROUPS = [
  ['Scores', /^score_/],
  ['Frame', /^(frame_idx|t_ms|file|has_crops)$/],
  ['Dot on screen', /^(phase|block|trial|segment|target_|t_since|label_|attention|trial_aborted|paused|operator|on_screen|offscreen|aoi_)/],
  ['Estimate', /^(est_|iris_u|iris_v)/],
  ['Face and head', /^(face_found|n_faces|head_|distance|iris_|ear_|blink)/],
  ['Direction from the eyes to the dot', /^gaze_/],
  ['Image quality', /^(face_lum|face_clip|face_crush|side_light|eye_sharp|frame_lum)/],
  ['Live checks during recording', /^qc_/],
  ['Other', /.*/],
];

const S = {
  sid: null, info: null, T: null, events: [], i: 0,
  playing: false, speed: 1, wall0: 0, tPlay0: 0,
  imgs: new Map(), lastImg: null, lm: new Map(), lmPending: new Set(),
  mirror: true, eyes: true, gaze: true, trail: true, winS: 5, lastSlow: 0, urlTimer: null,
  metricCells: new Map(), eventEls: [], blockRows: [], trialRows: [], estimator: null,
  canProcess: false, job: null, pollTimer: null, rate: null,
  tab: localStorage.getItem('eyegaze-viewer-tab') || 'scores',
};

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
const col = (name) => S.T?.cols[name];
const val = (name, i = S.i) => S.T?.cols[name]?.[i] ?? null;
const fmtS = (ms) => `${(ms / 1000).toFixed(3)} s`;
const fmt = (v, d = 0) => (v == null ? '—' : Number(v).toFixed(d));
const pct = (v) => (v == null ? '—' : `${(100 * v).toFixed(0)} %`);
const hasMetrics = () => !!S.T?.metrics?.available;

// ---------------------------------------------------------------------------------------
// Loading

async function init() {
  // Inside the app (`uv run eyegaze`) there is a home page and the Annotate button works; the
  // standalone, read-only `eyegaze view` has neither.
  S.canProcess = await fetch('/api/info').then((r) => r.ok).catch(() => false);
  if (S.canProcess) document.querySelectorAll('.app-only').forEach((a) => a.classList.remove('hidden'));
  wireControls();
  $('#seek-legend').innerHTML = legendHtml();
  S.sessions = await getJSON(`${API}/sessions`);
  const sel = $('#session-select');
  if (!S.sessions.length) {
    document.querySelectorAll('.rec-nav, .player, .tabs, .tab-panel, #recordings').forEach((n) => n.classList.add('hidden'));
    $('#no-recordings').classList.remove('hidden');
    $('#no-recordings-text').innerHTML = S.canProcess ? 'Record a 30-second quick check to get one.'
      : 'Open another folder, for example: <code>uv run eyegaze view examples</code>';
    $('#no-recordings-action').classList.toggle('hidden', !S.canProcess);
    return;
  }
  sel.replaceChildren(...S.sessions.map((s) => new Option(optionText(s), s.session_id)));
  const params = new URLSearchParams(location.search);
  S.estimator = params.get('estimator');
  const want = params.get('session');
  sel.value = S.sessions.some((s) => s.session_id === want) ? want : S.sessions[0].session_id;
  sel.addEventListener('change', () => loadSession(sel.value));
  $('#recordings').classList.remove('hidden');
  $('#recording-rows').addEventListener('click', onRecordingClick);
  $('#estimator').addEventListener('change', (e) => switchEstimator(e.target.value));
  await loadSession(sel.value, Number(params.get('frame')));
  if (S.canProcess) await pollProcess(); // a job started earlier (another tab, a reload) keeps reporting here
  // Arriving from an "Annotate" button (home page, results, after recording): start right away.
  if (params.get('annotate') === '1' && S.canProcess && S.T && !S.T.annotated && S.job?.state !== 'running') startProcess(['annotate', 'blazegaze']);
  if (params.get('autoplay') === '1') play();
  if (location.hash === '#recordings') $('#recordings').scrollIntoView(); // the page grew while it loaded
}

/** One recording in the picker: who, what, when, and what it still needs. */
function optionText(s) {
  const when = fmtWhen(s.created_at);
  const notes = [s.annotated ? '' : 'not annotated', s.valid === false ? 'problems' : ''].filter(Boolean);
  return `${s.participant}, ${s.protocol}, ${when}${notes.length ? ` (${notes.join(', ')})` : ''}`;
}

function fmtWhen(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso
    : d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

// ---------------------------------------------------------------------------------------
// All recordings, at the bottom of the page: checks and next step for each

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

/** Status labels for one recording: how it ended (only if not normally) and its checks. */
function statusBadges(r) {
  const out = [];
  if (r.status === 'recording') out.push(['Recording now', 'live']);
  else if (r.status === 'aborted') out.push(['Ended early', 'warn']);
  if (r.valid === false) out.push(['Problems found', 'bad']);
  else if (r.valid === true) out.push(r.warnings ? [plural(r.warnings, 'warning'), 'warn'] : ['Passed', 'ok']);
  else if (r.status !== 'recording') out.push(['Not checked', '']);
  return out.map(([text, tone]) => el('span', { class: `badge ${tone}`, text }));
}

function nextStep(r) {
  const href = `?session=${encodeURIComponent(r.session_id)}`;
  if (r.status === 'recording') return el('span', { class: 'muted small', text: 'In progress' });
  if (!r.annotated && S.canProcess) {
    return el('a', { class: 'button primary small-btn step-viewer', href: `${href}&annotate=1`, 'data-session': r.session_id,
      'data-annotate': '1', title: 'Find the face and eyes in every frame, then estimate where the person looked', text: 'Annotate' });
  }
  if (r.session_id === S.sid) return el('span', { class: 'muted small', text: 'Showing' });
  return el('a', { class: 'button small-btn', href, 'data-session': r.session_id, text: 'Open' });
}

function renderRecordings() {
  const rows = S.sessions || [];
  const todo = rows.filter((r) => !r.annotated && r.status !== 'recording').length;
  const bad = rows.filter((r) => r.valid === false).length;
  $('#recordings-summary').textContent = [todo && `${todo} still ${todo === 1 ? 'needs' : 'need'} annotating`,
    bad && `${bad} with problems`].filter(Boolean).join(', ');
  $('#recording-rows').replaceChildren(...rows.map((r) => el('tr', r.session_id === S.sid ? { 'aria-current': 'true' } : {},
    el('th', { scope: 'row' }, el('span', { class: 'who' },
      el('a', { href: `?session=${encodeURIComponent(r.session_id)}`, 'data-session': r.session_id, title: r.session_id, text: r.participant }),
      el('small', { text: r.protocol }))),
    el('td', { text: fmtWhen(r.created_at) }),
    el('td', { class: 'num', text: fmtSeconds(r.duration_s) || '—' }),
    el('td', {}, el('span', { class: 'status' }, ...statusBadges(r))),
    el('td', {}, nextStep(r)),
  )));
}

/** Open (and annotate) a recording from the list without reloading; a new tab still works. */
async function onRecordingClick(e) {
  const a = e.target.closest('a[data-session]');
  if (!a || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  $('#session-select').value = a.dataset.session;
  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (a.dataset.session !== S.sid) await loadSession(a.dataset.session);
  if (a.dataset.annotate && S.T && !S.T.annotated && S.job?.state !== 'running') startProcess(['annotate', 'blazegaze']);
}

async function loadSession(sid, frame = NaN) {
  pause();
  S.sid = sid;
  S.imgs.clear();
  S.lm.clear();
  S.lmPending.clear();
  S.lastImg = null;
  showBanner('Loading…');
  let info, T, events;
  try {
    [info, T, events] = await Promise.all([
      getJSON(`${API}/sessions/${sid}`),
      getJSON(timelineUrl(sid)),
      getJSON(`${API}/sessions/${sid}/events`),
    ]);
  } catch (err) {
    showBanner(`<span>This recording could not be opened (${esc(err.message.slice(0, 160))}). `
      + 'The terminal running Eye-Gaze shows the details.</span>');
    return;
  }
  S.info = info;
  S.events = events;
  const rec = S.sessions.find((x) => x.session_id === sid);
  $('#rec-title').textContent = info.meta.participant.participant_id;
  $('#rec-sub').textContent = rec ? optionText(rec).split(', ').slice(1).join(', ').replace(/ \(.*\)$/, '') : '';
  document.title = `${info.meta.participant.participant_id} · Viewer · Eye-Gaze`;
  renderRecNav();
  renderRecordings();
  renderChecks();
  applyTimeline(T);
  buildEvents();
  buildBlockJump();
  $('#crops').classList.toggle('hidden', !info.has_crops);
  S.seek.setData(S.T, events, blockTitles());
  $('#seek-legend').innerHTML = legendHtml(new Set(col('phase') || []));
  let row = 0;
  if (Number.isFinite(frame)) row = rowForFrame(frame);
  setRow(row, { force: true });
}

/** The recording's own checks (validation), spelled out when any failed or warned. */
function renderChecks() {
  const v = S.info.validation;
  const box = $('#checks-panel');
  const errors = v?.errors || [];
  const warnings = v?.warnings || [];
  box.classList.toggle('hidden', !errors.length && !warnings.length);
  box.classList.toggle('has-errors', errors.length > 0);
  if (!errors.length && !warnings.length) return;
  const n = (k, word) => `${k} ${word}${k === 1 ? '' : 's'}`;
  box.querySelector('summary').textContent = `The recording checks found ${[errors.length ? n(errors.length, 'problem') : '',
    warnings.length ? n(warnings.length, 'warning') : ''].filter(Boolean).join(' and ')}`;
  box.querySelector('ul').replaceChildren(...[...errors, ...warnings].map((t) => el('li', { text: t })));
}

function timelineUrl(sid) {
  return `${API}/sessions/${encodeURIComponent(sid)}/timeline${S.estimator ? `?estimator=${encodeURIComponent(S.estimator)}` : ''}`;
}

/** Install one timeline response (frames, estimate, metrics) and rebuild what depends on it. */
function applyTimeline(T) {
  S.T = { n: T.n, cols: T.data, columns: T.columns, quick: T.quick_gaze, annotated: T.annotated, metrics: T.metrics,
    estimators: T.estimators };
  S.estimator = T.estimator;
  const pick = $('#estimator');
  pick.replaceChildren(...(T.estimators || []).map((e) => new Option(e.label, e.id, false, e.id === T.estimator)));
  pick.closest('label').classList.toggle('hidden', !(T.estimators || []).length);
  hideBanner();
  const info = S.info;
  if (!T.annotated && S.canProcess) {
    showBanner('<span><strong>Not annotated yet.</strong> Annotating finds the face and eyes in every frame and estimates where '
      + 'the person looked. It takes under a minute.</span>');
    $('#banner').append(processButton(['annotate', 'blazegaze'], 'Annotate'));
  } else if (!T.annotated) {
    showBanner(`<span><strong>Not annotated yet.</strong> Run <code>uv run eyegaze annotate "${esc(info.folder)}"</code>, then reload.</span>`);
  } else if (!T.metrics?.available && !T.quick_gaze) {
    showBanner(`<span>No gaze estimate for this recording. ${esc(cap(T.metrics?.reason || 'too few frames with a face while the eyes were on a dot'))}.</span>`);
  } else if (!T.metrics?.available) {
    showBanner(`<span>No scores. ${esc(cap(T.metrics.reason))}. The orange dot is only a rough check of this recording.</span>`);
  }
  renderChips();
  renderFitInfo();
  buildMetrics();
  buildScores();
}

/** Show and score a different estimate for the same session, staying on the same frame. */
async function switchEstimator(id) {
  const frame = val('frame_idx');
  S.estimator = id;
  showBanner('Loading…');
  const T = await getJSON(timelineUrl(S.sid));
  applyTimeline(T);
  S.seek.setData(S.T, S.events, blockTitles());
  setRow(rowForFrame(frame), { force: true });
}

const blockTitles = () => Object.fromEntries(S.info.blocks.map((b) => [b.index, blockTitle(b.name)]));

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
  if (S.tab === 'plots') renderPlots();
  S.seek.draw(val('t_ms'));
  renderClock();
  const now = performance.now();
  if (force || !fromPlay || now - S.lastSlow > 120) {
    S.lastSlow = now;
    if (S.tab === 'frame') { renderMetrics(); renderCrops(); }
    renderScoresCursor();
    if (S.tab === 'events') renderEventsCursor(!fromPlay);
    clearTimeout(S.urlTimer);
    S.urlTimer = setTimeout(() => history.replaceState(null, '', `?session=${encodeURIComponent(S.sid)}&frame=${val('frame_idx')}`
      + (S.estimator ? `&estimator=${encodeURIComponent(S.estimator)}` : '')), 300);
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
  const lines = hasMetrics() ? frameScoreLines() : [];
  if (!lines.length) {
    lines.push(`${val('label_valid') ? 'eyes settled on the dot' : 'eyes not settled'}`
      + (S.T.annotated ? `  ·  face ${val('face_found') ? 'found' : 'not found'}${val('blink') ? '  ·  blink' : ''}` : ''));
  }
  if (pts === undefined) lines.push('loading the eyes…');
  $('#hud').textContent = lines.join('\n');
}

/** This frame's contribution to the session metrics, for the HUD on the camera image. */
function frameScoreLines() {
  if (!hasMetrics()) return [];
  const note = val('score_note');
  const head = note === 'scored' ? '● counts toward the scores' : `○ doesn't count: ${note}`;
  const bits = [];
  const mm = val('score_error_mm');
  if (mm != null) bits.push(`error ${fmt(mm)} mm · ${fmt(val('score_error_deg'), 1)}°`);
  const tick = (m) => (m === true ? ' ✓' : m === false ? ' ✗' : '');
  const classes = [];
  const truth = val('score_dir_truth');
  if (truth) classes.push(`third ${truth} → ${val('score_dir_estimate')}${tick(val('score_dir_match'))}`);
  const tile = val('score_tile_truth');
  if (tile) classes.push(`tile ${tile} → ${val('score_tile_estimate')}${tick(val('score_tile_match'))}`);
  const aoi = val('score_aoi_truth');
  if (aoi) classes.push(`picture ${aoi} → ${val('score_aoi_estimate') ?? '—'}`);
  return [head, bits.join('  ·  '), classes.join('  ·  ')].filter(Boolean);
}

function renderScreen() {
  const meta = S.info.meta;
  const sc = meta.screen;
  const c = $('#screen-canvas');
  const dpr = window.devicePixelRatio || 1;
  const pad = getComputedStyle(c.parentElement);
  const cssW = Math.max(200, c.parentElement.clientWidth - parseFloat(pad.paddingLeft) - parseFloat(pad.paddingRight));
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
  if (hasMetrics()) { // the 3 × 3 tiles of the tile metric (its columns are the direction metric's thirds)
    const tileRect = (name) => {
      const k = TILES.indexOf(name);
      return k < 0 ? null : [X((k % 3) / 3), Y(Math.floor(k / 3) / 3), drawW / 3, drawH / 3];
    };
    const truth = tileRect(val('score_tile_truth'));
    const est = val('score_tile_estimate') !== val('score_tile_truth') ? tileRect(val('score_tile_estimate')) : null;
    if (truth) { ctx.fillStyle = 'rgba(255,255,255,0.08)'; ctx.fillRect(...truth); }
    if (est) { ctx.fillStyle = 'rgba(255,159,28,0.14)'; ctx.fillRect(...est); }
    ctx.strokeStyle = 'rgba(139,149,165,0.35)';
    ctx.setLineDash([3, 4]);
    for (const f of [1 / 3, 2 / 3]) {
      ctx.beginPath();
      ctx.moveTo(Math.round(X(f)) + 0.5, y0);
      ctx.lineTo(Math.round(X(f)) + 0.5, y0 + drawH);
      ctx.moveTo(x0, Math.round(Y(f)) + 0.5);
      ctx.lineTo(x0 + drawW, Math.round(Y(f)) + 0.5);
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // camera position (above the picture for a laptop)
  const [ox, oy] = meta.camera.offset_mm;
  const camX = x0 + ox * sc.px_per_mm * k;
  const camY = Math.max(6, y0 + oy * sc.px_per_mm * k);
  ctx.fillStyle = '#8b95a5';
  ctx.beginPath();
  ctx.arc(camX, camY, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.font = `10px ${CANVAS_FONT}`;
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
    ctx.font = `600 14px ${CANVAS_FONT}`;
    const msg = dir ? `looking away: ${dir}` : 'look-away cue (settling)';
    ctx.fillText(msg, X(0.5) - ctx.measureText(msg).width / 2, Y(0.5));
  }

  // caption
  ctx.font = `11px ${CANVAS_FONT}`;
  ctx.fillStyle = '#8b95a5';
  let cap = t[0] != null ? `dot at (${val('target_x_px')?.toFixed(0)}, ${val('target_y_px')?.toFixed(0)}) px` : 'no dot on screen';
  if (e[0] != null && t[0] != null) {
    const err = val('score_error_mm') ?? Math.hypot((e[0] - t[0]) * sc.width_mm, (e[1] - t[1]) * sc.height_mm);
    const deg = val('score_error_deg');
    cap += `  ·  estimate off by ${err.toFixed(0)} mm${deg != null ? ` (${deg.toFixed(1)}°)` : ''}`;
    if (hasMetrics()) cap += val('score_counted') ? '  ·  counts' : "  ·  doesn't count";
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
    empty: est ? '' : 'dot only: annotate to add the estimate' });
  drawPlot($('#p-y'), times, { ...base, range: [-0.05, 1.05], series: [
    { values: col('target_y_norm'), color: '#ffffff' }, { values: col('est_y_norm'), color: '#ff9f1c' }] });
  const yaw = col('head_yaw_deg') || col('qc_yaw_deg');
  drawPlot($('#p-head'), times, { ...base, series: [
    { values: yaw, color: '#39c5cf' },
    { values: col('head_pitch_deg') || col('qc_pitch_deg'), color: '#db61a2' },
    { values: col('head_roll_deg') || col('qc_roll_deg'), color: '#a5d6a7' }],
    empty: 'annotate to see the head' });
  drawPlot($('#p-iris'), times, { ...base, blink: col('blink'), series: [
    { values: col('iris_u_r'), color: '#39c5cf' }, { values: col('iris_u_l'), color: '#db61a2' }],
    empty: 'annotate to see the eyes' });
  drawPlot($('#p-err'), times, { ...base, floor: 0, shade: col('score_counted'), series: [
    { values: col('score_error_mm'), color: '#ff9f1c' }],
    empty: hasMetrics() ? 'no estimate here' : 'annotate to see the error' });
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
  const fps = m.stats.effective_fps;
  const lowFps = m.camera.frame_rate && fps < 0.8 * m.camera.frame_rate;
  const chips = [
    m.status !== 'complete' ? ['Ended early', 'warn'] : null,
    v ? (!v.ok ? ['Problems found', 'bad'] : v.warnings.length ? [`${v.warnings.length} warning${v.warnings.length > 1 ? 's' : ''}`, 'warn']
      : ['Checks passed', 'ok']) : ['Not checked', ''],
    S.T.annotated ? null : ['Not annotated', 'warn'],
    [`${(m.stats.duration_ms / 1000).toFixed(0)} s, ${m.stats.n_frames} frames`, ''],
    [lowFps ? `Low frame rate: ${fps} fps` : `${Math.round(fps)} fps`, lowFps ? 'warn' : ''],
    m.capture.timestamp_source !== 'rvfc_captureTime'
      ? ['Approximate frame times', 'warn', 'This browser did not report when each frame was captured, so frame times are estimated.'] : null,
  ].filter(Boolean);
  const metrics = [];
  if (hasMetrics()) {
    const mm = spatial('evaluation', 'error_mm_median');
    const deg = spatial('evaluation', 'error_deg_median');
    if (mm?.value != null) metrics.push(['Error', `${fmt(mm.value)} mm`, `Typical distance from the dot (${fmt(deg?.value, 1)}°)`]);
    if (S.T.metrics.tiles?.accuracy != null) metrics.push(['Tile', pct(S.T.metrics.tiles.accuracy), 'Estimate in the same ninth of the screen as the dot']);
    if (S.T.metrics.direction?.accuracy != null) metrics.push(['Third', pct(S.T.metrics.direction.accuracy), 'Estimate in the same third (left, centre, right) as the dot']);
  } else if (q?.median_error_mm != null) {
    metrics.push(['Rough check', `${q.median_error_mm.toFixed(0)} mm`, 'A quick per-recording fit, not a gaze model']);
  }
  $('#chips').replaceChildren(
    ...chips.map(([text, cls, title]) => el('span', { class: `chip ${cls}`, text, ...(title ? { title } : {}) })),
    ...(metrics.length ? [el('span', { class: 'gap' })] : []),
    ...metrics.map(([name, value, title]) => el('span', { class: 'chip metric', title }, `${name} `, el('b', { text: value }))),
  );
}

function renderFitInfo() {
  const q = S.T.quick;
  const box = $('#fit-info');
  if (hasMetrics()) {
    const M = S.T.metrics;
    const cal = M.model.calibration || {};
    const n = spatial('evaluation', 'frames')?.value;
    const fit = cal.frames ? `calibrated on this person's ${cal.points} calibration dots` : 'not calibrated';
    box.textContent = `${M.model.label}, ${fit}. Scored on ${n != null ? `${n} other frames` : 'the other frames'}.`;
    const noBlaze = M.model.name !== 'blazegaze' && !(S.T.estimators || []).some((e) => e.id.startsWith('blazegaze'));
    if (noBlaze && S.canProcess) box.append(processButton(['blazegaze'], 'Add the BlazeGaze estimate'));
    else if (noBlaze) box.append(' For BlazeGaze, run ', el('code', { text: 'uv run eyegaze blazegaze data/raw' }), '.');
    return;
  }
  box.textContent = q
    ? `Rough check only: a straight-line fit on this recording lands ${q.median_error_mm?.toFixed(0)} mm from the dot. `
      + 'If it follows the dot, the recording is consistent.'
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
    const group = document.createElement('div');
    group.className = 'metric-group';
    const h = document.createElement('h3');
    h.textContent = title;
    const dl = document.createElement('dl');
    for (const n of names) {
      const row = document.createElement('div');
      row.style.display = 'contents';
      row.dataset.name = n;
      const dt = document.createElement('dt');
      dt.textContent = columnLabel(n);
      dt.title = n;
      const dd = document.createElement('dd');
      row.append(dt, dd);
      dl.append(row);
      S.metricCells.set(n, { dd, row, group, find: `${n} ${columnLabel(n)}`.toLowerCase() });
    }
    group.append(h, dl);
    box.append(group);
  }
  applyMetricFilter();
}

function fmtValue(name, v) {
  if (v == null || v === '') return ['—', 'na'];
  if (typeof v === 'boolean') return [v ? '✓ Yes' : '✗ No', COLOURED.has(name) ? (v ? 'yes' : 'no') : ''];
  if (name === 't_ms') return [`${((v - col('t_ms')[0]) / 1000).toFixed(3)} s`, ''];
  return [columnValue(name, v), ''];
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
  const shown = new Set();
  for (const { row, group, find } of S.metricCells.values()) {
    const on = !q || find.includes(q);
    row.style.display = on ? 'contents' : 'none';
    if (on) shown.add(group);
  }
  for (const { group } of S.metricCells.values()) group.classList.toggle('hidden', !shown.has(group));
}

// -- session metrics --------------------------------------------------------------------

const BEHAVIOURAL = [['dwell_target_ms', 'Looking at target', 0, ' ms'], ['prop_target', 'Proportion on target', 2, ''],
  ['latency_ms', 'First look (latency)', 0, ' ms'], ['coverage', 'Usable data', 2, '']];
// The looking measures on each dot (viewer/metrics.py dot_measures): [metric, label, short, digits, unit, help]
const DOT_MEASURES = [
  ['dwell_target_ms', 'Time on the dot', 'On dot', 0, ' ms', 'Time the estimate spent on the dot while it was shown.'],
  ['prop_target', 'Share of time on the dot', 'Share', 2, '', 'Time on the dot ÷ the time the estimate was known.'],
  ['latency_ms', 'Time to initiate', 'To initiate', 0, ' ms',
    'From the dot appearing to the start of the first look at it. Only dots where the gaze started off the dot.'],
  ['longest_look_ms', 'Longest look', 'Longest', 0, ' ms', 'The longest look at the dot while it was shown.'],
  ['look_count', 'Looks per dot', 'Looks', 2, '', 'Separate looks at the dot. Someone following the dots makes 1.'],
  ['mean_look_ms', 'Average look', 'Avg look', 0, ' ms', 'Average length of the looks at the dot.'],
  ['shift_count', 'Shifts per dot', 'Shifts', 2, '',
    'Changes between on and off the dot. Someone following the dots makes 1: onto the new dot.'],
];
const DIR_ROWS = ['left', 'centre', 'right', 'off-screen'];
const DIR_COLS = ['left', 'centre', 'right', 'off-screen', 'no prediction'];
const DIR_SHORT = { 'off-screen': 'off', 'no prediction': 'none' };
// metrics/direction.py TILES: row by row, top-left first
const TILES = ['top', 'middle', 'bottom'].flatMap((r) => ['left', 'centre', 'right'].map((c) => `${r}-${c}`));
const TILE_COLS = [...TILES, 'off-screen', 'no prediction'];
const TILE_SHORT = { ...DIR_SHORT, ...Object.fromEntries(TILES.map((t) => [t, t.split('-').map((w) => w[0].toUpperCase()).join('')])) };

function spatial(scope, metric) {
  return S.T?.metrics?.spatial?.find((r) => r.scope === scope && r.metric === metric) || null;
}

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else n.setAttribute(k, v);
  }
  n.append(...kids.filter((k) => k != null));
  return n;
}

/** A labelled value; `help` is a plain-language explanation shown on hover. */
function stat(label, value, help, cls = '') {
  return [el('dt', { title: help, text: label }), el('dd', { class: cls, title: help, text: value })];
}

function unavailableRow(row) {
  return el('p', { class: 'small muted', text: row ? `Unavailable: ${row.reason}` : 'Unavailable.' });
}

function buildScores() {
  const box = $('#scores');
  const M = S.T.metrics;
  S.blockRows = [];
  S.trialRows = [];
  if (!M?.available) {
    $('#scores-sub').textContent = '';
    box.replaceChildren(el('p', { class: 'muted', text: M?.reason ? `No scores yet. ${cap(M.reason)}.` : 'No scores yet.' }));
    return;
  }
  $('#scores-sub').textContent = `${M.model.label}, compared with the dots on screen`;
  const cards = el('div', { class: 'score-cards' });

  // Accuracy (computer-vision error)
  const acc = el('div', { class: 'card' }, el('h3', { text: 'Error' }));
  const med = spatial('evaluation', 'error_deg_median');
  if (med?.value != null) {
    const dl = el('dl');
    const bx = spatial('evaluation', 'bias_x_px')?.value;
    const by = spatial('evaluation', 'bias_y_px')?.value;
    const cal = spatial('calibration (in-sample fit)', 'error_mm_median')?.value;
    dl.append(
      ...stat('Median error', `${fmt(spatial('evaluation', 'error_mm_median')?.value)} mm (${fmt(med.value, 2)}°)`,
        'Typical distance between the estimate and the dot (half the scored frames are closer than this).'),
      ...stat('Mean error', `${fmt(spatial('evaluation', 'accuracy_deg')?.value, 2)}°`,
        'Average distance between the estimate and the dot, in degrees of visual angle.'),
      ...stat('Sideways bias', bx == null ? '—' : `${fmt(Math.abs(bx))} px ${bx >= 0 ? 'right' : 'left'}`,
        'Average sideways offset: does the estimate always land to one side of the dot?'),
      ...stat('Up/down bias', by == null ? '—' : `${fmt(Math.abs(by))} px ${by >= 0 ? 'low' : 'high'}`,
        'Average vertical offset: does the estimate always land above or below the dot?'),
      ...stat('Jitter', `${fmt(spatial('evaluation', 'precision_rms_s2s_deg')?.value, 2)}°`,
        'How shaky the estimate is from one frame to the next while the eyes hold still.'),
      ...stat('Data loss', pct(spatial('evaluation', 'data_loss')?.value),
        'Scored frames where the estimate was missing (blink, lost face).'),
      ...stat('Frames scored', fmt(spatial('evaluation', 'frames')?.value),
        'Settled dot frames with a face and no blink, outside the calibration dots.'),
    );
    acc.append(dl);
    if (cal != null) acc.append(el('p', { class: 'small muted', text: `On the calibration dots it was fitted to: ${fmt(cal)} mm (not a score).` }));
  } else acc.append(unavailableRow(med));
  cards.append(acc);

  // Direction (left / centre / right agreement)
  const d = M.direction;
  const dir = el('div', { class: 'card' }, el('h3', { text: 'Thirds (left, centre, right)' }));
  if (d?.outcome === 'ok') {
    const dl = el('dl');
    dl.append(
      ...stat('Same third as the dot', pct(d.accuracy), 'Frames where the estimate is in the same third of the screen as the dot (missing estimates count as wrong).'),
      ...stat('…when there is an estimate', pct(d.accuracy_predicted), 'The same, counting only frames that have an estimate.'),
      ...stat('No estimate', pct(d.no_prediction_rate), 'Counted frames with no estimate (blink, lost face).'),
      ...stat('Better than chance (κ)', fmt(d.kappa, 2), "Cohen's kappa: 1 = perfect agreement, 0 = no better than guessing. Psychologists use it to compare two coders."),
    );
    const rows = DIR_ROWS.filter((r) => DIR_COLS.some((c) => d.matrix[r]?.[c]));
    const table = el('table', { class: 'matrix' },
      el('thead', {}, el('tr', {}, el('th', { text: 'dot ↓ · est. →' }), ...DIR_COLS.map((c) => el('th', { title: c, text: DIR_SHORT[c] || c })))),
      el('tbody', {}, ...rows.map((r) => el('tr', {}, el('th', { text: DIR_SHORT[r] || r }),
        ...DIR_COLS.map((c) => el('td', { class: r === c ? 'diag' : '', text: String(d.matrix[r]?.[c] ?? 0) }))))));
    dir.append(dl, el('details', {}, el('summary', { text: 'Frame counts (dot third → estimate third)' }), table));
  } else dir.append(el('p', { class: 'small muted', text: `Not available: ${d?.reason || 'no result'}` }));
  cards.append(dir);
  cards.append(tilesCard(M.tiles));

  // Timing (dot-onset lag)
  const lag = spatial('dot onsets', 'onset_lag_ms');
  const tim = el('div', { class: 'card' }, el('h3', { text: 'Timing' }));
  if (lag?.value != null) {
    const dl = el('dl');
    dl.append(
      ...stat('Onset lag', `${fmt(lag.value)} ms`, 'How long after each dot jumps the estimate gets halfway to the new dot (median over jumps).'),
      ...stat('Spread', `${fmt(spatial('dot onsets', 'onset_lag_iqr_ms')?.value)} ms`, 'The middle half of the per-jump lags spans this much.'),
      ...stat('Jumps timed', `${fmt(spatial('dot onsets', 'onset_jumps_timed')?.value)} of ${spatial('dot onsets', 'onset_jumps_timed')?.n ?? '?'}`,
        'Dot jumps where the arrival could be timed; the others are left out, never guessed.'),
    );
    tim.append(dl, el('p', { class: 'small muted', text: "Includes the person's own reaction time: eyes take about 200–300 ms to move." }));
  } else tim.append(unavailableRow(lag));
  cards.append(tim);

  if (M.dots) cards.append(dotsCard(M.dots));

  // Per block
  const blocks = (M.spatial || []).filter((r) => r.scope.startsWith('block:') && r.metric === 'error_mm_median');
  const blk = el('div', { class: 'card wide' }, el('h3', { text: 'Error in each block' }));
  if (blocks.length) {
    const tbody = el('tbody');
    for (const r of blocks) {
      const name = r.scope.slice(6);
      const scope = r.scope;
      const tr = el('tr', { class: 'link', title: 'Jump to this block' },
        el('th', { text: blockTitle(name), title: name }),
        el('td', { text: fmt(spatial(scope, 'frames')?.value) }),
        el('td', { text: `${fmt(r.value)} mm` }),
        el('td', { text: `${fmt(spatial(scope, 'error_deg_median')?.value, 2)}°` }),
        el('td', { text: pct(spatial(scope, 'data_loss')?.value) }));
      tr.addEventListener('click', () => {
        const ev = S.events.find((e) => e.event === 'block_start' && e.data?.name === name);
        if (ev) { pause(); seekTime(ev.t_ms); }
      });
      S.blockRows.push([name, tr]);
      tbody.append(tr);
    }
    blk.append(el('table', { class: 'grid' },
      el('thead', {}, el('tr', {}, ...['Block', 'Frames', 'Median error', 'In degrees', 'Data loss'].map((h) => el('th', { text: h })))), tbody),
    el('p', { class: 'small muted', text: 'Click a block to jump to it.' }));
  } else blk.append(el('p', { class: 'small muted', text: 'No block has enough counted frames.' }));
  cards.append(blk);

  // Looking-time measures per picture trial (psychology); built-in protocols have none.
  if (M.behavioural.length) {
    const beh = el('div', { class: 'card wide' }, el('h3', { text: 'Looking-time measures (picture trials)' }));
    const tbody = el('tbody');
    for (const t of M.behavioural) {
      const cells = BEHAVIOURAL.map(([metric, , dp, unit]) => {
        const r = t.rows.find((x) => x.metric === metric);
        if (!r) return el('td', { text: '—' });
        if (r.outcome === 'compared') return el('td', { text: `${fmt(r.reference_value, dp)} → ${fmt(r.prediction_value, dp)}${unit}` });
        const short = r.outcome === 'not_compared' ? `${r.reference_outcome} / ${r.prediction_outcome}` : r.outcome.replaceAll('_', ' ');
        return el('td', { class: 'muted', title: r.reason || '', text: short });
      });
      const tr = el('tr', { class: 'link', title: 'Jump to this trial' },
        el('th', { text: `${t.trial} · ${t.condition} · ${t.target || ''}` }), ...cells);
      tr.addEventListener('click', () => { pause(); seekTime(t.t_start_ms); });
      S.trialRows.push([t, tr]);
      tbody.append(tr);
    }
    beh.append(el('table', { class: 'grid' },
      el('thead', {}, el('tr', {}, el('th', { text: 'Trial' }), ...BEHAVIOURAL.map(([, h]) => el('th', { text: h })))), tbody),
    el('p', { class: 'small muted', text: 'Each cell: from the dot → from the estimate. Hover a grey cell to see why it is missing.' }));
    cards.append(beh);
  }

  const help = el('details', { class: 'score-help' }, el('summary', { text: 'Which frames count?' }),
    el('ul', {},
      el('li', { text: 'Only steady frames: the eyes had time to land on the dot, the face was found, no blink, and not one of the '
        + 'calibration dots the estimate was fitted to. The camera image says whether the current frame counts.' }),
      el('li', { text: 'The dot is where the person was asked to look, so the scores measure agreement with that, not proof of where the eyes went.' })));
  box.replaceChildren(cards, help);
}

/** One cell of the per-dot table: the value, its range when uncertain, or the outcome (reason on hover). */
function dotCell(m, digits, unit) {
  if (!m) return el('td', { text: '—' });
  if (m.outcome === 'ok') return el('td', { text: `${fmt(m.value, digits)}${unit}` });
  const d = m.detail || {};
  const range = [d.earliest_ms ?? d.if_missing_off_target, d.certain_ms ?? d.if_missing_on_target];
  const text = m.outcome === 'uncertain' && range.every((v) => v != null)
    ? `${fmt(Math.min(...range), digits)}–${fmt(Math.max(...range), digits)}${unit}`
    : m.outcome.replaceAll('_', ' ');
  return el('td', { class: 'muted', title: m.reason || m.outcome, text });
}

/** Looking measures on every recording: each dot (not the calibration dots) is a trial. */
function dotsCard(D) {
  const card = el('div', { class: 'card wide' }, el('h3', { text: 'Looking measures on each dot' }));
  if (!D.dots) {
    card.append(el('p', { class: 'small muted', text: 'No dots outside the calibration dots in this recording.' }));
    return card;
  }
  const dl = el('dl');
  for (const [metric, label, , digits, unit, help] of DOT_MEASURES) {
    const s = D.summary[metric] || {};
    const other = Object.entries(s.outcomes || {}).filter(([o]) => o !== 'ok').map(([o, n]) => `${n} ${o.replaceAll('_', ' ')}`);
    const value = s.mean == null ? '—' : `${fmt(s.mean, digits)}${unit}`;
    dl.append(...stat(label, `${value} (${s.n ?? 0} of ${D.dots})`,
      `${help} Average over the ${s.n ?? 0} of ${D.dots} dots with a value${other.length ? `; ${other.join(', ')}` : ''}.`));
  }
  const tbody = el('tbody');
  const seen = {};
  for (const t of D.trials) {
    seen[t.block_name] = (seen[t.block_name] || 0) + 1;
    const tr = el('tr', { class: 'link', title: 'Jump to this dot' },
      el('th', { text: `${blockTitle(t.block_name)} · ${seen[t.block_name]}`, title: t.trial }),
      ...DOT_MEASURES.map(([metric, , , digits, unit]) => dotCell(t.measures[metric], digits, unit)));
    tr.addEventListener('click', () => { pause(); seekTime(t.t_start_ms); });
    S.trialRows.push([t, tr]);
    tbody.append(tr);
  }
  card.append(dl,
    el('p', { class: 'small muted', text: `Each dot is a trial, from when it appears until the next dot (the calibration dots `
      + `are left out). On the dot = the estimate within ${fmt(D.radius_deg, 0)}° of its centre (${fmt(D.radius_mm, 0)} mm at `
      + `${fmt(D.distance_mm / 10, 0)} cm); a look needs ${fmt(D.min_look_ms, 0)} ms on it, and a shorter glance away does not `
      + 'end it. The dot only says where to look, so these describe the estimate: someone following the dots gives about one '
      + 'look and one shift per dot.' }),
    el('details', {}, el('summary', { text: `Each dot (${D.dots})` }),
      el('table', { class: 'grid' },
        el('thead', {}, el('tr', {}, el('th', { text: 'Dot' }), ...DOT_MEASURES.map(([, label, short]) => el('th', { title: label, text: short })))),
        tbody),
      el('p', { class: 'small muted', text: 'Click a dot to jump to it. A range means missing data leaves the value open; hover a grey cell for why.' })));
  return card;
}

/** The 3 × 3 tile version of the direction metric: which ninth of the screen holds the dot's centre vs the estimate. */
function tilesCard(tg) {
  const card = el('div', { class: 'card' }, el('h3', { text: 'Tiles (3 × 3)' }));
  if (tg?.outcome !== 'ok') {
    card.append(el('p', { class: 'small muted', text: tg ? `Not available: ${tg.reason}`
      : 'Not available: restart the app and reload.' }));
    return card;
  }
  const dl = el('dl');
  dl.append(
    ...stat('Same tile as the dot', pct(tg.accuracy), "Frames where the estimate is in the same tile as the dot's centre (missing estimates count as wrong)."),
    ...stat('…when there is an estimate', pct(tg.accuracy_predicted), 'The same, counting only frames that have an estimate.'),
    ...stat('No estimate', pct(tg.no_prediction_rate), 'Counted frames with no estimate (blink, lost face).'),
    ...stat('Better than chance (κ)', fmt(tg.kappa, 2), "Cohen's kappa over the 9 tiles and off screen: 1 = perfect, 0 = no better than guessing."),
  );
  const cells = TILES.map((t) => {
    const row = tg.matrix[t] || {};
    const n = Object.values(row).reduce((a, b) => a + b, 0);
    if (!n) return el('div', { class: 'tile empty', title: `${t}: no scored dot in this tile` }, el('b', { text: '—' }));
    const r = tg.recall[t] ?? 0;
    const miss = Object.entries(row).filter(([p, c]) => p !== t && c > 0).sort((a, b) => b[1] - a[1])[0];
    const title = `dot in ${t}: ${n} frames, estimate in the same tile ${pct(r)}`
      + (miss ? `; most often instead: ${miss[0]} (${miss[1]})` : '');
    return el('div', { class: 'tile', title, style: `background: color-mix(in srgb, var(--ok) ${Math.round(8 + 40 * r)}%, var(--surface))` },
      el('b', { text: pct(r) }), el('span', { text: `${n} frames` }));
  });
  const rows = TILE_COLS.slice(0, -1).filter((r) => TILE_COLS.some((c) => tg.matrix[r]?.[c]));
  const table = el('table', { class: 'matrix' },
    el('thead', {}, el('tr', {}, el('th', { text: 'dot ↓ · est. →' }), ...TILE_COLS.map((c) => el('th', { title: c, text: TILE_SHORT[c] })))),
    el('tbody', {}, ...rows.map((r) => el('tr', {}, el('th', { title: r, text: TILE_SHORT[r] }),
      ...TILE_COLS.map((c) => el('td', { class: r === c ? 'diag' : '', text: String(tg.matrix[r]?.[c] ?? 0) }))))));
  card.append(dl, el('div', { class: 'tilegrid', title: 'Each tile: how often the estimate landed in the tile that held the dot' }, ...cells),
    el('p', { class: 'small muted', text: 'Each tile: how often the estimate landed in it when the dot was there. Dots near a dashed line flip tile with a few mm of error.' }),
    el('details', {}, el('summary', { text: 'Frame counts (dot tile → estimate tile)' }), table));
  return card;
}

function renderScoresCursor() {
  const name = val('block_name');
  for (const [n, tr] of S.blockRows) tr.classList.toggle('current', n === name);
  const t = val('t_ms');
  for (const [trial, tr] of S.trialRows) tr.classList.toggle('current', t >= trial.t_start_ms && t < trial.t_end_ms);
}

// -- events -----------------------------------------------------------------------------

function buildEvents() {
  const t0 = col('t_ms')[0];
  const types = [...new Set(S.events.map((e) => e.event))].sort();
  const filt = $('#event-filter');
  filt.replaceChildren(new Option('All events', ''), ...types.map((t) => new Option(eventName(t), t)));
  const list = $('#events');
  S.eventEls = S.events.map((e) => {
    const li = document.createElement('li');
    li.dataset.event = e.event;
    li.title = e.event;
    const t = document.createElement('span');
    t.className = 't';
    t.textContent = ((e.t_ms - t0) / 1000).toFixed(3);
    const body = document.createElement('span');
    body.innerHTML = '';
    const [what, detail] = eventText(e);
    body.append(document.createTextNode(`${what} `));
    const d = document.createElement('span');
    d.className = 'd';
    d.textContent = detail;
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
  const starts = S.events.filter((e) => e.event === 'block_start' && e.data?.type !== 'sync_flash');
  sel.replaceChildren(new Option('—', ''), ...starts.map((e) => new Option(blockTitle(e.data?.name || e.data?.type), String(e.t_ms))));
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

function showTab(name) {
  if (!['scores', 'plots', 'frame', 'events'].includes(name)) name = 'scores';
  S.tab = name;
  localStorage.setItem('eyegaze-viewer-tab', name);
  for (const t of ['scores', 'plots', 'frame', 'events']) {
    const on = t === name;
    const b = $(`#tab-btn-${t}`);
    b.setAttribute('aria-selected', String(on));
    b.tabIndex = on ? 0 : -1;
    $(`#tab-${t}`).classList.toggle('hidden', !on);
  }
  if (S.T) setRow(S.i, { force: true });
  if (S.T && name === 'events') renderEventsCursor(true);
}

/** Previous / next recording in the picker (newest first). */
function renderRecNav() {
  const sel = $('#session-select');
  $('#rec-prev').disabled = sel.selectedIndex >= sel.options.length - 1;
  $('#rec-next').disabled = sel.selectedIndex <= 0;
}

function stepRecording(dir) {
  const sel = $('#session-select');
  const k = sel.selectedIndex - dir;
  if (k < 0 || k >= sel.options.length) return;
  sel.selectedIndex = k;
  loadSession(sel.value);
}

function wireControls() {
  S.seek = new SeekBar($('#seek'), $('#seek-tip'), { onSeek: seekTime });
  for (const t of ['scores', 'plots', 'frame', 'events']) $(`#tab-btn-${t}`).addEventListener('click', () => showTab(t));
  showTab(S.tab);
  $('#rec-prev').addEventListener('click', () => stepRecording(-1));
  $('#rec-next').addEventListener('click', () => stepRecording(1));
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
  for (const p of ['#p-x', '#p-y', '#p-head', '#p-iris', '#p-err']) {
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

// ---------------------------------------------------------------------------------------
// Annotate from the viewer (inside the app, `uv run eyegaze`): the server runs `eyegaze annotate`
// and BlazeGaze in the background (collect/jobs.py); this polls its progress.

function processButton(steps, label) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'primary process-btn';
  b.textContent = label;
  b.disabled = S.job?.state === 'running';
  b.addEventListener('click', () => startProcess(steps));
  return b;
}

async function startProcess(steps) {
  document.querySelectorAll('.process-btn').forEach((b) => { b.disabled = true; });
  const r = await fetch(`/api/process/${encodeURIComponent(S.sid)}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ steps }) });
  if (!r.ok) {
    const detail = await r.json().then((j) => j.detail).catch(() => r.statusText);
    renderProcess({ state: 'error', session_id: S.sid, steps: [], elapsed_s: 0,
      error: typeof detail === 'string' ? detail : JSON.stringify(detail) });
    return;
  }
  S.rate = null;
  renderProcess(await r.json());
  pollProcess(true);
}

/** Poll the job while it runs; when the one for this session finishes, reload it on the same frame. */
async function pollProcess(watching = false) {
  clearTimeout(S.pollTimer);
  let job;
  try {
    job = await getJSON('/api/process');
  } catch {
    S.pollTimer = setTimeout(() => pollProcess(watching), 2000);
    return;
  }
  if (job.state === 'idle') return;
  const wasRunning = watching || S.job?.state === 'running';
  if (job.state === 'running' || wasRunning) renderProcess(job);
  if (job.state === 'running') {
    S.pollTimer = setTimeout(() => pollProcess(true), 400);
    return;
  }
  if (!wasRunning) return; // an old finished job: nothing to show
  const opt = [...$('#session-select').options].find((o) => o.value === job.session_id);
  const rec = S.sessions?.find((x) => x.session_id === job.session_id);
  if (job.state === 'done' && opt && rec && job.steps.some((s) => s.name === 'annotate' && s.status === 'done')) {
    rec.annotated = true;
    opt.textContent = optionText(rec);
    renderRecordings();
  }
  if (job.state === 'done' && job.session_id === S.sid) {
    if (job.steps.some((s) => s.name === 'blazegaze' && s.status === 'done')) S.estimator = null; // show the new default
    await loadSession(S.sid, val('frame_idx'));
  }
  if (job.state === 'done' && job.steps.every((s) => s.status === 'done')) {
    setTimeout(() => { if (S.job === job) $('#process').classList.add('hidden'); }, 8000);
  }
}

function fmtSeconds(s) {
  if (s == null) return '';
  return s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${String(Math.round(s % 60)).padStart(2, '0')} s`;
}

/** Seconds left in the running step, from its progress rate seen by this page. */
function secondsLeft(step, k) {
  const now = performance.now();
  if (!step.total || !step.done) return null;
  if (!S.rate || S.rate.k !== k || step.done < S.rate.done0) S.rate = { k, done0: step.done, t0: now };
  const per = (now - S.rate.t0) / 1000 / Math.max(step.done - S.rate.done0, 1e-9);
  return step.done - S.rate.done0 >= 10 ? (step.total - step.done) * per : null;
}

function renderProcess(job) {
  S.job = job;
  const box = $('#process');
  const who = (job.session_id || '').split('_')[0];
  const title = { running: `Annotating ${who}…`, done: `${who}: done in ${fmtSeconds(job.elapsed_s)}`,
    error: `${who}: could not finish` }[job.state] || '';
  const head = document.createElement('div');
  head.className = 'process-head';
  const h = document.createElement('strong');
  h.textContent = title;
  head.append(h);
  if (job.state === 'running') {
    const t = document.createElement('span');
    t.className = 'muted';
    t.textContent = ` ${fmtSeconds(job.elapsed_s)} · you can keep using the viewer`;
    head.append(t);
  } else {
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'ghost process-close';
    close.setAttribute('aria-label', 'Close');
    close.textContent = '×';
    close.addEventListener('click', () => box.classList.add('hidden'));
    head.append(close);
  }
  const rows = job.steps.map((step, k) => {
    const row = document.createElement('div');
    row.className = `process-step ${step.status.replace(' ', '-')}`;
    const name = document.createElement('span');
    name.className = 'process-name';
    name.textContent = `${k + 1}. ${step.label}`;
    const bar = document.createElement('div');
    bar.className = 'process-bar';
    const pct = step.status === 'done' ? 100 : ['skipped', 'not run'].includes(step.status) ? 0
      : step.total ? Math.min(100, (100 * step.done) / step.total) : 0;
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-label', step.label);
    bar.setAttribute('aria-valuemin', '0');
    bar.setAttribute('aria-valuemax', '100');
    bar.setAttribute('aria-valuenow', String(Math.round(pct)));
    const fill = document.createElement('span');
    fill.style.width = `${pct}%`;
    bar.append(fill);
    const what = document.createElement('span');
    what.className = 'process-what';
    if (step.status === 'running' && step.total) {
      const left = secondsLeft(step, k);
      what.textContent = (step.name === 'annotate' ? `${step.done} / ${step.total} frames · ` : '')
        + `${Math.round(pct)} %${left != null ? ` · about ${fmtSeconds(left)} left` : ''}`;
    } else if (step.status === 'running') {
      what.textContent = 'starting…';
    } else if (step.status === 'pending') {
      what.textContent = 'waiting';
    } else {
      what.textContent = `${{ done: '✓', skipped: 'Skipped:', error: '✗' }[step.status] || ''} ${step.note}`.trim();
    }
    row.append(name, bar, what);
    return row;
  });
  box.replaceChildren(head, ...rows);
  if (job.state === 'error' && job.error && !job.steps.length) {
    const p = document.createElement('p');
    p.className = 'process-error';
    p.textContent = job.error;
    box.append(p);
  }
  box.classList.remove('hidden');
  document.querySelectorAll('.process-btn').forEach((b) => { b.disabled = job.state === 'running'; });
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
