// Front page: a few numbers about the recordings, the three steps (record, viewer, results) with what
// each holds right now, and the Real-Time Estimator and whether it can run. The list of every
// recording is on the Viewer page.
// Soft dots drift behind the page (dots.js) and the drawing's eye follows the cursor (eye.js).
// Read-only: it never starts the camera.

import { api } from './api.js';
import { driftDots } from './dots.js';
import { animateEye } from './eye.js';
import { $, el, median } from './util.js';

function fmtDate(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

const viewerUrl = (r, extra = '') => `/viewer/?session=${encodeURIComponent(r.session_id)}${extra}`;

/** A section's headline: an optional big number, a few words, and an optional quieter line. */
function stat(big, words, sub) {
  const out = [];
  if (big != null) out.push(el('span', { class: 'big', text: String(big) }), ' ');
  out.push(el('b', { text: words }));
  if (sub) out.push(el('span', { class: 'sub', text: sub }));
  return out;
}

/** The numbers under the headline; each takes one of the drawing's colours. */
const FACT_COLOURS = [['--coral-ink', '--coral'], ['--mint-ink', '--mint']];

function renderFacts(rows) {
  const box = $('#hero-facts');
  box.classList.toggle('hidden', !rows.length);
  if (!rows.length) return;
  const minutes = rows.reduce((t, r) => t + (r.duration_s || 0), 0) / 60;
  const frames = rows.reduce((t, r) => t + (r.frames || 0), 0);
  const facts = [
    [minutes < 10 ? minutes.toFixed(1) : Math.round(minutes), 'minutes of video'],
    [frames.toLocaleString(), 'frames'],
  ];
  box.replaceChildren(...facts.map(([n, words], i) => el('div', { style: `--ink-c: var(${FACT_COLOURS[i][0]}); --dot-c: var(${FACT_COLOURS[i][1]})` },
    el('dt', { text: words }), el('dd', { text: String(n) }))));
}

/** What each step holds now, and the most useful next button for the viewer. */
function renderSections(rows) {
  const n = rows.length;
  const todo = rows.filter((r) => !r.annotated && r.status !== 'recording');
  const last = rows[0];
  $('#stat-record').replaceChildren(...(n ? stat(null, `Latest: ${last.participant}`,
    `${fmtDate(last.created_at)}, ${Math.round(last.duration_s || 0)} s`) : stat(null, 'Nothing recorded yet')));
  $('#stat-viewer').replaceChildren(...(!n ? stat(null, 'Nothing to view yet')
    : todo.length ? stat(todo.length, `${todo.length === 1 ? 'recording needs' : 'recordings need'} annotating`)
      : stat(null, 'Every recording is annotated')));
  const acts = [];
  if (todo.length) acts.push(el('a', { class: 'button primary', href: viewerUrl(todo[0], '&annotate=1'), text: `Annotate ${todo[0].participant}` }));
  if (n) acts.push(el('a', { class: `button${todo.length ? '' : ' primary'}`, href: viewerUrl(rows[0]), text: 'Open the latest' }));
  else acts.push(el('a', { class: 'button', href: '/viewer/', text: 'Open the viewer' }));
  $('#viewer-actions').replaceChildren(...acts);
}

/** The headline of the results page: BlazeGaze vs landmark_ridge, median error over shared recordings,
 *  as two bars (the smaller error in the step's colour). */
async function renderResultsStat() {
  const box = $('#stat-results');
  let data;
  try {
    data = await api('/api/view/compare');
  } catch {
    box.textContent = '';
    return;
  }
  const [a, b] = ['blazegaze_offset', 'landmark_ridge'].map((id) => data.estimators.find((e) => e.id === id));
  const val = (r, id) => (r.results?.[id]?.available ? r.results[id].values.error_mm ?? null : null);
  const both = data.sessions.filter((r) => a && b && val(r, a.id) != null && val(r, b.id) != null);
  const scored = data.sessions.filter((r) => r.results).length;
  $('#results-action').classList.toggle('primary', scored > 0);
  if (!both.length) {
    box.replaceChildren(...stat(null, scored ? `${plural(scored, 'recording')} scored` : 'Nothing scored yet'));
    return;
  }
  const mm = [a, b].map((e) => median(both.map((r) => val(r, e.id))));
  const top = Math.max(...mm) * 1.25 || 1;
  const bars = [a, b].flatMap((e, k) => {
    const best = mm[k] <= mm[1 - k] ? ' lower' : '';
    return [el('span', { class: 'bar-label', text: e.short }),
      el('span', { class: `bar-value${best}`, text: `${mm[k].toFixed(0)} mm` }),
      el('span', { class: `bar${best}`, 'aria-hidden': 'true' }, el('i', { style: `width: ${((100 * mm[k]) / top).toFixed(1)}%` }))];
  });
  box.replaceChildren(el('div', { class: 'bars' }, ...bars),
    el('span', { class: 'sub', text: `Typical error over ${plural(both.length, 'recording')}` }));
}

/** The Real-Time Estimator band: whether it can run now. State from /api/estimator →
 *  [headline, quieter line]; null = the server's reason. */
const ESTIMATOR_STAT = {
  ready: ['Ready', null],
  busy: ['Waiting for the recording', null],
  unavailable: ['Not available on this computer', null],
};

async function renderEstimatorStat() {
  let s;
  try {
    s = await api('/api/estimator');
  } catch {
    return;
  }
  const [words, sub] = ESTIMATOR_STAT[s.state] ?? [s.state, null];
  $('#estimator-action').classList.toggle('primary', s.state === 'ready');
  $('#stat-estimator').replaceChildren(...stat(null, words, sub ?? s.error));
}

async function load() {
  try {
    const [info, rows] = await Promise.all([api('/api/info'), api('/api/view/sessions')]);
    $('#home-error').textContent = '';
    const live = $('#live-banner');
    live.classList.toggle('hidden', !info.open_sessions.length);
    live.textContent = info.open_sessions.length
      ? 'A recording is in progress in another tab. Opening big recordings now can make it drop frames.' : '';
    renderFacts(rows);
    renderSections(rows);
    renderResultsStat();
    renderEstimatorStat();
  } catch (err) {
    $('#home-error').textContent = `Can't reach the Eye-Gaze server (${err.message}). Start it with: uv run eyegaze`;
  }
}

/** The project film plays on a loop by itself, muted (browsers only start muted video; the controls
 *  unmute it). Only the visitor stops it: a pause stays paused, and a seek pauses at the new spot
 *  until Play. With reduced motion it waits for Play, then loops the same way. */
function loopFilm(video) {
  let restarting = false; // the seek back to the start is ours, not the visitor's
  video.addEventListener('ended', () => { restarting = true; video.play().catch(() => {}); });
  video.addEventListener('seeking', () => { if (!restarting) video.pause(); });
  video.addEventListener('seeked', () => { restarting = false; });
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) video.play().catch(() => {});
}

driftDots();
animateEye($('#hero-eye'));
loopFilm($('.film video'));
load();
// Coming back with the browser's Back button can show a cached page: refresh the cards.
window.addEventListener('pageshow', (e) => { if (e.persisted) load(); });
// Coming back to this tab (a recording may have started or finished since): check again.
window.addEventListener('focus', renderEstimatorStat);
