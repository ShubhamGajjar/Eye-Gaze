// Front page: the three sections (record, viewer, results) with what each holds right now, and
// every recording with its next step. Read-only: it never starts the camera.

import { api } from './api.js';
import { $, el, median } from './util.js';

function fmtDuration(s) {
  if (s == null) return '—';
  if (s < 90) return `${Math.round(s)} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${String(Math.round(s - m * 60)).padStart(2, '0')} s`;
}

function fmtDate(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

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
  const view = `/viewer/?session=${encodeURIComponent(r.session_id)}`;
  if (r.status === 'recording') return el('span', { class: 'muted small', text: 'In progress' });
  if (!r.annotated) {
    return el('a', { class: 'button primary small-btn', href: `${view}&annotate=1`,
      title: 'Find the face and eyes in every frame, then estimate where the person looked', text: 'Annotate' });
  }
  return el('a', { class: 'button small-btn', href: view, text: 'Open' });
}

const viewerUrl = (r, extra = '') => `/viewer/?session=${encodeURIComponent(r.session_id)}${extra}`;

/** What each section holds now, and the most useful next button for the viewer. */
function renderSections(rows) {
  const n = rows.length;
  const todo = rows.filter((r) => !r.annotated && r.status !== 'recording');
  $('#stat-record').textContent = n ? `${plural(n, 'recording')}, latest ${fmtDate(rows[0].created_at)}` : 'Nothing recorded yet';
  $('#stat-viewer').textContent = !n ? 'Nothing to view yet'
    : todo.length ? `${todo.length} ${todo.length === 1 ? 'recording needs' : 'recordings need'} annotating` : 'Every recording is annotated';
  const acts = [];
  if (todo.length) acts.push(el('a', { class: 'button primary', href: viewerUrl(todo[0], '&annotate=1'), text: `Annotate ${todo[0].participant}` }));
  if (n) acts.push(el('a', { class: `button${todo.length ? '' : ' primary'}`, href: viewerUrl(rows[0]), text: 'Open the latest' }));
  else acts.push(el('a', { class: 'button primary', href: '/viewer/', text: 'Open the viewer' }));
  $('#viewer-actions').replaceChildren(...acts);
}

/** The headline of the results page: BlazeGaze vs the baseline, median error over shared recordings. */
async function renderResultsStat() {
  const box = $('#stat-results');
  try {
    const data = await api('/api/view/compare');
    const [a, b] = ['blazegaze_offset', 'landmark_ridge'].map((id) => data.estimators.find((e) => e.id === id));
    const val = (r, id) => (r.results?.[id]?.available ? r.results[id].values.error_mm ?? null : null);
    const both = data.sessions.filter((r) => a && b && val(r, a.id) != null && val(r, b.id) != null);
    const scored = data.sessions.filter((r) => r.results).length;
    if (!both.length) {
      box.textContent = scored ? `${plural(scored, 'recording')} scored` : 'Nothing scored yet';
      return;
    }
    const mm = (id) => `${median(both.map((r) => val(r, id))).toFixed(0)} mm`;
    box.replaceChildren(`${a.short} ${mm(a.id)}, ${b.short} ${mm(b.id)}`,
      el('span', { class: 'flow-stat-note', text: ` typical error over ${plural(both.length, 'recording')}` }));
  } catch {
    box.textContent = '';
  }
}

function renderSessions(rows) {
  const n = rows.length;
  const todo = rows.filter((r) => !r.annotated && r.status !== 'recording').length;
  const bad = rows.filter((r) => r.valid === false).length;
  const parts = [];
  if (todo) parts.push(`${todo} still ${todo === 1 ? 'needs' : 'need'} annotating`);
  if (bad) parts.push(`${bad} with problems`);
  $('#summary').textContent = parts.join(', ');
  $('#empty').classList.toggle('hidden', n > 0);
  $('#table').classList.toggle('hidden', !n);
  $('#session-rows').replaceChildren(...rows.map((r) => el('tr', {},
    el('th', { scope: 'row' }, el('span', { class: 'who' },
      el('a', { href: viewerUrl(r), title: r.session_id, text: r.participant }),
      el('small', { text: r.protocol }))),
    el('td', { text: fmtDate(r.created_at) }),
    el('td', { class: 'num', text: fmtDuration(r.duration_s) }),
    el('td', {}, el('span', { class: 'status' }, ...statusBadges(r))),
    el('td', {}, nextStep(r)),
  )));
}

async function load() {
  try {
    const [info, rows] = await Promise.all([api('/api/info'), api('/api/view/sessions')]);
    $('#home-error').textContent = '';
    $('#data-dir').textContent = `Recordings are saved in ${info.data_dir}`;
    const live = $('#live-banner');
    live.classList.toggle('hidden', !info.open_sessions.length);
    live.textContent = info.open_sessions.length
      ? 'A recording is in progress in another tab. Opening big recordings now can make it drop frames.' : '';
    const assets = $('#assets-note');
    assets.classList.toggle('hidden', !info.missing_assets.length);
    if (info.missing_assets.length) {
      assets.replaceChildren('The face tracker downloads the first time you record, so that needs internet once. To work offline from the start, run ',
        el('code', { text: 'uv run eyegaze fetch-assets' }), '.');
    }
    renderSections(rows);
    renderSessions(rows);
    renderResultsStat();
  } catch (err) {
    $('#home-error').textContent = `Can't reach the Eye-Gaze server (${err.message}). Start it with: uv run eyegaze`;
  }
}

load();
// Coming back with the browser's Back button can show a cached page: refresh the list.
window.addEventListener('pageshow', (e) => { if (e.persisted) load(); });
