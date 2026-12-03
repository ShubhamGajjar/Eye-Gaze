// Home page: entry points to the recorder (/record), the viewer (/viewer/) and the results
// comparison (/results), plus the
// list of recordings in the data folder. Read-only: it never starts the camera.

import { api } from './api.js';
import { $, el } from './util.js';

const STATUS = {
  complete: ['Complete', 'ok'],
  aborted: ['Ended early', 'warn'],
  recording: ['Recording…', 'live'],
};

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

function checks(r) {
  if (r.valid === false) return ['Errors', 'bad'];
  if (r.valid === true) return r.warnings ? [`Passed · ${r.warnings} warning${r.warnings > 1 ? 's' : ''}`, 'warn'] : ['Passed', 'ok'];
  return ['Not run', ''];
}

function badge(text, tone) {
  return el('span', { class: `badge ${tone}`, text });
}

function renderProtocols(protocols) {
  $('#protocol-list').replaceChildren(...protocols.map((p) => el('li', {},
    el('a', { href: `/record?protocol=${encodeURIComponent(p.name)}` },
      el('span', { class: 'proto-name', text: p.name }),
      el('span', { class: 'muted small', text: `~${p.estimated_minutes} min · ${p.profile}` })),
  )));
}

function renderSessions(rows, info) {
  const n = rows.length;
  const annotated = rows.filter((r) => r.annotated).length;
  $('#view-count').textContent = n ? `${n} recording${n > 1 ? 's' : ''} · ${annotated} annotated` : 'No recordings yet';
  $('#results-count').textContent = annotated ? `${annotated} recording${annotated > 1 ? 's' : ''} to compare` : 'Nothing scored yet';
  $('#empty').classList.toggle('hidden', n > 0);
  const latest = $('#latest');
  latest.classList.toggle('hidden', !n);
  if (n) {
    const r = rows[0];
    latest.replaceChildren(
      el('span', {}, el('span', { class: 'latest-label', text: 'Latest' }),
        el('strong', { text: r.participant }), ` · ${r.protocol} · ${fmtDate(r.created_at)}`),
      el('a', { class: 'button small-btn', href: `/viewer/?session=${encodeURIComponent(r.session_id)}`, text: 'Open latest' }),
    );
  }
  $('#session-rows').replaceChildren(...rows.map((r) => {
    const href = `/viewer/?session=${encodeURIComponent(r.session_id)}`;
    const [st, stTone] = STATUS[r.status] || [r.status, ''];
    const [ck, ckTone] = checks(r);
    return el('tr', {},
      el('th', { scope: 'row' }, el('a', { href, text: r.participant, title: r.session_id })),
      el('td', { text: fmtDate(r.created_at) }),
      el('td', { text: r.protocol }),
      el('td', { class: 'num', text: fmtDuration(r.duration_s) }),
      el('td', { class: 'num', text: r.frames.toLocaleString() }),
      el('td', {}, badge(st, stTone)),
      el('td', {}, badge(ck, ckTone)),
      el('td', { text: r.annotated ? 'Yes' : '—' }),
      el('td', {}, el('a', { class: 'button small-btn', href, text: 'View' })),
    );
  }));

  const todo = rows.filter((r) => !r.annotated && r.status !== 'recording').length;
  const hint = $('#annotate-hint');
  hint.classList.toggle('hidden', !todo);
  if (todo) {
    hint.replaceChildren(
      el('span', { text: `${todo} recording${todo > 1 ? 's are' : ' is'} not annotated yet. Eye landmarks, the gaze arrow and the estimated-gaze dot appear in the viewer after annotating: open the recording and press Annotate, or run ` }),
      el('code', { text: `uv run eyegaze annotate "${info.data_dir}/raw"` }),
    );
  }
}

async function load() {
  try {
    const [info, protocols, rows] = await Promise.all([
      api('/api/info'), api('/api/protocols'), api('/api/view/sessions'),
    ]);
    $('#home-error').textContent = '';
    $('#version').textContent = `v${info.pogbench_version}`;
    $('#data-dir').textContent = `Saved in ${info.data_dir}`;
    const live = $('#live-banner');
    live.classList.toggle('hidden', !info.open_sessions.length);
    live.textContent = info.open_sessions.length
      ? `A recording is in progress (${info.open_sessions.join(', ')}). Avoid heavy viewing until it finishes.`
      : '';
    $('#status').textContent = info.missing_assets.length
      ? 'Face tracker: downloads on first use (needs internet once) — or run `uv run eyegaze fetch-assets` to work offline.'
      : `Face tracker cached for offline use · ${info.server_os}`;
    renderProtocols(protocols);
    renderSessions(rows, info);
  } catch (err) {
    $('#home-error').textContent = `Cannot reach the eyegaze server: ${err.message}`;
  }
}

load();
// Coming back with the browser's Back button can show a cached page: refresh the list.
window.addEventListener('pageshow', (e) => { if (e.persisted) load(); });
