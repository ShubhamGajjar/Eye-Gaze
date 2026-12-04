// Results page: every annotated recording scored with every gaze estimate (GET /api/view/compare),
// two estimates side by side on one measure (headline numbers + a dumbbell chart, one row per
// recording), then tables of everything. The numbers come from viewer/metrics.py, which runs the
// pipeline's own metric code; this page only takes medians across recordings and differences.

import { api } from './api.js';
import { $, el, median, params } from './util.js';

const SVG = 'http://www.w3.org/2000/svg';
const S = { data: null, a: 'blazegaze_offset', b: 'landmark_ridge', metric: 'error_mm', resizeQueued: false };

// -- small helpers ------------------------------------------------------------------------

const metricById = (id) => S.data.metrics.find((m) => m.id === id);
const estById = (id) => S.data.estimators.find((e) => e.id === id);
const scored = () => S.data.sessions.filter((r) => r.results);

function value(row, est, metricId) {
  const r = row.results?.[est];
  return r?.available ? (r.values[metricId] ?? null) : null;
}

function unavailableReason(row, est) {
  const r = row.results?.[est];
  return r && !r.available ? r.reason : '';
}

/** A value in display units: "13.2 mm", "1.15°", "91 %", "0.89". */
function fmt(m, v) {
  if (v == null) return '—';
  const s = (m.pct ? v * 100 : v).toFixed(m.digits);
  if (!m.unit) return s;
  return m.unit === '°' ? `${s}°` : `${s} ${m.unit}`;
}

function unitWord(m) {
  if (m.pct) return ' pts';
  if (m.unit === '°') return '°';
  return m.unit ? ` ${m.unit}` : '';
}

const isBetter = (m, a, b) => (m.better === 'lower' ? a < b : a > b);

/** "27.3 mm better" / "4.1 mm worse" / "same", for a against b. */
function diffText(m, a, b) {
  const d = (m.pct ? 100 : 1) * (a - b);
  const mag = Math.abs(d).toFixed(m.digits);
  if (Number(mag) === 0) return 'same';
  return `${mag}${unitWord(m)} ${isBetter(m, a, b) ? 'better' : 'worse'}`;
}

function fmtDate(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

const viewerUrl = (sid, est) => `/viewer/?session=${encodeURIComponent(sid)}&estimator=${encodeURIComponent(est)}`;

function svg(tag, attrs = {}, text) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  return n;
}

/** Round axis ticks covering [lo, hi]: steps of 1, 2, 2.5 or 5 × 10^k. */
function niceTicks(lo, hi, n) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
  const out = [];
  for (let t = Math.floor(lo / step + 1e-9) * step; t < hi + step - 1e-9; t += step) out.push(Number(t.toFixed(10)));
  return out;
}

// -- controls ---------------------------------------------------------------------------

function fillControls() {
  const opts = (sel, items, label) => sel.replaceChildren(...items.map((x) => new Option(label(x), x.id)));
  opts($('#est-a'), S.data.estimators, (e) => e.short);
  opts($('#est-b'), S.data.estimators, (e) => e.short);
  opts($('#metric'), S.data.metrics, (m) => m.label);
  const ids = S.data.estimators.map((e) => e.id);
  if (!ids.includes(S.a)) S.a = ids[0];
  if (!ids.includes(S.b) || S.b === S.a) S.b = ids.find((i) => i !== S.a) || S.a;
  if (!metricById(S.metric)) S.metric = S.data.metrics[0].id;
  $('#est-a').value = S.a;
  $('#est-b').value = S.b;
  $('#metric').value = S.metric;
}

function onControl(e) {
  const before = { a: S.a, b: S.b };
  if (e.target.id === 'est-a') S.a = e.target.value;
  if (e.target.id === 'est-b') S.b = e.target.value;
  if (e.target.id === 'metric') S.metric = e.target.value;
  if (S.a === S.b) { // comparing an estimate with itself says nothing: swap the other side
    if (e.target.id === 'est-a') S.b = before.a;
    else S.a = before.b;
    $('#est-a').value = S.a;
    $('#est-b').value = S.b;
  }
  const q = new URLSearchParams({ a: S.a, b: S.b, metric: S.metric });
  history.replaceState(null, '', `?${q}`);
  render();
}

// -- headline numbers -----------------------------------------------------------------------

function kpi(label, keyClass, valueText, note) {
  return el('div', { class: 'kpi' },
    el('span', { class: 'kpi-label' }, ...(keyClass ? [el('i', { class: `key ${keyClass}`, 'aria-hidden': 'true' })] : []), label),
    el('span', { class: 'kpi-value', text: valueText }),
    el('span', { class: 'kpi-note', text: note }));
}

function renderKpis(m, pairs) {
  const both = pairs.filter((p) => p.a != null && p.b != null);
  const ea = estById(S.a);
  const eb = estById(S.b);
  if (!both.length) {
    $('#kpis').replaceChildren(el('p', { class: 'muted', text: `No recording has both ${ea.short} and ${eb.short} yet.` }));
    return;
  }
  const wins = both.filter((p) => isBetter(m, p.a, p.b)).length;
  const ties = both.filter((p) => !isBetter(m, p.a, p.b) && !isBetter(m, p.b, p.a)).length;
  const per = `median over ${both.length} recording${both.length > 1 ? 's' : ''}`;
  $('#kpis').replaceChildren(
    kpi(ea.short, 'a', fmt(m, median(both.map((p) => p.a))), per),
    kpi(eb.short, 'b', fmt(m, median(both.map((p) => p.b))), per),
    kpi(`${ea.short} wins`, '', `${wins} of ${both.length}`, `recordings (${m.better} is better)${ties ? `, ${ties} tied` : ''}`),
  );
}

// -- dumbbell chart: one row per recording, the two estimates as dots on one axis -------------

function renderChart(m, pairs) {
  const box = $('#chart');
  const ea = estById(S.a);
  const eb = estById(S.b);
  $('#chart-title').textContent = `${m.label}, per recording`;
  $('#chart-sub').textContent = `${m.better[0].toUpperCase()}${m.better.slice(1)} is better. Newest recording at the top; click one to open it.`;
  $('#legend').replaceChildren(
    el('span', {}, el('i', { class: 'key a', 'aria-hidden': 'true' }), ea.short),
    el('span', {}, el('i', { class: 'key b', 'aria-hidden': 'true' }), eb.short));
  const rows = pairs.filter((p) => p.a != null || p.b != null);
  if (!rows.length) {
    box.replaceChildren(el('p', { class: 'muted small', text: `Neither estimate has a ${m.label.toLowerCase()} on any recording.` }));
    return;
  }

  const W = Math.max(300, box.clientWidth);
  const narrow = W < 560;
  const left = narrow ? 84 : 140;
  const right = narrow ? 14 : 132;
  const top = 6;
  const rowH = 32;
  const axisH = 36;
  const H = top + rows.length * rowH + axisH;
  const vals = rows.flatMap((p) => [p.a, p.b]).filter((v) => v != null);
  let lo = Math.min(0, ...vals);
  let hi = m.pct || m.id.endsWith('kappa') ? Math.max(1, ...vals) : Math.max(...vals);
  const ticks = niceTicks(lo, hi, narrow ? 4 : 6);
  [lo, hi] = [ticks[0], ticks[ticks.length - 1]];
  const X = (v) => left + ((v - lo) / (hi - lo)) * (W - left - right);
  const plotBottom = top + rows.length * rowH;

  const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': `${m.label} per recording: ${ea.short} and ${eb.short}. The tables below list every value.` });
  for (const t of ticks) {
    root.append(svg('line', { class: 'grid', x1: X(t), x2: X(t), y1: top, y2: plotBottom }));
    root.append(svg('text', { class: 'tick', x: X(t), y: plotBottom + 16, 'text-anchor': 'middle' },
      m.pct ? `${Math.round(t * 100)}%` : String(+t.toFixed(3))));
  }
  root.append(svg('line', { class: 'axis', x1: left, x2: W - right, y1: plotBottom, y2: plotBottom }));
  root.append(svg('text', { class: 'tick', x: W - right, y: plotBottom + 31, 'text-anchor': 'end' },
    `${m.pct ? 'percent of scored frames' : m.unit || 'κ'} · ${m.better} is better`));

  rows.forEach((p, i) => {
    const y = top + i * rowH + rowH / 2;
    const both = p.a != null && p.b != null;
    const label = `${p.row.participant}, ${fmtDate(p.row.created_at)}: ${ea.short} ${fmt(m, p.a)}, ${eb.short} ${fmt(m, p.b)}`
      + (both ? `, ${ea.short} ${diffText(m, p.a, p.b)}` : '');
    const g = svg('g', { class: 'row', tabindex: '0', role: 'link', 'aria-label': `${label}. Open in the viewer.` });
    g.append(svg('rect', { class: 'hit', x: 0, y: top + i * rowH, width: W, height: rowH, rx: 4 }));
    const name = svg('text', { class: 'row-label', x: left - 12, y: y + 4, 'text-anchor': 'end' }, p.row.participant);
    if (!narrow) name.append(svg('tspan', { class: 'row-date' }, `  ${fmtDate(p.row.created_at)}`));
    g.append(name);
    if (both) g.append(svg('line', { class: 'link', x1: X(p.a), x2: X(p.b), y1: y, y2: y }));
    if (p.b != null) g.append(svg('circle', { class: 'dot b', cx: X(p.b), cy: y, r: 5 }));
    if (p.a != null) g.append(svg('circle', { class: 'dot a', cx: X(p.a), cy: y, r: 5 }));
    if (!narrow) {
      const txt = both ? diffText(m, p.a, p.b) : `${p.a == null ? ea.short : eb.short}: n/a`;
      g.append(svg('text', { class: 'row-diff', x: W - right + 14, y: y + 4 }, txt));
    }
    const show = () => showTip(p, m, y, both ? Math.max(X(p.a), X(p.b)) : X(p.a ?? p.b), W);
    g.addEventListener('pointerenter', show);
    g.addEventListener('focus', show);
    g.addEventListener('pointerleave', hideTip);
    g.addEventListener('blur', hideTip);
    g.addEventListener('click', () => { location.href = viewerUrl(p.row.session_id, S.a); });
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter') location.href = viewerUrl(p.row.session_id, S.a); });
    root.append(g);
  });
  box.replaceChildren(root);
}

function showTip(p, m, y, xRight, W) {
  const tip = $('#tip');
  const ea = estById(S.a);
  const eb = estById(S.b);
  const line = (cls, v, name) => el('div', { class: 'tip-row' }, el('i', { class: `line-key ${cls}`, 'aria-hidden': 'true' }),
    el('strong', { text: fmt(m, v) }), el('span', { class: 'muted', text: name }));
  const kids = [
    el('div', { class: 'tip-head', text: `${p.row.participant} · ${fmtDate(p.row.created_at)} · ${p.row.protocol}` }),
    line('a', p.a, p.a == null ? `${ea.short} (${unavailableReason(p.row, S.a) || 'not available'})` : ea.short),
    line('b', p.b, p.b == null ? `${eb.short} (${unavailableReason(p.row, S.b) || 'not available'})` : eb.short),
  ];
  if (p.a != null && p.b != null) kids.push(el('div', { class: 'tip-foot', text: `${ea.short}: ${diffText(m, p.a, p.b)}` }));
  kids.push(el('div', { class: 'tip-foot muted', text: 'Click to open in the viewer' }));
  tip.replaceChildren(...kids);
  tip.classList.remove('hidden');
  const chart = $('#chart');
  const fig = chart.parentElement.getBoundingClientRect();
  const c = chart.getBoundingClientRect();
  const tw = tip.offsetWidth;
  let x = c.left - fig.left + xRight + 16;
  if (x + tw > fig.width - 4) x = Math.max(4, c.left - fig.left + xRight - tw - 16);
  tip.style.left = `${x}px`;
  tip.style.top = `${c.top - fig.top + y - 18}px`;
}

function hideTip() {
  $('#tip').classList.add('hidden');
}

// -- tables ---------------------------------------------------------------------------------

function renderSummary() {
  const rows = scored();
  const ests = S.data.estimators;
  const common = rows.filter((r) => ests.every((e) => r.results[e.id]?.available));
  const use = common.length ? common : rows;
  $('#summary-sub').textContent = common.length
    ? `Median of the ${common.length} recording${common.length > 1 ? 's' : ''} that have every estimate`
      + (rows.length > common.length ? ` (${rows.length - common.length} more have only some)` : '')
    : 'No recording has every estimate yet, so each median uses the recordings that estimate has'
      + ` (${ests.map((e) => `${e.short} ${rows.filter((r) => r.results[e.id]?.available).length}`).join(', ')})`;
  const med = (est, mid) => median(use.map((r) => value(r, est, mid)));
  const best = Object.fromEntries(S.data.metrics.map((m) => {
    const v = ests.map((e) => med(e.id, m.id)).filter((x) => x != null);
    const tied = new Set(v.map((x) => fmt(m, x))).size < 2; // no "best" when every estimate shows the same number
    return [m.id, v.length && !tied ? (m.better === 'lower' ? Math.min(...v) : Math.max(...v)) : null];
  }));
  const head = el('tr', {}, el('th', { scope: 'col', text: 'Estimate' }),
    ...S.data.metrics.map((m) => {
      const b = el('button', { type: 'button', class: `col-pick${m.id === S.metric ? ' current' : ''}`,
        title: `${m.label}: ${m.help} (${m.better} is better)`, text: m.short || m.label });
      b.addEventListener('click', () => { $('#metric').value = m.id; $('#metric').dispatchEvent(new Event('change')); });
      return el('th', { scope: 'col', class: 'num' }, b);
    }));
  const body = ests.map((e) => el('tr', {},
    el('th', { scope: 'row', title: e.label }, el('i', { class: `key ${e.id === S.a ? 'a' : e.id === S.b ? 'b' : 'none'}`, 'aria-hidden': 'true' }), e.short),
    ...S.data.metrics.map((m) => {
      const v = med(e.id, m.id);
      const top = v != null && best[m.id] != null && fmt(m, v) === fmt(m, best[m.id]);
      const td = el('td', { class: `num${m.id === S.metric ? ' current' : ''}` });
      if (top) td.append(el('strong', { text: fmt(m, v) })); // bold alone marks the best
      else td.textContent = fmt(m, v);
      return td;
    })));
  $('#summary').replaceChildren(el('thead', {}, head), el('tbody', {}, ...body));
}

function renderPerSession(m) {
  const ests = S.data.estimators;
  $('#per-title').textContent = `${m.label}, every recording`;
  $('#per-sub').textContent = `${m.better[0].toUpperCase()}${m.better.slice(1)} is better. Bold is the best in each row.`;
  const head = el('tr', {}, el('th', { scope: 'col', text: 'Recording' }), el('th', { scope: 'col', text: 'Recorded' }),
    el('th', { scope: 'col', text: 'Protocol' }), ...ests.map((e) => el('th', { scope: 'col', class: 'num', title: e.label, text: e.short })),
    el('th', { scope: 'col' }, el('span', { class: 'sr-only', text: 'Next step' })));
  const body = S.data.sessions.map((r) => {
    const cells = [
      el('th', { scope: 'row' }, el('a', { href: viewerUrl(r.session_id, S.a), title: r.session_id, text: r.participant })),
      el('td', { text: fmtDate(r.created_at) }),
      el('td', { text: r.protocol }),
    ];
    if (!r.results) {
      cells.push(el('td', { class: 'muted', colspan: String(ests.length), title: r.reason,
        text: r.reason.includes('annotate') ? 'Not annotated yet' : r.reason }));
    } else {
      const vals = ests.map((e) => value(r, e.id, m.id));
      const present = vals.filter((v) => v != null);
      const best = present.length > 1 ? (m.better === 'lower' ? Math.min(...present) : Math.max(...present)) : null;
      ests.forEach((e, k) => {
        const v = vals[k];
        if (v == null) cells.push(el('td', { class: 'num muted', title: unavailableReason(r, e.id) || 'not available', text: '—' }));
        else if (best != null && fmt(m, v) === fmt(m, best)) cells.push(el('td', { class: 'num' }, el('strong', { text: fmt(m, v) })));
        else cells.push(el('td', { class: 'num', text: fmt(m, v) }));
      });
    }
    cells.push(el('td', {}, !r.results && r.reason.includes('annotate') && r.status !== 'recording'
      ? el('a', { class: 'button primary small-btn step-viewer', href: `/viewer/?session=${encodeURIComponent(r.session_id)}&annotate=1`, text: 'Annotate' })
      : el('a', { class: 'button small-btn', href: viewerUrl(r.session_id, S.a), text: 'Open' })));
    return el('tr', {}, ...cells);
  });
  $('#per-session').replaceChildren(el('thead', {}, head), el('tbody', {}, ...body));
}

function renderTodo() {
  const notAnnotated = S.data.sessions.filter((r) => !r.results && r.status !== 'recording');
  const noFeatures = scored().filter((r) => Object.values(r.results).some((x) => !x.available && x.reason.includes('eyegaze blazegaze')));
  const links = (rows, extra = '') => rows.flatMap((r, k) => [k ? ', ' : '',
    el('a', { href: `/viewer/?session=${encodeURIComponent(r.session_id)}${extra}`, text: r.participant })]);
  const notes = [];
  if (notAnnotated.length) {
    notes.push(el('div', { class: 'note' }, `Left out because ${notAnnotated.length === 1 ? 'it isn\'t' : 'they aren\'t'} annotated yet: `,
      ...links(notAnnotated, '&annotate=1'), '. Click a name to annotate it.'));
  }
  if (noFeatures.length) {
    notes.push(el('div', { class: 'note' }, 'No BlazeGaze estimate yet: ', ...links(noFeatures),
      '. Open the recording and press "Add the BlazeGaze estimate".'));
  }
  $('#todo').replaceChildren(...notes);
}

/** Nothing scored yet: say what to do next, with the button for it. */
function renderEmpty() {
  const todo = S.data.sessions.find((r) => r.status !== 'recording');
  $('#results-empty-text').textContent = todo
    ? 'Annotate a recording to score it. It takes under a minute per recording.'
    : 'Record a session, then annotate it to see how close each estimate lands.';
  $('#results-empty-actions').replaceChildren(...(todo
    ? [el('a', { class: 'button primary big step-viewer', href: `/viewer/?session=${encodeURIComponent(todo.session_id)}&annotate=1`, text: `Annotate ${todo.participant}` }),
      el('a', { class: 'button big', href: '/viewer/#recordings', text: 'All recordings' })]
    : [el('a', { class: 'button primary big step-record', href: '/record', text: 'Record a session' }),
      el('a', { class: 'button big', href: '/record?protocol=quick_check', text: 'Quick check (30 s)' })]));
}

// -- page -----------------------------------------------------------------------------------

function render() {
  if (!S.data) return;
  hideTip();
  const m = metricById(S.metric);
  const pairs = scored().map((row) => ({ row, a: value(row, S.a, m.id), b: value(row, S.b, m.id) }));
  const empty = !scored().length;
  document.querySelectorAll('.results-body').forEach((n) => n.classList.toggle('hidden', empty));
  $('#results-empty').classList.toggle('hidden', !empty);
  if (empty) {
    renderEmpty();
    return;
  }
  renderKpis(m, pairs);
  renderChart(m, pairs);
  renderSummary();
  renderPerSession(m);
  renderTodo();
}

async function load() {
  S.a = params.get('a') || S.a;
  S.b = params.get('b') || S.b;
  S.metric = params.get('metric') || S.metric;
  for (const id of ['#est-a', '#est-b', '#metric']) $(id).addEventListener('change', onControl);
  window.addEventListener('resize', () => {
    if (S.resizeQueued) return;
    S.resizeQueued = true;
    requestAnimationFrame(() => { S.resizeQueued = false; render(); });
  });
  try {
    S.data = await api('/api/view/compare');
    fillControls();
    render();
  } catch (err) {
    $('#results-error').textContent = `Couldn't load the results (${err.message}).`;
    $('#chart').replaceChildren();
  }
}

load();
