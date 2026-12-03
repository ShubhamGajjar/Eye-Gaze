// Timeline drawing: the full-session seek bar and the windowed line plots.

export const PHASE_COLORS = {
  fixation: '#4c8dff',
  saccade_center: '#7aa7e8',
  saccade_target: '#f78166',
  head_motion: '#bc8cff',
  look_away: '#db61a2',
  aoi: '#e3b341',
  flash: '#ffffff',
  blank: '#30363d',
  instructions: '#484f58',
  head_check: '#6e7681',
  break: '#2d333b',
  pause: '#f85149',
  none: '#161b22',
};

const EVENT_MARKS = {
  block_start: { color: '#8b95a5', h: 1.0 },
  sync_flash_on: { color: '#ffffff', h: 0.8 },
  pause: { color: '#f85149', h: 1.0 },
  requeue: { color: '#f0883e', h: 0.7 },
  cue_on: { color: '#db61a2', h: 0.6 },
  operator_mark_on: { color: '#f85149', h: 0.6 },
  head_check: { color: '#d29922', h: 0.4 },
};

/** Last index i with arr[i] <= t (0 if t is before the first element). */
export function upperIndex(arr, t) {
  let lo = 0;
  let hi = arr.length - 1;
  if (t < arr[0]) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (arr[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, canvas.clientWidth);
  const h = Math.max(10, canvas.clientHeight);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/** Fill x-ranges where `pred(i)` holds, merging runs of consecutive rows. */
function runs(times, pred, x, draw) {
  let start = -1;
  for (let i = 0; i <= times.length; i++) {
    const on = i < times.length && pred(i);
    if (on && start < 0) start = i;
    if (!on && start >= 0) {
      const end = i < times.length ? times[i] : times[i - 1] + 33;
      draw(x(times[start]), x(end));
      start = -1;
    }
  }
}

export class SeekBar {
  constructor(canvas, tip, { onSeek }) {
    this.canvas = canvas;
    this.tip = tip;
    this.onSeek = onSeek;
    this.layer = document.createElement('canvas');
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.dragging = true;
      this.onSeek(this.timeAt(e));
    });
    canvas.addEventListener('pointermove', (e) => {
      if (this.dragging) this.onSeek(this.timeAt(e));
      this.hover(e);
    });
    canvas.addEventListener('pointerup', () => (this.dragging = false));
    canvas.addEventListener('pointerleave', () => this.tip.classList.add('hidden'));
  }

  setData(T, events, blockNames) {
    this.T = T;
    this.events = events;
    this.blockNames = blockNames;
    this.t0 = T.cols.t_ms[0];
    this.t1 = T.cols.t_ms[T.n - 1];
    this.layerW = 0;
  }

  timeAt(e) {
    const r = this.canvas.getBoundingClientRect();
    const f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    return this.t0 + f * (this.t1 - this.t0);
  }

  hover(e) {
    if (!this.T) return;
    const t = this.timeAt(e);
    const i = upperIndex(this.T.cols.t_ms, t);
    const c = this.T.cols;
    const b = c.block?.[i];
    const name = b != null ? this.blockNames[b] || `block ${b}` : '';
    this.tip.textContent = `${((t - this.t0) / 1000).toFixed(2)} s · frame ${c.frame_idx[i]} · ${c.phase?.[i] || ''} ${name ? `· ${name}` : ''}`;
    this.tip.style.left = `${e.clientX + 12}px`;
    this.tip.style.top = `${e.clientY - 30}px`;
    this.tip.classList.remove('hidden');
  }

  _buildLayer(w, h) {
    const dpr = window.devicePixelRatio || 1;
    this.layer.width = Math.round(w * dpr);
    this.layer.height = Math.round(h * dpr);
    const ctx = this.layer.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const c = this.T.cols;
    const times = c.t_ms;
    const x = (t) => ((t - this.t0) / (this.t1 - this.t0 || 1)) * w;
    ctx.fillStyle = '#0d1014';
    ctx.fillRect(0, 0, w, h);
    // phases
    let start = 0;
    for (let i = 1; i <= times.length; i++) {
      if (i === times.length || c.phase[i] !== c.phase[start]) {
        const end = i < times.length ? times[i] : times[i - 1] + 33;
        ctx.fillStyle = PHASE_COLORS[c.phase[start]] || '#555';
        ctx.fillRect(x(times[start]), 0, Math.max(1, x(end) - x(times[start])), 22);
        start = i;
      }
    }
    // valid labels
    ctx.fillStyle = '#3fb950';
    runs(times, (i) => c.label_valid?.[i], x, (a, b) => ctx.fillRect(a, 25, Math.max(1, b - a), 6));
    // face found (offline) or live QC, then blinks
    const face = c.face_found || c.qc_face_ok;
    if (face) {
      ctx.fillStyle = '#4c8dff';
      runs(times, (i) => !!face[i], x, (a, b) => ctx.fillRect(a, 33, Math.max(1, b - a), 6));
    }
    if (c.blink) {
      ctx.fillStyle = '#f85149';
      runs(times, (i) => c.blink[i] === true, x, (a, b) => ctx.fillRect(a, 33, Math.max(1, b - a), 6));
    }
    // events
    for (const ev of this.events) {
      const m = EVENT_MARKS[ev.event];
      if (!m) continue;
      ctx.fillStyle = m.color;
      const top = 42 + (1 - m.h) * (h - 42);
      ctx.fillRect(Math.round(x(ev.t_ms)), top, 1, h - top);
    }
    this.layerW = w;
    this.layerH = h;
  }

  draw(t) {
    if (!this.T) return;
    const { ctx, w, h } = fit(this.canvas);
    if (this.layerW !== w || this.layerH !== h) this._buildLayer(w, h);
    ctx.drawImage(this.layer, 0, 0, w, h);
    const px = ((t - this.t0) / (this.t1 - this.t0 || 1)) * w;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(Math.round(px) - 1, 0, 2, h);
    ctx.beginPath();
    ctx.moveTo(px - 5, 0);
    ctx.lineTo(px + 5, 0);
    ctx.lineTo(px, 7);
    ctx.fill();
  }
}

const PHASE_NAMES = { fixation: 'dot', saccade_center: 'jump to centre', saccade_target: 'jump to dot', head_motion: 'head turn',
  look_away: 'look away', aoi: 'pictures', head_check: 'head check' };

/** Legend for the seek bar; `present` limits it to the phases this recording has. */
export function legendHtml(present = null) {
  const phases = Object.entries(PHASE_COLORS).filter(([k]) => k !== 'none' && (!present || present.has(k)));
  const p = phases.map(([k, c]) => `<span><i style="background:${c}"></i>${PHASE_NAMES[k] || k.replaceAll('_', ' ')}</span>`).join('');
  return `${p}<span><i style="background:#3fb950"></i>eyes settled</span><span><i style="background:#4c8dff"></i>face found</span>`
    + '<span><i style="background:#f85149"></i>blink or pause</span>';
}

/**
 * Line plot of `series` over [t0, t1]. series: [{values, color}], shade: bool array (valid),
 * blink: bool array, range: [min, max] or null for auto, floor: lowest auto value (e.g. 0 for errors).
 */
export function drawPlot(canvas, times, { t0, t1, series, shade, blink, range, cur, empty, floor }) {
  const { ctx, w, h } = fit(canvas);
  ctx.clearRect(0, 0, w, h);
  const i0 = Math.max(0, upperIndex(times, t0) - 1);
  const i1 = Math.min(times.length - 1, upperIndex(times, t1) + 1);
  const x = (t) => ((t - t0) / (t1 - t0 || 1)) * w;
  if (shade) {
    ctx.fillStyle = 'rgba(63,185,80,0.12)';
    for (let i = i0; i < i1; i++) if (shade[i]) ctx.fillRect(x(times[i]), 0, Math.max(1, x(times[i + 1]) - x(times[i])), h);
  }
  if (blink) {
    ctx.fillStyle = 'rgba(248,81,73,0.25)';
    for (let i = i0; i < i1; i++) if (blink[i] === true) ctx.fillRect(x(times[i]), 0, Math.max(1, x(times[i + 1]) - x(times[i])), h);
  }
  let lo = range?.[0];
  let hi = range?.[1];
  if (!range) {
    lo = Infinity;
    hi = -Infinity;
    for (const s of series) {
      if (!s.values) continue;
      for (let i = i0; i <= i1; i++) {
        const v = s.values[i];
        if (v == null) continue;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (!Number.isFinite(lo)) {
      lo = 0;
      hi = 1;
    }
    const pad = Math.max(1e-3, (hi - lo) * 0.1);
    lo -= pad;
    hi += pad;
    if (floor != null) lo = Math.max(lo, floor);
  }
  const y = (v) => h - 4 - ((v - lo) / (hi - lo || 1)) * (h - 8);
  let drew = false;
  for (const s of series) {
    if (!s.values) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.5;
    ctx.beginPath();
    let pen = false;
    for (let i = i0; i <= i1; i++) {
      const v = s.values[i];
      if (v == null) {
        pen = false;
        continue;
      }
      const px = x(times[i]);
      const py = y(v);
      if (pen) ctx.lineTo(px, py);
      else ctx.moveTo(px, py);
      pen = true;
      drew = true;
    }
    ctx.stroke();
  }
  ctx.fillStyle = '#8b95a5';
  ctx.font = '10px system-ui, sans-serif';
  ctx.fillText(hi.toFixed(2), 3, 11);
  ctx.fillText(lo.toFixed(2), 3, h - 3);
  if (!drew && empty) {
    ctx.fillText(empty, w / 2 - ctx.measureText(empty).width / 2, h / 2);
  }
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(Math.round(x(cur)), 0, 1, h);
}
