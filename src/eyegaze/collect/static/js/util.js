// Small helpers shared by the recorder modules.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const deg = (rad) => (rad * 180) / Math.PI;
export const round = (v, d = 1) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 10 ** d) / 10 ** d);
export const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

export const params = new URLSearchParams(location.search);
/** ?auto=1 drives the whole flow without a person (used by the browser end-to-end test). */
export const AUTO = params.has('auto');
/** ?dev=1 shows escape hatches such as "continue without face check". */
export const DEV = AUTO || params.has('dev');

export function median(values) {
  const v = values.filter((x) => x != null && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

export async function waitFor(cond, timeoutMs = 5000, stepMs = 20) {
  const t0 = performance.now();
  while (!cond()) {
    if (performance.now() - t0 > timeoutMs) return false;
    await sleep(stepMs);
  }
  return true;
}

// localStorage can throw (private windows, blocked storage); the app must work without it.
export const store = {
  get(key, fallback = null) {
    try {
      const v = localStorage.getItem(`eyegaze.${key}`);
      return v == null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`eyegaze.${key}`, JSON.stringify(value));
    } catch {
      /* ignore */
    }
  },
};

export function detectOS() {
  const p = (navigator.userAgentData?.platform || navigator.platform || navigator.userAgent).toLowerCase();
  if (p.includes('mac')) return 'mac';
  if (p.includes('win')) return 'windows';
  if (p.includes('linux') || p.includes('x11') || p.includes('cros')) return 'linux';
  return 'other';
}

/** Median display refresh rate over `n` animation frames. */
export async function measureRefreshHz(n = 40) {
  const ts = [];
  for (let i = 0; i < n; i++) ts.push(await nextFrame());
  const dts = ts.slice(1).map((t, i) => t - ts[i]);
  const m = median(dts);
  return m ? round(1000 / m, 1) : null;
}

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}

/** One of the Results page's measures (``COMPARE_METRICS``) in display units: "13.2 mm", "1.15°",
 *  "91 %", "0.89"; "—" when unknown. Used by Results and the Real-Time Estimator's dot test. */
export function fmtMetric(m, v) {
  if (v == null) return '—';
  const s = (m.pct ? v * 100 : v).toFixed(m.digits);
  if (!m.unit) return s;
  return m.unit === '°' ? `${s}°` : `${s} ${m.unit}`;
}
