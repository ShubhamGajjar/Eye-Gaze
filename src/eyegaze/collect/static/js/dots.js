// The home page's moving dots: soft dots in the drawing's four colours float slowly behind the
// page. Pure CSS animation once placed (cheap, and paused by the browser in a hidden tab); with
// reduced motion they stay still.

import { el } from './util.js';

const COLOURS = ['#2f7fd8', '#e0a100', '#e5603f', '#1e9e74'];
const rand = (lo, hi) => lo + Math.random() * (hi - lo);

export function driftDots() {
  const layer = el('div', { class: 'home-dots', 'aria-hidden': 'true' });
  const n = Math.round(Math.min(28, Math.max(10, (innerWidth * innerHeight) / 45000)));
  for (let i = 0; i < n; i++) {
    const size = 6 + Math.random() ** 2 * 26; // mostly small
    const d = el('i');
    d.style.cssText = `left: ${rand(0, 100)}%; top: ${rand(0, 100)}%; width: ${size}px; height: ${size}px; `
      + `background: ${COLOURS[i % COLOURS.length]}; --dx: ${rand(-90, 90)}px; --dy: ${rand(-70, 70)}px; `
      + `animation-duration: ${rand(3, 6.5)}s; animation-delay: ${-rand(0, 6.5)}s`;
    layer.append(d);
  }
  document.body.prepend(layer); // first in the body, so main (and the cards) sit on top
}
