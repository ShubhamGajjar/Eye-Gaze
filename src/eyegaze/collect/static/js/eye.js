// The home page's eye: the iris turns toward the cursor (or a finger) anywhere on the page, glances
// between the coloured dots once nothing has moved for a moment, and blinks now and then. With
// reduced motion it only follows the cursor. It works only while the drawing is on screen.

const EYE = { x: 230, y: 132 }; // centre of the eye, in the drawing's units (viewBox 460 × 260)
const REACH = { x: 21, y: 8 }; // how far the iris centre moves from it
const DOTS = [[92, 76], [344, 78], [304, 200], [116, 176]]; // the coloured dots
const NEAR_PX = 220; // a cursor closer than this to the eye turns it less
const IDLE_MS = 2500; // no cursor movement for this long: look at the dots

export function animateEye(svg) {
  const iris = svg.querySelector('.eye-iris');
  const lid = svg.querySelector('.eye-lid');
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pos = { x: 10, y: -6 }; // as drawn in home.html
  const goal = { ...pos };
  let frame = 0;
  let lastMove = -Infinity;
  let visible = true;
  new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }).observe(svg);
  const awake = () => visible && !document.hidden;

  const step = () => {
    pos.x += (goal.x - pos.x) * 0.22;
    pos.y += (goal.y - pos.y) * 0.22;
    iris.setAttribute('transform', `translate(${pos.x.toFixed(2)} ${pos.y.toFixed(2)})`);
    frame = Math.abs(goal.x - pos.x) + Math.abs(goal.y - pos.y) > 0.05 ? requestAnimationFrame(step) : 0;
  };
  /** Turn toward (dx, dy), any units; near (0–1) is how far the iris goes. */
  const look = (dx, dy, near) => {
    const d = Math.hypot(dx, dy) || 1;
    goal.x = (dx / d) * REACH.x * near;
    goal.y = (dy / d) * REACH.y * near;
    if (!frame) frame = requestAnimationFrame(step);
  };

  const follow = (e) => {
    lastMove = performance.now();
    if (!visible) return;
    const r = svg.getBoundingClientRect();
    const scale = r.width / 460;
    const dx = e.clientX - (r.left + EYE.x * scale);
    const dy = e.clientY - (r.top + EYE.y * scale);
    look(dx, dy, Math.min(1, Math.hypot(dx, dy) / NEAR_PX));
  };
  window.addEventListener('pointermove', follow, { passive: true });
  window.addEventListener('pointerdown', follow, { passive: true });
  document.addEventListener('mouseout', (e) => { if (!e.relatedTarget) look(0, 0, 0); }); // left the window

  if (calm) return;
  let dot = 0;
  const glance = () => {
    if (awake() && performance.now() - lastMove > IDLE_MS) {
      dot = (dot + 1 + Math.floor(Math.random() * (DOTS.length - 1))) % DOTS.length; // another dot each time
      look(DOTS[dot][0] - EYE.x, DOTS[dot][1] - EYE.y, 1);
    }
    setTimeout(glance, 1100 + Math.random() * 1100);
  };
  const blink = () => {
    if (awake()) {
      lid.classList.add('blink');
      setTimeout(() => lid.classList.remove('blink'), 150);
    }
    setTimeout(blink, 2500 + Math.random() * 3500);
  };
  setTimeout(glance, IDLE_MS);
  setTimeout(blink, 1800);
}
