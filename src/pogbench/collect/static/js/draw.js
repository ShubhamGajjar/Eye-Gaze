// Stimulus drawing: point targets, child-friendly stars, AOI objects and look-away arrows.

const TAU = Math.PI * 2;

export function easeOutCubic(p) {
  return 1 - (1 - p) ** 3;
}

/** Radius multiplier for the onset "shrink" animation (3x → 1x). */
export function shrinkFactor(elapsedMs, shrinkMs) {
  if (!shrinkMs || elapsedMs >= shrinkMs) return 1;
  return 1 + 2 * (1 - easeOutCubic(Math.max(0, elapsedMs) / shrinkMs));
}

export function drawDot(ctx, x, y, r, probe) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
  ctx.fillStyle = '#f4f4f4';
  ctx.fill();
  if (probe) {
    ctx.fillStyle = '#111';
    ctx.font = `700 ${Math.round(r * 1.3)}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(probe, x, y + r * 0.06);
  } else {
    ctx.beginPath();
    ctx.arc(x, y, Math.max(1.5, r * 0.22), 0, TAU);
    ctx.fillStyle = '#e5484d';
    ctx.fill();
  }
}

function starPath(ctx, x, y, rOuter, rInner, rotation, points = 5) {
  ctx.beginPath();
  for (let i = 0; i < points * 2; i++) {
    const r = i % 2 === 0 ? rOuter : rInner;
    const a = rotation - Math.PI / 2 + (i * Math.PI) / points;
    ctx.lineTo(x + r * Math.cos(a), y + r * Math.sin(a));
  }
  ctx.closePath();
}

/** Friendly animated star with a face; its centre (the nose) is the fixation point. */
export function drawStar(ctx, x, y, r, tMs) {
  const wobble = Math.sin(tMs / 260) * 0.12;
  starPath(ctx, x, y, r * 1.35, r * 0.62, wobble);
  ctx.fillStyle = '#ffd23f';
  ctx.fill();
  ctx.lineWidth = Math.max(1.5, r * 0.08);
  ctx.strokeStyle = '#f08c00';
  ctx.stroke();
  ctx.fillStyle = '#3d2c00';
  for (const s of [-1, 1]) {
    ctx.beginPath();
    ctx.arc(x + s * r * 0.28, y - r * 0.18, r * 0.09, 0, TAU);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(x, y + r * 0.08, r * 0.28, 0.15 * Math.PI, 0.85 * Math.PI);
  ctx.lineWidth = Math.max(1, r * 0.07);
  ctx.strokeStyle = '#3d2c00';
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x, y, Math.max(1.5, r * 0.08), 0, TAU);
  ctx.fillStyle = '#e5484d';
  ctx.fill();
}

export function drawTarget(ctx, x, y, r, { profile, probe, tMs }) {
  if (profile === 'child') drawStar(ctx, x, y, r, tMs);
  else drawDot(ctx, x, y, r, probe);
}

export function drawShape(ctx, shape, cx, cy, w, h, color) {
  const s = Math.min(w, h) / 2;
  ctx.fillStyle = color;
  ctx.strokeStyle = 'rgba(0,0,0,0.25)';
  ctx.lineWidth = Math.max(2, s * 0.05);
  ctx.beginPath();
  switch (shape) {
    case 'star':
      starPath(ctx, cx, cy, s, s * 0.45, 0);
      break;
    case 'heart': {
      const top = cy - s * 0.35;
      ctx.moveTo(cx, cy + s * 0.85);
      ctx.bezierCurveTo(cx - s * 1.2, cy + s * 0.1, cx - s * 0.75, top - s * 0.75, cx, top);
      ctx.bezierCurveTo(cx + s * 0.75, top - s * 0.75, cx + s * 1.2, cy + s * 0.1, cx, cy + s * 0.85);
      break;
    }
    case 'circle':
      ctx.arc(cx, cy, s * 0.85, 0, TAU);
      break;
    case 'square':
      ctx.rect(cx - s * 0.8, cy - s * 0.8, s * 1.6, s * 1.6);
      break;
    case 'triangle':
      ctx.moveTo(cx, cy - s * 0.9);
      ctx.lineTo(cx + s * 0.95, cy + s * 0.75);
      ctx.lineTo(cx - s * 0.95, cy + s * 0.75);
      ctx.closePath();
      break;
    case 'diamond':
      ctx.moveTo(cx, cy - s);
      ctx.lineTo(cx + s * 0.7, cy);
      ctx.lineTo(cx, cy + s);
      ctx.lineTo(cx - s * 0.7, cy);
      ctx.closePath();
      break;
    default:
      ctx.arc(cx, cy, s * 0.8, 0, TAU);
  }
  ctx.fill();
  ctx.stroke();
}

const ARROWS = { left: '←', right: '→', down: '↓', up: '↑' };

export function drawArrow(ctx, W, H, direction) {
  ctx.fillStyle = '#f4f4f4';
  ctx.font = `700 ${Math.round(Math.min(W, H) * 0.25)}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(ARROWS[direction] || '?', W / 2, H / 2);
}
