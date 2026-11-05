// Head-position guard.
//
// People move their head while they read a card and hold it still while they watch dots.
// So right after the first card (the participant has just pressed Space and looks at a
// centre dot) we capture where the head is, and after every later card, every pause and the
// head-motion block we check that it is back there before the dots continue. If it is not, a "move back" screen with a
// mirrored camera preview guides the participant until they hold the old position.
//
// Poses come from the live-QC tracker (main.js), so this costs no extra inference. Signs
// follow face.js: offset x > 0 = the participant sits to their own left, offset y > 0 =
// lower in the image, yaw > 0 = turned to their left, pitch > 0 = chin up.

import { el, median, sleep } from './util.js';

export const HEAD_TOLERANCE = {
  // offset: fraction of the half-frame (0.06 ≈ 2 cm sideways at 50 cm); distFrac: relative
  adult: { offset: 0.06, distFrac: 0.08, yaw: 5, pitch: 5, roll: 6 },
  child: { offset: 0.1, distFrac: 0.12, yaw: 8, pitch: 8, roll: 9 },
};

const FIELDS = ['x', 'y', 'dist', 'yaw', 'pitch', 'roll', 'bx', 'by', 'bw', 'bh'];
const REFERENCE_SETTLE_MS = 500;
const REFERENCE_WINDOW_MS = 900;
const CHECK_SETTLE_MS = 350;
const CHECK_WINDOW_MS = 450;
const HOLD_OK_MS = 600;
const SKIP_AFTER_MS = 10000;

/** Head pose from an analyze() result; W, H = camera frame size. */
export function poseFrom(m, W, H) {
  return {
    x: m.offset[0], y: m.offset[1], dist: m.distanceMm, yaw: m.yaw, pitch: m.pitch, roll: m.roll,
    bx: m.bbox.x / W, by: m.bbox.y / H, bw: m.bbox.w / W, bh: m.bbox.h / H,
  };
}

/** Per-field median of pose samples, or null with fewer than `min` samples. */
export function medianPose(poses, min = 2) {
  if (poses.length < min) return null;
  const out = { n: poses.length };
  for (const k of FIELDS) {
    const v = poses.map((p) => p[k]).filter(Number.isFinite);
    out[k] = v.length ? median(v) : null;
  }
  return out;
}

/** Compare the current pose with the reference. Returns {ok, issues: [{id, hint}], delta}. */
export function compareHead(ref, cur, tol) {
  if (!cur) return { ok: false, issues: [{ id: 'face', hint: "We can't see your face. Sit back in front of the camera." }], delta: null };
  const delta = {
    x: cur.x - ref.x, y: cur.y - ref.y, yaw: cur.yaw - ref.yaw, pitch: cur.pitch - ref.pitch,
    roll: cur.roll - ref.roll, dist: ref.dist && cur.dist ? cur.dist / ref.dist - 1 : 0,
  };
  const issues = [];
  const add = (id, hint) => issues.push({ id, hint });
  if (delta.dist > tol.distFrac) add('distance', 'Come a little closer.');
  else if (delta.dist < -tol.distFrac) add('distance', 'Sit back a little.');
  if (delta.x > tol.offset) add('position', 'Move a little to your right.');
  else if (delta.x < -tol.offset) add('position', 'Move a little to your left.');
  else if (delta.y > tol.offset) add('position', 'Sit up a little.');
  else if (delta.y < -tol.offset) add('position', 'Lower your head a little.');
  if (delta.yaw > tol.yaw) add('turn', 'Turn your head a little to your right.');
  else if (delta.yaw < -tol.yaw) add('turn', 'Turn your head a little to your left.');
  else if (delta.pitch > tol.pitch) add('nod', 'Lower your chin a little.');
  else if (delta.pitch < -tol.pitch) add('nod', 'Lift your chin a little.');
  else if (Math.abs(delta.roll) > tol.roll) add('tilt', "Keep your head level (don't tilt it).");
  return { ok: !issues.length, issues, delta };
}

function roundPose(p) {
  const out = {};
  for (const [k, v] of Object.entries(p)) out[k] = Number.isFinite(v) ? Math.round(v * 1000) / 1000 : v;
  return out;
}

export class HeadGuard {
  /**
   * @param {object} o
   * @param {(t0: number, t1: number) => object|null} o.poseBetween median pose of live-QC samples
   * @param {() => boolean} o.enabled  false without a live tracker (or in ?auto=1 runs)
   * @param {() => number[]} o.frameSize  camera [width, height]
   */
  constructor({ poseBetween, enabled, frameSize, log, overlay, makePreview, profile }) {
    Object.assign(this, { poseBetween, enabled, frameSize, log, overlay, makePreview });
    this.tol = HEAD_TOLERANCE[profile] || HEAD_TOLERANCE.adult;
    this.ref = null;
  }

  /** Called by the player after every card ('first' | 'card') and after a pause ('resume'). */
  async afterCard(kind, player) {
    if (!this.enabled() || player.pauseRequested || player.stopRequested) return;
    player.showFixation();
    if (!this.ref) {
      if (kind === 'first') await this.capture(player);
      return;
    }
    await this.check(kind, player);
  }

  async capture(player) {
    await sleep(REFERENCE_SETTLE_MS);
    let ref = null;
    const deadline = performance.now() + REFERENCE_WINDOW_MS + 2000; // a little longer if the face is missing
    await sleep(REFERENCE_WINDOW_MS);
    while (!(ref = this.poseBetween(performance.now() - REFERENCE_WINDOW_MS, performance.now(), 3))
           && performance.now() < deadline && !player.pauseRequested) {
      await sleep(100);
    }
    this.ref = ref;
    this.log.event('head_reference', { data: ref ? roundPose(ref) : { captured: false } });
  }

  async check(kind, player) {
    await sleep(CHECK_SETTLE_MS);
    const t0 = performance.now();
    await sleep(CHECK_WINDOW_MS);
    const res = compareHead(this.ref, this.poseBetween(t0, performance.now()), this.tol);
    if (res.ok) {
      this.log.event('head_check', { data: { kind, ok: true, delta: roundPose(res.delta) } });
      return;
    }
    const t = performance.now();
    const outcome = await this.realign(player);
    this.log.event('head_check', {
      data: { kind, ok: false, outcome, issues: res.issues.map((i) => i.id),
              delta: res.delta && roundPose(res.delta), waited_ms: Math.round(performance.now() - t) },
    });
    if (outcome !== 'interrupted') {
      player.showFixation();
      await sleep(CHECK_SETTLE_MS);
    }
  }

  /** "Move back" screen until the head holds the reference position. */
  realign(player) {
    const preview = this.makePreview();
    const [W, H] = this.frameSize();
    const frame = el('div', { class: 'head-frame' });
    const refBox = el('div', { class: 'head-box ref' });
    const curBox = el('div', { class: 'head-box cur' });
    frame.append(refBox, curBox);
    preview.append(frame);
    placeContent(frame, W / H, 16 / 9);
    placeBox(refBox, this.ref);
    const hint = el('p', { class: 'head-hint' });
    const legend = el('p', { class: 'small muted', text: 'Dashed outline = where your face was when you started.' });
    this.overlay.show({
      title: 'Move back to where you were', text: '', extra: el('div', {}, preview, hint, legend), keyHtml: '',
    });
    const t0 = performance.now();
    return new Promise((resolve) => {
      let okSince = null;
      let finished = false;
      let skipShown = false;
      const finish = (outcome) => {
        if (finished) return;
        finished = true;
        clearInterval(timer);
        window.removeEventListener('keydown', onKey, true);
        this.overlay.hide();
        resolve(outcome);
      };
      const onKey = (e) => {
        if (e.code === 'Space' && performance.now() - t0 > SKIP_AFTER_MS) {
          e.preventDefault();
          e.stopImmediatePropagation();
          finish('skipped');
        }
      };
      const timer = setInterval(() => {
        if (player.pauseRequested || player.stopRequested) return finish('interrupted');
        const now = performance.now();
        const cur = this.poseBetween(now - 400, now);
        const res = compareHead(this.ref, cur, this.tol);
        hint.textContent = res.ok ? 'Good, hold still…' : res.issues.map((i) => i.hint).join(' ');
        curBox.classList.toggle('ok', res.ok);
        if (cur) placeBox(curBox, cur);
        curBox.classList.toggle('hidden', !cur);
        okSince = res.ok ? okSince ?? now : null;
        if (okSince !== null && now - okSince >= HOLD_OK_MS) finish('realigned');
        if (!skipShown && now - t0 > SKIP_AFTER_MS) {
          skipShown = true;
          this.overlay.setKey('Press <kbd>Space</kbd> to continue anyway');
        }
      }, 100);
      window.addEventListener('keydown', onKey, true);
    });
  }
}

/** Position `node` over the part of a `boxAspect` box that a `contentAspect` video fills. */
function placeContent(node, contentAspect, boxAspect) {
  let w = 100, h = 100;
  if (contentAspect >= boxAspect) h = (boxAspect / contentAspect) * 100;
  else w = (contentAspect / boxAspect) * 100;
  Object.assign(node.style, { width: `${w}%`, height: `${h}%`, left: `${(100 - w) / 2}%`, top: `${(100 - h) / 2}%` });
}

/** Face box on the mirrored preview (x flipped so it moves the way the participant does). */
function placeBox(node, p) {
  Object.assign(node.style, {
    left: `${(1 - p.bx - p.bw) * 100}%`, top: `${p.by * 100}%`, width: `${p.bw * 100}%`, height: `${p.bh * 100}%`,
  });
}
