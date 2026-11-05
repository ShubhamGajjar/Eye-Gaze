// Plays a compiled schedule (see pogbench/collect/protocol.py) on a full-screen canvas.
//
// What is logged:
//   stimulus.csv — one row per display refresh: what was actually drawn, and where.
//   events.csv   — block/trial/segment onsets (at the refresh that first showed them),
//                  cues, operator keys, pauses, re-queues.
// Targets never move: each point target is a static dot shown at one place.
// Labels are later interpolated from stimulus.csv at each camera frame's timestamp, so
// dropped display frames or a slow laptop never corrupt them.

import { drawArrow, drawShape, drawTarget, shrinkFactor } from './draw.js';
import { AUTO, sleep } from './util.js';

export class Player {
  constructor({ canvas, schedule, log, sound, overlay, pxPerMm, qc, hooks }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.schedule = schedule;
    this.profile = schedule.protocol.profile;
    this.log = log;
    this.sound = sound;
    this.overlay = overlay;
    this.qc = qc;
    this.hooks = hooks;
    this.pxPerMm = pxPerMm;
    this.baseR = Math.max(6, schedule.defaults.target_radius_mm * pxPerMm);
    this.pauseRequested = null;
    this.stopRequested = false;
    this.inTrial = false;
    this.cardsShown = 0;
    this.markOn = false;
    this.spaceWaiter = null;
    this.onKey = this.onKey.bind(this);
    this.resize = this.resize.bind(this);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const W = window.innerWidth;
    const H = window.innerHeight;
    if (this.W && (W !== this.W || H !== this.H)) {
      this.log.event('viewport_change', { data: { width_css: W, height_css: H, dpr } });
    }
    this.canvas.width = Math.round(W * dpr);
    this.canvas.height = Math.round(H * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.W = W;
    this.H = H;
  }

  async run() {
    this.resize();
    window.addEventListener('resize', this.resize);
    window.addEventListener('keydown', this.onKey);
    this.running = true;
    this.log.event('session_start', { data: { protocol: this.schedule.protocol, width_css: this.W, height_css: this.H } });
    try {
      for (const block of this.schedule.blocks) {
        if (this.stopRequested) break;
        await this.runBlock(block);
      }
    } finally {
      if (this.markOn) this.log.event('operator_mark_off');
      if (this.stopRequested) this.log.event('session_abort');
      this.markScreen('blank');
      this.log.event('session_end');
      this.running = false;
      window.removeEventListener('resize', this.resize);
      window.removeEventListener('keydown', this.onKey);
    }
  }

  // ---------------------------------------------------------------------------------------

  async runBlock(block) {
    this.block = block;
    const bf = { block: block.index, data: { type: block.type, name: block.name, role: block.role } };
    this.log.event('block_start', bf);
    if (block.type === 'break') {
      this.markScreen('break');
      await this.hooks.onBreak(block.instructions);
      this.log.event('block_end', bf);
      return;
    }
    if (block.instructions) await this.card(block.instructions, '', block.card_ms, block.head_check !== false);

    const queue = block.trials.map((t) => ({ ...t }));
    let nextIndex = block.trials.length;
    let retries = 0;
    const maxRetries = Math.ceil(block.trials.length * 0.25);

    while (!this.stopRequested) {
      if (this.pauseRequested) await this.handlePause();
      if (this.stopRequested || !queue.length) break;
      const trial = queue.shift();
      if (trial.instructions) {
        await this.card(trial.instructions, '', trial.card_ms, trial.head_check !== false);
        if (this.pauseRequested) {
          queue.unshift(trial);
          continue;
        }
      }
      const res = await this.runTrial(block, trial);
      if (res.aborted) {
        if (!this.stopRequested) queue.unshift({ ...trial, index: nextIndex++, retry_of: trial.retry_of ?? trial.index });
        continue;
      }
      if (!block.requeue) continue;
      const settle = trial.settle_ms ?? this.schedule.defaults.settle_ms;
      const q = !AUTO && this.qc ? this.qc.quality(res.t0 + settle, res.tEnd) : null;
      // Repeat a dot only when it was really missed: face gone for most of the settled window,
      // or eyes shut for nearly all of it. An ordinary blink (labels mask it anyway) is fine.
      const poorQc = q && q.n >= 3 && (q.faceFrac < 0.5 || q.okFrac < 0.25);
      if (poorQc && retries < maxRetries) {
        retries++;
        const copy = { ...trial, index: nextIndex++, retry_of: trial.retry_of ?? trial.index };
        queue.push(copy);
        this.log.event('requeue', {
          block: block.index,
          trial: copy.index,
          data: { retry_of: copy.retry_of, reason: 'face_or_blink' },
        });
      }
    }
    // the participant just moved their head on purpose: make sure it is back in place
    if (block.type === 'head_motion' && !this.stopRequested) await this.hooks.afterCard?.('after_head_motion');
    this.log.event('block_end', bf);
  }

  runTrial(block, trial) {
    const segs = trial.segments;
    const bounds = [0];
    for (const s of segs) bounds.push(bounds[bounds.length - 1] + s.duration_ms);
    const state = { cued: false };
    this.inTrial = true;
    return new Promise((resolve) => {
      let t0 = null;
      let k = -1;
      const step = (ts) => {
        if (this.pauseRequested || this.stopRequested) {
          if (k >= 0) this.segmentEnd(segs[k], ts);
          this.endTrial(block, trial, ts, true);
          resolve({ aborted: true });
          return;
        }
        if (t0 === null) {
          t0 = ts;
          this.log.event('trial_start', {
            t: ts, block: block.index, trial: trial.index, condition: trial.condition || '',
            data: { retry_of: trial.retry_of ?? null },
          });
        }
        const elapsed = ts - t0;
        let j = Math.max(k, 0);
        while (j < segs.length && elapsed >= bounds[j + 1]) j++;
        if (j >= segs.length) {
          this.segmentEnd(segs[k], ts);
          this.endTrial(block, trial, ts, false);
          resolve({ aborted: false, t0, tEnd: ts });
          return;
        }
        if (j !== k) {
          if (k >= 0) this.segmentEnd(segs[k], ts);
          this.segmentStart(block, trial, j, segs[j], ts, k >= 0 ? segs[k] : null);
          k = j;
        }
        this.draw(block, trial, k, segs[k], ts - t0 - bounds[k], ts, state);
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  segmentStart(block, trial, k, seg, ts, prev) {
    const pos = seg.kind === 'hold' ? [seg.x, seg.y] : null;
    this.log.event('segment_start', {
      t: ts, block: block.index, trial: trial.index,
      x_norm: pos?.[0] ?? null, y_norm: pos?.[1] ?? null,
      x_px: pos ? pos[0] * this.W : null, y_px: pos ? pos[1] * this.H : null,
      data: { segment: k, kind: seg.kind, phase: seg.phase, ...(seg.direction ? { direction: seg.direction } : {}) },
    });
    if (seg.kind === 'flash') this.log.event('sync_flash_on', { t: ts, block: block.index, trial: trial.index });
    if (prev?.kind === 'away') this.log.event('sound', { t: this.sound.beep(), block: block.index, trial: trial.index, data: { kind: 'beep' } });
    if (seg.kind === 'hold' && this.profile === 'child' && seg.shrink_ms) {
      this.log.event('sound', { t: this.sound.pop(), block: block.index, trial: trial.index, data: { kind: 'pop' } });
    }
    if (seg.kind === 'aoi') {
      const aois = trial.aois.map((a) => ({
        ...a, x_px: a.x_norm * this.W, y_px: a.y_norm * this.H, w_px: a.w_norm * this.W, h_px: a.h_norm * this.H,
      }));
      this.log.event('aoi_layout', { t: ts, block: block.index, trial: trial.index, condition: trial.condition || '', data: { aois } });
    }
  }

  segmentEnd(seg, ts) {
    if (seg?.kind === 'flash') this.log.event('sync_flash_off', { t: ts, block: this.block.index });
  }

  draw(block, trial, k, seg, st, ts, state) {
    const { ctx, W, H } = this;
    const row = {
      t_ms: ts, block: block.index, trial: trial.index, segment: k, phase: seg.phase, visible: 0,
      x_norm: null, y_norm: null, x_px: null, y_px: null, radius_px: null, info: '',
    };
    ctx.fillStyle = seg.kind === 'flash' ? '#ffffff' : block.background;
    ctx.fillRect(0, 0, W, H);
    if (seg.kind === 'hold') {
      const { x, y } = seg;
      const base = seg.radius_mm ? Math.max(4, seg.radius_mm * this.pxPerMm) : this.baseR;
      const r = base * shrinkFactor(st, seg.shrink_ms || 0);
      drawTarget(ctx, x * W, y * H, r, { profile: this.profile, tMs: ts });
      Object.assign(row, { visible: 1, x_norm: x, y_norm: y, x_px: x * W, y_px: y * H, radius_px: r });
    } else if (seg.kind === 'away') {
      if (st < 700) drawArrow(ctx, W, H, seg.direction);
      row.info = seg.direction;
    } else if (seg.kind === 'aoi') {
      for (const a of trial.aois) drawShape(ctx, a.shape, a.x_norm * W, a.y_norm * H, a.w_norm * W, a.h_norm * H, a.color);
      if (st >= seg.cue_at_ms) {
        if (!state.cued) {
          state.cued = true;
          this.cue(block, trial, ts);
        }
        row.info = trial.cue.aoi;
      }
    }
    this.log.stim(row);
  }

  cue(block, trial, ts) {
    const f = { block: block.index, trial: trial.index, aoi: trial.cue.aoi, condition: trial.condition || '' };
    this.log.event('cue_on', { ...f, t: ts, data: { text: trial.cue.text } });
    this.sound.speak(trial.cue.text, (t, how) => this.log.event('cue_spoken', { ...f, t, data: { how } }));
  }

  endTrial(block, trial, ts, aborted) {
    this.inTrial = false;
    this.log.event('trial_end', { t: ts, block: block.index, trial: trial.index, data: { aborted, retry_of: trial.retry_of ?? null } });
  }

  // -- keys, cards, pauses ----------------------------------------------------------------

  onKey(e) {
    if (e.repeat) return;
    const code = e.code;
    if (code === 'Space') {
      e.preventDefault();
      if (this.spaceWaiter) {
        const w = this.spaceWaiter;
        this.spaceWaiter = null;
        w();
      }
      return;
    }
    if (code === 'Escape') {
      this.requestPause('operator');
      return;
    }
    if (code === 'KeyN') {
      this.markOn = !this.markOn;
      this.log.event(this.markOn ? 'operator_mark_on' : 'operator_mark_off', { block: this.block?.index ?? null });
    }
  }

  waitSpace() {
    return new Promise((res) => (this.spaceWaiter = res));
  }

  /** Instruction card. `autoMs` = continue by itself after that long (Space skips ahead);
   *  null = wait for Space. `headCheck` = afterwards check the head is back in place. */
  async card(text, title = '', autoMs = null, headCheck = true) {
    const auto = autoMs != null;
    this.markScreen('instructions');
    this.log.event('instructions_on', { block: this.block?.index ?? null, data: { text, auto_ms: auto ? autoMs : null } });
    this.overlay.show({ title, text, keyHtml: auto ? '' : undefined });
    if (AUTO) await sleep(150);
    else if (auto) await Promise.race([sleep(autoMs), this.waitSpace()]);
    else await this.waitSpace();
    this.spaceWaiter = null;
    this.overlay.hide();
    this.log.event('instructions_off', { block: this.block?.index ?? null });
    // first card: capture the head position; later cards: check it is back there
    const first = this.cardsShown++ === 0;
    if (first || headCheck) await this.hooks.afterCard?.(first ? 'first' : 'card');
  }

  /** Centre dot shown while the head position is captured or checked (never a label). */
  showFixation() {
    const { ctx, W, H } = this;
    const t = performance.now();
    ctx.fillStyle = this.block?.background || this.schedule.defaults.background;
    ctx.fillRect(0, 0, W, H);
    drawTarget(ctx, W / 2, H / 2, this.baseR, { profile: this.profile, tMs: t });
    this.log.stim({
      t_ms: t, block: this.block?.index ?? null, trial: null, segment: null, phase: 'head_check', visible: 1,
      x_norm: 0.5, y_norm: 0.5, x_px: W / 2, y_px: H / 2, radius_px: this.baseR, info: '',
    });
  }

  /** Log a "no target" row so labels never carry a target across a card or pause. */
  markScreen(phase) {
    const t = performance.now();
    this.ctx.fillStyle = this.block?.background || this.schedule.defaults.background;
    this.ctx.fillRect(0, 0, this.W, this.H);
    this.log.stim({
      t_ms: t, block: this.block?.index ?? null, trial: null, segment: null, phase, visible: 0,
      x_norm: null, y_norm: null, x_px: null, y_px: null, radius_px: null, info: '',
    });
  }

  requestPause(reason) {
    if (!this.running || this.pauseRequested || this.inPause || this.stopRequested) return;
    this.pauseRequested = reason;
  }

  async handlePause() {
    const reason = this.pauseRequested;
    this.inPause = true;
    this.log.event('pause', { block: this.block?.index ?? null, data: { reason } });
    this.markScreen('pause');
    const action = await this.hooks.onPause(reason);
    if (action === 'end') this.stopRequested = true;
    else this.log.event('resume', { block: this.block?.index ?? null });
    this.resize();
    this.pauseRequested = null;
    this.inPause = false;
    if (action !== 'end') await this.hooks.afterCard?.('resume');
  }
}
