// Plays a compiled schedule (see pogbench/collect/protocol.py) on a full-screen canvas.
//
// What is logged:
//   stimulus.csv — one row per display refresh: what was actually drawn, and where.
//   events.csv   — block/trial/segment onsets (at the refresh that first showed them),
//                  probes and key presses, cues, pauses, re-queues.
// Labels are later interpolated from stimulus.csv at each camera frame's timestamp, so
// dropped display frames or a slow laptop never corrupt them.

import { drawArrow, drawShape, drawTarget, shrinkFactor } from './draw.js';
import { AUTO, sleep } from './util.js';

function preparePath(points, W, H) {
  const px = points.map(([x, y]) => [x * W, y * H]);
  const cum = [0];
  for (let i = 1; i < px.length; i++) cum.push(cum[i - 1] + Math.hypot(px[i][0] - px[i - 1][0], px[i][1] - px[i - 1][1]));
  return { points, cum, total: cum[cum.length - 1] };
}

function pathAt(prep, frac) {
  const s = Math.min(Math.max(frac, 0), 1) * prep.total;
  let k = 1;
  while (k < prep.cum.length - 1 && prep.cum[k] < s) k++;
  const seg = prep.cum[k] - prep.cum[k - 1] || 1e-9;
  const f = (s - prep.cum[k - 1]) / seg;
  const a = prep.points[k - 1];
  const b = prep.points[k];
  return [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
}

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
    this.baseR = Math.max(6, schedule.defaults.target_radius_mm * pxPerMm);
    this.probeKeys = schedule.probe_keys;
    this.pauseRequested = null;
    this.stopRequested = false;
    this.inTrial = false;
    this.activeProbe = null;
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
    if (block.instructions) await this.card(block.instructions);

    const queue = block.trials.map((t) => ({ ...t }));
    let nextIndex = block.trials.length;
    let retries = 0;
    const maxRetries = Math.ceil(block.trials.length * 0.25);
    const pending = [];

    while (!this.stopRequested) {
      if (this.pauseRequested) await this.handlePause();
      if (this.stopRequested) break;
      if (!queue.length) {
        if (pending.length) {
          await Promise.all(pending.splice(0));
          continue;
        }
        break;
      }
      const trial = queue.shift();
      if (trial.instructions) {
        await this.card(trial.instructions);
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
      const poorQc = q && q.n >= 3 && q.okFrac < 0.6;
      const probe = res.probe;
      pending.push(
        (async () => {
          const probeOk = probe ? await probe.done : true;
          if ((poorQc || probeOk === false) && retries < maxRetries && !this.stopRequested) {
            retries++;
            const copy = { ...trial, index: nextIndex++, retry_of: trial.retry_of ?? trial.index };
            queue.push(copy);
            this.log.event('requeue', {
              block: block.index,
              trial: copy.index,
              data: { retry_of: copy.retry_of, reason: poorQc ? 'face_or_blink' : 'probe' },
            });
          }
        })(),
      );
    }
    this.log.event('block_end', bf);
  }

  runTrial(block, trial) {
    const segs = trial.segments;
    const bounds = [0];
    for (const s of segs) bounds.push(bounds[bounds.length - 1] + s.duration_ms);
    const prepared = segs.map((s) => (s.kind === 'path' ? preparePath(s.points, this.W, this.H) : null));
    const state = { probe: null, cued: false };
    this.inTrial = true;
    return new Promise((resolve) => {
      let t0 = null;
      let k = -1;
      const step = (ts) => {
        if (this.pauseRequested || this.stopRequested) {
          if (k >= 0) this.segmentEnd(segs[k], ts);
          this.endTrial(block, trial, ts, true, state);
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
          this.endTrial(block, trial, ts, false, state);
          resolve({ aborted: false, t0, tEnd: ts, probe: state.probe });
          return;
        }
        if (j !== k) {
          if (k >= 0) this.segmentEnd(segs[k], ts);
          this.segmentStart(block, trial, j, segs[j], ts, prepared[j], k >= 0 ? segs[k] : null);
          k = j;
        }
        this.draw(block, trial, k, segs[k], ts - t0 - bounds[k], elapsed, ts, prepared[k], state);
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  segmentStart(block, trial, k, seg, ts, prep, prev) {
    const pos = seg.kind === 'hold' ? [seg.x, seg.y] : seg.kind === 'path' ? seg.points[0] : null;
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

  draw(block, trial, k, seg, st, elapsed, ts, prep, state) {
    const { ctx, W, H } = this;
    const row = {
      t_ms: ts, block: block.index, trial: trial.index, segment: k, phase: seg.phase, visible: 0,
      x_norm: null, y_norm: null, x_px: null, y_px: null, radius_px: null, probe: '', info: '',
    };
    ctx.fillStyle = seg.kind === 'flash' ? '#ffffff' : block.background;
    ctx.fillRect(0, 0, W, H);
    if (seg.kind === 'hold' || seg.kind === 'path') {
      const [x, y] = seg.kind === 'hold' ? [seg.x, seg.y] : pathAt(prep, st / seg.duration_ms);
      const r = this.baseR * shrinkFactor(st, seg.shrink_ms || 0);
      let probe = '';
      if (trial.probe && k === trial.segments.length - 1 && elapsed >= trial.probe.at_ms) {
        probe = trial.probe.letter;
        if (!state.probe) state.probe = this.startProbe(block, trial, ts);
      }
      drawTarget(ctx, x * W, y * H, r, { profile: this.profile, probe, tMs: ts });
      Object.assign(row, { visible: 1, x_norm: x, y_norm: y, x_px: x * W, y_px: y * H, radius_px: r, probe });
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

  // -- attention probes -------------------------------------------------------------------

  startProbe(block, trial, ts) {
    const p = { block, trial, letter: trial.probe.letter, tOn: ts, answered: false, ok: null };
    p.done = new Promise((res) => (p.resolve = res));
    this.log.event('probe_on', { t: ts, block: block.index, trial: trial.index, data: { letter: p.letter } });
    this.activeProbe = p;
    if (AUTO) setTimeout(() => this.answerProbe(this.probeKeys[p.letter][0]), 300); // simulated participant
    return p;
  }

  answerProbe(code) {
    const p = this.activeProbe;
    if (!p || p.answered) return;
    const t = performance.now();
    const correct = this.probeKeys[p.letter].includes(code);
    p.answered = true;
    p.ok = correct;
    this.log.event('probe_response', {
      t, block: p.block.index, trial: p.trial.index,
      data: { key: code, letter: p.letter, correct, rt_ms: Math.round(t - p.tOn) },
    });
    p.resolve(correct);
  }

  endTrial(block, trial, ts, aborted, state) {
    this.inTrial = false;
    this.log.event('trial_end', { t: ts, block: block.index, trial: trial.index, data: { aborted, retry_of: trial.retry_of ?? null } });
    const p = state.probe;
    if (!p) return;
    setTimeout(() => {
      if (!p.answered) {
        p.answered = true;
        p.ok = false;
        this.log.event('probe_missed', { block: p.block.index, trial: p.trial.index, data: { letter: p.letter } });
        p.resolve(false);
      }
      if (this.activeProbe === p) this.activeProbe = null;
    }, aborted ? 0 : 800);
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
      return;
    }
    const isProbeKey = Object.values(this.probeKeys).some((keys) => keys.includes(code));
    if (isProbeKey) {
      e.preventDefault();
      this.log.event('key', { block: this.block?.index ?? null, data: { key: code } });
      this.answerProbe(code);
    }
  }

  waitSpace() {
    return new Promise((res) => (this.spaceWaiter = res));
  }

  async card(text, title = '') {
    this.markScreen('instructions');
    this.log.event('instructions_on', { block: this.block?.index ?? null, data: { text } });
    this.overlay.show({ title, text });
    if (AUTO) await sleep(150);
    else await this.waitSpace();
    this.overlay.hide();
    this.log.event('instructions_off', { block: this.block?.index ?? null });
  }

  /** Log a "no target" row so labels never carry a target across a card or pause. */
  markScreen(phase) {
    const t = performance.now();
    this.ctx.fillStyle = this.block?.background || this.schedule.defaults.background;
    this.ctx.fillRect(0, 0, this.W, this.H);
    this.log.stim({
      t_ms: t, block: this.block?.index ?? null, trial: null, segment: null, phase, visible: 0,
      x_norm: null, y_norm: null, x_px: null, y_px: null, radius_px: null, probe: '', info: '',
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
  }
}
