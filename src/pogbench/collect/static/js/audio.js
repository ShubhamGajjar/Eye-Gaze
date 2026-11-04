// Sounds and spoken cues. Every call reports the performance.now() time it started, so cue
// onsets can be logged on the same clock as frames and stimuli.

export class Sound {
  constructor() {
    this.ctx = null;
  }

  /** Must be called from a user gesture (browsers block audio until then). */
  unlock() {
    try {
      if (!this.ctx) this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      this.ctx.resume?.();
    } catch {
      this.ctx = null;
    }
  }

  tone(freq = 880, ms = 120, gain = 0.12, type = 'sine', sweepTo = null) {
    const t = performance.now();
    if (!this.ctx) return t;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    const now = this.ctx.currentTime;
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (sweepTo) osc.frequency.exponentialRampToValueAtTime(sweepTo, now + ms / 1000);
    g.gain.setValueAtTime(gain, now);
    g.gain.exponentialRampToValueAtTime(0.0001, now + ms / 1000);
    osc.connect(g).connect(this.ctx.destination);
    osc.start(now);
    osc.stop(now + ms / 1000 + 0.02);
    return t;
  }

  beep() {
    return this.tone(880, 140, 0.15);
  }

  pop() {
    return this.tone(520, 90, 0.08, 'triangle', 1040);
  }

  /** Speak `text`; `onStart(t)` fires when speech actually begins (or a tone if no TTS). */
  speak(text, onStart) {
    const requested = performance.now();
    const synth = window.speechSynthesis;
    if (!synth || typeof SpeechSynthesisUtterance === 'undefined') {
      onStart?.(this.tone(660, 250, 0.12), 'tone');
      return requested;
    }
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 0.95;
    let started = false;
    u.onstart = () => {
      started = true;
      onStart?.(performance.now(), 'speech');
    };
    synth.cancel();
    synth.speak(u);
    // Some systems never fire onstart (no voices installed): fall back to a tone.
    setTimeout(() => {
      if (!started) onStart?.(this.tone(660, 250, 0.12), 'tone_fallback');
    }, 1500);
    return requested;
  }
}
