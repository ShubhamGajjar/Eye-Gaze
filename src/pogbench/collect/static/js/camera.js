// Camera access and frame-accurate capture.
//
// Every camera frame is grabbed inside requestVideoFrameCallback, which hands us the frame's
// capture time on the same performance.now() clock the stimulus is drawn with. The bitmap is
// snapshotted synchronously and JPEG-encoded in workers, so each saved image is exactly the
// frame its timestamp describes. If the callback stalls (some browsers throttle it for
// occluded videos) a watchdog falls back to polling once per display refresh and the
// timestamp source is recorded as "raf_poll".

import { sleep, waitFor } from './util.js';

// Effects some browsers expose as track constraints (Chrome 2024+). "eyeGazeCorrection"
// literally repaints the eyes — fatal for a gaze dataset — so it is always switched off.
const EFFECTS = ['eyeGazeCorrection', 'faceFraming', 'backgroundBlur', 'backgroundSegmentationMask', 'lightingCorrection'];

export async function listCameras() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter((d) => d.kind === 'videoinput');
}

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.track = null;
    this.effects = {};
  }

  async start({ deviceId, width = 1920, height = 1080, fps = 30 } = {}) {
    this.stop();
    this.constraints = {
      width: { ideal: width },
      height: { ideal: height },
      frameRate: { ideal: fps },
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    };
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: this.constraints });
    this.track = this.stream.getVideoTracks()[0];
    this.effects = await this._disableEffects();
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    await this.video.play();
    await waitFor(() => this.video.videoWidth > 0, 5000);
    return this.info();
  }

  async _disableEffects() {
    const report = {};
    const caps = this.track.getCapabilities ? this.track.getCapabilities() : {};
    for (const key of EFFECTS) {
      if (!(key in caps)) continue;
      const options = caps[key];
      if (Array.isArray(options) && options.includes(false)) {
        try {
          // applyConstraints replaces the whole set, so resend the resolution/fps too.
          this.constraints = { ...this.constraints, [key]: false };
          await this.track.applyConstraints(this.constraints);
          report[key] = 'disabled';
        } catch {
          report[key] = 'could_not_disable';
        }
      } else {
        report[key] = `not_switchable:${JSON.stringify(options)}`;
      }
    }
    return report;
  }

  info() {
    const s = this.track?.getSettings?.() || {};
    return {
      label: this.track?.label || '',
      width: this.video.videoWidth,
      height: this.video.videoHeight,
      frame_rate: s.frameRate ?? null,
      deviceId: s.deviceId || null,
      effects: this.effects,
    };
  }

  /** Current frame as a JPEG blob (for checkerboard photos). */
  async snapshot(quality = 0.95) {
    const c = new OffscreenCanvas(this.video.videoWidth, this.video.videoHeight);
    c.getContext('2d').drawImage(this.video, 0, 0);
    return c.convertToBlob({ type: 'image/jpeg', quality });
  }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.track = null;
  }
}

export class FrameCapture {
  /**
   * @param {HTMLVideoElement} video
   * @param {{quality:number, workers?:number, onFrame:(header, buf)=>void,
   *          onTick?:(header)=>void, onFallback?:(reason)=>void}} opts
   */
  constructor(video, { quality = 0.92, workers = 2, onFrame, onTick, onFallback }) {
    this.video = video;
    this.quality = quality;
    this.nWorkers = workers;
    this.onFrame = onFrame;
    this.onTick = onTick;
    this.onFallback = onFallback;
    this.maxInflight = 45;
    this.timestampSource = null;
  }

  start() {
    this.running = true;
    this.idx = 0;
    this.inflight = 0;
    this.skipped = 0;
    this.encodeErrors = 0;
    this.lastT = -Infinity;
    this.mode = 'rvfc';
    this.lastVfc = performance.now();
    this.pool = Array.from({ length: this.nWorkers }, () => {
      const w = new Worker('/static/js/encoder.worker.js');
      w.onmessage = (e) => this._encoded(e.data);
      return w;
    });
    this.rr = 0;
    if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
      this.handle = this.video.requestVideoFrameCallback(this._vfc);
      this.watchdog = setInterval(this._watch, 250);
    } else {
      this._startPolling('no_requestVideoFrameCallback');
    }
  }

  _vfc = (now, md) => {
    if (!this.running || this.mode !== 'rvfc') return;
    this.lastVfc = performance.now();
    let src = this.timestampSource;
    if (!src) {
      // Lock the source on the first frame so one session never mixes clocks.
      const ct = md.captureTime;
      src = typeof ct === 'number' && ct > 0 && ct <= now + 5 && now - ct < 1000
        ? 'rvfc_captureTime'
        : typeof md.presentationTime === 'number' && md.presentationTime > 0 ? 'rvfc_presentation' : 'rvfc_now';
      this.timestampSource = src;
    }
    let t = src === 'rvfc_captureTime' ? md.captureTime : src === 'rvfc_presentation' ? md.presentationTime : now;
    if (!(typeof t === 'number' && t > 0)) t = now;
    this._grab({ t, ts: src, mt: md.mediaTime, pf: md.presentedFrames, w: md.width, h: md.height });
    this.handle = this.video.requestVideoFrameCallback(this._vfc);
  };

  _watch = () => {
    const stalled = performance.now() - this.lastVfc > 700;
    if (this.running && this.mode === 'rvfc' && stalled && !this.video.paused && this.video.readyState >= 2) {
      this._startPolling('requestVideoFrameCallback_stalled');
    }
  };

  _startPolling(reason) {
    this.mode = 'poll';
    this.timestampSource = 'raf_poll';
    this.onFallback?.(reason);
    let lastCount = -1;
    let lastTime = -1;
    const loop = () => {
      if (!this.running) return;
      const q = this.video.getVideoPlaybackQuality?.();
      const count = q ? q.totalVideoFrames : -1;
      const ct = this.video.currentTime;
      if ((count >= 0 && count !== lastCount) || (count < 0 && ct !== lastTime)) {
        lastCount = count;
        lastTime = ct;
        const t = performance.now();
        this._grab({ t, ts: 'raf_poll', mt: ct, pf: count, w: this.video.videoWidth, h: this.video.videoHeight });
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  _grab(meta) {
    if (this.inflight >= this.maxInflight) {
      this.skipped += 1; // encoder cannot keep up; the gap shows up in frames.csv
      return;
    }
    if (meta.t <= this.lastT) meta.t = this.lastT + 0.001; // strictly increasing timeline
    this.lastT = meta.t;
    const header = { i: this.idx++, cb: performance.now(), ...meta };
    let bitmap;
    try {
      bitmap = createImageBitmap(this.video); // snapshots the current frame synchronously
    } catch (err) {
      this.encodeErrors += 1;
      return;
    }
    this.inflight += 1;
    try {
      this.onTick?.(header); // live QC; must never break the capture loop
    } catch (err) {
      console.warn('live QC failed', err);
    }
    bitmap
      .then((bmp) => {
        const worker = this.pool[this.rr++ % this.pool.length];
        worker.postMessage({ header, bmp, quality: this.quality }, [bmp]);
      })
      .catch(() => {
        this.inflight -= 1;
        this.encodeErrors += 1;
      });
  }

  _encoded({ header, buf, error }) {
    this.inflight -= 1;
    if (error) {
      this.encodeErrors += 1;
      return;
    }
    this.onFrame(header, buf);
  }

  get framesCaptured() {
    return this.idx;
  }

  async stop() {
    this.running = false;
    clearInterval(this.watchdog);
    if (this.handle && this.video.cancelVideoFrameCallback) this.video.cancelVideoFrameCallback(this.handle);
    await waitFor(() => this.inflight <= 0, 15000);
    await sleep(50);
    this.pool?.forEach((w) => w.terminate());
  }
}
