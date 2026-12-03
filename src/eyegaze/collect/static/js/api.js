// REST helpers and the per-session WebSocket stream (see collect/server.py for the protocol).

export async function api(path, { method = 'GET', body, raw = false } = {}) {
  const init = { method, headers: {} };
  if (body !== undefined) {
    if (body instanceof Blob || body instanceof ArrayBuffer) {
      init.body = body;
    } else {
      init.body = JSON.stringify(body);
      init.headers['Content-Type'] = 'application/json';
    }
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === 'string' ? j.detail : formatDetail(j.detail);
    } catch {
      /* keep statusText */
    }
    throw new Error(`${res.status}: ${msg}`);
  }
  return raw ? res : res.json();
}

function formatDetail(detail) {
  if (!Array.isArray(detail)) return JSON.stringify(detail);
  return detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('\n');
}

const enc = new TextEncoder();

export class Stream {
  constructor(sessionId) {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    this.url = `${proto}://${location.host}/api/sessions/${sessionId}/stream`;
    this.queue = [];
    this.sentFrames = 0;
    this.ackedFrames = 0;
    this.errors = [];
    this.finishing = false;
    this._onFinished = null;
    this.ready = this._open();
  }

  _open() {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(this.url);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        this.ws = ws;
        while (this.queue.length) ws.send(this.queue.shift());
        resolve();
      };
      ws.onerror = () => reject(new Error('could not connect to the recorder server'));
      ws.onmessage = (e) => this._message(JSON.parse(e.data));
      ws.onclose = () => {
        if (this.ws === ws) this.ws = null;
        if (!this.finishing) setTimeout(() => this._open().catch(() => {}), 500); // reconnect
      };
    });
  }

  _message(m) {
    if (m.type === 'ack' || m.type === 'pong') this.ackedFrames = m.frames;
    else if (m.type === 'error') {
      this.errors.push(m.message);
      console.warn('recorder server:', m.message);
    } else if (m.type === 'finished') this._onFinished?.(m);
  }

  _send(data) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(data);
    else this.queue.push(data);
  }

  sendFrame(header, buffer) {
    const h = enc.encode(JSON.stringify(header));
    const out = new Uint8Array(4 + h.length + buffer.byteLength);
    new DataView(out.buffer).setUint32(0, h.length, true);
    out.set(h, 4);
    out.set(new Uint8Array(buffer), 4 + h.length);
    this._send(out.buffer);
    this.sentFrames += 1;
  }

  sendRows(type, rows) {
    if (rows.length) this._send(JSON.stringify({ type, rows }));
  }

  get bufferedBytes() {
    return (this.ws?.bufferedAmount || 0) + this.queue.reduce((s, q) => s + (q.byteLength || q.length || 0), 0);
  }

  finish(status = 'complete', timeoutMs = 180000) {
    this.finishing = true;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('the server did not confirm the end of the session')), timeoutMs);
      this._onFinished = (m) => {
        clearTimeout(timer);
        resolve(m);
      };
      this._send(JSON.stringify({ type: 'finish', status }));
    });
  }
}

/** Buffers log rows and ships them to the server twice a second. */
export class Logger {
  constructor(stream) {
    this.stream = stream;
    this.rows = { events: [], stimulus: [], live_qc: [] };
    this.timer = setInterval(() => this.flush(), 500);
  }

  event(name, f = {}) {
    this.rows.events.push({
      t_ms: f.t ?? performance.now(),
      event: name,
      block: f.block ?? null,
      trial: f.trial ?? null,
      x_norm: f.x_norm ?? null,
      y_norm: f.y_norm ?? null,
      x_px: f.x_px ?? null,
      y_px: f.y_px ?? null,
      aoi: f.aoi ?? '',
      condition: f.condition ?? '',
      data: f.data ?? {},
    });
  }

  stim(row) {
    this.rows.stimulus.push(row);
  }

  qc(row) {
    this.rows.live_qc.push(row);
  }

  flush() {
    for (const [type, rows] of Object.entries(this.rows)) {
      if (rows.length) this.stream.sendRows(type, rows.splice(0));
    }
  }

  stop() {
    clearInterval(this.timer);
    this.flush();
  }
}
