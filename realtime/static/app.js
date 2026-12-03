"use strict";
// The page only displays what the Python engine sends (Server-Sent Events) and posts commands.
// Three parts, in order: 1 data collection (record), 2 model prediction (replay), 3 metrics.

const $ = (id) => document.getElementById(id);
const PARTS = ["data", "model", "metrics"];
const STAGE_VIEWS = ["record_intro", "record", "replay", "track"];
const TEST_RINGS = [[0.1, 0.14], [0.9, 0.14], [0.5, 0.5], [0.1, 0.86], [0.9, 0.86]];  // screen fractions
const APP = `${location.protocol}//${location.hostname}:8765`;  // the eyegaze app (recordings, viewer)

let S = {};               // latest engine snapshot
let recordIntro = false;  // part 1's instructions are showing (before Space)
let showPanel = true;
let anchor = { index: -1, t0: 0 };
let view = "check";
// A command was sent but the engine has not confirmed it yet. Without this the page would
// briefly fall back to a normal view and drop out of full screen.
let pending = null;
let closed = false;       // the user pressed Quit

const events = new EventSource("/events");
events.onmessage = (e) => { S = JSON.parse(e.data); render(); };
events.onerror = () => {
  if (!closed) $("hint").textContent = "Lost the connection to the tracker. Is it still running?";
};

const PENDING = { record: "record", track: "track", predict: "replay" };
function post(action) {
  if (PENDING[action]) pending = { state: PENDING[action], at: performance.now() };
  return fetch("/api/cmd", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, width_css: innerWidth, height_css: innerHeight, dpr: devicePixelRatio }),
  });
}

// Resolves once in full screen (plus two frames, so innerWidth/innerHeight are the screen's),
// or after at most ~1 s when full screen is refused or never answers (e.g. an embedded view).
// A page that is not being painted gets no frames, hence the short timeout.
async function enterFullscreen() {
  if (document.fullscreenElement) return;
  const request = document.documentElement.requestFullscreen().catch(() => {});
  await Promise.race([request, new Promise((r) => setTimeout(r, 1000))]);
  await new Promise((r) => { requestAnimationFrame(() => requestAnimationFrame(r)); setTimeout(r, 150); });
}
function exitFullscreen() { if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); }

function setStream(img, url) {  // MJPEG streams only run while visible
  if (url && img.getAttribute("src") !== url) img.src = url;
  if (!url && img.getAttribute("src")) img.removeAttribute("src");
}

function currentView() {
  if (pending && (S.state === pending.state || performance.now() - pending.at > 2000)) pending = null;
  if (pending) return pending.state;
  if (S.state === "record" || S.state === "saving") return "record";
  if (S.state === "track") return "track";
  if (["replay", "fitting", "scoring"].includes(S.state)) return "replay";
  if (recordIntro) return "record_intro";
  if (S.state === "recorded") return "recorded";
  if (S.state === "results") return "results";
  if (S.state === "done") return "done";
  return "check";
}

// Which part each view belongs to: [data, model, metrics], each "active", "done" or "".
function partStates() {
  if (["check", "record_intro", "record", "recorded"].includes(view)) return ["active", "", ""];
  if (view === "replay") {
    const phase = S.replay && S.replay.phase;
    if (phase === "predicting") return ["done", "active", "active"];
    if (phase === "scoring") return ["done", "done", "active"];
    return ["done", "active", ""];
  }
  if (view === "track" || view === "done") return ["done", "active", "done"];
  return ["done", "done", "done"];
}

// ---------------------------------------------------------------------------------
function render() {
  if (!S.state) return;
  view = currentView();
  const parts = partStates();
  document.querySelectorAll("#steps li").forEach((li) => {
    const st = parts[PARTS.indexOf(li.dataset.step)];
    li.classList.toggle("active", st === "active");
    li.classList.toggle("done", st === "done");
  });

  const onStage = STAGE_VIEWS.includes(view);
  for (const v of ["check", "recorded", "results", "done"]) $(`view-${v}`).classList.toggle("hidden", view !== v);
  $("stage").classList.toggle("hidden", !onStage);
  if (!onStage) exitFullscreen();

  // Each stream holds a connection, and browsers allow only 6 per site, so streams stop
  // whenever they are not on screen (another tab of this page would otherwise hang).
  const visible = document.visibilityState === "visible";
  setStream($("check-video"), visible && view === "check" ? "/video.mjpg" : null);
  const panelUrl = view === "record" ? "/raw.mjpg" : view === "replay" || view === "track" ? "/video.mjpg" : null;
  setStream($("panel-video"), visible && showPanel ? panelUrl : null);

  if (view === "check") renderCheck();
  else if (view === "recorded") renderRecorded();
  else if (view === "results") renderResults();
  else if (view === "done") renderDone();
  else renderStage();
}

function renderCheck() {
  const c = S.checks || {};
  const good = S.ready && S.hint.startsWith("Looks good");
  $("hint").textContent = S.hint;
  $("hint").classList.toggle("ok", good);
  const rows = [
    ["Face found", c.face],
    ["Eyes open", c.eyes_open],
    ["Right distance", c.size_ok],
    ["Face in the middle", c.centred],
    ["Camera fast enough", c.fps_ok],
  ];
  $("checks").innerHTML = rows.map(([label, ok]) => `<li class="${ok ? "ok" : "bad"}">${label}</li>`).join("");
  $("btn-record").disabled = !S.ready;
  $("check-message").textContent = S.message || "";
}

function overlay(tag, title, html, keys) {
  $("overlay").classList.toggle("hidden", !title);
  if (!title) return;
  $("overlay-tag").classList.toggle("hidden", !tag);
  $("overlay-tag").innerHTML = tag || "";
  $("overlay-title").textContent = title;
  $("overlay-text").innerHTML = html;
  $("overlay-key").innerHTML = keys;
}

// Samuel's measures, named as in docs/metric_spec.md: [key, label, format]
const pct = (v) => `${Math.round(100 * v)}%`;
const MEASURES = [
  ["error_mm", "Median error", (v, m) => `${Math.round(v)} mm` + (m.error_deg == null ? "" : ` (${m.error_deg.toFixed(2)}°)`)],
  ["precision_deg", "Precision (RMS sample&#8209;to&#8209;sample)", (v) => `${v.toFixed(2)}°`],
  ["data_loss", "Data loss", pct],
  ["third_accuracy", "Directional accuracy (thirds)", pct],
  ["tile_accuracy", "Directional accuracy (3&nbsp;×&nbsp;3 tiles)", pct],
  ["onset_lag_ms", "Onset lag", (v) => `${Math.round(v)} ms`],
  ["frames_scored", "Frames", (v) => `${Math.round(v)}`],
];
const measureRows = (m) => MEASURES.map(([k, label, fmt]) => [label, m[k] == null ? "–" : fmt(m[k], m)]);

function fmtTime(s) { return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }
const table = (rows) => rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
const fullscreenWarning = () => document.fullscreenElement ? "" :
  `<p class="error">Press <kbd>F11</kbd> first so the dots fill the screen.</p>`;

// -- the full-screen stage -------------------------------------------------------------
function renderStage() {
  const recording = view === "record", replaying = view === "replay";
  if (!recording && !replaying) dimOver(null);
  $("panel").classList.toggle("hidden", !((view === "track" || recording || replaying) && showPanel));
  $("progress").classList.toggle("hidden", !recording && !replaying);
  $("recbox").classList.toggle("hidden", !recording);
  $("replaybox").classList.toggle("hidden", !replaying);
  $("keys").classList.toggle("hidden", view !== "track");
  $("banner").classList.toggle("hidden", view !== "track");
  $("stage-text").classList.toggle("hidden", !(recording && S.record && S.record.text));

  if (view === "record_intro") {
    overlay(`<span class="tag part-data">Part 1 · Data collection</span><span class="owner">Shubham</span>`,
      "Look at the dots",
      `<p>Look at each dot until it disappears, and follow it when it jumps.
       Keep your head still unless asked. About a minute.</p>${fullscreenWarning()}`,
      "<kbd>Space</kbd> start · <kbd>Esc</kbd> back");
  } else if (recording) {
    overlay(null);
    renderRecording();
  } else if (replaying) {
    renderReplay();
  } else if (view === "track") {
    overlay(null);
    const off = S.gaze && (Math.abs(S.gaze[0]) > 0.55 || Math.abs(S.gaze[1]) > 0.55);
    const sub = $("banner-sub");
    sub.classList.toggle("warn", Boolean(off) || S.status !== "ok");
    sub.textContent = S.status === "no_face" ? "The camera can't see your face."
      : S.status === "blink" ? "Eyes closed."
      : off ? "The guess is off the screen. Sit as you did while recording."
      : "Look at a ring. It turns green when the dot reaches it.";
    renderPanel("Camera", S.rec ? `● ${fmtTime(S.rec.seconds)}` : "");
    $("keys").innerHTML = `<kbd>H</kbd> ${showPanel ? "hide" : "show"} camera · <kbd>Esc</kbd> stop`;
  }
}

function renderPanel(title, recText) {
  const st = { ok: "Face found", blink: "Blink", no_face: "No face" }[S.status] || S.status;
  $("panel-title").textContent = title;
  $("panel-status").textContent = st;
  $("panel-status").className = `pill ${S.status}`;
  $("panel-rec").textContent = recText;
}

function renderRecording() {
  if (S.state === "saving") {
    $("progress-text").textContent = "Saving…";
    $("progress-bar").style.width = "100%";
    return;
  }
  const s = S.state === "record" ? S.record : null;
  if (!s) {  // started, not yet confirmed: don't show the last recording's numbers
    $("recbox-rec").textContent = "● REC 0:00";
    $("recbox-level").textContent = $("progress-text").textContent = "";
    $("progress-bar").style.width = "0%";
    return;
  }
  $("progress-text").textContent = s.level || "";
  $("progress-bar").style.width = `${Math.round(100 * s.progress)}%`;
  $("stage-text").textContent = s.text || "";
  renderPanel("Camera · recording", "");
  $("recbox-rec").textContent = `● REC ${fmtTime(s.seconds)} · ${s.frames} frames`;
  $("recbox-level").textContent = s.level || "";
}

function renderReplay() {
  const p = S.replay;
  if (S.state === "fitting") {
    overlay(`<span class="tag part-model">Part 2 · Model prediction</span><span class="owner">Bhavya</span>`,
      "Learning your eyes…", "<p>A few seconds.</p>", "");
  } else if (S.state === "scoring") {
    overlay(`<span class="tag part-metrics">Part 3 · Metrics</span><span class="owner">Samuel</span>`,
      "Working out the scores…", "", "");
  } else overlay(null);
  if (!p) {  // started, not yet confirmed: don't show the last replay's numbers
    $("replay-phase").innerHTML = `<span class="phase learn">Starting…</span>`;
    $("replay-metrics").innerHTML = "";
    $("progress-text").textContent = "";
    $("progress-bar").style.width = "0%";
    return;
  }
  $("progress-text").textContent = `Replaying your recording · ${fmtTime(p.seconds)} / ${fmtTime(p.duration)} · ${p.level}`;
  $("progress-bar").style.width = `${Math.round(100 * p.frame / Math.max(1, p.frames))}%`;
  renderPanel("Your recording", "");
  $("replay-phase").innerHTML = p.phase === "learning" || p.phase === "fitting"
    ? `<span class="phase learn">Learning your eyes · dot ${p.calib_dots} of ${p.calib_total}</span>`
    : `<span class="phase go">Guessing where you looked</span>`;
  const m = p.metrics || {};
  $("replay-metrics").innerHTML = p.phase === "learning" || p.phase === "fitting"
    ? `<dd class="note">Starts once the model has learned your eyes.</dd>`
    : m.error ? `<dd class="note error">${m.error}</dd>`
    : m.error_mm == null ? `<dd class="note">Starting…</dd>`
    : measureRows(m).map(([label, value]) => `<dt>${label}</dt><dd>${value}</dd>`).join("");
}

// -- pages -------------------------------------------------------------------------------
function renderRecorded() {
  const r = S.recording;
  $("recorded-error").textContent = r && r.error ? `The recording could not be saved: ${r.error}` : "";
  $("recorded-message").textContent = S.message || "";
  if (!r || r.error) return;
  $("recorded-title").textContent = r.aborted ? "Recording stopped early, saved ✓" : "Recording saved ✓";
  $("recorded-summary").innerHTML = table([
    ["Length", `${Math.round(r.seconds)} s`],
    ["Frames", r.frames],
    ["Data check", r.valid ? `<span class="ok">passed ✓</span>` : `<span class="bad">failed</span>`],
    ["Saved as", `<code>${r.session_id}</code>`],
  ]);
  $("recorded-blocks").innerHTML = `<tr><th>Level</th><th>Dots</th></tr>` +
    (r.blocks || []).filter((b) => b.dots).map((b) => `<tr><td>${b.level}</td><td>${b.dots}</td></tr>`).join("");
  $("recorded-viewer").href = `${APP}/viewer/?session=${encodeURIComponent(r.session_id)}`;
  const enough = (r.calibration_dots || 0) >= 5;
  $("btn-predict").disabled = !enough;
  if (!enough && !S.message) $("recorded-message").textContent = "Your face wasn't found on enough of the first dots. Record again.";
}

function renderResults() {
  const r = S.recording || {}, res = S.results || {}, c = S.calib_result;
  $("results-error").textContent = res.error ? `The scores could not be worked out: ${res.error}` : "";
  $("res-data").innerHTML = table([
    ["Length", `${Math.round(r.seconds)} s`],
    ["Frames", r.frames],
    ["Data check", r.valid ? `<span class="ok">passed ✓</span>` : `<span class="bad">failed</span>`],
  ]);
  $("res-viewer").href = `${APP}/viewer/?session=${encodeURIComponent(r.session_id)}`;
  $("res-model").innerHTML = c ? table([
    ["Model", "BlazeGaze, on this laptop"],
    ["Learned from", `${c.dots_used} dots`],
    ["Off on a new dot", `${c.heldout_error_cm.toFixed(1)} cm`],
    ["Frames with a guess", res.tracked_pct != null ? `${Math.round(res.tracked_pct)}%` : "–"],
    ["Speed", res.proc_ms != null ? `real time (${Math.round(res.proc_ms)} ms a frame)` : "–"],
  ]) : "";
  $("res-metrics").innerHTML = table(measureRows(res.metrics || {}).map(([k, v]) => [k, `<b>${v}</b>`]));
  $("btn-track").disabled = !S.calibrated;
}

function renderDone() {
  const s = S.summary;
  if (!s) { $("summary").innerHTML = ""; return; }
  $("summary").innerHTML = table([
    ["Length", `${Math.round(s.seconds)} s`],
    ["Face found", `${Math.round(s.tracked_pct)}% of the time`],
    ["Saved to", `<code class="path">${s.csv}</code>`],
  ]);
}

// -- canvas: dots and the gaze dot ---------------------------------------------------------
const canvas = $("stage-canvas");
const ctx = canvas.getContext("2d");

function dot(x, y, r, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) { ctx.lineWidth = 2; ctx.strokeStyle = stroke; ctx.stroke(); }
}

function shrinkingDot(index, elapsedMs, x, y, radius, shrinkMs) {
  if (index !== anchor.index) anchor = { index, t0: performance.now() - elapsedMs };
  const e = performance.now() - anchor.t0;
  const r = radius * (1 + 2 * Math.max(0, 1 - e / Math.max(shrinkMs, 1)));  // pulls the eyes onto the centre
  dot(x, y, r, "#ffffff");
  dot(x, y, 2, "#202020");
}

// The dots can appear anywhere, so a box over the current dot fades out: the recording must
// never have a covered target, and in the replay the dot stays visible.
const OVERLAYS = ["recbox", "replaybox", "panel", "progress", "stage-text"];
function dimOver(xy) {
  for (const id of OVERLAYS) {
    const r = $(id).getBoundingClientRect(), m = 60;
    const covered = xy && xy[0] > r.left - m && xy[0] < r.right + m && xy[1] > r.top - m && xy[1] < r.bottom + m;
    $(id).classList.toggle("dim", Boolean(covered));
  }
}

function draw() {
  requestAnimationFrame(draw);
  if (!STAGE_VIEWS.includes(view)) return;
  const W = innerWidth, H = innerHeight, dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const pxPerCm = S.screen_cm ? W / S.screen_cm[0] : 40;
  const clamp = (v, hi) => Math.min(hi, Math.max(0, v));
  const gazeDot = (g) => dot(clamp((g[0] + 0.5) * W, W), clamp((g[1] + 0.5) * H, H),
    Math.max(10, 0.4 * pxPerCm), "#ff9f1c", "#111");

  if (view === "record" && S.state === "record" && S.record) {
    const s = S.record;
    if (s.kind === "flash") {  // the recorder's white sync flash
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
    }
    if (s.target) shrinkingDot(s.index, s.elapsed_ms, s.target[0] * W, s.target[1] * H, Math.max(5, s.radius_px), s.shrink_ms);
    dimOver(s.target ? [s.target[0] * W, s.target[1] * H] : null);
  }
  if (view === "replay" && S.replay) {  // the recording's dot where it was, and the model's guess
    const p = S.replay;
    if (p.target) dot(p.target[0] * W, p.target[1] * H, Math.max(6, 0.35 * pxPerCm), "#ffffff");
    dimOver(p.target ? [p.target[0] * W, p.target[1] * H] : null);
    if (S.state === "replay" && S.gaze_smooth) gazeDot(S.gaze_smooth);
  }
  if (view === "track") {
    const g = S.gaze_smooth;
    // Test rings: one turns green while the dot is on it (within the measured accuracy).
    const hitCm = Math.max(2.5, S.calib_result ? 0.8 * S.calib_result.heldout_error_cm : 0);
    for (const [rx, ry] of TEST_RINGS) {
      const cx = rx * W, cy = ry * H;
      const hit = g && Math.hypot((g[0] + 0.5) * W - cx, (g[1] + 0.5) * H - cy) < hitCm * pxPerCm;
      ctx.beginPath();
      ctx.arc(cx, cy, 1.2 * pxPerCm, 0, 2 * Math.PI);
      ctx.fillStyle = hit ? "rgba(61,220,132,0.35)" : "rgba(255,255,255,0.05)";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = hit ? "#3ddc84" : "rgba(255,255,255,0.4)";
      ctx.stroke();
    }
    if (g) gazeDot(g);
  }
}
requestAnimationFrame(draw);

// -- actions -------------------------------------------------------------------------
async function openRecord() {
  recordIntro = true;
  render();
  await enterFullscreen();
  render();
}
async function startStage(action) {
  recordIntro = false;
  await enterFullscreen();
  post(action);
}
function leaveStage() {
  recordIntro = false;
  render();
}

$("btn-record").onclick = openRecord;
$("btn-record-again").onclick = openRecord;
$("btn-new").onclick = () => post("reset");
$("btn-predict").onclick = () => startStage("predict");
$("btn-predict-again").onclick = () => startStage("predict");
$("btn-track").onclick = () => startStage("track");
$("btn-again").onclick = () => startStage("track");
$("btn-back-results").onclick = () => post("results");
$("link-app").href = `${APP}/`;
$("btn-quit").onclick = () => {
  if (S.state === "track") post("stop");
  closed = true;
  events.close();
  ["check-video", "panel-video"].forEach((id) => setStream($(id), null));
  setTimeout(() => post("quit"), S.state === "track" ? 300 : 0);  // the engine saves a recording in progress
  document.querySelector("main").classList.add("hidden");
  $("stage").classList.add("hidden");
  $("closed").classList.remove("hidden");
};

// Esc normally leaves full screen before the page sees the key, so leaving full screen
// counts as Esc.
function escape() {
  if (view === "record_intro") leaveStage();
  else if (view === "track") post("stop");
  else if (view === "record" && S.state === "record") post("stop_record");
  else if (view === "replay" && S.state === "replay") post("stop_predict");
}
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) escape(); });
document.addEventListener("visibilitychange", render);

document.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "escape") { escape(); return; }
  if (view === "check" && (k === " " || k === "enter") && S.ready) { e.preventDefault(); openRecord(); }
  else if (view === "record_intro" && k === " ") { e.preventDefault(); startStage("record"); }
  else if (view === "track" && k === "h") { showPanel = !showPanel; render(); }
});
