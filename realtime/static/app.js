"use strict";
// The page only displays what the Python engine sends (Server-Sent Events) and posts commands.

const $ = (id) => document.getElementById(id);
const STEPS = ["check", "calib", "track", "done"];
const STAGE_VIEWS = ["intro", "calib", "calibrated", "track"];
const TEST_RINGS = [[0.1, 0.14], [0.9, 0.14], [0.5, 0.5], [0.1, 0.86], [0.9, 0.86]];  // screen fractions

let S = {};             // latest engine snapshot
let stageOpen = false;  // the user opened the full-screen stage
let intro = false;      // calibration instructions are showing (before Space)
let showSmoothed = true;
let showPanel = true;
let anchor = { index: -1, t0: 0 };
let view = "check";
// A command was sent but the engine has not confirmed it yet. Without this the page would
// briefly fall back to a normal view and drop out of full screen.
let pending = null;
let closed = false;     // the user pressed Quit

const events = new EventSource("/events");
events.onmessage = (e) => { S = JSON.parse(e.data); render(); };
events.onerror = () => {
  if (!closed) $("hint").textContent = "Lost the connection to the tracker. Start it again with uv run python app.py.";
};

function post(action) {
  if (action === "calibrate" || action === "track") pending = { state: action === "track" ? "track" : "calib", at: performance.now() };
  return fetch("/api/cmd", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, width_css: innerWidth, height_css: innerHeight, dpr: devicePixelRatio }),
  });
}

// Resolves once in full screen (plus two frames, so innerWidth/innerHeight are the screen's),
// or after at most ~1 s when full screen is refused or never answers (e.g. an embedded view).
async function enterFullscreen() {
  if (document.fullscreenElement) return;
  const request = document.documentElement.requestFullscreen().catch(() => {});
  await Promise.race([request, new Promise((r) => setTimeout(r, 1000))]);
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
}
function exitFullscreen() { if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); }

function setStream(img, url) {  // MJPEG streams only run while visible
  if (url && !img.getAttribute("src")) img.src = url;
  if (!url && img.getAttribute("src")) img.removeAttribute("src");
}

function currentView() {
  if (pending && (S.state === pending.state || performance.now() - pending.at > 2000)) pending = null;
  if (pending) return pending.state;
  if (S.state === "track") return "track";
  if (S.state === "calib" || S.state === "computing") return "calib";
  if (intro) return "intro";
  if (S.state === "calibrated") return stageOpen ? "calibrated" : "check";
  if (S.state === "done") return "done";
  return "check";
}

// ---------------------------------------------------------------------------------
function render() {
  if (!S.state) return;
  view = currentView();
  const step = { check: "check", intro: "calib", calib: "calib", calibrated: "calib", track: "track", done: "done" }[view];
  document.querySelectorAll("#steps li").forEach((li) => {
    const i = STEPS.indexOf(li.dataset.step), cur = STEPS.indexOf(step);
    li.classList.toggle("active", i === cur);
    li.classList.toggle("done", i < cur);
  });

  const onStage = STAGE_VIEWS.includes(view);
  $("view-check").classList.toggle("hidden", view !== "check");
  $("view-done").classList.toggle("hidden", view !== "done");
  $("stage").classList.toggle("hidden", !onStage);
  if (!onStage) exitFullscreen();

  // Each stream holds a connection, and browsers allow only 6 per site, so streams stop
  // whenever they are not on screen (another tab of this page would otherwise hang).
  const visible = document.visibilityState === "visible";
  setStream($("check-video"), visible && view === "check" ? "/video.mjpg" : null);
  setStream($("check-eye"), visible && view === "check" ? "/eye.mjpg" : null);
  setStream($("panel-video"), visible && view === "track" && showPanel ? "/video.mjpg" : null);

  if (view === "check") renderCheck();
  else if (view === "done") renderDone();
  else renderStage();
}

function renderCheck() {
  const c = S.checks || {};
  const good = S.ready && S.hint.startsWith("Looks good");
  $("hint").textContent = S.hint;
  $("hint").classList.toggle("ok", good);
  const size = c.size == null ? "–" : `face is ${Math.round(c.size * 100)}% of the picture width`;
  const rows = [
    ["Face found", c.face, ""],
    ["Eyes open", c.eyes_open, ""],
    ["Distance", c.size_ok, size],
    ["Face in the middle of the picture", c.centred, ""],
    ["Camera speed", c.fps_ok, `${S.fps} fps`],
    ["Model speed", S.proc_ms < 33.4, `${S.proc_ms} ms per frame (30 fps needs ≤ 33)`],
  ];
  $("checks").innerHTML = rows.map(([label, ok, v]) =>
    `<li class="${ok ? "ok" : "bad"}"><span>${label}</span><span class="v">${v}</span></li>`).join("");
  $("btn-calibrate").disabled = !S.ready;
  $("btn-skip").classList.toggle("hidden", !S.calibrated);
  $("check-message").textContent = S.message || "";
  $("mini-caption").textContent = S.calibrated
    ? "The grey box is your screen. This uses your last calibration."
    : "The grey box is your screen. Before calibration this is only roughly right; calibration adjusts it to your eyes.";
  $("setup-info").textContent =
    `Screen ${S.screen_cm[0]} × ${S.screen_cm[1]} cm (reported by the OS) · camera ${S.camera.width}×${S.camera.height} · model ${S.model}`;
}

function overlay(title, html, keys) {
  $("overlay").classList.toggle("hidden", !title);
  if (!title) return;
  $("overlay-title").textContent = title;
  $("overlay-text").innerHTML = html;
  $("overlay-key").innerHTML = keys;
}

function quality(cm, widthCm) {
  const pct = Math.round(100 * cm / widthCm);
  if (cm <= 2.5) return [`Good: about ${pct}% of the screen width.`, "Good enough to tell which part of the screen you look at."];
  if (cm <= 4.5) return [`Okay: about ${pct}% of the screen width.`, "It can tell left from right and top from bottom, but not small objects."];
  return [`Rough: about ${pct}% of the screen width.`,
    "Try again with your face lit from the front, the laptop at eye level, and your head still."];
}

const METHOD_NAMES = {
  "pretrained+none": "the model as it comes, no adjustment",
  "pretrained+offset_scale": "the model as it comes, shifted and scaled to your eyes",
  "pretrained+affine": "the model as it comes, with a full 2-D correction",
  "adapted+none": "the model fine-tuned on your 9 dots",
  "adapted+offset_scale": "the model fine-tuned on your 9 dots, then shifted and scaled",
  "adapted+affine": "the model fine-tuned on your 9 dots, with a full 2-D correction",
};

function renderStage() {
  $("panel").classList.toggle("hidden", !(view === "track" && showPanel));
  $("progress").classList.toggle("hidden", view !== "calib");
  $("keys").classList.toggle("hidden", view !== "track");
  $("banner").classList.toggle("hidden", view !== "track");

  if (view === "intro") {
    const warn = document.fullscreenElement ? "" :
      `<p class="error">Not in full screen. Press <kbd>F11</kbd> first: the dots must cover the whole screen.</p>`;
    overlay("Step 2 · Calibrate",
      `<p>White dots appear one at a time. <strong>Look at the centre of each dot until it moves on.</strong>
       Keep your head still.</p>
       <p>The dots teach the model your eyes. Leaving out one dot at a time then measures how accurate it is.</p>
       <p class="muted">9 dots, about 20 seconds.</p>${warn}`,
      "Press <kbd>Space</kbd> to start · <kbd>Esc</kbd> to go back");
  } else if (view === "calib") {
    overlay(null);
    if (S.state === "computing") {
      $("progress-text").textContent = "Done looking. Working out your calibration (a few seconds)…";
      $("progress-bar").style.width = "100%";
      return;
    }
    const k = S.calib;
    if (!k) return;
    $("progress-text").textContent = `Calibrating: look at the dot · ${k.index + 1} of ${k.total}`;
    $("progress-bar").style.width = `${Math.min(100, 100 * (k.index + Math.min(1, k.elapsed_ms / k.dwell_ms)) / k.total)}%`;
  } else if (view === "calibrated") {
    const r = S.calib_result;
    const failed = S.message ? `<p class="error">${S.message}</p>` : "";
    const [verdict, advice] = quality(r.heldout_error_cm, S.screen_cm[0]);
    overlay("Calibration done ✓",
      `${failed}<p>On each dot, with that dot left out of the calibration, the estimate was off by about</p>
       <p class="big">${r.heldout_error_cm.toFixed(1)} cm</p>
       <p><strong>${verdict}</strong> ${advice}</p>
       <p class="muted small">Used: ${METHOD_NAMES[r.method] || r.method} (the best of 6 ways, measured the same way).</p>
       <p>Next is <strong>live tracking</strong>: an orange dot follows your eyes, and every frame is saved to a CSV file.</p>`,
      "Press <kbd>Space</kbd> to start live tracking · <kbd>C</kbd> calibrate again · <kbd>Esc</kbd> back");
  } else if (view === "track") {
    overlay(null);
    const off = S.gaze && (Math.abs(S.gaze[0]) > 0.55 || Math.abs(S.gaze[1]) > 0.55);
    const sub = $("banner-sub");
    sub.classList.toggle("warn", Boolean(off) || S.status !== "ok");
    sub.textContent = S.status === "no_face" ? "Your face is not visible to the camera."
      : S.status === "blink" ? "Eyes closed."
      : off ? "The estimate is off the screen. If you are looking at the screen, press C to calibrate again."
      : "Test it: look at a ring. It turns green when the dot reaches it.";
    const st = { ok: "Tracking", blink: "Blink", no_face: "No face" }[S.status] || S.status;
    $("panel-status").textContent = st;
    $("panel-status").className = `pill ${S.status}`;
    const t = S.rec ? S.rec.seconds : 0;
    $("panel-rec").textContent = S.rec ?
      `● REC ${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")} · ${S.rec.frames} frames` : "";
    $("panel-speed").textContent = `${S.fps} fps · ${S.proc_ms} ms per frame`;
    $("keys").innerHTML =
      `<kbd>S</kbd> smoothing ${showSmoothed ? "on" : "off"} · <kbd>H</kbd> ${showPanel ? "hide" : "show"} panel · ` +
      `<kbd>C</kbd> recalibrate · <kbd>Esc</kbd> stop and save`;
  }
}

function renderDone() {
  const s = S.summary;
  if (!s) { $("summary").innerHTML = ""; return; }
  const st = s.status || {};
  const rows = [
    ["Session", s.video_id],
    ["Duration", `${s.seconds} s`],
    ["Frames", `${s.frames} (${s.fps} fps)`],
    ["Face and eyes tracked", `${s.tracked_pct}% of frames`],
    ["Blinks / no face", `${st.blink || 0} / ${st.no_face || 0} frames`],
    ["Accuracy (each dot left out in turn)", S.calib_result ? `about ${S.calib_result.heldout_error_cm.toFixed(1)} cm off` : "–"],
    ["Screen", s.screen],
    ["CSV file", `<code>${s.csv}</code>`],
  ];
  $("summary").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
}

// -- canvas: calibration dot and gaze dot ----------------------------------------------
const canvas = $("stage-canvas");
const ctx = canvas.getContext("2d");

function dot(x, y, r, fill, stroke) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) { ctx.lineWidth = 2; ctx.strokeStyle = stroke; ctx.stroke(); }
}

const mini = $("mini");
const mctx = mini.getContext("2d");

function drawMini() {  // the screen as a small map with the live (uncalibrated) gaze dot
  const w = mini.clientWidth, h = mini.clientHeight, dpr = devicePixelRatio || 1;
  if (!w || !h) return;
  if (mini.width !== Math.round(w * dpr)) { mini.width = Math.round(w * dpr); mini.height = Math.round(h * dpr); }
  mctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  mctx.clearRect(0, 0, w, h);
  const g = S.gaze_smooth;
  if (!g) {
    mctx.fillStyle = "#bbb";
    mctx.font = "14px system-ui, sans-serif";
    mctx.textAlign = "center";
    mctx.fillText(S.status === "blink" ? "eyes closed" : "no face", w / 2, h / 2);
    return;
  }
  const x = Math.min(w, Math.max(0, (g[0] + 0.5) * w)), y = Math.min(h, Math.max(0, (g[1] + 0.5) * h));
  mctx.beginPath();
  mctx.arc(x, y, 9, 0, 2 * Math.PI);
  mctx.fillStyle = "#ff9f1c";
  mctx.fill();
  mctx.lineWidth = 2;
  mctx.strokeStyle = "#1b1f24";
  mctx.stroke();
}

function draw() {
  requestAnimationFrame(draw);
  if (view === "check") drawMini();
  if (!STAGE_VIEWS.includes(view)) return;
  const W = innerWidth, H = innerHeight, dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const pxPerCm = S.screen_cm ? W / S.screen_cm[0] : 40;

  if (view === "calib" && S.calib) {
    const k = S.calib;
    if (k.index !== anchor.index) anchor = { index: k.index, t0: performance.now() - k.elapsed_ms };
    const e = performance.now() - anchor.t0;
    const r = Math.max(6, 0.4 * pxPerCm) * (1 + 2 * Math.max(0, 1 - e / k.shrink_ms));  // 4 mm dot, as in eyegaze
    dot(k.target[0] * W, k.target[1] * H, r, "#ffffff");
    dot(k.target[0] * W, k.target[1] * H, 2, "#202020");
  }
  if (view === "track") {
    const clamp = (v, hi) => Math.min(hi, Math.max(0, v));
    const g = showSmoothed ? S.gaze_smooth : S.gaze;
    // Test rings: one turns green while the dot is on it (within the measured accuracy).
    const hitCm = Math.max(2.5, S.calib_result ? 0.8 * S.calib_result.heldout_error_cm : 0);
    for (const [rx, ry] of TEST_RINGS) {
      const cx = rx * W, cy = ry * H;
      const hit = g && Math.hypot((g[0] + 0.5) * W - cx, (g[1] + 0.5) * H - cy) < hitCm * pxPerCm;
      ctx.beginPath();
      ctx.arc(cx, cy, 1.2 * pxPerCm, 0, 2 * Math.PI);
      ctx.fillStyle = hit ? "rgba(24,121,78,0.55)" : "rgba(255,255,255,0.06)";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = hit ? "#3ddc84" : "rgba(255,255,255,0.45)";
      ctx.stroke();
    }
    if (showSmoothed && S.gaze) dot(clamp((S.gaze[0] + 0.5) * W, W), clamp((S.gaze[1] + 0.5) * H, H), 4, "rgba(230,230,230,0.8)");
    if (g) dot(clamp((g[0] + 0.5) * W, W), clamp((g[1] + 0.5) * H, H), Math.max(10, 0.45 * pxPerCm), "#ff9f1c", "#1b1f24");
  }
}
requestAnimationFrame(draw);

// -- actions -------------------------------------------------------------------------
async function openCalibration() {
  stageOpen = true;
  intro = true;
  render();
  await enterFullscreen();
  render();
}
async function startTracking() {
  stageOpen = true;
  intro = false;
  await enterFullscreen();
  post("track");
}
function leaveStage() {
  intro = false;
  stageOpen = false;
  render();
}

$("btn-calibrate").onclick = openCalibration;
$("btn-skip").onclick = startTracking;
$("btn-again").onclick = startTracking;
$("btn-recal").onclick = openCalibration;
$("btn-back").onclick = () => { post("reset"); leaveStage(); };
$("btn-quit").onclick = () => {
  if (S.state === "track") post("stop");
  closed = true;
  events.close();
  ["check-video", "check-eye", "panel-video"].forEach((id) => setStream($(id), null));
  setTimeout(() => post("quit"), S.state === "track" ? 300 : 0);
  document.querySelector("main").classList.add("hidden");
  $("stage").classList.add("hidden");
  $("closed").classList.remove("hidden");
};

// Esc normally leaves full screen before the page sees the key, so leaving full screen
// counts as Esc.
function escape() {
  if (view === "intro" || view === "calibrated") leaveStage();
  else if (view === "calib") post("cancel");
  else if (view === "track") { stageOpen = false; post("stop"); }
}
document.addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) escape(); });
document.addEventListener("visibilitychange", render);

document.addEventListener("keydown", (e) => {
  const k = e.key.toLowerCase();
  if (k === "escape") { escape(); return; }
  if (view === "check" && (k === " " || k === "enter") && S.ready) { e.preventDefault(); openCalibration(); }
  else if (view === "intro" && k === " ") { e.preventDefault(); intro = false; post("calibrate"); }
  else if (view === "calibrated" && k === " ") { e.preventDefault(); post("track"); }
  else if (view === "calibrated" && k === "c") { intro = true; render(); }
  else if (view === "track" && k === "s") { showSmoothed = !showSmoothed; render(); }
  else if (view === "track" && k === "h") { showPanel = !showPanel; render(); }
  else if (view === "track" && k === "c") { post("stop").then(() => { intro = true; render(); }); }
});
