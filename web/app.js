// SignSpeak: in-browser ASL recognizer.
// Ports the desktop pipeline (asl/landmarks.py + asl/infer_live.py) to the browser:
//   webcam -> MediaPipe Holistic -> normalized 258-d skeleton -> ONNX model -> word.
// Model files come from scripts/export_onnx.py, reference.json from
// scripts/export_reference.py; constants mirror asl/config.py.
import { FilesetResolver, HolisticLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
// Single-threaded avoids the SharedArrayBuffer / cross-origin-isolation requirement,
// so this works on any static host. The model is tiny, so it costs nothing noticeable.
ort.env.wasm.numThreads = 1;

// Self-hosted copy of Google's float16/1 holistic model (same bytes), so it can
// be cached long-term; Google's bucket only allows an hour.
const HOLISTIC_TASK = "./holistic_landmarker.task";

// --- Constants (mirror asl/config.py) -------------------------------------
const SEQ_LEN = 32;
const FEATURE_DIM = 258;
const NUM_POSE = 33, NUM_HAND = 21;
const L_SHOULDER = 11, R_SHOULDER = 12;
const WINDOW_S = 2.5;
const CONF_THRESHOLD = 0.4;
const MOTION_START = 0.4, MOTION_STILL = 0.2; // shoulder-widths per second
const STILL_MEDIAN = 3, STILL_S = 0.4, MIN_SIGN_S = 0.4;
const READY_S = 1.0; // a window needs at least this much motion history

// Drawing topology (same as asl/landmarks.py).
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const POSE_CONNECTIONS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];

const $ = (id) => document.getElementById(id);
const els = {
  video: $("video"), canvas: $("overlay"), stage: $("stage"),
  msg: $("msg"), msgTitle: $("msgTitle"), msgDetail: $("msgDetail"), loadbar: $("loadbar"), hint: $("hint"),
  readout: $("readout"), targetTag: $("targetTag"), pipCanvas: $("pipCanvas"), inapp: $("inapp"),
  verdict: $("verdict"), verdictWord: $("verdictWord"), verdictNote: $("verdictNote"), sentenceRow: $("sentenceRow"),
  start: $("startBtn"), stop: $("stopBtn"), clear: $("clearBtn"), fps: $("fps"),
  topk: $("topk"), sentence: $("sentence"), bar: $("bar"),
  picker: $("picker"), pickerChips: $("pickerChips"), pickerClose: $("pickerClose"),
  chips: $("chips"), refCanvas: $("refCanvas"), refWord: $("refWord"),
  replay: $("replayBtn"), slow: $("slowBtn"), feedback: $("feedback"), score: $("score"),
};
const ctx = els.canvas.getContext("2d");

let labels = [];
let landmarker = null;
let session = null;
let running = false;
let stream = null;
let modelsReady = null; // Promise, resolves once MediaPipe + ONNX are loaded
const DEBUG = new URLSearchParams(location.search).has("debug");
const IN_APP = /LinkedInApp|FBAN|FBAV|Instagram|Line\//i.test(navigator.userAgent);

// --- Feature math (port of normalize_landmarks) ---------------------------
function normalize(pose, lh, rh, lhOK, rhOK) {
  const out = new Float32Array(FEATURE_DIM);
  const ref = [
    (pose[L_SHOULDER].x + pose[R_SHOULDER].x) / 2,
    (pose[L_SHOULDER].y + pose[R_SHOULDER].y) / 2,
    (pose[L_SHOULDER].z + pose[R_SHOULDER].z) / 2,
  ];
  let width = Math.hypot(pose[L_SHOULDER].x - pose[R_SHOULDER].x, pose[L_SHOULDER].y - pose[R_SHOULDER].y);
  if (width < 1e-6) width = 1.0;

  let o = 0;
  for (const p of pose) {
    out[o++] = (p.x - ref[0]) / width;
    out[o++] = (p.y - ref[1]) / width;
    out[o++] = (p.z - ref[2]) / width;
    out[o++] = p.visibility ?? 0; // pose keeps raw visibility (matches python)
  }
  for (const [hand, ok] of [[lh, lhOK], [rh, rhOK]]) {
    for (let i = 0; i < NUM_HAND; i++) {
      if (ok) {
        out[o++] = (hand[i].x - ref[0]) / width;
        out[o++] = (hand[i].y - ref[1]) / width;
        out[o++] = (hand[i].z - ref[2]) / width;
      } else { o += 3; } // zero-filled
    }
  }
  return out;
}

function softmax(arr) {
  const m = Math.max(...arr);
  const ex = arr.map((v) => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / s);
}

// --- Live logic (port of SignWindow / SignSegmenter / Recognizer) ---------
// Training squeezes a whole sign into SEQ_LEN frames, so we sample the last
// WINDOW_S seconds by time — not the last 32 frames — to keep the tempo matched.
class SignWindow {
  constructor() { this.t = []; this.v = []; }
  push(t, vec) {
    this.t.push(t); this.v.push(vec);
    while (t - this.t[0] > WINDOW_S) { this.t.shift(); this.v.shift(); }
  }
  fill() { return this.t.length < 2 ? 0 : Math.min(1, (this.t.at(-1) - this.t[0]) / WINDOW_S); }
  // Time-based, not a frame count, so slow phones (3-5 fps) still qualify.
  ready() { return this.t.length >= 4 && this.t.at(-1) - this.t[0] >= READY_S; }
  sample() {
    const flat = new Float32Array(SEQ_LEN * FEATURE_DIM);
    const t0 = this.t[0], t1 = this.t.at(-1);
    let j = 0;
    for (let i = 0; i < SEQ_LEN; i++) {
      const target = t0 + ((t1 - t0) * i) / (SEQ_LEN - 1);
      while (j < this.t.length - 1 && Math.abs(this.t[j + 1] - target) <= Math.abs(this.t[j] - target)) j++;
      flat.set(this.v[j], i * FEATURE_DIM);
    }
    return flat;
  }
  clear() { this.t = []; this.v = []; }
}

// Commit one word when each sign *ends* (hands moved, then settled or left the
// frame). Classifying every frame commits words mid-sign.
class SignSegmenter {
  constructor() { this.signingSince = null; this.stillSince = null; this.recent = []; }
  update(speed, now) { // speed = null when no hand; returns true when a sign ended
    if (speed === null) this.recent = [];
    else { this.recent.push(speed); if (this.recent.length > STILL_MEDIAN) this.recent.shift(); }
    if (speed !== null && speed > MOTION_START) {
      if (this.signingSince === null) this.signingSince = now;
      this.stillSince = null;
      return false;
    }
    if (this.signingSince === null) return false;
    // Median of the last few speeds: tracker jitter on a still hand can spike
    // a single frame over MOTION_STILL.
    if (speed !== null && median(this.recent) >= MOTION_STILL) { this.stillSince = null; return false; }
    if (this.stillSince === null) this.stillSince = now;
    // A missing hand counts as settled but doesn't end the sign by itself:
    // MediaPipe drops fast-moving hands for a few frames mid-sign.
    if (now - this.stillSince < STILL_S) return false;
    const ended = this.stillSince - this.signingSince >= MIN_SIGN_S;
    this.signingSince = this.stillSince = null;
    return ended;
  }
}

function median(a) {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Fastest hand's mean landmark speed between two feature vectors.
const LH_OFF = NUM_POSE * 4, RH_OFF = LH_OFF + NUM_HAND * 3;
function handSpeed(a, b, dt) {
  let best = 0;
  for (const off of [LH_OFF, RH_OFF]) {
    const present = (v) => v[off] !== 0 || v[off + 1] !== 0; // zero-filled = no hand
    if (!present(a) || !present(b)) continue;
    let sum = 0;
    for (let i = 0; i < NUM_HAND; i++) {
      const k = off + i * 3;
      sum += Math.hypot(b[k] - a[k], b[k + 1] - a[k + 1]);
    }
    best = Math.max(best, sum / NUM_HAND);
  }
  return best / dt;
}

const win = new SignWindow();
const segmenter = new SignSegmenter();
const glosses = [];
let prev = null; // {t, vec} of the last frame with a hand

// --- Practice state -------------------------------------------------------
const DONE_KEY = "signspeak:matched";
const matched = new Set();
try {
  const saved = JSON.parse(localStorage.getItem(DONE_KEY) || "[]");
  if (Array.isArray(saved)) saved.forEach((w) => matched.add(w));
} catch { /* storage blocked (private mode) or corrupt: keep progress in memory */ }
function saveMatched() {
  try { localStorage.setItem(DONE_KEY, JSON.stringify([...matched])); } catch { /* in-memory only */ }
}
let target = null;
let celebrateUntil = 0; // keep "Got it" on screen briefly after a match

function setTarget(word) {
  target = word;
  celebrateUntil = 0;
  for (const chip of els.chips.children) {
    const on = chip.dataset.word === word;
    chip.setAttribute("aria-checked", String(on));
    chip.tabIndex = on ? 0 : -1;
  }
  els.refWord.textContent = word;
  els.stage.classList.remove("matched");
  els.targetTag.classList.remove("done");
  els.targetTag.textContent = `Sign: ${word} ▾`;
  els.targetTag.setAttribute("aria-label", `Practicing ${word}. Pick another sign`);
  els.targetTag.tabIndex = -1;
  ref.play(word);
  setFeedback("idle");
}

function goNext() {
  const w = nextTarget();
  setTarget(w);
  return w;
}

function setFeedback(kind, read, rank) {
  const fb = els.feedback;
  fb.className = "feedback" + (kind === "idle" ? "" : " " + kind);
  fb.replaceChildren();
  const text = document.createElement("span");
  if (kind === "idle") {
    text.textContent = running
      ? `Your turn: sign “${target}”, then lower your hands.`
      : "Start the camera, then copy the figure. It's flipped like a mirror, same as your camera view.";
  } else if (kind === "match") {
    text.textContent = `Got it. That was “${target}”.`;
  } else if (kind === "close") {
    text.textContent = `Close. It read “${read}”, and “${target}” was its ${rank === 1 ? "second" : "third"} guess. Try once more.`;
  } else {
    text.textContent = read
      ? `It read “${read}”. Watch the figure again and try once more.`
      : "Not sure what that was. Try again, a little slower.";
  }
  fb.append(text);
  if (kind === "match") {
    const next = document.createElement("button");
    next.className = "btn-primary";
    next.textContent = "Next sign";
    next.addEventListener("click", () => {
      const w = goNext();
      els.chips.querySelector(`[data-word="${w}"]`)?.focus();
    });
    fb.append(next);
  }
}

function nextTarget() {
  const left = labels.filter((l) => !matched.has(l) && l !== target);
  const pool = left.length ? left : labels.filter((l) => l !== target);
  return pool[Math.floor(Math.random() * pool.length)];
}

function renderScore() {
  for (const chip of els.chips.children) chip.classList.toggle("done", matched.has(chip.dataset.word));
  els.score.textContent = matched.size
    ? `You've signed ${matched.size} of ${labels.length} words.` + (matched.size === labels.length ? " All of them." : "")
    : "";
}

function judge(ranked) {
  // ranked: [[idx, prob], ...] for the sign that just ended.
  if (!target || performance.now() < celebrateUntil) return null;
  const words = ranked.map(([i]) => labels[i]);
  const [, topConf] = ranked[0];
  if (words[0] === target && topConf >= CONF_THRESHOLD) {
    matched.add(target);
    saveMatched();
    renderScore();
    setFeedback("match");
    // Hold the win until they pick the next sign; later signs still get read.
    celebrateUntil = Infinity;
    els.stage.classList.add("matched");
    els.targetTag.classList.add("done");
    els.targetTag.textContent = "✓ Next sign";
  els.targetTag.setAttribute("aria-label", "Next sign");
    els.targetTag.tabIndex = 0;
    return "match";
  } else if (words.indexOf(target) > 0) {
    setFeedback("close", words[0], words.indexOf(target));
    return "close";
  }
  setFeedback("miss", topConf >= CONF_THRESHOLD ? words[0] : null);
  return "miss";
}

// --- Reference figure (chronophotograph-style playback) --------------------
// Coordinates in reference.json are shoulder-width units, centered between the
// shoulders, y down. The figure is drawn mirrored, matching the selfie view.
const ref = (() => {
  // Drawn on the panel canvas, and on a small picture-in-picture copy that
  // sits on the camera stage on phones. Both canvases share one aspect ratio.
  const views = [
    { c: els.refCanvas, box: [-1.6, 1.6, -2.4, 1.0] }, // headroom for raised hands; 600x638
    { c: els.pipCanvas, box: [-1.3, 1.3, -2.1, 0.66] }, // tighter, same aspect; 300x319
  ].map((v) => ({ ...v, g: v.c.getContext("2d") }));
  let c, g, X0, X1, Y0, Y1; // the view being drawn and its crop
  const TRAIL = 7, HOLD_S = 0.9;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let data = null, frames = null, t0 = 0, raf = 0, speed = 1;

  // The frame where a hand is highest: the clearest still of the sign.
  function peakFrame() {
    let best = 0, bestY = Infinity;
    frames.forEach((f, i) => {
      for (const h of [f.l, f.r]) if (h) for (let k = 1; k < h.length; k += 2) if (h[k] < bestY) { bestY = h[k]; best = i; }
    });
    return best;
  }

  // Mirrored, like the camera view, so visitors copy it with the same hand.
  const px = (x) => ((X1 - x) / (X1 - X0)) * c.width;
  const py = (y) => ((y - Y0) / (Y1 - Y0)) * c.height;
  const pts = (flat) => {
    const out = [];
    for (let i = 0; i < flat.length; i += 2) out.push([px(flat[i]), py(flat[i + 1])]);
    return out;
  };

  function lerpFlat(a, b, w) {
    if (!a || !b) return w < 0.5 ? a : b;
    const out = new Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = a[i] + (b[i] - a[i]) * w;
    return out;
  }
  function frameAt(f) {
    const i = Math.min(Math.floor(f), frames.length - 1), j = Math.min(i + 1, frames.length - 1), w = f - i;
    return { p: lerpFlat(frames[i].p, frames[j].p, w), l: lerpFlat(frames[i].l, frames[j].l, w), r: lerpFlat(frames[i].r, frames[j].r, w) };
  }

  function drawHand(flat, color, alpha, joints) {
    if (!flat) return;
    const p = pts(flat), k = Math.max(c.width / 600, 0.6);
    g.globalAlpha = alpha;
    g.strokeStyle = color; g.fillStyle = color; g.lineWidth = (joints ? 5 : 3) * k; g.lineCap = "round";
    g.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) { g.moveTo(...p[a]); g.lineTo(...p[b]); }
    g.stroke();
    if (joints) for (const q of p) { g.beginPath(); g.arc(q[0], q[1], 4.5 * k, 0, Math.PI * 2); g.fill(); }
    g.globalAlpha = 1;
  }

  function drawBody(flat, lHand, rHand) {
    // pose_idx order: nose, Lsh, Rsh, Lel, Rel, Lwr, Rwr, Lhip, Rhip (MediaPipe's
    // left = the signer's left).
    let [nose, ls, rs, le, re, lw, rw, lh, rh] = pts(flat);
    // End each arm at its hand's wrist when tracked; the pose and hand models
    // don't always agree on where the wrist is.
    if (lHand) lw = [px(lHand[0]), py(lHand[1])];
    if (rHand) rw = [px(rHand[0]), py(rHand[1])];
    const unit = Math.abs(px(1) - px(0)), k = Math.max(c.width / 600, 0.6);
    g.lineCap = "round"; g.lineJoin = "round";
    // torso + neck
    g.strokeStyle = "rgba(17,26,46,0.45)"; g.fillStyle = "rgba(17,26,46,0.06)"; g.lineWidth = 4 * k;
    g.beginPath(); g.moveTo(...ls); g.lineTo(...rs); g.lineTo(...rh); g.lineTo(...lh); g.closePath(); g.fill(); g.stroke();
    const neck = [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2];
    g.beginPath(); g.moveTo(...neck); g.lineTo(nose[0], nose[1] + unit * 0.34); g.stroke();
    // arms, tinted with their hand's color so it's clear which arm moves
    g.lineWidth = 7 * k;
    g.strokeStyle = "rgba(232,163,23,0.45)";
    g.beginPath(); g.moveTo(...ls); g.lineTo(...le); g.lineTo(...lw); g.stroke();
    g.strokeStyle = "rgba(42,75,215,0.45)";
    g.beginPath(); g.moveTo(...rs); g.lineTo(...re); g.lineTo(...rw); g.stroke();
    // head
    g.strokeStyle = "rgba(17,26,46,0.55)"; g.fillStyle = "rgba(17,26,46,0.06)"; g.lineWidth = 4 * k;
    g.beginPath(); g.arc(nose[0], nose[1], unit * 0.34, 0, Math.PI * 2); g.fill(); g.stroke();
  }

  function render(f) {
    for (const v of views) {
      if (v.c.hidden || v.c.offsetParent === null) continue; // not on screen
      c = v.c; g = v.g; [X0, X1, Y0, Y1] = v.box;
      renderView(f);
    }
  }

  function renderView(f) {
    g.clearRect(0, 0, c.width, c.height);
    const cur = frameAt(f);
    drawBody(cur.p, cur.l, cur.r);
    // Trails: earlier positions of each hand, fading out.
    for (let k = TRAIL; k >= 1; k--) {
      const past = f - k * 1.2;
      if (past < 0) continue;
      const fr = frameAt(past), a = 0.22 * (1 - k / (TRAIL + 1));
      drawHand(fr.r, "#2A4BD7", a, false);
      drawHand(fr.l, "#E8A317", a, false);
    }
    drawHand(cur.r, "#2A4BD7", 1, true);
    drawHand(cur.l, "#E8A317", 1, true);
  }

  function loop(now) {
    const fps = data.fps * speed;
    const dur = (frames.length - 1) / fps;
    let t = Math.max(0, (now - t0) / 1000); // rAF timestamps can predate t0
    if (t > dur + HOLD_S) {
      if (reduced) { render(frames.length - 1); return; } // play once
      t0 = now; t = 0;
    }
    render(Math.min(t, dur) * fps);
    raf = requestAnimationFrame(loop);
  }

  return {
    async load() { data = await (await fetch("./reference.json")).json(); },
    play(word) {
      if (!data?.signs[word]) return;
      // Loop only the part where a hand is visible (clips start and end at rest).
      const all = data.signs[word].frames;
      const has = all.map((f) => !!(f.l || f.r));
      const lo = Math.max(0, has.indexOf(true) - 2);
      const hi = Math.min(all.length, has.lastIndexOf(true) + 3);
      frames = hi - lo >= 6 ? all.slice(lo, hi) : all;
      cancelAnimationFrame(raf);
      // Open on the sign's key pose (reduced motion: just show that pose).
      t0 = performance.now() - (peakFrame() / (data.fps * speed)) * 1000;
      if (reduced) { render(peakFrame()); return; }
      raf = requestAnimationFrame(loop);
    },
    replay() { if (frames) { cancelAnimationFrame(raf); t0 = performance.now(); raf = requestAnimationFrame(loop); } },
    redraw() { if (frames && reduced) render(peakFrame()); },
    setSpeed(s) { speed = s; this.replay(); },
  };
})();

// --- Init -----------------------------------------------------------------
function showMsg(title, detail, { loading = false, button = true, overVideo = false } = {}) {
  els.msg.hidden = false;
  els.msgTitle.textContent = title;
  els.msgDetail.textContent = detail;
  els.loadbar.hidden = !loading;
  els.start.hidden = !button;
  els.msg.classList.toggle("over-video", overVideo);
}

async function init() {
  // The practice panel works before the camera or the models are ready.
  try {
    [labels] = await Promise.all([(await fetch("./labels.json")).json(), ref.load()]);
  } catch (e) {
    console.error(e);
    showMsg("Couldn't load the demo", "Check your connection and reload the page.");
    return;
  }
  for (const word of labels) {
    const b = document.createElement("button");
    b.className = "chip"; b.dataset.word = word; b.textContent = word;
    b.setAttribute("role", "radio");
    b.setAttribute("aria-checked", "false");
    b.tabIndex = -1;
    b.addEventListener("click", () => setTarget(word));
    els.chips.append(b);
  }
  // One tab stop for the whole group; arrow keys move between signs.
  els.chips.addEventListener("keydown", (e) => {
    const keys = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    const i = (labels.indexOf(target) + keys[e.key] + labels.length) % labels.length;
    setTarget(labels[i]);
    els.chips.children[i].focus();
  });
  renderScore();
  setTarget(labels.includes("yes") ? "yes" : labels[0]);

  if (!navigator.mediaDevices?.getUserMedia) {
    showMsg("This browser can't use a camera here", "Open the page in Chrome, Safari or Firefox.", { button: false });
    return;
  }
  els.inapp.hidden = !IN_APP;
  els.start.disabled = false; // the camera can start while the models finish loading
  modelsReady = loadModels();
}

async function loadModels() {
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
    );
    [landmarker, session] = await Promise.all([
      HolisticLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: HOLISTIC_TASK },
        runningMode: "VIDEO",
        minPoseDetectionConfidence: 0.5,
        minPoseLandmarksConfidence: 0.5,
        minHandLandmarksConfidence: 0.5,
      }),
      ort.InferenceSession.create("./sign_lstm.onnx", { executionProviders: ["wasm"] }),
    ]);
    return true;
  } catch (e) {
    console.error(e);
    if (running) stop();
    showMsg("The hand tracker didn't load", "Reload the page. If it keeps failing, try Chrome on a laptop.", { button: false });
    return false;
  }
}

async function start() {
  if (els.start.dataset.mode === "copy") {
    try { await navigator.clipboard.writeText(location.href); } catch { /* ignore */ }
    showMsg("Link copied", "Paste it into Safari or Chrome to use your camera.");
    return;
  }
  els.start.disabled = true;
  showMsg("Waiting for camera access", "Allow the camera when your browser asks.", { button: false });
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false,
    });
    els.video.srcObject = stream;
    await els.video.play();
  } catch (e) {
    console.error(e);
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    els.video.srcObject = null;
    const denied = e.name === "NotAllowedError" || e.name === "SecurityError";
    const inApp = IN_APP;
    if (inApp) {
      showMsg("This app's browser blocked the camera", "Tap ••• then Open in browser. Or copy the link and paste it into Safari or Chrome.");
      els.inapp.hidden = true;
      els.start.dataset.mode = "copy"; els.start.textContent = "Copy link";
    } else {
      showMsg(
        denied ? "Camera access is blocked" : e.name === "NotFoundError" ? "No camera found" : "The camera didn't start",
        denied ? "Allow the camera for this site in your browser's address bar, then press Start camera again."
          : "Close other apps that use the camera, then press Start camera again."
      );
    }
    els.start.disabled = false;
    return;
  }
  const { videoWidth: w, videoHeight: h } = els.video;
  els.canvas.width = w; els.canvas.height = h;
  els.stage.style.aspectRatio = `${w} / ${h}`;
  els.readout.hidden = false;
  els.targetTag.hidden = !target;
  els.pipCanvas.hidden = false;
  els.bar.hidden = false; els.stop.focus();
  els.stage.classList.add("running");
  els.fps.hidden = !DEBUG;
  running = true;
  if (!landmarker || !session) {
    const epoch = cameraEpoch;
    showMsg("Camera's on", "Finishing loading the hand tracker…", { loading: true, button: false, overVideo: true });
    if (!(await modelsReady) || epoch !== cameraEpoch) return; // stopped while loading
  }
  els.msg.hidden = true;
  ref.redraw();
  // Phones pause the camera when the page is backgrounded or the track dies.
  for (const t of stream.getVideoTracks()) t.addEventListener("ended", () => running && stop());
  if (target) setFeedback("idle");
  scheduleFrame();
}

function stop() {
  running = false;
  cameraEpoch++;
  if (frameId !== null) {
    if (hasRVFC) els.video.cancelVideoFrameCallback(frameId); else cancelAnimationFrame(frameId);
    frameId = null;
  }
  lastRanked = []; lastVideoTime = -1;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  els.video.srcObject = null;
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  win.clear(); prev = null; segmenter.signingSince = segmenter.stillSince = null;
  els.readout.hidden = true; els.hint.hidden = true; els.pipCanvas.hidden = true; els.verdict.hidden = true;
  els.stage.classList.remove("reading");
  const hadFocus = document.activeElement === els.stop;
  els.bar.hidden = true; els.start.disabled = false;
  els.stage.classList.remove("running");
  if (hadFocus) els.start.focus();
  els.fps.textContent = "";
  renderTopk([]);
  showMsg("Camera off", "Press Start camera to keep going.");
  if (target) setFeedback("idle");
}

// Run once per *new camera frame*. requestAnimationFrame fires at the display's
// rate (60-120 Hz), which would feed the same frame to the model 2-4 times.
const hasRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let lastVideoTime = -1, lastTs = -1, fps = 0, prevT = performance.now(), slowSince = null;

let frameId = null, cameraEpoch = 0;

function scheduleFrame() {
  if (!running) return;
  frameId = hasRVFC ? els.video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(onFrame);
}

function onFrame() {
  frameId = null;
  if (!running) return;
  if (els.video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && els.video.currentTime !== lastVideoTime) {
    lastVideoTime = els.video.currentTime;
    try {
      processFrame();
    } catch (e) {
      console.error(e);
      fail();
      return;
    }
  }
  scheduleFrame();
}

function fail() {
  stop();
  showMsg("Recognition stopped unexpectedly", "Press Start camera to try again, or reload the page.");
}

// Phones suspend the camera in background tabs: stop cleanly, then pick up
// where they left off when the tab comes back.
let resumeOnVisible = false;
document.addEventListener("visibilitychange", () => {
  if (document.hidden && running) {
    resumeOnVisible = true;
    stop();
    showMsg("Paused", "The camera stops while this tab is in the background.");
  } else if (!document.hidden && resumeOnVisible) {
    resumeOnVisible = false;
    start();
  }
});

function first(arr) {
  if (!arr || arr.length === 0) return null;
  return Array.isArray(arr[0]) ? arr[0] : arr; // handle [[...]] vs [...]
}

function processFrame() {
  const now = performance.now();
  const tsMs = Math.max(lastTs + 1, Math.round(now)); // MediaPipe needs increasing timestamps
  lastTs = tsMs;
  const nowS = now / 1000;

  const res = landmarker.detectForVideo(els.video, tsMs);
  const pose = first(res.poseLandmarks);
  const lh = first(res.leftHandLandmarks);
  const rh = first(res.rightHandLandmarks);
  const poseOK = pose?.length === NUM_POSE;
  const lhOK = lh?.length === NUM_HAND;
  const rhOK = rh?.length === NUM_HAND;

  draw(poseOK && pose, lhOK && lh, rhOK && rh);

  let speed = null;
  if (poseOK) {
    const vec = normalize(pose, lh, rh, lhOK, rhOK);
    win.push(nowS, vec);
    if (lhOK || rhOK) {
      speed = prev && nowS > prev.t ? handSpeed(prev.vec, vec, nowS - prev.t) : 0;
      prev = { t: nowS, vec };
    } else prev = null;
  } else prev = null;
  const wasSigning = segmenter.signingSince !== null;
  const ended = segmenter.update(speed, nowS);
  const signing = segmenter.signingSince !== null;
  if (signing && !wasSigning) signTarget = target; // grade against what they set out to sign

  const hint = !poseOK ? "Move back so your shoulders show"
    : signing ? "Reading… drop your hands when done"
    : !(lhOK || rhOK) ? (target && celebrateUntil !== Infinity ? `Raise your hands and sign “${target}”` : "Hands up to sign") : "";
  els.hint.textContent = hint;
  els.hint.hidden = !hint;
  els.stage.classList.toggle("reading", signing);

  if (ended && !win.ready()) {
    renderTopk([]);
    if (target) setFeedback("miss");
  } else if (win.ready() && (ended || signing)) infer(ended);
  else if (!signing) renderTopk(lastRanked);

  const dt = (now - prevT) / 1000; prevT = now;
  if (dt > 0) fps = 0.9 * fps + 0.1 / dt;
  slowSince = fps < 5 ? (slowSince ?? nowS) : null;
  if (slowSince !== null && nowS - slowSince > 4 && !signing) {
    els.hint.textContent = "This device is running slowly. Sign slower";
    els.hint.hidden = false;
  }
  els.fps.textContent = fps.toFixed(0) + " fps";
}

// Live bars may skip frames while a run is in flight, but a finished sign never
// does: its window is sampled the moment it ends and queued with the target it
// was signed for, so a late result can't grade the wrong motion or word.
let inferBusy = false, pendingCommit = null, lastRanked = [], signTarget = null;
async function infer(commit, queued = null) {
  const job = queued || { sample: win.sample(), target: signTarget ?? target, epoch: cameraEpoch };
  if (inferBusy) { if (commit) pendingCommit = job; return; }
  inferBusy = true;
  try {
    const tensor = new ort.Tensor("float32", job.sample, [1, SEQ_LEN, FEATURE_DIM]);
    const out = await session.run({ landmarks: tensor });
    if (job.epoch !== cameraEpoch) return; // camera stopped meanwhile
    const probs = softmax(Array.from(out.logits.data));
    const ranked = probs.map((p, i) => [i, p]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    renderTopk(ranked);

    if (commit) {
      lastRanked = ranked;
      const [topIdx, topConf] = ranked[0];
      if (topConf >= CONF_THRESHOLD) {
        glosses.push(labels[topIdx]);
        renderSentence();
      }
      const verdict = job.target === target ? judge(ranked) : null;
      showVerdict(topConf >= CONF_THRESHOLD ? labels[topIdx] : null, verdict);
    }
  } catch (e) {
    console.error(e);
    fail();
  } finally {
    inferBusy = false;
    if (pendingCommit) { const next = pendingCommit; pendingCommit = null; infer(true, next); }
  }
}

// --- Rendering ------------------------------------------------------------
let verdictTimer = 0;
function showVerdict(word, kind) {
  clearTimeout(verdictTimer);
  els.verdict.className = "verdict" + (kind === "match" ? " match" : "");
  els.verdictWord.textContent = word || "?";
  els.verdictNote.textContent = kind === "match" ? "✓ Got it"
    : kind === "close" ? `Close. Try “${target}” again`
    : kind === "miss" ? `Not “${target}” yet`
    : word ? "" : "Not sure. Try a little slower";
  els.verdict.hidden = false;
  verdictTimer = setTimeout(() => {
    els.verdict.hidden = true;
    els.stage.classList.remove("matched"); // later free reads aren't successes
  }, kind === "match" ? 2600 : 1800);
}

function draw(pose, lh, rh) {
  const { width: w, height: h } = els.canvas;
  ctx.clearRect(0, 0, w, h);
  const line = (pts, conns, color, r) => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.5;
    for (const [a, b] of conns) {
      ctx.beginPath(); ctx.moveTo(pts[a].x * w, pts[a].y * h); ctx.lineTo(pts[b].x * w, pts[b].y * h); ctx.stroke();
    }
    for (const p of pts) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, r, 0, 2 * Math.PI); ctx.fill(); }
  };
  // Same colors as the reference figure: the signer's right hand is cobalt.
  // MediaPipe's "left"/"right" hand labels are from the signer's point of view.
  if (pose) line(pose.slice(0, 25), POSE_CONNECTIONS, "rgba(255,255,255,0.55)", 2.5);
  if (rh) line(rh, HAND_CONNECTIONS, "#7D95FF", 3);
  if (lh) line(lh, HAND_CONNECTIONS, "#F2B83A", 3);
}

function renderTopk(ranked) {
  els.topk.replaceChildren(...ranked.map(([i, p]) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<span></span><span class="track"><span class="fill"></span></span><span class="pct"></span>`;
    row.children[0].textContent = labels[i];
    row.querySelector(".fill").style.width = (p * 100).toFixed(0) + "%";
    row.children[2].textContent = (p * 100).toFixed(0) + "%";
    return row;
  }));
}

function renderSentence() {
  const empty = glosses.length === 0;
  els.sentence.textContent = empty ? "Words you sign collect here." : glosses.join(" ");
  els.sentence.classList.toggle("empty", empty);
  els.clear.hidden = empty;
  els.sentenceRow.hidden = glosses.length < 2;
}

els.start.addEventListener("click", start);
els.stop.addEventListener("click", stop);
els.clear.addEventListener("click", () => {
  glosses.length = 0;
  renderSentence();

});
els.replay.addEventListener("click", () => ref.replay());
els.targetTag.addEventListener("click", () => {
  if (els.targetTag.classList.contains("done")) goNext();
  else openPicker();
});
// Phones: pick a sign without scrolling away from the camera.
function openPicker() {
  els.pickerChips.replaceChildren(...labels.map((w) => {
    const b = document.createElement("button");
    b.className = "chip" + (matched.has(w) ? " done" : "");
    b.textContent = w;
    b.setAttribute("aria-checked", String(w === target));
    b.addEventListener("click", () => { setTarget(w); els.picker.close(); });
    return b;
  }));
  els.picker.showModal();
  els.pickerChips.querySelector('[aria-checked="true"]')?.focus();
}
els.pickerClose.addEventListener("click", () => els.picker.close());
els.slow.addEventListener("click", () => {
  const on = els.slow.getAttribute("aria-pressed") !== "true";
  els.slow.setAttribute("aria-pressed", String(on));
  els.slow.textContent = on ? "Normal speed" : "Slow";
  ref.setSpeed(on ? 0.5 : 1);
});

init();
