// SignSpeak — in-browser ASL recognizer.
// Ports the desktop pipeline (asl/landmarks.py + asl/infer_live.py) to the browser:
//   webcam -> MediaPipe Holistic -> normalized 258-d skeleton -> ONNX LSTM -> word.
// The model files come from scripts/export_onnx.py; constants mirror asl/config.py.
import { FilesetResolver, HolisticLandmarker } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
// Single-threaded avoids the SharedArrayBuffer / cross-origin-isolation requirement,
// so this works on any static host. The model is tiny — no meaningful perf cost.
ort.env.wasm.numThreads = 1;

const HOLISTIC_TASK =
  "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task";

// --- Constants (mirror asl/config.py) -------------------------------------
const SEQ_LEN = 32;
const FEATURE_DIM = 258;
const NUM_POSE = 33, NUM_HAND = 21;
const L_SHOULDER = 11, R_SHOULDER = 12;
const WINDOW_S = 2.5;
const CONF_THRESHOLD = 0.4;
const MOTION_START = 0.8, MOTION_STILL = 0.3; // shoulder-widths per second
const STILL_S = 0.7, MIN_SIGN_S = 0.4;

// Drawing topology (same as asl/landmarks.py).
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];
const POSE_CONNECTIONS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];

const els = {
  video: document.getElementById("video"),
  canvas: document.getElementById("overlay"),
  msg: document.getElementById("msg"),
  hint: document.getElementById("hint"),
  start: document.getElementById("startBtn"),
  clear: document.getElementById("clearBtn"),
  word: document.getElementById("word"),
  topk: document.getElementById("topk"),
  phrase: document.getElementById("phrase"),
  vocab: document.getElementById("vocab"),
  fps: document.getElementById("fps"),
  dot: document.getElementById("dot"),
};
const ctx = els.canvas.getContext("2d");

let labels = [];
let landmarker = null;
let session = null;
let running = false;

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
  ready() { return this.t.length >= SEQ_LEN / 4; }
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
  constructor() { this.signingSince = null; this.stillSince = null; }
  update(speed, now) { // speed = null when no hand; returns true when a sign ended
    if (speed !== null && speed > MOTION_START) {
      if (this.signingSince === null) this.signingSince = now;
      this.stillSince = null;
      return false;
    }
    if (this.signingSince === null) return false;
    if (speed !== null && speed >= MOTION_STILL) { this.stillSince = null; return false; }
    if (this.stillSince === null) this.stillSince = now;
    // A missing hand counts as settled but doesn't end the sign by itself:
    // MediaPipe drops fast-moving hands for a few frames mid-sign.
    if (now - this.stillSince < STILL_S) return false;
    const ended = this.stillSince - this.signingSince >= MIN_SIGN_S;
    this.signingSince = this.stillSince = null;
    return ended;
  }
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

// --- Init -----------------------------------------------------------------
async function init() {
  try {
    labels = await (await fetch("./labels.json")).json();
    els.vocab.innerHTML = labels.map((l) => `<span class="chip">${l}</span>`).join("");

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

    if (!navigator.mediaDevices?.getUserMedia) {
      els.msg.textContent = "This browser can't open a camera here. Try Chrome, Safari, or Firefox over https.";
      return;
    }
    els.msg.textContent = "Click “Start camera” and allow access.";
    els.start.disabled = false;
  } catch (e) {
    console.error(e);
    els.msg.textContent = "Failed to load the model: " + e.message;
  }
}

async function start() {
  els.start.disabled = true;
  els.msg.textContent = "Requesting camera…";
  try {
    els.video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 }, audio: false,
    });
    await els.video.play();
  } catch (e) {
    els.msg.textContent = "Camera access was blocked. Allow the camera for this site and reload.";
    els.start.disabled = false;
    return;
  }
  els.canvas.width = els.video.videoWidth;
  els.canvas.height = els.video.videoHeight;
  els.msg.style.display = "none";
  els.dot.classList.add("live");
  running = true;
  scheduleFrame();
}

// Run once per *new camera frame*. requestAnimationFrame fires at the display's
// rate (60–120 Hz), which would feed the same frame to the model 2–4 times.
const hasRVFC = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
let lastVideoTime = -1, lastTs = -1, fps = 0, prevT = performance.now();

function scheduleFrame() {
  if (hasRVFC) els.video.requestVideoFrameCallback(onFrame);
  else requestAnimationFrame(onFrame);
}

function onFrame() {
  if (!running) return;
  if (els.video.currentTime !== lastVideoTime) {
    lastVideoTime = els.video.currentTime;
    processFrame();
  }
  scheduleFrame();
}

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
  const ended = segmenter.update(speed, nowS);

  els.hint.textContent = !poseOK ? "Step back so your shoulders are in frame"
    : !(lhOK || rhOK) && segmenter.signingSince === null ? "Raise your hands to sign" : "";
  els.hint.hidden = !els.hint.textContent;

  if (win.ready() && (ended || segmenter.signingSince !== null)) infer(ended);
  else if (segmenter.signingSince === null) renderTopk([]);

  const dt = (now - prevT) / 1000; prevT = now;
  if (dt > 0) fps = 0.9 * fps + 0.1 / dt;
  els.fps.textContent = fps.toFixed(0) + " fps";
}

let inferBusy = false, pendingCommit = false;
async function infer(commit) {
  if (inferBusy) { pendingCommit ||= commit; return; } // live bars may skip; commits wait
  inferBusy = true;
  try {
    const tensor = new ort.Tensor("float32", win.sample(), [1, SEQ_LEN, FEATURE_DIM]);
    const out = await session.run({ landmarks: tensor });
    const probs = softmax(Array.from(out.logits.data));
    const ranked = probs.map((p, i) => [i, p]).sort((a, b) => b[1] - a[1]).slice(0, 3);

    const [topIdx, topConf] = ranked[0];
    if (commit && topConf >= CONF_THRESHOLD) {
      glosses.push(labels[topIdx]);
      els.word.textContent = labels[topIdx]; els.word.classList.remove("empty");
    }
    renderTopk(ranked);
    renderPhrase();
  } finally {
    inferBusy = false;
    if (pendingCommit) { pendingCommit = false; infer(true); }
  }
}

// --- Rendering ------------------------------------------------------------
function draw(pose, lh, rh) {
  const { width: w, height: h } = els.canvas;
  ctx.clearRect(0, 0, w, h);
  const line = (pts, conns, color, r) => {
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2;
    for (const [a, b] of conns) {
      ctx.beginPath(); ctx.moveTo(pts[a].x * w, pts[a].y * h); ctx.lineTo(pts[b].x * w, pts[b].y * h); ctx.stroke();
    }
    for (const p of pts) { ctx.beginPath(); ctx.arc(p.x * w, p.y * h, r, 0, 2 * Math.PI); ctx.fill(); }
  };
  if (pose) line(pose.slice(0, 25), POSE_CONNECTIONS, "rgba(96,165,250,0.8)", 2.5);
  if (lh) line(lh, HAND_CONNECTIONS, "#34d399", 3);
  if (rh) line(rh, HAND_CONNECTIONS, "#fbbf24", 3);
}

function renderTopk(ranked) {
  els.topk.innerHTML = ranked.map(([i, p]) => `
    <div class="bar-row">
      <span class="name">${labels[i]}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(p * 100).toFixed(0)}%"></span></span>
      <span class="pct">${(p * 100).toFixed(0)}%</span>
    </div>`).join("");
}

function renderPhrase() {
  if (glosses.length === 0) return;
  els.phrase.textContent = glosses.join(" ");
  els.phrase.classList.remove("empty");
}

els.start.addEventListener("click", start);
els.clear.addEventListener("click", () => {
  glosses.length = 0;
  els.phrase.textContent = "Signs you commit will collect here.";
  els.phrase.classList.add("empty");
  els.word.textContent = "—"; els.word.classList.add("empty");
});

init();
