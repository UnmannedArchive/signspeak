"""The live demo: webcam -> landmarks -> LSTM -> word on screen.

Phase 2 adds a sentence layer: committed signs accumulate into a phrase, and
after a short pause (or when you press space) the glosses are sent to Claude and
rendered as fluent English. Translation runs on a background thread so the video
never stalls.

Run from the repo root:  python -m asl.infer_live
Keys:  space = translate now   c = clear sentence   q / Esc = quit
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from . import config as C
from .landmarks import HolisticExtractor, draw_overlay, hands_present
from .translator import Translator


class SignSegmenter:
    """Finds where each sign ends, from hand speed.

    Predicting on every frame commits words mid-sign (the model is often
    confident on half a sign), so instead we wait for the hands to move, then
    settle or drop, and classify that one moment -- the same "whole sign" view
    the training clips give. Pure logic, unit-tested without a model.
    """

    def __init__(self):
        self.signing_since: float | None = None
        self._still_since: float | None = None
        self._recent: deque[float] = deque(maxlen=C.STILL_MEDIAN)

    def update(self, speed: float | None, now: float) -> bool:
        """Feed this frame's hand speed (None = no hand). True = a sign just ended."""
        if speed is None:
            self._recent.clear()
        else:
            self._recent.append(speed)
        if speed is not None and speed > C.MOTION_START:
            if self.signing_since is None:
                self.signing_since = now
            self._still_since = None
            return False
        if self.signing_since is None:
            return False
        # Median of the last few speeds: tracker jitter on a still hand can
        # spike a single frame over MOTION_STILL.
        settled = speed is None or float(np.median(self._recent)) < C.MOTION_STILL
        if not settled:
            self._still_since = None
            return False
        if self._still_since is None:
            self._still_since = now
        # A missing hand counts as "settled" but doesn't end the sign by itself:
        # MediaPipe drops fast-moving hands for a few frames mid-sign.
        if now - self._still_since >= C.STILL_S:
            ended = self._still_since - self.signing_since >= C.MIN_SIGN_S
            self.signing_since = self._still_since = None
            return ended
        return False


class SentenceBuilder:
    """Accumulates committed glosses into a phrase and decides when it's done.

    Pure logic (no camera/model), so it's unit-tested directly. The phrase is
    ready to finalize once no new gloss has arrived for `pause_s` seconds.
    """

    def __init__(self, pause_s: float = C.FINALIZE_PAUSE_S):
        self.pause_s = pause_s
        self.glosses: list[str] = []
        self.last_commit: float | None = None
        self.finalized = False

    def add(self, word: str, now: float) -> None:
        self.glosses.append(word)
        self.last_commit = now
        self.finalized = False

    def should_finalize(self, now: float) -> bool:
        return (
            bool(self.glosses)
            and not self.finalized
            and self.last_commit is not None
            and (now - self.last_commit) >= self.pause_s
        )

    def clear(self) -> None:
        self.glosses = []
        self.last_commit = None
        self.finalized = False


class SignWindow:
    """The last `seconds` of landmark frames, resampled in time to `length`.

    Training squeezes each whole WLASL sign into SEQ_LEN frames. A plain "last
    32 frames" buffer at 30 fps only spans ~1 s, so live signs reached the model
    at 2-3x their training tempo. Sampling by timestamp keeps the tempo matched
    whatever the camera (or browser) frame rate is.
    """

    def __init__(self, seconds: float = C.WINDOW_S, length: int = C.SEQ_LEN):
        self.seconds = seconds
        self.length = length
        self._t: deque[float] = deque()
        self._v: deque[np.ndarray] = deque()

    def push(self, t: float, vec: np.ndarray) -> None:
        self._t.append(t)
        self._v.append(vec)
        while t - self._t[0] > self.seconds:
            self._t.popleft()
            self._v.popleft()

    def fill(self) -> float:
        """Fraction of the window covered by buffered frames (0..1)."""
        if len(self._t) < 2:
            return 0.0
        return min(1.0, (self._t[-1] - self._t[0]) / self.seconds)

    def ready(self) -> bool:
        # Time-based, not a frame count, so slow cameras (3-5 fps) still qualify.
        return len(self._t) >= 4 and self._t[-1] - self._t[0] >= C.READY_S

    def sample(self) -> np.ndarray:
        """(length, FEATURE_DIM) frames evenly spaced in time across the window."""
        ts = np.asarray(self._t)
        targets = np.linspace(ts[0], ts[-1], self.length)
        idx = np.interp(targets, ts, np.arange(len(ts))).round().astype(int)
        return np.stack([self._v[i] for i in idx])

    def clear(self) -> None:
        self._t.clear()
        self._v.clear()


class Recognizer:
    """Per-frame live logic shared by the desktop and web apps. Feed it every
    frame via `step`: it shows live guesses while you sign and commits one word
    when each sign ends."""

    def __init__(self, model, labels: list[str], device: str = "cpu"):
        self.model = model
        self.labels = labels
        self.device = device
        self.window = SignWindow()
        self.segmenter = SignSegmenter()
        self.builder = SentenceBuilder()
        self.word: str | None = None      # last committed sign, for display
        self._prev: tuple[float, np.ndarray] | None = None

    def _hand_speed(self, vec, hand_present: bool, now: float) -> float | None:
        """Fastest hand's mean landmark speed, in shoulder-widths per second."""
        prev, self._prev = self._prev, ((now, vec) if hand_present else None)
        if not hand_present or prev is None or now <= prev[0]:
            return None if not hand_present else 0.0
        speeds = [0.0]
        for sl in (C.LH_SLICE, C.RH_SLICE):
            a, b = prev[1][sl].reshape(-1, 3)[:, :2], vec[sl].reshape(-1, 3)[:, :2]
            if a.any() and b.any():  # zero-filled = hand missing in one frame
                speeds.append(float(np.linalg.norm(b - a, axis=1).mean()))
        return max(speeds) / (now - prev[0])

    def step(self, vec, pose_present: bool, hand_present: bool, now: float):
        """Returns the live top-3 [(label_idx, prob)], or [] when not signing."""
        if pose_present:
            self.window.push(now, vec)
        speed = self._hand_speed(vec, hand_present and pose_present, now)
        ended = self.segmenter.update(speed, now)
        if not self.window.ready() or not (ended or self.segmenter.signing_since):
            return []
        topk = _softmax_topk(self.model, self.window.sample(), self.device, k=3)
        if ended:
            idx, conf = topk[0]
            if conf >= C.CONF_THRESHOLD:
                self.word = self.labels[idx]
                self.builder.add(self.word, now)
        return topk

    def clear(self) -> None:
        self.builder.clear()
        self.word = None


def _softmax_topk(model, seq, device, k=3):
    import torch

    x = torch.tensor(np.asarray(seq)[None], dtype=torch.float32, device=device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.topk(min(k, probs.shape[0]))
    return [(int(i), float(c)) for i, c in zip(idx.tolist(), conf.tolist())]


def main():
    import cv2
    import torch

    from .model import load_model

    if not C.MODEL_WEIGHTS.exists():
        raise SystemExit(
            f"No trained model at {C.MODEL_WEIGHTS}.\n"
            "Build the dataset and train first:\n"
            "  python -m asl.dataset\n  python -m asl.train"
        )

    device = "cpu"  # tiny model; CPU avoids per-frame host<->device transfer cost
    model, labels = load_model(device=device)
    print(f"Loaded model with {len(labels)} glosses: {labels}")

    translator = Translator()
    print("Translator:", "Claude" if translator.available else "offline fallback")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (index 0).")

    extractor = HolisticExtractor(running_mode="VIDEO")
    rec = Recognizer(model, labels, device)
    builder = rec.builder

    # Shared state between the loop and the translation worker thread.
    state_lock = threading.Lock()
    sentence_text = ""
    translating = False

    def translate_async(glosses: list[str]) -> None:
        nonlocal sentence_text, translating
        with state_lock:
            translating = True
            sentence_text = ""
        result = translator.to_sentence(glosses)
        with state_lock:
            sentence_text = result
            translating = False

    start = time.time()
    prev_t = start
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            ts_ms = int((now - start) * 1000)

            # Extract on the raw (unmirrored) frame -- that's how WLASL was filmed.
            vec, result, pose_present = extractor(frame, timestamp_ms=ts_ms)
            topk = rec.step(vec, pose_present, hands_present(result), now)

            # Auto-finalize after a pause.
            if builder.should_finalize(now):
                builder.finalized = True
                threading.Thread(
                    target=translate_async, args=(list(builder.glosses),), daemon=True
                ).start()

            with state_lock:
                cur_sentence, cur_translating = sentence_text, translating

            draw_overlay(frame, result)
            frame = cv2.flip(frame, 1)  # mirror for display only, so it feels natural
            _draw_hud(cv2, frame, rec.word, topk, labels,
                      rec.window.fill(), fps, builder.glosses, cur_sentence, cur_translating)

            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            cv2.imshow("SignSpeak  (space=translate  c=clear  q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                rec.clear()
                with state_lock:
                    sentence_text = ""
                    translating = False
            elif key == ord(" ") and builder.glosses:
                builder.finalized = True
                threading.Thread(
                    target=translate_async, args=(list(builder.glosses),), daemon=True
                ).start()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()


def _draw_hud(cv2, frame, committed, topk, labels, fill, fps,
              glosses, sentence, translating):
    h, w = frame.shape[:2]

    # top banner: current committed word + the building gloss sequence
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    word = committed or "—"
    cv2.putText(frame, word, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                (255, 255, 255), 3, cv2.LINE_AA)
    phrase = " ".join(glosses) if glosses else ""
    cv2.putText(frame, phrase, (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (180, 220, 180), 1, cv2.LINE_AA)

    # bottom banner: the translated English sentence
    if translating or sentence:
        b = frame.copy()
        cv2.rectangle(b, (0, h - 70), (w, h), (15, 30, 45), -1)
        cv2.addWeighted(b, 0.6, frame, 0.4, 0, frame)
        text = "translating…" if translating else sentence
        color = (150, 180, 210) if translating else (255, 255, 255)
        cv2.putText(frame, text, (20, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    color, 2, cv2.LINE_AA)

    # live top-3 guesses (brightest = most confident)
    y0 = h - 110
    if topk:
        for rank, (idx, conf) in enumerate(topk):
            shade = 235 if rank == 0 else 160 - rank * 30
            cv2.putText(frame, f"{labels[idx]:<10s} {conf:4.0%}",
                        (20, y0 + rank * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (shade, shade, shade), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "raise your hands to sign", (20, y0), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (160, 160, 160), 1, cv2.LINE_AA)

    # window fill + fps
    bar_w = int(fill * 180)
    cv2.rectangle(frame, (w - 200, 18), (w - 20, 30), (80, 80, 80), 1)
    cv2.rectangle(frame, (w - 200, 18), (w - 200 + bar_w, 30), (80, 220, 80), -1)
    cv2.putText(frame, f"{fps:4.0f} fps", (w - 110, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
