"""Prove the trained model actually recognizes signs, with no webcam.

Loads the saved model + the processed landmark arrays, evaluates on the held-out
split, and prints accuracy plus a few real example predictions. The webcam path
feeds the *same* landmark vectors into the *same* model, so good held-out
accuracy here is direct evidence the live recognizer works.

Run from the repo root:  python -m scripts.verify_model
With --live, it also replays each held-out video frame by frame through the
live-inference window (what the webcam path actually sees) -- slow, needs the
videos in data/wlasl/videos.
"""
from __future__ import annotations

import json
import sys
from collections import deque

import numpy as np
import torch

from asl import config as C
from asl.model import load_model


def main():
    if not C.MODEL_WEIGHTS.exists():
        raise SystemExit("No trained model yet — run the pipeline first.")

    X = np.load(C.PROCESSED_DIR / "X.npy")
    y = np.load(C.PROCESSED_DIR / "y.npy")
    splits = np.load(C.PROCESSED_DIR / "splits.npy", allow_pickle=True)
    labels = json.loads((C.PROCESSED_DIR / "labels.json").read_text())

    model, model_labels = load_model(device="cpu")
    assert model_labels == labels, "label mismatch between model and processed data"

    # Prefer the WLASL test split; fall back to a held-out slice if it's empty.
    mask = splits == "test"
    if mask.sum() < len(labels):  # too few test samples to be meaningful
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(X))
        mask = np.zeros(len(X), bool)
        mask[idx[: max(len(labels), int(0.2 * len(X)))]] = True
        split_name = "held-out 20%"
    else:
        split_name = "WLASL test"

    Xe = torch.tensor(X[mask], dtype=torch.float32)
    ye = y[mask]
    with torch.no_grad():
        logits = model(Xe)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(1).numpy()

    acc = (preds == ye).mean()
    print(f"Glosses: {len(labels)}  |  clips total: {len(X)}  |  eval set: {split_name} ({mask.sum()})")
    print(f"Held-out accuracy: {acc:.1%}  (random baseline {1/len(labels):.1%})\n")

    print("Sample predictions (true -> predicted @ confidence):")
    shown = 0
    for i in np.where(mask)[0]:
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(X[i:i+1], dtype=torch.float32)), 1)[0]
        conf, idx = float(p.max()), int(p.argmax())
        flag = "ok " if idx == y[i] else "MISS"
        print(f"  [{flag}] {labels[y[i]]:10s} -> {labels[idx]:10s} @ {conf:.0%}")
        shown += 1
        if shown >= 16:
            break

    if "--live" in sys.argv:
        live_replay(model, labels)


def live_replay(model, labels):
    """Stream each WLASL test clip like a webcam (with 1.5 s of rest either side)
    and score the live pipeline three ways:
      * naive:  last SEQ_LEN frames at the sign's end (the original live loop's view)
      * window: the time-based SignWindow at the sign's end
      * live:   the full Recognizer -- is the first word it commits correct?
    """
    import cv2

    from asl.dataset import _select_instances, _video_path
    from asl.infer_live import Recognizer, SignWindow, _softmax_topk
    from asl.landmarks import HolisticExtractor, hands_present

    hits = {"naive": 0, "window": 0, "live": 0}
    n = 0
    for gloss, insts in _select_instances().items():
        for inst in (i for i in insts if i.get("split") == "test"):
            cap = cv2.VideoCapture(str(_video_path(inst["video_id"])))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            start, end = int(inst.get("frame_start", 1)), int(inst.get("frame_end", -1))
            frames = []
            with HolisticExtractor(running_mode="IMAGE") as ex:
                i = 0
                while True:
                    ok, frame = cap.read()
                    i += 1
                    if not ok or (end != -1 and i > end):
                        break
                    if i >= start:
                        vec, result, pose_present = ex(frame)
                        frames.append((vec, pose_present, hands_present(result)))
            cap.release()
            posed = [f[0] for f in frames if f[1]]
            if len(posed) < C.SEQ_LEN:
                continue
            n += 1
            y = labels.index(gloss)

            window = SignWindow()
            for k, (vec, pose_present, _) in enumerate(frames):
                if pose_present:
                    window.push(k / fps, vec)
            hits["window"] += _softmax_topk(model, window.sample(), "cpu", 1)[0][0] == y
            hits["naive"] += _softmax_topk(model, posed[-C.SEQ_LEN:], "cpu", 1)[0][0] == y

            rest = int(1.5 * fps)
            rec = Recognizer(model, labels)
            for k, f in enumerate([frames[0]] * rest + frames + [frames[-1]] * rest):
                rec.step(*f, k / fps)
            hits["live"] += rec.builder.glosses[:1] == [gloss]

    print(f"\nLive replay over {n} test clips (random {1 / len(labels):.1%}):")
    print(f"  last {C.SEQ_LEN} frames at sign end (naive): {hits['naive'] / n:.1%}")
    print(f"  {C.WINDOW_S}s time window at sign end:      {hits['window'] / n:.1%}")
    print(f"  live Recognizer, first committed word: {hits['live'] / n:.1%}")


if __name__ == "__main__":
    main()
