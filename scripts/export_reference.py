"""Export one animated reference skeleton per sign for the browser demo.

The web demo's practice mode shows visitors how each sign moves. Instead of
re-hosting WLASL video, it plays back the MediaPipe skeleton of one real
training clip per sign (upper body + both hands, x/y only).

For each sign we extract a few training clips at full frame rate, then keep the
one the current model recognizes most confidently, weighted by how often the
hands were actually detected (dropped hands make a poor demo).

Run from the repo root:  python -m scripts.export_reference
Writes web/reference.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from asl import config as C
from asl.dataset import _select_instances, _video_path, resample_sequence
from asl.landmarks import HolisticExtractor
from asl.model import load_model

OUT = C.BASE_DIR / "web" / "reference.json"
CANDIDATES_PER_SIGN = 6
TARGET_FPS = 15
MAX_GAP = 8  # frames; longer hand dropouts stay missing instead of interpolated

# Pose points drawn in the browser: nose, shoulders, elbows, wrists, hips.
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16, 23, 24]
LH0 = C.POSE_DIM
RH0 = C.POSE_DIM + C.LH_DIM


def extract(video_path: Path, start: int, end: int):
    import cv2

    ex = HolisticExtractor(running_mode="IMAGE")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    vecs, idx = [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx < start:
                continue
            if end != -1 and idx > end:
                break
            vec, _r, pose_ok = ex(frame)
            if pose_ok:
                vecs.append(vec)
    finally:
        cap.release()
        ex.close()
    return (np.stack(vecs) if vecs else np.zeros((0, C.FEATURE_DIM), np.float32)), fps


def fill_gaps(hand: np.ndarray) -> list:
    """hand: (T, 21, 2). Linearly interpolate short dropouts; long ones -> None."""
    present = np.abs(hand).sum(axis=(1, 2)) > 0
    out = [None] * len(hand)
    idx = np.flatnonzero(present)
    for t in range(len(hand)):
        if present[t]:
            out[t] = hand[t]
            continue
        before = idx[idx < t]
        after = idx[idx > t]
        if len(before) and len(after) and after[0] - before[-1] <= MAX_GAP:
            a, b = before[-1], after[0]
            w = (t - a) / (b - a)
            out[t] = hand[a] * (1 - w) + hand[b] * w
    return out


def to_frames(seq: np.ndarray) -> list:
    pose = seq[:, : C.POSE_DIM].reshape(-1, C.NUM_POSE, 4)[:, POSE_KEEP, :2]
    lh = fill_gaps(seq[:, LH0:RH0].reshape(-1, C.NUM_HAND, 3)[:, :, :2])
    rh = fill_gaps(seq[:, RH0:].reshape(-1, C.NUM_HAND, 3)[:, :, :2])
    r = lambda a: None if a is None else np.round(a, 3).reshape(-1).tolist()
    return [{"p": r(pose[t]), "l": r(lh[t]), "r": r(rh[t])} for t in range(len(seq))]


def main():
    model, labels = load_model(device="cpu")
    selected = _select_instances()
    out = {"fps": TARGET_FPS, "pose_idx": POSE_KEEP, "signs": {}}

    for gloss in labels:
        insts = [i for i in selected.get(gloss, []) if i.get("split", "train") == "train"]
        best = None
        for inst in insts[:CANDIDATES_PER_SIGN]:
            seq, fps = extract(_video_path(inst["video_id"]),
                               int(inst.get("frame_start", 1)), int(inst.get("frame_end", -1)))
            if len(seq) < 8:
                continue
            with torch.no_grad():
                x = torch.from_numpy(resample_sequence(seq, C.SEQ_LEN)[None]).float()
                prob = torch.softmax(model(x), -1)[0, labels.index(gloss)].item()
            hands = (np.abs(seq[:, LH0:]).reshape(len(seq), 2, -1).sum(-1) > 0).any(1).mean()
            score = prob * hands
            print(f"  {gloss:9s} {inst['video_id']}  p={prob:.2f} hands={hands:.2f}")
            if best is None or score > best[0]:
                best = (score, seq, fps, inst["video_id"])
        if best is None:
            print(f"!! no usable clip for {gloss}")
            continue
        _score, seq, fps, vid = best
        n = max(8, round(len(seq) * TARGET_FPS / fps))
        idx = np.round(np.linspace(0, len(seq) - 1, n)).astype(int)
        out["signs"][gloss] = {"video_id": vid, "frames": to_frames(seq[idx])}
        print(f"== {gloss}: {vid}, {n} frames")

    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
