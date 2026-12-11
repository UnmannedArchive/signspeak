"""Turn WLASL videos into landmark-sequence training arrays.

Reads WLASL_v0.3.json, keeps the configured glosses that actually have videos on
disk, runs HolisticExtractor over each clip, resamples to SEQ_LEN frames, and
writes X.npy / y.npy / splits.npy / labels.json into data/processed.

See the README for how to obtain the WLASL videos (Kaggle "wlasl-processed").
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config as C
from .landmarks import HolisticExtractor

_SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def resample_sequence(seq: np.ndarray, length: int = C.SEQ_LEN) -> np.ndarray:
    """Resample a (n, F) sequence to exactly (length, F) by uniform index sampling.

    Upsamples short clips (repeats frames) and downsamples long ones. Empty
    input yields zeros.
    """
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim != 2:
        raise ValueError(f"expected (n, F) sequence, got shape {seq.shape}")
    n = seq.shape[0]
    if n == 0:
        return np.zeros((length, seq.shape[1]), np.float32)
    if n == length:
        return seq
    idx = np.linspace(0, n - 1, length).round().astype(int)
    return seq[idx]


def _video_path(video_id: str) -> Path | None:
    for ext in (".mp4", ".mkv", ".webm", ".avi", ".mov"):
        p = C.WLASL_VIDEO_DIR / f"{video_id}{ext}"
        if p.exists():
            return p
    return None


def _select_instances() -> dict[str, list[dict]]:
    """Map each wanted gloss -> list of instances whose video file exists."""
    entries = json.loads(C.WLASL_JSON.read_text())
    wanted = set(C.GLOSSES)
    available: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        gloss = entry["gloss"]
        if gloss not in wanted:
            continue
        for inst in entry["instances"]:
            if _video_path(inst["video_id"]) is not None:
                available[gloss].append(inst)
    # Some WLASL IDs point to the same frames, occasionally across splits.
    # Retain the official test instance in preference to its training copy.
    selected = {}
    for gloss, instances in available.items():
        seen = {}
        for inst in sorted(instances, key=lambda i: _SPLIT_PRIORITY.get(i.get("split"), 2)):
            key = (inst.get("url") or inst["video_id"],
                   inst.get("frame_start", 1), inst.get("frame_end", -1))
            seen.setdefault(key, inst["video_id"])
        keep = set(seen.values())
        if len(keep) >= C.MIN_SAMPLES_PER_GLOSS:
            selected[gloss] = [i for i in instances if i["video_id"] in keep]
    return selected


def unique_sequence_rows(X, y, splits):
    """Some different dictionary URLs decode to identical landmark sequences."""
    keep = {}
    for i in sorted(range(len(X)), key=lambda i: _SPLIT_PRIORITY.get(splits[i], 2)):
        key = (y[i], hashlib.sha256(X[i].tobytes()).digest())
        keep.setdefault(key, i)
    return sorted(keep.values())


def _clip_to_sequence(video_path: Path, frame_start: int, frame_end: int) -> np.ndarray:
    import cv2

    # Fresh extractor per clip: IMAGE mode treats frames independently, and a new
    # landmarker per video keeps no calculator state (segmentation smoothing,
    # tracking) across clips that differ in resolution.
    extractor = HolisticExtractor(running_mode="IMAGE")
    try:
        cap = cv2.VideoCapture(str(video_path))
        vectors = []
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx < frame_start:
                continue
            if frame_end != -1 and frame_idx > frame_end:
                break
            vec, _result, pose_present = extractor(frame)
            if pose_present:
                vectors.append(vec)
        cap.release()
    finally:
        extractor.close()
    if not vectors:
        return np.zeros((0, C.FEATURE_DIM), np.float32)
    return resample_sequence(np.stack(vectors), C.SEQ_LEN)


def build():
    from tqdm import tqdm

    if not C.WLASL_JSON.exists():
        raise SystemExit(f"Missing {C.WLASL_JSON}. See README for WLASL setup.")

    selected = _select_instances()
    if not selected:
        raise SystemExit(
            "No glosses had enough downloaded videos. Check data/wlasl/videos "
            "and config.GLOSSES / MIN_SAMPLES_PER_GLOSS."
        )

    labels = sorted(selected.keys())
    label_to_idx = {g: i for i, g in enumerate(labels)}
    print(f"Building dataset for {len(labels)} glosses: {labels}")

    X, y, splits, video_ids = [], [], [], []
    for gloss in labels:
        for inst in tqdm(selected[gloss], desc=gloss, leave=False):
            vpath = _video_path(inst["video_id"])
            seq = _clip_to_sequence(
                vpath,
                int(inst.get("frame_start", 1)),
                int(inst.get("frame_end", -1)),
            )
            if seq.shape[0] != C.SEQ_LEN:
                continue  # no pose detected anywhere in the clip
            X.append(seq)
            y.append(label_to_idx[gloss])
            splits.append(inst.get("split", "train"))
            video_ids.append(inst["video_id"])

    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    splits = np.array(splits, dtype=object)
    rows = unique_sequence_rows(X, y, splits)
    X, y, splits = X[rows], y[rows], splits[rows]

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(C.PROCESSED_DIR / "X.npy", X)
    np.save(C.PROCESSED_DIR / "y.npy", y)
    np.save(C.PROCESSED_DIR / "splits.npy", splits)
    np.save(C.PROCESSED_DIR / "video_ids.npy", np.asarray(video_ids)[rows])
    (C.PROCESSED_DIR / "labels.json").write_text(json.dumps(labels, indent=2))
    print(f"\nSaved {len(X)} clips -> {C.PROCESSED_DIR}")
    print(f"Splits: {dict(zip(*np.unique(splits, return_counts=True)))}")


if __name__ == "__main__":
    build()
