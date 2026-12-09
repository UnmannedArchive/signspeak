"""Build the iPhone model's training arrays with Apple Vision (macOS only).

Compiles tools/vision_extract together with the app's own PoseFeatures.swift,
runs it over every downloaded WLASL clip for the configured glosses, then turns
the per-frame features into fixed-length training sequences:

    data/vision_frames/<video_id>.npy   per-frame (t, pose_present, 162 features)
    data/processed_vision/{X,y,splits}.npy + labels.json + meta.json

Run from the repo root:  python -m asl.vision_dataset
"""
from __future__ import annotations

import json
import subprocess

import numpy as np

from . import config as C
from . import vision_layout as V
from .dataset import _select_instances, _video_path, resample_sequence

FRAMES_DIR = C.DATA_DIR / "vision_frames"
OUT_DIR = C.DATA_DIR / "processed_vision"
BUILD_DIR = C.BASE_DIR / "build"
EXTRACTOR = BUILD_DIR / "vision_extract"
SWIFT_SOURCES = [
    C.BASE_DIR / "ios" / "SignSpeak" / "Recognition" / "PoseFeatures.swift",
    C.BASE_DIR / "tools" / "vision_extract" / "main.swift",
]


def compile_extractor() -> None:
    newest = max(p.stat().st_mtime for p in SWIFT_SOURCES)
    if EXTRACTOR.exists() and EXTRACTOR.stat().st_mtime >= newest:
        return
    BUILD_DIR.mkdir(exist_ok=True)
    subprocess.run(["swiftc", "-O", "-swift-version", "5", "-suppress-warnings",
                    *map(str, SWIFT_SOURCES), "-o", str(EXTRACTOR)], check=True)


def load_frames(video_id: str):
    """(times, pose_present bool, (n, DIM) features) for one extracted clip."""
    a = np.load(FRAMES_DIR / f"{video_id}.npy")
    return a[:, 0], a[:, 1] > 0.5, a[:, 2:].astype(np.float32)


def extract(selected: dict, force: bool = False) -> None:
    compile_extractor()
    items = []
    for insts in selected.values():
        for i in insts:
            if force or not (FRAMES_DIR / f"{i['video_id']}.npy").exists():
                items.append({"video_id": i["video_id"], "path": str(_video_path(i["video_id"])),
                              "frame_start": int(i.get("frame_start", 1)),
                              "frame_end": int(i.get("frame_end", -1))})
    if not items:
        return
    BUILD_DIR.mkdir(exist_ok=True)
    manifest = BUILD_DIR / "vision_manifest.json"
    manifest.write_text(json.dumps(items))
    print(f"Running Vision over {len(items)} clips…")
    subprocess.run([str(EXTRACTOR), str(manifest), str(FRAMES_DIR)], check=True)


def build(force: bool = False):
    selected = _select_instances()
    extract(selected, force=force)

    labels = sorted(selected)
    X, y, splits, ids = [], [], [], []
    skipped = 0
    for gi, gloss in enumerate(labels):
        for inst in selected[gloss]:
            path = FRAMES_DIR / f"{inst['video_id']}.npy"
            if not path.exists():
                skipped += 1
                continue
            _, posed, feats = load_frames(inst["video_id"])
            seq = feats[posed]
            # Need a real sign's worth of frames with hands in at least some of them.
            if len(seq) < 8 or not any(V.hand_present(v) for v in seq):
                skipped += 1
                continue
            X.append(resample_sequence(seq, C.SEQ_LEN))
            y.append(gi)
            splits.append(inst.get("split", "train"))
            ids.append(inst["video_id"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "X.npy", np.stack(X).astype(np.float32))
    np.save(OUT_DIR / "y.npy", np.array(y, np.int64))
    np.save(OUT_DIR / "splits.npy", np.array(splits, dtype=object))
    (OUT_DIR / "labels.json").write_text(json.dumps(labels, indent=2))
    (OUT_DIR / "meta.json").write_text(json.dumps({"video_ids": ids}))
    counts = dict(zip(*np.unique(splits, return_counts=True)))
    print(f"Saved {len(X)} clips ({skipped} skipped) for {len(labels)} glosses -> {OUT_DIR}")
    print(f"Splits: {counts}")


if __name__ == "__main__":
    import sys

    build(force="--force" in sys.argv)
