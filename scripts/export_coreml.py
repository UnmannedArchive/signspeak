"""Export the iPhone model (asl/train_vision.py) to Core ML.

Writes ios/SignSpeak/Resources/SignLSTM.mlpackage (input "landmarks"
(1, 32, 162) float32 -> output "logits" = log of the ensemble's mean
probabilities) plus labels.json, then checks Core ML agrees with PyTorch.

Run from the repo root:  python -m scripts.export_coreml
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import torch

from asl import config as C
from asl import vision_layout as V
from asl.train_vision import load_ensemble

RES = C.BASE_DIR / "ios" / "SignSpeak" / "Resources"


def main():
    import coremltools as ct

    model, labels = load_ensemble()
    example = torch.zeros(1, C.SEQ_LEN, V.DIM)
    traced = torch.jit.trace(model, example)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="landmarks", shape=(1, C.SEQ_LEN, V.DIM), dtype=np.float32)],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT32,
    )
    ml.short_description = f"SignSpeak ASL sign classifier ({len(labels)} signs, Vision landmarks)"
    out = RES / "SignLSTM.mlpackage"
    if out.exists():
        shutil.rmtree(out)
    ml.save(str(out))
    (RES / "labels.json").write_text(json.dumps(labels))

    # Parity check on real clips.
    X = np.load(C.DATA_DIR / "processed_vision" / "X.npy")[:20]
    with torch.no_grad():
        ref = torch.softmax(model(torch.tensor(X)), 1).numpy()
    got = np.stack([ml.predict({"landmarks": x[None]})["logits"][0] for x in X])
    got = np.exp(got) / np.exp(got).sum(1, keepdims=True)
    diff = float(np.abs(got - ref).max())
    agree = float((got.argmax(1) == ref.argmax(1)).mean())
    print(f"Saved {out}  | max prob diff vs PyTorch {diff:.1e}, top-1 agreement {agree:.0%}")
    assert diff < 1e-3 and agree == 1.0


if __name__ == "__main__":
    main()
