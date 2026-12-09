"""Export the trained model to ONNX for the in-browser demo (web/).

Writes web/sign_lstm.onnx (single file, input "landmarks" (1, SEQ_LEN,
FEATURE_DIM) -> output "logits") and web/labels.json, then checks ONNX Runtime
agrees with PyTorch. Re-run after every `python -m asl.train`.

Run from the repo root:  python -m scripts.export_onnx
"""
from __future__ import annotations

import json

import numpy as np
import torch

from asl import config as C
from asl.model import load_model

WEB_DIR = C.BASE_DIR / "web"


def main():
    model, labels = load_model(device="cpu")
    out = WEB_DIR / "sign_lstm.onnx"
    dummy = torch.zeros(1, C.SEQ_LEN, C.FEATURE_DIM)
    # The legacy exporter keeps the weights inside the .onnx file, which is what
    # a static host wants (the dynamo exporter splits them into a .data file).
    torch.onnx.export(model, dummy, str(out), input_names=["landmarks"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    (WEB_DIR / "labels.json").write_text(json.dumps(labels, indent=2))

    import onnxruntime as ort

    x = np.random.default_rng(0).normal(size=(1, C.SEQ_LEN, C.FEATURE_DIM)).astype(np.float32)
    onnx_logits = ort.InferenceSession(str(out)).run(["logits"], {"landmarks": x})[0]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(x)).numpy()
    diff = float(np.abs(onnx_logits - torch_logits).max())
    assert diff < 1e-4, f"ONNX output drifted from PyTorch (max diff {diff})"
    print(f"Exported {out} ({out.stat().st_size / 1e6:.1f} MB), {len(labels)} labels, "
          f"max diff vs PyTorch {diff:.1e}")


if __name__ == "__main__":
    main()
