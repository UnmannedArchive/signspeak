"""Export the browser classifier and verify its interface and logits.

Run from the repo root: python -m scripts.export_onnx
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from asl import config as C
from asl.model import load_model

WEB_DIR = C.BASE_DIR / "web"


def _check_export(path, model, num_classes):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    shape = [1, C.SEQ_LEN, C.FEATURE_DIM]
    assert [(i.name, i.shape, i.type) for i in session.get_inputs()] == [
        ("landmarks", shape, "tensor(float)")]
    assert [(o.name, o.shape, o.type) for o in session.get_outputs()] == [
        ("logits", [1, num_classes], "tensor(float)")]
    samples = [np.zeros(shape, np.float32),
               np.random.default_rng(0).normal(size=shape).astype(np.float32)]
    if (C.PROCESSED_DIR / "X.npy").exists():
        splits = np.load(C.PROCESSED_DIR / "splits.npy", allow_pickle=True)
        held_out = np.load(C.PROCESSED_DIR / "X.npy", mmap_mode="r")[splits == "test"]
        if len(held_out):
            indices = np.linspace(0, len(held_out) - 1, min(8, len(held_out)), dtype=int)
            samples.extend(held_out[i:i+1] for i in indices)
    diffs = []
    with torch.no_grad():
        for x in samples:
            logits = session.run(["logits"], {"landmarks": x})[0]
            diff = float(np.abs(logits - model(torch.from_numpy(x)).numpy()).max())
            assert diff < 1e-4, f"ONNX output drifted from PyTorch (max diff {diff})"
            diffs.append(diff)
    return len(samples), max(diffs)


def main():
    model, labels = load_model(device="cpu")
    out = WEB_DIR / "sign_lstm.onnx"
    dummy = torch.zeros(1, C.SEQ_LEN, C.FEATURE_DIM)
    with TemporaryDirectory(dir=WEB_DIR) as temp:
        candidate = Path(temp) / out.name
        # The legacy exporter embeds weights so the static host needs just one file.
        torch.onnx.export(model, dummy, str(candidate), input_names=["landmarks"],
                          output_names=["logits"], opset_version=17, dynamo=False)
        n, diff = _check_export(candidate, model, len(labels))
        candidate.replace(out)
    (WEB_DIR / "labels.json").write_text(json.dumps(labels, indent=2))
    print(f"Exported {out} ({out.stat().st_size / 1e6:.1f} MB), {len(labels)} labels, "
          f"max logit diff vs PyTorch {diff:.2e} on {n} inputs")


if __name__ == "__main__":
    main()
