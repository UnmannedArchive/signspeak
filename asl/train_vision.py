"""Train the iPhone model on Apple Vision features (data/processed_vision).

Same SignLSTM and training loop as asl/train.py, with the Vision layout's
augmentation. Trains on the WLASL train+val splits (val is carved out inside
train_model), reports the untouched test split, and saves
models/sign_lstm_vision.pt + models/labels_vision.json.

Run from the repo root:  python -m asl.train_vision   (after asl.vision_dataset)
Then:                    python -m scripts.export_coreml
"""
from __future__ import annotations

import json

import numpy as np
import torch

from . import config as C
from . import vision_layout as V
from .frontend import VisionFrontEnd
from .model import SignLSTM
from .train import train_model
from .vision_dataset import OUT_DIR

WEIGHTS = C.MODELS_DIR / "sign_lstm_vision.pt"
LABELS = C.MODELS_DIR / "labels_vision.json"

# Picked by 5-fold cross-validation over all 223 clips (150 epochs each):
#   plain LSTM-128 58%, + handshape 59%, + handshape & motion (LSTM-64) 65%.
MODEL_KW = {"hidden": 64, "layers": 2}
ENSEMBLE = 5   # average of 5 seeds: steadier than any one run on ~190 clips


def make_model(num_classes: int) -> SignLSTM:
    return SignLSTM(num_classes=num_classes, input_dim=V.DIM,
                    frontend=VisionFrontEnd(handshape=True, motion=True), **MODEL_KW)


class Ensemble(torch.nn.Module):
    """Averages member probabilities; returns log-probs so softmax(out) = mean."""

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x):
        probs = torch.stack([torch.softmax(m(x), dim=1) for m in self.members]).mean(0)
        return torch.log(probs + 1e-9)


def save_ensemble(members, labels):
    torch.save({"states": [m.state_dict() for m in members], "num_classes": len(labels),
                "model_kw": MODEL_KW}, WEIGHTS)
    LABELS.write_text(json.dumps(labels, indent=2))


def load_ensemble() -> tuple[Ensemble, list[str]]:
    ckpt = torch.load(WEIGHTS, map_location="cpu")
    members = []
    for st in ckpt["states"]:
        m = make_model(ckpt["num_classes"])
        m.load_state_dict(st)
        members.append(m.eval())
    return Ensemble(members).eval(), json.loads(LABELS.read_text())


def load_arrays():
    X = np.load(OUT_DIR / "X.npy")
    y = np.load(OUT_DIR / "y.npy")
    splits = np.load(OUT_DIR / "splits.npy", allow_pickle=True)
    labels = json.loads((OUT_DIR / "labels.json").read_text())
    return X, y, splits, labels


def fit(X, y, num_classes, seed=0, epochs=200, verbose=False, **kw):
    kw.setdefault("model_kwargs", {"frontend": VisionFrontEnd(True, True), **MODEL_KW})
    return train_model(X, y, num_classes=num_classes, epochs=epochs, seed=seed,
                       augment=True, augment_fn=V.augment_sequence, verbose=verbose, **kw)


def test_accuracy(model, X, y) -> float:
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()
    return float((preds == y).mean())


def main():
    X, y, splits, labels = load_arrays()
    tr, te = splits != "test", splits == "test"
    print(f"{len(X)} clips, {len(labels)} glosses, {tr.sum()} train/val, {te.sum()} test")
    members = []
    for seed in range(ENSEMBLE):
        r = fit(X[tr], y[tr], len(labels), seed=seed)
        members.append(r["model"].eval())
        print(f"  member {seed}: val {r['val_acc']:.3f}  test {test_accuracy(r['model'], X[te], y[te]):.3f}")
    ens = Ensemble(members).eval()
    print(f"Ensemble test accuracy: {test_accuracy(ens, X[te], y[te]):.3f} "
          f"(random {1 / len(labels):.3f})")
    save_ensemble(members, labels)
    print(f"Saved {WEIGHTS} and {LABELS}")


if __name__ == "__main__":
    main()
