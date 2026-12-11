"""Fit the temporal hand classifier on the supplied training rows only."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import config as C
from .hand_model import HandConv


def _augment(x):
    """Vary framing, tempo and sign boundaries while keeping absent hands zero."""
    b, t, _ = x.shape
    def rand(*shape):
        return torch.rand(*shape, device=x.device)

    # Sampling outside the clip repeats its boundary pose, as the replay does.
    indices = ((torch.arange(t, device=x.device) - (t - 1) / 2)
               * (0.72 + 0.6 * rand(b, 1)) + (t - 1) / 2 + (rand(b, 1) - 0.5) * 8)
    x = x[torch.arange(b, device=x.device)[:, None], indices.round().long().clamp(0, t - 1)]
    pose = x[..., :C.POSE_DIM].reshape(b, t, C.NUM_POSE, 4)
    hand = x[..., C.POSE_DIM:].reshape(b, t, 2 * C.NUM_HAND, 3)
    angle = (rand(b, 1, 1) - 0.5) * 0.32
    c, s = torch.cos(angle), torch.sin(angle)
    scale = (0.85 + 0.3 * rand(b, 1, 1, 1)) * (0.9 + 0.2 * rand(b, 1, 1, 3))

    def transform(points):
        u, v, z = points.unbind(-1)
        return torch.stack([c * u - s * v, s * u + c * v, z], -1) * scale

    pose = torch.cat([transform(pose[..., :3]), pose[..., 3:]], -1)
    hand = transform(hand)
    return torch.cat([pose.flatten(2), hand.flatten(2)], -1)


def fit_hand(X: np.ndarray, y: np.ndarray, classes: int, seed: int):
    torch.manual_seed(seed)
    model = HandConv(classes)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.008)
    epochs = 100
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    loss = nn.CrossEntropyLoss(label_smoothing=0.035)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        for rows in torch.randperm(len(y)).split(32):
            opt.zero_grad()
            logits = model(_augment(X[rows]))
            loss(logits, y[rows]).backward()
            opt.step()
        schedule.step()
    return model.eval()


def main():
    """Train the shipped model: 3 seeds on train+val, scored once on test.

    Run from the repo root:  python -m asl.train_hand
    Then: python -m scripts.export_onnx  (regenerates web/sign_lstm.onnx)
    """
    import json

    from .hand_model import HandEnsemble
    from .model import save_model

    torch.set_num_threads(4)
    X = np.load(C.PROCESSED_DIR / "X.npy")
    y = np.load(C.PROCESSED_DIR / "y.npy")
    splits = np.load(C.PROCESSED_DIR / "splits.npy", allow_pickle=True)
    labels = json.loads((C.PROCESSED_DIR / "labels.json").read_text())
    fit = np.isin(splits, ["train", "val"])
    test = splits == "test"

    members = []
    for seed in (17, 29, 43):
        members.append(fit_hand(X[fit], y[fit], len(labels), seed))
        print(f"trained seed {seed} on {fit.sum()} clips", flush=True)
    model = HandEnsemble(members).eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X[test])).argmax(1).numpy()
    acc = (pred == y[test]).mean()
    print(f"held-out test accuracy: {acc:.1%} ({(pred == y[test]).sum()}/{test.sum()})")
    save_model(model, labels)
    print(f"saved {C.MODEL_WEIGHTS}")


if __name__ == "__main__":
    main()
