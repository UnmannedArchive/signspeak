"""Kernel ridge classifier on handshape and location at three stages of a sign."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .hand_model import HandFeatures


def _describe(features):
    groups = []
    for hand in features.split(HandFeatures.per_hand, -1):
        shape, location, present, _ = hand.split([65, 10, 1, 2], -1)
        # Emphasize raised hands. Pose wrist height relative to the nose is
        # available even when the detailed hand detector misses a frame.
        raised = torch.sigmoid((1.15 - location[..., 3:4]) * 4)
        for values, weight in ((shape, present * raised), (location, raised)):
            parts = []
            for s in (slice(None), slice(0, 16), slice(8, 24), slice(16, 32)):
                w, v = weight[:, s], values[:, s]
                total = w.sum(1).clamp(min=1e-4)
                mean = (v * w).sum(1) / total
                parts.append(mean)
                if s.start is None:
                    parts.append((((v - mean[:, None]).square() * w).sum(1) / total + 1e-6).sqrt())
            groups.append(torch.cat(parts, -1))
    return groups


def _distance(a, b):
    # Direct differences retain precision for near-identical supports in WASM.
    return (a[:, None] - b[None, :]).square().sum(-1)


class HandKernel(nn.Module):
    def __init__(self, supports, scales, coefficients, temperature):
        super().__init__()
        self.features = HandFeatures()
        for i, support in enumerate(supports):
            self.register_buffer(f"support_{i}", support)
        self.register_buffer("scales", scales)
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("temperature", temperature)

    def similarities(self, groups):
        result = 0
        for i, (g, weight) in enumerate(zip(groups, (0.46, 0.32, 0.07, 0.15))):
            d = _distance(g, getattr(self, f"support_{i}")) / self.scales[i]
            result = result + weight * ((-d).exp() + (-4 * d).exp()) * 0.5
        return result

    def forward(self, x):
        kernel = self.similarities(_describe(self.features(x)))
        return (kernel @ self.coefficients) / self.temperature

    @classmethod
    def from_state(cls, state):
        supports = [state[f"support_{i}"] for i in range(len(state["scales"]))]
        return cls(supports, state["scales"], state["coefficients"], state["temperature"])

    @classmethod
    def fit(cls, X, y, classes):
        groups = _describe(HandFeatures()(torch.from_numpy(X)))
        scales = torch.stack([_distance(g, g).median().clamp(min=1e-3) for g in groups])
        targets = F.one_hot(torch.from_numpy(y), classes).float()
        model = cls(groups, scales, torch.zeros_like(targets), torch.tensor(1.0))
        kernel = model.similarities(groups).double()
        inv = torch.linalg.inv(kernel + 0.08 * torch.eye(len(y), dtype=kernel.dtype))
        coeff = inv @ targets.double()
        # Leave-one-out ridge predictions give a training-only temperature
        # estimate for the live recognizer's probability threshold.
        loo = targets - (coeff / inv.diagonal()[:, None]).float()
        temps = torch.logspace(-1.65, -0.5, 48)
        losses = torch.stack([F.cross_entropy(loo / t, torch.from_numpy(y)) for t in temps])
        model.temperature.copy_(temps[losses.argmin()])
        model.coefficients.copy_(coeff)
        return model.eval()
