"""Handshape and upper-body features for the 258-coordinate MediaPipe layout."""
from __future__ import annotations

import torch
from torch import nn

from . import config as C


class HandFeatures(nn.Module):
    """Represent the higher, more frequently detected hand first in the sequence."""

    per_hand = 20 * 3 + 5 + 10 + 1 + 2

    def forward(self, x):
        b, t, _ = x.shape
        pose = x[..., :C.POSE_DIM].reshape(b, t, C.NUM_POSE, 4)
        hands = x[..., C.POSE_DIM:].reshape(b, t, 2, C.NUM_HAND, 3)
        wrist = hands[..., :1, :]
        relative = hands - wrist
        size = relative[..., 9:10, :].square().sum(-1, keepdim=True).clamp(min=0.0025).sqrt()
        shape = (relative / size).clamp(-4, 4)
        # Reflect the left hand into right-hand coordinates. Both sides then
        # use the same handshape and location conventions after reordering.
        reflect = x.new_tensor([[-1, 1, 1], [1, 1, 1]]).reshape(1, 1, 2, 1, 3)
        shape = shape * reflect
        tips = shape[..., 4::4, :]
        extension = (tips - shape[..., 1::4, :]).square().sum(-1).clamp(min=1e-8).sqrt()
        present = (relative.abs().sum(dim=(-1, -2)) > 0).to(x.dtype).unsqueeze(-1)
        nose = pose[:, :, 0:1, :2]
        elbow = pose[:, :, 13:15, :2]
        arm_wrist = pose[:, :, 15:17, :2]
        wrist_xy = wrist[..., 0, :2]
        flip_xy = reflect[..., 0, :2]
        location = torch.cat([
            (elbow - nose) * flip_xy, (arm_wrist - nose) * flip_xy,
            wrist_xy * present * flip_xy, (wrist_xy - nose) * present * flip_xy,
            (hands[..., 8, :2] - nose) * present * flip_xy,
        ], dim=-1).clamp(-4, 4)
        pos = arm_wrist * flip_xy
        previous = torch.cat([pos[:, :1], pos[:, :-1]], dim=1)
        motion = ((pos - previous) * 4).clamp(-2, 2)
        features = torch.cat([shape[..., 1:, :].flatten(-2), extension, location,
                              present, motion], -1)
        activity = (present[..., 0] - arm_wrist[..., 1].clamp(-2, 2)).mean(1)
        left_first = (activity[:, :1] > activity[:, 1:]).unsqueeze(1)
        left, right = features[:, :, 0], features[:, :, 1]
        return torch.cat([torch.where(left_first, left, right),
                          torch.where(left_first, right, left)], dim=-1)


class HandConv(nn.Module):
    """Temporal convolutions with mean and max pooling over a sign."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = HandFeatures()
        self.frames = nn.Sequential(
            nn.Conv1d(2 * HandFeatures.per_hand, 96, 1), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Conv1d(96, 96, 5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(96, 96, 5, padding=4, dilation=2), nn.BatchNorm1d(96), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Dropout(0.35), nn.Linear(192, num_classes))

    def forward(self, x):
        h = self.frames(self.features(x).transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


class HandEnsemble(nn.Module):
    """Average convolutional logits, optionally blending them with kernel logits."""

    def __init__(self, members, kernel=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.kernel = kernel

    def forward(self, x):
        if not self.members:
            return self.kernel(x)
        logits = torch.stack([model(x) for model in self.members]).mean(0)
        if self.kernel is not None:
            logits = (logits + self.kernel(x)) / 2
        return logits
