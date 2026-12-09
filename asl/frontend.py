"""Derived features computed INSIDE the model, so the phone only ever sends the
raw 162-d Vision vector (asl/vision_layout.py) and the export stays one file.

From each (T, 54, 3) frame sequence it adds:
  * handshape: each hand's joints relative to its own wrist, divided by the
    wrist->middle-knuckle length (finger shape, independent of where the hand is)
  * motion: per-point frame-to-frame xy change (zero where a point is missing)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import vision_layout as V


class VisionFrontEnd(nn.Module):
    def __init__(self, handshape: bool = True, motion: bool = True):
        super().__init__()
        self.handshape = handshape
        self.motion = motion

    @property
    def out_dim(self) -> int:
        return V.DIM + (2 * V.HAND * 2 if self.handshape else 0) + (V.POINTS * 2 if self.motion else 0)

    def forward(self, x):  # (B, T, 162)
        B, T, _ = x.shape
        p = x.reshape(B, T, V.POINTS, V.CH)
        xy, c = p[..., :2], p[..., 2:3]
        present = (c > 0).float()
        feats = [x]
        if self.handshape:
            for s in (V.LH_START, V.RH_START):
                hxy = xy[:, :, s:s + V.HAND]
                hm = present[:, :, s:s + V.HAND]
                wrist = hxy[:, :, 0:1]
                knuckle = hxy[:, :, 9:10]
                size = torch.sqrt(((knuckle - wrist) ** 2).sum(-1, keepdim=True) + 1e-6)
                size = torch.clamp(size, min=0.05)
                ok = hm * hm[:, :, 0:1] * hm[:, :, 9:10]
                rel = (hxy - wrist) / size * ok
                feats.append(rel.reshape(B, T, V.HAND * 2))
        if self.motion:
            prev_xy = torch.cat([xy[:, :1], xy[:, :-1]], dim=1)
            prev_m = torch.cat([present[:, :1], present[:, :-1]], dim=1)
            vel = (xy - prev_xy) * present * prev_m * 4.0
            feats.append(vel.reshape(B, T, V.POINTS * 2))
        return torch.cat(feats, dim=-1)
