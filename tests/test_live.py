"""Tests for the live loop: time-based window + end-of-sign commits (no camera)."""
import numpy as np
import torch

from asl import config as C
from asl.infer_live import Recognizer, SignSegmenter, SignWindow


def _vec(v):
    return np.full(C.FEATURE_DIM, v, dtype=np.float32)


def test_window_spans_time_not_frame_count():
    # 60 fps for 4 s: the window keeps only the last `seconds` and samples them
    # evenly, regardless of how many frames arrived.
    w = SignWindow(seconds=2.0, length=8)
    for i in range(240):
        w.push(i / 60, _vec(i / 60))
    assert w.ready() and w.fill() == 1.0
    times = w.sample()[:, 0]
    assert abs(times[0] - 2.0) < 0.02 and abs(times[-1] - 239 / 60) < 1e-6
    assert np.all(np.diff(times) > 0)


def test_segmenter_fires_once_when_hands_settle():
    seg = SignSegmenter()
    fired = []
    t = 0.0
    for speed in [0.05] * 30 + [3.0] * 30 + [0.05] * 40:   # rest, sign, rest @30fps
        fired.append(seg.update(speed, t))
        t += 1 / 30
    assert sum(fired) == 1
    assert fired.index(True) / 30 >= 2.0 + C.STILL_S - 0.05   # after the hold


def test_segmenter_survives_brief_hand_dropout_and_ignores_fidgets():
    seg = SignSegmenter()
    speeds = [3.0] * 15 + [None] * 5 + [3.0] * 15     # hand lost mid-sign
    assert not any(seg.update(s, i / 30) for i, s in enumerate(speeds))
    seg = SignSegmenter()
    fidget = [2.0] * 5 + [0.0] * 40                     # 0.17 s twitch
    assert not any(seg.update(s, i / 30) for i, s in enumerate(fidget))


class _AlwaysFirst(torch.nn.Module):
    """Fake model that confidently predicts class 0."""

    def forward(self, x):
        return torch.tensor([[10.0, 0.0]]).repeat(x.shape[0], 1)


def test_recognizer_commits_one_word_per_sign_including_repeats():
    rec = Recognizer(_AlwaysFirst(), ["yes", "no"])
    t, fps = 0.0, 30

    def frames(seconds, moving):
        nonlocal t
        for i in range(int(seconds * fps)):
            v = _vec(0)
            if moving:   # wiggle the right hand fast
                v[C.RH_SLICE] = 0.2 * np.sin(t * 20)
            rec.step(v, True, True, t)
            t += 1 / fps

    frames(2.0, moving=False)
    assert rec.builder.glosses == []          # resting hands: nothing committed
    frames(1.0, moving=True)
    frames(1.5, moving=False)
    frames(1.0, moving=True)
    frames(1.5, moving=False)
    assert rec.builder.glosses == ["yes", "yes"]
