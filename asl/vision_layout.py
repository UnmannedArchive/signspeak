"""Feature layout for the Apple Vision pipeline (the iPhone app).

Mirror of ios/SignSpeak/Recognition/PoseFeatures.swift. A frame is 54 points x
(x, y, c) = 162 floats:
  points  0-11  body: nose, l/r eye, l/r ear, neck, l/r shoulder, l/r elbow, l/r wrist
  points 12-32  signer's left hand (MediaPipe joint order, wrist first)
  points 33-53  signer's right hand
x, y are pixels relative to the shoulder midpoint / shoulder width; c is Vision's
confidence, and a missing point is exactly (0, 0, 0).

The MediaPipe pipeline (desktop app + browser demo) keeps its own 258-d layout in
config.py; the two models are trained separately from the same videos.
"""
from __future__ import annotations

import numpy as np

BODY = 12
HAND = 21
POINTS = BODY + 2 * HAND   # 54
CH = 3
DIM = POINTS * CH          # 162
LH_START = BODY            # 12
RH_START = BODY + HAND     # 33

# Body left<->right pairs (indices into the 12 body points).
BODY_SWAP = [(1, 2), (3, 4), (6, 7), (8, 9), (10, 11)]


def points(seq: np.ndarray) -> np.ndarray:
    """(T, DIM) -> (T, POINTS, CH) view-copy."""
    return np.asarray(seq, np.float32).reshape(seq.shape[0], POINTS, CH).copy()


def flat(pts: np.ndarray) -> np.ndarray:
    return pts.reshape(pts.shape[0], DIM).astype(np.float32)


# --- augmentation (only ever moves points that exist: missing stays 0,0,0) ---
def _present(pts):
    return pts[..., 2] > 0


def flip_horizontal(seq):
    """Mirror the signer: negate x, swap body pairs, swap the two hands."""
    p = points(seq)
    p[..., 0] *= -1.0
    for a, b in BODY_SWAP:
        p[:, [a, b]] = p[:, [b, a]]
    lh = p[:, LH_START:RH_START].copy()
    p[:, LH_START:RH_START] = p[:, RH_START:]
    p[:, RH_START:] = lh
    return flat(p)


def _affine(seq, mat=None, off=None):
    p = points(seq)
    m = _present(p)
    xy = p[..., :2]
    if mat is not None:
        xy = xy @ mat.T
    if off is not None:
        xy = xy + off
    p[..., :2] = np.where(m[..., None], xy, 0.0)
    return flat(p)


def scale(seq, rng, lo=0.85, hi=1.15):
    s = float(rng.uniform(lo, hi))
    return _affine(seq, mat=np.eye(2, dtype=np.float32) * s)


def stretch(seq, rng, amt=0.08):
    """Independent x/y scale: camera aspect and lens differences."""
    sx, sy = rng.uniform(1 - amt, 1 + amt, 2)
    return _affine(seq, mat=np.diag([sx, sy]).astype(np.float32))


def rotate2d(seq, rng, max_deg=12.0):
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    c, s = np.cos(a), np.sin(a)
    return _affine(seq, mat=np.array([[c, -s], [s, c]], np.float32))


def translate(seq, rng, sigma=0.05):
    return _affine(seq, off=rng.normal(0, sigma, 2).astype(np.float32))


def jitter(seq, rng, sigma=0.015):
    p = points(seq)
    m = _present(p)
    p[..., :2] += np.where(m[..., None], rng.normal(0, sigma, p[..., :2].shape), 0.0)
    return flat(p)


def drop_points(seq, rng, p_frame=0.08, p_point=0.03):
    """Vision misses joints and whole hands for a frame or two; simulate that."""
    p = points(seq)
    T = p.shape[0]
    for start in (LH_START, RH_START):
        gone = rng.random(T) < p_frame
        p[gone, start:start + HAND] = 0.0
    gone = rng.random((T, POINTS)) < p_point
    p[gone] = 0.0
    return flat(p)


def time_warp(seq, rng, lo=0.8, hi=1.2):
    T = seq.shape[0]
    n = max(2, int(round(T * float(rng.uniform(lo, hi)))))
    up = seq[np.linspace(0, T - 1, n).round().astype(int)]
    return up[np.linspace(0, n - 1, T).round().astype(int)].astype(np.float32)


def time_shift(seq, rng, max_frac=0.15):
    """Crop a little off the start or end, then resample: live windows are never
    perfectly aligned to the sign."""
    T = seq.shape[0]
    a = int(rng.integers(0, int(T * max_frac) + 1))
    b = T - int(rng.integers(0, int(T * max_frac) + 1))
    if b - a < 4:
        return seq.astype(np.float32)
    return seq[np.linspace(a, b - 1, T).round().astype(int)].astype(np.float32)


def augment_sequence(seq, rng):
    out = np.asarray(seq, np.float32)
    if rng.random() < 0.5:
        out = flip_horizontal(out)
    if rng.random() < 0.7:
        out = scale(out, rng)
    if rng.random() < 0.4:
        out = stretch(out, rng)
    if rng.random() < 0.6:
        out = translate(out, rng)
    if rng.random() < 0.5:
        out = rotate2d(out, rng)
    if rng.random() < 0.6:
        out = time_warp(out, rng)
    if rng.random() < 0.5:
        out = time_shift(out, rng)
    if rng.random() < 0.8:
        out = jitter(out, rng)
    if rng.random() < 0.5:
        out = drop_points(out, rng)
    return out.astype(np.float32)


# --- live helpers (mirror FeatureMath.handSpeed in Swift) --------------------
def hand_present(vec: np.ndarray) -> bool:
    p = np.asarray(vec).reshape(POINTS, CH)
    return bool((p[LH_START:, 2] > 0).any())


def hand_speed(a: np.ndarray, b: np.ndarray, dt: float) -> float:
    if dt <= 0:
        return 0.0
    pa, pb = np.asarray(a).reshape(POINTS, CH), np.asarray(b).reshape(POINTS, CH)
    best = 0.0
    for s in (LH_START, RH_START):
        m = (pa[s:s + HAND, 2] > 0) & (pb[s:s + HAND, 2] > 0)
        if m.sum() >= 5:
            d = np.hypot(*(pb[s:s + HAND, :2][m] - pa[s:s + HAND, :2][m]).T)
            best = max(best, float(d.mean()))
    return best / dt
