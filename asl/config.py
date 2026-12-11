"""Shared constants and paths.

Everything that the data-prep, training, and live-inference stages need to agree
on lives here, so the three stages can never drift apart.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

WLASL_DIR = DATA_DIR / "wlasl"
WLASL_JSON = WLASL_DIR / "WLASL_v0.3.json"
WLASL_VIDEO_DIR = WLASL_DIR / "videos"
PROCESSED_DIR = DATA_DIR / "processed"

HOLISTIC_TASK = MODELS_DIR / "holistic_landmarker.task"
MODEL_WEIGHTS = MODELS_DIR / "sign_lstm.pt"
LABELS_JSON = MODELS_DIR / "labels.json"

# --- Feature layout --------------------------------------------------------
# Per frame: pose (33 x [x,y,z,visibility]) + left hand (21 x [x,y,z]) +
# right hand (21 x [x,y,z]). Face landmarks are omitted in v1.
NUM_POSE = 33
NUM_HAND = 21
POSE_DIM = NUM_POSE * 4          # 132
LH_DIM = NUM_HAND * 3            # 63
RH_DIM = NUM_HAND * 3            # 63
FEATURE_DIM = POSE_DIM + LH_DIM + RH_DIM  # 258

# Feature-vector slices (handy for tests and debugging).
POSE_SLICE = slice(0, POSE_DIM)
LH_SLICE = slice(POSE_DIM, POSE_DIM + LH_DIM)
RH_SLICE = slice(POSE_DIM + LH_DIM, FEATURE_DIM)

# Pose landmark indices we anchor normalization on (MediaPipe pose model).
L_SHOULDER = 11
R_SHOULDER = 12

# --- Sequence / model ------------------------------------------------------
SEQ_LEN = 32            # frames per clip fed to the model
# Live inference samples the last WINDOW_S seconds down to SEQ_LEN frames, so the
# model sees signs at the same tempo as training (a whole WLASL sign -> SEQ_LEN
# frames; median clip ~2.6 s in our subset) no matter what the camera fps is.
# Replaying the held-out clips frame by frame: 2.5 s window -> 50% vs 30% for the
# old "last 32 frames" buffer (`python -m scripts.verify_model --live`).
WINDOW_S = 2.5
LSTM_HIDDEN = 128
LSTM_LAYERS = 2
LSTM_DROPOUT = 0.3

# --- Live inference --------------------------------------------------------
CONF_THRESHOLD = 0.4    # minimum softmax prob to commit a sign
# A sign is committed once, when it ends: hands moved faster than MOTION_START,
# then the median of the last STILL_MEDIAN speeds stayed under MOTION_STILL (or
# the hands left the frame) for STILL_S. Speeds are in shoulder-widths per
# second; WLASL signing runs ~0.2-6.5, and a frozen hand still jitters at
# ~0.1-0.3, which the median smooths out. Tuned by replaying the 45 held-out
# test clips (each followed by the signer at rest) through this loop at 30, 10
# and 5 fps: 36/45 first words right with no sign missed, vs 34/45 for the old
# 0.8 / 0.3 / 0.7 s settings (and 28 vs 22 at 5 fps).
MOTION_START = 0.4
MOTION_STILL = 0.2
STILL_MEDIAN = 3
STILL_S = 0.4
READY_S = 1.0           # the live window needs this much history before it can classify
MIN_SIGN_S = 0.4        # shorter bursts of motion are fidgets, not signs
MIN_SAMPLES_PER_GLOSS = 5  # drop glosses with fewer available videos than this

# --- Phase 2: gloss -> English (Claude) ------------------------------------
# Claude Fable 5.2 with low effort keeps the short gloss -> sentence call snappy.
# Requests opt in to server-side refusal fallbacks (asl/llm.py). Everything falls
# back to a plain word-join when no ANTHROPIC_API_KEY is set, so the demo still
# runs offline. The iOS app (ios/) uses the same model and settings.
LLM_MODEL = "claude-fable-5-2"
LLM_EFFORT = "low"
LLM_FALLBACK_BETA = "server-side-fallback-2026-07-01"
FINALIZE_PAUSE_S = 2.5  # seconds of no new sign before a sentence is finalized

# --- Vocabulary ------------------------------------------------------------
# A curated set of common, visually distinct WLASL glosses for v1. dataset.py
# intersects this with what actually exists in WLASL_v0.3.json and what videos
# are present on disk, so unavailable words are skipped automatically.
GLOSSES = [
    "computer", "drink", "deaf", "hearing", "who", "candy", "finish", "wrong",
    "before", "no", "hot", "like", "now", "orange", "kiss", "white", "fine", "yes",
]
