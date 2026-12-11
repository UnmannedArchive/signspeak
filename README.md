# SignSpeak

**Real-time, word-level American Sign Language recognition.** It watches you sign
through your webcam and writes down the words it recognizes, out of a fixed set of
18 whole ASL signs.

**Try it in your browser:** https://asl-web-one.vercel.app. Pick a sign, watch
an animated figure of a real signer, then sign it back. Nothing leaves your device.

This is scoped on purpose. Full ASL translation (fluent, connected signing, with
grammar carried by facial expression and space) is an open research problem.
This project does the part that works today, *isolated word-level recognition*,
and does it cleanly.

See [`docs/specs/2026-06-14-asl-translator-design.md`](docs/specs/2026-06-14-asl-translator-design.md)
for the original design and its trade-offs.

## How it works

```
webcam / WLASL video ─► MediaPipe Holistic ─► normalized skeleton ─► hand-feature CNN ─► word
                         (same code both sides)
```

The model never sees pixels. Every frame, recorded or live, is reduced to a
skeleton of hand and upper-body points, centered on the shoulders and scaled by
shoulder width. That strips out signer appearance, background, and resolution,
which is what lets a model trained on the WLASL dataset recognize *you*. The
shared feature extractor is [`asl/landmarks.py`](asl/landmarks.py).

Live recognition has two more pieces (in [`asl/infer_live.py`](asl/infer_live.py)):

- **A time-based window.** Training squeezes each whole sign (about 2.6 s on
  average) into 32 frames. The model sees the last 2.5 s of webcam frames
  resampled to 32, so live signs arrive at the same speed as training no matter
  the camera's frame rate.
- **End-of-sign commits.** Instead of classifying every frame (which commits
  words halfway through a sign), it tracks hand speed and commits one word when
  your hands settle or drop after signing. Signing the same word twice counts
  twice.

## Results

308 real WLASL clips across 18 signs (about 17 per sign), split by WLASL's own
train/val/test labels, with duplicate source segments removed. Random guessing
is 5.6%.

The classifier ([`asl/hand_model.py`](asl/hand_model.py)) works mostly from the
hands. Inside the model it rebuilds each hand relative to its own wrist (so
handshape doesn't depend on where the hand is), adds where the hand sits
relative to the face, and how fast it moves. It folds the left hand into
right-hand coordinates so either hand can sign. Small temporal convolutions
read that over time, and three of them (different seeds) are averaged.

| Held-out test set (45 clips) | Old LSTM | Current model |
|---|---|---|
| Pre-cut clips, straight into the model | 40.0% | 86.7% |
| Streamed frame by frame, 2.5 s window | 50.0%* | 90.0% |
| Full live pipeline: first word it commits | 43.3%* | 82.5% |
| Same, each clip followed by the signer at rest (45 clips) | | 80.0% (36/45) |

\* measured on the earlier, smaller test split.

The streamed rows replay each test video as if it were a webcam
(`python -m scripts.verify_model --live`). The at-rest row replays every
test clip back to back with the signer's hands returning to rest in between,
which is what tuned the start/stop thresholds in `asl/config.py`; at 5 fps it
still gets 28/45. On 5-fold cross-validation over
train+val, the old LSTM averaged about 42% and the hand model about 85%
(`python -m scripts.compare_models`).

It's still about 17 example videos per sign, all from studio-style dictionary
recordings. A laptop camera in a dim room is harder than the test set, so
expect live accuracy to be lower than these numbers.

## Setup

Requires Python 3.12.

```bash
cd signspeak
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_holistic_model.sh        # downloads the MediaPipe model (~13 MB)
```

A trained `models/sign_lstm.pt` is in the repo, so the live demos run right away.

## Run it

**Desktop window** (OpenCV):

```bash
python -m asl.infer_live
```

Keys: **space** = translate the current phrase now · **c** = clear · **q / Esc** = quit.

**Local web app** (FastAPI, http://localhost:8000), with a *Teach me* tab: type
or say an English sentence, and it plays the real reference clip for each sign
in ASL word order (fingerspelling when it has no clip):

```bash
python -m asl.web
```

### Sentences from Claude

Committed signs build up a phrase. After a short pause (or space), the glosses
go to Claude and come back as normal English, e.g. `ME WANT COFFEE` → "I'd like
a coffee." Set a key to turn it on:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Without a key it just joins the words, so everything still runs offline. The
model is set by `LLM_MODEL` in [`asl/config.py`](asl/config.py).

## Tests

```bash
pytest -q
```

No dataset needed. They cover the landmark math, augmentation, the live window
and end-of-sign logic, the sentence layer, and a training smoke test.

## Train your own

1. **Pick the vocabulary.** Edit `GLOSSES` in [`asl/config.py`](asl/config.py).
   Words without enough videos are skipped (`MIN_SAMPLES_PER_GLOSS`).

2. **Get the videos.** The WLASL metadata comes from the
   [WLASL repo](https://github.com/dxli94/WLASL). The downloader tries dictionary
   sites and YouTube, follows ASL SignBank to its current domain, and checks each
   video opens. The optional mirror fallback retrieves whole-video instances by
   WLASL ID from [Voxel51/WLASL](https://huggingface.co/datasets/Voxel51/WLASL).

   ```bash
   curl -sSL -o data/wlasl/WLASL_v0.3.json \
     https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json
   python -m scripts.download_wlasl --mirror
   ```

   Or use the Kaggle mirror `risangbaskoro/wlasl-processed`, laid out as
   `data/wlasl/WLASL_v0.3.json` + `data/wlasl/videos/<id>.mp4`.

3. **Extract landmarks** with `python -m asl.dataset`. The build keeps WLASL's
   frame bounds and splits. It removes duplicate source segments and identical
   landmark sequences, retaining the test entry when a duplicate crosses into
   the test split. It saves the WLASL video IDs alongside the arrays.

4. **Train** the shipped model (3 seeds on train+val, scored once on test):
   `python -m asl.train_hand`. The original LSTM is still `python -m asl.train`;
   compare the two with `python -m scripts.compare_models`.

5. **Check it**, including the streamed webcam replay: `python -m scripts.verify_model --live`

6. **Update the browser demo**: `python -m scripts.export_onnx` writes
   `web/sign_lstm.onnx` + `web/labels.json` (needs `pip install onnx onnxruntime`),
   and `python -m scripts.export_reference` writes the animated reference
   figures in `web/reference.json`.

## Browser demo

[`web/`](web/) is a static page that runs the whole pipeline client-side:
MediaPipe tasks-vision for the skeleton and ONNX Runtime Web for the model, with
the same window and end-of-sign logic ported to JavaScript. Its *Learn a sign*
panel plays back the tracked skeleton of one real training clip per sign
(no video is re-hosted) and tells you whether your attempt matched. Serve it
locally with `python -m http.server -d web`. It's deployed on Vercel from that
folder.

## iPhone app

[`ios/`](ios/) is a SwiftUI version that runs on-device with Apple Vision body
and hand pose plus a Core ML model (`asl/train_vision.py`,
`scripts/export_coreml.py`). Open `ios/SignSpeak.xcodeproj` in Xcode and set
your own team and bundle ID to build it.

## Project layout

| Path | Job |
|---|---|
| `asl/config.py` | Constants, paths, vocabulary, live-inference tuning |
| `asl/landmarks.py` | Frame → normalized landmark vector (shared by everything) |
| `asl/dataset.py` | WLASL videos → landmark-sequence arrays |
| `asl/augment.py` | Landmark-space training augmentation |
| `asl/model.py` | Checkpoint save/load + the original LSTM |
| `asl/hand_model.py`, `asl/train_hand.py` | The shipped hand-feature classifier + its training |
| `asl/train.py` | Training loop + metrics + confusion matrix |
| `asl/infer_live.py` | Live recognizer (window, sign segmentation) + OpenCV demo |
| `asl/translator.py` | Glosses → English sentence via Claude |
| `asl/teach.py` | English sentence → ASL sign order + reference clips |
| `asl/web.py`, `asl/static/` | Local web app |
| `web/` | In-browser demo (deployed) |
| `scripts/` | Data download, model download, verification, ONNX export |
| `tests/` | Unit tests + training smoke test |

## What's next

- Self-recorded webcam samples per sign (the WLASL → laptop camera gap).
- Let visitors opt in to sharing their (skeleton-only) attempts to grow the data.
- A bigger vocabulary once there's more data per sign.
- Fingerspelling recognition for words outside the vocabulary.

## Data and licenses

The code is MIT licensed (see [`LICENSE`](LICENSE)). The model weights were
trained on [WLASL](https://dxli94.github.io/WLASL/) (Li et al., WACV 2020),
released under the C-UDA license for academic, non-commercial use, so the
weights carry the same terms. The videos themselves aren't redistributed here.
Landmarks come from Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe)
(Apache 2.0).
