# SignSpeak

**Real-time, word-level American Sign Language recognition.** It watches you sign
through your webcam and writes down the words it recognizes, out of a fixed set of
18 whole ASL signs.

**Try it in your browser:** https://asl-web-one.vercel.app (nothing leaves your device)

This is scoped on purpose. Full ASL translation (fluent, connected signing, with
grammar carried by facial expression and space) is an open research problem.
This project does the part that works today, *isolated word-level recognition*,
and does it cleanly.

See [`docs/specs/2026-06-14-asl-translator-design.md`](docs/specs/2026-06-14-asl-translator-design.md)
for the original design and its trade-offs.

## How it works

```
webcam / WLASL video ─► MediaPipe Holistic ─► normalized skeleton ─► LSTM ─► word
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

225 real WLASL clips across 18 signs, a bidirectional LSTM with temporal
mean-pooling, and landmark-space augmentation (mirror, scale, rotate,
translate, time-warp, jitter). Random guessing is 5.6%.

| Held-out test set | Accuracy |
|---|---|
| Pre-cut clips, straight into the model | 44.1% |
| Streamed frame by frame, old "last 32 frames" buffer | 30.0% |
| Streamed frame by frame, 2.5 s time window | 50.0% |
| Full live pipeline: first word it commits | 43.3% |

The streamed rows replay each test video as if it were a webcam
(`python -m scripts.verify_model --live`). The confusion matrix is in
[`docs/confusion_matrix.png`](docs/confusion_matrix.png): `deaf`, `drink`, `now`
and `yes` are reliable; `finish`↔`computer` and `kiss`↔`deaf` get mixed up.

About 10 training clips per sign is still thin. The biggest remaining win is
more data per sign, especially a few self-recorded webcam clips to close the
gap between WLASL's studio video and a laptop camera.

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
   [WLASL repo](https://github.com/dxli94/WLASL). Most of its original links are
   dead, so `scripts/download_wlasl.py` pulls from the sources that still serve
   video (four dictionary sites + YouTube) and checks every file opens:

   ```bash
   curl -sSL -o data/wlasl/WLASL_v0.3.json \
     https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json
   python -m scripts.download_wlasl
   ```

   Or use the Kaggle mirror `risangbaskoro/wlasl-processed`, laid out as
   `data/wlasl/WLASL_v0.3.json` + `data/wlasl/videos/<id>.mp4`.

3. **Extract landmarks** (runs MediaPipe over every clip, slow): `python -m asl.dataset`

4. **Train** (prints accuracy + a confusion matrix): `python -m asl.train`

5. **Check it**, including the streamed webcam replay: `python -m scripts.verify_model --live`

6. **Update the browser demo**: `python -m scripts.export_onnx` writes
   `web/sign_lstm.onnx` + `web/labels.json`.

## Browser demo

[`web/`](web/) is a static page that runs the whole pipeline client-side:
MediaPipe tasks-vision for the skeleton and ONNX Runtime Web for the LSTM, with
the same window and end-of-sign logic ported to JavaScript. Serve it locally
with `python -m http.server -d web`. It's deployed on Vercel from that folder.

## Project layout

| Path | Job |
|---|---|
| `asl/config.py` | Constants, paths, vocabulary, live-inference tuning |
| `asl/landmarks.py` | Frame → normalized landmark vector (shared by everything) |
| `asl/dataset.py` | WLASL videos → landmark-sequence arrays |
| `asl/augment.py` | Landmark-space training augmentation |
| `asl/model.py` | The LSTM classifier (save/load) |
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
- A bigger vocabulary once there's more data per sign.
- Fingerspelling recognition for words outside the vocabulary.
