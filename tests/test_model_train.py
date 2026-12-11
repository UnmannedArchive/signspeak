"""Smoke test: the training pipeline must be able to learn separable signs.

We synthesize 3 classes, each a distinct landmark-sequence pattern plus noise,
then assert train_model overfits them. This exercises model.py + train.py end to
end without needing WLASL.
"""
import numpy as np

from asl import config as C
from asl.dataset import resample_sequence
from asl.train import train_model


def _synthetic_dataset(n_per_class=24, classes=3, T=16, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, size=(classes, T, C.FEATURE_DIM)).astype(np.float32)
    X, y = [], []
    for c in range(classes):
        for _ in range(n_per_class):
            sample = base[c] + rng.normal(0, 0.15, size=(T, C.FEATURE_DIM)).astype(np.float32)
            X.append(sample)
            y.append(c)
    X = np.stack(X)
    y = np.array(y, dtype=np.int64)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def test_pipeline_learns_separable_classes():
    X, y = _synthetic_dataset()
    result = train_model(X, y, num_classes=3, epochs=60, lr=1e-3, seed=0)
    assert result["train_acc"] >= 0.9, f"pipeline failed to learn: {result['train_acc']}"
    assert result["val_acc"] >= 0.7, f"poor generalization on toy data: {result['val_acc']}"


def test_resample_sequence_shapes():
    F = C.FEATURE_DIM
    short = np.ones((5, F), dtype=np.float32)
    long = np.ones((90, F), dtype=np.float32)
    empty = np.zeros((0, F), dtype=np.float32)

    assert resample_sequence(short, 32).shape == (32, F)
    assert resample_sequence(long, 32).shape == (32, F)
    assert resample_sequence(empty, 32).shape == (32, F)


def test_hand_features_use_same_coordinates_for_either_signing_hand():
    import torch
    from asl.augment import flip_horizontal
    from asl.hand_model import HandFeatures

    rng = np.random.default_rng(91)
    clip = rng.normal(size=(C.SEQ_LEN, C.FEATURE_DIM)).astype(np.float32)
    clip[:, C.LH_SLICE] = 0
    features = HandFeatures()
    original, mirror = features(torch.from_numpy(np.stack([clip, flip_horizontal(clip)])))
    torch.testing.assert_close(original, mirror)


def test_duplicate_video_prefers_held_out_segment(tmp_path, monkeypatch):
    import json
    from asl.dataset import _select_instances

    def instance(video_id, split, start):
        (tmp_path / f"{video_id}.mp4").touch()
        return dict(video_id=video_id, split=split, url="clip", frame_start=start, frame_end=-1)

    data = [{"gloss": "hot", "instances": [instance("a", "train", 1),
                                           instance("b", "test", 1),
                                           instance("c", "train", 50)]}]
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps(data))
    monkeypatch.setattr(C, "WLASL_JSON", metadata)
    monkeypatch.setattr(C, "WLASL_VIDEO_DIR", tmp_path)
    monkeypatch.setattr(C, "MIN_SAMPLES_PER_GLOSS", 1)
    assert [i["video_id"] for i in _select_instances()["hot"]] == ["b", "c"]


def test_hand_checkpoint_preserves_logits(tmp_path):
    import torch
    from asl.hand_kernel import HandKernel
    from asl.hand_model import HandConv, HandEnsemble
    from asl.model import load_model, save_model

    X, y = _synthetic_dataset(n_per_class=3, T=C.SEQ_LEN)
    model = HandEnsemble([HandConv(3)], HandKernel.fit(X, y, 3)).eval()
    labels = ["a", "b", "c"]
    weights, names = tmp_path / "sign_lstm.pt", tmp_path / "labels.json"
    save_model(model, labels, weights, names)
    loaded, loaded_labels = load_model(weights, names)
    assert loaded_labels == labels
    with torch.no_grad():
        x = torch.from_numpy(X[:2])
        torch.testing.assert_close(loaded(x), model(x))
