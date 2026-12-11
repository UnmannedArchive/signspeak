"""Compare classifiers on repeated stratified train+val folds. No test scoring."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import RepeatedStratifiedKFold

from asl import config as C
from asl.hand_kernel import HandKernel
from asl.train import train_model
from asl.train_hand import fit_hand

SEEDS = (17, 29, 43)


def run_fold(job):
    proc, index, variant = job
    torch.set_num_threads(1)
    mask = np.isin(np.load(proc / "splits.npy", allow_pickle=True), ["train", "val"])
    X, y = np.load(proc / "X.npy")[mask], np.load(proc / "y.npy")[mask]
    labels = json.loads((proc / "labels.json").read_text())
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026)
    tr, va = list(cv.split(X, y))[index]
    scores = {}

    def record(name, logits):
        pred = logits.argmax(1).tolist()
        scores[name] = {"correct": int((np.array(pred) == y[va]).sum()), "pred": pred}

    if variant in ("all", "baseline"):
        model = train_model(X[tr], y[tr], num_classes=len(labels), augment=True,
                            epochs=250, seed=0)["model"]
        with torch.no_grad():
            record("baseline", model(torch.from_numpy(X[va])))
    if variant in ("all", "hand"):
        kernel = HandKernel.fit(X[tr], y[tr], len(labels))
        with torch.no_grad():
            kernel_logits = kernel(torch.from_numpy(X[va]))
        record("kernel", kernel_logits)
        members = []
        for seed in SEEDS:
            model = fit_hand(X[tr], y[tr], len(labels), seed)
            with torch.no_grad():
                members.append(model(torch.from_numpy(X[va])))
        record("hand", members[0])
        ensemble_logits = torch.stack(members).mean(0)
        record("ensemble", ensemble_logits)
        record("ensemble+kernel", (ensemble_logits + kernel_logits) / 2)
    return {"fold": index, "rows": va.tolist(), "true": y[va].tolist(), "scores": scores}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--variant", choices=["all", "baseline", "hand"], default="all")
    p.add_argument("--data", type=Path, default=C.PROCESSED_DIR)
    p.add_argument("--output", type=Path, help="Optional per-fold out-of-fold predictions (JSON)")
    args = p.parse_args()
    jobs = [(args.data, i, args.variant) for i in range(10)]
    with ProcessPoolExecutor(args.workers) as pool:
        folds = []
        for fold in pool.map(run_fold, jobs):
            folds.append(fold)
            print(f"Fold {fold['fold'] + 1}", {k: v["correct"] / len(fold["true"])
                                              for k, v in fold["scores"].items()}, flush=True)
    if args.output:
        args.output.write_text(json.dumps(folds))
    for name in folds[0]["scores"]:
        acc = np.array([f["scores"][name]["correct"] / len(f["true"]) for f in folds])
        print(f"{name}: {100 * acc.mean():.2f}% +/- {100 * acc.std(ddof=1):.2f} pp")


if __name__ == "__main__":
    main()
