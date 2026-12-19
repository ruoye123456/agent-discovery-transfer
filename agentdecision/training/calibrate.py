"""Fit a positive temperature without changing the binary decision surface."""

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from agentdecision.data.squares import blocks

WORK = Path("cache/ad")
OUT = Path("agentdecision/results")
BASE = Path("dist/generalist/modern-final")
MODEL = Path("agentdecision/model")


def brier(z):
    return ((expit(z) - [0, 1]) ** 2).mean()


def fit(z):
    def nll(t):
        return np.logaddexp(0, z * [1, -1] / t).mean()

    return float(minimize_scalar(nll, method="bounded", bounds=(0.1, 10)).x)


def calibrate(mode, data):
    threshold = float(data["threshold"])
    z = data["scores"] - threshold
    groups = np.array([s for s, _, _ in blocks("dev") for i in range(2)])
    square = z[: len(groups)]
    out = np.zeros_like(square)
    folds = []
    for train, test in GroupKFold(5).split(square, groups=groups):
        temp = fit(square[train])
        out[test] = square[test] / temp
        folds.append(
            [
                mode,
                " / ".join(sorted(set(groups[test]))),
                len(test) * 2,
                temp,
                brier(square[test]),
                brier(out[test]),
            ]
        )
    folds.append([mode, "pooled", len(groups) * 2, "", brier(square), brier(out)])
    cuts = [200, 1300] + ([1700] if len(z) > 1700 else [])
    quality = float(np.mean([x.mean() for x in np.split((z >= 0) == [0, 1], cuts)]))
    return {
        "validation": quality,
        "epoch": int(data["epoch"]),
        "threshold": threshold,
        "temperature": fit(z),
    }, folds


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(replay=False):
    cfg = {}
    modes = ["bce", "square", "mixed-bce", "mixed-square", "lora-bce", "lora-square"]
    if not replay:
        packed = {}
        for mode in modes:
            with np.load(WORK / f"{mode}.npz") as source:
                for key in source.files:
                    packed[mode + "/" + key] = source[key]
        np.savez_compressed(OUT / "validation.npz", **packed)
    saved = np.load(OUT / "validation.npz")
    with (OUT / "folds.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["model", "industries", "n", "temperature", "raw_brier", "scaled_brier"]
        )
        for name in modes:
            trial = {k: saved[name + "/" + k] for k in ("scores", "threshold", "epoch")}
            cfg[name], folds = calibrate(name, trial)
            w.writerows(folds)
    (OUT / "selection.json").write_text(json.dumps(cfg, indent=2) + "\n")
    saved.close()
    if replay:
        return
    MODEL.mkdir(parents=True, exist_ok=True)
    path = MODEL / "update.safetensors"
    mode = max(["mixed-square", "lora-square"], key=lambda k: cfg[k]["validation"])
    shutil.copyfile(WORK / f"{mode}.safetensors", path)
    settings = dict(
        cfg[mode],
        mode=mode,
        base=digest(BASE / "model.safetensors"),
        tokenizer=digest(BASE / "tokenizer.json"),
        update=digest(path),
    )
    (MODEL / "config.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    publish("--replay" in sys.argv)
