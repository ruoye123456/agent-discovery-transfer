"""Recompute every offline metric and paired interval from the published logits."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

OUT = Path("agentdecision/results")
WORK = Path("cache/ad")
MODELS = [
    "mini",
    "v2",
    "bce",
    "square",
    "mixed-bce",
    "mixed-square",
    "lora-bce",
    "lora-square",
]


def write(name, fields, rows):
    with (OUT / name).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def collect():
    a = np.stack(
        [np.load(WORK / f"{name}-pred.npz")["logits"] for name in MODELS], axis=1
    )
    np.savez_compressed(OUT / "logits.npz", scores=a.astype(np.float16))


def groups():
    idx = list(csv.DictReader((OUT / "index.csv").open()))
    for split, n in [("external", 96), ("challenges", 24)]:
        idx.extend({"source": split, "group": str(i)} for i in range(n))
    return np.array([r["source"] for r in idx]), np.array([r["group"] for r in idx])


def metrics(z, t, temp):
    p = z >= t
    hit = p == [0, 1]
    fp, fn = (~hit).sum(0)
    tp = len(z) - fn
    brier = lambda x: np.square(expit(x) - [0, 1]).mean()
    return [
        z.size,
        hit.mean(),
        2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        hit.all(1).mean(),
        fp,
        fn,
        brier(z),
        brier((z - t) / temp),
        np.mean(z[:, 1] > z[:, 0]) + 0.5 * np.mean(z[:, 1] == z[:, 0]),
    ]


def interval(p, labels):
    # Sufficient statistics per cluster, with both candidates and models kept together.
    _, inverse = np.unique(labels, return_inverse=True)
    correct = (p == [0, 1]).sum(-1)
    counts = np.zeros((inverse.max() + 1, len(MODELS), 4))
    np.add.at(
        counts,
        inverse,
        np.stack([correct, p[:, :, 1], p.sum(-1), np.ones_like(correct)], axis=-1),
    )
    rng = np.random.default_rng(482)
    stats = []
    for i in range(50):
        v = counts[rng.integers(len(counts), size=(100, len(counts)))].sum(1)
        h, tp, pos, n = v.transpose(2, 0, 1)
        stats.append(np.stack([h / (2 * n), 2 * tp / (pos + n)], axis=2))
    samples = np.concatenate(stats)
    main = MODELS.index(
        json.loads(Path("agentdecision/model/config.json").read_text())["mode"]
    )
    for i in (1, main - 1):
        delta = samples[:, main] - samples[:, i]
        yield [
            MODELS[i],
            len(counts),
            *np.percentile(delta, [2.5, 97.5], axis=0).T.flatten(),
        ]


def report():
    cfg = json.loads((OUT / "selection.json").read_text())
    cfg.update(
        mini={"threshold": -0.65, "temperature": 1},
        v2={"threshold": -0.1, "temperature": 1},
    )
    sources, cluster = groups()
    scores = np.load(OUT / "logits.npz")["scores"].astype(float)
    assert scores.shape == (len(sources), len(MODELS), 2) and np.isfinite(scores).all()
    rows, ci = [], []
    for source in dict.fromkeys(sources):
        m = sources == source
        predictions = []
        for name, z in zip(MODELS, scores[m].transpose(1, 0, 2)):
            t = cfg[name]["threshold"]
            result = metrics(z, t, cfg[name]["temperature"])
            p = z >= t
            exact = (
                (p == [0, 1]).reshape(-1, 4).all(1).mean()
                if source == "CrossAction"
                else ""
            )
            rows.append([source, name, *result, exact])
            predictions.append(p)
        for item in interval(np.stack(predictions, axis=1), cluster[m]):
            ci.append([source, *item])
    write(
        "metrics.csv",
        "source model n accuracy yes_f1 both fp fn raw_brier brier rank square_exact",
        rows,
    )
    write(
        "intervals.csv", "source reference clusters acc_low acc_high f1_low f1_high", ci
    )


if __name__ == "__main__":
    if "--collect" in sys.argv:
        collect()
    report()
