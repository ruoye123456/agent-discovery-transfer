"""Paired evidence. Published numeric tables can be regenerated without CUDA."""

import csv
import json

import numpy as np

from agentdecision.frontier.data import PUBLIC, ROOT
from decision.generalist.data import ROOT as LEGACY
from decision.generalist.data import read

ACTION = ["blind", "challenges", "external", "near", "cross"]
SPLITS = ACTION + PUBLIC
MODELS = [
    "modern-base",
    "modern-bce",
    "modern-pair",
    "modern-clean",
    "modern-trap",
    "small-base",
    "small-bce",
    "small-pair",
    "small-clean",
    "large-clean",
    "large-base",
    "large-bce",
    "duo",
    "trio",
]


def write(name, fields, rows):
    with (ROOT / "results" / name).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def reference(s):
    if s in ("external", "challenges"):
        data = list(
            map(
                json.loads,
                (LEGACY / "results" / f"jev-1.16-{s}.jsonl").read_text().splitlines(),
            )
        )
        lookup = {(r["id"], r["y"]): r["p"] for r in data}
        p = np.array([[lookup[r["id"], y] for y in (0, 1)] for r in read(s)])
    else:
        data = list(
            map(
                json.loads,
                (ROOT / "predictions" / f"jev-{s}.jsonl").read_text().splitlines(),
            )
        )
        p = np.zeros((len(data) // 2, 2)) + np.nan
        for r in data:
            p[r["i"], r["y"]] = r["p"]
    assert len(data) == p.size and np.isfinite(p).all()
    return p, np.median([r["ms"] for r in data])


def groups(s, n):
    if s == "blind":
        return np.repeat(np.arange(12), 10)
    if s == "near":
        return np.repeat(
            list(json.loads((ROOT.parent / "curriculum/holdout.json").read_text()))[
                10:
            ],
            20,
        )
    if s == "cross":
        from agentdecision.data.squares import blocks

        return np.array([k for k, _, _ in blocks("test") for _ in range(2)])
    if s == "external":
        return np.repeat(np.arange(12), 8)
    if s in ("SGD", "ToolRet"):
        with (ROOT / "results" / "index.csv").open() as f:
            labels = [r["group"] for r in csv.DictReader(f) if r["source"] == s]
        assert len(labels) == n
        return np.array(labels)
    return np.arange(n)


def trial(pred, group, seed):
    # pred shape (models, requests, candidates). Resample paired whole clusters.
    hit = pred == [0, 1]
    _, inverse = np.unique(group, return_inverse=True)
    counts = np.zeros((max(inverse) + 1, pred.shape[0], 4))
    stats = np.stack(
        [hit.sum(2), pred[:, :, 1], pred.sum(2), np.ones_like(pred[:, :, 1])], axis=-1
    )
    np.add.at(counts, inverse, stats.transpose(1, 0, 2))
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(
        len(counts), np.full(len(counts), 1 / len(counts)), size=5000
    )
    h, tp, pos, n = (
        (weights @ counts.reshape(len(counts), -1))
        .reshape(5000, -1, 4)
        .transpose(2, 0, 1)
    )
    return np.stack([h / (2 * n), 2 * tp / (pos + n)], axis=-1)


def report():
    models = [k for k in MODELS if (ROOT / "predictions" / f"{k}.npz").exists()]
    data = {k: np.load(ROOT / "predictions" / f"{k}.npz") for k in models}
    (ROOT / "artifacts" / "thresholds.json").write_text(
        json.dumps({k: float(v["threshold"]) for k, v in data.items()}, indent=2) + "\n"
    )
    names = ["jev-1.16", *models]
    rows, intervals, selection = [], [], []
    for k, v in data.items():
        h = (v["dev"] >= v["threshold"]) == [0, 1]
        selection.append(
            [
                k,
                float(v["threshold"]),
                h.mean(),
                h.all(1).mean(),
                0.5 * (h.mean() + h.all(1).mean()),
            ]
        )
    write("development.csv", "model threshold accuracy both quality", selection)
    draws = {}
    for s in SPLITS:
        if (
            s not in ("external", "challenges")
            and not (ROOT / "predictions" / f"jev-{s}.jsonl").exists()
        ):
            continue
        ref, ms = reference(s)
        pred = np.array([ref >= 0.5] + [d[s] >= d["threshold"] for d in data.values()])
        group = groups(s, len(ref))
        samples = trial(pred, group, 812 + SPLITS.index("near" if s == "cross" else s))
        draws[s] = samples
        for i, (name, p) in enumerate(zip(names, pred)):
            hit = p == [0, 1]
            fp, fn = (~hit).sum(0)
            tp = len(p) - fn
            rows.append(
                [
                    s,
                    name,
                    p.size,
                    hit.mean(),
                    2 * tp / (2 * tp + fp + fn),
                    hit.all(1).mean(),
                    fp,
                    fn,
                    ms if not i else "",
                ]
            )
            if i:
                cmp = ["jev-1.16", "modern-base", name.split("-")[0] + "-base"]
                for key in dict.fromkeys(cmp):
                    if name == key or key not in names:
                        continue
                    j = names.index(key)
                    ci = np.percentile(
                        samples[:, i] - samples[:, j], [2.5, 97.5], axis=0
                    )
                    intervals.append([s, name, key, len(set(group)), *(ci.T.flatten())])
    avg = []
    for label, tracks in [("action", ACTION), ("public", PUBLIC)]:
        if not all(s in draws for s in tracks):
            continue
        estimates = np.mean([draws[s] for s in tracks], axis=0)
        for j, name in enumerate(names):
            metrics = np.mean(
                [r[3:6] for r in rows if r[1] == name and r[0] in tracks], axis=0
            )
            ci = np.percentile(estimates[:, j] - estimates[:, 0], [2.5, 97.5], axis=0)
            avg.append([label, name, *metrics, *ci.T.flatten()])
    write("macro.csv", "track model accuracy f1 both acc_lo acc_hi f1_lo f1_hi", avg)
    write("scores.csv", "split model n accuracy f1 both fp fn remote_median_ms", rows)
    write(
        "paired.csv",
        "split model reference clusters accuracy_lo accuracy_hi f1_lo f1_hi",
        intervals,
    )


if __name__ == "__main__":
    report()
