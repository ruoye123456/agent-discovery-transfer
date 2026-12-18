"""Recompute metrics and paired intervals from saved labels and predictions."""

import csv
import json

import numpy as np

from decision.generalist.data import ROOT

RES = ROOT / "results"


def rows(path, offset=0):
    raw = list(map(json.loads, path.read_text().splitlines()))[offset:]
    data = {(r["id"], r["y"]): r for r in raw}
    ids = sorted({k for k, _ in data})
    assert len(raw) == len(data) == 2 * len(ids)
    return (
        ids,
        np.array([[data[k, y]["p"] >= 0.5 for y in (0, 1)] for k in ids]),
        np.array([r["ms"] for r in raw]),
    )


def metrics(a):
    fp, tp = a.sum(-2).T
    n = a.shape[-2]
    return np.stack(
        [
            (n + tp - fp) / (2 * n),
            2 * tp / (n + tp + fp),
            ((~a[..., 0]) & a[..., 1]).mean(-1),
        ],
        -1,
    )


def report():
    summary = []
    gaps = []
    for split, n in [
        ("shared", 256),
        ("blind", 192),
        ("challenges", 24),
        ("external", 96),
        ("confirm", 160),
        ("test", 3547),
    ]:
        preds = {}
        expected = None
        for model in (
            "joint-final",
            "modern-final",
            "gemini-decision-1",
            "gemini-decision-2",
        ):
            if model.startswith("gemini"):
                if split == "test":
                    continue
                if split == "shared":
                    ids, a, ms = rows(ROOT.parent / "results" / (model + ".jsonl"), 128)
                else:
                    ids, a, ms = rows(
                        RES
                        / (
                            model
                            + (
                                "-" + split
                                if split in ("challenges", "external", "confirm")
                                else ""
                            )
                            + ".jsonl"
                        )
                    )
            else:
                ids, a, ms = rows(RES / (model + "-" + split + ".jsonl"))
            assert len(ids) == n and (expected is None or expected == ids)
            expected = ids
            preds[model] = a
            summary.append(
                [
                    split,
                    model,
                    2 * n,
                    *metrics(a),
                    *np.percentile(ms, [50, 95]),
                    int(a[:, 0].sum()),
                    int((~a[:, 1]).sum()),
                ]
            )
            print(split, model, np.round(summary[-1][3:8], 4))
        if split == "test":
            continue
        ix = np.random.default_rng(37).integers(n, size=(10000, n))
        boot = {k: metrics(a[ix]) for k, a in preds.items()}
        for m in ["joint-final", "modern-final"]:
            for g in ["gemini-decision-1", "gemini-decision-2"]:
                delta = boot[m] - boot[g]
                for i, metric in enumerate(["accuracy", "f1"]):
                    gaps.append(
                        [
                            split,
                            m,
                            g,
                            metric,
                            metrics(preds[m])[i] - metrics(preds[g])[i],
                            *np.percentile(delta[:, i], [2.5, 97.5]),
                        ]
                    )
    for name, labels, records in [
        (
            "metrics",
            "split model n accuracy yes_f1 both_correct median_ms p95_ms fp fn",
            summary,
        ),
        ("paired", "split model comparator metric delta low95 high95", gaps),
    ]:
        with (RES / (name + ".csv")).open("w") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(labels.split())
            writer.writerows(records)


if __name__ == "__main__":
    report()
