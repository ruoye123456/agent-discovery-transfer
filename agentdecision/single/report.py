"""Compute paired action-test intervals using the published resampling groups."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from agentdecision.frontier.evaluation.report import (
    ACTION,
    ROOT,
    groups,
    reference,
    trial,
)

from .teachers import CACHE


def report(names):
    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    models = {"trio": np.load(ROOT / "predictions/trio.npz")}
    models.update({name: np.load(CACHE / (name + ".npz")) for name in names})
    order = ["jev-1.16", *models]
    results = []
    draws = []
    rows = []
    errors = []
    for key in ACTION:
        y = reference(key)[0] >= 0.5
        pred = np.stack(
            [y] + [data[key] >= data["threshold"] for data in models.values()]
        )
        assert pred.shape[1:] == y.shape and y.shape[1] == 2
        for name, data in models.items():
            score = data[key]
            p = score >= data["threshold"]
            reversal = (p[:, 0] & ~p[:, 1]).sum()
            both = p.all(1).sum()
            neither = (~p).all(1).sum()
            assert both + neither + 2 * reversal == (p != [0, 1]).sum()
            errors.append(
                [
                    key,
                    name,
                    len(y),
                    both,
                    neither,
                    reversal,
                    (score[:, 1] > score[:, 0]).sum(),
                    (score[:, 1] == score[:, 0]).sum(),
                ]
            )
        sector = groups(key, len(y))
        seed = 812 + ACTION.index("near" if key == "cross" else key)
        draws.append(trial(pred, sector, seed))
        fp = pred[:, :, 0].sum(1)
        fn = (~pred[:, :, 1]).sum(1)
        tp = len(y) - fn
        summary = np.stack(
            [1 - (fp + fn) / y.size, 2 * tp / (2 * tp + fp + fn)], axis=1
        )
        results.append(summary)
        for i, m in enumerate(order):
            rows.append([key, m, y.size, *summary[i], fp[i], fn[i]])
    avg = np.mean(results, axis=0)
    with (folder / "pairs.csv").open("w") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(
            [
                "split",
                "model",
                "requests",
                "accept_both",
                "reject_both",
                "reversed",
                "positive_higher",
                "equal",
            ]
        )
        out.writerows(errors)
    distribution = np.mean(draws, axis=0)
    with (folder / "action.csv").open("w") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(
            ["split", "model", "decisions", "accuracy", "positive_f1", "fp", "fn"]
        )
        out.writerows(rows)
        for m, v in zip(order, avg):
            print(m, np.round(v * 100, 2))
            out.writerow(["macro", m, "", *v, "", ""])
    with (folder / "differences.csv").open("w") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["model", "baseline", "metric", "delta_pp", "lo95", "hi95"])
        controls = {
            "rerank-causal": "rerank-reference",
            "rerank-bi": "rerank-causal",
            "zh-causal": "chinese-base",
            "zh-bi": "zh-causal",
            "compact-bi": "compact",
            "compact": "chinese-base",
            "kev-fit": "kev-base",
            "kev-bi": "kev-fit",
            "kev-center": "kev-fit",
            "kev-reference": "kev-base",
            "replay-causal": "kev-reference",
            "replay-bi": "replay-causal",
            "expanded": "replay-bi",
            "scaled": "expanded",
        }
        for i in range(2, len(order)):
            peers = [0, 1]
            if order[i] == "kev-fit" and "kev-reference" in order:
                peers.append(order.index("kev-reference"))
            baseline = controls.get(order[i])
            if baseline in order:
                peers.append(order.index(baseline))
            for j in peers:
                delta = distribution[:, i] - distribution[:, j]
                for k, metric in enumerate(("accuracy", "positive_f1")):
                    ci = np.percentile(100 * delta[:, k], [2.5, 97.5])
                    out.writerow(
                        [order[i], order[j], metric, 100 * (avg[i, k] - avg[j, k]), *ci]
                    )
    with (folder / "timing.csv").open("w") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(
            [
                "model",
                "widths",
                "calls",
                "median_ms",
                "p95_ms",
                "changed",
                "served_acc",
                "served_f1",
            ]
        )
        for name in [*names, "compact-192"]:
            path = CACHE / (name + ".latency.json")
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            p = np.array(run["pred"]).reshape(-1, 2)
            ms = np.array(run["ms"])
            assert len(ms) == p.size == 240
            out.writerow(
                [
                    name,
                    str(run["widths"]),
                    len(ms),
                    np.median(ms),
                    np.percentile(ms, 95),
                    run["changed"],
                    (p == [0, 1]).mean(),
                    2 * p[:, 1].sum() / (len(p) + p.sum()),
                ]
            )


if __name__ == "__main__":
    report(sys.argv[1:])
