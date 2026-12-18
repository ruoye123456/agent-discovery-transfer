"""Paired CIs and all printed reranking results from committed rank arrays."""

import csv
from pathlib import Path
import numpy as np
from agentselect.analysis.analyze import metrics

methods = [
    "TextPool",
    "PlainPool",
    "Pooled",
    "Marginal",
    "Ridge",
    "Joint",
    "Odds",
    "AdaptPooled",
    "AdaptRidge",
]
tags = ["source", "replicationsource", "blocked", "confirmblocked", "mule"]


def interval(labels, delta):
    _, idx, n = np.unique(labels, return_inverse=True, return_counts=True)
    total = np.bincount(idx, weights=delta)
    # Compress identical (cluster size, cluster difference) pairs.
    pairs, c = np.unique(np.column_stack([total, n]), axis=0, return_counts=True)
    draws = np.random.default_rng(1220).multinomial(len(n), c / c.sum(), size=10000)
    sums = draws @ pairs
    return np.percentile(100 * sums[:, 0] / sums[:, 1], [2.5, 97.5])


def compute():
    rows, changes, tables = [], [], {}
    for tag in tags:
        file = Path("agentselect/results", tag + ".npz")
        if not file.exists():
            continue
        d = dict(np.load(file))
        masks = {"All": np.ones(len(d["y"]), bool)}
        if tag == "mule":
            dense = np.load("agentselect/results/dense.npz")
            np.testing.assert_array_equal(dense["ids"], d["ids"])
            d["Dense"] = dense["rank"]
            masks = {
                "Original": ~d["edited"],
                "Matched": ~d["edited"] & np.isin(d["ids"], d["ids"][d["edited"]]),
                "Rewrite": d["edited"],
            }
        elif not tag.endswith("blocked"):
            masks.update(Seen=d["seen"], Unseen=~d["seen"])
        for group, m in masks.items():
            print(tag, group, m.sum(), len(np.unique(d["y"][m])), d["PoolHit"][m].mean().round(4))
            tables[tag, group] = {}
            for method in methods + (["Dense"] if tag == "mule" else []):
                values = metrics(d[method][m])
                tables[tag, group][method] = " & ".join(f"{v:.2f}" for v in values)
                rows.append([tag, group, method, m.sum(), *values.round(2)])
            for a, b in [
                ("AdaptRidge", "Ridge"),
                ("AdaptRidge", "AdaptPooled"),
                ("AdaptRidge", "TextPool"),
                ("Ridge", "Pooled"),
                ("Ridge", "Marginal"),
                ("Joint", "Pooled"),
                ("Joint", "Marginal"),
                ("Joint", "Ridge"),
                ("Joint", "TextPool"),
            ]:
                for cutoff in (1, 10):
                    delta = (d[a][m] <= cutoff).astype(int) - (d[b][m] <= cutoff)
                    ci = interval(d["y"][m], delta)
                    changes.append(
                        [tag, group, a, b, cutoff, *np.round([100 * delta.mean(), *ci], 2)]
                    )
    for name, header, body in [
        ("rerank", "split group method n H1 H10 MRR10", rows),
        ("contrasts", "split group method reference cutoff delta lower upper", changes),
    ]:
        with open("agentselect/results/" + name + ".csv", "w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(body)
    for name, keys in [
        (
            "holdouts",
            [("replicationsource", "Seen"), ("blocked", "All"), ("confirmblocked", "All")],
        ),
        ("scores", [(s, "All") for s in tags[:3]]),
        (
            "cold",
            [
                (s, g)
                for s, g in [
                    ("source", "Seen"),
                    ("source", "Unseen"),
                    ("replicationsource", "Unseen"),
                ]
            ],
        ),
        ("external", [("mule", g) for g in ("Original", "Matched", "Rewrite")]),
    ]:
        if not all(k in tables for k in keys):
            continue
        with open("agentselect/paper/" + name + ".tex", "w") as f:
            for method in tables[keys[0]]:
                print(method, "&", " & ".join(tables[k][method] for k in keys), r"\\", file=f)


if __name__ == "__main__":
    compute()
