"""Locked head, no tuning. Compare weighted objectives and the unconstrained reranker."""

import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from discovery.experiments.data import CACHE, TASKS, OUT, ROOT
from discovery.inference.engine import RUNS
from discovery.inference.policy import core, mass, scores, choose


def main():
    values = np.array([0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    subsets = {}
    for task in TASKS:
        d = dict(np.load(CACHE / (task + ".npz")))
        s = d["states"][1400:]
        g = d["gold"][1400:]
        l = scores(d["x"][1400:], np.load(ROOT / "runtime/head.npz"))
        top = (1 << np.argsort(-l, axis=1)[:, :4]).sum(1)
        hits = ((s & g[:, None]) == g[:, None])[:, RUNS]
        a, b = mass(l, s[:, RUNS[:, 0]]), mass(l, core(s))
        rows = []
        for w in values:
            idx = choose((1 - w) * a + w * b, a if w else b)
            h = hits[np.arange(len(g)), idx]
            rows.append(
                [
                    100 * h[:, 0].mean(),
                    100 * h[:, 1:].mean(),
                    100 * h.all(1).mean(),
                    100 * ((top & g) == g).mean(),
                ]
            )
        subsets[task] = np.array(rows)
    subsets["All"] = np.mean(list(subsets.values()), axis=0)
    with (OUT / "tradeoff.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["dataset", "weight", "clean", "outage", "robust", "unrestricted"])
        for name, records in subsets.items():
            for x, r in zip(values, records):
                out.writerow([name, x, *r.round(2)])
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    for i, name, col in [(0, "Clean", "#345d86"), (2, "Joint", "#008072")]:
        ax.plot(values, subsets["All"][:, i], "-o", label=name, color=col, ms=4)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set(xlabel="Joint objective weight", ylabel="Success (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="center")
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "paper/tradeoff.pdf")


if __name__ == "__main__":
    main()
