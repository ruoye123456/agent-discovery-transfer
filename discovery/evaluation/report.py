"""Recompute tables and paired comparisons directly from execution records."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from discovery.inference.engine import RUNS
from discovery.inference.policy import core

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
TASKS = ["Hotpot", "2Wiki", "MuSiQue"]
LABELS = {
    "Fixed": "Best fixed",
    "Clean": "Clean",
    "Mean": "Mean",
    "Worst": "Minimum",
    "Product": "Product",
    "Size": "Size",
    "Tree": "Action tree",
    "Shared": "Shared",
    "reinforce17": "REINFORCE",
    "hybrid17": "Hybrid",
    "Release": "Released",
    "Transfer": "Transfer",
    "Oracle": "Oracle",
}
TEST = slice(1400, None)


def assess(name):
    d = np.load(OUT / (name + ".npz"))
    states, gold = d["states"][TEST], d["gold"][TEST]
    y = (states & gold[:, None]) == gold[:, None]
    hits = y[:, RUNS]
    selected = dict(np.load(OUT / (name + "-actions.npz")))
    assert np.array_equal(hits.all(2), (core(states) & gold[:, None]) == gold[:, None])

    def measure(h):
        return np.column_stack([h[:, 0], h[:, 1:].mean(1), h.all(1)])

    result = {k: measure(hits[np.arange(len(gold)), v]) for k, v in selected.items()}
    result["Random"] = np.stack(
        [hits[:, :, 0].mean(1), hits[:, :, 1:].mean((1, 2)), hits.all(2).mean(1)], 1
    )
    result["Full"] = measure(y[:, [255] + [255 ^ (1 << i) for i in range(8)]])
    for k in ["Shared", "Clean", "Worst", "Release"]:
        chosen = selected[k]
        c = core(states)[np.arange(len(gold)), chosen]
        print(name, k, "mean intersection", np.bitwise_count(c).mean().round(3))
    return result


def stats(r):
    return (100 * r.mean(0)).round(2)


def main():
    allsets = {k: assess(k) for k in TASKS}
    allsets["All"] = {
        k: np.concatenate([s[k] for s in allsets.values()]) for k in allsets[TASKS[0]]
    }
    with open(OUT / "scores.csv", "w") as f, open(OUT / "paired.csv", "w") as g:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "method", "clean", "mean_deletion", "robust"])
        u = csv.writer(g, lineterminator="\n")
        u.writerow(["dataset", "method", "baseline", "wins", "losses", "delta", "lo", "hi"])
        for name, res in allsets.items():
            for k, v in res.items():
                w.writerow([name, k, *stats(v)])
            for a in ["Shared", "Release"]:
                for b in [
                    "Clean",
                    "Mean",
                    "Worst",
                    "Product",
                    "Tree",
                    "Size",
                    "Fixed",
                    "Full",
                    "Shared",
                ]:
                    diff = res[a][:, 2] - res[b][:, 2]
                    rng = np.random.default_rng(1220)
                    boot = np.zeros(10000)
                    for chunk in np.split(diff, len(diff) // 700):
                        freq = np.bincount(chunk.astype(int) + 1, minlength=3)
                        draws = rng.multinomial(700, freq / 700, size=len(boot))
                        boot += draws[:, 2] - draws[:, 0]
                    ci = np.percentile(100 * boot / len(diff), [2.5, 97.5])
                    u.writerow(
                        [
                            name,
                            a,
                            b,
                            int(sum(diff == 1)),
                            int(sum(diff == -1)),
                            *np.round([100 * diff.mean(), *ci], 2),
                        ]
                    )
    with open(ROOT / "paper" / "scores.tex", "w") as f:
        for key in [
            "Random",
            "Fixed",
            "Full",
            "Clean",
            "Mean",
            "Worst",
            "Product",
            "Size",
            "Tree",
            "Shared",
            "reinforce17",
            "hybrid17",
            "Release",
            "Transfer",
            "Oracle",
        ]:
            line = [LABELS.get(key, key)]
            for name in allsets:
                line.extend(f"{v:.2f}" for v in stats(allsets[name][key]))
            print(" & ".join(line), r"\\", file=f)
    with open(ROOT / "paper" / "seeds.tex", "w") as f:
        for variant in ["supervised", "reinforce", "hybrid"]:
            for seed in [17, 41, 83]:
                key = variant + str(seed)
                vals = [stats(v[key])[2] for v in allsets.values()]
                print(
                    variant.title(),
                    "&",
                    seed,
                    "&",
                    " & ".join(f"{v:.2f}" for v in vals),
                    r"\\",
                    file=f,
                )
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35))
    for ax, name in zip(axes, TASKS):
        for j, (key, label, col) in enumerate(
            [
                ("Clean", "Clean", "#8894a0"),
                ("Worst", "Min", "#d1763a"),
                ("Shared", "Shared", "#08796c"),
            ]
        ):
            vals = stats(allsets[name][key])
            ax.plot([j, j], [vals[2], vals[0]], color=col, lw=3)
            ax.scatter(j, vals[0], s=30, facecolor="white", edgecolor=col, zorder=3)
            ax.scatter(j, vals[2], s=30, color=col, zorder=4)
        ax.set(
            title=name, xlim=(-0.5, 2.5), xticks=range(3), xticklabels=["Clean", "Min", "Shared"]
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.margins(y=0.16)
    axes[0].set_ylabel("Success (%)")
    fig.tight_layout(pad=0.4)
    fig.savefig(ROOT / "paper" / "gap.pdf")


if __name__ == "__main__":
    main()
