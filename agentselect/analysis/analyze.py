"""Summarize stored test ranks without requiring raw queries."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

labels = {
    "TFIDF": "TF--IDF",
    "BM25": "BM25",
    "Profile": "Profile",
    "History": "History",
    "OverlapOnly": "Plain alone",
    "DiscountOnly": "Weighted alone",
    "Direct": "Direct",
    "Overlap": "Plain",
    "Discount": "Weighted",
    "OverlapFixed": "Plain fixed",
    "DiscountFixed": "Weighted fixed",
}


def metrics(r):
    return np.array([(r == 1).mean(), (r <= 10).mean(), np.where(r <= 10, 1 / r, 0).mean()]) * 100


def analyze(folder, tag):
    data = dict(np.load(folder / "ranks.npz"))
    warm, cov = data["seen"], data["coverage"]
    cold = ~warm
    groups = dict(
        All=cold | warm,
        Seen=warm,
        Unseen=cold,
        Full=cold & (cov == 1),
        Partial=cold & (cov > 0) & (cov < 1),
        Zero=cold & (cov == 0),
    )
    rng = np.random.default_rng(1220)
    print(tag, {k: int(g.sum()) for k, g in groups.items()})
    lines = []
    with (folder / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["method", "group", "n", "H1", "H10", "MRR10", "wins", "losses", "delta", "lo", "hi"]
        )
        for k, label in labels.items():
            values = []
            for name, g in groups.items():
                r = data[k][g]
                m = metrics(r)
                if name in ("All", "Seen", "Unseen"):
                    values.extend(m)
                delta = (r <= 10).astype(int) - (data["Direct"][g] <= 10)
                # Multinomial resampling is exact for the empirical distribution of paired differences.
                counts = np.bincount(delta + 1, minlength=3)
                boot = rng.multinomial(len(r), counts / len(r), size=10000)
                ci = np.percentile((boot[:, 2] - boot[:, 0]) * 100 / len(r), [2.5, 97.5])
                w.writerow(
                    [
                        k,
                        name,
                        len(r),
                        *np.round(m, 2),
                        counts[2],
                        counts[0],
                        *np.round([100 * delta.mean(), *ci], 2),
                    ]
                )
            if k.endswith("Fixed") and np.array_equal(data[k], data[k[:-5]]):
                continue
            lines.append(label + " & " + " & ".join(f"{v:.2f}" for v in values) + r" \\")
    Path("agentselect/paper", tag + ".tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.loads((folder / "validation.json").read_text())["params"])
    if tag == "primary":
        fig, ax = plt.subplots(figsize=(5.1, 2.55))
        names = ["Seen", "Full", "Partial", "Zero"]
        x = np.arange(4)
        for j, (key, color) in enumerate(
            [("Direct", "#405b72"), ("Overlap", "#119386"), ("Discount", "#d67838")]
        ):
            height = [metrics(data[key][groups[n]])[1] for n in names]
            ax.bar(x + (j - 1) * 0.245, height, 0.225, label=labels[key], color=color)
        ax.set_xticks(x, [f"{n}\n({groups[n].sum():,})" for n in names])
        ax.set_ylabel("Hit@10 (%)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 0.97))
        fig.tight_layout(pad=0.25)
        fig.savefig("agentselect/paper/coverage.pdf")


if __name__ == "__main__":
    for folder, tag in [(Path("agentselect/results"), "primary"), (Path("agentselect/results/replication"), "repeat")]:
        if (folder / "ranks.npz").exists():
            analyze(folder, tag)
