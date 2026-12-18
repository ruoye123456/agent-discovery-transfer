"""Plot controlled mixture diagnostics. Error bars are across subsamples."""

import csv
import matplotlib.pyplot as plt
import numpy as np

raw = list(csv.reader(open("agentselect/results/stress.csv")))[1:]
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
with open("agentselect/results/mixtures.csv", "w") as stream:
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(
        ["split", "seen", "prior", "raw", "guard", "boundary", "raw_sd", "guard_sd", "boundary_sd"]
    )
    for ax, name, tag in zip(axes, ["Primary", "Second"], ["source", "replicationsource"]):
        chunks = [
            np.array([r[3:] for r in raw if r[0] == tag and int(r[1]) == k], float)
            for k in [0, 250, 500, 750, 1000]
        ]
        for i, c in enumerate(chunks):
            w.writerow(
                [
                    tag,
                    25 * i,
                    *np.round(c[:, [0, 1, 4, 7]].mean(0), 3),
                    *np.round(c[:, [1, 4, 7]].std(0), 3),
                ]
            )
        for j, color, label, marker in [
            (1, "#334d66", "Ridge", "o"),
            (7, "#c36a28", "Boundary", "s"),
            (4, "#00887c", "AdaptRidge", "^"),
        ]:
            ax.errorbar(
                np.arange(5) * 25,
                [v[:, j].mean() for v in chunks],
                yerr=[v[:, j].std() for v in chunks],
                color=color,
                marker=marker,
                ms=4,
                capsize=2,
                label=label,
                lw=1.6,
            )
        ax.set(xticks=np.arange(5) * 25, xlabel="Seen targets (%)", title=name)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Hit@1 (%)")
fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.9], pad=0.45)
fig.savefig("agentselect/paper/stress.pdf")
