"""Validation response curves for a fixed direct vote coefficient."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(5.1, 2.65))
grid = [0, 0.125, 0.25, 0.5, 1, 2, 4]
for folder, n, style in [("agentselect/results", 7653, "-"), ("agentselect/results/replication", 7775, "--")]:
    hits = json.loads((Path(folder) / "validation.json").read_text())["hits"]
    for key, label, color, marker in [
        ("Overlap", "Plain", "#08786b", "o"),
        ("Discount", "Weighted", "#c06324", "s"),
    ]:
        scores = [100 * hits[str((key, 1, t))] / n for t in grid]
        print(folder, key, np.round(scores, 2))
        ax.plot(
            range(7),
            scores,
            marker=marker,
            ms=4,
            ls=style,
            color=color,
            label=label if style == "-" else None,
        )
ax.set_xticks(range(7), ["0", "1/8", "1/4", "1/2", "1", "2", "4"])
ax.set_xlabel("Transfer coefficient β at α = 1")
ax.set_ylabel("Validation Hit@10 (%)")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout(pad=0.35)
fig.savefig("agentselect/paper/sensitivity.pdf")
