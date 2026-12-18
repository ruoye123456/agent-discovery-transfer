"""Visualize proxy rates and their compatible intervals."""

import csv
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5.0, 2.55))
names = {
    "source": "Primary",
    "replicationsource": "Second",
    "blocked": "Holdout I",
    "confirmblocked": "Holdout II",
    "mule": "MuleRun",
}
with open("agentselect/results/priors.csv") as f:
    rates = {r["dataset"]: r for r in csv.DictReader(f) if r["edited"] == "0"}
for j, k in enumerate(names):
    lo, hi, x = [float(rates[k][s]) for s in ["low", "high", "observed"]]
    ax.plot([lo, hi], [j, j], lw=7, color="#bfd5de", solid_capstyle="round")
    ax.scatter(x, j, s=43, color="#c45e24" if x < lo else "#006b63", zorder=3)
    ax.text(x - 0.027, j, f"{x:.2f}", ha="right", va="center", fontsize=9)
ax.set_yticks(range(len(names)), names.values())
ax.set(xlim=(-0.025, 1.01), ylim=(4.5, -0.5), xlabel="Fraction of text winners with history")
ax.spines[["top", "left", "right"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout(pad=0.35)
fig.savefig("agentselect/paper/proxy.pdf")
