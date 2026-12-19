"""Skill-overlap diagnostic, study tables and a paired comparison plot."""

import csv
import json
import re

import numpy as np
from matplotlib import pyplot as plt

from agentdecision.data.squares import blocks
from agentdecision.report import MODELS, OUT, groups, metrics, write


def near():
    def tokens(t):
        return set(re.findall(r"\w+", t.casefold()))

    high = []
    for _, _, ((_, n, p), _) in blocks("test"):
        a, b = tokens(n[1]), tokens(p[1])
        high.extend([len(a & b) / len(a | b) >= 0.25] * 2)
    high = np.array(high)
    scores = np.load(OUT / "logits.npz")["scores"][groups()[0] == "CrossAction"].astype(
        float
    )
    cfg = json.loads((OUT / "selection.json").read_text())
    cfg.update(
        mini={"threshold": -0.65, "temperature": 1},
        v2={"threshold": -0.1, "temperature": 1},
    )
    rows = []
    for j, name in enumerate(MODELS):
        for flag in [True, False]:
            c = cfg[name]
            rows.append(
                [
                    name,
                    flag,
                    *metrics(scores[high == flag, j], c["threshold"], c["temperature"]),
                ]
            )
    write(
        "overlap.csv",
        "model high n accuracy yes_f1 both fp fn raw_brier brier rank",
        rows,
    )


def plot():
    data = list(csv.DictReader((OUT / "metrics.csv").open()))
    change = {
        r["source"]: r
        for r in csv.DictReader((OUT / "intervals.csv").open())
        if r["reference"] == "v2"
    }
    new = [r for r in data if r["model"] == "lora-square"]
    old = [r for r in data if r["model"] == "v2"]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.axvline(0, color="#8b99a2", linewidth=1)
    labels = [
        "AgentSelect",
        "AgentSearchBench",
        "LiveMCPBench",
        "BFCL",
        "ToolRet",
        "SGD",
        "CrossAction",
        "Legacy sectors",
        "Legacy actions",
    ]
    for i, (a, b) in enumerate(zip(new, old)):
        c = change[a["source"]]
        v = 100 * (float(a["accuracy"]) - float(b["accuracy"]))
        left, right = 100 * float(c["acc_low"]), 100 * float(c["acc_high"])
        color = "#075c66" if i < 7 else "#aa582e"
        ax.plot([left, right], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.scatter(v, i, color=color, s=43, edgecolor="white", zorder=3)
        ax.text(
            1.02,
            i,
            f"{v:+.1f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=color,
            weight="bold",
        )
    ax.set(
        yticks=range(9),
        yticklabels=labels,
        ylim=(8.5, -0.5),
        xlabel="Accuracy change from ModernBERT v2 (percentage points)",
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.axhline(6.5, color="#bec7cd", lw=0.8)
    ax.xaxis.grid(color="#d9dee1", linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.1)
    fig.savefig(OUT / "change.pdf", bbox_inches="tight")
    fig.savefig(OUT / "change.png", bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    near()
    plot()
