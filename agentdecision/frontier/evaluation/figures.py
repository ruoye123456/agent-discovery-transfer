"""Paper tables and figure from the saved decisions."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from agentdecision.frontier.evaluation.report import ROOT, SPLITS

OUT = Path("paper")
names = [
    "Dock",
    "Close actions",
    "Earlier sectors",
    "NearAction",
    "CrossAction",
    *SPLITS[5:],
]


def read(file):
    with (ROOT / "results" / file).open() as f:
        return list(csv.DictReader(f))


def tables():
    data = {(r["split"], r["model"]): r for r in read("scores.csv")}
    versions = ["modern-base", "modern-clean", "duo", "trio", "jev-1.16"]

    def percent(z):
        return f"{100 * float(z):.2f}"

    def save(file, rows):
        (OUT / file).write_text(
            "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
        )

    rows = []
    for label, s in zip(names, SPLITS):
        col = [data[s, m] for m in versions]
        rows.append(
            [
                label,
                col[0]["n"],
                *[percent(r[k]) for r in col for k in ("accuracy", "f1")],
            ]
        )
    save("results.tex", rows)
    save(
        "variants.tex",
        [
            [
                r["model"],
                percent(r["quality"]),
                *[percent(data[s, r["model"]]["accuracy"]) for s in SPLITS[:5]],
            ]
            for r in read("development.csv")
            if r["model"] != "modern-trap"
        ],
    )
    differences = {
        r["split"]: r
        for r in read("paired.csv")
        if r["model"] == "trio" and r["reference"] == "jev-1.16"
    }
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.23]}
    )
    navy = "#172f49"
    teal = "#00796f"
    red = "#b04220"
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(
        0, 1.01, "A   Which skill can go?", fontweight="bold", color=navy, fontsize=14
    )
    ax.text(0, 0.9, "Find a dock with two e-bikes, then…", color=navy)
    ax.text(0.59, 0.77, "Check a hold", ha="center", fontsize=10, weight="bold")
    ax.text(0.88, 0.77, "Place a hold", ha="center", fontsize=10, weight="bold")
    for j, (label, x, y) in enumerate(
        [
            ("Find + read + reserve", 1, 1),
            ("Remove reserve", 1, 0),
            ("Remove read", 0, 1),
        ]
    ):
        level = 0.65 - 0.15 * j
        ax.text(0, level, label, va="center", fontsize=10)
        for x0, val in zip([0.59, 0.88], [x, y]):
            ax.add_patch(
                plt.Rectangle(
                    (x0 - 0.122, level - 0.06),
                    0.244,
                    0.12,
                    fc="#e0f2ee" if val else "#fbece6",
                )
            )
            ax.text(
                x0,
                level,
                "Yes" if val else "No",
                va="center",
                ha="center",
                weight="bold",
                color=teal if val else red,
            )
    ax.text(
        0,
        0.18,
        "Same team, different required action.",
        weight="bold",
        color=navy,
        fontsize=10,
    )
    ax.text(0, 0.07, "Each column must pass all three checks.", fontsize=10)
    bx.axvline(0, ls="--", lw=1, color="#677584")
    for i, (label, s) in enumerate(zip(names, SPLITS)):
        j = 10 - i
        d = differences[s]
        lo, hi = [100 * float(d["accuracy_" + k]) for k in ["lo", "hi"]]
        point = 100 * (
            float(data[s, "trio"]["accuracy"]) - float(data[s, "jev-1.16"]["accuracy"])
        )
        color = teal if lo > 0 else red if hi < 0 else "#62758b"
        bx.plot([lo, hi], [j, j], color=color, lw=2)
        bx.scatter(point, j, c=color, s=40, zorder=3, ec="white", linewidth=0.6)
    bx.set_yticks(range(11), names[::-1], fontsize=10)
    bx.axhline(5.5, c="#d0d9de", lw=1)
    bx.set_title(
        "B   Trio minus Jev 1.16",
        weight="bold",
        color=navy,
        loc="left",
        fontsize=14,
        pad=13,
    )
    bx.set_xlabel("Accuracy difference (percentage points)")
    bx.set_xlim(-26, 29)
    bx.tick_params(length=0)
    for spine in bx.spines.values():
        spine.set_visible(False)
    fig.tight_layout(w_pad=2.2)
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"decisions.{suffix}", dpi=190, bbox_inches="tight")


if __name__ == "__main__":
    tables()
