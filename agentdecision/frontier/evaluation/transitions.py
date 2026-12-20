"""Compare changes in observed support coverage and predicted sufficiency."""

import numpy as np

from agentdecision.frontier.evaluation.insertion import OUTPUT, SETS
from agentdecision.frontier.evaluation.report import write
from discovery.evaluation.report import OUT, RUNS, TASKS, TEST


def retrieval():
    rows = []
    for task in TASKS:
        data = np.load(OUT / f"{task}.npz")
        gold = data["gold"][TEST, None]
        hits = ((data["states"][TEST] & gold) == gold)[:, RUNS]
        actions = np.load(OUT / f"{task}-actions.npz")
        for method in ["All", "Worst", "Shared"]:
            x = hits if method == "All" else hits[np.arange(len(hits)), actions[method]]
            # Read each deletion path in reverse: add the omitted voting module.
            gain = ~x[..., 1:] & x[..., 0:1]
            loss = x[..., 1:] & ~x[..., 0:1]
            rows.append(
                [
                    task,
                    method,
                    loss.size,
                    gain.sum(),
                    loss.sum(),
                    loss.reshape(len(x), -1).any(1).sum(),
                    x[..., 0].sum(),
                    x.all(-1).sum(),
                ]
            )
    for method in ["All", "Worst", "Shared"]:
        rows.append(
            ["Pooled", method, *np.sum([r[2:] for r in rows if r[1] == method], axis=0)]
        )
    write(
        "routing_changes.csv",
        "corpus selector additions gains losses affected_queries nominal joint",
        rows,
    )


def changes():
    rows = []
    for s in SETS:
        z = np.load(OUTPUT / "trio-insert.npz")[s]
        before, after = z[:, 1], z[:, 0]
        for label in range(2):
            a, b = before[:, label], after[:, label]
            rows.append(
                [
                    s,
                    label,
                    len(a),
                    ((a < 0) & (b >= 0)).sum(),
                    ((a >= 0) & (b < 0)).sum(),
                    (b - a).mean(),
                ]
            )
    write(
        "skill_changes.csv",
        "split label panels approvals_gained approvals_lost logit_change",
        rows,
    )


def plot():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.35), sharey=True, sharex=True)
    z = np.load(OUTPUT / "trio-insert.npz")["cross"]
    for ax, j, title in zip(axes, [1, 0], ["Two skills", "With one extra skill"]):
        n, p = z[:, j].T
        assert (p > n).all()
        ax.axhline(0, lw=0.8, color="#64748b")
        ax.axvline(0, lw=0.8, color="#64748b")
        ax.plot([-10.5, 10.5], [-10.5, 10.5], ls="--", lw=0.7, c="#8793a4")
        for select, c in [
            ((n < 0) & (p >= 0), "#057572"),
            (n >= 0, "#644aa7"),
            (p < 0, "#bc4b1d"),
        ]:
            ax.scatter(n[select], p[select], c=c, s=10, edgecolors="none", alpha=0.72)
        ax.set(
            xlim=(-11, 11),
            ylim=(-11, 11),
            xticks=[-10, -5, 0, 5, 10],
            yticks=[-10, -5, 0, 5, 10],
            aspect="equal",
        )
        ax.set_title(title, fontweight="bold", loc="left", color="#213549")
        ax.text(
            10,
            -6.7,
            f"{((p >= 0) & (n < 0)).sum()} correct pairs",
            ha="right",
            color="#057572",
        )
        ax.text(10, -8.4, f"{(p < 0).sum()} both rejected", ha="right", color="#bc4b1d")
        ax.text(
            10, -10.1, f"{(n >= 0).sum()} both accepted", ha="right", color="#644aa7"
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Sufficient team logit")
    fig.supxlabel("Incomplete team logit", fontsize=9, y=0.01)
    fig.tight_layout(pad=0.5, rect=(0, 0.055, 1, 1))
    fig.savefig("paper/ranking.pdf", bbox_inches="tight")
    fig.savefig("paper/ranking.png", bbox_inches="tight", dpi=170)


if __name__ == "__main__":
    retrieval()
    changes()
    plot()
