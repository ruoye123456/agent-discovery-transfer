"""Emit LaTeX rows from the frozen trial records."""

import csv

from agentdecision.report import MODELS, OUT

PAPER = OUT.parent / "paper"


def row(items):
    return " & ".join(map(str, items)) + r" \\" + "\n"


def render():
    data = {
        (r["source"], r["model"]): r
        for r in csv.DictReader((OUT / "metrics.csv").open())
    }
    labels = [
        "AgentSelect",
        "AgentSearchBench",
        "LiveMCPBench",
        "BFCL",
        "ToolRet",
        "SGD",
        "CrossAction",
        "external",
        "challenges",
    ]
    with (PAPER / "scores.tex").open("w") as f, (PAPER / "errors.tex").open("w") as g:
        for i, label in enumerate(labels):
            nice = [
                "Select",
                "Search",
                "LiveMCP",
                "BFCL",
                "ToolRet",
                "SGD",
                "CrossAction",
                "Sectors",
                "Actions",
            ][i]

            def pair(m, label=label):
                r = data[label, m]
                return (
                    f"{float(r['accuracy']) * 100:.1f}/{float(r['yes_f1']) * 100:.1f}"
                )

            if i == 7:
                f.write("\\midrule\n")
                g.write("\\midrule\n")
            r = data[label, "lora-square"]
            f.write(row([nice, r["n"], *map(pair, MODELS)]))
            g.write(
                row(
                    [
                        nice,
                        r["fp"],
                        r["fn"],
                        *[f"{float(r[k]) * 100:.1f}" for k in ["both", "rank"]],
                        *[f"{float(r[k]):.3f}" for k in ["raw_brier", "brier"]],
                    ]
                )
            )


if __name__ == "__main__":
    render()
