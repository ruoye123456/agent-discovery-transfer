"""Refresh the follow-up paper table from the paired predictions."""

import csv

from agentdecision.curriculum.report import NAMES, ROOT


def render():
    scores = list(csv.DictReader((ROOT / "scores.csv").open()))
    with (ROOT.parent / "paper/continuations.tex").open("w") as f:
        for key in dict.fromkeys(r["source"] for r in scores):
            rows = [r for r in scores if r["source"] == key]
            assert [r["model"] for r in rows] == NAMES
            label = {"challenges": "Actions", "external": "Sectors"}.get(key, key)
            cells = [label, rows[0]["n"]] + [
                f"{float(r['accuracy']) * 100:.2f} / {float(r['yes_f1']) * 100:.2f}"
                for r in rows
            ]
            print(" & ".join(cells) + r" \\", file=f)


if __name__ == "__main__":
    render()
