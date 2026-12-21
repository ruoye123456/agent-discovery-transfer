"""Join five-test diagnostics by model key. Never pool them into the seven tracks."""

import csv
from pathlib import Path

import numpy as np

from .aggregate import NAMES, RESULTS

FRONT = Path(__file__).parents[1] / "frontier" / "results"
KEYS = ("blind", "near", "cross", "external", "challenges")


def records(file):
    with file.open() as f:
        for r in csv.DictReader(f):
            if r["split"] in KEYS:
                yield r


def main():
    models = {}
    mapping = {"kev-base": "kev", "chinese-base": "chinese", "modern-base": "modern-v3"}
    files = [
        FRONT / "scores.csv",
        RESULTS / "action.csv",
        RESULTS / "d1-scores.csv",
        *sorted(RESULTS.glob("*-action.csv")),
    ]
    for file in files:
        for r in records(file):
            key = r.get("model", "d1")
            model = mapping.get(key, key)
            if model not in NAMES and model != "jev-1.16":
                continue
            models.setdefault(model, {})[r["split"]] = [
                float(r["accuracy"]),
                float(r.get("positive_f1", r.get("f1"))),
            ]

    def avg(m):
        return np.mean([models[m][k] for k in KEYS], axis=0)

    with (RESULTS / "diagnostics.md").open("w") as out:
        print("# Action diagnostics • accuracy / positive F1 (%)\n", file=out)
        print(
            "Each test gets 20% of the mean. CrossAction also belongs to the [seven-track benchmark](full.md). Earlier sectors and Close actions also occur in the Go pool. Dock was inspected during development.\n",
            file=out,
        )
        print(
            "| Model | Mean | Dock (240) | NearAction (480) | CrossAction (476) | Earlier sectors (192) | Close actions (48) |\n|---|---:|---:|---:|---:|---:|---:|",
            file=out,
        )
        for m in sorted(models, key=lambda m: -avg(m)[0]):
            row = [NAMES.get(m, "Jev 1.16 (remote)")] + [
                f"{100 * a:.2f} / {100 * b:.2f}"
                for a, b in [avg(m), *(models[m][k] for k in KEYS)]
            ]
            print("| " + " | ".join(row) + " |", file=out)
        print(
            "\n[Frontier scores](../../frontier/results/scores.csv) · [Single-backbone scores](action.csv) · [d1](d1-scores.csv) · [OptiQ port](optiq-action.csv) · [27B](noncausal-27b-action.csv)\n",
            file=out,
        )
        print(
            "Historical frontier scores use the published evaluation settings. The seven-track table reruns inference, so batching and precision may change individual decisions.",
            file=out,
        )


if __name__ == "__main__":
    main()
