"""Post-selection diagnostics on previously judged examples only."""

import json

import numpy as np

from agentdecision.curriculum.report import NAMES, ROOT
from agentdecision.report import OUT, groups, write
from decision.generalist.data import ROOT as LEGACY
from decision.generalist.data import read


def compare():
    sources, _ = groups()
    original = np.load(OUT / "logits.npz")["scores"][:, -1].astype(float)
    data = np.load(ROOT / "predictions.npz")
    rows = []
    for split in ("external", "challenges"):
        mask = sources == split
        base = (original[mask] >= -0.2) == [0, 1]
        for version in ("jev-1.14", "jev-1.16"):
            raw = (
                (LEGACY / "results" / f"{version}-{split}.jsonl")
                .read_text()
                .splitlines()
            )
            pred = {(r["id"], r["y"]): r["p"] >= 0.5 for r in map(json.loads, raw)}
            judge = np.array(
                [[pred[r["id"], y] == bool(y) for y in range(2)] for r in read(split)]
            )
            assert len(pred) == judge.size == base.size
            for name in NAMES[1:]:
                t = json.loads((ROOT / name / "config.json").read_text())["threshold"]
                hit = (data[name][mask].astype(float) >= t) == [0, 1]
                rows.append(
                    [
                        split,
                        version,
                        name,
                        judge.size,
                        judge.sum(),
                        (judge & ~base).sum(),
                        (judge & ~base & hit).sum(),
                        (base & ~hit).sum(),
                        (~base & hit).sum(),
                    ]
                )
    write(
        "../curriculum/gap.csv",
        "split judge model n judge_correct judge_only_vs_v3 recovered_from_gap all_regressions all_recoveries",
        rows,
    )


if __name__ == "__main__":
    compare()
