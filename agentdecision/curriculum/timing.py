"""Single-request timing including tokenization, excluding HTTP."""

import time

import numpy as np

from agentdecision.curriculum.tag import ROOT
from agentdecision.training.export import DEST
from decision.generalist.data import read
from decision.generalist.service import Judge


def run():
    rows = read("external") + read("challenges")
    for name in ("agentdecision", "lora-tagged", "lora-robust"):
        model = Judge(DEST.parent / name, device="cuda")
        times = []
        for j, r in enumerate(rows[:16] + rows):
            for p in r["skills"]:
                t = time.perf_counter_ns()
                val = model.decide(r["task"], p)
                if j >= 16:
                    times.append(((time.perf_counter_ns() - t) / 1e6, val))
        print(name, np.percentile(np.array(times)[:, 0], [50, 95]))
        np.savetxt(
            ROOT / f"{name}-time.csv",
            times,
            fmt="%.6f,%d",
            header="ms,yes",
            comments="",
        )
        del model


if __name__ == "__main__":
    run()
