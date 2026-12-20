"""Warmed batch-one end-to-end in-process timing, including tokenizer and device copies."""

import csv
import sys
import time

import numpy as np

from agentdecision.frontier.data import ROOT, diagnostic
from agentdecision.frontier.service import load


def run(name):
    if name == "modern-clean":
        from agentdecision.frontier.export import DEST
        from decision.generalist.service import Judge

        model = Judge(DEST)
    else:
        model = load(name)
    rows = diagnostic("blind")
    # Warm each bucket with a real representative before timing.
    seen = set()
    for q, n, p in rows:
        for team in (n, p):
            if name in ("modern-clean", "duo", "trio"):
                model.decide(q, team)
                continue
            length = len(model.judge.encode(q, team))
            bucket = next(w for w in (192, 320, 512) if length <= w)
            if bucket not in seen:
                model.decide(q, team)
            seen.add(bucket)
    record = []
    for i, (q, n, p) in enumerate(rows[:16] + rows):
        for team in (n, p):
            t = time.perf_counter_ns()
            y = model.decide(q, team)
            if i >= 16:
                record.append(((time.perf_counter_ns() - t) / 1e6, int(y)))
    with (ROOT / "results" / f"{name}-time.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["ms", "yes"])
        w.writerows(record)
    arr = np.array(record)
    print(
        name,
        np.percentile(arr[:, 0], [50, 95]),
        (arr[:, 1].reshape(-1, 2) == [0, 1]).mean(),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
