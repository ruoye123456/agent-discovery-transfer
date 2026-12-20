"""Check whether enforcing inclusion consistency increases false approvals."""

import hashlib
import json

import numpy as np

from agentdecision.frontier.data import controls
from agentdecision.frontier.evaluation.report import ROOT, reference, write


def main():
    rows = list(controls())[::4]
    log = sorted(
        map(
            json.loads,
            (ROOT / "predictions" / "jev-control.jsonl").read_text().splitlines(),
        ),
        key=lambda x: x["i"],
    )
    assert len(log) == len(rows) == 120
    for i, (q, n, p) in enumerate(rows):
        h = hashlib.sha256(json.dumps({"task": q, "skills": n}).encode()).hexdigest()
        assert (log[i]["i"], log[i]["hash"]) == (i, h)
    full = sorted(
        map(
            json.loads,
            (ROOT / "predictions" / "jev-full.jsonl").read_text().splitlines(),
        ),
        key=lambda x: x["i"],
    )
    table = []

    def add(name, z, pair):
        n, p = z.T
        triple = p & pair
        table.append(
            [
                name,
                p.sum(),
                n.sum(),
                ((~n).mean() + p.mean()) / 2,
                triple.sum(),
                triple.reshape(-1, 2).all(1).sum(),
            ]
        )

    n, p = (reference("blind")[0] >= 0.5).T
    add(
        "jev-1.16",
        np.array([[a["p"], b["p"]] for a, b in zip(log, full)]) >= 0.5,
        ~n & p,
    )
    for m in ["modern-clean", "small-clean", "large-clean", "duo", "trio"]:
        z = np.load(ROOT / "predictions" / f"{m}-control.npy")
        results = np.load(ROOT / "predictions" / f"{m}.npz")
        t = results["threshold"]
        # Same batch for both rules, including the post-deletion predictions.
        cases = list(controls())

        def index(i, team, target, cases=cases):
            return next(
                j for j in range(1, 4) if set(cases[i * 4 + j][team + 1]) == set(target)
            )

        from agentdecision.frontier.data import diagnostic

        pairs = []
        for i, (q, n, p) in enumerate(diagnostic("blind")):
            pairs.append(z[i, index(i, 1, n), 1] < t <= z[i, index(i, 1, p), 1])
        add(m, z[:, 0] >= t, pairs)
        add(m + "+closure", z.max(1) >= t, pairs)
    write("closure.csv", "model correct_full false_approval accuracy triple six", table)


if __name__ == "__main__":
    main()
