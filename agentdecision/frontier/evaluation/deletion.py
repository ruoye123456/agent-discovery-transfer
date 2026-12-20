"""Three judgments per task. Both tasks use the same two deletions in reverse."""

import hashlib
import json

import numpy as np

from agentdecision.frontier.data import diagnostic
from agentdecision.frontier.evaluation.report import MODELS, ROOT, reference, write


def main():
    rows = diagnostic("blind")
    log = sorted(
        map(
            json.loads,
            (ROOT / "predictions" / "jev-full.jsonl").read_text().splitlines(),
        ),
        key=lambda x: x["i"],
    )
    assert len(log) == len(rows) == 120
    for i, (q, n, p) in enumerate(rows):
        state = {"task": q, "skills": sorted(set(n + p))}
        assert len(state["skills"]) == 3 and len(n) == len(p) == 2
        assert (
            log[i]["i"] == i
            and log[i]["hash"] == hashlib.sha256(json.dumps(state).encode()).hexdigest()
        )
    paired = reference("blind")[0] >= 0.5
    predictions = {
        "jev-1.16": np.column_stack(
            ([r["p"] >= 0.5 for r in log], paired[:, 1], ~paired[:, 0])
        )
    }
    for model in MODELS:
        file = ROOT / "predictions" / f"{model}-full.npy"
        if file.exists() and (ROOT / "predictions" / f"{model}.npz").exists():
            z = np.load(ROOT / "predictions" / f"{model}.npz")
            n, p = (z["blind"] >= z["threshold"]).T
            predictions[model] = np.column_stack(
                (np.load(file) >= z["threshold"], p, ~n)
            )
    weights = np.random.default_rng(128).multinomial(12, np.ones(12) / 12, 5000) / 12
    table = []
    for model, hit in predictions.items():
        full, safe, required = hit.T
        triple = hit.all(1)
        diff = triple * 1 - predictions["jev-1.16"].all(1)
        ci = np.percentile(weights @ diff.reshape(12, 10).mean(1), [2.5, 97.5])
        table.append(
            [
                model,
                *hit.sum(0),
                triple.sum(),
                triple.reshape(-1, 2).all(1).sum(),
                (~full & (safe | ~required)).sum(),
                *ci,
            ]
        )
    write(
        "deletion.csv",
        "model full safe critical triple six nonmonotone diff_lo diff_hi",
        table,
    )


if __name__ == "__main__":
    main()
