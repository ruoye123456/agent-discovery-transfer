"""Replay held-out actions through serving code and independently verify the set polynomial."""

import itertools
import numpy as np
from discovery.experiments.data import load, TASKS, OUT
from discovery.inference.engine import SETS, TOOLS
from discovery.inference.router import Router
from discovery.inference.policy import mass

rng = np.random.default_rng(1220)
for n in [10, 20]:
    logits = rng.normal(size=n)
    for size in range(5):
        indices = rng.choice(n, size=size, replace=False)
        mask = sum(1 << int(i) for i in indices)
        naive = sum(
            np.exp(logits[list(s)].sum())
            for k in range(2, 5)
            for s in itertools.combinations(indices, k)
        )
        np.testing.assert_allclose(mass(logits, np.array([mask]))[0], naive, rtol=1e-9)
router = Router()
for name in TASKS:
    actions = np.load(OUT / (name + "-actions.npz"))["Release"]
    records = load(name)
    d = np.load(OUT / (name + ".npz"))
    for i in range(0, 700, 17):
        rec = records[i + 1400]
        result = router.recommend(rec["question"], rec["context"])
        expected = [TOOLS[k] for k in SETS[actions[i]]]
        assert result["modules"] == expected, (name, i, expected, result)
        success = set(rec["gold"]) <= set(result["stable"])
        from discovery.inference.engine import RUNS

        bits = np.bitwise_and.reduce(d["states"][i + 1400, RUNS[actions[i]]])
        target = d["gold"][i + 1400]
        assert success == ((target & bits) == target)
    print(name, "42 service replays passed")
