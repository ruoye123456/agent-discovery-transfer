"""Repeat the platform+length contrast with the same frozen Trio scoring rule."""

import csv
import json
import sys

import numpy as np

from agentdecision.frontier.data import ROOT
from agentdecision.frontier.evaluation.rematch import CACHE
from agentdecision.frontier.evaluation.report import write

OUT = ROOT / "predictions"


def predict(name):
    from agentdecision.frontier.evaluation.insertion import frozen
    from agentdecision.frontier.run import score

    model = frozen(name)
    keys = []
    encoded = []
    for k, q, m in json.loads(CACHE.read_text()):
        if "both" not in m:
            continue
        try:
            rows = [
                [model.encode(q, [skill]) for skill in m[mode][0]]
                for mode in ("original", "both")
            ]
        except ValueError as error:
            if str(error) != "Input exceeds 512 tokens":
                raise
            continue
        encoded.extend(rows)
        keys.append(k)
    print(name, len(keys), flush=True)
    z = score(model, encoded).reshape(-1, 2, 2)
    np.savez_compressed(OUT / f"{name}-match.npz", keys=keys, z=z)


def ceiling(z):
    """Best in-sample accuracy attainable by any common threshold, ties intact."""
    cuts = np.unique(z)
    n, p = np.sort(z, axis=0).T
    return 0.5 + np.max(np.searchsorted(n, cuts) - np.searchsorted(p, cuts)) / z.size


def report():
    from agentdecision.frontier.evaluation.diagnostics import rank

    cfg = json.loads((ROOT / "artifacts/trio.json").read_text())
    bank = {k: np.load(OUT / f"{k}-match.npz") for k in cfg["weights"]}
    common = set.intersection(*(set(item["keys"]) for item in bank.values()))
    keys = sorted(common)
    score = np.full((len(keys), 2, 2), cfg["bias"])
    for name, w in cfg["weights"].items():
        item = bank[name]
        order = {k: i for i, k in enumerate(item["keys"])}
        score += w * item["z"][[order[k] for k in keys]]
    with (ROOT / "results/index.csv").open() as f:
        earlier = {
            r["id"] for r in csv.DictReader(f) if r["source"] == "AgentSearchBench"
        }
    cut = np.load(OUT / "truncation.npz")
    intact = cut["keys"][~cut["cut"].any(axis=1)]
    table = []
    for source, sel in [
        ("eligible", np.ones(len(keys), bool)),
        ("sample", np.isin(keys, list(earlier))),
        ("untruncated", np.isin(keys, intact)),
    ]:
        z = score[sel]
        hits = ((z >= 0) == [0, 1]).mean(-1)
        rng = np.random.default_rng(61)
        d = hits[:, 1] - hits[:, 0]
        ci = np.quantile(
            [rng.choice(d, (100, len(d))).mean(axis=1) for _ in range(50)],
            [0.025, 0.975],
        )
        for j, label in enumerate(("original", "both")):
            n, p = (z[:, j] >= 0).T
            table.append(
                [
                    source,
                    label,
                    len(z),
                    rank(z[:, j]),
                    ceiling(z[:, j]),
                    hits[:, j].mean(),
                    2 * p.sum() / (len(p) + n.sum() + p.sum()),
                    (p & ~n).sum(),
                    (~n & ~p).sum(),
                    *ci,
                ]
            )
    write(
        "transfer_match.csv",
        "group condition tasks rank threshold_ceiling accuracy f1 correct reject_both delta_lo delta_hi",
        table,
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        predict(sys.argv[1])
