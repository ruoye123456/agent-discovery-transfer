"""Post-training diagnostics on the frozen systems. No threshold fitting."""

import hashlib
import json
import re

import numpy as np

from agentdecision.frontier.data import ROOT, diagnostic
from agentdecision.frontier.evaluation.insertion import (
    OUTPUT,
    SETS,
    assignments,
    expanded,
)
from agentdecision.frontier.evaluation.report import groups, reference, trial, write


def remote(split):
    cases = list(expanded(split))
    name = split + "-insert"
    scores = reference(name)[0]
    assert scores.shape == (len(cases), 2)
    for line in (OUTPUT / f"jev-{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        q, n, p = cases[r["i"]]
        state = {"task": q, "skills": sorted([n, p][r["y"]])}
        assert r["hash"] == hashlib.sha256(json.dumps(state).encode()).hexdigest()
    return scores


def rank(z):
    return np.mean((z[:, 1] > z[:, 0]) + 0.5 * (z[:, 1] == z[:, 0]))


def correction():
    weights = json.loads((ROOT / "artifacts/trio.json").read_text())["weights"]
    rows = []
    offset = 0.0
    for name, w in weights.items():
        base = np.load(OUTPUT / f"{name}.npz")["dev"]
        extra = np.load(OUTPUT / f"{name}-insert-dev.npy")
        assert base.shape == extra.shape == (400, 2)
        change = base - extra
        offset += w * change.mean()
        rows.append([name, w, change.mean(), w * change.mean()])
    write("offset.csv", "member weight mean_drop contribution", rows)
    return offset


def insertion():
    table = []
    offset = correction()
    write(
        "donors.csv",
        "split request sector donor_request skill_index",
        [[s, *a] for s in [*SETS, "near-dev", "cross-dev"] for a in assignments(s)],
    )
    for split in SETS:
        scores = np.load(OUTPUT / "trio-insert.npz")[split]
        methods = {
            "two": scores[:, 1],
            "three": scores[:, 0],
            "closure": scores.max(axis=1),
            "offset": scores[:, 0] + offset,
            "jev": remote(split) - 0.5,
        }
        labels = np.array(list(methods.values())) >= 0
        draws = trial(labels, groups(split, len(scores)), 730)
        for i, (name, z) in enumerate(methods.items()):
            n, p = labels[i].T
            a, b = np.quantile(draws[:, i, 0] - draws[:, 1, 0], [0.025, 0.975])
            table.append(
                [
                    split,
                    name,
                    len(n),
                    rank(z),
                    ((~n).mean() + p.mean()) / 2,
                    2 * p.sum() / (len(p) + p.sum() + n.sum()),
                    p.sum(),
                    n.sum(),
                    a,
                    b,
                ]
            )
    write(
        "insertion.csv",
        "split method tasks rank accuracy f1 tp fp acc_minus_three_lo acc_minus_three_hi",
        table,
    )


def tradeoff():
    # On the original controls the full positive and negative panels have
    # different distractors. This tests transfer beyond symmetric insertion.
    z = np.load(OUTPUT / "trio-control.npy")
    offset = correction()
    table = []
    for name, x in [
        ("direct", z[:, 0]),
        ("offset", z[:, 0] + offset),
        ("closure", z.max(axis=1)),
    ]:
        n, p = (x >= 0).T
        table.append([name, p.sum(), n.sum(), ((~n).mean() + p.mean()) / 2])
    write("transfer.csv", "method tp fp accuracy", table)


def lexical():
    def overlap(a, b):
        x, y = [set(re.findall("[a-z]+", x.lower())) for x in [a, b]]
        return len(x & y) / max(1, len(x | y))

    table = []
    for split in SETS:
        z = np.load(OUTPUT / "trio.npz")[split]
        rows = diagnostic(split)
        easy = np.array([overlap(q, p[1]) > overlap(q, n[1]) for q, n, p in rows])
        for name, mask in [("aligned", easy), ("other", ~easy)]:
            table.append(
                [
                    split,
                    name,
                    mask.sum(),
                    rank(z[mask]),
                    ((z[mask] >= 0) == [0, 1]).mean(),
                ]
            )
    write("lexical_test.csv", "split group tasks rank accuracy", table)


def errors():
    table = []
    for s in ["AgentSearchBench", *SETS]:
        for m in ("trio", "jev"):
            z = reference(s)[0] - 0.5 if m == "jev" else np.load(OUTPUT / "trio.npz")[s]
            n, p = (z >= 0).T
            table.append(
                [
                    s,
                    m,
                    len(n),
                    rank(z),
                    (p & ~n).sum(),
                    (~p & n).sum(),
                    (p & n).sum(),
                    (~p & ~n).sum(),
                ]
            )
    write(
        "pair_errors.csv",
        "split method tasks rank correct reversed accept_both reject_both",
        table,
    )


if __name__ == "__main__":
    lexical()
    errors()
    tradeoff()
    insertion()
