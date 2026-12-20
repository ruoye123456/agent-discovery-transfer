"""Audit training/test overlap, candidate keys and the lexical matching shortcut."""

import csv
import hashlib
import json
import re

from agentdecision.frontier.data import (
    PUBLIC,
    ROOT,
    augment,
    diagnostic,
    norm,
    public,
    training,
)
from agentdecision.frontier.evaluation.report import ACTION


def fingerprint(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def features(rows):
    ranks = []
    both = 0
    for q, n, p in rows:
        a, b = set(n) - set(p), set(p) - set(n)
        if len(a) != 1 or len(b) != 1:
            continue
        a, b = a.pop(), b.pop()
        tokens = lambda s: set(re.findall("[a-z]+", s.lower()))

        def overlap(x, y, tokens=tokens):
            return len(tokens(x) & tokens(y)) / max(1, len(tokens(x) | tokens(y)))

        ranks.append(
            0.5
            + 0.5 * ((overlap(q, b) > overlap(q, a)) - (overlap(q, b) < overlap(q, a)))
        )
        both += int(
            overlap(a, b) >= 0.25
            and bool(re.search(r"\b(and|after|then)\b", q.lower()))
        )
    return [len(ranks), sum(ranks) / len(ranks), both]


def main():
    tracks = ACTION + PUBLIC
    rows = {s: diagnostic(s) for s in tracks}
    hold = set()
    panels = set()
    key = lambda p: tuple(sorted(map(norm, p)))
    with (ROOT / "results" / "index.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "id", "group", "sha256"])
        for s, cases in rows.items():
            orig = public(s) if s in PUBLIC else []
            for i, (q, n, p) in enumerate(cases):
                assert norm(q) not in hold and key(n) != key(p)
                hold.add(norm(q))
                panels.update([key(n), key(p)])
                w.writerow(
                    [
                        s,
                        orig[i]["id"] if orig else i,
                        orig[i]["group"] if orig else "",
                        fingerprint([q, n, p]),
                    ]
                )
            if s in ("challenges", "external"):
                continue
            raw = list(
                map(
                    json.loads,
                    (ROOT / "predictions" / f"jev-{s}.jsonl").read_text().splitlines(),
                )
            )
            assert len({(r["i"], r["y"]) for r in raw}) == len(raw) == 2 * len(cases)
            for r in raw:
                q, n, p = cases[r["i"]]
                assert r["hash"] == fingerprint(
                    {"task": q, "skills": sorted([n, p][r["y"]])}
                )
    for s in ["near-dev", "cross-dev"]:
        for q, n, p in diagnostic(s):
            assert norm(q) not in hold
            hold.add(norm(q))
            panels.update([key(n), key(p)])
    base, hard, raw = training()
    curated = training(True)[-1]
    for part in [base, hard, raw, curated, *[augment(hard, 700 + i) for i in range(3)]]:
        for q, n, p in part:
            assert norm(q) not in hold and not (panels & {key(n), key(p)})
            assert len(n) == len(p) and key(n) != key(p)
    with (ROOT / "results" / "lexical.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "pairs", "lexical_rank", "overlap_and_connective"])
        for s, cases in dict(
            original=base,
            hard=hard,
            raw=raw,
            curated=curated,
            **{s: rows[s] for s in ACTION},
        ).items():
            w.writerow([s, *features(cases)])
    print("Verified", sum(map(len, rows.values())), "evaluation pairs")


if __name__ == "__main__":
    main()
