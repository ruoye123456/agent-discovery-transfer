"""Paired reference evaluation. No training process loads these outputs."""

import hashlib
import http.client
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from agentdecision.frontier.data import PUBLIC, ROOT, diagnostic
from decision.go import call, connect


def evaluate(state):
    client = connect()
    try:
        for retry in range(4):
            try:
                p, ms = call(client, "jev-1.16", state)
                return p, ms
            except (ValueError, KeyError, OSError, http.client.HTTPException) as e:
                client.close()
                if retry == 3 or e.args[0] in (400, 401, 402, 403, 429):
                    raise
                time.sleep(2**retry)
    finally:
        client.close()


def run(split):
    if split.endswith("-insert"):
        from agentdecision.frontier.evaluation.insertion import SETS, expanded

        name = split.removesuffix("-insert")
        assert name in SETS
        rows = list(expanded(name))
    else:
        assert split in ("near", "cross", "blind", "full", "control", *PUBLIC)
        rows = diagnostic("blind" if split in ("full", "control") else split)
    todo = [
        (i, y, {"task": q, "skills": sorted(s)})
        for i, (q, n, p) in enumerate(rows)
        for y, s in enumerate((n, p))
    ]
    if split == "full":
        todo = [
            (i, 1, {"task": q, "skills": sorted(set(n + p))})
            for i, (q, n, p) in enumerate(rows)
        ]
    if split == "control":
        from agentdecision.frontier.data import controls

        todo = [
            (i, 0, {"task": q, "skills": n})
            for i, (q, n, p) in enumerate(list(controls())[::4])
        ]
    random.Random(57).shuffle(todo)
    path = ROOT / "predictions" / f"jev-{split}.jsonl"
    saved = (
        [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    )

    def key(state):
        return hashlib.sha256(json.dumps(state).encode()).hexdigest()

    for r, (i, y, state) in zip(saved, todo):
        assert (r["i"], r["y"], r["hash"]) == (i, y, key(state))
    with path.open("a") as f, ThreadPoolExecutor(5) as pool:
        for j in range(len(saved), len(todo), 5):
            batch = todo[j : j + 5]
            for (i, y, s), (p, ms) in zip(
                batch, pool.map(evaluate, [x[2] for x in batch])
            ):
                print(
                    json.dumps({"i": i, "y": y, "p": p, "ms": ms, "hash": key(s)}),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split)
