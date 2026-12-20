"""Compare four sampling policies on the same execution-labeled requests."""

import ast
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from agentdecision.frontier.data import ROOT, WORK
from agentdecision.frontier.evaluation.report import write

CACHE = WORK / "rematched.json"
OUT = ROOT / "predictions" / "rematched.npz"
POLICIES = ["original", "platform", "length", "both"]


def prepare():
    from agentdecision.data.build import hashtext, norm, parquet

    agents = {
        a["agent_id"]: (a["platform_name"], a["agent_description"].strip()[:1200])
        for a in parquet("agents")
        if a["agent_description"]
    }
    labels = {
        t["id"]: ast.literal_eval(t["ranking_labels"])
        for t in parquet("single-agent_task_query")
    }
    cases = []
    for line in Path("cache/ad/benchmark.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["source"] != "AgentSearchBench":
            continue
        key = r["id"]
        # Original pair is the first pair in a lexicographic ordering by two hashes.
        # Every condition scans the same order and uses the first eligible pair.
        candidates = [
            sorted(
                (k for k, v in labels[key].items() if v == y and k in agents),
                key=lambda k: hashtext(key + k),
            )
            for y in (0, 1)
        ]
        chosen = {}
        for a, b in product(*candidates):
            platform, x = agents[a]
            other, y = agents[b]
            if not norm(x) or not norm(y) or norm(x) == norm(y):
                continue
            same = platform == other
            close = 5 * max(len(x), len(y)) <= 6 * min(len(x), len(y))
            for condition, ok in zip(POLICIES, (True, same, close, same and close)):
                if ok:
                    chosen.setdefault(condition, ([x, y], same, close))
            if len(chosen) == 4:
                break
        assert chosen["original"][0] == [p[0] for p in r["skills"]]
        cases.append([key, r["task"], chosen])
    assert len(cases) == 2411
    WORK.mkdir(exist_ok=True, parents=True)
    CACHE.write_text(json.dumps(cases))
    print(len(cases), sum(len(r[2]) == 4 for r in cases))


def infer():
    import torch

    from agentdecision.training.export import DEST
    from decision.generalist.service import Judge
    from decision.generalist.train import batches, forward

    model = Judge(DEST, device="cuda", graph=False)
    examples = json.loads(CACHE.read_text())
    keys, metadata, ids = [], [], []
    for key, q, choices in examples:
        for j, mode in enumerate(POLICIES):
            if mode not in choices:
                continue
            (x, y), same, close = choices[mode]
            keys.append(key)
            metadata.append((j, int(same), int(close), len(x), len(y)))
            ids.append([model.enc.one(q, [v]) for v in (x, y)])
    tokens = np.zeros((len(ids), 2, 224), np.int32)
    for i, pair in enumerate(ids):
        for j, z in enumerate(pair):
            tokens[i, j, : len(z)] = z
    scores = np.empty((len(ids), 2))
    with torch.inference_mode():
        for i, x in batches(tokens, 64, False):
            scores[i] = forward(model.net, x, model.mini).reshape(-1, 2).cpu().numpy()
    np.savez_compressed(
        OUT, keys=keys, metadata=metadata, scores=scores, threshold=model.threshold
    )


def report():
    raw = np.load(OUT)
    keys = raw["keys"]
    policy, same, close, l, r = raw["metadata"].T
    n, p = raw["scores"].T
    t = raw["threshold"]
    hit = ((n < t) * 1 + (p >= t) * 1) / 2
    rank = (n < p) + 0.5 * (n == p)
    shorter = (l > r) + 0.5 * (l == r)
    common = np.isin(keys, keys[policy == 3])
    original = policy == 0
    assert np.all(same[policy == 1]) and np.all(close[policy == 2])
    assert np.all(same[policy == 3] & close[policy == 3])
    table = []

    def add(name, mask, base=None):
        low = high = ""
        if base is not None:
            assert np.array_equal(keys[mask], keys[base])
            d = hit[mask] - hit[base]
            rng = np.random.default_rng(61)
            low, high = np.quantile(
                [rng.choice(d, (100, len(d))).mean(axis=1) for _ in range(50)],
                [0.025, 0.975],
            )
        table.append(
            [
                name,
                mask.sum(),
                shorter[mask].mean(),
                rank[mask].mean(),
                hit[mask].mean(),
                low,
                high,
            ]
        )

    add("all", original)
    add("same", original & (same == 1))
    add("different", original & (same == 0))
    for j, name in enumerate(POLICIES):
        add(name, common & (policy == j), common & original)
    write(
        "rematch.csv",
        "sample tasks shorter_rank v3_rank accuracy delta_low delta_high",
        table,
    )


if __name__ == "__main__":
    {"prepare": prepare, "infer": infer, "report": report}[sys.argv[1]]()
