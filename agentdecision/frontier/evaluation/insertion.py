"""Symmetric within-sector insertion, with all two-skill subsets scored separately."""

import json
import sys

import numpy as np

from agentdecision.frontier.data import ROOT, diagnostic, norm
from agentdecision.frontier.evaluation.report import groups

SETS = ("blind", "near", "cross")
OUTPUT = ROOT / "predictions"


def assignments(split):
    rows = diagnostic(split)
    if split == "near-dev":
        names = json.loads((ROOT.parent / "curriculum/holdout.json").read_text())
        sector = [k for k, v in list(names.items())[:10] for _ in range(2 * len(v))]
    elif split == "cross-dev":
        from agentdecision.data.squares import blocks

        sector = [s for s, _, pair in blocks("dev") for _ in pair]
    else:
        sector = groups(split, len(rows))
    assert len(rows) == len(sector)
    for i, (q, n, p) in enumerate(rows):
        assert n[0] == p[0]
        # Keep the added skill fixed across the two requests in a crossed block.
        used = set(map(norm, n + p))
        j = i // 2 * 2
        donor, slot = next(
            (k, a)
            for a in (0, 1)
            for k in list(range(j + 2, len(rows), 2)) + list(range(0, j, 2))
            if sector[k] == sector[i] and norm(rows[k][1][a]) not in used
        )
        yield i, sector[i], donor, slot


def expanded(split):
    rows = diagnostic(split)
    for i, _, source, slot in assignments(split):
        q, n, p = rows[i]
        donor = rows[source][1][slot]
        yield q, n + [donor], p + [donor]


def panels(split):
    for q, n, p in expanded(split):
        yield q, n, p
        # Drop donor, shared skill or contrasting operation respectively.
        for j in (2, 0, 1):
            yield q, n[:j] + n[j + 1 :], p[:j] + p[j + 1 :]


def frozen(name):
    from agentdecision.frontier.model import Judge
    from agentdecision.frontier.service import Local

    if name == "modern-clean":
        import torch
        from transformers import AutoModelForSequenceClassification

        from agentdecision.frontier.export import DEST

        judge = Judge("modern")
        judge.net = (
            AutoModelForSequenceClassification.from_pretrained(
                DEST,
                local_files_only=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .cuda()
            .eval()
        )
    else:
        judge = Local(name, graph=False).judge
    return judge


def predict(name, dev=False):
    from agentdecision.frontier.run import encode, score

    judge = frozen(name)
    if dev:
        rows = [r for s in ("near-dev", "cross-dev") for r in expanded(s)]
        np.save(OUTPUT / f"{name}-insert-dev.npy", score(judge, encode(judge, rows)))
        return
    results = {}
    for split in SETS:
        z = score(judge, encode(judge, panels(split))).reshape(-1, 4, 2)
        results[split] = z
        print(name, split, z.shape, flush=True)
    np.savez_compressed(OUTPUT / f"{name}-insert.npz", **results)


def fuse():
    cfg = json.loads((ROOT / "artifacts/trio.json").read_text())
    z = {k: np.load(OUTPUT / f"{k}-insert.npz") for k in cfg["weights"]}
    merged = {
        s: cfg["bias"] + sum(w * z[k][s] for k, w in cfg["weights"].items())
        for s in SETS
    }
    np.savez_compressed(OUTPUT / "trio-insert.npz", **merged)


if __name__ == "__main__":
    if sys.argv[1] == "trio":
        fuse()
    else:
        predict(sys.argv[1], "--dev" in sys.argv)
