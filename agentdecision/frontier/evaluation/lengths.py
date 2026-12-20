"""Check truncation under the encoder budget, independently of model labels."""

import json

import numpy as np

from agentdecision.frontier.evaluation.insertion import OUTPUT, SETS, expanded
from agentdecision.frontier.evaluation.rematch import CACHE
from agentdecision.frontier.evaluation.report import write


def measure():
    from decision.generalist.inputs import Inputs

    enc = Inputs("dist/generalist/modern-clean")

    def clipped(q, team):
        task, *panel = enc.tok.encode_batch(
            [q, *sorted(set(team))], add_special_tokens=False
        )
        packed = enc.pack(task.ids, [p.ids for p in panel])
        return len(packed) < len(task.ids) + 2 + sum(len(p.ids) + 1 for p in panel)

    counts = []
    for s in SETS:
        rows = list(expanded(s))
        flags = [clipped(q, p) for q, n, y in rows for p in (n, y)]
        counts.append([s, len(flags), sum(flags)])
    cases = [(k, q, m) for k, q, m in json.loads(CACHE.read_text()) if "both" in m]
    mask = np.array(
        [
            [clipped(q, [p]) for mode in ("original", "both") for p in m[mode][0]]
            for k, q, m in cases
        ]
    )
    np.savez_compressed(
        OUTPUT / "truncation.npz", keys=[k for k, _, _ in cases], cut=mask
    )
    counts.append(["execution", mask.size, mask.sum()])
    write("lengths.csv", "split panels truncated", counts)


if __name__ == "__main__":
    measure()
