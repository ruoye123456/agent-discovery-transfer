"""Secondary evaluation. Frozen thresholds only, and no duplication of action calls."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

from agentdecision.frontier.data import PUBLIC, diagnostic
from agentdecision.frontier.run import encode
from decision.generalist.data import read

from .experiment import metrics, predict
from .latency import Single
from .teachers import CACHE


def evaluate(name):
    torch.cuda.set_per_process_memory_fraction(0.23)
    service = Single.load(name)
    data = np.load(CACHE / (name + ".npz"))
    assert service.threshold == float(data["threshold"])
    rows = []
    new = {}

    def score(key, requests):
        z = predict(service.model, encode(service.model, requests))
        new[key] = z
        record = [key, z.size, *metrics(z, service.threshold)]
        print(record)
        rows.append(record)
        return z

    select = []
    for split in ("shared", "blind", "confirm"):
        # Legacy blind is an AgentSelect subset, unrelated to the Dock key.
        requests = sorted(read(split), key=lambda r: r["id"])
        select.extend((r["task"], *r["skills"]) for r in requests)
    assert len(select) == 608
    agent = score("Go-AgentSelect", select)
    pool = np.concatenate([agent, data["external"], data["challenges"]])
    rows.append(["Go-pooled", pool.size, *metrics(pool, service.threshold)])
    for key in PUBLIC:
        score(key, diagnostic(key))
    assert sum(r[1] for r in rows[2:]) == 700
    avg = np.mean([r[2:4] for r in rows[2:]], axis=0)
    rows.append(["public-macro", "", *avg, "", ""])
    np.savez(CACHE / (name + "-secondary-scores.npz"), **new)
    with (Path(__file__).parent / "results" / (name + "-secondary.csv")).open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["split", "decisions", "accuracy", "positive_f1", "fp", "fn"])
        out.writerows(rows)


if __name__ == "__main__":
    evaluate(sys.argv[1])
