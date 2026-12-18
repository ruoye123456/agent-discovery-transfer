"""Scalar control for the batched policy and paired deletion frequencies."""

import hashlib
import csv
import numpy as np
from discovery.experiments.data import load, OUT, TASKS, CACHE
from discovery.inference.engine import features, module_scores, RUNS, TOOLS, SETS


def sequential(parts, mask):
    active = [k for k in range(8) if mask & (1 << k)]
    path = []
    for _ in range(4):
        selected = np.zeros((1, len(parts[0])), dtype="f")
        selected[0, path] = 1
        scores = module_scores(parts, selected)[0]
        votes = [0] * len(parts[0])
        for k in active:
            row = scores[k]
            for j, i in enumerate(sorted(range(len(row)), key=lambda i: -row[i])[:3]):
                if row[i] > 0:
                    votes[i] += 3 - j
        path.append(max((i for i in range(len(votes)) if i not in path), key=votes.__getitem__))
    return path


def main():
    with (OUT / "deletions.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "module", "active_count", "changed_ordered_path", "lost", "rescued"])
        for task in TASKS:
            rows = load(task)
            z = np.load(CACHE / (task + ".dense.npy"), mmap_mode="r")
            actions = np.load(OUT / (task + "-actions.npz"))["Release"]
            trace = np.load(OUT / (task + ".npz"))
            paths = trace["path"][1400:]
            s = trace["states"][1400:]
            gold = trace["gold"][1400:]
            runs = RUNS[actions]
            success = (np.take_along_axis(s, runs, 1) & gold[:, None]) == gold[:, None]
            for k in range(8):
                group, col = np.where(SETS[actions] == k)
                changed = (
                    paths[group, runs[group, 0] - 1] != paths[group, runs[group, col + 1] - 1]
                ).any(1)
                before, after = success[group, 0], success[group, col + 1]
                w.writerow(
                    [
                        task,
                        TOOLS[k],
                        len(group),
                        sum(changed),
                        sum(before & ~after),
                        sum(after & ~before),
                    ]
                )
            for i in range(0, 700, 17):
                r = rows[i + 1400]
                q, docs = r["question"], r["context"]
                idx = sorted(
                    range(len(docs)),
                    key=lambda j: hashlib.sha256(
                        (q + "|" + docs[j][0] + "|" + docs[j][1]).encode()
                    ).digest(),
                )
                emb = z[i + 1400][[0] + [j + 1 for j in idx]]
                _, parts = features(q, [docs[j] for j in idx], emb)
                for mask in runs[i]:
                    np.testing.assert_array_equal(sequential(parts, int(mask)), paths[i, mask - 1])
            print(task, "210 scalar replays matched")


if __name__ == "__main__":
    main()
