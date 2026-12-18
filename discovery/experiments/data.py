"""Deterministic context preprocessing. Do not expose gold labels to the policy."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / "cache" / "qa"
OUT = ROOT / "results"
TASKS = ["Hotpot", "2Wiki", "MuSiQue"]
N = 2100


def digest(s):
    return hashlib.sha256(("tool-loss-v1/" + s).encode()).hexdigest()


def norm(q):
    return " ".join(re.findall(r"\w+", q.casefold()))


def raw(task):
    if task == "MuSiQue":
        with (CACHE / "music.jsonl").open() as f:
            for x in map(json.loads, f):
                yield (
                    x["id"],
                    x["question"],
                    [
                        (d["title"], d["paragraph_text"], d["is_supporting"])
                        for d in x["paragraphs"]
                    ],
                )
        return
    if task == "Hotpot":
        records = pq.read_table(CACHE / "hot.parquet").to_pylist()
    else:
        records = json.loads((CACHE / "wiki-data.json").read_text())
    for x in records:
        c = x["context"]
        if task == "Hotpot":
            key = x["id"]
            c = list(zip(c["title"], c["sentences"]))
            gold = set(x["supporting_facts"]["title"])
        else:
            key = x["_id"]
            gold = {v[0] for v in x["supporting_facts"]}
        if not gold.issubset(t for t, _ in c) or len(set(t for t, _ in c)) != len(c):
            continue
        yield key, x["question"], [(t, " ".join(s), t in gold) for t, s in c]


def load(task):
    return json.loads((CACHE / (task + ".json")).read_text())


def prepare():
    rows = []
    observed = set()
    for task in TASKS:
        keep = []
        for key, q, docs in sorted(raw(task), key=lambda item: digest(item[0])):
            if norm(q) in observed or len(docs) != (20 if task == "MuSiQue" else 10):
                continue
            if not 2 <= sum(d[2] for d in docs) <= 4:
                continue
            observed.add(norm(q))
            docs.sort(key=lambda d: digest(key + "|" + d[0] + "|" + d[1]))
            i = len(keep)
            keep.append(
                dict(
                    id=key,
                    question=q,
                    context=[d[:2] for d in docs],
                    gold=[j for j, d in enumerate(docs) if d[2]],
                )
            )
            rows.append(
                [
                    task,
                    key,
                    "fit" if i < 1100 else "validation" if i < 1400 else "test",
                    digest(norm(q)),
                ]
            )
            if len(keep) == N:
                break
        assert len(keep) == N
        print(task, len(keep), np.bincount([len(v["gold"]) for v in keep]))
        (CACHE / (task + ".json")).write_text(json.dumps(keep))
    import csv

    with (OUT / "split.csv").open("w") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["task", "id", "partition", "question_hash"]] + rows
        )


if __name__ == "__main__":
    prepare()
