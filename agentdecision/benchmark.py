"""Deterministic blind export and strict evaluator for third-party boolean judges."""

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


def stream():
    path = Path("agentdecision/results/index.csv")
    with path.open() as f, Path("cache/ad/benchmark.jsonl").open() as data:
        for row, line in zip(csv.DictReader(f), data, strict=True):
            digest = hashlib.sha256(line.rstrip("\n").encode()).hexdigest()
            if digest != row["sha256"]:
                raise ValueError("Benchmark checksum mismatch")
            r = json.loads(line)
            for y, panel in enumerate(r["skills"]):
                key = hashlib.sha256(
                    json.dumps([r["task"], panel], ensure_ascii=False).encode()
                ).hexdigest()
                yield key, r["source"], r["id"], y, {"task": r["task"], "skills": panel}


def export():
    rows = list(stream())
    random.Random(979).shuffle(rows)
    for key, _, _, _, request in rows:
        print(json.dumps(dict(key=key, **request), ensure_ascii=False))


def evaluate(filename):
    values = {}
    with open(filename) as f:
        for row in map(json.loads, f):
            if type(row["yes"]) is not bool or row["key"] in values:
                raise ValueError("Invalid or repeated answer")
            values[row["key"]] = row["yes"]
    by_source = defaultdict(dict)
    for k, source, q, y, _ in stream():
        by_source[source].setdefault(q, [None, None])[y] = values.pop(k)
    if values:
        raise ValueError("Unexpected prediction keys")
    for source, lookup in by_source.items():
        pairs = list(lookup.values())
        tp = sum(p for n, p in pairs)
        fp = sum(n for n, p in pairs)
        both = sum(not n and p for n, p in pairs)
        m = len(pairs)
        print(
            source,
            {
                "n": 2 * m,
                "accuracy": (tp + m - fp) / (2 * m),
                "yes_f1": 2 * tp / (m + tp + fp),
                "both": both / m,
            },
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        export()
    else:
        evaluate(sys.argv[1])
