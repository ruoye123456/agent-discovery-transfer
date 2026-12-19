"""Extra SGD training and validation. Exclude test service IDs, text and panels."""

import json
from collections import Counter

from agentdecision.data.build import hashtext, norm, sgd
from agentdecision.data.fetch import DATA
from agentdecision.data.squares import blocks


def build():
    test = list(map(json.loads, (DATA / "benchmark.jsonl").read_text().splitlines()))
    questions = {norm(r["task"]) for r in test}
    questions.update(
        norm(row[0])
        for split in ("dev", "train")
        for _, _, rows in blocks(split)
        for row in rows
    )
    held = {norm(s) for r in test for p in r["skills"] if len(p) == 1 for s in p}
    services = {r["group"] for r in test if r["source"] == "SGD"}
    for split in ("dev", "train"):
        counts = Counter()
        used = set()
        with (DATA / f"sgd-{split}.jsonl").open("w") as out:
            for r in sorted(sgd(split), key=lambda r: hashtext(r["id"])):
                q = norm(r["task"])
                pair = {norm(p[0]) for p in r["skills"]}
                service = r["group"]
                if (
                    q in questions
                    or service in services
                    or held & pair
                    or counts[service] >= 120
                ):
                    continue
                counts[service] += 1
                questions.add(q)
                used.update(pair)
                out.write(json.dumps(r) + "\n")
        services.update(counts)
        held.update(used)
        print(split, counts, sum(counts.values()))


if __name__ == "__main__":
    build()
