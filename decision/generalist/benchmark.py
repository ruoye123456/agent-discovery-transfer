"""Warm single-request loopback HTTP benchmark, including tokenization."""

import http.client
import json
import sys
import time

from decision.generalist.data import ROOT, examples


def benchmark(tag):
    client = http.client.HTTPConnection("127.0.0.1", 8894, timeout=20)
    for split in (
        ("valid", "shared", "blind", "challenges", "external")
        if tag.endswith("-actions")
        else ("valid", "shared", "blind", "challenges", "external", "confirm", "test")
    ):
        rows = examples(split)
        if split == "valid":
            rows = rows[:32]
        records = []
        for qid, y, state in rows:
            t = time.perf_counter()
            client.request(
                "POST",
                "/decide",
                json.dumps(state),
                {"Content-Type": "application/json"},
            )
            response = client.getresponse()
            value = json.loads(response.read())
            ms = round((time.perf_counter() - t) * 1000, 3)
            assert response.status == 200 and type(value) is bool, value
            records.append({"id": qid, "y": y, "p": int(value), "ms": ms})
        if split != "valid":
            with (ROOT / "results" / (tag + "-" + split + ".jsonl")).open("w") as out:
                for r in records:
                    print(json.dumps(r), file=out)
            print(tag, split, len(records), flush=True)


if __name__ == "__main__":
    benchmark(sys.argv[1])
